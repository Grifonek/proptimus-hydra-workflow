import json
import os
from pathlib import Path
from typing import Any
from pprint import pprint

import numpy as np

from biotite.structure import AtomArrayStack, check_res_id_continuity
from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare

from Bio.PDB.MMCIFParser import MMCIFParser, FastMMCIFParser
from Bio.PDB import PDBIO, PDBParser
from Bio.PDB.mmcifio import MMCIFIO
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain


# formal charges used by Hydride's histidine reference structures
# residue names follow the MoleculeKit convention. HID is encoded as ND1 +1 / NE2 -1;
# add_hs_with_hydride turns it into ND1 0 / NE2 0 with the H on ND1
# (services/histidine_tautomers.py).
HISTIDINE_VARIANT_ATOM_CHARGES: dict[tuple[str, str], int] = {
    # ND1-H, NE2 unprotonated
    ("HID", "ND1"): 1,
    ("HID", "NE2"): -1,
    # ND1 unprotonated, NE2-H
    ("HIE", "ND1"): 0,
    ("HIE", "NE2"): 0,
    # ND1-H, NE2-H; positively charged residue
    ("HIP", "ND1"): 1,
    ("HIP", "NE2"): 0,
}

# Names of the hydrogens that decide the formal charge of a residue
# (searched around a center atom of the same residue in the prepared PDB).
CHARGE_HYDROGEN_NAMES: dict[str, frozenset[str]] = {
    "LYS": frozenset({"HZ1", "HZ2", "HZ3"}),
    "ARG": frozenset({"HE", "HH11", "HH12", "HH21", "HH22"}),
    "HIS": frozenset({"HD1", "HE2"}),
    "ASP": frozenset({"HD2"}),
    "ASH": frozenset({"HD2"}),
    "GLU": frozenset({"HE2"}),
    "GLH": frozenset({"HE2"}),
}
CHARGE_HYDROGEN_SEARCH_RADIUS = 4.0

# Source of the protein protonation states in both paths of the protein charge step:
# "moleculekit" reads the state MoleculeKit decided from the hydrogens it put on each
# residue (by atom name); "h_geometry" is the previous heuristic that infers the state
# from where the hydrogens ended up. Switch here to compare the two.
PROTEIN_STATE_SOURCE = "moleculekit"

# value of assignment_tool in the residue log events, per state source
ASSIGNMENT_TOOL_BY_STATE_SOURCE: dict[str, str] = {
    "moleculekit": "systemPrepare",
    "h_geometry": "systemPrepare+kdtree",
}

# Name of the hydrogen on a protonated C-terminal carboxyl group (pdb2pqr: HO,
# MoleculeKit custom residues: HXT)
C_TERMINAL_ACID_HYDROGEN_NAMES = frozenset({"HO", "HXT"})

# Nucleotides whose phosphates are charged by the phosphate rule (atom names of the
# source structure; MoleculeKit renames them and gives them no charges)
NUCLEOTIDE_RESIDUE_NAMES = frozenset({"DA", "DC", "DG", "DT", "DU", "A", "C", "G", "U", "DI", "I"})
# pKa2 of a 5'-terminal phosphate monoester: dianion at pH >= this value
PHOSPHATE_MONOESTER_PKA2 = 6.5
# largest P - O3'(previous residue) distance of a phosphodiester link (Å)
MAX_PHOSPHODIESTER_LINK_DISTANCE = 2.0

# Random seed of the dynamics PDBFixer runs when atoms it added are too close
# together; fixed, so that the added atoms (and the whole result) are
# reproducible. Not 0: OpenMM chooses a random seed for 0.
PDBFIXER_SEED = 1

from biotite.structure.io import pdbx as biotite_mmCIF
from biotite.structure.io import load_structure, save_structure

from pdbfixer import PDBFixer

from openmm import unit
from openmm.app import PDBxFile
from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.hydride_services import build_short_chain_id_map
from hydra_workflow.services.pdb_alignment import align_biopython_pdb_records
from hydra_workflow.services.input_normalization import INPUT_SUFFIXES
from hydra_workflow.services.internal_format import pdb_to_internal_cif
from hydra_workflow.services.histidine_optimisation import (
    OPTIMISED_STRUCTURE_FILENAME,
    apply_optimised_histidine_states,
)
from hydra_workflow.services.system_prepare_chunks import (
    Chunk,
    plan_chunks,
    run_chunked_system_prepare,
    write_prepared_molecule,
)
from hydra_workflow.services.residue_names import (
    rename_heavy_water_for_system_prepare,
    standard_residue_name,
)
from hydra_workflow.services.pdbfixer_helpers import (
    drop_oxt_of_linked_residues,
    fix_added_oxt_geometry,
    residues_with_missing_oxt,
    restore_author_chain_ids,
    write_first_model_cif,
)
from hydra_workflow.services.input_metadata import (
    RESIDUE_MAP_VERSION,
    build_residue_map,
    disulfides_path,
    internal_residue_ids,
    load_disulfides,
    load_residue_lookup,
    normalize_ins_code,
    residue_map_path,
    write_residue_map,
)


def _openmm_residue_fields(residue: Any) -> dict[str, object]:
    """Log data of an OpenMM residue. PDBFixer runs before renumbering, so the
    identity is the original one."""

    return original_residue_fields(
        residue.name, residue.chain.id, residue.id, (residue.insertionCode or "").strip()
    )


def _log_pdbfixer_additions(fixer: Any) -> None:
    """One WARNING per residue that addMissingAtoms will add heavy or terminal atoms to"""

    added: dict[Any, list[str]] = {}
    for residue, atoms in fixer.missingAtoms.items():
        added.setdefault(residue, []).extend(atom.name for atom in atoms)
    for residue, atom_names in fixer.missingTerminals.items():
        added.setdefault(residue, []).extend(atom_names)
    for residue, atom_names in added.items():
        logger.add_warning(
            f"Atom(s) {' '.join(atom_names)} were added by PDBFixer.",
            **_openmm_residue_fields(residue),
        )


def _log_duplicate_atoms(fixer: Any) -> None:
    """One WARNING per residue with duplicate atom names; the Biopython re-save of the
    mmCIF keeps only the first (same for PDB and CIF inputs, issue #8)"""

    for residue in fixer.topology.residues():
        names = [atom.name for atom in residue.atoms()]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            logger.add_warning(
                f"Duplicate atom(s) {' '.join(duplicates)} were removed, the first one is kept.",
                **_openmm_residue_fields(residue),
            )


def _log_charge_conflict(
    residue_name: str, chain_id: str, residue_id: int, partial_charge_sum: float, formal_charge: int
) -> None:
    """WARNING when the residue formal charge differs from its rounded MoleculeKit partial charge sum"""

    if np.isnan(partial_charge_sum) or formal_charge == int(round(partial_charge_sum)):
        return
    logger.add_warning(
        f"Formal charge {formal_charge} differs from the MoleculeKit partial charge sum {partial_charge_sum:.2f}",
        residue_name=residue_name,
        chain_id=chain_id,
        residue_id=residue_id,
    )


def moleculekit_state_atom_charges(
    resname: str, atom_names: set[str], declared_disulfide: bool = False
) -> dict[str, int]:
    """
    Formal charges of one residue prepared by MoleculeKit, read from its residue
    name and the names of the hydrogens MoleculeKit put on it (no distances).
    Returns {atom_name: formal charge}; atoms not listed are 0.
    declared_disulfide: the input declares a disulfide bond of this residue.
    """

    charges: dict[str, int] = {}

    # termini
    if {"N", "CA"} <= atom_names:
        if resname == "PRO":
            n_terminal = {"H2", "H3"} <= atom_names and not {"H", "H1"} & atom_names
        else:
            n_terminal = {"H1", "H2", "H3"} <= atom_names
        if n_terminal:
            charges["N"] = 1
    if "OXT" in atom_names and not C_TERMINAL_ACID_HYDROGEN_NAMES & atom_names:
        charges["OXT"] = -1

    # side chains
    if resname in {"LYS", "LYN"}:
        if "NZ" in atom_names and {"HZ1", "HZ2", "HZ3"} <= atom_names:
            charges["NZ"] = 1
    elif resname in {"ARG", "AR0"}:
        if "NH2" in atom_names and {"HE", "HH11", "HH12", "HH21", "HH22"} <= atom_names:
            charges["NH2"] = 1
    elif resname in {"ASP", "ASH"}:
        if "OD2" in atom_names and not {"HD1", "HD2"} & atom_names:
            charges["OD2"] = -1
    elif resname in {"GLU", "GLH"}:
        if "OE2" in atom_names and not {"HE1", "HE2"} & atom_names:
            charges["OE2"] = -1
    elif resname in {"CYS", "CYM"}:
        # CYX (disulfide) and input-declared disulfides stay neutral
        if "SG" in atom_names and "HG" not in atom_names and not declared_disulfide:
            charges["SG"] = -1
    elif resname in {"TYR", "TYM"}:
        # MoleculeKit keeps the name TYR for a deprotonated Tyr
        if "OH" in atom_names and "HH" not in atom_names:
            charges["OH"] = -1
    elif resname in {"HIS", "HID", "HIE", "HIP"}:
        has_hd1 = "HD1" in atom_names
        has_he2 = "HE2" in atom_names
        variant = "HIP" if has_hd1 and has_he2 else "HID" if has_hd1 else "HIE" if has_he2 else None
        if variant is not None:
            for atom_name in ("ND1", "NE2"):
                charges[atom_name] = HISTIDINE_VARIANT_ATOM_CHARGES[(variant, atom_name)]

    return charges


def nucleic_acid_phosphate_charges(
    chain_ids: Any,
    residue_ids: Any,
    residue_names: Any,
    atom_names: Any,
    coords: np.ndarray,
    ligand_mask: np.ndarray,
    pH: float,
) -> dict[int, tuple[int, str]]:
    """
    Formal charges of nucleic-acid phosphates of the source structure (original atom
    names), independent of MoleculeKit. Returns {atom index: (formal charge, rule)}.

    Phosphodiester (P, OP1, OP2, no OP3, P linked to the O3' of the previous residue of
    the chain): OP2 -1. 5'-terminal phosphate (OP3 present): OP2 -1 and OP3 -1 at
    pH >= PHOSPHATE_MONOESTER_PKA2. The CCD has P=OP1, so OP2/OP3 carry the charge.
    Ligand-masked atoms are skipped.
    """

    residues: list[tuple[tuple[str, int], str, dict[str, int]]] = []
    for index, (chain_id, residue_id, residue_name, atom_name) in enumerate(
        zip(chain_ids, residue_ids, residue_names, atom_names)
    ):
        key = (str(chain_id).strip(), int(residue_id))
        if not residues or residues[-1][0] != key:
            residues.append((key, str(residue_name).strip().upper(), {}))
        residues[-1][2].setdefault(str(atom_name).strip().upper(), index)

    charges: dict[int, tuple[int, str]] = {}
    previous_by_chain: dict[str, dict[str, int]] = {}
    for (chain_id, residue_id), residue_name, atoms in residues:
        previous = previous_by_chain.get(chain_id)
        previous_by_chain[chain_id] = atoms
        if residue_name not in NUCLEOTIDE_RESIDUE_NAMES or not {"P", "OP1", "OP2"} <= atoms.keys():
            continue

        if "OP3" in atoms:
            charged = [("OP2", -1)]
            if pH >= PHOSPHATE_MONOESTER_PKA2:
                charged.append(("OP3", -1))
            rule = "phosphate_5prime"
        else:
            # the previous residue may be any residue, e.g. a modified nucleotide
            o3_index = previous.get("O3'") if previous else None
            linked = o3_index is not None and float(
                np.linalg.norm(coords[atoms["P"]] - coords[o3_index])
            ) <= MAX_PHOSPHODIESTER_LINK_DISTANCE
            if not linked:
                logger.add_warning(
                    "Phosphate without OP3 is not linked to the O3' of the previous residue; left neutral",
                    residue_name=residue_name,
                    chain_id=chain_id,
                    residue_id=residue_id,
                )
                continue
            charged = [("OP2", -1)]
            rule = "phosphodiester"

        for atom_name, charge in charged:
            index = atoms[atom_name]
            if not ligand_mask[index]:
                charges[index] = (charge, rule)

    return charges


class ProteinService:
    """
    Service responsible for loading and adding hydrogens to proteins using moleculekit.
    """

    def __init__(self, output_dir: str = "./results") -> None:
        self.output_dir = Path(output_dir)
        self.prepared_structure_path: str | None = None
        # systemPrepare result with opt=True (issue #12), set by assign_formal_charges_to_protein
        self.optimised_structure_path: str | None = None
        # chain chunks of the last chunked systemPrepare run (issue #8), None on the whole-structure path
        self.system_prepare_chunks: list[Chunk] | None = None

    def __ensure_dir(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)

    def __normalize_name(self, value: Any) -> str:
        """Return a normalized structure name for case-insensitive comparisons."""
        return str(value).strip().upper()

    def __atom_charge_key_from_biopython_atom(self, atom: Any) -> tuple[str, int, str, str]:
        residue = atom.get_parent()
        chain = residue.get_parent()
        return (
            str(chain.id),
            int(residue.id[1]),
            str(residue.resname),
            str(atom.name),
        )

    def __atom_charge_key_from_moleculekit(self, mol: Molecule, index: int) -> tuple[str, int, str, str]:
        return (
            str(mol.chain[index]),
            int(mol.resid[index]),
            str(mol.resname[index]),
            str(mol.name[index]),
        )

    def __atom_identity_key(self, chain: str, resid: int, atom_name: str) -> tuple[str, int, str]:
        return (
            str(chain).strip(),
            int(resid),
            self.__normalize_name(atom_name),
        )

    def __build_moleculekit_atom_lookup(
        self,
        mol: Molecule,
        chain_id_map: dict[str, str] | None = None,
    ) -> dict[tuple[str, int, str], dict[str, object]]:
        """
        Build a stable atom lookup from a MoleculeKit molecule keyed by
        chain/residue/atom name.

        Hydrogens added by systemPrepare are naturally included, but they do
        not shift the mapping for the original heavy atoms because we match on
        atom identity rather than atom position.

        Optional chain_id_map translates chain ids of the molecule back to original ones.
        """
        chain_id_map = chain_id_map or {}
        lookup: dict[tuple[str, int, str], dict[str, object]] = {}

        for i in range(mol.numAtoms):
            chain = str(mol.chain[i])
            chain = chain_id_map.get(chain.strip(), chain)

            key = self.__atom_identity_key(
                chain=chain,
                resid=int(mol.resid[i]),
                atom_name=str(mol.name[i]),
            )

            # keep the first atom for a duplicate key
            lookup.setdefault(key, {
                "atom_index": i,
                "chain": chain,
                "resid": int(mol.resid[i]),
                "resname": str(mol.resname[i]),
                "atom_name": str(mol.name[i]),
            })

        return lookup

    def pdb_or_mmcif(self, structure_path: str) -> str:
        """Return "pdb" or "cif" based on the file suffix (.pdb, .cif or .mmcif, any case)."""

        logger.add("Detecting input structure format")

        normalized_suffix = INPUT_SUFFIXES.get(Path(structure_path).suffix.lower())
        suffix = normalized_suffix[1:] if normalized_suffix else None
        
        if suffix is None:
            logger.add(
                "Unsupported input file suffix",
                level="ERROR",
                path=structure_path,
                suffix=str(Path(structure_path).suffix)
            )
            raise RuntimeError("Input file should be a .pdb, .cif or .mmcif file!")
        
        logger.add("Input structure format detected", suffix=suffix)

        return suffix

    def normalize_residue_ids_with_biotite(
        self,
        structure_path: str,
        suffix: str,
        original_residues: list[dict[str, Any]] | None = None,
        input_format: str | None = None,
    ) -> str:
        """
        Rewrite the input structure with unique internal residue IDs.

        Residues are numbered 1..n per chain_id in file order, never restarting
        within a chain_id, and insertion codes are cleared, so the internal key
        (chain_id, res_id) is unique. This is done at the start of the workflow
        so all later steps use a stable, collision-free residue numbering.

        original_residues (from input_metadata.capture_input_residues) are
        joined to the internal residues and saved as
        input_metadata/residue_map.json; the OutputFinalizer restores the
        original numbering from it. If normalisation fails, an identity map of
        the unchanged file is saved instead.

        It returns file with same suffix, so PDB -> PDB and CIF -> CIF.
        input_format: format of the run's input, recorded in residue_map.json
        (default: suffix); a PDB input reaches this step as the internal mmCIF.
        """

        logger.add("Normalizing residue IDs with Biotite")
        input_format = input_format or suffix

        source_path = Path(structure_path)
        normalized_dir = self.output_dir / "normalized_input"
        normalized_dir.mkdir(parents=True, exist_ok=True)
        normalized_path = normalized_dir / (
            f"{source_path.stem}_continuous_res_ids.{suffix}"
        )

        try:
            # cif is read via CIFFile so non-standard atom_site fields survive the rewrite
            if suffix == "cif":
                source_cif = biotite_mmCIF.CIFFile.read(str(source_path))
                atom_site = source_cif.block["atom_site"]

                standard_fields = {
                    "group_PDB",
                    "type_symbol",
                    "label_atom_id",
                    "label_alt_id",
                    "label_comp_id",
                    "label_asym_id",
                    "label_seq_id",
                    "pdbx_PDB_ins_code",
                    "auth_seq_id",
                    "auth_comp_id",
                    "auth_asym_id",
                    "auth_atom_id",
                    "Cartn_x",
                    "Cartn_y",
                    "Cartn_z",
                    "pdbx_PDB_model_num",
                }
                optional_fields = {
                    "id": "atom_id",
                    "B_iso_or_equiv": "b_factor",
                    "occupancy": "occupancy",
                    "pdbx_formal_charge": "charge",
                }
                # fields that are neither standard nor optional
                custom_fields = [
                    field
                    for field in atom_site.keys()
                    if field not in standard_fields
                    and field not in optional_fields
                    and field != "label_entity_id"
                ]
                extra_fields = list(optional_fields.values())

                if "label_entity_id" in atom_site:
                    extra_fields.append("label_entity_id")

                extra_fields.extend(custom_fields)

                structure = biotite_mmCIF.get_structure(
                    source_cif,
                    use_author_fields=True,
                    extra_fields=extra_fields,
                )
            else:
                structure = load_structure(str(source_path))

            discontinuities_before = check_res_id_continuity(structure)

            # unique internal numbering; the map joins it to the original identity
            first_model = structure[0] if isinstance(structure, AtomArrayStack) else structure
            internal_ids = internal_residue_ids(first_model)
            residue_map = build_residue_map(
                first_model, internal_ids, original_residues, input_format
            )
            structure.set_annotation("res_id", internal_ids)
            structure.set_annotation(
                "ins_code", np.full(structure.array_length(), "", dtype="<U1")
            )

            if suffix == "cif":
                biotite_mmCIF.set_structure(
                    source_cif,
                    structure,
                    extra_fields=custom_fields,
                )
                source_cif.write(str(normalized_path))
            else:
                save_structure(str(normalized_path), structure)

            write_residue_map(self.output_dir, residue_map)

            discontinuities_after = check_res_id_continuity(structure)

            if len(discontinuities_after) > 0:
                logger.add_warning(
                    "Residue-ID discontinuities remain after Biotite normalization",
                    discontinuity_atom_indices=[
                        int(index) for index in discontinuities_after
                    ],
                )

            logger.add(
                "Input structure normalized with Biotite",
                input_path=str(source_path),
                normalized_path=str(normalized_path),
                discontinuities_before=len(discontinuities_before),
                discontinuities_after=len(discontinuities_after),
            )

            return str(normalized_path)
        except Exception as exc:
            logger.add_exception(
                exc,
                message=(
                    "Biotite residue-id normalization failed; "
                    "continuing with the original input file"
                ),
            )
            self.__write_identity_residue_map(source_path, input_format, original_residues)
            return str(source_path)

    def __write_identity_residue_map(
        self,
        structure_path: Path,
        suffix: str,
        original_residues: list[dict[str, Any]] | None,
    ) -> None:
        """residue_map.json for a file whose residues keep their numbering, so
        the OutputFinalizer still has a consistent map."""

        try:
            structure = load_structure(str(structure_path), model=1)
            residue_map = build_residue_map(structure, None, original_residues, suffix)
        except Exception as exc:
            logger.add_exception(
                exc, message="Failed to build the identity residue map; saving an empty map"
            )
            residue_map = {
                "version": RESIDUE_MAP_VERSION,
                "input_format": suffix,
                "residues": [],
            }
        write_residue_map(self.output_dir, residue_map)

    def __prepare_cif_single_model_for_pdbfixer(self, protein: str, res_dir: str) -> str:
        """
        Convert an mmCIF input to a single-model mmCIF that PDBFixer can parse reliably.

        Some structures contain multiple models with atom ordering that differs between
        models. OpenMM's mmCIF reader rejects those files before PDBFixer can do any
        fixing. Biotite can read the file so we extract model 1 and
        write it to a dedicated file.
        """

        source_path = Path(protein)
        prepared_path = Path(res_dir) / f"{source_path.stem}_model_1_for_pdbfixer.cif"

        # Previous approach, kept for an easy revert (biotite merges protein, ligands
        # and waters into one chain, so PDBFixer misses C-terminal OXT):
        # structure = load_structure(str(source_path), model=1)
        # save_structure(str(prepared_path), structure)
        write_first_model_cif(str(source_path), str(prepared_path))

        logger.add(
            "Prepared single-model mmCIF for PDBFixer",
            source_path=str(source_path),
            prepared_path=str(prepared_path),
        )

        return str(prepared_path)

    def __drop_oxt_of_linked_residues(self, fixer: PDBFixer) -> None:
        """Do not let PDBFixer add OXT to residues whose C is bonded to another residue."""

        for residue in drop_oxt_of_linked_residues(fixer):
            logger.add(
                "OXT not added: C atom is linked to another residue",
                **_openmm_residue_fields(residue),
            )

    def __fix_added_oxt_geometry(self, fixer: PDBFixer, residue_indices: set[int]) -> None:
        """Re-place OXT atoms added by PDBFixer with carboxylate geometry and log them."""

        for residue in fix_added_oxt_geometry(fixer, residue_indices):
            logger.add(
                "OXT added by PDBFixer re-placed with carboxylate geometry",
                **_openmm_residue_fields(residue),
            )

    def __find_unmarked_c_termini(self, fixer: PDBFixer) -> list[Any]:
        """
        Return C-terminal amino acids that miss OXT but are not in fixer.missingTerminals.

        PDBFixer adds OXT only to the last residue of a topology chain. The single-model
        mmCIF written for PDBFixer keeps ligands and waters in the chain of their author
        chain ID, so the last amino acid of a chain is usually not the last residue.
        A residue is a C-terminus when the next residue of its chain is not an amino acid
        and no atom of another residue lies within 2 Å of its C atom (a cap or covalent link).
        """

        backbone = {"C", "O", "CA"}
        amino_acids = {
            name for name, template in fixer.templates.items()
            if backbone <= {atom.name for atom in template.topology.atoms()}
        }
        positions = np.array(fixer.positions.value_in_unit(unit.nanometer))

        c_termini = []
        for chain in fixer.topology.chains():
            residues = list(chain.residues())
            for residue, next_residue in zip(residues, residues[1:] + [None]):
                if residue.name not in amino_acids or residue in fixer.missingTerminals:
                    continue
                if next_residue is not None and next_residue.name in amino_acids:
                    continue
                atoms = {atom.name: atom for atom in residue.atoms()}
                if "OXT" in atoms or not backbone <= atoms.keys():
                    continue
                distances = np.linalg.norm(positions - positions[atoms["C"].index], axis=1)
                distances[[atom.index for atom in residue.atoms()]] = np.inf
                if distances.min() < 0.2:
                    continue
                c_termini.append(residue)
        return c_termini

    def __count_biopython_atoms(self, structure: Any) -> int:
        return sum(1 for _ in structure.get_atoms())

    def __count_biotite_atoms(self, structure: Any) -> int:
        if hasattr(structure, "array_length"):
            return int(structure.array_length())
        return int(len(structure))

    def __save_with_biopython(
        self,
        source_path: str,
        destination_path: str,
        suffix: str,
    ) -> str:
        """Re-save the structure with Biopython; warn if the atom count changes."""

        source = Path(source_path)
        destination = Path(destination_path)

        if suffix == "pdb":
            parser = PDBParser(QUIET=True)
            io = PDBIO()
        else:
            parser = MMCIFParser(QUIET=True)
            io = MMCIFIO()

        structure = parser.get_structure("structure", str(source))

        source_atom_count = self.__count_biopython_atoms(structure)

        io.set_structure(structure)
        io.save(str(destination))

        # PDBIO shifts the element column; realign so two-letter elements (e.g. SE) parse
        if suffix == "pdb":
            align_biopython_pdb_records(destination)

        saved_structure = parser.get_structure("structure_saved", str(destination))
        saved_atom_count = self.__count_biopython_atoms(saved_structure)

        if source_atom_count != saved_atom_count:
            logger.add_warning(
                "Atom count changed after saving with Biopython",
                source_path=str(source),
                destination_path=str(destination),
                source_atom_count=source_atom_count,
                destination_atom_count=saved_atom_count,
            )

        logger.add(
            "Saved intermediate structure with Biopython",
            source_path=str(source),
            destination_path=str(destination),
            source_atom_count=source_atom_count,
            destination_atom_count=saved_atom_count,
        )
        return str(destination)

    def __save_with_biotite(
        self,
        source_path: str,
        destination_path: str,
        suffix: str,
        metadata_source_path: str | None = None,
    ) -> str:
        """Re-save the structure with Biotite; warn if the atom count changes."""

        source = Path(source_path)
        destination = Path(destination_path)

        if suffix == "cif":
            # extra atom_site fields to keep
            atom_site_fields = [
                "atom_id",
                "b_factor",
                "occupancy",
                "charge",
            ]

            source_cif = biotite_mmCIF.CIFFile.read(str(source))
            structure = biotite_mmCIF.get_structure(
                source_cif,
                model=1,
                use_author_fields=True,
                extra_fields=atom_site_fields,
            )

            source_atom_count = self.__count_biotite_atoms(structure)

            # keep the non-atom_site metadata of the source file
            target_path = source
            target_cif = biotite_mmCIF.CIFFile.read(str(target_path))
            biotite_mmCIF.set_structure(target_cif, structure)
            target_cif.write(str(destination))

            saved_cif = biotite_mmCIF.CIFFile.read(str(destination))
            saved_structure = biotite_mmCIF.get_structure(
                saved_cif,
                model=1,
                use_author_fields=True,
                extra_fields=atom_site_fields,
            )
            saved_atom_count = self.__count_biotite_atoms(saved_structure)

            if source_atom_count != saved_atom_count:
                logger.add_warning(
                    "Atom count changed after saving with Biotite",
                    source_path=str(source),
                    destination_path=str(destination),
                    source_atom_count=source_atom_count,
                    destination_atom_count=saved_atom_count,
                )

            logger.add(
                "Saved intermediate structure with Biotite",
                source_path=str(source),
                destination_path=str(destination),
                metadata_source_path=str(target_path),
                source_atom_count=source_atom_count,
                destination_atom_count=saved_atom_count,
            )
            return str(destination)

        structure = load_structure(str(source))

        source_atom_count = self.__count_biotite_atoms(structure)

        save_structure(str(destination), structure)

        saved_structure = load_structure(str(destination))
        saved_atom_count = self.__count_biotite_atoms(saved_structure)

        if source_atom_count != saved_atom_count:
            logger.add_warning(
                "Atom count changed after saving with Biotite",
                source_path=str(source),
                destination_path=str(destination),
                source_atom_count=source_atom_count,
                destination_atom_count=saved_atom_count,
            )

        logger.add(
            "Saved intermediate structure with Biotite",
            source_path=str(source),
            destination_path=str(destination),
            source_atom_count=source_atom_count,
            destination_atom_count=saved_atom_count,
        )
        return str(destination)

    def __process_with_biopython_and_biotite(
        self,
        source_path: str,
        biopython_destination_path: str,
        biotite_destination_path: str,
        suffix: str,
        metadata_source_path: str | None = None,
    ) -> str:
        """
        Save a structure with Biopython and then with Biotite.
        """

        biopython_saved_path = self.__save_with_biopython(
            source_path=source_path,
            destination_path=biopython_destination_path,
            suffix=suffix,
        )

        return self.__save_with_biotite(
            source_path=biopython_saved_path,
            destination_path=biotite_destination_path,
            suffix=suffix,
            metadata_source_path=metadata_source_path,
        )

    def __build_formal_charge_lookup_from_pdb(
        self,
        pdb_path: str,
        chain_id_map: dict[str, str] | None = None,
    ) -> dict[tuple[str, int, str, str], int]:
        """
        Build atom-level formal charge lookup from a prepared PDB file.
        Optional chain_id_map translates chain ids of the PDB file back to original ones.
        Returns:
            {
                (chain_id, resid, resname, atom_name): formal_charge
            }
        """

        chain_id_map = chain_id_map or {}
        parser = PDBParser(QUIET=True)

        structure = parser.get_structure("protein", str(pdb_path))

        atoms = list(structure.get_atoms())

        kdtree = NeighborSearch(atoms)

        formal_charge_lookup: dict[tuple[str, int, str, str], int] = {}

        def count_named_hydrogens(residue: Any, center_atom: Any, resname: str) -> int:
            """Count hydrogens of the residue near center_atom whose names decide its charge."""
            
            names = CHARGE_HYDROGEN_NAMES[resname]
            return sum(
                1
                for near_atom in kdtree.search(center_atom.coord, CHARGE_HYDROGEN_SEARCH_RADIUS, level="A")
                if near_atom.get_parent() == residue and self.__normalize_name(near_atom.get_id()) in names
            )

        for atom in atoms:
            residue = atom.get_parent()
            chain = residue.get_parent()

            resid = int(residue.id[1])
            chain_id = chain_id_map.get(str(chain.id), str(chain.id))
            atom_name = self.__normalize_name(atom.name)
            resname = self.__normalize_name(residue.resname)

            atom_key = (chain_id, resid, resname, atom_name)
            formal_charge_lookup[atom_key] = 0

            if atom_name == "N":
                near_atoms = [
                    near_atom for near_atom in kdtree.search(atom.coord, 1.75, level="A")
                    if near_atom.get_parent() == residue
                ]
                if len(near_atoms) == 5:
                    formal_charge_lookup[atom_key] = 1

            elif atom_name == "OXT":
                near_atoms = [
                    near_atom for near_atom in kdtree.search(atom.coord, 1.3, level="A")
                    if near_atom.element == "H"
                ]
                if len(near_atoms) == 0:
                    formal_charge_lookup[atom_key] = -1

            elif atom_name == "NZ" and resname == "LYS":
                if count_named_hydrogens(residue, atom, resname) == 3:
                    formal_charge_lookup[atom_key] = 1

            elif atom_name == "NH2" and resname == "ARG":
                if count_named_hydrogens(residue, residue["CZ"], resname) == 5:
                    formal_charge_lookup[atom_key] = 1

            # explicit histidine tautomers (HID/HIE/HIP)
            elif (resname, atom_name) in HISTIDINE_VARIANT_ATOM_CHARGES:
                formal_charge_lookup[atom_key] = HISTIDINE_VARIANT_ATOM_CHARGES[
                    (resname, atom_name)
                ]

            # plain HIS
            elif atom_name == "ND1" and resname == "HIS":
                if count_named_hydrogens(residue, residue["CE1"], resname) == 2:
                    formal_charge_lookup[atom_key] = 1

            elif atom_name == "OD2" and resname in {"ASP", "ASH"}:
                if count_named_hydrogens(residue, atom, resname) == 0:
                    formal_charge_lookup[atom_key] = -1

            elif atom_name == "OE2" and resname in {"GLU", "GLH"}:
                if count_named_hydrogens(residue, atom, resname) == 0:
                    formal_charge_lookup[atom_key] = -1

        return formal_charge_lookup

    def __build_formal_charge_lookup_from_moleculekit_states(
        self,
        pdb_path: str,
        chain_id_map: dict[str, str] | None = None,
        disulfide_residues: frozenset[tuple[str, int]] = frozenset(),
    ) -> dict[tuple[str, int, str, str], int]:
        """
        Build atom-level formal charge lookup from a prepared PDB file with the
        protonation states MoleculeKit decided: per residue, from the residue name and
        the hydrogens of that same residue, by atom name (moleculekit_state_atom_charges).
        Same keys as __build_formal_charge_lookup_from_pdb.
        disulfide_residues: (chain_id, resid) of residues with an input-declared disulfide.
        """

        chain_id_map = chain_id_map or {}
        structure = PDBParser(QUIET=True).get_structure("protein", str(pdb_path))

        formal_charge_lookup: dict[tuple[str, int, str, str], int] = {}
        for residue in structure.get_residues():
            chain = residue.get_parent()
            chain_id = chain_id_map.get(str(chain.id), str(chain.id))
            resid = int(residue.id[1])
            resname = self.__normalize_name(residue.resname)
            atom_names = [self.__normalize_name(atom.name) for atom in residue.get_atoms()]

            charges = moleculekit_state_atom_charges(
                resname, set(atom_names), (chain_id, resid) in disulfide_residues
            )
            for atom_name in atom_names:
                formal_charge_lookup[(chain_id, resid, resname, atom_name)] = charges.get(atom_name, 0)

        return formal_charge_lookup

    def __build_formal_charge_lookup_from_molecule(
        self,
        mol: Molecule,
        disulfide_residues: frozenset[tuple[str, int]] = frozenset(),
    ) -> dict[tuple[str, int, str, str], int]:
        """
        __build_formal_charge_lookup_from_moleculekit_states for a prepared molecule in
        memory (the merged chunks of the chunked path, whose chain IDs do not fit a PDB
        file): the same per-residue rule, residues grouped by (chain, resid, insertion).
        """

        if PROTEIN_STATE_SOURCE != "moleculekit":
            raise ValueError(
                f"PROTEIN_STATE_SOURCE {PROTEIN_STATE_SOURCE!r} is not supported on the chunked path"
            )

        residues: dict[tuple[str, int, str], tuple[str, list[str]]] = {}
        for i in range(mol.numAtoms):
            key = (str(mol.chain[i]).strip(), int(mol.resid[i]), str(mol.insertion[i]).strip())
            entry = residues.setdefault(key, (self.__normalize_name(mol.resname[i]), []))
            entry[1].append(self.__normalize_name(mol.name[i]))

        formal_charge_lookup: dict[tuple[str, int, str, str], int] = {}
        for (chain_id, resid, _), (resname, atom_names) in residues.items():
            charges = moleculekit_state_atom_charges(
                resname, set(atom_names), (chain_id, resid) in disulfide_residues
            )
            for atom_name in atom_names:
                formal_charge_lookup[(chain_id, resid, resname, atom_name)] = charges.get(atom_name, 0)

        return formal_charge_lookup

    def __build_formal_charge_lookup(
        self,
        pdb_path: str,
        chain_id_map: dict[str, str] | None = None,
        disulfide_residues: frozenset[tuple[str, int]] = frozenset(),
    ) -> dict[tuple[str, int, str, str], int]:
        """Atom-level formal charge lookup from the state source PROTEIN_STATE_SOURCE."""

        if PROTEIN_STATE_SOURCE == "h_geometry":
            return self.__build_formal_charge_lookup_from_pdb(pdb_path, chain_id_map=chain_id_map)
        if PROTEIN_STATE_SOURCE == "moleculekit":
            return self.__build_formal_charge_lookup_from_moleculekit_states(
                pdb_path, chain_id_map=chain_id_map, disulfide_residues=disulfide_residues
            )
        raise ValueError(f"Unknown PROTEIN_STATE_SOURCE {PROTEIN_STATE_SOURCE!r}")

    def __declared_disulfide_residue_keys(
        self, chain_id_map_path: str | None = None
    ) -> frozenset[tuple[str, int]]:
        """
        (chain_id, resid) of the protein step's structure for residues with a disulfide
        bond declared by the input (input_metadata/disulfides.json). chain_id_map_path:
        chain_id_map.json of a CIF input written as a PDB intermediate.
        """

        declared = load_disulfides(disulfides_path(self.output_dir))
        if not declared:
            return frozenset()

        residue_lookup = load_residue_lookup(residue_map_path(self.output_dir))
        internal_by_original: dict[tuple[str, int, str], tuple[str, int]] = {}
        for (chain_id, res_id, ins_code), original in (residue_lookup or {}).items():
            if not original:
                continue
            original_key = (
                str(original.get("auth_asym_id", chain_id)),
                int(original.get("auth_seq_id", res_id)),
                normalize_ins_code(original.get("pdbx_PDB_ins_code", "")),
            )
            internal_by_original.setdefault(original_key, (chain_id, int(res_id)))

        original_to_short: dict[str, str] = {}
        if chain_id_map_path and Path(chain_id_map_path).is_file():
            with open(chain_id_map_path, "r", encoding="utf-8") as fh:
                original_to_short = json.load(fh).get("original_to_short", {}) or {}

        keys = set()
        for pair in declared:
            for identity in pair:
                if residue_lookup is None:
                    # no residue map: the residues keep their input numbering
                    internal = (identity[0], identity[1])
                else:
                    internal = internal_by_original.get(identity)
                    if internal is None:
                        continue
                chain_id, res_id = internal
                keys.add((original_to_short.get(chain_id, chain_id), int(res_id)))
        return frozenset(keys)

    def __sum_residue_formal_charges(
        self,
        atom_lookup: dict[tuple[str, int, str, str], int],
    ) -> tuple[
        dict[tuple[str, int], int],
        dict[tuple[str, int], list[dict[str, object]]],
    ]:
        """
        Convert atom-level formal charges to residue-level sums and atom details.
        """

        residue_sums = {}
        atoms_by_residue = {}

        for (chain, resid, resname, atom_name), formal_charge in atom_lookup.items():
            reskey = (str(chain), int(resid))

            if reskey not in residue_sums:
                residue_sums[reskey] = 0
            
            residue_sums[reskey] += int(formal_charge)

            if reskey not in atoms_by_residue:
                atoms_by_residue[reskey] = []

            atoms_by_residue[reskey].append({
                "chain": str(chain),
                "resid": int(resid),
                "resname": str(resname),
                "atom_name": str(atom_name),
                "kdtree_formal_charge": int(formal_charge),
            })

        return residue_sums, atoms_by_residue

    def __build_partial_charge_summary_from_prepared_molecule(
        self,
        prepared_mol: Molecule,
    ) -> tuple[
        dict[tuple[str, int], dict[str, object]],
        dict[tuple[str, int], list[dict[str, object]]],
    ]:
        """
        Summarize partial charges per residue and store atom-level partial charge details.
        """
        residues_partial = {}
        residue_atoms_partial = {}

        for i in range(prepared_mol.numAtoms):
            if str(prepared_mol.resname[i]) == "WAT":
                continue

            chain = str(prepared_mol.chain[i])
            resid = int(prepared_mol.resid[i])
            resname = str(prepared_mol.resname[i])
            reskey = (chain, resid)

            q = prepared_mol.charge[i]
            if q is None or np.isnan(q):
                continue
            q = float(q)

            if reskey not in residues_partial:
                residues_partial[reskey] = {
                    "partial_charge_sum": 0.0,
                    "residue_name": resname,
                    "chain": chain,
                    "resid": resid,
                }

            residues_partial[reskey]["partial_charge_sum"] += q

            if reskey not in residue_atoms_partial:
                residue_atoms_partial[reskey] = []

            residue_atoms_partial[reskey].append({
                "prepared_atom_index": i,
                "atom_name": str(prepared_mol.name[i]),
                "partial_charge": q,
            })

        return residues_partial, residue_atoms_partial

    def __build_fully_hydride_masked_residue_keys(
        self,
        chain_ids: Any,
        residue_ids: Any,
        element_symbols: Any,
        hydride_mask: np.ndarray,
    ) -> set[tuple[str, int]]:
        """Find residues whose complete heavy-atom set uses ligand charges"""
        
        residue_state: dict[tuple[str, int], list[int]] = {}

        for chain_id, residue_id, element, is_masked in zip(
            chain_ids,
            residue_ids,
            element_symbols,
            np.asarray(hydride_mask, dtype=bool),
        ):
            if str(element).strip().upper() == "H":
                continue

            residue_key = (str(chain_id), int(residue_id))
            total_atoms, masked_atoms = residue_state.setdefault(residue_key, [0, 0])
            total_atoms += 1
            if is_masked:
                masked_atoms += 1
            residue_state[residue_key] = [total_atoms, masked_atoms]

        return {
            residue_key
            for residue_key, (total_atoms, masked_atoms) in residue_state.items()
            if total_atoms > 0 and total_atoms == masked_atoms
        }

    def __write_json(self, path: str | Path, data: dict[str, object]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # debug audit output
    def __classify_atom_charge_rule(
        self,
        residue_name: str,
        atom_name: str,
        hydride_masked: bool = False,
    ) -> dict[str, str | None]:
        """
        Describe why an atom received its final formal charge.

        The caller passes the residue/atom names that were actually used for
        charge assignment, so this captures MoleculeKit-renamed histidine
        states when present.
        """
        resname = self.__normalize_name(residue_name)
        atom = self.__normalize_name(atom_name)

        if hydride_masked:
            return {
                "charge_source": "ligand_ccd",
                "charge_rule": "ccd_ligand_assignment",
                "histidine_mode": None,
            }

        if resname in {"HID", "HIE", "HIP"} and atom in {"ND1", "NE2"}:
            return {
                "charge_source": "protein_rule",
                "charge_rule": "histidine_variant_explicit",
                "histidine_mode": "explicit_variant",
            }

        if resname == "HIS" and atom == "ND1":
            return {
                "charge_source": "protein_rule",
                "charge_rule": "legacy_his_heuristic",
                "histidine_mode": "legacy_his_heuristic",
            }

        if resname == "LYS" and atom == "NZ":
            return {
                "charge_source": "protein_rule",
                "charge_rule": "lysine_sidechain_heuristic",
                "histidine_mode": None,
            }

        if resname == "ARG" and atom == "NH2":
            return {
                "charge_source": "protein_rule",
                "charge_rule": "arginine_sidechain_heuristic",
                "histidine_mode": None,
            }

        if resname == "ASP" and atom == "OD2":
            return {
                "charge_source": "protein_rule",
                "charge_rule": "aspartate_sidechain_heuristic",
                "histidine_mode": None,
            }

        if resname == "GLU" and atom == "OE2":
            return {
                "charge_source": "protein_rule",
                "charge_rule": "glutamate_sidechain_heuristic",
                "histidine_mode": None,
            }

        if atom == "N":
            return {
                "charge_source": "protein_rule",
                "charge_rule": "n_terminal_heuristic",
                "histidine_mode": None,
            }

        if atom == "OXT":
            return {
                "charge_source": "protein_rule",
                "charge_rule": "c_terminal_heuristic",
                "histidine_mode": None,
            }

        return {
            "charge_source": "protein_rule",
            "charge_rule": "default_zero",
            "histidine_mode": None,
        }

    # debug audit output
    def __classify_moleculekit_state_rule(
        self,
        residue_name: str,
        atom_name: str,
        formal_charge: float,
    ) -> dict[str, str | None]:
        """Describe which MoleculeKit-state rule gave an atom its formal charge."""

        resname = self.__normalize_name(residue_name)
        atom = self.__normalize_name(atom_name)

        if resname in {"HIS", "HID", "HIE", "HIP"} and atom in {"ND1", "NE2"}:
            return {
                "charge_source": "protein_rule",
                "charge_rule": "histidine_variant_explicit",
                "histidine_mode": "explicit_variant",
            }

        rule = "default_zero"
        if formal_charge != 0:
            if atom == "N":
                rule = "n_terminal_ammonium"
            elif atom == "OXT":
                rule = "c_terminal_carboxylate"
            else:
                rule = {
                    "NZ": "lysine_ammonium",
                    "NH2": "arginine_guanidinium",
                    "OD2": "aspartate_carboxylate",
                    "OE2": "glutamate_carboxylate",
                    "SG": "cysteine_thiolate",
                    "OH": "tyrosinate",
                }.get(atom, "default_zero")

        return {
            "charge_source": "protein_rule",
            "charge_rule": rule,
            "histidine_mode": None,
        }

    # debug audit output
    def __build_atom_audit_row(
        self,
        atom_index: int,
        original_chain: str,
        original_resid: int,
        original_resname: str,
        original_atom_name: str,
        prepared_chain: str | None,
        prepared_resid: int | None,
        prepared_resname: str | None,
        prepared_atom_name: str | None,
        assigned_formal_charge: float,
        hydride_masked: bool = False,
        phosphate_rule: str | None = None,
    ) -> dict[str, object]:
        if prepared_resname is None:
            prepared_resname = original_resname
        if prepared_atom_name is None:
            prepared_atom_name = original_atom_name
        if prepared_chain is None:
            prepared_chain = original_chain
        if prepared_resid is None:
            prepared_resid = original_resid

        if phosphate_rule is not None and not hydride_masked:
            rule = {
                "charge_source": "protein_rule",
                "charge_rule": phosphate_rule,
                "histidine_mode": None,
            }
        elif PROTEIN_STATE_SOURCE == "moleculekit" and not hydride_masked:
            rule = self.__classify_moleculekit_state_rule(
                residue_name=prepared_resname,
                atom_name=prepared_atom_name,
                formal_charge=assigned_formal_charge,
            )
        else:
            rule = self.__classify_atom_charge_rule(
                residue_name=prepared_resname,
                atom_name=prepared_atom_name,
                hydride_masked=hydride_masked,
            )

        return {
            "atom_index": int(atom_index),
            "original": {
                "chain": str(original_chain),
                "resid": int(original_resid),
                "resname": str(original_resname),
                "atom_name": str(original_atom_name),
            },
            "moleculekit": {
                "chain": str(prepared_chain),
                "resid": int(prepared_resid),
                "resname": str(prepared_resname),
                "atom_name": str(prepared_atom_name),
            },
            "moleculekit_changed_name": (
                self.__normalize_name(original_resname) != self.__normalize_name(prepared_resname)
                or self.__normalize_name(original_atom_name) != self.__normalize_name(prepared_atom_name)
                or str(original_chain).strip() != str(prepared_chain).strip()
                or int(original_resid) != int(prepared_resid)
            ),
            "assigned_formal_charge": float(assigned_formal_charge),
            "charge_source": rule["charge_source"],
            "charge_rule": rule["charge_rule"],
            "histidine_mode": rule["histidine_mode"],
            "hydride_masked": bool(hydride_masked),
        }

    # debug audit output
    def __write_atom_audit_json(
        self,
        res_dir: str,
        source_structure: str,
        suffix: str,
        atom_rows: list[dict[str, object]],
    ) -> None:
        summary = {
            "total_atoms": len(atom_rows),
            "histidine_variant_atoms": sum(
                1 for row in atom_rows
                if row.get("charge_rule") == "histidine_variant_explicit"
            ),
            "legacy_his_atoms": sum(
                1 for row in atom_rows
                if row.get("charge_rule") == "legacy_his_heuristic"
            ),
            "ligand_ccd_atoms": sum(
                1 for row in atom_rows
                if row.get("charge_source") == "ligand_ccd"
            ),
            "nonzero_formal_charge_atoms": sum(
                1 for row in atom_rows
                if float(row.get("assigned_formal_charge", 0.0)) != 0.0
            ),
        }

        payload = {
            "source_structure": str(source_structure),
            "suffix": str(suffix),
            "summary": summary,
            "atoms": atom_rows,
        }

        audit_path = f"{res_dir}/protein_atom_audit.json"
        self.__write_json(audit_path, payload)
        print(f"Atom audit JSON written to: {audit_path}")

    def __write_conflicts_json(
        self,
        res_dir: str,
        residues_partial: dict[tuple[str, int], dict[str, object]],
        residue_atoms_partial: dict[tuple[str, int], list[dict[str, object]]],
        kdtree_residue_sum: dict[tuple[str, int], int],
        kdtree_atoms_by_res: dict[tuple[str, int], list[dict[str, object]]],
    ) -> None:
        conflicts = {"conflicting_residues": []}

        for reskey, d in residues_partial.items():
            kd_sum = int(kdtree_residue_sum.get(reskey, 0))
            partial_sum = d.get("partial_charge_sum", None)

            if partial_sum is None or np.isnan(partial_sum):
                continue

            if kd_sum != int(round(float(partial_sum))):
                entry = {
                    "residue_name": d["residue_name"],
                    "chain": d["chain"],
                    "resid": d["resid"],
                    "partial_charge_sum": float(partial_sum),
                    "kdtree_residue_formal_charge_sum": kd_sum,
                    "prepared_atoms_partial_charges": residue_atoms_partial.get(reskey, []),
                    "kdtree_atoms_formal_charges": kdtree_atoms_by_res.get(reskey, []),
                }
                conflicts["conflicting_residues"].append(entry)

        conflicts_path = f"{res_dir}/protein_charge_conflicts.json"
        self.__write_json(conflicts_path, conflicts)
        print(f"Residue charge conflicts JSON written to: {conflicts_path}")

    def __write_residue_comparison_json(
        self,
        res_dir: str,
        residues_partial: dict[tuple[str, int], dict[str, object]],
        kdtree_residue_sum: dict[tuple[str, int], int],
    ) -> None:
        all_residue_charge_data = {"residues": []}
        all_reskeys = set(residues_partial.keys()) | set(
            kdtree_residue_sum.keys())

        for reskey in sorted(all_reskeys, key=lambda x: (str(x[0]), int(x[1]))):
            chain, resid = reskey

            partial_info = residues_partial.get(reskey, None)
            partial_sum = None
            residue_name = None

            if partial_info is not None:
                partial_sum = partial_info.get("partial_charge_sum", None)
                residue_name = partial_info.get("residue_name", None)

            kd_sum = int(kdtree_residue_sum.get(reskey, 0))

            entry = {
                "chain": str(chain),
                "resid": int(resid),
                "resname": residue_name,
                "partial_charge_sum": (
                    None if partial_sum is None or np.isnan(partial_sum)
                    else float(partial_sum)
                ),
                "kdtree_residue_formal_charge_sum": kd_sum,
            }

            all_residue_charge_data["residues"].append(entry)

        residue_compare_path = f"{res_dir}/protein_residue_charge_comparison.json"
        self.__write_json(residue_compare_path, all_residue_charge_data)
        print(
            f"Full residue comparison JSON written to: {residue_compare_path}")

    def __write_atom_debug_json_from_molecule(
        self,
        res_dir: str,
        mol: Molecule,
        formal_charges_arr: np.ndarray,
        formal_charge_lookup: dict[tuple[str, int, str, str], int],
    ) -> None:
        debug_data = {"atoms": {}}

        for i in range(mol.numAtoms):
            key = self.__atom_charge_key_from_moleculekit(mol, i)

            debug_data["atoms"][str(i)] = {
                "chain": str(mol.chain[i]),
                "residue_id": int(mol.resid[i]),
                "residue_name": str(mol.resname[i]),
                "atom_index": i,
                "atom_name": str(mol.name[i]),
                "assigned_formal_charge": float(formal_charges_arr[i]),
                "formal_charge_detected_from_prepare": key in formal_charge_lookup,
            }

        debug_path = f"{res_dir}/protein_charge_debug_full.json"
        self.__write_json(debug_path, debug_data)
        print(f"Full debug JSON written to: {debug_path}")

    def __write_atom_debug_json_from_biopython_atoms(
        self,
        res_dir: str,
        atoms: list[Any],
        formal_charges_arr: np.ndarray,
        formal_charge_lookup: dict[tuple[str, int, str, str], int],
    ) -> None:
        debug_data = {"atoms": {}}

        for i, atom in enumerate(atoms):
            chain, resid, resname, atom_name = self.__atom_charge_key_from_biopython_atom(
                atom)

            debug_data["atoms"][str(i)] = {
                "chain": chain,
                "residue_id": resid,
                "residue_name": resname,
                "atom_index": i,
                "atom_name": atom_name,
                "assigned_formal_charge": float(formal_charges_arr[i]),
                "formal_charge_detected_from_prepare": (
                    (chain, resid, resname, atom_name) in formal_charge_lookup
                ),
            }

        debug_path = f"{res_dir}/protein_charge_debug_full.json"
        self.__write_json(debug_path, debug_data)
        print(f"Full debug JSON written to: {debug_path}")

    def __assign_charges_to_pdb(
        self,
        path: str,
        hydride_mask_path: str,
        charges_path: str,
        residue_smiles: dict[str, str] | None = None,
        pH: float = 7.2,
        chain_id_map_path: str | None = None,
    ) -> np.ndarray:
        """
        Assign formal charges to a PDB structure in one systemPrepare run.
        Hydride-masked (ligand) atoms take their charges from charges_path.
        Nucleic-acid phosphates are charged by nucleic_acid_phosphate_charges.
        """

        self.prepared_structure_path = None

        res_dir = f"{self.output_dir}/formal_charges"
        self.__ensure_dir(res_dir)

        hydride_mask = np.load(hydride_mask_path)
        ligand_charges = np.load(charges_path)

        protein = Molecule(str(path))
        num_of_atoms = protein.numAtoms

        if num_of_atoms != hydride_mask.shape[0]:
            logger.add(
                "Atom count mismatch between structure and hydride_mask",
                level="ERROR",
                num_of_atoms=num_of_atoms,
                hydride_mask_len=int(hydride_mask.shape[0]),
                path=path
            )
            raise ValueError(
                "Atom count mismatch between structure and hydride_mask")

        # copy with ligand (hydride-masked) charges zeroed
        protein_cp = Molecule(str(path))
        protein_cp.charge[hydride_mask] = 0.0
        # systemPrepare knows no DOD; the copy names it HOH so it is protonated and oriented as water
        rename_heavy_water_for_system_prepare(protein_cp)

        # systemPrepare gives partial charges and protonation-state residue names
        protein_cp_prepped, _ = systemPrepare(
            protein_cp,
            return_details=True,
            verbose=False,
            # residue_smiles is not passed: it makes systemPrepare fail on some structures
            pH=pH,
            hold_nonpeptidic_bonds=False,
            ignore_ns=True # ignore non-standard residues
        )

        tmp_pdb = f"{res_dir}/after_system_prepare.pdb"
        protein_cp_prepped.write(str(tmp_pdb))
        self.prepared_structure_path = tmp_pdb

        # maps original atoms to their (possibly renamed) MoleculeKit atoms
        prepared_atom_lookup = self.__build_moleculekit_atom_lookup(protein_cp_prepped)

        # partial charges, used only for logs
        residues_partial, residue_atoms_partial = self.__build_partial_charge_summary_from_prepared_molecule(
            protein_cp_prepped
        )

        formal_charge_lookup = self.__build_formal_charge_lookup(
            tmp_pdb,
            disulfide_residues=self.__declared_disulfide_residue_keys(chain_id_map_path),
        )

        return self.__charges_from_prepared_structure(
            path=path,
            protein=protein,
            hydride_mask=hydride_mask,
            ligand_charges=ligand_charges,
            pH=pH,
            res_dir=res_dir,
            prepared_atom_lookup=prepared_atom_lookup,
            residues_partial=residues_partial,
            residue_atoms_partial=residue_atoms_partial,
            formal_charge_lookup=formal_charge_lookup,
            before_hydride_path=f"{res_dir}/protein_before_hydride.pdb",
            audit_suffix="pdb",
        )

    def __charges_from_prepared_structure(
        self,
        path: str,
        protein: Molecule,
        hydride_mask: np.ndarray,
        ligand_charges: np.ndarray,
        pH: float,
        res_dir: str,
        prepared_atom_lookup: dict[tuple[str, int, str], dict[str, object]],
        residues_partial: dict[tuple[str, int], dict[str, object]],
        residue_atoms_partial: dict[tuple[str, int], list[dict[str, object]]],
        formal_charge_lookup: dict[tuple[str, int, str, str], int],
        before_hydride_path: str,
        audit_suffix: str,
    ) -> np.ndarray:
        """
        Formal charges of the source structure (``protein``, read from ``path``) from its
        systemPrepare result, given as lookups with the chain IDs of ``protein``: per-residue
        log events and conflict files, ligand charges for hydride-masked atoms, the
        nucleic-acid phosphate rule, the debug and audit files.
        """

        num_of_atoms = protein.numAtoms

        kdtree_residue_sum, kdtree_atoms_by_res = self.__sum_residue_formal_charges(formal_charge_lookup)

        self.__write_conflicts_json(
            res_dir=res_dir,
            residues_partial=residues_partial,
            residue_atoms_partial=residue_atoms_partial,
            kdtree_residue_sum=kdtree_residue_sum,
            kdtree_atoms_by_res=kdtree_atoms_by_res,
        )

        self.__write_residue_comparison_json(
            res_dir=res_dir,
            residues_partial=residues_partial,
            kdtree_residue_sum=kdtree_residue_sum,
        )

        ligand_residue_keys = self.__build_fully_hydride_masked_residue_keys(
            protein.chain,
            protein.resid,
            protein.element,
            hydride_mask,
        )

        for (chain, resid), residue_info in residues_partial.items():
            if (str(chain), int(resid)) in ligand_residue_keys:
                continue
            log_residue_name = str(residue_info.get("residue_name", ""))
            # comment out to log the MoleculeKit protonation variant names (HIP, CYM, ...)
            log_residue_name = standard_residue_name(log_residue_name)
            logger.add(
                "Protein residue formal charges assigned",
                level="INFO",
                log_type="residue",
                residue_name=log_residue_name,
                chain_id=str(chain),
                residue_id=int(resid),
                assignment_tool=ASSIGNMENT_TOOL_BY_STATE_SOURCE[PROTEIN_STATE_SOURCE],
                partial_charge_sum=float(residue_info.get("partial_charge_sum", 0.0)),
                kdtree_formal_charge=int(kdtree_residue_sum.get((chain, resid), 0)),
            )
            _log_charge_conflict(
                log_residue_name,
                str(chain),
                int(resid),
                float(residue_info.get("partial_charge_sum", 0.0)),
                int(kdtree_residue_sum.get((chain, resid), 0)),
            )

        formal_charges_arr = np.zeros(num_of_atoms, dtype=float)

        for i in range(num_of_atoms):
            # ligand atoms keep their precomputed charge
            if hydride_mask[i]:
                formal_charges_arr[i] = ligand_charges[i]
                continue

            original_key = self.__atom_identity_key(
                chain=str(protein.chain[i]),
                resid=int(protein.resid[i]),
                atom_name=str(protein.name[i]),
            )

            prepared_info = prepared_atom_lookup.get(original_key)

            if prepared_info is not None:
                lookup_key = (
                    str(prepared_info["chain"]),
                    int(prepared_info["resid"]),
                    str(prepared_info["resname"]),
                    str(prepared_info["atom_name"]),
                )
            else:
                lookup_key = self.__atom_charge_key_from_moleculekit(protein, i)

            formal_charges_arr[i] = float(formal_charge_lookup.get(lookup_key, 0))

        # nucleic-acid phosphates, from the source structure (MoleculeKit renames them)
        phosphate_charges = nucleic_acid_phosphate_charges(
            protein.chain,
            protein.resid,
            protein.resname,
            protein.name,
            protein.coords[:, :, 0],
            hydride_mask,
            pH,
        )
        for index, (formal_charge, _) in phosphate_charges.items():
            formal_charges_arr[index] = float(formal_charge)

        protein.charge = formal_charges_arr

        protein.write(str(before_hydride_path))

        self.__write_atom_debug_json_from_molecule(
            res_dir=res_dir,
            mol=protein,
            formal_charges_arr=formal_charges_arr,
            formal_charge_lookup=formal_charge_lookup,
        )

        if protein.numAtoms != len(formal_charges_arr):
            logger.add(
                "Formal charge array length differs from original atom count",
                level="WARNING",
                original_atom_count=int(protein.numAtoms),
                formal_charge_count=int(len(formal_charges_arr)),
            )

        audit_rows = []
        for i in range(protein.numAtoms):
            original_key = self.__atom_identity_key(
                chain=str(protein.chain[i]),
                resid=int(protein.resid[i]),
                atom_name=str(protein.name[i]),
            )
            prepared_info = prepared_atom_lookup.get(original_key)
            audit_rows.append(
                self.__build_atom_audit_row(
                    atom_index=i,
                    original_chain=str(protein.chain[i]),
                    original_resid=int(protein.resid[i]),
                    original_resname=str(protein.resname[i]),
                    original_atom_name=str(protein.name[i]),
                    prepared_chain=prepared_info["chain"] if prepared_info else None,
                    prepared_resid=prepared_info["resid"] if prepared_info else None,
                    prepared_resname=prepared_info["resname"] if prepared_info else None,
                    prepared_atom_name=prepared_info["atom_name"] if prepared_info else None,
                    assigned_formal_charge=float(formal_charges_arr[i]),
                    hydride_masked=bool(hydride_mask[i]),
                    phosphate_rule=phosphate_charges.get(i, (0, None))[1],
                )
            )

        self.__write_atom_audit_json(
            res_dir=res_dir,
            source_structure=path,
            suffix=audit_suffix,
            atom_rows=audit_rows,
        )

        logger.add(
            "Full protein formal charge assignment completed",
            formal_charges_count=len(formal_charges_arr)
        )

        return formal_charges_arr

    def __assign_charges_in_chunks(
        self,
        path: str,
        hydride_mask_path: str,
        charges_path: str,
        cutoff_radius: float = 12.0,
        pH: float = 7.2,
    ) -> np.ndarray:
        """
        Assign formal charges to a structure that does not fit one systemPrepare input
        (the mmCIF intermediate): the whole-structure method run on chain chunks with a
        context shell of cutoff_radius (Å), services/system_prepare_chunks.py (issue #8).
        The states of the chunks' core residues are merged and read as in
        __assign_charges_to_pdb.
        """

        self.prepared_structure_path = None
        self.system_prepare_chunks = None

        res_dir = f"{self.output_dir}/formal_charges"
        self.__ensure_dir(res_dir)

        hydride_mask = np.load(hydride_mask_path)
        ligand_charges = np.load(charges_path)

        protein = Molecule(str(path))
        if protein.numAtoms != hydride_mask.shape[0]:
            logger.add(
                "Atom count mismatch between structure and hydride_mask",
                level="ERROR",
                num_of_atoms=protein.numAtoms,
                hydride_mask_len=int(hydride_mask.shape[0]),
                path=path
            )
            raise ValueError(
                "Atom count mismatch between structure and hydride_mask")

        chunks = plan_chunks(protein, cutoff_radius)
        self.system_prepare_chunks = chunks
        logger.add(
            "Structure does not fit one systemPrepare input; preparing it in chain chunks",
            chunk_count=len(chunks),
            atom_count=int(protein.numAtoms),
            cutoff_radius=cutoff_radius,
        )

        # copy with ligand (hydride-masked) charges zeroed
        protein_cp = Molecule(str(path))
        protein_cp.charge[hydride_mask] = 0.0
        # systemPrepare knows no DOD; the copy names it HOH so it is protonated and oriented as water
        rename_heavy_water_for_system_prepare(protein_cp)

        def prepare(chunk_molecule: Molecule) -> Molecule:
            prepared, _ = systemPrepare(
                chunk_molecule,
                return_details=True,
                verbose=False,
                # residue_smiles is not passed: it makes systemPrepare fail on some structures
                pH=pH,
                hold_nonpeptidic_bonds=False,
                ignore_ns=True # ignore non-standard residues
            )
            return prepared

        protein_cp_prepped = run_chunked_system_prepare(
            protein_cp, chunks, prepare, "system_prepare", chunk_dir=f"{res_dir}/chunks"
        )

        tmp_pdb = f"{res_dir}/after_system_prepare.pdb"
        write_prepared_molecule(protein_cp_prepped, tmp_pdb)
        self.prepared_structure_path = tmp_pdb

        # maps original atoms to their (possibly renamed) MoleculeKit atoms
        prepared_atom_lookup = self.__build_moleculekit_atom_lookup(protein_cp_prepped)

        # partial charges, used only for logs
        residues_partial, residue_atoms_partial = self.__build_partial_charge_summary_from_prepared_molecule(
            protein_cp_prepped
        )

        formal_charge_lookup = self.__build_formal_charge_lookup_from_molecule(
            protein_cp_prepped,
            disulfide_residues=self.__declared_disulfide_residue_keys(),
        )

        return self.__charges_from_prepared_structure(
            path=path,
            protein=protein,
            hydride_mask=hydride_mask,
            ligand_charges=ligand_charges,
            pH=pH,
            res_dir=res_dir,
            prepared_atom_lookup=prepared_atom_lookup,
            residues_partial=residues_partial,
            residue_atoms_partial=residue_atoms_partial,
            formal_charge_lookup=formal_charge_lookup,
            before_hydride_path=f"{res_dir}/protein_before_hydride.cif",
            audit_suffix="cif",
        )

    def __build_neighborhood_structure(
        self,
        nearby_residues: list[Any],
        atom_to_global_idx: dict[int, int],
    ) -> tuple[Structure, dict[str, str]]:
        """
        Build a small structure from nearby residues (without hydrogens) with
        one-char chain ids, so it can be saved by PDBIO.
        Returns the structure and mapping of short chain ids back to original ones.
        """

        # keeping original order of residues in the model
        ordered_residues = sorted(
            nearby_residues,
            key=lambda res: atom_to_global_idx[id(next(res.get_atoms()))]
        )

        # local remapping (neighbourhood contains only few chains)
        chain_id_map = build_short_chain_id_map(
            res.get_parent().id for res in ordered_residues
        )
        if chain_id_map is None:
            raise ValueError(
                "Too many unique chain IDs in residue neighbourhood for PDB one-char chain encoding"
            )

        structure = Structure("structure")
        model = Model(0)
        structure.add(model)

        for residue in ordered_residues:
            short_chain_id = chain_id_map[str(residue.get_parent().id)]
            if short_chain_id not in model:
                model.add(Chain(short_chain_id))

            # copy, so the original structure stays untouched
            residue_cp = residue.copy()
            for atom in list(residue_cp.get_atoms()):
                if atom.name.startswith("H"):
                    residue_cp.detach_child(atom.id)

            model[short_chain_id].add(residue_cp)

        short_to_original = {
            short_id: original_id
            for original_id, short_id in chain_id_map.items()
        }

        return structure, short_to_original

    def __assign_charges_to_cif(
        self,
        path: str,
        hydride_mask_path: str,
        charges_path: str,
        cutoff_radius: float = 12.0,
        residue_smiles: dict[str, str] | None = None,
        pH: float = 7.2
    ) -> np.ndarray:
        """
        Assign formal charges to a CIF structure residue by residue: systemPrepare
        runs on each residue's neighbourhood within cutoff_radius (Å).
        Hydride-masked (ligand) atoms take their charges from charges_path.

        Not used since issue #8: it gave other states than the whole-structure method
        and was 35-70x slower. Structures that do not fit one systemPrepare input use
        __assign_charges_in_chunks. Kept to compare against.
        """

        self.prepared_structure_path = None

        parser = FastMMCIFParser(QUIET=True) # reads only ATOM and HETATM
        io = PDBIO()

        res_dir_charges = f"{self.output_dir}/formal_charges"
        res_dir_pdbs = f"{self.output_dir}/pdbs"
        res_dir_mk = f"{self.output_dir}/moleculekit_preps"
        os.makedirs(res_dir_charges, exist_ok=True)
        os.makedirs(res_dir_pdbs, exist_ok=True)
        os.makedirs(res_dir_mk, exist_ok=True)

        hydride_mask = np.load(hydride_mask_path)
        ligand_charges = np.load(charges_path)

        orig_protein_structure = parser.get_structure("structure", path)

        # always the first model
        model = orig_protein_structure[0]

        # includes the hydrogens on ligands
        all_atoms = list(atom for atom in model.get_atoms())

        # id(atom) -> global atom index
        atom_to_global_idx = {
            id(atom): index for index, atom in enumerate(all_atoms)
        }

        num_of_atoms = len(all_atoms)

        if num_of_atoms != hydride_mask.shape[0]:
            logger.add(
                "Atom count mismatch between CIF structure and hydride_mask",
                level="ERROR",
                cif_atom_count=num_of_atoms,
                hydride_mask_len=int(hydride_mask.shape[0]),
                path=path
            )
            raise ValueError(
                f"Atom count mismatch between CIF structure ({len(all_atoms)}) and hydride_mask ({hydride_mask.shape[0]})"
            )

        # heavy atoms only for kdtree search
        heavy_atoms = list(
            atom for atom in model.get_atoms()
            if not atom.name.startswith("H")
        )

        kdtree = NeighborSearch(heavy_atoms)

        # standard AA residues only
        residues_list = list(
            res for res in model.get_residues()
            if is_aa(res, standard=True)
        )

        # residues with an input-declared disulfide (chain ids of the CIF are not remapped)
        disulfide_residues = self.__declared_disulfide_residue_keys()

        # per-residue charge summary
        final = {}
        formal_charges_arr_residue_debug = list()

        # atom-level lookup for the whole CIF structure
        global_formal_charge_lookup = {}
        atom_audit_rows_by_key: dict[tuple[str, int, str], dict[str, object]] = {}

        for residue in residues_list:
            # residues within cutoff_radius (Å)
            nearby_residues = kdtree.search(
                center=residue.center_of_mass(geometric=True),
                radius=cutoff_radius,
                level="R"
            )

            # nearby residues without Hs with one-char chain ids (PDB format limit)
            neighborhood_structure, short_to_original_chain_ids = self.__build_neighborhood_structure(
                nearby_residues=nearby_residues,
                atom_to_global_idx=atom_to_global_idx,
            )

            target_chain = str(residue.parent.id)
            target_resid = int(residue.id[1])
            target_name = str(residue.resname)

            safe_name = f"{target_chain}_{target_resid}_{target_name}"
            pdb_path = f"{res_dir_pdbs}/{safe_name}.pdb"

            res_atoms = list(residue.get_atoms())

            # pairing residue atoms with its global idx (same protein model so same id())
            residue_atom_indices = [
                atom_to_global_idx[id(atom)] for atom in res_atoms
            ]

            io.set_structure(neighborhood_structure)
            io.save(
                file=pdb_path,
                preserve_atom_numbering=False
            )

            pdb_molecule = Molecule(pdb_path)

            prepped_res = systemPrepare(
                pdb_molecule,
                return_details=False,
                verbose=False,
                # residue_smiles is not passed: it makes systemPrepare fail on some structures
                pH=pH,
                hold_nonpeptidic_bonds=False,
                ignore_ns=True # ignore non-standard residues
            )

            tmp_pdb = f"{res_dir_mk}/{safe_name}.pdb"
            prepped_res.write(str(tmp_pdb))

            prepared_atom_lookup = self.__build_moleculekit_atom_lookup(
                prepped_res,
                chain_id_map=short_to_original_chain_ids,
            )

            target_prepared_atom_indices = set()
            target_prepared_lookup_keys = set()

            for atom in res_atoms:
                original_chain, original_resid, original_resname, original_atom_name = (
                    self.__atom_charge_key_from_biopython_atom(atom)
                )
                identity_key = self.__atom_identity_key(
                    chain=original_chain,
                    resid=original_resid,
                    atom_name=original_atom_name,
                )
                prepared_info = prepared_atom_lookup.get(identity_key)

                if prepared_info is not None:
                    target_prepared_atom_indices.add(
                        int(prepared_info["atom_index"])
                    )
                    target_prepared_lookup_keys.add(
                        (
                            str(prepared_info["chain"]),
                            int(prepared_info["resid"]),
                            self.__normalize_name(prepared_info["resname"]),
                            self.__normalize_name(prepared_info["atom_name"]),
                        )
                    )
                else:
                    target_prepared_lookup_keys.add(
                        (
                            str(original_chain),
                            int(original_resid),
                            self.__normalize_name(original_resname),
                            self.__normalize_name(original_atom_name),
                        )
                    )

            res_key = (target_chain, target_resid, target_name)

            # residue charge as the sum of partial charges
            res_charge = 0.0

            for prepared_atom_idx in target_prepared_atom_indices:
                res_charge += float(prepped_res.charge[prepared_atom_idx])

            # residue charge with the kdtree method:
            # atom-level formal charges for the prepared neighborhood
            local_lookup = self.__build_formal_charge_lookup(
                tmp_pdb,
                chain_id_map=short_to_original_chain_ids,
                disulfide_residues=disulfide_residues,
            )

            # keep only atoms of the currently processed residue
            residue_kdtree_formal_charge = 0
            for (chain_id, resid, resname, atom_name), formal_charge in local_lookup.items():
                lookup_key = (
                    str(chain_id),
                    int(resid),
                    self.__normalize_name(resname),
                    self.__normalize_name(atom_name),
                )
                if lookup_key in target_prepared_lookup_keys:
                    global_formal_charge_lookup[
                        lookup_key
                    ] = int(formal_charge)
                    residue_kdtree_formal_charge += int(formal_charge)

            for atom, global_idx in zip(res_atoms, residue_atom_indices):
                original_chain, original_resid, original_resname, original_atom_name = (
                    self.__atom_charge_key_from_biopython_atom(atom)
                )
                identity_key = self.__atom_identity_key(
                    chain=original_chain,
                    resid=original_resid,
                    atom_name=original_atom_name,
                )
                prepared_info = prepared_atom_lookup.get(identity_key)

                if hydride_mask[global_idx]:
                    assigned_charge = float(ligand_charges[global_idx])
                else:
                    lookup_key = (
                        str(prepared_info["chain"]).strip(),
                        int(prepared_info["resid"]),
                        self.__normalize_name(prepared_info["resname"]),
                        self.__normalize_name(prepared_info["atom_name"]),
                    ) if prepared_info else (
                        str(original_chain).strip(),
                        int(original_resid),
                        self.__normalize_name(original_resname),
                        self.__normalize_name(original_atom_name),
                    )
                    assigned_charge = float(
                        global_formal_charge_lookup.get(lookup_key, 0)
                    )

                atom_audit_rows_by_key[identity_key] = {
                    "atom_index": int(global_idx),
                    "original": {
                        "chain": original_chain,
                        "resid": int(original_resid),
                        "resname": original_resname,
                        "atom_name": original_atom_name,
                    },
                    "moleculekit": {
                        "chain": prepared_info["chain"] if prepared_info else original_chain,
                        "resid": int(prepared_info["resid"]) if prepared_info else int(original_resid),
                        "resname": prepared_info["resname"] if prepared_info else original_resname,
                        "atom_name": prepared_info["atom_name"] if prepared_info else original_atom_name,
                    },
                    "assigned_formal_charge": assigned_charge,
                    "hydride_masked": bool(hydride_mask[global_idx]),
                }

            final[res_key] = {
                "partial_charge_sum": res_charge,
                "kdtree_formal_charge": residue_kdtree_formal_charge,
            }

            log_residue_name = target_name
            # comment out to log the MoleculeKit protonation variant names (HIP, CYM, ...)
            log_residue_name = standard_residue_name(log_residue_name)
            logger.add(
                "Protein residue formal charges assigned",
                level="INFO",
                log_type="residue",
                residue_name=log_residue_name,
                chain_id=target_chain,
                residue_id=target_resid,
                assignment_tool=ASSIGNMENT_TOOL_BY_STATE_SOURCE[PROTEIN_STATE_SOURCE],
                partial_charge_sum=float(res_charge),
                kdtree_formal_charge=int(residue_kdtree_formal_charge),
            )
            _log_charge_conflict(
                log_residue_name, target_chain, target_resid, float(res_charge), int(residue_kdtree_formal_charge)
            )

            formal_charges_arr_residue_debug.append(res_charge)

        # save result dict as json file
        final_json = list()
        for (chain, resid, resname), values in final.items():
            final_json.append({
                "chain": chain,
                "resid": resid,
                "resname": resname,
                "partial_charge_sum": values["partial_charge_sum"],
                "kdtree_formal_charge": values["kdtree_formal_charge"],
            })

        output_data = {
            "source_cif": path,
            "pH": pH,
            "residues": final_json,
            "partial_charge_sum_list": formal_charges_arr_residue_debug,
        }

        json_path = f"{res_dir_charges}/formal_charges.json"
        self.__write_json(json_path, output_data)
        print(f"Saved JSON to: {json_path}")

        # final atom-level charge array for the full CIF file
        formal_charges_arr = np.zeros(num_of_atoms, dtype=float)

        debug_data = {"atoms": {}}

        for i, atom in enumerate(all_atoms):
            chain, resid, resname, atom_name = self.__atom_charge_key_from_biopython_atom(
                atom)
            identity_key = self.__atom_identity_key(
                chain=chain,
                resid=resid,
                atom_name=atom_name,
            )
            stored_row = atom_audit_rows_by_key.get(identity_key)

            if hydride_mask[i]:
                formal_charges_arr[i] = float(ligand_charges[i])
            else:
                if stored_row is not None:
                    formal_charges_arr[i] = float(
                        stored_row.get("assigned_formal_charge", 0.0)
                    )
                else:
                    key = (
                        str(chain).strip(),
                        int(resid),
                        self.__normalize_name(resname),
                        self.__normalize_name(atom_name),
                    )
                    formal_charges_arr[i] = float(
                        global_formal_charge_lookup.get(key, 0))

        # nucleic-acid phosphates; nucleotides are not in the per-residue loop
        phosphate_charges = nucleic_acid_phosphate_charges(
            [atom.get_parent().get_parent().id for atom in all_atoms],
            [atom.get_parent().id[1] for atom in all_atoms],
            [atom.get_parent().resname for atom in all_atoms],
            [atom.name for atom in all_atoms],
            np.array([atom.coord for atom in all_atoms], dtype=float).reshape(-1, 3),
            hydride_mask,
            pH,
        )
        for index, (formal_charge, _) in phosphate_charges.items():
            formal_charges_arr[index] = float(formal_charge)

        self.__write_atom_debug_json_from_biopython_atoms(
            res_dir=res_dir_charges,
            atoms=all_atoms,
            formal_charges_arr=formal_charges_arr,
            formal_charge_lookup=global_formal_charge_lookup,
        )

        audit_rows = []
        for i, atom in enumerate(all_atoms):
            original_chain, original_resid, original_resname, original_atom_name = (
                self.__atom_charge_key_from_biopython_atom(atom)
            )
            stored_row = atom_audit_rows_by_key.get(
                self.__atom_identity_key(
                    chain=original_chain,
                    resid=original_resid,
                    atom_name=original_atom_name,
                )
            )

            if stored_row is None:
                audit_rows.append(
                    self.__build_atom_audit_row(
                        atom_index=i,
                        original_chain=original_chain,
                        original_resid=original_resid,
                        original_resname=original_resname,
                        original_atom_name=original_atom_name,
                        prepared_chain=None,
                        prepared_resid=None,
                        prepared_resname=None,
                        prepared_atom_name=None,
                        assigned_formal_charge=float(formal_charges_arr[i]),
                        hydride_masked=bool(hydride_mask[i]),
                        phosphate_rule=phosphate_charges.get(i, (0, None))[1],
                    )
                )
                continue

            audit_rows.append(
                self.__build_atom_audit_row(
                    atom_index=i,
                    original_chain=stored_row["original"]["chain"],
                    original_resid=int(stored_row["original"]["resid"]),
                    original_resname=stored_row["original"]["resname"],
                    original_atom_name=stored_row["original"]["atom_name"],
                    prepared_chain=stored_row["moleculekit"]["chain"],
                    prepared_resid=int(stored_row["moleculekit"]["resid"]),
                    prepared_resname=stored_row["moleculekit"]["resname"],
                    prepared_atom_name=stored_row["moleculekit"]["atom_name"],
                    assigned_formal_charge=float(formal_charges_arr[i]),
                    hydride_masked=bool(stored_row.get("hydride_masked", False)),
                )
            )

        self.__write_atom_audit_json(
            res_dir=res_dir_charges,
            source_structure=path,
            suffix="cif",
            atom_rows=audit_rows,
        )

        logger.add(
            "Full protein formal charge assignment completed",
            formal_charges_count=len(formal_charges_arr)
        )

        return formal_charges_arr

    def assign_formal_charges_to_protein(
        self,
        structure_path: str,
        suffix: str,
        hydride_mask_path: str | None = None,
        charges_path: str | None = None,
        cutoff_radius: float = 12.0,
        pH: float = 7.2,
        chain_id_map_path: str | None = None,
    ) -> np.ndarray:
        """Assign formal charges to a PDB/CIF protein using MoleculeKit systemPrepare.
        chain_id_map_path: chain_id_map.json of a CIF input written as a PDB intermediate."""

        logger.add("Assigning formal charges to full protein")

        res_dir = f"{self.output_dir}/formal_charges"
        self.__ensure_dir(res_dir)

        try:
            self.system_prepare_chunks = None
            if suffix == "pdb":
                # the structure fits one systemPrepare (pdb2pqr) input
                formal_charges = self.__assign_charges_to_pdb(
                    path=structure_path,
                    hydride_mask_path=hydride_mask_path,
                    charges_path=charges_path,
                    pH=pH,
                    chain_id_map_path=chain_id_map_path,
                )
            else:
                # the mmCIF intermediate (>= 100,000 atoms or > 62 chains): chain chunks;
                # the per-residue method (__assign_charges_to_cif) is no longer used (issue #8)
                formal_charges = self.__assign_charges_in_chunks(
                    path=structure_path,
                    hydride_mask_path=hydride_mask_path,
                    charges_path=charges_path,
                    cutoff_radius=cutoff_radius,
                    pH=pH,
                )

            # His states (HID/HIE/HIP) from pdb2pqr's H-bond network optimisation on a copy (issue #2);
            # its H positions are saved for the final Hydride step (issue #12)
            optimised_path = f"{res_dir}/{OPTIMISED_STRUCTURE_FILENAME}"
            self.optimised_structure_path = None
            charges = apply_optimised_histidine_states(
                structure_path,
                np.load(hydride_mask_path).astype(bool),
                formal_charges,
                HISTIDINE_VARIANT_ATOM_CHARGES,
                pH,
                output_path=optimised_path,
                chunks=self.system_prepare_chunks,
                chunk_dir=f"{res_dir}/chunks",
            )
            if Path(optimised_path).is_file():
                self.optimised_structure_path = optimised_path
            return charges
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Failed to assign formal charges to protein structure"
            )
            raise

    def fix_structure(self, structure_path: str, suffix: str) -> str:
        """Run a structure through PDBFixer, always as mmCIF (issue #8).

        PDBFixer (https://github.com/openmm/pdbfixer) fills in missing heavy atoms of
        standard residues. A PDB file is converted to the internal mmCIF first
        (services/internal_format.py; the pipeline does that before this step), so PDB
        and CIF take the same branch. No templates are registered for nonstandard
        residues and nothing is downloaded: their missing atoms are not added. The
        former PDB-only steps are kept, unused, in services/pdbfixer_optional.py.
        """

        logger.add("Fixing input protein with PDBFixer")

        res_dir = f"{self.output_dir}/fixed_structure"
        os.makedirs(res_dir, exist_ok=True)

        try:
            if suffix == "pdb":
                structure_path = pdb_to_internal_cif(structure_path, self.output_dir)

            fixed_protein_path = f"{res_dir}/pdbfixer.cif"

            # PDBFixer can reject multi-model mmCIF files when atom
            # ordering differs between models. Extract model 1 with Biotite first
            cif_for_pdbfixer = self.__prepare_cif_single_model_for_pdbfixer(
                protein=structure_path,
                res_dir=res_dir,
            )

            fixer = PDBFixer(filename=cif_for_pdbfixer)
            # OpenMM may take label_asym_id as the chain ID; keep author chain IDs in the output
            restore_author_chain_ids(fixer.topology, cif_for_pdbfixer)
            set_of_resnames = set([x.name for x in fixer.topology.residues()])

            # add heavy atoms
            fixer.missingResidues = {}
            fixer.findMissingAtoms()
            # Previous OXT workaround, kept for an easy revert; not needed now that
            # write_first_model_cif keeps ligands and waters in their own chains:
            # for residue in self.__find_unmarked_c_termini(fixer):
            #     fixer.missingTerminals[residue] = ["OXT"]
            self.__drop_oxt_of_linked_residues(fixer)
            _log_pdbfixer_additions(fixer)
            added_oxt = residues_with_missing_oxt(fixer)
            fixer.addMissingAtoms(seed=PDBFIXER_SEED)
            self.__fix_added_oxt_geometry(fixer, added_oxt)
            # duplicate atom names (from the input or PDBFixer): the Biopython re-save
            # below keeps the first atom of each name in a residue
            _log_duplicate_atoms(fixer)

            PDBxFile.writeFile(fixer.topology, fixer.positions, open(
                fixed_protein_path, 'w'), keepIds=True)

            # PDBFixer removes values from a struct_conn block
            # and therefore only atom_site block is overwritten from PDBFixer to pdbfixer.cif.
            original_mmcif_file = biotite_mmCIF.CIFFile.read(structure_path)
            fixed_mmCIF_file = biotite_mmCIF.CIFFile.read(
                fixed_protein_path)
            original_mmcif_file.block["atom_site"] = fixed_mmCIF_file.block["atom_site"]
            original_mmcif_file.write(fixed_protein_path)
            # these three lines can be probably removed, after biotite 1.0.2 will be released
            mmcif_string = open(fixed_protein_path).read()
            repaired_mmcif_string = mmcif_string.replace("\n# ", "\n# \n")
            open(fixed_protein_path, "w").write(repaired_mmcif_string)

            # Biopython + Biotite round-trip normalises problematic input files
            final_fixed_path = self.__process_with_biopython_and_biotite(
                source_path=fixed_protein_path,
                biopython_destination_path=f"{res_dir}/pdbfixer_biopython.cif",
                biotite_destination_path=f"{res_dir}/pdbfixer_biopython_biotite.cif",
                suffix="cif",
                metadata_source_path=fixed_protein_path,
            )

            logger.add(
                "Structure fixing completed",
                fixed_structure_path=final_fixed_path
            )

            return final_fixed_path
        except Exception as exc:
            logger.add_exception(
                exc, message="Failed to fix structure with PDBFixer")
            raise

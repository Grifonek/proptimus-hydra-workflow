from dataclasses import dataclass
from pathlib import Path
from math import dist
import functools
import string
import json
from typing import Any

from biotite.structure import BondList, BondType
import biotite.structure as struc
from rdkit import Chem

import numpy as np
import os
import biotite.structure.io as strucio
from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare

from rdkit.Chem import rdFMCS
from Bio.PDB import NeighborSearch, PDBParser, PDBIO, Polypeptide, Select
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBExceptions import PDBIOException
import io
import tempfile
from hydra_workflow.services.logger_services import logger, original_residue_fields
import hydra_workflow.output_layout as layout
from hydra_workflow.services.pdb_alignment import align_biopython_pdb_text
from hydra_workflow.services.ccd_records import ccd_records, normalize_ccd_name
from hydra_workflow.services.ccd_templates import sdf_atom_names, sdf_record_graph
from hydra_workflow.services.charges_services import COFACTOR_TABLE_TOOL
from hydra_workflow.services.charge_sources import (
    COFACTOR_TABLE,
    COVALENT_RULE,
    EMPIRICAL_RULE,
    MOLECULEKIT,
    NO_SOURCE,
    build_charge_sources,
    hydrogen_mask,
    write_charge_sources,
)
from hydra_workflow.services.histidine_tautomers import (
    prepare_histidines,
    restore_histidines,
    write_histidine_tautomers,
)
from hydra_workflow.services.hydride_warnings import (
    add_hydrogen_with_warnings,
    log_hydride_warnings,
    map_hydride_warnings,
    original_identity,
)
from hydra_workflow.services.covalent_anchors import substituted_histidines_to_keep
from hydra_workflow.services.covalent_anchors.core import expected_link_length, shortest_link_length
from hydra_workflow.services.covalent_anchors.data import LINK_LENGTH_TOLERANCE
from hydra_workflow.services.covalent_services import (
    check_covalent_anchor_valences,
    prepare_covalent_partner_bonds,
)
from hydra_workflow.output_layout import covalent_links_path, disulfides_path, residue_map_path
from hydra_workflow.services.input_metadata import (
    is_non_metal_element,
    load_covalent_links,
    load_disulfides,
    load_residue_lookup,
    normalize_ins_code,
)
from hydra_workflow.services.interresidue_bonds import (
    MAX_DECLARED_DISULFIDE_DISTANCE,
    filter_interresidue_bonds,
    log_valence_problems,
    prepare_interresidue_bonds,
    valence_problems,
)
from hydra_workflow.services.ligand_bonds import (
    apply_ligand_bonds,
    biotite_knows_residue,
    load_ligand_bonds,
    set_bonds,
    write_ligand_bonds,
)
from hydra_workflow.services.metal_protonation import extended_fragment_library
from hydra_workflow.services.metal_services import (
    _Identity,
    load_short_to_original,
    place_metal_site_hydrogens,
)
from hydra_workflow.services.nucleotide_phosphates import (
    nucleic_acid_phosphate_charges,
    phosphate_group_atoms,
)
from hydra_workflow.services.polar_hydrogens import relax_polar_network, transfer_optimised_hydrogens
from hydra_workflow.services.radicals import radical_atom_mask
from hydra_workflow.services.residue_names import rename_heavy_water_for_system_prepare
from hydra_workflow.services.system_prepare_chunks import prepared_chain_ids


WATER_RESIDUE_NAMES = frozenset({
    "H2O",
    "HH0",
    "OHH",
    "HOH",
    "DOD",
    "OH2",
    "SOL",
    "WAT",
    "TIP",
    "TIP2",
    "TIP3",
    "TIP4",
    "SPC",
})

# largest O-O distance (Angstrom) between a water and its reference water; true
# partners differ only by the 3-decimal rounding of the files, distinct waters are > 2 A apart
WATER_OXYGEN_TOLERANCE = 0.1
# waters named in the run log warning about unmatched waters
WATER_WARNING_EXAMPLES = 10

# non-aromatic bond orders comparable between Biotite and RDKit
BIOTITE_BOND_ORDERS = {BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3}
RDKIT_BOND_ORDERS = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}

# cap on symmetry-equivalent matches compared in the structure-to-CCD mapping
MAX_SYMMETRIC_MATCHES = 1000

# bond order of a declared covalent link (_struct_conn.pdbx_value_order)
DECLARED_LINK_BOND_TYPES = {"doub": BondType.DOUBLE, "trip": BondType.TRIPLE}

# an O this close to the C of an inter-residue C-N bond is its carbonyl O
# (the criterion of the inter-residual correction)
CARBONYL_OXYGEN_MAX_DISTANCE = 1.3

# elements of the input hydrogens the ligand step ignores
HYDROGEN_ELEMENTS_BIOPYTHON = frozenset({"H", "D"})


def anionic_selenium_mask(atoms: Any, charges: np.ndarray) -> np.ndarray:
    """Se atoms with a negative formal charge. Hydride's fragment library adds
    an H to a selenolate (C-Se-) as to a selenol, so these atoms are kept out
    of its mask; a thiolate needs no such exclusion."""

    return (
        np.char.upper(np.char.strip(np.asarray(atoms.element).astype(str))) == "SE"
    ) & (np.asarray(charges, dtype=float) < 0)


def heavy_residue_atoms(residue: Any) -> list[Any]:
    """Atoms of a Biopython residue without hydrogens (H, D), sorted by serial
    number: the order of the residue's atoms in the hydrogen-free biotite array"""

    return sorted(
        (
            atom for atom in residue.get_atoms()
            if str(atom.element).strip().upper() not in HYDROGEN_ELEMENTS_BIOPYTHON
        ),
        key=lambda x: x.serial_number,
    )


@functools.lru_cache(maxsize=None)
def _component_heavy_atoms(
    residue_name: str, ccd_path: str
) -> tuple[dict[str, frozenset[str]] | None, str]:
    """Heavy atoms of a CCD component in the pinned CCD ``ccd_path``: atom
    name -> names of the heavy atoms bonded to it, and the reason when there are none.
    Elements and bonds come from the SDF record, the atom names from biotite's CCD when
    it describes the same atoms and bonds (services/ccd_templates.py).
    (None, reason) when the component is unknown or its atoms cannot be named; the
    reason is "" otherwise."""

    records = ccd_records(ccd_path, [normalize_ccd_name(residue_name)])
    if not records:
        return None, "not in the pinned CCD"
    graph = sdf_record_graph(records[0])
    if graph is None:
        return None, "its record in the pinned CCD cannot be read"
    # deuterium (heavy water DOD) is a hydrogen: sdf_record_graph reads it as H
    elements, _coordinates, bonds = graph
    named, reason = sdf_atom_names(normalize_ccd_name(residue_name), elements, bonds)
    if named is None:
        return None, f"its atoms could not be named from the pinned CCD ({reason})"
    names = named[0]
    heavy = [element != "H" for element in elements]
    bonded: dict[str, set[str]] = {
        name: set() for name, is_heavy in zip(names, heavy) if is_heavy
    }
    for bond in bonds:
        atom_1, atom_2 = tuple(bond)
        if heavy[atom_1] and heavy[atom_2]:
            bonded[names[atom_1]].add(names[atom_2])
            bonded[names[atom_2]].add(names[atom_1])
    return {name: frozenset(partners) for name, partners in bonded.items()}, ""


def build_short_chain_id_map(chain_ids: Any) -> dict[str, str] | None:
    """
    Deterministic, collision-free remapping of chain IDs to valid one-char PDB IDs.
    Returns None if there are too many unique chain IDs.
    """

    valid_ids = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)

    unique_ids_in_order = list(dict.fromkeys(str(x) for x in chain_ids))

    # existing 1-char ids are kept as-is, so they are not available for remapping
    kept_single_char_ids = [
        cid for cid in unique_ids_in_order if len(cid) == 1
    ]

    available_ids = [
        cid for cid in valid_ids if cid not in kept_single_char_ids
    ]

    mapping: dict[str, str] = {}
    next_idx = 0

    for original_id in unique_ids_in_order:
        if len(original_id) == 1:
            mapping[original_id] = original_id
            continue

        if next_idx >= len(available_ids):
            return None

        mapping[original_id] = available_ids[next_idx]

        next_idx += 1

    return mapping


@dataclass
class LigandHydrogenation:
    """What the ligand hydrogenation step (add_hs_to_ligands_only_with_hydride) hands to the
    later steps; every array and key is in the atom order of the source structure."""

    # source structure of the final Hydride step (hydride/protein_w_hs_on_ligands.*)
    # and its format, "pdb" or "cif"
    source_structure_path: str
    source_structure_format: str
    hydride_mask_path: str
    # ligand formal charges (hydride/charges.npy)
    charges_path: str
    # chain_id_map.json of a CIF input written as a PDB intermediate, else None
    chain_id_map_path: str | None
    charge_sources: np.ndarray | None
    dimorphite_charge_mask: np.ndarray | None
    # ligand residues whose covalent links the final Hydride step corrects
    interresidual_target_residue_keys: list[tuple[str, str, int, str, str]] | None
    has_water: bool
    hydride_warnings: list[dict[str, Any]]


@dataclass
class FinalHydrogenation:
    """Result of the final hydrogenation step (add_hs_with_hydride), in run and recompute."""

    # main_results/MAIN_RESULT.pdb|.cif before the output finalizer
    result_path: str
    # ((chain_id, res_id, ins_code, res_name, atom_name), charge) of every atom of the result
    final_atom_charges: list[tuple[tuple[str, int, str, str, str], float]]
    # (atom key, atom key, int(BondType)), same keys as final_atom_charges
    final_bonds: list[tuple[tuple[str, int, str, str, str], tuple[str, int, str, str, str], int]]
    # (atom key, charge source code), None without charge sources
    final_atom_charge_sources: list[tuple[tuple[str, int, str, str, str], int]] | None
    # formal_charges/formal_charges.npy
    formal_charges_path: str
    # charges after the covalent-link corrections, in the atom order of the source structure
    formal_charges: list[float]
    hydride_warnings: list[dict[str, Any]]


class AtomSelector(Select):
    def __init__(self, full_ids: set[Any] | None = None) -> None:
        self.full_ids = full_ids or set()

    def accept_atom(self, atom: Any) -> int:
        return int(atom.full_id in self.full_ids)


class HydrideService:
    """
    Adds hydrogens to structures with Hydride + Biotite, first to ligands
    (with assigned formal charges), then to the whole structure.
    """

    def __init__(self, output_path: str, ccd_path: str | None = None) -> None:
        self.output_path = Path(output_path)
        # pinned CCD file (HYDRA_CCD_PATH), read for the radical centres of hetero residues
        self.ccd_path = ccd_path

    def _get_chain_id_array(self, structure: Any) -> np.ndarray | None:
        if hasattr(structure, "chain_id") and structure.chain_id is not None:
            return np.asarray(structure.chain_id).astype(str)
        try:
            return np.asarray(structure.get_annotation("chain_id")).astype(str)
        except Exception:
            return None

    def _apply_chain_id_map(
        self,
        structure: Any,
        chain_id_map: dict[str, str],
    ) -> None:
        chain_ids = self._get_chain_id_array(structure)

        if chain_ids is None:
            return

        # unmapped chain ids keep their original value
        mapped_chain_ids = np.asarray(
            [chain_id_map.get(str(cid), str(cid)) for cid in chain_ids],
            dtype="<U8" # unicode with maximally 8 chars
        )

        structure.set_annotation("chain_id", mapped_chain_ids)

    def _restore_annotation_by_atom_id(
        self,
        structure: Any,
        source_structure: Any,
        annotation_name: str,
        default_value: float,
    ) -> None:
        """
        Restore an atom annotation from the source structure by atom ID.

        Atoms added during hydrogenation do not have a source value and keep
        the supplied default value. If the source annotation or atom IDs are
        unavailable, the complete target annotation uses that default.
        """

        target_length = structure.array_length()
        restored_values = np.full(
            target_length,
            default_value,
            dtype=float,
        )

        source_categories = source_structure.get_annotation_categories()
        if annotation_name not in source_categories:
            structure.set_annotation(annotation_name, restored_values)
            return

        try:
            source_atom_ids = np.asarray(
                source_structure.get_annotation("atom_id")
            )
            target_atom_ids = np.asarray(
                structure.get_annotation("atom_id")
            )
            source_values = np.asarray(
                source_structure.get_annotation(annotation_name),
                dtype=float,
            )
        except (KeyError, ValueError, TypeError):
            structure.set_annotation(annotation_name, restored_values)
            return

        if (
            len(source_atom_ids) != len(source_values)
            or len(target_atom_ids) != target_length
        ):
            structure.set_annotation(annotation_name, restored_values)
            return

        values_by_atom_id = {}
        duplicate_source_atom_ids = set()
        for atom_id, value in zip(source_atom_ids, source_values):
            atom_id = str(atom_id)
            if atom_id in values_by_atom_id:
                duplicate_source_atom_ids.add(atom_id)
                continue
            values_by_atom_id[atom_id] = value

        for index, atom_id in enumerate(target_atom_ids):
            atom_id = str(atom_id)
            if atom_id in duplicate_source_atom_ids:
                continue
            if atom_id in values_by_atom_id:
                restored_values[index] = values_by_atom_id[atom_id]

        structure.set_annotation(annotation_name, restored_values)

    def _reset_atom_ids_sequentially(self, structure: Any) -> Any:
        """
        Assign sequential atom IDs before saving.

        Hydride leaves added hydrogens with atom ID 0, but Biotite needs strictly
        increasing serials to write CONECT records and read the bonds back.
        """
        try:
            n_atoms = structure.array_length()
            atom_ids = np.arange(1, n_atoms + 1, dtype=np.int32)
            atom_ids = np.broadcast_to(atom_ids, structure.shape)
            structure.set_annotation("atom_id", atom_ids)
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Failed to reset atom IDs sequentially before save"
            )
            raise
        return structure

    def _map_structure_residue_to_ccd(
        self,
        residue: Any,
        ccd_mol: Any,
        bond_orders: dict[tuple[int, int], int] | None = None,
    ) -> dict[int, int] | None:
        """
        Build atom mapping between one residue instance from the structure and the CCD reference molecule.

        bond_orders maps (local_i, local_j), i < j, to the structure's non-aromatic bond order. The MCS
        ignores bond orders, so symmetric atoms (e.g. carboxylate oxygens) can be swapped; among the
        equivalent matches the one agreeing best with bond_orders is chosen.

        Returns:
            dict[int, int] : {structure_atom_local_index: ccd_atom_index}
            or None if mapping fails.
        """

        res_atoms = heavy_residue_atoms(residue)

        if not res_atoms:
            return None

        # PDB text of the residue alone, built in memory: a copy of the residue in a
        # one-chain model, so the whole model is neither copied nor walked
        pdb_block = self._residue_pdb_block(residue)
        if pdb_block is None:
            return None

        rdkit_mol = Chem.MolFromPDBBlock(
            pdb_block,
            removeHs=False,
            sanitize=False
        )
        if rdkit_mol is None:
            return None

        rdkit_mol = Chem.RemoveAllHs(rdkit_mol, sanitize=False)

        if ccd_mol is None:
            return None

        params = rdFMCS.MCSParameters()
        params.AtomTyper = rdFMCS.AtomCompare.CompareElements
        params.BondTyper = rdFMCS.BondCompare.CompareAny
        params.AtomCompareParameters.MatchFormalCharge = False
        params.Timeout = 60

        mcs = rdFMCS.FindMCS([rdkit_mol, ccd_mol], params)

        if mcs.canceled or mcs.numAtoms == 0:
            return None

        structure_match = rdkit_mol.GetSubstructMatch(mcs.queryMol)
        ccd_match = ccd_mol.GetSubstructMatch(mcs.queryMol)

        if not structure_match or not ccd_match:
            return None

        if bond_orders:
            def mismatches(match: tuple[int, ...]) -> int:
                count = 0
                for query_bond in mcs.queryMol.GetBonds():
                    begin, end = query_bond.GetBeginAtomIdx(), query_bond.GetEndAtomIdx()
                    ccd_bond = ccd_mol.GetBondBetweenAtoms(ccd_match[begin], ccd_match[end])
                    ccd_order = RDKIT_BOND_ORDERS.get(ccd_bond.GetBondType()) if ccd_bond else None
                    structure_order = bond_orders.get(tuple(sorted((match[begin], match[end]))))
                    if ccd_order and structure_order and ccd_order != structure_order:
                        count += 1
                return count

            # first match wins ties, so residues without a swap keep their mapping
            structure_match = min(
                rdkit_mol.GetSubstructMatches(
                    mcs.queryMol, uniquify=False, maxMatches=MAX_SYMMETRIC_MATCHES
                ),
                key=mismatches,
                default=structure_match,
            )

        return {
            struct_idx: ccd_idx
            for struct_idx, ccd_idx in zip(structure_match, ccd_match)
        }

    def _residue_pdb_block(self, residue: Any) -> str | None:
        """PDB text of one residue as PDBIO writes it for its model (atom serial
        numbers kept, chain IDs remapped to one character, element column
        realigned), built from a copy of the residue alone.

        Returns None when the residue is not found in its model or the chain IDs
        cannot be remapped.
        """

        model = residue.get_parent().get_parent()

        # locate the residue in its model (residue -> chain -> model)
        target_chain_id = residue.get_parent().id
        target_res_id = residue.id
        target_resname = residue.resname
        model_residue = None
        for chain in model:
            if chain.id != target_chain_id:
                continue

            for res in chain:
                if res.id == target_res_id and res.resname == target_resname:
                    model_residue = res
                    break

            if model_residue is not None:
                break

        if model_residue is None:
            return None

        # PDB format allows only one-char chain IDs, so remap them before PDBIO writes the residue
        model_chain_ids = np.asarray([str(chain.id) for chain in model], dtype=object)
        chain_id_map = build_short_chain_id_map(model_chain_ids)
        if chain_id_map is None:
            logger.add(
                "Too many unique chain IDs to create a collision-free one-char PDB mapping",
                level="WARNING",
                unique_chain_count=len(set(model_chain_ids.tolist()))
            )
            return None

        chain_cp = Chain(chain_id_map[str(target_chain_id)])
        residue_cp = model_residue.copy()
        chain_cp.add(residue_cp)
        # PDBIO writes the TER record with the name and number of the chain's last
        # residue, written or not: an empty stand-in keeps it
        last_residue = model_residue.get_parent().get_unpacked_list()[-1]
        if last_residue.id != model_residue.id:
            chain_cp.add(Residue(last_residue.id, last_residue.resname, last_residue.segid))
        model_cp = Model(model.id, model.serial_num)
        model_cp.add(chain_cp)

        pdbio = PDBIO()
        pdbio.set_structure(model_cp)
        # the atoms of the residue as get_atoms() gives them (one altloc each), taken from
        # the structure PDBIO writes, so their full_ids are those save() checks
        selector = AtomSelector(
            set(
                atom.full_id for atom in pdbio.structure.get_atoms()
                if str(atom.element).strip().upper() not in HYDROGEN_ELEMENTS_BIOPYTHON
            )
        )
        handle = io.StringIO()
        pdbio.save(handle, select=selector, preserve_atom_numbering=True)
        # PDBIO shifts the element column; realign so two-letter elements (e.g. FE) parse
        pdb_block, corrected_count = align_biopython_pdb_text(handle.getvalue())
        if corrected_count:
            logger.add(
                "Corrected PDB column alignment after Biopython save",
                pdb_path=None,
                corrected_atom_records=corrected_count,
            )
        return pdb_block

    def __normalize_atom_name(self, atom_name: str) -> str:
        return str(atom_name).strip().upper()

    def _declared_disulfide_pairs(
        self,
        structure: Any,
        sulfur_indices: list[int],
        short_to_original: dict[str, str],
    ) -> list[tuple[int, int]]:
        """Sulfur index pairs of the disulfide bonds the input declares
        (input_metadata/disulfides.json, matched by original residue identity)"""

        declared = load_disulfides(disulfides_path(self.output_path))
        if not declared:
            return []
        residue_lookup = load_residue_lookup(residue_map_path(self.output_path))
        sulfur_by_residue = {
            original_identity(
                str(structure.chain_id[index]),
                int(structure.res_id[index]),
                normalize_ins_code(structure.ins_code[index]),
                short_to_original,
                residue_lookup,
            ): index
            for index in sulfur_indices
        }

        pairs = []
        for residue_1, residue_2 in declared:
            atom_1 = sulfur_by_residue.get(residue_1)
            atom_2 = sulfur_by_residue.get(residue_2)
            if atom_1 is None or atom_2 is None or atom_1 == atom_2:
                continue
            distance = float(np.linalg.norm(structure.coord[atom_1] - structure.coord[atom_2]))
            if distance > MAX_DECLARED_DISULFIDE_DISTANCE:
                logger.add_warning(
                    f"Input disulfide bond {residue_1} - {residue_2} ignored: "
                    f"S-S distance {distance:.2f} A is longer than {MAX_DECLARED_DISULFIDE_DISTANCE} A",
                )
                continue
            pairs.append(tuple(sorted((atom_1, atom_2))))
        return pairs

    def _prepare_disulfide_bonds(
        self, structure: Any, short_to_original: dict[str, str] | None = None
    ) -> np.ndarray:
        """Restore disulfide topology and return sulfur atoms to exclude from Hydride.
        Pairs declared by the input come first, then S-S bonds already in the
        structure, then a distance fallback."""

        cysteine_sulfur_indices = [
            index
            for index, (res_name, atom_name) in enumerate(
                zip(structure.res_name, structure.atom_name)
            )
            if str(res_name).strip().upper() in {"CYS", "CYX"}
            and str(atom_name).strip().upper() in {"SG", "S"}
        ]
        disulfide_mask = np.zeros(structure.array_length(), dtype=bool)

        if len(cysteine_sulfur_indices) < 2:
            return disulfide_mask

        existing_bonds = set()
        if structure.bonds is not None:
            existing_bonds = {
                frozenset((int(atom_1), int(atom_2)))
                for atom_1, atom_2 in structure.bonds.as_array()[:, :2]
            }

        sulfur_set = set(cysteine_sulfur_indices)
        explicit_pairs = sorted([
            (atom_1, atom_2)
            for atom_1, atom_2 in (
                tuple(sorted(pair)) for pair in existing_bonds
            )
            if atom_1 in sulfur_set and atom_2 in sulfur_set
        ])

        # PDBIO/Biotite intermediate writes can drop CONECT records. Use the
        # sulfur-sulfur distance as a conservative fallback for those files.
        distance_pairs = []
        for position, atom_1 in enumerate(cysteine_sulfur_indices):
            for atom_2 in cysteine_sulfur_indices[position + 1:]:
                distance = float(np.linalg.norm(
                    structure.coord[atom_1] - structure.coord[atom_2]
                ))
                if distance <= 2.7:
                    distance_pairs.append((distance, atom_1, atom_2))

        declared_pairs = self._declared_disulfide_pairs(
            structure, cysteine_sulfur_indices, short_to_original or {}
        )

        selected_pairs = []
        used_sulfur_indices = set()
        for atom_1, atom_2 in declared_pairs + explicit_pairs:
            if atom_1 not in used_sulfur_indices and atom_2 not in used_sulfur_indices:
                selected_pairs.append((atom_1, atom_2))
                used_sulfur_indices.update((atom_1, atom_2))

        for distance, atom_1, atom_2 in sorted(distance_pairs):
            if atom_1 not in used_sulfur_indices and atom_2 not in used_sulfur_indices:
                selected_pairs.append((atom_1, atom_2))
                used_sulfur_indices.update((atom_1, atom_2))
                # neither declared nor bonded: found by distance only
                identity = _Identity(structure, short_to_original or {}, self.output_path)
                logger.add(
                    f"Undeclared disulfide applied: {identity.label(atom_1)} - "
                    f"{identity.label(atom_2)}, {distance:.2f} A",
                    level="WARNING",
                    distance=round(distance, 3),
                )

        if not selected_pairs:
            return disulfide_mask

        if structure.bonds is None:
            structure.bonds = BondList(structure.array_length())

        existing_bond_pairs = {
            frozenset((int(atom_1), int(atom_2)))
            for atom_1, atom_2 in structure.bonds.as_array()[:, :2]
        }
        for atom_1, atom_2 in selected_pairs:
            if frozenset((atom_1, atom_2)) not in existing_bond_pairs:
                structure.bonds.add_bond(atom_1, atom_2, BondType.SINGLE)
            disulfide_mask[atom_1] = True
            disulfide_mask[atom_2] = True

        logger.add(
            "Prepared disulfide bonds for Hydride",
            level="INFO",
            disulfide_bond_count=len(selected_pairs),
            sulfur_atom_count=int(disulfide_mask.sum()),
        )
        return disulfide_mask

    def _declared_covalent_bonds(
        self,
        structure: Any,
        short_to_original: dict[str, str],
    ) -> list[tuple[int, int, BondType]]:
        """Atom index pairs and bond types of the covalent links the input
        declares (input_metadata/covalent_links.json), matched by original atom
        identity: both atoms present, in different residues, of elements with
        covalent radii (no metals) and at a covalent distance (as rule D1: from
        the sum of the triple-bond radii to the sum of the single-bond radii
        plus LINK_LENGTH_TOLERANCE)."""

        links = load_covalent_links(covalent_links_path(self.output_path))
        if not links:
            return []
        residue_lookup = load_residue_lookup(residue_map_path(self.output_path))
        elements = np.char.upper(np.char.strip(structure.element.astype(str)))
        identities: dict[tuple[str, int, str], tuple[str, int, str]] = {}
        index: dict[tuple[str, int, str, str, str], int] = {}
        for i in range(structure.array_length()):
            if elements[i] == "H":
                continue
            residue = (
                str(structure.chain_id[i]),
                int(structure.res_id[i]),
                normalize_ins_code(structure.ins_code[i]),
            )
            if residue not in identities:
                identities[residue] = original_identity(*residue, short_to_original, residue_lookup)
            key = (
                *identities[residue],
                str(structure.res_name[i]).strip(),
                str(structure.atom_name[i]).strip(),
            )
            index.setdefault(key, i)

        bonds = []
        for atom_1, atom_2, order in links:
            i, j = index.get(atom_1), index.get(atom_2)
            if i is None or j is None or atom_1[:3] == atom_2[:3]:
                continue
            shortest = shortest_link_length(elements[i], elements[j])
            expected = expected_link_length(elements[i], elements[j])
            if shortest is None or expected is None:
                continue
            distance = float(np.linalg.norm(structure.coord[i] - structure.coord[j]))
            if not shortest <= distance <= expected + LINK_LENGTH_TOLERANCE:
                logger.add(
                    "Declared covalent link not added to the bond list: its length is not covalent",
                    level="INFO",
                    atom_1=list(atom_1),
                    atom_2=list(atom_2),
                    distance=round(distance, 2),
                )
                continue
            bonds.append((i, j, DECLARED_LINK_BOND_TYPES.get(order, BondType.SINGLE)))
        return bonds

    def _add_declared_covalent_bonds(
        self,
        structure: Any,
        charges: np.ndarray,
        charged_by_dimorphite: np.ndarray | None,
        short_to_original: dict[str, str],
    ) -> int:
        """Add the covalent links the input declares to the bond list of a
        hydrogen-free structure (_declared_covalent_bonds) and treat their
        atoms like the inter-residual correction does: an amide C-N link with
        a single carbonyl O makes C, N and O neutral, charges set by
        Dimorphite-DL on the linked atoms are reset. A declared link that is
        in the bond list with an undefined order (a CONECT record of the
        PDB-format source structure) gets its declared order, because Hydride
        ignores atoms with such a bond. Returns the number of declared links
        found (bonds added or already present)."""

        declared = self._declared_covalent_bonds(structure, short_to_original)
        if not declared:
            return 0
        if structure.bonds is None:
            structure.bonds = BondList(structure.array_length())
        existing = {
            frozenset((int(atom_1), int(atom_2))): int(order)
            for atom_1, atom_2, order in structure.bonds.as_array()
        }
        elements = np.char.upper(np.char.strip(structure.element.astype(str)))
        oxygens = np.flatnonzero(elements == "O")
        added = 0
        for atom_1, atom_2, bond_type in declared:
            key = frozenset((atom_1, atom_2))
            if key not in existing:
                structure.bonds.add_bond(atom_1, atom_2, bond_type)
                existing[key] = int(bond_type)
                added += 1
            elif existing[key] == BondType.ANY:
                # add_bond on an existing bond only sets its type
                structure.bonds.add_bond(atom_1, atom_2, bond_type)
                existing[key] = int(bond_type)
            if {elements[atom_1], elements[atom_2]} == {"C", "N"}:
                carbon = atom_1 if elements[atom_1] == "C" else atom_2
                distances = np.linalg.norm(structure.coord[oxygens] - structure.coord[carbon], axis=1)
                carbonyl = oxygens[distances <= CARBONYL_OXYGEN_MAX_DISTANCE]
                if len(carbonyl) == 1:
                    charges[[atom_1, atom_2, int(carbonyl[0])]] = 0
            if charged_by_dimorphite is not None:
                for atom in (atom_1, atom_2):
                    if charged_by_dimorphite[atom]:
                        charges[atom] = 0
        logger.add(
            "Declared covalent links added to the bond list",
            level="INFO",
            declared_link_count=len(declared),
            added_bond_count=added,
        )
        return len(declared)

    def _log_incomplete_hetero_residues(
        self, structure: Any, ligands_dict: dict[str, dict[str, object]]
    ) -> int:
        """WARNINGs for the hetero residues (residues of ligands_dict) of a
        hydrogen-free structure that lack heavy atoms of their component in the
        pinned CCD. Hetero residues are not completed by default (only with
        --add-missing-heteroatoms). Atoms are compared by name. A missing atom
        whose CCD neighbour is bonded to another residue gets a warning of its
        own: the link probably replaced it (leaving atom, e.g. OXT of a residue
        inside a chain or the Cl of an alkylating ligand). A residue with at least
        as many heavy atoms as its component only uses other atom names and is
        not reported. A component that is not in the pinned CCD, or whose atoms
        cannot be named, is not checked and gets one warning per component name.
        Returns the number of warnings."""

        if not self.ccd_path:
            return 0
        n_atoms = structure.array_length()
        starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
        residue_of_atom = np.searchsorted(starts[:-1], np.arange(n_atoms), side="right") - 1
        linked = np.zeros(n_atoms, dtype=bool)
        if structure.bonds is not None:
            for atom_1, atom_2 in structure.bonds.as_array()[:, :2]:
                if residue_of_atom[atom_1] != residue_of_atom[atom_2]:
                    linked[[atom_1, atom_2]] = True

        warning_count = 0
        warned_components: set[str] = set()
        for start, stop in zip(starts[:-1], starts[1:]):
            residue_name = str(structure.res_name[start]).strip().upper()
            if residue_name not in ligands_dict or residue_name in {"UNX", "UNL"}:
                continue
            assignment_tool = str(ligands_dict[residue_name].get("source_tool") or "CCD")
            component, reason = _component_heavy_atoms(residue_name, str(self.ccd_path))
            if component is None:
                if residue_name not in warned_components:
                    warned_components.add(residue_name)
                    warning_count += 1
                    logger.add(
                        f"Component {residue_name} was not checked for missing atoms: {reason}.",
                        level="WARNING",
                        residue_name=residue_name,
                        assignment_tool=assignment_tool,
                    )
                continue
            atom_names = [str(name).strip().upper() for name in structure.atom_name[start:stop]]
            if len(atom_names) >= len(component):
                continue
            linked_names = {
                name for name, is_linked in zip(atom_names, linked[start:stop]) if is_linked
            }
            missing = [name for name in component if name not in atom_names]
            leaving = [name for name in missing if component[name] & linked_names]
            not_modelled = [name for name in missing if name not in leaving]
            messages = []
            if not_modelled:
                messages.append(
                    f"Heavy atom(s) {' '.join(not_modelled)} of the component are missing in the "
                    "structure and were not added."
                )
            if leaving:
                messages.append(
                    f"Heavy atom(s) {' '.join(leaving)} of the component are missing next to a bond "
                    "to another residue (probably leaving atoms) and were not added."
                )
            for message in messages:
                warning_count += 1
                logger.add(
                    message,
                    level="WARNING",
                    residue_name=residue_name,
                    chain_id=str(structure.chain_id[start]),
                    residue_id=int(structure.res_id[start]),
                    log_type="residue",
                    residue_status="warning",
                    assignment_tool=assignment_tool,
                )
        return warning_count

    def _set_oxt_carbonyls(self, structure: Any, charges: np.ndarray) -> int:
        """A residue with an OXT but no O whose C is bound to the N of another
        residue (peptide bond) uses OXT as its carbonyl O: C=OXT is a double
        bond (the CCD has C=O double, C-OXT single) and OXT is neutral. Returns
        the number of residues changed."""

        if structure.bonds is None:
            return 0
        elements = np.char.upper(np.char.strip(structure.element.astype(str)))
        starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
        changed = []
        for start, stop in zip(starts[:-1], starts[1:]):
            names = {str(structure.atom_name[k]).strip(): k for k in range(start, stop)}
            if "OXT" not in names or "O" in names or "C" not in names:
                continue
            carbon, oxt = names["C"], names["OXT"]
            neighbours, bond_types = structure.bonds.get_bonds(carbon)
            peptide = any(
                not start <= int(k) < stop and elements[k] == "N" for k in neighbours
            )
            oxt_bond = bond_types[neighbours == oxt]
            if not peptide or not len(oxt_bond) or BondType(int(oxt_bond[0])) == BondType.DOUBLE:
                continue
            structure.bonds.add_bond(carbon, oxt, BondType.DOUBLE)
            charges[oxt] = 0
            changed.append(
                f"{structure.chain_id[carbon]}/{structure.res_name[carbon]} {structure.res_id[carbon]}"
            )
        if changed:
            logger.add(
                "OXT of residues in a peptide bond is their carbonyl O (C=OXT double bond)",
                level="INFO",
                residues=changed,
            )
        return len(changed)

    def _assign_charges_to_residue_instance_from_atom_map(
        self,
        residue: Any,
        residue_atom_indices: list[int],
        formal_charge_map: dict[str, int],
        charges: np.ndarray,
        hydride_mask: np.ndarray,
        charged_by_dimorphite: np.ndarray,
        source_tool: str,
        expected_total_charge: int | None = None,
    ) -> tuple[bool, str | None]:
        """
        Assign charges directly from a atom name -> formal charges map.

        This path is used for ligands covered by the local JSON tables (cofactor
        table, curated ligand table) and does not depend on CCD or MCS mapping.
        """

        # sorted by serial to match the order of residue_atom_indices
        res_atoms = heavy_residue_atoms(residue)

        residue_atom_lookup: dict[str, tuple[int, int]] = {}

        for local_idx, structure_atom in enumerate(res_atoms):
            atom_name = self.__normalize_atom_name(structure_atom.name)

            structure_global_idx = residue_atom_indices[local_idx]

            # first occurrence of a duplicate atom name wins
            if atom_name not in residue_atom_lookup:
                residue_atom_lookup[atom_name] = (
                    local_idx,
                    structure_global_idx,
                )

            hydride_mask[structure_global_idx] = True
            charged_by_dimorphite[structure_global_idx] = False

        normalized_charge_map: dict[str, int] = {}

        # the JSON table lists only atoms with a non-zero formal charge
        for atom_name, formal_charge in formal_charge_map.items():
            try:
                normalized_charge_map[self.__normalize_atom_name(atom_name)] = int(
                    formal_charge
                )
            except (TypeError, ValueError):
                logger.add(
                    f"Skipping invalid formal charge of atom {atom_name} in curated ligand table assignment",
                    level="WARNING",
                    residue_name=str(residue.resname),
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                    source_tool=source_tool,
                )

        matched_table_atom_count = 0
        missing_table_atoms: list[str] = []

        for atom_name, formal_charge in normalized_charge_map.items():
            lookup = residue_atom_lookup.get(atom_name)

            if lookup is None:
                missing_table_atoms.append(atom_name)
                continue

            # (local atom idx, global atom idx)
            _, structure_global_idx = lookup

            charges[structure_global_idx] = float(formal_charge)

            matched_table_atom_count += 1

        is_cofactor = source_tool == COFACTOR_TABLE_TOOL
        table_label = "cofactor table" if is_cofactor else "curated ligand table"

        if normalized_charge_map and matched_table_atom_count == 0:
            return False, f"{table_label[0].upper()}{table_label[1:]} atom names did not match residue atom names"

        warning_msg = None
        if missing_table_atoms and is_cofactor:
            instance_total = int(sum(charges[index] for index in residue_atom_indices))
            warning_msg = (
                "Some cofactor table atoms are missing from the residue: "
                + ", ".join(sorted(missing_table_atoms))
                + f"; expected total charge {expected_total_charge}, instance total {instance_total}"
            )
        elif missing_table_atoms:
            warning_msg = (
                "Some curated ligand table atom names were not found in the residue: "
                + ", ".join(sorted(missing_table_atoms))
            )

        logger.add(
            f"Residue formal charges assigned from {table_label}",
            level="INFO",
            log_type="residue",
            residue_name=str(residue.resname),
            chain_id=str(residue.get_parent().id),
            residue_id=int(residue.id[1]),
            assignment_tool=source_tool,
            residue_status="assigned",
        )

        return True, warning_msg

    def _assign_charges_to_residue_instance(
        self,
        residue: Any,
        residue_atom_indices: list[int],
        ligand_obj: dict[str, object],
        charges: np.ndarray,
        hydride_mask: np.ndarray,
        charged_by_dimorphite: np.ndarray,
        bond_orders: dict[tuple[int, int], int] | None = None,
        atom_map_out: dict[int, int] | None = None,
    ) -> tuple[bool, str | None]:
        """
        Assign charges to a single residue instance using atom-level MCS mapping
        between the residue in the structure and the CCD reference molecule.
        atom_map_out, if given, receives that mapping (local heavy atom index ->
        CCD atom index), also when it is too incomplete for the charges.
        """

        # set only for ligands from the curated JSON table
        formal_charges_map = ligand_obj.get("formal_charges_map")

        # RDKit mol from CCD (possibly protonated by Dimorphite-DL)
        ccd_mol = ligand_obj.get("ligand")

        # per-atom formal charges, set only by Dimorphite-DL
        formal_charges = ligand_obj.get("formal_charges")

        source_tool = str(
            ligand_obj.get("source_tool")
            or ("LigandTable" if formal_charges_map is not None else ("CCD" if formal_charges is None else "Dimorphite-DL"))
        )

        if isinstance(formal_charges_map, dict):
            return self._assign_charges_to_residue_instance_from_atom_map(
                residue=residue,
                residue_atom_indices=residue_atom_indices,
                formal_charge_map=formal_charges_map,
                charges=charges,
                hydride_mask=hydride_mask,
                charged_by_dimorphite=charged_by_dimorphite,
                source_tool=source_tool,
                expected_total_charge=ligand_obj.get("total_charge"),
            )

        # only ligands without a CCD molecule, whose ligand message says why
        if ccd_mol is None:
            return False, None

        # CCD results carry no charge list, so read the charges from the mol
        if formal_charges is None:
            formal_charges = list(
                atom.GetFormalCharge() for atom in ccd_mol.GetAtoms()
            )

        atom_map = self._map_structure_residue_to_ccd(residue, ccd_mol, bond_orders)

        if atom_map is None:
            return False, "MCS mapping between structure residue and CCD failed"
        if atom_map_out is not None:
            atom_map_out.update(atom_map)

        res_atoms = heavy_residue_atoms(residue)

        # tolerate at most one unmapped atom; a strict full match fails on some residues
        if len(atom_map) < max(1, len(res_atoms) - 1):
            return False, (
                f"Incomplete mapping between residue and CCD atoms ({len(atom_map)}/{len(res_atoms)} atoms)"
            )

        for local_idx, structure_atom in enumerate(res_atoms):
            ccd_idx = atom_map.get(local_idx)
            if ccd_idx is None:
                continue

            structure_global_idx = residue_atom_indices[local_idx]

            charges[structure_global_idx] = formal_charges[ccd_idx]
            hydride_mask[structure_global_idx] = True
            ccd_atom = ccd_mol.GetAtomWithIdx(ccd_idx)
            charged_by_dimorphite[structure_global_idx] = (
                ccd_atom.HasProp("ChargedByDimorphite")
                and ccd_atom.GetProp("ChargedByDimorphite") == "1"
            )

        logger.add(
            "Residue formal charges assigned",
            level="INFO",
            log_type="residue",
            residue_name=str(residue.resname),
            chain_id=str(residue.get_parent().id),
            residue_id=int(residue.id[1]),
            assignment_tool=source_tool,
            residue_status="assigned",
        )

        return True, None

    def _residue_bond_orders(
        self, atoms: Any, residue_atom_indices: list[int]
    ) -> dict[tuple[int, int], int]:
        """Non-aromatic bond orders within the residue, keyed by local atom indices"""

        bond_orders: dict[tuple[int, int], int] = {}
        if atoms.bonds is None:
            return bond_orders
        local_by_global = {
            global_idx: local_idx
            for local_idx, global_idx in enumerate(residue_atom_indices)
        }
        for global_idx, local_idx in local_by_global.items():
            for other_global_idx, bond_type in zip(*atoms.bonds.get_bonds(global_idx)):
                other_local_idx = local_by_global.get(int(other_global_idx))
                order = BIOTITE_BOND_ORDERS.get(int(bond_type))
                if other_local_idx is not None and order:
                    bond_orders[tuple(sorted((local_idx, other_local_idx)))] = order
        return bond_orders

    def _has_intra_residue_bonds(self, atoms: Any, residue_atom_indices: list[int]) -> bool:
        if atoms.bonds is None:
            return False
        members = set(residue_atom_indices)
        return any(
            int(other) in members
            for index in residue_atom_indices
            for other in atoms.bonds.get_bonds(index)[0]
        )

    def _apply_sdf_bonds(
        self,
        atoms: Any,
        residue: Any,
        resname: str,
        residue_atom_indices: list[int],
        ligand_obj: dict[str, object],
        atom_map: dict[int, int],
        sdf_bonds: list[tuple[int, int, int]],
        topology_warned: set[str],
    ) -> None:
        """Bonds of one residue instance from the pinned SDF molecule.

        A multi-atom residue missing from biotite's CCD gets the bonds of the SDF
        molecule, with their orders, through the atom map of the charge
        assignment (or a map computed here for the bonds only); bonds with an
        unmapped atom are left out. They are set on atoms and appended to
        sdf_bonds as (index, index, order). A residue biotite knows keeps its
        bonds; where an SDF map exists, a different topology is warned about
        once per residue code (topology_warned)."""

        sdf_mol = ligand_obj.get("sdf_mol")
        if len(residue_atom_indices) < 2 or sdf_mol is None:
            return

        # the charge map is to the sanitised CCD molecule, whose heavy atoms are in SDF order
        ccd_mol = ligand_obj.get("ligand")
        known = biotite_knows_residue(resname)
        usable_map = bool(atom_map) and (
            ccd_mol is not None and ccd_mol.GetNumAtoms() == sdf_mol.GetNumAtoms()
        )
        if known:
            if not usable_map or resname in topology_warned:
                return
            mapped = dict(atom_map)
        else:
            mapped = (
                dict(atom_map)
                if usable_map
                else (self._map_structure_residue_to_ccd(residue, sdf_mol) or {})
            )
        if not mapped:
            return

        local_by_sdf = {sdf_idx: local for local, sdf_idx in mapped.items()}
        residue_sdf_bonds = []
        for bond in sdf_mol.GetBonds():
            local_1 = local_by_sdf.get(bond.GetBeginAtomIdx())
            local_2 = local_by_sdf.get(bond.GetEndAtomIdx())
            if local_1 is None or local_2 is None:
                continue
            order = RDKIT_BOND_ORDERS.get(bond.GetBondType())
            if order is None:
                continue
            residue_sdf_bonds.append(
                (residue_atom_indices[local_1], residue_atom_indices[local_2], order)
            )

        if known:
            biotite_pairs = {
                frozenset((residue_atom_indices[i], residue_atom_indices[j]))
                for i, j in self._residue_bonded_pairs(atoms, residue_atom_indices)
                if i in mapped and j in mapped
            }
            sdf_pairs = {frozenset((i, j)) for i, j, _ in residue_sdf_bonds}
            if biotite_pairs != sdf_pairs:
                topology_warned.add(resname)
                logger.add(
                    f"Bond topology of {resname} in the pinned CCD differs from biotite's CCD; "
                    "biotite's bonds are kept",
                    level="WARNING",
                    residue_name=resname,
                    bonds_only_in_pinned_ccd=len(sdf_pairs - biotite_pairs),
                    bonds_only_in_biotite=len(biotite_pairs - sdf_pairs),
                )
            return

        set_bonds(atoms, residue_sdf_bonds)
        sdf_bonds.extend(residue_sdf_bonds)
        if residue_sdf_bonds:
            logger.add(
                f"Bonds of {resname} taken from the pinned CCD (missing from biotite's CCD)",
                level="INFO",
                residue_name=resname,
                chain_id=str(residue.get_parent().id),
                residue_id=int(residue.id[1]),
                bond_count=len(residue_sdf_bonds),
                mapped_atom_count=len(mapped),
                residue_atom_count=len(residue_atom_indices),
            )

    def _residue_bonded_pairs(
        self, atoms: Any, residue_atom_indices: list[int]
    ) -> set[tuple[int, int]]:
        """Bonded pairs (local indices, any bond type) within the residue"""

        pairs: set[tuple[int, int]] = set()
        if atoms.bonds is None:
            return pairs
        local_by_global = {
            global_idx: local_idx
            for local_idx, global_idx in enumerate(residue_atom_indices)
        }
        for global_idx, local_idx in local_by_global.items():
            for other_global_idx in atoms.bonds.get_bonds(global_idx)[0]:
                other_local_idx = local_by_global.get(int(other_global_idx))
                if other_local_idx is not None:
                    pairs.add(tuple(sorted((local_idx, other_local_idx))))
        return pairs

    def _apply_interresidual_bond_corrections(
        self,
        protein: Any,
        structure: Any,
        charges: np.ndarray,
        hydride_mask: np.ndarray,
        charged_by_dimorphite: np.ndarray,
        serial_to_global_idx: dict[int, int],
        target_residues: list[Any],
        cofactor_charged: np.ndarray | None = None,
    ) -> None:
        """Detect and add covalent bonds between selected residues and their neighbours.

        At such a bond, charges introduced by Dimorphite-DL are reset to 0, and so are
        cofactor-table charges (cofactor_charged) when both atoms are non-metals
        (e.g. a diselenide Sec SE), so a bond to a metal keeps them.

        Biopython provides residue hierarchy and spatial search; Biotite owns the
        bond list passed to Hydride. The arrays use Biotite's atom order, so serial
        numbers are translated through ``serial_to_global_idx`` instead of assuming
        that ``serial_number - 1`` is a valid array index.
        """

        # the first residue of every nucleic-acid chain is also processed:
        # MoleculeKit may remove an atom from it, so it needs the correction
        # even though it is not a ligand
        target_residues = list(target_residues or [])
        for chain in structure.get_chains():
            chain_residues = list(chain.get_residues())
            if not chain_residues:
                continue

            first_residue = chain_residues[0]
            if (
                Polypeptide.is_nucleic(first_residue)
                and first_residue not in target_residues
            ):
                target_residues.append(first_residue)

        if not target_residues:
            logger.add(
                "No target residues found; applying bond cleanup only",
                level="DEBUG",
            )

        logger.add("Inter-residual bond correction started", level="DEBUG")

        # snapshot for rollback on failure
        original_charges = charges.copy()
        original_bond_array = (
            None
            if protein.bonds is None
            else protein.bonds.as_array().copy()
        )

        def restore_original_state() -> None:
            charges[:] = original_charges
            if original_bond_array is None:
                protein.bonds = None
            else:
                protein.bonds = BondList(
                    protein.array_length(),
                    original_bond_array,
                )

        structure_atoms_for_pdb_check = list(structure.get_atoms())
        pdb_serials = []
        for atom in structure_atoms_for_pdb_check:
            serial_number = getattr(atom, "serial_number", None)
            try:
                pdb_serials.append(int(serial_number))
            except (TypeError, ValueError):
                continue
        if len(structure_atoms_for_pdb_check) > 99999:
            logger.add(
                "Skipped inter-residual bond correction because the structure is too large for PDB serialization",
                level="WARNING",
                atom_count=len(structure_atoms_for_pdb_check),
            )
            return

        invalid_serial_numbers = []
        for atom in structure_atoms_for_pdb_check:
            serial_number = getattr(atom, "serial_number", None)
            try:
                serial_number = int(serial_number)
            except (TypeError, ValueError):
                invalid_serial_numbers.append(serial_number)
                continue

            if not 1 <= serial_number <= 99999:
                invalid_serial_numbers.append(serial_number)

        if invalid_serial_numbers:
            logger.add(
                "Skipped inter-residual bond correction because atom serial numbers are not PDB-compatible",
                level="WARNING",
                invalid_serial_number_count=len(invalid_serial_numbers),
            )
            return

        structure_atoms = [
            atom
            for atom in structure.get_atoms()
            if getattr(atom, "serial_number", None) in serial_to_global_idx
        ]
        if not structure_atoms:
            logger.add(
                "Skipped inter-residual bond correction because no structure atoms matched the serial mapping",
                level="WARNING",
            )
            return

        kdtree = NeighborSearch(structure_atoms)
        selector = AtomSelector()
        pdbio = PDBIO()
        pdbio.set_structure(structure)

        if protein.bonds is None:
            protein.bonds = BondList(protein.array_length())

        biotite_bonds_set = {
            frozenset((atom_1, atom_2))
            for atom_1, atom_2 in protein.bonds.as_array()[:, :2]
        }
        rdkit_biotite_bonds_converter = {
            Chem.BondType.SINGLE: BondType.SINGLE,
            Chem.BondType.DOUBLE: BondType.DOUBLE,
        }

        for residue in target_residues:
            residue_atoms = list(residue.get_atoms())
            if not residue_atoms:
                continue

            residue_center = residue.center_of_mass(geometric=True)
            residue_radius = max([dist(residue_center, atom.coord) for atom in residue_atoms])
            substructure_atoms = kdtree.search(
                center=residue_center,
                radius=residue_radius + 5,
                level="A",
            )
            substructure_atoms.sort(key=lambda atom: atom.serial_number)
            if not substructure_atoms:
                logger.add(
                    "Skipped inter-residual residue because its spatial substructure is empty",
                    level="WARNING",
                    residue_name=str(residue.resname),
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                )
                continue

            selector.full_ids = {atom.full_id for atom in substructure_atoms}
            # the substructure as PDB text in memory
            handle = io.StringIO()
            try:
                pdbio.save(
                    handle,
                    select=selector,
                    preserve_atom_numbering=True,
                )
            except PDBIOException as exc:
                restore_original_state()
                logger.add_exception(
                    exc,
                    message="Skipped inter-residual bond correction because PDB serialization failed",
                    residue_name=str(residue.resname),
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                )
                return

            # PDBIO shifts the element column; realign so two-letter elements (e.g. FE) parse
            pdb_block, corrected_count = align_biopython_pdb_text(handle.getvalue())
            if corrected_count:
                logger.add(
                    "Corrected PDB column alignment after Biopython save",
                    pdb_path=None,
                    corrected_atom_records=corrected_count,
                )

            rdkit_mol = Chem.MolFromPDBBlock(
                pdb_block,
                removeHs=False,
                sanitize=False,
            )
            if rdkit_mol is None:
                logger.add(
                    "RDKit could not load inter-residual bond substructure",
                    level="WARNING",
                    residue_name=str(residue.resname),
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                )
                restore_original_state()
                return

            rdkit_bonds = list(rdkit_mol.GetBonds())

            for bond in rdkit_bonds:
                ba1_serial_number = bond.GetBeginAtom().GetPDBResidueInfo().GetSerialNumber()
                ba2_serial_number = bond.GetEndAtom().GetPDBResidueInfo().GetSerialNumber()

                # Biopython/RDKit serial numbers and Biotite atom_id values
                # are one-based; use the same serial number for every lookup.
                global_idx_1 = serial_to_global_idx.get(ba1_serial_number)
                global_idx_2 = serial_to_global_idx.get(ba2_serial_number)
                if global_idx_1 is None or global_idx_2 is None:
                    logger.add(
                        "Skipped inter-residual bond because serial mapping failed",
                        level="DEBUG",
                        begin_serial_number=ba1_serial_number,
                        end_serial_number=ba2_serial_number,
                    )
                    continue

                atom_1 = next(
                    (
                        atom
                        for atom in substructure_atoms
                        if atom.serial_number == ba1_serial_number
                    ),
                    None,
                )
                atom_2 = next(
                    (
                        atom
                        for atom in substructure_atoms
                        if atom.serial_number == ba2_serial_number
                    ),
                    None,
                )
                if atom_1 is None or atom_2 is None:
                    logger.add(
                        "Skipped inter-residual bond because Biopython atom lookup failed",
                        level="DEBUG",
                        begin_serial_number=ba1_serial_number,
                        end_serial_number=ba2_serial_number,
                    )
                    continue

                residue_1 = atom_1.get_parent()
                residue_2 = atom_2.get_parent()
                if residue_1 == residue_2 or residue not in (residue_1, residue_2):
                    logger.add(
                        "Skipped bond because it is not an inter-residual bond for the current residue",
                        level="DEBUG",
                    )
                    continue

                # Neutral peptide C/N plus its single carbonyl oxygen.
                if {atom_1.element, atom_2.element} == {"N", "C"}:
                    logger.add(
                        "Detected inter-residual C-N bond",
                        level="DEBUG",
                        begin_serial_number=ba1_serial_number,
                        end_serial_number=ba2_serial_number,
                    )
                    carbon = atom_1 if atom_1.element == "C" else atom_2
                    bonded_oxygens = [
                        atom for atom in kdtree.search(
                            center=carbon.coord,
                            radius=1.3,
                            level="A"
                        ) if atom.element == "O"
                    ]
                    if len(bonded_oxygens) == 1:
                        charges[global_idx_1] = 0
                        charges[global_idx_2] = 0
                        oxygen_idx = serial_to_global_idx.get(
                            bonded_oxygens[0].serial_number
                        )
                        if oxygen_idx is not None:
                            charges[oxygen_idx] = 0
                    else:
                        logger.add(
                            "Inter-residual C-N bond has no single bonded carbonyl oxygen",
                            level="DEBUG",
                            bonded_carbonyl_oxygen_count=len(bonded_oxygens),
                        )

                # Only charges specifically introduced by Dimorphite-DL are reset.
                if charged_by_dimorphite[global_idx_1]:
                    charges[global_idx_1] = 0
                if charged_by_dimorphite[global_idx_2]:
                    charges[global_idx_2] = 0
                # and cofactor-table charges at a bond between two non-metals
                if cofactor_charged is not None and all(
                    is_non_metal_element(str(protein.element[index]).strip().upper())
                    for index in (global_idx_1, global_idx_2)
                ):
                    for index in (global_idx_1, global_idx_2):
                        if cofactor_charged[index] and charges[index] != 0:
                            logger.add(
                                "Cofactor table charge at an inter-residue bond set to 0",
                                level="INFO",
                                residue_name=str(protein.res_name[index]),
                                atom_name=str(protein.atom_name[index]),
                                old_charge=int(charges[index]),
                            )
                            charges[index] = 0

                bond_key = frozenset((global_idx_1, global_idx_2))
                if bond_key not in biotite_bonds_set:
                    bond_type = rdkit_biotite_bonds_converter.get(
                        bond.GetBondType(), BondType.ANY
                    )
                    protein.bonds.add_bond(global_idx_1, global_idx_2, bond_type)
                    biotite_bonds_set.add(bond_key)
                    logger.add(
                        "Added missing Biotite inter-residual bond",
                        level="DEBUG",
                        begin_global_index=global_idx_1,
                        end_global_index=global_idx_2,
                        bond_type=str(bond_type),
                    )

                # The protein-side neighbour is not masked here: the protein-charge
                # stage treats every masked atom as a ligand, and the second
                # Hydride stage processes all heavy atoms anyway.

            # Dimorphite-DL differs from the desired nucleic-acid treatment.
            if Polypeptide.is_nucleic(residue):
                logger.add(
                    "Processing nucleic-acid nitrogen neutralization",
                    level="DEBUG",
                    residue_name=str(residue.resname),
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                )
                for atom in residue_atoms:
                    if atom.element == "N":
                        global_idx = serial_to_global_idx.get(atom.serial_number)
                        if global_idx is not None:
                            charges[global_idx] = 0

        # Hydride cannot process unknown bond orders.
        bond_array = protein.bonds.as_array()
        unknown_order_mask = bond_array[:, 2] == BondType.ANY
        if unknown_order_mask.any():
            logger.add(
                "Converted unknown bond orders to single bonds",
                level="DEBUG",
                unknown_bond_count_converted_to_single=int(
                    unknown_order_mask.sum()
                ),
            )
            bond_array[unknown_order_mask, 2] = BondType.SINGLE
        protein.bonds = BondList(protein.bonds.get_atom_count(), bond_array)

        # Remove metallic inter-residual bonds.  Hydride should not treat
        # these coordination contacts as covalent bonds.
        metal_single_atom_ligands = {'0BE', '3CO', '3NI', '4MO', '4PU', '4TI', '6MO', 'AG', 'AL', 'AM', 'AR', 'ARS',
                                     'AU', 'AU3', 'BA', 'BR', 'BRO', 'BS3', 'CA', 'CD', 'CE', 'CF', 'CL', 'CLO', 'CO',
                                     'CR', 'CS', 'CU', 'CU1', 'CU3', 'DY', 'ER3', 'EU', 'EU3', 'F', 'FE', 'FE2', 'FLO',
                                     'GA', 'GD', 'GD3', 'HG', 'HO', 'HO3', 'IDO', 'IN', 'IOD', 'IR', 'IR3', 'K', 'KR',
                                     'LA', 'LI', 'LU', 'MG', 'MN', 'MN3', 'MO', 'NA', 'ND', 'NI', 'OS', 'OS4', 'PB',
                                     'PD', 'PR', 'PT', 'PT4', 'RB', 'RE', 'RH', 'RH3', 'RHF', 'RU', 'SB', 'SE', 'SM',
                                     'SR', 'TA0', 'TB', 'TE', 'TH', 'TL', 'U1', 'V', 'W', 'XE', 'Y1', 'YB', 'YB2', 'YT3',
                                     'ZCM', 'ZN', 'ZN2', 'ZR', 'ZTM'}
        interresidual_bonds = []
        bonds = protein.bonds.as_array()
        for a1_index, ch1, r1, a2_index, ch2, r2 in zip(bonds[:, 0],
                                                        protein.chain_id[bonds[:, 0]],
                                                        protein.res_id[bonds[:, 0]],
                                                        bonds[:, 1],
                                                        protein.chain_id[bonds[:, 1]],
                                                        protein.res_id[bonds[:, 1]]):
            if (ch1, r1) != (ch2, r2):
                interresidual_bonds.append((a1_index, a2_index))

        removed_metal_bond_count = 0
        for a1_index, a2_index in interresidual_bonds:
            if (
                protein.res_name[a1_index] in metal_single_atom_ligands
                or protein.res_name[a2_index] in metal_single_atom_ligands
            ):
                protein.bonds.remove_bond(a1_index, a2_index)
                removed_metal_bond_count += 1

        if removed_metal_bond_count:
            logger.add(
                "Removed metallic inter-residual bonds",
                level="DEBUG",
                metal_interresidual_bonds_removed=removed_metal_bond_count,
            )

        return

    def _residue_identity_key(
        self,
        residue: Any,
    ) -> tuple[str, str, int, str, str]:
        """Return a serializable identity stable across Biopython parses."""
        return (
            str(residue.get_parent().id),
            str(residue.id[0]),
            int(residue.id[1]),
            str(residue.id[2]),
            str(residue.resname),
        )

    def apply_system_prepare_water_coordinates(
        self,
        structure: Any,
        structure_path: str,
        pH: float,
        prepared_structure_path: str | None = None,
        result_reference_path: str | None = None,
        short_to_original: dict[str, str] | None = None,
    ) -> list[int]:
        """Replace the water hydrogens with MoleculeKit coordinates; return the updated water H.

        Only hydrogens are written, never the oxygen. A water takes the two H of its
        reference partner only when the partner's O lies within WATER_OXYGEN_TOLERANCE of its own O.
        prepared_structure_path: a systemPrepare result in the internal numbering
        (after_system_prepare*.pdb). result_reference_path: used when there is none, a result
        (main_results/MAIN_RESULT.*) of an earlier run in the original (author) numbering; its
        waters are matched through residue_map.json and short_to_original (chain_id_map.json).
        Without either, systemPrepare runs on the structure.
        """

        water_names = WATER_RESIDUE_NAMES
        insertion_codes = getattr(
            structure,
            "ins_code",
            np.full(structure.array_length(), "", dtype=str),
        )
        water_groups: dict[tuple[str, int, str], list[int]] = {}

        # group water atoms of the Hydride result by residue
        for index in range(structure.array_length()):
            resname = str(structure.res_name[index]).strip().upper()
            if resname not in water_names:
                continue

            key = (
                str(structure.chain_id[index]).strip(),
                int(structure.res_id[index]),
                str(insertion_codes[index]).strip(),
            )
            water_groups.setdefault(key, []).append(index)

        updated_hydrogens: list[int] = []
        if not water_groups:
            return updated_hydrogens

        # Hydride names the hydrogens of DOD (heavy water) H/H1; name them H1/H2 like HOH
        # (a metal-bound hydroxide DOD keeps one hydrogen: H1, like HOH)
        for final_indices in water_groups.values():
            if str(structure.res_name[final_indices[0]]).strip().upper() != "DOD":
                continue
            heavy_water_hydrogens = sorted(
                (
                    index
                    for index in final_indices
                    if str(structure.element[index]).strip().upper() == "H"
                ),
                key=lambda index: (str(structure.atom_name[index]), index),
            )
            if 1 <= len(heavy_water_hydrogens) <= 2:
                structure.atom_name[heavy_water_hydrogens] = ["H1", "H2"][:len(heavy_water_hydrogens)]

        try:
            with tempfile.TemporaryDirectory(
                prefix="system_prepare_water_",
                dir=self.output_path,
            ) as temporary_directory:
                identity = _Identity(structure, short_to_original or {}, self.output_path)
                # reference atoms as (chain, resid, ins code, element, name) and coordinates
                if prepared_structure_path and Path(prepared_structure_path).is_file():
                    coordinate_source = "existing systemPrepare result"
                    reference_numbering = "internal"
                    prepared_structure = Molecule(str(prepared_structure_path))
                elif result_reference_path and Path(result_reference_path).is_file():
                    coordinate_source = "earlier result"
                    reference_numbering = "original"
                    prepared_structure = None
                    reference = strucio.load_structure(str(result_reference_path), model=1)
                    reference_chains = reference.chain_id
                    reference_resids = reference.res_id
                    reference_insertion_codes = reference.ins_code
                    reference_resnames = reference.res_name
                    reference_elements = reference.element
                    reference_names = reference.atom_name
                    reference_coords = np.asarray(reference.coord)
                else:
                    coordinate_source = "new systemPrepare result"
                    reference_numbering = "internal"
                    source_suffix = Path(structure_path).suffix.lower()
                    molecule_suffix = ".cif" if source_suffix in {".cif", ".mmcif"} else ".pdb"
                    temporary_path = (
                        Path(temporary_directory) / f"hydride_result{molecule_suffix}"
                    )
                    strucio.save_structure(str(temporary_path), structure)

                    prepared_structure = Molecule(str(temporary_path))
                    rename_heavy_water_for_system_prepare(prepared_structure)
                    prepared_structure, _ = systemPrepare(
                        prepared_structure,
                        return_details=True,
                        verbose=False,
                        pH=pH,
                        hold_nonpeptidic_bonds=False,
                        ignore_ns=True,
                    )

                if prepared_structure is not None:
                    # full chain ID from SEGID when set in a prepared PDB file (chunked path),
                    # else the chain column; MoleculeKit fills SEGID of an mmCIF
                    # from label_asym_id, so it is not used for those
                    if (
                        coordinate_source == "existing systemPrepare result"
                        and Path(prepared_structure_path).suffix.lower() == ".pdb"
                    ):
                        reference_chains = prepared_chain_ids(prepared_structure)
                    else:
                        reference_chains = np.asarray(prepared_structure.chain, dtype=object)
                    reference_resids = prepared_structure.resid
                    reference_insertion_codes = getattr(
                        prepared_structure,
                        "insertion",
                        np.full(prepared_structure.numAtoms, "", dtype=str),
                    )
                    reference_resnames = prepared_structure.resname
                    reference_elements = prepared_structure.element
                    reference_names = prepared_structure.name
                    reference_coords = np.asarray(prepared_structure.coords)
                    if reference_coords.ndim == 3:
                        reference_coords = reference_coords[:, :, prepared_structure.frame]

                reference_groups: dict[tuple[str, int, str], list[int]] = {}
                for index in range(len(reference_resnames)):
                    resname = str(reference_resnames[index]).strip().upper()
                    if resname not in water_names:
                        continue

                    key = (
                        str(reference_chains[index]).strip(),
                        int(reference_resids[index]),
                        normalize_ins_code(reference_insertion_codes[index]),
                    )
                    reference_groups.setdefault(key, []).append(index)

                updated_count = 0
                skipped_count = 0
                # waters without a reference partner, and with the partner's O too far away
                unmatched_waters: list[str] = []
                distant_waters: list[str] = []

                for key, final_indices in water_groups.items():
                    final_oxygen = [
                        index
                        for index in final_indices
                        if str(structure.element[index]).strip().upper() == "O"
                    ]
                    final_hydrogens = [
                        index
                        for index in final_indices
                        if str(structure.element[index]).strip().upper() == "H"
                    ]
                    # the reference in the original numbering is matched through the
                    # residue map; without one the internal key is the original one
                    reference_key = (
                        identity.residue(final_indices[0])
                        if reference_numbering == "original"
                        else key
                    )
                    reference_indices = reference_groups.get(reference_key)
                    if reference_indices is None:
                        unmatched_waters.append(identity.residue_label(final_indices[0]))
                        skipped_count += 1
                        continue

                    reference_oxygen = [
                        index
                        for index in reference_indices
                        if str(reference_elements[index]).strip().upper() == "O"
                    ]
                    reference_hydrogens = [
                        index
                        for index in reference_indices
                        if str(reference_elements[index]).strip().upper() == "H"
                    ]

                    if (
                        len(final_oxygen) != 1
                        or len(reference_oxygen) != 1
                        or len(final_hydrogens) != 2
                        or len(reference_hydrogens) != 2
                    ):
                        skipped_count += 1
                        continue

                    oxygen_distance = float(
                        np.linalg.norm(
                            np.asarray(structure.coord[final_oxygen[0]], dtype=float)
                            - np.asarray(reference_coords[reference_oxygen[0]], dtype=float)
                        )
                    )
                    if not oxygen_distance <= WATER_OXYGEN_TOLERANCE:
                        distant_waters.append(identity.residue_label(final_indices[0]))
                        skipped_count += 1
                        continue

                    final_hydrogens.sort(
                        key=lambda index: (str(structure.atom_name[index]), index)
                    )
                    reference_hydrogens.sort(
                        key=lambda index: (str(reference_names[index]), index)
                    )
                    coordinates = reference_coords[reference_hydrogens]
                    if not np.all(np.isfinite(coordinates)):
                        skipped_count += 1
                        continue

                    structure.coord[final_hydrogens] = coordinates
                    updated_hydrogens.extend(final_hydrogens)
                    updated_count += 1

                logger.add(
                    "Water coordinates updated with MoleculeKit systemPrepare",
                    level="INFO",
                    coordinate_source=coordinate_source,
                    updated_water_count=updated_count,
                    skipped_water_count=skipped_count,
                )
                if unmatched_waters or distant_waters:
                    logger.add(
                        "Some waters did not match their reference water; "
                        "they keep the Hydride hydrogens",
                        level="WARNING",
                        coordinate_source=coordinate_source,
                        reference_file=Path(
                            prepared_structure_path
                            if reference_numbering == "internal" and prepared_structure_path
                            else result_reference_path or structure_path
                        ).name,
                        water_count=len(water_groups),
                        unmatched_water_count=len(unmatched_waters),
                        distant_water_count=len(distant_waters),
                        oxygen_tolerance_angstrom=WATER_OXYGEN_TOLERANCE,
                        unmatched_waters=unmatched_waters[:WATER_WARNING_EXAMPLES],
                        distant_waters=distant_waters[:WATER_WARNING_EXAMPLES],
                    )
        except Exception as exc:
            logger.add_exception(
                exc,
                message="MoleculeKit water coordinate update failed; keeping Hydride coordinates",
            )
        return updated_hydrogens

    def _mask_radical_centres(self, protein: Any, mask: np.ndarray) -> None:
        """Clear ``mask`` at the radical centres of hetero residues, from the pinned CCD."""

        if not self.ccd_path:
            logger.add(
                "No CCD file (HYDRA_CCD_PATH): radical centres of hetero residues not found, "
                "Hydride may add hydrogens to them",
                level="WARNING",
            )
            return
        radical_mask = radical_atom_mask(protein, self.ccd_path) & (protein.element != "H")
        if radical_mask.any():
            mask[radical_mask] = False
            logger.add(
                "Radical centres of hetero residues get no hydrogens",
                level="INFO",
                atom_count=int(radical_mask.sum()),
                residue_names=sorted({str(name) for name in protein.res_name[radical_mask]}),
            )

    def add_hs_with_hydride(
        self,
        structure_path: str,
        formal_charges_arr: list[float] | np.ndarray,
        suffix: str,
        chain_id_map_path: str | None = None,
        dimorphite_charge_mask: list[bool] | np.ndarray | None = None,
        interresidual_target_residue_keys: list[tuple[str, str, int, str, str]] | None = None,
        pH: float = 7.0,
        prepared_structure_path: str | None = None,
        has_water: bool = False,
        charge_sources: list[int] | np.ndarray | None = None,
        histidine_h_atoms: list[int] | None = None,
        optimised_structure_path: str | None = None,
        ligand_bonds_path: str | None = None,
        result_water_reference_path: str | None = None,
    ) -> FinalHydrogenation:
        """
        Add hydrogens to the whole structure with Hydride and save the final result.
        optimised_structure_path: MoleculeKit opt=True result (after_system_prepare_optimised.pdb),
        source of the water and OH/SH hydrogens (services/polar_hydrogens.py); without it the
        waters come from prepared_structure_path (or a new systemPrepare run) as before.
        histidine_h_atoms: source atom indices of the ring N carrying the H of a neutral
        His (services/histidine_tautomers.py); NE2 when a His has none.
        ligand_bonds_path: hydride/ligand_bonds.json of the ligand step (services/ligand_bonds.py):
        bonds set on the source structure and atoms that get no hydrogens; no file, nothing changes.
        result_water_reference_path: result of an earlier run (main_results/MAIN_RESULT.*, original
        numbering), the water reference of a recompute without either prepared file.
        """

        logger.add("Adding hydrogens to full structure")

        final_protein_dir = layout.main_results_dir(self.output_path)
        res_dir = layout.formal_charges_dir(self.output_path)
        os.makedirs(final_protein_dir, exist_ok=True)
        os.makedirs(res_dir, exist_ok=True)

        # loading protein with Hs on ligands
        protein = strucio.load_structure(
            structure_path,
            model=1,
            include_bonds=True,
            extra_fields=["atom_id", "b_factor", "occupancy", "charge"]
        )

        n_atoms = protein.array_length()

        # ligand bonds from the pinned CCD: the PDB intermediate keeps them
        # only as untyped CONECT records, the CIF intermediate not at all
        no_hydrogen_mask = apply_ligand_bonds(protein, load_ligand_bonds(ligand_bonds_path))

        output_structure_path = layout.main_result_path(
            self.output_path, "pdb" if suffix == "pdb" else "cif"
        )

        formal_charges_arr = np.asarray(formal_charges_arr, dtype=float)
        if formal_charges_arr.shape[0] != n_atoms:
            raise ValueError(
                f"formal_charges_arr length mismatch: expected {n_atoms}, got {formal_charges_arr.shape[0]}"
            )

        if dimorphite_charge_mask is not None:
            dimorphite_charge_mask = np.asarray(
                dimorphite_charge_mask, dtype=bool
            )
            if dimorphite_charge_mask.shape[0] != n_atoms:
                raise ValueError(
                    "dimorphite_charge_mask length mismatch: "
                    f"expected {n_atoms}, got {dimorphite_charge_mask.shape[0]}"
                )

        if charge_sources is not None:
            charge_sources = np.asarray(charge_sources, dtype=int)
            if charge_sources.shape[0] != n_atoms:
                raise ValueError(
                    "charge_sources length mismatch: "
                    f"expected {n_atoms}, got {charge_sources.shape[0]}"
                )
            write_charge_sources(layout.charge_sources_path(self.output_path), charge_sources)

        protein.set_annotation("charge", formal_charges_arr)

        # chain IDs of a CIF input remapped to 1 character for the PDB intermediate;
        # used for the disulfide lookup, the hydride warnings and restored before the final CIF save
        short_to_original: dict[str, str] = {}
        if suffix == "cif" and chain_id_map_path:
            try:
                if Path(chain_id_map_path).exists():
                    with open(chain_id_map_path, "r", encoding="utf-8") as fh:
                        chain_map_payload = json.load(fh)

                    short_to_original = chain_map_payload.get(
                        "short_to_original", {}) or {}
            except Exception as exc:
                logger.add_exception(
                    exc,
                    message="Failed to restore original chain IDs before final CIF save"
                )
                raise

        # charges set by the covalent-anchor and metal-site rules, which run after the
        # ligand stage, are kept through the corrections below: the rules win over
        # the link chemistry (e.g. +1 imidazolium, quaternary ammonium or iminium at
        # a covalent anchor; an amidate N bound to Fe(III), metal rules P6/L9)
        rule_charges = formal_charges_arr.copy()
        set_by_rules = (
            np.isin(charge_sources, (EMPIRICAL_RULE, COVALENT_RULE))
            if charge_sources is not None
            else np.zeros(n_atoms, dtype=bool)
        )

        # inter-residue bonds: gap and over-long bonds dropped, declared
        # links (with their bond orders) and Cys/Sec crosslinks added, charges at
        # the links made consistent
        prepare_interresidue_bonds(
            protein,
            formal_charges_arr,
            _Identity(protein, short_to_original, self.output_path),
            self.output_path,
            WATER_RESIDUE_NAMES,
            stage="final",
            add_declared_links=lambda: self._add_declared_covalent_bonds(
                protein, formal_charges_arr, dimorphite_charge_mask, short_to_original
            ),
        )
        protein.set_annotation("charge", formal_charges_arr)

        # every atom gets Hs except disulfide-bonded sulfurs
        mask = np.ones(n_atoms, dtype=bool)
        disulfide_mask = self._prepare_disulfide_bonds(protein, short_to_original)
        mask[disulfide_mask] = False
        # ligands without bond information
        mask[no_hydrogen_mask] = False
        # selenolates: Hydride's library gives an anionic Se an H
        mask[anionic_selenium_mask(protein, formal_charges_arr)] = False
        # radical centres of hetero residues (e.g. the N of nitric oxide, which became HNO;
        # services/radicals.py)
        self._mask_radical_centres(protein, mask)

        protein.set_annotation("hydride_mask", mask)

        # drop existing hydrogens; Hydride adds them all again
        non_h_mask = protein.element != "H"
        protein = protein[non_h_mask]
        mask = mask[non_h_mask]
        protein.set_annotation("hydride_mask", mask)
        if dimorphite_charge_mask is not None:
            dimorphite_charge_mask = dimorphite_charge_mask[non_h_mask]
        # carried through Hydride like the charge annotation; hydrogens get no source below
        if charge_sources is not None:
            protein.set_annotation("charge_source", charge_sources[non_h_mask])

        if interresidual_target_residue_keys:
            structure_parser = (
                MMCIFParser(QUIET=True)
                if Path(structure_path).suffix.lower() in {".cif", ".mmcif"}
                else PDBParser(QUIET=True)
            )
            structure = structure_parser.get_structure(
                "final_hydride_input", structure_path
            )
            serial_to_global_idx = {
                int(atom_serial): index
                for index, atom_serial in enumerate(protein.atom_id)
            }
            target_keys = {
                tuple(residue_key)
                for residue_key in interresidual_target_residue_keys
            }
            target_residues = [
                residue
                for residue in structure.get_residues()
                if self._residue_identity_key(residue) in target_keys
            ]
            correction_charges = np.asarray(protein.charge, dtype=float)
            correction_dimorphite_mask = (
                dimorphite_charge_mask
                if dimorphite_charge_mask is not None
                else np.zeros(protein.array_length(), dtype=bool)
            )
            correction_hydride_mask = np.ones(
                protein.array_length(), dtype=bool
            )
            final_interresidual_correction_args = (
                protein,
                structure,
                correction_charges,
                correction_hydride_mask,
                correction_dimorphite_mask,
                serial_to_global_idx,
                target_residues,
                (
                    protein.get_annotation("charge_source") == COFACTOR_TABLE
                    if charge_sources is not None
                    else None
                ),
            )
            # second application of the inter-residual correction; the first runs in the ligand stage
            self._apply_interresidual_bond_corrections(*final_interresidual_correction_args)
            protein.set_annotation("charge", correction_charges)
            formal_charges_arr[non_h_mask] = correction_charges

        # OXT as carbonyl O, after the correction above: it may add the peptide bond
        oxt_charges = np.array(protein.charge, dtype=float)
        if self._set_oxt_carbonyls(protein, oxt_charges):
            protein.set_annotation("charge", oxt_charges)
            formal_charges_arr[non_h_mask] = oxt_charges

        # the charges of the rules again (see rule_charges above)
        if set_by_rules.any():
            formal_charges_arr[set_by_rules] = rule_charges[set_by_rules]
            protein.set_annotation("charge", formal_charges_arr[non_h_mask])

        # the covalent cutoff again over the final bond list: RDKit proximity bonds
        # of the correction above and anything biotite re-created
        filter_interresidue_bonds(
            protein,
            _Identity(protein, short_to_original, self.output_path),
            self.output_path,
            stage="final",
            disulfide_mask=disulfide_mask[non_h_mask],
        )

        # bond orders of covalent links between protein and hetero residues
        # (covalent-anchor rule H1), kept in the written result
        covalent_anchors = prepare_covalent_partner_bonds(
            protein, self.output_path, short_to_original, self.ccd_path
        )

        # His tautomers: charges and the ring double bond Hydride needs, restored after it;
        # a neutral His with a covalently bound ND1 keeps ND1 +1 / NE2 -1 and its bonds
        source_indices = np.flatnonzero(non_h_mask)
        histidine_h_mask = np.zeros(n_atoms, dtype=bool)
        histidine_h_mask[[i for i in (histidine_h_atoms or []) if 0 <= i < n_atoms]] = True
        swapped_histidines, histidine_h = prepare_histidines(
            protein,
            set(np.flatnonzero(histidine_h_mask[non_h_mask]).tolist()),
            keep=substituted_histidines_to_keep(protein, covalent_anchors),
        )
        formal_charges_arr[non_h_mask] = protein.charge
        write_histidine_tautomers(
            layout.histidine_tautomers_path(self.output_path),
            [int(source_indices[index]) for index in histidine_h],
        )

        # Hydride fragments for protonation states set by the metal-site rules
        # (rule H3; None: Hydride's standard library)
        fragment_library = None
        if charge_sources is not None:
            fragment_library = extended_fragment_library(
                protein, protein.get_annotation("charge_source") == EMPIRICAL_RULE
            )

        # adding hydrogens to whole protein; hydride warnings also go to the log file
        protein_h, warning_messages = add_hydrogen_with_warnings(
            protein,
            mask,
            Path(self.output_path) / "hydride_whole_structure.log",
            fragment_library=fragment_library,
        )
        hydride_warnings = map_hydride_warnings(
            warning_messages,
            protein,
            mask,
            stage="final",
            output_dir=self.output_path,
            short_to_original=short_to_original,
        )
        log_hydride_warnings(hydride_warnings, stage="final")
        restore_histidines(protein_h, swapped_histidines)
        # charges, hydrogens and bond orders at the covalent links of the
        # structure as it is written (covalent-anchor rule H2)
        check_covalent_anchor_valences(protein_h, self.output_path, short_to_original, self.ccd_path)

        use_optimised = bool(
            optimised_structure_path and Path(optimised_structure_path).is_file()
        )
        transferred_hydrogens: list[int] = []
        if has_water:
            transferred_hydrogens += self.apply_system_prepare_water_coordinates(
                structure=protein_h,
                structure_path=structure_path,
                pH=pH,
                prepared_structure_path=(
                    optimised_structure_path if use_optimised else prepared_structure_path
                ),
                result_reference_path=result_water_reference_path,
                short_to_original=load_short_to_original(chain_id_map_path),
            )
        else:
            logger.add(
                "Skipped MoleculeKit water coordinate update; no water detected",
                level="INFO",
            )
        # OH/SH hydrogens of the groups pdb2pqr optimises
        if use_optimised:
            try:
                transferred_hydrogens += transfer_optimised_hydrogens(
                    protein_h, optimised_structure_path
                ).tolist()
            except Exception as exc:
                logger.add_exception(
                    exc,
                    message="Polar hydrogen transfer from MoleculeKit failed; keeping Hydride coordinates",
                )

        # hydrogens of metal-bound donors turned away from the metal (rules H1, H2);
        # after the water update, which would overwrite them
        metal_donors = place_metal_site_hydrogens(
            protein_h, self.output_path, short_to_original, ccd_path=self.ccd_path
        )

        # every other rotatable terminal group relaxed around that network; contacts left are warned about
        relax_polar_network(
            protein_h,
            np.asarray(transferred_hydrogens, dtype=int),
            metal_donors,
            _Identity(protein_h, short_to_original, self.output_path),
            water_mask=np.isin(np.char.upper(np.char.strip(protein_h.res_name.astype(str))), list(WATER_RESIDUE_NAMES)),
        )

        # impossible valences and H clashes left after hydrogenation: warnings only
        log_valence_problems(
            valence_problems(protein_h),
            _Identity(protein_h, short_to_original, self.output_path),
            stage="final",
        )

        formal_charges_path = layout.formal_charges_path(self.output_path)
        np.save(str(formal_charges_path), formal_charges_arr)

        # final per-atom charges of the written structure (hydrogens 0), keyed
        # after the chain ID restore below; the OutputFinalizer writes them
        final_charges = np.where(
            protein_h.element == "H", 0.0, np.asarray(protein_h.charge, dtype=float)
        )

        # delete charge annotation as then moleculekit is unable to load protein with this annotation
        protein_h.del_annotation("charge")

        final_charge_sources = None
        if charge_sources is not None:
            final_charge_sources = np.where(
                hydrogen_mask(protein_h.element),
                NO_SOURCE,
                np.asarray(protein_h.get_annotation("charge_source"), dtype=int),
            )
            protein_h.del_annotation("charge_source")

        # if CIF was temporarily remapped to one-char chain ids during PDB workflow,
        # restore original multi-char ids before writing final CIF result
        if short_to_original:
            self._apply_chain_id_map(protein_h, short_to_original)

        # final cleanup: hydride leaves added hydrogens with atom_id 0, so give
        # every atom a unique serial; PDB CONECT records are written from these
        self._reset_atom_ids_sequentially(protein_h)

        # (chain_id, res_id, ins_code, res_name, atom_name) -> charge, with the
        # chain IDs of the file actually written
        final_atom_charges = [
            (
                (
                    str(protein_h.chain_id[i]),
                    int(protein_h.res_id[i]),
                    str(protein_h.ins_code[i]),
                    str(protein_h.res_name[i]),
                    str(protein_h.atom_name[i]),
                ),
                float(final_charges[i]),
            )
            for i in range(protein_h.array_length())
        ]
        # same keys as final_atom_charges; the OutputFinalizer writes them in file order
        final_atom_charge_sources = (
            [
                (key, int(code))
                for (key, _), code in zip(final_atom_charges, final_charge_sources)
            ]
            if final_charge_sources is not None
            else None
        )

        # final bond list as (atom key, atom key, int(BondType)), same keys
        # as final_atom_charges; the OutputFinalizer writes _chem_comp_bond from it
        final_bonds = []
        if protein_h.bonds is not None:
            atom_keys = [key for key, _ in final_atom_charges]
            final_bonds = [
                (atom_keys[int(i)], atom_keys[int(j)], int(bond_type))
                for i, j, bond_type in protein_h.bonds.as_array()
            ]

        # saving output structure; above 99,999 atoms plain PDB serials wrap and
        # CONECT records become ambiguous, hybrid-36 keeps the serials unique
        save_options = (
            {"hybrid36": True}
            if suffix == "pdb" and protein_h.array_length() > 99999
            else {}
        )
        strucio.save_structure(
            str(output_structure_path), protein_h, **save_options
        )

        return FinalHydrogenation(
            result_path=str(output_structure_path),
            final_atom_charges=final_atom_charges,
            final_bonds=final_bonds,
            final_atom_charge_sources=final_atom_charge_sources,
            formal_charges_path=str(formal_charges_path),
            formal_charges=formal_charges_arr.tolist(),
            hydride_warnings=hydride_warnings,
        )

    def add_hs_to_ligands_only_with_hydride(
        self,
        structure_path: str,
        ligands_dict: dict[str, dict[str, object]],
        suffix: str,
        pH: float,
    ) -> LigandHydrogenation:
        """
        Add hydrogens only to ligands of a PDB/mmCIF structure.

        ligands_dict maps residue names to protonated ligand data. The phosphates of
        modified nucleotides are charged by the nucleotide phosphate rule at pH. The result is
        written as PDB, except for CIF inputs with >= 100000 atoms or chain IDs
        that cannot be remapped to one character, which stay CIF.
        """

        logger.add("Adding hydrogens to ligands with Hydride")

        res_dir = layout.hydride_dir(self.output_path)
        os.makedirs(res_dir, exist_ok=True)

        hydride_mask_path = layout.hydride_mask_path(self.output_path)
        charges_path = layout.ligand_charges_path(self.output_path)
        chain_id_map_path = layout.chain_id_map_path(self.output_path)

        protein = strucio.load_structure(
            structure_path,
            model=1,
            include_bonds=True,
            # extra fields for cif files, else it would show error
            extra_fields=["atom_id", "b_factor", "occupancy", "charge"]
        )

        # Hydride fails if the input already contains hydrogens
        if hasattr(protein, "element") and protein.element is not None:
            non_h_mask = protein.element != "H"
        else:
            non_h_mask = np.array(
                [not str(name).startswith("H") for name in protein.atom_name]
            )

        protein_without_hydrogens = protein[non_h_mask]

        n_atoms = protein_without_hydrogens.array_length()

        # small CIF inputs go through a PDB intermediate for performance
        if suffix == "pdb" or n_atoms < 100000:
            output_format = "pdb"
        else:
            output_format = "cif"

        output_structure_path = layout.source_structure_path(self.output_path, output_format)
        chain_id_remapped = False
        chain_id_map = None

        charges = np.zeros(n_atoms, dtype=float)
        hydride_mask = np.zeros(n_atoms, dtype=bool)
        # Retain the source of each charge only until inter-residual corrections
        # have been applied.  It is deliberately not persisted as output data.
        charged_by_dimorphite = np.zeros(n_atoms, dtype=bool)

        # Biopython parse for residue processing
        if suffix == "pdb":
            parser = PDBParser(QUIET=True)
        else:
            parser = MMCIFParser(QUIET=True)

        structure = parser.get_structure("input_structure", structure_path)

        # atom serial -> index in the hydrogen-free array
        serial_to_global_idx = {}
        if hasattr(protein_without_hydrogens, "atom_id"):
            for idx, atom_serial in enumerate(protein_without_hydrogens.atom_id):
                try:
                    serial_to_global_idx[int(atom_serial)] = idx
                except Exception as exc:
                    logger.add_exception(
                        exc,
                        message="Failed to convert atom serial to integer"
                    )

        warnings = []
        successfully_mapped_ligand_residues = []
        has_water = False

        # per-atom flags of the hydrogen-free array, the SDF bonds of
        # residues missing from biotite's CCD and the atoms that get no hydrogens
        identity = _Identity(protein_without_hydrogens, {}, self.output_path)
        cofactor_atoms = np.zeros(n_atoms, dtype=bool)
        unassigned_atoms = np.zeros(n_atoms, dtype=bool)
        no_hydrogen_atoms = np.zeros(n_atoms, dtype=bool)
        sdf_bonds: list[tuple[int, int, int]] = []
        topology_warned: set[str] = set()

        def residue_warning(message: str, resname: str, index: int, tool: str) -> None:
            warnings.append(message)
            logger.add(
                message,
                level="WARNING",
                log_type="residue",
                residue_status="warning",
                assignment_tool=tool,
                **original_residue_fields(resname, *identity.residue(index)),
            )

        for residue in structure.get_residues():
            resname = residue.resname.strip().upper()

            if resname in WATER_RESIDUE_NAMES:
                has_water = True

            if resname not in ligands_dict:
                continue

            ligand_obj = ligands_dict[resname]

            # input hydrogens are not in the hydrogen-free array
            res_atoms = heavy_residue_atoms(residue)

            residue_atom_indices = []

            for atom in res_atoms:
                serial = getattr(atom, "serial_number", None)
                if serial is None:
                    continue
                global_idx = serial_to_global_idx.get(int(serial))

                if global_idx is not None:
                    residue_atom_indices.append(global_idx)

            ok = False
            atom_map: dict[int, int] = {}
            all_mapped = len(residue_atom_indices) == len(res_atoms)

            # UNX/UNL are placeholder residues with unknown chemistry
            if resname in {"UNX", "UNL"}:
                warning_msg = "Skipping unknown residue"
                warnings.append(warning_msg)
                logger.add(
                    warning_msg,
                    level="WARNING",
                    residue_name=resname,
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                    log_type="residue",
                    residue_status="skipped",
                    assignment_tool="CCD",
                )
            elif not all_mapped:
                warning_msg = "Could not map all structure atoms to array indices"
                warnings.append(warning_msg)
                logger.add(
                    warning_msg,
                    level="WARNING",
                    residue_name=resname,
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                    log_type="residue",
                    residue_status="warning",
                    assignment_tool="CCD",
                )
            else:
                # fills charges, hydride_mask and charged_by_dimorphite in place
                ok, msg = self._assign_charges_to_residue_instance(
                    residue=residue,
                    residue_atom_indices=residue_atom_indices,
                    ligand_obj=ligand_obj,
                    charges=charges,
                    hydride_mask=hydride_mask,
                    charged_by_dimorphite=charged_by_dimorphite,
                    bond_orders=self._residue_bond_orders(
                        protein_without_hydrogens, residue_atom_indices
                    ),
                    atom_map_out=atom_map,
                )

                # bonds of a residue missing from biotite's CCD, from the pinned SDF,
                # set before the charge consistency check and the inter-residue preparation
                self._apply_sdf_bonds(
                    protein_without_hydrogens,
                    residue,
                    resname,
                    residue_atom_indices,
                    ligand_obj,
                    atom_map,
                    sdf_bonds,
                    topology_warned,
                )
                bond_orders = self._residue_bond_orders(
                    protein_without_hydrogens, residue_atom_indices
                )

                # an anionic O/S with a double bond means charges and bond orders disagree
                inconsistent_atoms = sorted({
                    res_atoms[local_idx].get_id()
                    for pair, order in bond_orders.items()
                    if order == 2
                    for local_idx in pair
                    if res_atoms[local_idx].element in ("O", "S")
                    and charges[residue_atom_indices[local_idx]] < 0
                })
                consistency_msg = (
                    "Negatively charged atoms with a double bond: " + ", ".join(inconsistent_atoms)
                    if inconsistent_atoms
                    else None
                )

                # the ligand-level message (charges_services) and this instance's own problem
                for warning_msg in filter(None, (ligand_obj.get("message"), msg, consistency_msg)):
                    warnings.append(warning_msg)
                    logger.add(
                        warning_msg,
                        level="WARNING",
                        residue_name=resname,
                        chain_id=str(residue.get_parent().id),
                        residue_id=int(residue.id[1]),
                        log_type="residue",
                        residue_status="warning",
                        assignment_tool=str(ligand_obj.get("source_tool") or "CCD"),
                    )

            if not residue_atom_indices:
                continue
            first_index = residue_atom_indices[0]

            # no bond information anywhere: no hydrogens, charge 0
            if (
                len(res_atoms) > 1
                and not biotite_knows_residue(resname)
                and not self._has_intra_residue_bonds(protein_without_hydrogens, residue_atom_indices)
            ):
                ok = False
                charges[residue_atom_indices] = 0.0
                hydride_mask[residue_atom_indices] = False
                charged_by_dimorphite[residue_atom_indices] = False
                no_hydrogen_atoms[residue_atom_indices] = True
                residue_warning(
                    f"Ligand {resname} has no bond information ("
                    + (
                        "not in biotite's CCD, and its pinned CCD molecule could not be mapped"
                        if ligand_obj.get("sdf_mol") is not None
                        else "not in the pinned CCD or biotite's CCD"
                    )
                    + "); no hydrogens added",
                    resname,
                    first_index,
                    str(ligand_obj.get("source_tool") or "CCD"),
                )

            if ok and ligand_obj.get("source_tool") == COFACTOR_TABLE_TOOL:
                cofactor_atoms[residue_atom_indices] = True
                for warning_msg in ligand_obj.get("instance_warnings") or []:
                    residue_warning(warning_msg, resname, first_index, COFACTOR_TABLE_TOOL)

            if ok:
                successfully_mapped_ligand_residues.append(residue)
            elif resname not in WATER_RESIDUE_NAMES:
                unassigned_atoms[residue_atom_indices] = True
                residue_warning(
                    f"Ligand {resname} has no formal charge assignment (no table, CCD or "
                    "Dimorphite-DL assignment); its atoms are left at charge 0",
                    resname,
                    first_index,
                    "Unassigned",
                )

        if warnings:
            logger.add(
                "Hydride ligand mapping produced warnings",
                level="INFO",
                warning_count=len(warnings)
            )
            print("--- ligand charge mapping warnings ---") # delete
            for w in warnings:
                print(w)

        # inter-residue bonds, declared links with their bond orders;
        # chain IDs are the original ones here
        prepare_interresidue_bonds(
            protein_without_hydrogens,
            charges,
            _Identity(protein_without_hydrogens, {}, self.output_path),
            self.output_path,
            WATER_RESIDUE_NAMES,
            stage="ligands",
            add_declared_links=lambda: self._add_declared_covalent_bonds(
                protein_without_hydrogens, charges, charged_by_dimorphite, {}
            ),
        )

        # detect covalent bonds between mapped ligands and their neighbours
        interresidual_correction_args = (
            protein_without_hydrogens,
            structure, # Biopython parse of the input
            charges,
            hydride_mask,
            charged_by_dimorphite,
            serial_to_global_idx,
            successfully_mapped_ligand_residues,
            cofactor_atoms,
        )
        self._apply_interresidual_bond_corrections(*interresidual_correction_args)
        # OXT as carbonyl O, after the correction: it may add the peptide bond
        self._set_oxt_carbonyls(protein_without_hydrogens, charges)
        # the covalent cutoff again, over the RDKit proximity bonds just added
        filter_interresidue_bonds(
            protein_without_hydrogens,
            _Identity(protein_without_hydrogens, {}, self.output_path),
            self.output_path,
            stage="ligands",
        )
        # hetero residues are not completed by default (--add-missing-heteroatoms); after the links are
        # in the bond list, so atoms replaced by a link are reported as leaving atoms
        self._log_incomplete_hetero_residues(protein_without_hydrogens, ligands_dict)

        # phosphates of ligand-step nucleotides (modified nucleotides) by the rule of the
        # protein step, in place of their CCD / Dimorphite-DL charges
        phosphate_charges = nucleic_acid_phosphate_charges(
            protein_without_hydrogens.chain_id,
            protein_without_hydrogens.res_id,
            protein_without_hydrogens.res_name,
            protein_without_hydrogens.atom_name,
            protein_without_hydrogens.coord,
            hydride_mask,
            pH,
            ligand_step=True,
        )
        phosphate_atoms = np.zeros(n_atoms, dtype=bool)
        phosphate_atoms[
            phosphate_group_atoms(
                protein_without_hydrogens.chain_id,
                protein_without_hydrogens.res_id,
                protein_without_hydrogens.res_name,
                protein_without_hydrogens.atom_name,
                phosphate_charges.keys(),
            )
        ] = True
        charges[phosphate_atoms] = 0.0
        charged_by_dimorphite[phosphate_atoms] = False
        for index, (formal_charge, _) in phosphate_charges.items():
            charges[index] = float(formal_charge)

        protein_without_hydrogens.set_annotation("charge", charges)
        protein_without_hydrogens.set_annotation("hydride_mask", hydride_mask)

        # adding hydrogens to ligand molecules; hydride warnings also go to the log file
        # (hydride_mask stays the ligand mask of the protein step; Hydride gets no selenolate)
        ligand_hydride_input_mask = hydride_mask & ~anionic_selenium_mask(
            protein_without_hydrogens, charges
        )
        protein_h, warning_messages = add_hydrogen_with_warnings(
            protein_without_hydrogens,
            ligand_hydride_input_mask,
            Path(self.output_path) / "hydride_ligands.log",
        )
        # chain IDs are still the original ones here (the 1-character remap comes later)
        hydride_warnings = map_hydride_warnings(
            warning_messages,
            protein_without_hydrogens,
            ligand_hydride_input_mask,
            stage="ligands",
            output_dir=self.output_path,
        )
        log_hydride_warnings(hydride_warnings, stage="ligands")

        # getting updated charges and mask arrays (extended because of new Hs)
        new_hydride_mask = protein_h.hydride_mask
        new_charges = protein_h.get_annotation("charge")
        dimorphite_charge_by_atom_id = {
            int(atom_id): bool(charged_by_dimorphite[index])
            for index, atom_id in enumerate(protein_without_hydrogens.atom_id)
        }
        new_dimorphite_charge_mask = np.asarray(
            [
                dimorphite_charge_by_atom_id.get(int(atom_id), False)
                for atom_id in protein_h.atom_id
            ],
            dtype=bool,
        )
        # index in the hydrogen-free array -> index in protein_h (and the saved file);
        # hydrogens added by Hydride have atom ID 0
        source_index_by_atom_id = {
            int(atom_id): index
            for index, atom_id in enumerate(protein_without_hydrogens.atom_id)
        }
        new_index_of_source = np.full(n_atoms, -1, dtype=int)
        for new_index, atom_id in enumerate(protein_h.atom_id):
            source_index = source_index_by_atom_id.get(int(atom_id))
            if int(atom_id) != 0 and source_index is not None:
                new_index_of_source[source_index] = new_index

        def carried(flags: np.ndarray) -> np.ndarray:
            new_flags = np.zeros(protein_h.array_length(), dtype=bool)
            indices = new_index_of_source[np.flatnonzero(flags)]
            new_flags[indices[indices >= 0]] = True
            return new_flags

        # source of each atom's formal charge, in the order of the saved file
        curated_residue_names = [
            name
            for name, ligand_obj in ligands_dict.items()
            if isinstance(ligand_obj.get("formal_charges_map"), dict)
        ]
        charge_sources = build_charge_sources(
            elements=protein_h.element,
            ligand_mask=new_hydride_mask,
            curated_mask=np.isin(
                [str(name).strip().upper() for name in protein_h.res_name],
                curated_residue_names,
            ),
            dimorphite_mask=new_dimorphite_charge_mask,
            cofactor_mask=carried(cofactor_atoms),
            unassigned_mask=carried(unassigned_atoms),
        )
        # the phosphate rule's atoms, labelled as for standard nucleotides
        charge_sources[carried(phosphate_atoms)] = MOLECULEKIT

        # the charge annotation breaks saving / MoleculeKit loading
        protein_h.del_annotation("charge")

        # restoring source values for existing atoms and using format defaults for hydrogens added by Hydride
        self._restore_annotation_by_atom_id(
            structure=protein_h,
            source_structure=protein_without_hydrogens,
            annotation_name="b_factor",
            default_value=0.0,
        )
        self._restore_annotation_by_atom_id(
            structure=protein_h,
            source_structure=protein_without_hydrogens,
            annotation_name="occupancy",
            default_value=1.0,
        )

        # if original input is CIF but this step outputs PDB,
        # remap potentially multi-char chain IDs to one-char IDs for PDB compatibility
        if suffix == "cif" and output_format == "pdb":
            chain_ids = self._get_chain_id_array(protein_h)

            if chain_ids is not None:
                has_multi_char_chain_id = any(
                    len(str(cid)) > 1 for cid in chain_ids
                )

                if has_multi_char_chain_id:
                    chain_id_map = build_short_chain_id_map(chain_ids)

                    if chain_id_map is None:
                        warning_msg = (
                            "Too many unique chain IDs for PDB one-char chain encoding; "
                            "switching ligand-only output to CIF."
                        )
                        logger.add(warning_msg, level="WARNING")
                        output_format = "cif"
                        output_structure_path = layout.source_structure_path(
                            self.output_path, output_format
                        )
                    else:
                        self._apply_chain_id_map(protein_h, chain_id_map)

                        chain_id_remapped = True

                        short_to_original = {
                            short_id: original_id
                            for original_id, short_id in chain_id_map.items()
                        }

                        with open(chain_id_map_path, "w", encoding="utf-8") as file:
                            json.dump(
                                    {
                                        "original_to_short": chain_id_map,
                                        "short_to_original": short_to_original
                                    },
                                    file,
                                    indent=2
                                )

        # final cleanup -> make atom serials monotonic again before saving
        self._reset_atom_ids_sequentially(protein_h)

        interresidual_target_residue_keys = [
            self._residue_identity_key(residue)
            for residue in successfully_mapped_ligand_residues
        ]
        if chain_id_remapped and chain_id_map is not None:
            interresidual_target_residue_keys = [
                (
                    chain_id_map.get(residue_key[0], residue_key[0]),
                    *residue_key[1:],
                )
                for residue_key in interresidual_target_residue_keys
            ]

        strucio.save_structure(str(output_structure_path), protein_h)

        np.save(str(hydride_mask_path), new_hydride_mask)
        np.save(str(charges_path), new_charges)

        # SDF bonds and no-hydrogen atoms, in the order of the saved file,
        # read again by the final Hydride step of the run and of a recompute
        if sdf_bonds or no_hydrogen_atoms.any():
            mapped_bonds = [
                (int(new_index_of_source[i]), int(new_index_of_source[j]), order)
                for i, j, order in sdf_bonds
                if new_index_of_source[i] >= 0 and new_index_of_source[j] >= 0
            ]
            mapped_no_hydrogens = [
                int(index)
                for index in new_index_of_source[np.flatnonzero(no_hydrogen_atoms)]
                if index >= 0
            ]
            write_ligand_bonds(
                layout.ligand_bonds_path(self.output_path), mapped_bonds, mapped_no_hydrogens
            )

        # inputs of the final hydrogenation step, reused by manual recomputation
        np.save(str(layout.dimorphite_charge_mask_path(self.output_path)), new_dimorphite_charge_mask)
        with open(layout.interresidual_targets_path(self.output_path), "w", encoding="utf-8") as file:
            json.dump([list(key) for key in interresidual_target_residue_keys], file, indent=2)

        logger.add(
            "Ligand-only hydrogenation completed",
            output_protein=str(output_structure_path),
            output_format=output_format,
        )

        return LigandHydrogenation(
            source_structure_path=str(output_structure_path),
            source_structure_format=output_format,
            hydride_mask_path=str(hydride_mask_path),
            charges_path=str(charges_path),
            chain_id_map_path=(
                str(chain_id_map_path)
                if chain_id_remapped and chain_id_map is not None
                else None
            ),
            charge_sources=charge_sources,
            dimorphite_charge_mask=new_dimorphite_charge_mask,
            interresidual_target_residue_keys=interresidual_target_residue_keys,
            has_water=has_water,
            hydride_warnings=hydride_warnings,
        )

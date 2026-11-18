import json
import os
from pathlib import Path
from typing import Any
from pprint import pprint

import numpy as np

from biotite.structure import AtomArrayStack, check_res_id_continuity
from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare

from Bio import PDB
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
# residue names follow the MoleculeKit convention.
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

from biotite.structure.io import pdbx as biotite_mmCIF
from biotite.structure.io import load_structure, save_structure

from pdbfixer import PDBFixer

from openmm.app import PDBFile as openmm_PDB, PDBxFile
from services.logger_services import logger
from services.hydride_services import build_short_chain_id_map
from services.input_metadata import (
    RESIDUE_MAP_VERSION,
    build_residue_map,
    internal_residue_ids,
    write_residue_map,
)


class ProteinService:
    """
    Service responsible for loading and adding hydrogens to proteins using moleculekit.
    """

    def __init__(self, output_dir: str = "./results") -> None:
        self.output_dir = Path(output_dir)
        self.prepared_structure_path: str | None = None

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

            # if it already exists, return key:value, if not, insert
            lookup.setdefault(key, {
                "atom_index": i,
                "chain": chain,
                "resid": int(mol.resid[i]),
                "resname": str(mol.resname[i]),
                "atom_name": str(mol.name[i]),
            })

        return lookup

    def pdb_or_mmcif(self, structure_path: str) -> str:
        """
        Function for checking if given file is .pdb or .cif
        """

        logger.add("Detecting input structure format")

        suffix = None

        if Path(structure_path).suffix == ".pdb":
            suffix = "pdb"

        if Path(structure_path).suffix == ".cif":
            suffix = "cif"
        
        if suffix is None:
            logger.add(
                "Unsupported input file suffix",
                level="ERROR",
                path=structure_path,
                suffix=str(Path(structure_path).suffix)
            )
            raise RuntimeError("Input file should be .pdb or .mmcif file!")
        
        logger.add("Input structure format detected", suffix=suffix)

        return suffix

    def normalize_residue_ids_with_biotite(
        self,
        structure_path: str,
        suffix: str,
        original_residues: list[dict[str, Any]] | None = None,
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
        """

        logger.add("Normalizing residue IDs with Biotite")

        # input path and file structure
        source_path = Path(structure_path)
        normalized_dir = self.output_dir / "normalized_input"
        normalized_dir.mkdir(parents=True, exist_ok=True)
        normalized_path = normalized_dir / (
            f"{source_path.stem}_continuous_res_ids.{suffix}"
        )

        # --------- checking and repairing residues idxs ---------
        try:
            # loading structure properly
            # special loading for cif proteins because of special fields
            if suffix == "cif": # for cif proteins
                source_cif = biotite_mmCIF.CIFFile.read(str(source_path))
                atom_site = source_cif.block["atom_site"]

                # all cif fields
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
                # non-standard and non-optinal fields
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
                
                # all optional fields + custom fields
                extra_fields.extend(custom_fields)

                # loading structure with all possible fields
                structure = biotite_mmCIF.get_structure(
                    source_cif,
                    use_author_fields=True,
                    extra_fields=extra_fields,
                )
            else:
                structure = load_structure(str(source_path)) # for pdb proteins

            discontinuities_before = check_res_id_continuity(structure)

            # unique internal numbering; the map joins it to the original identity
            first_model = structure[0] if isinstance(structure, AtomArrayStack) else structure
            internal_ids = internal_residue_ids(first_model)
            residue_map = build_residue_map(
                first_model, internal_ids, original_residues, suffix
            )
            structure.set_annotation("res_id", internal_ids)
            structure.set_annotation(
                "ins_code", np.full(structure.array_length(), "", dtype="<U1")
            )

            # proper saving for pdb and cif files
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

            # log warning when there is a problem with idxs after the fix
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
            self.__write_identity_residue_map(source_path, suffix, original_residues)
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

        # init
        source_path = Path(protein)
        prepared_path = Path(res_dir) / f"{source_path.stem}_model_1_for_pdbfixer.cif"

        # loading structure with biotite and selecting only 1st model
        structure = load_structure(str(source_path), model=1)

        # saving structure with biotite
        save_structure(str(prepared_path), structure)

        logger.add(
            "Prepared single-model mmCIF for PDBFixer",
            source_path=str(source_path),
            prepared_path=str(prepared_path),
        )

        return str(prepared_path)

    def __count_biopython_atoms(self, structure: Any) -> int:
        return sum(1 for _ in structure.get_atoms())

    def __count_biotite_atoms(self, structure: Any) -> int:
        if hasattr(structure, "array_length"):
            return int(structure.array_length())
        return int(len(structure))

    def __align_biopython_pdb_records(self, pdb_path: str | Path) -> int:
        """Restore strict PDB column alignment after a Biopython PDBIO write.

        The installed PDBIO writer emits 79-character ATOM/HETATM records:
        its segment-ID/element portion is shifted left by one column.  Tools
        such as Biotite read the element exclusively from columns 77-78, so a
        two-character element (e.g. ``SE``) is otherwise read as ``E``.

        Only 79-character atom records are changed.  All other records and
        fields remain unchanged.
        """
        path = Path(pdb_path)
        corrected_count = 0
        aligned_lines = []

        with path.open("r", newline="") as file:
            for raw_line in file:
                line = raw_line.rstrip("\r\n")
                line_ending = raw_line[len(line):]

                if line.startswith(("ATOM  ", "HETATM")) and len(line) == 79:
                    # PDB columns 1-66 end with the temperature factor.
                    # Insert the missing column-67 blank so segment ID and
                    # element occupy their required columns (73-76, 77-78).
                    line = f"{line[:66]} {line[66:]}"
                    corrected_count += 1

                aligned_lines.append(f"{line}{line_ending}")

        if corrected_count:
            with path.open("w", newline="") as file:
                file.writelines(aligned_lines)
            logger.add(
                "Corrected PDB column alignment after Biopython save",
                pdb_path=str(path),
                corrected_atom_records=corrected_count,
            )

        return corrected_count

    def __save_with_biopython(
        self,
        source_path: str,
        destination_path: str,
        suffix: str,
    ) -> str:
        """
        Function for saving input structure with biopython.
        """

        # init
        source = Path(source_path)
        destination = Path(destination_path)

        if suffix == "pdb":
            parser = PDBParser(QUIET=True)
            io = PDBIO()
        else:
            parser = MMCIFParser(QUIET=True)
            io = MMCIFIO()

        # opening structure with biopython
        structure = parser.get_structure("structure", str(source))

        # count of atoms after opening
        source_atom_count = self.__count_biopython_atoms(structure)

        # saving structure with biopython
        io.set_structure(structure)
        io.save(str(destination))

        # --- comment out ---
        # fix for SEC error, basically inserting line to pdb file
        if suffix == "pdb":
            self.__align_biopython_pdb_records(destination)
        # --- comment out ---

        # opening structure again and re-counting atoms
        saved_structure = parser.get_structure("structure_saved", str(destination))
        saved_atom_count = self.__count_biopython_atoms(saved_structure)

        # if count of atoms differ, create logger warning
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
        """
        Function for saving input structure with biotite. # dopsat proč to dělám
        """

        # init
        source = Path(source_path)
        destination = Path(destination_path)

        if suffix == "cif":
            # special fields to prevent errors
            atom_site_fields = [
                "atom_id",
                "b_factor",
                "occupancy",
                "charge",
                # "entity_id",
            ]

            # opening fixed structure
            source_cif = biotite_mmCIF.CIFFile.read(str(source))
            structure = biotite_mmCIF.get_structure(
                source_cif,
                model=1,
                use_author_fields=True,
                extra_fields=atom_site_fields,
            )

            # counting atoms before saving
            source_atom_count = self.__count_biotite_atoms(structure)

            # preserving all non-atom_site metadata from the original fixed mmCIF file
            # metadata_source_path = fixed protein
            # source = fixed protein saved with biopython
            target_path = source
            # target_path = Path(metadata_source_path) if metadata_source_path else source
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

        # opening structure with biotite
        structure = load_structure(str(source))

        # count of atoms after opening
        source_atom_count = self.__count_biotite_atoms(structure)

        # saving structure with biotite
        save_structure(str(destination), structure)

        # opening structure again and re-counting atoms
        saved_structure = load_structure(str(destination))
        saved_atom_count = self.__count_biotite_atoms(saved_structure)

        # if atoms counts differ, create logger warning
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

    # kdtree computing of formal charges
    # def __compute_formal_charge_kdtree_for_residue(self, pdb_path, target_chain, target_resid):
    #     # init
    #     parser = PDBParser(QUIET=True)

    #     # getting protein structure
    #     structure = parser.get_structure("protein", str(pdb_path))

    #     # getting all atoms of protein
    #     atoms = list(structure.get_atoms())

    #     kdtree = NeighborSearch(atoms)

    #     formal_charge_lookup = {}

    #     for atom in atoms:
    #         # residue of current atom
    #         residue = atom.get_parent()

    #         # chain of current atom
    #         chain = residue.get_parent()

    #         resid = residue.id[1]
    #         chain_id = str(chain.id)
    #         atom_name = str(atom.name)
    #         resname = str(residue.resname)

    #         # skipping ligands
    #         # if atom.id[0] != " ":  # standard residue
    #         #     continue

    #         atom_key = (chain_id, int(resid), resname, atom_name)
    #         formal_charge_lookup[atom_key] = 0

    #         # first residue of chain
    #         if atom_name == "N":
    #             near_atoms = [
    #                 near_atom for near_atom in kdtree.search(atom.coord, 1.75, level="A")
    #                 if near_atom.get_parent() == residue
    #             ]
    #             if len(near_atoms) == 5:
    #                 formal_charge_lookup[atom_key] = 1

    #         # last residue of chain
    #         elif atom_name == "OXT":
    #             near_atoms = [
    #                 near_atom for near_atom in kdtree.search(atom.coord, 1.3, level="A")
    #                 if near_atom.element == "H"
    #             ]
    #             if len(near_atoms) == 0:
    #                 formal_charge_lookup[atom_key] = -1

    #         elif atom_name == "NZ" and resname == "LYS":
    #             near_atoms = [
    #                 near_atom for near_atom in kdtree.search(atom.coord, 1.75, level="A")
    #                 if near_atom.get_parent() == residue
    #             ]
    #             if len(near_atoms) == 5:
    #                 formal_charge_lookup[atom_key] = 1

    #         # elif atom_name == "NH1" and resname == "ARG":
    #         elif atom_name == "NH2" and resname == "ARG":
    #             bonded_h = [
    #                 near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
    #                 if (
    #                     near_atom.get_parent() == residue
    #                     and near_atom.element == "H"
    #                 )
    #             ]
    #             if len(bonded_h) == 5:
    #                 formal_charge_lookup[atom_key] = 1

    #         # elif atom_name == "NE2" and resname == "HIS":
    #         elif atom_name == "ND1" and resname == "HIS":
    #             bonded_h = [
    #                 near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
    #                 if (
    #                     near_atom.get_parent() == residue
    #                     and near_atom.element == "H"
    #                 )
    #             ]
    #             if len(bonded_h) == 3:
    #                 formal_charge_lookup[atom_key] = 1

    #         elif atom_name == "OD2" and resname == "ASP":
    #             bonded_h = [
    #                 near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
    #                 if (
    #                     near_atom.get_parent() == residue
    #                     and near_atom.element == "H"
    #                 )
    #             ]
    #             if len(bonded_h) == 0:
    #                 formal_charge_lookup[atom_key] = -1

    #         elif atom_name == "OE2" and resname == "GLU":
    #             bonded_h = [
    #                 near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
    #                 if (
    #                     near_atom.get_parent() == residue
    #                     and near_atom.element == "H"
    #                 )
    #             ]
    #             if len(bonded_h) == 0:
    #                 formal_charge_lookup[atom_key] = -1

    #     residue_formal_charge = 0
    #     # atom_details = []

    #     for (chain_id, resid, resname, atom_name), formal_charge in formal_charge_lookup.items():
    #         if (
    #             chain_id == str(target_chain)
    #             and int(resid) == int(target_resid)
    #         ):
    #             residue_formal_charge += int(formal_charge)
    #             # atom_details.append({
    #             #     "chain": chain_id,
    #             #     "resid": int(resid),
    #             #     "resname": resname,
    #             #     "atom_name": atom_name,
    #             #     "kdtree_formal_charge": int(formal_charge),
    #             # })

    #     return residue_formal_charge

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

        # init
        chain_id_map = chain_id_map or {}
        parser = PDBParser(QUIET=True)

        # loading structure
        structure = parser.get_structure("protein", str(pdb_path))

        # list of all atoms
        atoms = list(structure.get_atoms())

        # init kdtree
        kdtree = NeighborSearch(atoms)

        formal_charge_lookup: dict[tuple[str, int, str, str], int] = {}

        # iterating over all atoms
        for atom in atoms:
            residue = atom.get_parent()
            chain = residue.get_parent()

            resid = int(residue.id[1])
            chain_id = chain_id_map.get(str(chain.id), str(chain.id))
            atom_name = self.__normalize_name(atom.name)
            resname = self.__normalize_name(residue.resname)

            # unique atom key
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
                near_atoms = [
                    near_atom for near_atom in kdtree.search(atom.coord, 1.75, level="A")
                    if near_atom.get_parent() == residue
                ]
                if len(near_atoms) == 5:
                    formal_charge_lookup[atom_key] = 1

            elif atom_name == "NH2" and resname == "ARG":
                bonded_h = [
                    near_atom for near_atom in kdtree.search(atom.get_parent()["CZ"].coord, 2.25, level="A")
                    if near_atom.get_parent() == residue and near_atom.element == "H"
                ]
                if len(bonded_h) == 5:
                    formal_charge_lookup[atom_key] = 1

            # handling histidine's tautomers
            elif (resname, atom_name) in HISTIDINE_VARIANT_ATOM_CHARGES:
                formal_charge_lookup[atom_key] = HISTIDINE_VARIANT_ATOM_CHARGES[
                    (resname, atom_name)
                ]

            # default histidine
            elif atom_name == "ND1" and resname == "HIS":
                bonded_h = [
                    near_atom for near_atom in kdtree.search(atom.get_parent()["CE1"].coord, 2.25, level="A")
                    if near_atom.get_parent() == residue and near_atom.element == "H"
                ]
                if len(bonded_h) == 3:
                    formal_charge_lookup[atom_key] = 1

            elif atom_name == "OD2" and resname in {"ASP", "ASH"}:
                bonded_h = [
                    near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
                    if near_atom.get_parent() == residue and near_atom.element == "H"
                ]
                if len(bonded_h) == 0:
                    formal_charge_lookup[atom_key] = -1

            elif atom_name == "OE2" and resname in {"GLU", "GLH"}:
                bonded_h = [
                    near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
                    if near_atom.get_parent() == residue and near_atom.element == "H"
                ]
                if len(bonded_h) == 0:
                    formal_charge_lookup[atom_key] = -1

        return formal_charge_lookup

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

    # for debug log file for formal charges and moleculekit names check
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

    # for debug log file for formal charges and moleculekit names check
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
    ) -> dict[str, object]:
        if prepared_resname is None:
            prepared_resname = original_resname
        if prepared_atom_name is None:
            prepared_atom_name = original_atom_name
        if prepared_chain is None:
            prepared_chain = original_chain
        if prepared_resid is None:
            prepared_resid = original_resid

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

    # for debug log file for formal charges and moleculekit names check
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
        pH: float = 7.2
    ) -> np.ndarray:
        """
        Main function for assigning charges to PDB files
        """

        self.prepared_structure_path = None
    
        # init folders
        res_dir = f"{self.output_dir}/formal_charges"
        self.__ensure_dir(res_dir)

        # loading hydride mask and formal charges arr
        hydride_mask = np.load(hydride_mask_path)
        ligand_charges = np.load(charges_path)

        # getting number of atoms
        protein = Molecule(str(path))
        num_of_atoms = protein.numAtoms

        # if number of atoms and length of hydride mask do not match, return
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

        # creating copy of protein and setting its charges to 0
        protein_cp = Molecule(str(path))
        protein_cp.charge[hydride_mask] = 0.0

        # running moleculekit systemPrepare on copied protein to get charges and residue's special names
        protein_cp_prepped, _ = systemPrepare(
            protein_cp,
            return_details=True,
            verbose=False,
            # residue_smiles=residue_smiles, # 2jt9 error
            pH=pH,
            hold_nonpeptidic_bonds=False,
            ignore_ns=True # ignore non-standard residues
        )

        # saving systemPrepare protein for checking
        tmp_pdb = f"{res_dir}/after_system_prepare.pdb"
        protein_cp_prepped.write(str(tmp_pdb))
        self.prepared_structure_path = tmp_pdb

        # for debug log file for formal charges and moleculekit names check
        prepared_atom_lookup = self.__build_moleculekit_atom_lookup(protein_cp_prepped)

        # for log check
        residues_partial, residue_atoms_partial = self.__build_partial_charge_summary_from_prepared_molecule(
            protein_cp_prepped
        )

        # creating formal charge map for each atom in protein
        formal_charge_lookup = self.__build_formal_charge_lookup_from_pdb(tmp_pdb)

        # creating formal charge map for each residue in protein from map from previous step
        kdtree_residue_sum, kdtree_atoms_by_res = self.__sum_residue_formal_charges(formal_charge_lookup)

        # logging stuff
        self.__write_conflicts_json(
            res_dir=res_dir,
            residues_partial=residues_partial,
            residue_atoms_partial=residue_atoms_partial,
            kdtree_residue_sum=kdtree_residue_sum,
            kdtree_atoms_by_res=kdtree_atoms_by_res,
        )

        # logging stuff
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

        # logging stuff
        for (chain, resid), residue_info in residues_partial.items():
            if (str(chain), int(resid)) in ligand_residue_keys:
                continue
            logger.add(
                "Protein residue formal charges assigned",
                level="INFO",
                log_type="residue",
                residue_name=str(residue_info.get("residue_name", "")),
                chain_id=str(chain),
                residue_id=int(resid),
                assignment_tool="systemPrepare+kdtree",
                partial_charge_sum=float(residue_info.get("partial_charge_sum", 0.0)),
                kdtree_formal_charge=int(kdtree_residue_sum.get((chain, resid), 0)),
            )

        # creating array full of zeros
        formal_charges_arr = np.zeros(num_of_atoms, dtype=float)

        # iterating over all atoms in loaded protein with Hs on ligands
        for i in range(num_of_atoms):
            # ligands are already marked True in hydride mask, so just copy the charge of ligand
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

        # setting charges to the protein based on build formal charges arr
        protein.charge = formal_charges_arr

        # writing final protein to file
        out_path = f"{res_dir}/protein_before_hydride.pdb"
        protein.write(str(out_path))

        # logging stuff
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

        # logging stuff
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
                )
            )

        self.__write_atom_audit_json(
            res_dir=res_dir,
            source_structure=path,
            suffix="pdb",
            atom_rows=audit_rows,
        )

        logger.add(
            "Full protein formal charge assignment completed",
            formal_charges_count=len(formal_charges_arr)
        )

        return formal_charges_arr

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
        Main function for assigning charges to CIF files
        """

        self.prepared_structure_path = None

        # init
        parser = FastMMCIFParser(QUIET=True) # reads only ATOM and HETATM
        io = PDBIO()

        # mmcif = MMCIF2Dict(path)
        # print("_atom_site.B_iso_or_equiv" in mmcif)

        # creating output folders
        res_dir_charges = f"{self.output_dir}/formal_charges"
        res_dir_pdbs = f"{self.output_dir}/pdbs"
        res_dir_mk = f"{self.output_dir}/moleculekit_preps"
        os.makedirs(res_dir_charges, exist_ok=True)
        os.makedirs(res_dir_pdbs, exist_ok=True)
        os.makedirs(res_dir_mk, exist_ok=True)

        # loading hydride mask and charges array
        hydride_mask = np.load(hydride_mask_path)
        ligand_charges = np.load(charges_path)

        # loading protein structure
        orig_protein_structure = parser.get_structure("structure", path)

        # always selecting first model if more are available
        model = orig_protein_structure[0]

        # getting all atoms (with hydrogens on ligands)
        all_atoms = list(atom for atom in model.get_atoms())

        # unique atom id with its global index
        atom_to_global_idx = {
            id(atom): index for index, atom in enumerate(all_atoms)
        }

        # number of all atoms
        num_of_atoms = len(all_atoms)

        # check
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

        # init kdtree
        kdtree = NeighborSearch(heavy_atoms)

        # standard AA residues only
        residues_list = list(
            res for res in model.get_residues()
            if is_aa(res, standard=True)
        )

        # final dict with AA with its formal charge
        final = {}
        formal_charges_arr_residue_debug = list()

        # atom-level lookup for the whole CIF structure
        global_formal_charge_lookup = {}
        atom_audit_rows_by_key: dict[tuple[str, int, str], dict[str, object]] = {}

        # iterating over all residues
        for residue in residues_list:
            # residues within 12 A of residue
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

            # getting all atoms of current residue
            res_atoms = list(residue.get_atoms())

            # pairing residue atoms with its global idx (same protein model so same id())
            residue_atom_indices = [
                atom_to_global_idx[id(atom)] for atom in res_atoms
            ]

            # saving temp PDB file
            io.set_structure(neighborhood_structure)
            io.save(
                file=pdb_path,
                preserve_atom_numbering=False
                # preserve_atom_numbering=True
            )

            # molecule from pdb file
            pdb_molecule = Molecule(pdb_path)

            # running moleculekit systemPrepare on pdb file
            prepped_res = systemPrepare(
                pdb_molecule,
                return_details=False,
                verbose=False,
                # residue_smiles=residue_smiles, # 2jt9 error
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

            # iterating over each atom of current residue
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

            # ---------------------------------------------------
            # calculating formal charge by sum of partial charges
            # ---------------------------------------------------

            # current residue charge
            res_charge = 0.0

            # sum the charge of current residue
            for prepared_atom_idx in target_prepared_atom_indices:
                res_charge += float(prepped_res.charge[prepared_atom_idx])

            # ---------------------------------------------------
            # calculating formal charge with kdtree method
            # ---------------------------------------------------

            # atom-level formal charges for the prepared neighborhood
            local_lookup = self.__build_formal_charge_lookup_from_pdb(
                tmp_pdb,
                chain_id_map=short_to_original_chain_ids,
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

            logger.add(
                "Protein residue formal charges assigned",
                level="INFO",
                log_type="residue",
                residue_name=target_name,
                chain_id=target_chain,
                residue_id=target_resid,
                assignment_tool="systemPrepare+kdtree",
                partial_charge_sum=float(res_charge),
                kdtree_formal_charge=int(residue_kdtree_formal_charge),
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

        # ---------------------------------------------------------
        # build final atom-level charge array for the full CIF file
        # ---------------------------------------------------------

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
        pH: float = 7.2
    ) -> np.ndarray:
        """
        Function for loading and adding charges to protein given by path to PDB/CIF file.
        Achieved with moleculekit.
        """

        logger.add("Assigning formal charges to full protein")

        # creating output folder
        res_dir = f"{self.output_dir}/formal_charges"
        self.__ensure_dir(res_dir)

        try:
            if suffix == "pdb":
                return self.__assign_charges_to_pdb(
                    path=structure_path,
                    hydride_mask_path=hydride_mask_path,
                    charges_path=charges_path,
                    pH=pH,
                )

            return self.__assign_charges_to_cif(
                path=structure_path,
                hydride_mask_path=hydride_mask_path,
                charges_path=charges_path,
                cutoff_radius=cutoff_radius,
                pH=pH,
            )
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Failed to assign formal charges to protein structure"
            )
            raise

    def fix_structure(self, structure_path: str, suffix: str) -> str:
        """
        Function for running protein through PDBFixer. It's for both PDB and CIF files.
        """

        logger.add("Fixing input protein with PDBFixer")

        # creating output folder
        res_dir = f"{self.output_dir}/fixed_structure"
        os.makedirs(res_dir, exist_ok=True)

        try:
            # for PDB files
            if suffix == "pdb":
                """
                PDB file is fixed by tool PDBFixer.
                https://github.com/openmm/pdbfixer

                PDBFixer solves common problems in protein structure files.
                It selects the first model, alternative locations, fills in missing heavy atoms, etc.
                """

                # load structure by PDBFixer
                fixer = PDBFixer(filename=structure_path)

                # download templates for heteroresidues
                for residue in fixer.topology.residues():
                    if residue.name not in fixer.templates.keys():
                        try:
                            fixer.downloadTemplate(residue.name)
                        except Exception as exc:
                            warning = "PDBFixer could not download the template for this residue."
                            logger.add_exception(
                                exc,
                                message=f"PDBFixer could not download template for residue {residue.name}"
                            )
                            print(warning)

                # add heavy atoms
                fixer.missingResidues = {}
                fixer.findMissingAtoms()
                for residue, missing_atoms in fixer.missingAtoms.items():
                    warning = f"Atom(s) {' '.join(atom.name for atom in missing_atoms)} were added by PDBFixer."
                    logger.add(
                        warning,
                        level="WARNING",
                        residue_name=residue.name
                    )
                    print(warning)
                fixer.addMissingAtoms()
                fixed_protein_path = f"{res_dir}/pdbfixer.pdb"
                openmm_PDB.writeFile(fixer.topology, fixer.positions, open(
                    fixed_protein_path, 'w'), keepIds=True)

                # remove atoms with duplicit names
                # duplicit atoms could be directly in PDB or can be produces as bug in PDBFixer (2ki4)
                structure = PDB.PDBParser(QUIET=True).get_structure(
                    id="structure", file=fixed_protein_path)[0]
                io = PDB.PDBIO()
                io.set_structure(structure)
                duplicate_atoms_removed_path = f"{res_dir}/duplicate_atoms_removed.pdb"
                io.save(file=duplicate_atoms_removed_path)

                # --- comment out ---
                # fix for SEC error (3U5S), basically inserting line to pdb file
                self.__align_biopython_pdb_records(duplicate_atoms_removed_path)
                # --- comment out ---

                # special workaround for solving crazy errors caused by problematic input structure
                final_fixed_path = self.__process_with_biopython_and_biotite(
                    source_path=duplicate_atoms_removed_path,
                    biopython_destination_path=f"{res_dir}/pdbfixer_biopython.pdb",
                    biotite_destination_path=f"{res_dir}/pdbfixer_biopython_biotite.pdb",
                    suffix="pdb",
                )

                logger.add(
                    "Structure fixing completed",
                    fixed_structure_path=final_fixed_path
                )

                return final_fixed_path
            else: # for CIF files
                """
                mmCIF file is fixed by tool PDBFixer.
                https://github.com/openmm/pdbfixer

                PDBFixer solves common problems in protein structure files.
                It selects the first model, alternative locations, fills in missing heavy atoms, etc.
                """

                # path of fixed protein
                fixed_protein_path = f"{res_dir}/pdbfixer.cif" # zamyslet se

                # PDBFixer can reject multi-model mmCIF files when atom
                # ordering differs between models. Extract model 1 with Biotite first
                cif_for_pdbfixer = self.__prepare_cif_single_model_for_pdbfixer(
                    protein=structure_path,
                    res_dir=res_dir,
                )

                # init PDBFixer
                fixer = PDBFixer(filename=cif_for_pdbfixer)
                set_of_resnames = set([x.name for x in fixer.topology.residues()])

                # add heavy atoms
                fixer.missingResidues = {}
                fixer.findMissingAtoms()
                fixer.addMissingAtoms()

                # write fixed structure to file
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

                # special workaround for solving crazy errors caused by problematic input structure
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

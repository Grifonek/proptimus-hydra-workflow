from pathlib import Path
from math import dist
import copy
import string
import json
from typing import Any

from biotite.structure.io.pdb import PDBFile
from biotite.structure import BondList, BondType
from rdkit import Chem

import hydride
import numpy as np
import os
import sys
import biotite.structure.io as strucio
from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare

from rdkit import Chem
from rdkit.Chem import rdFMCS
from Bio.PDB import NeighborSearch, PDBParser, PDBIO, Polypeptide, Select
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBExceptions import PDBIOException
import tempfile
from services.logger_services import logger
from services.hydride_warnings import (
    add_hydrogen_with_warnings,
    log_hydride_warnings,
    map_hydride_warnings,
)


WATER_RESIDUE_NAMES = frozenset({
    "H2O",
    "HH0",
    "OHH",
    "HOH",
    "OH2",
    "SOL",
    "WAT",
    "TIP",
    "TIP2",
    "TIP3",
    "TIP4",
    "SPC",
})


def build_short_chain_id_map(chain_ids: Any) -> dict[str, str] | None:
    """
    Deterministic, collision-free remapping of chain IDs to valid one-char PDB IDs.
    Returns None if there are too many unique chain IDs.
    """

    # creating list of valid ids
    valid_ids = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)

    # creating list of already present chain ids
    unique_ids_in_order = list(dict.fromkeys(str(x) for x in chain_ids))

    # list of already taken 1-char chain ids
    kept_single_char_ids = [
        cid for cid in unique_ids_in_order if len(cid) == 1
    ]

    # list of available chain ids
    available_ids = [
        cid for cid in valid_ids if cid not in kept_single_char_ids
    ]

    mapping: dict[str, str] = {}
    next_idx = 0

    for original_id in unique_ids_in_order:
        # 1-char original id -> ok
        if len(original_id) == 1:
            mapping[original_id] = original_id
            continue

        # all available ids were used
        if next_idx >= len(available_ids):
            return None

        # take available chain id
        mapping[original_id] = available_ids[next_idx]

        next_idx += 1

    return mapping


class AtomSelector(Select):
    def __init__(self, full_ids: set[Any] | None = None) -> None:
        self.full_ids = full_ids or set()

    def accept_atom(self, atom: Any) -> int:
        return int(atom.full_id in self.full_ids)


class HydrideService:
    """
    Service to add hydrogens to a ligand using hydride + biotite.
    The add_hs method accepts an RDKit Mol (without explicit Hs) and writes a PDB with Hs.
    It returns the path to the written PDB.
    """

    def __init__(self, output_path: str = "./results") -> None:
        self.output_path = Path(output_path)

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
        # getting chain ids of structure
        chain_ids = self._get_chain_id_array(structure)

        if chain_ids is None:
            return

        # if chain id exists, use the mapped value
        # if not, keep original value
        mapped_chain_ids = np.asarray(
            [chain_id_map.get(str(cid), str(cid)) for cid in chain_ids],
            dtype="<U8" # unicode with maximally 8 chars
        )

        # setting correct anotation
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
        Assign clean sequential atom IDs before writing final structures.

        Biotite prefers atom serials to be strictly increasing when a PDB file
        is written with CONECT records and when that file is later read back
        with bond reconstruction enabled. Hydride leaves newly added hydrogens
        with atom ID 0, so we normalize them here as a final cleanup step
        before the result is saved.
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
    ) -> dict[int, int] | None:
        """
        Build atom mapping between one residue instance from the structure and the CCD reference molecule.

        Returns:
            dict[int, int] : {structure_atom_local_index: ccd_atom_index}
            or None if mapping fails.
        """

        # all atoms from residue, sorted
        res_atoms = sorted(residue.get_atoms(), key=lambda x: x.serial_number)

        if not res_atoms:
            return None

        # creating copy of model
        # structure -> model -> chain -> residue -> atom
        model_cp = copy.deepcopy(residue.get_parent().get_parent())

        # locate the copied residue
        target_chain_id = residue.get_parent().id
        target_res_id = residue.id
        target_resname = residue.resname
        residue_cp = None
        for chain_cp in model_cp:
            # checking equal chain
            if chain_cp.id != target_chain_id:
                continue
            
            for res_cp in chain_cp:
                # if res id and res name are equal, return
                if res_cp.id == target_res_id and res_cp.resname == target_resname:
                    residue_cp = res_cp
                    break
            
            if residue_cp is not None:
                break

        if residue_cp is None:
            return None

        # deterministic, collision-free remapping of chain IDs to valid one-char PDB IDs
        # created because of some PDBs which were problematic
        model_chain_ids = np.asarray([str(chain_cp.id) for chain_cp in model_cp], dtype=object)
        chain_id_map = build_short_chain_id_map(model_chain_ids)
        if chain_id_map is None:
            logger.add(
                "Too many unique chain IDs to create a collision-free one-char PDB mapping",
                level="WARNING",
                unique_chain_count=len(set(model_chain_ids.tolist()))
            )
            return None

        # passing valid chain ids to chains
        for chain_cp in model_cp:
            chain_cp.id = chain_id_map[str(chain_cp.id)]

        selector = AtomSelector(
            set(atom.full_id for atom in residue_cp.get_atoms())
        )

        io = PDBIO()
        io.set_structure(model_cp)

        with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            io.save(tmp_path, select=selector, preserve_atom_numbering=True)

            rdkit_mol = Chem.MolFromPDBFile(
                tmp_path,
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

            return {
                struct_idx: ccd_idx
                for struct_idx, ccd_idx in zip(structure_match, ccd_match)
            }
        finally:
            try:
                os.remove(tmp_path)
            except OSError as exc:
                logger.add_exception(
                    exc,
                    message="Temporary file cleanup failed in residue-to-CCD mapping"
                )

    def __normalize_atom_name(self, atom_name: str) -> str:
        return str(atom_name).strip().upper()

    def _prepare_disulfide_bonds(self, structure: Any) -> np.ndarray:
        """Restore disulfide topology and return sulfur atoms to exclude from Hydride"""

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

        selected_pairs = []
        used_sulfur_indices = set()
        for atom_1, atom_2 in explicit_pairs:
            if atom_1 not in used_sulfur_indices and atom_2 not in used_sulfur_indices:
                selected_pairs.append((atom_1, atom_2))
                used_sulfur_indices.update((atom_1, atom_2))

        for _, atom_1, atom_2 in sorted(distance_pairs):
            if atom_1 not in used_sulfur_indices and atom_2 not in used_sulfur_indices:
                selected_pairs.append((atom_1, atom_2))
                used_sulfur_indices.update((atom_1, atom_2))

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

    def _assign_charges_to_residue_instance_from_atom_map(
        self,
        residue: Any,
        residue_atom_indices: list[int],
        formal_charge_map: dict[str, int],
        charges: np.ndarray,
        hydride_mask: np.ndarray,
        charged_by_dimorphite: np.ndarray,
        source_tool: str,
        message: str | None = None,
    ) -> tuple[bool, str | None]:
        """
        Assign charges directly from a atom name -> formal charges map.

        This path is used for ligands covered by the local JSON table and does not depend on CCD or MCS mapping.
        """

        # getting all atoms of current ligand, again sorted for correct mapping of global index using residue_atom_indices
        res_atoms = sorted(residue.get_atoms(), key=lambda x: x.serial_number)

        residue_atom_lookup: dict[str, tuple[int, int]] = {}

        # iterating over all atoms of current ligand
        for local_idx, structure_atom in enumerate(res_atoms):
            # putting atom name in uppercase
            atom_name = self.__normalize_atom_name(structure_atom.name)

            # getting global index of current atom
            structure_global_idx = residue_atom_indices[local_idx]

            # putting that atom name in the map of atoms if is not already here
            if atom_name not in residue_atom_lookup:
                residue_atom_lookup[atom_name] = (
                    local_idx,
                    structure_global_idx,
                )
            
            # marking of all ligand atoms as True in hydride mask
            hydride_mask[structure_global_idx] = True
            charged_by_dimorphite[structure_global_idx] = False

        normalized_charge_map: dict[str, int] = {}

        # iterating over atoms with non-zero formal charge from custom JSON table
        # this is here mainly for putting atom names to the uppercase format
        for atom_name, formal_charge in formal_charge_map.items():
            try:
                normalized_charge_map[self.__normalize_atom_name(atom_name)] = int(
                    formal_charge
                )
            except (TypeError, ValueError):
                logger.add(
                    "Skipping invalid formal charge in curated ligand table assignment",
                    level="WARNING",
                    residue_name=str(residue.resname),
                    atom_name=str(atom_name),
                    source_tool=source_tool,
                )

        matched_table_atom_count = 0
        missing_table_atoms: list[str] = []

        # iterating over uppercased atom names with non-zero formal charge from JSON table
        for atom_name, formal_charge in normalized_charge_map.items():
            # getting indices for current atom
            lookup = residue_atom_lookup.get(atom_name)

            # if nothing found, issue and skip
            if lookup is None:
                missing_table_atoms.append(atom_name)
                continue

            # (local atom idx, global atom idx)
            _, structure_global_idx = lookup

            # setting charges array at global index to correct formal charge for current atom
            charges[structure_global_idx] = float(formal_charge)

            matched_table_atom_count += 1

        if normalized_charge_map and matched_table_atom_count == 0:
            logger.add(
                "Curated ligand table atom names did not match residue atom names",
                level="WARNING",
                residue_name=str(residue.resname),
                chain_id=str(residue.get_parent().id),
                residue_id=int(residue.id[1]),
                assignment_tool=source_tool,
                missing_table_atom_count=len(normalized_charge_map),
            )
            return False, (
                f"{residue.resname} {residue.get_parent().id}:{residue.id}: "
                "curated ligand table atom names did not match residue atom names"
            )

        warning_msg = None
        if missing_table_atoms:
            warning_msg = (
                f"{residue.resname} {residue.get_parent().id}:{residue.id}: "
                "some curated ligand table atom names were not found in the residue: "
                + ", ".join(sorted(missing_table_atoms))
            )
            logger.add(
                "Some curated ligand table atom names were not found in the residue",
                level="WARNING",
                residue_name=str(residue.resname),
                chain_id=str(residue.get_parent().id),
                residue_id=int(residue.id[1]),
                assignment_tool=source_tool,
                missing_table_atom_count=len(missing_table_atoms),
            )

        logger.add(
            "Residue formal charges assigned from curated ligand table",
            level="INFO",
            log_type="residue",
            residue_name=str(residue.resname),
            chain_id=str(residue.get_parent().id),
            residue_id=int(residue.id[1]),
            assignment_tool=source_tool,
            residue_status="assigned",
        )

        return True, warning_msg or message

    def _assign_charges_to_residue_instance(
        self,
        residue: Any,
        residue_atom_indices: list[int],
        ligand_obj: dict[str, object],
        charges: np.ndarray,
        hydride_mask: np.ndarray,
        charged_by_dimorphite: np.ndarray,
    ) -> tuple[bool, str | None]:
        """
        Assign charges to a single residue instance using atom-level MCS mapping
        between the residue in the structure and the CCD reference molecule.
        """

        # this is for custom JSON ligands
        formal_charges_map = ligand_obj.get("formal_charges_map")

        # rdkit molecule for CCD + Dimo
        ccd_mol = ligand_obj.get("ligand")

        # list of formal charges for CCD + Dimo
        formal_charges = ligand_obj.get("formal_charges")

        message = ligand_obj.get("message")
        source_tool = str(
            ligand_obj.get("source_tool")
            or ("LigandTable" if formal_charges_map is not None else ("CCD" if formal_charges is None else "Dimorphite-DL"))
        )

        # for custom JSON ligands
        if isinstance(formal_charges_map, dict):
            return self._assign_charges_to_residue_instance_from_atom_map(
                residue=residue,
                residue_atom_indices=residue_atom_indices,
                formal_charge_map=formal_charges_map,
                charges=charges,
                hydride_mask=hydride_mask,
                charged_by_dimorphite=charged_by_dimorphite,
                source_tool=source_tool,
                message=message,
            )

        # when no mol is present, issue
        if ccd_mol is None:
            logger.add(
                "Missing CCD molecule for residue charge assignment",
                level="WARNING",
                residue_name=residue.resname
            )
            return False, f"{residue.resname}: missing CCD molecule"

        # use CCD formal charges when there are not self computed charges
        # only Dimorphite returns array of formal charges, CCD result does not
        if formal_charges is None:
            formal_charges = list(
                atom.GetFormalCharge() for atom in ccd_mol.GetAtoms()
            )

        atom_map = self._map_structure_residue_to_ccd(residue, ccd_mol)

        if atom_map is None:
            logger.add(
                "MCS mapping between structure residue and CCD failed",
                level="WARNING",
                residue_name=residue.resname
            )
            return False, (
                f"{residue.resname} {residue.get_parent().id}:{residue.id}: "
                "MCS mapping between structure residue and CCD failed"
            )

        # all atoms of residue, sorted
        res_atoms = sorted(residue.get_atoms(), key=lambda x: x.serial_number)

        # mapping but allowing maximally 1 atom not mapped
        # i had to do this because with strict equality there were errors
        if len(atom_map) < max(1, len(res_atoms) - 1):
            logger.add(
                "Incomplete mapping between residue and CCD atoms",
                level="WARNING",
                residue_name=residue.resname,
                mapped_atom_count=len(atom_map),
                residue_atom_count=len(res_atoms)
            )
            return False, (
                f"{residue.resname} {residue.get_parent().id}:{residue.id}: "
                f"incomplete mapping ({len(atom_map)}/{len(res_atoms)} atoms)"
            )

        for local_idx, structure_atom in enumerate(res_atoms):
            ccd_idx = atom_map.get(local_idx)
            if ccd_idx is None:
                continue

            # getting current atom global index from init protein
            structure_global_idx = residue_atom_indices[local_idx]

            # setting charges and mask array on that global idx to right values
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

        return True, message

    def _apply_interresidual_bond_corrections(
        self,
        protein: Any,
        structure: Any,
        charges: np.ndarray,
        hydride_mask: np.ndarray,
        charged_by_dimorphite: np.ndarray,
        serial_to_global_idx: dict[int, int],
        target_residues: list[Any],
    ) -> None:
        """Detect and add covalent bonds between selected residues and their neighbours.

        This is the two-representation equivalent of the inter-residual block in
        ``EXAMPLE.py``.  Biopython provides residue hierarchy and spatial search;
        Biotite owns the bond list passed to Hydride.  The arrays use Biotite's
        atom order, so serial numbers are translated through ``serial_to_global_idx``
        instead of assuming that ``serial_number - 1`` is a valid array index.
        """

        # The reference implementation also processes the first residue of
        # every nucleic-acid chain.  MoleculeKit may remove an atom from that
        # residue, so it must be included in the inter-residual correction
        # even though it is not part of the ligand list.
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
        # pprint({
        #     "target_residue_count": len(target_residues),
        #     "target_residues": [
        #         {
        #             "chain": str(residue.get_parent().id),
        #             "residue_id": residue.id,
        #             "residue_name": str(residue.resname),
        #         }
        #         for residue in target_residues
        #     ],
        #     "charge_array_length": len(charges),
        #     "hydride_mask_length": len(hydride_mask),
        #     "charged_by_dimorphite_length": len(charged_by_dimorphite),
        #     "serial_mapping_size": len(serial_to_global_idx),
        #     "protein_atom_count": protein.array_length(),
        #     "protein_bond_count_before": (
        #         0
        #         if protein.bonds is None
        #         else len(protein.bonds.as_array())
        #     ),
        # })

        # creating copy if something fails
        original_charges = charges.copy()
        original_bond_array = (
            None
            if protein.bonds is None
            else protein.bonds.as_array().copy()
        )

        # function for restoring original charges and bonds if something fails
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
        # pprint({
        #     "biopython_atom_count": len(structure_atoms_for_pdb_check),
        #     "pdb_serial_min": min(pdb_serials, default=None),
        #     "pdb_serial_max": max(pdb_serials, default=None),
        # })
        if len(structure_atoms_for_pdb_check) > 99999:
            logger.add(
                "Skipped inter-residual bond correction because the structure is too large for temporary PDB serialization",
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
            # pprint({
            #     "invalid_serial_number_count": len(invalid_serial_numbers),
            #     "invalid_serial_numbers": invalid_serial_numbers[:20],
            # })
            logger.add(
                "Skipped inter-residual bond correction because atom serial numbers are not PDB-compatible",
                level="WARNING",
                invalid_serial_number_count=len(invalid_serial_numbers),
            )
            return

        # getting all structure atoms which have valid serial number in the dict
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

        # pprint({
        #     "mapped_structure_atom_count": len(structure_atoms),
        #     "first_mapped_serials": [
        #         int(atom.serial_number) for atom in structure_atoms[:10]
        #     ],
        # })

        # init
        kdtree = NeighborSearch(structure_atoms)
        selector = AtomSelector()
        io = PDBIO()
        io.set_structure(structure)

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

        # pprint({
        #     "protein_bond_count_before_processing": len(
        #         protein.bonds.as_array()
        #     ),
        #     "existing_bond_index_examples": list(biotite_bonds_set)[:10],
        # })

        for residue in target_residues:
            residue_atoms = list(residue.get_atoms())
            if not residue_atoms:
                # pprint({
                #     "residue": str(residue.resname),
                #     "status": "skipped: residue has no atoms",
                # })
                continue

            # pprint({
            #     "processing_residue": {
            #         "chain": str(residue.get_parent().id),
            #         "residue_id": residue.id,
            #         "residue_name": str(residue.resname),
            #     },
            #     "residue_atom_count": len(residue_atoms),
            # })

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

            # pprint({
            #     "substructure_atom_count": len(substructure_atoms),
            #     "substructure_serials": [
            #         int(atom.serial_number) for atom in substructure_atoms
            #     ],
            # })

            selector.full_ids = {atom.full_id for atom in substructure_atoms}
            with tempfile.NamedTemporaryFile(suffix="_substructure.pdb", delete=False) as tmp:
                tmp_path = tmp.name

            try:
                try:
                    io.save(
                        file=tmp_path,
                        select=selector,
                        preserve_atom_numbering=True,
                    )
                except (OSError, PDBIOException) as exc:
                    restore_original_state()
                    logger.add_exception(
                        exc,
                        message="Skipped inter-residual bond correction because temporary PDB serialization failed",
                    )
                    logger.add(
                        "Temporary PDB serialization details",
                        level="DEBUG",
                        temporary_path=tmp_path,
                    )
                    return

                # pprint({
                #     "temporary_pdb_path": tmp_path,
                #     "temporary_pdb_size": os.path.getsize(tmp_path),
                # })

                rdkit_mol = Chem.MolFromPDBFile(
                    pdbFileName=str(tmp_path),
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
                # pprint({
                #     "rdkit_atom_count": rdkit_mol.GetNumAtoms(),
                #     "rdkit_bond_count": len(rdkit_bonds),
                # })

                for bond in rdkit_bonds:
                    ba1_serial_number = bond.GetBeginAtom().GetPDBResidueInfo().GetSerialNumber()
                    ba2_serial_number = bond.GetEndAtom().GetPDBResidueInfo().GetSerialNumber()
                    ba1_zero_based_index = ba1_serial_number - 1
                    ba2_zero_based_index = ba2_serial_number - 1

                    # Biopython/RDKit serial numbers and Biotite atom_id values
                    # are one-based; use the same serial number for every lookup.
                    global_idx_1 = serial_to_global_idx.get(ba1_serial_number)
                    global_idx_2 = serial_to_global_idx.get(ba2_serial_number)
                    # pprint({
                    #     "rdkit_bond": {
                    #         "begin_serial": ba1_serial_number,
                    #         "end_serial": ba2_serial_number,
                    #         "begin_zero_based_index": ba1_zero_based_index,
                    #         "end_zero_based_index": ba2_zero_based_index,
                    #         "bond_type": str(bond.GetBondType()),
                    #     },
                    #     "mapped_global_indices": {
                    #         "begin": global_idx_1,
                    #         "end": global_idx_2,
                    #     },
                    # })
                    if global_idx_1 is None or global_idx_2 is None:
                        logger.add(
                            "Skipped inter-residual bond because serial mapping failed",
                            level="DEBUG",
                            begin_serial_number=ba1_serial_number,
                            end_serial_number=ba2_serial_number,
                        )
                        continue

                    # finding first atom which satisfies condition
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
                    # pprint({
                    #     "resolved_atoms": {
                    #         "begin": f"{atom_1.get_parent().resname}:{atom_1.name}",
                    #         "end": f"{atom_2.get_parent().resname}:{atom_2.name}",
                    #     },
                    #     "is_inter_residual": residue_1 != residue_2,
                    #     "belongs_to_current_residue": residue in (residue_1, residue_2),
                    # })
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
                            # pprint({
                            #     "peptide_charge_reset": True,
                            #     "begin_global_index": global_idx_1,
                            #     "end_global_index": global_idx_2,
                            #     "oxygen_global_index": serial_to_global_idx.get(
                            #         bonded_oxygens[0].serial_number
                            #     ),
                            # })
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
                            # pprint({
                            #     "peptide_charge_reset": False,
                            #     "bonded_carbonyl_oxygen_count": len(bonded_oxygens),
                            # })

                    # Only charges specifically introduced by Dimorphite-DL are reset.
                    # pprint({
                    #     "dimorphite_charge_flags": {
                    #         "begin": bool(charged_by_dimorphite[global_idx_1]),
                    #         "end": bool(charged_by_dimorphite[global_idx_2]),
                    #     },
                    # })
                    if charged_by_dimorphite[global_idx_1]:
                        charges[global_idx_1] = 0
                    if charged_by_dimorphite[global_idx_2]:
                        charges[global_idx_2] = 0

                    bond_key = frozenset((global_idx_1, global_idx_2))
                    # pprint({
                    #     "bond_already_present": bond_key in biotite_bonds_set,
                    #     "bond_key": tuple(sorted(bond_key)),
                    # })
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

                    # The target ligand is already masked by charge mapping.  Do
                    # not mask its protein-side neighbour here: this project has
                    # a separate protein-charge stage that treats every masked
                    # atom as a ligand.  The second Hydride stage processes all
                    # heavy atoms, including this covalently linked neighbour.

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
                                # pprint({
                                #     "nucleic_nitrogen_charge_reset": {
                                #         "atom_name": atom.name,
                                #         "global_index": global_idx,
                                #     },
                                # })
                                charges[global_idx] = 0
            finally:
                try:
                    os.remove(tmp_path)
                except OSError as exc:
                    logger.add_exception(
                        exc,
                        message="Temporary file cleanup failed in inter-residual bond detection",
                    )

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

        # pprint({
        #     "correction_finished": True,
        #     "protein_bond_count_after": len(protein.bonds.as_array()),
        #     "added_bond_count": len(protein.bonds.as_array()) - (
        #         0
        #         if original_bond_array is None
        #         else len(original_bond_array)
        #     ),
        #     "changed_charge_indices": np.flatnonzero(
        #         charges != original_charges
        #     ).tolist(),
        # })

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
    ) -> None:
        """Replace only water coordinates with MoleculeKit coordinates"""

        water_names = WATER_RESIDUE_NAMES
        insertion_codes = getattr(
            structure,
            "ins_code",
            np.full(structure.array_length(), "", dtype=str),
        )
        water_groups: dict[tuple[str, int, str], list[int]] = {}

        # getting water info from hydride final protein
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

        # if now water found, return
        if not water_groups:
            return

        try:
            with tempfile.TemporaryDirectory(
                prefix="system_prepare_water_",
                dir=self.output_path,
            ) as temporary_directory:
                # if structurePrepare was already used in the app, use that structure
                if prepared_structure_path and Path(prepared_structure_path).is_file():
                    prepared_structure = Molecule(str(prepared_structure_path))
                    coordinate_source = "existing systemPrepare result"
                else: # else run new systemPrepare
                    source_suffix = Path(structure_path).suffix.lower()
                    molecule_suffix = ".cif" if source_suffix in {".cif", ".mmcif"} else ".pdb"
                    temporary_path = (
                        Path(temporary_directory) / f"hydride_result{molecule_suffix}"
                    )
                    strucio.save_structure(str(temporary_path), structure)

                    prepared_structure = Molecule(str(temporary_path))
                    prepared_structure, _ = systemPrepare(
                        prepared_structure,
                        return_details=True,
                        verbose=False,
                        pH=pH,
                        hold_nonpeptidic_bonds=False,
                        ignore_ns=True,
                    )
                    coordinate_source = "new systemPrepare result"

                prepared_insertion_codes = getattr(
                    prepared_structure,
                    "insertion",
                    np.full(prepared_structure.numAtoms, "", dtype=str),
                )
                prepared_groups: dict[tuple[str, int, str], list[int]] = {}
                # getting info about waters from systemPrepare structure
                for index in range(prepared_structure.numAtoms):
                    resname = str(prepared_structure.resname[index]).strip().upper()
                    if resname not in water_names:
                        continue

                    key = (
                        str(prepared_structure.chain[index]).strip(),
                        int(prepared_structure.resid[index]),
                        str(prepared_insertion_codes[index]).strip(),
                    )
                    prepared_groups.setdefault(key, []).append(index)

                updated_count = 0
                skipped_count = 0
                prepared_coords = np.asarray(prepared_structure.coords)
                if prepared_coords.ndim == 3:
                    prepared_coords = prepared_coords[:, :, prepared_structure.frame]

                for key, final_indices in water_groups.items():
                    prepared_indices = prepared_groups.get(key)
                    if prepared_indices is None:
                        skipped_count += 1
                        continue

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
                    prepared_oxygen = [
                        index
                        for index in prepared_indices
                        if str(prepared_structure.element[index]).strip().upper() == "O"
                    ]
                    prepared_hydrogens = [
                        index
                        for index in prepared_indices
                        if str(prepared_structure.element[index]).strip().upper() == "H"
                    ]

                    if (
                        len(final_oxygen) != 1
                        or len(prepared_oxygen) != 1
                        or len(final_hydrogens) != 2
                        or len(prepared_hydrogens) != 2
                    ):
                        skipped_count += 1
                        continue

                    final_hydrogens.sort(
                        key=lambda index: (str(structure.atom_name[index]), index)
                    )
                    prepared_hydrogens.sort(
                        key=lambda index: (str(prepared_structure.name[index]), index)
                    )
                    coordinate_indices = [final_oxygen[0], *final_hydrogens]
                    prepared_coordinate_indices = [
                        prepared_oxygen[0],
                        *prepared_hydrogens,
                    ]
                    coordinates = prepared_coords[prepared_coordinate_indices]
                    if not np.all(np.isfinite(coordinates)):
                        skipped_count += 1
                        continue

                    structure.coord[coordinate_indices] = coordinates
                    updated_count += 1

                logger.add(
                    "Water coordinates updated with MoleculeKit systemPrepare",
                    level="INFO",
                    coordinate_source=coordinate_source,
                    updated_water_count=updated_count,
                    skipped_water_count=skipped_count,
                )
        except Exception as exc:
            logger.add_exception(
                exc,
                message="MoleculeKit water coordinate update failed; keeping Hydride coordinates",
            )

    def add_hs_with_hydride(
        self,
        structure_path: str,
        formal_charges_arr: list[float] | np.ndarray,
        suffix: str,
        chain_id_map_path: str | None = None,
        dimorphite_charge_mask: list[bool] | np.ndarray | None = None,
        interresidual_target_residue_keys: list[tuple[str, str, int, str, str]] | None = None,
        pH: float = 7.2,
        prepared_structure_path: str | None = None,
        has_water: bool = False,
    ) -> dict[str, object]:
        """
        Function for adding hydrogens to protein.
        Achieved with hydride.
        """

        logger.add("Adding hydrogens to full structure")

        # creating output folders
        final_protein_dir = Path(self.output_path) / "main_results"
        res_dir = Path(self.output_path) / "formal_charges"
        os.makedirs(final_protein_dir, exist_ok=True)
        os.makedirs(res_dir, exist_ok=True)

        # loading protein with Hs on ligands
        protein = strucio.load_structure(
            structure_path,
            model=1,
            include_bonds=True,
            extra_fields=["atom_id", "b_factor", "occupancy", "charge"]
            # use_author_fields=False, # only for cif files
        )

        # number of atoms
        n_atoms = protein.array_length()

        # choosing output format
        if suffix == "pdb":
            output_filename = "MAIN_RESULT.pdb"
        else:
            output_filename = "MAIN_RESULT.cif"

        output_structure_path = final_protein_dir / output_filename

        # creating formal charges numpy array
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

        # assigning formal charges to protein
        protein.set_annotation("charge", formal_charges_arr)

        # creating mask so every atoms gets Hs
        mask = np.ones(n_atoms, dtype=bool)
        disulfide_mask = self._prepare_disulfide_bonds(protein)
        mask[disulfide_mask] = False

        # assigning mask to protein
        protein.set_annotation("hydride_mask", mask)

        # removing present hydrogens by hydride
        non_h_mask = protein.element != "H"
        protein = protein[non_h_mask]
        mask = mask[non_h_mask]
        protein.set_annotation("hydride_mask", mask)
        if dimorphite_charge_mask is not None:
            dimorphite_charge_mask = dimorphite_charge_mask[non_h_mask]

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
            )
            # Optional final-stage correction. Comment out this one line to
            # disable this second application while retaining the first-stage one.
            self._apply_interresidual_bond_corrections(*final_interresidual_correction_args)
            protein.set_annotation("charge", correction_charges)
            formal_charges_arr[non_h_mask] = correction_charges

        # chain IDs of a CIF input remapped to 1 character for the PDB intermediate;
        # used for the hydride warnings and restored before the final CIF save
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

        # adding hydrogens to whole protein; hydride warnings also go to the log file
        protein_h, warning_messages = add_hydrogen_with_warnings(
            protein, mask, "hydride_whole_structure.log"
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

        if has_water:
            self.apply_system_prepare_water_coordinates(
                structure=protein_h,
                structure_path=structure_path,
                pH=pH,
                prepared_structure_path=prepared_structure_path,
            )
        else:
            logger.add(
                "Skipped MoleculeKit water coordinate update; no water detected",
                level="INFO",
            )

        formal_charges_path = res_dir / "formal_charges.npy"
        np.save(str(formal_charges_path), formal_charges_arr)

        # final per-atom charges of the written structure (hydrogens 0), keyed
        # after the chain ID restore below; the OutputFinalizer writes them
        final_charges = np.where(
            protein_h.element == "H", 0.0, np.asarray(protein_h.charge, dtype=float)
        )

        # delete charge annotation as then moleculekit is unable to load protein with this annotation
        protein_h.del_annotation("charge")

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

        # F6: final bond list as (atom key, atom key, int(BondType)), same keys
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

        return {
            "result_path": str(output_structure_path),
            "formal_charges_path": str(formal_charges_path),
            "formal_charges_arr": formal_charges_arr.tolist(),
            "final_atom_charges": final_atom_charges,
            "final_bonds": final_bonds,
            "hydride_warnings": hydride_warnings,
        }

    def add_hs_to_ligands_only_with_hydride(
        self,
        structure_path: str,
        ligands_dict: dict[str, dict[str, object]],
        suffix: str,
    ) -> dict[str, object]:
        """
        structure_path: PDB/mmCIF file with protein + ligands
        ligands_dict: dict with protonated ligands

        Returns structure with hydrogens added only to ligands.
        Output format follows the input format:
        - .pdb input -> .pdb output
        - .cif input -> .cif output
        """

        logger.add("Adding hydrogens to ligands with Hydride")

        # creating output folder
        res_dir = Path(self.output_path) / "hydride"
        os.makedirs(res_dir, exist_ok=True)

        # creating routes
        hydride_mask_path = res_dir / "hydride_mask.npy"
        charges_path = res_dir / "ligand_charges.npy"
        chain_id_map_path = res_dir / "chain_id_map.json"

        # loading full protein with ligands
        protein = strucio.load_structure(
            structure_path,
            model=1,
            include_bonds=True,
            # extra fields for cif files, else it would show error
            extra_fields=["atom_id", "b_factor", "occupancy", "charge"]
        )

        # remove all existing hydrogens from input structure
        # else hydride would show error during adding hydrogens
        if hasattr(protein, "element") and protein.element is not None:
            non_h_mask = protein.element != "H"
        else:
            non_h_mask = np.array(
                [not str(name).startswith("H") for name in protein.atom_name]
            )

        # selecting protein without hydrogens
        protein_without_hydrogens = protein[non_h_mask]

        # count of atoms in whole structure without hydrogens
        n_atoms = protein_without_hydrogens.array_length()

        # choosing output format
        # converting internally from cif to pdb because of performance issues
        if suffix == "pdb" or n_atoms < 100000:  # for pdb and small cif files, choose pdb
            output_filename = "protein_w_hs_on_ligands.pdb"
            output_format = "pdb"
        else: # else cif
            output_filename = "protein_w_hs_on_ligands.cif"
            output_format = "cif"

        output_structure_path = res_dir / output_filename
        chain_id_remapped = False
        chain_id_map = None

        # init charges and mask (True/False) arrays, length of protein without hydrogens
        charges = np.zeros(n_atoms, dtype=float)
        hydride_mask = np.zeros(n_atoms, dtype=bool)
        # Retain the source of each charge only until inter-residual corrections
        # have been applied.  It is deliberately not persisted as output data.
        charged_by_dimorphite = np.zeros(n_atoms, dtype=bool)

        # parsing structure with Biopython for residue processing
        if suffix == "pdb":
            parser = PDBParser(QUIET=True)
        else:
            parser = MMCIFParser(QUIET=True)

        structure = parser.get_structure("input_structure", structure_path)

        # building better mapping of atoms with serial number
        # dict looks like this (key: value) -> original index of atom: index of atom after removed hydrogens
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

        # iterating over all residues of input protein with possible hydrogens
        for residue in structure.get_residues():
            # getting residue name
            resname = residue.resname.strip().upper()

            if resname in WATER_RESIDUE_NAMES:
                has_water = True

            # when residue not found among ligands, continue
            if resname not in ligands_dict:
                continue

            # check for nonsense residues
            if resname in {"UNX", "UNL"}:
                warning_msg = (
                    f"Skipping unknown residue {resname} at {residue.get_parent().id}:{residue.id}"
                )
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
                continue

            # selecting current ligand
            ligand_obj = ligands_dict[resname]

            # getting all atoms of current ligand
            res_atoms = sorted(
                residue.get_atoms(),
                key=lambda x: x.serial_number
            )
            
            residue_atom_indices = []

            # iterating over all atoms of current ligand
            for atom in res_atoms:
                # getting reliable identificator of each atom
                serial = getattr(atom, "serial_number", None)
                if serial is None:
                    continue
                global_idx = serial_to_global_idx.get(int(serial))

                # append global atom index to list of indices
                if global_idx is not None:
                    residue_atom_indices.append(global_idx)

            # if there is mismatch between count of all atoms in residue and count of found indices, continue
            if len(residue_atom_indices) != len(res_atoms):
                warning_msg = (
                    f"{resname} at {residue.get_parent().id}:{residue.id}: "
                    "could not map all structure atoms to array indices"
                )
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
                continue

            # assigning charges to current ligand residue
            # also charges and mask arrays are filled with correct values
            ok, msg = self._assign_charges_to_residue_instance(
                residue=residue,
                residue_atom_indices=residue_atom_indices,
                ligand_obj=ligand_obj,
                charges=charges,
                hydride_mask=hydride_mask,
                charged_by_dimorphite=charged_by_dimorphite,
            )

            if not ok:
                warnings.append(msg)
                logger.add(
                    msg,
                    level="WARNING",
                    residue_name=resname,
                    chain_id=str(residue.get_parent().id),
                    residue_id=int(residue.id[1]),
                    log_type="residue",
                    residue_status="warning",
                    assignment_tool=str(ligand_obj.get("source_tool") or "CCD"),
                )
            elif msg:
                warning_msg = f"{resname} at {residue.get_parent().id}:{residue.id}: {msg}"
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

            if ok:
                successfully_mapped_ligand_residues.append(residue)

        if warnings:
            logger.add(
                "Hydride ligand mapping produced warnings",
                level="WARNING",
                warning_count=len(warnings)
            )
            print("--- ligand charge mapping warnings ---") # delete
            for w in warnings:
                print(w)

        # setting updated annotations to protein
        # Optional inter-residual covalent-bond detection/correction. Comment out
        # this one line to restore the previous ligand-only Hydride behaviour.
        interresidual_correction_args = (
            protein_without_hydrogens, # protein without Hs
            structure, # orig protein
            charges, # charges array
            hydride_mask, # hydride mask
            charged_by_dimorphite,
            serial_to_global_idx,
            successfully_mapped_ligand_residues,
        )
        self._apply_interresidual_bond_corrections(*interresidual_correction_args)

        protein_without_hydrogens.set_annotation("charge", charges)
        protein_without_hydrogens.set_annotation("hydride_mask", hydride_mask)

        # adding hydrogens to ligand molecules; hydride warnings also go to the log file
        protein_h, warning_messages = add_hydrogen_with_warnings(
            protein_without_hydrogens,
            protein_without_hydrogens.hydride_mask,
            "hydride_ligands.log",
        )
        # chain IDs are still the original ones here (the 1-character remap comes later)
        hydride_warnings = map_hydride_warnings(
            warning_messages,
            protein_without_hydrogens,
            protein_without_hydrogens.hydride_mask,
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

        # for saving protein without errors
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
            # getting chain ids array
            chain_ids = self._get_chain_id_array(protein_h)

            if chain_ids is not None:
                # checking invalid multi-char ids
                has_multi_char_chain_id = any(
                    len(str(cid)) > 1 for cid in chain_ids
                )

                if has_multi_char_chain_id:
                    # building collision-free remaping of chain ids
                    chain_id_map = build_short_chain_id_map(chain_ids)

                    if chain_id_map is None:
                        warning_msg = (
                            "Too many unique chain IDs for PDB one-char chain encoding; "
                            "switching ligand-only output to CIF."
                        )
                        logger.add(warning_msg, level="WARNING")
                        output_filename = "protein_w_hs_on_ligands.cif"
                        output_format = "cif"
                        output_structure_path = res_dir / output_filename
                    else:
                        # applying correct chain ids to protein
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

        # saving structure
        strucio.save_structure(str(output_structure_path), protein_h)

        # saving charges and mask arrays
        np.save(str(hydride_mask_path), new_hydride_mask)
        np.save(str(charges_path), new_charges)

        # inputs of the final hydrogenation step, reused by manual recomputation
        np.save(str(res_dir / "dimorphite_charge_mask.npy"), new_dimorphite_charge_mask)
        with open(res_dir / "interresidual_targets.json", "w", encoding="utf-8") as file:
            json.dump([list(key) for key in interresidual_target_residue_keys], file, indent=2)

        logger.add(
            "Ligand-only hydrogenation completed",
            output_protein=str(output_structure_path),
            output_format=output_format,
        )

        return {
            "full_protein": str(output_structure_path),
            "charges": new_charges,
            "charges_path": str(charges_path),
            "hydride_mask": new_hydride_mask,
            "hydride_mask_path": str(hydride_mask_path),
            "dimorphite_charge_mask": new_dimorphite_charge_mask,
            "interresidual_target_residue_keys": interresidual_target_residue_keys,
            "output_format": output_format,
            "chain_id_remapped": chain_id_remapped,
            "chain_id_map_path": (
                str(chain_id_map_path)
                if chain_id_remapped and chain_id_map is not None
                else None
            ),
            "has_water": has_water,
            "hydride_warnings": hydride_warnings,
        }

        # # iterating over all residues
        # for resname in np.unique(protein.res_name):
        #     # if not ligand, skip
        #     if resname not in ligands_dict:
        #         continue

        #     ligand_obj = ligands_dict[resname]
        #     print("-------- ligand obj ----------")
        #     print(ligand_obj)
        #     print("-------- ligand obj ----------")
        #     formal_charges = ligand_obj["formal_charges"]
        #     print("-------- formal charges ----------")
        #     print(formal_charges)
        #     print(len(formal_charges))
        #     print("-------- formal charges ----------")

        #     if formal_charges is None:
        #         continue

        #     # atoms indices for ligands
        #     res_atom_indices = np.where(protein.res_name == resname)[0]
        #     print("--- atom indices ---")
        #     print(res_atom_indices)
        #     print(len(res_atom_indices))
        #     print("--- atom indices ---")

        #     # if count of indices and formal charges do not match, error - error when 2 IBP
        #     if len(res_atom_indices) != len(formal_charges):
        #         raise ValueError(
        #             f"Atom count mismatch for {resname}: structure ({len(res_atom_indices)}), formal_charges ({len(formal_charges)})")

        #     # mapping of formal charges to charges array
        #     for idx, charge in zip(res_atom_indices, formal_charges):
        #         charges[idx] = charge
        #         hydride_mask[idx] = True

        # # annotations for hydride
        # # protein.charge = charges # list of charges
        # protein.set_annotation("charge", charges)  # list of charges
        # # list of True/False
        # protein.set_annotation("hydride_mask", hydride_mask)

        # # hydride warnings
        # stderr_backup = sys.stderr
        # sys.stderr = open("hydride_ligands.log", "w")

        # # adding hydrogens to ligands
        # protein_h, _ = hydride.add_hydrogen(
        #     protein,
        #     mask=protein.hydride_mask
        # )

        # sys.stderr = stderr_backup

        # # getting new mask and charges array for protein with Hs on ligands
        # new_hydride_mask = protein_h.hydride_mask
        # new_charges = protein_h.get_annotation("charge")

        # # delete charge annotation as then moleculekit is unable to load protein with this annotation
        # protein_h.del_annotation("charge")

        # # ensure b_factor exists for all atoms
        # if "b_factor" not in protein_h.get_annotation_categories():
        #     protein_h.set_annotation(
        #         "b_factor",
        #         np.zeros(protein_h.array_length(), dtype=float)
        #     )
        # else:
        #     bf = protein_h.get_annotation("b_factor")
        #     if len(bf) != protein_h.array_length():
        #         new_bf = np.zeros(protein_h.array_length(), dtype=float)
        #         new_bf[:len(bf)] = bf
        #         protein_h.set_annotation("b_factor", new_bf)

        # # ensure occupancy exists for all atoms
        # if "occupancy" not in protein_h.get_annotation_categories():
        #     protein_h.set_annotation(
        #         "occupancy",
        #         np.ones(protein_h.array_length(), dtype=float)
        #     )
        # else:
        #     occ = protein_h.get_annotation("occupancy")
        #     if len(occ) != protein_h.array_length():
        #         new_occ = np.ones(protein_h.array_length(), dtype=float)
        #         new_occ[:len(occ)] = occ
        #         protein_h.set_annotation("occupancy", new_occ)

        # # saving output structure in same format as input
        # strucio.save_structure(str(output_structure_path), protein_h)

        # # saving hydride mask - new one
        # np.save(str(hydride_mask_path), new_hydride_mask)

        # # saving charges
        # np.save(str(charges_path), new_charges)

        # return {
        #     "full_protein": str(output_structure_path),
        #     "charges": new_charges,
        #     "charges_path": str(charges_path),
        #     "hydride_mask": new_hydride_mask,
        #     "hydride_mask_path": str(hydride_mask_path),
        #     "output_format": output_format,
        # }

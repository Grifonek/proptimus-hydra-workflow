from pathlib import Path
import copy
import string
import json

from biotite.structure.io.pdb import PDBFile
from biotite.structure import BondList, BondType
from rdkit import Chem

import hydride
import numpy as np
import os
import sys
import biotite.structure.io as strucio

from rdkit import Chem
from rdkit.Chem import rdFMCS
from Bio.PDB import PDBParser, PDBIO, Select
from Bio.PDB.MMCIFParser import MMCIFParser
import tempfile
from pprint import pprint
from services.logger_services import logger


class AtomSelector(Select):
    def __init__(self, full_ids=None):
        self.full_ids = full_ids or set()

    def accept_atom(self, atom):
        return int(atom.full_id in self.full_ids)


class HydrideService:
    """
    Service to add hydrogens to a ligand using hydride + biotite.
    The add_hs method accepts an RDKit Mol (without explicit Hs) and writes a PDB with Hs.
    It returns the path to the written PDB.
    """

    def __init__(self, output_path: str = "./results") -> None:
        self.output_path = Path(output_path)

    def _get_chain_id_array(self, structure):
        if hasattr(structure, "chain_id") and structure.chain_id is not None:
            return np.asarray(structure.chain_id).astype(str)
        try:
            return np.asarray(structure.get_annotation("chain_id")).astype(str)
        except Exception:
            return None

    def _build_short_chain_id_map(self, chain_ids: np.ndarray) -> dict[str, str] | None:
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

    def _apply_chain_id_map(self, structure, chain_id_map: dict[str, str]) -> None:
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

    def _reset_atom_ids_sequentially(self, structure):
        """
        Assign clean sequential atom IDs before writing final structures.

        Biotite prefers atom serials to be strictly increasing when a PDB file
        is written with CONECT records and when that file is later read back
        with bond reconstruction enabled. Hydride leaves newly added hydrogens
        without reliable atom IDs, so we normalize them here as a final,
        opt-in cleanup step.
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

    def _map_structure_residue_to_ccd(self, residue, ccd_mol):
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
        chain_id_map = self._build_short_chain_id_map(model_chain_ids)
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

    def _assign_charges_to_residue_instance_from_atom_map(
        self,
        residue,
        residue_atom_indices,
        formal_charge_map: dict,
        charges,
        hydride_mask,
        source_tool: str,
        message: str | None = None
    ):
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
        residue,
        residue_atom_indices,
        ligand_obj,
        charges,
        hydride_mask
    ):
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

    def add_hs_with_hydride(
        self,
        structure_path: str,
        formal_charges_arr: list,
        suffix: str,
        chain_id_map_path: str | None = None
    ):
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

        # assigning formal charges to protein
        protein.set_annotation("charge", formal_charges_arr)

        # creating mask so every atoms gets Hs
        mask = [True] * n_atoms

        # assigning mask to protein
        protein.set_annotation("hydride_mask", mask)

        # removing present hydrogens by hydride
        protein = protein[protein.element != "H"]

        # hydride warnings
        stderr_backup = sys.stderr
        sys.stderr = open("hydride_whole_structure.log", "w")

        # adding hydrogens to whole protein
        protein_h, _ = hydride.add_hydrogen(protein)

        # hydride stuff
        sys.stderr = stderr_backup

        formal_charges_path = res_dir / "formal_charges.npy"
        np.save(str(formal_charges_path), formal_charges_arr)

        # delete charge annotation as then moleculekit is unable to load protein with this annotation
        protein_h.del_annotation("charge")

        # if CIF was temporarily remapped to one-char chain ids during PDB workflow,
        # restore original multi-char ids before writing final CIF result
        if suffix == "cif" and chain_id_map_path:
            try:
                if Path(chain_id_map_path).exists():
                    with open(chain_id_map_path, "r", encoding="utf-8") as fh:
                        chain_map_payload = json.load(fh)

                    short_to_original = chain_map_payload.get(
                        "short_to_original", {})
                    if short_to_original:
                        self._apply_chain_id_map(protein_h, short_to_original)
            except Exception as exc:
                logger.add_exception(
                    exc,
                    message="Failed to restore original chain IDs before final CIF save"
                )
                raise

        # final cleanup: make atom serials monotonic again before saving
        # self._reset_atom_ids_sequentially(protein_h)

        # saving output structure
        strucio.save_structure(
            str(output_structure_path), protein_h
        )

        return {
            "result_path": str(output_structure_path),
            "formal_charges_path": str(formal_charges_path),
            "formal_charges_arr": formal_charges_arr.tolist(),
        }

    def add_hs_to_ligands_only_with_hydride(
        self,
        input_protein: str,
        ligands_dict: dict,
        suffix: str
    ):
        """
        input_protein: PDB/mmCIF file with protein + ligands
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

        # creating empty files # wtf bro
        hydride_mask_path = res_dir / "hydride_mask.npy"
        charges_path = res_dir / "ligand_charges.npy"
        chain_id_map_path = res_dir / "chain_id_map.json"

        # loading full protein with ligands
        protein = strucio.load_structure(
            input_protein,
            model=1,
            include_bonds=True,
            # extra fields for cif files, else it would show error
            extra_fields=["atom_id", "b_factor", "occupancy", "charge"]
        )

        # remove all existing hydrogens from input structure
        # else hydride would show error during adding hydrogens
        if hasattr(protein, "element") and protein.element is not None:
            non_h_mask = protein.element != "H"
        else: # je to potřeba?
            non_h_mask = np.array(
                [not str(name).startswith("H") for name in protein.atom_name]
            )

        # selecting protein without hydrogens
        protein = protein[non_h_mask] # protein without Hs rename

        # count of atoms in whole structure without hydrogens
        n_atoms = protein.array_length()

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

        # parsing structure with Biopython for residue processing
        if suffix == "pdb":
            parser = PDBParser(QUIET=True)
        else:
            parser = MMCIFParser(QUIET=True)

        structure = parser.get_structure("input_structure", input_protein)

        # building better mapping of atoms with serial number
        # dict looks like this (key: value) -> original index of atom: index of atom after removed hydrogens
        serial_to_global_idx = {}
        if hasattr(protein, "atom_id"):
            for idx, atom_serial in enumerate(protein.atom_id):
                try:
                    serial_to_global_idx[int(atom_serial)] = idx
                except Exception as exc:
                    logger.add_exception(
                        exc,
                        message="Failed to convert atom serial to integer"
                    )

        warnings = []

        # iterating over all residues of input protein with possible hydrogens
        for residue in structure.get_residues():
            # getting residue name
            resname = residue.resname.strip().upper()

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
                hydride_mask=hydride_mask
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
        protein.set_annotation("charge", charges)
        protein.set_annotation("hydride_mask", hydride_mask)

        # hydride stuff
        stderr_backup = sys.stderr
        sys.stderr = open("hydride_ligands.log", "w")

        # adding hydrogens to ligand molecules
        protein_h, _ = hydride.add_hydrogen(
            protein,
            mask=protein.hydride_mask
        )

        # hydride stuff
        sys.stderr.close()
        sys.stderr = stderr_backup

        # getting updated charges and mask arrays (extended because of new Hs)
        new_hydride_mask = protein_h.hydride_mask
        new_charges = protein_h.get_annotation("charge")

        # for saving protein without errors
        protein_h.del_annotation("charge")

        # CIF stuff
        if "b_factor" not in protein_h.get_annotation_categories():
            protein_h.set_annotation(
                "b_factor",
                np.zeros(protein_h.array_length(), dtype=float) # same as in orig structure and not just zeros
            )
        else:
            bf = protein_h.get_annotation("b_factor")
            if len(bf) != protein_h.array_length():
                new_bf = np.zeros(protein_h.array_length(), dtype=float)
                new_bf[:len(bf)] = bf
                protein_h.set_annotation("b_factor", new_bf)

        # CIF stuff
        if "occupancy" not in protein_h.get_annotation_categories():
            protein_h.set_annotation(
                "occupancy",
                np.ones(protein_h.array_length(), dtype=float)
            )
        else:
            occ = protein_h.get_annotation("occupancy")
            if len(occ) != protein_h.array_length():
                new_occ = np.ones(protein_h.array_length(), dtype=float)
                new_occ[:len(occ)] = occ
                protein_h.set_annotation("occupancy", new_occ)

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
                    chain_id_map = self._build_short_chain_id_map(chain_ids)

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
        # self._reset_atom_ids_sequentially(protein_h)

        # saving structure
        strucio.save_structure(str(output_structure_path), protein_h)

        # saving charges and mask arrays
        np.save(str(hydride_mask_path), new_hydride_mask)
        np.save(str(charges_path), new_charges)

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
            "output_format": output_format,
            "chain_id_remapped": chain_id_remapped,
            "chain_id_map_path": (
                str(chain_id_map_path)
                if chain_id_remapped and chain_id_map is not None
                else None
            ),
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

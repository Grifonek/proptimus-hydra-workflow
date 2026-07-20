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
        valid_ids = list(string.ascii_uppercase +
                         string.ascii_lowercase + string.digits)
        unique_ids_in_order = list(dict.fromkeys(str(x) for x in chain_ids))

        kept_single_char_ids = [
            cid for cid in unique_ids_in_order if len(cid) == 1
        ]
        available_ids = [
            cid for cid in valid_ids if cid not in kept_single_char_ids]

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

    def _apply_chain_id_map(self, structure, chain_id_map: dict[str, str]) -> None:
        chain_ids = self._get_chain_id_array(structure)
        if chain_ids is None:
            return

        mapped_chain_ids = np.asarray(
            [chain_id_map.get(str(cid), str(cid)) for cid in chain_ids],
            dtype="<U8"
        )
        structure.set_annotation("chain_id", mapped_chain_ids)

    def _map_structure_residue_to_ccd(self, residue, ccd_mol):
        """
        Build atom mapping between one residue instance from the structure
        and the CCD reference molecule.

        Returns:
            dict[int, int] : {structure_atom_local_index: ccd_atom_index}
            or None if mapping fails.
        """
        res_atoms = sorted(residue.get_atoms(), key=lambda x: x.serial_number)

        if not res_atoms:
            return None

        # working on a deep copy so we can remap chain IDs to one character
        model_cp = copy.deepcopy(residue.get_parent().get_parent())

        # locate the copied residue
        target_chain_id = residue.get_parent().id
        target_res_id = residue.id
        target_resname = residue.resname
        residue_cp = None
        for chain_cp in model_cp:
            if chain_cp.id != target_chain_id:
                continue
            for res_cp in chain_cp:
                if res_cp.id == target_res_id and res_cp.resname == target_resname:
                    residue_cp = res_cp
                    break
            if residue_cp is not None:
                break

        if residue_cp is None:
            return None

        # deterministic, collision-free remapping of chain IDs to valid one-char PDB IDs
        model_chain_ids = np.asarray([str(chain_cp.id) for chain_cp in model_cp], dtype=object)
        chain_id_map = self._build_short_chain_id_map(model_chain_ids)
        if chain_id_map is None:
            logger.add(
                "Too many unique chain IDs to create a collision-free one-char PDB mapping",
                level="WARNING",
                unique_chain_count=len(set(model_chain_ids.tolist()))
            )
            return None

        for chain_cp in model_cp:
            chain_cp.id = chain_id_map[str(chain_cp.id)]

        selector = AtomSelector(
            set(atom.full_id for atom in residue_cp.get_atoms()))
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
        ccd_mol = ligand_obj.get("ligand")
        formal_charges = ligand_obj.get("formal_charges")
        message = ligand_obj.get("message")
        source_tool = str(ligand_obj.get("source_tool") or ("CCD" if formal_charges is None else "Dimorphite-DL"))

        if ccd_mol is None:
            logger.add(
                "Missing CCD molecule for residue charge assignment",
                level="WARNING",
                residue_name=residue.resname
            )
            return False, f"{residue.resname}: missing CCD molecule"

        # use CCD formal charges when there are not self computed charges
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

        res_atoms = sorted(residue.get_atoms(), key=lambda x: x.serial_number)

        # mapping but allowing small edge mismatch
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

            structure_global_idx = residue_atom_indices[local_idx]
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
        Function for adding hydrogens to ligand molecule given by SMILES format.
        Achieved with hydride.
        """

        print("--- Adding hydrogens to whole structure ---")

        # creating output folders
        # final_protein_dir = f"{self.output_path}/main_results"
        final_protein_dir = Path(self.output_path) / "main_results"
        os.makedirs(final_protein_dir, exist_ok=True)
        res_dir = Path(self.output_path) / "formal_charges"
        os.makedirs(res_dir, exist_ok=True)

        # loading protein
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

        formal_charges_arr = np.asarray(formal_charges_arr, dtype=float)
        if formal_charges_arr.shape[0] != n_atoms:
            raise ValueError(
                f"formal_charges_arr length mismatch: expected {n_atoms}, got {formal_charges_arr.shape[0]}"
            )

        # assigning formal charges to protein
        protein.set_annotation("charge", formal_charges_arr)

        # creating mask so every atoms gets Hs
        mask = [True] * n_atoms
        protein.set_annotation("hydride_mask", mask)

        # removing present hydrogens by hydride
        protein = protein[protein.element != "H"]

        # hydride warnings
        stderr_backup = sys.stderr
        sys.stderr = open("hydride_whole_structure.log", "w")

        # adding hydrogens to ligands
        print("--- adding Hs ---")
        protein_h, _ = hydride.add_hydrogen(protein)
        print("--- added Hs ---")

        sys.stderr = stderr_backup

        formal_charges_path = res_dir / "formal_charges.npy"
        np.save(str(formal_charges_path), formal_charges_arr)

        # delete charge annotation as then moleculekit is unable to load protein with this annotation
        protein_h.del_annotation("charge")

        # If CIF was temporarily remapped to one-char chain IDs during PDB workflow,
        # restore original multi-char IDs before writing final CIF result.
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

        # saving output structure
        strucio.save_structure(
            str(output_structure_path), protein_h
        )
        # strucio.save_structure(
        #     f"{final_protein_dir}/MAIN_RESULT.pdb", protein_h
        # )  # todo: save as mmcif when initial protein is very very large

        print(f"--- saving structure to {output_structure_path}")
        return {
            "result_path": str(output_structure_path),
            "formal_charges_path": str(formal_charges_path),
            "formal_charges_arr": formal_charges_arr.tolist(),
        }

    def add_hs_to_ligands_only_with_hydride(
        self,
        structure_path: str,
        ligands_dict: dict,
        suffix: str
    ):
        """
        structure_path: PDB/mmCIF file with protein + ligands
        ligands_dict: dict with protonated ligands

        Returns structure with hydrogens added only to ligands.
        Output format follows the input format:
        - .pdb input -> .pdb output
        - .cif input -> .cif output

        This avoids forcing large mmCIF inputs into PDB format.
        """

        print("--- Adding hydrogens to ligand molecules ---")

        # creating output folder
        res_dir = Path(self.output_path) / "hydride"
        os.makedirs(res_dir, exist_ok=True)

        hydride_mask_path = res_dir / "hydride_mask.npy"
        charges_path = res_dir / "ligand_charges.npy"
        chain_id_map_path = res_dir / "chain_id_map.json"

        # loading full protein with ligands structure
        protein = strucio.load_structure(
            structure_path,
            model=1,
            include_bonds=True,
            # extra fields for cif files, else it would show error
            extra_fields=["atom_id", "b_factor", "occupancy", "charge"]
        )

        # remove all existing hydrogens from input structure
        if hasattr(protein, "element") and protein.element is not None:
            non_h_mask = protein.element != "H"
        else:
            non_h_mask = np.array(
                [not str(name).startswith("H") for name in protein.atom_name]
            )

        protein = protein[non_h_mask]

        # count of atoms in whole structure without hydrogens
        n_atoms = protein.array_length()

        # choosing output format
        if suffix == "pdb" or n_atoms < 100000:  # for pdb and small cif files
            output_filename = "protein_w_hs_on_ligands.pdb"
            output_format = "pdb"
        else:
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

        structure = parser.get_structure("input_structure", structure_path)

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

        # iterating over all residues of protein with possible hydrogens
        for residue in structure.get_residues():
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
            print("--- ligand charge mapping warnings ---")
            for w in warnings:
                print(w)

        protein.set_annotation("charge", charges)
        protein.set_annotation("hydride_mask", hydride_mask)

        stderr_backup = sys.stderr
        sys.stderr = open("hydride_ligands.log", "w")

        protein_h, _ = hydride.add_hydrogen(
            protein,
            mask=protein.hydride_mask
        )

        sys.stderr.close()
        sys.stderr = stderr_backup

        new_hydride_mask = protein_h.hydride_mask
        new_charges = protein_h.get_annotation("charge")

        protein_h.del_annotation("charge")

        if "b_factor" not in protein_h.get_annotation_categories():
            protein_h.set_annotation(
                "b_factor",
                np.zeros(protein_h.array_length(), dtype=float)
            )
        else:
            bf = protein_h.get_annotation("b_factor")
            if len(bf) != protein_h.array_length():
                new_bf = np.zeros(protein_h.array_length(), dtype=float)
                new_bf[:len(bf)] = bf
                protein_h.set_annotation("b_factor", new_bf)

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
        # remap potentially multi-char chain IDs to one-char IDs for PDB compatibility.
        if suffix == "cif" and output_format == "pdb":
            chain_ids = self._get_chain_id_array(protein_h)
            if chain_ids is not None:
                has_multi_char_chain_id = any(
                    len(str(cid)) > 1 for cid in chain_ids)
                if has_multi_char_chain_id:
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
                        self._apply_chain_id_map(protein_h, chain_id_map)
                        chain_id_remapped = True
                        short_to_original = {
                            short_id: original_id
                            for original_id, short_id in chain_id_map.items()
                        }
                        with open(chain_id_map_path, "w", encoding="utf-8") as fh:
                            json.dump(
                                {
                                    "original_to_short": chain_id_map,
                                    "short_to_original": short_to_original
                                },
                                fh,
                                indent=2
                            )

        strucio.save_structure(str(output_structure_path), protein_h)

        np.save(str(hydride_mask_path), new_hydride_mask)
        np.save(str(charges_path), new_charges)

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

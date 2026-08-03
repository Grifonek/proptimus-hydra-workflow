import json
import os
from pathlib import Path
from typing import Dict, Tuple
from pprint import pprint

import numpy as np

from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare

from Bio import PDB
from Bio.PDB.MMCIFParser import MMCIFParser, FastMMCIFParser
from Bio.PDB import PDBIO, PDBParser
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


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

from pdbfixer import PDBFixer

from openmm.app import PDBFile as openmm_PDB, PDBxFile
from services.logger_services import logger


class AtomSelector(PDB.Select):
    """
    Support class for Biopython.
    After initialization, a set with all full ids of the atoms to be written into the substructure must be stored in self.full_ids.
    """

    def accept_atom(self, atom):
        return int(atom.full_id in self.full_ids)


class ProteinService:
    """
    Service responsible for loading and adding hydrogens to proteins using moleculekit.
    """

    def __init__(self, output_dir: str = "./results") -> None:
        self.output_dir = Path(output_dir)

    def __ensure_dir(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)

    def __atom_charge_key_from_biopython_atom(self, atom) -> Tuple[str, int, str, str]:
        residue = atom.get_parent()
        chain = residue.get_parent()
        return (
            str(chain.id),
            int(residue.id[1]),
            str(residue.resname),
            str(atom.name),
        )

    def __atom_charge_key_from_moleculekit(self, mol: Molecule, index: int) -> Tuple[str, int, str, str]:
        return (
            str(mol.chain[index]),
            int(mol.resid[index]),
            str(mol.resname[index]),
            str(mol.name[index]),
        )

    def __atom_identity_key(self, chain: str, resid: int, atom_name: str) -> Tuple[str, int, str]:
        return (
            str(chain).strip(),
            int(resid),
            str(atom_name).strip().upper(),
        )

    def __build_moleculekit_atom_lookup(self, mol: Molecule) -> dict[Tuple[str, int, str], dict]:
        """
        Build a stable atom lookup from a MoleculeKit molecule keyed by
        chain/residue/atom name.

        Hydrogens added by systemPrepare are naturally included, but they do
        not shift the mapping for the original heavy atoms because we match on
        atom identity rather than atom position.
        """
        lookup: dict[Tuple[str, int, str], dict] = {}

        for i in range(mol.numAtoms):
            key = self.__atom_identity_key(
                chain=str(mol.chain[i]),
                resid=int(mol.resid[i]),
                atom_name=str(mol.name[i]),
            )

            lookup.setdefault(key, {
                "atom_index": i,
                "chain": str(mol.chain[i]),
                "resid": int(mol.resid[i]),
                "resname": str(mol.resname[i]),
                "atom_name": str(mol.name[i]),
            })

        return lookup

    def pdb_or_mmcif(self, path: str) -> str:
        """
        Function for checking if given file is .pdb or .cif
        """

        if Path(path).suffix == ".pdb":
            return "pdb"

        if Path(path).suffix == ".cif":
            return "cif"

        # if file not pdb or cif, error
        logger.add(
            "Unsupported input file suffix",
            level="ERROR",
            path=path,
            suffix=str(Path(path).suffix)
        )
        raise RuntimeError("Input file should be .pdb or .mmcif file!")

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

    def __build_formal_charge_lookup_from_pdb(self, pdb_path: str) -> dict:
        """
        Build atom-level formal charge lookup from a prepared PDB file.
        Returns:
            {
                (chain_id, resid, resname, atom_name): formal_charge
            }
        """
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("protein", str(pdb_path))
        atoms = list(structure.get_atoms())
        kdtree = NeighborSearch(atoms)

        formal_charge_lookup: Dict[Tuple[str, int, str, str], int] = {}

        for atom in atoms:
            residue = atom.get_parent()
            chain = residue.get_parent()

            resid = int(residue.id[1])
            chain_id = str(chain.id)
            atom_name = str(atom.name).strip().upper()
            resname = str(residue.resname).strip().upper()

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

            elif atom_name == "OD2" and resname == "ASP":
                bonded_h = [
                    near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
                    if near_atom.get_parent() == residue and near_atom.element == "H"
                ]
                if len(bonded_h) == 0:
                    formal_charge_lookup[atom_key] = -1

            elif atom_name == "OE2" and resname == "GLU":
                bonded_h = [
                    near_atom for near_atom in kdtree.search(atom.coord, 2.25, level="A")
                    if near_atom.get_parent() == residue and near_atom.element == "H"
                ]
                if len(bonded_h) == 0:
                    formal_charge_lookup[atom_key] = -1

        return formal_charge_lookup

    def __sum_residue_formal_charges(
        self,
        atom_lookup: Dict[Tuple[str, int, str, str], int]
    ) -> tuple[dict, dict]:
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

    def __build_partial_charge_summary_from_prepared_molecule(self, prepared_mol: Molecule) -> tuple[dict, dict]:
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

    def __write_json(self, path: str | Path, data: dict) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # for debug log file for formal charges and moleculekit names check
    def __classify_atom_charge_rule(
        self,
        residue_name: str,
        atom_name: str,
        hydride_masked: bool = False,
    ) -> dict:
        """
        Describe why an atom received its final formal charge.

        The caller passes the residue/atom names that were actually used for
        charge assignment, so this captures MoleculeKit-renamed histidine
        states when present.
        """
        resname = str(residue_name).strip().upper()
        atom = str(atom_name).strip().upper()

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
    ) -> dict:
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
                str(original_resname).strip().upper() != str(prepared_resname).strip().upper()
                or str(original_atom_name).strip().upper() != str(prepared_atom_name).strip().upper()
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
        atom_rows: list[dict],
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
        residues_partial: dict,
        residue_atoms_partial: dict,
        kdtree_residue_sum: dict,
        kdtree_atoms_by_res: dict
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
        residues_partial: dict,
        kdtree_residue_sum: dict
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
        formal_charge_lookup: dict,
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
        atoms: list,
        formal_charges_arr: np.ndarray,
        formal_charge_lookup: dict,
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

        protein_cp = Molecule(str(path))
        protein_cp.charge[hydride_mask] = 0.0

        protein_cp_prepped, _ = systemPrepare(
            protein_cp,
            return_details=True,
            # residue_smiles=residue_smiles, # 2jt9 error
            pH=pH,
            hold_nonpeptidic_bonds=False,
            ignore_ns=True
        )

        tmp_pdb = f"{res_dir}/after_system_prepare.pdb"
        protein_cp_prepped.write(str(tmp_pdb))

        # for debug log file for formal charges and moleculekit names check
        prepared_atom_lookup = self.__build_moleculekit_atom_lookup(protein_cp_prepped)

        residues_partial, residue_atoms_partial = self.__build_partial_charge_summary_from_prepared_molecule(
            protein_cp_prepped
        )

        formal_charge_lookup = self.__build_formal_charge_lookup_from_pdb(
            tmp_pdb)
        kdtree_residue_sum, kdtree_atoms_by_res = self.__sum_residue_formal_charges(
            formal_charge_lookup)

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

        for (chain, resid), residue_info in residues_partial.items():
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

        formal_charges_arr = np.zeros(num_of_atoms, dtype=float)

        for i in range(num_of_atoms):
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

        protein.charge = formal_charges_arr
        out_path = f"{res_dir}/protein_before_hydride.pdb"
        protein.write(str(out_path))

        self.__write_atom_debug_json_from_molecule(
            res_dir=res_dir,
            mol=protein,
            formal_charges_arr=formal_charges_arr,
            formal_charge_lookup=formal_charge_lookup,
        )

        audit_rows = []
        if protein.numAtoms != len(formal_charges_arr):
            logger.add(
                "Formal charge array length differs from original atom count",
                level="WARNING",
                original_atom_count=int(protein.numAtoms),
                formal_charge_count=int(len(formal_charges_arr)),
            )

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

        return formal_charges_arr

    # assigning charges to .cif files
    def __assign_charges_to_cif(
        self,
        path: str,
        hydride_mask_path: str,
        charges_path: str,
        radius: int | float | None = None,
        residue_smiles: dict[str, str] | None = None,
        pH: float = 7.2
    ) -> np.ndarray:
        """
        Assign formal charges to proteins in CIF format.
        Returns one formal charge per atom in the full CIF structure,
        aligned with atom order of the original CIF file.
        """

        # init
        # parser = MMCIFParser(QUIET=True)
        parser = FastMMCIFParser(QUIET=True)
        io = PDBIO()

        mmcif = MMCIF2Dict(path)
        print("_atom_site.B_iso_or_equiv" in mmcif)

        # creating output folders
        res_dir_charges = f"{self.output_dir}/formal_charges"
        res_dir_pdbs = f"{self.output_dir}/pdbs"
        res_dir_mk = f"{self.output_dir}/moleculekit_preps"
        os.makedirs(res_dir_charges, exist_ok=True)
        os.makedirs(res_dir_pdbs, exist_ok=True)
        os.makedirs(res_dir_mk, exist_ok=True)

        # loading hydride mask and charges for ligands
        hydride_mask = np.load(hydride_mask_path)
        ligand_charges = np.load(charges_path)

        # loading protein structure
        orig_protein_structure = parser.get_structure("structure", path)

        # always selecting first model if more are available
        model = orig_protein_structure[0]

        # getting all atoms and hydrogens on ligands
        all_atoms = list(atom for atom in model.get_atoms())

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

        kdtree = NeighborSearch(heavy_atoms)

        # standard AA residues only
        residues_list = list(
            res for res in model.get_residues()
            if is_aa(res, standard=True)
        )

        # final dict with AA with its formal charge
        final = {}
        formal_charges_arr_residue_debug = list()

        # this is the atom-level lookup for the whole CIF structure
        global_formal_charge_lookup = {}
        atom_audit_rows_by_key: dict[Tuple[str, int, str], dict] = {}

        search_radius = 10.0 if radius is None else float(radius)

        # iterating over all residues
        for residue in residues_list:
            # residues within 10 A of residue
            nearby_residues = kdtree.search(
                center=residue.center_of_mass(geometric=True),
                radius=search_radius,
                level="R"
            )

            # getting all atoms of nearby residues
            nearby_residues_atoms = list(
                atom for res in nearby_residues for atom in res.get_atoms() if not atom.name.startswith("H")
            )

            selector = AtomSelector()
            selector.full_ids = set(
                list(atom.full_id for atom in nearby_residues_atoms)
            )

            target_chain = str(residue.parent.id)
            target_resid = int(residue.id[1])
            target_name = str(residue.resname)

            safe_name = f"{target_chain}_{target_resid}_{target_name}"
            pdb_path = f"{res_dir_pdbs}/{safe_name}.pdb"

            # pdb_path = f"{res_dir_pdbs}/{residue.full_id}.pdb"
            io.set_structure(orig_protein_structure)
            io.save(
                file=pdb_path,
                select=selector,
                preserve_atom_numbering=False
                # preserve_atom_numbering=True
            )

            # molecule from pdb file
            pdb_molecule = Molecule(pdb_path)

            prepped_res = systemPrepare(  # todo: try to feed it with mmcif file and not pdb, cover will be used for very very large mmcifs
                pdb_molecule,
                return_details=False,
                verbose=False,
                # residue_smiles=residue_smiles, # 2jt9 error
                pH=pH,
                hold_nonpeptidic_bonds=False,
                ignore_ns=True
            )

            tmp_pdb = f"{res_dir_mk}/{safe_name}.pdb"
            prepped_res.write(str(tmp_pdb))
            prepared_atom_lookup = self.__build_moleculekit_atom_lookup(prepped_res)

            res_key = (target_chain, target_resid, target_name)

            # ---------------------------------------------------
            # calculating formal charge by sum of partial charges
            # ---------------------------------------------------

            # current residue charge
            res_charge = 0.0

            # iterating over all atoms in current pdb file
            for i in range(prepped_res.numAtoms):
                chain = prepped_res.chain[i]
                resid = int(prepped_res.resid[i])
                resname = prepped_res.resname[i]

                # skipping all atoms which are not currently iterated residue
                if chain != target_chain or resid != target_resid or resname != target_name:
                    continue

                # getting charge of atom
                charge = float(prepped_res.charge[i])

                # summing partial charges to make formal charge
                res_charge += charge

            # ---------------------------------------------------
            # calculating formal charge with kdtree method
            # ---------------------------------------------------

            # atom-level formal charges for the prepared neighborhood
            local_lookup = self.__build_formal_charge_lookup_from_pdb(tmp_pdb)

            # keep only atoms of the currently processed residue
            residue_kdtree_formal_charge = 0
            for (chain_id, resid, resname, atom_name), formal_charge in local_lookup.items():
                if chain_id == target_chain and int(resid) == target_resid and resname == target_name:
                    global_formal_charge_lookup[(chain_id, int(
                        resid), resname, atom_name)] = int(formal_charge)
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
                        prepared_info["chain"],
                        int(prepared_info["resid"]),
                        str(prepared_info["resname"]),
                        str(prepared_info["atom_name"]),
                    ) if prepared_info else (
                        original_chain,
                        int(original_resid),
                        original_resname,
                        original_atom_name,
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
                    key = (chain, resid, resname, atom_name)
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

        return formal_charges_arr

    def assign_formal_charges_to_protein(
        self,
        path: str,
        suffix: str,
        hydride_mask_path: str = None,
        charges_path: str = None,
        radius: int | float | None = None,
        residue_smiles: dict[str, str] | None = None,
        pH: float = 7.2
    ) -> np.ndarray:
        """
        Function for loading and adding hydrogens to protein given by path to PDB/CIF file.
        Achieved with moleculekit.
        """

        # creating output folder
        res_dir = f"{self.output_dir}/formal_charges"
        self.__ensure_dir(res_dir)

        print(f"--- Assigning formal charges to {suffix} file structure ---")
        try:
            if suffix == "pdb":
                return self.__assign_charges_to_pdb(
                    path=path,
                    hydride_mask_path=hydride_mask_path,
                    charges_path=charges_path,
                    residue_smiles=residue_smiles,
                    pH=pH,
                )

            return self.__assign_charges_to_cif(
                path=path,
                hydride_mask_path=hydride_mask_path,
                charges_path=charges_path,
                radius=radius,
                residue_smiles=residue_smiles,
                pH=pH,
            )
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Failed to assign formal charges to protein structure"
            )
            raise

    def fix_structure(self, protein: str, suffix: str):
        # creating output folder
        res_dir = f"{self.output_dir}/fixed_structure"
        os.makedirs(res_dir, exist_ok=True)

        print(f"--- Fixing {suffix} file structure ---")
        try:
            if suffix == "pdb":
                """
                PDB file is fixed by tool PDBFixer.
                https://github.com/openmm/pdbfixer

                PDBFixer solves common problems in protein structure files.
                It selects the first model, alternative locations, fills in missing heavy atoms, etc.
                """

                # path of fixed protein
                fixed_protein_path = f"{res_dir}/pdbfixer.pdb"

                # load structure by PDBFixer
                fixer = PDBFixer(filename=protein)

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
                openmm_PDB.writeFile(fixer.topology, fixer.positions, open(
                    fixed_protein_path, 'w'), keepIds=True)

                # remove atoms with duplicit names
                # duplicit atoms could be directly in PDB or can be produces as bug in PDBFixer (2ki4)
                structure = PDB.PDBParser(QUIET=True).get_structure(
                    id="structure", file=fixed_protein_path)[0]
                io = PDB.PDBIO()
                io.set_structure(structure)
                io.save(file=f"{res_dir}/duplicate_atoms_removed.pdb")

                return fixed_protein_path
            else:
                """
                mmCIF file is fixed by tool PDBFixer.
                https://github.com/openmm/pdbfixer

                PDBFixer solves common problems in protein structure files.
                It selects the first model, alternative locations, fills in missing heavy atoms, etc.
                """

                # path of fixed protein
                fixed_protein_path = f"{res_dir}/pdbfixer.cif"

                # fixer = PDBFixer(filename=self.mmCIF_file)
                fixer = PDBFixer(filename=protein)
                set_of_resnames = set(
                    [x.name for x in fixer.topology.residues()])

                # add heavy atoms
                fixer.missingResidues = {}
                fixer.findMissingAtoms()
                fixer.addMissingAtoms()

                # write fixed structure to file
                PDBxFile.writeFile(fixer.topology, fixer.positions, open(
                    fixed_protein_path, 'w'), keepIds=True)

                # PDBFixer removes values from a struct_conn block
                # and therefore only atom_site block is overwritten from PDBFixer to pdbfixer.cif.
                original_mmcif_file = biotite_mmCIF.CIFFile.read(protein)
                fixed_mmCIF_file = biotite_mmCIF.CIFFile.read(
                    fixed_protein_path)
                original_mmcif_file.block["atom_site"] = fixed_mmCIF_file.block["atom_site"]
                original_mmcif_file.write(fixed_protein_path)
                # these three lines can be probably removed, after biotite 1.0.2 will be released
                mmcif_string = open(fixed_protein_path).read()
                repaired_mmcif_string = mmcif_string.replace("\n# ", "\n# \n")
                open(fixed_protein_path, "w").write(repaired_mmcif_string)

                return fixed_protein_path
        except Exception as exc:
            logger.add_exception(
                exc, message="Failed to fix structure with PDBFixer")
            raise

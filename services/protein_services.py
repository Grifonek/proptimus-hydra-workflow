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
            atom_name = str(atom.name)
            resname = str(residue.resname)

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

            # elif atom_name == "ND1" and resname == "HID":  # todo
            # todo
            elif atom_name == "ND1" and resname in {"HIS", "HID", "HIE", "HIP"}:
                nd1_atom = residue["ND1"] if "ND1" in residue else None
                ne2_atom = residue["NE2"] if "NE2" in residue else None

                nd1_h_count = 0
                ne2_h_count = 0

                if nd1_atom is not None:
                    nd1_h_count = len([
                        near_atom
                        for near_atom in kdtree.search(nd1_atom.coord, 1.3, level="A")
                        if near_atom.get_parent() == residue and near_atom.element == "H"
                    ])

                if ne2_atom is not None:
                    ne2_h_count = len([
                        near_atom
                        for near_atom in kdtree.search(ne2_atom.coord, 1.3, level="A")
                        if near_atom.get_parent() == residue and near_atom.element == "H"
                    ])

                total_ring_h = nd1_h_count + ne2_h_count

                # HIP = charged histidine
                if resname == "HIP" or total_ring_h == 2:
                    # assign the +1 residue charge to one atom key
                    his_charge_key = (chain_id, resid, resname, "ND1")
                    formal_charge_lookup[his_charge_key] = 1

                # set charge to 1 when histidine has hydrogens on both atoms
                # if total_ring_h == 2:
                #     formal_charge_lookup[(chain_id, resid, resname, "ND1")] = 1

                # bonded_h = [
                #     near_atom for near_atom in kdtree.search(atom.get_parent()["CE1"].coord, 2.25, level="A")
                #     if near_atom.get_parent() == residue and near_atom.element == "H"
                # ]
                # if len(bonded_h) == 3:
                #     formal_charge_lookup[atom_key] = 1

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

        formal_charges_arr = np.zeros(num_of_atoms, dtype=float)

        for i in range(num_of_atoms):
            if hydride_mask[i]:
                formal_charges_arr[i] = ligand_charges[i]
                continue

            key = self.__atom_charge_key_from_moleculekit(protein, i)
            formal_charges_arr[i] = float(formal_charge_lookup.get(key, 0))

        protein.charge = formal_charges_arr
        out_path = f"{res_dir}/protein_before_hydride.pdb"
        protein.write(str(out_path))

        self.__write_atom_debug_json_from_molecule(
            res_dir=res_dir,
            mol=protein,
            formal_charges_arr=formal_charges_arr,
            formal_charge_lookup=formal_charge_lookup,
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

            final[res_key] = {
                "partial_charge_sum": res_charge,
                "kdtree_formal_charge": residue_kdtree_formal_charge,
            }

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

            if hydride_mask[i]:
                formal_charges_arr[i] = float(ligand_charges[i])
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

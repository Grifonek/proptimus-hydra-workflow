from pathlib import Path

from biotite.structure.io.pdb import PDBFile
from biotite.structure import BondList, BondType
from rdkit import Chem

import tempfile
import hydride
import numpy as np
import os
import sys
import biotite.structure.io as strucio


class HydrideService:
    """
    Service to add hydrogens to a ligand using hydride + biotite.
    The add_hs method accepts an RDKit Mol (without explicit Hs) and writes a PDB with Hs.
    It returns the path to the written PDB.
    """

    def __init__(self, output_path: str = "./results") -> None:
        self.output_path = Path(output_path)

    def add_hs_with_hydride(self, structure_path: str, formal_charges_arr: list):
        """
        Function for adding hydrogens to ligand molecule given by SMILES format.
        Achieved with hydride.
        """

        print("--- Adding hydrogens to whole structure ---")

        # creating output folders
        final_protein_dir = f"{self.output_path}/main_results"
        os.makedirs(final_protein_dir, exist_ok=True)

        # loading protein
        protein = strucio.load_structure(  # todo: i have to remove all Hs of the protein
            structure_path,
            model=1,
            include_bonds=True
        )

        # number of atoms
        n_atoms = protein.array_length()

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

        # delete charge annotation as then moleculekit is unable to load protein with this annotation
        protein_h.del_annotation("charge")

        # saving output structure
        strucio.save_structure(
            f"{final_protein_dir}/MAIN_RESULT.pdb", protein_h
        )  # todo: save as mmcif when initial protein is very very large

        print(f"--- saving structure to {final_protein_dir}/MAIN_RESULT.pdb")
        return f"{final_protein_dir}/MAIN_RESULT.pdb"

    def add_hs_to_ligands_only_with_hydride(
        self,
        structure_path: str,
        ligands_dict: dict
    ):
        """
        structure_path: PDB/mmCIF file with protein + ligands
        ligands_dict: dict with protonated ligands
        """

        print("--- Adding hydrogens to ligand molecules ---")

        # creating output folder
        res_dir = f"{self.output_path}/hydride"
        os.makedirs(res_dir, exist_ok=True)

        # loading full protein with ligands structure
        protein = strucio.load_structure(
            structure_path,
            model=1,
            include_bonds=True
        )

        # count of atoms in whole structure
        n_atoms = protein.array_length()

        # init charges and mask (True/False) arrays
        charges = np.zeros(n_atoms)
        hydride_mask = np.zeros(n_atoms, dtype=bool)

        # iterating over all residues
        for resname in np.unique(protein.res_name):
            # if not ligand, skip
            if resname not in ligands_dict:
                continue

            ligand_obj = ligands_dict[resname]
            formal_charges = ligand_obj["formal_charges"]

            if formal_charges is None:
                continue

            # atoms indices for ligands
            res_atom_indices = np.where(protein.res_name == resname)[0]

            # if count of indices and formal charges do not match, error - error when 2 IBP
            if len(res_atom_indices) != len(formal_charges):
                raise ValueError(
                    f"Atom count mismatch for {resname}: structure ({len(res_atom_indices)}), formal_charges ({len(formal_charges)})")

            # mapping of formal charges to charges array
            for idx, charge in zip(res_atom_indices, formal_charges):
                charges[idx] = charge
                hydride_mask[idx] = True

        # annotations for hydride
        # protein.charge = charges # list of charges
        protein.set_annotation("charge", charges)  # list of charges
        # list of True/False
        protein.set_annotation("hydride_mask", hydride_mask)

        # hydride warnings
        stderr_backup = sys.stderr
        sys.stderr = open("hydride_ligands.log", "w")

        # adding hydrogens to ligands
        protein_h, _ = hydride.add_hydrogen(
            protein,
            mask=protein.hydride_mask
        )

        sys.stderr = stderr_backup

        # getting new mask and charges array for protein with Hs on ligands
        new_hydride_mask = protein_h.hydride_mask
        new_charges = protein_h.get_annotation("charge")

        # delete charge annotation as then moleculekit is unable to load protein with this annotation
        protein_h.del_annotation("charge")

        # saving output structure
        strucio.save_structure(
            f"{res_dir}/protein_w_hs_on_ligands.pdb", protein_h)

        # saving hydride mask - new one
        np.save(f"{res_dir}/hydride_mask.npy", new_hydride_mask)

        # saving charges
        np.save(f"{res_dir}/ligand_charges.npy", new_charges)

        return {
            "full_protein": f"{res_dir}/protein_w_hs_on_ligands.pdb",
            "charges": new_charges,
            "charges_path": f"{res_dir}/ligand_charges.npy",
            "hydride_mask": new_hydride_mask,
            "hydride_mask_path": f"{res_dir}/hydride_mask.npy"
        }

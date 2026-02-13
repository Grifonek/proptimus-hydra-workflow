import tempfile
from pathlib import Path

from biotite.structure.io.pdb import PDBFile
from biotite.structure import BondList, BondType
from rdkit import Chem

import hydride
import numpy as np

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

    def add_hs_with_hydride(self, protonated_mol: Chem.Mol) -> Path:
        """
        Function for adding hydrogens to ligand molecule given by SMILES format.
        Achieved with hydride.
        """

        print("---- [hydride] Adding hydrogens with hydride ----")

        # saving ligand without Hs as PDB
        tmp_pdb = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False).name
        Chem.MolToPDBFile(protonated_mol, tmp_pdb)

        # loading PDB in Biotite
        pdb = PDBFile.read(tmp_pdb)
        atom_array = pdb.get_structure(model=1)

        # creating BondList for hydride
        n_atoms = atom_array.array_length()
        bond_list = BondList(n_atoms)

        for bond in protonated_mol.GetBonds():
            a1 = bond.GetBeginAtomIdx()
            a2 = bond.GetEndAtomIdx()
            order = bond.GetBondTypeAsDouble()
            bond_list.add_bond(a1, a2, order)

        atom_array.bonds = bond_list

        # loading formal charges from RDKit - charges still appears to be zeros
        rdkit_atoms = list(protonated_mol.GetAtoms())
        charges = np.zeros(len(atom_array), dtype=float)
        min_len = min(len(rdkit_atoms), len(atom_array))
        for i in range(min_len):
            charges[i] = float(rdkit_atoms[i].GetFormalCharge())
        atom_array.charge = charges

        # adding Hs with hydride
        try:
            print("---- [hydride] Starting hydride ----")
            mask = [True] * len(atom_array)  # this ensures all atoms gets Hs?
            hydrogenated_array, mask_out = hydride.add_hydrogen(
                atom_array, mask=mask)

            # copying formal charges to new molecule with Hs
            new_charges = np.zeros(len(hydrogenated_array), dtype=float)
            new_charges[:len(atom_array)] = atom_array.charge
            hydrogenated_array.charge = new_charges

            # saving result PDB
            pdb.set_structure(hydrogenated_array)
            pdb.write(f"{self.output_path}/ligand_pH7_h_hydride.pdb")
            print(f"---- [hydride] Ligand with Hs saved to {self.output_path}/ligand_pH7_h_hydride.pdb ----")

            return f"{self.output_path}/ligand_pH7_h_hydride.pdb"
        except Exception as e:
            print(f"Hydride failed: {e}")
            raise
    
    def add_hs_to_ligands_only_with_hydride(
        self,
        structure_path: str,
        ligands_dict: dict
    ):
        """
        structure_path: PDB/mmCIF file with protein + ligands
        ligands_dict: dict with protonated ligands
        """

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
                raise ValueError(f"Atom count mismatch for {resname}: structure ({len(res_atom_indices)}), formal_charges ({len(formal_charges)})")

            # mapping of formal charges to charges array
            for idx, charge in zip(res_atom_indices, formal_charges):
                charges[idx] = charge
                hydride_mask[idx] = True

        # annotations for hydride
        # protein.charge = charges # list of charges
        protein.set_annotation("charge", charges) # list of charges
        protein.set_annotation("hydride_mask", hydride_mask) # list of True/False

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
        strucio.save_structure(f"{self.output_path}/ligand_pH7_h_hydride.pdb", protein_h)

        # saving hydride mask
        np.save(f"{self.output_path}/hydride_mask.npy", new_hydride_mask)

        # saving charges
        np.save(f"{self.output_path}/ligand_charges.npy", new_charges)

        return {"full_protein": f"{self.output_path}/ligand_pH7_h_hydride.pdb", "charges": new_charges, "hydride_mask": new_hydride_mask}
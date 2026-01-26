from pathlib import Path
import os

import numpy as np

from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare

from Bio import PDB
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.mmcifio import MMCIFIO
from Bio.PDB import PDBIO
from Bio.PDB.NeighborSearch import NeighborSearch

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

    def __init__(self, output_dir: str = "./tmp") -> None:
        self.output_dir =Path(output_dir)

    def __pdb_or_mmcif(self, path: str) -> str:
        """
        Function for checking if given file is .pdb or .cif
        """

        if Path(path).suffix == ".pdb":
            return "pdb"

        if Path(path).suffix == ".cif":
            return "cif"
        
        # if file not pdb or cif, error
        raise RuntimeError("Input file should be .pdb or .mmcif file!")
    
    # cover only for cif files
    def __cover(self, path: str, radius: int | float):
        """
        Function for proteins in cif format which selects all residues and give them formal charges.

        args:
        path = path to protein CIF file
        radius = radius to search around all residues
        """

        # init
        parser = MMCIFParser(QUIET=True)
        io = PDBIO()

        os.makedirs("./tmp/cover/substructures", exist_ok=True)

        # loading protein with biopython
        orig_protein_structure = parser.get_structure("structure", path)

        # selecting all atoms from original protein structure
        atoms = list(orig_protein_structure.get_atoms())

        # creating kdtree of all atoms for fast searching
        kdtree = NeighborSearch(atoms)

        # getting all residues
        residues_list = list(res for res in orig_protein_structure.get_residues())

        # better name ---------
        # final_residues_dict = dict()
        formal_charges_arr = list()

        # iterating over all residues (AA in protein chain)
        for residue in residues_list:
            # getting geometric center of residue
            center = residue.center_of_mass(geometric=True) # only this residue formal charges interests me!!!
            # print("-------- res of interest ---------------")
            # print(residue)
            # print(center)
            # print("-------- res of interest ---------------")

            # getting residues of around residue
            nearby_residues = kdtree.search(center=center, radius=radius, level="R")
            # print(nearby_residues)

            # list of atoms present around each residue
            sub_atoms = list(atom for res in nearby_residues for atom in res.get_atoms())

            # list comprehension ----------
            # each res (=residue) is an amino acid
            # for res in nearby_residues:
            #     # each atom from amino acid
            #     for atom in res.get_atoms():
            #         sub_atoms.append(atom)

            selector = AtomSelector()
            selector.full_ids = set([atom.full_id for atom in sub_atoms])

            # saving each residue as PDB file
            sub_pdb_path = f"./tmp/cover/substructures/sub_{residue.full_id}.pdb"
            io.set_structure(orig_protein_structure)    
            io.save(file=sub_pdb_path, select=selector, preserve_atom_numbering=True)

            # !!! accepts only PDB files !!!
            mol = Molecule(sub_pdb_path)

            protein_prepped, report = systemPrepare(
                mol, return_details=True, pH=7)

            # print("---- molecule ----")
            # print(protein_prepped)
            # print(protein_prepped.charge)
            # print("---- molecule ----")

            # chain of the central residue
            target_chain = residue.parent.id
            # print(target_chain)

            # residue number
            target_resid = residue.id[1]
            # print(target_resid)

            # residue name
            target_name = residue.resname
            # print(target_name)

            for i in range(protein_prepped.numAtoms):
                chain = protein_prepped.chain[i]
                resid = int(protein_prepped.resid[i]) # might change in future
                resname = protein_prepped.resname[i] # might change in future
                atom_name = protein_prepped.name[i]

                # najít atom v kdtree a jemu to přiřadit ----------

                # skipping all atoms which do not belong to the central residue and all Hs
                # if chain != target_chain or resid != target_resid or resname != target_name or "H" in atom_name:
                if chain != target_chain or resid != target_resid or resname != target_name or atom_name.startswith("H"):
                    continue

                charge = float(protein_prepped.charge[i])

                formal_charges_arr.append(charge)

                # res_key = (chain, resid, resname)

                # if res_key not in final_residues_dict:
                #     final_residues_dict[res_key] = {}

                # final_residues_dict[res_key][atom_name] = charge

            # for i in range(protein_prepped.numAtoms):
            #     # if mol.name[i][0] == "H":
            #     #     continue

            #     resid = int(protein_prepped.resid[i])
            #     resname = protein_prepped.resname[i]
            #     chain = protein_prepped.chain[i]
            #     atom_name = protein_prepped.name[i]
            #     charge = int(protein_prepped.formalcharge[i])

            #     res_key = (chain, resid, resname)

            #     if res_key not in final_residues_dict:
            #         final_residues_dict[res_key] = {}

            #     final_residues_dict[res_key][atom_name] = charge

            # ---------------------------------------------------------------------------------
            # ---------------------------------------------------------------------------------
            # ---------------------------------------------------------------------------------
            # QUESTION FOR ONDREJ: SHOULD BE LIST OF CHARGES OR DICT AS SAID IN GOOGLE DOCS???
            # formal_charges_arr = list()
            # formal_charges_arr.append(charge)
            # ---------------------------------------------------------------------------------
            # ---------------------------------------------------------------------------------
            # ---------------------------------------------------------------------------------

        print(formal_charges_arr)
        return formal_charges_arr
    
    def assign_formal_charges_to_protein(self, path: str, ligands: dict, radius: int | float | None = None, pH: float = 7.0) -> Path:
        """
        Function for loading and adding hydrogens to protein given by path to PDB/CIF file.
        Achieved with moleculekit.
        """

        # checking if file is PDB or CIF, else error
        suffix = self.__pdb_or_mmcif(path)

        if suffix == "pdb":
            print("---- [protein] Loading protein PDB... ----")

            # loading protein
            protein = Molecule(path)

            # print(f"---- [protein] Adding hydrogens to protein (pH {pH})... ----")

            # adding hydrogens - remove them after
            # tady už ligandy musí mít vodíky z předchozího kroku ------
            protein_prepped, report = systemPrepare(
                protein, return_details=True, pH=pH)
            # print(protein_prepped)

            # placing ligand's formal charges back to the original structure - not needed after hydride ligand fix
            for ligand in ligands:
                # getting formal charges for current ligand
                ligand_charges = ligands[ligand]["formal_charges"]

                # selecting atoms of current ligand (True = found, False = not found)
                ligand_indices = protein_prepped.atomselect(f"resname {ligand}")

                # if number of ligand's atoms do not match count of ligand's charges, error
                if sum(ligand_indices) != len(ligand_charges):
                    raise ValueError("Number of atoms in ligand do not match number of charges")
                
                # rewritting charges of ligand's atoms
                ligand_idx = 0
                for i, is_lig in enumerate(ligand_indices):
                    if is_lig:
                        protein_prepped.charge[i] = ligand_charges[ligand_idx]
                        ligand_idx += 1

            # creating list of formal charges
            formal_charges_arr = list()
            # formal_charges_arr = protein_prepped.charge

            # iterating over all atoms in protein and pushing their charges to list
            for i in range(protein_prepped.numAtoms):
                atom_name = protein_prepped.name[i]
                # print(atom_name)

                # skipping all Hs
                # if "H" in atom_name:
                if atom_name.startswith("H"):
                    continue

                # charge = int(protein_prepped.formalcharge[i])
                charge = float(protein_prepped.charge[i])
                formal_charges_arr.append(charge)
            
            # creating output PDB file
            out_pdb = self.output_dir / "protein_prepared.pdb"
            protein_prepped.write(str(out_pdb))

            print(f"---- [protein] Protein saved to {out_pdb} ----")

            print("---------- charges-------------")
            print(formal_charges_arr)
            print("---------- charges-------------")
            return formal_charges_arr
        else:
            # if file is cif, use cover
            return self.__cover(path, radius)
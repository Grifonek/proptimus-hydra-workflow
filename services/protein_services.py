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

from biotite.structure.io import pdbx as biotite_mmCIF

from pdbfixer import PDBFixer

from openmm.app import PDBFile as openmm_PDB, PDBxFile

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
                mol, return_details=False, pH=7)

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
    
    def assign_formal_charges_to_protein(self, path: str, hydride_mask_path: str, charges_path: str, radius: int | float | None = None, pH: float = 7.0) -> Path:
        """
        Function for loading and adding hydrogens to protein given by path to PDB/CIF file.
        Achieved with moleculekit.
        """

        # checking if file is PDB or CIF, else error
        suffix = self.__pdb_or_mmcif(path)

        print("--- Assigning formal charges to {suffix} file structure ---")

        if suffix == "pdb":
            # loading hydride mask and ligand charges from hydride
            hydride_mask = np.load(hydride_mask_path)
            ligand_charges = np.load(charges_path)

            # loading protein with Hs on ligands
            protein = Molecule(str(path))

            # number of atoms in protein with Hs on ligands
            num_of_atoms = protein.numAtoms

            # safety check
            if num_of_atoms != hydride_mask.shape[0]:
                raise ValueError("Atom count mismatch between structure and hydride_mask")

            # copy of protein
            protein_cp = Molecule(str(path))

            # creating array of charges for orig protein
            protein_cp.charge[hydride_mask] = 0.0

            # adding hydrogens - remove them after
            # tady už ligandy musí mít vodíky z předchozího kroku
            protein_cp_prepped, report = systemPrepare(
                protein_cp, return_details=True, pH=pH
            )

            # dict for sum of parcial at. charges of each residue
            residues_partial_charges = dict()

            # iterating over protein after systemPrepare to create dict of resid and atom names
            # prepped_key_to_charge = dict()
            for i in range(protein_cp_prepped.numAtoms):
                # key = (protein_cp_prepped.resid[i], protein_cp_prepped.name[i])

                # assigning charge to current key for later mapping
                # prepped_key_to_charge[key] = float(protein_cp_prepped.charge[i])

                # # skipping hydrogens
                # if protein_cp_prepped.name[i].startswith("H"):
                #     continue

                # skipping water
                if protein_cp_prepped.resname[i] == "WAT":
                    continue

                # getting partial charges of each residue
                if protein_cp_prepped.resid[i] in residues_partial_charges.keys():
                    residues_partial_charges[protein_cp_prepped.resid[i]]["partial_charge"] += float(protein_cp_prepped.charge[i])
                else:
                    residues_partial_charges[protein_cp_prepped.resid[i]] = {
                        "partial_charge": float(protein_cp_prepped.charge[i]),
                        "residue_name": protein_cp_prepped.resname[i]
                    }

            # map of atoms in amino acids, which may have formal charge
            charged_residues = {
                # negatively charged
                "ASP": {"atoms": "OD2", "charge": -1},
                "GLU": {"atoms": "OE2", "charge": -1},

                # positively charged
                "LYS": {"atoms": "NZ", "charge": 1},
                "ARG": {"atoms": "NH1", "charge": 1},

                # Histidine :D
                "HIS": {"atoms": "ND1", "charge": 1}
            }

            # dict of residues and atoms with their formal charge
            residue_to_formal_atom = dict()

            # iterating over dict with partial charges and residues
            for resid, data in residues_partial_charges.items():
                total_charge = data["partial_charge"]
                resname = data["residue_name"]

                # skipping neutral residues
                if total_charge == 0:
                    continue

                # assigning residues their charged atoms
                if resname in charged_residues.keys():
                    residue_to_formal_atom[resname] = charged_residues[resname]["atoms"]

            # build final charge array
            formal_charges_arr = np.zeros(num_of_atoms, dtype=float)

            # mapping newly calc charges to original protein
            for i in range(num_of_atoms):
                if hydride_mask[i]:
                    # ligand atom = keep hydride charges
                    formal_charges_arr[i] = ligand_charges[i]
                    continue

                # resid = id of that amino acid, name = name of atom in that amino acid
                # key = (protein.resid[i], protein.name[i])

                resid = protein.resid[i]
                atom_name = protein.name[i]

                # residue name
                resname = protein.resname[i]

                # skipping non-charged residues
                if resname not in charged_residues:
                    continue

                # skipping res ids not found in map
                if resid not in residues_partial_charges:
                    continue

                # atoms which might carry non-zero formal charge
                target_atom = charged_residues[resname]["atoms"]

                if atom_name == target_atom:
                    formal_charges_arr[i] = charged_residues[resname]["charge"]
                else:
                    formal_charges_arr[i] = 0.0
                
                # if key in prepared protein then map calc charge to orig protein
                # if key in prepped_key_to_charge.keys():
                #     formal_charges_arr[i] = prepped_key_to_charge[key]

            protein.charge = formal_charges_arr
            protein.write(str(self.output_dir / "protein_final.pdb"))

            return formal_charges_arr

            # .atom name
            # .residue num - mělo by sedět dokupy s atom name
            # set from orig structure, budou tam atom names společně s residue names, přes to mapovat origo na systemPrepare

            # getting indexes of all atoms except Hs
            # protein_cp_indices = list(i for i, name in enumerate(protein_cp_prepped.name) if not name.startswith("H"))
            # print(protein_cp_indices)
            # print(len(protein_cp_indices)) # 1054 ?????????????????

            # check
            # if len(protein_cp_indices) != protein.numAtoms:
            #     raise RuntimeError("Heavy atoms count mismatch after systemPrepare")

            # build final charge array
            formal_charges_arr = np.zeros(protein.numAtoms, dtype=float)

            # for orig_idx, cp_idx in enumerate(protein_cp_indices):
            #     if hydride_mask[orig_idx]:
            #         formal_charges_arr[orig_idx] = ligand_charges[orig_idx]
            #     else:
            #         formal_charges_arr[orig_idx] = float(protein_cp_prepped.charge[cp_idx])

            # protein.charge = formal_charges_arr
            # protein.write(str(self.output_dir / "protein_final.pdb"))

            # print("---------- charges-------------")
            # print(formal_charges_arr)
            # print("---------- charges-------------")
            # return formal_charges_arr
        else:
            # if file is cif, use cover
            return self.__cover(path, radius)

    def fix_structure(self, protein: str):
        suffix = self.__pdb_or_mmcif(protein)

        print("--- Fixing {suffix} file structure ---")

        if suffix == "pdb":
            """
            PDB file is fixed by tool PDBFixer.
            https://github.com/openmm/pdbfixer

            PDBFixer solves common problems in protein structure files.
            It selects the first model, alternative locations, fills in missing heavy atoms, etc.
            """

            # path of fixed protein
            fixed_protein_path = f"{self.output_dir}/pdbfixer.pdb"

            # load structure by PDBFixer
            fixer = PDBFixer(filename=protein)

            # download templates for heteroresidues
            for residue in fixer.topology.residues():
                if residue.name not in fixer.templates.keys():
                    try:
                        fixer.downloadTemplate(residue.name)
                    except:
                        warning = f"PDBFixer could not download the template for this residue."
                        print(warning)

            # add heavy atoms
            fixer.missingResidues = {}
            fixer.findMissingAtoms()
            for residue, missing_atoms in fixer.missingAtoms.items():
                warning = f"Atom(s) {' '.join(atom.name for atom in missing_atoms)} were added by PDBFixer."
                print(warning)
            fixer.addMissingAtoms()
            openmm_PDB.writeFile(fixer.topology, fixer.positions, open(fixed_protein_path, 'w'), keepIds=True)

            # remove atoms with duplicit names
            # duplicit atoms could be directly in PDB or can be produces as bug in PDBFixer (2ki4)
            structure = PDB.PDBParser(QUIET=True).get_structure(id="structure", file=fixed_protein_path)[0]
            io = PDB.PDBIO()
            io.set_structure(structure)
            io.save(file=f"{self.output_dir}/duplicate_atoms_removed.pdb")

            return fixed_protein_path
        else:
            """
            mmCIF file is fixed by tool PDBFixer.
            https://github.com/openmm/pdbfixer

            PDBFixer solves common problems in protein structure files.
            It selects the first model, alternative locations, fills in missing heavy atoms, etc.
            """

            # path of fixed protein
            fixed_protein_path = f"{self.output_dir}/pdbfixer.cif"

            fixer = PDBFixer(filename=self.mmCIF_file)
            set_of_resnames = set([x.name for x in fixer.topology.residues()])


            # napsat komentář, proč to neděláme!

            # # download templates for heteroresidues
            # fixer_available_resnames = set(fixer.templates.keys())
            # for resname in set_of_resnames:
            #     if resname not in fixer_available_resnames:
            #         try:
            #             fixer.downloadTemplate(resname)
            #         except:
            #             exit(f"ERROR! Old version of pdbfixer installed or heteroresiduum {resname} does not exist!")

            # add heavy atoms
            fixer.missingResidues = {}
            fixer.findMissingAtoms()
            # with open(f"{self.data_dir}/logs/added_heavy_atoms.txt", "w") as added_heavy_atoms_file: # log it TODO
            #     for residue, residue_list in fixer.missingAtoms.items():
            #         for atom in residue_list:
            #             added_heavy_atoms_file.write(f"{residue} {atom}\n")
            fixer.addMissingAtoms()

            # write fixed structure to file
            PDBxFile.writeFile(fixer.topology, fixer.positions, open(fixed_protein_path, 'w'), keepIds=True)

            # PDBFixer removes values from a struct_conn block
            # and therefore only atom_site block is overwritten from PDBFixer to pdbfixer.cif.
            fixed_mmCIF_file = biotite_mmCIF.CIFFile.read(fixed_protein_path)
            self.biotite_mmCIF_file.block["atom_site"] = fixed_mmCIF_file.block["atom_site"]
            self.biotite_mmCIF_file.write(fixed_protein_path)
            # these three lines can be probably removed, after biotite 1.0.2 will be released
            mmcif_string = open(fixed_protein_path).read()
            repaired_mmcif_string = mmcif_string.replace("\n# ", "\n# \n")
            open(fixed_protein_path, "w").write(repaired_mmcif_string)

            return fixed_protein_path
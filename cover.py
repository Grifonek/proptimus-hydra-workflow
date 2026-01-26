import os
import random
from pathlib import Path

from typing import Tuple

from Bio import PDB
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.NeighborSearch import NeighborSearch
from Bio.PDB import PDBIO
from Bio.PDB.mmcifio import MMCIFIO
from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare

class AtomSelector(PDB.Select):
    """
    Support class for Biopython.
    After initialization, a set with all full ids of the atoms to be written into the substructure must be stored in self.full_ids.
    """
    def accept_atom(self, atom):
        return int(atom.full_id in self.full_ids)

def cover(orig_protein: str, radius: int | float, shift_coords: Tuple[float, float, float]):
    """
    Function for selecting some atom from protein PDB/mmCIF file, selecting substructure within radius around that atom, shifting substructure by some Angströms and saving modified protein as PDB file.

    args:
    orig_protein = path to protein PDB/mmCIF file
    radius = radius to search around selected atom
    shift_coords = x,y,z coordinates for moving substructure
    """

    # init
    parser_PDB = PDBParser(QUIET=True)
    io_PDB = PDBIO()

    parser_mmCIF = MMCIFParser(QUIET=True)
    io_mmCIF = MMCIFIO()

    # choosing right file_format based on input protein file suffix
    file_format = None
    if Path(orig_protein).suffix == ".pdb":
        file_format = "pdb"
    elif Path(orig_protein).suffix == ".cif":
        file_format = "cif"

    # loading protein PDB with biopython
    if file_format == "pdb":
        orig_protein_structure = parser_PDB.get_structure("structure", orig_protein)
    elif file_format == "cif":
        orig_protein_structure = parser_mmCIF.get_structure("structure", orig_protein)

    # selecting all atoms from original protein structure
    atoms = list(orig_protein_structure.get_atoms())

    # creating kdtree of all atoms for fast searching
    kdtree = NeighborSearch(atoms)

    os.makedirs("./tmp/cover/substructures", exist_ok=True)

    # getting all residues from mmCIF protein
    if file_format == "cif":
        residues_list = [res for res in orig_protein_structure.get_residues()]

        final_residues_dict = dict()

        # iterating over all residues
        for residue in residues_list:
            # getting geometric center of residue
            center = residue.center_of_mass(geometric=True) # only this residue formal charges interests me!!!

            # getting residues of around residue
            nearby_residues = kdtree.search(center=center, radius=radius, level="R")

            # list of atoms present around each residue
            sub_atoms = list()

            # each res (=residue) is an amino acid
            for res in nearby_residues:
                print("---- res ------")
                print(res)
                print("---- res ------")
                # each atom from amino acid
                for atom in res.get_atoms():
                    print("---- atom ------")
                    print(atom)
                    print("---- atom ------")
                    sub_atoms.append(atom)

            print("sub atoms list ------------------")
            print(sub_atoms)
            print("sub atoms list ------------------")

            selector = AtomSelector()
            selector.full_ids = set([atom.full_id for atom in sub_atoms])

            # saving each residue as PDB file
            io_PDB.set_structure(orig_protein_structure)    
            io_PDB.save(file=f"./tmp/cover/substructures/sub_{residue.full_id}.pdb", select=selector, preserve_atom_numbering=True)

            # extracting residue's PDB file path
            res_pdb_path = f"./tmp/cover/substructures/sub_{residue.full_id}.pdb"

            # !!! accepts only PDB files !!!
            mol = Molecule(res_pdb_path)

            protein_prepped, report = systemPrepare(
                mol, return_details=True, pH=7)

            print("---- molecule ----")
            print(protein_prepped)
            print(protein_prepped.formalcharge)
            print("---- molecule ----")

            for i in range(protein_prepped.numAtoms):
                # if mol.name[i][0] == "H":
                #     continue

                resid = int(protein_prepped.resid[i])
                resname = protein_prepped.resname[i]
                chain = protein_prepped.chain[i]
                atom_name = protein_prepped.name[i]
                charge = int(protein_prepped.formalcharge[i])

                res_key = (chain, resid, resname)

                if res_key not in final_residues_dict:
                    final_residues_dict[res_key] = {}

                final_residues_dict[res_key][atom_name] = charge

            print(final_residues_dict)

            return

    # creating coords for selected point = atom
    # picking random atom, should be selectable by user later
    center_atom = random.choice(atoms)
    coords = center_atom.coord

    # getting atoms of substructure around atom chosen by coords
    orig_protein_subatoms = kdtree.search(center=coords, radius=radius, level="A")

    # selector for substructure
    selector = AtomSelector()
    selector.full_ids = set([atom.full_id for atom in orig_protein_subatoms])

    # creating folder if does not exist
    os.makedirs("./tmp/cover", exist_ok=True)

    # saving substructure as PDB file
    io.set_structure(orig_protein_structure)
    if file_format == "pdb":
        io.save(file=f"./tmp/cover/substructure.pdb", select=selector, preserve_atom_numbering=True)
    elif file_format == "cif":
        io.save(filepath=f"./tmp/cover/substructure.pdb", select=selector, preserve_atom_numbering=True)

    # loading PDB substructure and shift each atom by some Angströms
    substructure = parser.get_structure("substructure", "./tmp/cover/substructure.pdb")
    num_of_shifted_atoms = 0
    for atom in substructure.get_atoms():
        num_of_shifted_atoms += 1
        atom.coord = atom.coord + shift_coords

    # saving shifted substructure in PDB file
    io.set_structure(substructure)
    if file_format == "pdb":
        io.save(file=f"./tmp/cover/shifted_substructure.pdb")
    if file_format == "cif":
        io.save(filepath=f"./tmp/cover/shifted_substructure.pdb")

    # loading shifted substructure PDB
    shifted_substructure = parser.get_structure("structure", "./tmp/cover/shifted_substructure.pdb")

    # getting shifted atoms
    shifted_atoms = {atom.full_id: atom.coord for atom in shifted_substructure.get_atoms()}
    matched_atoms = 0
    for atom in orig_protein_structure.get_atoms():
        if atom.full_id in shifted_atoms:
            matched_atoms += 1
            atom.coord = shifted_atoms[atom.full_id]

    # saving modified protein
    io.set_structure(orig_protein_structure)
    if file_format == "pdb":
        io.save(file=f"./tmp/cover/modified_protein.pdb")
    if file_format == "cif":
        io.save(filepath=f"./tmp/cover/modified_protein.pdb")

    # validation of result
    if matched_atoms == num_of_shifted_atoms:
        print("---- [cover] Substructure shifted and merged successfully. ----")
    else:
        raise ValueError("Something went wrong, number of shifted atoms do not match with number of atoms in substructure!")

    return

# cover("./PDBs/AF-L8BU87-F1-model_v6.pdb", 6.0, [1.0, 1.0, 1.0])
cover("./mmCIFs/AF-Q9FFD0-F1-model_v6.cif", 12.0, [1.0, 1.0, 1.0])
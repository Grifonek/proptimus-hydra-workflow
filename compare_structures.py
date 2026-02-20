import os

from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.NeighborSearch import NeighborSearch

def load_structure(path: str, structure_id: str):
    """loading structure from pdb or cif file"""
    ext = os.path.splitext(path)[1].lower()

    if ext in [".cif"]:
        parser = MMCIFParser(QUIET=True)
    elif ext in [".pdb"]:
        parser = PDBParser(QUIET=True)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    return parser.get_structure(structure_id, path)

def is_hydrogen(atom):
    """returning true if atom is hydrogen"""
    element = atom.element.strip() if atom.element else ""
    name = atom.get_name().strip()
    return element == "H" or name.startswith("H")

def is_heavy(atom):
    """returning true if atom is heavy"""
    return not is_hydrogen(atom)

def atom_id(atom):
    res = atom.get_parent()
    chain = res.get_parent()
    return f"{chain.id}:{res.resname}:{res.id[1]}:{atom.get_name()}"

def count_bound_hydrogens(atom, kdtree, radius=1.3):
    """counting hydrogens around heavy atom"""
    neighbors = kdtree.search(atom.coord, radius)
    hydrogens = [a for a in neighbors if is_hydrogen(a)]
    return len(hydrogens)

def compare_structures(
        protein_1: str,
        protein_2: str,
        radius: float = 0.1,
        hydrogen_radius: float = 1.3
    ):
    """main function for comparing 2 protein structures as pdb or cif file"""
    # loading both proteins
    my_protein = load_structure(protein_1, "prot1")
    pdb_charges_protein = load_structure(protein_2, "prot2")

    # selecting all atoms
    my_atoms = list(my_protein.get_atoms())
    pdb_charges_atoms = list(pdb_charges_protein.get_atoms())

    # selecting all heavy atoms
    my_heavy_atoms = list(a for a in my_atoms if is_heavy(a))
    pdb_charges_heavy_atoms = list(a for a in pdb_charges_atoms if is_heavy(a))

    # creating kdtrees
    my_kdtree = NeighborSearch(my_atoms)
    pdb_charges_kdtree = NeighborSearch(pdb_charges_atoms)
    pdb_charges_heavy_kdtree = NeighborSearch(pdb_charges_heavy_atoms)

    no_matches_arr = list()
    no_h_count_matches = list()

    for my_heavy_atom in my_heavy_atoms:
        # finding equivalent heavy atom in pdb charges structures
        matches = pdb_charges_heavy_kdtree.search(my_heavy_atom.coord, radius)

        if not matches:
            print(f"no match: {atom_id(my_heavy_atom)}")
            no_matches_arr.append(atom_id(my_heavy_atom))
            continue

        pdb_charges_atom = matches[0]

        # comparing hydrogens counts
        my_h_count = count_bound_hydrogens(my_heavy_atom, my_kdtree, hydrogen_radius)
        pdb_charges_h_count = count_bound_hydrogens(pdb_charges_atom, pdb_charges_kdtree, hydrogen_radius)

        if my_h_count != pdb_charges_h_count:
            print(f"hydrogen count mismatch: {my_h_count} vs {pdb_charges_h_count}")
            print(f"{atom_id(my_heavy_atom)} vs {atom_id(pdb_charges_atom)}")
            no_h_count_matches.append(
                (atom_id(my_heavy_atom),atom_id(pdb_charges_atom))
            )
    
    return no_matches_arr, no_h_count_matches

print(compare_structures("./results/MAIN_RESULT.pdb", "./mmCIFs/pdb_charges/2pws.cif"))
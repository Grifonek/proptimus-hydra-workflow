import os
import string
import tempfile
from collections import defaultdict

from Bio.PDB import PDBParser, PDBIO, Select, NeighborSearch, is_aa
from Bio.PDB.MMCIFParser import MMCIFParser

from moleculekit.molecule import Molecule
from moleculekit.tools.preparation import systemPrepare


# ----------------------------
# helpers
# ----------------------------

def is_hydrogen_atom(atom) -> bool:
    element = getattr(atom, "element", None)
    if element is not None and str(element).upper() == "H":
        return True
    return atom.get_name().strip().upper().startswith("H")


def residue_sort_key(residue):
    hetflag, resid, icode = residue.id
    return (resid, icode if icode is not None else "")


def residue_uid(residue):
    chain = residue.get_parent()
    hetflag, resid, icode = residue.id
    return (chain.id, int(resid), (icode or "").strip(), residue.resname)


def atom_uid(atom):
    residue = atom.get_parent()
    chain = residue.get_parent()
    hetflag, resid, icode = residue.id
    return (
        chain.id,
        int(resid),
        (icode or "").strip(),
        residue.resname,
        atom.get_name().strip(),
    )


def mk_atom_uid(mol, i):
    ins = ""
    if hasattr(mol, "insertion"):
        ins = str(mol.insertion[i]).strip()
    return (
        str(mol.chain[i]).strip(),
        int(mol.resid[i]),
        ins,
        str(mol.resname[i]).strip(),
        str(mol.name[i]).strip(),
    )


def get_standard_protein_residues(structure):
    residues = []
    for residue in structure.get_residues():
        if is_aa(residue, standard=True):
            residues.append(residue)
    return residues


def get_original_heavy_atoms(structure):
    atoms = []
    for residue in structure.get_residues():
        if not is_aa(residue, standard=True):
            continue
        for atom in residue.get_atoms():
            altloc = atom.get_altloc()
            if altloc not in (" ", "A", ""):
                continue
            if is_hydrogen_atom(atom):
                continue
            atoms.append(atom)
    return atoms


def residues_by_chain(structure):
    by_chain = defaultdict(list)
    for chain in structure.get_chains():
        for residue in chain:
            if is_aa(residue, standard=True):
                by_chain[chain.id].append(residue)
    for cid in by_chain:
        by_chain[cid].sort(key=residue_sort_key)
    return by_chain


def build_chain_index_maps(structure):
    """
    For each chain, map residue uid -> position in chain order.
    """
    by_chain = residues_by_chain(structure)
    maps = {}
    for cid, residues in by_chain.items():
        maps[cid] = {residue_uid(res): idx for idx, res in enumerate(residues)}
    return by_chain, maps


def selected_residue_intervals(selected_residues, by_chain, chain_index_maps):
    """
    From a set of selected residues, build contiguous intervals per chain
    based on sequence order inside that chain.
    """
    selected_by_chain = defaultdict(list)
    for residue in selected_residues:
        cid = residue.get_parent().id
        selected_by_chain[cid].append(residue)

    intervals = defaultdict(list)

    for cid, residues in selected_by_chain.items():
        idxs = sorted(chain_index_maps[cid][residue_uid(r)] for r in residues)
        if not idxs:
            continue

        start = idxs[0]
        prev = idxs[0]
        for idx in idxs[1:]:
            if idx == prev + 1:
                prev = idx
            else:
                intervals[cid].append((start, prev))
                start = idx
                prev = idx
        intervals[cid].append((start, prev))

    return intervals


def write_fragment_pdb(structure, selected_residues, out_pdb_path):
    """
    Write a local fragment PDB that:
    - contains complete residues only
    - preserves only standard AA heavy atoms
    - splits disjoint sequence chunks into separate synthetic chains
    - renumbers residues continuously within each synthetic chain

    Returns mapping:
      fragment_atom_uid -> original_atom_uid
    """
    by_chain, chain_index_maps = build_chain_index_maps(structure)
    intervals = selected_residue_intervals(
        selected_residues, by_chain, chain_index_maps)

    chain_names = list(string.ascii_uppercase +
                       string.ascii_lowercase + string.digits)
    if sum(len(v) for v in intervals.values()) > len(chain_names):
        raise RuntimeError(
            "Too many disjoint intervals in one fragment for simple chain renaming.")

    fragment_to_original = {}
    serial = 1
    next_chain_idx = 0

    with open(out_pdb_path, "w", encoding="utf-8") as fh:
        for orig_chain_id, ivals in intervals.items():
            chain_residues = by_chain[orig_chain_id]

            for start_idx, end_idx in ivals:
                frag_chain_id = chain_names[next_chain_idx]
                next_chain_idx += 1
                new_resid = 1

                for ridx in range(start_idx, end_idx + 1):
                    residue = chain_residues[ridx]
                    for atom in residue.get_atoms():
                        altloc = atom.get_altloc()
                        if altloc not in (" ", "A", ""):
                            continue
                        if is_hydrogen_atom(atom):
                            continue

                        name = atom.get_name()
                        resname = residue.resname
                        x, y, z = atom.coord
                        occ = atom.occupancy if atom.occupancy is not None else 1.0
                        bfac = atom.bfactor if atom.bfactor is not None else 0.0
                        element = (atom.element or name[0]).strip().upper()[:2]

                        # PDB ATOM formatting
                        line = (
                            f"ATOM  {serial:5d} "
                            f"{name:>4s}"
                            f" "
                            f"{resname:>3s} "
                            f"{frag_chain_id:1s}"
                            f"{new_resid:4d}"
                            f"    "
                            f"{x:8.3f}{y:8.3f}{z:8.3f}"
                            f"{occ:6.2f}{bfac:6.2f}"
                            f"          "
                            f"{element:>2s}\n"
                        )
                        fh.write(line)

                        frag_uid = (
                            frag_chain_id,
                            new_resid,
                            "",
                            resname,
                            name.strip(),
                        )
                        fragment_to_original[frag_uid] = atom_uid(atom)
                        serial += 1

                    new_resid += 1

                fh.write("TER\n")
        fh.write("END\n")

    return fragment_to_original


# ----------------------------
# main logic
# ----------------------------

def assign_charges_to_cif(path: str, pH: float = 7.0, radius: float = 10.0):
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("protein", path)

    # Original target atoms: only protein heavy atoms, original order
    original_atoms = get_original_heavy_atoms(structure)
    if not original_atoms:
        raise ValueError("No standard protein heavy atoms found.")

    original_atom_index = {
        atom_uid(atom): i for i, atom in enumerate(original_atoms)}
    charges = [None] * len(original_atoms)

    # NeighborSearch on original heavy atoms
    ns = NeighborSearch(original_atoms)

    residues = get_standard_protein_residues(structure)

    os.makedirs("./cif_charges/pdbs", exist_ok=True)

    for residue in residues:
        # 1) atom-level neighborhood around residue COM
        nearby_atoms = ns.search(
            center=residue.center_of_mass(geometric=True),
            radius=radius,
            level="A",
        )

        if not nearby_atoms:
            continue

        # 2) promote atom selection to WHOLE RESIDUES
        selected_residues = set()
        for atom in nearby_atoms:
            r = atom.get_parent()
            if is_aa(r, standard=True):
                selected_residues.add(r)

        # also force the center residue in
        selected_residues.add(residue)

        # 3) write chemically sane fragment:
        #    contiguous residue intervals only, no partial residues, rechain/renumber
        resid_tag = f"{residue.get_parent().id}_{residue.id[1]}_{(residue.id[2] or '').strip()}_{residue.resname}"
        pdb_path = os.path.join("./cif_charges/pdbs", f"{resid_tag}.pdb")

        frag_to_orig = write_fragment_pdb(
            structure, selected_residues, pdb_path)

        # 4) run systemPrepare on this local fragment
        mol = Molecule(pdb_path)

        try:
            prepped = systemPrepare(
                mol,
                pH=pH,
                return_details=False,
                verbose=False,
            )
        except Exception as e:
            print(f"Skipping residue {resid_tag}: systemPrepare failed: {e}")
            continue

        # 5) map prepared heavy-atom charges back to original atoms
        for i in range(prepped.numAtoms):
            el = str(prepped.element[i]).strip().upper(
            ) if prepped.element[i] is not None else ""
            nm = str(prepped.name[i]).strip().upper()
            if el == "H" or nm.startswith("H"):
                continue

            frag_uid = mk_atom_uid(prepped, i)
            orig_uid = frag_to_orig.get(frag_uid)
            if orig_uid is None:
                continue

            orig_idx = original_atom_index.get(orig_uid)
            if orig_idx is None:
                continue

            # fill only first time; if you want, you can average over multiple neighborhoods instead
            if charges[orig_idx] is None:
                charges[orig_idx] = float(prepped.charge[i])

    # final sanity check
    # missing = [i for i, q in enumerate(charges) if q is None]
    # if missing:
    #     raise RuntimeError(
    #         f"Could not assign charges to {len(missing)} / {len(charges)} original heavy atoms. "
    #         f"First missing indices: {missing[:20]}"
    #     )

    return charges


charges = assign_charges_to_cif("mmCIFs/2PWS.cif", pH=7.0, radius=10.0)
print("Assigned charges:", len(charges))
print(charges[:20])

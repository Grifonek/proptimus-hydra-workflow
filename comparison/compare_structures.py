from pprint import pprint
from collections import defaultdict
from typing import Any

import io
import os
import json

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.mmcifio import MMCIFIO
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.NeighborSearch import NeighborSearch


def load_structure(path: str, structure_id: str) -> Any:
    """loading structure from pdb or cif file"""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".cif":
        # Biopython rejects unknown B-factors ('?' / '.'), which HYDRA writes
        # for added hydrogens (F2b). Use a 0.0 placeholder, in memory only;
        # the comparison does not use B-factors.
        mmcif_dict = MMCIF2Dict(path)
        key = "_atom_site.B_iso_or_equiv"
        if key in mmcif_dict:
            mmcif_dict[key] = ["0.0" if b in ("?", ".") else b for b in mmcif_dict[key]]
        handle = io.StringIO()
        writer = MMCIFIO()
        writer.set_dict(mmcif_dict)
        writer.save(handle)
        handle.seek(0)
        return MMCIFParser(QUIET=True).get_structure(structure_id, handle)
    elif ext == ".pdb":
        parser = PDBParser(QUIET=True)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    return parser.get_structure(structure_id, path)


def is_hydrogen(atom: Any) -> bool:
    """returning true if atom is hydrogen"""
    element = atom.element.strip() if atom.element else ""
    name = atom.get_name().strip()
    return element == "H" or name.startswith("H")  # .............


def is_heavy(atom: Any) -> bool:
    """returning true if atom is heavy"""
    return not is_hydrogen(atom)


def atom_id(atom: Any) -> str:
    res = atom.get_parent()
    chain = res.get_parent()
    return f"{chain.id}:{res.resname}:{res.id[1]}:{atom.get_name()}"


def identity_key(atom: Any) -> tuple[str, int, str, str, str]:
    """chain, residue number, insertion code, residue name, atom name
    (hetflag left out: PDB and CIF parsers may set it differently)"""
    res = atom.get_parent()
    chain = res.get_parent()
    return (
        str(chain.id),
        int(res.id[1]),
        str(res.id[2]).strip(),
        str(res.resname).strip(),
        atom.get_name().strip(),
    )


def atom_info(atom: Any) -> dict[str, object]:
    """structured atom info for json output"""
    res = atom.get_parent()
    chain = res.get_parent()
    return {
        "chain": str(chain.id),
        "resname": str(res.resname),
        "resid": int(res.id[1]),
        "atom_name": str(atom.get_name()),
        "atom_id": atom_id(atom),
        "coord": [float(x) for x in atom.coord],
    }


def residue_id_from_atom(atom: Any) -> str:
    res = atom.get_parent()
    chain = res.get_parent()
    return f"{chain.id}:{res.resname}:{res.id[1]}"


# minimal H search radius for heavy atoms with long X-H bonds
# (S-H ~1.34-1.37 A, Se-H ~1.45-1.56 A); nearest non-bonded H is ~2.4 A away
ELEMENT_H_RADIUS = {"S": 1.6, "SE": 1.7}


def count_bound_hydrogens(atom: Any, kdtree: Any, radius: float = 1.3) -> int:
    """count bonded hydrogens for same residue"""

    # getting residue where atom belongs
    res = atom.get_parent()

    # longer X-H bonds need a larger radius than the default
    element = atom.element.strip().upper() if atom.element else ""
    radius = max(radius, ELEMENT_H_RADIUS.get(element, 0.0))

    # searching for neighbors of that atom
    neighbors = kdtree.search(atom.coord, radius, level="A")

    # hydrogens count on that same residue
    hydrogens = [
        a for a in neighbors  # iterating over neighbors
        if is_hydrogen(a)  # checking if atom is hydrogen
        # same residue for atom and atom in neighbors (prevents taking random hydrogen from another molecule/residue nearby atom)
        and a.get_parent() == res
    ]
    return len(hydrogens)


def save_mismatch_report(
    protein_1: str,
    protein_2: str,
    no_matches_arr: list[dict[str, object]],
    no_h_count_matches: list[dict[str, object]],
    output_json_path: str,
) -> None:
    """save mismatches into json for easier debugging"""

    grouped_by_residue = defaultdict(lambda: {
        "no_coordinate_match_atoms": [],
        "hydrogen_count_mismatches": []
    })

    # no coordinate match section
    no_match_entries = []
    for item in no_matches_arr:
        atom_data = item["protein_1_atom"]
        residue_key = f'{atom_data["chain"]}:{atom_data["resname"]}:{atom_data["resid"]}'

        no_match_entries.append(item)
        grouped_by_residue[residue_key]["no_coordinate_match_atoms"].append(
            item)

    # hydrogen mismatch section
    h_mismatch_entries = []
    for item in no_h_count_matches:
        atom_data = item["protein_1_atom"]
        residue_key = f'{atom_data["chain"]}:{atom_data["resname"]}:{atom_data["resid"]}'

        h_mismatch_entries.append(item)
        grouped_by_residue[residue_key]["hydrogen_count_mismatches"].append(
            item)

    grouped_summary = []
    for residue_key, data in grouped_by_residue.items():
        grouped_summary.append({
            "residue": residue_key,
            "num_no_coordinate_match_atoms": len(data["no_coordinate_match_atoms"]),
            "num_hydrogen_count_mismatches": len(data["hydrogen_count_mismatches"]),
            "no_coordinate_match_atoms": data["no_coordinate_match_atoms"],
            "hydrogen_count_mismatches": data["hydrogen_count_mismatches"],
        })

    report = {
        "protein_1": protein_1,
        "protein_2": protein_2,
        "summary": {
            "num_no_coordinate_match_atoms": len(no_match_entries),
            "num_hydrogen_count_mismatches": len(h_mismatch_entries),
            "num_residues_with_any_issue": len(grouped_summary),
        },
        "no_coordinate_match_atoms": no_match_entries,
        "hydrogen_count_mismatches": h_mismatch_entries,
        "grouped_by_residue": grouped_summary,
    }

    os.makedirs(os.path.dirname(output_json_path) or ".", exist_ok=True)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Mismatch JSON written to: {output_json_path}")


def compare_structures(
    protein_1: str,
    protein_2: str,
    radius: float = 0.1,
    hydrogen_radius: float = 1.3,
    output_json_path: str = "./comparison/comparison_mismatches.json",
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """main function for comparing 2 protein structures as pdb or cif file"""

    my_protein = load_structure(protein_1, "prot1")
    pdb_charges_protein = load_structure(protein_2, "prot2")

    my_atoms = list(my_protein.get_atoms())
    pdb_charges_atoms = list(pdb_charges_protein.get_atoms())

    my_heavy_atoms = [a for a in my_atoms if is_heavy(a)]
    pdb_charges_heavy_atoms = [a for a in pdb_charges_atoms if is_heavy(a)]

    my_kdtree = NeighborSearch(my_atoms)
    pdb_charges_kdtree = NeighborSearch(pdb_charges_atoms)
    pdb_charges_heavy_kdtree = NeighborSearch(pdb_charges_heavy_atoms)

    # fallback lookup by atom identity for heavy atoms whose coordinates moved
    pdb_charges_heavy_by_identity = {}
    for a in pdb_charges_heavy_atoms:
        pdb_charges_heavy_by_identity.setdefault(identity_key(a), a)

    no_matches_arr = []
    no_h_count_matches = []

    for my_heavy_atom in my_heavy_atoms:
        matches = pdb_charges_heavy_kdtree.search(
            my_heavy_atom.coord, radius, level="A"
        )

        if matches:
            pdb_charges_atom = matches[0]
            matched_by = "coordinates"
        else:
            print(f"no match: {atom_id(my_heavy_atom)}")
            no_matches_arr.append({
                "protein_1_atom": atom_info(my_heavy_atom),
                "reason": f"No matching heavy atom found in protein_2 within radius {radius}"
            })
            # still compare hydrogens of the same-named atom, if it exists
            pdb_charges_atom = pdb_charges_heavy_by_identity.get(
                identity_key(my_heavy_atom)
            )
            if pdb_charges_atom is None:
                continue
            matched_by = "identity"

        my_h_count = count_bound_hydrogens(
            my_heavy_atom, my_kdtree, hydrogen_radius
        )
        pdb_charges_h_count = count_bound_hydrogens(
            pdb_charges_atom, pdb_charges_kdtree, hydrogen_radius
        )

        if my_h_count != pdb_charges_h_count:
            no_h_count_matches.append({
                "protein_1_atom": atom_info(my_heavy_atom),
                "protein_1_h_count": int(my_h_count),
                "protein_2_atom": atom_info(pdb_charges_atom),
                "protein_2_h_count": int(pdb_charges_h_count),
                "difference": int(my_h_count - pdb_charges_h_count),
                "matched_by": matched_by,
            })

    save_mismatch_report(
        protein_1=protein_1,
        protein_2=protein_2,
        no_matches_arr=no_matches_arr,
        no_h_count_matches=no_h_count_matches,
        output_json_path=output_json_path
    )

    return no_matches_arr, no_h_count_matches


# pprint(compare_structures("./results/MAIN_RESULT.pdb",
#        "./mmCIFs/pdb_charges/2pws.cif"))
# pprint(
#     compare_structures(
#         "./comparison/structures/1H2O_final_final_3/MAIN_RESULT_pdb.pdb",
#         "./pdb_charges_reff/1H2O/1h2o.cif",
#     )
# )

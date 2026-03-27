import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_residue_entry(entry: dict[str, Any], source_label: str) -> dict[str, Any]:
    """
    Convert one residue entry from either JSON format into a common structure.
    Expected supported formats:

    Format A:
    {
        "chain": "A",
        "resid": 15,
        "resname": "GLU",
        "partial_charge_sum": -0.99,
        "kdtree_formal_charge": -1
    }

    Format B:
    {
        "chain": "A",
        "resid": 15,
        "resname": "GLU",
        "partial_charge_sum": -0.99,
        "kdtree_residue_formal_charge_sum": -1
    }
    """
    chain = str(entry["chain"])
    resid = int(entry["resid"])
    resname = str(entry.get("resname", entry.get("residue_name", "")))

    partial_charge_sum = entry.get("partial_charge_sum", None)
    if partial_charge_sum is not None:
        partial_charge_sum = float(partial_charge_sum)

    kdtree_formal_charge = entry.get(
        "kdtree_formal_charge",
        entry.get("kdtree_residue_formal_charge_sum", None)
    )
    if kdtree_formal_charge is not None:
        kdtree_formal_charge = int(kdtree_formal_charge)

    return {
        "source": source_label,
        "chain": chain,
        "resid": resid,
        "resname": resname,
        "partial_charge_sum": partial_charge_sum,
        "partial_charge_sum_rounded": (
            None if partial_charge_sum is None else int(
                round(partial_charge_sum))
        ),
        "kdtree_formal_charge": kdtree_formal_charge,
    }


def build_residue_map(data: dict[str, Any], source_label: str) -> dict[tuple[str, int, str], dict[str, Any]]:
    residues = data.get("residues", [])
    residue_map = {}

    for entry in residues:
        normalized = normalize_residue_entry(entry, source_label)
        key = (
            normalized["chain"],
            normalized["resid"],
            normalized["resname"],
        )
        residue_map[key] = normalized

    return residue_map


def compare_charge_jsons(
    json_path_1: str | Path,
    json_path_2: str | Path,
    output_path: str | Path = "charge_mismatches.json",
) -> Path:
    data1 = load_json(json_path_1)
    data2 = load_json(json_path_2)

    map1 = build_residue_map(data1, source_label="file1")
    map2 = build_residue_map(data2, source_label="file2")

    all_keys = sorted(set(map1.keys()) | set(map2.keys()),
                      key=lambda x: (x[0], x[1], x[2]))

    mismatches = {
        "file1": str(json_path_1),
        "file2": str(json_path_2),
        "mismatches": []
    }

    for key in all_keys:
        entry1 = map1.get(key)
        entry2 = map2.get(key)

        # residue missing in one of the files
        if entry1 is None or entry2 is None:
            mismatches["mismatches"].append({
                "chain": key[0],
                "resid": key[1],
                "resname": key[2],
                "reason": "missing_residue",
                "file1": entry1,
                "file2": entry2,
            })
            continue

        partial_sum_1 = entry1["partial_charge_sum"]
        partial_sum_2 = entry2["partial_charge_sum"]

        partial_sum_rounded_1 = entry1["partial_charge_sum_rounded"]
        partial_sum_rounded_2 = entry2["partial_charge_sum_rounded"]

        kdtree_1 = entry1["kdtree_formal_charge"]
        kdtree_2 = entry2["kdtree_formal_charge"]

        # compare both quantities
        partial_mismatch = partial_sum_rounded_1 != partial_sum_rounded_2
        kdtree_mismatch = kdtree_1 != kdtree_2

        if partial_mismatch or kdtree_mismatch:
            mismatches["mismatches"].append({
                "chain": key[0],
                "resid": key[1],
                "resname": key[2],
                "reason": {
                    "partial_charge_sum_formal_charge_mismatch": partial_mismatch,
                    "kdtree_formal_charge_mismatch": kdtree_mismatch,
                },
                "file1": {
                    "partial_charge_sum": partial_sum_1,
                    "partial_charge_sum_rounded": partial_sum_rounded_1,
                    "kdtree_formal_charge": kdtree_1,
                },
                "file2": {
                    "partial_charge_sum": partial_sum_2,
                    "partial_charge_sum_rounded": partial_sum_rounded_2,
                    "kdtree_formal_charge": kdtree_2,
                },
            })

    output_path = Path(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(mismatches, f, indent=2)

    return output_path


json_file_1 = "./cif_charges/results/formal_charges.json"
json_file_2 = "./results/protein_residue_charge_comparison.json"
output_file = "mmcif_pdb_charge_mismatches.json"

out = compare_charge_jsons(json_file_1, json_file_2, output_file)
print(f"Mismatch JSON written to: {out}")

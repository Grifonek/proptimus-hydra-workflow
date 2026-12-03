"""
H...H contacts under 1.5 A per 1000 H: HYDRA output tree against the deposited neutron models (issue #12).

The same definition is applied to both sides: first model, first altloc, D counted as H, no
symmetry copies. The parent of an H is the nearest heavy atom within 1.3 A (an H without one is its
own parent). H/D modelled at the same site (same parent, within 0.5 A) count as one H. A contact is a
pair of H closer than 1.5 A with different parents (geminal pairs such as water H1-H2 are excluded);
intra- and inter-residue pairs, ligands and waters are all counted.

Compared: the CIF runs of the 21 neutron entries (``<ID>/<ID>_cif/main_results/MAIN_RESULT.cif``)
against ``docs/metal_rules/data/neutron/<ID>.cif.gz``, per structure and pooled. The pooled rate of
every other run of the tree (X-ray inputs, PDB and CIF) is printed but not gated.

Gate: pooled neutron-run rate <= 3x the pooled deposited rate.

Usage (from the repository root, environment of the workflow active)::

    python scripts/hh_contacts.py test_structures/after [OTHER_TREE ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parent.parent
NEUTRON_DIR = REPO / "docs" / "metal_rules" / "data" / "neutron"
CONTACT = 1.5
PARENT = 1.3
SAME_SITE = 0.5
GATE_FACTOR = 3.0


def count_contacts(path: Path) -> tuple[int, int]:
    """(H...H contacts, H count) of one structure file"""

    structure = gemmi.read_structure(str(path))
    structure.remove_alternative_conformations()
    hydrogens, heavy = [], []
    for chain in structure[0]:
        for residue in chain:
            for atom in residue:
                position = (atom.pos.x, atom.pos.y, atom.pos.z)
                (hydrogens if atom.element.name.upper() in ("H", "D") else heavy).append(position)
    if not hydrogens:
        return 0, 0
    h_coord = np.asarray(hydrogens, dtype=float)
    parents = np.arange(len(h_coord)) + len(heavy)  # own parent by default
    if heavy:
        distance, nearest = cKDTree(np.asarray(heavy, dtype=float)).query(
            h_coord, distance_upper_bound=PARENT
        )
        found = np.isfinite(distance)
        parents[found] = nearest[found]

    # H/D at the same site: one H
    keep = np.ones(len(h_coord), dtype=bool)
    for a, b in sorted(cKDTree(h_coord).query_pairs(SAME_SITE)):
        if parents[a] == parents[b] and keep[a] and keep[b]:
            keep[b] = False
    h_coord, parents = h_coord[keep], parents[keep]

    contacts = sum(
        1 for a, b in cKDTree(h_coord).query_pairs(CONTACT) if parents[a] != parents[b]
    )
    return contacts, len(h_coord)


def rate(contacts: int, hydrogens: int) -> float:
    return 1000.0 * contacts / hydrogens if hydrogens else 0.0


def benchmark(tree: Path) -> bool:
    print(f"== {tree}")
    neutron_ids = sorted(path.name.split(".")[0] for path in NEUTRON_DIR.glob("*.cif.gz"))
    print(f"{'entry':<8}{'HYDRA':>8}{'H':>9}{'/1000':>8}{'deposited':>11}{'H':>9}{'/1000':>8}")
    run_total = [0, 0]
    deposited_total = [0, 0]
    for pdb_id in neutron_ids:
        result = tree / pdb_id / f"{pdb_id}_cif" / "main_results" / "MAIN_RESULT.cif"
        if not result.is_file():
            print(f"{pdb_id:<8} missing {result}")
            continue
        run = count_contacts(result)
        deposited = count_contacts(NEUTRON_DIR / f"{pdb_id}.cif.gz")
        for total, (c, h) in ((run_total, run), (deposited_total, deposited)):
            total[0] += c
            total[1] += h
        print(
            f"{pdb_id:<8}{run[0]:>8}{run[1]:>9}{rate(*run):>8.2f}"
            f"{deposited[0]:>11}{deposited[1]:>9}{rate(*deposited):>8.2f}"
        )
    print(
        f"{'pooled':<8}{run_total[0]:>8}{run_total[1]:>9}{rate(*run_total):>8.2f}"
        f"{deposited_total[0]:>11}{deposited_total[1]:>9}{rate(*deposited_total):>8.2f}"
    )

    xray_total = [0, 0]
    for result in sorted(tree.glob("*/*/main_results/MAIN_RESULT.*")):
        if result.parents[2].name in neutron_ids:
            continue
        c, h = count_contacts(result)
        xray_total[0] += c
        xray_total[1] += h
    print(f"other runs (not gated): {xray_total[0]} / {xray_total[1]} H = {rate(*xray_total):.2f} per 1000 H")

    limit = GATE_FACTOR * rate(*deposited_total)
    ok = run_total[1] > 0 and rate(*run_total) <= limit
    print(f"gate: neutron runs {rate(*run_total):.2f} <= {GATE_FACTOR:g} x deposited = {limit:.2f}")
    print("GATE", "PASSED" if ok else "FAILED")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("trees", nargs="+", type=Path)
    args = parser.parse_args()
    results = [benchmark(tree) for tree in args.trees]
    return 0 if results[0] else 1


if __name__ == "__main__":
    sys.exit(main())

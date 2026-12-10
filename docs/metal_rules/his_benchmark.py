"""
His states of a workflow output tree against the neutron structures (issue #2 gate).

For every His of the 21 neutron entries (``validation.NEUTRON``) with modelled H/D on
its ring, the state of the deposited model (HID, HIE or HIP: H/D positions within
1.2 A of ND1/NE2 with summed occupancy >= 0.65) is compared with the state in the
result of the CIF run (``<ID>/<ID>_cif/main_results/MAIN_RESULT.*``) and with the
naive "every His is HIE". His with an ambiguous occupancy (0.35-0.65) or without H/D
on both ring N are skipped. "Near a metal": a ring N within 3.0 A of a metal atom.

Gate (issues #2, #31): the His agreement, overall and away from metals, at least the
naive baseline; near metals at least NEAR_METAL_MIN; both HIE and HIP predicted away
from metals. The HIP recall is printed but not gated (at pH 7.0 PROPKA puts few of the
neutron HIP above the pH; see metal_protonation_rules.tex).

Usage (from the repository root, environment of the workflow active)::

    python docs/metal_rules/his_benchmark.py test_structures/after [OTHER_TREE ...]
"""

from __future__ import annotations

import argparse
import gzip
import io
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import biotite.structure.io as strucio
import biotite.structure.io.pdbx as pdbx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation import AMBIGUOUS, HERE, NEUTRON, run_dir  # noqa: E402

METALS = {
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA", "MN", "FE", "CO", "NI", "CU", "ZN",
    "CD", "HG", "PT", "PD", "AG", "AU", "MO", "W", "V", "CR", "AL", "GA", "TL", "PB", "SN",
    "SB", "BI", "Y", "LA", "CE", "PR", "ND", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "YB", "LU",
}
HIS = ("HIS", "HID", "HIE", "HIP")
METAL_CUTOFF = 3.0
#: near-metal His agreement of the metal rules before issue #31; must not get worse
NEAR_METAL_MIN = 0.977


def _state(nd1: bool, ne2: bool) -> str | None:
    return "HIP" if nd1 and ne2 else "HID" if nd1 else "HIE" if ne2 else None


def _protonated(residue, atom_name: str, occupancy: bool) -> tuple[bool, bool]:
    """(carries an H/D, ambiguous) for ring N atom_name of one residue"""

    n = residue[residue.atom_name == atom_name]
    hd = residue[np.isin(np.char.upper(residue.element.astype(str)), ["H", "D"])]
    if len(n) == 0 or len(hd) == 0:
        return False, False
    near = hd[np.linalg.norm(hd.coord - n.coord[0], axis=1) <= 1.2]
    if not occupancy:
        return len(near) > 0, False
    clusters: list[list] = []
    for atom in near:
        for cluster in clusters:
            if np.linalg.norm(cluster[0] - atom.coord) < 0.35:
                cluster[1] += float(atom.occupancy)
                break
        else:
            clusters.append([atom.coord.copy(), float(atom.occupancy)])
    total = sum(c[1] for c in clusters)
    return total >= AMBIGUOUS[1], AMBIGUOUS[0] < total < AMBIGUOUS[1]


def _residues(atoms):
    keys = zip(atoms.chain_id, atoms.res_id, np.char.strip(atoms.ins_code.astype(str)))
    out: dict[tuple, list[int]] = {}
    for index, key in enumerate(keys):
        out.setdefault((str(key[0]), int(key[1]), str(key[2])), []).append(index)
    return out


def neutron_states(pdb_id: str) -> dict[tuple, str]:
    with gzip.open(HERE / "data" / "neutron" / f"{pdb_id}.cif.gz", "rt") as handle:
        cif = pdbx.CIFFile.read(io.StringIO(handle.read()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = pdbx.get_structure(cif, model=1, altloc="all", extra_fields=["occupancy"])
    atoms = atoms[np.isin(atoms.res_name, HIS)]
    states = {}
    for key, indices in _residues(atoms).items():
        residue = atoms[indices]
        nd1, amb1 = _protonated(residue, "ND1", True)
        ne2, amb2 = _protonated(residue, "NE2", True)
        state = _state(nd1, ne2)
        if state is not None and not (amb1 or amb2):
            states[key] = state
    return states


def result_states(tree: str, pdb_id: str) -> tuple[dict[tuple, str], set[tuple]]:
    """States of the result and the His keys with a ring N within METAL_CUTOFF of a metal"""

    path = next((run_dir(tree, pdb_id) / "main_results").glob("MAIN_RESULT.*"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms = strucio.load_structure(str(path), model=1)
    metals = atoms[np.isin(np.char.upper(atoms.element.astype(str)), list(METALS))]
    his = atoms[np.isin(atoms.res_name, HIS)]
    states, near_metal = {}, set()
    for key, indices in _residues(his).items():
        residue = his[indices]
        states[key] = _state(_protonated(residue, "ND1", False)[0], _protonated(residue, "NE2", False)[0])
        ring_n = residue[np.isin(residue.atom_name, ["ND1", "NE2"])]
        if len(metals) and len(ring_n):
            distances = np.linalg.norm(ring_n.coord[:, None, :] - metals.coord[None, :, :], axis=2)
            if distances.min() <= METAL_CUTOFF:
                near_metal.add(key)
    return states, near_metal


def benchmark(tree: str) -> bool:
    rows = []
    for pdb_id in NEUTRON:
        observed = neutron_states(pdb_id)
        predicted, near_metal = result_states(tree, pdb_id)
        for key, state in observed.items():
            if key in predicted:
                rows.append((state, predicted[key], key in near_metal))

    def score(selection):
        n = len(selection)
        hydra = sum(o == p for o, p, _ in selection)
        naive = sum(o == "HIE" for o, _, _ in selection)
        return n, hydra, naive

    print(f"== {tree}")
    print("HYDRA \\ neutron   HID   HIE   HIP")
    table = Counter((p, o) for o, p, _ in rows)
    for p in ("HID", "HIE", "HIP", None):
        print(f"{str(p):<16}" + "".join(f"{table[(p, o)]:>6}" for o in ("HID", "HIE", "HIP")))
    ok = True
    for label, selection in (
        ("all His", rows),
        (f"His > {METAL_CUTOFF} A from metal", [r for r in rows if not r[2]]),
    ):
        n, hydra, naive = score(selection)
        print(f"{label}: n={n}  HYDRA {hydra} ({100 * hydra / n:.1f} %)  naive all-HIE {naive} ({100 * naive / n:.1f} %)")
        ok &= hydra >= naive
    n, hydra, _ = score([r for r in rows if r[2]])
    if n:
        print(f"His <= {METAL_CUTOFF} A from metal: n={n}  HYDRA {hydra} ({100 * hydra / n:.1f} %)  "
              f"gate >= {100 * NEAR_METAL_MIN:.1f} %")
        ok &= hydra / n >= NEAR_METAL_MIN
    hip = [r for r in rows if r[0] == "HIP"]
    print(f"HIP recall (not gated): {sum(p == 'HIP' for _, p, _ in hip)}/{len(hip)}")
    away = Counter(p for _, p, near in rows if not near)
    print(f"HYDRA states away from metals: {dict(away)}")
    ok &= away["HIE"] > 0 and away["HIP"] > 0
    print("GATE", "PASSED" if ok else "FAILED")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("trees", nargs="+")
    args = parser.parse_args()
    results = [benchmark(tree) for tree in args.trees]
    return 0 if results[0] else 1


if __name__ == "__main__":
    sys.exit(main())

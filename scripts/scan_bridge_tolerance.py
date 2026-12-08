"""BRIDGE_TOLERANCE scan (issue #29): waters bound to >= 2 free d/p-block ions in the CIF runs of an
output tree and their W2 charge with BRIDGE_TOLERANCE 0, 0.25, 0.5 and 0.75 A (rules re-applied to
hydride/protein_w_hs_on_ligands.*, as scripts/check_metal_rules.py reads it).

Usage (repository root, environment active): python scripts/scan_bridge_tolerance.py test_structures/after
"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_metal_rules import Run
from hydra_workflow.services.metal_protonation import core
from hydra_workflow.services.metal_protonation.data import MetalClass
tree = Path(sys.argv[1])
VALUES = (0.0, 0.25, 0.5, 0.75)
for run_dir in sorted(tree.glob("*/*_cif")):
    if not (run_dir / "formal_charges" / "metal_sites.json").is_file():
        continue
    run = Run(run_dir)
    res = {}
    for v in VALUES:
        core.BRIDGE_TOLERANCE = v
        res[v] = run.apply(run.heavy, run.heavy_charges)
    base = res[0.5]
    metals = {m.index: m for m in base.metals}
    by = {}
    for c in base.contacts:
        m = metals[c.metal]
        if str(run.heavy.res_name[c.donor]) in core.WATER_NAMES and m.free_ion and m.metal_class == MetalClass.DP_BLOCK:
            by.setdefault(c.donor, []).append(f"{run.label(c.metal)}{'['+c.symmetry+']' if c.symmetry else ''} {c.distance:.2f} (+{c.distance-c.reference_distance:.2f})")
    for d, cs in by.items():
        if len(cs) < 2: continue
        print(run.name, run.label(d), " | ".join(cs), " charges:", [int(res[v].charges[d]) for v in VALUES])
    for v in VALUES:
        diff = np.flatnonzero(res[v].charges != base.charges)
        if len(diff): print("  ", run.name, "tol", v, "differs at", [run.label(i) for i in diff])

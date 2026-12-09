"""
Sensitivity of the metal-site decisions to their thresholds.

The metal-site step is re-run on its own inputs, which an output tree of
test_structures/run_workflow.sh keeps for every run with metals:

* the source structure of the final Hydride step
  (``hydride/protein_w_hs_on_ligands.*``, heavy atoms with their bonds),
* the formal charges before the step: those of the run
  (``formal_charges/formal_charges.npy``) with the charge every rule
  application of ``formal_charges/metal_sites.json`` found (``old_charge``),
* the pH and the neutron flag (``formal_charges/metal_sites.json``).

The run with the default values must reproduce the audit of the workflow
exactly (contacts, rule applications, flips); the script stops otherwise.
Then one value at a time is changed and every formal charge that differs
from the default run is listed, with the number of contacts and the flips.
Varied are

* the distance tolerance of D2,
* the direction threshold of D3 (X-D-M angle) and its ring-plane limit,
* the thresholds of the flip detection (P10).

The observed values closest to the thresholds (margins) are reported too:
the largest excess of an accepted contact over its reference distance, the
smallest X-D-M angle and the largest angle to the ring plane of an accepted
contact.

Result: ``generated/sensitivity.json`` (table in the PDF via build_docs.py).
The workflow results do not change.

Usage (from the repository root, environment of the workflow active)::

    HYDRA_CCD_PATH=... python docs/metal_rules/sensitivity.py --tree test_structures/after
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import biotite.structure.io as strucio

HERE = Path(__file__).resolve().parent
GEN = HERE / "generated"
sys.path.insert(0, str(HERE.parents[1]))

from hydra_workflow.services.covalent_anchors import anchored_group_atoms  # noqa: E402
from hydra_workflow.services.metal_protonation import core  # noqa: E402
from hydra_workflow.services.metal_protonation.data import (  # noqa: E402
    DEFAULT_MIN_ANGLE,
    DEFAULT_TOLERANCE,
    FLIP_MARGIN,
    FLIP_MAX_PLANE_DISTANCE,
    FLIP_MIN_ANGLE,
    RING_MAX_OUT_OF_PLANE_ANGLE,
)
from hydra_workflow.services.histidine_tautomers import (  # noqa: E402
    HISTIDINE_TAUTOMERS_FILENAME,
    histidine_rings,
    load_histidine_tautomers,
)
from hydra_workflow.services.metal_services import (  # noqa: E402
    Identity,
    _ChargesAsWritten,
    crystal_symmetry,
    load_short_to_original,
)

AUDIT = Path("formal_charges") / "metal_sites.json"
CHARGES = Path("formal_charges") / "formal_charges.npy"
SOURCES = (Path("hydride") / "protein_w_hs_on_ligands.pdb", Path("hydride") / "protein_w_hs_on_ligands.cif")

#: (group, value as shown, keyword arguments of the detection, module globals of core.py)
VARIANTS = (
    [("distance_tolerance", f"{v:.2f}", {"tolerance": v}, {}) for v in (0.50, 0.60, 0.90, 1.00)]
    + [("direction_angle", f"{v:.0f}", {"min_angle": v}, {}) for v in (60.0, 80.0, 90.0)]
    + [("ring_plane_angle", f"{v:.0f}", {"max_out_of_plane": v}, {}) for v in (30.0, 35.0, 60.0, 90.0)]
    + [("flip_margin", f"{v:.1f}", {}, {"_FLIP_MARGIN": v}) for v in (0.3, 0.7)]
    + [("flip_angle", f"{v:.0f}", {}, {"_FLIP_MIN_ANGLE": v}) for v in (90.0, 110.0)]
    + [("flip_plane", f"{v:.1f}", {}, {"_FLIP_MAX_PLANE_DISTANCE": v}) for v in (0.5, 1.5)]
)

DEFAULTS = {
    "distance_tolerance": f"{DEFAULT_TOLERANCE:.2f}",
    "direction_angle": f"{DEFAULT_MIN_ANGLE:.0f}",
    "ring_plane_angle": f"{RING_MAX_OUT_OF_PLANE_ANGLE:.0f}",
    "flip_margin": f"{FLIP_MARGIN:.1f}",
    "flip_angle": f"{FLIP_MIN_ANGLE:.0f}",
    "flip_plane": f"{FLIP_MAX_PLANE_DISTANCE:.1f}",
}


@contextmanager
def patched(detection, module_globals):
    """Run the step with other thresholds: keyword arguments of the contact
    detection (also the tolerance of the flip detection) and globals of core.py"""
    find, flips = core._find_contacts, core._detect_flips
    saved = {name: getattr(core, name) for name in module_globals}
    if detection:
        core._find_contacts = lambda *a, **k: find(*a, **{**k, **detection})
        if "tolerance" in detection:
            core._detect_flips = lambda *a, **k: flips(*a, **{**k, "tolerance": detection["tolerance"]})
    for name, value in module_globals.items():
        setattr(core, name, value)
    try:
        yield
    finally:
        core._find_contacts, core._detect_flips = find, flips
        for name, value in saved.items():
            setattr(core, name, value)


class Run:
    """Inputs of the metal-site step of one workflow run"""

    def __init__(self, folder: Path):
        self.folder = folder
        self.name = folder.name
        self.audit = json.loads((folder / AUDIT).read_text())
        source = next((folder / s for s in SOURCES if (folder / s).is_file()), None)
        if source is None:
            raise FileNotFoundError(f"{folder}: no source structure of the Hydride step")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = strucio.load_structure(str(source), model=1, include_bonds=True,
                                           extra_fields=["atom_id", "b_factor", "occupancy"])
        charges = np.rint(np.load(folder / CHARGES)).astype(int)
        if len(charges) != atoms.array_length():
            raise ValueError(f"{folder}: {len(charges)} charges for {atoms.array_length()} atoms")
        before = {}
        for application in self.audit["applications"]:
            before.setdefault(application["atom_index"], application["old_charge"])
        for index, charge in before.items():
            charges[index] = charge
        # formal_charges.npy and metal_sites.json write a neutral His with the H on ND1 as
        # ND1 0 / NE2 0 (issue #13); the step receives the protein step's ND1 +1 / NE2 -1
        h_atoms = load_histidine_tautomers(folder / "formal_charges" / HISTIDINE_TAUTOMERS_FILENAME)
        for ring in histidine_rings(atoms):
            nd1, ne2 = ring["ND1"], ring["NE2"]
            if nd1 in h_atoms and (charges[nd1], charges[ne2]) == (0, 0):
                charges[nd1], charges[ne2] = 1, -1
        elements = np.char.upper(atoms.element.astype(str))
        self.indices = np.flatnonzero(~np.isin(elements, ["H", "D"]))
        self.heavy = atoms[self.indices]
        self.charges = charges[self.indices]
        self.ph = float(self.audit["pH"])
        self.neutron = bool(self.audit["neutron_structure"])
        chain_map = folder / "hydride" / "chain_id_map.json"
        self.identity = Identity(self.heavy, load_short_to_original(chain_map), folder)
        # the arguments of MetalService: occupancy (D6), symmetry (D7), pinned CCD (radicals)
        self.occupancy = self.identity.metal_occupancy(folder)
        self.symmetry = crystal_symmetry(folder)
        self.ccd_path = os.environ.get("HYDRA_CCD_PATH")
        self.anchored = anchored_group_atoms(self.heavy, ccd_path=self.ccd_path)

    def run(self):
        atoms, residues = self.anchored
        return core.assign_metal_site_charges(
            self.heavy, self.charges.copy(), self.ph, apply_flips=not self.neutron,
            label=self.identity.label, occupancy=self.occupancy, symmetry=self.symmetry,
            ccd_path=self.ccd_path, anchored_atoms=frozenset(atoms),
            anchored_residues=frozenset(residues))

    def check_reproduction(self, result):
        """Differences between a default run and the workflow's audit ([] if none)"""
        audit, index = self.audit, self.indices
        problems = []
        # charges as metal_sites.json writes them (MetalService, issue #13)
        shown = _ChargesAsWritten(self.heavy, self.charges, result.charges)
        mine = Counter((a.rule, int(index[a.atom]), shown.application(a)[1]) for a in result.applications)
        stored = Counter((a["rule"], a["atom_index"], a["new_charge"]) for a in audit["applications"])
        if mine != stored:
            problems.append(f"{sum(((mine - stored) + (stored - mine)).values())} rule applications differ")
        if len(result.contacts) != len(audit["contacts"]):
            problems.append(f"{len(result.contacts)} contacts, audit {len(audit['contacts'])}")
        if len(result.flips) != len(audit["flips"]):
            problems.append(f"{len(result.flips)} flips, audit {len(audit['flips'])}")
        return problems


def margins(run, result):
    """Values of the accepted contacts closest to the thresholds"""
    heavy = run.heavy
    elements = np.char.upper(heavy.element.astype(str))
    topo = core.Topology(heavy, heavy.bonds, np.isin(elements, list(core.METAL_CLASS)))
    out = {"excess": None, "angle": None, "ring_plane": None}

    def keep(key, value, contact, largest):
        if out[key] is None or (value > out[key][0] if largest else value < out[key][0]):
            out[key] = (round(float(value), 3),
                        f"{run.identity.label(contact.metal)} - {run.identity.label(contact.donor)}")

    for contact in result.contacts:
        keep("excess", contact.distance - contact.reference_distance, contact, True)
        if contact.min_angle is not None:
            keep("angle", contact.min_angle, contact, False)
        neighbours = [x for x, _ in topo.neighbors(contact.donor)]
        if elements[contact.donor] == "N" and len(neighbours) == 2 and topo.is_aromatic(contact.donor):
            angle = core._out_of_plane_angle(heavy.coord[contact.donor], heavy.coord[neighbours[0]],
                                             heavy.coord[neighbours[1]], heavy.coord[contact.metal])
            keep("ring_plane", angle, contact, True)
    return out


def analyse(tree: Path, pattern: str):
    runs = [Run(path.parents[1]) for path in sorted(tree.glob(f"{pattern}/{AUDIT.as_posix()}"))]
    if not runs:
        raise SystemExit(f"no run with {AUDIT} under {tree}")
    defaults, extreme = {}, {"excess": None, "angle": None, "ring_plane": None}
    largest = {"excess": True, "angle": False, "ring_plane": True}
    contacts = 0
    for run in runs:
        result = run.run()
        problems = run.check_reproduction(result)
        if problems:
            raise SystemExit(f"{run.folder}: the default values do not reproduce the run: {problems}")
        defaults[run] = result
        contacts += len(result.contacts)
        for key, value in margins(run, result).items():
            if value is None:
                continue
            entry = (value[0], f"{run.folder.parent.name} {value[1]}")
            if extreme[key] is None or (entry[0] > extreme[key][0] if largest[key]
                                        else entry[0] < extreme[key][0]):
                extreme[key] = entry
    variants = []
    for group, shown, detection, module_globals in VARIANTS:
        changed, flips, n_contacts = [], [], 0
        with patched(detection, module_globals):
            for run in runs:
                result = run.run()
                base = defaults[run]
                n_contacts += len(result.contacts)
                entry = f"{run.folder.parent.name} ({run.name.rsplit('_', 1)[-1].upper()})"
                for i in np.flatnonzero(result.charges != base.charges):
                    changed.append({"run": entry, "atom": run.identity.label(int(i)),
                                    "default": int(base.charges[i]), "variant": int(result.charges[i])})
                mine = {(f.residue_start, f.applied) for f in result.flips}
                for start, applied in sorted(mine ^ {(f.residue_start, f.applied) for f in base.flips}):
                    flips.append({"run": entry, "residue": run.identity.residue_label(int(start)),
                                  "applied": bool(applied)})
        variants.append({"group": group, "value": shown, "contacts": n_contacts,
                         "changed": changed, "flips": flips})
        print(f"{group} = {shown}: {len(changed)} charges, {len(flips)} flips differ, "
              f"{n_contacts} contacts (default {contacts})", flush=True)
    return {
        "tree": str(tree), "runs": [f"{run.folder.parent.name}/{run.name}" for run in runs],
        "entries": sorted({run.folder.parent.name for run in runs}),
        "contacts": contacts, "defaults": DEFAULTS, "variants": variants,
        "margins": {key: None if value is None else {"value": value[0], "contact": value[1]}
                    for key, value in extreme.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tree", required=True, type=Path,
                        help="output tree of test_structures/run_workflow.sh")
    parser.add_argument("--pattern", default="*/*_cif", help="runs of the tree (default: CIF runs)")
    args = parser.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    result = analyse(args.tree, args.pattern)
    (GEN / "sensitivity.json").write_text(json.dumps(result, indent=1))
    print("written", GEN / "sensitivity.json")


if __name__ == "__main__":
    main()

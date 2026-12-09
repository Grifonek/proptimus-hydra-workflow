"""
Sensitivity of the covalent-anchor decisions to their thresholds.

The covalent-anchor step is re-run on its own inputs, which an output tree of
test_structures/run_workflow.sh keeps for every run with links between
protein and hetero residues:

* the source structure of the final Hydride step
  (``hydride/protein_w_hs_on_ligands.*``, heavy atoms with their bonds),
* the formal charges of the protein step
  (``formal_charges/protein_charge_debug_full.json``),
* the pH (``formal_charges/covalent_anchors.json``).

The run with the default values must reproduce the audit of the workflow
exactly (anchors, bond changes, rule applications); the script stops
otherwise. Then one value at a time is changed and every decision that
differs from the default is listed: anchors and partner classes (D1, D2),
contacts removed as overlaps (D1, H1), bond changes (L1, L2, P6) and formal
charges (rules P and L). Varied are

* the limits of the link length (D1): the tolerance above the sum of the
  single-bond covalent radii and an offset of the lower limit, the sum of the
  triple-bond covalent radii,
* the pyramidal height of a tetrahedral partner carbon (L1),
* the N-H donors an oxyanion needs and the halogens of a fluoroalkyl
  substituent (L3; the halogen count also enters the electron-withdrawing
  test of P3 and P5),
* the hydrogen-bond distance and angle (P2, L3).

The observed values closest to the thresholds (margins) are reported too:
for accepted links the largest excess over the sum of the single-bond radii
and the smallest excess over the sum of the triple-bond radii, for links
rejected for their length the distance to the limit they violate, the
heights of the partner carbons the tetrahedral branch of L1 evaluates and of
all partner carbons with three heavy neighbours, and the donors of every L3
decision. The margins come from the CIF runs, except the links rejected for
their length (none in the regression set; they occur in runs with
--add_missing_heteroatoms, where PDBFixer builds hetero atoms from templates).

Result: ``generated/sensitivity.json`` (tables in the PDF via
build_docs.py). The workflow results do not change.

Usage (from the repository root, environment of the workflow active)::

    HYDRA_CCD_PATH=... python docs/covalent_rules/sensitivity.py --tree test_structures/after
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import biotite.structure.io as strucio
from biotite.structure import BondType

HERE = Path(__file__).resolve().parent
GEN = HERE / "generated"
sys.path.insert(0, str(HERE.parents[1]))

from hydra_workflow.services.covalent_anchors import core  # noqa: E402
from hydra_workflow.services.covalent_anchors.core import (  # noqa: E402
    assign_covalent_anchor_charges,
    expected_link_length,
    shortest_link_length,
)
from hydra_workflow.services.histidine_optimisation import (  # noqa: E402
    HIS_NAMES,
    OPTIMISED_STRUCTURE_FILENAME,
    _residue_key,
    geometric_histidine_states,
)
from hydra_workflow.services.metal_services import (  # noqa: E402
    Identity,
    crystal_symmetry,
    load_short_to_original,
)
from hydra_workflow.services.protein_services import HISTIDINE_VARIANT_ATOM_CHARGES  # noqa: E402

AUDIT = Path("formal_charges") / "covalent_anchors.json"
PROTEIN_CHARGES = Path("formal_charges") / "protein_charge_debug_full.json"
SOURCES = (Path("hydride") / "protein_w_hs_on_ligands.pdb", Path("hydride") / "protein_w_hs_on_ligands.cif")
HYDRIDE_MASK = Path("hydride") / "hydride_mask.npy"
OPTIMISED = Path("formal_charges") / OPTIMISED_STRUCTURE_FILENAME


def with_histidine_states(folder, source, charges):
    """The charges the protein step returns: protein_charge_debug_full.json is written
    before the His states are set (issues #2, #31), so they are set here as
    histidine_optimisation.apply_optimised_histidine_states sets them: H-bond geometry,
    else the variant of the saved optimised run (His near a metal)."""
    from moleculekit.molecule import Molecule

    molecule = Molecule(str(source))
    if molecule.numAtoms != len(charges):
        raise ValueError(f"{folder}: {molecule.numAtoms} atoms in {source}, {len(charges)} charges")
    his_mask = np.isin(molecule.resname, list(HIS_NAMES)) & ~np.load(folder / HYDRIDE_MASK).astype(bool)
    ring = {}
    for index in np.flatnonzero(his_mask):
        name = str(molecule.name[index]).strip()
        if name in ("ND1", "NE2"):
            ring.setdefault(_residue_key(molecule, index), {})[name] = float(charges[index])
    hip = (float(HISTIDINE_VARIANT_ATOM_CHARGES[("HIP", "ND1")]),
           float(HISTIDINE_VARIANT_ATOM_CHARGES[("HIP", "NE2")]))
    hip_keys = {key for key, c in ring.items() if (c.get("ND1"), c.get("NE2")) == hip}
    states = geometric_histidine_states(molecule, his_mask, hip_keys, crystal_symmetry(folder))
    variants = {}
    if (folder / OPTIMISED).is_file():
        optimised = Molecule(str(folder / OPTIMISED))
        hydrogens = {}
        for index in np.flatnonzero(np.isin(optimised.resname, list(HIS_NAMES))):
            hydrogens.setdefault(_residue_key(optimised, index), set()).add(str(optimised.name[index]).strip())
        for key, names in hydrogens.items():
            has_hd1, has_he2 = "HD1" in names, "HE2" in names
            if has_hd1 or has_he2:
                variants[key] = "HIP" if has_hd1 and has_he2 else "HID" if has_hd1 else "HIE"
    charges = np.array(charges, dtype=float, copy=True)
    for index in np.flatnonzero(his_mask):
        name = str(molecule.name[index]).strip()
        variant = states.get(_residue_key(molecule, index), variants.get(_residue_key(molecule, index)))
        if name in ("ND1", "NE2") and variant is not None:
            charges[index] = float(HISTIDINE_VARIANT_ATOM_CHARGES[(variant, name)])
    return charges


# --------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------
def _shifted_minimum(offset):
    """core.shortest_link_length with ``offset`` (A) added to the sum of the
    triple-bond radii (lower limit of the link length, D1)."""
    def shortest(element_1, element_2):
        value = shortest_link_length(element_1, element_2)
        return None if value is None else value + offset
    return shortest


#: (group, value as shown, {name in core.py: value}); the default values are
#: those of data.py and are not repeated here.
VARIANTS = (
    [("link_tolerance", f"{v:.2f}", {"LINK_LENGTH_TOLERANCE": v}) for v in (0.30, 0.35, 0.45, 0.50)]
    + [("link_minimum", f"{v:+.2f}", {"shortest_link_length": _shifted_minimum(v)})
       for v in (-0.10, -0.05, 0.05, 0.10)]
    + [("pyramidal_height", f"{v:.2f}", {"PYRAMIDAL_MIN_HEIGHT": v}) for v in (0.15, 0.20, 0.30, 0.35)]
    + [("oxyanion_donors", f"{v}", {"OXYANION_MIN_DONORS": v}) for v in (1, 3)]
    + [("fluoroalkyl_halogens", f"{v}", {"EWG_MIN_HALOGENS": v}) for v in (1, 3)]
    + [("hbond_distance", f"{v:.1f}", {"HBOND_MAX_DISTANCE": v}) for v in (3.0, 3.1, 3.3, 3.4)]
    + [("hbond_angle", f"{v:.0f}", {"HBOND_MAX_ANGLE": v}) for v in (30.0, 35.0, 45.0, 50.0)]
)

DEFAULTS = {
    "link_tolerance": f"{core.LINK_LENGTH_TOLERANCE:.2f}",
    "link_minimum": "0",
    "pyramidal_height": f"{core.PYRAMIDAL_MIN_HEIGHT:.2f}",
    "oxyanion_donors": f"{core.OXYANION_MIN_DONORS}",
    "fluoroalkyl_halogens": f"{core.EWG_MIN_HALOGENS}",
    "hbond_distance": f"{core.HBOND_MAX_DISTANCE:.1f}",
    "hbond_angle": f"{core.HBOND_MAX_ANGLE:.0f}",
}


@contextmanager
def patched(values):
    """Set module globals of core.py for the duration of a run"""
    saved = {}
    for name, value in values.items():
        if not hasattr(core, name):
            raise AttributeError(f"core.py has no {name}")
        saved[name] = getattr(core, name)
        setattr(core, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(core, name, value)


@contextmanager
def recorded_heights(store):
    """Record the heights the tetrahedral branch of L1 computes"""
    original = core._pyramid_height

    def height(atoms, centre, neighbours):
        value = original(atoms, centre, neighbours)
        store.append((int(centre), float(value)))
        return value

    core._pyramid_height = height
    try:
        yield
    finally:
        core._pyramid_height = original


# --------------------------------------------------------------------------
# Inputs of one run
# --------------------------------------------------------------------------
class Run:
    """Inputs of the covalent-anchor step of one workflow run"""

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
        rows = json.loads((folder / PROTEIN_CHARGES).read_text())["atoms"]
        if len(rows) != atoms.array_length():
            raise ValueError(f"{folder}: {len(rows)} protein-step charges for {atoms.array_length()} atoms")
        charges = np.array([rows[str(i)]["assigned_formal_charge"] for i in range(len(rows))], dtype=float)
        charges = with_histidine_states(folder, source, charges)
        elements = np.char.upper(atoms.element.astype(str))
        self.indices = np.flatnonzero(~np.isin(elements, ["H", "D"]))
        self.heavy = atoms[self.indices]
        self.charges = np.rint(charges[self.indices]).astype(int)
        self.ph = float(self.audit["pH"])
        chain_map = folder / "hydride" / "chain_id_map.json"
        self.identity = Identity(self.heavy, load_short_to_original(chain_map), folder)

    def label(self, k):
        return self.identity.label(k)

    def run(self):
        # the pinned CCD of the run, as CovalentService passes it
        return assign_covalent_anchor_charges(self.heavy, self.charges.copy(), self.ph,
                                              label=self.label,
                                              ccd_path=os.environ.get("HYDRA_CCD_PATH"))

    def check_reproduction(self, result):
        """Differences between a default run and the workflow's audit ([] if none)"""
        audit = self.audit
        problems = []
        index = self.indices
        anchors = sorted((int(index[a.atom]), int(index[a.partner]), a.partner_kind) for a in result.anchors)
        expected = sorted((a["atom_index"], a["partner_index"], a["partner_kind"]) for a in audit["anchors"])
        if anchors != expected:
            problems.append(f"anchors {anchors} != {expected}")
        changes = sorted((c.rule, tuple(sorted((int(index[c.atom_1]), int(index[c.atom_2])))),
                          BondType(c.new_type).name.lower()) for c in result.bond_changes)
        expected = sorted((c["rule"], tuple(sorted(c["atom_indices"])), c["new_order"])
                          for c in audit.get("bond_changes", []))
        if changes != expected:
            problems.append(f"bond changes {changes} != {expected}")
        applications = [(a.rule, int(index[a.atom]), a.old_charge, a.new_charge) for a in result.applications]
        expected = [(a["rule"], a["atom_index"], a["old_charge"], a["new_charge"]) for a in audit["applications"]]
        if applications != expected:
            problems.append(f"applications {applications} != {expected}")
        rejected = sorted((self.label(r.atom), self.label(r.partner), bool(r.overlap)) for r in result.rejected)
        expected = sorted((r["atom"], r["partner"], bool(r.get("overlap", False)))
                          for r in audit.get("rejected_links", []))
        if rejected != expected:
            problems.append(f"rejected links {len(rejected)} != {len(expected)}")
        return problems


# --------------------------------------------------------------------------
# Decisions and their differences
# --------------------------------------------------------------------------
def decisions(run, result):
    label = run.label
    last_rule = {}
    for application in result.applications:
        last_rule[application.atom] = application.rule
    return {
        "anchors": {f"{label(a.atom)} - {label(a.partner)}": a.partner_kind for a in result.anchors},
        "removed": {f"{label(r.atom)} - {label(r.partner)}" for r in result.rejected if r.overlap},
        "bonds": {f"{c.rule} {label(c.atom_1)}-{label(c.atom_2)} {BondType(c.new_type).name.lower()}"
                  for c in result.bond_changes},
        "charges": np.asarray(result.charges, dtype=int),
        "rules": last_rule,
    }


def differences(run, default, variant):
    """Decisions of a variant that differ from the default"""
    out = []
    for item in sorted(set(default["anchors"]) | set(variant["anchors"])):
        a, b = default["anchors"].get(item), variant["anchors"].get(item)
        if a != b:
            out.append({"kind": "anchor" if a is None or b is None else "partner class",
                        "item": item, "default": a or "not an anchor", "variant": b or "not an anchor"})
    for item in sorted(default["removed"] ^ variant["removed"]):
        out.append({"kind": "removed contact", "item": item,
                    "default": "removed" if item in default["removed"] else "kept",
                    "variant": "removed" if item in variant["removed"] else "kept"})
    for item in sorted(default["bonds"] ^ variant["bonds"]):
        out.append({"kind": "bond order", "item": item,
                    "default": "set" if item in default["bonds"] else "not set",
                    "variant": "set" if item in variant["bonds"] else "not set"})
    for k in np.flatnonzero(default["charges"] != variant["charges"]):
        k = int(k)
        rule = variant["rules"].get(k) or default["rules"].get(k) or ""
        out.append({"kind": "charge", "item": run.label(k), "rule": rule,
                    "default": int(default["charges"][k]), "variant": int(variant["charges"][k])})
    return out


# --------------------------------------------------------------------------
# Margins: observed values next to the thresholds
# --------------------------------------------------------------------------
def link_margins(run, result):
    """Every candidate link with its distance from the sums of the single-bond
    radii (deviation) and of the triple-bond radii (above_minimum)"""
    elements = np.char.upper(run.heavy.element.astype(str))
    rows = []
    for kind, links in (("anchor", [(a.atom, a.partner, a.distance, "") for a in result.anchors]),
                        ("rejected", [(r.atom, r.partner, r.distance, r.reason) for r in result.rejected])):
        for i, j, distance, reason in links:
            expected = expected_link_length(elements[i], elements[j])
            shortest = shortest_link_length(elements[i], elements[j])
            if expected is None or shortest is None:
                continue
            rows.append({"run": run.name, "link": f"{run.label(i)} - {run.label(j)}", "kind": kind,
                         "length_reason": reason.startswith("length"), "distance": round(float(distance), 3),
                         "deviation": round(float(distance - expected), 3),
                         "above_minimum": round(float(distance - shortest), 3)})
    return rows


def partner_heights(run, result):
    """Height of every carbon partner with three heavy neighbours above their
    plane (the quantity of the tetrahedral branch of L1), whether or not the
    branch evaluates it"""
    elements = np.char.upper(run.heavy.element.astype(str))
    work = run.heavy.copy()
    work.bonds = run.heavy.bonds.copy()
    core.remove_overlap_links(work, result.rejected)
    bonds = core._Bonds(work, elements)
    changed = {c.atom_1 for c in result.bond_changes} | {c.atom_2 for c in result.bond_changes}
    rows = []
    for anchor in result.anchors:
        b = anchor.partner
        neighbours = [j for j, _ in bonds.heavy(b)]
        if elements[b] != "C" or len(neighbours) != 3:
            continue
        rows.append({"run": run.name, "partner": run.label(b), "anchor": run.label(anchor.atom),
                     "partner_kind": anchor.partner_kind, "bond_changed": b in changed,
                     "height": round(core._pyramid_height(work, b, neighbours), 3)})
    return rows


def l3_details(run, result):
    """Donors, substituent and decision of every L3 oxygen (default values)"""
    rows = []
    for application in result.applications:
        if application.rule != "L3":
            continue
        message = application.message
        donors = (re.search(r"N-H(?:/O-H)? donors (.*?); review\)$", message)
                  or re.search(r"N-H(?:/O-H)? donors (.*)$", message)
                  or re.search(r"(\d+) N-H(?:/O-H)? donor\(s\) \((.*?)\)", message))
        rows.append({
            "run": run.name, "atom": run.label(application.atom),
            "anchor": ", ".join(run.label(p) for p in application.partners),
            "charge": application.new_charge, "message": message,
            "donors": (donors.group(donors.lastindex) if donors else ""),
        })
    return rows


# --------------------------------------------------------------------------
def analyse(tree: Path):
    folders = sorted(p.parent.parent for p in tree.glob(f"*/*/{AUDIT.as_posix()}"))
    runs, reproduction = [], []
    flips = {(group, value): [] for group, value, _ in VARIANTS}
    margins = {"links": [], "evaluated_heights": [], "partner_heights": [], "l3": []}
    for folder in folders:
        run = Run(folder)
        heights = []
        with recorded_heights(heights):
            result = run.run()
        problems = run.check_reproduction(result)
        reproduction.append({"run": run.name, "ok": not problems, "problems": problems})
        if problems:
            print(f"{run.name}: NOT REPRODUCED: {problems}", flush=True)
            continue
        default = decisions(run, result)
        margins["links"] += [row for row in link_margins(run, result)
                             if run.name.endswith("_cif") or row["length_reason"]]
        if run.name.endswith("_cif"):
            margins["evaluated_heights"] += [{"run": run.name, "partner": run.label(k), "height": round(h, 3)}
                                             for k, h in heights]
            margins["partner_heights"] += partner_heights(run, result)
            margins["l3"] += l3_details(run, result)
        changed = 0
        for group, value, values in VARIANTS:
            with patched(values):
                variant = decisions(run, run.run())
            for diff in differences(run, default, variant):
                flips[(group, value)].append({"run": run.name, **diff})
                changed += 1
        runs.append({"run": run.name, "anchors": len(result.anchors), "rejected": len(result.rejected),
                     "l3": sum(1 for a in result.applications if a.rule == "L3")})
        print(f"{run.name}: reproduced, {len(result.anchors)} anchors, {changed} changed decisions "
              f"over {len(VARIANTS)} variants", flush=True)
    return {
        "tree": str(tree),
        "defaults": DEFAULTS,
        "runs": runs,
        "reproduction": reproduction,
        "variants": [{"group": group, "value": value, "changes": flips[(group, value)]}
                     for group, value, _ in VARIANTS],
        "margins": margins,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tree", required=True, help="output tree of test_structures/run_workflow.sh")
    args = parser.parse_args()
    result = analyse(Path(args.tree))
    failed = [r["run"] for r in result["reproduction"] if not r["ok"]]
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "sensitivity.json").write_text(json.dumps(result, indent=1))
    print("written", GEN / "sensitivity.json")
    if failed:
        raise SystemExit(f"default run differs from the workflow audit for {failed}")


if __name__ == "__main__":
    main()

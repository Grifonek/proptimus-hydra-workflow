"""
Extended validation of the metal-site rules (not part of the regression check).

Runs the workflow on the extended set (``data/extended``: the entries chosen
by select_extended.py) and checks the results against
``data/extended/expectations.json``, which was written before the entries
were selected and before the workflow was run on them:

* **Types**: for every deposited metal-donor contact of a type in a selected
  entry the common checks (run, contact, no hydrogen at the metal) and the
  checks of its type (rule, formal charge, hydrogens).
* **Coverage**: the rules P, W and L that the runs of the extended set
  exercise, and with ``--regression-tree`` those of the CIF runs of the
  regression inputs, next to the unit tests that exercise them (recorded by
  running tests/test_metal_protonation.py).

* **First run**: ``data/extended/first_run.json`` keeps the outcome of the
  first run on the set, made before any rule was changed in response to it
  (written once with ``--save-first-run``; after a new selection the file
  has to be removed and written again); every later run is compared with it
  and the checks whose outcome differs are listed.

Results: ``generated/extended.json`` (tables in the PDF via build_docs.py).
The workflow and its regression results do not change.

Usage (from the repository root, environment of the workflow active)::

    HYDRA_CCD_PATH=... python docs/metal_rules/extended_validation.py --tree OUT --run \\
        --regression-tree test_structures/after
    python docs/metal_rules/extended_validation.py --tree OUT --regression-tree test_structures/after

``--run`` unpacks the inputs and runs test_structures/run_workflow.sh into
``OUT`` (which must not exist); without it the checks use an existing ``OUT``.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import biotite.structure.io.pdbx as pdbx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data" / "extended"
GEN = HERE / "generated"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from hydra_workflow.services.metal_protonation.data import H_POINTING_MAX_ANGLE  # noqa: E402
from hydra_workflow.services.metal_protonation.rules import RULES  # noqa: E402

AUDIT = Path("formal_charges") / "metal_sites.json"
#: Rules of the coverage table: the decisions on donor atoms.
COVERAGE_RULES = [rule for rule in RULES if rule[0] in "PWL"]
#: Atom that takes the deposited position of a flipped atom (rule P10).
FLIP_PARTNER = {("ASN", "ND2"): "OD1", ("GLN", "NE2"): "OE1", ("HIS", "CD2"): "ND1", ("HIS", "CE1"): "NE2"}
HIS_OTHER_N = {"ND1": "NE2", "NE2": "ND1"}
#: Metals at which rule L6 issues no warning (DOCUMENTED_ANIONS of data.py).
PHENOLATE_DOCUMENTED = {("FE", 3), ("FE", None), ("CU", 2)}
#: Metals of rule L9 (amide N-H): element -> oxidation states (None: any).
AMIDATE = {"CU": (2, None), "NI": None, "PD": None, "PT": None, "FE": (3,), "CO": (3,)}


# --------------------------------------------------------------------------
# Running the workflow
# --------------------------------------------------------------------------
def run_workflow(tree: Path):
    """Unpack data/extended/*.cif.gz and run test_structures/run_workflow.sh into ``tree``"""
    with tempfile.TemporaryDirectory() as tmp:
        inputs = Path(tmp) / "inputs"
        for gz in sorted(DATA.glob("*.cif.gz")):
            pdb_id = gz.name.split(".")[0]
            (inputs / pdb_id).mkdir(parents=True)
            with gzip.open(gz, "rb") as source:
                (inputs / pdb_id / f"{pdb_id}.cif").write_bytes(source.read())
        env = dict(os.environ, PY=sys.executable, INPUTS=str(inputs))
        subprocess.run([str(ROOT / "test_structures" / "run_workflow.sh"), str(tree)], env=env, check=True)


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------
def with_atom(label, atom):
    return label.rsplit("/", 1)[0] + "/" + atom


class Entry:
    """Audit and written result of one CIF run"""

    def __init__(self, tree: Path, pdb_id: str, status: dict):
        self.pdb = pdb_id
        self.folder = tree / pdb_id / f"{pdb_id}_cif"
        self.ok = status.get(f"{pdb_id}/{pdb_id}_cif") == "ok"
        path = self.folder / AUDIT
        self.audit = json.loads(path.read_text()) if path.is_file() else None
        self.atoms = None
        result = self.folder / "main_results" / "MAIN_RESULT.cif"
        if self.ok and result.is_file():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.atoms = pdbx.get_structure(pdbx.CIFFile.read(str(result)), model=1,
                                                include_bonds=True, extra_fields=["charge"])
            self.index = {}
            for i in range(self.atoms.array_length()):
                ins = str(self.atoms.ins_code[i]).strip()
                label = (f"{self.atoms.chain_id[i]}/{self.atoms.res_name[i]} "
                         f"{self.atoms.res_id[i]}{ins}/{self.atoms.atom_name[i]}")
                self.index.setdefault(label, i)

    # ---- written result
    def hydrogens(self, label):
        i = self.index.get(label)
        if i is None:
            return None
        neighbours, _ = self.atoms.bonds.get_bonds(i)
        return [int(j) for j in neighbours if self.atoms.element[j] == "H"]

    def n_hydrogens(self, label):
        hs = self.hydrogens(label)
        return None if hs is None else len(hs)

    def charge(self, label):
        i = self.index.get(label)
        return None if i is None else int(self.atoms.charge[i])

    def smallest_h_angle(self, metal, donor):
        """Smallest M-D-H angle of the hydrogens of a donor (None without hydrogens)"""
        m, d = self.index.get(metal), self.index.get(donor)
        if m is None or d is None:
            return None
        angles = []
        for h in self.hydrogens(donor):
            v1 = self.atoms.coord[m] - self.atoms.coord[d]
            v2 = self.atoms.coord[h] - self.atoms.coord[d]
            cosine = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
            angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
        return min(angles) if angles else None

    # ---- audit
    def is_contact(self, metal, donor):
        return any(c["metal"] == metal and c["donor"] == donor for c in self.audit["contacts"])

    def rules(self, label):
        return [a["rule"] for a in self.audit["applications"] if a["atom"] == label]

    def charge_change(self, label):
        rows = [a for a in self.audit["applications"] if a["atom"] == label]
        return (rows[0]["old_charge"], rows[-1]["new_charge"]) if rows else None

    def warnings(self, rule, label=None, residue=None):
        return [w for w in self.audit["warnings"] if w["rule"] == rule
                and (label is None or w["atom"] == label)
                and (residue is None or (w["atom"] or "").startswith(residue + "/"))]

    def metal(self, label):
        return next((m for m in self.audit["metals"] if m["atom"] == label), None)


def check(passed, detail):
    return {"passed": passed, "detail": detail}


def check_contact(entry: Entry, contact: dict) -> dict:
    """Checks of one deposited contact against the expectations of its type"""
    kind, metal, donor = contact["type"], contact["metal"], contact["donor"]
    checks = {"run": check(entry.ok, "ok" if entry.ok else "run failed or missing")}
    if not entry.ok or entry.audit is None or entry.atoms is None:
        return checks
    flip = kind in ("amide_flip", "his_flip")
    residue = donor.rsplit("/", 1)[0]
    res_name, atom = residue.split("/")[1].split(" ")[0], donor.rsplit("/", 1)[1]
    bound = with_atom(donor, FLIP_PARTNER[(res_name, atom)]) if flip else donor
    checks["contact"] = check(entry.is_contact(metal, bound),
                              f"{metal} - {bound}" + ("" if entry.is_contact(metal, bound) else ": no contact"))
    if kind not in ("implausible_n", "ligand_nh"):
        angle = entry.smallest_h_angle(metal, bound)
        checks["no_h_at_metal"] = check(angle is None or angle >= H_POINTING_MAX_ANGLE,
                                        "no hydrogen" if angle is None else f"smallest M-D-H {angle:.0f} deg")
    rules, change = entry.rules(bound), entry.charge_change(bound)
    n_h, charge = entry.n_hydrogens(bound), entry.charge(bound)
    state = f"q={charge}, {n_h} H, rules {', '.join(rules) or 'none'}"

    if kind == "lys_amine":
        checks["rule"] = check("P8" in rules, state)
        checks["state"] = check(charge == 0 and n_h == 2, state)
    elif flip:
        flips = [f for f in entry.audit["flips"] if f["residue"] == residue]
        applied = any(f["applied"] for f in flips)
        checks["flip"] = check(applied and bool(entry.warnings("P10", residue=residue)),
                               "flip applied" if applied else "no applied flip of this residue")
        if kind == "amide_flip":
            checks["rule"] = check("P9" in rules, state)
            n_amide = entry.n_hydrogens(donor)
            checks["state"] = check(n_amide == 2, f"{atom}: {n_amide} H")
        else:
            other = with_atom(donor, HIS_OTHER_N[FLIP_PARTNER[(res_name, atom)]])
            checks["rule"] = check("P2" in rules, state)
            checks["state"] = check(n_h == 0 and entry.n_hydrogens(other) == 1,
                                    f"{state}; other ring N {entry.n_hydrogens(other)} H")
    elif kind == "implausible_n":
        checks["rule"] = check("P11" in rules and bool(entry.warnings("P11", donor)), state)
        checks["state"] = check(change is not None and change[0] == change[1], f"charge {change}")
    elif kind == "ligand_thiol":
        checks["rule"] = check(bool({"L4", "L11"} & set(rules)), state)
        checks["state"] = check(charge == -1 and n_h == 0, state)
    elif kind == "ligand_phenol":
        metals = [entry.metal(c["metal"]) for c in entry.audit["contacts"] if c["donor"] == bound]
        documented = any((m["element"], m["oxidation_state"]) in PHENOLATE_DOCUMENTED for m in metals if m)
        warned = bool(entry.warnings("L6", bound))
        checks["rule"] = check(bool({"L6", "L11"} & set(rules)), state)
        checks["state"] = check(charge == -1 and n_h == 0, state)
        if "L6" in rules:
            checks["warning"] = check(warned != documented,
                                      f"warning {'issued' if warned else 'not issued'}, anion "
                                      f"{'documented' if documented else 'not documented'} at this metal")
    elif kind == "ligand_amine":
        expected = 3 - contact["heavy_neighbours"]
        checks["rule"] = check("L8" in rules, state)
        checks["state"] = check(charge == 0 and n_h == expected, f"{state}; expected {expected} H")
    elif kind == "ligand_azole":
        other = contact["other_ring_n_label"]
        n_other, q_other = entry.n_hydrogens(other), entry.charge(other)
        checks["rule"] = check(bool({"L12", "L11"} & set(rules)), state)
        checks["state"] = check(n_h == 0 and n_other == 1 and charge is not None and q_other is not None
                                and charge + q_other == 0,
                                f"{state}; other ring N q={q_other}, {n_other} H")
    elif kind == "ligand_nh":
        metals = [entry.metal(c["metal"]) for c in entry.audit["contacts"] if c["donor"] == bound]
        amidate = contact.get("amide") and any(
            m and m["element"] in AMIDATE and (AMIDATE[m["element"]] is None
                                               or m["oxidation_state"] in AMIDATE[m["element"]])
            for m in metals)
        if amidate:
            checks["rule"] = check("L9" in rules, state)
            checks["state"] = check(change is not None and change[1] == change[0] - 1, f"charge {change}")
        else:
            checks["rule"] = check("L10" in rules and bool(entry.warnings("L10", bound)), state)
            checks["state"] = check(change is not None and change[0] == change[1], f"charge {change}")
    return checks


# --------------------------------------------------------------------------
# Coverage
# --------------------------------------------------------------------------
def audit_rules(audit):
    rules = {a["rule"] for a in audit["applications"]} | {w["rule"] for w in audit["warnings"]}
    if audit["flips"]:
        rules.add("P10")
    return rules


def coverage(tree, pattern="*/*_cif"):
    """Rule -> sorted entries of the CIF runs of a tree in which it was applied"""
    out = defaultdict(set)
    for path in sorted(Path(tree).glob(f"{pattern}/{AUDIT.as_posix()}")):
        for rule in audit_rules(json.loads(path.read_text())):
            out[rule].add(path.parents[2].name)
    return {rule: sorted(entries) for rule, entries in out.items()}


def unit_test_rules():
    """Rule -> names of the unit tests of tests/test_metal_protonation.py that apply it"""
    sys.path.insert(0, str(ROOT / "tests"))
    import test_metal_protonation as tests

    seen, current = defaultdict(set), [None]
    original = tests.assign_metal_site_charges

    def recording(*args, **kwargs):
        result = original(*args, **kwargs)
        rules = {a.rule for a in result.applications} | {w.rule for w in result.warnings}
        if result.flips:
            rules.add("P10")
        for rule in rules:
            seen[rule].add(current[0])
        return result

    class Result(unittest.TextTestResult):
        def startTest(self, test):
            current[0] = test.id().rsplit(".", 1)[-1]
            super().startTest(test)

    tests.assign_metal_site_charges = recording
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outcome = unittest.TextTestRunner(stream=io.StringIO(), resultclass=Result).run(
                unittest.defaultTestLoader.loadTestsFromModule(tests))
    finally:
        tests.assign_metal_site_charges = original
    if not outcome.wasSuccessful():
        raise SystemExit("tests/test_metal_protonation.py fails: coverage not recorded")
    return {rule: sorted(names) for rule, names in seen.items()}


def save_first_run(entries, types):
    """Write data/extended/first_run.json: the outcome of the first run on the set"""
    path = DATA / "first_run.json"
    if path.exists():
        raise SystemExit(f"{path} exists: it records the first run on this selection")
    checks, failed = {}, []
    for entry in entries:
        for contact in entry["contacts"]:
            key = "|".join((entry["pdb"], contact["type"], contact["metal"], contact["donor"]))
            checks[key] = {name: result["passed"] for name, result in contact["checks"].items()}
            failed += [{"pdb": entry["pdb"], "type": contact["type"], "metal": contact["metal"],
                        "donor": contact["donor"], "check": name, "detail": result["detail"]}
                       for name, result in contact["checks"].items() if not result["passed"]]
    record = {
        "date": datetime.date.today().isoformat(),
        "note": "Outcome of the first run of the workflow on the extended set, with the rules as "
                "they were before any result of the set had been seen. extended_validation.py "
                "compares every later run with it and lists the checks whose outcome differs, so "
                "that changes of the rules made in response to this set stay visible.",
        "types": {kind: {key: stats[key] for key in ("contacts", "passed", "failed", "failed_checks")}
                  for kind, stats in types.items()},
        "failed": failed,
        "checks": checks,
    }
    path.write_text(json.dumps(record, indent=1) + "\n")
    print("written", path)


def compare_with_first_run(entries):
    """Outcome of the first run and the checks that differ from it now"""
    path = DATA / "first_run.json"
    if not path.is_file():
        return None
    first = json.loads(path.read_text())
    changed = []
    for entry in entries:
        for contact in entry["contacts"]:
            key = "|".join((entry["pdb"], contact["type"], contact["metal"], contact["donor"]))
            before = first["checks"].get(key, {})
            for name, result in contact["checks"].items():
                if name in before and before[name] != result["passed"]:
                    changed.append({"pdb": entry["pdb"], "type": contact["type"],
                                    "metal": contact["metal"], "donor": contact["donor"],
                                    "check": name, "first_run": before[name],
                                    "now": result["passed"], "detail": result["detail"]})
    return {"date": first["date"], "types": first["types"], "failed": first["failed"],
            "changed": changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tree", required=True, type=Path, help="output tree of the extended set")
    parser.add_argument("--run", action="store_true", help="run the workflow into --tree first")
    parser.add_argument("--regression-tree", type=Path,
                        help="output tree of the regression inputs (coverage table)")
    parser.add_argument("--save-first-run", action="store_true",
                        help="store the outcome as data/extended/first_run.json (the first run "
                             "on a new selection; refused if the file exists)")
    args = parser.parse_args()
    expectations_path = DATA / "expectations.json"
    expectations = json.loads(expectations_path.read_text())
    selection = json.loads((DATA / "selection.json").read_text())
    digest = hashlib.sha256(expectations_path.read_bytes()).hexdigest()
    if args.run:
        run_workflow(args.tree)
    status = {}
    summary = args.tree / "summary.txt"
    if summary.is_file():
        for line in summary.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("ok", "FAILED"):
                status[parts[1]] = parts[0]

    entries, per_type = [], {t: {"entries": set(), "contacts": 0, "passed": 0, "failed": 0,
                                 "failed_checks": defaultdict(int)} for t in expectations["types"]}
    for record in selection["entries"]:
        entry = Entry(args.tree, record["pdb"], status)
        contacts = []
        for contact in record["contacts"]:
            checks = check_contact(entry, contact)
            contacts.append({**contact, "checks": checks})
            stats = per_type[contact["type"]]
            stats["entries"].add(record["pdb"])
            stats["contacts"] += 1
            for name, result in checks.items():
                stats["passed" if result["passed"] else "failed"] += 1
                if not result["passed"]:
                    stats["failed_checks"][name] += 1
        failed = sum(1 for c in contacts for r in c["checks"].values() if not r["passed"])
        entries.append({"pdb": record["pdb"], "selected_for": record["selected_for"],
                        "resolution": record["resolution"], "protein": record["protein"],
                        "run": entry.ok,
                        "rules": sorted(audit_rules(entry.audit)) if entry.audit else [],
                        "warnings": len(entry.audit["warnings"]) if entry.audit else 0,
                        "contacts": contacts})
        print(f"{record['pdb']} ({', '.join(record['selected_for'])}): {len(contacts)} contacts, "
              f"{failed} failed checks", flush=True)

    unit = unit_test_rules()
    extended = coverage(args.tree)
    regression = coverage(args.regression_tree) if args.regression_tree else None
    types = {t: {"rules": expectations["types"][t]["rules"],
                 "entries": sorted(s["entries"]), "contacts": s["contacts"],
                 "passed": s["passed"], "failed": s["failed"],
                 "failed_checks": dict(sorted(s["failed_checks"].items()))}
             for t, s in per_type.items()}
    if args.save_first_run:
        save_first_run(entries, types)
    payload = {
        "tree": str(args.tree),
        "expectations_sha256": digest,
        "expectations_unchanged_since_selection": digest == selection["expectations_sha256"],
        "selection_date": selection["date"],
        "types": types,
        "entries": entries,
        "first_run": compare_with_first_run(entries),
        "coverage": {rule: {"unit_tests": unit.get(rule, []),
                            "regression": None if regression is None else regression.get(rule, []),
                            "extended": extended.get(rule, [])}
                     for rule in COVERAGE_RULES},
    }
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "extended.json").write_text(json.dumps(payload, indent=1))
    print("written", GEN / "extended.json")


if __name__ == "__main__":
    main()

"""
Extended validation of the covalent-anchor rules (not part of the regression check).

Runs the workflow on the extended set (``data/extended``: the entries chosen
by select_extended.py and the structures of the literature test of rule L3)
and checks the results against ``data/extended/expectations.json``, which was
written before the workflow was run on these entries:

* **Literature test of L3** (and P2): for 7GCH, 6GCH and 1PPB the links, the
  bond changes, the formal charge, hydrogens and rule of every listed atom and,
  for the adduct oxygen, the substituent and the N-H donors that L3 found
  (the step is re-run on its stored inputs as in sensitivity.py, which records
  the donors also when the pKa decides); the state of residues outside the
  rules (His57 of the trifluoromethyl ketone complexes) is reported.
* **Types**: for every link of a type in a selected entry the common checks
  (run, anchor, valence) and the checks of its type.
* **Coverage**: the branches of the rules that the runs of the extended set
  exercise, and with ``--regression-tree`` those of the CIF runs of the
  regression inputs, next to the unit tests that exercise them.

Results: ``generated/extended.json`` (tables in the PDF via build_docs.py).
The workflow and its regression results do not change.

Usage (from the repository root, environment of the workflow active)::

    HYDRA_CCD_PATH=... python docs/covalent_rules/extended_validation.py --tree OUT --run \\
        --regression-tree test_structures/after
    python docs/covalent_rules/extended_validation.py --tree OUT --regression-tree test_structures/after

``--run`` unpacks the inputs and runs test_structures/run_workflow.sh into
``OUT`` (which must not exist); without it the checks use an existing ``OUT``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data" / "extended"
GEN = HERE / "generated"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

from biotite.structure import BondType  # noqa: E402

from hydra_workflow.services.covalent_anchors import core  # noqa: E402
from sensitivity import AUDIT, Run  # noqa: E402
from validation import Result  # noqa: E402

_ORDER = {BondType.ANY: 1, BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3,
          BondType.QUADRUPLE: 4, BondType.AROMATIC_SINGLE: 1, BondType.AROMATIC_DOUBLE: 2,
          BondType.AROMATIC_TRIPLE: 3, BondType.AROMATIC: 1, BondType.COORDINATION: 0}
_VALENCE = {"C": 4, "N": 3, "O": 2, "S": 2}
_HALOGENS = ("F", "CL", "BR", "I")

#: Unit tests (tests/test_covalent_anchors.py) that exercise a branch.
UNIT_TESTS = {
    "L1 addition, C=O (over-valent carbon)": ("test_trifluoromethyl_hemiketal_in_oxyanion_hole",),
    "L1 addition, C#N (over-valent carbon)": (),
    "L1 tetrahedral branch, C=O (aldehyde)": ("test_aldehyde_adduct_is_tetrahedral",),
    "L1 tetrahedral branch, C=C (heme)": ("test_heme_c_thioether",),
    "L1 ring double bonds moved (heme c as HEC)": ("test_heme_c_as_hec_keeps_ring_double_bonds",),
    "L2 conjugate addition": ("test_michael_addition",),
    "L3 oxyanion": ("test_trifluoromethyl_hemiketal_in_oxyanion_hole",),
    "L3 hydroxyl, pKa": ("test_plain_hemiketal_needs_two_donors_and_ph_above_pka",),
    "L3 hydroxyl, fewer than two donors": ("test_hemiketal_without_oxyanion_hole", "test_oxyanion_needs_two_donors"),
    "L3 hemithioketal, flagged": ("test_hemithioketal_stays_hydroxyl_with_warning",),
    "L4 boronate": ("test_boronate",),
    "L5 acyl group without its carbonyl O": ("test_amide_of_an_acid_that_kept_its_hydroxyl_oxygen",
                                             "test_ester_of_an_acid_that_kept_its_hydroxyl_oxygen"),
    "P1 His bound to a metal": ("test_metal_at_free_nd1_gives_neutral_his", "test_metal_at_free_ne2_overrides_the_pka"),
    "P2 His, hydrogen-bonded free N": (),
    "P3 His, imidazolium (pKa)": ("test_alkyl_substituted_his_below_pka_is_imidazolium",),
    "P3 His, neutral (pKa)": ("test_neutral_ne2_substituted", "test_carbonylmethyl_substituent_lowers_pka"),
    "P3 His, both ring N bound": ("test_both_ring_n_substituted_is_imidazolium",),
    "His neutral, ND1 substituted (ND1 +1 / NE2 -1)": ("test_neutral_nd1_substituted_keeps_ccd_bonds",),
    "P4 acylated amine": (),
    "P5 ammonium": ("test_pka_decides_alkylated_lysine",),
    "P5 neutral amine": ("test_pka_decides_alkylated_lysine",),
    "P5 quaternary ammonium": ("test_quaternary_ammonium",),
    "P6 Schiff base": ("test_schiff_base",),
    "P7 ester of the double-bonded O (+1/-1)": ("test_bound_double_bonded_oxygen",),
    "P7 ester of the single-bonded O (0/0)": ("test_bound_single_bonded_oxygen",),
    "P8 sulfonium": ("test_sulfonium",),
    "P8 no hydrogen (Cys, Ser, Thr, Tyr)": (),
    "P9 Asn, Gln, Trp N": (),
    "P10 unsupported anchor": (),
}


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
def residue_of(label):
    return label.rsplit("/", 1)[0]


def atom_label(residue, name):
    return f"{residue}/{name}"


class Entry:
    """Audit, written result and a re-run of the step for one CIF run"""

    def __init__(self, tree: Path, pdb_id: str, status: dict):
        self.pdb = pdb_id
        self.folder = tree / pdb_id / f"{pdb_id}_cif"
        self.ok = status.get(f"{pdb_id}/{pdb_id}_cif") == "ok"
        path = self.folder / AUDIT
        empty = {"anchors": [], "applications": [], "bond_changes": [], "histidines": [],
                 "warnings": [], "rejected_links": [], "declared_links_missing": []}
        self.audit = json.loads(path.read_text()) if path.exists() else empty
        result = next((self.folder / "main_results").glob("MAIN_RESULT.*"), None) if self.ok else None
        self.result = Result(result) if result is not None else None
        self.anchors = {(a["atom"], a["partner"]) for a in self.audit["anchors"]}
        self.valence = set(self.result.valence_errors() or []) if self.result is not None else set()
        self.h2 = self._h2_warnings()
        self.donors, self.reproduced = {}, None
        if path.exists():
            self._rerun()

    def _h2_warnings(self):
        log = self.folder / "analysis" / "run_log.json"
        if not log.exists():
            return []
        events = json.loads(log.read_text()).get("events", [])
        return [e["message"] for e in events if str(e.get("message", "")).startswith("Covalent link, rule H2")]

    def _rerun(self):
        """Re-run the step on its stored inputs and record the donors of every L3 oxygen"""
        run = Run(self.folder)
        recorded = []
        original = core._oxyanion_donors

        def recorder(state, oxygen):
            donors = original(state, oxygen)
            recorded.append((int(oxygen), donors))
            return donors

        core._oxyanion_donors = recorder
        try:
            result = run.run()
        finally:
            core._oxyanion_donors = original
        self.reproduced = not run.check_reproduction(result)
        self.donors = {run.label(o): [(run.label(k), round(float(d), 2)) for k, d in donors]
                       for o, donors in recorded}

    # ---------------------------------------------------------------- audit
    def application(self, label):
        """Last rule application on an atom, or None"""
        found = [a for a in self.audit["applications"] if a["atom"] == label]
        return found[-1] if found else None

    def warned(self, rule, label):
        return any(w["rule"] == rule and w.get("atom") == label for w in self.audit["warnings"])

    def bond_changes_of(self, label):
        return [c for c in self.audit.get("bond_changes", []) if label in c["atoms"]]

    def his_state(self, residue):
        return next((h["state"] for h in self.audit.get("histidines", []) if h["residue"] == residue), None)

    # ---------------------------------------------------------------- result
    def charge(self, label):
        return None if self.result is None else self.result.charge(label)

    def hydrogens(self, label):
        return None if self.result is None else self.result.hydrogens(label)

    def neighbours(self, label):
        """(label, bond order) of the heavy neighbours in the written result"""
        if self.result is None or label not in self.result.index:
            return []
        atoms = self.result.atoms
        i = self.result.index[label]
        out = []
        for j, t in zip(*atoms.bonds.get_bonds(i)):
            if str(atoms.element[j]).upper() in ("H", "D"):
                continue
            out.append((self.result.label(int(j)), _ORDER[BondType(int(t))]))
        return out

    def written_order(self, a, b):
        return next((order for label, order in self.neighbours(a) if label == b), None)

    def element(self, label):
        if self.result is None or label not in self.result.index:
            return None
        return str(self.result.atoms.element[self.result.index[label]]).upper()

    def implied_charge(self, label):
        """hydrogens + bond orders - valence in the written result (C, N, O, S), else None"""
        element = self.element(label)
        if element not in _VALENCE:
            return None
        return self.hydrogens(label) + sum(order for _, order in self.neighbours(label)) - _VALENCE[element]

    def fluoroalkyl(self, carbon):
        """A carbon neighbour of ``carbon`` with at least two halogens (written result), or None"""
        for label, _ in self.neighbours(carbon):
            if self.element(label) != "C":
                continue
            if sum(1 for n, _ in self.neighbours(label) if self.element(n) in _HALOGENS) >= 2:
                return label
        return None


# --------------------------------------------------------------------------
# Checks of the types
# --------------------------------------------------------------------------
def _result(passed, detail):
    return {"passed": passed, "detail": detail}


def _state_text(entry, label):
    return f"{label.rsplit('/', 1)[1]} q={entry.charge(label)}, {entry.hydrogens(label)} H"


def check_common(entry, link, kind, expectations):
    protein, partner = link["protein"], link["partner"]
    checks = {"run": _result(entry.ok, "ok" if entry.ok else "run failed or missing")}
    if not entry.ok:
        return checks
    checks["anchor"] = _result((protein, partner) in entry.anchors,
                               "anchor" if (protein, partner) in entry.anchors else "not an anchor of D1")
    residues = {residue_of(protein), residue_of(partner)}
    errors = sorted(x for x in entry.valence if residue_of(x) in residues)
    required = expectations["types"]["definitions"][kind].get("valence_required", True)
    checks["valence"] = _result(not errors if required else None,
                                "none" if not errors else "; ".join(errors))
    return checks


def _bond_lowered(entry, partner, other, order):
    change = next((c for c in entry.bond_changes_of(partner)
                   if c["rule"] == "L1" and (other is None or other in c["atoms"])), None)
    if change is None:
        return _result(False, "no L1 bond change")
    pair = "-".join(a.rsplit("/", 1)[1] for a in change["atoms"])
    written = entry.written_order(*change["atoms"])
    expected = {"single": 1, "double": 2}[order]
    ok = change["new_order"] == order and written == expected and (other is None or other in change["atoms"])
    return _result(ok, f"L1 {pair}: {change['old_order']} -> {change['new_order']}, written order {written}")


def check_type(entry, link, kind):
    protein, partner = link["protein"], link["partner"]
    p_res = residue_of(partner)
    group = link.get("group") or []
    checks = {}
    anchor_state = (entry.charge(protein) == 0 and entry.hydrogens(protein) == 0)
    if kind in ("aldehyde_ser", "aldehyde_cys"):
        oxygen = atom_label(p_res, group[0])
        checks["bond_lowered"] = _bond_lowered(entry, partner, oxygen, "single")
        checks["partner_h"] = _result(entry.hydrogens(partner) == 1, _state_text(entry, partner))
        application = entry.application(oxygen)
        detail = f"{_state_text(entry, oxygen)}; {application['rule'] if application else 'no rule'}"
        if kind == "aldehyde_ser" and entry.fluoroalkyl(partner) is not None:
            checks["adduct_o"] = _result(None, detail + " (fluoroalkyl substituent: not decided by the type)")
        else:
            ok = (application is not None and application["rule"] == "L3"
                  and entry.charge(oxygen) == 0 and entry.hydrogens(oxygen) == 1)
            if kind == "aldehyde_cys":
                ok = ok and entry.warned("L3", oxygen)
                detail += ", warning" if entry.warned("L3", oxygen) else ", no warning"
            checks["adduct_o"] = _result(ok, detail)
        checks["anchor_state"] = _result(anchor_state, _state_text(entry, protein))
    elif kind == "nitrile_cys":
        nitrogen = atom_label(p_res, group[0])
        checks["bond_lowered"] = _bond_lowered(entry, partner, nitrogen, "double")
        checks["imine_n"] = _result(entry.charge(nitrogen) == 0 and entry.hydrogens(nitrogen) == 1,
                                    _state_text(entry, nitrogen))
        checks["partner_h"] = _result(entry.hydrogens(partner) == 0, _state_text(entry, partner))
        checks["anchor_state"] = _result(anchor_state, _state_text(entry, protein))
    elif kind in ("heme_c_hec", "heme_c_hem"):
        methyl, ring = (atom_label(p_res, name) for name in group)
        checks["bond_lowered"] = _bond_lowered(entry, partner, None, "single")
        checks["thioether_h"] = _result(entry.hydrogens(partner) == 1 and entry.hydrogens(methyl) == 3,
                                        f"{_state_text(entry, partner)}; {_state_text(entry, methyl)}")
        implied = entry.implied_charge(ring)
        checks["ring_c"] = _result(entry.hydrogens(ring) == 0 and implied == entry.charge(ring),
                                   f"{_state_text(entry, ring)}, charge implied by H and bonds {implied}")
        checks["anchor_state"] = _result(anchor_state, _state_text(entry, protein))
    elif kind.startswith("his_"):
        checks.update(_his_checks(entry, protein, kind))
        if kind in ("his_nd1_flavin", "his_ne2_flavin"):
            checks["c8m_h"] = _result(entry.hydrogens(partner) == 2, _state_text(entry, partner))
    elif kind == "amine_multi":
        checks.update(_amine_checks(entry, protein))
    elif kind == "amine_other":
        application = entry.application(protein)
        ok = (application is not None and application["rule"] == "P10"
              and application["old_charge"] == application["new_charge"] and entry.warned("P10", protein))
        checks["p10"] = _result(ok, f"{application['rule'] if application else 'no rule'}; "
                                    f"{_state_text(entry, protein)}")
    return checks


def _his_checks(entry, protein, kind):
    residue = residue_of(protein)
    nd1, ne2 = atom_label(residue, "ND1"), atom_label(residue, "NE2")
    rules = {entry.application(x)["rule"] if entry.application(x) else None for x in (nd1, ne2)}
    allowed = {"his_metal": {"P1"}, "his_other": {"P2", "P3"}}.get(kind, {"P1", "P2", "P3"})
    state = entry.his_state(residue) or ""
    checks = {"his_rule": _result(len(rules) == 1 and rules <= allowed and bool(state),
                                  f"{'/'.join(sorted(r or '-' for r in rules))}: {state or 'no state'}")}
    substituted = {a.rsplit("/", 1)[1] for a, _ in entry.anchors if residue_of(a) == residue}
    charges = (entry.charge(nd1), entry.charge(ne2))
    hydrogens = (entry.hydrogens(nd1), entry.hydrogens(ne2))
    if state.startswith("imidazolium"):
        expected_charges = (1, 0)
        expected_h = tuple(0 if n in substituted else 1 for n in ("ND1", "NE2"))
    elif substituted == {"ND1"}:
        expected_charges, expected_h = (1, -1), (0, 0)
    else:
        expected_charges, expected_h = (0, 0), (0, 0)
    if kind == "his_metal" and not state.startswith("neutral"):
        expected_charges = None
    ok = expected_charges is not None and charges == expected_charges and hydrogens == expected_h
    checks["his_encoding"] = _result(
        ok, f"ND1 q={charges[0]} {hydrogens[0]} H, NE2 q={charges[1]} {hydrogens[1]} H "
            f"({'/'.join(sorted(substituted))} substituted)")
    return checks


def _amine_checks(entry, protein):
    application = entry.application(protein)
    substituents = len(entry.neighbours(protein))
    charge, hydrogens = entry.charge(protein), entry.hydrogens(protein)
    rule = application["rule"] if application else None
    ok_rule = rule in ("P4", "P5", "P6") and (substituents < 4 or "quaternary" in application["message"])
    expected_h = 4 - substituents if charge == 1 else 3 - substituents if charge == 0 else None
    return {
        "amine_rule": _result(ok_rule, f"{rule or 'no rule'}, {substituents} heavy substituents"),
        "amine_h": _result(expected_h is not None and hydrogens == expected_h,
                           f"q={charge}, {hydrogens} H (expected {expected_h})"),
    }


# --------------------------------------------------------------------------
# Branches of the rules exercised by a run
# --------------------------------------------------------------------------
def branches(audit):
    """Branches (rows of UNIT_TESTS) that an audit shows -> atoms"""
    found = defaultdict(list)
    for change in audit.get("bond_changes", []):
        message, rule = change["message"], change["rule"]
        atom = change["atoms"][0]
        if rule == "L1" and "Kekule" in message:
            found["L1 ring double bonds moved (heme c as HEC)"].append(atom)
        elif rule == "L1" and "tetrahedral" in message:
            other = change["atoms"][1].rsplit("/", 1)[1][0]
            found[{"O": "L1 tetrahedral branch, C=O (aldehyde)", "C": "L1 tetrahedral branch, C=C (heme)"}
                  .get(other, "L1 tetrahedral branch, other double bond")].append(atom)
        elif rule == "L1":
            key = ("L1 addition, C#N (over-valent carbon)" if change["old_order"] == "triple"
                   else "L1 addition, C=O (over-valent carbon)")
            found[key].append(atom)
        elif rule == "L2":
            found["L2 conjugate addition"].append(atom)
        elif rule == "L5":
            found["L5 acyl group without its carbonyl O"].append(atom)
        elif rule == "P6":
            found["P6 Schiff base"].append(atom)
    for a in audit.get("applications", []):
        rule, message, atom = a["rule"], a["message"], a["atom"]
        if rule == "L3":
            if "hemithioketal" in message:
                found["L3 hemithioketal, flagged"].append(atom)
            elif message.startswith("oxyanion"):
                found["L3 oxyanion"].append(atom)
            elif "needed" in message:
                found["L3 hydroxyl, fewer than two donors"].append(atom)
            else:
                found["L3 hydroxyl, pKa"].append(atom)
        elif rule == "L4":
            found["L4 boronate"].append(atom)
        elif rule == "P1":
            found["P1 His bound to a metal"].append(atom)
        elif rule == "P2":
            found["P2 His, hydrogen-bonded free N"].append(atom)
        elif rule == "P3":
            if "both ring N" in message:
                found["P3 His, both ring N bound"].append(atom)
            elif "imidazolium" in message:
                found["P3 His, imidazolium (pKa)"].append(atom)
            else:
                found["P3 His, neutral (pKa)"].append(atom)
        elif rule == "P4":
            found["P4 acylated amine"].append(atom)
        elif rule == "P5":
            key = ("P5 quaternary ammonium" if "quaternary" in message
                   else "P5 ammonium" if "ammonium" in message else "P5 neutral amine")
            found[key].append(atom)
        elif rule == "P6":
            found["P6 Schiff base"].append(atom)
        elif rule == "P7" and a["new_charge"] != 0:
            found["P7 ester of the double-bonded O (+1/-1)"].append(atom)
        elif rule == "P7" and "both carboxyl" not in message:
            found["P7 ester of the single-bonded O (0/0)"].append(atom)
        elif rule == "P8":
            found["P8 sulfonium" if "sulfonium" in message else "P8 no hydrogen (Cys, Ser, Thr, Tyr)"].append(atom)
        elif rule == "P9":
            found["P9 Asn, Gln, Trp N"].append(atom)
        elif rule == "P10":
            found["P10 unsupported anchor"].append(atom)
    for his in audit.get("histidines", []):
        if "ND1 +1 / NE2 -1" in his["state"]:
            found["His neutral, ND1 substituted (ND1 +1 / NE2 -1)"].append(his["residue"])
    return found


def coverage(tree, pattern="*/*_cif"):
    """Branch -> sorted entries of the CIF runs of a tree with that branch"""
    out = defaultdict(set)
    for path in sorted(Path(tree).glob(f"{pattern}/{AUDIT.as_posix()}")):
        audit = json.loads(path.read_text())
        entry = path.parent.parent.parent.name
        for branch in branches(audit):
            out[branch].add(entry.upper())
    return {branch: sorted(entries) for branch, entries in out.items()}


# --------------------------------------------------------------------------
# Literature test of L3
# --------------------------------------------------------------------------
def literature_test(entries, expectations):
    rows = []
    for spec in expectations["literature_l3"]["entries"]:
        entry = entries[spec["pdb"]]
        record = {"pdb": spec["pdb"], "complex": spec["complex"], "basis": spec["basis"],
                  "run": entry.ok, "reproduced": entry.reproduced, "links": [], "bond_changes": [],
                  "atoms": [], "outside_rules": []}
        for protein, partner in spec["links"]:
            record["links"].append({"protein": protein, "partner": partner,
                                    "anchor": (protein, partner) in entry.anchors})
        for change in spec["bond_changes"]:
            found = next((c for c in entry.audit.get("bond_changes", [])
                          if c["rule"] == change["rule"] and set(c["atoms"]) == set(change["atoms"])), None)
            record["bond_changes"].append({**change, "found": found is not None and found["new_order"] == change["order"],
                                           "written_order": entry.written_order(*change["atoms"])})
        for atom in spec["atoms"]:
            application = entry.application(atom["atom"])
            row = {**atom, "workflow_charge": entry.charge(atom["atom"]),
                   "workflow_hydrogens": entry.hydrogens(atom["atom"]),
                   "workflow_rule": application["rule"] if application else None,
                   "message": application["message"] if application else ""}
            row["state_agrees"] = (row["workflow_charge"] == atom["charge"]
                                   and row["workflow_hydrogens"] == atom["hydrogens"]
                                   and row["workflow_rule"] == atom["rule"])
            row["structure_agrees"] = None
            if atom["rule"] == "L3":
                fluoro = bool(re.search(r": fluoroalkyl ", row["message"]))
                donors = entry.donors.get(atom["atom"], [])
                row["workflow_substituent"] = "fluoroalkyl" if fluoro else "none"
                row["workflow_donors"] = donors
                row["substituent_agrees"] = row["workflow_substituent"] == atom["substituent"]
                row["donors_agree"] = len(donors) >= atom["min_donors"]
                row["structure_agrees"] = row["substituent_agrees"] and row["donors_agree"]
            row["agrees"] = row["state_agrees"] and row["structure_agrees"] is not False
            record["atoms"].append(row)
        for outside in spec.get("outside_rules", []):
            residue = outside["residue"]
            nd1, ne2 = atom_label(residue, "ND1"), atom_label(residue, "NE2")
            h = (entry.hydrogens(nd1), entry.hydrogens(ne2))
            workflow = ("imidazolium" if h == (1, 1) else "neutral (HID)" if h == (1, 0)
                        else "neutral (HIE)" if h == (0, 1) else f"{h}")
            record["outside_rules"].append({**outside, "workflow_state": workflow,
                                            "workflow_charges": [entry.charge(nd1), entry.charge(ne2)],
                                            "agrees": workflow == outside["state"]})
        record["h2_warnings"] = entry.h2
        record["valence_errors"] = sorted(entry.valence)
        record["agrees"] = (entry.ok and all(x["anchor"] for x in record["links"])
                            and all(x["found"] for x in record["bond_changes"])
                            and all(x["agrees"] for x in record["atoms"]) and not entry.h2)
        rows.append(record)
        print(f"literature {spec['pdb']}: {'agrees' if record['agrees'] else 'DIFFERS'}", flush=True)
    return rows


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tree", required=True, type=Path, help="output tree of the extended set")
    parser.add_argument("--run", action="store_true", help="run the workflow into --tree first")
    parser.add_argument("--regression-tree", type=Path,
                        help="output tree of the regression inputs (coverage of the validation set)")
    args = parser.parse_args()
    expectations_path = DATA / "expectations.json"
    expectations = json.loads(expectations_path.read_text())
    selection = json.loads((DATA / "selection.json").read_text())
    if args.run:
        run_workflow(args.tree)
    status = {}
    for line in (args.tree / "summary.txt").read_text().splitlines():
        if line.strip():
            state, run = line.split(maxsplit=1)
            status[run.strip()] = state
    pdb_ids = [e["pdb"] for e in selection["entries"]] + selection["literature_l3"]
    entries = {pdb_id: Entry(args.tree, pdb_id, status) for pdb_id in pdb_ids}

    literature = literature_test(entries, expectations)
    types = {kind: {"entries": [], "links": 0, "checks": Counter(), "failures": []}
             for kind in expectations["types"]["definitions"]}
    per_entry = []
    for record in selection["entries"]:
        entry = entries[record["pdb"]]
        links = []
        for link in record["links"]:
            kind = link["type"]
            checks = {**check_common(entry, link, kind, expectations)}
            if entry.ok:
                checks.update(check_type(entry, link, kind))
            links.append({**link, "checks": checks})
            summary = types[kind]
            if record["pdb"] not in summary["entries"]:
                summary["entries"].append(record["pdb"])
            summary["links"] += 1
            for name, check in checks.items():
                outcome = {True: "passed", False: "failed", None: "not applicable"}[check["passed"]]
                summary["checks"][outcome] += 1
                if check["passed"] is False:
                    summary["failures"].append({"pdb": record["pdb"], "protein": link["protein"],
                                                "partner": link["partner"], "check": name,
                                                "detail": check["detail"]})
        per_entry.append({
            "pdb": record["pdb"], "selected_for": record["selected_for"], "resolution": record["resolution"],
            "protein": record["protein"], "run": entry.ok, "reproduced": entry.reproduced,
            "rules": sorted({a["rule"] for a in entry.audit["applications"]}
                            | {c["rule"] for c in entry.audit.get("bond_changes", [])}),
            "branches": sorted(branches(entry.audit)), "h2_warnings": entry.h2,
            "warnings": [w["message"] for w in entry.audit["warnings"]], "links": links,
        })
        failed = sum(1 for link in links for c in link["checks"].values() if c["passed"] is False)
        print(f"{record['pdb']} ({', '.join(record['selected_for'])}): {len(links)} links, "
              f"{failed} failed checks", flush=True)
    for summary in types.values():
        summary["checks"] = dict(summary["checks"])

    extended_coverage = coverage(args.tree)
    regression_coverage = coverage(args.regression_tree) if args.regression_tree else None
    expectations_hash = hashlib.sha256(expectations_path.read_bytes()).hexdigest()
    payload = {
        "tree": str(args.tree),
        "expectations_sha256": expectations_hash,
        "expectations_unchanged_since_selection": expectations_hash == selection["expectations_sha256"],
        "selection_date": selection["date"],
        "literature_l3": literature,
        "types": types,
        "entries": per_entry,
        "coverage": {branch: {"unit_tests": list(UNIT_TESTS.get(branch, ())),
                              "regression": None if regression_coverage is None
                              else regression_coverage.get(branch, []),
                              "extended": extended_coverage.get(branch, [])}
                     for branch in list(UNIT_TESTS) + sorted(
                         (set(extended_coverage) | set(regression_coverage or {})) - set(UNIT_TESTS))},
    }
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "extended.json").write_text(json.dumps(payload, indent=1))
    print("written", GEN / "extended.json")
    not_reproduced = [e.pdb for e in entries.values() if e.reproduced is False]
    if not_reproduced:
        raise SystemExit(f"the re-run of the step differs from the workflow audit for {not_reproduced}")


if __name__ == "__main__":
    main()

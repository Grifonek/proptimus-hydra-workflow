"""
Validation of the metal-site rules on the results of the whole workflow.

Both data sets are part of the regression inputs (test_structures/inputs); the
script compares two output trees of the same commit on the same inputs:

* ``--with``: the workflow as it is (e.g. test_structures/after, written by
  test_structures/run_workflow.sh);
* ``--without``: the same commit with only the metal-site step bypassed
  (``python_without_rules``; tree written by ``run_validation_trees.sh without``).
  The two runs therefore differ in exactly that step. (Earlier versions of this
  document compared against commit 0018ec7, from before the step was added.)

1. **Neutron structures** (inputs without their H/D atoms; the deposited files
   with H/D are in ``data/neutron``). For every metal-donor contact of
   ``formal_charges/metal_sites.json`` and every atom whose charge the rules
   changed without coordinating ("changed, not coordinating"), if its residue
   has modelled H/D atoms, the number of H/D positions on the atom (summed
   occupancy >= 0.65; 0.35-0.65 is ambiguous and excluded) is compared with the
   number of hydrogens of both results. Atoms of residues without modelled H/D
   cannot be compared and are listed separately (``not_compared``): for them
   the deposited model does not tell an absent hydrogen from one that was not
   modelled. An atom without H/D is an informative
   zero only for a His ring N whose other ring N carries H/D and for a backbone
   N; every other zero ("deprotonated or not modelled") is uninformative and
   kept out of the main statistics. Statistics (decisive pairs, cluster
   bootstrap over the entries, exact McNemar test, leave-one-structure-out,
   per-rule accuracy, threshold-margin sensitivity): ``generated/neutron.json``
   (per donor) and ``generated/neutron_stats.json``.
2. **X-ray structures** - effect of the rules: donors (and changed,
   non-coordinating atoms) whose hydrogen count differs between the two results
   and donors carrying a hydrogen with M-D-H < 90 deg. Results:
   ``generated/validation.json``.
3. **PDB and mmCIF inputs** - the contacts, rule applications, flips and
   warnings of the PDB run of every validation entry that has one, compared
   with those of its CIF run. Results: ``generated/formats.json``.

The CIF runs (``<ID>/<ID>_cif``) are used. Donors and metals are matched by
their original identity (chain/RES number/ATOM), which the result files keep.

Usage (from the repository root, environment of the workflow active)::

    python docs/metal_rules/validation.py --with test_structures/after --without WITHOUT_TREE
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
import biotite.structure as struc
import biotite.structure.io as strucio
import biotite.structure.io.pdbx as pdbx

HERE = Path(__file__).resolve().parent
GEN = HERE / "generated"
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hydra_workflow.services.metal_protonation.data import (  # noqa: E402
    DEFAULT_MIN_ANGLE,
    DEFAULT_TOLERANCE,
    METAL_CLASS,
)

METAL_CLASS_ELEMENTS = sorted(METAL_CLASS)

#: Cluster bootstrap over the neutron entries: resamples and fixed seed.
N_BOOT = 10_000
SEED = 20261206
#: Margins of the threshold-sensitivity analysis (D3 angle, D2 distance).
ANGLE_MARGIN = 10.0
DISTANCE_MARGIN = 0.15
#: Category of atoms whose charge the rules changed although they coordinate no metal.
NONCOORD = "changed, not coordinating"
#: Classes of the observed hydrogen count; the first two enter the main statistics.
OBSERVED, ZERO_INFORMATIVE, ZERO_UNINFORMATIVE = "observed", "zero, informative", "zero, uninformative"
MAIN_CLASSES = (OBSERVED, ZERO_INFORMATIVE)

#: Entry of the original selection not used: the workflow fails on it in
#: MoleculeKit systemPrepare ("Unable to find residue ILE 1 E after preparation").
EXCLUDED = ("8TLN",)

#: Entries removed from both sets (and from the regression inputs) after the
#: first comparison, because each repeats the protein and the rules of another
#: input: carbonic anhydrase II 3TMJ, 4Y0J, 4G0C (as 3KS3, 3HS4), Cu,Zn
#: superoxide dismutase 1CBJ, 1Q0E, 2C9V (as 2SOD), H-Ras 4RSG (as 5P21),
#: lectin PA-IIL/LecB 7PRG (as 1UZV) and rubredoxin 4AR3 (as 1IRO). All six
#: neutron entries among them agreed with the rules.
REDUNDANT = ("3TMJ", "4Y0J", "4G0C", "1CBJ", "1Q0E", "2C9V", "4RSG", "7PRG", "4AR3")
#: The neutron entries among REDUNDANT.
REDUNDANT_NEUTRON = ("3TMJ", "4Y0J", "4G0C", "4RSG", "7PRG", "4AR3")
#: A hydrogen points at a metal if M-D-H is below this angle (deg).
POINTING_ANGLE = 90.0

#: Entry removed from the X-ray set and from the regression inputs after the
#: revision of the rules (December 2026): no rule applies to its catalytic
#: Ser102 any more, so it tests nothing (see metal_protonation_rules.tex).
REMOVED = {
    "1ALK": "alkaline phosphatase: the catalytic Ser102 alkoxide at Zn is not "
            "recognised; P5 keeps the hydroxyl (flagged)",
}

XRAY = {
    "1AAY": "Zif268 zinc fingers-DNA (Zn Cys2His2)",
    "1IRO": "Rubredoxin (Fe Cys4)",
    "3KS3": "Carbonic anhydrase II (Zn His3-water)",
    "3HS4": "Carbonic anhydrase II-acetazolamide",
    "1EXR": "Calmodulin (Ca EF-hands)",
    "5P21": "H-Ras-GppNHp (Mg)",
    "2SOD": "Cu,Zn superoxide dismutase (bridged)",
    "1A8E": "Serum transferrin N-lobe (Fe Tyr2)",
    "1A6M": "Oxymyoglobin (heme Fe)",
    "1T6U": "Ni superoxide dismutase (Ni amidate)",
    "2AHJ": "Nitrile hydratase (Fe(III) amidate)",
    "7QOV": "Nitrile hydratase (Co(III) amidate)",
    "1RLA": "Arginase (binuclear Mn, bridging hydroxide)",
    "2KAU": "Urease (2 Ni, carbamylated Lys)",
    "1PLC": "Plastocyanin (type 1 Cu)",
    "4AZU": "Azurin (type 1 Cu)",
    "1GOF": "Galactose oxidase (Cu Tyr; Na)",
    "1T69": "HDAC8-SAHA (Zn hydroxamate)",
    "1ATP": "Protein kinase A-MnATP",
    "1K4C": "KcsA (K+ on the fourfold axis)",
}

NEUTRON = {
    "3FHP": "Insulin hexamer (Zn His3)",
    "2YZ4": "Concanavalin A (Mn, Ca)",
    "3CWH": "Xylose isomerase-xylulose (Mg)",
    # known disagreement with W2 (bridging water with two D atoms), kept in the set
    "3KCO": "Xylose isomerase-glucose (Ni)",
    "3L45": "Amicyanin, oxidised (type 1 Cu)",
    "6L46": "Copper nitrite reductase (type 1, 2 Cu)",
    "5TKI": "Polysaccharide monooxygenase (Cu His brace)",
    "6L9C": "Copper amine oxidase (Cu, Na)",
    "7KKS": "Mn superoxide dismutase, Mn(III)",
    "7KKW": "Mn superoxide dismutase, Mn(II)",
    "6KK8": "Mn catalase (binuclear Mn)",
    "8RK1": "FutA-Fe(III) (Fe Tyr)",
    "5JPR": "Ascorbate peroxidase Compound II (heme Fe, K)",
    "5CG5": "Farnesyl pyrophosphate synthase-risedronate (Mg)",
    "21FE": "Hsp90 N-terminal domain-ADP (Mg)",
    "6D54": "DNA duplex (Mg)",
    "3BYC": "Diisopropyl fluorophosphatase (Ca)",
    "3Q3L": "Inorganic pyrophosphatase (Ca)",
    "5MNZ": "Cationic trypsin (Ca)",
    "1LZN": "Hen egg-white lysozyme (Na)",
    "8W6X": "[NiFe] hydrogenase, oxidised (Ni, Mg)",
}

CANONICAL_AA = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})
WATER_NAMES = frozenset({"HOH", "DOD", "WAT", "H2O", "D2O", "SOL", "TIP", "TIP3"})

#: Summed occupancies in this open interval make an H/D position ambiguous;
#: such donors are listed but excluded from the agreement statistics.
AMBIGUOUS = (0.35, 0.65)


def parse_label(label):
    """chain/RES number[ins]/ATOM (metal_sites.json) -> (chain, res_name, number, ins, atom)"""
    chain, residue, atom = label.split("/")
    res_name, rest = residue.split(" ")
    digits = rest[0] + "".join(c for c in rest[1:len(rest) - len(rest[1:].lstrip("0123456789"))])
    return chain, res_name, int(digits), rest[len(digits):], atom


def category(label):
    chain, res_name, number, ins_code, atom = parse_label(label)
    if res_name in WATER_NAMES:
        return "water"
    if res_name not in CANONICAL_AA:
        return "ligand"
    if res_name == "HIS" and atom in ("ND1", "NE2"):
        return "His N"
    if res_name == "CYS" and atom == "SG":
        return "Cys S"
    if atom == "N":
        return "backbone N"
    if res_name == "TYR" and atom == "OH":
        return "Tyr O"
    if (res_name, atom) in (("SER", "OG"), ("THR", "OG1")):
        return "Ser/Thr O"
    if (res_name in ("ASP", "GLU") and atom.startswith("O")) or atom == "OXT":
        return "carboxylate O"
    return "other"


class Result:
    """MAIN_RESULT of one run, atoms addressable by their label."""

    def __init__(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = strucio.load_structure(str(path), model=1)
        if isinstance(atoms, struc.AtomArrayStack):
            atoms = atoms[0]
        self.atoms = atoms
        self.index = {}
        for i in range(atoms.array_length()):
            ins = str(atoms.ins_code[i]).strip()
            label = f"{atoms.chain_id[i]}/{atoms.res_name[i]} {atoms.res_id[i]}{ins}/{atoms.atom_name[i]}"
            self.index.setdefault(label, i)
        self.hydrogen = np.flatnonzero(atoms.element == "H")
        self.cells = struc.CellList(atoms, cell_size=2.0, selection=atoms.element == "H")

    def hydrogens(self, label):
        d = self.index.get(label)
        if d is None:
            return None, []
        cutoff = 1.45 if str(self.atoms.element[d]).upper() in ("S", "SE") else 1.25
        same = ((self.atoms.chain_id == self.atoms.chain_id[d])
                & (self.atoms.res_id == self.atoms.res_id[d]))
        hs = [int(h) for h in self.cells.get_atoms(self.atoms.coord[d], cutoff) if same[h]]
        return d, hs

    def count(self, label):
        """Hydrogen count of an atom (None if the result has no such atom)"""
        d, hs = self.hydrogens(label)
        return None if d is None else len(hs)

    def count_and_pointing(self, contacts):
        """Hydrogen count per donor and donors with a hydrogen pointing at a metal"""
        counts, pointing = {}, set()
        for contact in contacts:
            d, hs = self.hydrogens(contact["donor"])
            m = self.index.get(contact["metal"])
            if d is None or m is None:
                continue
            counts[contact["donor"]] = len(hs)
            # a symmetry copy of the metal (rule D7) is at its metal_position
            metal = (np.asarray(contact["metal_position"]) if "metal_position" in contact
                     else self.atoms.coord[m])
            for h in hs:
                v1 = metal - self.atoms.coord[d]
                v2 = self.atoms.coord[h] - self.atoms.coord[d]
                cos = np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)
                if np.degrees(np.arccos(np.clip(cos, -1, 1))) < POINTING_ANGLE:
                    pointing.add(contact["donor"])
        return counts, pointing


def site_keys(contacts, extra=()):
    """Chain-independent key (res_name, number, atom, metal environment) of every
    donor and of every (atom, metal labels) of ``extra``: copies of one site in
    other chains coincide. Waters and ligands are keyed by their residue number
    too, so different waters of one metal stay different sites."""
    polymer = {}
    for c in contacts:
        chain, res_name, number, ins, atom = parse_label(c["donor"])
        if res_name in CANONICAL_AA:
            polymer.setdefault(c["metal"], set()).add((res_name, number, atom))

    def metal_key(m):
        return (m.split("/")[2], tuple(sorted(polymer.get(m, ()))))

    metals_of = defaultdict(set)
    for c in contacts:
        metals_of[c["donor"]].add(c["metal"])
    for atom, metals in extra:
        metals_of[atom].update(metals)
    keys = {}
    for label, metals in metals_of.items():
        chain, res_name, number, ins, atom = parse_label(label)
        keys[label] = (res_name, number, atom, tuple(sorted({metal_key(m) for m in metals})))
    return keys


def donor_rules(sites, donor):
    return sorted({a["rule"] for a in sites["applications"] if a["atom"] == donor},
                  key=lambda r: (r[0], int(r[1:])))


def run_dir(tree, pdb_id):
    folder = Path(tree) / pdb_id / f"{pdb_id}_cif"
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return folder


def load_run(tree, pdb_id):
    folder = run_dir(tree, pdb_id)
    result = next((folder / "main_results").glob("MAIN_RESULT.*"))
    return folder, Result(result)


def neutron_resolution(block):
    if "refine" not in block or "ls_d_res_high" not in block["refine"]:
        return None
    refine = block["refine"]
    values = refine["ls_d_res_high"].as_array()
    ids = (refine["pdbx_refine_id"].as_array() if "pdbx_refine_id" in refine
           else ["NEUTRON"] * len(values))
    for rid, value in zip(ids, values):
        if "NEUTRON" in str(rid).upper():
            try:
                return float(value)
            except ValueError:
                return None
    return None


def xray_resolution(block):
    for category_name, key in (("refine", "ls_d_res_high"), ("reflns", "d_resolution_high")):
        if category_name in block and key in block[category_name]:
            try:
                return float(block[category_name][key].as_array()[0])
            except ValueError:
                pass
    return None


def read_neutron(pdb_id):
    """The deposited neutron model (with H/D) as a pdbx.CIFFile."""
    with gzip.open(HERE / "data" / "neutron" / f"{pdb_id}.cif.gz", "rt") as handle:
        return pdbx.CIFFile.read(io.StringIO(handle.read()))


def crystal_ph(pdb_id):
    """First numeric ``_exptl_crystal_grow.pH`` of the deposited neutron model
    (None if the entry records none)."""
    block = read_neutron(pdb_id).block
    if "exptl_crystal_grow" not in block or "pH" not in block["exptl_crystal_grow"]:
        return None
    for value in block["exptl_crystal_grow"]["pH"].as_array():
        try:
            return float(value)
        except ValueError:
            continue
    return None


def observed_class(deposited, label, observed):
    """OBSERVED, ZERO_INFORMATIVE (a His ring N whose other ring N carries H/D,
    a backbone N) or ZERO_UNINFORMATIVE (any other donor without H/D: the
    depositors may not have modelled it)"""
    if observed:
        return OBSERVED
    chain, res_name, number, ins, atom = parse_label(label)
    if atom == "N" and res_name in CANONICAL_AA:
        return ZERO_INFORMATIVE
    if res_name == "HIS" and atom in ("ND1", "NE2"):
        other = f"{chain}/{res_name} {number}{ins}/{'NE2' if atom == 'ND1' else 'ND1'}"
        if (observed_hydrogens(deposited, other)[0] or 0) >= 1:
            return ZERO_INFORMATIVE
    return ZERO_UNINFORMATIVE


def threshold_margins(sites, label):
    """Reasons why an atom lies near a tuned threshold: a contact or rejected
    contact within ANGLE_MARGIN of DEFAULT_MIN_ANGLE (D3), within DISTANCE_MARGIN
    of d_ref + DEFAULT_TOLERANCE (D2). Contacts beyond d_ref + DEFAULT_TOLERANCE
    are not recorded in metal_sites.json, so only atoms of the comparison can be
    flagged."""
    reasons = []
    for c in sites["contacts"]:
        if c["donor"] != label:
            continue
        if c["min_angle"] is not None and abs(c["min_angle"] - DEFAULT_MIN_ANGLE) <= ANGLE_MARGIN:
            reasons.append(f"D3 angle {c['min_angle']:.0f} deg ({c['metal']})")
        if abs(c["distance"] - (c["reference_distance"] + DEFAULT_TOLERANCE)) <= DISTANCE_MARGIN:
            reasons.append(f"D2 distance {c['distance']:.2f} A ({c['metal']})")
    for r in sites["rejected_contacts"]:
        if r["donor"] != label or not r["reason"].startswith("direction:"):
            continue
        angle = float(r["reason"].split("angle ")[1].split(" ")[0])
        if abs(angle - DEFAULT_MIN_ANGLE) <= ANGLE_MARGIN:
            reasons.append(f"D3 rejected angle {angle:.0f} deg ({r['metal']})")
    return reasons


def changed_not_coordinating(sites):
    """{atom: metals} of atoms whose charge the rules changed although they are
    not a donor of a contact"""
    donors = {c["donor"] for c in sites["contacts"]}
    changed = defaultdict(set)
    for a in sites["applications"]:
        if a["old_charge"] != a["new_charge"] and a["atom"] not in donors:
            changed[a["atom"]].update(a["metals"])
    return changed


def observed_hydrogens(deposited, label):
    """H/D positions modelled on a donor of the deposited neutron structure
    (None if its residue has no H/D): positions with summed occupancy >= 0.65
    and the summed occupancy of every position within 1.2 A (S, Se: 1.45 A)."""
    chain, res_name, number, ins, atom = parse_label(label)
    sel = ((deposited.chain_id == chain) & (deposited.res_id == number)
           & (np.char.strip(deposited.ins_code.astype(str)) == ins))
    residue = deposited[sel]
    donor = residue[residue.atom_name == atom]
    hd = residue[np.isin(np.char.upper(residue.element.astype(str)), ["H", "D"])]
    if len(hd) == 0 or len(donor) == 0:
        return None, []
    cutoff = 1.45 if str(donor.element[0]).upper() in ("S", "SE") else 1.2
    near = hd[np.linalg.norm(hd.coord - donor.coord[0], axis=1) <= cutoff]
    clusters = []
    for a in near:
        for cluster in clusters:
            if np.linalg.norm(cluster[0] - a.coord) < 0.35:
                cluster[1] += float(a.occupancy)
                break
        else:
            clusters.append([a.coord.copy(), float(a.occupancy)])
    occupancies = [round(c[1], 2) for c in clusters]
    return sum(1 for o in occupancies if o >= AMBIGUOUS[1]), occupancies


def heavy_atom_count(deposited, label):
    """Heavy atoms (first alternate location) of the deposited residue of a donor"""
    chain, res_name, number, ins, atom = parse_label(label)
    sel = ((deposited.chain_id == chain) & (deposited.res_id == number)
           & (np.char.strip(deposited.ins_code.astype(str)) == ins)
           & ~np.isin(np.char.upper(deposited.element.astype(str)), ["H", "D"]))
    return len(set(deposited.atom_name[sel].tolist()))


def validate_neutron(with_tree, without_tree):
    entries = []
    for pdb_id, title in NEUTRON.items():
        cif = read_neutron(pdb_id)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deposited = pdbx.get_structure(cif, model=1, altloc="all", extra_fields=["occupancy"])
        folder, with_result = load_run(with_tree, pdb_id)
        _, without_result = load_run(without_tree, pdb_id)
        sites = json.loads((folder / "formal_charges" / "metal_sites.json").read_text())
        contacts = sites["contacts"]
        noncoord = changed_not_coordinating(sites)
        keys = site_keys(contacts, noncoord.items())
        element = {m["atom"]: m["element"] for m in sites["metals"]}
        metals_of = defaultdict(set)
        for c in contacts:
            metals_of[c["donor"]].add(c["metal"])
        donors = []
        skipped = Counter()
        not_compared = []
        for label in sorted(set(metals_of) | set(noncoord)):
            predicted, naive = with_result.count(label), without_result.count(label)
            if predicted is None or naive is None:
                skipped["atom missing in a result"] += 1
                continue
            observed, occupancies = observed_hydrogens(deposited, label)
            if observed is None:
                skipped["residue without H/D"] += 1
                # residue without modelled H/D: no observation
                coordinating = label in metals_of
                not_compared.append({
                    "donor": label, "coordinating": coordinating,
                    "category": category(label) if coordinating else NONCOORD,
                    "single_atom": heavy_atom_count(deposited, label) == 1,
                    "metals": sorted({element.get(m, m.split("/")[2])
                                      for m in (metals_of[label] if coordinating else noncoord[label])}),
                    "rules": donor_rules(sites, label),
                    "predicted": predicted, "naive": naive,
                })
                continue
            coordinating = label in metals_of
            margins = threshold_margins(sites, label)
            donors.append({
                "donor": label, "coordinating": coordinating,
                "category": category(label) if coordinating else NONCOORD,
                "key": repr(keys[label]),
                "metals": sorted({element.get(m, m.split("/")[2])
                                  for m in (metals_of[label] if coordinating else noncoord[label])}),
                "rules": donor_rules(sites, label), "observed": observed,
                "occupancies": occupancies,
                "ambiguous": any(AMBIGUOUS[0] < o < AMBIGUOUS[1] for o in occupancies),
                "class": observed_class(deposited, label, observed),
                "predicted": predicted, "naive": naive,
                "threshold_sensitive": bool(margins), "threshold_margins": margins,
            })
        entries.append({
            "pdb": pdb_id, "title": title, "resolution": neutron_resolution(cif.block),
            "metals": sorted({m["element"] for m in sites["metals"]}),
            "contacts": len(contacts), "noncoord_changed": len(noncoord),
            "skipped": dict(skipped), "donors": donors, "not_compared": not_compared,
        })
        main = [x for x in donors if not x["ambiguous"] and x["class"] in MAIN_CLASSES]
        print(f"{pdb_id}: main {len(main)} (+{len(donors) - len(main)} ambiguous or "
              f"uninformative), with rules {sum(x['predicted'] == x['observed'] for x in main)}, "
              f"without {sum(x['naive'] == x['observed'] for x in main)}", flush=True)
    return entries


def validate_xray(with_tree, without_tree, inputs):
    rows = []
    for pdb_id, title in XRAY.items():
        folder, with_result = load_run(with_tree, pdb_id)
        _, without_result = load_run(without_tree, pdb_id)
        sites = json.loads((folder / "formal_charges" / "metal_sites.json").read_text())
        contacts = sites["contacts"]
        n_with, p_with = with_result.count_and_pointing(contacts)
        n_without, p_without = without_result.count_and_pointing(contacts)
        keys = site_keys(contacts)
        donors = [d for d in n_with if d in n_without]
        differ = [d for d in donors if n_without[d] != n_with[d]]
        changed = {a["atom"] for a in sites["applications"] if a["old_charge"] != a["new_charge"]}
        noncoord = changed_not_coordinating(sites)
        keys.update(site_keys(contacts, noncoord.items()))
        noncoord_differ = [a for a in noncoord
                           if with_result.count(a) is not None
                           and with_result.count(a) != without_result.count(a)]
        block = pdbx.CIFFile.read(str(Path(inputs) / pdb_id / f"{pdb_id}.cif")).block

        def unique(labels):
            return len({keys[d] for d in labels})

        rows.append({
            "pdb": pdb_id, "title": title, "resolution": xray_resolution(block),
            "metals": len(sites["metals"]), "contacts": len(contacts),
            "donors": len(donors), "donors_unique": unique(donors),
            "charge_changes": len(changed),
            "rules": sorted({a["rule"] for a in sites["applications"]},
                            key=lambda r: (r[0], int(r[1:]))),
            "naive_differ": len(differ), "naive_differ_unique": unique(differ),
            "naive_pointing": len(p_without), "naive_pointing_unique": unique(p_without),
            "rules_pointing": len(p_with),
            "flips": sum(1 for f in sites["flips"] if f["applied"]),
            "warnings": len(sites["warnings"]),
            "noncoord_changed": len(noncoord), "noncoord_differ": len(noncoord_differ),
            "noncoord_differ_unique": unique(noncoord_differ),
            "differ_by_category": dict(sorted(Counter([category(d) for d in differ]
                                                      + [NONCOORD] * len(noncoord_differ)).items())),
            "differ_by_category_unique": dict(sorted(Counter(
                [category(d) for d in {keys[d]: d for d in differ}.values()]
                + [NONCOORD] * unique(noncoord_differ)).items())),
            "pointing_by_category": dict(sorted(Counter(category(d) for d in p_without).items())),
        })
        print({k: v for k, v in rows[-1].items() if not k.endswith("category")
               and not k.endswith("unique")}, flush=True)
    return rows


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def percentile_ci(values):
    return [round(float(np.percentile(values, 2.5)), 2), round(float(np.percentile(values, 97.5)), 2)]


def cluster_bootstrap(per_entry):
    """95 % percentile intervals (in %) of the pooled accuracies a, b and of
    a - b, resampling the entries (rows: n, correct a, correct b) with
    replacement N_BOOT times with the fixed SEED"""
    counts = np.asarray(per_entry, dtype=float).reshape(-1, 3)
    rng = np.random.default_rng(SEED)
    sums = counts[rng.integers(0, len(counts), size=(N_BOOT, len(counts)))].sum(axis=1)
    sums = sums[sums[:, 0] > 0]
    a, b = 100 * sums[:, 1] / sums[:, 0], 100 * sums[:, 2] / sums[:, 0]
    return {"a": percentile_ci(a), "b": percentile_ci(b), "diff": percentile_ci(a - b)}


def paired(items, entries):
    """Decisive pairs and intervals for items {pdb, a, b} (a, b: correct with
    and without the rules), bootstrap over ``entries``"""
    b = sum(x["a"] and not x["b"] for x in items)
    c = sum(x["b"] and not x["a"] for x in items)
    n = len(items)
    right = sum(x["a"] and x["b"] for x in items)
    result = {"n": n, "b": b, "c": c, "both_right": right, "both_wrong": n - b - c - right,
              "correct_with": b + right, "correct_without": c + right}
    if not n:
        return result
    result.update({
        "acc_with": round(100 * (b + right) / n, 2), "acc_without": round(100 * (c + right) / n, 2),
        "diff": round(100 * (b - c) / n, 2),
        "mcnemar_p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0,
    })
    per_entry = [[sum(x["pdb"] == e for x in items), sum(x["a"] for x in items if x["pdb"] == e),
                  sum(x["b"] for x in items if x["pdb"] == e)] for e in entries]
    result["bootstrap"] = cluster_bootstrap(per_entry)
    return result


def scored(donors_by_entry, select):
    """Items {pdb, key, a, b} of the selected donors"""
    return [{"pdb": pdb, "key": d["key"], "donor": d["donor"],
             "a": d["predicted"] == d["observed"], "b": d["naive"] == d["observed"]}
            for pdb, d in donors_by_entry if select(d)]


def unique_sites(items):
    """One item per (entry, site key); correct only if all copies are correct"""
    sites = {}
    for x in items:
        site = sites.setdefault((x["pdb"], x["key"]), {"pdb": x["pdb"], "key": x["key"],
                                                        "a": True, "b": True, "copies": 0})
        site["a"] &= x["a"]
        site["b"] &= x["b"]
        site["copies"] += 1
    return list(sites.values())


def neutron_stats(entries, commit):
    pdbs = [e["pdb"] for e in entries]
    donors = [(e["pdb"], d) for e in entries for d in e["donors"]]

    def main_set(d):
        return not d["ambiguous"] and d["class"] in MAIN_CLASSES

    items = scored(donors, main_set)
    stats = {
        "commit": commit,
        "comparator": "the same commit with the metal-site step bypassed (python_without_rules)",
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "neutron entry",
                      "entries": len(pdbs), "interval": "95 % percentile"},
        "thresholds": {"DEFAULT_MIN_ANGLE": DEFAULT_MIN_ANGLE, "DEFAULT_TOLERANCE": DEFAULT_TOLERANCE,
                       "angle_margin": ANGLE_MARGIN,
                       "distance_margin": DISTANCE_MARGIN},
        "classes": dict(Counter(d["class"] for _, d in donors if not d["ambiguous"])),
        "ambiguous": sum(d["ambiguous"] for _, d in donors),
        "skipped": dict(sum((Counter(e["skipped"]) for e in entries), Counter())),
        "donors": paired(items, pdbs),
        "sites": paired(unique_sites(items), pdbs),
        "coordinating": paired(scored(donors, lambda d: main_set(d) and d["coordinating"]), pdbs),
        "noncoord": paired(scored(donors, lambda d: main_set(d) and not d["coordinating"]), pdbs),
        "noncoord_all": sum(not d["coordinating"] for _, d in donors),
        "with_uninformative": paired(scored(donors, lambda d: not d["ambiguous"]), pdbs),
        "per_entry": {p: paired([x for x in items if x["pdb"] == p], [p]) for p in pdbs},
        "per_entry_sites": {p: paired([x for x in unique_sites(items) if x["pdb"] == p], [p])
                            for p in pdbs},
    }
    for p in pdbs:
        stats["per_entry"][p].pop("bootstrap", None)
        stats["per_entry_sites"][p].pop("bootstrap", None)

    loo = {p: paired([x for x in items if x["pdb"] != p], [q for q in pdbs if q != p]).get("diff", 0.0)
           for p in pdbs}
    low, high = min(loo, key=loo.get), max(loo, key=loo.get)
    stats["leave_one_out"] = {"diff": loo, "min": [low, loo[low]], "max": [high, loo[high]]}
    stats["without_8W6X"] = paired([x for x in items if x["pdb"] != "8W6X"],
                                   [p for p in pdbs if p != "8W6X"])
    insensitive = scored(donors, lambda d: main_set(d) and not d["threshold_sensitive"])
    stats["threshold"] = {
        "sensitive": sum(main_set(d) and d["threshold_sensitive"] for _, d in donors),
        "sensitive_decisive": sum(x["a"] != x["b"] for x in scored(
            donors, lambda d: main_set(d) and d["threshold_sensitive"])),
        "without_sensitive": paired(insensitive, pdbs),
    }

    rows = defaultdict(list)
    for pdb, d in donors:
        if main_set(d):
            for rule in d["rules"] or ["no rule applied"]:
                rows[rule].append((pdb, d))
    per_rule = []
    for rule in sorted(rows, key=lambda r: (r == "no rule applied", r[0], int(r[1:]) if r[1:].isdigit() else 0)):
        members = rows[rule]
        k = sum(d["predicted"] == d["observed"] for _, d in members)
        ci = binomtest(k, len(members)).proportion_ci(confidence_level=0.95, method="exact")
        per_rule.append({
            "rule": rule, "n": len(members), "structures": len({p for p, _ in members}),
            "correct_with": k, "correct_without": sum(d["naive"] == d["observed"] for _, d in members),
            "b": sum(d["predicted"] == d["observed"] != d["naive"] for _, d in members),
            "c": sum(d["naive"] == d["observed"] != d["predicted"] for _, d in members),
            "ci_with": [round(100 * ci.low, 1), round(100 * ci.high, 1)],
            "interpretable": len(members) >= 5,
        })
    stats["per_rule"] = per_rule
    return stats


def head_commit():
    """Commit of this checkout (read-only git), marked if hydra_workflow/ has local changes"""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        return commit + (" (hydra_workflow/ modified)" if git("status", "--porcelain",
                                                             "hydra_workflow") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def decisions(sites):
    """Contacts, rule applications, flips and warnings of a run (metal_sites.json)"""
    return {
        "contacts": Counter((c["metal"], c["donor"]) for c in sites["contacts"]),
        "applications": Counter((a["rule"], a["atom"], a["new_charge"]) for a in sites["applications"]),
        "flips": Counter((f["residue"], f["applied"]) for f in sites["flips"]),
        "warnings": Counter((w["rule"], w["atom"]) for w in sites["warnings"]),
    }


def validate_formats(with_tree):
    """PDB run against the CIF run of every validation entry that has both"""
    rows = []
    for pdb_id in list(XRAY) + list(NEUTRON):
        cif = Path(with_tree) / pdb_id / f"{pdb_id}_cif" / "formal_charges" / "metal_sites.json"
        pdb = Path(with_tree) / pdb_id / f"{pdb_id}_pdb" / "formal_charges" / "metal_sites.json"
        if not cif.is_file() or not pdb.is_file():
            continue
        a, b = decisions(json.loads(cif.read_text())), decisions(json.loads(pdb.read_text()))
        differing = {key: sum(((a[key] - b[key]) + (b[key] - a[key])).values()) for key in a}
        rows.append({
            "pdb": pdb_id, "contacts_cif": sum(a["contacts"].values()),
            "contacts_pdb": sum(b["contacts"].values()),
            "applications_cif": sum(a["applications"].values()),
            "applications_pdb": sum(b["applications"].values()),
            "differing": differing, "same": not any(differing.values()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--with", dest="with_tree", required=True,
                        help="output tree of run_workflow.sh (the workflow with the metal-site step)")
    parser.add_argument("--without", dest="without_tree", required=True,
                        help="output tree of run_validation_trees.sh without (same commit, step "
                             "bypassed)")
    parser.add_argument("--inputs", default=str(HERE.parents[1] / "test_structures" / "inputs"))
    args = parser.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    neutron = validate_neutron(args.with_tree, args.without_tree)
    (GEN / "neutron.json").write_text(json.dumps(neutron, indent=1))
    stats = neutron_stats(neutron, head_commit())
    (GEN / "neutron_stats.json").write_text(json.dumps(stats, indent=1))
    print({k: stats["donors"][k] for k in ("n", "b", "c", "acc_with", "acc_without", "diff")},
          stats["donors"]["bootstrap"])
    xray = validate_xray(args.with_tree, args.without_tree, args.inputs)
    (GEN / "validation.json").write_text(json.dumps(xray, indent=1))
    formats = validate_formats(args.with_tree)
    (GEN / "formats.json").write_text(json.dumps(formats, indent=1))
    print(f"formats: {sum(r['same'] for r in formats)} of {len(formats)} entries with the same "
          "decisions in the PDB and the CIF run", flush=True)


if __name__ == "__main__":
    main()

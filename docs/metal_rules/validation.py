"""
Validation of the metal-site rules on the results of the whole workflow.

Both data sets are part of the regression inputs (test_structures/inputs); the
script compares two output trees of test_structures/run_workflow.sh:

* ``--with``: the workflow with the metal-site step (e.g. test_structures/after);
* ``--without``: the workflow without it, i.e. the version before the step was
  added (commit 0018ec7), run on the same inputs.

1. **Neutron structures** (inputs without their H/D atoms; the deposited files
   with H/D are in ``data/neutron``) - independent test. For every metal-donor
   contact of ``formal_charges/metal_sites.json`` whose residue has modelled
   H/D atoms, the number of H/D positions on the donor (summed occupancy >=
   0.65; 0.35-0.65 is ambiguous) is compared with the number of hydrogens of
   both results. Results: ``generated/neutron.json``.
2. **X-ray structures** - effect of the rules: donors whose hydrogen count
   differs between the two results and donors carrying a hydrogen with
   M-D-H < 90 deg. Results: ``generated/validation.json``.

The CIF runs (``<ID>/<ID>_cif``) are used. Donors and metals are matched by
their original identity (chain/RES number/ATOM), which the result files keep.

Usage (from the repository root, environment of the workflow active)::

    python docs/metal_rules/validation.py --with test_structures/after --without OTHER_TREE
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import biotite.structure as struc
import biotite.structure.io as strucio
import biotite.structure.io.pdbx as pdbx

HERE = Path(__file__).resolve().parent
GEN = HERE / "generated"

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
    "1RLA": "Arginase (binuclear Mn, bridging hydroxide)",
    "1ALK": "Alkaline phosphatase (2 Zn, Mg)",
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

    def count_and_pointing(self, contacts):
        """Hydrogen count per donor and donors with a hydrogen pointing at a metal"""
        counts, pointing = {}, set()
        for contact in contacts:
            d, hs = self.hydrogens(contact["donor"])
            m = self.index.get(contact["metal"])
            if d is None or m is None:
                continue
            counts[contact["donor"]] = len(hs)
            for h in hs:
                v1 = self.atoms.coord[m] - self.atoms.coord[d]
                v2 = self.atoms.coord[h] - self.atoms.coord[d]
                cos = np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)
                if np.degrees(np.arccos(np.clip(cos, -1, 1))) < 90:
                    pointing.add(contact["donor"])
        return counts, pointing


def site_keys(contacts):
    """Chain-independent key of every donor (copies of one site coincide)."""
    polymer = {}
    for c in contacts:
        chain, res_name, number, ins, atom = parse_label(c["donor"])
        if res_name in CANONICAL_AA:
            polymer.setdefault(c["metal"], set()).add((res_name, number, atom))
    metal_key = {}
    for c in contacts:
        metal_key[c["metal"]] = (c["metal"].split("/")[2], tuple(sorted(polymer.get(c["metal"], ()))))
    keys = {}
    for c in contacts:
        chain, res_name, number, ins, atom = parse_label(c["donor"])
        metals = tuple(sorted({metal_key[x["metal"]] for x in contacts if x["donor"] == c["donor"]}))
        keys[c["donor"]] = ((res_name, number, atom, metals) if res_name in CANONICAL_AA
                            else (res_name, atom, metals))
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


def validate_neutron(with_tree, without_tree):
    entries = []
    for pdb_id, title in NEUTRON.items():
        with gzip.open(HERE / "data" / "neutron" / f"{pdb_id}.cif.gz", "rt") as handle:
            cif = pdbx.CIFFile.read(io.StringIO(handle.read()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            deposited = pdbx.get_structure(cif, model=1, altloc="all", extra_fields=["occupancy"])
        folder, with_result = load_run(with_tree, pdb_id)
        _, without_result = load_run(without_tree, pdb_id)
        sites = json.loads((folder / "formal_charges" / "metal_sites.json").read_text())
        contacts = sites["contacts"]
        n_with, _ = with_result.count_and_pointing(contacts)
        n_without, _ = without_result.count_and_pointing(contacts)
        keys = site_keys(contacts)
        element = {m["atom"]: m["element"] for m in sites["metals"]}
        donors = []
        for label in sorted(n_with):
            observed, occupancies = observed_hydrogens(deposited, label)
            if observed is None or label not in n_without:
                continue
            donors.append({
                "donor": label, "category": category(label), "key": repr(keys[label]),
                "metals": sorted({element[c["metal"]] for c in contacts if c["donor"] == label}),
                "rules": donor_rules(sites, label), "observed": observed,
                "occupancies": occupancies,
                "ambiguous": any(AMBIGUOUS[0] < o < AMBIGUOUS[1] for o in occupancies),
                "predicted": n_with[label], "naive": n_without[label],
            })
        entries.append({
            "pdb": pdb_id, "title": title, "resolution": neutron_resolution(cif.block),
            "metals": sorted({m["element"] for m in sites["metals"]}),
            "contacts": len(contacts), "donors": donors,
        })
        clear = [x for x in donors if not x["ambiguous"]]
        print(f"{pdb_id}: compared {len(clear)} (+{len(donors) - len(clear)} ambiguous), "
              f"with rules {sum(x['predicted'] == x['observed'] for x in clear)}, "
              f"without {sum(x['naive'] == x['observed'] for x in clear)}", flush=True)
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
            "differ_by_category": dict(Counter(category(d) for d in differ)),
            "differ_by_category_unique": dict(Counter(
                category(d) for d in {keys[d]: d for d in differ}.values())),
            "pointing_by_category": dict(Counter(category(d) for d in p_without)),
        })
        print({k: v for k, v in rows[-1].items() if not k.endswith("category")
               and not k.endswith("unique")}, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--with", dest="with_tree", required=True,
                        help="output tree of run_workflow.sh with the metal-site step")
    parser.add_argument("--without", dest="without_tree", required=True,
                        help="output tree of run_workflow.sh without it (same inputs)")
    parser.add_argument("--inputs", default=str(HERE.parents[1] / "test_structures" / "inputs"))
    args = parser.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    neutron = validate_neutron(args.with_tree, args.without_tree)
    (GEN / "neutron.json").write_text(json.dumps(neutron, indent=1))
    xray = validate_xray(args.with_tree, args.without_tree, args.inputs)
    (GEN / "validation.json").write_text(json.dumps(xray, indent=1))


if __name__ == "__main__":
    main()

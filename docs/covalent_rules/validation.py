"""
Validation of the covalent-anchor rules on the results of the whole workflow.

The validation set is part of the regression inputs (test_structures/inputs);
the script compares two output trees of test_structures/run_workflow.sh:

* ``--with``: the workflow with the covalent-anchor step (e.g.
  test_structures/after);
* ``--without``: the workflow without it, i.e. the version before the step was
  added (commit ce29a87), run on the same inputs
  (test_structures/reference/ce29a87 of make_reference_trees.sh).

1. **Neutron structures** (inputs without their H/D atoms; the deposited files
   with H/D are in ``data/neutron``). Compared are the atoms of anchored groups
   and of the partner side (atoms the partner rules L decided, heteroatoms
   bound to the partner atom): for every such atom whose residue has modelled
   H/D atoms (at least one with occupancy >= 0.65; a partially occupied
   ligand cannot show a missing D), the number of H/D positions (summed
   occupancy >= 0.65; 0.35-0.65 is ambiguous) is compared with the number of
   hydrogens of both results. Each atom is flagged *trivial* when its bonds to
   heavy atoms saturate the valence of the neutral element in both results
   (e.g. Ser OG bound to the ligand: its hydrogen count follows from the bonds,
   not from a rule decision) and *discriminating* when the two results predict
   different hydrogen counts (only such atoms can show which version is right).
2. **X-ray structures** - effect of the rules and consistency of the result:
   anchors, rules applied, atoms of anchored groups and partner residues whose
   formal charge or hydrogen count differs between the two results (net
   effect), the formal charge of the anchored residues in both results, and
   the atoms at protein-hetero bonds whose charge disagrees with their
   hydrogens and bond orders in the written result of either tree
   (the check of rule H2), warnings and Hydride warnings.
3. **Formats**: the anchors and the rejected links of the CIF and PDB runs of
   the same entry.

Results: ``generated/neutron.json``, ``generated/validation.json``. The CIF
runs (``<ID>/<ID>_cif``) are used for 1 and 2. Atoms are matched by their
original identity (chain/RES number/ATOM), which the result files keep.

Usage (from the repository root, environment of the workflow active)::

    HYDRA_CCD_PATH=... python docs/covalent_rules/validation.py --with test_structures/after --without OTHER_TREE

``HYDRA_CCD_PATH`` (the pinned CCD) lets the check of rule H2 compare the
hydrogens of aromatic ring carbons with the CCD; without it that part is skipped.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import warnings
from collections import Counter
from pathlib import Path

import sys

import numpy as np
import biotite.structure as struc
import biotite.structure.io as strucio
import biotite.structure.io.pdbx as pdbx

HERE = Path(__file__).resolve().parent
GEN = HERE / "generated"
sys.path.insert(0, str(HERE.parents[1]))

from hydra_workflow.contract import apply_struct_conn_bond_orders  # noqa: E402
from hydra_workflow.services.covalent_anchors import check_link_valences  # noqa: E402
from hydra_workflow.services.histidine_tautomers import (  # noqa: E402
    HISTIDINE_RESIDUE_NAMES,
    RING_ATOM_NAMES,
)

#: X-ray structures: one entry per anchor type (see covalent_anchor_rules.tex,
#: section Validation, for the selection).
XRAY = {
    "2QXI": "Kallikrein 7-chloromethyl ketone (His NE2, Ser OG)",
    "3I03": "Bothropstoxin-I-p-bromophenacyl bromide (His ND1)",
    "1CXP": "Myeloperoxidase (heme esters Asp OD1, Glu OE2; Met SD; Asn-glycans)",
    "6Y7A": "HaloTag7-chloroalkane ligand ester (Asp OD2)",
    "1EXP": "Cex β-1,4-glycanase 2-fluorocellobiosyl ester (Glu OE1)",
    "1C3W": "Bacteriorhodopsin (Lys-retinal Schiff base)",
    "2W8T": "Serine palmitoyltransferase (Lys-PLP Schiff base)",
    "9SYN": "TEAD4 (myristoyl-Lys amide)",
    "6H5G": "Type I dehydroquinase (Lys secondary amine)",
    "5INH": "Autotaxin-boronic acid fragment (Thr OG1-B; Asn-glycans)",
    "8AFB": "KRAS G12C-BI-0474 (Cys SG thioether)",
    "1WVF": "p-Cresol methylhydroxylase (Tyr OH-FAD 8α)",
    "3KAN": "D-dopachrome tautomerase-4-IPP (N-terminal Pro N-aryl)",
}

#: Entry of the original selection not used: the workflow fails on it in
#: MoleculeKit systemPrepare ("Unable to find residue GLU 1 A after preparation").
EXCLUDED = ("9LPV",)

#: Neutron structures with a protein-ligand covalent link (all such entries of
#: the PDB, one per protein and ligand; 4C3Q and 5GX9 repeat 4BD1 and 2ZOI).
#: The two hemithioketals of the SARS-CoV-2 main protease are both kept: the
#: flagged decision of L3 (hydroxyl) agrees with 7LB7 and disagrees with 7TDU.
NEUTRON = {
    "5A93": "Toho-1 β-lactamase-cefotaxime acyl-enzyme (Ser OG)",
    "5KSC": "Toho-1 β-lactamase-aztreonam acyl-enzyme (Ser OG)",
    "4BD1": "Toho-1 β-lactamase-boronic acid (Ser OG-B)",
    "3HGN": "Elastase-trifluoromethyl ketone hemiketal (Ser OG)",
    "2ZOI": "Photoactive yellow protein (Cys SG thioester)",
    "7TDU": "SARS-CoV-2 main protease-BBH-1 hemithioketal (Cys SG)",
    "7LB7": "SARS-CoV-2 main protease-telaprevir hemithioketal (Cys SG)",
}

#: Summed occupancies in this open interval make an H/D position ambiguous;
#: such atoms are listed but excluded from the agreement statistics.
AMBIGUOUS = (0.35, 0.65)

#: Valence of the neutral element: an atom whose bonds to heavy atoms reach it
#: carries no hydrogen whatever the rules decide (trivial atom of the neutron
#: comparison).
NEUTRAL_VALENCE = {"B": 3, "C": 4, "N": 3, "O": 2, "P": 3, "S": 2, "SE": 2}

#: Bond order counted for a bond type of biotite (coordination bonds not counted)
_BOND_ORDER = {
    struc.BondType.ANY: 1, struc.BondType.SINGLE: 1, struc.BondType.DOUBLE: 2,
    struc.BondType.TRIPLE: 3, struc.BondType.QUADRUPLE: 4,
    struc.BondType.AROMATIC_SINGLE: 1, struc.BondType.AROMATIC_DOUBLE: 2,
    struc.BondType.AROMATIC_TRIPLE: 3, struc.BondType.AROMATIC: 1,
    struc.BondType.COORDINATION: 0,
}


#: Bonds of the His ring; the written mmCIF gives all five as AROM (one HIS
#: component for every tautomer), biotite reads them as BondType.AROMATIC.
_HIS_RING_BONDS = (("CG", "ND1"), ("CG", "CD2"), ("ND1", "CE1"), ("CD2", "NE2"), ("CE1", "NE2"))


def kekulize_histidines(atoms):
    """Give every His ring with AROMATIC bonds a Kekulé form from its written
    charges and atoms (in place): CG=CD2, CE1=N on the ring N with formal
    charge +1, else on the ring N with no H and no non-ring heavy neighbour,
    all other ring bonds single. A ring where this picks no single N stays as
    it is. The check of rule H2 counts an AROMATIC bond as order 1, so a
    substituted imidazolium N would otherwise look one bond short."""
    bonds = atoms.bonds
    if bonds is None:
        return
    charges = np.rint(np.asarray(atoms.charge, dtype=float)).astype(int)
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    for start, stop in zip(starts[:-1], starts[1:]):
        if str(atoms.res_name[start]) not in HISTIDINE_RESIDUE_NAMES:
            continue
        names = {str(atoms.atom_name[i]): int(i) for i in range(start, stop)}
        if any(n not in names for n in RING_ATOM_NAMES):
            continue
        ring = {names[n] for n in RING_ATOM_NAMES}
        ring_bond_types = []
        for a, b in _HIS_RING_BONDS:
            neighbours, bond_types = bonds.get_bonds(names[a])
            ring_bond_types += [t for j, t in zip(neighbours, bond_types) if j == names[b]]
        if len(ring_bond_types) != len(_HIS_RING_BONDS) or struc.BondType.AROMATIC not in ring_bond_types:
            continue
        imine_n = [n for n in ("ND1", "NE2") if charges[names[n]] == 1]
        if not imine_n:
            # no H and no non-ring heavy neighbour: bound only to the ring
            imine_n = [n for n in ("ND1", "NE2")
                       if all(int(j) in ring for j in bonds.get_bonds(names[n])[0])]
        if len(imine_n) != 1:
            continue
        for a, b in _HIS_RING_BONDS:
            double = (a, b) == ("CG", "CD2") or {a, b} == {"CE1", imine_n[0]}
            bonds.add_bond(names[a], names[b], struc.BondType.AROMATIC_DOUBLE if double
                           else struc.BondType.AROMATIC_SINGLE)


def parse_label(label):
    """chain/RES number[ins]/ATOM (covalent_anchors.json) -> (chain, res_name, number, ins, atom)"""
    chain, residue, atom = label.split("/")
    res_name, rest = residue.split(" ")
    digits = rest[0] + "".join(c for c in rest[1:len(rest) - len(rest[1:].lstrip("0123456789"))])
    return chain, res_name, int(digits), rest[len(digits):], atom


def residue_label(label):
    return label.rsplit("/", 1)[0]


def category(label):
    """Anchor type of a protein atom label."""
    chain, res_name, number, ins_code, atom = parse_label(label)
    if res_name == "HIS" and atom in ("ND1", "NE2"):
        return "His N"
    if res_name == "LYS" and atom == "NZ":
        return "Lys NZ"
    if atom == "N":
        return "N-terminal N"
    if (res_name in ("ASP", "GLU") and atom.startswith("O") and atom != "O") or atom in ("O", "OXT"):
        return "carboxyl O"
    if res_name == "MET" and atom == "SD":
        return "Met SD"
    if res_name == "CYS" and atom == "SG":
        return "Cys SG"
    if (res_name, atom) in (("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")):
        return "Ser/Thr/Tyr O"
    if (res_name, atom) in (("ASN", "ND2"), ("GLN", "NE2"), ("TRP", "NE1")):
        return "Asn/Gln/Trp N"
    return "other"


class Result:
    """MAIN_RESULT of one run, atoms addressable by their label."""

    def __init__(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if str(path).endswith(".cif"):
                block = pdbx.CIFFile.read(str(path)).block
                atoms = pdbx.get_structure(block, model=1, include_bonds=True, extra_fields=["charge"])
                apply_struct_conn_bond_orders(block, atoms)  # biotite ignores pdbx_value_order
                kekulize_histidines(atoms)  # the His ring is written as AROM
            else:
                atoms = strucio.load_structure(str(path), model=1, extra_fields=["charge"])
        if isinstance(atoms, struc.AtomArrayStack):
            atoms = atoms[0]
        self.atoms = atoms
        self.index = {}
        for i in range(atoms.array_length()):
            ins = str(atoms.ins_code[i]).strip()
            label = f"{atoms.chain_id[i]}/{atoms.res_name[i]} {atoms.res_id[i]}{ins}/{atoms.atom_name[i]}"
            self.index.setdefault(label, i)
        self.cells = struc.CellList(atoms, cell_size=2.0, selection=atoms.element == "H")

    def hydrogens(self, label):
        """Number of hydrogens of the residue within bonding distance of the atom (None if absent)"""
        d = self.index.get(label)
        if d is None:
            return None
        cutoff = 1.45 if str(self.atoms.element[d]).upper() in ("S", "SE") else 1.25
        same = ((self.atoms.chain_id == self.atoms.chain_id[d])
                & (self.atoms.res_id == self.atoms.res_id[d]))
        return sum(1 for h in self.cells.get_atoms(self.atoms.coord[d], cutoff) if same[h])

    def charge(self, label):
        """Formal charge of an atom (None if absent)"""
        d = self.index.get(label)
        return None if d is None else int(np.rint(self.atoms.charge[d]))

    def label(self, i):
        ins = str(self.atoms.ins_code[i]).strip()
        return (f"{self.atoms.chain_id[i]}/{self.atoms.res_name[i]} {self.atoms.res_id[i]}{ins}/"
                f"{self.atoms.atom_name[i]}")

    def residue_labels(self, residue):
        """Labels of all heavy atoms of a residue (chain/RES number)"""
        prefix = residue + "/"
        return [label for label, i in self.index.items()
                if label.startswith(prefix) and str(self.atoms.element[i]).upper() not in ("H", "D")]

    def bonded_heteroatoms(self, label):
        """Labels of the O, N, S, B atoms bound to an atom (needs bonds)"""
        d = self.index.get(label)
        if d is None or self.atoms.bonds is None:
            return []
        neighbours, _ = self.atoms.bonds.get_bonds(d)
        return [self.label(j) for j in neighbours
                if str(self.atoms.element[j]).upper() in ("O", "N", "S", "B")]

    def heavy_bond_order(self, label):
        """Sum of the orders of the bonds of an atom to heavy atoms (None if
        absent or without bonds)"""
        d = self.index.get(label)
        if d is None or self.atoms.bonds is None:
            return None
        neighbours, types = self.atoms.bonds.get_bonds(d)
        return sum(_BOND_ORDER[struc.BondType(int(t))] for j, t in zip(neighbours, types)
                   if str(self.atoms.element[j]).upper() not in ("H", "D"))

    def saturated(self, label):
        """Whether the bonds to heavy atoms reach the valence of the neutral
        element (None if unknown)"""
        d = self.index.get(label)
        order = self.heavy_bond_order(label)
        valence = None if d is None else NEUTRAL_VALENCE.get(str(self.atoms.element[d]).upper())
        return None if order is None or valence is None else order >= valence

    def valence_errors(self):
        """Labels of atoms at protein-hetero bonds whose charge disagrees with
        their hydrogens and bond orders (check of rule H2), None without bonds"""
        if self.atoms.bonds is None:
            return None
        ccd_path = os.environ.get("HYDRA_CCD_PATH")
        return sorted({self.label(w.atom) for w in check_link_valences(self.atoms, ccd_path=ccd_path)})

    def residue_charge(self, label):
        """Sum of the formal charges of the residue of an atom (None if absent)"""
        d = self.index.get(label)
        if d is None:
            return None
        atoms = self.atoms
        same = ((atoms.chain_id == atoms.chain_id[d]) & (atoms.res_id == atoms.res_id[d])
                & (atoms.ins_code == atoms.ins_code[d]))
        return int(np.rint(atoms.charge[same]).sum())


def run_dir(tree, pdb_id):
    folder = Path(tree) / pdb_id / f"{pdb_id}_cif"
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return folder


def load_run(tree, pdb_id):
    folder = run_dir(tree, pdb_id)
    result = next((folder / "main_results").glob("MAIN_RESULT.*"))
    return folder, Result(result)


def group_atoms(audit):
    """Labels of the protein atoms of anchored groups (anchors and atoms the P rules considered)"""
    labels = {a["atom"] for a in audit["anchors"]}
    labels |= {a["atom"] for a in audit["applications"] if a["rule"].startswith("P")}
    return sorted(labels)


def partner_atoms(audit, result):
    """Labels of the partner side: partner atoms, atoms the L rules decided,
    atoms of bond changes and heteroatoms bound to a partner atom"""
    labels = {a["partner"] for a in audit["anchors"]}
    labels |= {a["atom"] for a in audit["applications"] if a["rule"].startswith("L")}
    labels |= {atom for change in audit.get("bond_changes", []) for atom in change["atoms"]}
    for partner in {a["partner"] for a in audit["anchors"]}:
        labels.update(result.bonded_heteroatoms(partner))
    protein = set(group_atoms(audit))
    return sorted(labels - protein)


def _rule_key(rule):
    return ("DPLMH".index(rule[0]) if rule[0] in "DPLMH" else 9, int(rule[1:]))


def atom_rules(audit, label):
    rules = {a["rule"] for a in audit["applications"] if a["atom"] == label}
    rules |= {c["rule"] for c in audit.get("bond_changes", []) if label in c["atoms"]}
    return sorted(rules, key=_rule_key)


def unique_key(label):
    """Chain-independent key (copies of one site in several chains coincide)"""
    chain, res_name, number, ins, atom = parse_label(label)
    return (res_name, number, ins, atom)


def h2_warnings(folder):
    log = json.loads((folder / "analysis" / "run_log.json").read_text())
    return [e for e in log.get("events", [])
            if str(e.get("message", "")).startswith("Covalent link, rule H2")]


def hydride_warnings_on(folder, labels):
    """Hydride warnings of the final step (manifest of the run) on the given atoms"""
    manifest = folder.parent / f"{folder.name}.result.json"
    if not manifest.exists():
        return []
    entries = json.loads(manifest.read_text()).get("hydride_warnings", [])
    wanted = {parse_label(label)[0:5] for label in labels}
    out = []
    for e in entries:
        if e.get("stage") != "final":
            continue
        key = (e.get("chain_id"), e.get("residue_name"), e.get("residue_number"),
               e.get("insertion_code") or "", e.get("atom_name"))
        if key in wanted:
            out.append(e)
    return out


def xray_resolution(block):
    for category_name, key in (("refine", "ls_d_res_high"), ("reflns", "d_resolution_high")):
        if category_name in block and key in block[category_name]:
            try:
                return float(block[category_name][key].as_array()[0])
            except ValueError:
                pass
    return None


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


def observed_hydrogens(deposited, label):
    """H/D positions modelled on an atom of the deposited neutron structure
    (None if its residue has no H/D or none with occupancy >= 0.65): positions
    with summed occupancy >= 0.65 and the summed occupancy of every position
    within 1.2 A (S, Se: 1.45 A)."""
    chain, res_name, number, ins, atom = parse_label(label)
    sel = ((deposited.chain_id == chain) & (deposited.res_id == number)
           & (np.char.strip(deposited.ins_code.astype(str)) == ins))
    residue = deposited[sel]
    target = residue[residue.atom_name == atom]
    hd = residue[np.isin(np.char.upper(residue.element.astype(str)), ["H", "D"])]
    if len(hd) == 0 or len(target) == 0:
        return None, []
    if float(np.max(hd.occupancy)) < AMBIGUOUS[1]:
        # partially occupied residue (e.g. a ligand at half occupancy): a missing
        # D cannot be told from an unmodelled one
        return None, []
    cutoff = 1.45 if str(target.element[0]).upper() in ("S", "SE") else 1.2
    near = hd[np.linalg.norm(hd.coord - target.coord[0], axis=1) <= cutoff]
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
        audit = json.loads((folder / "formal_charges" / "covalent_anchors.json").read_text())
        atoms = []
        sides = [("protein", label) for label in group_atoms(audit)]
        sides += [("partner", label) for label in partner_atoms(audit, with_result)]
        for side, label in sides:
            observed, occupancies = observed_hydrogens(deposited, label)
            predicted, naive = with_result.hydrogens(label), without_result.hydrogens(label)
            if observed is None or predicted is None or naive is None:
                continue
            saturated = (with_result.saturated(label), without_result.saturated(label))
            atoms.append({
                "atom": label, "side": side,
                "category": category(label) if side == "protein" else "partner",
                "rules": atom_rules(audit, label),
                "observed": observed, "occupancies": occupancies,
                "ambiguous": any(AMBIGUOUS[0] < o < AMBIGUOUS[1] for o in occupancies),
                "predicted": predicted, "naive": naive,
                "trivial": all(saturated), "discriminating": predicted != naive,
                "charge_with": with_result.charge(label), "charge_without": without_result.charge(label),
            })
        entries.append({
            "pdb": pdb_id, "title": title, "resolution": neutron_resolution(cif.block),
            "anchors": len(audit["anchors"]), "atoms": atoms,
            "valence_errors_with": with_result.valence_errors(),
            "valence_errors_without": without_result.valence_errors(),
        })
        clear = [x for x in atoms if not x["ambiguous"]]
        print(f"{pdb_id}: compared {len(clear)} (+{len(atoms) - len(clear)} ambiguous), "
              f"with rules {sum(x['predicted'] == x['observed'] for x in clear)}, "
              f"without {sum(x['naive'] == x['observed'] for x in clear)}; "
              f"trivial {sum(x['trivial'] for x in clear)}, "
              f"discriminating {sum(x['discriminating'] for x in clear)}", flush=True)
    return entries


def validate_xray(with_tree, without_tree, inputs):
    rows = []
    for pdb_id, title in XRAY.items():
        folder, with_result = load_run(with_tree, pdb_id)
        _, without_result = load_run(without_tree, pdb_id)
        audit = json.loads((folder / "formal_charges" / "covalent_anchors.json").read_text())
        protein = group_atoms(audit)
        partner_residues = sorted({residue_label(a["partner"]) for a in audit["anchors"]})
        partner = sorted({label for r in partner_residues for label in with_result.residue_labels(r)})
        labels = sorted(set(protein) | set(partner))
        anchors = [a["atom"] for a in audit["anchors"]]
        charge_changes = [x for x in labels
                          if with_result.charge(x) is not None and without_result.charge(x) is not None
                          and with_result.charge(x) != without_result.charge(x)]
        differ = [x for x in labels
                  if with_result.hydrogens(x) is not None
                  and without_result.hydrogens(x) is not None
                  and with_result.hydrogens(x) != without_result.hydrogens(x)]
        residues = sorted({residue_label(x) for x in anchors})
        residue_charges = [{
            "residue": r,
            "with": with_result.residue_charge(r + "/CA"),
            "without": without_result.residue_charge(r + "/CA"),
        } for r in residues]
        partner_charges = [{
            "residue": r,
            "with": with_result.residue_charge(with_result.residue_labels(r)[0]),
            "without": without_result.residue_charge(with_result.residue_labels(r)[0]),
        } for r in partner_residues if with_result.residue_labels(r)]
        rules = {a["rule"] for a in audit["applications"]} | {c["rule"] for c in audit.get("bond_changes", [])}
        valence_with, valence_without = with_result.valence_errors(), without_result.valence_errors()
        block = pdbx.CIFFile.read(str(Path(inputs) / pdb_id / f"{pdb_id}.cif")).block
        rows.append({
            "pdb": pdb_id, "title": title, "resolution": xray_resolution(block),
            "anchors": len(anchors), "anchors_unique": len({unique_key(a) for a in anchors}),
            "anchor_types": sorted({category(a) for a in anchors}),
            "partners": sorted({a["partner"].split("/")[1].split(" ")[0] for a in audit["anchors"]}),
            "bond_changes": [{"rule": c["rule"], "atoms": c["atoms"], "new_order": c["new_order"]}
                             for c in audit.get("bond_changes", [])],
            "charge_changes": len(charge_changes),
            "charge_changes_unique": len({unique_key(x) for x in charge_changes}),
            "charge_changes_atoms": charge_changes,
            "rules": sorted(rules, key=_rule_key),
            "histidines": audit.get("histidines", []),
            "hydrogens_differ": len(differ),
            "hydrogens_differ_unique": len({unique_key(x) for x in differ}),
            "residue_charges": residue_charges,
            "residue_charge_changes": sum(1 for r in residue_charges if r["with"] != r["without"]),
            "partner_charges": partner_charges,
            "valence_errors_with": valence_with,
            "valence_errors_without": valence_without,
            "warnings": len(audit["warnings"]),
            "h2_warnings": len(h2_warnings(folder)),
            "hydride_warnings_with": len(hydride_warnings_on(folder, labels)),
            "hydride_warnings_without": len(hydride_warnings_on(run_dir(without_tree, pdb_id), labels)),
            "differ_by_category": dict(Counter(category(x) if x in protein else "partner" for x in differ)),
        })
        print({k: v for k, v in rows[-1].items()
               if k not in ("residue_charges", "histidines", "differ_by_category", "partner_charges",
                            "charge_changes_atoms", "bond_changes", "valence_errors_with",
                            "valence_errors_without")}, flush=True)
    return rows


def validate_formats(with_tree):
    """Anchors and rejected links of the CIF and the PDB run of each entry with
    both; "removed": rejected links that are contacts of a residue overlapping
    the protein (removed from the bond list, rules D1, H1)."""
    rows = []
    for pdb_id in list(XRAY) + list(NEUTRON):
        folders = {fmt: Path(with_tree) / pdb_id / f"{pdb_id}_{fmt}" for fmt in ("cif", "pdb")}
        if not all(f.is_dir() for f in folders.values()):
            continue
        audits = {}
        for fmt, folder in folders.items():
            path = folder / "formal_charges" / "covalent_anchors.json"
            audits[fmt] = json.loads(path.read_text()) if path.exists() else {"anchors": [], "rejected_links": []}
        anchors = {fmt: sorted((a["atom"], a["partner"]) for a in audit["anchors"])
                   for fmt, audit in audits.items()}
        rows.append({
            "pdb": pdb_id,
            "anchors_cif": len(anchors["cif"]), "anchors_pdb": len(anchors["pdb"]),
            "same_anchors": anchors["cif"] == anchors["pdb"],
            "rejected_cif": len(audits["cif"].get("rejected_links", [])),
            "rejected_pdb": len(audits["pdb"].get("rejected_links", [])),
            "removed_cif": sum(1 for r in audits["cif"].get("rejected_links", []) if r.get("overlap")),
            "removed_pdb": sum(1 for r in audits["pdb"].get("rejected_links", []) if r.get("overlap")),
        })
        print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--with", dest="with_tree", required=True,
                        help="output tree of run_workflow.sh with the covalent-anchor step")
    parser.add_argument("--without", dest="without_tree", required=True,
                        help="output tree of run_workflow.sh without it (same inputs)")
    parser.add_argument("--inputs", default=str(HERE.parents[1] / "test_structures" / "inputs"))
    args = parser.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    neutron = validate_neutron(args.with_tree, args.without_tree)
    (GEN / "neutron.json").write_text(json.dumps(neutron, indent=1))
    xray = validate_xray(args.with_tree, args.without_tree, args.inputs)
    (GEN / "validation.json").write_text(json.dumps(xray, indent=1))
    formats = validate_formats(args.with_tree)
    (GEN / "formats.json").write_text(json.dumps(formats, indent=1))


if __name__ == "__main__":
    main()

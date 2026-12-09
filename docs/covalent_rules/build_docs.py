"""
Build ``docs/covalent_rules/covalent_anchor_rules.pdf``.

All tables (rules, thresholds, pKa values, anchor atoms, validation,
sensitivity, extended validation, bibliographies) are generated from
hydra_workflow.services.covalent_anchors and from the validation results
(generated/*.json, written by validation.py, sensitivity.py and
extended_validation.py; data/extended/selection.json of select_extended.py),
so the document always describes exactly what the code does.

Usage (from the repository root, environment of the workflow active)::

    python docs/covalent_rules/build_docs.py [--tectonic PATH] [--tex-only]

Compiling needs the ``tectonic`` LaTeX engine (not a Python package, e.g.
conda-forge) on PATH or given with ``--tectonic``; without it (or with
``--tex-only``) only the generated .tex files are written. The workflow
itself does not need it.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parents[1]
GEN = DOCS / "generated"
sys.path.insert(0, str(ROOT))

import tomllib  # noqa: E402

from hydra_workflow.services.covalent_anchors import REFERENCES, RULES  # noqa: E402
from hydra_workflow.services.covalent_anchors.data import (  # noqa: E402
    ADDUCT_PKA,
    ADDUCT_PKA_RANGE,
    CARBONYL_MAX_DISTANCE,
    CARBOXYL_GROUPS,
    COVALENT_RADII,
    EWG_MIN_HALOGENS,
    GROUP_PKA,
    HBOND_MAX_ANGLE,
    HBOND_MAX_DISTANCE,
    HIS_SUBSTITUENT_PKA,
    HYDROXYL_ANGLE,
    IMINE_MAX_DISTANCE,
    LINK_LENGTH_TOLERANCE,
    NEUTRAL_ANCHORS,
    NO_HYDROGEN_ANCHORS,
    OXYANION_MIN_DONORS,
    PROPKA_MODEL_PKA,
    PYRAMIDAL_MIN_HEIGHT,
    RING_MAX_PLANE_DEVIATION,
    SULFONIUM_ANCHORS,
    TRIPLE_BOND_RADII,
)
from hydra_workflow.services.covalent_anchors.rules import CATEGORIES  # noqa: E402
from hydra_workflow.services.metal_protonation.core import CANONICAL_AA as AMINO_ACIDS  # noqa: E402
from validation import NEUTRON, XRAY  # noqa: E402

WORKFLOW_VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

ORIGIN = {"literature": "L", "tool": "T", "derived": "D"}
EXTENDED_DATA = DOCS / "data" / "extended"
SELECTION = (json.loads((EXTENDED_DATA / "selection.json").read_text())
             if (EXTENDED_DATA / "selection.json").exists() else {"entries": [], "literature_l3": []})
EXPECTATIONS = (json.loads((EXTENDED_DATA / "expectations.json").read_text())
                if (EXTENDED_DATA / "expectations.json").exists() else None)
EXTENDED = {e["pdb"] for e in SELECTION["entries"]} | set(SELECTION["literature_l3"])
STRUCTURES = {pdb: record for pdb, record in
              json.loads((DOCS / "data" / "structure_references.json").read_text()).items()
              if pdb in NEUTRON or pdb in XRAY or pdb in EXTENDED}
GREEK = {"α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "δ": r"$\delta$",
         "ε": r"$\varepsilon$", "κ": r"$\kappa$", "μ": r"$\mu$", "π": r"$\pi$",
         "τ": r"$\tau$", "σ": r"$\sigma$", "ω": r"$\omega$", "Δ": r"$\Delta$"}


# --------------------------------------------------------------------------
# Text conversion
# --------------------------------------------------------------------------
def tex(text: str) -> str:
    """Convert plain rule text to LaTeX."""
    s = str(text).replace("\u212b", "Å")  # Angstrom sign (Crossref titles) -> letter A with ring
    s = s.replace("C#N", "C@TRIPLEN@").replace("C#C", "C@TRIPLEC@")
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    s = s.replace("$", r"\$")
    s = s.replace("<=", "@LE@").replace(">=", "@GE@").replace("->", "@TO@")
    s = s.replace("<", "@LT@").replace(">", "@GT@")
    s = re.sub(r"(\d)-A\b", r"\1-Å", s)
    s = re.sub(r"(\d) A\b", r"\1~Å", s)
    s = re.sub(r"\bA\b(?= resolution)", "Å", s)
    s = re.sub(r"(\d) ?deg\b", r"\1°", s)
    s = s.replace("pKa", r"p$K_\mathrm{a}$").replace("Kekule", "Kekulé")
    s = re.sub(r"\bH2O\b", r"H$_2$O", s)
    s = re.sub(r"\bNH2\b", r"NH$_2$", s)
    s = s.replace(" - (", " $-$ (").replace(" - valence", " $-$ valence")
    s = re.sub(r"(?<![\w.)])-(\d+(?:\.\d+)?)\b", r"$-\1$", s)
    s = re.sub(r"(?<![\w.)])\+(\d)\b", r"$+\1$", s)
    s = (s.replace("@LE@", r"$\le$").replace("@GE@", r"$\ge$")
         .replace("@TO@", r"$\rightarrow$").replace("@LT@", r"$<$")
         .replace("@GT@", r"$>$"))
    for letter, macro in GREEK.items():
        s = s.replace(letter, macro)
    return s.replace("@TRIPLEN@", r"$\equiv$N").replace("@TRIPLEC@", r"$\equiv$C")


# --------------------------------------------------------------------------
# Bibliographies
# --------------------------------------------------------------------------
def _sort_key(key):
    ref = REFERENCES[key]
    return (ref.authors.split()[0].lower(), ref.year, key)


BIB_ORDER = sorted(REFERENCES, key=_sort_key)
BIB_NUM = {key: i + 1 for i, key in enumerate(BIB_ORDER)}
STRUCT_ORDER = sorted(STRUCTURES, key=lambda p: (STRUCTURES[p]["authors"].split()[0].lower(),
                                                  STRUCTURES[p]["year"], p))
STRUCT_NUM = {}
for _pdb in STRUCT_ORDER:
    _doi = STRUCTURES[_pdb]["doi"].lower()
    _previous = [p for p in STRUCT_NUM if _doi and STRUCTURES[p]["doi"].lower() == _doi]
    STRUCT_NUM[_pdb] = STRUCT_NUM[_previous[0]] if _previous else len(set(STRUCT_NUM.values())) + 1


def cite(keys) -> str:
    if not keys:
        return "--"
    nums = sorted(BIB_NUM[k] for k in keys)
    return "[" + ", ".join(str(n) for n in nums) + "]"


def scite(pdb: str) -> str:
    return f"[S{STRUCT_NUM[pdb]}]" if pdb in STRUCT_NUM else ""


def _entry(authors, year, title, source, volume, pages, doi, url=""):
    # a record without a year is an unpublished one ("To be published")
    entry = (f"{tex(authors)} ({year}). " if year else f"{tex(authors)}. ")
    entry += f"{tex(title)}. \\textit{{{tex(source)}}}"
    if volume:
        entry += f" \\textbf{{{volume}}}"
    if pages:
        entry += ("," if volume else "") + " " + str(pages).replace("-", "--")
    entry += "."
    if doi:
        entry += f" \\href{{https://doi.org/{doi}}}{{\\nolinkurl{{doi:{doi}}}}}"
    if url:
        entry += f" \\url{{{url}}}"
    return entry


def bibliography() -> str:
    lines = [r"\begin{enumerate}[label={[\arabic*]}, leftmargin=2.4em, itemsep=1pt]"]
    for key in BIB_ORDER:
        ref = REFERENCES[key]
        lines.append(r"\item " + _entry(ref.authors, ref.year, ref.title, ref.source,
                                        ref.volume, ref.pages, ref.doi, ref.url))
    lines.append(r"\end{enumerate}")
    return "\n".join(lines)


def structure_bibliography() -> str:
    if not STRUCT_ORDER:
        return r"\emph{No structures.}"
    lines = [r"\begin{enumerate}[label={[S\arabic*]}, leftmargin=2.8em, itemsep=1pt]"]
    done = set()
    for pdb in STRUCT_ORDER:
        n = STRUCT_NUM[pdb]
        if n in done:
            continue
        done.add(n)
        r = STRUCTURES[pdb]
        ids = ", ".join(p for p in STRUCT_ORDER if STRUCT_NUM[p] == n)
        lines.append(r"\item " + _entry(r["authors"], r["year"], r["title"], r["source"],
                                        r["volume"], r["pages"], r["doi"])
                     + f" PDB {ids}.")
    lines.append(r"\end{enumerate}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Rule tables
# --------------------------------------------------------------------------
CAPTIONS = {
    "D": "Detection of covalent anchors",
    "P": "Rules for protein anchor atoms",
    "L": "Rules for partner atoms of the hetero residue",
    "M": "Interaction with the metal-site rules",
    "H": "Covalent links in the hydrogen step of the workflow",
}
RL = r">{\raggedright\arraybackslash}"


def rules_table(category: str) -> str:
    rows = []
    ids = [r.id for r in RULES.values() if r.category == category]
    for rule in RULES.values():
        if rule.category != category:
            continue
        rows.append(
            rf"\textbf{{{rule.id}}} & \textbf{{{tex(rule.title)}}}\newline"
            rf"\textit{{If:}} {tex(rule.condition)}\newline"
            rf"\textit{{Then:}} {tex(rule.action)} & "
            rf"{tex(rule.rationale)} & {cite(rule.references)}\newline "
            rf"\textsf{{{ORIGIN[rule.origin]}}} \\ \midrule")
    rows[-1] = rows[-1].replace(r"\midrule", "")
    span = ids[0] if len(ids) == 1 else f"{ids[0]}--{ids[-1]}"
    head = (rf"\begin{{longtable}}{{@{{}}{RL}p{{0.75cm}}{RL}p{{7.4cm}}{RL}p{{5.9cm}}{RL}p{{1.65cm}}@{{}}}}" "\n"
            rf"\caption{{{CAPTIONS[category]} (rule{'' if len(ids) == 1 else 's'} {span}).}}\label{{tab:rules{category}}}\\" "\n"
            r"\toprule ID & Condition and action & Rationale & Source \\ \midrule"
            "\n\\endfirsthead\n"
            r"\toprule ID & Condition and action & Rationale & Source \\ \midrule"
            "\n\\endhead\n\\bottomrule\n\\endfoot\n")
    return head + "\n".join(rows) + "\n\\end{longtable}\n"


# --------------------------------------------------------------------------
# Data tables
# --------------------------------------------------------------------------
def anchor_table() -> str:
    """Anchor atoms of canonical amino acids and the rule that decides them."""
    def names(pairs):
        return ", ".join(f"{r.capitalize()} {a}" for r, a in sorted(pairs))

    carboxyl = ", ".join(f"{r.capitalize()} {'/'.join(p)}" for r, p in sorted(CARBOXYL_GROUPS.items()))
    rows = [
        ("His ND1, NE2", "P1--P3", "imidazolium: ND1 $+1$ / NE2 0; neutral: ND1 0 / NE2 0 (NE2 "
                                   "substituted) or ND1 $+1$ / NE2 $-1$ (ND1 substituted)"),
        ("Lys NZ, N-terminal N", "P4--P6", "acyl: 0; alkyl/aryl: $+1$ below the p$K_\\mathrm{a}$, "
                                           "quaternary $+1$; imine: $+1$ with C=N"),
        ("NZ of a modified lysine doubly bonded to a carbon of its residue (e.g. LLP)", "P6",
         "$+1$ (protonated Schiff base), as Lys NZ bound to an imine carbon"),
        ("Hydroxyl O ortho to the imine carbon of a Schiff base on a pyridine ring (pyridoxal "
         "phosphate)", "P6", "$-1$ (phenolate of the ketoenamine form)"),
        (f"{carboxyl}, C-terminal O/OXT", "P7", "no H; bound O $+1$ / free O $-1$ if the bound O "
                                                "carries the CCD double bond, else 0 / 0"),
        (names(SULFONIUM_ANCHORS), "P8", "$+1$ (sulfonium, no hydrogen)"),
        (names(NO_HYDROGEN_ANCHORS), "P8", "0 (no hydrogen)"),
        (names(NEUTRAL_ANCHORS), "P9", "unchanged"),
        ("any other protein atom", "D1", "not an anchor, reported"),
        ("Partner C of C=O, C=N, C$\\equiv$N", "L1", "order of that bond lowered by one (adduct)"),
        ("Partner C of an activated C=C, C$\\equiv$C", "L2", "order of that bond lowered by one"),
        ("O of a tetrahedral adduct", "L3", "$-1$ (oxyanion) or 0 (hydroxyl); hemithioketal: 0, flagged"),
        ("Partner B with four bonds", "L4", "$-1$ (boronate)"),
        ("Partner C of a carboxyl group whose CCD carbonyl O is missing", "L5",
         "remaining O: C=O, 0 (acyl group)"),
    ]
    lines = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{5.2cm}l>{\raggedright\arraybackslash}p{7.4cm}@{}}",
             r"\toprule Anchor atom & Rules & Formal charge \\ \midrule"]
    lines += [rf"{a} & {b} & {c} \\" for a, b, c in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def threshold_table() -> str:
    rows = [
        ("Link length minus the sum of the single-bond covalent radii", f"$\\le {LINK_LENGTH_TOLERANCE:.2f}$~Å", "D1"),
        ("Link length minus the sum of the triple-bond covalent radii", "$\\ge 0$", "D1"),
        ("Carbonyl O of the partner carbon (no CCD entry)", f"$\\le {CARBONYL_MAX_DISTANCE:.1f}$~Å", "D2"),
        ("Aryl ring atoms from their plane (no CCD entry)", f"$\\le {RING_MAX_PLANE_DEVIATION:.2f}$~Å", "D2"),
        ("Imine N--C bond (no CCD entry)", f"$\\le {IMINE_MAX_DISTANCE:.2f}$~Å", "D2"),
        ("Tetrahedral partner carbon from the plane of its neighbours", f"$\\ge {PYRAMIDAL_MIN_HEIGHT:.2f}$~Å", "L1"),
        ("Hydrogen bond N$\\cdots$O, O$\\cdots$O", f"$\\le {HBOND_MAX_DISTANCE:.1f}$~Å", "P2, L3"),
        ("Angle between the N--H direction and N$\\rightarrow$O", f"$\\le {HBOND_MAX_ANGLE:.0f}$°", "P2, L3"),
        ("C--O$\\cdots$O angle of a hydroxyl donor",
         f"${HYDROXYL_ANGLE:.1f} \\pm {HBOND_MAX_ANGLE:.0f}$°", "L3"),
        ("Halogens of a fluoroalkyl substituent", f"$\\ge {EWG_MIN_HALOGENS}$", "L3"),
        ("N--H or O--H donors of an oxyanion", f"$\\ge {OXYANION_MIN_DONORS}$", "L3"),
        ("Measured p$K_\\mathrm{a}$ range of chloromethyl ketone adducts (decisions inside it "
         "are flagged)", f"{ADDUCT_PKA_RANGE[0]:.2f}--{ADDUCT_PKA_RANGE[1]:.1f}", "L3"),
    ]
    lines = [r"\begin{tabular}{@{}lll@{}}", r"\toprule Quantity & Value & Rule \\ \midrule"]
    lines += [rf"{a} & {b} & {c} \\" for a, b, c in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def radii_table() -> str:
    """Single- and triple-bond covalent radii of the link-length limits (D1)."""
    elements = sorted(set(COVALENT_RADII) | set(TRIPLE_BOND_RADII),
                      key=lambda e: list(COVALENT_RADII).index(e) if e in COVALENT_RADII else 99)
    head = " & ".join(e.capitalize() for e in elements)
    single = " & ".join(f"{COVALENT_RADII[e]:.2f}" for e in elements)
    triple = " & ".join(f"{TRIPLE_BOND_RADII[e]:.2f}" for e in elements)
    return "\n".join([
        r"\begin{tabular}{@{}l" + "c" * len(elements) + r"@{}}",
        rf"\toprule Radius (Å) & {head} \\ \midrule",
        rf"Single bond~{cite(('cordero2008',))} & {single} \\",
        rf"Triple bond~{cite(('pyykko2005',))} & {triple} \\",
        r"\bottomrule", r"\end{tabular}"])


_PKA_NAMES = {
    "acyl": ("Imidazolium of an acyl-substituted His (N-acetylimidazole)", "P3"),
    "electron_withdrawing": ("Imidazolium of a carbonylmethyl- or aryl-substituted His "
                             "(alkylated His of a denatured enzyme)", "P3"),
    "arylmethyl": ("Imidazolium of an arylmethyl-substituted His (8α-N-imidazolylriboflavin)", "P3"),
    "alkyl_ND1": ("Imidazolium of a His with an alkyl group on ND1 (1-methylhistidine)", "P3"),
    "alkyl_NE2": ("Imidazolium of a His with an alkyl group on NE2 (3-methylhistidine)", "P3"),
    "arylammonium": ("Anilinium (amine N bound to an aryl carbon)", "P5"),
    "fluoroalkyl": ("Adduct hydroxyl in the oxyanion hole, fluoroalkyl (trifluoromethyl ketone)", "L3"),
    "aldehyde": ("Adduct hydroxyl in the oxyanion hole, next to an aldehyde carbon (glyoxal)", "L3"),
    "other": ("Adduct hydroxyl in the oxyanion hole, other (chloromethyl ketone)", "L3"),
}
_MODEL_NAMES = {"HIS": "His", "LYS": "Lys", "N+": "N-terminus"}


def pka_table() -> str:
    lines = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{10.4cm}ccc@{}}",
             r"\toprule Acid & p$K_\mathrm{a}$ & Source & Rule \\ \midrule"]
    acids = (list(HIS_SUBSTITUENT_PKA.items())
             + [(k, v) for k, v in GROUP_PKA.items() if k != "alkylated_histidine"]
             + list(ADDUCT_PKA.items()))
    for key, (value, source) in acids:
        name, rule = _PKA_NAMES.get(key, (key, ""))
        lines.append(rf"{tex(name)} & ${value:.1f}$ & {cite((source,))} & {rule} \\")
    for key, value in PROPKA_MODEL_PKA.items():
        rule = "P3" if key == "HIS" else "P5"
        lines.append(rf"Model p$K_\mathrm{{a}}$ of the free residue (PROPKA), {_MODEL_NAMES[key]} & "
                     rf"${value:.1f}$ & {cite(('olsson2011',))} & {rule} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Validation tables
# --------------------------------------------------------------------------
def _res(value):
    return "--" if value is None else f"{value:.2f}"


def xray_tables(rows):
    lines = [r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{3.7cm}crrrrrrr@{}}",
             r"\caption{Effect of the covalent-anchor rules on the X-ray validation set (CIF runs) and "
             r"consistency of the results. Anchors: protein atoms bound to hetero residues (unique per site "
             r"in brackets); $\Delta q$, $\Delta n_\mathrm{H}$: atoms of anchored groups and partner "
             r"residues whose formal charge or hydrogen count differs from the workflow without the step; "
             r"Val.: atoms at protein--hetero bonds whose charge disagrees with their hydrogens and bond "
             r"orders in the written result, with/without the step; W: warnings of the rules (H2 in "
             r"brackets); Hy: Hydride warnings on these atoms with/without the step.}\label{tab:validation}\\",
             r"\toprule Entry & Res. (Å) & Anchors & Rules & $\Delta q$ & $\Delta n_\mathrm{H}$ & Val. & W & Hy \\ \midrule \endfirsthead",
             r"\toprule Entry & Res. (Å) & Anchors & Rules & $\Delta q$ & $\Delta n_\mathrm{H}$ & Val. & W & Hy \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    total = {"anchors": 0, "anchors_unique": 0, "charge_changes": 0, "residue_charge_changes": 0,
             "hydrogens_differ": 0, "warnings": 0, "h2_warnings": 0, "valence_with": 0,
             "valence_without": 0}
    for r in rows:
        for key in ("anchors", "anchors_unique", "charge_changes", "residue_charge_changes",
                    "hydrogens_differ", "warnings", "h2_warnings"):
            total[key] += r[key]
        with_errors = len(r["valence_errors_with"] or [])
        without_errors = len(r["valence_errors_without"] or [])
        total["valence_with"] += with_errors
        total["valence_without"] += without_errors
        rules = ", ".join(r["rules"])
        lines.append(
            rf"{r['pdb']} {scite(r['pdb'])}\newline\footnotesize {tex(r['title'])} & {_res(r['resolution'])} & "
            rf"{r['anchors']} ({r['anchors_unique']}) & \footnotesize {rules} & {r['charge_changes']} & "
            rf"{r['hydrogens_differ']} & {with_errors}/{without_errors} & "
            rf"{r['warnings']} ({r['h2_warnings']}) & {r['hydride_warnings_with']}/{r['hydride_warnings_without']} \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines), total


def neutron_tables(entries):
    total = {"atoms": 0, "agree": 0, "naive": 0, "ambiguous": 0,
             "partner": 0, "partner_agree": 0, "partner_naive": 0,
             "valence_with": 0, "valence_without": 0, "trivial": 0, "discriminating": 0}
    if not entries:
        return r"\emph{No neutron structure with a protein--ligand covalent link was used.}", total
    lines = [r"\begin{longtable}{@{}lllllcccc@{}}",
             r"\caption{Neutron validation: hydrogens on atoms of anchored groups (protein) and of the "
             r"partner side observed (H/D positions with summed occupancy $\ge 0.65$) and predicted with "
             r"and without the covalent-anchor step. By bonds: the bonds of the atom to heavy atoms "
             r"saturate the valence of the neutral element in both versions, so its hydrogen count does "
             r"not depend on a rule decision. Atoms of residues without modelled H/D are not "
             r"listed.}\label{tab:neutron}\\",
             r"\toprule Entry & Atom & Side & Rules & Occupancies & By bonds & Obs. & With & Without \\ \midrule \endfirsthead",
             r"\toprule Entry & Atom & Side & Rules & Occupancies & By bonds & Obs. & With & Without \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for e in entries:
        total["valence_with"] += len(e.get("valence_errors_with") or [])
        total["valence_without"] += len(e.get("valence_errors_without") or [])
        for a in e["atoms"]:
            occ = ", ".join(f"{o:.2f}" for o in a["occupancies"]) or "--"
            flag = r"$^\ast$" if a["ambiguous"] else ""
            lines.append(rf"{e['pdb']} {scite(e['pdb'])} & {tex(a['atom'])}{flag} & {a.get('side', 'protein')} & "
                         rf"{', '.join(a['rules'])} & {occ} & {'yes' if a.get('trivial') else 'no'} & "
                         rf"{a['observed']} & {a['predicted']} & {a['naive']} \\")
            if a["ambiguous"]:
                total["ambiguous"] += 1
                continue
            total["atoms"] += 1
            total["agree"] += a["predicted"] == a["observed"]
            total["naive"] += a["naive"] == a["observed"]
            total["trivial"] += bool(a.get("trivial"))
            total["discriminating"] += bool(a.get("discriminating"))
            if a.get("side") == "partner":
                total["partner"] += 1
                total["partner_agree"] += a["predicted"] == a["observed"]
                total["partner_naive"] += a["naive"] == a["observed"]
    lines.append(r"\end{longtable}")
    return "\n".join(lines), total


def formats_table(rows):
    def rejected(r, fmt):
        removed = r.get(f"removed_{fmt}", 0)
        return f"{r[f'rejected_{fmt}']}" + (f" ({removed})" if removed else "")

    lines = [r"\begin{tabular}{@{}lccc@{}}",
             r"\toprule Entry & Anchors CIF / PDB & Same anchors & Rejected (removed) links CIF / PDB \\ \midrule"]
    for r in rows:
        lines.append(rf"{r['pdb']} & {r['anchors_cif']} / {r['anchors_pdb']} & "
                     rf"{'yes' if r['same_anchors'] else 'no'} & {rejected(r, 'cif')} / {rejected(r, 'pdb')} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Sensitivity (generated/sensitivity.json, written by sensitivity.py)
# --------------------------------------------------------------------------
_SENSITIVITY_ROWS = {
    "link_tolerance": ("Link length minus the sum of the single-bond covalent radii", "D1", r"$\le${}~Å"),
    "link_minimum": ("Lower limit of the link length: sum of the triple-bond radii plus", "D1", "{}~Å"),
    "pyramidal_height": ("Tetrahedral partner carbon from the plane of its neighbours", "L1", r"$\ge${}~Å"),
    "oxyanion_donors": ("N--H donors of an oxyanion", "L3", r"$\ge${}"),
    "fluoroalkyl_halogens": ("Halogens of a fluoroalkyl substituent (also P3, P5)", "L3", r"$\ge${}"),
    "hbond_distance": (r"Hydrogen bond N$\cdots$O", "P2, L3", r"$\le${}~Å"),
    "hbond_angle": (r"Angle between the N--H direction and N$\rightarrow$O", "P2, L3", r"$\le${}°"),
}


def _signed(q):
    return f"${int(q):+d}$" if int(q) else "0"


def _where(runs):
    """['3HGN_cif', '3HGN_pdb'] -> '3HGN (CIF, PDB)'"""
    by_entry = {}
    for run in runs:
        entry, fmt = run.rsplit("_", 1)
        by_entry.setdefault(entry, set()).add(fmt.upper())
    return "; ".join(f"{entry} ({', '.join(sorted(fmts))})" for entry, fmts in sorted(by_entry.items()))


def _change_lines(changes, limit=6):
    grouped = {}
    for c in changes:
        key = (c["kind"], c["item"], str(c["default"]), str(c["variant"]), c.get("rule", ""))
        grouped.setdefault(key, []).append(c["run"])
    lines = []
    for (kind, item, default, variant, rule), runs in sorted(grouped.items()):
        if kind == "charge":
            what = rf"{tex(item)} ({rule}) {_signed(default)} $\rightarrow$ {_signed(variant)}"
        else:
            what = rf"{tex(item)}: {kind} {tex(default)} $\rightarrow$ {tex(variant)}"
        lines.append(f"{_where(runs)}: {what}")
    if len(lines) > limit:
        lines = lines[:limit] + [f"and {len(lines) - limit} more"]
    return lines


def sensitivity_table(data):
    groups = {}
    for variant in data["variants"]:
        groups.setdefault(variant["group"], []).append(variant)
    lines = [rf"\begin{{longtable}}{{@{{}}{RL}p{{4.4cm}}l{RL}p{{2.7cm}}{RL}p{{7.4cm}}@{{}}}}",
             r"\caption{Sensitivity of the decisions to their thresholds: the covalent-anchor step re-run "
             r"on its stored inputs with one value changed at a time (\texttt{sensitivity.py}). Changed "
             r"decisions: anchors and partner classes, contacts removed as overlaps, bond changes and formal "
             r"charges that differ from the run with the default values (entry and runs).}"
             r"\label{tab:sensitivity}\\",
             r"\toprule Quantity & Rule & Default; tested & Changed decisions \\ \midrule \endfirsthead",
             r"\toprule Quantity & Rule & Default; tested & Changed decisions \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for group, variants in groups.items():
        name, rule, fmt = _SENSITIVITY_ROWS[group]
        default = fmt.format(data["defaults"][group])
        tested = ", ".join(v["value"] for v in variants)
        changed = [f"{tex(v['value'])}: {line}" for v in variants for line in _change_lines(v["changes"])]
        lines.append(rf"{name} & {rule} & {default}; {tested} & {r' \newline '.join(changed) or 'none'} \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def l3_table(data):
    """Decisions of rule L3 (CIF runs) with their substituent and donors."""
    rows = data["margins"]["l3"]
    if not rows:
        return r"\emph{No decision of rule L3 in the set.}"
    lines = [rf"\begin{{tabular}}{{@{{}}l{RL}p{{4.3cm}}{RL}p{{2.9cm}}{RL}p{{5.0cm}}c@{{}}}}",
             r"\toprule Entry & Oxygen (anchor) & Substituent & N--H donors (N$\cdots$O) & Charge \\ \midrule"]
    for r in rows:
        match = re.search(r": (fluoroalkyl [^,]+|no fluoroalkyl substituent)", r["message"])
        substituent = (match.group(1) if match
                       else "hemithioketal" if "hemithioketal" in r["message"] else "")
        lines.append(rf"{r['run'].rsplit('_', 1)[0]} & {tex(r['atom'])} ({tex(r['anchor'])}) & "
                     rf"{tex(substituent)} & {tex(r['donors']) or 'none'} & {_signed(r['charge'])} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def sensitivity_macros(data):
    """Margins: the observed values closest to the thresholds."""
    margins = data["margins"]
    anchors = [x for x in margins["links"] if x["kind"] == "anchor"]
    rejected = [x for x in margins["links"] if x["kind"] == "rejected" and x["length_reason"]]
    too_long = [x for x in rejected if x["deviation"] > LINK_LENGTH_TOLERANCE]
    too_short = [x for x in rejected if x["above_minimum"] < 0]
    worst = max(anchors, key=lambda x: x["deviation"], default=None)
    shortest = min(anchors, key=lambda x: x["above_minimum"], default=None)
    closest_long = min(too_long, key=lambda x: x["deviation"], default=None)
    closest_short = max(too_short, key=lambda x: x["above_minimum"], default=None)
    evaluated = margins["evaluated_heights"]
    heights = margins["partner_heights"]
    planar = [x for x in heights if x["partner_kind"] in ("carbonyl", "aryl")]
    tetrahedral = [x for x in heights if x["partner_kind"] == "alkyl"]
    flattest = min(tetrahedral, key=lambda x: x["height"], default=None)

    def site(row, key):
        return tex(f"{row['run'].rsplit('_', 1)[0]} {row[key]}").replace(" - ", "--")

    return {
        "sensruns": len(data["runs"]),
        "sensentries": len({r["run"].rsplit("_", 1)[0] for r in data["runs"]}),
        "sensvariants": len(data["variants"]),
        "sensvariantschanged": sum(1 for v in data["variants"] if v["changes"]),
        "sensmaxdev": f"{worst['deviation']:.3f}" if worst else "--",
        "sensmaxdevlink": f"{site(worst, 'link')}, {worst['distance']:.2f}~Å" if worst else "--",
        "sensminabove": f"{shortest['above_minimum']:.3f}" if shortest else "--",
        "sensminabovelink": f"{site(shortest, 'link')}, {shortest['distance']:.2f}~Å" if shortest else "--",
        "sensnlong": len(too_long),
        "sensminlong": (f"{closest_long['deviation'] - LINK_LENGTH_TOLERANCE:.3f}"
                        if closest_long else "--"),
        "sensnshort": len(too_short),
        "sensminshort": f"{-closest_short['above_minimum']:.3f}" if closest_short else "--",
        "senstetra": len(evaluated),
        "senstetramax": f"{max(x['height'] for x in evaluated):.2f}" if evaluated else "--",
        "sensplanarmax": f"{max(x['height'] for x in planar):.2f}" if planar else "--",
        "sensspmin": f"{flattest['height']:.2f}" if flattest else "--",
        "sensspminatom": site(flattest, "partner") if flattest else "--",
        "sensspmax": f"{max(x['height'] for x in tetrahedral):.2f}" if tetrahedral else "--",
    }


# --------------------------------------------------------------------------
# Extended validation (generated/extended.json, written by extended_validation.py)
# --------------------------------------------------------------------------
TYPE_NAMES = {
    "aldehyde_ser": "Aldehyde adduct of Ser, Thr, Tyr (formyl C, C--O $\\ge$ 1.33~Å)",
    "aldehyde_cys": "Aldehyde adduct of Cys (formyl C, C--O $\\ge$ 1.33~Å)",
    "acyl_formyl": "Acyl-enzyme, control (formyl C, C=O $\\le$ 1.30~Å)",
    "nitrile_cys": "Nitrile adduct of Cys (thioimidate)",
    "heme_c_hec": "Heme c, Cys thioether (HEC)",
    "heme_c_hem": "Heme c, Cys thioether (HEM)",
    "his_nd1_flavin": r"His ND1-8$\alpha$-flavin",
    "his_ne2_flavin": r"His NE2-8$\alpha$-flavin",
    "his_metal": "His bound to a ligand and a metal",
    "his_other": "His bound to another ligand",
    "amine_multi": "Amine N with two or more partners",
    "amine_other": "Amine N bound to an atom other than C, S, P",
}
CHECK_NAMES = {
    "run": "run", "anchor": "anchor", "valence": "valence", "bond_lowered": "bond order",
    "partner_h": "H of partner C", "adduct_o": "adduct O", "anchor_state": "anchor atom",
    "imine_n": "imine N", "thioether_h": "H of CAB/CBB", "ring_c": "porphyrin C",
    "his_rule": "His rule", "his_encoding": "His charges/H", "c8m_h": "H of C8M",
    "amine_rule": "amine rule", "amine_h": "H of N", "p10": "P10",
}


def _short_residue(residue):
    """HIS 57 -> His57, LPF 246 -> LPF 246"""
    name, number = residue.split(" ")
    return f"{name.capitalize()}{number}" if name in AMINO_ACIDS else f"{name} {number}"


def _short_atom(label):
    """A/HIS 57/ND1 -> His57 ND1, G/LPF 246/O2 -> LPF 246 O2 (chain dropped)"""
    chain, residue, atom = label.split("/")
    return f"{_short_residue(residue)} {atom}"


def literature_table(data):
    rows = data["literature_l3"]
    lines = [r"{\setlength{\tabcolsep}{3pt}",
             rf"\begin{{longtable}}{{@{{}}{RL}p{{1.35cm}}{RL}p{{2.1cm}}{RL}p{{3.0cm}}cc{RL}p{{4.5cm}}cc@{{}}}}",
             r"\caption{Literature test of rule \R{L3} (and \R{P2}): states expected from the NMR studies "
             r"(written before the run; measured in the same complex or by analogy) and the result of the "
             r"workflow at pH 7.0 (Exp., Result: formal charge/hydrogens; State, Struct.: agreement of the "
             r"state and of the structural part); donors: N--H donors of the oxygen "
             r"found by \R{L3} (N$\cdots$O in Å). His57 of the trifluoromethyl ketone complexes is not an "
             r"anchor; its state comes from the protein step and is listed for information.}\label{tab:literature}\\",
             r"\toprule Entry & Atom & Expected state & Exp. & Result & Rule: substituent, donors & State & Struct. \\ \midrule \endfirsthead",
             r"\toprule Entry & Atom & Expected state & Exp. & Result & Rule: substituent, donors & State & Struct. \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for r in rows:
        first = True
        for a in r["atoms"]:
            entry = rf"{r['pdb']} {scite(r['pdb'])}" if first else ""
            first = False
            detail = a.get("workflow_rule") or "--"
            if a["rule"] == "L3":
                found = a.get("workflow_donors", [])
                donors = ", ".join(f"{_short_atom(n)} {d:.2f}" for n, d in found)
                substituent = "fluoroalkyl" if a.get("workflow_substituent") == "fluoroalkyl" else "no fluoroalkyl"
                detail += (f": {substituent} substituent; {len(found)} "
                           f"donor{'' if len(found) == 1 else 's'} ({donors or 'none'})")
            lines.append(rf"{entry} & {tex(_short_atom(a['atom']))} & {tex(a['state'])} & "
                         rf"{_signed(a['charge'])}/{a['hydrogens']} & "
                         rf"{'--' if a['workflow_charge'] is None else _signed(a['workflow_charge'])}/"
                         rf"{'--' if a['workflow_hydrogens'] is None else a['workflow_hydrogens']} & "
                         rf"\footnotesize {tex(detail)} & {'yes' if a['state_agrees'] else 'no'} & "
                         rf"{'--' if a['structure_agrees'] is None else 'yes' if a['structure_agrees'] else 'no'} \\")
        for o in r["outside_rules"]:
            lines.append(rf"{'' if not first else r['pdb']} & {tex(_short_residue(o['residue'].split('/')[1]))} & "
                         rf"{tex(o['state'])} (not an anchor) & -- & {tex(o['workflow_state'])} & "
                         rf"\footnotesize protein step & {'yes' if o['agrees'] else 'no'} & -- \\")
        lines.append(r"\midrule")
    lines[-1] = lines[-1].replace(r"\midrule", "")
    lines.append(r"\end{longtable}}")
    return "\n".join(lines)


def extended_type_table(data):
    lines = [rf"\begin{{longtable}}{{@{{}}{RL}p{{4.3cm}}{RL}p{{2.6cm}}rrc{RL}p{{4.3cm}}@{{}}}}",
             r"\caption{Extended validation set: checks per type (passed/failed/not applicable). The "
             r"common checks of every link are the run, the anchor (\R{D1}) and the valence of the atoms "
             r"at the link in the written result (\R{H2}); the checks of each type are listed in "
             r"\texttt{data/extended/expectations.json}.}\label{tab:exttypes}\\",
             r"\toprule Type & Rules & Entries & Links & Checks & Failed checks \\ \midrule \endfirsthead",
             r"\toprule Type & Rules & Entries & Links & Checks & Failed checks \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    definitions = EXPECTATIONS["types"]["definitions"] if EXPECTATIONS else {}
    for kind, summary in data["types"].items():
        checks = summary["checks"]
        failed = Counter((f["check"]) for f in summary["failures"])
        failed_text = (", ".join(f"{CHECK_NAMES.get(c, c)} ({n})" for c, n in sorted(failed.items())) or "none"
                       if summary["entries"] else "no entry found")
        rules = ", ".join(definitions.get(kind, {}).get("rules", []))
        lines.append(rf"{TYPE_NAMES[kind] if kind in TYPE_NAMES else tex(kind)} & \footnotesize {tex(rules)} & "
                     rf"{len(summary['entries'])} & {summary['links']} & "
                     rf"{checks.get('passed', 0)}/{checks.get('failed', 0)}/{checks.get('not applicable', 0)} & "
                     rf"\footnotesize {tex(failed_text)} \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def extended_entry_table(data):
    lines = [rf"\begin{{longtable}}{{@{{}}{RL}p{{1.5cm}}{RL}p{{3.8cm}}c{RL}p{{3.0cm}}{RL}p{{5.6cm}}@{{}}}}",
             r"\caption{Entries of the extended validation set (CIF runs): selected for the type in bold, "
             r"links of other types found in the entry also checked; the details of the failed checks of "
             r"each entry (one line per check, first link).}\label{tab:extentries}\\",
             r"\toprule Entry & Protein & Res. (Å) & Types (links) & Failed checks \\ \midrule \endfirsthead",
             r"\toprule Entry & Protein & Res. (Å) & Types (links) & Failed checks \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for e in data["entries"]:
        counts = Counter(link["type"] for link in e["links"])
        types = ", ".join((rf"\textbf{{{tex(k)}}}" if k in e["selected_for"] else tex(k)) + f" ({n})"
                          for k, n in sorted(counts.items()))
        failures = {}
        for link in e["links"]:
            for name, check in link["checks"].items():
                if check["passed"] is False and name not in failures:
                    failures[name] = f"{CHECK_NAMES.get(name, name)}: {check['detail']}"
        n_failed = Counter(name for link in e["links"] for name, c in link["checks"].items() if c["passed"] is False)
        failed = r" \newline ".join(tex(text) + (f" ({n_failed[name]}x)" if n_failed[name] > 1 else "")
                                     for name, text in failures.items()) or "none"
        protein = e["protein"][:60] + ("..." if len(e["protein"]) > 60 else "")
        lines.append(rf"{e['pdb']} {scite(e['pdb'])} & \footnotesize {tex(protein.capitalize() if protein.isupper() else protein)} & "
                     rf"{e['resolution']:.2f} & \footnotesize {types} & \footnotesize {failed} \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def coverage_table(data):
    lines = [rf"\begin{{longtable}}{{@{{}}{RL}p{{5.0cm}}c{RL}p{{4.6cm}}{RL}p{{4.6cm}}@{{}}}}",
             r"\caption{Branches of the rules exercised by the unit tests (number of tests), by the CIF runs "
             r"of the validation set of the regression inputs and by the extended validation set "
             r"(entries).}\label{tab:coverage}\\",
             r"\toprule Branch & Unit tests & Regression inputs & Extended set \\ \midrule \endfirsthead",
             r"\toprule Branch & Unit tests & Regression inputs & Extended set \\ \midrule \endhead",
             r"\bottomrule \endfoot"]

    def entries(values):
        if values is None:
            return "--"
        return ", ".join(values) if values else r"\textit{none}"

    for branch, row in data["coverage"].items():
        lines.append(rf"{tex(branch)} & {len(row['unit_tests'])} & \footnotesize {entries(row['regression'])} & "
                     rf"\footnotesize {entries(row['extended'])} \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def extended_macros(data):
    types = data["types"]
    checks = Counter()
    for summary in types.values():
        checks.update(summary["checks"])
    literature = data["literature_l3"]
    atoms = [a for r in literature for a in r["atoms"]]
    covered = data["coverage"]
    return {
        "extsearchentries": SELECTION.get("search", {}).get("entries", "--"),
        "exthecentries": SELECTION.get("search", {}).get("classes", {}).get("heme_c_hec", {}).get("entries", "--"),
        "exthemlinks": SELECTION.get("search", {}).get("classes", {}).get("heme_c_hem", {}).get("links", "--"),
        "exthementries": SELECTION.get("search", {}).get("classes", {}).get("heme_c_hem", {}).get("entries", "--"),
        "exthecclinks": SELECTION.get("search", {}).get("classes", {}).get("heme_c_hec", {}).get("links", "--"),
        "extsearchlinks": SELECTION.get("search", {}).get("covalent_links", "--"),
        "extdate": SELECTION.get("date", "--"),
        "extpertype": SELECTION.get("per_type_limit", "--"),
        "extentries": len(data["entries"]),
        "extlinks": sum(s["links"] for s in types.values()),
        "exttypes": sum(1 for s in types.values() if s["entries"]),
        "exttypesclean": sum(1 for s in types.values() if s["entries"] and not s["failures"]),
        "extpassed": checks.get("passed", 0), "extfailed": checks.get("failed", 0),
        "extna": checks.get("not applicable", 0),
        "extexpunchanged": "unchanged" if data["expectations_unchanged_since_selection"] else "CHANGED",
        "exthash": data["expectations_sha256"][:12],
        "litentries": len(literature), "litagree": sum(1 for r in literature if r["agrees"]),
        "litatoms": len(atoms), "litatomsagree": sum(1 for a in atoms if a["agrees"]),
        "litstateagree": sum(1 for a in atoms if a["state_agrees"]),
        "litstructure": sum(1 for a in atoms if a["structure_agrees"] is not None),
        "litstructureagree": sum(1 for a in atoms if a["structure_agrees"]),
        "covbranches": len(covered),
        "covnoreal": sum(1 for row in covered.values() if not row["regression"] and not row["extended"]),
        "covextonly": sum(1 for row in covered.values() if not row["regression"] and row["extended"]),
    }


# --------------------------------------------------------------------------
# Macros
# --------------------------------------------------------------------------
def params() -> str:
    today = datetime.date.today().isoformat()
    return "\n".join([
        rf"\newcommand{{\pkgversion}}{{{WORKFLOW_VERSION}}}",
        rf"\newcommand{{\builddate}}{{{today}}}",
        rf"\newcommand{{\hbonddist}}{{{HBOND_MAX_DISTANCE:.1f}}}",
        rf"\newcommand{{\hbondangle}}{{{HBOND_MAX_ANGLE:.0f}}}",
        rf"\newcommand{{\linktol}}{{{LINK_LENGTH_TOLERANCE:.2f}}}",
        rf"\newcommand{{\pyramidal}}{{{PYRAMIDAL_MIN_HEIGHT:.2f}}}",
        rf"\newcommand{{\carbonyldist}}{{{CARBONYL_MAX_DISTANCE:.1f}}}",
        rf"\newcommand{{\iminedist}}{{{IMINE_MAX_DISTANCE:.2f}}}",
        rf"\newcommand{{\nrules}}{{{len(RULES)}}}",
        rf"\newcommand{{\nrefs}}{{{len(REFERENCES)}}}",
        rf"\newcommand{{\nstructrefs}}{{{len(set(STRUCT_NUM.values()))}}}",
    ])


def cite_macros() -> str:
    """Macros so that the template can cite by key (\\bib, \\sbib)."""
    lines = [rf"\expandafter\newcommand\csname bib@{key}\endcsname{{{BIB_NUM[key]}}}"
             for key in BIB_ORDER]
    lines += [rf"\expandafter\newcommand\csname sbib@{pdb}\endcsname{{S{STRUCT_NUM[pdb]}}}"
              for pdb in STRUCT_ORDER]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tectonic", default=shutil.which("tectonic"))
    parser.add_argument("--tex-only", action="store_true", help="write the generated .tex files only")
    args = parser.parse_args()

    if not (GEN / "validation.json").exists() or not (GEN / "neutron.json").exists():
        raise SystemExit("generated/neutron.json or validation.json missing: run validation.py first")
    if not (GEN / "sensitivity.json").exists():
        raise SystemExit("generated/sensitivity.json missing: run sensitivity.py first")
    if not (GEN / "extended.json").exists():
        raise SystemExit("generated/extended.json missing: run extended_validation.py first")
    GEN.mkdir(exist_ok=True)
    for cat in CATEGORIES:
        (GEN / f"rules_{cat}.tex").write_text(rules_table(cat))
    (GEN / "anchors.tex").write_text(anchor_table())
    (GEN / "thresholds.tex").write_text(threshold_table())
    (GEN / "radii.tex").write_text(radii_table())
    (GEN / "pka.tex").write_text(pka_table())

    xray = json.loads((GEN / "validation.json").read_text())
    x_table, x_total = xray_tables(xray)
    (GEN / "validation.tex").write_text(x_table)
    neutron = json.loads((GEN / "neutron.json").read_text())
    n_table, n_total = neutron_tables(neutron)
    (GEN / "neutron.tex").write_text(n_table)
    formats = json.loads((GEN / "formats.json").read_text()) if (GEN / "formats.json").exists() else []
    (GEN / "formats.tex").write_text(formats_table(formats))
    sensitivity = json.loads((GEN / "sensitivity.json").read_text())
    (GEN / "sensitivity.tex").write_text(sensitivity_table(sensitivity))
    (GEN / "sensitivity_l3.tex").write_text(l3_table(sensitivity))
    extended = json.loads((GEN / "extended.json").read_text())
    (GEN / "literature_l3.tex").write_text(literature_table(extended))
    (GEN / "extended_types.tex").write_text(extended_type_table(extended))
    (GEN / "extended_entries.tex").write_text(extended_entry_table(extended))
    (GEN / "coverage.tex").write_text(coverage_table(extended))

    macros = {
        "valentries": len(xray), "valanchors": x_total["anchors"],
        "valanchorsunique": x_total["anchors_unique"], "valchanges": x_total["charge_changes"],
        "valreschanges": x_total["residue_charge_changes"], "valdiffer": x_total["hydrogens_differ"],
        "valwarnings": x_total["warnings"], "valhtwo": x_total["h2_warnings"],
        "valvalwith": x_total["valence_with"], "valvalwithout": x_total["valence_without"],
        "neuentries": len(neutron), "neuatoms": n_total["atoms"], "neuagree": n_total["agree"],
        "neunaive": n_total["naive"], "neuambiguous": n_total["ambiguous"],
        "neupartner": n_total["partner"], "neupartneragree": n_total["partner_agree"],
        "neupartnernaive": n_total["partner_naive"],
        "neuvalwith": n_total["valence_with"], "neuvalwithout": n_total["valence_without"],
        "neutrivial": n_total["trivial"], "neudiscriminating": n_total["discriminating"],
        "fmtentries": len(formats), "fmtsame": sum(1 for r in formats if r["same_anchors"]),
        "fmtrejectedcif": sum(r["rejected_cif"] for r in formats),
        "fmtrejectedpdb": sum(r["rejected_pdb"] for r in formats),
        "fmtremovedpdb": sum(r.get("removed_pdb", 0) for r in formats),
        **sensitivity_macros(sensitivity),
        **extended_macros(extended),
    }
    (GEN / "params.tex").write_text(
        params() + "\n" + cite_macros() + "\n"
        + "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
    (GEN / "references.tex").write_text(bibliography())
    (GEN / "structures.tex").write_text(structure_bibliography())
    print("written", GEN)

    if args.tex_only or not args.tectonic:
        if not args.tex_only:
            print("tectonic not found: PDF not compiled (use --tectonic PATH)")
        return
    subprocess.run([args.tectonic, "-X", "compile", "covalent_anchor_rules.tex"], cwd=DOCS, check=True)
    print("written", DOCS / "covalent_anchor_rules.pdf")


if __name__ == "__main__":
    main()

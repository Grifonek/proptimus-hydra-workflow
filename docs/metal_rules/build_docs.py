"""
Build ``docs/metal_rules/metal_protonation_rules.pdf``.

All tables (rules, reference distances, radii, pKa values, validation,
bibliographies) are generated from hydra_workflow.services.metal_protonation
and from the validation results (generated/*.json, written by validation.py,
pipeline_benchmark.py, sensitivity.py and extended_validation.py), so the
document always describes exactly what the code does. Every number of the
validation text is a macro of generated/params.tex. Without
generated/extended.json (extended_validation.py needs
data/extended/expectations.json) the section on the extended set is left out.

Usage (from the repository root, environment of the workflow active)::

    python docs/metal_rules/build_docs.py [--tectonic PATH] [--tex-only]

Requires the ``tectonic`` LaTeX engine (not a Python package, e.g. conda-forge)
on PATH or given with ``--tectonic``; the workflow itself does not need it.
Without it (or with ``--tex-only``) only the generated .tex files are written.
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

from hydra_workflow.services.metal_protonation import REFERENCES, RULES  # noqa: E402
from hydra_workflow.services.metal_protonation.data import (  # noqa: E402
    AQUA_PKA1,
    COVALENT_RADII,
    DEFAULT_MIN_ANGLE,
    DEFAULT_MIN_H_ANGLE,
    DEFAULT_TOLERANCE,
    FALLBACK_PKA1,
    FLIP_MARGIN,
    FLIP_MAX_PLANE_DISTANCE,
    FLIP_MIN_ANGLE,
    GROUP_PKA,
    H_POINTING_MAX_ANGLE,
    IONIC_PROXY,
    METAL_CLASS,
    MIN_METAL_OCCUPANCY,
    OXOACID_PKA,
    PKW,
    PROXY_DISTANCES,
    REFERENCE_DISTANCES,
    RING_MAX_OUT_OF_PLANE_ANGLE,
    SHANNON_RADII,
    ZN_THIOL_MARKER,
    DonorType,
)
from hydra_workflow.services.metal_protonation.rules import CATEGORIES  # noqa: E402
from pipeline_benchmark import DEFAULT_PH  # noqa: E402
from validation import (  # noqa: E402
    AMBIGUOUS,
    NEUTRON,
    NONCOORD,
    OBSERVED,
    POINTING_ANGLE,
    REDUNDANT_NEUTRON,
    XRAY,
    ZERO_INFORMATIVE,
    ZERO_UNINFORMATIVE,
)

WORKFLOW_VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

ORIGIN = {"literature": "L", "tool": "T", "derived": "D"}
EXTENDED_DATA = DOCS / "data" / "extended"
SELECTION = (json.loads((EXTENDED_DATA / "selection.json").read_text())
             if (EXTENDED_DATA / "selection.json").exists() else {"entries": []})
EXTENDED_IDS = [e["pdb"] for e in SELECTION["entries"]]
STRUCTURES = {pdb: record for pdb, record in
              json.loads((DOCS / "data" / "structure_references.json").read_text()).items()
              if pdb in NEUTRON or pdb in XRAY or pdb in EXTENDED_IDS}
GREEK = {"α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "δ": r"$\delta$",
         "ε": r"$\varepsilon$", "κ": r"$\kappa$", "μ": r"$\mu$", "π": r"$\pi$",
         "σ": r"$\sigma$", "ω": r"$\omega$", "Δ": r"$\Delta$"}


# --------------------------------------------------------------------------
# Text conversion
# --------------------------------------------------------------------------
def tex(text: str) -> str:
    """Convert plain rule text to LaTeX."""
    s = text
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
    s = s.replace("pKa1", r"p$K_{\mathrm{a1}}$").replace("pKa", r"p$K_\mathrm{a}$")
    s = s.replace("pKw", r"p$K_\mathrm{w}$")
    s = re.sub(r"\bH2O\b", r"H$_2$O", s)
    s = re.sub(r"\bD2O\b", r"D$_2$O", s)
    s = s.replace("SO2NH(-)", r"SO$_2$NH$^-$").replace("SO2", r"SO$_2$")
    s = re.sub(r"\bNH2\b", r"NH$_2$", s)
    s = re.sub(r"-NH2\b", r"-NH$_2$", s)
    s = s.replace("N-H2", r"NH$_2$")
    s = s.replace("O2(-)", r"O$_2^-$")
    s = re.sub(r"\b(Cys|His)(\d)\b", r"\1$_\2$", s)
    s = re.sub(r"\bCys(\d)His(\d)?\b",
               lambda m: rf"Cys$_{m.group(1)}$His" + (rf"$_{m.group(2)}$" if m.group(2) else ""), s)
    s = re.sub(r"\b([A-Z][a-z]?)(\d)\+", r"\1$^{\2+}$", s)
    s = s.replace("mu-hydroxo", r"$\mu$-hydroxo")
    s = s.replace(r"d(M,D)", r"$d(M,D)$").replace(r"d\_ref(M,D)", r"$d_\mathrm{ref}(M,D)$")
    s = s.replace(r"d\_ref(P, donor)", r"$d_\mathrm{ref}(P,\mathrm{donor})$")
    s = s.replace(r"d\_ref", r"$d_\mathrm{ref}$").replace("Kekule", "Kekulé")
    s = s.replace("r(M) + r(D)", r"$r(M)+r(D)$").replace("r(M) - r(P)", r"$r(M)-r(P)$")
    s = s.replace("'metalc'", r"\texttt{metalc}")
    s = s.replace(" - (", " $-$ (").replace(" - p$", " $-$ p$")
    s = re.sub(r"(?<![\w.)])-(\d+(?:\.\d+)?)\b", r"$-\1$", s)
    s = re.sub(r"(?<![\w.)])\+(\d)\b", r"$+\1$", s)
    s = (s.replace("@LE@", r"$\le$").replace("@GE@", r"$\ge$")
         .replace("@TO@", r"$\rightarrow$").replace("@LT@", r"$<$")
         .replace("@GT@", r"$>$"))
    for letter, macro in GREEK.items():
        s = s.replace(letter, macro)
    return s


def num(value: float, digits: int = 2) -> str:
    """Number in math mode (proper minus sign)."""
    return f"${value:.{digits}f}$"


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
for pdb in STRUCT_ORDER:
    doi = STRUCTURES[pdb]["doi"].lower()
    previous = [p for p in STRUCT_NUM if STRUCTURES[p]["doi"].lower() == doi]
    STRUCT_NUM[pdb] = STRUCT_NUM[previous[0]] if previous else len(set(STRUCT_NUM.values())) + 1


def cite(keys) -> str:
    if not keys:
        return "--"
    nums = sorted(BIB_NUM[k] for k in keys)
    return "[" + ", ".join(str(n) for n in nums) + "]"


def scite(pdb: str) -> str:
    return f"[S{STRUCT_NUM[pdb]}]"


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
    "D": "Detection of metal--donor coordination",
    "P": "Rules for protein donor atoms",
    "W": "Rules for metal-bound water molecules",
    "L": "Rules for ligands, cofactors and modified residues (topology-based)",
    "H": "Hydrogens at metal sites (hydrogen step of the workflow)",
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
    head = (rf"\begin{{longtable}}{{@{{}}{RL}p{{0.75cm}}{RL}p{{7.4cm}}{RL}p{{5.9cm}}{RL}p{{1.65cm}}@{{}}}}" "\n"
            rf"\caption{{{CAPTIONS[category]} (rules {ids[0]}--{ids[-1]}).}}\label{{tab:rules{category}}}\\" "\n"
            r"\toprule ID & Condition and action & Rationale & Source \\ \midrule"
            "\n\\endfirsthead\n"
            r"\toprule ID & Condition and action & Rationale & Source \\ \midrule"
            "\n\\endhead\n\\bottomrule\n\\endfoot\n")
    return head + "\n".join(rows) + "\n\\end{longtable}\n"


# --------------------------------------------------------------------------
# Data tables
# --------------------------------------------------------------------------
_TABLE_DONORS = [DonorType.WATER, DonorType.CARBOXYLATE, DonorType.CARBONYL,
                 DonorType.HYDROXYL, DonorType.PHENOL, DonorType.NITROGEN,
                 DonorType.SULFUR]
_METAL_ORDER = ["NA", "MG", "K", "CA", "MN", "FE", "CO", "NI", "CU", "ZN"]


def distance_table() -> str:
    head = ["Metal", r"O(H$_2$O)", "O(Asp/Glu)", "O(C=O)", "O(Ser/Thr)$^a$",
            "O(Tyr)$^a$", "N(His)", "S(Cys)", "Source"]
    lines = [r"\begin{tabular}{@{}l" + "c" * 7 + r"l@{}}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    metals = sorted({m for m, _ in REFERENCE_DISTANCES},
                    key=lambda m: _METAL_ORDER.index(m) if m in _METAL_ORDER else 99)
    for metal in metals:
        cells, sources = [], set()
        for donor in _TABLE_DONORS:
            hit = REFERENCE_DISTANCES.get((metal, donor))
            if hit is None:
                r = COVALENT_RADII[metal] + COVALENT_RADII[
                    "N" if donor == DonorType.NITROGEN else "S"]
                cells.append(rf"\textit{{{r:.2f}}}$^b$")
                sources.add("cordero2008")
            else:
                cells.append(f"{hit[0]:.2f}")
                sources.add(hit[1].split()[0])
        lines.append(f"{metal.capitalize()} & " + " & ".join(cells)
                     + f" & {cite(sorted(sources))}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def proxy_table() -> str:
    lines = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r"Metal & Proxy $P$ & $r(M)$ & $r(M)-r(P)$ & O(H$_2$O) & O(Asp/Glu) & "
             r"O(C=O) & O(Tyr) \\", r"\midrule"]
    order = sorted(IONIC_PROXY, key=lambda m: (IONIC_PROXY[m] != "NA",
                                               IONIC_PROXY[m] != "K",
                                               METAL_CLASS[m].value, -SHANNON_RADII[m]))
    for metal in order:
        proxy = IONIC_PROXY[metal]
        shift = SHANNON_RADII[metal] - SHANNON_RADII[proxy]
        values = [PROXY_DISTANCES[(metal, d)][0] for d in
                  (DonorType.WATER, DonorType.CARBOXYLATE, DonorType.CARBONYL, DonorType.PHENOL)]
        lines.append(f"{metal.capitalize()} & {proxy.capitalize()} & {SHANNON_RADII[metal]:.3f} & "
                     f"{num(shift, 3)} & " + " & ".join(f"{v:.2f}" for v in values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def pka_table() -> str:
    entries = sorted(AQUA_PKA1.items(), key=lambda kv: kv[1])
    rows = []
    for (el, ox), pka in entries:
        cls = METAL_CLASS[el].value
        state = r"OH$^-$" if pka < 7.0 else r"H$_2$O"
        charge = "+" if ox == 1 else f"{ox}+"
        rows.append((f"{el.capitalize()}$^{{{charge}}}$", num(pka), cls, state))
    half = (len(rows) + 1) // 2
    left, right = rows[:half], rows[half:]
    lines = [r"\begin{tabular}{@{}lccc@{\hspace{2.2em}}lccc@{}}", r"\toprule",
             r"Ion & p$K_\mathrm{a1}$ & Class & pH 7 & Ion & p$K_\mathrm{a1}$ & Class & pH 7 \\",
             r"\midrule"]
    for i in range(half):
        a = left[i]
        b = right[i] if i < len(right) else ("", "", "", "")
        lines.append(" & ".join(a + b) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def acidity_table() -> str:
    labels = {"alcohol": "Alcohol (ethanol), for comparison only", "tyrosine": "Tyr side chain, P4",
              "phenol": "Phenol, L6", "sulfonamide": "Sulfonamide (benzenesulfonamide), L5"}
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r"Group & p$K_\mathrm{a}$ & Source \\", r"\midrule"]
    rows = [(labels[k], f"{v:.1f}", cite([s])) for k, (v, s) in GROUP_PKA.items()]
    acids = {"P": "Phosphoric acid (P groups), L2", "AS": "Arsenic acid (As groups), L2",
             "S": "Sulfuric acid, second dissociation (S groups), L2",
             "SE": "Selenic acid, second dissociation (Se groups), L2"}
    for centre, (values, source) in OXOACID_PKA.items():
        finite = [v for v in values if v != float("-inf")]
        rows.append((acids[centre], ", ".join(f"{v:.2f}".rstrip("0").rstrip(".") if centre == "SE"
                                               else f"{v:.2f}" for v in finite), cite([source])))
    rows.append((r"Water, p$K_\mathrm{w}$", f"{PKW:.1f}", "--"))
    rows += [(f"Fallback p$K_\\mathrm{{a1}}$, {cls.value}", f"{v:.1f}", "--")
             for cls, v in FALLBACK_PKA1.items()]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def threshold_table() -> str:
    """Thresholds chosen for this implementation (no published values)."""
    rows = [
        ("Distance tolerance above the reference distance", rf"{DEFAULT_TOLERANCE:.2f}~Å", "D2",
         cite(["harding2004"])),
        ("Smallest X--D--M angle of a contact", rf"{DEFAULT_MIN_ANGLE:.0f}°", "D3", "--"),
        ("Largest angle between D$\\rightarrow$M and the plane of a ring N",
         rf"{RING_MAX_OUT_OF_PLANE_ANGLE:.0f}°", "D3", "--"),
        ("Zn--S excess over the reference distance flagged as a possible thiol",
         rf"{ZN_THIOL_MARKER:.1f}~Å", "P1", cite(["simonson2002"])),
        ("Flip: misassigned atom closer to the metal than the donor atom by",
         rf"{FLIP_MARGIN:.1f}~Å", "P10", "--"),
        ("Flip of Asn/Gln: smallest C--X--M angle", rf"{FLIP_MIN_ANGLE:.0f}°", "P10", "--"),
        ("Flip of His: largest distance of the metal from the ring plane",
         rf"{FLIP_MAX_PLANE_DISTANCE:.1f}~Å", "P10", "--"),
        ("Smallest M--D--H angle aimed at when hydrogens are oriented",
         rf"{DEFAULT_MIN_H_ANGLE:.0f}°", "H1", "--"),
        ("M--D--H angle below which a hydrogen points at the metal",
         rf"{H_POINTING_MAX_ANGLE:.0f}°", "H2", "--"),
    ]
    lines = [r"\begin{tabular}{@{}lllc@{}}", r"\toprule",
             r"Quantity & Value & Rule & Source \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def radii_table() -> str:
    items = [(el, r) for el, r in COVALENT_RADII.items() if el in METAL_CLASS]
    items.sort(key=lambda kv: kv[0])
    cells = [f"{el.capitalize()}~{r:.2f}" for el, r in items]
    donors = ", ".join(f"{el.capitalize()}~{COVALENT_RADII[el]:.2f}"
                       for el in ("N", "O", "S", "SE"))
    return (r"\small " + "; ".join(cells) + r". \textit{Donors:} " + donors + ".")


# --------------------------------------------------------------------------
# Validation tables
# --------------------------------------------------------------------------
#: Comments on the disagreements with the neutron structures (keyed by entry
#: and donor); the sources are cited in the structure bibliography.
NEUTRON_NOTES = {
    ("8RK1", "A/HOH 575/O"): r"neutral water on Fe(III) with four tyrosinates, as reported "
                             r"by the authors; aqua-ion value of Fe$^{3+}$ not transferable",
    ("5JPR", "A/DOD 451/O"): r"Fe(IV)--OH of Compound II, as reported by the authors; W3 "
                             r"keeps water on cofactor metals",
    ("7KKW", "A/DOD 317/O"): r"chain A: two solvent ligands with one D each; WAT1 of chain B "
                             r"is D$_2$O, as the authors describe for Mn(II)",
    ("7KKW", "A/DOD 324/O"): r"as above (Mn--O 1.87~Å)",
    ("3L45", "A/CYS 92/SG"): r"D/H (occupancy 0.67/0.33) modelled on the Cu-bound S$\gamma$ "
                             r"of a type 1 copper site, which is generally described as a thiolate",
    ("6L46", "A/DOD 520/O"): r"OD on the type 2 Cu; W1 keeps a water (p$K_\mathrm{a1}$ of "
                             r"Cu$^{2+}$ above the pH)",
    ("8W6X", "S/CYS 17/SG"): r"H (occupancy 0.5) shared with the Gly19 amide, described by "
                             r"the authors as delocalised",
    ("3KCO", "A/DOD 1001/O"): r"water bridging the two Ni ions asymmetrically (Ni--O 1.88 and "
                              r"2.72~Å) with two D atoms in the deposited model; W2 makes "
                              r"every bridging solvent a hydroxide",
}


def _rule_list(rules):
    return ", ".join(rules) if rules else "--"


def _main(d):
    return not d["ambiguous"] and d["class"] != ZERO_UNINFORMATIVE


def neutron_tables(entries, stats):
    lines = [rf"\begin{{longtable}}{{@{{}}l {RL}p{{4.3cm}} c {RL}p{{1.5cm}} r r r r r r r@{{}}}}",
             r"\caption{Comparison with neutron structures: metal-bound donors and atoms changed "
             r"by the rules without coordinating, in the main statistics (H/D modelled on the "
             r"atom, or an informative zero: His ring N whose other ring N carries H/D, backbone "
             r"N; ambiguous occupancies of \ambiglo--\ambighi{} excluded). Number of atoms with the "
             r"observed number of H/D atoms (positions with summed occupancy $\ge\ambighi$) in the "
             r"result with and without the metal-site rules; $b$: correct with the rules only, "
             r"$c$: correct without them only; R/W: both runs right/wrong. Unique: copies of a site "
             r"merged, a site correct only if all its copies are; per entry in "
             r"parentheses.}\label{tab:neutron}\\",
             r"\toprule",
             r"PDB & Structure & Res. (Å) & Metals & $n$ & With & Without & $b$ & $c$ & R & W \\ \midrule",
             r"\endhead", r"\bottomrule", r"\endfoot"]
    for e in entries:
        st, su = stats["per_entry"][e["pdb"]], stats["per_entry_sites"][e["pdb"]]
        res = f"{e['resolution']:.2f}" if e["resolution"] else "--"
        cells = " & ".join(f"{st[k]} ({su[k]})" for k in
                           ("n", "correct_with", "correct_without", "b", "c", "both_right",
                            "both_wrong"))
        lines.append(f"{e['pdb']} {scite(e['pdb'])} & {tex(e['title'])} & {res} & "
                     f"{', '.join(m.capitalize() for m in e['metals'])} & {cells} \\\\")
    d, u = stats["donors"], stats["sites"]
    lines.append(r"\midrule")
    for name, text, v in (("Total", f"{len(entries)} entries", d),
                          ("Unique", "copies of a site merged", u)):
        cells = " & ".join(rf"\textbf{{{v[k]}}}" for k in
                           ("correct_with", "correct_without", "b", "c", "both_right", "both_wrong"))
        lines.append(rf"\textbf{{{name}}} & {text} & & & {v['n']} & {cells} \\")
    lines.append(r"\end{longtable}")
    table = "\n".join(lines)

    rows = []
    for e in entries:
        for d in e["donors"]:
            if (_main(d) and d["predicted"] != d["observed"]) or d["ambiguous"]:
                note = NEUTRON_NOTES.get((e["pdb"], d["donor"]), "--")
                observed = "?" if d["ambiguous"] else str(d["observed"])
                rows.append(f"{e['pdb']} & {tex(d['donor'])} & "
                            f"{', '.join(m.capitalize() for m in d['metals'])} & "
                            f"{_rule_list(d['rules'])} & {d['predicted']} & {observed} & "
                            f"{d['naive']} & {note} \\\\")
    disagreements = "\n".join([
        rf"\begin{{longtable}}{{@{{}}l l l l c c c {RL}p{{6.2cm}}@{{}}}}",
        r"\caption{Atoms of the main statistics on which the workflow with the metal-site "
        r"rules and the neutron structure disagree, and ambiguous positions (observed ``?''). "
        r"Number of hydrogens with the rules, observed (neutron) and without the "
        r"rules.}\label{tab:neutrondiff}\\",
        r"\toprule",
        r"PDB & Donor & M & Rules & With & Obs. & Without & Comment \\ \midrule",
        r"\endhead", r"\bottomrule", r"\endfoot",
        *rows, r"\end{longtable}"])

    rows = []
    for e in entries:
        for d in e["donors"]:
            if d["class"] == ZERO_UNINFORMATIVE and not d["ambiguous"]:
                rows.append(f"{e['pdb']} & {tex(d['donor'])} & {tex(d['category'])} & "
                            f"{', '.join(m.capitalize() for m in d['metals'])} & "
                            f"{_rule_list(d['rules'])} & {d['predicted']} & {d['naive']} \\\\")
    uninformative = "\n".join([
        r"\begin{longtable}{@{}l l l l l c c@{}}",
        r"\caption{Uninformative zeros: donors without any H/D atom in the neutron model whose "
        r"zero may mean ``not modelled'' (Cys S, hydroxyl O, water, carboxylate, ligand atoms). "
        r"They are not in the main statistics. Number of hydrogens in the result with and "
        r"without the rules.}\label{tab:neutronzero}\\",
        r"\toprule", r"PDB & Donor & Type & M & Rules & With & Without \\ \midrule",
        r"\endhead", r"\bottomrule", r"\endfoot", *rows, r"\end{longtable}"])
    skipped = [(e["pdb"], d) for e in entries for d in e.get("not_compared", [])]
    total = Counter(not_compared=len(skipped),
                    not_compared_single=sum(d["single_atom"] and d["category"] != "water"
                                            for _, d in skipped))
    rows = [f"{pdb} & {tex(d['donor'])} & {', '.join(m.capitalize() for m in d['metals'])} & "
            f"{_rule_list(d['rules'])} & {d['predicted']} & {d['naive']} \\\\"
            for pdb, d in skipped if d["single_atom"] and d["category"] != "water"]
    not_compared = "\n".join([
        r"\begin{tabular}{@{}llllcc@{}}", r"\toprule",
        r"PDB & Donor & M & Rules & H with rules & H without \\ \midrule",
        *(rows or [r"\multicolumn{6}{c}{\textit{none}} \\"]),
        r"\bottomrule", r"\end{tabular}"])
    return table, disagreements, uninformative, not_compared, total


def rules_accuracy_table(stats):
    lines = [r"\begin{longtable}{@{}l r r r r l l@{}}",
             r"\caption{Accuracy per rule on the atoms of the main statistics: atoms whose "
             r"\texttt{metal\_sites.json} lists an application of the rule (also an application "
             r"that kept the charge), and atoms without any rule. An atom touched by several rules "
             r"counts in each row, so the rows do not sum to the total. 95\,\% Clopper--Pearson "
             r"interval for ``correct with the rules'', assuming independent atoms, which copies "
             r"of a site are not.}\label{tab:rulesacc}\\",
             r"\toprule",
             r"Rule & $n$ & Entries & With & Without & 95\,\% CI (with) & \\ \midrule",
             r"\endhead", r"\bottomrule", r"\endfoot"]
    for r in stats["per_rule"]:
        lo, hi = r["ci_with"]
        rule = r"\R{" + r["rule"] + "}" if r["rule"] != "no rule applied" else "no rule applied"
        lines.append(f"{rule} & {r['n']} & {r['structures']} & {r['correct_with']} & "
                     f"{r['correct_without']} & {lo:.1f}--{hi:.1f}\\,\\% & "
                     f"{'' if r['interpretable'] else r'$n<5$, not interpretable'} \\\\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def _pct(v, key):
    return "--" if v.get(key) is None else f"{v[key]:.1f}"


def pipeline_tables(pipe):
    inf, allz = pipe["informative"], pipe["with_uninformative"]

    def ci(v):
        if "bootstrap" not in v:
            return "--"
        lo, hi = v["bootstrap"]["diff"]
        return f"{signed(v['diff'])} [{signed(lo)}, {signed(hi)}]"

    head = [r"\begin{longtable}{@{}l r r r l r r l r r r@{}}",
            r"\caption{Whole-pipeline benchmark on the neutron structures: protonatable groups of "
            r"all residues, HYDRA vs.\ the naive baseline (His HIE; Asp/Glu deprotonated; Lys, "
            r"Arg and N-terminus charged; C-terminus COO$^-$; Cys and Tyr neutral). Accuracy in "
            r"\%; $\Delta$: HYDRA $-$ naive in percentage points with the 95\,\% cluster "
            r"bootstrap interval over the entries. A: pH \webph; B: crystal growth pH of each entry "
            r"(Table~\ref{tab:pipeph}). Main columns: informative groups only (H/D modelled; His: "
            r"H/D on a ring N); last columns: uninformative zeros included. Near: a titratable "
            r"heavy atom within \pipenear~Å of a metal.}\label{tab:pipeline}\\",
            r"\toprule",
            r" & \multicolumn{4}{c}{A, pH \webph} & \multicolumn{3}{c}{B, crystal pH} & "
            r"\multicolumn{3}{c}{A, incl.\ zeros} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}",
            r"Group & $n$ & HYDRA & Naive & $\Delta$ [CI] & HYDRA & Naive & $\Delta$ [CI] & "
            r"$n$ & HYDRA & Naive \\ \midrule",
            r"\endhead", r"\bottomrule", r"\endfoot"]
    rows = []

    def row(name, a, b, z):
        rows.append(f"{name} & {a['n']} & {_pct(a, 'acc_with')} & {_pct(a, 'acc_without')} & "
                    f"{ci(a)} & {_pct(b, 'acc_with')} & {_pct(b, 'acc_without')} & {ci(b)} & "
                    f"{z['n']} & {_pct(z, 'acc_with')} & {_pct(z, 'acc_without')} \\\\")

    for group in inf["A"]["groups"]:
        row(tex(group), inf["A"]["groups"][group]["all"], inf["B"]["groups"][group]["all"],
            allz["A"]["groups"][group]["all"])
    rows.append(r"\midrule")
    row(r"\textbf{Total}", inf["A"]["total"], inf["B"]["total"], allz["A"]["total"])
    row(r"\quad near a metal", inf["A"]["near"], inf["B"]["near"], allz["A"]["near"])
    row(r"\quad far from metals", inf["A"]["far"], inf["B"]["far"], allz["A"]["far"])
    row(r"\quad His near", inf["A"]["groups"]["His"]["near"], inf["B"]["groups"]["His"]["near"],
        allz["A"]["groups"]["His"]["near"])
    row(r"\quad His far", inf["A"]["groups"]["His"]["far"], inf["B"]["groups"]["His"]["far"],
        allz["A"]["groups"]["His"]["far"])
    table = "\n".join(head + rows + [r"\end{longtable}"])

    cells = [f"{pdb} {value['pH']:.1f}" + ("" if value["recorded"] else "$^*$")
             for pdb, value in sorted(pipe["ph"].items())]
    ph = (r"\small " + "; ".join(cells) + r". $^*$No growth pH recorded, pH \webph{} used.")
    return table, ph


def signed(value, digits=1):
    """Signed number for running text and tables (proper minus sign)."""
    return f"$-${abs(value):.{digits}f}" if value < 0 else f"{value:.{digits}f}"


def xray_tables(rows):
    lines = [rf"\begin{{longtable}}{{@{{}}l {RL}p{{2.9cm}} c r r {RL}p{{2.1cm}} r r r@{{}}}}",
             r"\caption{Effect of the rules on X-ray structures (Section~\ref{sec:val}). "
             r"Donors: coordinating donors (unique sites in parentheses); $\Delta q$: "
             r"charges changed by the metal-site rules; Differ: donors whose hydrogen "
             r"count without the rules differs from the count with them; H$\to$M: donors "
             r"carrying a hydrogen with M--D--H $<90^\circ$.}\label{tab:val}\\",
             r"\toprule",
             r"PDB & Structure & Res. (Å) & Donors & $\Delta q$ & Rules applied & "
             r"\multicolumn{2}{c}{Without rules} & With \\",
             r"\cmidrule(lr){7-8}\cmidrule(l){9-9}",
             r" & & & & & & Differ & H$\to$M & H$\to$M \\ \midrule",
             r"\endhead", r"\bottomrule", r"\endfoot"]
    total = Counter()
    for r in rows:
        for k in ("contacts", "donors", "donors_unique", "charge_changes", "naive_differ",
                  "naive_differ_unique", "naive_pointing", "naive_pointing_unique",
                  "rules_pointing", "noncoord_changed", "noncoord_differ"):
            total[k] += r[k]
        res = f"{r['resolution']:.2f}" if r["resolution"] else "--"
        lines.append(
            f"{r['pdb']} {scite(r['pdb'])} & {tex(r['title'])} & {res} & "
            f"{r['donors']} ({r['donors_unique']}) & {r['charge_changes']} & "
            f"{', '.join(r['rules'])} & {r['naive_differ']} ({r['naive_differ_unique']}) & "
            f"{r['naive_pointing']} ({r['naive_pointing_unique']}) & {r['rules_pointing']} \\\\")
    lines.append(r"\midrule")
    lines.append(
        rf"\textbf{{Total}} & {len(rows)} entries & & {total['donors']} ({total['donors_unique']}) & "
        rf"{total['charge_changes']} & & \textbf{{{total['naive_differ']}}} "
        rf"({total['naive_differ_unique']}) & \textbf{{{total['naive_pointing']}}} "
        rf"({total['naive_pointing_unique']}) & \textbf{{{total['rules_pointing']}}} \\")
    lines.append(r"\end{longtable}")

    order = ["His N", "Cys S", "backbone N", "Tyr O", "Ser/Thr O", "carboxylate O",
             "water", "ligand", "other", NONCOORD]
    differ = Counter()
    differ_u = Counter()
    pointing = Counter()
    for r in rows:
        differ.update(r["differ_by_category"])
        differ_u.update(r["differ_by_category_unique"])
        pointing.update(r["pointing_by_category"])
    cat = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
           r"Donor & Differ & Differ (unique) & H$\to$M without rules \\", r"\midrule"]
    for c in order:
        if differ[c] or pointing[c] or c == NONCOORD:
            cat.append(f"{c} & {differ[c]} & {differ_u[c]} & {pointing[c]} \\\\")
    cat += [r"\midrule",
            f"Total & {sum(differ.values())} & {sum(differ_u.values())} & "
            f"{sum(pointing.values())} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines), "\n".join(cat), total


def formats_summary(rows):
    """Counts of the PDB/mmCIF comparison (validation.py, formats.json)"""
    return {"fmtentries": len(rows), "fmtsame": sum(r["same"] for r in rows),
            "fmtdiffer": ", ".join(r["pdb"] for r in rows if not r["same"]) or "none"}


SENSITIVITY_ROWS = [
    ("distance_tolerance", "Distance tolerance above the reference distance", "D2", "Å"),
    ("direction_angle", "Smallest X--D--M angle of a contact", "D3", "°"),
    ("ring_plane_angle", "Largest angle between D$\\rightarrow$M and the plane of a ring N", "D3", "°"),
    ("flip_margin", "Flip: misassigned atom closer to the metal by", "P10", "Å"),
    ("flip_angle", "Flip of Asn/Gln: smallest C--X--M angle", "P10", "°"),
    ("flip_plane", "Flip of His: metal from the ring plane", "P10", "Å"),
]


def sensitivity_table(result):
    lines = [rf"\begin{{longtable}}{{@{{}}{RL}p{{4.6cm}}l{RL}p{{2.6cm}}{RL}p{{7.2cm}}@{{}}}}",
             r"\caption{Sensitivity of the decisions to the thresholds: the metal-site step re-run "
             r"on its stored inputs with one value changed at a time (\texttt{sensitivity.py}). "
             r"Changed decisions: formal charges that differ from the run with the default values "
             r"and flips; in brackets the number of accepted contacts (default "
             rf"{result['contacts']}).}}\label{{tab:sensitivity}}\\",
             r"\toprule Quantity & Rule & Default; tested & Changed decisions \\ \midrule \endfirsthead",
             r"\toprule Quantity & Rule & Default; tested & Changed decisions \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for group, label, rule, unit in SENSITIVITY_ROWS:
        variants = [v for v in result["variants"] if v["group"] == group]
        if not variants:
            continue
        sep = "" if unit == "°" else "~"
        tested = ", ".join(v["value"] for v in variants)
        cells = []
        for v in variants:
            items = [f"{c['run']} {tex(c['atom'])} {num(c['default'], 0)} $\\rightarrow$ "
                     f"{num(c['variant'], 0)}" for c in v["changed"]]
            items += [f"{f['run']} {tex(f['residue'])} flip" for f in v["flips"]]
            text = "; ".join(items) if items else "none"
            cells.append(f"{v['value']}: {text} [{v['contacts']}]")
        lines.append(f"{label} & {rule} & {result['defaults'][group]}{sep}{unit}; {tested} & "
                     + r" \newline ".join(cells) + r" \\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def sensitivity_summary(result):
    variants = result["variants"]
    margins = result["margins"]

    def margin(key, digits):
        m = margins.get(key)
        return ("--", "--") if not m else (f"{m['value']:.{digits}f}", tex(m["contact"]))

    excess, angle, plane = margin("excess", 2), margin("angle", 0), margin("ring_plane", 0)
    return {
        "sensruns": len(result["runs"]), "sensentries": len(result["entries"]),
        "senscontacts": result["contacts"], "sensvariants": len(variants),
        "sensvariantschanged": sum(1 for v in variants if v["changed"] or v["flips"]),
        "sensmaxexcess": excess[0], "sensmaxexcesscontact": excess[1],
        "sensminangle": angle[0], "sensminanglecontact": angle[1],
        "sensmaxplane": plane[0], "sensmaxplanecontact": plane[1],
    }


# --------------------------------------------------------------------------
# Extended validation set and coverage of the rules
# --------------------------------------------------------------------------
TYPE_LABELS = {
    "lys_amine": "Lys NZ at a d/p-block ion",
    "amide_flip": "Asn/Gln amide N facing a metal",
    "his_flip": "His ring C facing a metal",
    "implausible_n": "Arg or Trp N at a metal",
    "ligand_thiol": "Ligand thiol",
    "ligand_phenol": "Ligand phenol or enol",
    "ligand_azole": "Ligand imidazole-type N",
    "ligand_amine": "Ligand amine",
    "ligand_nh": "Other ligand N--H",
}


def extended_type_table(extended):
    lines = [rf"\begin{{longtable}}{{@{{}}{RL}p{{4.6cm}}{RL}p{{2.2cm}}rrc{RL}p{{4.4cm}}@{{}}}}",
             r"\caption{Extended validation set: checks per type (passed/failed). The common checks "
             r"of every contact are the run, the contact (\R{D2}, \R{D3}) and, where the rules "
             r"can remove or turn the hydrogen, that none points at the metal; the checks of each "
             r"type are listed in \texttt{data/extended/expectations.json}.}\label{tab:exttypes}\\",
             r"\toprule Type & Rules & Entries & Contacts & Checks & Failed checks \\ \midrule \endfirsthead",
             r"\toprule Type & Rules & Entries & Contacts & Checks & Failed checks \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for kind, stats in extended["types"].items():
        failed = ", ".join(f"{tex(name.replace('_', ' '))} ({n})" for name, n in stats["failed_checks"].items())
        lines.append(f"{TYPE_LABELS.get(kind, tex(kind))} & \\footnotesize {tex(stats['rules'])} & "
                     f"{len(stats['entries'])} & {stats['contacts']} & {stats['passed']}/{stats['failed']} & "
                     f"\\footnotesize {failed or 'none'} \\\\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def extended_entry_table(extended):
    lines = [rf"\begin{{longtable}}{{@{{}}{RL}p{{1.5cm}}{RL}p{{3.6cm}}c{RL}p{{3.2cm}}{RL}p{{5.6cm}}@{{}}}}",
             r"\caption{Entries of the extended validation set (CIF runs): selected for the type in "
             r"bold, contacts of other types found in the entry also checked; the details of the "
             r"failed checks (first contact of each kind).}\label{tab:extentries}\\",
             r"\toprule Entry & Protein & Res. (Å) & Types (contacts) & Failed checks \\ \midrule \endfirsthead",
             r"\toprule Entry & Protein & Res. (Å) & Types (contacts) & Failed checks \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for entry in extended["entries"]:
        counts = Counter(c["type"] for c in entry["contacts"])
        kinds = ", ".join((rf"\textbf{{{tex(k)}}}" if k in entry["selected_for"] else tex(k)) + f" ({n})"
                          for k, n in counts.items())
        failures = {}
        for contact in entry["contacts"]:
            for name, result in contact["checks"].items():
                if not result["passed"]:
                    key = (contact["type"], name)
                    failures.setdefault(key, [tex(str(result["detail"])), 0])
                    failures[key][1] += 1
        if not entry["run"]:
            text = "run failed"
        else:
            text = r" \newline ".join(f"{tex(name.replace('_', ' '))}: {detail}"
                                       + (f" ({n}x)" if n > 1 else "")
                                       for (_, name), (detail, n) in failures.items()) or "none"
        protein = tex(entry["protein"][:60])
        lines.append(f"{entry['pdb']} {scite(entry['pdb'])} & \\footnotesize {protein} & "
                     f"{entry['resolution']:.2f} & \\footnotesize {kinds} & \\footnotesize {text} \\\\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def _first_run_rows(extended):
    """Checks that failed in the first run of the extended set or fail now although they
    passed then, grouped by entry, type, check and present outcome"""
    first = extended.get("first_run") or {"failed": [], "changed": []}
    now = {}
    for entry in extended["entries"]:
        for contact in entry["contacts"]:
            for name, result in contact["checks"].items():
                now[(entry["pdb"], contact["type"], contact["metal"], contact["donor"], name)] = result
    groups = {}
    for row in first["failed"]:
        current = now.get((row["pdb"], row["type"], row["metal"], row["donor"], row["check"]))
        outcome = "not evaluated" if current is None else ("passed" if current["passed"] else "failed")
        group = groups.setdefault((row["pdb"], row["type"], row["check"], outcome),
                                  {"n": 0, "first": row["detail"],
                                   "now": current["detail"] if current else ""})
        group["n"] += 1
    for row in first["changed"]:
        if row["first_run"] and not row["now"]:
            group = groups.setdefault((row["pdb"], row["type"], row["check"], "failed, passed before"),
                                      {"n": 0, "first": "passed", "now": row["detail"]})
            group["n"] += 1
    return groups


def extended_first_run_table(extended):
    lines = [rf"\begin{{longtable}}{{@{{}}l{RL}p{{2.4cm}}{RL}p{{2.2cm}}{RL}p{{4.6cm}}{RL}p{{4.7cm}}@{{}}}}",
             r"\caption{Checks of the extended validation set that failed in the first run, before any "
             r"rule was changed in response to the set, and their outcome with the present rules "
             r"(number of contacts in parentheses; detail of the first one).}\label{tab:extfirst}\\",
             r"\toprule Entry & Type & Check & First run & Now \\ \midrule \endfirsthead",
             r"\toprule Entry & Type & Check & First run & Now \\ \midrule \endhead",
             r"\bottomrule \endfoot"]
    for (pdb, kind, name, outcome), group in _first_run_rows(extended).items():
        count = f" ({group['n']})" if group["n"] > 1 else ""
        detail = f": {tex(str(group['now']))}" if group["now"] and outcome != "not evaluated" else ""
        lines.append(f"{pdb} & \\footnotesize {tex(kind.replace('_', ' '))} & "
                     f"\\footnotesize {tex(name.replace('_', ' '))}{count} & "
                     f"\\footnotesize {tex(str(group['first']))} & "
                     f"\\footnotesize \\textbf{{{outcome}}}{detail} \\\\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def coverage_table(extended):
    def entries(values):
        if values is None:
            return "--"
        return ", ".join(values) if values else r"\textit{none}"

    lines = [rf"\begin{{longtable}}{{@{{}}l{RL}p{{4.3cm}}c{RL}p{{4.4cm}}{RL}p{{4.2cm}}@{{}}}}",
             r"\caption{Rules for donor atoms exercised by the unit tests (number of tests), by the "
             r"CIF runs of the regression inputs and by the extended validation set (entries; at "
             r"most eight are listed).}\label{tab:coverage}\\",
             r"\toprule Rule & Title & Unit tests & Regression inputs & Extended set \\ \midrule \endfirsthead",
             r"\toprule Rule & Title & Unit tests & Regression inputs & Extended set \\ \midrule \endhead",
             r"\bottomrule \endfoot"]

    def shown(values):
        if not values:
            return entries(values)
        return ", ".join(values[:8]) + (f" and {len(values) - 8} more" if len(values) > 8 else "")

    for rule, row in extended["coverage"].items():
        lines.append(f"{rule} & \\footnotesize {tex(RULES[rule].title)} & {len(row['unit_tests'])} & "
                     f"\\footnotesize {shown(row['regression'])} & \\footnotesize {shown(row['extended'])} \\\\")
    lines.append(r"\end{longtable}")
    return "\n".join(lines)


def extended_summary(extended):
    contacts = [c for e in extended["entries"] for c in e["contacts"]]
    results = [r["passed"] for c in contacts for r in c["checks"].values()]
    coverage = extended["coverage"]
    no_regression = [r for r, row in coverage.items() if not row["regression"]]
    digest = extended["expectations_sha256"]
    first = extended.get("first_run") or {"types": {}, "date": ""}
    outcomes = Counter()
    for (_, _, _, outcome), group in _first_run_rows(extended).items():
        outcomes[outcome] += group["n"]
    return {
        "extfirstdate": first["date"],
        "extfirstpassed": sum(t["passed"] for t in first["types"].values()),
        "extfirstfailed": sum(t["failed"] for t in first["types"].values()),
        "extfirstnowpassed": outcomes["passed"],
        "extfirstnowfailed": outcomes["failed"],
        "extfirstnownoteval": outcomes["not evaluated"],
        "extnewfailed": outcomes["failed, passed before"],
        "extdate": extended["selection_date"],
        "extentries": len(extended["entries"]),
        "extfailedruns": sum(1 for e in extended["entries"] if not e["run"]),
        "extcontacts": len(contacts),
        "extpassed": sum(1 for r in results if r), "extfailed": sum(1 for r in results if not r),
        "exthash": digest[:12],
        "extexpunchanged": "unchanged" if extended["expectations_unchanged_since_selection"] else "changed",
        "extsearchentries": SELECTION.get("search", {}).get("entries", 0),
        "extpertype": SELECTION.get("per_type_limit", 0),
        "covrules": len(coverage),
        "covnoregression": len(no_regression),
        "covextonly": sum(1 for r in no_regression if coverage[r]["extended"]),
        "covnoreal": sum(1 for r in no_regression if not coverage[r]["extended"]),
        "covnoreallist": ", ".join(r for r in no_regression if not coverage[r]["extended"]) or "none",
    }


# --------------------------------------------------------------------------
# Macros
# --------------------------------------------------------------------------
def params() -> str:
    today = datetime.date.today().isoformat()
    return "\n".join([
        rf"\newcommand{{\pkgversion}}{{{WORKFLOW_VERSION}}}",
        rf"\newcommand{{\builddate}}{{{today}}}",
        rf"\newcommand{{\tol}}{{{DEFAULT_TOLERANCE:.2f}}}",
        rf"\newcommand{{\minangle}}{{{DEFAULT_MIN_ANGLE:.0f}}}",
        rf"\newcommand{{\minhangle}}{{{DEFAULT_MIN_H_ANGLE:.0f}}}",
        rf"\newcommand{{\minmetalocc}}{{{MIN_METAL_OCCUPANCY:.2f}}}",
        rf"\newcommand{{\nrules}}{{{len(RULES)}}}",
        rf"\newcommand{{\nrefs}}{{{len(REFERENCES)}}}",
        rf"\newcommand{{\nstructrefs}}{{{len(set(STRUCT_NUM.values()))}}}",
    ])


def paired_macros(prefix, v):
    """Macros of one paired statistic (validation.paired): n, b, c, both right/wrong,
    accuracies, difference with its bootstrap interval, McNemar p"""
    out = {f"{prefix}n": v["n"], f"{prefix}b": v["b"], f"{prefix}c": v["c"],
           f"{prefix}decisive": v["b"] + v["c"], f"{prefix}bothright": v["both_right"],
           f"{prefix}bothwrong": v["both_wrong"]}
    if v["n"]:
        out.update({f"{prefix}accwith": f"{v['acc_with']:.1f}",
                    f"{prefix}accwithout": f"{v['acc_without']:.1f}",
                    f"{prefix}diff": signed(v["diff"]),
                    f"{prefix}mcnemar": (r"$<0.001$" if v["mcnemar_p"] < 0.001
                                         else f"{v['mcnemar_p']:.2g}")})
    if "bootstrap" in v:
        bs = v["bootstrap"]
        out.update({f"{prefix}difflo": signed(bs["diff"][0]), f"{prefix}diffhi": signed(bs["diff"][1]),
                    f"{prefix}accwithlo": f"{bs['a'][0]:.1f}", f"{prefix}accwithhi": f"{bs['a'][1]:.1f}",
                    f"{prefix}accwithoutlo": f"{bs['b'][0]:.1f}",
                    f"{prefix}accwithouthi": f"{bs['b'][1]:.1f}"})
    return out


def neutron_macros(stats):
    m = {"valcommit": stats["commit"].split()[0][:7],
         "nboot": f"{stats['bootstrap']['resamples']:,}".replace(",", "\\,"),
         "bootseed": stats["bootstrap"]["seed"]}
    for prefix, key in (("neu", "donors"), ("neus", "sites"), ("neux", "without_8W6X"),
                        ("neuall", "with_uninformative"), ("neunc", "noncoord"),
                        ("thr", None)):
        v = stats["threshold"]["without_sensitive"] if key is None else stats[key]
        m.update(paired_macros(prefix, v))
    classes = stats["classes"]
    loo = stats["leave_one_out"]
    few = [r["rule"] for r in stats["per_rule"] if not r["interpretable"] and r["rule"][0] in "DPWLH"]
    ok = [r["rule"] for r in stats["per_rule"] if r["interpretable"] and r["rule"][0] in "DPWLH"]
    m.update({
        "neuobserved": classes.get(OBSERVED, 0), "neuinfzero": classes.get(ZERO_INFORMATIVE, 0),
        "neuuninf": classes.get(ZERO_UNINFORMATIVE, 0), "neuambiguous": stats["ambiguous"],
        "neunohd": stats["skipped"].get("residue without H/D", 0),
        "neunoncoordall": stats["noncoord_all"],
        "neuloomin": signed(loo["min"][1]), "neuloominpdb": loo["min"][0],
        "neuloomax": signed(loo["max"][1]), "neuloomaxpdb": loo["max"][0],
        "thrsensitive": stats["threshold"]["sensitive"],
        "thrsensitivedecisive": stats["threshold"]["sensitive_decisive"],
        "thranglemargin": f"{stats['thresholds']['angle_margin']:.0f}",
        "thrdistmargin": f"{stats['thresholds']['distance_margin']:.2f}",
        "neurulesfew": ", ".join(rf"\R{{{r}}}" for r in few) or "--",
        "neurulesok": ", ".join(rf"\R{{{r}}}" for r in ok) or "--",
        **{f"neuWone{k}": next((r[k] for r in stats["per_rule"] if r["rule"] == "W1"), 0)
           for k in ("n", "b", "c")},
        "neuWrules": ", ".join(rf"\R{{{r['rule']}}} ($n={r['n']}$)" for r in stats["per_rule"]
                               if r["rule"].startswith("W")) or "--",
    })
    return m


def pipeline_macros(pipe):
    m = {"pipenear": f"{pipe['near_metal']:.1f}",
         "pipenoph": ", ".join(p for p, v in sorted(pipe["ph"].items()) if not v["recorded"])}
    for setting in ("A", "B"):
        inf = pipe["informative"][setting]
        s = setting
        for name, v in (("", inf["total"]), ("near", inf["near"]), ("far", inf["far"]),
                        ("hisfar", inf["groups"]["His"]["far"]),
                        ("hisnear", inf["groups"]["His"]["near"])):
            m.update({f"pipe{name}n{s}": v["n"], f"pipe{name}H{s}": _pct(v, "acc_with"),
                      f"pipe{name}N{s}": _pct(v, "acc_without")})
            if "bootstrap" in v:
                m.update({f"pipe{name}diff{s}": signed(v["diff"]),
                          f"pipe{name}difflo{s}": signed(v["bootstrap"]["diff"][0]),
                          f"pipe{name}diffhi{s}": signed(v["bootstrap"]["diff"][1])})
        allz = pipe["with_uninformative"][setting]
        for name, v in (("all", allz["total"]), ("allnear", allz["near"]), ("allfar", allz["far"])):
            m.update({f"pipe{name}n{s}": v["n"], f"pipe{name}H{s}": _pct(v, "acc_with"),
                      f"pipe{name}N{s}": _pct(v, "acc_without")})
    return m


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

    needed = ("validation.json", "neutron.json", "neutron_stats.json", "formats.json",
              "pipeline.json", "sensitivity.json")
    missing = [name for name in needed if not (GEN / name).exists()]
    if missing:
        raise SystemExit(f"generated/{', '.join(missing)} missing: run validation.py, "
                         "pipeline_benchmark.py and sensitivity.py first")
    # the extended set needs data/extended/expectations.json (not in the repository yet);
    # without generated/extended.json its section is left out of the PDF
    has_extended = (GEN / "extended.json").exists()
    GEN.mkdir(exist_ok=True)
    for cat in CATEGORIES:
        (GEN / f"rules_{cat}.tex").write_text(rules_table(cat))
    (GEN / "distances.tex").write_text(distance_table())
    (GEN / "proxies.tex").write_text(proxy_table())
    (GEN / "pka.tex").write_text(pka_table())
    (GEN / "acidity.tex").write_text(acidity_table())
    (GEN / "radii.tex").write_text(radii_table())
    (GEN / "thresholds.tex").write_text(threshold_table())

    neutron = json.loads((GEN / "neutron.json").read_text())
    stats = json.loads((GEN / "neutron_stats.json").read_text())
    n_table, n_diff, n_zero, n_skipped, n_total = neutron_tables(neutron, stats)
    (GEN / "neutron.tex").write_text(n_table)
    (GEN / "neutron_diff.tex").write_text(n_diff)
    (GEN / "neutron_zero.tex").write_text(n_zero)
    (GEN / "neutron_not_compared.tex").write_text(n_skipped)
    (GEN / "rules_accuracy.tex").write_text(rules_accuracy_table(stats))
    formats = json.loads((GEN / "formats.json").read_text())
    sensitivity = json.loads((GEN / "sensitivity.json").read_text())
    (GEN / "sensitivity.tex").write_text(sensitivity_table(sensitivity))
    extended = None
    if has_extended:
        extended = json.loads((GEN / "extended.json").read_text())
        (GEN / "extended_types.tex").write_text(extended_type_table(extended))
        (GEN / "extended_entries.tex").write_text(extended_entry_table(extended))
        (GEN / "extended_first_run.tex").write_text(extended_first_run_table(extended))
        (GEN / "coverage.tex").write_text(coverage_table(extended))
    else:
        for name in ("extended_types.tex", "extended_entries.tex", "extended_first_run.tex",
                     "coverage.tex"):
            (GEN / name).unlink(missing_ok=True)
    xray = json.loads((GEN / "validation.json").read_text())
    x_table, x_cat, x_total = xray_tables(xray)
    (GEN / "validation.tex").write_text(x_table)
    (GEN / "categories.tex").write_text(x_cat)
    pipe = json.loads((GEN / "pipeline.json").read_text())
    p_table, p_ph = pipeline_tables(pipe)
    (GEN / "pipeline.tex").write_text(p_table)
    (GEN / "pipeline_ph.tex").write_text(p_ph)

    macros = {
        "valentries": len(xray), "valdonors": x_total["donors"],
        "valdonorsunique": x_total["donors_unique"],
        "valdiffer": x_total["naive_differ"], "valdifferunique": x_total["naive_differ_unique"],
        "valpointing": x_total["naive_pointing"],
        "valpointingunique": x_total["naive_pointing_unique"],
        "valnoncoord": x_total["noncoord_changed"], "valnoncoorddiffer": x_total["noncoord_differ"],
        "neuentries": len(neutron), "neuremoved": len(REDUNDANT_NEUTRON),
        "neuselected": len(neutron) + len(REDUNDANT_NEUTRON),
        "ambiglo": f"{AMBIGUOUS[0]:.2f}", "ambighi": f"{AMBIGUOUS[1]:.2f}",
        "pointangle": f"{POINTING_ANGLE:.0f}", "webph": f"{DEFAULT_PH:.1f}",
        "neunotcompared": n_total["not_compared"],
        "neunotcomparedsingle": n_total["not_compared_single"],
        "ringangle": f"{RING_MAX_OUT_OF_PLANE_ANGLE:.0f}",
        **formats_summary(formats), **sensitivity_summary(sensitivity),
        **(extended_summary(extended) if has_extended else {}),
    }
    macros.update(neutron_macros(stats))
    macros.update(pipeline_macros(pipe))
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
    subprocess.run([args.tectonic, "-X", "compile",
                    "metal_protonation_rules.tex"], cwd=DOCS, check=True)
    print("written", DOCS / "metal_protonation_rules.pdf")


if __name__ == "__main__":
    main()

"""
Build ``docs/metal_rules/metal_protonation_rules.pdf``.

All tables (rules, reference distances, radii, pKa values, validation,
bibliographies) are generated from hydra_workflow.services.metal_protonation
and from the validation results (generated/*.json, written by validation.py),
so the document always describes exactly what the code does.

Usage (from the repository root, environment of the workflow active)::

    python docs/metal_rules/build_docs.py [--tectonic PATH]

Requires the ``tectonic`` LaTeX engine (not a Python package, e.g. conda-forge)
on PATH or given with ``--tectonic``; the workflow itself does not need it.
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
    BRIDGE_TOLERANCE,
    COVALENT_RADII,
    DEFAULT_MIN_ANGLE,
    DEFAULT_MIN_H_ANGLE,
    DEFAULT_TOLERANCE,
    FALLBACK_PKA1,
    GROUP_PKA,
    IONIC_PROXY,
    METAL_CLASS,
    PKW,
    PROXY_DISTANCES,
    REFERENCE_DISTANCES,
    SHANNON_RADII,
    DonorType,
)
from hydra_workflow.services.metal_protonation.rules import CATEGORIES  # noqa: E402
from validation import NEUTRON, XRAY  # noqa: E402

WORKFLOW_VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]

ORIGIN = {"literature": "L", "tool": "T", "derived": "D"}
STRUCTURES = {pdb: record for pdb, record in
              json.loads((DOCS / "data" / "structure_references.json").read_text()).items()
              if pdb in NEUTRON or pdb in XRAY}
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
    entry = f"{tex(authors)} ({year}). {tex(title)}. \\textit{{{tex(source)}}}"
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
    labels = {"alcohol": "Alcohol (ethanol), P6, L7", "tyrosine": "Tyr side chain, P5",
              "phenol": "Phenol, L6", "sulfonamide": "Sulfonamide (benzenesulfonamide), L5"}
    lines = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
             r"Group & p$K_\mathrm{a}$ & Source \\", r"\midrule"]
    rows = [(labels[k], f"{v:.1f}", cite([s])) for k, (v, s) in GROUP_PKA.items()]
    rows.append((r"Water, p$K_\mathrm{w}$", f"{PKW:.1f}", "--"))
    rows += [(f"Fallback p$K_\\mathrm{{a1}}$, {cls.value}", f"{v:.1f}", "--")
             for cls, v in FALLBACK_PKA1.items()]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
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
    ("8W6X", "S/CYS 17/SG"): r"H (occupancy 0.5) shared with the Gly19 amide, described by "
                             r"the authors as delocalised",
}


def _rule_list(rules):
    return ", ".join(rules) if rules else "--"


def neutron_tables(entries):
    lines = [rf"\begin{{longtable}}{{@{{}}l {RL}p{{5.7cm}} c {RL}p{{1.9cm}} r r r@{{}}}}",
             r"\caption{Comparison with neutron structures: metal-bound donors whose "
             r"H/D atoms are modelled. Number of donors with the same number of H/D "
             r"atoms as in the result of the workflow with and without the metal-site "
             r"rules (positions with summed occupancy $\ge 0.65$ counted; ambiguous "
             r"occupancies of 0.35--0.65 excluded).}\label{tab:neutron}\\",
             r"\toprule",
             r"PDB & Structure & Res. (Å) & Metals & Donors & With rules & Without \\ \midrule",
             r"\endhead", r"\bottomrule", r"\endfoot"]
    total = Counter()
    unique = {}
    for e in entries:
        clear = [d for d in e["donors"] if not d["ambiguous"]]
        agree = sum(d["predicted"] == d["observed"] for d in clear)
        agree_naive = sum(d["naive"] == d["observed"] for d in clear)
        total.update(donors=len(clear), agree=agree, naive=agree_naive,
                     ambiguous=len(e["donors"]) - len(clear))
        for d in clear:
            unique.setdefault((e["pdb"], d["key"]), d)
        res = f"{e['resolution']:.2f}" if e["resolution"] else "--"
        lines.append(f"{e['pdb']} {scite(e['pdb'])} & {tex(e['title'])} & {res} & "
                     f"{', '.join(m.capitalize() for m in e['metals'])} & {len(clear)} & "
                     f"{agree} & {agree_naive} \\\\")
    u = list(unique.values())
    total.update(u_donors=len(u), u_agree=sum(d["predicted"] == d["observed"] for d in u),
                 u_naive=sum(d["naive"] == d["observed"] for d in u))
    lines.append(r"\midrule")
    lines.append(rf"\textbf{{Total}} & {len(entries)} entries & & & {total['donors']} & "
                 rf"\textbf{{{total['agree']}}} & \textbf{{{total['naive']}}} \\")
    lines.append(rf"\textbf{{Unique}} & copies of a site merged & & & {total['u_donors']} & "
                 rf"\textbf{{{total['u_agree']}}} & \textbf{{{total['u_naive']}}} \\")
    lines.append(r"\end{longtable}")
    table = "\n".join(lines)

    rows = []
    for e in entries:
        for d in e["donors"]:
            if d["predicted"] != d["observed"] or d["ambiguous"]:
                note = NEUTRON_NOTES.get((e["pdb"], d["donor"]), "--")
                observed = "?" if d["ambiguous"] else str(d["observed"])
                rows.append(f"{e['pdb']} & {tex(d['donor'])} & "
                            f"{', '.join(m.capitalize() for m in d['metals'])} & "
                            f"{_rule_list(d['rules'])} & {d['predicted']} & {observed} & "
                            f"{d['naive']} & {note} \\\\")
    disagreements = "\n".join([
        rf"\begin{{longtable}}{{@{{}}l l l l c c c {RL}p{{6.2cm}}@{{}}}}",
        r"\caption{Donors on which the workflow with the metal-site rules and the "
        r"neutron structure disagree, and ambiguous positions (observed ``?''). "
        r"Number of hydrogens with the rules, observed (neutron) and without the "
        r"rules.}\label{tab:neutrondiff}\\",
        r"\toprule",
        r"PDB & Donor & M & Rules & With & Obs. & Without & Comment \\ \midrule",
        r"\endhead", r"\bottomrule", r"\endfoot",
        *rows, r"\end{longtable}"])
    return table, disagreements, total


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
                  "rules_pointing"):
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
             "water", "ligand", "other"]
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
        if differ[c] or pointing[c]:
            cat.append(f"{c} & {differ[c]} & {differ_u[c]} & {pointing[c]} \\\\")
    cat += [r"\midrule",
            f"Total & {sum(differ.values())} & {sum(differ_u.values())} & "
            f"{sum(pointing.values())} \\\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines), "\n".join(cat), total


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
        rf"\newcommand{{\bridgetol}}{{{BRIDGE_TOLERANCE:.1f}}}",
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
    parser.add_argument("--tectonic", default=shutil.which("tectonic") or "tectonic")
    args = parser.parse_args()

    if not (GEN / "validation.json").exists() or not (GEN / "neutron.json").exists():
        raise SystemExit("generated/neutron.json or validation.json missing: run validation.py first")
    GEN.mkdir(exist_ok=True)
    for cat in CATEGORIES:
        (GEN / f"rules_{cat}.tex").write_text(rules_table(cat))
    (GEN / "distances.tex").write_text(distance_table())
    (GEN / "proxies.tex").write_text(proxy_table())
    (GEN / "pka.tex").write_text(pka_table())
    (GEN / "acidity.tex").write_text(acidity_table())
    (GEN / "radii.tex").write_text(radii_table())

    neutron = json.loads((GEN / "neutron.json").read_text())
    n_table, n_diff, n_total = neutron_tables(neutron)
    (GEN / "neutron.tex").write_text(n_table)
    (GEN / "neutron_diff.tex").write_text(n_diff)
    xray = json.loads((GEN / "validation.json").read_text())
    x_table, x_cat, x_total = xray_tables(xray)
    (GEN / "validation.tex").write_text(x_table)
    (GEN / "categories.tex").write_text(x_cat)

    def pct(a, b):
        return f"{100 * a / b:.0f}" if b else "0"

    macros = {
        "valentries": len(xray), "valdonors": x_total["donors"],
        "valdonorsunique": x_total["donors_unique"],
        "valdiffer": x_total["naive_differ"], "valdifferunique": x_total["naive_differ_unique"],
        "valpointing": x_total["naive_pointing"],
        "valpointingunique": x_total["naive_pointing_unique"],
        "neuentries": len(neutron), "neudonors": n_total["donors"],
        "neuagree": n_total["agree"], "neunaive": n_total["naive"],
        "neuagreepct": pct(n_total["agree"], n_total["donors"]),
        "neunaivepct": pct(n_total["naive"], n_total["donors"]),
        "neuunique": n_total["u_donors"], "neuuagree": n_total["u_agree"],
        "neuunaive": n_total["u_naive"],
        "neuuagreepct": pct(n_total["u_agree"], n_total["u_donors"]),
        "neuunaivepct": pct(n_total["u_naive"], n_total["u_donors"]),
        "neuambiguous": n_total["ambiguous"],
        "neudisagree": n_total["donors"] - n_total["agree"],
    }
    (GEN / "params.tex").write_text(
        params() + "\n" + cite_macros() + "\n"
        + "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
    (GEN / "references.tex").write_text(bibliography())
    (GEN / "structures.tex").write_text(structure_bibliography())

    subprocess.run([args.tectonic, "-X", "compile",
                    "metal_protonation_rules.tex"], cwd=DOCS, check=True)
    print("written", DOCS / "metal_protonation_rules.pdf")


if __name__ == "__main__":
    main()

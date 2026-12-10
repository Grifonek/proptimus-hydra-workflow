"""
Regression check, step 3: chemical invariants of every result of an output tree.

Steps 1 and 2 (run_workflow.sh, compare.sh) keep the results byte-identical, which also keeps their
errors. This step checks every run ``<ID>/<stem>_<ext>/`` of TREE (default: test_structures/after)
against its input ``inputs/<ID>/<stem>.<ext>`` and fails on a violation of an invariant that is not
listed, with a reviewed reason, in ``known_violations.tsv`` (next to this script).

Checks (the check id is the second column of the TSV):

- ``valence`` (CIF results): atoms RDKit reports in a valence or kekulization problem
  (``Chem.DetectChemistryProblems``), bonds from ``_chem_comp_bond`` (aromatic flag as biotite reads
  it) and ``_struct_conn``, metal coordination bonds and bonds of unknown order dropped.
- ``charge_h`` (CIF results): a non-metal atom with radical electrons (fewer bonds + H than its
  formal charge allows, e.g. a neutral N with two bonds; aromatic bonds counted as their Kekule
  single/double bond); an H not bonded to exactly one atom; an
  element RDKit does not know; a formal charge with ``|q| > 3``. An atom whose only missing bonds
  are dropped bonds of unknown order is reported as unchecked, not failed.
- ``residue_set`` (CIF and PDB results): residue positions (author chain, number, insertion code)
  of model 1 of the input (all altlocs) minus the positions the run logged as removed (unlabelled
  alternatives, residues only in alternate locations not chosen) must be exactly the positions of
  the result; a residue may change its name only within the His family and DOD -> HOH (not compared
  where the run logged a microheterogeneity choice). Logged removals are counted, never failed.
- ``clash_heavy`` (CIF and PDB results): two heavy atoms closer than 2.2 A.
- ``clash_h`` (CIF and PDB results): H...heavy closer than 1.3 A, H...H closer than 1.0 A.
- ``clash_conformer`` (CIF and PDB results): a clash (thresholds of clash_heavy / clash_h) of two
  atoms from the input that the conformer selection put together: one has an altloc label and the
  other none or another letter (the unlabelled atom may belong to a conformer that was removed).

Clashes exclude bonded and 1-3 pairs (``_chem_comp_bond`` / ``_struct_conn``; for PDB results the
templates of biotite's CCD via ``connect_via_residue_names`` plus CONECT, never bonds inferred from
distances; peptide and phosphodiester links between residues consecutive in label_seq_id, or in
the residue order of a PDB chain, also across a numbering skip) and every pair with a metal. An atom is from the input if an atom of model 1 of the input
(any altloc) lies within 0.002 A of it; a pair of two atoms from the input without altloc labels or
with the same label (one conformer of the deposited model) is an input clash, which is counted per run
and never fails; any other pair of two input atoms is a clash_conformer finding. PDB residues whose atoms get no template bonds are counted as
unchecked; pairs inside one of them are skipped.

Before the checks a self-test mutates a real CIF result in memory (Lys NZ charge set to 0, a Ser HG
deleted, a heavy atom moved 1.0 A from a non-bonded neighbour, the same pair as an input pair of an
altloc atom and an unlabelled one, a residue dropped) and fails unless each check reports its mutation.

known_violations.tsv: ``run<TAB>check<TAB>key<TAB>reason`` per finding, a header line, ``#`` comments.
A finding passes only if its (run, check, key) is listed with a reason other than UNREVIEWED; listed
lines of a run of the tree that no longer occur are printed as fixed, without failing.
``--write-known`` rewrites the TSV from the current findings, keeping the reasons of lines that still
occur, marking new lines UNREVIEWED (which fail until a person writes the reason) and leaving the
lines of runs that are not in the tree untouched.

Exit codes: 0 passed (prints INVARIANTS PASSED), 1 unlisted or UNREVIEWED violation or self-test
failure (INVARIANTS FAILED), 2 wrong call, I/O error or no CIF result the self-test can use.

Usage (from the repository root, environment of the workflow active)::

    python test_structures/check_invariants.py [TREE] [--inputs DIR] [--write-known]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import biotite.structure as struc
from biotite.structure.info import link_type
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.interface.rdkit import to_mol
from rdkit import Chem, RDLogger
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hydra_workflow.contract import apply_struct_conn_bond_orders  # noqa: E402
from hydra_workflow.services.metal_protonation.data import METAL_CLASS  # noqa: E402

KNOWN = HERE / "known_violations.tsv"
HEADER = "run\tcheck\tkey\treason"
UNREVIEWED = "UNREVIEWED"

HEAVY_CLASH = 2.2  # A, heavy...heavy
H_HEAVY_CLASH = 1.3  # A, H...heavy
H_H_CLASH = 1.0  # A, H...H
SAME_ATOM = 0.002  # A, an output atom this close to an input atom is from the input
MAX_CHARGE = 3

CHECKS = ("valence", "charge_h", "residue_set", "clash_heavy", "clash_h", "clash_conformer")
DROPPED_BOND_TYPES = [struc.BondType.COORDINATION, struc.BondType.ANY]
AROMATIC_TO_KEKULE = {
    struc.BondType.AROMATIC_SINGLE: struc.BondType.SINGLE,
    struc.BondType.AROMATIC_DOUBLE: struc.BondType.DOUBLE,
    struc.BondType.AROMATIC_TRIPLE: struc.BondType.TRIPLE,
}
HIS_NAMES = {"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"}
METALS = frozenset(METAL_CLASS)
REMOVED_PREFIXES = (
    "Unlabelled alternative removed:",
    "Residue exists only in alternate locations that were not chosen, it is removed",
)
MICROHETEROGENEITY = "Microheterogeneity: one component chosen"


class UsageError(Exception):
    pass


def canonical(res_name: str) -> str:
    """Residue name with the intended renames of the workflow undone."""
    if res_name in HIS_NAMES:
        return "HIS"
    if res_name == "DOD":
        return "HOH"
    return res_name


@dataclass(frozen=True)
class Finding:
    run: str
    check: str
    key: str
    detail: str = ""


@dataclass
class Input:
    names: dict  # position -> set of canonical residue names (all altlocs)
    tree: cKDTree
    alt: np.ndarray  # altloc label per atom of the tree, "" without one


@dataclass
class Run:
    name: str  # <ID>/<stem>_<ext>
    ext: str
    atoms: struc.AtomArray  # model 1 of the result, with bonds and charges
    input: Input
    removed: set = field(default_factory=set)  # positions logged as removed
    microheterogeneous: set = field(default_factory=set)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def position(chain, number, ins) -> tuple[str, str, str]:
    return (str(chain), str(number), str(ins).strip())


def residue_label(atoms, i) -> str:
    ins = str(atoms.ins_code[i]).strip()
    return f"{atoms.chain_id[i]}/{atoms.res_name[i]} {atoms.res_id[i]}{ins}"


def atom_label(atoms, i) -> str:
    return f"{residue_label(atoms, i)}/{atoms.atom_name[i]}"


def pair_key(atoms, i, j) -> str:
    return " ".join(sorted((atom_label(atoms, i), atom_label(atoms, j))))


def elements(atoms) -> np.ndarray:
    return np.char.upper(atoms.element.astype(str))


def read_input(path: Path) -> Input:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if path.suffix == ".cif":
            atoms = pdbx.get_structure(pdbx.CIFFile.read(str(path)), model=1, altloc="all",
                                       use_author_fields=True)
        else:
            atoms = pdb.PDBFile.read(str(path)).get_structure(model=1, altloc="all")
    names = defaultdict(set)
    for chain, number, ins, name in zip(atoms.chain_id, atoms.res_id, atoms.ins_code,
                                        atoms.res_name):
        names[position(chain, number, ins)].add(canonical(str(name)))
    alt = np.array([str(a).strip() for a in atoms.altloc_id], dtype=object)
    alt[np.isin(alt, [".", "?"])] = ""
    return Input(names=dict(names), tree=cKDTree(atoms.coord), alt=alt)


_LINK_KIND: dict = {}


def link_kind(res_name: str) -> str | None:
    cache = _LINK_KIND
    if res_name not in cache:
        link = (link_type(res_name) or "").upper()
        cache[res_name] = ("peptide" if "PEPTIDE LINKING" in link
                           else "nucleotide" if "DNA LINKING" in link or "RNA LINKING" in link
                           else None)
    return cache[res_name]


def polymer_links(atoms, sequence) -> struc.BondList:
    """Peptide (C-N) and phosphodiester (O3'-P) bonds between consecutive residues of a chain
    whose sequence index increases by one. biotite links residues only when their numbers are
    consecutive, so a numbering skip without a gap (e.g. antibody numbering) would lose the bond."""
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    bonds = []
    for a, b, c in zip(starts[:-2], starts[1:-1], starts[2:]):
        if atoms.chain_id[a] != atoms.chain_id[b] or sequence[a] < 0 \
                or sequence[b] - sequence[a] != 1:
            continue
        kind = link_kind(canonical(str(atoms.res_name[a])))
        if kind is None or kind != link_kind(canonical(str(atoms.res_name[b]))):
            continue
        first, second = ("C", "N") if kind == "peptide" else ("O3'", "P")
        i = np.flatnonzero(atoms.atom_name[a:b] == first)
        j = np.flatnonzero(atoms.atom_name[b:c] == second)
        if len(i) and len(j):
            bonds.append((a + i[0], b + j[0], struc.BondType.SINGLE))
    return struc.BondList(atoms.array_length(), np.array(bonds, dtype=np.int64).reshape(-1, 3))


def read_result(path: Path) -> struc.AtomArray:
    """Model 1 of a result with its bonds: CIF from _chem_comp_bond and _struct_conn (orders from
    pdbx_value_order, which biotite ignores); PDB from CONECT plus the templates of biotite's CCD
    under the CCD residue names. Polymer links follow label_seq_id (CIF) or the residue order of a
    chain (PDB, used for clashes only)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if path.suffix == ".cif":
            block = pdbx.CIFFile.read(str(path)).block
            atoms = pdbx.get_structure(block, model=1, include_bonds=True,
                                       extra_fields=["charge"], use_author_fields=True)
            apply_struct_conn_bond_orders(block, atoms)  # biotite ignores pdbx_value_order
            label = block["atom_site"]["label_seq_id"].as_array(str)
            if len(label) != atoms.array_length():
                raise UsageError(f"{path}: atom_site rows do not match model 1")
            sequence = np.array([int(x) if x.lstrip("-").isdigit() else -1 for x in label])
        else:
            atoms = pdb.PDBFile.read(str(path)).get_structure(model=1, include_bonds=True,
                                                             extra_fields=["charge"])
            renamed = atoms.copy()
            renamed.res_name = np.array([canonical(str(n)) for n in atoms.res_name])
            atoms.bonds = atoms.bonds.merge(struc.connect_via_residue_names(renamed))
            starts = struc.get_residue_starts(atoms)
            sequence = np.repeat(np.arange(len(starts)), np.diff(np.append(starts,
                                                                           atoms.array_length())))
    atoms.bonds = atoms.bonds.merge(polymer_links(atoms, sequence))
    return atoms


def read_log(path: Path) -> tuple[set, set]:
    """(positions logged as removed, positions with a logged microheterogeneity choice)"""
    removed, micro = set(), set()
    for event in json.loads(path.read_text()).get("events", []):
        data = event.get("data") or {}
        message = event.get("message", "")
        if message.startswith(REMOVED_PREFIXES):
            target = removed
        elif message == MICROHETEROGENEITY:
            target = micro
        else:
            continue
        target.add(position(data["chain_id"], data["residue_number"],
                            data.get("insertion_code", "")))
    return removed, micro


def find_runs(tree: Path, inputs: Path) -> list[tuple[str, Path, Path, Path]]:
    """(run name, result, input, run log) for every run dir of the tree"""
    runs = []
    for folder in sorted(p for p in tree.glob("*/*_*") if p.is_dir()):
        stem, _, ext = folder.name.rpartition("_")
        if ext not in ("cif", "pdb"):
            continue
        name = f"{folder.parent.name}/{folder.name}"
        result = folder / "main_results" / f"MAIN_RESULT.{ext}"
        source = inputs / folder.parent.name / f"{stem}.{ext}"
        log = folder / "analysis" / "run_log.json"
        for path in (result, source, log):
            if not path.is_file():
                raise UsageError(f"{name}: {path} missing")
        runs.append((name, result, source, log))
    if not runs:
        raise UsageError(f"no run dirs <ID>/<stem>_<ext>/ under {tree}")
    return runs


def load_run(name, result, source, log) -> Run:
    removed, micro = read_log(log)
    return Run(name=name, ext=result.suffix[1:], atoms=read_result(result),
               input=read_input(source), removed=removed, microheterogeneous=micro)


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def kept_bonds(atoms) -> struc.AtomArray:
    """Copy of atoms without coordination bonds and bonds of unknown order"""
    bonds = atoms.bonds.as_array()
    bonds = bonds[~np.isin(bonds[:, 2], DROPPED_BOND_TYPES)]
    atoms = atoms.copy()
    atoms.bonds = struc.BondList(atoms.array_length(), bonds)
    return atoms


def rdkit_mol(atoms, kekule=False):
    """RDKit molecule with explicit H only; kekule: aromatic single/double bonds of
    _chem_comp_bond as plain single/double bonds (RDKit counts an aromatic bond as 1.5)"""
    RDLogger.DisableLog("rdApp.*")
    atoms = kept_bonds(atoms)
    if kekule:
        bonds = atoms.bonds.as_array()
        for aromatic, plain in AROMATIC_TO_KEKULE.items():
            bonds[bonds[:, 2] == aromatic, 2] = plain
        atoms.bonds = struc.BondList(atoms.array_length(), bonds)
    return to_mol(atoms, explicit_hydrogen=True)


def check_valence(run: Run) -> list[Finding]:
    atoms = run.atoms
    found = {}
    for problem in Chem.DetectChemistryProblems(rdkit_mol(atoms)):
        indices = []
        if hasattr(problem, "GetAtomIdx"):
            indices.append(problem.GetAtomIdx())
        if hasattr(problem, "GetAtomIndices"):
            indices.extend(problem.GetAtomIndices())
        for i in indices:
            key = f"{atom_label(atoms, i)} {problem.GetType()}"
            found[key] = Finding(run.name, "valence", key, f"charge {int(atoms.charge[i]):+d}")
    return list(found.values())


def check_charge_h(run: Run) -> tuple[list[Finding], list[str]]:
    """(findings, labels of atoms left unchecked)"""
    atoms = run.atoms
    el = elements(atoms)
    findings, unchecked = [], []
    table = Chem.GetPeriodicTable()
    unknown = set()
    for e in sorted(set(el)):
        try:
            table.GetAtomicNumber(e.capitalize())
        except RuntimeError:
            unknown.add(e)
    for i in range(atoms.array_length()):
        label = atom_label(atoms, i)
        if el[i] in unknown:
            findings.append(Finding(run.name, "charge_h", f"{label} unknown-element:{el[i]}"))
        if abs(int(atoms.charge[i])) > MAX_CHARGE:
            findings.append(Finding(run.name, "charge_h", f"{label} charge:{int(atoms.charge[i]):+d}"))
    if unknown:
        return findings, unchecked

    all_bonds = atoms.bonds.as_array()
    covalent = all_bonds[all_bonds[:, 2] != struc.BondType.COORDINATION]
    any_order = all_bonds[all_bonds[:, 2] == struc.BondType.ANY]
    degree = np.bincount(covalent[:, :2].ravel(), minlength=atoms.array_length())
    has_any = np.zeros(atoms.array_length(), bool)
    has_any[any_order[:, :2].ravel()] = True
    for i in np.flatnonzero(el == "H"):
        if degree[i] != 1:
            findings.append(Finding(run.name, "charge_h",
                                    f"{atom_label(atoms, i)} H-bonds:{degree[i]}"))

    mol = rdkit_mol(atoms, kekule=True)
    mol.UpdatePropertyCache(strict=False)
    Chem.AssignRadicals(mol)
    for i in range(mol.GetNumAtoms()):
        radicals = mol.GetAtomWithIdx(i).GetNumRadicalElectrons()
        if not radicals or el[i] in METALS:
            continue
        if has_any[i]:
            unchecked.append(atom_label(atoms, i))
            continue
        findings.append(Finding(run.name, "charge_h", f"{atom_label(atoms, i)} radical",
                                f"charge {int(atoms.charge[i]):+d}, {radicals} radical electron(s)"))
    return findings, unchecked


def check_residue_set(run: Run) -> list[Finding]:
    atoms = run.atoms
    output = {}
    for i in struc.get_residue_starts(atoms):
        output.setdefault(position(atoms.chain_id[i], atoms.res_id[i], atoms.ins_code[i]),
                          str(atoms.res_name[i]))
    expected = {p: names for p, names in run.input.names.items() if p not in run.removed}
    findings = []

    def label(pos, name):
        return f"{pos[0]}/{name} {pos[1]}{pos[2]}"

    for pos, names in expected.items():
        if pos not in output:
            findings.append(Finding(run.name, "residue_set",
                                    f"{label(pos, '/'.join(sorted(names)))} missing"))
    for pos, name in output.items():
        if pos not in run.input.names:
            findings.append(Finding(run.name, "residue_set", f"{label(pos, name)} extra"))
        elif pos in expected and pos not in run.microheterogeneous \
                and canonical(name) not in expected[pos]:
            old = "/".join(sorted(expected[pos]))
            findings.append(Finding(run.name, "residue_set",
                                    f"{label(pos, old)} renamed {old}->{name}"))
    return findings


def unchecked_residues(run: Run) -> set[int]:
    """Residue starts of PDB results whose non-metal atoms get no bonds (no template)"""
    if run.ext != "pdb":
        return set()
    atoms = run.atoms
    degree = np.bincount(atoms.bonds.as_array()[:, :2].ravel(), minlength=atoms.array_length())
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    el = elements(atoms)
    found = set()
    for start, stop in zip(starts[:-1], starts[1:]):
        if stop - start < 2:
            continue
        lonely = (degree[start:stop] == 0) & ~np.isin(el[start:stop], list(METALS))
        if lonely.any():
            found.add(int(start))
    return found


def input_labels(run: Run, i: int) -> set[str]:
    """Altloc labels ("" for none) of the input atoms at the place of result atom i"""
    return {str(run.input.alt[k]) for k in run.input.tree.query_ball_point(run.atoms.coord[i],
                                                                           SAME_ATOM)}


def clashes(run: Run) -> tuple[list[Finding], int]:
    """(clash_heavy, clash_h and clash_conformer findings, number of input clashes)"""
    atoms = run.atoms
    el = elements(atoms)
    hydrogen = el == "H"
    metal = np.isin(el, list(METALS))
    from_input = run.input.tree.query(atoms.coord, distance_upper_bound=SAME_ATOM)[0] <= SAME_ATOM
    neighbours = [set() for _ in range(atoms.array_length())]
    # metal coordination bonds are no covalent topology: two ligands of one metal are no 1-3 pair
    for i, j, kind in atoms.bonds.as_array():
        if kind == struc.BondType.COORDINATION:
            continue
        neighbours[i].add(int(j))
        neighbours[j].add(int(i))
    starts = struc.get_residue_starts(atoms)
    residue = np.searchsorted(starts, np.arange(atoms.array_length()), side="right") - 1
    unchecked = {int(np.searchsorted(starts, s)) for s in unchecked_residues(run)}

    findings, input_clashes = [], 0
    for i, j in cKDTree(atoms.coord).query_pairs(HEAVY_CLASH, output_type="ndarray"):
        if metal[i] or metal[j] or j in neighbours[i] or neighbours[i] & neighbours[j]:
            continue
        if residue[i] == residue[j] and residue[i] in unchecked:
            continue
        d = float(np.linalg.norm(atoms.coord[i] - atoms.coord[j]))
        n_h = int(hydrogen[i]) + int(hydrogen[j])
        limit = (HEAVY_CLASH, H_HEAVY_CLASH, H_H_CLASH)[n_h]
        if d >= limit:
            continue
        if from_input[i] and from_input[j]:
            # the depositors' geometry: both without a label (one conformation) or the same letter
            if input_labels(run, i) & input_labels(run, j):
                input_clashes += 1
                continue
            check = "clash_conformer"
        else:
            check = "clash_heavy" if n_h == 0 else "clash_h"
        findings.append(Finding(run.name, check, pair_key(atoms, i, j), f"{d:.2f} A"))
    return findings, input_clashes


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
def self_test_target(run: Run):
    """(Lys NZ index, Ser residue start, HG index) or None"""
    atoms = run.atoms
    nz = None
    for i in np.flatnonzero((atoms.res_name == "LYS") & (atoms.atom_name == "NZ")):
        partners, _ = atoms.bonds.get_bonds(i)
        if sum(atoms.element[p] == "H" for p in partners) == 3:
            nz = int(i)
            break
    for hg in np.flatnonzero((atoms.res_name == "SER") & (atoms.atom_name == "HG")):
        if nz is not None:
            start = struc.get_residue_starts_for(atoms, [hg])[0]
            return nz, int(start), int(hg)
    return None


def self_test(runs) -> list[str]:
    """Names of the mutations a check missed (empty: passed); UsageError without a target"""
    for name, result, source, log in runs:
        if not name.endswith("_cif"):
            continue
        run = load_run(name, result, source, log)
        target = self_test_target(run)
        if target is not None:
            break
    else:
        raise UsageError("self-test: no CIF result with a Lys NZ with 3 H and a Ser HG")
    nz, ser, hg = target
    atoms = run.atoms
    failed = []

    mutated = atoms.copy()
    mutated.charge[nz] = 0
    if not any(f.key.startswith(atom_label(atoms, nz) + " ")
               for f in check_valence(replace(run, atoms=mutated))):
        failed.append("valence (Lys NZ charge 0)")

    og = ser + int(np.flatnonzero(atoms.atom_name[ser:hg] == "OG")[0])
    keep = np.ones(atoms.array_length(), bool)
    keep[hg] = False
    if f"{atom_label(atoms, og)} radical" not in {
            f.key for f in check_charge_h(replace(run, atoms=atoms[keep]))[0]}:
        failed.append("charge_h (Ser HG deleted)")

    # move Lys NZ to 1.0 A from its nearest non-bonded, non-1-3 heavy neighbour
    el = elements(atoms)
    candidates = np.flatnonzero((el != "H") & ~np.isin(el, list(METALS)))
    near = set(atoms.bonds.get_bonds(nz)[0])
    for p in list(near):
        near |= set(atoms.bonds.get_bonds(p)[0])
    distance = np.linalg.norm(atoms.coord[candidates] - atoms.coord[nz], axis=1)
    order = [int(candidates[k]) for k in np.argsort(distance) if candidates[k] not in near
             and candidates[k] != nz]
    other = order[0]
    mutated = atoms.copy()
    direction = atoms.coord[nz] - atoms.coord[other]
    mutated.coord[nz] = atoms.coord[other] + direction / np.linalg.norm(direction) * 1.0
    if pair_key(atoms, nz, other) not in {
            f.key for f in clashes(replace(run, atoms=mutated))[0] if f.check == "clash_heavy"}:
        failed.append("clash_heavy (heavy atom moved to 1.0 A)")

    # the same pair as an input pair: NZ in altloc A, its partner unlabelled
    alt = np.full(atoms.array_length(), "", dtype=object)
    as_input = replace(run.input, tree=cKDTree(mutated.coord), alt=alt)
    deposited = clashes(replace(run, atoms=mutated, input=as_input))[0]
    alt = alt.copy()
    alt[nz] = "A"
    selected = clashes(replace(run, atoms=mutated, input=replace(as_input, alt=alt)))[0]
    if any(f.key == pair_key(atoms, nz, other) for f in deposited) or pair_key(atoms, nz, other) \
            not in {f.key for f in selected if f.check == "clash_conformer"}:
        failed.append("clash_conformer (input pair of an altloc and an unlabelled atom)")

    stop = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    stop = int(stop[np.searchsorted(stop, ser) + 1])
    keep = np.ones(atoms.array_length(), bool)
    keep[ser:stop] = False
    missing = f"{residue_label(atoms, ser)} missing"
    if missing not in {f.key for f in check_residue_set(replace(run, atoms=atoms[keep]))}:
        failed.append("residue_set (residue dropped)")
    print(f"self-test on {run.name}: {atom_label(atoms, nz)}, {atom_label(atoms, hg)}, "
          f"{pair_key(atoms, nz, other)}, {residue_label(atoms, ser)}")
    return failed


# --------------------------------------------------------------------------
# Allowlist
# --------------------------------------------------------------------------
def read_known(path: Path) -> tuple[list[str], dict]:
    """(leading comment lines, (run, check, key) -> reason)"""
    comments, known = [], {}
    if not path.exists():
        return comments, known
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            if not known:
                comments.append(line)
            continue
        if line == HEADER:
            continue
        parts = line.split("\t")
        if len(parts) != 4 or parts[1] not in CHECKS:
            raise UsageError(f"{path}:{number}: expected run<TAB>check<TAB>key<TAB>reason")
        known[tuple(parts[:3])] = parts[3]
    return comments, known


def write_known(path: Path, comments, known, findings, checked_runs) -> dict:
    """Rewrite the TSV from the findings; lines of runs not in the tree are kept as they are."""
    current = {(f.run, f.check, f.key) for f in findings}
    other = {k: reason for k, reason in known.items() if k[0] not in checked_runs}
    new = {k: known.get(k, UNREVIEWED) for k in current}
    kept = sum(k in known for k in current)
    dropped = sum(k not in current for k in known if k[0] in checked_runs)
    print(f"--write-known: {kept} kept, {len(current) - kept} new (UNREVIEWED), "
          f"{dropped} dropped, {len(other)} of runs not in the tree untouched -> {path}")
    merged = dict(sorted({**other, **new}.items()))
    lines = comments + [HEADER] + ["\t".join((*k, reason)) for k, reason in merged.items()]
    path.write_text("\n".join(lines) + "\n")
    return merged


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("tree", nargs="?", default=str(HERE / "after"))
    parser.add_argument("--inputs", default=str(HERE / "inputs"))
    parser.add_argument("--write-known", action="store_true",
                        help="rewrite known_violations.tsv from the current findings")
    args = parser.parse_args(argv)
    try:
        tree, inputs = Path(args.tree), Path(args.inputs)
        if not tree.is_dir():
            raise UsageError(f"tree not found: {tree}")
        runs = find_runs(tree, inputs)
        comments, known = read_known(KNOWN)
        checked_runs = {name for name, *_ in runs}

        failed_mutations = self_test(runs)
        if failed_mutations:
            for which in failed_mutations:
                print(f"SELF-TEST FAILED: {which}")
            print("\nINVARIANTS FAILED")
            return 1
        print("self-test passed (5/5)\n")

        findings = []
        print("run\tinput clashes\tlogged removals\tunchecked residues\tunchecked atoms\tfindings")
        for name, result, source, log in runs:
            run = load_run(name, result, source, log)
            found, unchecked_atoms = [], []
            if run.ext == "cif":
                found += check_valence(run)
                charge_h, unchecked_atoms = check_charge_h(run)
                found += charge_h
            found += check_residue_set(run)
            clash, input_clashes = clashes(run)
            found += clash
            findings += found
            print(f"{name}\t{input_clashes}\t{len(run.removed & set(run.input.names))}\t"
                  f"{len(unchecked_residues(run))}\t{len(unchecked_atoms)}\t{len(found)}",
                  flush=True)
    except (UsageError, OSError, ValueError) as error:  # ValueError: unreadable JSON/CIF
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.write_known:
        known = write_known(KNOWN, comments, known, findings, checked_runs)

    current = {(f.run, f.check, f.key): f for f in findings}
    unlisted = [f for k, f in current.items() if k not in known]
    unreviewed = [f for k, f in current.items() if known.get(k) == UNREVIEWED]
    fixed = [k for k in known if k[0] in checked_runs and k not in current]
    for check in CHECKS:
        of_check = [k for k in current if k[1] == check]
        reasons = Counter(known[k] for k in of_check if k in known and known[k] != UNREVIEWED)
        print(f"\n== {check}: {len(of_check)} finding(s), "
              f"{sum(reasons.values())} listed with a reason")
        for reason, count in reasons.most_common():
            print(f"  {count}x {reason}")
    for title, items in (("UNLISTED", unlisted), (UNREVIEWED, unreviewed)):
        if items:
            print(f"\n{title} ({len(items)}):")
            for f in items:
                print(f"  {f.run}\t{f.check}\t{f.key}" + (f"\t({f.detail})" if f.detail else ""))
    for k in fixed:
        print("fixed, remove from list: " + "\t".join(k))
    passed = not unlisted and not unreviewed
    print("\nINVARIANTS PASSED" if passed else "\nINVARIANTS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

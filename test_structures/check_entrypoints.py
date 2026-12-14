"""
Entry-point equivalence check: the modes the regression check (run_workflow.sh) does not run.

run_workflow.sh runs only ``hydra-workflow run --keep-auxiliary-files``. This check runs, for a
few entries, the package of a base commit and the package of the working tree side by side and
compares, byte for byte:

- ``run --delete-auxiliary-files``: the same list of kept files with the same bytes,
- ``run --keep-auxiliary-files``: the parent of the recompute,
- ``recompute`` on a copy of that parent's ``hydride/``, ``formal_charges/`` and
  ``input_metadata/`` (README, "hydra-workflow recompute"), with ``--parent-dir`` the parent and
  a fixed ``request.json``: two changed charges, one chosen histidine tautomer and
  ``parent_formal_charges``. The request is built once from the base's parent run and used for
  both trees (``OUT/requests/<entry>.json``),
- the manifest (``--manifest``) of each of these runs.

Entries (ENTRIES below): 1H2O (PDB), 2PWS (mmCIF) and 4EIC (mmCIF: heme Fe and the two
Cys-heme thioether links declared in _struct_conn).

The base package is a clean ``git archive`` export of BASE (default HEAD); the working tree's
``hydra_workflow/`` is copied when the check starts, so editing it during the check changes
nothing. Both trees run each entry at the same absolute paths (OUT/slot/<entry>/...), one tree
after the other, so paths written into the outputs do not differ; each process starts in its own
empty working directory (a file left there is reported as WROTE TO CWD) and gets TMPDIR under OUT.

Ignored, because they differ between two runs of the same code: the seconds in
``analysis/benchmark.json`` and in the manifests' copy of it (``total_runtime_seconds``,
``step_runtime_seconds``), the timestamps in ``analysis/run_log.json`` (``generated_at_utc``,
``timestamp_utc``) and the run date in the ``REMARK   1 CREATED WITH OPENMM`` line of
``fixed_structure/pdbfixer.pdb``. Everything else, file lists included, must be identical.

Prints ``ENTRYPOINTS IDENTICAL: <n> files`` (exit 0) or every difference and
``ENTRYPOINTS DIFFER`` (exit 1); exit 2 on a wrong call or a missing CCD file.

Usage (from the repository root, environment of the workflow active)::

    python test_structures/check_entrypoints.py [--base REV] [--out DIR] [--jobs N]
    python test_structures/check_entrypoints.py --compare-only [--out DIR]

OUT (default test_structures/entrypoints/, gitignored) must not exist, except with
--compare-only, which compares the trees OUT/base/ and OUT/work/ of an earlier check again.
HYDRA_CCD_PATH defaults to CCD/components-pub.sdf in the repository root.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# (entry, input file under inputs/)
ENTRIES = (
    ("1H2O", "1H2O/1H2O.pdb"),
    ("2PWS", "2PWS/2PWS.cif"),
    ("4EIC", "4EIC/4EIC.cif"),
)
TREES = ("base", "work")
RUN_MODES = {"kept": "--keep-auxiliary-files", "deleted": "--delete-auxiliary-files"}
MODES = (*RUN_MODES, "recompute")
# folders of the parent run a recompute inherits (README, "hydra-workflow recompute")
RECOMPUTE_INPUT_FOLDERS = ("hydride", "formal_charges", "input_metadata")
CHANGED_CHARGE_RESIDUES = ("LYS", "ARG", "ASP", "GLU")

# Builds request.json from a kept run; runs with the base package on PYTHONPATH.
# argv: source structure, histidine_tautomers.json, manifest of the run, request to write.
REQUEST_BUILDER = r"""
import json, sys
import biotite.structure.io as strucio
from hydra_workflow.contract import (
    histidine_h_atom, histidine_rings, parse_histidine_tautomers, substituted_ring_nitrogen,
)

source, tautomers, manifest, request_path = sys.argv[1:5]
residues = set(sys.argv[5].split(","))
atoms = strucio.load_structure(source, model=1, include_bonds=True, extra_fields=["charge"])
parent = json.load(open(manifest, encoding="utf-8"))["formal_charges"]
if len(parent) != atoms.array_length():
    sys.exit("formal_charges of the manifest do not match the source structure")
h_atoms = parse_histidine_tautomers(open(tautomers, encoding="utf-8").read())

# first His whose H may sit on either ring N: the other N than in the parent run
chosen = None
for ring in histidine_rings(atoms):
    if substituted_ring_nitrogen(atoms, ring) is not None:
        continue
    h_atom = histidine_h_atom(atoms, parent, ring, h_atoms)
    if h_atom is not None:
        chosen = ring["NE2"] if h_atom == ring["ND1"] else ring["ND1"]
        break
if chosen is None:
    sys.exit("no histidine whose tautomer can be changed")

# first two charged heavy atoms of LYS/ARG/ASP/GLU, set to 0
changed = [
    index
    for index in range(atoms.array_length())
    if str(atoms.res_name[index]) in residues
    and str(atoms.element[index]) != "H"
    and parent[index] != 0
][:2]
if len(changed) != 2:
    sys.exit("fewer than two charged atoms to change")
charges = list(parent)
for index in changed:
    charges[index] = 0

request = {
    "formal_charges": charges,
    "selected_atom_indices": changed,
    "parent_formal_charges": parent,
    "histidine_tautomers": [chosen],
    "pH": 7.0,
}
with open(request_path, "w", encoding="utf-8") as file:
    json.dump(request, file, indent=1)
"""

_SECONDS_TOTAL = re.compile(r'("total_runtime_seconds": )[^,\n}]+')
_SECONDS_STEPS = re.compile(r'("step_runtime_seconds": \{)([^}]*)(\})')
_SECONDS_VALUE = re.compile(r'(": )[^,\n}]+')
_TIMESTAMP = re.compile(r'("(?:generated_at_utc|timestamp_utc)": )"[^"]*"')
_OPENMM_REMARK = re.compile(rb"^REMARK   1 CREATED WITH OPENMM[^\n]*\n", re.MULTILINE)


def _without_seconds(text: str) -> str:
    text = _SECONDS_TOTAL.sub(r"\g<1>0", text)
    return _SECONDS_STEPS.sub(
        lambda match: match[1] + _SECONDS_VALUE.sub(r"\g<1>0", match[2]) + match[3], text
    )


def normalised(path: Path, relative: str) -> bytes | None:
    """Content with the ignored parts blanked, or None when the file is compared as it is"""

    name = Path(relative).name
    if relative.endswith("analysis/benchmark.json") or name.endswith(".result.json"):
        return _without_seconds(path.read_text(encoding="utf-8")).encode("utf-8")
    if relative.endswith("analysis/run_log.json"):
        return _TIMESTAMP.sub(r'\g<1>""', path.read_text(encoding="utf-8")).encode("utf-8")
    if relative.endswith("fixed_structure/pdbfixer.pdb"):
        return _OPENMM_REMARK.sub(b"", path.read_bytes())
    return None


def same_file(a: Path, b: Path, relative: str) -> bool:
    content_a = normalised(a, relative)
    if content_a is None:
        return filecmp.cmp(a, b, shallow=False)
    return content_a == normalised(b, relative)


def files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


# ---------- running ----------

def export_packages(commit: str, out: Path) -> None:
    """OUT/base-src from git archive of commit, OUT/work-src from the working tree"""

    (out / "base-src").mkdir(parents=True)
    archive = subprocess.Popen(
        ["git", "-C", str(REPO), "archive", commit, "hydra_workflow"], stdout=subprocess.PIPE
    )
    subprocess.run(["tar", "-x", "-C", str(out / "base-src")], stdin=archive.stdout, check=True)
    archive.stdout.close()
    if archive.wait() != 0:
        raise RuntimeError(f"git archive {commit} failed")
    shutil.copytree(
        REPO / "hydra_workflow",
        out / "work-src" / "hydra_workflow",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def run_process(arguments: list[str], cwd: Path, log: Path, env: dict) -> int:
    """python -m hydra_workflow ARGUMENTS (package from env's PYTHONPATH) in the empty dir cwd"""

    cwd.mkdir(parents=True)
    with open(log, "w", encoding="utf-8") as stream:
        status = subprocess.run(
            [sys.executable, "-m", "hydra_workflow", *arguments],
            cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
        ).returncode
    return status


def run_entry(tree: str, entry: str, input_name: str, out: Path, env: dict) -> list[str]:
    """Runs the three modes of an entry with the package of tree; returns problem lines"""

    slot = out / "slot" / entry
    slot.mkdir(parents=True)
    try:
        return _run_entry_modes(tree, entry, input_name, out, slot, env)
    except Exception as exc:  # report it; the other entries still run and are compared
        return [f"FAILED {tree} {entry}: {type(exc).__name__}: {exc}"]
    finally:
        (out / tree).mkdir(exist_ok=True)
        slot.rename(out / tree / entry)


def _run_entry_modes(
    tree: str, entry: str, input_name: str, out: Path, slot: Path, env: dict
) -> list[str]:
    env = {**env, "PYTHONPATH": str(out / f"{tree}-src")}
    cwd = out / "cwd" / tree / entry
    kept = slot / "kept"
    problems: list[str] = []

    def call(mode: str, arguments: list[str]) -> bool:
        status = run_process(
            [*arguments, "--manifest", str(slot / f"{mode}.result.json")],
            cwd / mode, slot / f"{mode}.log", env,
        )
        left = sorted(path.name for path in (cwd / mode).iterdir())
        if left:
            problems.append(f"WROTE TO CWD {tree} {entry}/{mode}: {' '.join(left)}")
        if status != 0:
            problems.append(f"FAILED {tree} {entry}/{mode} (exit {status}, see {mode}.log)")
        return status == 0

    for mode, flag in RUN_MODES.items():
        call(mode, [
            "run", "--input-protein", str(HERE / "inputs" / input_name),
            "--output-dir", str(slot / mode), "--cutoff-radius", "12.0", "--ph", "7.0", flag,
        ])

    request = out / "requests" / f"{entry}.json"
    if not (kept / "main_results").is_dir():
        problems.append(f"FAILED {tree} {entry}/recompute: the parent run has no result")
        return problems
    if tree == "base":
        source = next((kept / "hydride").glob("protein_w_hs_on_ligands.*"), None)
        builder = subprocess.run(
            [sys.executable, "-c", REQUEST_BUILDER, str(source),
             str(kept / "formal_charges" / "histidine_tautomers.json"),
             str(slot / "kept.result.json"), str(request), ",".join(CHANGED_CHARGE_RESIDUES)],
            cwd=out, env=env, capture_output=True, text=True,
        )
        if builder.returncode != 0:
            stderr = builder.stderr.strip().splitlines()
            problems.append(f"FAILED {entry}: request.json not built: {stderr[-1] if stderr else ''}")
    if not request.is_file():
        if tree != "base":
            problems.append(f"FAILED {tree} {entry}/recompute: no request.json from the base")
        return problems
    for folder in RECOMPUTE_INPUT_FOLDERS:
        if (kept / folder).is_dir():
            shutil.copytree(kept / folder, slot / "recompute" / folder)
    call("recompute", [
        "recompute", "--output-dir", str(slot / "recompute"), "--request", str(request),
        "--parent-dir", str(kept),
    ])
    return problems


def base_commit(base: str) -> str | None:
    """Commit id of base, None when it names no commit"""

    found = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"],
        capture_output=True, text=True,
    )
    return found.stdout.strip() if found.returncode == 0 else None


def run_all(commit: str, ccd: Path, out: Path, jobs: int) -> list[str]:
    out.mkdir(parents=True)
    (out / "requests").mkdir()
    (out / "tmp").mkdir()
    export_packages(commit, out)
    print(f"base {commit}, working tree {REPO}")
    env = {**os.environ, "HYDRA_CCD_PATH": str(ccd), "TMPDIR": str(out / "tmp")}

    problems: list[str] = []
    # one tree after the other: both use the same paths under OUT/slot/
    for tree in TREES:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for result in pool.map(
                lambda item: run_entry(tree, *item, out, env), ENTRIES
            ):
                problems.extend(result)
    for folder in ("slot", "cwd", "tmp"):
        shutil.rmtree(out / folder, ignore_errors=True)
    return problems


# ---------- comparing ----------

def compare(out: Path) -> tuple[list[str], int]:
    """Difference lines between OUT/base and OUT/work, number of files compared"""

    def result_files(tree: str) -> set[str]:
        names: set[str] = set()
        for entry, _ in ENTRIES:
            for mode in MODES:
                if (out / tree / entry / f"{mode}.result.json").is_file():
                    names.add(f"{entry}/{mode}.result.json")
                if (out / tree / entry / mode).is_dir():
                    names |= {f"{entry}/{mode}/{name}" for name in files(out / tree / entry / mode)}
        return names

    in_base, in_work = result_files("base"), result_files("work")
    lines = [f"ONLY IN base: {name}" for name in sorted(in_base - in_work)]
    lines += [f"ONLY IN work: {name}" for name in sorted(in_work - in_base)]
    common = sorted(in_base & in_work)
    lines += [
        f"DIFFERS {name}"
        for name in common
        if not same_file(out / "base" / name, out / "work" / name, name)
    ]
    return lines, len(common)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--base", default="HEAD", help="base commit (default HEAD)")
    parser.add_argument("--out", default=str(HERE / "entrypoints"),
                        help="output folder (default test_structures/entrypoints)")
    parser.add_argument("--jobs", type=int, default=3, help="entries run at once (default 3)")
    parser.add_argument("--compare-only", action="store_true",
                        help="compare OUT/base and OUT/work of an earlier check again")
    args = parser.parse_args()
    out = Path(args.out).resolve()

    problems: list[str] = []
    if args.compare_only:
        if not (out / "base").is_dir() or not (out / "work").is_dir():
            print(f"{out}/base or {out}/work is missing", file=sys.stderr)
            return 2
    else:
        if out.exists():
            print(f"{out} already exists, remove it or pass another --out", file=sys.stderr)
            return 2
        if args.jobs < 1:
            print("--jobs must be at least 1", file=sys.stderr)
            return 2
        commit = base_commit(args.base)
        if commit is None:
            print(f"--base {args.base} names no commit", file=sys.stderr)
            return 2
        ccd = Path(os.environ.get("HYDRA_CCD_PATH") or REPO / "CCD" / "components-pub.sdf").resolve()
        if not ccd.is_file():
            print(f"CCD file not found: {ccd} (set HYDRA_CCD_PATH)", file=sys.stderr)
            return 2
        problems = run_all(commit, ccd, out, args.jobs)

    differences, count = compare(out)
    for line in problems + differences:
        print(line)
    if problems or differences:
        print(f"ENTRYPOINTS DIFFER: {len(problems) + len(differences)} problems, {count} files compared")
        return 1
    print(f"ENTRYPOINTS IDENTICAL: {count} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

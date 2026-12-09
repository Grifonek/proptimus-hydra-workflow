"""
Compares the chunked systemPrepare path with the whole-structure path on the same structures
(issue #27).

Structures with >= 100,000 atoms or more than 62 chains are prepared by systemPrepare in chain
chunks with a context shell of ``--cutoff-radius`` (hydra_workflow/services/system_prepare_chunks.py).
Every other structure takes the whole-structure path. This script runs each input twice with
``python -m hydra_workflow run`` and the regression's parameters (radius 12.0, pH from ``PH`` as there, default 7.0, PDBFixer on,
no H optimisation, auxiliary files kept):

- whole: the normal run at radius 12.0 (the radius has no effect on it), or taken from an existing
  ``run_workflow.sh`` tree with ``--whole-dir``;
- chunked: the same run with HYDRA_SYSTEM_PREPARE_CHUNK_CHAINS=N (test-only switch), which forces
  the chunked path with at most N core chains per chunk (default 1: one chain per chunk, so every
  chain boundary is a chunk boundary), at ``--cutoff-radius`` (default 12.0).

and compares the two results:

0. the states systemPrepare chose (``formal_charges/after_system_prepare.pdb`` and the His run
   ``after_system_prepare_optimised.pdb``): residue name and hydrogen names of every residue; a
   difference here can be hidden in the result by a later step (e.g. the metal-site rules);
1. per-atom formal charges (``formal_charges/formal_charges.npy``, same atom order in both runs);
2. per-residue states of the result (``main_results/MAIN_RESULT.*``): residue name, names of its
   hydrogens and its total formal charge;
3. hydrogen positions of the result: every H present in both runs that moved by more than
   ``--tolerance`` Å (default 0.01). A residue whose hydrogens sit at the same positions under
   permuted names (pdb2pqr names the two water H in either order) is counted, not reported.

For each differing residue it prints the distance from its heavy atoms to the nearest heavy atom of
another chain (a chunk boundary when N=1). Exit 0 and ``CHUNKED == WHOLE`` when no structure
differs, 1 when one differs, a run fails or writes to its working directory, 2 on a wrong call or
without HYDRA_CCD_PATH. A run whose output dir already has ``main_results/`` is reused, not rerun.

Usage (from the repository root, environment of the workflow active)::

    HYDRA_CCD_PATH=CCD/components-pub.sdf python scripts/compare_chunked_path.py \\
        --out /path/outside/repo test_structures/inputs/2SOD/2SOD.cif ...
    # reuse whole-structure runs of run_workflow.sh (layout OUT/<ID>/<name>_<ext>/):
    python scripts/compare_chunked_path.py --out DIR --whole-dir test_structures/after INPUT ...
"""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io as strucio
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from moleculekit.molecule import Molecule  # noqa: E402

from hydra_workflow.services.system_prepare_chunks import (  # noqa: E402
    FORCE_CHUNKS_ENV,
    prepared_chain_ids,
)

HYDROGEN_ELEMENTS = ["H", "D"]
PREPARED_FILES = ("after_system_prepare.pdb", "after_system_prepare_optimised.pdb")


@dataclass
class Comparison:
    """One input with its whole-structure and chunked output dirs."""

    input_path: Path
    label: str  # <ID>/<stem>_<ext>
    whole_dir: Path
    chunked_dir: Path


def run_name(input_path: Path) -> tuple[str, str]:
    """(ID, <stem>_<ext>) as run_workflow.sh names a run."""

    return input_path.parent.name, f"{input_path.stem}_{input_path.suffix.lstrip('.')}"


def run_workflow(
    input_path: Path, output_dir: Path, chunk_chains: int | None, cutoff_radius: float
) -> str:
    """One run in an empty temporary working directory: 'ok', 'reused' (output dir already has
    main_results/), 'FAILED' or 'WROTE TO CWD: <names>'."""

    if (output_dir / "main_results").is_dir():
        return "reused"
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
    env.pop(FORCE_CHUNKS_ENV, None)
    if chunk_chains is not None:
        env[FORCE_CHUNKS_ENV] = str(chunk_chains)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as work:
        with open(output_dir.parent / f"{output_dir.name}.stdout.log", "w") as log:
            completed = subprocess.run(
                [
                    sys.executable, "-m", "hydra_workflow", "run",
                    "--input-protein", str(input_path.resolve()),
                    "--output-dir", str(output_dir),
                    "--cutoff-radius", str(cutoff_radius),
                    "--ph", os.environ.get("PH", "7.0"),
                    "--keep-auxiliary-files",
                ],
                cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        written = sorted(os.listdir(work))
    if completed.returncode != 0:
        return "FAILED"
    return f"WROTE TO CWD: {' '.join(written)}" if written else "ok"


def main_result(output_dir: Path) -> Path:
    found = sorted((output_dir / "main_results").glob("MAIN_RESULT.*"))
    if not found:
        raise FileNotFoundError(f"no MAIN_RESULT in {output_dir}/main_results")
    return found[0]


def load_result(path: Path) -> struc.AtomArray:
    return strucio.load_structure(str(path), model=1, extra_fields=["charge"])


def residue_key(atoms: struc.AtomArray, i: int) -> tuple[str, int, str, str]:
    return (str(atoms.chain_id[i]), int(atoms.res_id[i]), str(atoms.ins_code[i]), str(atoms.res_name[i]))


def residue_states(atoms: struc.AtomArray) -> dict[tuple, tuple[tuple[str, ...], int]]:
    """Residue -> (sorted hydrogen names, total formal charge)."""

    hydrogens: dict[tuple, list[str]] = {}
    charges: dict[tuple, int] = {}
    for i in range(atoms.array_length()):
        key = residue_key(atoms, i)
        hydrogens.setdefault(key, [])
        charges[key] = charges.get(key, 0) + int(atoms.charge[i])
        if atoms.element[i] in HYDROGEN_ELEMENTS:
            hydrogens[key].append(str(atoms.atom_name[i]))
    return {key: (tuple(sorted(hydrogens[key])), charges[key]) for key in hydrogens}


def chunk_events(output_dir: Path) -> list[dict]:
    log = output_dir / "analysis" / "run_log.json"
    if not log.is_file():
        return []
    events = json.loads(log.read_text()).get("events", [])
    return [e.get("data", {}) for e in events if e.get("message") == "systemPrepare chunk prepared"
            and e.get("data", {}).get("run") == "system_prepare"]


def boundary_distances(atoms: struc.AtomArray, keys: list[tuple]) -> dict[tuple, float]:
    """Smallest distance from a heavy atom of each residue to a heavy atom of another chain."""

    heavy = atoms[~np.isin(atoms.element, HYDROGEN_ELEMENTS)]
    result = {}
    for key in keys:
        chain, resid, ins, name = key
        own = (heavy.chain_id == chain) & (heavy.res_id == resid) & (heavy.ins_code == ins)
        other = heavy.chain_id != chain
        if not own.any() or not other.any():
            result[key] = float("inf")
            continue
        diff = heavy.coord[own][:, None, :] - heavy.coord[other][None, :, :]
        result[key] = float(np.sqrt((diff ** 2).sum(axis=2)).min())
    return result


def prepared_states(path: Path) -> dict[tuple, tuple[str, tuple[str, ...]]]:
    """Residue (chain, resid, insertion) of a systemPrepare result -> (name, sorted H names)."""

    molecule = Molecule(str(path))
    chains = prepared_chain_ids(molecule)
    states: dict[tuple, tuple[str, list[str]]] = {}
    for i in range(molecule.numAtoms):
        key = (str(chains[i]), int(molecule.resid[i]), str(molecule.insertion[i]).strip())
        name, hydrogens = states.setdefault(key, (str(molecule.resname[i]).strip(), []))
        if str(molecule.element[i]).strip().upper() in HYDROGEN_ELEMENTS:
            hydrogens.append(str(molecule.name[i]).strip())
    return {key: (name, tuple(sorted(hydrogens))) for key, (name, hydrogens) in states.items()}


def compare_prepared(whole_dir: Path, chunked_dir: Path) -> list[str]:
    """Report lines of every residue whose systemPrepare state differs (prepared numbering)."""

    lines = []
    for filename in PREPARED_FILES:
        whole_path = whole_dir / "formal_charges" / filename
        chunked_path = chunked_dir / "formal_charges" / filename
        if not whole_path.is_file() or not chunked_path.is_file():
            if whole_path.is_file() != chunked_path.is_file():
                lines.append(f"{filename}: only in one run")
            continue
        whole, chunked = prepared_states(whole_path), prepared_states(chunked_path)
        for key in sorted(set(whole) | set(chunked), key=str):
            a, b = whole.get(key), chunked.get(key)
            if a != b:
                chain, resid, ins = key
                lines.append(
                    f"systemPrepare {filename} {chain}:{resid}{ins}: whole {a[0] if a else None} "
                    f"H={list(a[1]) if a else None} | chunked {b[0] if b else None} "
                    f"H={list(b[1]) if b else None}"
                )
    return lines


def fmt_key(key: tuple) -> str:
    chain, resid, ins, name = key
    return f"{chain}:{name}{resid}{ins}"


def compare(whole_dir: Path, chunked_dir: Path, tolerance: float) -> tuple[list[str], int]:
    """Report lines of every difference between the two runs (empty: identical), and the
    number of residues whose hydrogens sit at the same positions under permuted names."""

    lines = compare_prepared(whole_dir, chunked_dir)
    whole_charges = np.load(whole_dir / "formal_charges" / "formal_charges.npy")
    chunked_charges = np.load(chunked_dir / "formal_charges" / "formal_charges.npy")
    if whole_charges.shape != chunked_charges.shape:
        lines.append(f"formal_charges.npy: {whole_charges.shape} vs {chunked_charges.shape} atoms")
    else:
        changed = np.flatnonzero(whole_charges != chunked_charges)
        if len(changed):
            lines.append(f"formal_charges.npy: {len(changed)} atoms differ (indices {changed[:10].tolist()})")

    whole = load_result(main_result(whole_dir))
    chunked = load_result(main_result(chunked_dir))
    whole_states = residue_states(whole)
    chunked_states = residue_states(chunked)

    differing = []
    for key in sorted(set(whole_states) | set(chunked_states), key=str):
        a, b = whole_states.get(key), chunked_states.get(key)
        if a != b:
            differing.append((key, a, b))

    def hydrogens_by_residue(atoms):
        result: dict[tuple, dict[str, np.ndarray]] = {}
        for i in np.flatnonzero(np.isin(atoms.element, HYDROGEN_ELEMENTS)):
            result.setdefault(residue_key(atoms, i), {})[str(atoms.atom_name[i])] = atoms.coord[i]
        return result

    whole_h, chunked_h = hydrogens_by_residue(whole), hydrogens_by_residue(chunked)
    moved: dict[tuple, str] = {}
    permuted = 0
    for key, named in whole_h.items():
        other = chunked_h.get(key)
        if not other:
            continue
        shifts = {
            name: float(np.linalg.norm(coord - other[name]))
            for name, coord in named.items()
            if name in other
        }
        if all(shift <= tolerance for shift in shifts.values()):
            continue
        # label-free: each H to the nearest H of the residue in the other run, both ways
        a = np.array(list(named.values()))
        b = np.array(list(other.values()))
        pair = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))
        unlabelled = max(pair.min(axis=1).max(), pair.min(axis=0).max())
        if unlabelled <= tolerance:
            # same positions, names permuted (e.g. water H1/H2)
            permuted += 1
            continue
        moved[key] = (
            ", ".join(f"{name} {shift:.2f}" for name, shift in shifts.items() if shift > tolerance)
            + f" A (label-free {unlabelled:.2f} A)"
        )

    differing_keys = [key for key, _, _ in differing]
    distances = boundary_distances(whole, differing_keys + [k for k in moved if k not in differing_keys])
    for key, a, b in differing:
        lines.append(
            f"state {fmt_key(key)}: whole H={list(a[0]) if a else None} charge={a[1] if a else None}"
            f" | chunked H={list(b[0]) if b else None} charge={b[1] if b else None}"
            f" | {distances[key]:.1f} A to another chain"
        )
    for key, text in moved.items():
        if key in differing_keys:
            continue
        lines.append(f"H moved {fmt_key(key)}: {text} | {distances[key]:.1f} A to another chain")
    return lines, permuted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="input structures (.cif/.pdb)")
    parser.add_argument("--out", type=Path, required=True, help="output tree (outside the repo)")
    parser.add_argument("--whole-dir", type=Path, help="run_workflow.sh tree with the whole-structure runs")
    parser.add_argument("--chunk-chains", type=int, default=1, help="core chains per chunk (default 1)")
    parser.add_argument(
        "--cutoff-radius", type=float, default=12.0,
        help="context shell of the chunked runs, in A (default 12.0, the web app's value)",
    )
    parser.add_argument("--tolerance", type=float, default=0.01, help="H displacement reported, in A")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    if not os.environ.get("HYDRA_CCD_PATH"):
        print("HYDRA_CCD_PATH is not set", file=sys.stderr)
        return 2

    out = args.out.resolve()
    comparisons = []
    for input_path in args.inputs:
        structure_id, name = run_name(input_path)
        comparisons.append(Comparison(
            input_path=input_path,
            label=f"{structure_id}/{name}",
            whole_dir=(
                args.whole_dir.resolve() / structure_id / name
                if args.whole_dir
                else out / structure_id / f"{name}.whole"
            ),
            chunked_dir=out / structure_id / f"{name}.chunked{args.chunk_chains}.r{args.cutoff_radius:g}",
        ))

    statuses: dict[Path, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {}
        for item in comparisons:
            if args.whole_dir:
                # a run of the tree without main_results/ failed there
                statuses[item.whole_dir] = (
                    "reused" if (item.whole_dir / "main_results").is_dir() else "FAILED (no main_results/)"
                )
            else:
                futures[pool.submit(run_workflow, item.input_path, item.whole_dir, None, 12.0)] = item.whole_dir
            futures[pool.submit(
                run_workflow, item.input_path, item.chunked_dir, args.chunk_chains, args.cutoff_radius
            )] = item.chunked_dir
        for future in concurrent.futures.as_completed(futures):
            statuses[futures[future]] = future.result()

    failed = False
    for item in comparisons:
        print(f"== {item.label}")
        bad = [
            f"{d.name}: {statuses[d]}"
            for d in (item.whole_dir, item.chunked_dir)
            if statuses[d] not in ("ok", "reused")
        ]
        if bad:
            print("  RUN FAILED: " + "; ".join(bad))
            failed = True
            continue
        events = chunk_events(item.chunked_dir)
        print(f"  chunks: {len(events)} " + " ".join(
            f"[{','.join(e['core_chains'])} +{e['context_chain_count']} chains, +{e['context_atom_count']} atoms]"
            for e in events
        ))
        try:
            lines, permuted = compare(item.whole_dir, item.chunked_dir, args.tolerance)
        except Exception as exc:  # one unreadable run must not end the report
            lines, permuted = [f"COMPARE FAILED: {type(exc).__name__}: {exc}"], 0
        if lines:
            failed = True
        for line in lines or ["identical"]:
            print("  " + line)
        if permuted:
            print(f"  (not a difference: {permuted} residues with the same H positions under permuted H names)")

    print("CHUNKED != WHOLE" if failed else "CHUNKED == WHOLE")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

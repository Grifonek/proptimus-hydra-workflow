"""Check of the xtb hydrogen optimisation (--optimize-hydrogens) on one structure.

Runs `python -m hydra_workflow run --optimize-hydrogens` on INPUT into OUT/run, with every xtb call
recorded by a wrapper put first on PATH (OUT/bin/xtb), and prints:

- the runtime of the whole run and of the optimise_hydrogens step,
- the xtb calls: how many per engine (rf, lbfgs), how many failed, the --chrg values passed,
- the hydrogens: how many there are, how many moved and how far,
- the warnings of the step (failed commands, hydrogens not optimised).

The full report is also written to OUT/report.json.

    python scripts/check_hydrogen_optimisation.py INPUT OUT [--package-root DIR] [--fake-xtb MODE]

    --package-root DIR  run the hydra_workflow package from DIR (default: this checkout), e.g. an
                        older version unpacked with `git archive <rev> hydra_workflow | tar -x -C DIR`
    --fake-xtb ok       no real xtb: every call "optimises" to the unchanged input (exit 0); checks
                        the call order, --chrg and the runtime of everything around xtb
    --fake-xtb fail-rf  as ok, but every rf call fails (exit 1), so every atom needs the lbfgs retry

Needs obabel on PATH, and xtb on PATH unless --fake-xtb is given; the CCD file comes from
HYDRA_CCD_PATH or CCD/components-pub.sdf of this checkout.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

REPO = Path(__file__).resolve().parent.parent
# warnings of the optimisation step (hydra_workflow/services/hydrogen_optimisation_services.py)
STEP_WARNINGS = (
    "External command failed in hydrogen optimisation",
    "Optimisation of hydrogen(s)",
    "Hydrogen optimisation was skipped",
    "Heavy atoms without a formal charge in the hydrogen optimisation",
    "Formal charges not given to the hydrogen optimisation",
)

WRAPPER = '''#!{python}
import json, shutil, subprocess, sys
from pathlib import Path

REAL_XTB = {real_xtb!r}
FAKE = {fake!r}
LOG = {log!r}

argv = sys.argv[1:]
settings = Path("xtb_settings.inp").read_text() if Path("xtb_settings.inp").is_file() else ""
engine = next((line.split("=", 1)[1].strip() for line in settings.splitlines()
               if line.strip().startswith("engine=")), None)
chrg = argv[argv.index("--chrg") + 1] if "--chrg" in argv else None
if FAKE:
    returncode = 1 if FAKE == "fail-rf" and engine == "rf" else 0
    if returncode == 0:
        shutil.copyfile(argv[0], "xtbopt.pdb")
else:
    returncode = subprocess.run([REAL_XTB, *argv]).returncode
with open(LOG, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({{"engine": engine, "chrg": chrg, "returncode": returncode,
                             "xtbopt": Path("xtbopt.pdb").is_file(), "argv": argv}}) + "\\n")
sys.exit(returncode)
'''


def load_atoms(structure_path: Path) -> list[tuple[str, str, np.ndarray]]:
    """(atom name, element, coordinates) of every atom of the first model, in file order."""

    if structure_path.suffix.lower() == ".pdb":
        structure = PDBParser(QUIET=True).get_structure("s", str(structure_path))
    else:
        structure = MMCIFParser(QUIET=True).get_structure("s", str(structure_path))
    return [
        (atom.get_id(), atom.element, np.array(atom.coord, dtype=float))
        for atom in structure[0].get_atoms()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--package-root", type=Path, default=REPO)
    parser.add_argument("--fake-xtb", choices=("ok", "fail-rf"))
    args = parser.parse_args()

    out = args.out.resolve()
    if out.exists():
        parser.error(f"{out} already exists, remove it or pass another OUT")
    real_xtb = shutil.which("xtb")
    if args.fake_xtb is None and real_xtb is None:
        parser.error("xtb is not on PATH (see README, Installation), or pass --fake-xtb")
    if shutil.which("obabel") is None:
        parser.error("obabel is not on PATH (see README, Installation)")
    ccd_path = os.environ.get("HYDRA_CCD_PATH", str(REPO / "CCD" / "components-pub.sdf"))

    bin_dir = out / "bin"
    work_dir = out / "work"  # empty working directory of the run
    bin_dir.mkdir(parents=True)
    work_dir.mkdir()
    calls_path = out / "xtb_calls.jsonl"
    wrapper = bin_dir / "xtb"
    wrapper.write_text(WRAPPER.format(python=sys.executable, real_xtb=real_xtb,
                                      fake=args.fake_xtb, log=str(calls_path)))
    wrapper.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(args.package_root.resolve())
    env["HYDRA_CCD_PATH"] = ccd_path
    run_dir = out / "run"
    command = [
        sys.executable, "-m", "hydra_workflow", "run",
        "--input-protein", str(args.input.resolve()),
        "--output-dir", str(run_dir),
        "--cutoff-radius", "12.0",
        "--ph", "7.2",
        "--optimize-hydrogens",
        "--keep-auxiliary-files",
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=work_dir, env=env, capture_output=True, text=True)
    wall_seconds = time.perf_counter() - started
    (out / "run.log").write_text(completed.stdout + completed.stderr)
    if completed.returncode != 0:
        print(f"run failed (exit {completed.returncode}), see {out / 'run.log'}")
        return 1

    benchmark = json.loads((run_dir / "analysis" / "benchmark.json").read_text())
    run_log = json.loads((run_dir / "analysis" / "run_log.json").read_text())
    entries = run_log if isinstance(run_log, list) else run_log.get("events", [])

    calls = [json.loads(line) for line in calls_path.read_text().splitlines()] if calls_path.is_file() else []
    optimised_files = sorted((run_dir / "hydrogen_optimization" / "final").glob("*_optimized.*"))
    hydrogens = {}
    if optimised_files:
        optimised_path = optimised_files[0]
        source_name = optimised_path.name.replace("_optimized", "")
        source_paths = [p for p in run_dir.rglob(source_name) if "hydrogen_optimization" not in p.parts]
        if source_paths:
            # the finalised result keeps the atom order of the optimisation input but gets the
            # input's residue numbers back, so atoms are matched by position, not by residue key
            before = load_atoms(source_paths[0])
            after = load_atoms(optimised_path)
            if [atom[:2] for atom in before] != [atom[:2] for atom in after]:
                print(f"atoms of {source_paths[0]} and {optimised_path} do not match")
                return 1
            shifts = np.array([np.linalg.norm(b[2] - a[2]) for a, b in zip(before, after) if a[1] == "H"])
            moved = shifts[shifts > 1e-3]
            hydrogens = {
                "source": str(source_paths[0].relative_to(run_dir)),
                "optimised": str(optimised_path.relative_to(run_dir)),
                "hydrogens": int(shifts.size),
                "moved": int(moved.size),
                "mean_shift_of_moved_A": round(float(moved.mean()), 4) if moved.size else 0.0,
                "max_shift_A": round(float(shifts.max()), 4) if shifts.size else 0.0,
            }

    warnings = Counter(
        entry.get("message", "")
        for entry in entries
        if isinstance(entry, dict) and entry.get("level") == "WARNING"
        and entry.get("message", "").startswith(STEP_WARNINGS)
    )
    report = {
        "input": str(args.input),
        "package_root": str(args.package_root.resolve()),
        "fake_xtb": args.fake_xtb,
        "wall_seconds": round(wall_seconds, 2),
        "optimise_hydrogens_seconds": benchmark.get("step_runtime_seconds", {}).get("optimise_hydrogens"),
        "xtb_calls": len(calls),
        "xtb_calls_per_engine": dict(Counter(str(call["engine"]) for call in calls)),
        "xtb_failed_calls_per_engine": dict(Counter(str(call["engine"]) for call in calls if call["returncode"] != 0)),
        "xtb_chrg_values": dict(sorted(Counter(str(call["chrg"]) for call in calls).items())),
        "hydrogens": hydrogens,
        "warnings": dict(warnings),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

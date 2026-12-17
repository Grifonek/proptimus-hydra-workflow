"""Command line of the workflow: hydra-workflow run|recompute

Both commands write their results into --output-dir and, as their last step,
a JSON manifest (--manifest, default <output-dir>/result.json):

    completed: {"status": "completed", "result_path", "source_structure_path",
                "formal_charges", "hydride_warnings", "benchmark", ...}
    failed:    {"status": "failed", "error", "error_detail", "traceback", ...}

Paths in the manifest are relative to the output dir. Exit codes:

    0  completed (manifest written)
    1  failed (manifest written)
    2  argument error (no manifest)
    3  the manifest could not be written (traceback on stderr)

Any other exit code means the process died before it could write the manifest.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import hydra_workflow.output_layout as layout
from hydra_workflow.output_layout import MANIFEST_FILENAME
from hydra_workflow.run_record import relative_path

EXIT_MANIFEST_WRITE_FAILED = 3
CCD_PATH_ENV = "HYDRA_CCD_PATH"


def _positive_int(value: str) -> int:
    """argparse type: an integer of at least 1 (anything else is a usage error, exit code 2)."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hydra-workflow",
        description="Add hydrogens and formal charges to a PDB or mmCIF structure.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Prepare a structure (the main pipeline).")
    run.add_argument(
        "--input-protein",
        dest="input_protein",
        required=True,
        help="PDB or mmCIF file containing the structure to prepare.",
    )
    run.add_argument(
        "--output-dir",
        required=True,
        help="Directory the results are written to (created if missing).",
    )
    run.add_argument(
        "--ccd-path",
        default=os.environ.get(CCD_PATH_ENV),
        help=f"wwPDB CCD file components-pub.sdf (default: ${CCD_PATH_ENV}).",
    )
    run.add_argument(
        "--cutoff-radius",
        type=float,
        default=12.0,
        help="Neighbourhood radius used during protein charge assignment.",
    )
    run.add_argument(
        "--ph",
        dest="pH",
        type=float,
        default=7.0,
        help="pH used for formal-charge and protonation estimation.",
    )
    run.add_argument(
        "--no-fix",
        dest="PDBFixer_enabled",
        action="store_false",
        default=True,
        help="Disable the PDBFixer structure-repair step.",
    )
    run.add_argument(
        "--optimize-hydrogens",
        dest="hydrogens_optimization_enabled",
        action="store_true",
        default=False,
        help="Run the optional hydrogen-position optimization step.",
    )
    run.add_argument(
        "--hydrogen-optimisation-cpus",
        dest="hydrogen_optimisation_cpus",
        type=_positive_int,
        default=1,
        metavar="N",
        help=(
            "Number of PROPTIMUS RAPHAN worker processes of the hydrogen optimisation "
            "(default 1; no effect without --optimize-hydrogens; the result does not depend on it)."
        ),
    )
    run.add_argument(
        "--validate-mmcif",
        dest="mmcif_validation_enabled",
        action="store_true",
        default=False,
        help="Run the mmCIF validation gate on CIF results (off by default).",
    )
    run.add_argument(
        "--add-missing-heteroatoms",
        "--add_missing_heteroatoms",
        dest="add_missing_heteroatoms",
        action="store_true",
        default=False,
        help=(
            "Let PDBFixer also add the missing heavy atoms of hetero residues, from "
            "templates of the CCD file (offline). By default only standard residues are "
            "completed and incomplete hetero residues get a warning."
        ),
    )
    auxiliary_files = run.add_mutually_exclusive_group()
    auxiliary_files.add_argument(
        "--keep-auxiliary-files",
        dest="keep_auxiliary_files",
        action="store_true",
        help="Keep all intermediate and auxiliary files (the default).",
    )
    auxiliary_files.add_argument(
        "--delete-auxiliary-files",
        dest="keep_auxiliary_files",
        action="store_false",
        help=(
            "After a successful run, delete generated files that neither the web app "
            "nor a later recompute needs."
        ),
    )
    run.set_defaults(keep_auxiliary_files=True)

    recompute = commands.add_parser(
        "recompute",
        help="Recompute the hydrogens of an earlier run with changed formal charges.",
    )
    recompute.add_argument(
        "--output-dir",
        required=True,
        help=(
            "Directory with the inputs inherited from the earlier run (hydride/, "
            "formal_charges/, input_metadata/); the results are written into it."
        ),
    )
    recompute.add_argument(
        "--request",
        required=True,
        help="JSON file with the changed charges (see hydra_workflow.recompute.recompute).",
    )
    recompute.add_argument(
        "--hydrogen-optimisation-cpus",
        dest="hydrogen_optimisation_cpus",
        type=_positive_int,
        default=1,
        metavar="N",
        help=(
            "Number of PROPTIMUS RAPHAN worker processes of the hydrogen optimisation "
            "(default 1; no effect unless the request has optimize_hydrogens; the result does not "
            "depend on it)."
        ),
    )
    recompute.add_argument(
        "--parent-dir",
        default=None,
        help="Output dir of the earlier run, searched for main_results/MAIN_RESULT.* "
        "when the output dir has neither formal_charges/after_system_prepare_optimised.pdb "
        "nor formal_charges/after_system_prepare.pdb.",
    )

    for command in (run, recompute):
        command.add_argument(
            "--run-id",
            default=None,
            help="Id of the run in run_log.json and benchmark.json (default: output dir name).",
        )
        command.add_argument(
            "--manifest",
            default=None,
            help=f"Path of the JSON manifest (default: <output-dir>/{MANIFEST_FILENAME}).",
        )
    return parser


def _as_list(values: Any) -> list[Any] | None:
    if values is None:
        return None
    return values.tolist() if hasattr(values, "tolist") else list(values)


def _run(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    input_path = Path(args.input_protein).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input structure file does not exist: {args.input_protein}")
    if not math.isfinite(args.cutoff_radius):
        raise ValueError("--cutoff-radius must be a finite number")
    if args.cutoff_radius <= 0:
        raise ValueError("--cutoff-radius must be greater than zero")
    if not 0 <= args.pH <= 14:
        raise ValueError("--ph must be between 0 and 14")
    if not args.ccd_path:
        raise ValueError(f"No CCD file: pass --ccd-path or set {CCD_PATH_ENV}")
    ccd_path = Path(args.ccd_path).resolve()
    if not ccd_path.is_file():
        raise FileNotFoundError(f"CCD file does not exist: {args.ccd_path}")

    # imported here: --help and argument errors do not load the scientific stack
    from hydra_workflow.main import MainRunner

    runner = MainRunner(output_dir=output_dir, ccd_path=ccd_path, run_id=args.run_id)
    result = runner.run(
        input_protein=str(input_path),
        cutoff_radius=args.cutoff_radius,
        pH=args.pH,
        PDBFixer_enabled=args.PDBFixer_enabled,
        hydrogens_optimization_enabled=args.hydrogens_optimization_enabled,
        hydrogen_optimisation_cpus=args.hydrogen_optimisation_cpus,
        keep_auxiliary_files=args.keep_auxiliary_files,
        mmcif_validation_enabled=args.mmcif_validation_enabled,
        add_missing_heteroatoms=args.add_missing_heteroatoms,
    )
    if not isinstance(result, dict):
        raise TypeError("Pipeline returned an unexpected result")

    # the charges written to MAIN_RESULT (after the inter-residual corrections),
    # in source-structure order like formal_charges.npy
    formal_charges = result.get("formal_charges_arr")
    if formal_charges is None:
        formal_charges = result.get("source_formal_charges_arr")
    benchmark_path = layout.benchmark_path(output_dir)
    return {
        "status": "completed",
        "result_path": relative_path(output_dir, result["result_path"]),
        "source_structure_path": relative_path(output_dir, result["source_structure_path"]),
        "formal_charges_path": relative_path(output_dir, result["formal_charges_path"]),
        "formal_charges": _as_list(formal_charges),
        "hydride_warnings": list(result.get("hydride_warnings", [])),
        "benchmark": json.loads(benchmark_path.read_text(encoding="utf-8"))
        if benchmark_path.is_file()
        else None,
    }


def _recompute(args: argparse.Namespace, output_dir: Path) -> dict[str, Any]:
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Output dir with the inherited inputs does not exist: {output_dir}")
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise ValueError("The recompute request must be a JSON object")

    from hydra_workflow.recompute import recompute

    return recompute(
        output_dir,
        request,
        parent_dir=Path(args.parent_dir).resolve() if args.parent_dir else None,
        run_id=args.run_id,
        hydrogen_optimisation_cpus=args.hydrogen_optimisation_cpus,
    )


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    manifest_path = Path(args.manifest).resolve() if args.manifest else layout.manifest_path(output_dir)

    try:
        if args.command == "run":
            output_dir.mkdir(parents=True, exist_ok=True)
            manifest = _run(args, output_dir)
        else:
            manifest = _recompute(args, output_dir)
    except Exception as exc:
        traceback.print_exc()
        manifest = {
            "status": "failed",
            "error": str(exc),
            "error_detail": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    try:
        _write_manifest(manifest_path, manifest)
    except Exception:
        traceback.print_exc()
        try:
            manifest_path.with_name(manifest_path.name + ".tmp").unlink(missing_ok=True)
        except OSError:
            pass
        return EXIT_MANIFEST_WRITE_FAILED
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())

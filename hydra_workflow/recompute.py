"""Recompute the hydrogens of an earlier run with changed formal charges.

The output directory already holds the inputs inherited from the earlier run
(hydride/, formal_charges/, input_metadata/); the result is written into it as
well. The whole source structure is re-hydrogenated with the main pipeline's
final Hydride step; the request only changes the charge vector and the chosen
histidine tautomers.
"""

from __future__ import annotations

import json
import os
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io as strucio
from Bio.PDB import MMCIFParser, PDBParser

from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.hydride_services import HydrideService
from hydra_workflow.services.output_finalizer import OutputFinalizer
from hydra_workflow.services.charge_sources import CHARGE_SOURCES_FILENAME, MANUAL, load_charge_sources
from hydra_workflow.services.histidine_optimisation import OPTIMISED_STRUCTURE_FILENAME
from hydra_workflow.services.ligand_bonds import LIGAND_BONDS_FILENAME
from hydra_workflow.services.histidine_tautomers import (
    HISTIDINE_TAUTOMERS_FILENAME,
    histidine_h_atom,
    histidine_rings,
    load_histidine_tautomers,
)
from hydra_workflow.services.input_metadata import (
    atom_anisotrop_path,
    atom_b_factors_path,
    cryst1_path,
    pdb_records_path,
    preserved_blocks_path,
    residue_map_path,
)

DEFAULT_PH = 7.0

# source structure of the final Hydride step, as the main run writes it
SOURCE_STRUCTURE_PATHS = (
    "hydride/protein_w_hs_on_ligands.pdb",
    "hydride/protein_w_hs_on_ligands.cif",
)


@contextmanager
def pushd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _relative(output_dir: Path, path: str | Path) -> str:
    """Path of a file inside output_dir, relative to it"""

    return Path(path).resolve().relative_to(output_dir.resolve()).as_posix()


def _structure_suffix(path: Path) -> str:
    return path.suffix.lower().lstrip(".")


def _input_format(output_dir: Path) -> str | None:
    """Format of the job's original input ("pdb" or "cif") from the inherited
    input_metadata/residue_map.json; None when the file or the field is missing"""

    try:
        payload = json.loads(residue_map_path(output_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    input_format = payload.get("input_format") if isinstance(payload, dict) else None
    return input_format if input_format in {"pdb", "cif"} else None


def _interresidual_target_keys(
    source_structure_path: Path,
    hydride_service: HydrideService,
) -> list[tuple[str, str, int, str, str]]:
    """Return the ligand residues whose covalent links the main pipeline corrected"""

    targets_path = source_structure_path.parent / "interresidual_targets.json"
    if targets_path.is_file():
        return [
            tuple(key)
            for key in json.loads(targets_path.read_text(encoding="utf-8"))
        ]

    # runs without the file (older runs, precomputed examples): every non-water hetero residue
    parser = (
        MMCIFParser(QUIET=True)
        if source_structure_path.suffix.lower() in {".cif", ".mmcif"}
        else PDBParser(QUIET=True)
    )
    structure = parser.get_structure("recompute_source", str(source_structure_path))
    return [
        hydride_service._residue_identity_key(residue)
        for residue in structure.get_residues()
        if str(residue.id[0]).startswith("H_")
    ]


def recompute(
    output_dir: Path,
    request: dict[str, Any],
    parent_dir: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run a recompute; return the manifest (status "completed" or "failed").

    request (request.json of ``hydra-workflow recompute``):
        formal_charges          new charge of every atom of the source structure
        selected_atom_indices   atoms whose charge the user may have changed
        parent_formal_charges   charges of the earlier run (to mark changed atoms "Manual")
        histidine_tautomers     optional, ring N atoms chosen to carry the H
        pH                      optional, default 7.0
        output_format           optional "pdb" or "cif", default: format of the job's original
                                input (residue_map.json), else of the source structure
        log_metadata            optional, metadata of run_log.json
        log_events              optional, events copied to the start of run_log.json

    The H of waters and of the OH/SH groups come from the inherited
    formal_charges/after_system_prepare_optimised.pdb (issue #12). Without it (older
    jobs), only the water hydrogens are updated, from after_system_prepare.pdb or, failing
    that, from the result in parent_dir (the earlier run's output dir), matched through the
    residue map and checked by the O-O distance (issue #10); heavy atoms never move. Either
    way the other hydrogens are relaxed afterwards.
    """

    output_dir = output_dir.resolve()
    run_started_at = datetime.now(timezone.utc)
    timings: dict[str, float] = {}
    benchmark_status = "success"
    benchmark_error: str | None = None
    error_traceback: str | None = None
    error_detail: str | None = None
    analysis_dir = output_dir / "analysis"
    source_structure_path: Path | None = None
    output_structure_path: Path | None = None
    charges: np.ndarray | None = None
    hydride_warnings: list[dict[str, Any]] = []
    selected_atom_indices = request.get("selected_atom_indices")
    formal_charges = request.get("formal_charges")

    def timed_step(step_name: str, fn, *args, **kwargs):
        step_start = datetime.now(timezone.utc)
        result = fn(*args, **kwargs)
        timings[step_name] = round(
            (datetime.now(timezone.utc) - step_start).total_seconds(),
            6,
        )
        return result

    try:
        if not isinstance(selected_atom_indices, list) or not isinstance(formal_charges, list):
            raise ValueError("Selective workflow payload is incomplete")

        source_formal_charges = request.get("parent_formal_charges") or []

        source_structure_path = next(
            (output_dir / key for key in SOURCE_STRUCTURE_PATHS if (output_dir / key).is_file()),
            None,
        )
        if source_structure_path is None:
            raise FileNotFoundError("Source structure file is missing on the server")
        prepared_structure_path = output_dir / "formal_charges" / "after_system_prepare.pdb"
        optimised_structure_path = output_dir / "formal_charges" / OPTIMISED_STRUCTURE_FILENAME

        analysis_dir.mkdir(parents=True, exist_ok=True)

        logger.start_run(
            run_id=run_id or output_dir.name,
            metadata=request.get("log_metadata") or {},
        )
        for event in request.get("log_events") or []:
            logger.add_event(event)
        logger.add("Starting selective hydrogenation job")

        source_suffix = _structure_suffix(source_structure_path)
        source_structure = timed_step(
            "load_source_structure",
            strucio.load_structure,
            str(source_structure_path),
            model=1,
            include_bonds=True,
            extra_fields=["b_factor", "occupancy", "charge"],
        )

        if hasattr(source_structure, "element") and source_structure.element is not None:
            source_non_h_mask = np.asarray(source_structure.element) != "H"
        else:
            source_non_h_mask = np.array(
                [not str(name).startswith("H") for name in source_structure.atom_name]
            )

        if any(index >= len(source_non_h_mask) for index in selected_atom_indices):
            raise ValueError("selected_atoms contains an out-of-range atom index")

        invalid_selected_atoms = [
            index for index in selected_atom_indices if not source_non_h_mask[index]
        ]
        if invalid_selected_atoms:
            raise ValueError(
                "Hydrogen atoms cannot be selected for recomputation"
            )

        charges = np.asarray(formal_charges, dtype=float)
        if len(charges) != source_structure.array_length():
            raise ValueError("formal_charges length does not match the source structure")

        # inherited from the parent (older parents lack it: no sources for this job either);
        # selected atoms whose charge the user changed are now from "Manual"
        charge_sources = load_charge_sources(
            output_dir / "formal_charges" / CHARGE_SOURCES_FILENAME
        )
        if charge_sources is not None and len(charge_sources) != len(charges):
            charge_sources = None
        if charge_sources is not None:
            for index in selected_atom_indices:
                if (
                    index >= len(source_formal_charges)
                    or charges[index] != float(source_formal_charges[index])
                ):
                    charge_sources[index] = MANUAL

        # the parent's tautomers (from its charges and file, as resolve-atom shows them),
        # replaced by the ones chosen in the request
        parent_h_atoms = load_histidine_tautomers(
            output_dir / "formal_charges" / HISTIDINE_TAUTOMERS_FILENAME
        )
        parent_charges = (
            source_formal_charges if len(source_formal_charges) == len(charges) else charges
        )
        chosen_h_atoms = set(request.get("histidine_tautomers") or [])
        histidine_h_atoms = set()
        for ring in histidine_rings(source_structure):
            ring_n = {ring["ND1"], ring["NE2"]}
            parent_h_atom = histidine_h_atom(
                source_structure, parent_charges, ring, parent_h_atoms
            )
            chosen = chosen_h_atoms & ring_n
            if len(chosen) == 1 and chosen != {parent_h_atom}:
                histidine_h_atoms |= chosen
                if charge_sources is not None:
                    charge_sources[list(ring_n)] = MANUAL
            elif parent_h_atom is not None:
                histidine_h_atoms.add(parent_h_atom)

        # The step inputs are in the inherited hydride folder.
        source_hydride_dir = source_structure_path.parent
        chain_id_map_path = source_hydride_dir / "chain_id_map.json"
        dimorphite_charge_mask_path = source_hydride_dir / "dimorphite_charge_mask.npy"
        # SDF ligand bonds and no-hydrogen atoms of the run (issue #6); older runs lack it
        ligand_bonds_path = source_hydride_dir / LIGAND_BONDS_FILENAME
        # without the prepared file (older runs), the original result (author numbering)
        # is the water-coordinate reference
        result_water_reference_path = None
        if parent_dir is not None and not prepared_structure_path.is_file():
            result_water_reference_path = next(
                (
                    path
                    for path in (
                        parent_dir / "main_results" / "MAIN_RESULT.pdb",
                        parent_dir / "main_results" / "MAIN_RESULT.cif",
                    )
                    if path.is_file()
                ),
                None,
            )
        # the pinned CCD (radical centres of hetero residues), from the environment as for
        # the run; resolved here, before the working directory changes
        ccd_path = os.environ.get("HYDRA_CCD_PATH")
        ccd_path = str(Path(ccd_path).resolve()) if ccd_path and Path(ccd_path).is_file() else None
        hydride_service = HydrideService(output_path=str(output_dir), ccd_path=ccd_path)

        output_format = request.get("output_format")
        if output_format not in {"pdb", "cif"}:
            output_format = _input_format(output_dir) or source_suffix

        with pushd(output_dir):
            hydride_result = timed_step(
                "add_hydrogens",
                hydride_service.add_hs_with_hydride,
                structure_path=str(source_structure_path),
                formal_charges_arr=charges,
                suffix=output_format,
                chain_id_map_path=(
                    str(chain_id_map_path) if chain_id_map_path.is_file() else None
                ),
                dimorphite_charge_mask=(
                    np.load(str(dimorphite_charge_mask_path))
                    if dimorphite_charge_mask_path.is_file()
                    else None
                ),
                interresidual_target_residue_keys=_interresidual_target_keys(
                    source_structure_path,
                    hydride_service,
                ),
                pH=float(request.get("pH", DEFAULT_PH)),
                prepared_structure_path=(
                    str(prepared_structure_path) if prepared_structure_path.is_file() else None
                ),
                result_water_reference_path=(
                    str(result_water_reference_path)
                    if result_water_reference_path is not None
                    else None
                ),
                has_water=True,
                charge_sources=charge_sources,
                histidine_h_atoms=sorted(histidine_h_atoms),
                optimised_structure_path=(
                    str(optimised_structure_path)
                    if optimised_structure_path.is_file()
                    else None
                ),
                ligand_bonds_path=(
                    str(ligand_bonds_path) if ligand_bonds_path.is_file() else None
                ),
            )

        # charges after the covalent-link correction, still aligned with the source structure
        charges = np.asarray(hydride_result["formal_charges_arr"], dtype=float)
        hydride_warnings = list(hydride_result.get("hydride_warnings", []))
        output_structure_path = Path(
            timed_step(
                "finalize_output",
                OutputFinalizer().finalize,
                hydride_result["result_path"],
                atom_charges=hydride_result["final_atom_charges"],
                bonds=hydride_result["final_bonds"],
                atom_charge_sources=hydride_result.get("final_atom_charge_sources"),
                residue_map_path=residue_map_path(output_dir),
                preserved_blocks_path=preserved_blocks_path(output_dir),
                atom_b_factors_path=atom_b_factors_path(output_dir),
                cryst1_path=cryst1_path(output_dir),
                atom_anisotrop_path=atom_anisotrop_path(output_dir),
                pdb_records_path=pdb_records_path(output_dir),
            )
        )

        logger.add(
            "Selective hydrogenation completed successfully",
            result_protein_path=str(output_structure_path.resolve()),
        )
    except Exception as exc:
        benchmark_status = "failed"
        benchmark_error = str(exc)
        error_detail = f"{type(exc).__name__}: {exc}"
        error_traceback = traceback.format_exc()
        try:
            logger.add_exception(exc, message="Selective hydrogenation failed")
        except Exception:
            pass

    try:
        log_path = logger.dump_json(output_dir)
        print(f"--- Run log saved to: {log_path} ---")
    except Exception:
        pass
    total_runtime_seconds = round((datetime.now(timezone.utc) - run_started_at).total_seconds(), 6)
    benchmark_payload = {
        "run_id": run_id or output_dir.name,
        "status": benchmark_status,
        "error": benchmark_error,
        "total_runtime_seconds": total_runtime_seconds,
        "step_runtime_seconds": timings,
    }
    try:
        analysis_dir.mkdir(parents=True, exist_ok=True)
        (analysis_dir / "benchmark.json").write_text(
            json.dumps(benchmark_payload, indent=2),
            encoding="utf-8",
        )
        print(f"--- Benchmark saved to: {analysis_dir / 'benchmark.json'} ---")
    except Exception:
        pass

    if (
        benchmark_status == "success"
        and source_structure_path is not None
        and output_structure_path is not None
        and charges is not None
    ):
        return {
            "status": "completed",
            "result_path": _relative(output_dir, output_structure_path),
            "source_structure_path": _relative(output_dir, source_structure_path),
            "formal_charges": charges.tolist(),
            "hydride_warnings": hydride_warnings,
            "benchmark": benchmark_payload,
        }
    return {
        "status": "failed",
        "error": benchmark_error or "Workflow failed",
        "error_detail": error_detail,
        "traceback": error_traceback,
        "benchmark": benchmark_payload,
    }

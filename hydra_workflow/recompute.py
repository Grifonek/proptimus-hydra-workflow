"""Recompute the hydrogens of an earlier run with changed formal charges.

The output directory already holds the inputs inherited from the earlier run
(hydride/, formal_charges/, input_metadata/); the result is written into it as
well. The whole source structure is re-hydrogenated with the main pipeline's
final Hydride step; the request only changes the charge vector and the chosen
histidine tautomers. When the earlier run optimised its hydrogens (request field
optimize_hydrogens), the new result is optimised again with PROPTIMUS RAPHAN.
"""

from __future__ import annotations

import json
import os
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io as strucio
from Bio.PDB import MMCIFParser

import hydra_workflow.output_layout as layout
from hydra_workflow.run_record import RunRecord, relative_path
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.hydride_services import HydrideService
from hydra_workflow.services.hydrogen_optimisation_services import HydrogenOptimisationService
from hydra_workflow.services.output_finalizer import OutputFinalizer
from hydra_workflow.services.charge_sources import MANUAL, load_charge_sources
from hydra_workflow.services.histidine_tautomers import (
    histidine_h_atom,
    histidine_rings,
    load_histidine_tautomers,
)

DEFAULT_PH = 7.0


@contextmanager
def pushd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _input_format(output_dir: Path) -> str | None:
    """Format of the job's original input ("pdb" or "cif") from the inherited
    input_metadata/residue_map.json; None when the file or the field is missing"""

    try:
        payload = json.loads(layout.residue_map_path(output_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    input_format = payload.get("input_format") if isinstance(payload, dict) else None
    return input_format if input_format in {"pdb", "cif"} else None


def _interresidual_target_keys(
    output_dir: Path,
    source_structure_path: Path,
    hydride_service: HydrideService,
) -> list[tuple[str, str, int, str, str]]:
    """Return the ligand residues whose covalent links the main pipeline corrected"""

    targets_path = layout.interresidual_targets_path(output_dir)
    if targets_path.is_file():
        return [
            tuple(key)
            for key in json.loads(targets_path.read_text(encoding="utf-8"))
        ]

    # runs without the file (older runs, precomputed examples): every non-water hetero residue
    structure = MMCIFParser(QUIET=True).get_structure("recompute_source", str(source_structure_path))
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
    hydrogen_optimisation_cpus: int = 1,
    hydrogen_optimisation_command: list[str] | None = None,
) -> dict[str, Any]:
    """Run a recompute; return the manifest (status "completed" or "failed").

    request (request.json of ``hydra-workflow recompute``):
        formal_charges          new charge of every atom of the source structure
        selected_atom_indices   atoms whose charge the user may have changed
        parent_formal_charges   charges of the earlier run (to mark changed atoms "Manual")
        histidine_tautomers     optional, ring N atoms chosen to carry the H
        pH                      optional, default 7.0
        optimize_hydrogens      optional bool, default false: optimise the hydrogens of the
                                result with PROPTIMUS RAPHAN, as ``run --optimize-hydrogens``
        output_format           optional "pdb" or "cif", default: format of the job's original
                                input (residue_map.json), else of the source structure
        log_metadata            optional, metadata of run_log.json
        log_events              optional, events copied to the start of run_log.json

    The H of waters and of the OH/SH groups come from the inherited
    formal_charges/after_system_prepare_optimised.pdb. Without it (older
    jobs), only the water hydrogens are updated, from after_system_prepare.pdb or, failing
    that, from the result in parent_dir (the earlier run's output dir), matched through the
    residue map and checked by the O-O distance; heavy atoms never move. Either
    way the other hydrogens are relaxed afterwards.

    hydrogen_optimisation_cpus: RAPHAN's worker processes (the result does not depend on it).
    hydrogen_optimisation_command: the RAPHAN child command (default: the RAPHAN runner); tests
    pass a fake runner.
    """

    output_dir = output_dir.resolve()
    record = RunRecord(run_id=run_id or output_dir.name, output_dir=output_dir)
    error_traceback: str | None = None
    error_detail: str | None = None
    source_structure_path: Path | None = None
    output_structure_path: Path | None = None
    charges: np.ndarray | None = None
    hydride_warnings: list[dict[str, Any]] = []
    selected_atom_indices = request.get("selected_atom_indices")
    formal_charges = request.get("formal_charges")
    optimize_hydrogens = request.get("optimize_hydrogens", False)

    try:
        if not isinstance(selected_atom_indices, list) or not isinstance(formal_charges, list):
            raise ValueError("Selective workflow payload is incomplete")
        if not isinstance(optimize_hydrogens, bool):
            raise ValueError("optimize_hydrogens must be true or false")

        source_formal_charges = request.get("parent_formal_charges") or []

        # source structure of the final Hydride step, as the main run writes it (mmCIF)
        source_structure_path = layout.source_structure_path(output_dir)
        if not source_structure_path.is_file():
            raise FileNotFoundError("Source structure file is missing on the server")
        prepared_structure_path = layout.prepared_structure_path(output_dir)
        optimised_structure_path = layout.optimised_structure_path(output_dir)

        record.analysis_dir.mkdir(parents=True, exist_ok=True)

        logger.start_run(
            run_id=run_id or output_dir.name,
            metadata={
                **(request.get("log_metadata") or {}),
                "optimize_hydrogens_enabled": optimize_hydrogens,
                "hydrogen_optimisation_cpus": hydrogen_optimisation_cpus,
            },
        )
        for event in request.get("log_events") or []:
            logger.add_event(event)
        logger.add("Starting selective hydrogenation job")

        with record.step("load_source_structure"):
            source_structure = strucio.load_structure(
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
        charge_sources = load_charge_sources(layout.charge_sources_path(output_dir))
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
        parent_h_atoms = load_histidine_tautomers(layout.histidine_tautomers_path(output_dir))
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
        dimorphite_charge_mask_path = layout.dimorphite_charge_mask_path(output_dir)
        # SDF ligand bonds and no-hydrogen atoms of the run; older runs lack it
        ligand_bonds_path = layout.ligand_bonds_path(output_dir)
        # without the prepared file (older runs), the original result (author numbering)
        # is the water-coordinate reference
        result_water_reference_path = None
        if parent_dir is not None and not prepared_structure_path.is_file():
            result_water_reference_path = next(
                (path for path in layout.main_result_candidates(parent_dir) if path.is_file()),
                None,
            )
        # the pinned CCD (radical centres of hetero residues), from the environment as for
        # the run; resolved here, before the working directory changes
        ccd_path = os.environ.get("HYDRA_CCD_PATH")
        ccd_path = str(Path(ccd_path).resolve()) if ccd_path and Path(ccd_path).is_file() else None
        hydride_service = HydrideService(output_path=str(output_dir), ccd_path=ccd_path)

        output_format = request.get("output_format")
        if output_format not in {"pdb", "cif"}:
            output_format = _input_format(output_dir) or "cif"

        with pushd(output_dir), record.step("add_hydrogens"):
            hydrogenated = hydride_service.add_hs_with_hydride(
                structure_path=str(source_structure_path),
                formal_charges_arr=charges,
                suffix=output_format,
                dimorphite_charge_mask=(
                    np.load(str(dimorphite_charge_mask_path))
                    if dimorphite_charge_mask_path.is_file()
                    else None
                ),
                interresidual_target_residue_keys=_interresidual_target_keys(
                    output_dir,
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
        charges = np.asarray(hydrogenated.formal_charges, dtype=float)
        hydride_warnings = list(hydrogenated.hydride_warnings)
        result_path = hydrogenated.result_path
        # the earlier run optimised its hydrogens: the new hydrogens are optimised again
        if optimize_hydrogens:
            with record.step("optimise_hydrogens"):
                result_path = HydrogenOptimisationService(
                    output_path=str(output_dir),
                    command=hydrogen_optimisation_command,
                ).optimise_hydrogens(
                    structure_path=result_path,
                    atom_charges=hydrogenated.final_atom_charges,
                    cpu=hydrogen_optimisation_cpus,
                )
        with record.step("finalize_output"):
            output_structure_path = Path(
                OutputFinalizer().finalize(
                    result_path,
                    output_dir,
                    atom_charges=hydrogenated.final_atom_charges,
                    bonds=hydrogenated.final_bonds,
                    atom_charge_sources=hydrogenated.final_atom_charge_sources,
                )
            )

        logger.add(
            "Selective hydrogenation completed successfully",
            result_protein_path=str(output_structure_path.resolve()),
        )
    except Exception as exc:
        record.fail(exc)
        error_detail = f"{type(exc).__name__}: {exc}"
        error_traceback = traceback.format_exc()
        try:
            logger.add_exception(exc, message="Selective hydrogenation failed", code=EventCode.RECOMPUTE_FAILED)
        except Exception:
            pass

    try:
        log_path = record.dump_run_log()
        print(f"--- Run log saved to: {log_path} ---")
    except Exception:
        pass
    benchmark_payload = record.benchmark()
    try:
        benchmark_path = record.write_benchmark(benchmark_payload)
        print(f"--- Benchmark saved to: {benchmark_path} ---")
    except Exception:
        pass

    if (
        record.status == "success"
        and source_structure_path is not None
        and output_structure_path is not None
        and charges is not None
    ):
        return {
            "status": "completed",
            "result_path": relative_path(output_dir, output_structure_path),
            "source_structure_path": relative_path(output_dir, source_structure_path),
            "formal_charges": charges.tolist(),
            "hydride_warnings": hydride_warnings,
            "benchmark": benchmark_payload,
        }
    return {
        "status": "failed",
        "error": record.error or "Workflow failed",
        "error_detail": error_detail,
        "traceback": error_traceback,
        "benchmark": benchmark_payload,
    }

import argparse
import os
import json
import time
import numpy as np

from functools import wraps
from pathlib import Path
from datetime import datetime
from pprint import pprint
from typing import Any, Callable

from mmcif_gate import MMCIF_VALIDATION_FILENAME, check_result
from services.logger_services import logger
from services.protein_services import ProteinService
from services.ligands_services import GettingLigands
from services.charges_services import ChargesService
from services.charge_sources import CHARGE_SOURCES_FILENAME
from services.histidine_tautomers import HISTIDINE_TAUTOMERS_FILENAME
from services.hydride_services import HydrideService
from services.hydrogen_optimisation_services import HydrogenOptimisationService
from services.output_finalizer import OutputFinalizer
from services.input_metadata import (
    atom_anisotrop_path,
    atom_b_factors_path,
    capture_atom_anisotrop,
    capture_atom_b_factors,
    capture_input_residues,
    cryst1_path,
    disulfides_path,
    preserved_blocks_path,
    residue_map_path,
    save_cryst1,
    save_disulfides,
    save_preserved_blocks,
)


def load_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Load command-line arguments for a single preparation run.

    ``argv`` is optional so the same parser can be used by the command-line
    entry point and by an API adapter that supplies its own argument list.
    """

    print("\nParsing arguments... ", end="", flush=True)

    parser = argparse.ArgumentParser(
        description="Prepare a PDB or mmCIF structure with the Bioinformatics pipeline."
    )
    parser.add_argument(
        "--input-protein",
        dest="input_protein",
        type=str,
        required=True,
        help="PDB or mmCIF file containing the structure to prepare.",
    )
    parser.add_argument(
        "--base-output-dir",
        dest="base_output_dir",
        type=str,
        default="./all_results",
        help="Base directory in which a unique results directory is created.",
    )
    parser.add_argument(
        "--cutoff-radius",
        type=float,
        default=12.0,
        help="Neighbourhood radius used during protein charge assignment.",
    )
    parser.add_argument(
        "--ph",
        dest="pH",
        type=float,
        default=7.2,
        help="pH used for formal-charge and protonation estimation.",
    )
    parser.add_argument(
        "--no-fix",
        dest="PDBFixer_enabled",
        action="store_false",
        default=True,
        help="Disable the PDBFixer structure-repair step.",
    )
    parser.add_argument(
        "--optimize-hydrogens",
        dest="hydrogens_optimization_enabled",
        action="store_true",
        default=False,
        help="Run the optional hydrogen-position optimization step.",
    )
    parser.add_argument(
        "--validate-mmcif",
        dest="mmcif_validation_enabled",
        action="store_true",
        default=False,
        help="Run the mmCIF validation gate on CIF results (off by default).",
    )
    auxiliary_files = parser.add_mutually_exclusive_group()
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
            "Delete generated files that are not required by the web app after a successful run."
        ),
    )
    parser.set_defaults(keep_auxiliary_files=True)

    args = parser.parse_args(argv)

    input_path = Path(args.input_protein)
    if not input_path.is_file():
        parser.error(f"Input structure file does not exist: {args.input_protein}")

    if args.cutoff_radius <= 0:
        parser.error("--cutoff-radius must be greater than zero")

    if not 0 <= args.pH <= 14:
        parser.error("--ph must be between 0 and 14")

    print("ok")
    return args


# decorator for measuring time of function run
def timed_step(step_name: str) -> Callable:
    def decorator(function: Callable) -> Callable:
        @wraps(function)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            step_start = time.perf_counter()
            result = function(self, *args, **kwargs)
            self.timings[step_name] = round(
                time.perf_counter() - step_start, 6
            )
            return result
        return wrapper
    return decorator


class MainRunner:
    def __init__(
        self,
        base_output_dir: str = "./all_results",
    ) -> None:
        # folder where results are saved
        self.base_output_dir = Path(base_output_dir)

        # global run timer
        self.timings = dict()

        # for storing info whether protein has water in it or not
        self.has_water = False

        # timestamp of creating of folder
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

        # creating unique results folder for each run of main app
        self.output_dir = self.base_output_dir / f"results_{timestamp}"

        # all services
        self.ligands_services = GettingLigands()
        self.charges_services = ChargesService()
        self.protein_services = ProteinService(
            output_dir=str(self.output_dir)
        )
        self.hydrogen_optimisation_service = HydrogenOptimisationService(
            output_path=str(self.output_dir),
        )
        self.hydride_services = HydrideService(
            output_path=str(self.output_dir)
        )
        self.output_finalizer = OutputFinalizer()

    # --------- all services functions using decorator for time measuring ---------
    @timed_step("detect_input_format")
    def detect_input_format(self, structure_path: str) -> str:
        return self.protein_services.pdb_or_mmcif(
            structure_path=structure_path,
        )

    @timed_step("fix_structure")
    def fix_structure(self, structure_path: str, suffix: str) -> str:
        return self.protein_services.fix_structure(
            structure_path=structure_path,
            suffix=suffix,
        )

    @timed_step("capture_input_metadata")
    def capture_input_metadata(self, structure_path: str, suffix: str) -> list[dict[str, object]]:
        if suffix == "cif":
            # metadata, entity and struct_conn categories and the data block name,
            # copied to the CIF result by the OutputFinalizer
            save_preserved_blocks(structure_path, self.output_dir)
        else:
            # CRYST1 record, copied to the PDB result by the OutputFinalizer
            save_cryst1(structure_path, self.output_dir)
        # per-atom input B-factors, restored by the OutputFinalizer
        capture_atom_b_factors(structure_path, suffix, self.output_dir)
        # per-atom input anisotropic data, copied by the OutputFinalizer
        capture_atom_anisotrop(structure_path, suffix, self.output_dir)
        # declared disulfide bonds, kept free of hydrogens by the final Hydride step
        save_disulfides(structure_path, suffix, self.output_dir)
        return capture_input_residues(structure_path=structure_path, suffix=suffix)

    @timed_step("normalize_residue_ids")
    def normalize_residue_ids(
        self,
        structure_path: str,
        suffix: str,
        original_residues: list[dict[str, object]] | None = None,
    ) -> str:
        return self.protein_services.normalize_residue_ids_with_biotite(
            structure_path=structure_path,
            suffix=suffix,
            original_residues=original_residues,
        )

    @timed_step("extract_ligands")
    def extract_ligands(self, structure_path: str, suffix: str) -> list[str]:
        return self.ligands_services.extract_ligands(
            structure_path=structure_path,
            suffix=suffix,
        )

    @timed_step("assign_formal_charges_to_ligands")
    def assign_formal_charges_to_ligands(
        self,
        ccd_path: str,
        ligands_list: list[str],
        pH: float,
    ) -> dict[str, dict[str, object]]:
        return self.charges_services.assign_formal_charges_to_ligands(
            ccd_path=ccd_path,
            ligands_list=ligands_list,
            pH=pH,
        )

    @timed_step("add_hs_to_ligands_only_with_hydride")
    def add_hs_to_ligands_only_with_hydride(
        self,
        structure_path: str,
        ligands_dict: dict[str, dict[str, object]],
        suffix: str,
    ) -> dict[str, object]:
        return self.hydride_services.add_hs_to_ligands_only_with_hydride(
            structure_path=structure_path,
            ligands_dict=ligands_dict,
            suffix=suffix,
        )

    @timed_step("assign_formal_charges_to_protein")
    def assign_formal_charges_to_protein(
        self,
        structure_path: str,
        suffix: str,
        pH: float,
        cutoff_radius: float,
        hydride_mask_path: str,
        charges_path: str,
    ) -> np.ndarray:
        return self.protein_services.assign_formal_charges_to_protein(
            structure_path=structure_path,
            suffix=suffix,
            pH=pH,
            cutoff_radius=cutoff_radius,
            hydride_mask_path=hydride_mask_path,
            charges_path=charges_path,
        )

    @timed_step("add_hs_with_hydride")
    def add_hs_with_hydride(
        self,
        structure_path: str,
        formal_charges_arr: list[float] | np.ndarray,
        suffix: str,
        chain_id_map_path: str | None,
        dimorphite_charge_mask: list[bool] | np.ndarray | None = None,
        interresidual_target_residue_keys: list[tuple[str, str, int, str, str]] | None = None,
        pH: float = 7.2,
        prepared_structure_path: str | None = None,
        has_water: bool = False,
        charge_sources: list[int] | np.ndarray | None = None,
    ) -> dict[str, object]:
        return self.hydride_services.add_hs_with_hydride(
            structure_path=structure_path,
            formal_charges_arr=formal_charges_arr,
            suffix=suffix,
            pH=pH,
            prepared_structure_path=prepared_structure_path,
            has_water=has_water,
            chain_id_map_path=chain_id_map_path,
            dimorphite_charge_mask=dimorphite_charge_mask,
            interresidual_target_residue_keys=interresidual_target_residue_keys,
            charge_sources=charge_sources,
        )

    @timed_step("optimise_hydrogens")
    def optimise_hydrogens(self, structure_path: str) -> dict[str, object]:
        return self.hydrogen_optimisation_service.optimise_hydrogens(structure_path=structure_path)

    @timed_step("finalize_output")
    def finalize_output(
        self,
        result_path: str,
        atom_charges: list[object] | None = None,
        bonds: list[object] | None = None,
        atom_charge_sources: list[object] | None = None,
    ) -> str:
        return self.output_finalizer.finalize(
            result_path,
            atom_charges=atom_charges,
            bonds=bonds,
            atom_charge_sources=atom_charge_sources,
            residue_map_path=residue_map_path(self.output_dir),
            preserved_blocks_path=preserved_blocks_path(self.output_dir),
            atom_b_factors_path=atom_b_factors_path(self.output_dir),
            cryst1_path=cryst1_path(self.output_dir),
            atom_anisotrop_path=atom_anisotrop_path(self.output_dir),
        )

    @timed_step("validate_result_cif")
    def validate_result_cif(self, input_path: str, suffix: str, result_path: str) -> None:
        """Fail the run when a CIF result has mmCIF issues its CIF input does not (PDB inputs are skipped)."""

        if suffix != "cif" or Path(result_path).suffix != ".cif":
            return
        check_result(
            Path(input_path),
            Path(result_path),
            self.output_dir / "analysis" / MMCIF_VALIDATION_FILENAME,
        )

    def _delete_auxiliary_files(
        self,
        required_paths: tuple[str | Path, ...],
    ) -> None:
        """Remove generated files that are not used by the web application.

        Cleanup is restricted to this run's result directory. The result
        structure, source structure, charge data and analysis records are kept
        because the backend uses them for viewing, logging, downloads and
        selective hydrogen recomputation.
        """

        root = self.output_dir.resolve()
        if not root.is_dir():
            return

        required: set[Path] = set()
        for raw_path in required_paths:
            if raw_path is None:
                continue
            try:
                resolved_path = Path(raw_path).resolve()
                resolved_path.relative_to(root)
            except (OSError, ValueError):
                continue
            required.add(resolved_path)

        for path in sorted(
            root.rglob("*"),
            key=lambda item: len(item.parts),
            reverse=True,
        ):
            try:
                resolved_path = path.resolve()
                resolved_path.relative_to(root)
            except (OSError, ValueError):
                continue

            if path.is_file() or path.is_symlink():
                if resolved_path not in required:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
            elif path.is_dir():
                try:
                    path.rmdir()
                except OSError:
                    pass

    # --------- main function for running the app ---------
    def run(
        self,
        input_protein: str,
        cutoff_radius: int | float = 12,
        pH: int | float = 7.2,
        PDBFixer_enabled: bool = True,
        hydrogens_optimization_enabled: bool = False,
        keep_auxiliary_files: bool = True,
        mmcif_validation_enabled: bool = False,
    ) -> dict[str, object]:
        # making sure that specific results dir exists
        os.makedirs(self.output_dir, exist_ok=True)

        # variable for keeping track of water in protein
        self.has_water = False

        # for benchmark of the run
        run_started_at = time.perf_counter()
        benchmark_status = "success"
        benchmark_error = None
        run_succeeded = False

        # init logger with run info
        logger.start_run(
            run_id=self.output_dir.name,
            metadata={
                "input_protein_path": input_protein,
                "output_dir": str(self.output_dir),
                "fix_enabled": PDBFixer_enabled,
                "optimize_hydrogens_enabled": hydrogens_optimization_enabled,
                "mmcif_validation_enabled": mmcif_validation_enabled,
                "pH": pH,
                "cutoff_radius": cutoff_radius,
            }
        )

        try:
            # --------- getting input protein file suffix (PDB or CIF) ---------
            suffix = self.detect_input_format(structure_path=input_protein)

            # path of protein used by downstream steps
            main_protein_path = input_protein

            # --------- original residue identities, before anything changes them ---------
            original_residues = self.capture_input_metadata(
                structure_path=input_protein,
                suffix=suffix,
            )

            # --------- optional PDBFixer ---------
            if PDBFixer_enabled:
                main_protein_path = self.fix_structure(
                    structure_path=main_protein_path,
                    suffix=suffix,
                )

            # --------- unique internal residue numbering + residue_map.json ---------
            main_protein_path = self.normalize_residue_ids(
                structure_path=main_protein_path,
                suffix=suffix,
                original_residues=original_residues,
            )

            # --------- getting ligands, assigning charges and adding hydrogens ---------
            ligands_list = self.extract_ligands(
                structure_path=main_protein_path,
                suffix=suffix,
            )
            charged_ligands_dict = self.assign_formal_charges_to_ligands(
                ccd_path="./CCD/components-pub.sdf",
                ligands_list=ligands_list,
                pH=pH,
            )
            prot_w_hydrogenated_ligs = self.add_hs_to_ligands_only_with_hydride(
                structure_path=main_protein_path,
                ligands_dict=charged_ligands_dict,
                suffix=suffix,
            )
            self.has_water = bool(
                prot_w_hydrogenated_ligs.get("has_water", False)
            )

            # --------- assigning charges to whole protein except ligand molecules (those are already with charge) ---------
            source_formal_charges = self.assign_formal_charges_to_protein(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                suffix=prot_w_hydrogenated_ligs["output_format"],
                pH=pH,
                cutoff_radius=cutoff_radius,
                hydride_mask_path=prot_w_hydrogenated_ligs["hydride_mask_path"],
                charges_path=prot_w_hydrogenated_ligs["charges_path"],
            )

            # --------- adding hydrogens to whole structure with Hs on ligands ---------
            result_protein = self.add_hs_with_hydride(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=source_formal_charges,
                suffix=suffix,
                pH=pH,
                prepared_structure_path=self.protein_services.prepared_structure_path,
                has_water=self.has_water,
                chain_id_map_path=prot_w_hydrogenated_ligs.get(
                    "chain_id_map_path"),
                dimorphite_charge_mask=prot_w_hydrogenated_ligs.get(
                    "dimorphite_charge_mask"),
                interresidual_target_residue_keys=prot_w_hydrogenated_ligs.get(
                    "interresidual_target_residue_keys"),
                charge_sources=prot_w_hydrogenated_ligs.get("charge_sources"),
            )

            # if Hydride fails
            if not isinstance(result_protein, dict):
                raise TypeError("Hydride step returned an unexpected result")

            # main result
            final_result_path = str(result_protein["result_path"])

            # --------- optional Hs optimalisation ---------
            if hydrogens_optimization_enabled:
                optimization_result = self.optimise_hydrogens(structure_path=final_result_path)
                if isinstance(optimization_result, dict):
                    optimized_result_path = optimization_result.get("result_path")
                    if optimized_result_path:
                        final_result_path = str(optimized_result_path)

            # --------- fix format-level issues of the result file ---------
            final_result_path = self.finalize_output(
                final_result_path,
                atom_charges=result_protein["final_atom_charges"],
                bonds=result_protein["final_bonds"],
                atom_charge_sources=result_protein.get("final_atom_charge_sources"),
            )

            # --------- optional mmCIF validation gate ---------
            if mmcif_validation_enabled:
                self.validate_result_cif(input_protein, suffix, final_result_path)

            logger.add(
                "Pipeline completed successfully",
                result_protein_path=final_result_path
            )

            run_succeeded = True

            return {
                "result_path": final_result_path,
                "source_structure_path": str(prot_w_hydrogenated_ligs["full_protein"]),
                "formal_charges_path": str(result_protein["formal_charges_path"]),
                "source_formal_charges_arr": source_formal_charges.tolist(),
                "formal_charges_arr": result_protein["formal_charges_arr"],
                "hydride_warnings": [
                    *prot_w_hydrogenated_ligs.get("hydride_warnings", []),
                    *result_protein.get("hydride_warnings", []),
                ],
            }

        except Exception as exc:
            benchmark_status = "failed"
            benchmark_error = str(exc)
            logger.add_exception(exc, message="Pipeline failed")
            raise

        finally:
            # finalize benchmark data
            total_runtime_seconds = round(
                time.perf_counter() - run_started_at, 6)
            benchmark_payload = {
                "run_id": self.output_dir.name,
                "status": benchmark_status,
                "error": benchmark_error,
                "total_runtime_seconds": total_runtime_seconds,
                "step_runtime_seconds": self.timings,
            }

            # save result
            analysis_dir = self.output_dir / "analysis"
            os.makedirs(analysis_dir, exist_ok=True)
            benchmark_path = analysis_dir / "benchmark.json"
            with open(benchmark_path, "w", encoding="utf-8") as f:
                json.dump(benchmark_payload, f, indent=2)

            log_path = analysis_dir / "run_log.json"
            logger.add(
                "Run log saved",
                log_path=str(log_path),
            )
            logger.add(
                "Benchmark saved",
                benchmark_path=str(benchmark_path),
            )
            logger.dump_json(self.output_dir)

            if run_succeeded and not keep_auxiliary_files:
                self._delete_auxiliary_files(
                    required_paths=(
                        final_result_path,
                        prot_w_hydrogenated_ligs["full_protein"],
                        result_protein["formal_charges_path"],
                        self.output_dir / "formal_charges" / "formal_charges.json",
                        self.output_dir / "formal_charges" / CHARGE_SOURCES_FILENAME,
                        self.output_dir / "formal_charges" / HISTIDINE_TAUTOMERS_FILENAME,
                        Path(final_result_path).parent / CHARGE_SOURCES_FILENAME,
                        residue_map_path(self.output_dir),
                        preserved_blocks_path(self.output_dir),
                        atom_b_factors_path(self.output_dir),
                        atom_anisotrop_path(self.output_dir),
                        cryst1_path(self.output_dir),
                        disulfides_path(self.output_dir),
                        benchmark_path,
                        log_path,
                        analysis_dir / MMCIF_VALIDATION_FILENAME,
                    )
                )


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = load_arguments(argv)
    runner = MainRunner(
        base_output_dir=args.base_output_dir,
    )
    return runner.run(
        input_protein=args.input_protein,
        cutoff_radius=args.cutoff_radius,
        pH=args.pH,
        PDBFixer_enabled=args.PDBFixer_enabled,
        hydrogens_optimization_enabled=(
            args.hydrogens_optimization_enabled
        ),
        keep_auxiliary_files=args.keep_auxiliary_files,
        mmcif_validation_enabled=args.mmcif_validation_enabled,
    )


if __name__ == "__main__":
    main()

# python main.py --input-protein ".\mmCIFs\7KML.cif"

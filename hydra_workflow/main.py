import os
import json
import time
import numpy as np

from functools import wraps
from pathlib import Path
from pprint import pprint
from typing import Any, Callable

from hydra_workflow.mmcif_gate import MMCIF_VALIDATION_FILENAME, check_result
from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.protein_services import ProteinService
from hydra_workflow.services.ligands_services import GettingLigands
from hydra_workflow.services.charges_services import ChargesService
from hydra_workflow.services.charge_sources import CHARGE_SOURCES_FILENAME, unassigned_to_moleculekit
from hydra_workflow.services.ligand_bonds import LIGAND_BONDS_FILENAME
from hydra_workflow.services.histidine_tautomers import HISTIDINE_TAUTOMERS_FILENAME
from hydra_workflow.services.histidine_optimisation import OPTIMISED_STRUCTURE_FILENAME
from hydra_workflow.services.hydride_services import HydrideService
from hydra_workflow.services.covalent_services import CovalentService
from hydra_workflow.services.metal_services import MetalService
from hydra_workflow.services.hydrogen_optimisation_services import HydrogenOptimisationService
from hydra_workflow.services.output_finalizer import OutputFinalizer
from hydra_workflow.services.input_normalization import normalize_input
from hydra_workflow.services.altlocs import select_conformers
from hydra_workflow.services.internal_format import INTERNAL_SUFFIX, pdb_to_internal_cif
from hydra_workflow.services.input_metadata import (
    atom_anisotrop_path,
    atom_b_factors_path,
    capture_atom_anisotrop,
    capture_atom_b_factors,
    capture_input_residues,
    count_input_models,
    covalent_links_path,
    cryst1_path,
    disulfides_path,
    pdb_records_path,
    preserved_blocks_path,
    residue_map_path,
    save_covalent_links,
    save_cryst1,
    save_disulfides,
    save_pdb_records,
    save_preserved_blocks,
)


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
        output_dir: str | Path,
        ccd_path: str | Path,
        run_id: str | None = None,
    ) -> None:
        # folder where results are saved (created by run())
        self.output_dir = Path(output_dir)

        # wwPDB Chemical Component Dictionary (components-pub.sdf)
        self.ccd_path = str(ccd_path)

        # id of the run in run_log.json and benchmark.json
        self.run_id = run_id or self.output_dir.name

        # global run timer
        self.timings = dict()

        # for storing info whether protein has water in it or not
        self.has_water = False

        # all services
        self.ligands_services = GettingLigands()
        self.charges_services = ChargesService()
        self.protein_services = ProteinService(
            output_dir=str(self.output_dir)
        )
        self.covalent_services = CovalentService(
            output_dir=str(self.output_dir),
            ccd_path=self.ccd_path,
        )
        self.metal_services = MetalService(
            output_dir=str(self.output_dir),
            ccd_path=self.ccd_path,
        )
        self.hydrogen_optimisation_service = HydrogenOptimisationService(
            output_path=str(self.output_dir),
        )
        self.hydride_services = HydrideService(
            output_path=str(self.output_dir),
            ccd_path=self.ccd_path,
        )
        self.output_finalizer = OutputFinalizer()

    # --------- all services functions using decorator for time measuring ---------
    @timed_step("detect_input_format")
    def detect_input_format(self, structure_path: str) -> str:
        return self.protein_services.pdb_or_mmcif(
            structure_path=structure_path,
        )

    @timed_step("normalize_input")
    def normalize_input(self, structure_path: str) -> str:
        normalized_path = normalize_input(structure_path, self.output_dir)
        return structure_path if normalized_path is None else str(normalized_path)

    @timed_step("select_conformers")
    def select_conformers(self, structure_path: str, suffix: str) -> str:
        return select_conformers(structure_path, suffix, self.output_dir)

    @timed_step("convert_to_internal_format")
    def convert_to_internal_format(self, structure_path: str, suffix: str) -> str:
        """mmCIF copy of a PDB input (input_metadata/<stem>.internal.cif), so PDB and CIF
        inputs take the same code path from PDBFixer on (issue #8); a CIF input is used as it is."""

        if suffix == "pdb":
            return pdb_to_internal_cif(structure_path, self.output_dir)
        return structure_path

    @timed_step("fix_structure")
    def fix_structure(
        self, structure_path: str, suffix: str, add_missing_heteroatoms: bool = False
    ) -> str:
        return self.protein_services.fix_structure(
            structure_path=structure_path,
            suffix=suffix,
            ccd_path=self.ccd_path,
            add_missing_heteroatoms=add_missing_heteroatoms,
        )

    @timed_step("capture_input_metadata")
    def capture_input_metadata(
        self, structure_path: str, suffix: str, input_path: str
    ) -> list[dict[str, object]]:
        """structure_path: the single-conformer copy of the input
        (services.altlocs); input_path: the input itself."""

        if suffix == "cif":
            # metadata, entity and struct_conn categories and the data block name,
            # copied to the CIF result by the OutputFinalizer; struct_conn of the
            # chosen conformer, everything else verbatim from the input
            save_preserved_blocks(input_path, self.output_dir, struct_conn_path=structure_path)
        else:
            # CRYST1 and SCALEn records, copied to the PDB result by the OutputFinalizer
            save_cryst1(structure_path, self.output_dir)
            # LINK and TER records, written to the PDB result by the OutputFinalizer
            save_pdb_records(structure_path, self.output_dir)
        # per-atom input B-factors and occupancies, restored by the OutputFinalizer
        capture_atom_b_factors(structure_path, suffix, self.output_dir)
        # per-atom input anisotropic data, copied by the OutputFinalizer
        capture_atom_anisotrop(structure_path, suffix, self.output_dir)
        # declared disulfide bonds, kept free of hydrogens by the final Hydride step
        save_disulfides(structure_path, suffix, self.output_dir)
        # other declared covalent links (covale rows, LINK/LINKR records) with their
        # bond orders, added to the bond list by both Hydride steps; after
        # save_preserved_blocks, whose struct_conn rows it reads
        # (services/hydride_services.py)
        save_covalent_links(structure_path, suffix, self.output_dir)
        # only model 1 is used; warn about the dropped ones
        model_count = count_input_models(structure_path, suffix)
        if model_count > 1:
            logger.add(
                "Input has more than one model, only model 1 is used",
                level="WARNING",
                model_count=model_count,
                dropped_model_count=model_count - 1,
            )
        return capture_input_residues(structure_path=structure_path, suffix=suffix)

    @timed_step("normalize_residue_ids")
    def normalize_residue_ids(
        self,
        structure_path: str,
        suffix: str,
        original_residues: list[dict[str, object]] | None = None,
        input_format: str | None = None,
    ) -> str:
        return self.protein_services.normalize_residue_ids_with_biotite(
            structure_path=structure_path,
            suffix=suffix,
            original_residues=original_residues,
            input_format=input_format,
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
        pH: float,
    ) -> dict[str, object]:
        return self.hydride_services.add_hs_to_ligands_only_with_hydride(
            structure_path=structure_path,
            ligands_dict=ligands_dict,
            suffix=suffix,
            pH=pH,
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
        chain_id_map_path: str | None = None,
    ) -> np.ndarray:
        return self.protein_services.assign_formal_charges_to_protein(
            structure_path=structure_path,
            suffix=suffix,
            pH=pH,
            cutoff_radius=cutoff_radius,
            hydride_mask_path=hydride_mask_path,
            charges_path=charges_path,
            chain_id_map_path=chain_id_map_path,
        )

    @timed_step("assign_formal_charges_to_covalent_anchors")
    def assign_formal_charges_to_covalent_anchors(
        self,
        structure_path: str,
        formal_charges_arr: np.ndarray,
        pH: float,
        charge_sources: list[int] | np.ndarray | None,
        chain_id_map_path: str | None,
    ) -> dict[str, object]:
        return self.covalent_services.assign_formal_charges_to_covalent_anchors(
            structure_path=structure_path,
            formal_charges_arr=formal_charges_arr,
            pH=pH,
            charge_sources=charge_sources,
            chain_id_map_path=chain_id_map_path,
        )

    @timed_step("assign_formal_charges_to_metal_sites")
    def assign_formal_charges_to_metal_sites(
        self,
        structure_path: str,
        formal_charges_arr: np.ndarray,
        pH: float,
        input_structure_path: str,
        charge_sources: list[int] | np.ndarray | None,
        chain_id_map_path: str | None,
    ) -> dict[str, object]:
        return self.metal_services.assign_formal_charges_to_metal_sites(
            structure_path=structure_path,
            formal_charges_arr=formal_charges_arr,
            pH=pH,
            input_structure_path=input_structure_path,
            charge_sources=charge_sources,
            chain_id_map_path=chain_id_map_path,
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
        pH: float = 7.0,
        prepared_structure_path: str | None = None,
        has_water: bool = False,
        charge_sources: list[int] | np.ndarray | None = None,
        optimised_structure_path: str | None = None,
        ligand_bonds_path: str | None = None,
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
            optimised_structure_path=optimised_structure_path,
            ligand_bonds_path=ligand_bonds_path,
        )

    @timed_step("optimise_hydrogens")
    def optimise_hydrogens(
        self,
        structure_path: str,
        atom_charges: list[tuple[tuple[Any, ...], float]] | None = None,
    ) -> dict[str, object]:
        return self.hydrogen_optimisation_service.optimise_hydrogens(
            structure_path=structure_path,
            atom_charges=atom_charges,
        )

    @timed_step("finalize_output")
    def finalize_output(
        self,
        result_path: str,
        atom_charges: list[tuple[tuple[Any, ...], float]] | None = None,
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
            pdb_records_path=pdb_records_path(self.output_dir),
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
        because the web app uses them for viewing, logging, downloads and
        recomputation (``hydra-workflow recompute``).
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
        pH: int | float = 7.0,
        PDBFixer_enabled: bool = True,
        hydrogens_optimization_enabled: bool = False,
        keep_auxiliary_files: bool = True,
        mmcif_validation_enabled: bool = False,
        add_missing_heteroatoms: bool = False,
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
            run_id=self.run_id,
            metadata={
                "input_protein_path": input_protein,
                "output_dir": str(self.output_dir),
                "fix_enabled": PDBFixer_enabled,
                "optimize_hydrogens_enabled": hydrogens_optimization_enabled,
                "mmcif_validation_enabled": mmcif_validation_enabled,
                "add_missing_heteroatoms": add_missing_heteroatoms,
                "pH": pH,
                "cutoff_radius": cutoff_radius,
            }
        )

        # normalised copy of the input (input_metadata/<stem>.cif|.pdb), if one is needed
        normalized_input_path = None

        try:
            # --------- getting input protein file suffix (PDB or CIF) ---------
            suffix = self.detect_input_format(structure_path=input_protein)

            # --------- plain single-block .cif/.pdb copy of an unusual input ---------
            # (.mmcif, upper-case suffix, several CIF data blocks); used from here on,
            # the run log metadata keep the original input_protein_path
            pipeline_input = self.normalize_input(structure_path=input_protein)
            if pipeline_input != input_protein:
                normalized_input_path = pipeline_input
                input_protein = pipeline_input

            # --------- one conformer: altlocs, microheterogeneity, unlabelled alternatives ---------
            # (altlocs/<stem>.<ext>, or the input itself when it has none); every later
            # step reads it, the metal step's neutron detection and the mmCIF gate read the input
            main_protein_path = self.select_conformers(
                structure_path=input_protein,
                suffix=suffix,
            )

            # --------- original residue identities, before anything changes them ---------
            original_residues = self.capture_input_metadata(
                structure_path=main_protein_path,
                suffix=suffix,
                input_path=input_protein,
            )

            # --------- one internal format (mmCIF) from here on ---------
            # suffix (the input's format) still decides the result format and the mmCIF
            # gate; internal_suffix is the format of the files the next steps read
            main_protein_path = self.convert_to_internal_format(
                structure_path=main_protein_path,
                suffix=suffix,
            )
            internal_suffix = INTERNAL_SUFFIX

            # --------- optional PDBFixer ---------
            if PDBFixer_enabled:
                main_protein_path = self.fix_structure(
                    structure_path=main_protein_path,
                    suffix=internal_suffix,
                    add_missing_heteroatoms=add_missing_heteroatoms,
                )

            # --------- unique internal residue numbering + residue_map.json ---------
            main_protein_path = self.normalize_residue_ids(
                structure_path=main_protein_path,
                suffix=internal_suffix,
                original_residues=original_residues,
                input_format=suffix,
            )

            # --------- getting ligands, assigning charges and adding hydrogens ---------
            ligands_list = self.extract_ligands(
                structure_path=main_protein_path,
                suffix=internal_suffix,
            )
            charged_ligands_dict = self.assign_formal_charges_to_ligands(
                ccd_path=self.ccd_path,
                ligands_list=ligands_list,
                pH=pH,
            )
            prot_w_hydrogenated_ligs = self.add_hs_to_ligands_only_with_hydride(
                structure_path=main_protein_path,
                ligands_dict=charged_ligands_dict,
                suffix=internal_suffix,
                pH=pH,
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
                chain_id_map_path=prot_w_hydrogenated_ligs.get("chain_id_map_path"),
            )

            # --------- formal charges of protein groups covalently bound to hetero residues (empirical rules) ---------
            covalent_anchors = self.assign_formal_charges_to_covalent_anchors(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=source_formal_charges,
                pH=pH,
                # an unassigned ligand atom MoleculeKit gave a charge is from MoleculeKit (issue #6)
                charge_sources=unassigned_to_moleculekit(
                    prot_w_hydrogenated_ligs.get("charge_sources"), source_formal_charges
                ),
                chain_id_map_path=prot_w_hydrogenated_ligs.get("chain_id_map_path"),
            )
            source_formal_charges = covalent_anchors["formal_charges"]

            # --------- formal charges of metal-binding groups (empirical rules), side-chain flips at metal sites ---------
            metal_sites = self.assign_formal_charges_to_metal_sites(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=source_formal_charges,
                pH=pH,
                input_structure_path=input_protein,
                # with the "Covalent rule" sources of the step above
                charge_sources=covalent_anchors["charge_sources"],
                chain_id_map_path=prot_w_hydrogenated_ligs.get("chain_id_map_path"),
            )
            source_formal_charges = metal_sites["formal_charges"]

            # --------- adding hydrogens to whole structure with Hs on ligands ---------
            # (suffix: the input's format names the result, MAIN_RESULT.pdb or .cif)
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
                charge_sources=metal_sites["charge_sources"],
                optimised_structure_path=self.protein_services.optimised_structure_path,
                ligand_bonds_path=str(self.output_dir / "hydride" / LIGAND_BONDS_FILENAME),
            )

            # if Hydride fails
            if not isinstance(result_protein, dict):
                raise TypeError("Hydride step returned an unexpected result")

            # main result
            final_result_path = str(result_protein["result_path"])

            # --------- optional Hs optimalisation ---------
            if hydrogens_optimization_enabled:
                optimization_result = self.optimise_hydrogens(
                    structure_path=final_result_path,
                    atom_charges=result_protein["final_atom_charges"],
                )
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
                "run_id": self.run_id,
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
                        self.output_dir / "formal_charges" / "after_system_prepare.pdb",
                        self.output_dir / "formal_charges" / OPTIMISED_STRUCTURE_FILENAME,
                        self.output_dir / "formal_charges" / CHARGE_SOURCES_FILENAME,
                        self.output_dir / "formal_charges" / HISTIDINE_TAUTOMERS_FILENAME,
                        Path(final_result_path).parent / CHARGE_SOURCES_FILENAME,
                        # inputs of a later recompute (hydra_workflow.recompute)
                        self.output_dir / "hydride" / "chain_id_map.json",
                        self.output_dir / "hydride" / "dimorphite_charge_mask.npy",
                        self.output_dir / "hydride" / "interresidual_targets.json",
                        self.output_dir / "hydride" / LIGAND_BONDS_FILENAME,
                        normalized_input_path,
                        residue_map_path(self.output_dir),
                        preserved_blocks_path(self.output_dir),
                        atom_b_factors_path(self.output_dir),
                        atom_anisotrop_path(self.output_dir),
                        cryst1_path(self.output_dir),
                        pdb_records_path(self.output_dir),
                        disulfides_path(self.output_dir),
                        covalent_links_path(self.output_dir),
                        benchmark_path,
                        log_path,
                        analysis_dir / MMCIF_VALIDATION_FILENAME,
                    )
                )

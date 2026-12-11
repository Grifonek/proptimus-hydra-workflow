import os

from pathlib import Path

from hydra_workflow.mmcif_gate import MMCIF_VALIDATION_FILENAME, validate_result_cif
from hydra_workflow.run_record import RunRecord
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
from hydra_workflow.services.internal_format import INTERNAL_SUFFIX, to_internal_format
from hydra_workflow.services.input_metadata import (
    atom_anisotrop_path,
    atom_b_factors_path,
    capture_input_metadata,
    covalent_links_path,
    cryst1_path,
    disulfides_path,
    pdb_records_path,
    preserved_blocks_path,
    residue_map_path,
)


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

        # step timings, benchmark.json and the run log of this run
        record = RunRecord(run_id=self.run_id, output_dir=self.output_dir)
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

        try:
            result, normalized_input_path = self._run_steps(
                record,
                input_protein=input_protein,
                cutoff_radius=cutoff_radius,
                pH=pH,
                PDBFixer_enabled=PDBFixer_enabled,
                hydrogens_optimization_enabled=hydrogens_optimization_enabled,
                mmcif_validation_enabled=mmcif_validation_enabled,
                add_missing_heteroatoms=add_missing_heteroatoms,
            )
            run_succeeded = True
            return result

        except Exception as exc:
            record.fail(exc)
            logger.add_exception(exc, message="Pipeline failed")
            raise

        finally:
            benchmark_path = record.write_benchmark(record.benchmark())
            logger.add(
                "Run log saved",
                log_path=str(record.run_log_path),
            )
            logger.add(
                "Benchmark saved",
                benchmark_path=str(benchmark_path),
            )
            record.dump_run_log()

            if run_succeeded and not keep_auxiliary_files:
                self._delete_auxiliary_files(
                    required_paths=(
                        result["result_path"],
                        result["source_structure_path"],
                        result["formal_charges_path"],
                        self.output_dir / "formal_charges" / "after_system_prepare.pdb",
                        self.output_dir / "formal_charges" / OPTIMISED_STRUCTURE_FILENAME,
                        self.output_dir / "formal_charges" / CHARGE_SOURCES_FILENAME,
                        self.output_dir / "formal_charges" / HISTIDINE_TAUTOMERS_FILENAME,
                        Path(result["result_path"]).parent / CHARGE_SOURCES_FILENAME,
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
                        record.run_log_path,
                        record.analysis_dir / MMCIF_VALIDATION_FILENAME,
                    )
                )

    # --------- the pipeline, step by step ---------
    def _run_steps(
        self,
        record: RunRecord,
        input_protein: str,
        cutoff_radius: int | float,
        pH: int | float,
        PDBFixer_enabled: bool,
        hydrogens_optimization_enabled: bool,
        mmcif_validation_enabled: bool,
        add_missing_heteroatoms: bool,
    ) -> tuple[dict[str, object], str | None]:
        """Run the steps in order, each timed by ``record``; return the result of run() and the
        normalised copy of the input (input_metadata/<stem>.cif|.pdb), None if none was needed."""

        normalized_input_path = None

        # 1. input format (PDB or CIF)
        with record.step("detect_input_format"):
            suffix = self.protein_services.pdb_or_mmcif(structure_path=input_protein)

        # 2. plain single-block .cif/.pdb copy of an unusual input (.mmcif, upper-case
        # suffix, several CIF data blocks); used from here on, the run log metadata keep
        # the original input_protein_path
        with record.step("normalize_input"):
            pipeline_input = normalize_input(input_protein, self.output_dir)
        if pipeline_input is not None and str(pipeline_input) != input_protein:
            normalized_input_path = input_protein = str(pipeline_input)

        # 3. one conformer: altlocs, microheterogeneity, unlabelled alternatives
        # (altlocs/<stem>.<ext>, or the input itself when it has none); every later step
        # reads it, the metal step's neutron detection and the mmCIF gate read the input
        with record.step("select_conformers"):
            main_protein_path = select_conformers(input_protein, suffix, self.output_dir)

        # 4. input metadata and the original residue identities, before anything changes them
        with record.step("capture_input_metadata"):
            original_residues = capture_input_metadata(
                structure_path=main_protein_path,
                suffix=suffix,
                input_path=input_protein,
                output_dir=self.output_dir,
            )

        # 5. one internal format (mmCIF) from here on; suffix (the input's format) still
        # decides the result format and the mmCIF gate, internal_suffix is the format of
        # the files the next steps read
        with record.step("convert_to_internal_format"):
            main_protein_path = to_internal_format(main_protein_path, suffix, self.output_dir)
        internal_suffix = INTERNAL_SUFFIX

        # 6. optional PDBFixer
        if PDBFixer_enabled:
            with record.step("fix_structure"):
                main_protein_path = self.protein_services.fix_structure(
                    structure_path=main_protein_path,
                    suffix=internal_suffix,
                    ccd_path=self.ccd_path,
                    add_missing_heteroatoms=add_missing_heteroatoms,
                )

        # 7. unique internal residue numbering + residue_map.json
        with record.step("normalize_residue_ids"):
            main_protein_path = self.protein_services.normalize_residue_ids_with_biotite(
                structure_path=main_protein_path,
                suffix=internal_suffix,
                original_residues=original_residues,
                input_format=suffix,
            )

        # 8. ligands
        with record.step("extract_ligands"):
            ligands_list = self.ligands_services.extract_ligands(
                structure_path=main_protein_path,
                suffix=internal_suffix,
            )

        # 9. ligand formal charges
        with record.step("assign_formal_charges_to_ligands"):
            charged_ligands_dict = self.charges_services.assign_formal_charges_to_ligands(
                ccd_path=self.ccd_path,
                ligands_list=ligands_list,
                pH=pH,
            )

        # 10. ligand hydrogenation (Hydride, ligands only)
        with record.step("add_hs_to_ligands_only_with_hydride"):
            prot_w_hydrogenated_ligs = self.hydride_services.add_hs_to_ligands_only_with_hydride(
                structure_path=main_protein_path,
                ligands_dict=charged_ligands_dict,
                suffix=internal_suffix,
                pH=pH,
            )
        self.has_water = bool(
            prot_w_hydrogenated_ligs.get("has_water", False)
        )

        # 11. formal charges of the whole protein except the ligands (those already have theirs)
        with record.step("assign_formal_charges_to_protein"):
            source_formal_charges = self.protein_services.assign_formal_charges_to_protein(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                suffix=prot_w_hydrogenated_ligs["output_format"],
                pH=pH,
                cutoff_radius=cutoff_radius,
                hydride_mask_path=prot_w_hydrogenated_ligs["hydride_mask_path"],
                charges_path=prot_w_hydrogenated_ligs["charges_path"],
                chain_id_map_path=prot_w_hydrogenated_ligs.get("chain_id_map_path"),
            )

        # 12. formal charges of protein groups covalently bound to hetero residues (empirical rules)
        with record.step("assign_formal_charges_to_covalent_anchors"):
            covalent_anchors = self.covalent_services.assign_formal_charges_to_covalent_anchors(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=source_formal_charges,
                pH=pH,
                # an unassigned ligand atom MoleculeKit gave a charge is from MoleculeKit
                charge_sources=unassigned_to_moleculekit(
                    prot_w_hydrogenated_ligs.get("charge_sources"), source_formal_charges
                ),
                chain_id_map_path=prot_w_hydrogenated_ligs.get("chain_id_map_path"),
            )
        source_formal_charges = covalent_anchors["formal_charges"]

        # 13. formal charges of metal-binding groups (empirical rules), side-chain flips at metal sites
        with record.step("assign_formal_charges_to_metal_sites"):
            metal_sites = self.metal_services.assign_formal_charges_to_metal_sites(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=source_formal_charges,
                pH=pH,
                input_structure_path=input_protein,
                # with the "Covalent rule" sources of the step above
                charge_sources=covalent_anchors["charge_sources"],
                chain_id_map_path=prot_w_hydrogenated_ligs.get("chain_id_map_path"),
            )
        source_formal_charges = metal_sites["formal_charges"]

        # 14. final hydrogenation (Hydride, whole structure with the Hs on the ligands)
        # (suffix: the input's format names the result, MAIN_RESULT.pdb or .cif)
        with record.step("add_hs_with_hydride"):
            result_protein = self.hydride_services.add_hs_with_hydride(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=source_formal_charges,
                suffix=suffix,
                pH=pH,
                prepared_structure_path=self.protein_services.prepared_structure_path,
                has_water=self.has_water,
                chain_id_map_path=prot_w_hydrogenated_ligs.get("chain_id_map_path"),
                dimorphite_charge_mask=prot_w_hydrogenated_ligs.get("dimorphite_charge_mask"),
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

        # 15. optional hydrogen optimisation
        if hydrogens_optimization_enabled:
            with record.step("optimise_hydrogens"):
                optimization_result = self.hydrogen_optimisation_service.optimise_hydrogens(
                    structure_path=final_result_path,
                    atom_charges=result_protein["final_atom_charges"],
                )
            if isinstance(optimization_result, dict):
                optimized_result_path = optimization_result.get("result_path")
                if optimized_result_path:
                    final_result_path = str(optimized_result_path)

        # 16. format-level fixes of the result file, input metadata restored
        with record.step("finalize_output"):
            final_result_path = self.output_finalizer.finalize(
                final_result_path,
                atom_charges=result_protein["final_atom_charges"],
                bonds=result_protein["final_bonds"],
                atom_charge_sources=result_protein.get("final_atom_charge_sources"),
                residue_map_path=residue_map_path(self.output_dir),
                preserved_blocks_path=preserved_blocks_path(self.output_dir),
                atom_b_factors_path=atom_b_factors_path(self.output_dir),
                cryst1_path=cryst1_path(self.output_dir),
                atom_anisotrop_path=atom_anisotrop_path(self.output_dir),
                pdb_records_path=pdb_records_path(self.output_dir),
            )

        # 17. optional mmCIF validation gate
        if mmcif_validation_enabled:
            with record.step("validate_result_cif"):
                validate_result_cif(input_protein, suffix, final_result_path, self.output_dir)

        logger.add(
            "Pipeline completed successfully",
            result_protein_path=final_result_path
        )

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
        }, normalized_input_path

import os
import json
import time

from pathlib import Path
from datetime import datetime
from pprint import pprint

from services.ligands_services import GettingLigands
from services.protonation_services import ProtonationService
from services.protein_services import ProteinService
from services.hydrogen_optimisation_services import HydrogenOptimisationService
from services.hydride_services import HydrideService
from services.logger_services import logger

class MainRunner:
    def __init__(
        self,
        base_output_dir: str = "./all_results",
        fix: bool = True,
        optimize_hydrogens: bool = False,
        delete_optimisation_auxiliary_files: bool = True,
    ) -> None:
        # folder where results are saved
        self.base_output_dir = Path(base_output_dir)

        # PDBFixer
        self.fix = fix

        # final hydrogens optimization
        self.optimize_hydrogens = optimize_hydrogens

        # global run timer
        self.timings = dict()

        # timestamp of creating of folder
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

        # creating unique results folder for each run of main app
        self.output_dir = self.base_output_dir / f"results_{timestamp}"

        # all services
        self.ligands_services = GettingLigands()
        self.protonation_services = ProtonationService()
        self.protein_services = ProteinService(
            output_dir=str(self.output_dir)
        )
        self.hydrogen_optimisation_service = HydrogenOptimisationService(
            output_path=str(self.output_dir),
            delete_auxiliary_files=delete_optimisation_auxiliary_files,
        )
        self.hydride_services = HydrideService(
            output_path=str(self.output_dir)
        )
    
    # function for measuring time of run
    def _timed_step(self, step_name: str, fn, *args, **kwargs):
        timings = self.timings
        step_start = time.perf_counter()
        result = fn(*args, **kwargs)
        timings[step_name] = round(time.perf_counter() - step_start, 6)
        return result

    # main function for running the app
    def run(
        self,
        input_protein: str,
        radius: int | float = 12,
        pH: int | float = 7.2,
        pH_min: int | float = 7.2,
        pH_max: int | float = 7.2
    ) -> dict[str, object]:
        # making sure that specific results dir exists
        os.makedirs(self.output_dir, exist_ok=True)

        # for benchmark of the run
        run_started_at = time.perf_counter()

        # benchmark vals
        benchmark_status = "success"
        benchmark_error = None

        # init logger with run info
        logger.start_run(
            run_id=self.output_dir.name,
            metadata={
                "input_protein_path": input_protein,
                "output_dir": str(self.output_dir),
                "fix_enabled": self.fix,
                "optimize_hydrogens_enabled": self.optimize_hydrogens,
                "pH": pH,
                "pH_min": pH_min,
                "pH_max": pH_max,
                "radius": radius,
            }
        )

        try:
            # getting input protein file suffix (PDB or CIF)
            suffix = self._timed_step(
                "detect_input_format",
                self.protein_services.pdb_or_mmcif,
                input_protein
            )

            # path of protein used by downstream steps
            main_protein_path = input_protein

            # repairing skipped residue's indexes
            main_protein_path = self._timed_step(
                "normalize_residue_ids",
                self.protein_services.normalize_residue_ids_with_biotite,
                main_protein_path
            )

            # optional PDBFixer
            if self.fix:
                # fixing protein structure
                fixed_protein_structure = self._timed_step(
                    "fix_structure",
                    self.protein_services.fix_structure,
                    input_protein=main_protein_path,
                    suffix=suffix
                )

                # setting protein path to fixed protein
                main_protein_path = fixed_protein_structure

            # getting list of ligands from full protein with ligands
            ligands_list = self._timed_step(
                "extract_ligands",
                self.ligands_services.extract_ligands,
                path=main_protein_path,
                suffix=suffix
            )

            # estimating charges to ligand molecules if there are any
            protonated_ligands_dict = self._timed_step(
                "assign_formal_charges_to_ligands",
                self.protonation_services.assign_formal_charges_to_ligands,
                ccd_path="./CCD/components-pub.sdf",
                ligands_list=ligands_list,
                pH_min=pH_min,
                pH_max=pH_max
            )

            # i am not using it right now
            # residue_smiles = {}
            # for resname, ligand_data in protonated_ligands_dict.items():
            #     smiles = ligand_data.get("protonated_ligand")
            #     if smiles:
            #         residue_smiles[str(resname).strip().upper()] = str(smiles)

            # adding hydrogens to protonated ligands if there are any
            prot_w_hydrogenated_ligs = self._timed_step(
                "add_hs_to_ligands_only_with_hydride",
                self.hydride_services.add_hs_to_ligands_only_with_hydride,
                input_protein=main_protein_path,
                ligands_dict=protonated_ligands_dict,
                suffix=suffix
            )

            # assigning charges to whole protein except ligand molecules (those are already with charge)
            formal_charges_list = self._timed_step(
                "assign_formal_charges_to_protein",
                self.protein_services.assign_formal_charges_to_protein,
                path=prot_w_hydrogenated_ligs["full_protein"],
                suffix=prot_w_hydrogenated_ligs["output_format"],
                pH=pH,
                radius=radius,
                hydride_mask_path=prot_w_hydrogenated_ligs["hydride_mask_path"],
                charges_path=prot_w_hydrogenated_ligs["charges_path"],
                # residue_smiles=residue_smiles,
            )

            # adding hydrogens to whole structure with Hs on ligands
            result_protein = self._timed_step(
                "add_hs_with_hydride",
                self.hydride_services.add_hs_with_hydride,
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=formal_charges_list,
                suffix=suffix,
                chain_id_map_path=prot_w_hydrogenated_ligs.get(
                    "chain_id_map_path")
            )

            # if error
            if not isinstance(result_protein, dict):
                raise TypeError("Hydride step returned an unexpected result")

            # optional after hydrogenation optimalisation
            main_result_path = str(result_protein["result_path"])
            optimization_result = None
            if self.optimize_hydrogens:
                logger.add("Optimizing final hydrogenated structure")
                optimization_result = self._timed_step(
                    "optimise_hydrogens",
                    self.hydrogen_optimisation_service.optimise_hydrogens,
                    structure_path=result_protein["result_path"],
                )
                if isinstance(optimization_result, dict):
                    result_path = optimization_result.get("result_path")
                    if result_path:
                        result_protein["result_path"] = str(result_path)
                logger.add(
                    "Hydrogen optimisation completed",
                    optimized=bool(optimization_result and optimization_result.get("optimized")),
                    optimized_result_path=result_protein["result_path"],
                )

            logger.add(
                "Pipeline completed successfully",
                result_protein_path=str(result_protein["result_path"])
            )

            return {
                "result_path": str(result_protein["result_path"]),
                "main_result_path": main_result_path,
                "source_structure_path": str(prot_w_hydrogenated_ligs["full_protein"]),
                "formal_charges_path": str(result_protein["formal_charges_path"]),
                "optimization_result": optimization_result,
                "source_formal_charges_arr": (
                    formal_charges_list.tolist()
                    if hasattr(formal_charges_list, "tolist")
                    else list(formal_charges_list)
                ),
                "formal_charges_arr": result_protein["formal_charges_arr"],
            }

        except Exception as exc:
            benchmark_status = "failed"
            benchmark_error = str(exc)
            logger.add_exception(exc, message="Pipeline failed")
            raise

        finally:
            total_runtime_seconds = round(
                time.perf_counter() - run_started_at, 6)
            benchmark_payload = {
                "run_id": self.output_dir.name,
                "status": benchmark_status,
                "error": benchmark_error,
                "total_runtime_seconds": total_runtime_seconds,
                "step_runtime_seconds": self.timings,
            }

            analysis_dir = self.output_dir / "analysis"
            os.makedirs(analysis_dir, exist_ok=True)
            benchmark_path = analysis_dir / "benchmark.json"
            with open(benchmark_path, "w", encoding="utf-8") as f:
                json.dump(benchmark_payload, f, indent=2)

            log_path = logger.dump_json(self.output_dir)
            print(f"--- Run log saved to: {log_path} ---")
            print(f"--- Benchmark saved to: {benchmark_path} ---")


if __name__ == "__main__":
    runner = MainRunner()
    runner.run(
        # input_protein="./PDBs/1HVR.pdb",
        # input_protein="./mmCIFs/1HVR.cif",
        # input_protein="./PDBs/2PWS.pdb",
        # input_protein="./PDBs/1uzv.pdb",
        # input_protein="./mmCIFs/2PWS.cif",
        # input_protein="./mmCIFs/1H2O.cif",
        # input_protein="./PDBs/1ALF.pdb",
        # input_protein="./mmCIFs/1ALF.cif",
        # input_protein="./mmCIFs/1DWD.cif",
        # input_protein="./PDBs/3u5s.pdb",
        # input_protein="./PDBs/1uzv.pdb",
        # input_protein="./PDBs/7KML.pdb",
        # input_protein="./mmCIFs/7KML.cif",
        input_protein="./mmCIFs/6QNR.cif",
        radius=12,
        pH=7.2,
        pH_min=7.2,
        pH_max=7.2
    )

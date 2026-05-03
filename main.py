import os
from pathlib import Path
from datetime import datetime
from pprint import pprint

from services.ligands_services import GettingLigands
from services.protonation_services import ProtonationService
from services.protein_services import ProteinService
from services.hydride_services import HydrideService
from services.logger_services import logger


class MainRunner:
    # def __init__(self, base_output_dir: str = "./all_results", fix: bool = False) -> str:
    def __init__(self, base_output_dir: str = "./all_results", fix: bool = True) -> str:
        self.base_output_dir = Path(base_output_dir)
        self.fix = fix

        # creating unique results folder for each run of main app
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        self.output_dir = self.base_output_dir / f"results_{timestamp}"

        self.ligands_services = GettingLigands()
        self.protonation_services = ProtonationService()
        self.protein_services = ProteinService(output_dir=str(self.output_dir))
        self.hydride_services = HydrideService(
            output_path=str(self.output_dir))

    def run(
        self,
        full_protein_w_ligands: str,
        radius: int | float | None = None,
        pH: float = 7.2,
        pH_min: float = 7.2,
        pH_max: float = 7.2
    ) -> None:
        # making sure that specific results dir exists
        os.makedirs(self.output_dir, exist_ok=True)

        logger.start_run(
            run_id=self.output_dir.name,
            metadata={
                "input_path": full_protein_w_ligands,
                "output_dir": str(self.output_dir),
                "fix_enabled": self.fix,
                "pH": pH,
                "pH_min": pH_min,
                "pH_max": pH_max,
                "radius": radius,
            }
        )

        try:
            # getting input protein file suffix
            logger.add("Detecting input structure format")
            suffix = self.protein_services.pdb_or_mmcif(full_protein_w_ligands)
            logger.add("Input structure format detected", suffix=suffix)

            # path of protein used by downstream steps
            main_protein_path = full_protein_w_ligands

            # optional PDBFixer
            if self.fix:
                # fixing protein structure
                logger.add("Fixing input structure with PDBFixer")
                fixed_protein_structure = self.protein_services.fix_structure(
                    protein=full_protein_w_ligands,
                    suffix=suffix
                )

                # setting protein path to fixed protein
                main_protein_path = fixed_protein_structure
                logger.add(
                    "Structure fixing completed",
                    fixed_structure_path=fixed_protein_structure
                )

            # getting ligands from full protein with ligands
            logger.add("Extracting ligands from input structure")
            ligands_list = self.ligands_services.extract_ligands(
                path=main_protein_path,
                suffix=suffix
            )
            logger.add("Ligand extraction completed",
                       ligand_count=len(ligands_list))
            pprint(ligands_list)

            # estimating charges to ligand molecules if there are any
            logger.add("Assigning formal charges to ligands from CCD")
            protonated_ligands_dict = self.protonation_services.assign_formal_charges_to_ligands(
                ccd_path="./CCD/components-pub.sdf",
                ligand_names=ligands_list,
                pH_min=pH_min,
                pH_max=pH_max
            )
            logger.add(
                "Ligand protonation and charge assignment completed",
                ligand_count=len(protonated_ligands_dict)
            )
            pprint(protonated_ligands_dict)

            residue_smiles = {}
            for resname, ligand_data in protonated_ligands_dict.items():
                smiles = ligand_data.get("protonated_ligand")
                if smiles:
                    residue_smiles[str(resname).strip().upper()] = str(smiles)

            # adding hydrogens to protonated ligands if there are any
            logger.add("Adding hydrogens to ligands with Hydride")
            prot_w_hydrogenated_ligs = self.hydride_services.add_hs_to_ligands_only_with_hydride(
                structure_path=main_protein_path,
                ligands_dict=protonated_ligands_dict,
                suffix=suffix
            )
            logger.add(
                "Ligand-only hydrogenation completed",
                output_protein=prot_w_hydrogenated_ligs.get("full_protein"),
                output_format=prot_w_hydrogenated_ligs.get("output_format"),
            )
            pprint(prot_w_hydrogenated_ligs)

            # assigning charges to whole protein except ligand molecules (already with charge)
            logger.add("Assigning formal charges to full protein")
            formal_charges_list = self.protein_services.assign_formal_charges_to_protein(
                path=prot_w_hydrogenated_ligs["full_protein"],
                suffix=prot_w_hydrogenated_ligs["output_format"],
                pH=pH,
                radius=radius,
                hydride_mask_path=prot_w_hydrogenated_ligs["hydride_mask_path"],
                charges_path=prot_w_hydrogenated_ligs["charges_path"],
                residue_smiles=residue_smiles,
            )
            logger.add(
                "Full protein formal charge assignment completed",
                formal_charges_count=len(formal_charges_list)
            )

            # adding hydrogens to whole structure with ligands
            logger.add("Adding hydrogens to full structure")
            result_protein = self.hydride_services.add_hs_with_hydride(
                structure_path=prot_w_hydrogenated_ligs["full_protein"],
                formal_charges_arr=formal_charges_list,
                suffix=suffix,
                chain_id_map_path=prot_w_hydrogenated_ligs.get(
                    "chain_id_map_path")
            )
            logger.add(
                "Pipeline completed successfully",
                result_protein_path=str(result_protein)
            )

            return str(result_protein)

        except Exception as exc:
            logger.add_exception(exc, message="Pipeline failed")
            raise

        finally:
            log_path = logger.dump_json(self.output_dir)
            print(f"--- Run log saved to: {log_path} ---")


if __name__ == "__main__":
    runner = MainRunner()
    runner.run(
        # full_protein_w_ligands="./PDBs/1HVR.pdb",
        # full_protein_w_ligands="./mmCIFs/1HVR.cif",
        full_protein_w_ligands="./PDBs/2PWS.pdb",
        # full_protein_w_ligands="./PDBs/1H2O.pdb",
        # full_protein_w_ligands="./mmCIFs/2PWS.cif",
        # full_protein_w_ligands="./mmCIFs/1H2O.cif",
        # full_protein_w_ligands="./PDBs/1ALF.pdb",
        # full_protein_w_ligands="./mmCIFs/1ALF.cif",
        # full_protein_w_ligands="./mmCIFs/1DWD.cif",
        # full_protein_w_ligands="./PDBs/3u5s.pdb",
        # full_protein_w_ligands="./PDBs/1uzv.pdb",
        # full_protein_w_ligands="./mmCIFs/4aoc.cif",
        radius=12,
        pH=7.2,
        pH_min=7.2,
        pH_max=7.2
    )

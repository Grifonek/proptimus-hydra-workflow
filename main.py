import os
from pathlib import Path
from datetime import datetime

from services.ligands_services import GettingLigands
from services.protonation_services import ProtonationService
from services.protein_services import ProteinService
from services.hydride_services import HydrideService


class MainRunner:
    def __init__(self, base_output_dir: str = "./all_results", fix: bool = True) -> str:
        self.base_output_dir = Path(base_output_dir)
        self.fix = fix

        # creating unique results folder for each run of main app
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        self.output_dir = self.base_output_dir / f"results_{timestamp}"
        # self.output_dir = f"{self.base_output_dir}/results_{timestamp}"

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

        # getting ligands from full protein with ligands
        ligands_list = self.ligands_services.extract_ligands(
            path=full_protein_w_ligands
        )

        # estimating charges to ligand molecules if there are any
        protonated_ligands_dict = self.protonation_services.assign_formal_charges_to_ligands(
            ccd_path="./CCD/components-pub.sdf",
            ligand_names=ligands_list,
            pH_min=pH_min,
            pH_max=pH_max
        )

        # path of original protein
        main_protein_path = full_protein_w_ligands

        # optional PDBFixer
        if self.fix:
            # fixing protein structure
            fixed_protein_structure = self.protein_services.fix_structure(
                protein=full_protein_w_ligands
            )

            # setting orig protein to fixed protein
            main_protein_path = fixed_protein_structure

        # adding hydrogens to protonated ligands if there are any
        prot_w_hydrogenated_ligs = self.hydride_services.add_hs_to_ligands_only_with_hydride(
            structure_path=main_protein_path,
            ligands_dict=protonated_ligands_dict
        )

        # assigning charges to whole protein except ligand molecules (already with charge)
        formal_charges_list = self.protein_services.assign_formal_charges_to_protein(
            path=prot_w_hydrogenated_ligs["full_protein"],
            pH=pH,
            radius=radius,
            hydride_mask_path=prot_w_hydrogenated_ligs["hydride_mask_path"],
            charges_path=prot_w_hydrogenated_ligs["charges_path"]
        )

        # adding hydrogens to whole structure with ligands
        result_protein = self.hydride_services.add_hs_with_hydride(
            prot_w_hydrogenated_ligs["full_protein"],
            formal_charges_list
        )

        print("Result saved to...")
        return str(result_protein)


if __name__ == "__main__":
    runner = MainRunner()
    runner.run(
        # full_protein_w_ligands="./PDBs/2PWS.pdb",
        full_protein_w_ligands="./PDBs/1H2O.pdb",
        # full_protein_w_ligands="./mmCIFs/2PWS.cif",
        # full_protein_w_ligands="./mmCIFs/1H2O.cif",
        # full_protein_w_ligands="./PDBs/1ALF.pdb",
        # full_protein_w_ligands="./mmCIFs/1ALF.cif",
        radius=12,
        pH=7.2,
        pH_min=7.2,
        pH_max=7.2
    )

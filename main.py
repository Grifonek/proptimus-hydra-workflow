import os
from pathlib import Path

from services.protein_services import ProteinService
from services.protonation_services import ProtonationService
from services.hydride_services import HydrideService
from services.ligands_services import GettingLigands

class MainRunner:
    def __init__(self, output_dir: str = "./results", fix: bool = True) -> None:
        self.output_dir = Path(output_dir)
        self.fix = fix
        self.protein_services = ProteinService(output_dir=str(self.output_dir))
        self.protonation_services = ProtonationService()
        self.hydride_services = HydrideService(output_path=str(self.output_dir))
        self.ligands_services = GettingLigands()
    
    def run(self, full_protein_w_ligands: str, radius: int | float | None = None, pH: float = 1.0, pH_min: float = 1.0, pH_max: float = 1.0) -> None:
        # making sure that ./tmp dir exists
        os.makedirs(self.output_dir, exist_ok=True)

        # getting ligands from full protein with ligands
        ligands_list = self.ligands_services.extract_ligands(
            path=full_protein_w_ligands
        )

        # estimating charges to ligand molecules
        protonated_ligands_dict = self.protonation_services.assign_formal_charges_to_ligands(
            ccd_path="./CCD/components-pub.sdf",
            ligand_names=ligands_list,
            pH_min=pH_min,
            pH_max=pH_max
        )
        print("---------- protonated ligands ------------")
        print(protonated_ligands_dict)
        print("---------- protonated ligands ------------")

        # path of original protein
        orig_protein_path = full_protein_w_ligands # FIX NAME (ORIG)

        # optional PDBFixer
        if self.fix:
            # fixing protein structure
            fixed_protein_structure = self.protein_services.fix_structure(protein=full_protein_w_ligands)

            # setting orig protein to fixed protein
            orig_protein_path = fixed_protein_structure
        print(orig_protein_path)

        # adding hydrogens to protonated ligands
        prot_w_hydrogenated_ligs = self.hydride_services.add_hs_to_ligands_only_with_hydride(
            structure_path=orig_protein_path,
            ligands_dict=protonated_ligands_dict
        )
        print("---------- protein with Hs on ligands ------------")
        print(prot_w_hydrogenated_ligs)
        print("---------- protein with Hs on ligands ------------")

        # assigning charges to whole protein except ligand molecules (already with charge)
        formal_charges_list = self.protein_services.assign_formal_charges_to_protein(
            path=prot_w_hydrogenated_ligs["full_protein"],
            pH=pH,
            radius=radius,
            hydride_mask_path="./results/hydride_mask.npy",
            charges_path="./results/ligand_charges.npy"
        )
        print("---------- protein with Hs on ligands ------------")
        print(formal_charges_list)
        print("---------- protein with Hs on ligands ------------")

        # 3) adding hydrogens to ligand molecule .. 3 add hydrogens to whole structure
        # self.hydride_services.add_hs_with_hydride(protonated_mol)

        # moleculekit ph 0 & 14
        # partial charges to formal charges function


# if __name__ == "__main__":
#     runner = MainRunner(output_dir="./tmp")
#     runner.run(
#         full_protein_w_ligands="./mmCIFs/2PWS.cif",
#         protein_path="./mmCIFs/AF-Q9FFD0-F1-model_v6.cif",
#         ligand_path="./PDBs/PPI_ideal.sdf",
#         pH=7.0,
#         pH_min=6.8,
#         pH_max=7.9,
#         radius=12
#     )

if __name__ == "__main__":
    runner = MainRunner(output_dir="./results")
    runner.run(
        full_protein_w_ligands="./PDBs/2PWS.pdb",
        # full_protein_w_ligands="./mmCIFs/2PWS.cif",
        radius=12,
        pH=13.0,
        pH_min=13.0,
        pH_max=13.0
    )
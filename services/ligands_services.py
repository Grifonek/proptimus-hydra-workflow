from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.PDBParser import PDBParser
from pathlib import Path

import os


class GettingLigands:
    """
    Service that loads an mmCIF and extracts ligand names for later usage.
    """

    WATER_NAMES = {'HOH'}

    def __pdb_or_mmcif(self, path: str) -> str:
        """
        Function for checking if given file is .pdb or .cif
        """

        if Path(path).suffix == ".pdb":
            return "pdb"

        if Path(path).suffix == ".cif":
            return "cif"

        # if file not pdb or cif, error
        raise RuntimeError("Input file should be .pdb or .mmcif file!")

    # function for .cif files
    def __extract_ligands_from_cif(self, cif_path: str) -> list:
        cif = MMCIF2Dict(cif_path)

        # getting IDs and types
        comp_ids = cif["_chem_comp.id"]
        comp_types = cif["_chem_comp.type"]

        # creating list of ligands (type == "non-polymer")
        ligand_names = [
            comp_ids[i]
            for i, t in enumerate(comp_types)
            if "non-polymer" in t.lower() and comp_ids[i].upper() not in self.WATER_NAMES
        ]

        return ligand_names

    # function for .pdb files
    def __extract_ligands_from_pdb(self, pdb_path: str) -> list:
        parser = PDBParser(QUIET=True)

        # creating structure from pdb file
        structure = parser.get_structure("pdb_struct", pdb_path)

        ligand_names = list()
        for model in structure:
            for chain in model:
                for residue in chain:
                    het_flag = residue.id[0]
                    resname = residue.resname.upper()

                    # skipping water
                    if resname in self.WATER_NAMES:
                        continue

                    # " " = AA, "H*" = ligand
                    if het_flag != " ":
                        ligand_names.append(resname)

        return ligand_names

    # main function for extracting ligands from full protein with ligands file
    def extract_ligands(self, path: str) -> list:
        # getting file suffix
        suffix = self.__pdb_or_mmcif(path)

        print(f"--- Extracting ligands from {suffix} file ---")

        if suffix == "pdb":
            result = self.__extract_ligands_from_pdb(path)
        else:
            result = self.__extract_ligands_from_cif(path)

        if len(result) != 0:
            print(f"Found {len(result)} ligand/s in your protein")
        else:
            print("Your protein has no ligand/s")

        return result

from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from services.logger_services import logger


class GettingLigands:
    """
    Service that loads an PDB or mmCIF and extracts ligand names for later usage.
    """

    WATER_NAMES = {'HOH'}
    RESIDUES_PROCESSED_BY_PDB2PQR = {'ALA', 'AR0', 'ARG', 'ASH', 'ASN', 'ASP', 'CYM', 'CYS', 'CYX', 'DA', 'DA3',
                                     'DA5', 'DC', 'DC3', 'DC5', 'DG', 'DG3', 'DG5', 'DT', 'DT3', 'GLH', 'GLN',
                                     'GLU', 'GLY', 'HID', 'HIE', 'HIP', 'HIS', 'HOH', 'HSD', 'HSE', 'HSP', 'ILE',
                                     'LEU', 'LYN', 'LYS', 'MET', 'PHE', 'PRO', 'RA', 'RA3', 'RA5', 'RC', 'RC3',
                                     'RC5', 'RG', 'RG3', 'RG5', 'RU', 'RU3', 'RU5', 'SER', 'THR', 'TRP', 'TYM',
                                     'TYR', 'VAL', 'WAT', "A", "C", "G", "U"} # adding SEC fixes 3U5S errors

    def __extract_ligands_from_structure(self, structure) -> list[str]:
        """
        Main function for extracting ligands from loaded PDB or CIF files
        """

        # if residue not in that dict, it has to be ligand
        residues_processed_by_hydride = [
            residue for residue in structure.get_residues()
            if residue.resname.strip().upper() not in self.RESIDUES_PROCESSED_BY_PDB2PQR
        ]

        # returning list of ligands
        return sorted({
            residue.resname.strip().upper()
            for residue in residues_processed_by_hydride
        })

    def __extract_ligands_from_cif(self, cif_path: str) -> list[str]:
        """
        Function for extracting ligand from CIF files
        """

        try:
            parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure("cif_struct", cif_path)
            return self.__extract_ligands_from_structure(structure)
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Failed to extract ligands from CIF structure"
            )
            raise

    def __extract_ligands_from_pdb(self, pdb_path: str) -> list[str]:
        """
        Function for extracting ligand from PDB files
        """

        try:            
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure("pdb_struct", pdb_path)
            return self.__extract_ligands_from_structure(structure)
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Failed to extract ligands from PDB structure"
            )
            raise

    def extract_ligands(self, path: str, suffix: str) -> list[str]:
        """
        Main function for extracting ligands from protein
        """

        logger.add("Extracting ligands from input structure")

        if suffix == "pdb":
            result = self.__extract_ligands_from_pdb(path)
        else:
            result = self.__extract_ligands_from_cif(path)

        if len(result) != 0:
            print(f"Found {len(result)} ligand/s in your protein")
        else:
            logger.add(
                "No ligands found in input structure",
                level="WARNING",
                suffix=suffix,
                path=path
            )
            print("Your protein has no ligand/s")
        
        logger.add("Ligand extraction completed", ligand_count=len(result))

        return result

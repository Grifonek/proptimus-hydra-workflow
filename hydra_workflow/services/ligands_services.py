from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBParser import PDBParser
from typing import Any
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger


class GettingLigands:
    """
    Service that loads an PDB or mmCIF and extracts ligand names for later usage
    """

    WATER_NAMES = {'HOH', 'DOD'}
    RESIDUES_PROCESSED_BY_PDB2PQR = {'ALA', 'AR0', 'ARG', 'ASH', 'ASN', 'ASP', 'CYM', 'CYS', 'CYX', 'DA', 'DA3',
                                     'DA5', 'DC', 'DC3', 'DC5', 'DG', 'DG3', 'DG5', 'DT', 'DT3', 'GLH', 'GLN',
                                     'GLU', 'GLY', 'HID', 'HIE', 'HIP', 'HIS', 'HOH', 'HSD', 'HSE', 'HSP', 'ILE',
                                     'LEU', 'LYN', 'LYS', 'MET', 'PHE', 'PRO', 'RA', 'RA3', 'RA5', 'RC', 'RC3',
                                     'RC5', 'RG', 'RG3', 'RG5', 'RU', 'RU3', 'RU5', 'SER', 'THR', 'TRP', 'TYM',
                                     'TYR', 'VAL', 'WAT', 'DOD', "A", "C", "G", "U"}

    def __extract_ligands_from_structure(self, structure: Any) -> list[str]:
        """
        Sorted unique names of the residues PDB2PQR does not process
        """

        ligands = [
            residue for residue in structure.get_residues()
            if residue.resname.strip().upper() not in self.RESIDUES_PROCESSED_BY_PDB2PQR
        ]

        return sorted({
            ligand.resname.strip().upper()
            for ligand in ligands
        })

    def __extract_ligands_from_file(
        self,
        structure_path: str,
        suffix: str,
    ) -> list[str]:
        """
        Extract ligands from a PDB or CIF file using the matching parser
        """

        parser_class = PDBParser if suffix == "pdb" else MMCIFParser
        structure_id = f"{suffix}_struct"

        try:
            parser = parser_class(QUIET=True)
            structure = parser.get_structure(structure_id, structure_path)
            return self.__extract_ligands_from_structure(structure)
        except Exception as exc:
            logger.add_exception(
                exc,
                message=f"Failed to extract ligands from {suffix.upper()} structure",
                code=EventCode.LIGAND_EXTRACTION_FAILED,
            )
            raise

    def extract_ligands(self, structure_path: str, suffix: str) -> list[str]:
        """
        Main function for extracting ligands from protein
        """

        logger.add("Extracting ligands from input structure")

        result = self.__extract_ligands_from_file(structure_path, suffix)

        if len(result) == 0:
            logger.add(
                "No ligands found in input structure",
                suffix=suffix,
                path=structure_path
            )
        
        logger.add("Ligand extraction completed", ligand_count=len(result))

        return result

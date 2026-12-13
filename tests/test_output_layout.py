"""The files that are not auxiliary: what ``run --delete-auxiliary-files`` keeps."""

import unittest
from pathlib import Path

from hydra_workflow.output_layout import not_auxiliary_files, source_structure_path

OUT = Path("/runs/job")

# a run with a CIF result and a normalised input, written out by hand
KEPT = {
    "main_results/MAIN_RESULT.cif",
    "main_results/charge_sources.json",
    "hydride/protein_w_hs_on_ligands.cif",
    "hydride/dimorphite_charge_mask.npy",
    "hydride/interresidual_targets.json",
    "hydride/ligand_bonds.json",
    "formal_charges/formal_charges.npy",
    "formal_charges/after_system_prepare.pdb",
    "formal_charges/after_system_prepare_optimised.pdb",
    "formal_charges/charge_sources.json",
    "formal_charges/histidine_tautomers.json",
    "input_metadata/1abc.cif",
    "input_metadata/residue_map.json",
    "input_metadata/preserved_blocks.cif",
    "input_metadata/atom_b_factors.json",
    "input_metadata/atom_anisotrop.json",
    "input_metadata/cryst1.pdb",
    "input_metadata/pdb_records.pdb",
    "input_metadata/disulfides.json",
    "input_metadata/covalent_links.json",
    "analysis/benchmark.json",
    "analysis/run_log.json",
    "analysis/mmcif_validation.json",
}


class NotAuxiliaryFilesTest(unittest.TestCase):
    def kept(self, normalized_input_path):
        return {
            path.relative_to(OUT).as_posix()
            for path in not_auxiliary_files(
                OUT,
                result_path=OUT / "main_results" / "MAIN_RESULT.cif",
                source_structure_path=str(source_structure_path(OUT)),
                formal_charges_path=str(OUT / "formal_charges" / "formal_charges.npy"),
                normalized_input_path=normalized_input_path,
            )
        }

    def test_cif_result_with_normalised_input(self):
        self.assertEqual(self.kept(str(OUT / "input_metadata" / "1abc.cif")), KEPT)

    def test_without_normalised_input(self):
        self.assertEqual(self.kept(None), KEPT - {"input_metadata/1abc.cif"})


class SourceStructurePathTest(unittest.TestCase):
    def test_source_structure_is_always_mmcif(self):
        # PDB and CIF inputs alike: the intermediate of steps 10-14 is mmCIF
        self.assertEqual(source_structure_path(OUT), OUT / "hydride" / "protein_w_hs_on_ligands.cif")


if __name__ == "__main__":
    unittest.main()

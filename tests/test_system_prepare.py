"""system_prepare_chunks.system_prepare: the MoleculeKit settings of every systemPrepare call
(no debumping, H-bond optimisation only on request, termini for the pH, force-field charges)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from moleculekit.tools import preparation

from hydra_workflow.services.system_prepare_chunks import (
    C_TERMINUS_PKA,
    N_TERMINUS_PKA,
    neutral_termini,
    system_prepare,
)


class NeutralTerminiTest(unittest.TestCase):
    def test_both_termini_charged_at_neutral_pH(self):
        self.assertEqual(neutral_termini(7.0), (False, False))

    def test_amine_neutral_from_its_pKa_up(self):
        self.assertEqual(neutral_termini(N_TERMINUS_PKA), (True, False))
        self.assertEqual(neutral_termini(14.0), (True, False))
        self.assertEqual(neutral_termini(N_TERMINUS_PKA - 0.1), (False, False))

    def test_carboxyl_neutral_below_its_pKa(self):
        self.assertEqual(neutral_termini(C_TERMINUS_PKA), (False, False))
        self.assertEqual(neutral_termini(C_TERMINUS_PKA - 0.1), (False, True))
        self.assertEqual(neutral_termini(0.0), (False, True))


class SystemPrepareTest(unittest.TestCase):
    def run_with_fake_system_prepare(self, pH: float, **options) -> tuple[dict, np.ndarray]:
        """The keyword arguments _pdb2pqr gets inside system_prepare at pH, and the
        Molecule.charge of the converted result"""

        seen: dict = {}
        biomolecule = SimpleNamespace(atoms=[SimpleNamespace(ffcharge=-0.5), SimpleNamespace(ffcharge=0.25)])

        def fake_pdb2pqr(*args, **kwargs):
            seen.update(kwargs)
            return [], None, biomolecule

        def fake_biomolecule_to_molecule(converted):
            # MoleculeKit's converter leaves Molecule.charge at zero
            return SimpleNamespace(charge=np.zeros(len(converted.atoms), dtype=np.float32))

        def fake_system_prepare(molecule, **kwargs):
            # systemPrepare calls the module's functions by name
            _, _, result = preparation._pdb2pqr("input.pdb", ph=kwargs["pH"])
            return preparation._biomolecule_to_molecule(result)

        with mock.patch.object(preparation, "_pdb2pqr", fake_pdb2pqr), mock.patch.object(
            preparation, "_biomolecule_to_molecule", fake_biomolecule_to_molecule
        ), mock.patch.object(preparation, "systemPrepare", fake_system_prepare):
            prepared = system_prepare("molecule", pH=pH, **options)
            # the changes hold for the call only
            self.assertIs(preparation._pdb2pqr, fake_pdb2pqr)
            self.assertIs(preparation._biomolecule_to_molecule, fake_biomolecule_to_molecule)
        return seen, prepared.charge

    def test_pdb2pqr_settings_for_the_pH(self):
        defaults = {"debump": False, "opt": False}
        self.assertEqual(self.run_with_fake_system_prepare(14.0)[0], {"ph": 14.0, **defaults, "neutraln": True, "neutralc": False})
        self.assertEqual(self.run_with_fake_system_prepare(2.0)[0], {"ph": 2.0, **defaults, "neutraln": False, "neutralc": True})
        self.assertEqual(self.run_with_fake_system_prepare(7.0)[0], {"ph": 7.0, **defaults, "neutraln": False, "neutralc": False})

    def test_hbond_optimisation_only_on_request(self):
        self.assertTrue(self.run_with_fake_system_prepare(7.0, opt=True)[0]["opt"])

    def test_force_field_charges_kept(self):
        np.testing.assert_array_equal(self.run_with_fake_system_prepare(7.0)[1], np.array([-0.5, 0.25], dtype=np.float32))

    def test_changes_are_undone_when_system_prepare_fails(self):
        original_pdb2pqr = preparation._pdb2pqr
        original_converter = preparation._biomolecule_to_molecule
        with mock.patch.object(preparation, "systemPrepare", side_effect=RuntimeError("pdb2pqr failed")):
            with self.assertRaises(RuntimeError):
                system_prepare("molecule", pH=14.0)
        self.assertIs(preparation._pdb2pqr, original_pdb2pqr)
        self.assertIs(preparation._biomolecule_to_molecule, original_converter)


if __name__ == "__main__":
    unittest.main()

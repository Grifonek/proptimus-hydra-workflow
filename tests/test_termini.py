"""Termini protonated for the pH in every systemPrepare call (system_prepare_chunks.system_prepare)."""

import unittest
from unittest import mock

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
    def run_with_fake_system_prepare(self, pH: float) -> dict:
        """The keyword arguments _pdb2pqr gets inside system_prepare at pH"""

        seen: dict = {}

        def fake_pdb2pqr(*args, **kwargs):
            seen.update(kwargs)

        def fake_system_prepare(molecule, **kwargs):
            # systemPrepare calls the module's _pdb2pqr by name
            preparation._pdb2pqr("input.pdb", ph=kwargs["pH"])
            return molecule, None

        with mock.patch.object(preparation, "_pdb2pqr", fake_pdb2pqr), mock.patch.object(
            preparation, "systemPrepare", fake_system_prepare
        ):
            system_prepare("molecule", pH=pH, return_details=True)
            # the patch holds for the call only
            self.assertIs(preparation._pdb2pqr, fake_pdb2pqr)
        return seen

    def test_termini_flags_reach_pdb2pqr(self):
        self.assertEqual(self.run_with_fake_system_prepare(14.0), {"ph": 14.0, "neutraln": True, "neutralc": False})
        self.assertEqual(self.run_with_fake_system_prepare(2.0), {"ph": 2.0, "neutraln": False, "neutralc": True})
        self.assertEqual(self.run_with_fake_system_prepare(7.0), {"ph": 7.0, "neutraln": False, "neutralc": False})

    def test_patch_is_undone_when_system_prepare_fails(self):
        original = preparation._pdb2pqr
        with mock.patch.object(preparation, "systemPrepare", side_effect=RuntimeError("pdb2pqr failed")):
            with self.assertRaises(RuntimeError):
                system_prepare("molecule", pH=14.0)
        self.assertIs(preparation._pdb2pqr, original)


if __name__ == "__main__":
    unittest.main()

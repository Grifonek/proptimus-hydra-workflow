"""Charge-source labels: "Covalent rule" is appended as code 8 (ADR-0003),
so the labels of an older charge_sources.json stay a prefix."""

import unittest

from hydra_workflow.services.charge_sources import CHARGE_SOURCE_LABELS, COVALENT_RULE

#: labels of develop before the port of f8625f2 (codes 0-7)
DEVELOP_LABELS = (
    "MoleculeKit", "Curated table", "CCD", "Dimorphite-DL", "Manual", "Empirical rule",
    "Cofactor table", "Unassigned",
)


class ChargeSourceLabelsTest(unittest.TestCase):
    def test_older_labels_are_a_prefix(self):
        self.assertEqual(CHARGE_SOURCE_LABELS[: len(DEVELOP_LABELS)], DEVELOP_LABELS)

    def test_covalent_rule_is_code_8(self):
        self.assertEqual(COVALENT_RULE, 8)
        self.assertEqual(CHARGE_SOURCE_LABELS[COVALENT_RULE], "Covalent rule")


if __name__ == "__main__":
    unittest.main()

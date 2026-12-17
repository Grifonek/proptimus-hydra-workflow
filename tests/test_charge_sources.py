"""Charge-source labels: the "Cofactor table" label is gone with the cofactor
table (merged into the curated ligand table), so the later codes moved down."""

import unittest

from hydra_workflow.services.charge_sources import (
    CHARGE_SOURCE_LABELS,
    COVALENT_RULE,
    UNASSIGNED,
)


class ChargeSourceLabelsTest(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(
            CHARGE_SOURCE_LABELS,
            (
                "MoleculeKit", "Curated table", "CCD", "Dimorphite-DL", "Manual",
                "Empirical rule", "Unassigned", "Covalent rule",
            ),
        )

    def test_codes_index_their_labels(self):
        self.assertEqual(CHARGE_SOURCE_LABELS[UNASSIGNED], "Unassigned")
        self.assertEqual(CHARGE_SOURCE_LABELS[COVALENT_RULE], "Covalent rule")


if __name__ == "__main__":
    unittest.main()

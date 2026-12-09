"""Unit tests of the radical centres of hetero residues (services/radicals.py).

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests

The radical centres come from the pinned CCD (ADR-0004): ``HYDRA_CCD_PATH``, or
``CCD/components-pub.sdf`` of the repository when it is not set.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import biotite.structure.info as info
import numpy as np

from hydra_workflow.services.radicals import radical_atom_mask, radical_atom_names

CCD_PATH = os.environ.get("HYDRA_CCD_PATH") or str(
    Path(__file__).resolve().parents[1] / "CCD" / "components-pub.sdf"
)


@unittest.skipUnless(Path(CCD_PATH).is_file(), f"no pinned CCD file at {CCD_PATH}")
class RadicalTest(unittest.TestCase):
    def test_radicals_of_the_ccd(self):
        self.assertEqual(radical_atom_names("NO", CCD_PATH), {"N"})      # nitric oxide N=O
        self.assertEqual(radical_atom_names("2NO", CCD_PATH), {"O1"})    # nitrogen dioxide
        self.assertEqual(radical_atom_names("MTN", CCD_PATH), {"O1"})    # nitroxide spin label

    def test_closed_shell_components(self):
        for name in ("OXY", "NO2", "CMO", "O", "HEM", "ALA", "HOH", "FAD"):
            self.assertEqual(radical_atom_names(name, CCD_PATH), frozenset(), name)

    def test_mask(self):
        no = info.residue("NO")
        no.hetero[:] = True
        ala = info.residue("ALA")
        atoms = ala + no
        mask = radical_atom_mask(atoms, CCD_PATH)
        self.assertEqual(list(np.flatnonzero(mask)), [ala.array_length()])


if __name__ == "__main__":
    unittest.main()

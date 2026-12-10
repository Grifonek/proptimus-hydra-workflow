"""Unit tests of the polar-hydrogen transfer from the MoleculeKit opt=True result
(services/polar_hydrogens.transfer_optimised_hydrogens, issues #12 and #84).

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests

The structure is an ideal CCD Cys and Ser (biotite's bundled CCD, with H). Our
structure has HG where Hydride puts it (S-H 1.34 A, O-H 0.96 A); the MoleculeKit
result is a PDB file with the same heavy atoms and HG where pdb2pqr puts it: 1.00 A
from the parent, in another direction.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import biotite.structure as struc
import biotite.structure.info as info
from biotite.structure.io.pdb import PDBFile

from hydra_workflow.services.polar_hydrogens import transfer_optimised_hydrogens

HYDRIDE_SH = 1.34
HYDRIDE_OH = 0.96
PDB2PQR_XH = 1.00


def _residue(name: str, res_id: int, shift: np.ndarray) -> struc.AtomArray:
    residue = info.residue(name)
    # drop the terminal H that a residue in a chain does not have
    residue = residue[~np.isin(residue.atom_name, ["H2", "OXT", "HXT"])]
    residue.coord = residue.coord + shift
    residue.chain_id[:] = "A"
    residue.res_id[:] = res_id
    residue.hetero[:] = False
    return residue


def _index(atoms: struc.AtomArray, res_id: int, name: str) -> int:
    return int(np.flatnonzero((atoms.res_id == res_id) & (atoms.atom_name == name))[0])


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


class TransferOptimisedHydrogensTest(unittest.TestCase):
    def setUp(self) -> None:
        self.atoms = _residue("CYS", 1, np.zeros(3)) + _residue("SER", 2, np.array([20.0, 0.0, 0.0]))
        self.sg = _index(self.atoms, 1, "SG")
        self.cys_hg = _index(self.atoms, 1, "HG")
        self.og = _index(self.atoms, 2, "OG")
        self.ser_hg = _index(self.atoms, 2, "HG")
        # Hydride's placement
        self.atoms.coord[self.cys_hg] = self.atoms.coord[self.sg] + HYDRIDE_SH * _unit([0, 0, 1])
        self.atoms.coord[self.ser_hg] = self.atoms.coord[self.og] + HYDRIDE_OH * _unit([0, 1, 0])
        # pdb2pqr's optimised direction
        self.cys_direction = _unit([1, 1, 0])
        self.ser_direction = _unit([1, 0, 1])
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _optimised_file(self, cys_length: float = PDB2PQR_XH) -> Path:
        optimised = self.atoms.copy()
        optimised.coord[self.cys_hg] = optimised.coord[self.sg] + cys_length * self.cys_direction
        optimised.coord[self.ser_hg] = optimised.coord[self.og] + PDB2PQR_XH * self.ser_direction
        heavy_or_hg = (optimised.element != "H") | (optimised.atom_name == "HG")
        path = Path(self._tmp.name) / "after_system_prepare_optimised.pdb"
        pdb_file = PDBFile()
        pdb_file.set_structure(optimised[heavy_or_hg])
        pdb_file.write(str(path))
        return path

    def _bond(self, parent: int, hydrogen: int) -> tuple[float, np.ndarray]:
        vector = self.atoms.coord[hydrogen] - self.atoms.coord[parent]
        return float(np.linalg.norm(vector)), _unit(vector)

    def test_keeps_optimised_direction_at_hydride_bond_length(self) -> None:
        transferred = transfer_optimised_hydrogens(self.atoms, self._optimised_file())

        self.assertEqual(sorted(transferred.tolist()), sorted([self.cys_hg, self.ser_hg]))
        length, direction = self._bond(self.sg, self.cys_hg)
        self.assertAlmostEqual(length, HYDRIDE_SH, delta=0.01)
        np.testing.assert_allclose(direction, self.cys_direction, atol=0.01)
        length, direction = self._bond(self.og, self.ser_hg)
        self.assertAlmostEqual(length, HYDRIDE_OH, delta=0.01)
        np.testing.assert_allclose(direction, self.ser_direction, atol=0.01)

    def test_skips_group_whose_optimised_h_sits_on_the_parent(self) -> None:
        hydride_hg = self.atoms.coord[self.cys_hg].copy()

        transferred = transfer_optimised_hydrogens(self.atoms, self._optimised_file(cys_length=0.0))

        self.assertEqual(transferred.tolist(), [self.ser_hg])
        np.testing.assert_allclose(self.atoms.coord[self.cys_hg], hydride_hg)


if __name__ == "__main__":
    unittest.main()

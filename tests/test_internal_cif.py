"""save_internal_cif: the mmCIF source structure must be readable by MoleculeKit (issue #100)."""

import tempfile
import unittest
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io as strucio
import numpy as np
from moleculekit.molecule import Molecule

from hydra_workflow.services.internal_format import save_internal_cif


def linked_structure() -> struc.AtomArray:
    """A Cys whose SG is covalently bound to a hetero residue (a struct_conn covale link)."""

    names = ["N", "CA", "C", "O", "CB", "SG", "C1", "O1"]
    atoms = struc.AtomArray(len(names))
    atoms.chain_id[:] = ["A"] * 6 + ["AB"] * 2
    atoms.res_id[:] = [5] * 6 + [101] * 2
    atoms.res_name[:] = ["CYS"] * 6 + ["LIG"] * 2
    atoms.hetero[:] = [False] * 6 + [True] * 2
    atoms.atom_name[:] = names
    atoms.element[:] = ["N", "C", "C", "O", "C", "S", "C", "O"]
    atoms.coord = np.arange(len(names) * 3, dtype=float).reshape(-1, 3) * 0.5
    atoms.bonds = struc.BondList(
        len(names),
        np.array([[0, 1, 1], [1, 2, 1], [2, 3, 2], [1, 4, 1], [4, 5, 1], [6, 7, 2], [5, 6, 1]]),
    )
    return atoms


class SaveInternalCifTest(unittest.TestCase):
    def test_moleculekit_reads_a_covalent_link(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.cif"
            save_internal_cif(path, linked_structure())

            molecule = Molecule(str(path))

        self.assertEqual(molecule.numAtoms, 8)
        self.assertEqual(list(molecule.chain), ["A"] * 6 + ["AB"] * 2)
        self.assertIn([5, 6], sorted(sorted(map(int, bond)) for bond in molecule.bonds))

    def test_biotite_reads_the_same_link(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.cif"
            save_internal_cif(path, linked_structure())

            atoms = strucio.load_structure(str(path), model=1, include_bonds=True)

        self.assertIn([5, 6, struc.BondType.SINGLE], atoms.bonds.as_array().tolist())


if __name__ == "__main__":
    unittest.main()

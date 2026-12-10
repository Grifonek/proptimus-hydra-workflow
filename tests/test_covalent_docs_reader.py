"""docs/covalent_rules/validation.py: the reader of written results (issue #78).

The written mmCIF gives every His ring bond as AROM (biotite: BondType.AROMATIC);
the docs reader must give the ring a Kekulé form from the written charges before
the check of rule H2 runs on it.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx

_SCRIPT = Path(__file__).resolve().parents[1] / "docs" / "covalent_rules" / "validation.py"
_spec = importlib.util.spec_from_file_location("covalent_rules_validation", _SCRIPT)
_validation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_validation)
Result = _validation.Result

A = struc.BondType.AROMATIC
S = struc.BondType.SINGLE

RING = _validation._HIS_RING_BONDS


def substituted_his(substituted, charges, ring_h):
    """His 47 (heavy atoms, ring written as AROM) bound by ring N ``substituted``
    to the carbon of a methyl hetero residue; ``ring_h``: ring N with an H."""
    names = ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2",
             "H", "HA", "HB2", "HB3", "HD2", "HE1"] + [f"H{n[1:]}" for n in ring_h]
    atoms = struc.AtomArray(len(names) + 4)
    atoms.coord = np.arange(3 * atoms.array_length(), dtype=float).reshape(-1, 3)
    atoms.chain_id[:] = "A"
    atoms.atom_name = names + ["C1", "H1", "H2", "H3"]
    atoms.element = [n[0] for n in names] + ["C", "H", "H", "H"]
    atoms.res_name = ["HIS"] * len(names) + ["MEX"] * 4
    atoms.res_id = [47] * len(names) + [101] * 4
    atoms.hetero = [False] * len(names) + [True] * 4
    atoms.add_annotation("charge", int)
    atoms.charge[:] = 0
    idx = {n: i for i, n in enumerate(names)}
    for name, charge in charges.items():
        atoms.charge[idx[name]] = charge
    bonds = [(idx[a], idx[b], A) for a, b in RING]
    bonds += [(idx[a], idx[b], S) for a, b in (("N", "CA"), ("CA", "C"), ("CA", "CB"), ("CB", "CG"),
                                               ("N", "H"), ("CA", "HA"), ("CB", "HB2"), ("CB", "HB3"),
                                               ("CD2", "HD2"), ("CE1", "HE1"))]
    bonds.append((idx["C"], idx["O"], struc.BondType.DOUBLE))
    bonds += [(idx[n], idx[f"H{n[1:]}"], S) for n in ring_h]
    c1 = len(names)
    bonds += [(c1, c1 + k, S) for k in (1, 2, 3)]
    bonds.append((idx[substituted], c1, S))
    atoms.bonds = struc.BondList(atoms.array_length(), np.array(bonds))
    return atoms


class SubstitutedHistidineTest(unittest.TestCase):
    def write(self, atoms):
        """Write ``atoms`` as MAIN_RESULT.cif in a temp dir, return its path."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "MAIN_RESULT.cif"
        cif = pdbx.CIFFile()
        pdbx.set_structure(cif, atoms, include_bonds=True)
        cif.write(str(path))
        return path

    def read(self, atoms):
        return Result(self.write(atoms))

    def test_written_ring_is_aromatic(self):
        """Precondition of the fixture: the ring comes back as AROMATIC, as from the workflow."""
        path = self.write(substituted_his("ND1", {"ND1": 1}, ["NE2"]))
        read = pdbx.get_structure(pdbx.CIFFile.read(str(path)).block, model=1, include_bonds=True)
        cg = int(np.flatnonzero(read.atom_name == "CG")[0])
        types = dict(zip(*read.bonds.get_bonds(cg)))
        self.assertEqual(types[int(np.flatnonzero(read.atom_name == "ND1")[0])], A)

    def test_imidazolium_with_substituted_nd1_has_no_valence_error(self):
        """3I03 His47: ND1 +1 bound to the partner, NE2-H."""
        result = self.read(substituted_his("ND1", {"ND1": 1}, ["NE2"]))
        self.assertEqual(result.valence_errors(), [])

    def test_imidazolium_with_substituted_ne2_has_no_valence_error(self):
        """2QXI His57: NE2 bound to the partner, ND1 +1 with H."""
        result = self.read(substituted_his("NE2", {"ND1": 1}, ["ND1"]))
        self.assertEqual(result.valence_errors(), [])

    def test_neutral_his_with_substituted_ne2_has_no_valence_error(self):
        """Neutral His: the double bond goes on the ring N with no H and no substituent."""
        result = self.read(substituted_his("NE2", {}, []))
        self.assertEqual(result.valence_errors(), [])

    def test_wrong_charge_is_still_reported(self):
        """ND1 +1 substituted and NE2 without H must be NE2 -1: a written 0 is an error."""
        result = self.read(substituted_his("ND1", {"ND1": 1}, []))
        self.assertEqual(result.valence_errors(), ["A/HIS 47/NE2"])


if __name__ == "__main__":
    unittest.main()

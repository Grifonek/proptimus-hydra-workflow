"""scripts/check_hydrogen_only_diff.py passes only when two results differ in hydrogen x/y/z alone.

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_hydrogen_only_diff.py"
_spec = importlib.util.spec_from_file_location("check_hydrogen_only_diff", SCRIPT)
check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check  # its dataclasses look the module up
_spec.loader.exec_module(check)

_PDB = """\
HEADER    TEST
CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   GLY A   1       1.000   2.000   3.000  1.00  0.00           N1+
ATOM      2  CA  GLY A   1       2.000   2.000   3.000  1.00  0.00           C
ATOM      3  H1  GLY A   1       0.500   2.500   3.000  1.00  0.00           H
ATOM      4  HA2 GLY A   1       2.500   1.500   3.000  1.00  0.00           H
HETATM    5  O   HOH A 101       5.000   5.000   5.000  1.00  0.00           O
HETATM    6  H1  HOH A 101       5.500   5.500   5.000  1.00  0.00           H
TER
CONECT    5    6
END
"""

# the _atom_site columns are not in the usual order on purpose
_CIF = """\
data_TEST
#
_entry.id   TEST
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.label_comp_id
_atom_site.type_symbol
_atom_site.pdbx_formal_charge
ATOM   1 N   1.000  2.000  3.000  GLY N 1
ATOM   2 CA  2.000  2.000  3.000  GLY C 0
ATOM   3 H1  0.500  2.500  3.000  GLY H 0
ATOM   4 HA2 2.500  1.500  3.000  GLY H 0
HETATM 5 O   5.000  5.000  5.000  HOH O 0
HETATM 6 H1  5.500  5.500  5.000  HOH H 0
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
HOH O H1 SING
#
"""


class CheckHydrogenOnlyDiffTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _compare(self, suffix: str, original: str, changed: str):
        a = self.dir / f"optimised{suffix}"
        b = self.dir / f"not_optimised{suffix}"
        a.write_text(changed)
        b.write_text(original)
        return check.compare(a, b)

    def _assert_fails(self, suffix: str, original: str, changed: str, reason: str) -> None:
        self.assertNotEqual(changed, original)
        result = self._compare(suffix, original, changed)
        self.assertFalse(result.ok)
        self.assertIn(reason, "\n".join(result.differences))

    # passing cases

    def test_identical_files_pass(self) -> None:
        for suffix, text in ((".pdb", _PDB), (".cif", _CIF)):
            result = self._compare(suffix, text, text)
            self.assertTrue(result.ok, result.differences)
            self.assertEqual(result.moved_hydrogens, 0)

    def test_pdb_hydrogen_coordinates_pass(self) -> None:
        changed = _PDB.replace("0.500   2.500   3.000", "0.612   2.431   3.104").replace(
            "5.500   5.500   5.000", "5.400   5.611   4.900"
        )
        result = self._compare(".pdb", _PDB, changed)
        self.assertTrue(result.ok, result.differences)
        self.assertEqual(result.moved_hydrogens, 2)

    def test_cif_hydrogen_coordinates_pass(self) -> None:
        # a wider coordinate may re-pad the row; only the fields count
        changed = _CIF.replace("ATOM   3 H1  0.500  2.500  3.000", "ATOM 3 H1 0.61234 2.431 3.104").replace(
            "HETATM 6 H1  5.500", "HETATM 6 H1  5.400"
        )
        result = self._compare(".cif", _CIF, changed)
        self.assertTrue(result.ok, result.differences)
        self.assertEqual(result.moved_hydrogens, 2)

    def test_main_prints_ok_and_exits_zero(self) -> None:
        a, b = self.dir / "a.pdb", self.dir / "b.pdb"
        a.write_text(_PDB.replace("0.500   2.500", "0.600   2.500"))
        b.write_text(_PDB)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check.main([str(a), str(b)])
        self.assertEqual(code, 0)
        self.assertIn("OK", out.getvalue())
        self.assertIn("1 hydrogen(s) moved", out.getvalue())

    # failing cases, PDB

    def test_pdb_heavy_atom_coordinate_fails(self) -> None:
        changed = _PDB.replace("2.000   2.000   3.000", "2.001   2.000   3.000")
        self._assert_fails(".pdb", _PDB, changed, "non-hydrogen atom (element 'C')")

    def test_pdb_atom_name_fails(self) -> None:
        changed = _PDB.replace(" HA2 GLY", " HA3 GLY")
        self._assert_fails(".pdb", _PDB, changed, "outside the coordinates")

    def test_pdb_charge_fails(self) -> None:
        changed = _PDB.replace("N1+", "N  ")
        self._assert_fails(".pdb", _PDB, changed, "outside the coordinates")

    def test_pdb_atom_order_fails(self) -> None:
        lines = _PDB.splitlines(keepends=True)
        lines[4], lines[5] = lines[5], lines[4]
        self._assert_fails(".pdb", _PDB, "".join(lines), "line 5")

    def test_pdb_atom_count_fails(self) -> None:
        changed = "".join(line for line in _PDB.splitlines(keepends=True) if " HA2 " not in line)
        self._assert_fails(".pdb", _PDB, changed, "line count differs")

    def test_pdb_conect_fails(self) -> None:
        changed = _PDB.replace("CONECT    5    6", "CONECT    5    4")
        self._assert_fails(".pdb", _PDB, changed, "line differs")

    def test_pdb_header_record_fails(self) -> None:
        changed = _PDB.replace("HEADER    TEST\n", "HEADER    TEST\nREMARK   1 EXTRA\n")
        self._assert_fails(".pdb", _PDB, changed, "line count differs")

    # failing cases, mmCIF

    def test_cif_heavy_atom_coordinate_fails(self) -> None:
        changed = _CIF.replace("ATOM   2 CA  2.000", "ATOM   2 CA  2.001")
        self._assert_fails(".cif", _CIF, changed, "non-hydrogen atom (type_symbol 'C')")

    def test_cif_heavy_atom_coordinate_formatting_fails(self) -> None:
        changed = _CIF.replace("ATOM   2 CA  2.000", "ATOM   2 CA  2.0")
        self._assert_fails(".cif", _CIF, changed, "non-hydrogen atom")

    def test_cif_atom_name_fails(self) -> None:
        changed = _CIF.replace("ATOM   4 HA2", "ATOM   4 HA3")
        self._assert_fails(".cif", _CIF, changed, "column(s) 3")

    def test_cif_charge_fails(self) -> None:
        changed = _CIF.replace("GLY N 1", "GLY N 0")
        self._assert_fails(".cif", _CIF, changed, "column(s) 9")

    def test_cif_atom_order_fails(self) -> None:
        lines = _CIF.splitlines(keepends=True)
        i = next(n for n, line in enumerate(lines) if line.startswith("ATOM   3"))
        lines[i], lines[i + 1] = lines[i + 1], lines[i]
        self._assert_fails(".cif", _CIF, "".join(lines), "column(s)")

    def test_cif_atom_count_fails(self) -> None:
        changed = "".join(line for line in _CIF.splitlines(keepends=True) if not line.startswith("ATOM   4"))
        self._assert_fails(".cif", _CIF, changed, "line count differs")

    def test_cif_bond_fails(self) -> None:
        changed = _CIF.replace("HOH O H1 SING", "HOH O H1 DOUB")
        self._assert_fails(".cif", _CIF, changed, "line differs")

    def test_cif_extra_category_fails(self) -> None:
        changed = _CIF.replace("_entry.id   TEST\n#\n", "_entry.id   TEST\n#\n_struct.title   'extra'\n#\n")
        self._assert_fails(".cif", _CIF, changed, "line count differs")

    def test_main_prints_differences_and_exits_one(self) -> None:
        a, b = self.dir / "a.cif", self.dir / "b.cif"
        a.write_text(_CIF.replace("ATOM   2 CA  2.000", "ATOM   2 CA  9.000"))
        b.write_text(_CIF)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check.main([str(a), str(b)])
        self.assertEqual(code, 1)
        self.assertIn("FAIL", out.getvalue())
        self.assertIn("line 16", out.getvalue())

    def test_mixed_formats_are_rejected(self) -> None:
        a, b = self.dir / "a.pdb", self.dir / "b.cif"
        a.write_text(_PDB)
        b.write_text(_CIF)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(check.main([str(a), str(b)]), 2)


if __name__ == "__main__":
    unittest.main()

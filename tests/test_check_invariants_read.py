"""read_result of test_structures/check_invariants.py keeps _struct_conn bond orders (#79).

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from biotite.structure import BondType

SCRIPT = Path(__file__).resolve().parents[1] / "test_structures" / "check_invariants.py"
_spec = importlib.util.spec_from_file_location("check_invariants", SCRIPT)
check_invariants = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check_invariants  # its dataclasses look the module up
_spec.loader.exec_module(check_invariants)

# A protonated Schiff base: Lys NZ (+1) and retinal C15 joined by a covale row with
# pdbx_value_order doub, as HYDRA writes it for 1C3W.
_CIF = """data_TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_formal_charge
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM   1 N NZ . LYS A 1 1 ? 0.000 0.000 0.000 1.00 10.00 1 216 LYS A NZ 1
HETATM 2 C C15 . RET B 2 . ? 1.290 0.000 0.000 1.00 10.00 0 301 RET B C15 1
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.pdbx_ptnr1_PDB_ins_code
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_comp_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.pdbx_ptnr2_PDB_ins_code
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_comp_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.pdbx_value_order
covale1 covale A LYS 1 NZ ? A LYS 216 B RET . C15 ? B RET 301 doub
"""


class ReadResultBondOrderTest(unittest.TestCase):
    def test_struct_conn_value_order_is_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.cif"
            path.write_text(_CIF)
            atoms = check_invariants.read_result(path)
        neighbours, types = atoms.bonds.get_bonds(0)
        self.assertEqual(list(neighbours), [1])
        self.assertEqual(BondType(int(types[0])), BondType.DOUBLE)


if __name__ == "__main__":
    unittest.main()

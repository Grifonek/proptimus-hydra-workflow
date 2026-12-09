"""Unit test of hydra_workflow.contract.apply_struct_conn_bond_orders.

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests
"""

from __future__ import annotations

import io
import unittest

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from biotite.structure import BondType

from hydra_workflow.contract import apply_struct_conn_bond_orders

# Two residues joined by a C=N link (Schiff base) and a C-N link without a
# value order, as covale rows of _struct_conn.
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
HETATM 3 N N1 . XYZ C 3 . ? 3.000 0.000 0.000 1.00 10.00 0 401 XYZ C N1 1
HETATM 4 C C1 . XYZ C 3 . ? 4.470 0.000 0.000 1.00 10.00 0 401 XYZ C C1 1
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
covale2 covale B RET . C15 ? B RET 301 C XYZ . N1 ? C XYZ 401 ?
"""


class ApplyStructConnBondOrdersTest(unittest.TestCase):
    def read(self):
        block = pdbx.CIFFile.read(io.StringIO(_CIF)).block
        atoms = pdbx.get_structure(block, model=1, include_bonds=True)
        return block, atoms

    @staticmethod
    def bond_type(atoms, name_1, name_2):
        i = int((atoms.atom_name == name_1).nonzero()[0][0])
        j = int((atoms.atom_name == name_2).nonzero()[0][0])
        neighbours, types = atoms.bonds.get_bonds(i)
        match = types[neighbours == j]
        return BondType(int(match[0])) if len(match) else None

    def test_value_order_sets_double_bond(self):
        block, atoms = self.read()
        # biotite 1.2.0 ignores pdbx_value_order: the link is read as a single bond
        self.assertEqual(self.bond_type(atoms, "NZ", "C15"), BondType.SINGLE)
        self.assertEqual(apply_struct_conn_bond_orders(block, atoms), 1)
        self.assertEqual(self.bond_type(atoms, "NZ", "C15"), BondType.DOUBLE)

    def test_row_without_value_order_is_left_alone(self):
        block, atoms = self.read()
        self.assertEqual(self.bond_type(atoms, "C15", "N1"), BondType.SINGLE)
        apply_struct_conn_bond_orders(block, atoms)
        self.assertEqual(self.bond_type(atoms, "C15", "N1"), BondType.SINGLE)

    def test_atoms_without_bonds_are_refused(self):
        block = pdbx.CIFFile.read(io.StringIO(_CIF)).block
        atoms = pdbx.get_structure(block, model=1)
        with self.assertRaises(ValueError):
            apply_struct_conn_bond_orders(block, atoms)


if __name__ == "__main__":
    unittest.main()

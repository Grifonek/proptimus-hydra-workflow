"""Unit tests of the declared covalent links (input_metadata/covalent_links.json)
and of the bond-list steps of both Hydride stages that use them.

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import biotite.structure as struc
from biotite.structure import BondType

from hydra_workflow.services.hydride_services import HydrideService
from hydra_workflow.services.input_metadata import (
    covalent_links_path,
    load_covalent_links,
    save_covalent_links,
    save_preserved_blocks,
)

#: Pinned CCD for the component heavy atoms (ADR-0004): HYDRA_CCD_PATH, or
#: CCD/components-pub.sdf of the repository.
CCD_PATH = os.environ.get("HYDRA_CCD_PATH") or str(
    Path(__file__).resolve().parents[1] / "CCD" / "components-pub.sdf"
)

# LINK records: a peptide link to a cap, one to a symmetry mate (skipped)
_PDB = """\
LINK         C   LYS B  23                 N   NH2 B  24     1555   1555  1.33
LINK         C   ACA A   7                 N   ARG B   8     1555   2555  1.33
ATOM      1  C   LYS B  23       0.000   0.000   0.000  1.00 10.00           C
HETATM    2  N   NH2 B  24       1.330   0.000   0.000  1.00 10.00           N
END
"""

# _struct_conn rows: a covalent link with a value order, a metal contact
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
ATOM   1 N  NZ  . LYS A 1 1 ? 0.000 0.000 0.000 1.00 10.00 1 216 LYS A NZ  1
HETATM 2 C  C15 . RET B 2 . ? 1.290 0.000 0.000 1.00 10.00 0 301 RET B C15 1
HETATM 3 ZN ZN  . ZN  C 3 . ? 3.000 0.000 0.000 1.00 10.00 2 401 ZN  C ZN  1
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
_struct_conn.ptnr1_symmetry
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.pdbx_ptnr2_PDB_ins_code
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_comp_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_symmetry
_struct_conn.pdbx_value_order
covale1 covale A LYS 1 NZ  ? A LYS 216 1_555 B RET . C15 ? B RET 301 1_555 doub
metalc1 metalc B RET . C15 ? B RET 301 1_555 C ZN  . ZN  ? C ZN  401 1_555 ?
"""


def residue(res_name, res_id, atoms, chain="A", hetero=False):
    """atoms: [(name, element, xyz)]"""
    array = struc.AtomArray(len(atoms))
    for k, (name, element, xyz) in enumerate(atoms):
        array.atom_name[k] = name
        array.element[k] = element
        array.coord[k] = xyz
    array.res_name[:] = res_name
    array.res_id[:] = res_id
    array.chain_id[:] = chain
    array.hetero[:] = hetero
    array.bonds = struc.BondList(len(atoms))
    return array


def index(atoms, res_name, atom_name):
    return int(np.flatnonzero((atoms.res_name == res_name) & (atoms.atom_name == atom_name))[0])


def bond_type(atoms, i, j):
    neighbours, types = atoms.bonds.get_bonds(i)
    match = types[neighbours == j]
    return BondType(int(match[0])) if len(match) else None


class SaveCovalentLinksTest(unittest.TestCase):
    def test_pdb_link_records_within_the_asymmetric_unit(self):
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "in.pdb"
            path.write_text(_PDB)
            save_covalent_links(path, "pdb", out)
            links = load_covalent_links(covalent_links_path(out))
        self.assertEqual(links, [(("B", 23, "", "LYS", "C"), ("B", 24, "", "NH2", "N"), "")])

    def test_cif_covalent_rows_with_value_order(self):
        with tempfile.TemporaryDirectory() as out:
            path = Path(out) / "in.cif"
            path.write_text(_CIF)
            save_preserved_blocks(path, out)
            save_covalent_links(path, "cif", out)
            links = load_covalent_links(covalent_links_path(out))
        self.assertEqual(links, [(("A", 216, "", "LYS", "NZ"), ("B", 301, "", "RET", "C15"), "doub")])

    def test_no_file_means_not_available(self):
        with tempfile.TemporaryDirectory() as out:
            self.assertIsNone(load_covalent_links(covalent_links_path(out)))


class DeclaredBondsTest(unittest.TestCase):
    """A peptide link from LEU 6 C to the N of a hetero residue that the bond
    list lacks (2JT9) and a declared link too long to be a bond."""

    def build(self):
        leu = residue("LEU", 6, [("CA", "C", [-1.5, 0.0, 0.0]), ("C", "C", [0.0, 0.0, 0.0]),
                                 ("O", "O", [0.6, 1.05, 0.0])])
        leu.bonds.add_bond(0, 1, BondType.SINGLE)
        leu.bonds.add_bond(1, 2, BondType.DOUBLE)
        aca = residue("ACA", 7, [("N", "N", [0.65, -1.15, 0.0]), ("C6", "C", [2.1, -1.2, 0.0])],
                      hetero=True)
        aca.bonds.add_bond(0, 1, BondType.SINGLE)
        far = residue("XYZ", 8, [("C1", "C", [0.0, 3.5, 3.0])], hetero=True)
        return leu + aca + far

    def write_links(self, out, links):
        path = covalent_links_path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": 1, "links": [
            {"atom_1": list(a), "atom_2": list(b), "order": ""} for a, b in links]}))

    def test_declared_amide_link_is_added_and_neutral(self):
        atoms = self.build()
        c, n, o = index(atoms, "LEU", "C"), index(atoms, "ACA", "N"), index(atoms, "LEU", "O")
        far = index(atoms, "XYZ", "C1")
        charges = np.zeros(atoms.array_length())
        charges[n] = 1
        with tempfile.TemporaryDirectory() as out:
            self.write_links(out, [(("A", 6, "", "LEU", "C"), ("A", 7, "", "ACA", "N")),
                                   (("A", 6, "", "LEU", "O"), ("A", 8, "", "XYZ", "C1"))])
            found = HydrideService(out)._add_declared_covalent_bonds(atoms, charges, None, {})
        self.assertEqual(found, 1)
        self.assertEqual(bond_type(atoms, c, n), BondType.SINGLE)
        self.assertIsNone(bond_type(atoms, o, far))
        self.assertEqual(list(charges[[c, n, o]]), [0, 0, 0])

    def test_declared_link_with_undefined_order_gets_its_order(self):
        # a link read from a CONECT record has no order; Hydride ignores such atoms
        atoms = self.build()
        c, n = index(atoms, "LEU", "C"), index(atoms, "ACA", "N")
        ca = index(atoms, "LEU", "CA")
        atoms.bonds.add_bond(c, n, BondType.ANY)
        atoms.bonds.add_bond(ca, c, BondType.ANY)  # not a declared link: unchanged
        with tempfile.TemporaryDirectory() as out:
            self.write_links(out, [(("A", 6, "", "LEU", "C"), ("A", 7, "", "ACA", "N"))])
            found = HydrideService(out)._add_declared_covalent_bonds(
                atoms, np.zeros(atoms.array_length()), None, {})
        self.assertEqual(found, 1)
        self.assertEqual(bond_type(atoms, c, n), BondType.SINGLE)
        self.assertEqual(bond_type(atoms, ca, c), BondType.ANY)

    def test_without_file_nothing_changes(self):
        atoms = self.build()
        before = atoms.bonds.as_array().copy()
        with tempfile.TemporaryDirectory() as out:
            found = HydrideService(out)._add_declared_covalent_bonds(
                atoms, np.zeros(atoms.array_length()), None, {})
        self.assertEqual(found, 0)
        np.testing.assert_array_equal(atoms.bonds.as_array(), before)


@unittest.skipUnless(Path(CCD_PATH).is_file(), f"no pinned CCD file at {CCD_PATH}")
class IncompleteHeteroResidueTest(unittest.TestCase):
    """The warning of the ligand step for a hetero residue that lacks heavy
    atoms of its CCD component (ethanol EOH: C1, C2, O)."""

    def warnings(self, structure, ligands=("EOH",)):
        from hydra_workflow.services.logger_services import logger

        logger.start_run()
        count = HydrideService(output_path=".", ccd_path=CCD_PATH)._log_incomplete_hetero_residues(
            structure, {name: {"source_tool": "CCD"} for name in ligands}
        )
        messages = [event["message"] for event in logger._events if event["level"] == "WARNING"]
        self.assertEqual(count, len(messages))
        return messages

    def ethanol(self, atoms):
        eoh = residue("EOH", 5, atoms, hetero=True)
        for index in range(len(atoms) - 1):
            eoh.bonds.add_bond(index, index + 1, BondType.SINGLE)
        return eoh

    def test_missing_atom_is_reported(self):
        messages = self.warnings(self.ethanol([("C2", "C", [0.0, 0.0, 0.0]), ("C1", "C", [1.5, 0.0, 0.0])]))
        self.assertEqual(
            messages, ["Heavy atom(s) O of the component are missing in the structure and were not added."]
        )

    def test_complete_residue_is_not_reported(self):
        messages = self.warnings(self.ethanol(
            [("C2", "C", [0.0, 0.0, 0.0]), ("C1", "C", [1.5, 0.0, 0.0]), ("O", "O", [2.0, 1.3, 0.0])]
        ))
        self.assertEqual(messages, [])

    def test_atom_replaced_by_a_link_is_reported_as_leaving(self):
        # C1 is bonded to another residue: the missing O left on forming the link
        ser = residue("SER", 4, [("OG", "O", [2.0, 1.3, 0.0])])
        structure = ser + self.ethanol([("C2", "C", [0.0, 0.0, 0.0]), ("C1", "C", [1.5, 0.0, 0.0])])
        structure.bonds.add_bond(0, 2, BondType.SINGLE)
        self.assertEqual(self.warnings(structure), [
            "Heavy atom(s) O of the component are missing next to a bond to another residue "
            "(probably leaving atoms) and were not added."
        ])

    def test_deuterium_is_not_a_heavy_atom(self):
        from hydra_workflow.services.hydride_services import _component_heavy_atoms

        self.assertEqual(set(_component_heavy_atoms("DOD", CCD_PATH)[0]), {"O"})

    def test_residue_outside_the_ligand_step_is_not_reported(self):
        gly = residue("GLY", 4, [("CA", "C", [0.0, 0.0, 0.0])])
        self.assertEqual(self.warnings(gly), [])

    def test_component_whose_atoms_cannot_be_named_is_reported_once(self):
        from unittest import mock

        from hydra_workflow.services.hydride_services import _component_heavy_atoms

        structure = self.ethanol([("C2", "C", [0.0, 0.0, 0.0]), ("C1", "C", [1.5, 0.0, 0.0])])
        second = self.ethanol([("C2", "C", [5.0, 0.0, 0.0]), ("C1", "C", [6.5, 0.0, 0.0])])
        second.res_id[:] = 6
        _component_heavy_atoms.cache_clear()
        self.addCleanup(_component_heavy_atoms.cache_clear)
        with mock.patch(
            "hydra_workflow.services.hydride_services.sdf_atom_names",
            return_value=(None, "test reason"),
        ):
            messages = self.warnings(structure + second)
        self.assertEqual(messages, [
            "Component EOH was not checked for missing atoms: its atoms could not be named "
            "from the pinned CCD (test reason)."
        ])

    def test_component_not_in_the_ccd_is_reported_once(self):
        # ZZZZZ: no component of the CCD has this name
        first = residue("ZZZZZ", 5, [("C1", "C", [0.0, 0.0, 0.0])], hetero=True)
        second = residue("ZZZZZ", 6, [("C1", "C", [5.0, 0.0, 0.0])], hetero=True)
        self.assertEqual(self.warnings(first + second, ligands=("ZZZZZ",)), [
            "Component ZZZZZ was not checked for missing atoms: not in the pinned CCD."
        ])


class OxtCarbonylTest(unittest.TestCase):
    """ABU and ACA of 2JT9 name their carbonyl O OXT and have no O."""

    def build(self, with_o=False, peptide=True):
        specs = [("CA", "C", [-1.5, 0.0, 0.0]), ("C", "C", [0.0, 0.0, 0.0]),
                 ("OXT", "O", [0.6, 1.05, 0.0])]
        if with_o:
            specs.append(("O", "O", [0.6, -1.05, 0.0]))
        abu = residue("ABU", 1, specs, hetero=True)
        abu.bonds.add_bond(0, 1, BondType.SINGLE)
        abu.bonds.add_bond(1, 2, BondType.SINGLE)
        if with_o:
            abu.bonds.add_bond(1, 3, BondType.DOUBLE)
        pro = residue("PRO", 2, [("N", "N", [0.65, -1.15, 1.0]), ("CA", "C", [2.1, -1.2, 1.0])])
        pro.bonds.add_bond(0, 1, BondType.SINGLE)
        atoms = abu + pro
        if peptide:
            atoms.bonds.add_bond(index(atoms, "ABU", "C"), index(atoms, "PRO", "N"), BondType.SINGLE)
        return atoms

    def run_rule(self, atoms):
        charges = np.zeros(atoms.array_length())
        charges[index(atoms, "ABU", "OXT")] = -1
        changed = HydrideService(tempfile.gettempdir())._set_oxt_carbonyls(atoms, charges)
        return changed, bond_type(atoms, index(atoms, "ABU", "C"), index(atoms, "ABU", "OXT")), \
            charges[index(atoms, "ABU", "OXT")]

    def test_oxt_in_peptide_bond_is_carbonyl(self):
        self.assertEqual(self.run_rule(self.build()), (1, BondType.DOUBLE, 0))

    def test_c_terminal_oxt_stays(self):
        self.assertEqual(self.run_rule(self.build(peptide=False)), (0, BondType.SINGLE, -1))

    def test_residue_with_o_stays(self):
        self.assertEqual(self.run_rule(self.build(with_o=True)), (0, BondType.SINGLE, -1))


if __name__ == "__main__":
    unittest.main()

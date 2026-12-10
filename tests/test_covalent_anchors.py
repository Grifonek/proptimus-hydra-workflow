"""Unit tests of the covalent-anchor rules on small synthetic structures.

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests

The protein residues are ideal CCD amino acids (hydrogens removed); the
hetero residues are built atom by atom under the residue name UNL (unknown
ligand, no CCD atoms), so the rules use the bond list of the structure.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np
import biotite.structure as struc
import biotite.structure.info as info
from biotite.structure import BondType

from hydra_workflow.services.covalent_anchors import (
    assign_covalent_anchor_charges,
    check_link_valences,
    find_links,
    partner_bond_changes,
    prepare_partner_bonds,
    substituted_histidines_to_keep,
)
from hydra_workflow.services.histidine_tautomers import prepare_histidines

#: Pinned CCD for the partner components (ADR-0004): HYDRA_CCD_PATH, or
#: CCD/components-pub.sdf of the repository when it is not set.
CCD_PATH = os.environ.get("HYDRA_CCD_PATH") or str(
    Path(__file__).resolve().parents[1] / "CCD" / "components-pub.sdf"
)


def amino_acid(name, chain="A", res_id=1):
    residue = info.residue(name)
    residue = residue[residue.element != "H"]
    residue.chain_id[:] = chain
    residue.res_id[:] = res_id
    residue.hetero[:] = False
    residue.del_annotation("charge")
    return residue


def ligand(specs, bonds, chain="B", res_id=1):
    """specs: [(atom name, element, xyz)], bonds: [(i, j, BondType)] within the ligand"""
    atoms = struc.AtomArray(len(specs))
    for k, (name, element, xyz) in enumerate(specs):
        atoms.atom_name[k] = name
        atoms.element[k] = element
        atoms.coord[k] = xyz
    atoms.res_name[:] = "UNL"
    atoms.chain_id[:] = chain
    atoms.res_id[:] = res_id
    atoms.hetero[:] = True
    atoms.bonds = struc.BondList(
        len(specs), np.array([(i, j, int(t)) for i, j, t in bonds], dtype=np.int64).reshape(-1, 3)
    )
    return atoms


def index(atoms, res_name, atom_name, res_id=None):
    mask = (atoms.res_name == res_name) & (atoms.atom_name == atom_name)
    if res_id is not None:
        mask &= atoms.res_id == res_id
    return int(np.flatnonzero(mask)[0])


def unit(v):
    return v / np.linalg.norm(v)


def exterior(atoms, centre, *neighbours):
    """Unit vector at ``centre`` pointing away from its neighbours"""
    c = atoms.coord[centre]
    return unit(sum(unit(c - atoms.coord[n]) for n in neighbours))


def link(atoms, i, j, bond_type=BondType.SINGLE):
    atoms.bonds.add_bond(i, j, bond_type)


def charges_of(atoms, **assigned):
    """Formal charges, 0 except name=charge entries ('RES:ATOM': q)"""
    charges = np.zeros(atoms.array_length(), dtype=int)
    for key, value in assigned.items():
        res_name, atom_name = key.split("_")
        charges[index(atoms, res_name, atom_name)] = value
    return charges


def application(result, atoms, res_name, atom_name):
    i = index(atoms, res_name, atom_name)
    return [a for a in result.applications if a.atom == i][-1]


class EsterTest(unittest.TestCase):
    def build(self, bound):
        asp = amino_acid("ASP")
        o = index(asp, "ASP", bound)
        position = asp.coord[o] + 1.43 * exterior(asp, o, index(asp, "ASP", "CG"))
        atoms = asp + ligand([("C1", "C", position)], [])
        link(atoms, o, index(atoms, "UNL", "C1"))
        return atoms

    def test_bound_double_bonded_oxygen(self):
        atoms = self.build("OD1")  # CCD: CG=OD1
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, ASP_OD2=-1), 7.0)
        self.assertEqual(result.charges[index(atoms, "ASP", "OD1")], 1)
        self.assertEqual(result.charges[index(atoms, "ASP", "OD2")], -1)
        self.assertEqual(check_link_valences(self.with_charges(atoms, result.charges)), [])

    def test_bound_single_bonded_oxygen(self):
        atoms = self.build("OD2")
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, ASP_OD2=-1), 7.0)
        self.assertEqual(result.charges[index(atoms, "ASP", "OD1")], 0)
        self.assertEqual(result.charges[index(atoms, "ASP", "OD2")], 0)
        self.assertEqual(check_link_valences(self.with_charges(atoms, result.charges)), [])

    @staticmethod
    def with_charges(atoms, charges):
        """Methyl hydrogens are missing: the partner carbon is checked too, so
        give it the three hydrogens it would get"""
        out = atoms.copy()
        c1 = index(out, "UNL", "C1")
        hydrogens = ligand([(f"H{k}", "H", out.coord[c1] + np.eye(3)[k]) for k in range(3)], [],
                           res_id=1)
        full = out + hydrogens
        for k in range(3):
            full.bonds.add_bond(c1, out.array_length() + k, BondType.SINGLE)
        full.set_annotation("charge", np.concatenate([charges, np.zeros(3, dtype=int)]))
        return full


class HistidineTest(unittest.TestCase):
    def build(self, ring_n, substituent="methyl"):
        his = amino_acid("HIS")
        n = index(his, "HIS", ring_n)
        neighbours = ([index(his, "HIS", "CG"), index(his, "HIS", "CE1")] if ring_n == "ND1"
                      else [index(his, "HIS", "CD2"), index(his, "HIS", "CE1")])
        direction = exterior(his, n, *neighbours)
        c1 = his.coord[n] + 1.47 * direction
        if substituent == "methyl":
            lig = ligand([("C1", "C", c1)], [])
        else:  # carbonylmethyl: N-CH2-C(=O)-CH3
            c2 = c1 + 1.52 * unit(direction + np.array([0.0, 0.0, 1.0]))
            lig = ligand([("C1", "C", c1), ("C2", "C", c2), ("O2", "O", c2 + [0.0, 1.22, 0.0]),
                          ("C3", "C", c2 + [1.5, 0.0, 0.0])],
                         [(0, 1, BondType.SINGLE), (1, 2, BondType.DOUBLE), (1, 3, BondType.SINGLE)])
        atoms = his + lig
        link(atoms, index(atoms, "HIS", ring_n), index(atoms, "UNL", "C1"))
        return atoms

    def test_neutral_nd1_substituted_keeps_ccd_bonds(self):
        atoms = self.build("ND1")
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, HIS_ND1=1, HIS_NE2=-1), 7.0)
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (1, -1))  # pKa 6.2 < 7.0
        atoms.set_annotation("charge", result.charges)
        keep = substituted_histidines_to_keep(atoms, result.anchors)
        self.assertEqual(keep, {("A", 1, "")})
        swapped, _ = prepare_histidines(atoms, set(), keep=keep)
        self.assertEqual(swapped, [])
        self.assertEqual((atoms.charge[nd1], atoms.charge[ne2]), (1, -1))

    def test_alkyl_substituted_his_below_pka_is_imidazolium(self):
        atoms = self.build("ND1")
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 6.0)
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (1, 0))  # pH 6.0 < 6.2

    def test_neutral_ne2_substituted(self):
        atoms = self.build("NE2")
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (0, 0))

    def test_carbonylmethyl_substituent_lowers_pka(self):
        atoms = self.build("NE2", substituent="carbonylmethyl")
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 5.5)
        # 5.3 < 5.5: neutral; an alkyl group on NE2 (5.6) would give the imidazolium
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (0, 0))
        self.assertIn("carbonylmethyl", application(result, atoms, "HIS", "ND1").message)

    def state(self, atoms, ph):
        """(ND1, NE2) charges and the P3 warnings of a run at ``ph``"""
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), ph)
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        return ((int(result.charges[nd1]), int(result.charges[ne2])),
                [w.message for w in result.warnings if w.rule == "P3"], result)

    def test_alkyl_pka_depends_on_the_substituted_nitrogen(self):
        # methylhistidines: 6.2 with the methyl on ND1, 5.6 on NE2
        self.assertEqual(self.state(self.build("ND1"), 6.0)[0], (1, 0))
        self.assertEqual(self.state(self.build("NE2"), 6.0)[0], (0, 0))
        self.assertEqual(self.state(self.build("NE2"), 5.5)[0], (1, 0))
        self.assertIn("alkyl substituent on NE2",
                      application(self.state(self.build("NE2"), 6.0)[2], self.build("NE2"),
                                  "HIS", "ND1").message)

    def substituted(self, specs, bonds, ring_n="NE2", distance=1.47):
        """His with ``ring_n`` bound to the first atom of a ligand; the offsets
        of ``specs`` are relative to that atom, x along the N->atom direction"""
        his = amino_acid("HIS")
        n = index(his, "HIS", ring_n)
        neighbours = ([index(his, "HIS", "CG"), index(his, "HIS", "CE1")] if ring_n == "ND1"
                      else [index(his, "HIS", "CD2"), index(his, "HIS", "CE1")])
        x = exterior(his, n, *neighbours)
        y = unit(np.cross(x, [0.3, 0.5, 0.8]))
        z = np.cross(x, y)
        origin = his.coord[n] + distance * x
        placed = [(name, element, origin + o[0] * x + o[1] * y + o[2] * z)
                  for name, element, o in specs]
        atoms = his + ligand(placed, bonds)
        link(atoms, index(atoms, "HIS", ring_n), index(atoms, "UNL", specs[0][0]))
        return atoms

    def test_acyl_substituent(self):
        # N-acylimidazole (N-acetylimidazole 3.6)
        specs = [("C1", "C", [0.0, 0.0, 0.0]), ("O1", "O", [0.6, 1.06, 0.0]),
                 ("C2", "C", [0.75, -1.3, 0.0])]
        bonds = [(0, 1, BondType.DOUBLE), (0, 2, BondType.SINGLE)]
        atoms = self.substituted(specs, bonds, distance=1.40)
        self.assertEqual(self.state(atoms, 5.0)[0], (0, 0))
        charges, _, result = self.state(atoms, 3.0)
        self.assertEqual(charges, (1, 0))
        self.assertIn("acyl substituent", application(result, atoms, "HIS", "ND1").message)

    def test_arylmethyl_substituent(self):
        # N-CH2-aryl, as the 8alpha-carbon of a flavin (6.0)
        ring = [(1.5 + 1.4 * np.cos(a), 1.4 * np.sin(a)) for a in np.radians(range(180, 540, 60))]
        specs = [("C1", "C", [0.0, 0.0, 0.0])] + [
            (f"A{k + 1}", "C", [u + 1.4, v, 0.0]) for k, (u, v) in enumerate(ring)]
        bonds = [(0, 1, BondType.SINGLE)] + [
            (1 + k, 1 + (k + 1) % 6, BondType.AROMATIC_DOUBLE if k % 2 else BondType.AROMATIC_SINGLE)
            for k in range(6)]
        atoms = self.substituted(specs, bonds)
        self.assertEqual(self.state(atoms, 6.2)[0], (0, 0))
        charges, warnings, result = self.state(atoms, 5.8)
        self.assertEqual(charges, (1, 0))
        self.assertEqual(warnings, [])
        self.assertIn("arylmethyl", application(result, atoms, "HIS", "ND1").message)

    def test_phosphoryl_substituent_has_no_tabulated_pka(self):
        specs = [("P", "P", [0.0, 0.0, 0.0]), ("O1", "O", [0.5, 1.4, 0.0]),
                 ("O2", "O", [0.5, -0.7, 1.2]), ("O3", "O", [0.5, -0.7, -1.2])]
        bonds = [(0, 1, BondType.DOUBLE), (0, 2, BondType.SINGLE), (0, 3, BondType.SINGLE)]
        atoms = self.substituted(specs, bonds, distance=1.70)
        charges, warnings, result = self.state(atoms, 7.0)
        self.assertEqual(charges, (0, 0))  # model pKa of His 6.5 < 7.0
        self.assertEqual(len(warnings), 1)
        self.assertIn("no pKa is tabulated", warnings[0])

    def with_acceptor(self, atoms, anionic):
        """An acceptor O 2.8 A from the free ND1 along its N-H direction: the O
        of a carboxylate (``anionic``) or of a ketone"""
        nd1 = index(atoms, "HIS", "ND1")
        direction = exterior(atoms, nd1, index(atoms, "HIS", "CG"), index(atoms, "HIS", "CE1"))
        o1 = atoms.coord[nd1] + 2.8 * direction
        carbon = o1 + 1.25 * direction
        side = unit(np.cross(direction, [0.2, 0.9, 0.4]))
        second = ("O2", "O") if anionic else ("C3", "C")
        specs = [("O1", "O", o1), ("C1", "C", carbon),
                 (second[0], second[1], carbon + 0.6 * direction + 1.1 * side),
                 ("C2", "C", carbon + 0.7 * direction - 1.3 * side)]
        bonds = [(0, 1, BondType.DOUBLE), (1, 2, BondType.SINGLE), (1, 3, BondType.SINGLE)]
        return atoms + ligand(specs, bonds, chain="D", res_id=9)

    def test_anionic_acceptor_of_the_free_n_gives_the_imidazolium(self):
        # P2: the hydrogen bond to a carboxylate needs the H on the free N
        atoms = self.with_acceptor(self.build("NE2"), anionic=True)
        charges = np.zeros(atoms.array_length(), dtype=int)
        charges[np.flatnonzero((atoms.res_id == 9) & (atoms.atom_name == "O2"))[0]] = -1
        result = assign_covalent_anchor_charges(atoms, charges, 7.0)
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (1, 0))
        self.assertEqual(application(result, atoms, "HIS", "ND1").rule, "P2")
        self.assertIn("group charge -1", application(result, atoms, "HIS", "ND1").message)

    def test_ester_oxygen_written_with_a_charge_is_a_neutral_acceptor(self):
        # an ester in the encoding of P7 (bound O +1 / free O -1) is no anion
        atoms = self.with_acceptor(self.build("NE2"), anionic=True)
        acceptor = atoms.res_id == 9
        charges = np.zeros(atoms.array_length(), dtype=int)
        charges[np.flatnonzero(acceptor & (atoms.atom_name == "O1"))[0]] = -1
        charges[np.flatnonzero(acceptor & (atoms.atom_name == "O2"))[0]] = 1
        result = assign_covalent_anchor_charges(atoms, charges, 7.0)
        self.assertEqual(application(result, atoms, "HIS", "ND1").rule, "P3")

    def test_neutral_acceptor_of_the_free_n_leaves_the_pka_to_decide(self):
        # a carbonyl O in the same geometry: P3 with a warning
        atoms = self.with_acceptor(self.build("NE2"), anionic=False)
        charges, warnings, result = self.state(atoms, 7.0)
        self.assertEqual(charges, (0, 0))
        self.assertEqual(application(result, atoms, "HIS", "ND1").rule, "P3")
        self.assertEqual(len(warnings), 1)
        self.assertIn("neutral acceptor", warnings[0])

    def with_zinc(self, atoms, ring_n):
        """A free Zn2+ 2.05 A from ``ring_n`` along its lone pair"""
        n = index(atoms, "HIS", ring_n)
        neighbours = (("CG", "CE1") if ring_n == "ND1" else ("CD2", "CE1"))
        zinc = struc.AtomArray(1)
        zinc.atom_name[0] = zinc.res_name[0] = zinc.element[0] = "ZN"
        zinc.chain_id[0] = "C"
        zinc.res_id[0] = 1
        zinc.hetero[0] = True
        zinc.coord[0] = atoms.coord[n] + 2.05 * exterior(atoms, n, *(index(atoms, "HIS", x) for x in neighbours))
        zinc.bonds = struc.BondList(1)
        return atoms + zinc

    def test_metal_at_free_nd1_gives_neutral_his(self):
        # P1: NE2 substituted, ND1 coordinates the metal: no H on either N
        atoms = self.with_zinc(self.build("NE2"), "ND1")
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, ZN_ZN=2), 7.0)
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (0, 0))
        self.assertEqual(application(result, atoms, "HIS", "ND1").rule, "P1")

    def test_metal_at_free_ne2_overrides_the_pka(self):
        # P1 before P3: at pH 6.0 an alkylated His would be an imidazolium
        atoms = self.with_zinc(self.build("ND1"), "NE2")
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, ZN_ZN=2), 6.0)
        nd1, ne2 = index(atoms, "HIS", "ND1"), index(atoms, "HIS", "NE2")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (1, -1))
        self.assertEqual(application(result, atoms, "HIS", "NE2").rule, "P1")

    def test_both_ring_n_substituted_is_imidazolium(self):
        atoms = self.build("ND1")
        ne2 = index(atoms, "HIS", "NE2")
        direction = exterior(atoms, ne2, index(atoms, "HIS", "CD2"), index(atoms, "HIS", "CE1"))
        atoms = atoms + ligand([("C1", "C", atoms.coord[ne2] + 1.47 * direction)], [], res_id=2)
        link(atoms, ne2, index(atoms, "UNL", "C1", res_id=2))
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        nd1 = index(atoms, "HIS", "ND1")
        self.assertEqual((result.charges[nd1], result.charges[ne2]), (1, 0))
        self.assertIn("both ring N", application(result, atoms, "HIS", "ND1").message)


class AmineTest(unittest.TestCase):
    def build(self, partners, distance=1.47):
        lys = amino_acid("LYS")
        nz, ce = index(lys, "LYS", "NZ"), index(lys, "LYS", "CE")
        axis = unit(lys.coord[nz] - lys.coord[ce])
        helper = unit(np.cross(axis, [1.0, 0.0, 0.0]))
        directions = [unit(axis + 0.3 * helper), unit(axis - 0.3 * helper),
                      unit(axis + 0.3 * unit(np.cross(axis, helper)))]
        atoms = lys
        for k in range(partners):
            atoms = atoms + ligand([("C1", "C", lys.coord[nz] + distance * directions[k])], [],
                                   res_id=k + 1)
        for k in range(partners):
            link(atoms, nz, index(atoms, "UNL", "C1", res_id=k + 1))
        return atoms

    def test_pka_decides_alkylated_lysine(self):
        atoms = self.build(1)
        nz = index(atoms, "LYS", "NZ")
        charged = assign_covalent_anchor_charges(atoms, charges_of(atoms, LYS_NZ=1), 7.0)
        neutral = assign_covalent_anchor_charges(atoms, charges_of(atoms, LYS_NZ=1), 11.0)
        self.assertEqual(charged.charges[nz], 1)   # pH 7.0 < 10.5
        self.assertEqual(neutral.charges[nz], 0)

    def phosphorylated(self, ester):
        """Lys NZ bound to the P of a phosphoryl group with three terminal O
        or, with ``ester``, with one of them bound to a carbon"""
        lys = amino_acid("LYS")
        nz, ce = index(lys, "LYS", "NZ"), index(lys, "LYS", "CE")
        axis = unit(lys.coord[nz] - lys.coord[ce])
        p = lys.coord[nz] + 1.68 * axis
        u = unit(np.cross(axis, [1.0, 0.0, 0.0]))
        v = np.cross(axis, u)
        around = [0.5 * axis + 1.4 * (np.cos(a) * u + np.sin(a) * v)
                  for a in np.radians([0, 120, 240])]
        specs = [("P", "P", p)] + [(f"O{k + 1}", "O", p + around[k]) for k in range(3)]
        bonds = [(0, 1, BondType.DOUBLE), (0, 2, BondType.SINGLE), (0, 3, BondType.SINGLE)]
        if ester:
            specs.append(("C1", "C", p + around[2] + 1.43 * unit(around[2])))
            bonds.append((3, 4, BondType.SINGLE))
        atoms = lys + ligand(specs, bonds)
        link(atoms, nz, index(atoms, "UNL", "P"))
        return atoms

    def test_phosphoramidate(self):
        # P4: neutral N; an unsubstituted phosphoryl group (-NH-PO3) is flagged,
        # a phosphoramidate ester (as Lys-AMP) is not
        for ester, warnings in ((False, 1), (True, 0)):
            atoms = self.phosphorylated(ester)
            result = assign_covalent_anchor_charges(atoms, charges_of(atoms, LYS_NZ=1), 7.0)
            self.assertEqual(result.anchors[0].partner_kind, "sulfonyl/phosphoryl")
            self.assertEqual(application(result, atoms, "LYS", "NZ").rule, "P4")
            self.assertEqual(result.charges[index(atoms, "LYS", "NZ")], 0)
            self.assertEqual(len([w for w in result.warnings if w.rule == "P4"]), warnings, ester)

    def test_quaternary_ammonium(self):
        atoms = self.build(3)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 12.0)
        self.assertEqual(result.charges[index(atoms, "LYS", "NZ")], 1)

    def test_schiff_base(self):
        atoms = self.build(1, distance=1.30)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        nz, c1 = index(atoms, "LYS", "NZ"), index(atoms, "UNL", "C1")
        self.assertEqual(result.charges[nz], 1)
        self.assertEqual([(c.rule, c.new_type) for c in result.bond_changes],
                         [("P6", int(BondType.DOUBLE))])
        self.assertEqual({c.atom_1 for c in result.bond_changes} | {c.atom_2 for c in result.bond_changes},
                         {nz, c1})

    @staticmethod
    def pyridoxal(nz, axis, hydroxyl=True):
        """Specs and bonds of an aldehyde carbon C4A 1.29 A from ``nz`` on a
        pyridine ring (N1, C2-C6) with a hydroxyl O3 on C3, ortho to C4"""
        u = unit(np.cross(axis, [0.1, 1.0, 0.2]))
        c4a = nz + 1.29 * axis
        c4 = c4a + 1.47 * unit(axis + 0.3 * u)
        centre = c4 + 1.39 * unit(axis + 0.3 * u)
        v = unit(c4 - centre)
        w = unit(np.cross(np.cross(v, u), v))
        ring = [centre + 1.39 * (np.cos(a) * v + np.sin(a) * w)
                for a in np.radians([0, 60, 120, 180, 240, 300])]
        specs = [("C4A", "C", c4a), ("C4", "C", ring[0]), ("C3", "C", ring[1]),
                 ("C2", "C", ring[2]), ("N1", "N", ring[3]), ("C6", "C", ring[4]),
                 ("C5", "C", ring[5])]
        bonds = [(0, 1, BondType.SINGLE)] + [
            (1 + k, 1 + (k + 1) % 6,
             BondType.AROMATIC_DOUBLE if k % 2 == 0 else BondType.AROMATIC_SINGLE)
            for k in range(6)]
        if hydroxyl:
            specs.append(("O3", "O", ring[1] + 1.36 * unit(ring[1] - centre)))
            bonds.append((2, 7, BondType.SINGLE))
        return specs, bonds

    def lysine_with_pyridoxal(self, hydroxyl=True):
        """LYS and the aldehyde as two residues joined by a link"""
        lys = amino_acid("LYS")
        nz, ce = index(lys, "LYS", "NZ"), index(lys, "LYS", "CE")
        specs, bonds = self.pyridoxal(lys.coord[nz], unit(lys.coord[nz] - lys.coord[ce]), hydroxyl)
        atoms = lys + ligand(specs, bonds)
        link(atoms, nz, index(atoms, "UNL", "C4A"))
        return atoms

    def modified_lysine(self, hydroxyl=True):
        """The same aldimine as one hetero residue (as LLP): C4A=NZ in the residue"""
        lys = amino_acid("LYS")
        nz, ce = index(lys, "LYS", "NZ"), index(lys, "LYS", "CE")
        specs, bonds = self.pyridoxal(lys.coord[nz], unit(lys.coord[nz] - lys.coord[ce]), hydroxyl)
        atoms = lys + ligand(specs, bonds, chain="A", res_id=1)
        atoms.res_name[:] = "UNL"
        atoms.hetero[:] = True
        link(atoms, nz, index(atoms, "UNL", "C4A"), BondType.DOUBLE)
        return atoms

    def test_schiff_base_of_pyridoxal_is_the_ketoenamine(self):
        # P6: protonated Schiff base and the phenolate of the hydroxyl ortho to it
        atoms = self.lysine_with_pyridoxal()
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[index(atoms, "LYS", "NZ")], 1)
        self.assertEqual(result.charges[index(atoms, "UNL", "O3")], -1)
        self.assertEqual(application(result, atoms, "UNL", "O3").rule, "P6")
        # a phenolate of the earlier steps is kept
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, UNL_O3=-1), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "O3")], -1)

    def test_schiff_base_inside_a_modified_lysine(self):
        # the lysine and its aldehyde deposited as one residue get the same state
        atoms = self.modified_lysine()
        self.assertEqual(find_links(atoms)[0], [])
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        nz, o3 = index(atoms, "UNL", "NZ"), index(atoms, "UNL", "O3")
        self.assertEqual((result.charges[nz], result.charges[o3]), (1, -1))
        self.assertEqual(application(result, atoms, "UNL", "NZ").rule, "P6")
        self.assertEqual([w.rule for w in result.warnings], ["P6"])
        self.assertEqual(result.bond_changes, [])

    def test_modified_lysine_without_an_imine_is_left_alone(self):
        atoms = self.modified_lysine()
        nz, c4a = index(atoms, "UNL", "NZ"), index(atoms, "UNL", "C4A")
        atoms.bonds.add_bond(nz, c4a, BondType.SINGLE)  # the reduced (amine) form
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.applications, [])
        self.assertEqual(result.charges[nz], 0)

    @staticmethod
    def with_hydrogens(atoms, nz_charge, nz_hydrogens):
        """The Schiff base as written: two hydrogens on the imine carbon (C1=N
        and two H), ``nz_hydrogens`` on NZ, charge annotation set"""
        nz, c1 = index(atoms, "LYS", "NZ"), index(atoms, "UNL", "C1")
        hydrogens = []
        for k, (parent, offset) in enumerate([(c1, [0.0, 0.0, 1.0]), (c1, [0.0, 1.0, 0.0])]
                                             + [(nz, [1.0, 0.0, 0.0])] * nz_hydrogens):
            h = atoms[parent:parent + 1].copy()
            h.atom_name[0], h.element[0] = f"H{k}", "H"
            h.coord[0] = atoms.coord[parent] + np.asarray(offset)
            h.bonds = struc.BondList(1)
            hydrogens.append((parent, h))
        full = atoms
        for parent, h in hydrogens:
            full = full + h
            full.bonds.add_bond(parent, full.array_length() - 1, BondType.SINGLE)
        charges = np.zeros(full.array_length(), dtype=int)
        charges[nz] = nz_charge
        full.set_annotation("charge", charges)
        return full

    def test_schiff_base_charge_changed_by_hand(self):
        # P6 makes the Schiff base protonated (NZ +1); a user who sets NZ to 0
        # in a recompute gets a neutral Schiff base: H1 sets C=N from the
        # structure whatever the charges, Hydride then puts no hydrogen on NZ,
        # and H2 finds the result consistent in both states
        atoms = self.build(1, distance=1.30)
        nz, c1 = index(atoms, "LYS", "NZ"), index(atoms, "UNL", "C1")
        prepare_partner_bonds(atoms)
        neighbours, types = atoms.bonds.get_bonds(nz)
        self.assertEqual(BondType(int(types[neighbours == c1][0])), BondType.DOUBLE)
        self.assertEqual(check_link_valences(self.with_hydrogens(atoms, 0, 0)), [])
        self.assertEqual(check_link_valences(self.with_hydrogens(atoms, 1, 1)), [])
        # a neutral NZ that kept its hydrogen is reported
        self.assertIn(nz, [w.atom for w in check_link_valences(self.with_hydrogens(atoms, 0, 1))])


class PartnerTest(unittest.TestCase):
    def serine_adduct(self, ligand_specs, bonds, partner="C2", distance=1.43, donors=0,
                      residue=("SER", "OG")):
        res_name, anchor = residue
        ser = amino_acid(res_name)
        og = index(ser, res_name, anchor)
        direction = exterior(ser, og, index(ser, res_name, "CB"))
        centre = ser.coord[og] + distance * direction
        specs = [(name, element, centre + np.asarray(offset)) for name, element, offset in ligand_specs]
        atoms = ser + ligand(specs, bonds)
        oxygen = index(atoms, "UNL", "O2") if "O2" in [s[0] for s in ligand_specs] else None
        for k in range(donors):  # free glycines whose N donates to the adduct oxygen
            gly = amino_acid("GLY", chain="C", res_id=k + 1)
            n = index(gly, "GLY", "N")
            target = atoms.coord[oxygen] + 2.85 * unit(np.array([1.0, 2.0 * k - 1.0, 0.3]))
            gly.coord += target - gly.coord[n]
            atoms = atoms + gly
        link(atoms, index(atoms, res_name, anchor), index(atoms, "UNL", partner))
        return atoms

    KETONE = [("C1", "C", [-1.2, -0.7, 0.4]), ("C2", "C", [0.0, 0.0, 0.0]),
              ("O2", "O", [0.0, 1.3, -0.4]), ("C3", "C", [1.2, -0.7, 0.4])]
    KETONE_BONDS = [(0, 1, BondType.SINGLE), (1, 2, BondType.DOUBLE), (1, 3, BondType.SINGLE)]

    def test_hemiketal_without_oxyanion_hole(self):
        atoms = self.serine_adduct(self.KETONE, self.KETONE_BONDS)
        changes = partner_bond_changes(atoms, find_links(atoms)[0])
        self.assertEqual([(c.rule, c.new_type) for c in changes], [("L1", int(BondType.SINGLE))])
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "O2")], 0)

    TRIFLUOROMETHYL = KETONE + [("F1", "F", [-1.3, -1.4, 1.5]), ("F2", "F", [-2.3, -0.2, 0.5]),
                                ("F3", "F", [-1.2, -1.6, -0.6])]
    TRIFLUOROMETHYL_BONDS = KETONE_BONDS + [(0, 4, BondType.SINGLE), (0, 5, BondType.SINGLE),
                                            (0, 6, BondType.SINGLE)]

    def test_trifluoromethyl_hemiketal_in_oxyanion_hole(self):
        atoms = self.serine_adduct(self.TRIFLUOROMETHYL, self.TRIFLUOROMETHYL_BONDS, donors=2)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "O2")], -1)
        self.assertIn("fluoroalkyl", application(result, atoms, "UNL", "O2").message)

    def test_oxyanion_needs_two_donors(self):
        atoms = self.serine_adduct(self.TRIFLUOROMETHYL, self.TRIFLUOROMETHYL_BONDS, donors=1)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "O2")], 0)

    def test_carbonyl_substituent_is_not_fluoroalkyl(self):
        # alpha-keto amide: the carbon next to the adduct carbon carries C=O
        specs = self.KETONE + [("O1", "O", [-1.2, -1.9, 0.6]), ("N1", "N", [-2.3, 0.0, 0.4])]
        bonds = self.KETONE_BONDS + [(0, 4, BondType.DOUBLE), (0, 5, BondType.SINGLE)]
        atoms = self.serine_adduct(specs, bonds, donors=2)
        o2 = index(atoms, "UNL", "O2")
        self.assertEqual(assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0).charges[o2], 0)
        self.assertEqual(assign_covalent_anchor_charges(atoms, charges_of(atoms), 8.5).charges[o2], -1)

    def test_hemithioketal_stays_hydroxyl_with_warning(self):
        atoms = self.serine_adduct(self.TRIFLUOROMETHYL, self.TRIFLUOROMETHYL_BONDS, donors=2,
                                   distance=1.81, residue=("CYS", "SG"))
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        o2 = index(atoms, "UNL", "O2")
        self.assertEqual(result.charges[o2], 0)
        self.assertIn(("L3", o2), [(w.rule, w.atom) for w in result.warnings])

    def test_plain_hemiketal_needs_two_donors_and_ph_above_pka(self):
        atoms = self.serine_adduct(self.KETONE, self.KETONE_BONDS, donors=2)
        o2 = index(atoms, "UNL", "O2")
        self.assertEqual(assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0).charges[o2], 0)
        self.assertEqual(assign_covalent_anchor_charges(atoms, charges_of(atoms), 8.5).charges[o2], -1)

    def l3_warnings(self, atoms, ph):
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), ph)
        return [w.message for w in result.warnings if w.rule == "L3"]

    def test_decision_inside_the_measured_range_is_flagged(self):
        # chloromethyl ketone adducts: 7.04-8.9; pH 7.0 is below all of them
        atoms = self.serine_adduct(self.KETONE, self.KETONE_BONDS, donors=2)
        self.assertEqual(self.l3_warnings(atoms, 7.0), [])
        self.assertEqual(len(self.l3_warnings(atoms, 7.2)), 1)  # inside the range
        self.assertIn("7.04 to 8.9", self.l3_warnings(atoms, 8.5)[0])
        self.assertEqual(self.l3_warnings(atoms, 9.5), [])
        # without the oxyanion hole the pKa does not decide
        one_donor = self.serine_adduct(self.KETONE, self.KETONE_BONDS, donors=1)
        self.assertEqual(self.l3_warnings(one_donor, 7.2), [])  # inside the range, not flagged

    def test_hydroxyl_next_to_a_carbonyl_is_flagged(self):
        # alpha-keto amide: hydroxyl by the pKa of chloromethyl ketone adducts
        specs = self.KETONE + [("O1", "O", [-1.2, -1.9, 0.6]), ("N1", "N", [-2.3, 0.0, 0.4])]
        bonds = self.KETONE_BONDS + [(0, 4, BondType.DOUBLE), (0, 5, BondType.SINGLE)]
        atoms = self.serine_adduct(specs, bonds, donors=2)
        warnings = self.l3_warnings(atoms, 7.0)
        self.assertEqual(len(warnings), 1)
        self.assertIn("electron-withdrawing group (C1)", warnings[0])

    def test_glyoxal_hemiketal(self):
        # alpha-ketoaldehyde: the carbon next to the adduct carbon is an aldehyde
        # carbon (C=O) or its hydrate (two O-H); pKa 4.5
        aldehyde = self.KETONE + [("O1", "O", [-1.2, -1.9, 0.6])]
        hydrate = aldehyde + [("O3", "O", [-2.3, 0.0, 0.4])]
        for specs, bonds in (
                (aldehyde, self.KETONE_BONDS + [(0, 4, BondType.DOUBLE)]),
                (hydrate, self.KETONE_BONDS + [(0, 4, BondType.SINGLE), (0, 5, BondType.SINGLE)])):
            atoms = self.serine_adduct(specs, bonds, donors=2)
            result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
            o2 = index(atoms, "UNL", "O2")
            self.assertEqual(result.charges[o2], -1)
            self.assertIn("pKa 4.5", application(result, atoms, "UNL", "O2").message)
            self.assertEqual([w for w in result.warnings if w.rule == "L3"], [])
        # a carboxyl group next to the adduct carbon is not an aldehyde
        acid = self.KETONE + [("O1", "O", [-1.2, -1.9, 0.6]), ("O3", "O", [-2.3, 0.0, 0.4])]
        atoms = self.serine_adduct(
            acid, self.KETONE_BONDS + [(0, 4, BondType.DOUBLE), (0, 5, BondType.SINGLE)], donors=2)
        self.assertEqual(assign_covalent_anchor_charges(
            atoms, charges_of(atoms), 7.0).charges[index(atoms, "UNL", "O2")], 0)

    def with_tyrosine(self, atoms, c_o_target):
        """A Tyr whose OH lies 2.7 A from the adduct oxygen with the angle
        CZ-OH...O2 = ``c_o_target`` (deg)"""
        tyr = amino_acid("TYR", chain="D", res_id=5)
        oh, cz = index(tyr, "TYR", "OH"), index(tyr, "TYR", "CZ")
        o2 = atoms.coord[index(atoms, "UNL", "O2")]
        away = unit(np.array([-0.2, 1.0, -1.0]))       # from the adduct O to the Tyr O
        target = o2 + 2.7 * away
        # rotate the residue so that the OH->CZ direction makes the angle with OH->O2
        side = unit(np.cross(away, [1.0, 0.1, 0.0]))
        angle = np.radians(c_o_target)
        wanted = np.cos(angle) * (-away) + np.sin(angle) * side
        current = unit(tyr.coord[cz] - tyr.coord[oh])
        axis = np.cross(current, wanted)
        if np.linalg.norm(axis) > 1e-6:
            axis = unit(axis)
            theta = np.arccos(np.clip(np.dot(current, wanted), -1.0, 1.0))
            rel = tyr.coord - tyr.coord[oh]
            rel = (rel * np.cos(theta) + np.cross(axis, rel) * np.sin(theta)
                   + np.outer(rel @ axis, axis) * (1 - np.cos(theta)))
            tyr.coord = rel + tyr.coord[oh]
        tyr.coord += target - tyr.coord[oh]
        return atoms + tyr

    def test_hydroxyl_donor_of_the_oxyanion_hole(self):
        # one N-H and a Tyr O-H whose hydrogen can point at the oxygen (prolyl
        # oligopeptidase): an oxyanion hole
        base = self.serine_adduct(self.TRIFLUOROMETHYL, self.TRIFLUOROMETHYL_BONDS, donors=1)
        atoms = self.with_tyrosine(base, 110.0)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "O2")], -1)
        self.assertIn("N-H/O-H donors", application(result, atoms, "UNL", "O2").message)
        # C-O...O 175 deg: the O-H cannot point at the oxygen
        atoms = self.with_tyrosine(base, 175.0)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "O2")], 0)
        # a tyrosinate is no donor
        atoms = self.with_tyrosine(base, 110.0)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, TYR_OH=-1), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "O2")], 0)

    def test_boronate(self):
        specs = [("B1", "B", [0.0, 0.0, 0.0]), ("O1", "O", [0.0, 1.45, 0.3]),
                 ("O2", "O", [1.3, -0.6, 0.3]), ("C1", "C", [-1.4, -0.6, 0.3])]
        bonds = [(0, 1, BondType.SINGLE), (0, 2, BondType.SINGLE), (0, 3, BondType.SINGLE)]
        atoms = self.serine_adduct(specs, bonds, partner="B1", distance=1.48)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[index(atoms, "UNL", "B1")], -1)
        self.assertEqual(result.charges[index(atoms, "SER", "OG")], 0)

    def test_michael_addition(self):
        cys = amino_acid("CYS")
        sg = index(cys, "CYS", "SG")
        c1 = cys.coord[sg] + 1.81 * exterior(cys, sg, index(cys, "CYS", "CB"))
        specs = [("C1", "C", c1), ("C2", "C", c1 + [1.34, 0.0, 0.0]),
                 ("C3", "C", c1 + [2.1, 1.2, 0.0]), ("O3", "O", c1 + [1.6, 2.3, 0.0]),
                 ("N3", "N", c1 + [3.4, 1.1, 0.0])]
        bonds = [(0, 1, BondType.DOUBLE), (1, 2, BondType.SINGLE), (2, 3, BondType.DOUBLE),
                 (2, 4, BondType.SINGLE)]
        atoms = cys + ligand(specs, bonds)
        link(atoms, sg, index(atoms, "UNL", "C1"))
        changes = partner_bond_changes(atoms, find_links(atoms)[0])
        self.assertEqual([(c.rule, c.new_type) for c in changes], [("L2", int(BondType.SINGLE))])

    def test_valence_check_flags_pentavalent_partner(self):
        atoms = self.serine_adduct(self.KETONE, self.KETONE_BONDS)
        atoms.set_annotation("charge", charges_of(atoms))
        warnings = check_link_valences(atoms)
        self.assertIn(index(atoms, "UNL", "C2"), [w.atom for w in warnings])


def ccd_ligand(name, chain="B", res_id=1):
    """A CCD component as hetero residue (hydrogens removed)"""
    residue = info.residue(name)
    residue = residue[residue.element != "H"]
    residue.chain_id[:] = chain
    residue.res_id[:] = res_id
    residue.hetero[:] = True
    residue.del_annotation("charge")
    return residue


@unittest.skipUnless(Path(CCD_PATH).is_file(), f"no pinned CCD file at {CCD_PATH}")
class TetrahedralPartnerTest(unittest.TestCase):
    """L1 for partners with four bonds: geometry decides between an addition
    (tetrahedral carbon) and a substitution (planar acyl or vinyl carbon)."""

    def acetyl_serine(self, tetrahedral):
        ace = ccd_ligand("ACE")
        c, o, ch3 = (index(ace, "ACE", n) for n in ("C", "O", "CH3"))
        ace.coord[c] = [0.0, 0.0, 0.0]
        ace.coord[o] = [1.22, 0.0, 0.0]
        ace.coord[ch3] = [-0.75, 1.30, 0.0]
        ser = amino_acid("SER")
        og = index(ser, "SER", "OG")
        target = np.array([0.0, 0.0, 1.43]) if tetrahedral else np.array([-0.70, -1.25, 0.0])
        ser.coord += target - ser.coord[og]
        atoms = ser + ace
        link(atoms, index(atoms, "SER", "OG"), index(atoms, "ACE", "C"))
        return atoms

    def test_aldehyde_adduct_is_tetrahedral(self):
        atoms = self.acetyl_serine(tetrahedral=True)
        changes = partner_bond_changes(atoms, find_links(atoms, CCD_PATH)[0], CCD_PATH)
        self.assertEqual([(c.rule, c.new_type) for c in changes], [("L1", int(BondType.SINGLE))])

    def test_planar_acyl_partner_keeps_carbonyl(self):
        atoms = self.acetyl_serine(tetrahedral=False)
        self.assertEqual(partner_bond_changes(atoms, find_links(atoms, CCD_PATH)[0], CCD_PATH), [])

    def test_heme_c_thioether(self):
        hem = ccd_ligand("HEM")
        cab, cbb, c3b = (index(hem, "HEM", n) for n in ("CAB", "CBB", "C3B"))
        normal = unit(np.cross(hem.coord[cbb] - hem.coord[cab], hem.coord[c3b] - hem.coord[cab]))
        cys = amino_acid("CYS")
        sg = index(cys, "CYS", "SG")
        cys.coord += hem.coord[cab] + 1.81 * normal - cys.coord[sg]
        atoms = hem + cys
        link(atoms, index(atoms, "CYS", "SG"), index(atoms, "HEM", "CAB"))
        changes = partner_bond_changes(atoms, find_links(atoms, CCD_PATH)[0], CCD_PATH)
        self.assertEqual([(c.rule, c.new_type) for c in changes], [("L1", int(BondType.SINGLE))])
        self.assertEqual({changes[0].atom_1, changes[0].atom_2},
                         {index(atoms, "HEM", "CAB"), index(atoms, "HEM", "CBB")})

    def heme_c_as_hec(self, links=(("CAB", "CBB", "C3B"), ("CAC", "CBC", "C3C"))):
        """HEC with a Cys SG above each listed link carbon (link carbon,
        its methyl carbon, its ring carbon)"""
        atoms = ccd_ligand("HEC")
        for res_id, (carbon, methyl, ring) in enumerate(links, start=1):
            c, m, r = (atoms.coord[index(atoms, "HEC", n)] for n in (carbon, methyl, ring))
            cys = amino_acid("CYS", res_id=res_id)
            cys.coord += c + 1.81 * unit(np.cross(m - c, r - c)) - cys.coord[index(cys, "CYS", "SG")]
            atoms = atoms + cys
            link(atoms, index(atoms, "CYS", "SG", res_id), index(atoms, "HEC", carbon))
        return atoms

    def test_heme_c_as_hec_keeps_ring_double_bonds(self):
        # the CCD draws HEC with CAB=C3B and CAC=C3C: the ring carbons get a
        # double bond of the ring instead of a hydrogen
        atoms = self.heme_c_as_hec()
        anchors, changes, _ = prepare_partner_bonds(atoms, CCD_PATH)
        self.assertEqual(len(anchors), 2)
        self.assertEqual({c.rule for c in changes}, {"L1"})
        new_types = {frozenset((str(atoms.atom_name[c.atom_1]), str(atoms.atom_name[c.atom_2]))):
                     BondType(c.new_type) for c in changes}
        self.assertEqual(new_types, {
            frozenset(("CAB", "C3B")): BondType.SINGLE,
            frozenset(("CAC", "C3C")): BondType.SINGLE,
            frozenset(("C3B", "C4B")): BondType.AROMATIC_DOUBLE,
            frozenset(("C4B", "CHC")): BondType.SINGLE,
            frozenset(("CHC", "C1C")): BondType.DOUBLE,
            frozenset(("C1C", "C2C")): BondType.AROMATIC_SINGLE,
            frozenset(("C2C", "C3C")): BondType.AROMATIC_DOUBLE,
        })
        # every carbon of the component has four bonds with its CCD hydrogens,
        # the link carbons with the one they keep
        reference = info.residue("HEC")
        for i in np.flatnonzero((atoms.res_name == "HEC") & (atoms.element == "C")):
            neighbours, _ = reference.bonds.get_bonds(index(reference, "HEC", atoms.atom_name[i]))
            hydrogens = int(np.sum(reference.element[neighbours] == "H"))
            orders = sum(2 if t in (BondType.DOUBLE, BondType.AROMATIC_DOUBLE) else 1
                         for t in atoms.bonds.get_bonds(i)[1])
            self.assertEqual(orders + hydrogens, 4, atoms.atom_name[i])

    def test_heme_c_as_hec_with_one_link_is_flagged(self):
        # one ring carbon without a second one: no Kekule structure without a
        # hydrogen; the hydrogen it gets is reported by the valence check
        atoms = self.heme_c_as_hec(links=(("CAB", "CBB", "C3B"),))
        _, changes, _ = prepare_partner_bonds(atoms, CCD_PATH)
        self.assertEqual([(c.rule, c.new_type) for c in changes], [("L1", int(BondType.SINGLE))])
        c3b = index(atoms, "HEC", "C3B")
        self.assertEqual({changes[0].atom_1, changes[0].atom_2}, {index(atoms, "HEC", "CAB"), c3b})
        hydrogen = struc.AtomArray(1)
        hydrogen.element[0] = "H"
        hydrogen.atom_name[0] = "H3B"
        hydrogen.res_name[0], hydrogen.chain_id[0], hydrogen.res_id[0] = "HEC", "B", 1
        hydrogen.hetero[0] = True
        hydrogen.coord[0] = atoms.coord[c3b] + [0.0, 0.0, 1.09]
        with_h = atoms + hydrogen
        link(with_h, c3b, with_h.array_length() - 1)
        with_h.set_annotation("charge", charges_of(with_h))
        messages = [w.message for w in check_link_valences(with_h, CCD_PATH) if w.atom == c3b]
        self.assertEqual(len(messages), 1)
        self.assertIn("aromatic ring carbon", messages[0])
        atoms.set_annotation("charge", charges_of(atoms))
        self.assertNotIn("aromatic ring carbon",
                         " ".join(w.message for w in check_link_valences(atoms, CCD_PATH)))


@unittest.skipUnless(Path(CCD_PATH).is_file(), f"no pinned CCD file at {CCD_PATH}")
class AcylOxygenTest(unittest.TestCase):
    """L5: myristic acid (MYR: C1=O1, C1-O2H) bound through C1; the model keeps
    one oxygen of the carboxyl group"""

    @staticmethod
    def build(residue, anchor, missing, distance):
        protein = amino_acid(residue)
        acid = ccd_ligand("MYR")
        acid = acid[acid.atom_name != missing]
        i = index(protein, residue, anchor)
        neighbour = {"NZ": "CE", "OG": "CB"}[anchor]
        direction = unit(protein.coord[i] - protein.coord[index(protein, residue, neighbour)])
        acid.coord += protein.coord[i] + distance * direction - acid.coord[index(acid, "MYR", "C1")]
        atoms = protein + acid
        link(atoms, i, index(atoms, "MYR", "C1"))
        return atoms

    def test_amide_with_the_carbonyl_oxygen_of_the_component(self):
        atoms = self.build("LYS", "NZ", "O2", 1.33)
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms, LYS_NZ=1), 7.0,
                                                ccd_path=CCD_PATH)
        self.assertEqual(result.bond_changes, [])
        self.assertEqual(application(result, atoms, "LYS", "NZ").rule, "P4")

    def test_amide_of_an_acid_that_kept_its_hydroxyl_oxygen(self):
        # without L5 the missing C=O oxygen would make the link a Schiff base
        atoms = self.build("LYS", "NZ", "O1", 1.33)
        charges = charges_of(atoms, LYS_NZ=1, MYR_O2=-1)
        result = assign_covalent_anchor_charges(atoms, charges, 7.0, ccd_path=CCD_PATH)
        c1, o2 = index(atoms, "MYR", "C1"), index(atoms, "MYR", "O2")
        self.assertEqual([(c.rule, c.atom_1, c.atom_2, c.new_type) for c in result.bond_changes],
                         [("L5", c1, o2, int(BondType.DOUBLE))])
        self.assertEqual(result.anchors[0].partner_kind, "carbonyl")
        self.assertEqual(application(result, atoms, "LYS", "NZ").rule, "P4")
        self.assertEqual(result.charges[index(atoms, "LYS", "NZ")], 0)
        self.assertEqual(result.charges[o2], 0)
        self.assertEqual(application(result, atoms, "MYR", "O2").rule, "L5")

    def test_ester_of_an_acid_that_kept_its_hydroxyl_oxygen(self):
        # the acyl carbon keeps its C=O (no hydrogen from Hydride), the O no hydrogen
        atoms = self.build("SER", "OG", "O1", 1.35)
        _, changes, _ = prepare_partner_bonds(atoms, CCD_PATH)
        c1, o2 = index(atoms, "MYR", "C1"), index(atoms, "MYR", "O2")
        self.assertEqual([(c.rule, c.atom_1, c.atom_2) for c in changes], [("L5", c1, o2)])
        neighbours, types = atoms.bonds.get_bonds(c1)
        self.assertEqual(sum({1: 1, 2: 2}[int(t)] for t in types), 4)
        # valence check of the atoms at the link (the alkyl chain has no hydrogens here)
        atoms.set_annotation("charge", charges_of(atoms))
        flagged = {w.atom for w in check_link_valences(atoms, CCD_PATH)}
        self.assertFalse(flagged & {c1, o2, index(atoms, "SER", "OG")})


class DetectionTest(unittest.TestCase):
    def test_arsenic_partner(self):
        # D1: Cys SG bound to an arsenical (S-As 2.25 A): radii of Cordero and Pyykko
        cys = amino_acid("CYS")
        sg = index(cys, "CYS", "SG")
        position = cys.coord[sg] + 2.25 * exterior(cys, sg, index(cys, "CYS", "CB"))
        atoms = cys + ligand([("AS", "AS", position), ("C1", "C", position + [1.9, 0.3, 0.0]),
                              ("C2", "C", position + [-0.3, 1.9, 0.2])],
                             [(0, 1, BondType.SINGLE), (0, 2, BondType.SINGLE)])
        link(atoms, sg, index(atoms, "UNL", "AS"))
        anchors, rejected = find_links(atoms)
        self.assertEqual([(a.atom, a.partner_kind) for a in anchors], [(sg, "other")])
        self.assertEqual(rejected, [])

    def test_link_length_limits(self):
        # S-C: triple-bond radii 0.95 + 0.60 = 1.55 A, single-bond radii
        # 1.05 + 0.76 = 1.81 A + 0.40 A = 2.21 A
        for distance, anchor in ((1.50, False), (1.60, True), (2.15, True), (2.25, False)):
            cys = amino_acid("CYS")
            sg = index(cys, "CYS", "SG")
            position = cys.coord[sg] + distance * exterior(cys, sg, index(cys, "CYS", "CB"))
            atoms = cys + ligand([("C1", "C", position)], [])
            link(atoms, sg, index(atoms, "UNL", "C1"))
            anchors, rejected = find_links(atoms)
            self.assertEqual(len(anchors), int(anchor), distance)
            self.assertEqual([r.overlap for r in rejected], [] if anchor else [distance < 1.55])

    def test_sulfonium(self):
        met = amino_acid("MET")
        sd = index(met, "MET", "SD")
        position = met.coord[sd] + 1.81 * exterior(met, sd, index(met, "MET", "CG"),
                                                   index(met, "MET", "CE"))
        atoms = met + ligand([("C1", "C", position)], [])
        link(atoms, sd, index(atoms, "UNL", "C1"))
        result = assign_covalent_anchor_charges(atoms, charges_of(atoms), 7.0)
        self.assertEqual(result.charges[sd], 1)
        self.assertEqual(application(result, atoms, "MET", "SD").rule, "P8")

    def test_overlapping_atoms_are_not_anchors(self):
        leu = amino_acid("LEU")
        cd1 = index(leu, "LEU", "CD1")
        atoms = leu + ligand([("C1", "C", leu.coord[cd1] + [0.6, 0.0, 0.0])], [])
        link(atoms, cd1, index(atoms, "UNL", "C1"))
        anchors, rejected = find_links(atoms)
        self.assertEqual(anchors, [])
        self.assertEqual(len(rejected), 1)
        self.assertTrue(rejected[0].overlap)

    @staticmethod
    def bonded(atoms, i, j):
        return j in atoms.bonds.get_bonds(i)[0]

    def test_contacts_of_overlapping_residue_are_removed(self):
        # C1 overlaps CD1 (too short); C2 is at a plausible distance from CD2
        # but belongs to the same overlapping residue
        leu = amino_acid("LEU")
        cd1, cd2 = index(leu, "LEU", "CD1"), index(leu, "LEU", "CD2")
        atoms = leu + ligand([("C1", "C", leu.coord[cd1] + [0.6, 0.0, 0.0]),
                              ("C2", "C", leu.coord[cd2] + [0.0, 0.0, 1.5])], [])
        c1, c2 = index(atoms, "UNL", "C1"), index(atoms, "UNL", "C2")
        link(atoms, cd1, c1)
        link(atoms, cd2, c2)
        anchors, rejected = find_links(atoms)
        self.assertEqual(anchors, [])
        self.assertEqual(sorted((r.atom, r.partner, r.overlap) for r in rejected),
                         [(cd1, c1, True), (cd2, c2, True)])
        _, _, removed = prepare_partner_bonds(atoms)
        self.assertEqual(len(removed), 2)
        self.assertFalse(self.bonded(atoms, cd1, c1))
        self.assertFalse(self.bonded(atoms, cd2, c2))

    def test_bonds_that_may_be_real_stay(self):
        # a bond of plausible length to an atom without a rule (C-mannosyl
        # Trp CD1) and a stretched Cys SG link (too long, not too short)
        trp = amino_acid("TRP")
        cd1 = index(trp, "TRP", "CD1")
        mannosyl = trp.coord[cd1] + 1.50 * exterior(trp, cd1, index(trp, "TRP", "CG"),
                                                     index(trp, "TRP", "NE1"))
        cys = amino_acid("CYS", res_id=2)
        cys.coord += [20.0, 0.0, 0.0]
        sg = index(cys, "CYS", "SG")
        stretched = cys.coord[sg] + 2.25 * exterior(cys, sg, index(cys, "CYS", "CB"))
        atoms = (trp + cys + ligand([("C1", "C", mannosyl)], [], res_id=1)
                 + ligand([("C1", "C", stretched)], [], res_id=2))
        pairs = [(index(atoms, "TRP", "CD1"), index(atoms, "UNL", "C1", res_id=1)),
                 (index(atoms, "CYS", "SG"), index(atoms, "UNL", "C1", res_id=2))]
        for i, j in pairs:
            link(atoms, i, j)
        anchors, rejected = find_links(atoms)
        self.assertEqual(anchors, [])
        self.assertEqual(len(rejected), 2)
        self.assertFalse(any(r.overlap for r in rejected))
        _, _, removed = prepare_partner_bonds(atoms)
        self.assertEqual(removed, [])
        self.assertTrue(all(self.bonded(atoms, i, j) for i, j in pairs))

    def test_oxygen_with_two_partners_is_rejected(self):
        ser = amino_acid("SER")
        og = index(ser, "SER", "OG")
        atoms = ser
        for k, offset in enumerate(([1.43, 0.0, 0.0], [0.0, 1.43, 0.0])):
            atoms = atoms + ligand([("C1", "C", ser.coord[og] + offset)], [], res_id=k + 1)
        for k in range(2):
            link(atoms, og, index(atoms, "UNL", "C1", res_id=k + 1))
        anchors, rejected = find_links(atoms)
        self.assertEqual(anchors, [])
        self.assertTrue(all("partners" in r.reason for r in rejected))


if __name__ == "__main__":
    unittest.main()

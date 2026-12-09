"""Unit tests of the metal-site rules (services/metal_protonation) on small
synthetic structures.

Run from the repository root with the environment of the workflow active:

    python -m unittest discover -s tests

Residues and ligands are ideal CCD components (biotite's bundled CCD,
hydrogens removed unless a test needs them), so the bond orders and the input
formal charges are those of the CCD unless a test sets them. Metal ions are
single-atom components placed along the lone-pair direction of the donor (away
from its heavy neighbours). The rule identifiers are those of
docs/metal_rules/metal_protonation_rules.pdf.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import gemmi
import numpy as np
import biotite.structure as struc
import biotite.structure.info as info
from biotite.structure import BondType

from hydra_workflow.services.metal_protonation import (
    RULES,
    CrystalSymmetry,
    assign_metal_site_charges,
    check_metal_site_hydrogens,
    extended_fragment_library,
    find_metal_contacts,
    metal_aware_partial_charges,
    orient_metal_site_hydrogens,
)
from hydra_workflow.services.metal_protonation.core import CANONICAL_AA
from hydra_workflow.services.metal_protonation.data import (
    AQUA_PKA1,
    COVALENT_RADII,
    DEFAULT_MIN_ANGLE,
    DEFAULT_TOLERANCE,
    DOCUMENTED_ANIONS,
    GROUP_PKA,
    METAL_CLASS,
    REFERENCE_DISTANCES,
    DonorType,
    MetalClass,
    amide_deprotonating,
    chelate_angle,
)

PH = 7.0
#: Pinned CCD for the radical centres (ADR-0004): HYDRA_CCD_PATH, or
#: CCD/components-pub.sdf of the repository when it is not set.
CCD_PATH = os.environ.get("HYDRA_CCD_PATH") or str(
    Path(__file__).resolve().parents[1] / "CCD" / "components-pub.sdf"
)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def residue(name, chain="A", res_id=1, oxt=False, hydrogens=False):
    """CCD component; amino acids without OXT unless ``oxt`` (inner residue)"""
    atoms = info.residue(name)
    if not hydrogens:
        atoms = atoms[~np.isin(atoms.element, ("H", "D"))]
    if name in CANONICAL_AA and not oxt:
        atoms = atoms[atoms.atom_name != "OXT"]
    atoms.chain_id[:] = chain
    atoms.res_id[:] = res_id
    atoms.hetero[:] = name not in CANONICAL_AA
    return atoms


def custom(specs, bonds, res_name, chain="B", res_id=1, hetero=True):
    """specs: [(atom name, element, xyz, charge)], bonds: [(i, j, BondType)]"""
    atoms = struc.AtomArray(len(specs))
    atoms.add_annotation("charge", int)
    for k, (name, element, xyz, charge) in enumerate(specs):
        atoms.atom_name[k] = name
        atoms.element[k] = element
        atoms.coord[k] = xyz
        atoms.charge[k] = charge
    atoms.res_name[:] = res_name
    atoms.chain_id[:] = chain
    atoms.res_id[:] = res_id
    atoms.hetero[:] = hetero
    atoms.bonds = struc.BondList(
        len(specs), np.array([(i, j, int(t)) for i, j, t in bonds], dtype=np.int64).reshape(-1, 3)
    )
    return atoms


def ion(element, xyz, charge, res_id=901, res_name=None):
    """Free metal ion (single-atom component); its charge is its oxidation state"""
    return custom([(element, element, xyz, charge)], [], res_name or element, chain="M", res_id=res_id)


def water(xyz, res_id=1):
    return custom([("O", "O", xyz, 0)], [], "HOH", chain="W", res_id=res_id)


def index(atoms, res_name, atom_name, res_id=None):
    mask = (atoms.res_name == res_name) & (atoms.atom_name == atom_name)
    if res_id is not None:
        mask &= atoms.res_id == res_id
    return int(np.flatnonzero(mask)[0])


def unit(v):
    return v / np.linalg.norm(v)


def lone_pair(atoms, donor, distance):
    """Point ``distance`` A from ``donor`` (atom index or 'RES:ATOM') away from
    its heavy neighbours, i.e. along its lone pair"""
    if isinstance(donor, str):
        donor = index(atoms, *donor.split(":"))
    centre = atoms.coord[donor]
    bonded, _ = atoms.bonds.get_bonds(donor)
    neighbours = [j for j in bonded if atoms.element[j] not in ("H", "D")]
    return centre + distance * unit(sum(unit(centre - atoms.coord[j]) for j in neighbours))


def with_ion(atoms, donor, element, charge, distance, res_id=901, res_name=None):
    return atoms + ion(element, lone_pair(atoms, donor, distance), charge, res_id, res_name)


def dipeptide(name="ALA"):
    """Residue ``name`` (res_id 2) whose N is bonded to the C=O of a preceding
    GLY (res_id 1, only its carbonyl group), placed where the CCD has the H of N"""
    full = info.residue(name)
    n, h = (full.coord[full.atom_name == x][0] for x in ("N", "H"))
    c = n + 1.33 * unit(h - n)
    o = c + 1.23 * unit(c - n + np.array([0.0, 0.0, 1.0]))
    previous = custom([("C", "C", c, 0), ("O", "O", o, 0)], [(0, 1, BondType.DOUBLE)],
                      "GLY", chain="A", res_id=1, hetero=False)
    atoms = previous + residue(name, res_id=2)
    atoms.bonds.add_bond(0, index(atoms, name, "N"), BondType.SINGLE)
    return atoms


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------
class MetalSiteTestCase(unittest.TestCase):
    def run_rules(self, atoms, charges=None, ph=PH, **kwargs):
        """assign_metal_site_charges with the CCD charges, changed by ``charges``
        ({'RES:ATOM': q}); every rule it reports must be documented in RULES"""
        base = atoms.charge.astype(int).copy()
        for key, value in (charges or {}).items():
            base[index(atoms, *key.split(":"))] = value
        result = assign_metal_site_charges(atoms, base, ph, **kwargs)
        for rule in [a.rule for a in result.applications] + [w.rule for w in result.warnings]:
            self.assertIn(rule, RULES)
        self.atoms = atoms
        return result

    def i(self, key):
        return index(self.atoms, *key.split(":"))

    def assertCharges(self, result, **expected):
        """expected: RES_ATOM=q (digits in residue names: pass a dict to assertChargeMap)"""
        self.assertChargeMap(result, {k.replace("_", ":", 1): v for k, v in expected.items()})

    def assertChargeMap(self, result, expected):
        got = {key: int(result.charges[self.i(key)]) for key in expected}
        self.assertEqual(got, expected)

    def assertContacts(self, result, *donors):
        self.assertEqual(sorted({c.donor for c in result.contacts}),
                         sorted(self.i(d) for d in donors))

    def rules_at(self, result, key):
        return [a.rule for a in result.applications if a.atom == self.i(key)]

    def warned(self, result, rule):
        return [w for w in result.warnings if w.rule == rule]

    @staticmethod
    def without_redox(warnings):
        """Warnings without develop's oxidation-state dependency warnings
        (issue #6, kept under ADR-0003)"""
        return [w for w in warnings if "depends on the oxidation state" not in w.message]

    def assertMetalChargesKept(self, result, atoms, charges):
        metal = np.isin(np.char.upper(atoms.element.astype(str)), list(METAL_CLASS))
        self.assertTrue(np.array_equal(result.charges[metal], charges[metal]))


# ---------------------------------------------------------------------------
# Detection (D1-D5)
# ---------------------------------------------------------------------------
class DetectionTest(MetalSiteTestCase):
    def test_oxidation_state_of_free_ion_is_its_charge(self):
        result = self.run_rules(with_ion(residue("CYS"), "CYS:SG", "ZN", 2, 2.31))
        (metal,) = result.metals
        self.assertEqual((metal.element, metal.metal_class, metal.oxidation_state, metal.free_ion),
                         ("ZN", MetalClass.DP_BLOCK, 2, True))

    def test_uncharged_ion_has_unknown_oxidation_state(self):
        result = self.run_rules(with_ion(residue("CYS"), "CYS:SG", "ZN", 0, 2.31))
        self.assertIsNone(result.metals[0].oxidation_state)

    def test_distance_limit(self):
        # D2: Zn-O(carboxylate) d_ref 1.99 A + 0.75 A
        near = self.run_rules(with_ion(residue("ASP"), "ASP:OD1", "ZN", 2, 2.70))
        self.assertContacts(near, "ASP:OD1")
        self.assertEqual(near.contacts[0].reference_distance, 1.99)
        self.assertEqual(near.contacts[0].donor_type, DonorType.CARBOXYLATE)
        far = self.run_rules(with_ion(residue("ASP"), "ASP:OD1", "ZN", 2, 2.80))
        self.assertContacts(far)
        self.assertEqual([w.message for w in self.warned(far, "D2")], ["no coordinating atom found"])

    def test_direction_criterion(self):
        # D3: a metal between the bonds of the donor (C-O-M 50 deg) is rejected
        atoms = residue("SER")
        og, cb = index(atoms, "SER", "OG"), index(atoms, "SER", "CB")
        axis = unit(atoms.coord[cb] - atoms.coord[og])
        perpendicular = unit(np.cross(axis, [1.0, 0.0, 0.0]))
        direction = np.cos(np.radians(50)) * axis + np.sin(np.radians(50)) * perpendicular
        atoms = atoms + ion("ZN", atoms.coord[og] + 2.05 * direction, 2)
        result = self.run_rules(atoms)
        self.assertNotIn(og, [c.donor for c in result.contacts])
        rejected = [r for r in result.rejected_contacts if r[1] == og]
        self.assertEqual(len(rejected), 1)
        self.assertIn("direction", rejected[0][3])
        self.assertCharges(result, SER_OG=0)

    @staticmethod
    def histidine_with_metal_out_of_plane(angle):
        """Zn 2.2 A from NE2, ``angle`` deg out of the ring plane"""
        his = residue("HIS")
        ring = his.coord[[index(his, "HIS", n) for n in ("CG", "ND1", "CD2", "CE1", "NE2")]]
        normal = np.linalg.svd(ring - ring.mean(axis=0))[2][-1]
        in_plane = unit(lone_pair(his, "HIS:NE2", 1.0) - his.coord[index(his, "HIS", "NE2")])
        direction = np.cos(np.radians(angle)) * in_plane + np.sin(np.radians(angle)) * normal
        return his + ion("ZN", his.coord[index(his, "HIS", "NE2")] + 2.2 * direction, 2)

    def test_metal_over_the_ring_face_is_rejected(self):
        # D3: the lone pair of a ring N lies in the ring plane; a metal over
        # the ring face (cation-pi contact) is no coordination
        result = self.run_rules(self.histidine_with_metal_out_of_plane(90), HistidineTest.HIP)
        ne2 = self.i("HIS:NE2")
        self.assertContacts(result)
        self.assertIn("ring plane", [r for r in result.rejected_contacts if r[1] == ne2][0][3])
        self.assertEqual(result.his_states, {})
        self.assertCharges(result, HIS_ND1=1, HIS_NE2=0)  # unchanged

    def test_metal_near_the_ring_plane_is_accepted(self):
        # distorted sites reach about 35 deg; the limit is 45 deg
        result = self.run_rules(self.histidine_with_metal_out_of_plane(35), HistidineTest.HIP)
        self.assertContacts(result, "HIS:NE2")
        self.assertEqual(result.his_states, {0: "HID"})

    def test_metal_of_a_multi_atom_component(self):
        # D1/D4: no oxidation state; the N of the same component is no contact;
        # W3: the water stays H2O and is flagged
        cofactor = custom([("FE", "FE", [0.0, 0.0, 0.0], 0), ("NA", "N", [2.0, 0.0, 0.0], 0)],
                          [], "UNL")
        atoms = cofactor + water([-2.1, 0.0, 0.0])
        result = self.run_rules(atoms)
        (metal,) = result.metals
        self.assertEqual((metal.free_ion, metal.oxidation_state), (False, None))
        self.assertContacts(result, "HOH:O")
        self.assertCharges(result, HOH_O=0)
        self.assertEqual(self.rules_at(result, "HOH:O"), ["W3"])
        self.assertEqual(len(self.warned(result, "W3")), 1)

    def test_reference_distance_of_ionic_proxy(self):
        # D5: Gd-O(water) = Ca-O(water) + r(Gd3+) - r(Ca2+) (Shannon radii)
        result = self.run_rules(ion("GD", [0.0, 0.0, 0.0], 3) + water([2.4, 0.0, 0.0]))
        (contact,) = result.contacts
        self.assertAlmostEqual(contact.reference_distance, 2.39 + 0.938 - 1.00, places=3)
        self.assertEqual(contact.reference_source, "shannon1976 (proxy Ca)")

    def test_reference_distance_of_covalent_radii(self):
        # D5: Zn-Se is in no table: r(Zn) + r(Se); L11: selenoether, no H
        atoms = with_ion(residue("MSE"), "MSE:SE", "ZN", 2, 2.45)
        result = self.run_rules(atoms)
        (contact,) = result.contacts
        self.assertEqual((contact.reference_distance, contact.reference_source), (2.42, "cordero2008"))
        self.assertEqual(self.rules_at(result, "MSE:SE"), ["L11"])

    def test_metal_charges_never_change(self):
        atoms = with_ion(residue("HIS"), "HIS:NE2", "ZN", 2, 2.05)
        charges = atoms.charge.astype(int)
        result = self.run_rules(atoms)
        self.assertMetalChargesKept(result, atoms, charges)

    def test_find_metal_contacts_ignores_hydrogens(self):
        atoms = residue("HOH", chain="W", hydrogens=True)
        o, h1 = index(atoms, "HOH", "O"), index(atoms, "HOH", "H1")
        atoms = atoms + ion("ZN", atoms.coord[o] + 2.1 * unit(atoms.coord[h1] - atoms.coord[o]), 2)
        pairs = find_metal_contacts(atoms, atoms.charge)
        self.assertEqual(pairs.tolist(), [[atoms.array_length() - 1, o]])

    def test_input_errors(self):
        atoms = with_ion(residue("CYS"), "CYS:SG", "ZN", 2, 2.31)
        with self.assertRaises(ValueError):
            assign_metal_site_charges(atoms, np.zeros(3), PH)
        no_bonds = atoms.copy()
        no_bonds.bonds = None
        with self.assertRaises(ValueError):
            assign_metal_site_charges(no_bonds, atoms.charge, PH)


# ---------------------------------------------------------------------------
# Protein donors (P1-P12)
# ---------------------------------------------------------------------------
class CysteineTest(MetalSiteTestCase):
    def test_zinc_gives_thiolate(self):
        result = self.run_rules(with_ion(residue("CYS"), "CYS:SG", "ZN", 2, 2.31))
        self.assertCharges(result, CYS_SG=-1)
        self.assertEqual(self.rules_at(result, "CYS:SG"), ["P1"])
        self.assertEqual(result.warnings, [])

    def test_long_zinc_sulfur_contact_is_flagged(self):
        # Zn-S 0.35 A above d_ref: possible thiol, kept as thiolate
        result = self.run_rules(with_ion(residue("CYS"), "CYS:SG", "ZN", 2, 2.31 + 0.35))
        self.assertCharges(result, CYS_SG=-1)
        self.assertEqual(len(self.warned(result, "P1")), 1)
        self.assertIn("thiol", self.warned(result, "P1")[0].message)

    def test_s_block_metal_keeps_thiol(self):
        result = self.run_rules(with_ion(residue("CYS"), "CYS:SG", "MG", 2, 2.5))
        self.assertCharges(result, CYS_SG=0)
        self.assertEqual(len(self.warned(result, "P1")), 1)


class HistidineTest(MetalSiteTestCase):
    # input HIP (ND1 +1, NE2 0; CCD Kekule structure ND1=CE1 aromatic double)
    HIP = {"HIS:ND1": 1, "HIS:NE2": 0}

    def test_metal_at_ne2_gives_hid(self):
        result = self.run_rules(with_ion(residue("HIS"), "HIS:NE2", "ZN", 2, 2.05), self.HIP)
        self.assertCharges(result, HIS_ND1=1, HIS_NE2=-1)  # H on ND1
        self.assertEqual(result.his_states, {0: "HID"})

    def test_metal_at_nd1_gives_hie(self):
        result = self.run_rules(with_ion(residue("HIS"), "HIS:ND1", "ZN", 2, 2.05), self.HIP)
        self.assertCharges(result, HIS_ND1=0, HIS_NE2=0)  # H on NE2
        self.assertEqual(result.his_states, {0: "HIE"})

    def test_bridging_imidazolate(self):
        atoms = with_ion(residue("HIS"), "HIS:NE2", "ZN", 2, 2.05)
        atoms = with_ion(atoms, "HIS:ND1", "CU", 2, 2.02, res_id=902)
        result = self.run_rules(atoms, self.HIP)
        self.assertCharges(result, HIS_ND1=0, HIS_NE2=-1)  # no H on either N
        self.assertEqual(result.his_states, {0: "HIS-"})

    def test_second_contact_to_an_s_block_ion_is_no_imidazolate(self):
        # P2: an imidazolate bridges two d/p-block ions; with Zn at NE2 and
        # Na+ 3.0 A from ND1 the Zn contact is the coordinating one (flagged)
        atoms = with_ion(residue("HIS"), "HIS:NE2", "ZN", 2, 2.05)
        atoms = with_ion(atoms, "HIS:ND1", "NA", 1, 3.0, res_id=902)
        result = self.run_rules(atoms, self.HIP)
        self.assertCharges(result, HIS_ND1=1, HIS_NE2=-1)  # HID: H on ND1
        self.assertEqual(result.his_states, {0: "HID"})
        self.assertEqual(len(self.warned(result, "P2")), 1)

    def test_flipped_ring_is_corrected(self):
        # P10: Zn in the ring plane 2.0 A from CD2: ND1/CD2 and NE2/CE1 exchange
        # their coordinates, then ND1 (at the old CD2 position) binds the metal
        atoms = with_ion(residue("HIS"), "HIS:CD2", "ZN", 2, 2.0)
        before = atoms.coord.copy()
        result = self.run_rules(atoms, self.HIP)
        (flip,) = result.flips
        self.assertTrue(flip.applied)
        nd1, cd2 = self.i("HIS:ND1"), self.i("HIS:CD2")
        self.assertTrue(np.allclose(result.coord[nd1], before[cd2]))
        self.assertContacts(result, "HIS:ND1")
        self.assertEqual(result.his_states, {0: "HIE"})
        self.assertEqual(len(self.warned(result, "P10")), 1)


class CarboxylateTest(MetalSiteTestCase):
    def test_carboxylate_stays(self):
        result = self.run_rules(with_ion(residue("ASP"), "ASP:OD1", "ZN", 2, 2.0), {"ASP:OD2": -1})
        self.assertCharges(result, ASP_OD1=0, ASP_OD2=-1)
        self.assertEqual(self.rules_at(result, "ASP:OD1"), ["P3"])

    def test_protonated_carboxyl_is_deprotonated(self):
        # the coordinating OD1 (C=O) has no H: the O-H oxygen OD2 loses it
        result = self.run_rules(with_ion(residue("ASP"), "ASP:OD1", "ZN", 2, 2.0))
        self.assertCharges(result, ASP_OD1=0, ASP_OD2=-1)

    def test_charge_on_double_bonded_oxygen_is_moved(self):
        result = self.run_rules(with_ion(residue("GLU"), "GLU:OE2", "CA", 2, 2.36), {"GLU:OE1": -1})
        self.assertCharges(result, GLU_OE1=0, GLU_OE2=-1)
        self.assertEqual(len(self.warned(result, "P3")), 1)

    def test_c_terminal_carboxyl(self):
        atoms = with_ion(residue("ALA", oxt=True), "ALA:O", "ZN", 2, 2.0)
        result = self.run_rules(atoms)
        self.assertCharges(result, ALA_O=0, ALA_OXT=-1)
        self.assertEqual(self.rules_at(result, "ALA:O"), ["P3"])


class HydroxylTest(MetalSiteTestCase):
    def test_tyrosinate_at_iron_iii(self):
        # P4: 10.1 - (14 - 2.2) < 7; documented at Fe(III): no warning
        result = self.run_rules(with_ion(residue("TYR"), "TYR:OH", "FE", 3, 1.94))
        self.assertCharges(result, TYR_OH=-1)
        self.assertEqual(result.warnings, [])

    def test_tyrosinate_at_zinc_is_flagged(self):
        # 10.1 - (14 - 8.94) = 5.0 < 7, not documented at Zn(II)
        result = self.run_rules(with_ion(residue("TYR"), "TYR:OH", "ZN", 2, 1.89))
        self.assertCharges(result, TYR_OH=-1)
        self.assertEqual(len(self.warned(result, "P4")), 1)

    def test_tyrosine_at_magnesium_stays_protonated(self):
        # 10.1 - (14 - 11.7) = 7.8 >= 7
        result = self.run_rules(with_ion(residue("TYR"), "TYR:OH", "MG", 2, 2.0))
        self.assertCharges(result, TYR_OH=0)
        self.assertEqual(self.rules_at(result, "TYR:OH"), ["P4"])

    def test_tyrosinate_in_input_is_kept(self):
        result = self.run_rules(with_ion(residue("TYR"), "TYR:OH", "MG", 2, 2.0), {"TYR:OH": -1})
        self.assertCharges(result, TYR_OH=-1)

    def test_tyrosinate_at_copper_ii_is_flagged_for_review(self):
        # P4: tyrosinates (galactose oxidase) and a protonated axial Tyr (neutron
        # structure of an LPMO) are both documented at Cu(II)
        result = self.run_rules(with_ion(residue("TYR"), "TYR:OH", "CU", 2, 2.40))
        self.assertCharges(result, TYR_OH=-1)
        warnings = self.warned(result, "P4")
        self.assertEqual(len(warnings), 1)
        self.assertIn("Cu2+-O 2.40 A", warnings[0].message)

    def test_serine_at_zinc_keeps_hydroxyl(self):
        # P5: pKa1(Zn2+) 8.94 >= 7; d/p-block: flagged
        result = self.run_rules(with_ion(residue("SER"), "SER:OG", "ZN", 2, 2.04))
        self.assertCharges(result, SER_OG=0)
        self.assertEqual(len(self.warned(result, "P5")), 1)

    def test_serine_at_iron_iii_is_alkoxide(self):
        result = self.run_rules(with_ion(residue("THR"), "THR:OG1", "FE", 3, 2.0))
        self.assertCharges(result, THR_OG1=-1)

    def test_ph_decides(self):
        # pKa1(Zn2+) 8.94 < 9.5
        result = self.run_rules(with_ion(residue("SER"), "SER:OG", "ZN", 2, 2.04), ph=9.5)
        self.assertCharges(result, SER_OG=-1)


class NitrogenTest(MetalSiteTestCase):
    def test_backbone_amide_at_copper_ii(self):
        atoms = with_ion(dipeptide(), "ALA:N", "CU", 2, 2.0)
        result = self.run_rules(atoms)
        self.assertContacts(result, "ALA:N")
        self.assertCharges(result, ALA_N=-1)
        self.assertEqual(self.rules_at(result, "ALA:N"), ["P6"])
        self.assertEqual(self.without_redox(result.warnings), [])

    def test_backbone_amide_at_copper_i_is_flagged(self):
        result = self.run_rules(with_ion(dipeptide(), "ALA:N", "CU", 1, 2.0))
        self.assertCharges(result, ALA_N=0)
        self.assertEqual(self.rules_at(result, "ALA:N"), ["P11"])
        self.assertEqual(len(self.warned(result, "P11")), 1)

    def test_backbone_amide_at_iron_iii_needs_review(self):
        result = self.run_rules(with_ion(dipeptide(), "ALA:N", "FE", 3, 2.0))
        self.assertCharges(result, ALA_N=-1)
        self.assertEqual(len(self.without_redox(self.warned(result, "P6"))), 1)

    def test_backbone_amide_at_calcium(self):
        result = self.run_rules(with_ion(dipeptide(), "ALA:N", "CA", 2, 2.5))
        self.assertCharges(result, ALA_N=0)
        self.assertEqual(self.rules_at(result, "ALA:N"), ["P11"])

    def test_proline_nitrogen(self):
        result = self.run_rules(with_ion(dipeptide("PRO"), "PRO:N", "CU", 2, 2.0))
        self.assertCharges(result, PRO_N=0)
        self.assertEqual(self.rules_at(result, "PRO:N"), ["P9"])

    def test_n_terminal_amine(self):
        result = self.run_rules(with_ion(residue("ALA"), "ALA:N", "ZN", 2, 2.05), {"ALA:N": 1})
        self.assertCharges(result, ALA_N=0)
        self.assertEqual(self.rules_at(result, "ALA:N"), ["P7"])

    def test_lysine_amine(self):
        result = self.run_rules(with_ion(residue("LYS"), "LYS:NZ", "ZN", 2, 2.05))  # CCD: NZ +1
        self.assertCharges(result, LYS_NZ=0)
        self.assertEqual(self.rules_at(result, "LYS:NZ"), ["P8"])
        self.assertEqual(result.warnings, [])

    def test_amines_at_s_block_ions_keep_their_charge(self):
        # P7, P8: only d/p-block (and f-block) ions displace the proton of an
        # ammonium group; a contact to an s-block ion is flagged
        result = self.run_rules(with_ion(residue("LYS"), "LYS:NZ", "K", 1, 3.3))  # CCD: NZ +1
        self.assertCharges(result, LYS_NZ=1)
        self.assertEqual(self.rules_at(result, "LYS:NZ"), ["P8"])
        self.assertEqual(len(self.warned(result, "P8")), 1)
        result = self.run_rules(with_ion(residue("ALA"), "ALA:N", "NA", 1, 3.0), {"ALA:N": 1})
        self.assertCharges(result, ALA_N=1)
        self.assertEqual(self.rules_at(result, "ALA:N"), ["P7"])
        self.assertEqual(len(self.warned(result, "P7")), 1)

    def test_arginine_is_implausible(self):
        result = self.run_rules(with_ion(residue("ARG"), "ARG:NH1", "ZN", 2, 2.05))
        self.assertCharges(result, ARG_NH1=0, ARG_NH2=1)
        self.assertEqual(self.rules_at(result, "ARG:NH1"), ["P11"])
        self.assertEqual(len(self.warned(result, "P11")), 1)


class NoHydrogenTest(MetalSiteTestCase):
    def test_backbone_carbonyl(self):
        result = self.run_rules(with_ion(residue("ALA"), "ALA:O", "CA", 2, 2.36))
        self.assertCharges(result, ALA_O=0)
        self.assertEqual(self.rules_at(result, "ALA:O"), ["P9"])

    def test_methionine(self):
        result = self.run_rules(with_ion(residue("MET"), "MET:SD", "CU", 1, 2.3))
        self.assertCharges(result, MET_SD=0)
        self.assertEqual(self.rules_at(result, "MET:SD"), ["P9"])


class AmideFlipTest(MetalSiteTestCase):
    def build(self):
        return with_ion(residue("ASN"), "ASN:ND2", "ZN", 2, 2.05)

    def test_flip_is_applied(self):
        atoms = self.build()
        before = atoms.coord.copy()
        result = self.run_rules(atoms)
        (flip,) = result.flips
        self.assertTrue(flip.applied)
        od1, nd2 = self.i("ASN:OD1"), self.i("ASN:ND2")
        self.assertTrue(np.allclose(result.coord[od1], before[nd2]))
        self.assertTrue(np.allclose(result.coord[nd2], before[od1]))
        self.assertTrue(np.allclose(atoms.coord, before))  # input not changed
        self.assertContacts(result, "ASN:OD1")
        self.assertEqual(self.rules_at(result, "ASN:OD1"), ["P9"])
        self.assertEqual(len(self.warned(result, "P10")), 1)

    def test_flip_is_only_reported_for_neutron_structures(self):
        atoms = self.build()
        result = self.run_rules(atoms, apply_flips=False)
        (flip,) = result.flips
        self.assertFalse(flip.applied)
        self.assertTrue(np.allclose(result.coord, atoms.coord))
        self.assertContacts(result, "ASN:ND2")
        self.assertEqual(self.rules_at(result, "ASN:ND2"), ["P10"])

    def test_covalently_bound_residue_is_not_flipped(self):
        # P12
        atoms = self.build()
        result = self.run_rules(atoms, anchored_residues=frozenset({0}))
        self.assertEqual(result.flips, [])
        self.assertTrue(np.allclose(result.coord, atoms.coord))
        self.assertEqual(len(self.warned(result, "P12")), 1)


class AnchoredDonorTest(MetalSiteTestCase):
    def test_anchored_group_keeps_its_charge(self):
        # P12: e.g. a thioether S of a Cys bound to a ligand stays uncharged
        atoms = with_ion(residue("CYS"), "CYS:SG", "ZN", 2, 2.31)
        sg = index(atoms, "CYS", "SG")
        result = self.run_rules(atoms, anchored_atoms=frozenset({sg}))
        self.assertCharges(result, CYS_SG=0)
        self.assertEqual(self.rules_at(result, "CYS:SG"), ["P12"])


# ---------------------------------------------------------------------------
# Low-occupancy ions (D6) and crystal symmetry (D7), develop's rules kept by
# ADR-0003; not in f8625f2's tests
# ---------------------------------------------------------------------------
class OccupancyAndSymmetryTest(MetalSiteTestCase):
    def test_low_occupancy_ion_is_not_a_metal_centre(self):
        # D6: a Fe3+ at occupancy 0.1 neither binds the water nor changes it
        atoms = ion("FE", [0.0, 0.0, 0.0], 3) + water([2.0, 0.0, 0.0])
        result = self.run_rules(atoms, occupancy=np.array([0.1, 1.0]))
        self.assertEqual(result.contacts, [])
        self.assertCharges(result, HOH_O=0)
        self.assertEqual([w.atom for w in self.warned(result, "D6")], [0])

    def test_donor_bound_to_a_symmetry_copy(self):
        # D7: in a P1 cell of 10 A the copy of Fe3+ at x = 10.5 is 2.0 A from the water
        symmetry = CrystalSymmetry(gemmi.UnitCell(10, 10, 10, 90, 90, 90),
                                   gemmi.SpaceGroup("P 1"))
        atoms = ion("FE", [0.5, 5.0, 5.0], 3) + water([8.5, 5.0, 5.0])
        self.assertEqual(self.run_rules(atoms).contacts, [])
        result = self.run_rules(atoms, symmetry=symmetry)
        self.assertEqual([(c.donor, c.symmetry is not None) for c in result.contacts],
                         [(self.i("HOH:O"), True)])
        self.assertCharges(result, HOH_O=-1)
        self.assertEqual(self.rules_at(result, "HOH:O"), ["W1"])


# ---------------------------------------------------------------------------
# Water (W1-W3; W3 in DetectionTest)
# ---------------------------------------------------------------------------
class SingleAtomLigandTest(MetalSiteTestCase):
    """L11: components of one O, S or Se atom (O, OH, H2S of the PDB)"""

    def site(self, element, res_name, charge, metals=1):
        atoms = custom([(element, element, [0.0, 0.0, 0.0], charge)], [], res_name)
        atoms = atoms + ion("FE", [2.0, 0.0, 0.0], 3)
        if metals == 2:
            atoms = atoms + ion("FE", [-2.0, 0.0, 0.0], 3, res_id=902)
        return self.run_rules(atoms)

    def test_uncharged_oxygen_atom_is_flagged(self):
        # an oxo, hydroxo or aqua ligand deposited as the component O
        for metals in (1, 2):
            result = self.site("O", "O", 0, metals)
            self.assertChargeMap(result, {"O:O": 0})
            self.assertEqual(self.rules_at(result, "O:O"), ["L11"])
            warnings = self.warned(result, "L11")
            self.assertEqual(len(warnings), 1, metals)
            self.assertIn("oxo, hydroxo or aqua", warnings[0].message)

    def test_uncharged_sulfur_atom_is_flagged(self):
        # a sulfido or hydrosulfido ligand deposited as the component H2S
        result = self.site("S", "H2S", 0)
        self.assertChargeMap(result, {"H2S:S": 0})
        self.assertIn("sulfido or hydrosulfido", self.warned(result, "L11")[0].message)

    def test_hydroxide_ion_is_not_flagged(self):
        # the component OH defines its state
        result = self.site("O", "OH", -1)
        self.assertChargeMap(result, {"OH:O": -1})
        self.assertEqual(result.warnings, [])

    def test_water_is_decided_by_the_water_rules(self):
        result = self.run_rules(ion("FE", [2.0, 0.0, 0.0], 3) + water([0.0, 0.0, 0.0]))
        self.assertEqual(self.rules_at(result, "HOH:O"), ["W1"])
        self.assertEqual(self.warned(result, "L11"), [])


class WaterTest(MetalSiteTestCase):
    def terminal(self, element, charge, ph=PH):
        return self.run_rules(ion(element, [0.0, 0.0, 0.0], charge) + water([2.1, 0.0, 0.0]), ph=ph)

    def test_zinc_water(self):
        result = self.terminal("ZN", 2)  # pKa1 8.94
        self.assertCharges(result, HOH_O=0)
        self.assertEqual(self.rules_at(result, "HOH:O"), ["W1"])

    def test_iron_iii_hydroxide(self):
        result = self.terminal("FE", 3)  # pKa1 2.20
        self.assertCharges(result, HOH_O=-1)

    def test_ph_decides(self):
        result = self.terminal("ZN", 2, ph=9.5)
        self.assertCharges(result, HOH_O=-1)

    def test_beryllium_hydroxide(self):
        result = self.terminal("BE", 2)  # pKa1 5.39
        self.assertCharges(result, HOH_O=-1)

    def test_unknown_oxidation_state_keeps_water(self):
        result = self.terminal("ZN", 0)
        self.assertCharges(result, HOH_O=0)
        self.assertEqual(len(self.warned(result, "W1")), 1)

    def test_bridging_hydroxide(self):
        atoms = (water([0.0, 0.0, 0.0]) + ion("ZN", [1.7, 1.2, 0.0], 2)
                 + ion("ZN", [-1.7, 1.2, 0.0], 2, res_id=902))
        result = self.run_rules(atoms)
        self.assertCharges(result, HOH_O=-1)
        self.assertEqual(self.rules_at(result, "HOH:O"), ["W2"])

    def test_water_between_s_block_ions(self):
        # two Mg2+: not W2, W1 with pKa1 11.7
        atoms = (water([0.0, 0.0, 0.0]) + ion("MG", [1.7, 1.2, 0.0], 2)
                 + ion("MG", [-1.7, 1.2, 0.0], 2, res_id=902))
        result = self.run_rules(atoms)
        self.assertCharges(result, HOH_O=0)
        self.assertEqual(self.rules_at(result, "HOH:O"), ["W1"])


# ---------------------------------------------------------------------------
# Ligands (L1-L12)
# ---------------------------------------------------------------------------
class LigandTest(MetalSiteTestCase):
    def test_carboxylic_acid(self):
        # L1: acetic acid (ACY), metal at the C=O oxygen: the O-H oxygen loses its H
        result = self.run_rules(with_ion(residue("ACY"), "ACY:O", "ZN", 2, 2.0))
        self.assertCharges(result, ACY_O=0, ACY_OXT=-1)
        self.assertEqual(self.rules_at(result, "ACY:O"), ["L1"])

    def test_carboxylate_charge_on_double_bonded_oxygen(self):
        # acetate (ACT) with its charge on the C=O oxygen: moved, flagged
        result = self.run_rules(with_ion(residue("ACT"), "ACT:OXT", "ZN", 2, 2.0),
                                {"ACT:O": -1, "ACT:OXT": 0})
        self.assertCharges(result, ACT_O=0, ACT_OXT=-1)
        self.assertEqual(len(self.warned(result, "L1")), 1)

    def test_phosphate(self):
        # L2: dihydrogen phosphate (2HP, O2 -1), metal at the O3-H oxygen
        result = self.run_rules(with_ion(residue("2HP"), "2HP:O3", "MG", 2, 2.07))
        self.assertChargeMap(result, {"2HP:O1": 0, "2HP:O2": -1, "2HP:O3": -1, "2HP:O4": 0})
        self.assertEqual(self.rules_at(result, "2HP:O3"), ["L2"])

    def test_hydrogen_phosphate_keeps_its_hydrogen_at_magnesium(self):
        # L2: third dissociation of orthophosphate (pKa 12.32); the estimate
        # is 10.0 with Mg2+ and 0.5 with Fe3+ (PI: O2 and O3 -1, O4-H)
        result = self.run_rules(with_ion(residue("PI"), "PI:O2", "MG", 2, 2.07))
        self.assertChargeMap(result, {"PI:O1": 0, "PI:O2": -1, "PI:O3": -1, "PI:O4": 0})
        self.assertIn("kept", [a.message for a in result.applications if a.rule == "L2"][0])
        result = self.run_rules(with_ion(residue("PI"), "PI:O2", "FE", 3, 2.0))
        self.assertChargeMap(result, {"PI:O1": 0, "PI:O2": -1, "PI:O3": -1, "PI:O4": -1})

    def test_dihydrogen_phosphate_at_sodium(self):
        # L2: second dissociation (pKa 7.21): complete with Mg2+ (test_phosphate),
        # not with Na+ (estimate 7.6)
        result = self.run_rules(with_ion(residue("2HP"), "2HP:O3", "NA", 1, 2.4))
        self.assertChargeMap(result, {"2HP:O1": 0, "2HP:O2": -1, "2HP:O3": 0, "2HP:O4": 0})

    def test_hydroxamic_acid(self):
        # L3: acetohydroxamic acid (HAE), metal at the carbonyl O2: N-O oxygen -1;
        # flagged at zinc, where the state is disputed
        result = self.run_rules(with_ion(residue("HAE"), "HAE:O2", "ZN", 2, 2.0))
        self.assertCharges(result, HAE_O2=0, HAE_O=-1, HAE_N=0)
        self.assertEqual([w.atom for w in self.warned(result, "L3")], [self.i("HAE:O")])
        result = self.run_rules(with_ion(residue("HAE"), "HAE:O2", "FE", 3, 2.0))
        self.assertCharges(result, HAE_O=-1)
        self.assertEqual(self.warned(result, "L3"), [])

    def test_thiol(self):
        # L4: 2-mercaptoethanol (BME)
        result = self.run_rules(with_ion(residue("BME"), "BME:S2", "ZN", 2, 2.31))
        self.assertCharges(result, BME_S2=-1)
        self.assertEqual(self.rules_at(result, "BME:S2"), ["L4"])

    def test_thiol_at_s_block_metal(self):
        result = self.run_rules(with_ion(residue("BME"), "BME:S2", "NA", 1, 2.8))
        self.assertCharges(result, BME_S2=0)
        self.assertEqual(len(self.warned(result, "L4")), 1)

    def test_sulfonamide_at_zinc(self):
        # L5: sulfanilamide (SAN); 10.1 - (14 - 8.94) < 7, documented at Zn(II)
        result = self.run_rules(with_ion(residue("SAN"), "SAN:N2", "ZN", 2, 2.0))
        self.assertCharges(result, SAN_N2=-1, SAN_N1=0)
        self.assertEqual(result.warnings, [])

    def test_sulfonamide_at_copper_is_flagged(self):
        result = self.run_rules(with_ion(residue("SAN"), "SAN:N2", "CU", 2, 2.0))
        self.assertCharges(result, SAN_N2=-1)
        self.assertEqual(len(self.warned(result, "L5")), 1)

    def test_phenol(self):
        # L6: phenol (IPH); Fe(III): phenolate, Ca(II): 10.0 - (14 - 12.57) >= 7
        result = self.run_rules(with_ion(residue("IPH"), "IPH:O1", "FE", 3, 1.94))
        self.assertCharges(result, IPH_O1=-1)
        self.assertEqual(self.rules_at(result, "IPH:O1"), ["L6"])
        result = self.run_rules(with_ion(residue("IPH"), "IPH:O1", "CA", 2, 2.3))
        self.assertCharges(result, IPH_O1=0)

    def test_alcohol(self):
        # L7: methanol (MOH); Zn(II) keeps the hydroxyl (flagged), Fe(III): alkoxide
        result = self.run_rules(with_ion(residue("MOH"), "MOH:O", "ZN", 2, 2.04))
        self.assertCharges(result, MOH_O=0)
        self.assertEqual(len(self.warned(result, "L7")), 1)
        result = self.run_rules(with_ion(residue("MOH"), "MOH:O", "FE", 3, 2.0))
        self.assertCharges(result, MOH_O=-1)

    def test_ammonium(self):
        # L8: ethanolamine (ETA) protonated in the input
        result = self.run_rules(with_ion(residue("ETA"), "ETA:N", "ZN", 2, 2.05), {"ETA:N": 1})
        self.assertCharges(result, ETA_N=0)
        self.assertEqual(self.rules_at(result, "ETA:N"), ["L8"])

    def test_ammonium_at_s_block_ion_keeps_its_charge(self):
        result = self.run_rules(with_ion(residue("ETA"), "ETA:N", "CA", 2, 2.6), {"ETA:N": 1})
        self.assertCharges(result, ETA_N=1)
        self.assertEqual(len(self.warned(result, "L8")), 1)

    def test_amide(self):
        # L9: acetamide (ACM) at Cu(II); L10: at Zn(II) unchanged, flagged
        result = self.run_rules(with_ion(residue("ACM"), "ACM:N", "CU", 2, 2.0))
        self.assertCharges(result, ACM_N=-1)
        self.assertEqual(self.rules_at(result, "ACM:N"), ["L9"])
        result = self.run_rules(with_ion(residue("ACM"), "ACM:N", "ZN", 2, 2.05))
        self.assertCharges(result, ACM_N=0)
        self.assertEqual(self.rules_at(result, "ACM:N"), ["L10"])
        self.assertEqual(len(self.warned(result, "L10")), 1)

    def test_donors_without_hydrogen(self):
        # L11: ether O (DXE), sulfoxide O (DMS)
        for name, atom, distance in (("DXE", "O1", 2.1), ("DMS", "O", 2.1)):
            result = self.run_rules(with_ion(residue(name), f"{name}:{atom}", "ZN", 2, distance))
            self.assertEqual(self.rules_at(result, f"{name}:{atom}"), ["L11"], name)
            self.assertEqual(int(result.charges[self.i(f"{name}:{atom}")]), 0, name)

    @unittest.skipUnless(Path(CCD_PATH).is_file(), f"no pinned CCD file at {CCD_PATH}")
    def test_radical_centre(self):
        # L11: the N of nitric oxide carries no H (not an N-H donor); radical
        # centres from the pinned CCD (ADR-0004)
        result = self.run_rules(with_ion(residue("NO"), "NO:N", "FE", 2, 1.75, res_name="FE2"),
                                ccd_path=CCD_PATH)
        self.assertCharges(result, NO_N=0)
        self.assertEqual(self.rules_at(result, "NO:N"), ["L11"])

    def test_imidazole_at_the_nh_nitrogen(self):
        # L12: imidazolium (IMD, N3 +1, C2=N3), metal at N1-H: H moves to N3
        result = self.run_rules(with_ion(residue("IMD"), "IMD:N1", "ZN", 2, 2.03))
        self.assertCharges(result, IMD_N1=-1, IMD_N3=1)
        self.assertEqual(self.rules_at(result, "IMD:N1"), ["L12"])

    def test_imidazole_at_the_double_bonded_nitrogen(self):
        result = self.run_rules(with_ion(residue("IMD"), "IMD:N3", "ZN", 2, 2.03))
        self.assertCharges(result, IMD_N1=0, IMD_N3=0)

    def test_imidazolate_of_the_earlier_steps_at_one_metal(self):
        # L12: an imidazolate in the input (N1 -1, no N-H in the ring) with one
        # metal contact is a neutral imidazole, the H on the other ring N
        imidazolate = {"IMD:N1": -1, "IMD:N3": 0}
        for donor, expected in (("N3", {"IMD:N1": 0, "IMD:N3": 0}),
                                ("N1", {"IMD:N1": -1, "IMD:N3": 1})):
            result = self.run_rules(
                with_ion(residue("IMD"), f"IMD:{donor}", "ZN", 2, 2.03), imidazolate)
            self.assertChargeMap(result, expected)
            self.assertEqual(self.rules_at(result, f"IMD:{donor}"), ["L12"], donor)

    def test_neutral_imidazole_at_the_nitrogen_without_hydrogen(self):
        # L11: nothing to change (H on N1, metal at N3)
        result = self.run_rules(with_ion(residue("IMD"), "IMD:N3", "ZN", 2, 2.03),
                                {"IMD:N1": 0, "IMD:N3": 0})
        self.assertCharges(result, IMD_N1=0, IMD_N3=0)
        self.assertEqual(self.rules_at(result, "IMD:N3"), ["L11"])

    def test_rings_without_an_nh_position_are_left_alone(self):
        # L11: 1-methylimidazole (substituted N1) and a 4H-imidazole (two C=N,
        # sp3 C4) have no N-H when neutral; no hydrogen is added to the other N
        angles = np.radians(90 + 72 * np.arange(5))
        ring = 1.15 * np.stack([np.cos(angles), np.sin(angles), np.zeros(5)], axis=1)
        names = ["N1", "C2", "N3", "C4", "C5"]
        kekule = {"methyl": [BondType.SINGLE, BondType.DOUBLE, BondType.SINGLE,
                             BondType.DOUBLE, BondType.SINGLE],
                  "4H": [BondType.DOUBLE, BondType.SINGLE, BondType.DOUBLE,
                         BondType.SINGLE, BondType.SINGLE]}
        for kind, orders in kekule.items():
            specs = [(n, n[0], ring[k], 0) for k, n in enumerate(names)]
            bonds = [(k, (k + 1) % 5, orders[k]) for k in range(5)]
            if kind == "methyl":
                specs.append(("CM", "C", 2.6 * unit(ring[0]), 0))
                bonds.append((0, 5, BondType.SINGLE))
            atoms = custom(specs, bonds, "RNG")
            result = self.run_rules(with_ion(atoms, "RNG:N3", "ZN", 2, 2.03))
            self.assertContacts(result, "RNG:N3")
            self.assertEqual(self.rules_at(result, "RNG:N3"), ["L11"], kind)
            self.assertCharges(result, RNG_N1=0, RNG_N3=0)

    def test_bridging_imidazolate_ligand(self):
        # L12 as P2: both ring N bind d/p-block ions, no H on either N
        atoms = with_ion(residue("IMD"), "IMD:N1", "ZN", 2, 2.03)
        atoms = with_ion(atoms, "IMD:N3", "CU", 2, 2.0, res_id=902)
        for charges in ({}, {"IMD:N1": 0, "IMD:N3": 0}, {"IMD:N1": -1, "IMD:N3": 1}):
            result = self.run_rules(atoms, charges)
            self.assertCharges(result, IMD_N1=-1, IMD_N3=0)
            self.assertEqual(self.warned(result, "L12"), [])

    def test_imidazole_with_a_second_contact_to_an_s_block_ion(self):
        # L12 as P2: the Zn contact is the coordinating one, the H stays on
        # the N next to Na+ whatever the tautomer of the input (flagged once)
        atoms = with_ion(residue("IMD"), "IMD:N3", "ZN", 2, 2.03)
        atoms = with_ion(atoms, "IMD:N1", "NA", 1, 3.0, res_id=902)
        for charges in ({}, {"IMD:N1": 0, "IMD:N3": 0}, {"IMD:N1": -1, "IMD:N3": 1},
                        {"IMD:N1": -1, "IMD:N3": 0}):
            result = self.run_rules(atoms, charges)
            self.assertContacts(result, "IMD:N1", "IMD:N3")
            self.assertCharges(result, IMD_N1=0, IMD_N3=0)  # H on N1
            self.assertEqual(len(self.warned(result, "L12")), 1)


# ---------------------------------------------------------------------------
# Hydrogens (H1-H3)
# ---------------------------------------------------------------------------
class HydrogenTest(unittest.TestCase):
    def zinc_water(self):
        """Water with H1 pointing at a Zn2+ 2.1 A from O"""
        atoms = residue("HOH", chain="W", hydrogens=True)
        o, h1 = index(atoms, "HOH", "O"), index(atoms, "HOH", "H1")
        atoms = atoms + ion("ZN", atoms.coord[o] + 2.1 * unit(atoms.coord[h1] - atoms.coord[o]), 2)
        return atoms, o

    @staticmethod
    def geometry(atoms, o):
        h1, h2 = index(atoms, "HOH", "H1"), index(atoms, "HOH", "H2")
        v1, v2 = atoms.coord[h1] - atoms.coord[o], atoms.coord[h2] - atoms.coord[o]
        return (np.linalg.norm(v1), np.linalg.norm(v2),
                np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))))

    def test_partial_charges_of_metal(self):
        atoms, o = self.zinc_water()
        partial = metal_aware_partial_charges(atoms, atoms.charge)
        self.assertEqual(partial[-1], 2.0)
        self.assertLess(partial[o], 0.0)

    def test_water_hydrogen_is_turned_away(self):
        # H2 finds the H pointing at Zn; H1 rotates the rigid water
        atoms, o = self.zinc_water()
        pairs = find_metal_contacts(atoms, atoms.charge)
        (violation,) = check_metal_site_hydrogens(atoms, pairs)
        self.assertEqual(violation[:3], (atoms.array_length() - 1, o, index(atoms, "HOH", "H1")))
        self.assertLess(violation[3], 1.0)
        before = self.geometry(atoms, o)
        oriented, unconstrained = orient_metal_site_hydrogens(
            atoms, pairs, metal_aware_partial_charges(atoms, atoms.charge))
        self.assertEqual((oriented, unconstrained), (1, []))
        self.assertEqual(check_metal_site_hydrogens(atoms, pairs), [])
        self.assertTrue(np.allclose(self.geometry(atoms, o), before, atol=1e-3))

    def test_rotor_that_cannot_avoid_the_metal_is_reported(self):
        # metal on the C-O axis of methanol: M-O-H = 180 - C-O-H < 100 deg
        # for every rotation about C-O
        atoms = residue("MOH", hydrogens=True)
        o = index(atoms, "MOH", "O")
        atoms = atoms + ion("ZN", lone_pair(atoms, o, 2.04), 2)
        pairs = find_metal_contacts(atoms, atoms.charge)
        oriented, unconstrained = orient_metal_site_hydrogens(
            atoms, pairs, metal_aware_partial_charges(atoms, atoms.charge))
        self.assertEqual((oriented, unconstrained), (1, [o]))

    def secondary_amine(self, metal_at):
        """C-NH-C with tetrahedral N; Zn 2.1 A from N along direction ``metal_at``
        (2: where the H is, 3: where the lone pair is)"""
        d = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
        atoms = custom([("N", "N", (0, 0, 0), 0), ("C1", "C", 1.47 * d[0], 0),
                        ("C2", "C", 1.47 * d[1], 0), ("H", "H", 1.01 * d[2], 0)],
                       [(0, 1, BondType.SINGLE), (0, 2, BondType.SINGLE),
                        (0, 3, BondType.SINGLE)], "AMN")
        return atoms + ion("ZN", 2.1 * d[metal_at], 2), 1.01 * d

    def test_secondary_amine_hydrogen_takes_the_other_position(self):
        # H1: the H at the place of the lone pair is mirrored in the C-N-C plane
        atoms, positions = self.secondary_amine(metal_at=2)
        pairs = find_metal_contacts(atoms, atoms.charge)
        self.assertEqual(len(check_metal_site_hydrogens(atoms, pairs)), 1)
        oriented, unconstrained = orient_metal_site_hydrogens(
            atoms, pairs, metal_aware_partial_charges(atoms, atoms.charge))
        self.assertEqual((oriented, unconstrained), (1, []))
        self.assertTrue(np.allclose(atoms.coord[3], positions[3], atol=1e-4))
        self.assertEqual(check_metal_site_hydrogens(atoms, pairs), [])

    def test_secondary_amine_hydrogen_away_from_the_metal_stays(self):
        atoms, positions = self.secondary_amine(metal_at=3)
        pairs = find_metal_contacts(atoms, atoms.charge)
        orient_metal_site_hydrogens(
            atoms, pairs, metal_aware_partial_charges(atoms, atoms.charge))
        self.assertTrue(np.allclose(atoms.coord[3], positions[2], atol=1e-4))

    def test_no_fragments_without_changed_atoms(self):
        # H3
        atoms, _ = self.zinc_water()
        self.assertIsNone(extended_fragment_library(atoms, np.zeros(atoms.array_length(), dtype=bool)))


# ---------------------------------------------------------------------------
# Data and registry
# ---------------------------------------------------------------------------
class DataTest(unittest.TestCase):
    def test_amide_deprotonating_metals(self):
        cases = {("CU", 2): True, ("CU", None): True, ("CU", 1): False, ("NI", 2): True,
                 ("NI", None): True, ("FE", 3): True, ("FE", 2): False, ("FE", None): False,
                 ("CO", 3): True, ("ZN", 2): False}
        for (element, oxidation), expected in cases.items():
            self.assertEqual(amide_deprotonating(element, oxidation), expected, (element, oxidation))

    def test_direction_threshold_below_accepted_chelates(self):
        # D3: the most asymmetric bidentate carboxylate D2 accepts is not rejected
        smallest = min(chelate_angle(d, d + DEFAULT_TOLERANCE)
                       for (_, donor), (d, _) in REFERENCE_DISTANCES.items()
                       if donor == DonorType.CARBOXYLATE)
        self.assertGreater(smallest, DEFAULT_MIN_ANGLE)

    def test_every_metal_has_a_reference_distance(self):
        # D5 fallback: covalent radii of every metal of D1
        self.assertEqual([e for e in METAL_CLASS if e not in COVALENT_RADII], [])

    def test_tables_are_consistent(self):
        self.assertEqual([k for k in AQUA_PKA1 if k[0] not in METAL_CLASS], [])
        self.assertEqual([g for g in DOCUMENTED_ANIONS if g not in GROUP_PKA], [])

    def test_rule_identifiers(self):
        for rule_id, rule in RULES.items():
            self.assertEqual(rule.id, rule_id)
            self.assertEqual(rule.category, rule_id[0])


if __name__ == "__main__":
    unittest.main()

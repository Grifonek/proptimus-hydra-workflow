"""
Covalent links in the hydrogen step (rules H1, H2).

Hydride picks hydrogens from element, formal charge and bond orders.

- :func:`prepare_partner_bonds` (H1) removes, before Hydride runs, the
  contacts of hetero residues that overlap the protein (rejected links of
  D1 marked ``overlap``) and sets the bond orders a covalent link requires
  (rules L1, L2, L5, P6 of core.py: the addition to a C=O, C=N, C#N, C=C or C#C
  bond of the partner with the double bonds of an aromatic ring it moves,
  the C=O double bond of an acyl group that kept the other oxygen of its
  carboxyl group, the C=N double bond of a Schiff base). The changes
  stay in the bond list and so in the written result. Everything else is
  encoded in the formal charges for the CCD bond orders (core.py), so the
  written bonds and charges agree.
- :func:`check_link_valences` (H2) compares, on the structure as it is
  written (hydrogens added, CCD double bonds of histidines restored), the
  formal charge of the atoms on both sides of every bond between a canonical
  amino acid and a hetero residue with their hydrogens and bond orders, and
  the hydrogens of aromatic ring carbons with those of their component.
"""

from __future__ import annotations

import numpy as np
from biotite.structure import BondType

from hydra_workflow.services.metal_protonation.core import (
    CANONICAL_AA,
    HYDROGEN_ELEMENTS,
    WATER_NAMES,
    Topology,
)
from hydra_workflow.services.metal_protonation.data import METAL_CLASS

from .core import (
    _AROMATIC_TYPES,
    RuleWarning,
    _carboxyl_group,
    _ccd_hydrogens,
    _residue_atoms,
    apply_bond_changes,
    find_links,
    partner_bond_changes,
    remove_overlap_links,
)
from .data import HIS_RING_N

__all__ = [
    "prepare_partner_bonds",
    "substituted_histidines_to_keep",
    "check_link_valences",
]

_ORDER = {
    BondType.ANY: 1, BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3,
    BondType.QUADRUPLE: 4, BondType.AROMATIC_SINGLE: 1, BondType.AROMATIC_DOUBLE: 2,
    BondType.AROMATIC_TRIPLE: 3, BondType.AROMATIC: 1, BondType.COORDINATION: 0,
}


def prepare_partner_bonds(atoms, ccd_path=None):
    """Prepare the bonds of the covalent links for Hydride (rule H1).

    ``atoms`` is the heavy-atom structure passed to Hydride (bonds changed in
    place, not restored): the contacts of hetero residues that overlap the
    protein are removed and the bond orders the covalent links require are
    set, in the order of the charge step (core.py). Returns the anchors, the
    bond changes and the removed contacts. ``ccd_path``: the pinned CCD file
    (the partner components, core.py; None: no component is known).
    """
    if atoms.bonds is None:
        return [], [], []
    anchors, rejected = find_links(atoms, ccd_path)
    removed = remove_overlap_links(atoms, rejected)
    changes = partner_bond_changes(atoms, anchors, ccd_path)
    apply_bond_changes(atoms, changes)
    return anchors, changes, removed


def substituted_histidines_to_keep(atoms, anchors) -> set[tuple[str, int, str]]:
    """Residue keys of the His whose anchored ND1 carries the neutral encoding
    ND1 +1 / NE2 -1 for the CCD bond orders (core.py): the His tautomer step
    leaves their charges and bonds as they are."""
    keep = set()
    charges = np.rint(np.asarray(atoms.charge, dtype=float)).astype(int)
    anchored = {a.atom for a in anchors}
    for anchor in anchors:
        i = anchor.atom
        if str(atoms.res_name[i]) != "HIS" or str(atoms.atom_name[i]) != "ND1":
            continue
        names = _residue_atoms(atoms, i)
        ne2 = names.get("NE2")
        if ne2 is None or ne2 in anchored:
            continue
        if (charges[i], charges[ne2]) == (1, -1):
            keep.add((str(atoms.chain_id[i]), int(atoms.res_id[i]), str(atoms.ins_code[i])))
    return keep


def _implied_charge(element, n_h, bond_orders):
    """Formal charge implied by hydrogens and bond orders, None if not checked."""
    total = n_h + bond_orders
    if element == "C":
        return total - 4
    if element == "N":
        return total - 3
    if element == "O":
        return total - 2
    if element in ("S", "SE"):
        return None if total > 3 else total - 2  # sulfoxide, sulfone: not checked
    if element == "B":
        return 3 - total
    if element in ("F", "CL", "BR", "I"):
        return total - 1
    return None


def check_link_valences(atoms, ccd_path=None) -> list[RuleWarning]:
    """Atoms at protein-hetero bonds whose charge disagrees with their
    hydrogens and bond orders (rule H2).

    ``atoms`` is the structure as written (hydrogens added, ``charge``
    annotation). Checked are both atoms of every bond (except coordination)
    between a heavy atom of a canonical amino acid and a heavy atom of a
    hetero residue that is neither water nor a metal, peptide bonds to caps
    and modified residues included, the heavy neighbours of the hetero atom
    and the other atoms of an anchored carboxyl group or imidazole ring.
    Expected charge = hydrogens + sum of bond orders - valence (C 4, N 3, O 2,
    S 2, halogens 1; boron 3 - bonds). A checked carbon with aromatic bonds
    that has more hydrogens than in the CCD definition of its component is
    reported as well: the valence is satisfied, but a ring carbon took a
    hydrogen in place of a bond (a double bond lowered by rule L1 or L2, a
    missing substituent). ``ccd_path``: the pinned CCD file (None: the
    hydrogens of the components are not known and not compared).
    """
    if atoms.bonds is None:
        return []
    elements = np.char.upper(atoms.element.astype(str))
    heavy = ~np.isin(elements, HYDROGEN_ELEMENTS)
    metal = np.isin(elements, list(METAL_CLASS))
    water = np.isin(atoms.res_name, list(WATER_NAMES))
    hetero = np.asarray(atoms.hetero, dtype=bool)
    protein = np.isin(atoms.res_name, list(CANONICAL_AA)) & ~hetero & heavy
    partner_ok = hetero & ~water & ~metal & heavy

    topo = Topology(atoms, atoms.bonds, metal)
    to_check: set[int] = set()
    for i, j, bond_type in atoms.bonds.as_array():
        if bond_type == BondType.COORDINATION:
            continue
        for a, b in ((int(i), int(j)), (int(j), int(i))):
            if not (protein[a] and partner_ok[b]):
                continue
            to_check.update((a, b))
            to_check.update(k for k, _ in topo.neighbors(b))
            if str(atoms.res_name[a]) == "HIS" and str(atoms.atom_name[a]) in HIS_RING_N:
                names = _residue_atoms(atoms, a)
                to_check.update(names[n] for n in HIS_RING_N if n in names)
            else:
                group = _carboxyl_group(atoms, a)
                if group is not None:
                    to_check.update(group)
    if not to_check:
        return []

    charges = np.rint(np.asarray(atoms.charge, dtype=float)).astype(int)
    warnings = []
    for i in sorted(to_check):
        if metal[i] or not heavy[i]:
            continue
        n_h = topo.n_explicit_h(i)
        bond_orders = sum(_ORDER[t] for _, t in topo.neighbors(i))
        expected = _implied_charge(elements[i], n_h, bond_orders)
        if expected is not None and expected != int(charges[i]):
            warnings.append(RuleWarning(
                "H2", int(i),
                f"formal charge {int(charges[i]):+d}, but {n_h} H and bond order sum "
                f"{bond_orders} imply {expected:+d}"))
            continue
        if elements[i] == "C" and any(t in _AROMATIC_TYPES for _, t in topo.neighbors(i)):
            ccd_h = _ccd_hydrogens(atoms, i, ccd_path)
            if ccd_h is not None and n_h > ccd_h:
                warnings.append(RuleWarning(
                    "H2", int(i),
                    f"{n_h} H on an aromatic ring carbon that has {ccd_h} in the CCD "
                    f"definition of {atoms.res_name[i]}"))
    return warnings

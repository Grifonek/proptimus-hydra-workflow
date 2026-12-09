"""Histidine tautomers for Hydride.

Hydride picks hydrogens from element, formal charge and bond orders, never from
the residue name. Every HIS gets the CCD bond orders (ND1=CE1), so a neutral His
with ND1 0 / NE2 0 always comes out as HIE. For an H on ND1 the double bond moves
to CE1=NE2 before Hydride runs and back afterwards, so the bond list stays CCD
(the mmCIF result writes the ring bonds as AROM, services/output_finalizer_cif_bonds.py).

The tautomer of each neutral His is stored as the source atom index of the ring N
that carries the H (for a His with a heavy-atom substituent on a ring N: that N,
which keeps single bonds while the other N gets the double bond and no H):
- formal_charges/histidine_tautomers.json: JSON list, hydride source atom order
  like formal_charges.npy; inherited and updated by manual recomputes.

A His bound to a metal gets its tautomer from the metal-site step before
(services/metal_services.py, rule P2): the coordinating N carries no H,
encoded in the charges as above (HID = ND1 +1 / NE2 -1, HIE = ND1 0 / NE2 0).
A neutral His with a covalently bound ND1 keeps ND1 +1 / NE2 -1 and the CCD
bonds from the covalent-anchor step (services/covalent_services.py).
"""

import json
from pathlib import Path

import numpy as np
from biotite.structure import BondType

HISTIDINE_TAUTOMERS_FILENAME = "histidine_tautomers.json"

HISTIDINE_RESIDUE_NAMES = frozenset({"HIS", "HID", "HIE", "HIP"})
RING_ATOM_NAMES = ("CG", "ND1", "CD2", "CE1", "NE2")
DOUBLE_BOND_TYPES = (BondType.DOUBLE, BondType.AROMATIC_DOUBLE)


def histidine_rings(atoms) -> list[dict[str, int]]:
    """Atom index of each ring atom name, per His residue with a complete ring"""

    rings: dict[tuple, dict[str, int]] = {}
    for index in np.flatnonzero(np.isin(atoms.res_name, list(HISTIDINE_RESIDUE_NAMES))):
        name = str(atoms.atom_name[index])
        if name in RING_ATOM_NAMES:
            rings.setdefault(_residue_key(atoms, index), {})[name] = int(index)
    return [ring for ring in rings.values() if len(ring) == len(RING_ATOM_NAMES)]


def _residue_key(atoms, index: int) -> tuple[str, int, str]:
    return (str(atoms.chain_id[index]), int(atoms.res_id[index]), str(atoms.ins_code[index]))


def substituted_ring_nitrogen(atoms, ring: dict[str, int]) -> str | None:
    """ND1 or NE2 if it has a heavy-atom neighbour outside the ring (it cannot take an H)"""

    ring_indices = set(ring.values())
    for name in ("ND1", "NE2"):
        neighbours, _ = atoms.bonds.get_bonds(ring[name])
        if any(
            int(neighbour) not in ring_indices and str(atoms.element[neighbour]) != "H"
            for neighbour in neighbours
        ):
            return name
    return None


def histidine_h_atom(atoms, charges, ring: dict[str, int], h_atoms) -> int | None:
    """Ring N carrying the H of a neutral His (the substituted N if there is one), else None.

    charges: formal charges in atoms order. h_atoms: ring N indices stored for the H;
    without one it is NE2 (HIE). The former HID encoding ND1 +1 / NE2 -1 means ND1.
    """

    nd1, ne2 = ring["ND1"], ring["NE2"]
    if (charges[nd1], charges[ne2]) == (1, -1):
        return nd1
    if (charges[nd1], charges[ne2]) != (0, 0):
        return None
    substituted = substituted_ring_nitrogen(atoms, ring)
    if substituted is not None:
        return ring[substituted]
    return nd1 if nd1 in h_atoms and ne2 not in h_atoms else ne2


def _bond_type(bonds, atom_i: int, atom_j: int) -> int | None:
    neighbours, bond_types = bonds.get_bonds(atom_i)
    matches = bond_types[neighbours == atom_j]
    return int(matches[0]) if len(matches) else None


def _swap_double_bond(atoms, ring: dict[str, int]) -> None:
    """Swap the bond types of ND1-CE1 and CE1-NE2 (add_bond updates an existing bond's type)"""

    bonds = atoms.bonds
    nd1_ce1 = _bond_type(bonds, ring["ND1"], ring["CE1"])
    ce1_ne2 = _bond_type(bonds, ring["CE1"], ring["NE2"])
    bonds.add_bond(ring["ND1"], ring["CE1"], ce1_ne2)
    bonds.add_bond(ring["CE1"], ring["NE2"], nd1_ce1)


def prepare_histidines(
    atoms, h_atoms: set[int], keep: set[tuple[str, int, str]] | frozenset = frozenset()
) -> tuple[list[tuple], list[int]]:
    """Set charges and bond orders of the His rings of a heavy-atom AtomArray for Hydride.

    h_atoms: atom indices of the ring N that should carry the H of a neutral His (ND1 0,
    NE2 0), see histidine_h_atom. The former HID encoding ND1 +1 / NE2 -1 becomes
    ND1 0 / NE2 0 with the H on ND1. A cation keeps its +1 where it is and gets the
    double bond on that N. Changes atoms.charge and atoms.bonds in place.
    keep: residue keys (chain, number, insertion code) of His left as they are
    (a neutral His with a covalently bound ND1, encoded ND1 +1 / NE2 -1 for the
    CCD bond orders by the covalent-anchor rules).

    Returns the residue keys whose double bond moved (for restore_histidines) and
    the indices of the ring N carrying the H of each neutral His.
    """

    charges = atoms.charge
    swapped: list[tuple] = []
    result_h_atoms: list[int] = []
    for ring in histidine_rings(atoms):
        nd1, ne2 = ring["ND1"], ring["NE2"]
        h_atom = histidine_h_atom(atoms, charges, ring, h_atoms)
        if _residue_key(atoms, nd1) in keep:
            if h_atom is not None:
                result_h_atoms.append(h_atom)
            continue
        if (charges[nd1], charges[ne2]) == (1, -1):
            charges[nd1] = charges[ne2] = 0

        if h_atom is not None:
            result_h_atoms.append(h_atom)
        # the double bond goes to NE2 for an H on ND1, and for a +1 on NE2
        double_on_ne2 = h_atom == nd1 or (charges[nd1], charges[ne2]) == (0, 1)
        if (
            double_on_ne2
            and _bond_type(atoms.bonds, nd1, ring["CE1"]) in DOUBLE_BOND_TYPES
            and _bond_type(atoms.bonds, ring["CE1"], ne2) is not None
        ):
            _swap_double_bond(atoms, ring)
            swapped.append(_residue_key(atoms, nd1))
    return swapped, result_h_atoms


def restore_histidines(atoms, swapped: list[tuple]) -> None:
    """Move the double bonds changed by prepare_histidines back (atoms may now have hydrogens)"""

    swapped_keys = set(swapped)
    for ring in histidine_rings(atoms):
        if _residue_key(atoms, ring["ND1"]) in swapped_keys:
            _swap_double_bond(atoms, ring)


def write_histidine_tautomers(path: str | Path, h_atoms: list[int]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(sorted(int(index) for index in h_atoms), file)


def parse_histidine_tautomers(data: str | bytes) -> set[int]:
    """Ring N indices of a histidine_tautomers.json content; empty when invalid"""

    try:
        payload = json.loads(data)
    except ValueError:
        return set()
    if not isinstance(payload, list) or not all(
        isinstance(index, int) and not isinstance(index, bool) for index in payload
    ):
        return set()
    return set(payload)


def load_histidine_tautomers(path: str | Path) -> set[int]:
    """Ring N indices of a histidine_tautomers.json; empty when the file is missing or invalid"""

    try:
        return parse_histidine_tautomers(Path(path).read_bytes())
    except OSError:
        return set()

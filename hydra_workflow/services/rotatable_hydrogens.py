"""Carboxyl H and H in short contacts of heavy atoms (issue #33).

Runs after the Hydride relax of polar_hydrogens.relax_polar_network, before the waters are
oriented. Only the single H of an OH/SH group whose O/S has one heavy neighbour (rotatable about
that bond) moves, its bond length and angle kept; heavy atoms never move. Energies are Hydride's
own potential (water_orientation._Potential, every atom within CUTOFF + 1.5 A of the parent except
the H and its parent, which Hydride leaves out as the bonded atom).

1. place_carboxyl_hydrogens: the H of a protonated carboxyl of an amino acid (ASH, GLH,
   C-terminal COOH) not taken from the MoleculeKit H-bond network is set in the plane of the group,
   syn (dihedral O=C-O-H 0 degrees) or anti (180 degrees), whichever has the lower energy (syn on
   a tie).
2. clear_short_contacts: a rotatable H closer than SHORT_H_HEAVY to a heavy atom or SHORT_H_H to
   an H (thresholds of test_structures/check_invariants.py; bonded and 1-3 pairs and metals
   excluded) is turned about its bond, in ROTATION_STEP steps, to the lowest-energy position
   free of such contacts (a carboxyl H first tries the two positions in the plane); it stays
   where it is when there is none.
3. short_heavy_contacts: the H...heavy contacts left, for the WARNING of relax_polar_network
   (riding H of input heavy atoms that are already too close cannot move).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.metal_protonation.data import METAL_CLASS
from hydra_workflow.services.residue_names import standard_residue_name
from hydra_workflow.services.water_orientation import CUTOFF, _Potential

SHORT_H_HEAVY = 1.3  # Angstrom, H...heavy (clash_h of check_invariants.py)
SHORT_H_H = 1.0  # Angstrom, H...H (clash_h of check_invariants.py)
ROTATION_STEP = np.deg2rad(10.0)  # Hydride's angle increment

AMINO_ACIDS = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})


class _Topology:
    """Elements, covalent neighbours (metals left out) and rotatable H of atoms."""

    def __init__(self, atoms: Any, parents: np.ndarray) -> None:
        self.elements = np.char.upper(np.char.strip(np.asarray(atoms.element).astype(str)))
        self.is_h = np.isin(self.elements, ["H", "D"])
        self.is_metal = np.isin(self.elements, list(METAL_CLASS))
        self.parents = parents
        self.neighbours: list[set[int]] = [set() for _ in range(len(self.elements))]
        if atoms.bonds is not None:
            for i, j, _ in atoms.bonds.as_array():
                if self.is_metal[i] or self.is_metal[j]:
                    continue
                self.neighbours[int(i)].add(int(j))
                self.neighbours[int(j)].add(int(i))

    def rotor(self, h: int) -> tuple[int, int] | None:
        """(parent, heavy neighbour of the parent) of a rotatable OH/SH H, else None."""

        parent = int(self.parents[h])
        if parent < 0 or self.elements[parent] not in ("O", "S"):
            return None
        heavy = [k for k in self.neighbours[parent] if not self.is_h[k]]
        hydrogens = [k for k in self.neighbours[parent] if self.is_h[k]]
        if len(heavy) != 1 or hydrogens != [h]:
            return None
        return parent, heavy[0]

    def excluded(self, h: int) -> set[int]:
        """Atoms that never count as a contact of h: itself, bonded and 1-3 atoms."""

        parent = int(self.parents[h])
        if parent < 0:
            return {h}
        return {h, parent, *self.neighbours[parent]}


def _contact_free(position: np.ndarray, excluded: set[int], coords: np.ndarray, tree: cKDTree,
                  topology: _Topology) -> bool:
    for k in tree.query_ball_point(position, SHORT_H_HEAVY):
        if k in excluded or topology.is_metal[k]:
            continue
        limit = SHORT_H_H if topology.is_h[k] else SHORT_H_HEAVY
        if np.linalg.norm(coords[k] - position) < limit:
            return False
    return True


def _neighbours(parent: int, h: int, coords: np.ndarray, tree: cKDTree, potential: _Potential) -> np.ndarray:
    found = tree.query_ball_point(coords[parent], CUTOFF + 1.5)
    return np.array(sorted(k for k in found if k not in (h, parent) and potential.known[k]), dtype=int)


def _rotations(coords: np.ndarray, h: int, parent: int, anchor: int, angles: np.ndarray) -> np.ndarray:
    """Positions of h turned by angles about the anchor-parent bond (Rodrigues)."""

    axis = coords[parent] - coords[anchor]
    axis /= np.linalg.norm(axis)
    vector = coords[h] - coords[parent]
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    rotated = (
        vector * cos
        + np.cross(axis, vector) * sin
        + axis * np.dot(axis, vector) * (1.0 - cos)
    )
    return coords[parent] + rotated


def _carboxyl_partner(topology: _Topology, parent: int, carbon: int) -> int | None:
    """The other O of a carboxyl carbon (no H on it), else None."""

    if topology.elements[carbon] != "C":
        return None
    others = [
        k for k in topology.neighbours[carbon]
        if k != parent and topology.elements[k] == "O"
        and not any(topology.is_h[n] for n in topology.neighbours[k])
    ]
    return others[0] if len(others) == 1 else None


def _planar_positions(coords: np.ndarray, h: int, parent: int, carbon: int, partner: int) -> np.ndarray:
    """Syn and anti positions of h (its bond length and C-O-H angle kept)."""

    o, c = coords[parent], coords[carbon]
    length = float(np.linalg.norm(coords[h] - o))
    to_c = (c - o) / np.linalg.norm(c - o)
    to_h = (coords[h] - o) / length
    angle = float(np.arccos(np.clip(np.dot(to_c, to_h), -1.0, 1.0)))  # C-O-H
    side = coords[partner] - c
    side -= np.dot(side, to_c) * to_c
    side /= np.linalg.norm(side)
    return np.array([
        o + length * (np.cos(angle) * to_c + np.sin(angle) * sign * side) for sign in (1.0, -1.0)
    ])


def place_carboxyl_hydrogens(atoms: Any, partial: np.ndarray, parents: np.ndarray,
                             kept_hydrogens: np.ndarray | list[int]) -> int:
    """Set the H of protonated amino-acid carboxyls syn or anti in the plane, in place.

    kept_hydrogens (the H transferred from MoleculeKit) are not moved. Returns the count set.
    """

    topology = _Topology(atoms, parents)
    kept = set(np.asarray(kept_hydrogens, dtype=int).tolist())
    coords = np.asarray(atoms.coord, dtype=float)
    potential = _Potential(topology.elements, partial)
    tree = cKDTree(coords)
    placed = anti = 0
    for h in np.flatnonzero(topology.is_h):
        h = int(h)
        if h in kept:
            continue
        rotor = topology.rotor(h)
        if rotor is None or topology.elements[rotor[0]] != "O":
            continue
        parent, carbon = rotor
        if standard_residue_name(str(atoms.res_name[parent])) not in AMINO_ACIDS:
            continue
        partner = _carboxyl_partner(topology, parent, carbon)
        if partner is None:
            continue
        candidates = _planar_positions(coords, h, parent, carbon, partner)
        if not np.all(np.isfinite(candidates)):
            continue
        energies = potential.energy(
            candidates, potential.charge[h], _neighbours(parent, h, coords, tree, potential), coords
        )
        best = 1 if energies[1] < energies[0] else 0
        coords[h] = candidates[best]
        placed += 1
        anti += best
    if placed:
        atoms.coord = coords.astype(atoms.coord.dtype)
    logger.add("Carboxyl hydrogens set in the plane", carboxyl_count=placed, anti_count=anti)
    return placed


def clear_short_contacts(atoms: Any, partial: np.ndarray, parents: np.ndarray,
                         frozen_parents: np.ndarray | list[int]) -> int:
    """Turn rotatable H out of contacts under SHORT_H_HEAVY / SHORT_H_H, in place.

    frozen_parents (metal donors) keep their H. Returns the count of H moved.
    """

    topology = _Topology(atoms, parents)
    frozen = set(np.asarray(frozen_parents, dtype=int).tolist())
    coords = np.asarray(atoms.coord, dtype=float)
    tree = cKDTree(coords)
    potential: _Potential | None = None
    angles = ROTATION_STEP * np.arange(1, int(round(2 * np.pi / ROTATION_STEP)))
    moved = stuck = 0
    for h in np.flatnonzero(topology.is_h):
        h = int(h)
        rotor = topology.rotor(h)
        if rotor is None or rotor[0] in frozen:
            continue
        excluded = topology.excluded(h)
        if _contact_free(coords[h], excluded, coords, tree, topology):
            continue
        parent, anchor = rotor
        free: list[int] = []
        partner = _carboxyl_partner(topology, parent, anchor) if topology.elements[parent] == "O" else None
        if partner is not None:
            candidates = _planar_positions(coords, h, parent, anchor, partner)
            free = [k for k, position in enumerate(candidates)
                    if np.all(np.isfinite(position)) and _contact_free(position, excluded, coords, tree, topology)]
        if not free:
            candidates = _rotations(coords, h, parent, anchor, angles)
            free = [k for k, position in enumerate(candidates)
                    if _contact_free(position, excluded, coords, tree, topology)]
        if not free:
            stuck += 1
            continue
        if potential is None:
            potential = _Potential(topology.elements, partial)
        energies = potential.energy(
            candidates[free], potential.charge[h], _neighbours(parent, h, coords, tree, potential), coords
        )
        coords[h] = candidates[free[int(np.argmin(energies))]]
        tree = cKDTree(coords)  # later contacts see the moved H
        moved += 1
    if moved:
        atoms.coord = coords.astype(atoms.coord.dtype)
    logger.add("Rotatable hydrogens turned out of short contacts", moved_count=moved, unresolved_count=stuck)
    return moved


def short_heavy_contacts(atoms: Any, parents: np.ndarray) -> list[tuple[int, int, float]]:
    """(H, heavy atom, distance) closer than SHORT_H_HEAVY; bonded, 1-3 and metal pairs excluded."""

    topology = _Topology(atoms, parents)
    coords = np.asarray(atoms.coord, dtype=float)
    heavy = np.flatnonzero(~topology.is_h & ~topology.is_metal)
    hydrogens = np.flatnonzero(topology.is_h)
    if len(heavy) == 0 or len(hydrogens) == 0:
        return []
    contacts = []
    found = cKDTree(coords[heavy]).query_ball_point(coords[hydrogens], SHORT_H_HEAVY)
    for h, near in zip(hydrogens, found):
        excluded = topology.excluded(int(h))
        for k in sorted(near):
            x = int(heavy[k])
            if x in excluded:
                continue
            distance = float(np.linalg.norm(coords[h] - coords[x]))
            if distance < SHORT_H_HEAVY:
                contacts.append((int(h), x, distance))
    return contacts

"""Orientation of the water hydrogens (issue #32).

Hydride's relax rotates H only about terminal heavy-atom bonds, so it never moves a water H:
without this step the water H stay where MoleculeKit (pdb2pqr) or Hydride put them, which in
crystal structures often points them onto a neighbouring water H or a close O.

Every water (one O, two H, no bond to another heavy atom, O not a metal-bound donor) is turned
as a rigid body about its O, its O-H lengths and H-O-H angle kept, to the orientation of the
lowest energy in Hydride's own potential (Coulomb with the given partial charges plus the UFF
Lennard-Jones term, H-bond radii shortened by Hydride's factor, CUTOFF as Hydride's force
cutoff). Candidate orientations: pairs of directions of a fixed Fibonacci grid whose angle is
within PAIR_ANGLE_TOLERANCE of the water's own angle; the best PAIR_CANDIDATES pairs by their
grid energies (float32, only for ranking) are rebuilt with the exact geometry and scored again
in float64. A water moves only when the exact energy drops by more than MIN_GAIN. Waters are
visited in index order, in sweeps, until no water moves (at most MAX_SWEEPS); a water is
visited again only when a water within REVISIT_DISTANCE moved. Heavy atoms never move.
Deterministic.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from hydra_workflow.services.logger_services import logger

CUTOFF = 10.0  # Angstrom, Hydride's force cutoff
DIRECTION_COUNT = 1500  # Fibonacci grid on the unit sphere, about 5 degrees apart
PAIR_ANGLE_TOLERANCE = np.deg2rad(4.0)
PAIR_CANDIDATES = 20  # best grid pairs rebuilt and scored exactly
MIN_GAIN = 0.01  # kcal/mol
MAX_SWEEPS = 20
REVISIT_DISTANCE = CUTOFF + 2.5  # Angstrom, O...O of waters visited again after a move

# Hydride (hydride/relax.pyx): UFF radii and well depths, Coulomb constant, H-bond factor
COULOMB = 332.0673
HBOND_ELEMENTS = frozenset({"N", "O", "F", "S", "CL"})
HBOND_FACTOR = 0.79
NB_VALUES = {
    "H": (2.886, 0.044), "HE": (2.362, 0.056), "LI": (2.451, 0.025), "BE": (2.745, 0.085),
    "B": (4.083, 0.180), "C": (3.851, 0.105), "N": (3.660, 0.069), "O": (3.500, 0.060),
    "F": (3.364, 0.050), "NE": (3.243, 0.042), "NA": (2.983, 0.030), "MG": (3.021, 0.111),
    "AL": (4.499, 0.505), "SI": (4.295, 0.402), "P": (4.147, 0.305), "S": (4.035, 0.274),
    "CL": (3.947, 0.227), "AR": (3.868, 0.185), "K": (3.812, 0.035), "CA": (3.399, 0.238),
    "SC": (3.295, 0.019), "TI": (3.175, 0.017), "V": (3.144, 0.016), "CR": (3.023, 0.015),
    "MN": (2.961, 0.013), "FE": (2.912, 0.013), "CO": (2.872, 0.014), "NI": (2.834, 0.015),
    "CU": (3.495, 0.005), "ZN": (2.763, 0.124), "GA": (4.383, 0.415), "GE": (4.280, 0.379),
    "AS": (4.230, 0.309), "SE": (4.205, 0.291), "BR": (4.189, 0.251), "KR": (4.141, 0.220),
    "RB": (4.114, 0.040), "SR": (3.641, 0.235), "Y": (3.345, 0.072), "ZR": (3.124, 0.069),
    "NB": (3.165, 0.059), "MO": (3.052, 0.056), "TC": (2.998, 0.048), "RU": (2.963, 0.056),
    "RH": (2.929, 0.053), "PD": (2.899, 0.048), "AG": (3.148, 0.036), "CD": (2.848, 0.228),
    "IN": (4.463, 0.599), "SN": (4.392, 0.567), "SB": (4.420, 0.449), "TE": (4.470, 0.398),
    "I": (4.500, 0.339), "XE": (4.404, 0.332), "CS": (4.517, 0.045), "BA": (3.703, 0.364),
    "LA": (3.522, 0.017), "CE": (3.556, 0.013), "PR": (3.606, 0.010), "ND": (3.575, 0.010),
    "PM": (3.547, 0.009), "SM": (3.520, 0.008), "EU": (3.493, 0.008), "GD": (3.368, 0.009),
    "TB": (3.451, 0.007), "DY": (3.428, 0.007), "HO": (3.409, 0.007), "ER": (3.391, 0.007),
    "TM": (3.374, 0.006), "YB": (3.355, 0.228), "LU": (3.640, 0.041), "HF": (3.141, 0.072),
    "TA": (3.170, 0.081), "W": (3.069, 0.067), "RE": (2.954, 0.066), "OS": (3.120, 0.037),
    "IR": (2.840, 0.073), "PT": (2.754, 0.080), "AU": (3.293, 0.039), "HG": (2.705, 0.385),
    "TL": (4.347, 0.680), "PB": (4.297, 0.663), "BI": (4.370, 0.518), "PO": (4.709, 0.325),
    "AT": (4.750, 0.284), "RN": (4.765, 0.248), "FR": (4.900, 0.050), "RA": (3.677, 0.404),
    "AC": (3.478, 0.033), "TH": (3.396, 0.026), "PA": (3.424, 0.022), "U": (3.395, 0.022),
    "NP": (3.424, 0.019), "PU": (3.424, 0.016), "AM": (3.381, 0.014), "CM": (3.326, 0.013),
    "BK": (3.339, 0.013), "CF": (3.313, 0.013), "ES": (3.299, 0.012), "FM": (3.286, 0.012),
    "MD": (3.274, 0.011), "NO": (3.248, 0.011), "LW": (3.236, 0.011),
}


def _fibonacci_directions(count: int) -> np.ndarray:
    index = np.arange(count, dtype=float) + 0.5
    z = 1.0 - 2.0 * index / count
    radius = np.sqrt(1.0 - z * z)
    phi = index * np.pi * (3.0 - np.sqrt(5.0))
    return np.column_stack((radius * np.cos(phi), radius * np.sin(phi), z))


_DIRECTIONS = _fibonacci_directions(DIRECTION_COUNT)
_PAIR_CACHE: dict[float, np.ndarray] = {}


def _direction_pairs(angle: float) -> np.ndarray:
    """Ordered index pairs of _DIRECTIONS whose angle is within the tolerance of angle."""

    key = round(float(angle), 2)  # about 0.6 degree, well inside the tolerance
    pairs = _PAIR_CACHE.get(key)
    if pairs is None:
        cosines = _DIRECTIONS @ _DIRECTIONS.T
        low, high = np.cos(key + PAIR_ANGLE_TOLERANCE), np.cos(key - PAIR_ANGLE_TOLERANCE)
        pairs = np.argwhere((cosines >= low) & (cosines <= high)).astype(np.int32)
        _PAIR_CACHE[key] = pairs
    return pairs


def _water_geometry(oxygen: np.ndarray, d1: np.ndarray, d2: np.ndarray, lengths: np.ndarray,
                    angle: float) -> np.ndarray:
    """H positions (k, 2, 3) with the water's own lengths and angle, closest to the direction
    pairs d1, d2 (k, 3)."""

    bisector = d1 + d2
    bisector /= np.linalg.norm(bisector, axis=1)[:, None]
    spread = d1 - d2
    spread -= (spread * bisector).sum(axis=1)[:, None] * bisector
    spread /= np.linalg.norm(spread, axis=1)[:, None]
    half = angle / 2.0
    return np.stack((
        oxygen + lengths[0] * (np.cos(half) * bisector + np.sin(half) * spread),
        oxygen + lengths[1] * (np.cos(half) * bisector - np.sin(half) * spread),
    ), axis=1)


class _Potential:
    """Hydride's pair energy of one H (charge q, bonded to an H-bond element) with atoms."""

    def __init__(self, elements: np.ndarray, partial: np.ndarray) -> None:
        values = np.array([NB_VALUES.get(e, (np.nan, np.nan)) for e in elements], dtype=float)
        self.known = np.isfinite(values[:, 0])
        h_radius, h_scale = NB_VALUES["H"]
        factor = np.where(np.isin(elements, list(HBOND_ELEMENTS)), HBOND_FACTOR, 1.0)
        r_6 = (factor * 0.5 * (h_radius + values[:, 0])) ** 6
        self.r_6 = np.nan_to_num(r_6)
        self.r_12 = self.r_6 ** 2
        self.eps = np.nan_to_num(np.sqrt(h_scale * values[:, 1]))
        self.charge = np.nan_to_num(np.asarray(partial, dtype=float))

    def energy(self, positions: np.ndarray, charge: float, neighbours: np.ndarray,
               coords: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
        """Energy of an H of the given charge at each of positions (n, 3) with neighbours.

        dtype float32 serves the grid stage, which only ranks candidates.
        """

        if len(neighbours) == 0:
            return np.zeros(len(positions), dtype=dtype)
        others = coords[neighbours]
        # squared distances as |p|^2 + |q|^2 - 2 p.q, relative to the first neighbour for precision
        origin = others[0]
        p, q = (positions - origin).astype(dtype), (others - origin).astype(dtype)
        squared = np.maximum(
            (p * p).sum(axis=1)[:, None] + (q * q).sum(axis=1)[None, :] - 2.0 * (p @ q.T),
            dtype(0.01),  # 0.1 A; keeps the float32 r^-12 finite
        )
        inverse_2 = 1.0 / squared
        inverse_6 = inverse_2 * inverse_2 * inverse_2
        return (
            np.sqrt(inverse_2) @ (COULOMB * charge * self.charge[neighbours]).astype(dtype)
            + (inverse_6 * inverse_6) @ (self.eps[neighbours] * self.r_12[neighbours]).astype(dtype)
            - inverse_6 @ (2.0 * self.eps[neighbours] * self.r_6[neighbours]).astype(dtype)
        )


def orient_waters(atoms: Any, partial: np.ndarray, water_mask: np.ndarray, parents: np.ndarray,
                  frozen_parents: np.ndarray | list[int]) -> int:
    """Turn every free water to its lowest-energy orientation, in place; return the moved count.

    water_mask: atoms of water residues. parents: bonded heavy atom of every H
    (polar_hydrogens.hydrogen_parents). frozen_parents: O that keep their H (metal donors).
    """

    elements = np.char.upper(np.char.strip(np.asarray(atoms.element).astype(str)))
    frozen = set(np.asarray(frozen_parents, dtype=int).tolist())
    heavy_bonds: dict[int, int] = {}
    if atoms.bonds is not None:
        for i, j, _ in atoms.bonds.as_array():
            if elements[i] not in ("H", "D") and elements[j] not in ("H", "D"):
                heavy_bonds[int(i)] = heavy_bonds.get(int(i), 0) + 1
                heavy_bonds[int(j)] = heavy_bonds.get(int(j), 0) + 1

    hydrogens_of: dict[int, list[int]] = {}
    for h in np.flatnonzero(parents >= 0):
        hydrogens_of.setdefault(int(parents[h]), []).append(int(h))
    waters: list[tuple[int, list[int]]] = []
    for oxygen in np.flatnonzero(water_mask & (elements == "O")):
        oxygen = int(oxygen)
        hydrogens = sorted(hydrogens_of.get(oxygen, []))
        if len(hydrogens) != 2 or oxygen in frozen or heavy_bonds.get(oxygen, 0):
            continue
        waters.append((oxygen, hydrogens))
    if not waters:
        return 0

    coords = np.asarray(atoms.coord, dtype=float)
    potential = _Potential(elements, partial)
    tree = cKDTree(coords)
    oxygens = np.array([oxygen for oxygen, _ in waters])
    # the H of the oriented waters move; every other neighbour stays where it is
    mobile = np.zeros(len(coords), dtype=bool)
    mobile[[h for _, hydrogens in waters for h in hydrogens]] = True
    neighbours = []
    for (oxygen, hydrogens), found in zip(
        waters, tree.query_ball_point(coords[oxygens], CUTOFF + 1.5)
    ):
        own = {oxygen, *hydrogens}
        neighbours.append(np.array(
            sorted(i for i in found if i not in own and potential.known[i]), dtype=int
        ))
    # waters whose H are neighbours of each other: visited again when one of them moves
    water_tree = cKDTree(coords[oxygens])
    close_waters = water_tree.query_ball_point(coords[oxygens], REVISIT_DISTANCE)

    static_grids: dict[int, np.ndarray] = {}
    moved: set[int] = set()
    pending = set(range(len(waters)))
    for _ in range(MAX_SWEEPS):
        if not pending:
            break
        moved_now: list[int] = []
        for w in sorted(pending):
            oxygen, hydrogens = waters[w]
            if _orient_one(coords, oxygen, hydrogens, neighbours[w], mobile, potential, static_grids, w):
                moved_now.append(w)
        pending = {k for w in moved_now for k in close_waters[w]}
        moved.update(moved_now)

    atoms.coord = coords.astype(atoms.coord.dtype)
    logger.add("Water hydrogens oriented", water_count=len(waters), moved_water_count=len(moved))
    return len(moved)


def _orient_one(coords: np.ndarray, oxygen: int, hydrogens: list[int], neighbours: np.ndarray,
                mobile: np.ndarray, potential: _Potential, static_grids: dict[int, np.ndarray],
                key: int) -> bool:
    """Set the lowest-energy orientation of one water in coords; True when it moved.

    static_grids caches, per water (key), the grid energies of its H with the neighbours
    that never move; only the part of the other water H is computed again on a revisit.
    """

    o = coords[oxygen]
    current = coords[hydrogens]
    vectors = current - o
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.all(lengths > 0.1):
        return False
    angle = float(np.arccos(np.clip(np.dot(vectors[0], vectors[1]) / (lengths[0] * lengths[1]), -1.0, 1.0)))
    if not 0.1 < angle < np.pi - 0.1:
        return False
    charges = potential.charge[hydrogens]
    # both H alike (the usual case): one grid serves both
    alike = charges[0] == charges[1] and lengths[0] == lengths[1]

    def grids(atoms_subset: np.ndarray) -> np.ndarray:
        first = potential.energy(
            o + lengths[0] * _DIRECTIONS, charges[0], atoms_subset, coords, np.float32
        )
        if alike:
            return np.stack((first, first))
        return np.stack((first, potential.energy(
            o + lengths[1] * _DIRECTIONS, charges[1], atoms_subset, coords, np.float32
        )))

    static = static_grids.get(key)
    if static is None:
        static = grids(neighbours[~mobile[neighbours]])
        static_grids[key] = static
    grid = static + grids(neighbours[mobile[neighbours]])

    pairs = _direction_pairs(angle)
    pair_energy = grid[0][pairs[:, 0]] + grid[1][pairs[:, 1]]
    count = min(PAIR_CANDIDATES, len(pair_energy))
    best = np.argpartition(pair_energy, count - 1)[:count]
    best = best[np.lexsort((best, pair_energy[best]))]  # by energy, then index: deterministic

    # exact energies of the current orientation (first) and of the rebuilt candidates
    candidates = np.concatenate((current[None], _water_geometry(
        o, _DIRECTIONS[pairs[best, 0]], _DIRECTIONS[pairs[best, 1]], lengths, angle
    )))
    energies = (
        potential.energy(candidates[:, 0], charges[0], neighbours, coords)
        + potential.energy(candidates[:, 1], charges[1], neighbours, coords)
    )
    best_k = 0
    for k in range(1, len(candidates)):
        if energies[k] < energies[best_k] - MIN_GAIN:
            best_k = k
    if best_k == 0:
        return False
    coords[hydrogens] = candidates[best_k]
    return True

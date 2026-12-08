"""Relaxation of side-chain atoms added by PDBFixer (issue #30).

PDBFixer places missing heavy atoms from its templates and minimises them with a
soft force field that knows neither the crystal's symmetry copies nor good
internal geometry, so an added side chain can overlap its environment or come out
distorted (e.g. 1T69 GLU 106 OE2 1.46 A from GLN 84 O, 3U5S LYS 90 NZ on a
symmetry copy). Afterwards, for every standard amino acid with added atoms:

1. The added atoms are scored against their environment: every other heavy atom
   of the structure and of its symmetry copies (cell and space group of the input,
   gemmi), and the residue's own atoms more than three bonds away.
2. A residue whose added atoms overlap an atom (``TRIGGER_OVERLAP``) or deviate
   from the ideal template geometry at their own side-chain torsions
   (``TRIGGER_DEVIATION``) is rebuilt: the added atoms get the template's bond
   lengths and angles, attached to the experimental atoms, and every side-chain
   torsion (chi) that moves added atoms only is tried at standard rotamer values.
   The conformation with the least overlap wins; ties go to the one closest to
   PDBFixer's placement. The rebuild is kept only if it overlaps less or the
   placement was distorted.

Only added atoms move; experimental atoms keep their coordinates. Residues are
handled in topology order, two passes, so the result is deterministic. Hydrogens
are not considered; they are placed later on the final heavy atoms.
"""

from dataclasses import dataclass
from itertools import product
from typing import Any

import gemmi
import numpy as np
from openmm import Vec3, unit
from scipy.spatial import cKDTree

# Side-chain torsions of the standard amino acids: (a, b, c, d, kind); a rotation
# about b-c moves d and everything beyond it. kind "sp3": staggered rotamers,
# "sp2": a rotation onto a planar group, tried on a 30 degree grid.
CHI1 = ("N", "CA", "CB")
SIDE_CHAIN_TORSIONS: dict[str, tuple[tuple[str, str, str, str, str], ...]] = {
    "ARG": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD", "sp3"),
            ("CB", "CG", "CD", "NE", "sp3"), ("CG", "CD", "NE", "CZ", "sp2")),
    "ASN": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "OD1", "sp2")),
    "ASP": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "OD1", "sp2")),
    "CYS": ((*CHI1, "SG", "sp3"),),
    "GLN": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD", "sp3"),
            ("CB", "CG", "CD", "OE1", "sp2")),
    "GLU": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD", "sp3"),
            ("CB", "CG", "CD", "OE1", "sp2")),
    "HIS": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "ND1", "sp2")),
    "ILE": ((*CHI1, "CG1", "sp3"), ("CA", "CB", "CG1", "CD1", "sp3")),
    "LEU": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD1", "sp3")),
    "LYS": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD", "sp3"),
            ("CB", "CG", "CD", "CE", "sp3"), ("CG", "CD", "CE", "NZ", "sp3")),
    "MET": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "SD", "sp3"),
            ("CB", "CG", "SD", "CE", "sp3")),
    "PHE": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD1", "sp2")),
    "PRO": (),
    "SER": ((*CHI1, "OG", "sp3"),),
    "THR": ((*CHI1, "OG1", "sp3"),),
    "TRP": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD1", "sp2")),
    "TYR": ((*CHI1, "CG", "sp3"), ("CA", "CB", "CG", "CD1", "sp2")),
    "VAL": ((*CHI1, "CG1", "sp3"),),
    "ALA": (),
    "GLY": (),
}
SP3_TORSIONS = tuple(
    float(base + offset) for base in (60, 180, 300) for offset in (-15, 0, 15))
SP2_TORSIONS = tuple(float(angle) for angle in range(0, 360, 30))

# Shortest contact (A) without penalty: polar N/O pairs may form hydrogen bonds,
# metals coordinate, everything else needs van der Waals contact.
POLAR_CONTACT = 2.6
METAL_CONTACT = 1.9
OTHER_CONTACT = 3.0
POLAR_ELEMENTS = frozenset({"N", "O"})
NONMETALS = frozenset({"H", "D", "C", "N", "O", "S", "SE", "P", "F", "CL", "BR", "I", "B", "SI"})
# a residue is rebuilt when an added atom comes closer than its contact minus this (A)
TRIGGER_OVERLAP = 0.4
# ... or deviates by more than this from the ideal geometry at its own torsions (A)
TRIGGER_DEVIATION = 0.25
# environment searched around a residue's CA (A): longest side chain + contact
REACH = 8.0 + OTHER_CONTACT
PASSES = 2


@dataclass
class RelaxedResidue:
    residue: Any
    atom_names: list[str]
    overlap_before: float
    overlap_after: float
    deviation_before: float


def _dihedral(a, b, c, d) -> np.ndarray:
    """Dihedral angle(s) in degrees; arguments are (..., 3) arrays."""
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
    w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1, v) * w, axis=-1)
    return np.degrees(np.arctan2(y, x))


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(
        np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))))


def _place(a, b, c, bond: float, angle: float, torsion) -> np.ndarray:
    """Position(s) of d with |c-d| = bond, angle b-c-d and dihedral a-b-c-d (degrees);
    a, b, c are (n, 3) arrays, torsion a scalar or (n,) array."""
    angle, torsion = np.radians(angle), np.radians(torsion)
    bc = c - b
    bc /= np.linalg.norm(bc, axis=-1, keepdims=True)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    m = np.cross(n, bc)
    return (c - bond * np.cos(angle) * bc
            + (bond * np.sin(angle) * np.cos(torsion))[..., None] * m
            + (bond * np.sin(angle) * np.sin(torsion))[..., None] * n)


def _contact(element1: str, element2: str) -> float:
    if element1 not in NONMETALS or element2 not in NONMETALS:
        return METAL_CONTACT
    if element1 in POLAR_ELEMENTS and element2 in POLAR_ELEMENTS:
        return POLAR_CONTACT
    return OTHER_CONTACT


def symmetry_transforms(cif_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cartesian transforms x -> R x + t of the crystal's symmetry operations combined
    with lattice translations of -2..2 cells, without the identity; empty when the
    input has no crystal cell or space group (NMR, EM)."""

    try:
        block = gemmi.cif.read(str(cif_path)).sole_block()
        lengths = [block.find_value(f"_cell.length_{x}") for x in "abc"]
        angles = [block.find_value(f"_cell.angle_{x}") for x in ("alpha", "beta", "gamma")]
        cell = gemmi.UnitCell(*(float(gemmi.cif.as_string(v)) for v in lengths + angles))
        name = (block.find_value("_symmetry.space_group_name_H-M")
                or block.find_value("_space_group.name_H-M_alt"))
        spacegroup = gemmi.find_spacegroup_by_name(gemmi.cif.as_string(name)) if name else None
    except (RuntimeError, TypeError, ValueError):
        return []
    if spacegroup is None or not cell.is_crystal():
        return []

    orth, frac = np.array(cell.orth.mat.tolist()), np.array(cell.frac.mat.tolist())
    shifts = np.array(list(product(range(-2, 3), repeat=3)), dtype=float)
    transforms = []
    for op in spacegroup.operations():
        rotation = np.array(op.rot, dtype=float) / op.DEN
        translation = np.array(op.tran, dtype=float) / op.DEN
        cartesian = orth @ rotation @ frac
        identity = np.allclose(rotation, np.eye(3)) and np.allclose(translation, 0)
        for shift in shifts:
            if identity and not shift.any():
                continue
            transforms.append((cartesian, orth @ (translation + shift)))
    return transforms


class _Structure:
    """Heavy atoms of the fixer's topology, bond graph and symmetry environment."""

    def __init__(self, fixer: Any, transforms: list[tuple[np.ndarray, np.ndarray]]) -> None:
        atoms = list(fixer.topology.atoms())
        self.atoms = atoms
        self.coord = np.array(
            [[p[0], p[1], p[2]] for p in fixer.positions.value_in_unit(unit.angstrom)])
        self.element = [
            (atom.element.symbol.upper() if atom.element is not None else "") for atom in atoms]
        self.heavy = np.array([e not in ("", "H", "D") for e in self.element])
        self.neighbours: list[set[int]] = [set() for _ in atoms]
        for a, b in fixer.topology.bonds():
            self.neighbours[a.index].add(b.index)
            self.neighbours[b.index].add(a.index)
        self.heavy_index = np.flatnonzero(self.heavy)
        self.tree = cKDTree(self.coord[self.heavy_index])

        # keep the symmetry transforms that bring a copy near the structure
        if transforms:
            centre = self.coord[self.heavy_index].mean(axis=0)
            radius = np.linalg.norm(self.coord[self.heavy_index] - centre, axis=1).max()
            transforms = [
                (r, t) for r, t in transforms
                if np.linalg.norm(r @ centre + t - centre) < 2 * radius + REACH]
        self.transforms = transforms

    def within_bonds(self, index: int, depth: int = 3) -> set[int]:
        seen, frontier = {index}, {index}
        for _ in range(depth):
            frontier = {n for i in frontier for n in self.neighbours[i]} - seen
            seen |= frontier
        return seen

    def update_tree(self) -> None:
        self.tree = cKDTree(self.coord[self.heavy_index])

    def environment(self, centre: np.ndarray, exclude: set[int]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Heavy atoms within REACH of centre, of the structure (atom indices; -1 for
        symmetry copies) and of its symmetry copies, without the atoms in exclude
        (nor their copies)."""

        coords, indices, elements = [], [], []
        for k in self.tree.query_ball_point(centre, REACH):
            index = int(self.heavy_index[k])
            if index not in exclude:
                coords.append(self.coord[index])
                indices.append(index)
                elements.append(self.element[index])
        # a copy g(e) near the centre is the image of an atom e near g^-1(centre); the
        # transforms are a group, so g^-1 is among them
        for rotation, translation in self.transforms:
            inverse = np.linalg.inv(rotation)
            image_centre = rotation @ centre + translation
            for k in self.tree.query_ball_point(image_centre, REACH):
                index = int(self.heavy_index[k])
                if index in exclude:
                    continue
                coords.append(inverse @ (self.coord[index] - translation))
                indices.append(-1)
                elements.append(self.element[index])
        return (np.array(coords).reshape(-1, 3), np.array(indices, dtype=int), elements)


class _ResidueModel:
    """Ideal rebuild of the added heavy atoms of one standard amino acid."""

    def __init__(self, structure: _Structure, residue: Any, template: Any,
                 added: set[int]) -> None:
        self.structure = structure
        self.residue = residue
        atoms = {atom.name: atom.index for atom in residue.atoms()}
        self.atoms = atoms
        template_atoms = list(template.topology.atoms())
        template_coord = {
            atom.name: np.array([p[0], p[1], p[2]]) * 10.0
            for atom, p in zip(template_atoms, template.positions.value_in_unit(unit.nanometer))}
        template_neighbours: dict[str, list[str]] = {atom.name: [] for atom in template_atoms}
        for a, b in template.topology.bonds():
            template_neighbours[a.name].append(b.name)
            template_neighbours[b.name].append(a.name)
        order = [atom.name for atom in template_atoms]
        self.ok = False

        if any(name not in atoms for name in order):
            return
        # Added atoms on a path between experimental atoms (e.g. a missing CA between N
        # and C, a proline ring) keep PDBFixer's positions: in a cluster of added atoms
        # bonded to two or more experimental atoms, pruning the added leaves repeatedly
        # leaves just those.
        anchored: set[str] = set()
        unvisited = [name for name in order if atoms[name] in added]
        while unvisited:
            cluster, stack = {unvisited[0]}, [unvisited[0]]
            while stack:
                for n in template_neighbours[stack.pop()]:
                    if atoms[n] in added and n not in cluster:
                        cluster.add(n)
                        stack.append(n)
            unvisited = [name for name in unvisited if name not in cluster]
            attachments = {n for name in cluster for n in template_neighbours[name]
                           if atoms[n] not in added}
            if len(attachments) > 1:
                anchored |= cluster
        pruned = True
        while pruned:
            pruned = False
            for name in order:
                if name in anchored and sum(
                        atoms[n] not in added or n in anchored
                        for n in template_neighbours[name]) <= 1:
                    anchored.discard(name)
                    pruned = True
        moving = [name for name in order if atoms[name] in added and name not in anchored]
        fixed = [name for name in order if name not in moving]
        if not moving or len(fixed) < 3:
            return
        # an added atom bonded to another residue (or to an atom not in the template) stays
        moving_set = set(moving)
        for name in moving:
            if any(structure.atoms[n].residue is not residue
                   or structure.atoms[n].name not in template_coord
                   for n in structure.neighbours[atoms[name]]
                   if structure.heavy[n]):
                return

        # free torsions: their moving end and everything beyond it are added
        torsions = []
        for a, b, c, d, kind in SIDE_CHAIN_TORSIONS[residue.name]:
            if d not in moving_set:
                continue
            beyond, stack = {d}, [d]
            while stack:
                for n in template_neighbours[stack.pop()]:
                    if n not in beyond and n != c:
                        beyond.add(n)
                        stack.append(n)
            if beyond <= moving_set and b not in beyond:
                torsions.append((a, b, c, d, kind))

        # build order: breadth first from the experimental atoms; references (A, B, P)
        parent: dict[str, str] = {}
        placed = list(fixed)
        build = []
        forced = {d: (a, b, c) for a, b, c, d, _ in torsions}
        while len(placed) < len(order):
            progress = False
            for name in moving:
                if name in placed:
                    continue
                if name in forced:
                    a, b, c = forced[name]
                    if not {a, b, c} <= set(placed):
                        continue
                    refs = (a, b, c)
                else:
                    p = next((n for n in template_neighbours[name] if n in placed), None)
                    if p is None:
                        continue
                    b = parent.get(p) or next(
                        (n for n in order if n in template_neighbours[p] and n in placed
                         and n != name), None)
                    if b is None:
                        continue
                    a = next((n for n in order if n in template_neighbours[b] and n in placed
                              and n != p), None) or next(
                        (n for n in order if n in template_neighbours[p] and n in placed
                         and n not in (b, name)), None)
                    if a is None:
                        continue
                    refs = (a, b, p)
                parent[name] = refs[2]
                a, b, p = (template_coord[n] for n in refs)
                x = template_coord[name]
                build.append((name, refs, float(np.linalg.norm(x - p)), _angle(b, p, x),
                              float(_dihedral(a, b, p, x))))
                placed.append(name)
                progress = True
            if not progress:
                return

        self.moving = moving
        self.moving_index = np.array([atoms[n] for n in moving])
        self.build = build
        # torsion bond (b, c) -> its value in the template
        self.torsions = [
            (b, c, float(_dihedral(*(template_coord[n] for n in (a, b, c, d)))), kind, (a, b, c, d))
            for a, b, c, d, kind in torsions]
        self.ok = True

    def current_torsions(self) -> list[float]:
        coord = self.structure.coord
        return [float(_dihedral(*(coord[self.atoms[n]] for n in names)))
                for _, _, _, _, names in self.torsions]

    def rebuild(self, values: np.ndarray) -> np.ndarray:
        """Coordinates (n_conf, n_moving, 3) of the moving atoms with the free torsions
        set to values (n_conf, n_torsions), in degrees."""

        n_conf = values.shape[0]
        coord = {n: np.broadcast_to(self.structure.coord[i], (n_conf, 3))
                 for n, i in self.atoms.items() if n not in self.moving}
        offsets = {(b, c): values[:, k] - template
                   for k, (b, c, template, _, _) in enumerate(self.torsions)}
        for name, (a, b, p), bond, angle, dihedral in self.build:
            torsion = dihedral + offsets.get((b, p), 0.0)
            coord[name] = _place(coord[a], coord[b], coord[p], bond, angle,
                                 np.broadcast_to(torsion, (n_conf,)))
        return np.stack([coord[n] for n in self.moving], axis=1)


def _overlap(model: _ResidueModel, conformations: np.ndarray) -> np.ndarray:
    """Per conformation (n_conf, n_moving, 3): sum of squared overlaps and the largest
    overlap (A) of the moving atoms with their environment."""

    structure = model.structure
    moving = [int(i) for i in model.moving_index]
    centre = structure.coord[model.atoms["CA"]]
    env, env_index, env_element = structure.environment(centre, set(moving))
    n_conf = conformations.shape[0]
    total = np.zeros(n_conf)
    largest = np.zeros(n_conf)

    for k, i in enumerate(moving):
        if len(env):
            near = structure.within_bonds(i)
            keep = np.array([j not in near for j in env_index])
            if keep.any():
                limit = np.array([_contact(structure.element[i], e) for e in env_element])[keep]
                d = np.linalg.norm(conformations[:, k, None, :] - env[None, keep, :], axis=-1)
                over = np.clip(limit[None, :] - d, 0.0, None)
                total += np.sum(over ** 2, axis=1)
                largest = np.maximum(largest, over.max(axis=1))
        for m in range(k + 1, len(moving)):
            j = moving[m]
            if j in structure.within_bonds(i):
                continue
            d = np.linalg.norm(conformations[:, k] - conformations[:, m], axis=-1)
            over = np.clip(_contact(structure.element[i], structure.element[j]) - d, 0.0, None)
            total += over ** 2
            largest = np.maximum(largest, over)
    return np.stack([total, largest])


def _relax_residue(model: _ResidueModel) -> RelaxedResidue | None:
    structure = model.structure
    current = structure.coord[model.moving_index][None]
    current_values = np.array([model.current_torsions()])
    ideal = model.rebuild(current_values)
    deviation = float(np.linalg.norm(ideal - current, axis=-1).max())
    (total_before,), (largest_before,) = _overlap(model, current)
    if largest_before <= TRIGGER_OVERLAP and deviation <= TRIGGER_DEVIATION:
        return None

    choices = [
        sorted(set((SP3_TORSIONS if kind == "sp3" else SP2_TORSIONS)) | {value % 360.0})
        for (_, _, _, kind, _), value in zip(model.torsions, current_values[0])]
    combinations = list(product(*choices))
    values = np.array(combinations, dtype=float).reshape(len(combinations), len(choices))
    conformations = model.rebuild(values)
    total, largest = _overlap(model, conformations)
    rmsd = np.sqrt(np.mean(np.sum((conformations - current) ** 2, axis=-1), axis=1))
    best_total = total.min()
    candidates = np.flatnonzero(total <= best_total + 1e-9)
    best = int(candidates[np.argmin(rmsd[candidates])])

    if not (total[best] < total_before or deviation > TRIGGER_DEVIATION):
        return None
    structure.coord[model.moving_index] = conformations[best]
    return RelaxedResidue(model.residue, list(model.moving), float(largest_before),
                          float(largest[best]), deviation)


def relax_added_atoms(fixer: Any, added_atoms: set[int], cif_path: str) -> list[RelaxedResidue]:
    """Re-place the heavy atoms PDBFixer added (indices in fixer.topology) to standard
    amino acids that clash or are distorted; see the module docstring. ``cif_path``
    gives the crystal cell and space group. Changes fixer.positions of added atoms only
    and returns the rebuilt residues."""

    structure = _Structure(fixer, symmetry_transforms(cif_path))
    models = []
    for residue in fixer.topology.residues():
        if residue.name not in SIDE_CHAIN_TORSIONS or residue.name not in fixer.templates:
            continue
        indices = {atom.index for atom in residue.atoms()}
        if not indices & added_atoms:
            continue
        model = _ResidueModel(structure, residue, fixer.templates[residue.name], added_atoms)
        if model.ok and "CA" in model.atoms:
            models.append(model)

    relaxed: dict[int, RelaxedResidue] = {}
    for _ in range(PASSES):
        changed = False
        for model in models:
            result = _relax_residue(model)
            if result is None:
                continue
            structure.update_tree()
            changed = True
            previous = relaxed.get(model.residue.index)
            if previous is not None:
                result.overlap_before = previous.overlap_before
                result.deviation_before = previous.deviation_before
            relaxed[model.residue.index] = result
        if not changed:
            break

    if relaxed:
        # only the moved atoms get new positions; all others keep theirs exactly
        positions = list(fixer.positions.value_in_unit(unit.nanometer))
        for result in relaxed.values():
            for atom in result.residue.atoms():
                if atom.name in result.atom_names:
                    positions[atom.index] = Vec3(*(structure.coord[atom.index] / 10.0))
        fixer.positions = unit.Quantity(positions, unit.nanometer)
    return [relaxed[k] for k in sorted(relaxed)]

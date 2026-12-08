"""
Crystal symmetry for the metal-site rules (rule D7).

A crystal structure holds one asymmetric unit; a metal at a crystal contact or
on a special position is coordinated partly by atoms of symmetry copies. The
contact search (core._find_contacts) therefore also looks for donors of the
model near the symmetry images of every metal: the images under all
space-group operations combined with the lattice translations that bring them
near the model. A donor of a symmetry copy bound to a metal of the model is
the same pair seen from the other side (the donor of the model near the image
of the metal under the inverse operation), so one search finds both.

The unit cell and the space group come from the input: the CRYST1 (and
SCALEn) records of a PDB input (input_metadata/cryst1.pdb) or the ``_cell``,
``_symmetry`` and ``_atom_sites`` categories of a CIF input
(input_metadata/preserved_blocks.cif). A cell of 1 x 1 x 1 A (the PDB
convention for NMR and electron-microscopy models) or an unknown space group
means no symmetry.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np

__all__ = ["CrystalSymmetry", "load_crystal_symmetry"]


@dataclass(frozen=True)
class _Operation:
    rotation: np.ndarray       # (3, 3), fractional
    translation: np.ndarray    # (3,), fractional
    op: gemmi.Op


class CrystalSymmetry:
    """Unit cell and space-group operations of a crystal structure."""

    def __init__(self, cell: gemmi.UnitCell, space_group: gemmi.SpaceGroup) -> None:
        self.cell = cell
        self.space_group = space_group
        self._frac = np.array(cell.frac.mat.tolist(), dtype=float)
        self._frac_shift = np.array(cell.frac.vec.tolist(), dtype=float)
        self._orth = np.array(cell.orth.mat.tolist(), dtype=float)
        self._orth_shift = np.array(cell.orth.vec.tolist(), dtype=float)
        operations = []
        for op in space_group.operations():
            seitz = np.array(op.float_seitz(), dtype=float)
            operations.append(_Operation(seitz[:3, :3], seitz[:3, 3], op))
        self._operations = tuple(operations)

    @classmethod
    def from_structure(cls, structure: gemmi.Structure) -> CrystalSymmetry | None:
        """Symmetry of a gemmi structure; None for a non-crystal cell or an unknown space group"""
        if not structure.cell.is_crystal():
            return None
        space_group = structure.find_spacegroup()
        if space_group is None:
            return None
        return cls(structure.cell, space_group)

    def __repr__(self) -> str:
        c = self.cell
        return (f"CrystalSymmetry({c.a:g} {c.b:g} {c.c:g} {c.alpha:g} {c.beta:g} {c.gamma:g}, "
                f"{self.space_group.xhm()})")

    def fractional(self, coord: np.ndarray) -> np.ndarray:
        """Fractional coordinates of Cartesian positions (n, 3)"""
        return np.asarray(coord, dtype=float) @ self._frac.T + self._frac_shift

    def margin(self, radius: float) -> np.ndarray:
        """Fractional extent (per axis) of a sphere of ``radius`` A"""
        return radius * np.linalg.norm(self._frac, axis=1)

    def images(self, position: np.ndarray, low: np.ndarray, high: np.ndarray):
        """Symmetry images of a Cartesian ``position`` with fractional
        coordinates within [low, high] (the identity excluded).

        Yields (operator, image): the operator as a coordinate triplet with the
        lattice translation included (e.g. ``-x+1,y+1/2,-z``), the image as a
        Cartesian position.
        """
        f = self.fractional(np.asarray(position, dtype=float)[None])[0]
        for operation in self._operations:
            g = operation.rotation @ f + operation.translation
            ranges = [range(int(np.ceil(low[k] - g[k])), int(np.floor(high[k] - g[k])) + 1)
                      for k in range(3)]
            identity = operation.op.triplet() == "x,y,z"
            for shift in itertools.product(*ranges):
                if identity and shift == (0, 0, 0):
                    continue
                image = self._orth @ (g + shift) + self._orth_shift
                operator = operation.op.translated([gemmi.Op.DEN * s for s in shift]).triplet()
                yield operator, image


def _read_structure(path: Path) -> gemmi.Structure:
    if path.suffix.lower() == ".pdb":
        return gemmi.read_pdb_string(path.read_text(encoding="utf-8", errors="replace"))
    return gemmi.make_structure_from_block(gemmi.cif.read(str(path)).sole_block())


def load_crystal_symmetry(*paths: str | Path) -> CrystalSymmetry | None:
    """Symmetry of the first existing file of ``paths`` (input_metadata/cryst1.pdb
    of a PDB input, input_metadata/preserved_blocks.cif of a CIF input);
    None when none exists or it describes no crystal."""
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        return CrystalSymmetry.from_structure(_read_structure(path))
    return None

"""Bonds of ligand-step residues missing from biotite's bundled CCD (issue #6).

Biotite gives a residue it does not know no intra-residue bonds and no
warning. The ligand step takes the bonds of such a residue from the pinned
CCD SDF molecule its charges come from; a residue with no bond information
anywhere gets no hydrogens. The PDB intermediate keeps these bonds only as
untyped CONECT records and the CIF intermediate loses them, so the ligand
step writes them to hydride/ligand_bonds.json, read again by the final Hydride
step of the run and of a recompute:

    {"version": 1, "bonds": [[i, j, order], ...], "no_hydrogens": [k, ...]}

i, j and k are atom indices of the hydride source structure
(hydride/protein_w_hs_on_ligands.*, the order of formal_charges.npy), order is
1, 2 or 3. The file exists only when some residue needed it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.info as structure_info
from biotite.structure import BondList, BondType

from hydra_workflow.services.logger_services import logger

LIGAND_BONDS_FILENAME = "ligand_bonds.json"
LIGAND_BONDS_VERSION = 1

ORDER_TO_BOND_TYPE = {1: BondType.SINGLE, 2: BondType.DOUBLE, 3: BondType.TRIPLE}


@lru_cache(maxsize=None)
def biotite_knows_residue(code: str) -> bool:
    """True when biotite's bundled CCD has intra-residue bonds for the code"""

    try:
        return bool(structure_info.bonds_in_residue(str(code).strip().upper()))
    except Exception:
        return False


def write_ligand_bonds(
    path: str | Path, bonds: list[tuple[int, int, int]], no_hydrogens: list[int]
) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "version": LIGAND_BONDS_VERSION,
                "bonds": [[int(i), int(j), int(order)] for i, j, order in bonds],
                "no_hydrogens": [int(k) for k in no_hydrogens],
            },
            file,
        )


def load_ligand_bonds(path: str | Path | None) -> dict[str, Any] | None:
    """Content of a ligand_bonds.json; None when there is no file. A file that
    is present but malformed is an error: the run that wrote it needs it."""

    if path is None or not Path(path).is_file():
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != LIGAND_BONDS_VERSION:
        raise ValueError(f"Unsupported ligand bonds file: {path}")
    bonds = payload.get("bonds", [])
    no_hydrogens = payload.get("no_hydrogens", [])

    def is_index(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    if not isinstance(bonds, list) or not all(
        isinstance(bond, list) and len(bond) == 3
        and is_index(bond[0]) and is_index(bond[1]) and bond[2] in ORDER_TO_BOND_TYPE
        for bond in bonds
    ):
        raise ValueError(f"Invalid bond in ligand bonds file: {path}")
    if not isinstance(no_hydrogens, list) or not all(is_index(k) for k in no_hydrogens):
        raise ValueError(f"Invalid no_hydrogens entry in ligand bonds file: {path}")
    return {
        "bonds": [(i, j, order) for i, j, order in bonds],
        "no_hydrogens": list(no_hydrogens),
    }


def set_bonds(atoms: Any, bonds: list[tuple[int, int, int]]) -> None:
    """Set the bonds (index, index, order) on the atom array, replacing any
    bond already between the two atoms (e.g. an untyped CONECT bond)."""

    if not bonds:
        return
    n_atoms = atoms.array_length()
    if atoms.bonds is None:
        atoms.bonds = BondList(n_atoms)
    for i, j, order in bonds:
        if not (0 <= i < n_atoms and 0 <= j < n_atoms) or i == j:
            raise ValueError(f"Ligand bond {i}-{j} is out of range of the structure ({n_atoms} atoms)")
        atoms.bonds.remove_bond(i, j)
        atoms.bonds.add_bond(i, j, ORDER_TO_BOND_TYPE[order])


def apply_ligand_bonds(atoms: Any, ligand_bonds: dict[str, Any] | None) -> np.ndarray:
    """Set the bonds of a loaded ligand_bonds.json on the hydride source
    structure; return the mask of atoms that get no hydrogens."""

    no_hydrogens = np.zeros(atoms.array_length(), dtype=bool)
    if not ligand_bonds:
        return no_hydrogens
    set_bonds(atoms, ligand_bonds["bonds"])
    indices = [k for k in ligand_bonds["no_hydrogens"] if 0 <= k < atoms.array_length()]
    no_hydrogens[indices] = True
    logger.add(
        "Ligand bonds from the pinned CCD applied",
        level="INFO",
        bond_count=len(ligand_bonds["bonds"]),
        no_hydrogen_atom_count=len(indices),
    )
    return no_hydrogens

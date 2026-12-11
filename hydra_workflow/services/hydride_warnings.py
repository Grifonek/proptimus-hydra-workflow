"""Hydride warnings as a list of atoms.

When Hydride cannot place hydrogens on an atom it emits a Python warning and
leaves the atom without hydrogens. This module captures those warnings around
``hydride.add_hydrogen`` and maps each one to the atom it is about, in the
residue numbering the user sees (original chain ID and deposited numbering,
from ``residue_map.json``).

Entry schema (one per warned atom and stage)::

    {"stage": "ligands",            # or "final"
     "chain_id": "A", "residue_name": "HIS", "residue_number": 57,
     "insertion_code": "", "atom_name": "NE2",
     "message": "Atom 'NE2' in 'HIS' has an undefined bond type and is ignored"}

An entry that cannot be resolved to one atom keeps what the message gives:
``chain_id``, ``residue_number`` and ``insertion_code`` are then None.

A "Missing fragment" warning for an atom that carries no hydrogen anyway (a
metal, or an atom whose valence its charge and bonds already fill, e.g. the
amidate N of a metal-site rule) gives no entry, only a DEBUG event: Hydride
leaves the atom without hydrogens, which is right for it.

The wrapper also gives Hydride its hydrogen names: the standard library, with
HO5' for a 5'-terminal hydroxyl (see _HydrogenNamesWithHO5).
"""

from __future__ import annotations

import itertools
import re
import warnings
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any

import hydride
import numpy as np
from biotite.structure import BondType

from hydra_workflow.output_layout import residue_map_path
from hydra_workflow.services.input_metadata import load_residue_lookup, normalize_ins_code
from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.metal_protonation.data import METAL_CLASS


_MISSING_FRAGMENT = re.compile(r"Missing fragment for atom '(?P<atom>.*)' at position (?P<index>\d+)$")
_UNDEFINED_BOND = re.compile(r"Atom '(?P<atom>.*)' in '(?P<res>.*)' has an undefined bond type and is ignored$")
_TOO_MANY_BONDS = re.compile(
    r"Atom '(?P<atom>.*)' in '(?P<res>.*)' has more than 4 bonds to heavy atoms \((?P<n>\d+)\) and is ignored$"
)


class _HydrogenNamesWithHO5:
    """Hydride's standard hydrogen names, except the hydroxyl H on O5' (a
    5'-terminal nucleotide without P): HO5' (CCD/PDB name) instead of Hydride's
    guess H5'. The CCD nucleotides carry the 5' phosphate, so Hydride's library
    has no entry for their O5'; the guess H5' then collides with the C5'
    hydrogens (H5', H5'') and pushes them to H5'' and H5''1. Applies to any
    residue whose O5' the library does not know (Hydride would guess H5')."""

    def __init__(self, library: Any) -> None:
        self._library = library

    def generate_hydrogen_names(self, heavy_res_name: str, heavy_atom_name: str) -> Any:
        names = self._library.generate_hydrogen_names(heavy_res_name, heavy_atom_name)
        first = next(names)
        if heavy_atom_name == "O5'" and first == "H5'":
            yield "HO5'"
            for number in itertools.count(1):
                yield f"HO5'{number}"
        else:
            yield first
            yield from names


def add_hydrogen_with_warnings(
    atoms: Any, mask: np.ndarray, log_path: str | Path, fragment_library: Any = None
) -> tuple[Any, list[str]]:
    """hydride.add_hydrogen(atoms, mask=mask) -> (hydrogenated atoms, warning messages).
    The warnings (and anything else Hydride writes to stderr) also go to log_path.
    fragment_library: None for Hydride's standard library. Hydrogen names: Hydride's
    standard library with HO5' for the 5'-terminal hydroxyl (_HydrogenNamesWithHO5)."""

    name_library = _HydrogenNamesWithHO5(hydride.AtomNameLibrary.standard_library())
    with open(log_path, "w", encoding="utf-8") as log_file:
        with redirect_stderr(log_file), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            protein_h, _ = hydride.add_hydrogen(
                atoms, mask=mask, fragment_library=fragment_library, name_library=name_library
            )
        for warning in caught:
            log_file.write(
                warnings.formatwarning(
                    warning.message, warning.category, warning.filename, warning.lineno
                )
            )
    return protein_h, [str(warning.message) for warning in caught]


def _heavy_bonds(atoms: Any) -> tuple[np.ndarray, np.ndarray]:
    """per atom: bond partner indices and bond types to heavy atoms (-1 padded)"""

    indices, types = atoms.bonds.get_all_bonds()
    elements = np.char.upper(np.asarray(atoms.element, dtype=str))
    is_heavy = (indices != -1) & (elements[indices] != "H")
    return np.where(is_heavy, indices, -1), np.where(is_heavy, types, -1)


# valence of the elements whose hydrogen count follows from charge and bonds, and
# the bond order of the bond types that count (coordination bonds do not)
_VALENCE = {"O": 2, "N": 3, "S": 2, "SE": 2}
_BOND_ORDER = {
    BondType.SINGLE: 1, BondType.AROMATIC_SINGLE: 1,
    BondType.DOUBLE: 2, BondType.AROMATIC_DOUBLE: 2,
    BondType.TRIPLE: 3, BondType.AROMATIC_TRIPLE: 3,
    BondType.COORDINATION: 0,
}


def _carries_no_hydrogen(
    atoms: Any, index: int, heavy_indices: np.ndarray, heavy_types: np.ndarray
) -> bool:
    """True if the atom must have no hydrogen: a metal, or an O/N/S/Se whose
    valence (plus its formal charge) is filled by its bonds to non-metal heavy
    atoms. False when that is not known (other elements, undefined bond types)."""

    element = str(atoms.element[index]).upper()
    if element in METAL_CLASS:
        return True
    if element not in _VALENCE:
        return False
    bond_orders = 0
    for partner, bond_type in zip(heavy_indices[index], heavy_types[index]):
        if partner == -1 or str(atoms.element[partner]).upper() in METAL_CLASS:
            continue
        order = _BOND_ORDER.get(BondType(int(bond_type)))
        if order is None:
            return False
        bond_orders += order
    if "charge" not in atoms.get_annotation_categories():
        return False
    return _VALENCE[element] + int(round(float(atoms.charge[index]))) - bond_orders == 0


def _candidates_by_name(
    atoms: Any, candidate_mask: np.ndarray
) -> dict[tuple[str, str], list[int]]:
    """(atom name, residue name) -> indices of the candidate atoms, in array order"""

    by_name: dict[tuple[str, str], list[int]] = {}
    for index in np.flatnonzero(candidate_mask):
        key = (str(atoms.atom_name[index]), str(atoms.res_name[index]))
        by_name.setdefault(key, []).append(int(index))
    return by_name


def original_identity(
    chain_id: str,
    res_id: int,
    ins_code: str,
    short_to_original: dict[str, str],
    residue_lookup: dict[tuple[str, int, str], dict[str, Any] | None] | None,
) -> tuple[str, int, str]:
    """(chain, residue number, insertion code) as the user sees them"""

    chain = short_to_original.get(chain_id, chain_id)
    if residue_lookup is None:
        return chain, res_id, ins_code
    original = residue_lookup.get((chain, res_id, ins_code))
    if not original:
        # no residue map entry or a residue without an original keeps its identity
        return chain, res_id, ins_code
    return (
        str(original.get("auth_asym_id", chain)),
        int(original.get("auth_seq_id", res_id)),
        normalize_ins_code(original.get("pdbx_PDB_ins_code", "")),
    )


def map_hydride_warnings(
    messages: list[str],
    atoms: Any,
    mask: np.ndarray,
    stage: str,
    output_dir: str | Path,
    short_to_original: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Hydride warning messages -> atom entries (see module docstring).

    atoms and mask are what was passed to hydride.add_hydrogen; output_dir is
    the run folder (its input_metadata/residue_map.json gives the original
    numbering); short_to_original maps 1-character chain IDs of a remapped
    structure back to the original ones."""

    short_to_original = short_to_original or {}
    residue_lookup = load_residue_lookup(residue_map_path(output_dir))
    mask = np.asarray(mask, dtype=bool)
    elements = np.char.upper(np.asarray(atoms.element, dtype=str))
    in_scope = mask & (elements != "H")
    heavy_indices, heavy_types = _heavy_bonds(atoms)
    # the same selection Hydride warns about, in its order; it checks the bond
    # count only for atoms without an undefined bond
    has_undefined = in_scope & (heavy_types == BondType.ANY).any(axis=1)
    undefined = _candidates_by_name(atoms, has_undefined)
    too_many = _candidates_by_name(
        atoms, in_scope & ~has_undefined & ((heavy_indices != -1).sum(axis=1) > 4)
    )

    def identity(index: int) -> tuple[str, int, str]:
        return original_identity(
            str(atoms.chain_id[index]),
            int(atoms.res_id[index]),
            normalize_ins_code(atoms.ins_code[index]),
            short_to_original,
            residue_lookup,
        )

    expected = {"undefined": sum(map(len, undefined.values())), "too_many": sum(map(len, too_many.values()))}
    warned = {"undefined": 0, "too_many": 0}

    entries: list[dict[str, Any]] = []
    for message in messages:
        index: int | None = None
        atom_name: str | None = None
        residue_name: str | None = None
        if match := _MISSING_FRAGMENT.match(message):
            atom_name = match["atom"]
            candidate = int(match["index"])
            if candidate < atoms.array_length() and str(atoms.atom_name[candidate]) == atom_name:
                index = candidate
                if _carries_no_hydrogen(atoms, index, heavy_indices, heavy_types):
                    chain_id, residue_number, insertion_code = identity(index)
                    logger.add(
                        f"Hydride has no fragment for atom {atom_name}, which carries no hydrogen ({stage} stage)",
                        level="DEBUG",
                        stage=stage,
                        **original_residue_fields(
                            str(atoms.res_name[index]), chain_id, residue_number, insertion_code
                        ),
                    )
                    continue
        elif match := _UNDEFINED_BOND.match(message) or _TOO_MANY_BONDS.match(message):
            kind = "undefined" if match.re is _UNDEFINED_BOND else "too_many"
            warned[kind] += 1
            atom_name, residue_name = match["atom"], match["res"]
            candidates = (undefined if kind == "undefined" else too_many).get((atom_name, residue_name))
            # Hydride warns in array order, so the n-th warning for a name is the n-th candidate
            if candidates:
                index = candidates.pop(0)
        else:
            # not a "this atom may have wrong hydrogens" warning
            logger.add_warning(f"Hydride warning ({stage} stage): {message}", stage=stage)
            continue

        if index is None:
            entries.append(
                {
                    "stage": stage,
                    "chain_id": None,
                    "residue_name": residue_name,
                    "residue_number": None,
                    "insertion_code": None,
                    "atom_name": atom_name,
                    "message": message,
                }
            )
            continue
        chain_id, residue_number, insertion_code = identity(index)
        entries.append(
            {
                "stage": stage,
                "chain_id": chain_id,
                "residue_name": str(atoms.res_name[index]),
                "residue_number": residue_number,
                "insertion_code": insertion_code,
                "atom_name": str(atoms.atom_name[index]),
                "message": message,
            }
        )

    for kind, count in warned.items():
        if count and count != expected[kind]:
            logger.add(
                "Hydride warning count does not match the atoms found in the structure",
                level="WARNING",
                stage=stage,
                warning_kind=kind,
                warning_count=count,
                atoms_found=expected[kind],
            )
    return entries


def log_hydride_warnings(entries: list[dict[str, Any]], stage: str) -> None:
    """one WARNING event per atom; the identity is already the original one"""

    for entry in entries:
        logger.add_warning(
            f"Atom {entry['atom_name'] or '?'} may have wrong hydrogens (Hydride, {stage} stage): {entry['message']}",
            stage=stage,
            **original_residue_fields(
                entry["residue_name"], entry["chain_id"], entry["residue_number"], entry["insertion_code"]
            ),
        )

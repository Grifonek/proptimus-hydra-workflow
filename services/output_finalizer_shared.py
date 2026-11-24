"""Atom identity and lookup matching shared by the PDB and mmCIF finalizers
(services.output_finalizer_pdb / services.output_finalizer_cif)."""

from collections.abc import Iterable
from typing import Any

import numpy as np

from services.charge_sources import NO_SOURCE
from services.input_metadata import HYDROGEN_ELEMENTS, normalize_ins_code
from services.logger_services import logger


# (chain_id, res_id, ins_code, res_name, atom_name), internal residue numbering
AtomKey = tuple[str, int, str, str, str]
# (internal chain_id, res_id, ins_code) -> original identity from residue_map.json
# (None: the residue has no original and keeps its internal identity)
ResidueLookup = dict[tuple[str, int, str], dict[str, Any] | None]
# (atom key, atom key, int(BondType)), as returned by the hydride step
BondEntry = tuple[AtomKey, AtomKey, int]
# original atom key -> input B-factor (None: '?' / '.' in the input)
BFactorLookup = dict[AtomKey, float | None]


def atom_key(
    chain_id: Any, res_id: Any, ins_code: Any, res_name: Any, atom_name: Any
) -> AtomKey | None:
    """Normalized atom key; None when the residue number is not an integer."""

    try:
        residue_number = int(str(res_id).strip())
    except ValueError:
        return None
    ins = str(ins_code).strip()
    if ins in (".", "?"):
        ins = ""
    return (
        str(chain_id).strip(),
        residue_number,
        ins,
        str(res_name).strip(),
        str(atom_name).strip(),
    )


def residue_key(chain_id: Any, res_id: Any, ins_code: Any) -> tuple[str, int, str] | None:
    try:
        residue_number = int(str(res_id).strip())
    except ValueError:
        return None
    return (str(chain_id).strip(), residue_number, normalize_ins_code(ins_code))


# --------- formal charges ---------
def match_charges(
    keys: list[AtomKey | None],
    elements: Iterable[str],
    lookup: dict[AtomKey, int],
) -> np.ndarray:
    """Charge per atom of the file: hydrogens and unmatched atoms get 0,
    unmatched heavy atoms are counted in a warning (expected 0)."""

    charges = np.zeros(len(keys), dtype=int)
    unmatched_heavy = 0
    for i, (key, element) in enumerate(zip(keys, elements)):
        if str(element).strip().upper() == "H":
            continue
        charge = lookup.get(key) if key is not None else None
        if charge is None:
            unmatched_heavy += 1
            continue
        charges[i] = charge
    if unmatched_heavy:
        logger.add(
            "Heavy atoms without a formal charge match, written as 0",
            level="WARNING",
            unmatched_heavy_atom_count=unmatched_heavy,
        )
    return charges


# --------- residue identity ---------
def match_charge_sources(
    keys: list[AtomKey | None],
    elements: Iterable[str],
    lookup: dict[AtomKey, int],
) -> list[int]:
    """Charge source code per atom of the file: hydrogens and unmatched atoms
    get NO_SOURCE."""

    return [
        NO_SOURCE
        if str(element).strip().upper() in HYDROGEN_ELEMENTS or key is None
        else lookup.get(key, NO_SOURCE)
        for key, element in zip(keys, elements)
    ]


def original_residues(
    keys: list[tuple[str, int, str] | None], lookup: ResidueLookup
) -> list[dict[str, Any] | None]:
    """Original identity per atom (None: keep the internal one). Hydrogens
    and added atoms belong to a residue, so they inherit its identity."""

    originals: list[dict[str, Any] | None] = []
    kept: set[tuple[str, int, str] | None] = set()
    for key in keys:
        original = lookup.get(key) if key is not None else None
        if original is None:
            kept.add(key)
        originals.append(original)
    if kept:
        logger.add(
            "Residues without an original identity keep their internal numbering",
            level="INFO",  # each one is a WARNING of the residue map
            residue_count=len(kept),
        )
    return originals


# --------- B-factors ---------
def match_b_factors(
    keys: list[AtomKey | None],
    elements: Iterable[Any],
    lookup: BFactorLookup,
) -> list[float | None]:
    """Input B-factor per atom, matched by the original atom key. None
    (unknown) for hydrogens, unmatched heavy atoms (expected: atoms added
    by PDBFixer) and heavy atoms whose input value is missing."""

    values: list[float | None] = []
    matched = unmatched = hydrogens = null_inputs = 0
    for key, element in zip(keys, elements):
        if str(element).strip().upper() in HYDROGEN_ELEMENTS:
            hydrogens += 1
            values.append(None)
            continue
        if key is None or key not in lookup:
            unmatched += 1
            values.append(None)
            continue
        value = lookup[key]
        if value is None:
            null_inputs += 1
        else:
            matched += 1
        values.append(value)
    logger.add(
        "Input B-factors restored",
        matched_heavy_atom_count=matched,
        unmatched_heavy_atom_count=unmatched,
        hydrogen_count=hydrogens,
        null_input_b_factor_count=null_inputs,
    )
    return values

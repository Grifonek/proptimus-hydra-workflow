"""Atom identity and lookup matching shared by the PDB and mmCIF finalizers
(services.output_finalizer_pdb / services.output_finalizer_cif)."""

from collections.abc import Iterable
from typing import Any

import numpy as np
import biotite.structure.io.pdbx as pdbx

from hydra_workflow.services.charge_sources import NO_SOURCE
from hydra_workflow.services.input_metadata import HYDROGEN_ELEMENTS, normalize_ins_code
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger


# (chain_id, res_id, ins_code, res_name, atom_name), internal residue numbering
AtomKey = tuple[str, int, str, str, str]
# (internal chain_id, res_id, ins_code) -> original identity from residue_map.json
# (None: the residue has no original and keeps its internal identity)
ResidueLookup = dict[tuple[str, int, str], dict[str, Any] | None]
# (atom key, atom key, int(BondType)), as returned by the hydride step
BondEntry = tuple[AtomKey, AtomKey, int]
# original atom key -> input B-factor (None: '?' / '.' in the input)
BFactorLookup = dict[AtomKey, float | None]
# original atom key -> input occupancy (None: '?' / '.' in the input)
OccupancyLookup = dict[AtomKey, float | None]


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
            code=EventCode.OUTPUT_FORMAL_CHARGE_UNMATCHED,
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
def heavy_parents(
    keys: list[AtomKey | None],
    elements: Iterable[Any],
    bonds: Iterable[BondEntry],
) -> list[int | None]:
    """Index of the first (file order) heavy atom bonded to each hydrogen;
    None for heavy atoms and hydrogens without a bonded heavy atom.
    keys and bonds use the same (internal) residue numbering."""

    index: dict[AtomKey, int] = {}
    for i, key in enumerate(keys):
        if key is not None:
            index.setdefault(key, i)
    hydrogen = [str(element).strip().upper() in HYDROGEN_ELEMENTS for element in elements]
    parents: list[int | None] = [None] * len(keys)
    for key_1, key_2, _ in bonds:
        i = index.get(atom_key(*key_1))
        j = index.get(atom_key(*key_2))
        if i is None or j is None or hydrogen[i] == hydrogen[j]:
            continue
        h, heavy = (i, j) if hydrogen[i] else (j, i)
        current = parents[h]
        if current is None or heavy < current:
            parents[h] = heavy
    return parents


def match_b_factors(
    keys: list[AtomKey | None],
    elements: Iterable[Any],
    lookup: BFactorLookup,
    parents: list[int | None] | None,
) -> list[float]:
    """B-factor per atom. Heavy atoms get their input value, matched by the
    original atom key; hydrogens get the value of their parent heavy atom
    (riding hydrogens, parents from heavy_parents; None: no bond list).
    Unknown values (heavy atoms added by PDBFixer or missing in the input,
    hydrogens without a parent value) are 0.0: mmCIF readers such as
    Biopython and ProDy reject '?' in B_iso_or_equiv."""

    hydrogen = [str(element).strip().upper() in HYDROGEN_ELEMENTS for element in elements]
    values: list[float | None] = []
    matched = unmatched = null_inputs = 0
    for key, is_hydrogen in zip(keys, hydrogen):
        if is_hydrogen:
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

    hydrogen_count = sum(hydrogen)
    if parents is None:
        parents = [None] * len(values)
        if hydrogen_count:
            logger.add(
                "No final bond list: hydrogen B-factors written as 0.0",
                level="WARNING",
                hydrogen_count=hydrogen_count,
                code=EventCode.OUTPUT_NO_FINAL_BONDS,
            )
    result: list[float] = []
    hydrogens_without_value = 0
    for value, is_hydrogen, parent in zip(values, hydrogen, parents):
        if is_hydrogen:
            value = values[parent] if parent is not None else None
            if value is None:
                hydrogens_without_value += 1
        result.append(0.0 if value is None else value)
    logger.add(
        "Input B-factors restored",
        matched_heavy_atom_count=matched,
        unmatched_heavy_atom_count=unmatched,
        null_input_b_factor_count=null_inputs,
        hydrogen_count=hydrogen_count,
        hydrogen_without_parent_b_factor_count=hydrogens_without_value,
    )
    return result


# --------- occupancy ---------
def match_occupancies(
    keys: list[AtomKey | None],
    elements: Iterable[Any],
    lookup: OccupancyLookup,
    parents: list[int | None] | None,
) -> list[float]:
    """Occupancy per atom. Heavy atoms get their input value, matched by the
    original atom key (1.0 when the input value is missing); heavy atoms not
    in the input (added by PDBFixer) get 0.0, the wwPDB convention for
    unobserved atoms; hydrogens get the value of their parent heavy atom
    (parents from heavy_parents), 0.0 without a parent."""

    hydrogen = [str(element).strip().upper() in HYDROGEN_ELEMENTS for element in elements]
    values: list[float] = []
    matched = added = null_inputs = 0
    for key, is_hydrogen in zip(keys, hydrogen):
        if is_hydrogen:
            values.append(0.0)
        elif key is None or key not in lookup:
            added += 1
            values.append(0.0)
        else:
            value = lookup[key]
            if value is None:
                null_inputs += 1
                value = 1.0
            else:
                matched += 1
            values.append(value)

    if parents is None:
        parents = [None] * len(values)
    hydrogens_without_parent = 0
    for i, (is_hydrogen, parent) in enumerate(zip(hydrogen, parents)):
        if is_hydrogen:
            if parent is None:
                hydrogens_without_parent += 1
            else:
                values[i] = values[parent]
    logger.add(
        "Input occupancies restored",
        matched_heavy_atom_count=matched,
        added_heavy_atom_count=added,
        null_input_occupancy_count=null_inputs,
        partial_occupancy_atom_count=sum(1 for value in values if 0.0 < value < 1.0),
        hydrogen_count=sum(hydrogen),
        hydrogen_without_parent_count=hydrogens_without_parent,
    )
    return values


def append_category_rows(category: Any, rows: list[dict[str, tuple[str, Any]]]) -> Any:
    """New CIFCategory with ``rows`` (column -> (value, MaskValue)) after
    the rows of ``category``. Existing values and masks are kept."""

    extended = pdbx.CIFCategory()
    for name in category.keys():
        column = category[name]
        values = np.concatenate([
            column.data.array.astype(str),
            np.array([row[name][0] for row in rows], dtype=str),
        ])
        existing_mask = (
            column.mask.array if column.mask is not None
            else np.full(category.row_count, pdbx.MaskValue.PRESENT, dtype=np.uint8)
        )
        mask = np.concatenate([
            existing_mask.astype(np.uint8),
            np.array([row[name][1] for row in rows], dtype=np.uint8),
        ])
        extended[name] = pdbx.CIFColumn(pdbx.CIFData(values), mask)
    return extended

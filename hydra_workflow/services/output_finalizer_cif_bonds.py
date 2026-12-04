"""mmCIF bond categories of the result: _chem_comp_bond and _struct_conn from
the final bond list, and _chem_comp_atom. Called by
services.output_finalizer_cif."""

from typing import Any

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
# private helpers of biotite==1.2.0 (pinned): the BondType -> chem_comp_bond
# order mapping and the struct_conn writer that pdbx.set_structure uses
from biotite.structure.io.pdbx.convert import (
    COMP_BOND_TYPE_TO_ORDER,
    _set_inter_residue_bonds,
)

from hydra_workflow.services.histidine_tautomers import HISTIDINE_RESIDUE_NAMES
from hydra_workflow.services.input_metadata import (
    atom_site_identities,
    struct_conn_partners,
    take_category_rows,
)
from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.output_finalizer_shared import AtomKey, BondEntry, atom_key


# copied struct_conn types whose partners are checked for hydrogens
_HYDROGEN_FORBIDDING_CONN_TYPES = ("disulf",)
# the five bonds of the imidazole ring of His, written as AROM in _chem_comp_bond
_HISTIDINE_RING_BONDS = frozenset(
    frozenset(pair) for pair in (
        ("CG", "ND1"), ("CG", "CD2"), ("ND1", "CE1"), ("CD2", "NE2"), ("CE1", "NE2"),
    )
)


def bonded_atoms(block: Any, bonds: list[BondEntry]) -> Any:
    """AtomArray of the atom_site rows (one per row, internal numbering)
    with the final bond list attached by atom key lookup. Bonds whose
    atoms are not found are counted in a warning (expected 0)."""

    atom_site = block["atom_site"]
    atoms = pdbx.get_structure(block, model=1, use_author_fields=True, altloc="all")
    if atoms.array_length() != atom_site.row_count:
        raise ValueError(
            f"atom_site has {atom_site.row_count} rows but model 1 has "
            f"{atoms.array_length()} atoms: cannot attach bonds"
        )
    index: dict[AtomKey, int] = {}
    for i, fields in enumerate(zip(
        atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
    )):
        key = atom_key(*fields)
        if key is not None:
            index.setdefault(key, i)

    pairs: list[tuple[int, int, int]] = []
    unmatched = 0
    for key_1, key_2, bond_type in bonds:
        atom_1 = index.get(atom_key(*key_1))
        atom_2 = index.get(atom_key(*key_2))
        if atom_1 is None or atom_2 is None:
            unmatched += 1
            continue
        pairs.append((atom_1, atom_2, int(bond_type)))
    atoms.bonds = struc.BondList(
        atoms.array_length(),
        np.array(pairs, dtype=np.int64).reshape(-1, 3),
    )
    logger.add(
        "Final bonds attached to the result atoms",
        level="WARNING" if unmatched else "INFO",
        bond_count=len(pairs),
        unmatched_bond_count=unmatched,
    )
    return atoms


def write_bonds(
    block: Any,
    atoms: Any | None,
    bond_categories: dict[str, Any],
) -> None:
    """_chem_comp_bond from the final bonds; _struct_conn from the
    input rows whose partners exist (with _struct_conn_type), or, if no
    input row is left, from the final inter-residue bonds."""

    atom_site = block["atom_site"]
    if atoms is not None:
        chem_comp_bond = _chem_comp_bond(atoms, atom_site)
        if chem_comp_bond is not None:
            block["chem_comp_bond"] = chem_comp_bond
        elif "chem_comp_bond" in block:
            del block["chem_comp_bond"]
        # the parent of chem_comp_bond (ordered_block moves it in front)
        chem_comp_atom = _chem_comp_atom(atoms, atom_site, chem_comp_bond)
        block["chem_comp_atom"] = chem_comp_atom
        _check_chem_comp_atom_complete(
            chem_comp_atom, atoms, atom_site, chem_comp_bond
        )

    input_struct_conn = bond_categories.get("struct_conn")
    struct_conn = (
        _existing_struct_conn_rows(input_struct_conn, atom_site)
        if input_struct_conn is not None else None
    )
    if struct_conn is not None:
        if atoms is not None:
            _warn_hydrogens_at_copied_bonds(struct_conn, atom_site, atoms)
        if "struct_conn_type" in bond_categories:
            block["struct_conn_type"] = bond_categories["struct_conn_type"]
    elif atoms is not None:
        # labels already restored, biotite reads the partner fields per row
        struct_conn = _set_inter_residue_bonds(atoms, atom_site)
        logger.add(
            "No input struct_conn rows, inter-residue bonds written from the final bond list",
            row_count=struct_conn.row_count if struct_conn is not None else 0,
        )
    else:
        # no bond information: keep the file's struct_conn as written
        return

    if struct_conn is not None:
        block["struct_conn"] = struct_conn
    elif "struct_conn" in block:
        del block["struct_conn"]


def _component_atom_ids(atoms: Any, atom_site: Any) -> tuple[np.ndarray, np.ndarray]:
    """(comp_id, atom_id) per atom_site row: label_comp_id / label_atom_id,
    or the residue / atom names when the label columns are missing."""

    comp_ids = (
        atom_site["label_comp_id"].as_array(str) if "label_comp_id" in atom_site
        else atoms.res_name
    )
    atom_ids = (
        atom_site["label_atom_id"].as_array(str) if "label_atom_id" in atom_site
        else atoms.atom_name
    )
    return comp_ids, atom_ids


def _chem_comp_atom(atoms: Any, atom_site: Any, chem_comp_bond: Any | None) -> Any:
    """One row per (comp_id, atom_id) of atom_site, the union over all
    instances of each comp_id, in order of first appearance. The aromatic
    flag is 'Y' when the atom is in a _chem_comp_bond row flagged 'Y'
    (the union of the aromatic intra-residue bonds; on a bond type
    conflict, the type _chem_comp_bond writes). No charge column:
    instances of one comp_id can differ in formal charge."""

    comp_ids, atom_ids = _component_atom_ids(atoms, atom_site)
    type_symbols = atom_site["type_symbol"].as_array(str)

    aromatic: set[tuple[str, str]] = set()
    if chem_comp_bond is not None:
        flags = chem_comp_bond["pdbx_aromatic_flag"]
        aromatic_rows = (flags.as_array(str) == "Y") & (
            flags.mask is None or flags.mask.array == pdbx.MaskValue.PRESENT
        )
        bond_comp_ids = chem_comp_bond["comp_id"].as_array(str)[aromatic_rows]
        for column in ("atom_id_1", "atom_id_2"):
            aromatic.update(zip(
                bond_comp_ids, chem_comp_bond[column].as_array(str)[aromatic_rows]
            ))

    # comp_id -> atom_id -> type_symbol, both in order of first appearance
    components: dict[str, dict[str, str]] = {}
    conflicting: set[tuple[str, str]] = set()
    for comp_id, atom_id, symbol in zip(comp_ids, atom_ids, type_symbols):
        comp_id, atom_id, symbol = str(comp_id), str(atom_id), str(symbol)
        symbols = components.setdefault(comp_id, {})
        if atom_id not in symbols:
            symbols[atom_id] = symbol
        elif symbols[atom_id] != symbol:
            conflicting.add((comp_id, atom_id))
    if conflicting:
        logger.add(
            "Residues of the same comp_id differ in an atom type_symbol, the first one is written",
            level="WARNING",
            conflicting_atom_count=len(conflicting),
            comp_ids=sorted({comp_id for comp_id, _ in conflicting}),
        )

    rows = [
        (comp_id, atom_id, symbol)
        for comp_id, symbols in components.items()
        for atom_id, symbol in symbols.items()
    ]
    chem_comp_atom = pdbx.CIFCategory()
    chem_comp_atom["comp_id"] = np.array([row[0] for row in rows])
    chem_comp_atom["atom_id"] = np.array([row[1] for row in rows])
    chem_comp_atom["type_symbol"] = np.array([row[2] for row in rows])
    chem_comp_atom["pdbx_aromatic_flag"] = np.array(
        ["Y" if (row[0], row[1]) in aromatic else "N" for row in rows]
    )
    chem_comp_atom["pdbx_ordinal"] = np.arange(1, len(rows) + 1)
    logger.add(
        "chem_comp_atom written from the final atom_site",
        row_count=len(rows),
        comp_id_count=len(components),
        aromatic_atom_count=sum((row[0], row[1]) in aromatic for row in rows),
    )
    return chem_comp_atom


def _check_chem_comp_atom_complete(
    chem_comp_atom: Any, atoms: Any, atom_site: Any, chem_comp_bond: Any | None
) -> None:
    """Every (comp_id, atom_id) of atom_site and every (comp_id,
    atom_id_1/2) of _chem_comp_bond must be a _chem_comp_atom row
    (expected by construction, logged as an error otherwise)."""

    known = set(zip(
        chem_comp_atom["comp_id"].as_array(str),
        chem_comp_atom["atom_id"].as_array(str),
    ))
    required = set(zip(*_component_atom_ids(atoms, atom_site)))
    if chem_comp_bond is not None:
        bond_comp_ids = chem_comp_bond["comp_id"].as_array(str)
        for column in ("atom_id_1", "atom_id_2"):
            required.update(zip(bond_comp_ids, chem_comp_bond[column].as_array(str)))
    missing = {
        (str(comp_id), str(atom_id)) for comp_id, atom_id in required
    } - known
    if missing:
        logger.add(
            "atom_site / chem_comp_bond atoms missing from chem_comp_atom",
            level="ERROR",
            missing_atom_count=len(missing),
            comp_ids=sorted({comp_id for comp_id, _ in missing}),
        )


def _chem_comp_bond(atoms: Any, atom_site: Any) -> Any | None:
    """Union of the intra-residue bonds over all instances of each comp_id,
    one row per (comp_id, atom pair). Orders and aromatic flags map from
    BondType as in biotite's set_structure; ANY (and COORDINATION, which
    chem_comp_bond cannot express) is written as '?'. The His ring bonds
    are written as AROM (_aromatic_histidine_rings)."""

    comp_ids, atom_ids = _component_atom_ids(atoms, atom_site)
    bond_array = atoms.bonds.as_array()
    residue_starts = struc.get_residue_starts_for(
        atoms, bond_array[:, :2].flatten()
    ).reshape(-1, 2)

    rows: dict[tuple[str, frozenset[str]], tuple[str, str, str, int]] = {}
    conflicting: set[tuple[str, frozenset[str]]] = set()
    for (atom_1, atom_2, bond_type), (start_1, start_2) in zip(bond_array, residue_starts):
        if start_1 != start_2:
            continue
        comp_id = str(comp_ids[atom_1])
        name_1, name_2 = str(atom_ids[atom_1]), str(atom_ids[atom_2])
        key = (comp_id, frozenset((name_1, name_2)))
        if key not in rows:
            rows[key] = (comp_id, name_1, name_2, int(bond_type))
        elif rows[key][3] != int(bond_type):
            conflicting.add(key)
    if conflicting:
        logger.add(
            "Residues of the same comp_id differ in a bond type, the first one is written",
            level="WARNING",
            conflicting_bond_count=len(conflicting),
            comp_ids=sorted({comp_id for comp_id, _ in conflicting}),
        )
    if not rows:
        return None
    _aromatic_histidine_rings(rows)

    orders, aromatic_flags, masks = [], [], []
    for _, _, _, bond_type in rows.values():
        order = COMP_BOND_TYPE_TO_ORDER.get(struc.BondType(bond_type))
        orders.append(order[0] if order else "")
        aromatic_flags.append(order[1] if order else "")
        masks.append(pdbx.MaskValue.PRESENT if order else pdbx.MaskValue.MISSING)
    mask = np.array(masks, dtype=np.uint8)

    chem_comp_bond = pdbx.CIFCategory()
    chem_comp_bond["comp_id"] = np.array([row[0] for row in rows.values()])
    chem_comp_bond["atom_id_1"] = np.array([row[1] for row in rows.values()])
    chem_comp_bond["atom_id_2"] = np.array([row[2] for row in rows.values()])
    chem_comp_bond["value_order"] = pdbx.CIFColumn(pdbx.CIFData(np.array(orders)), mask)
    chem_comp_bond["pdbx_aromatic_flag"] = pdbx.CIFColumn(
        pdbx.CIFData(np.array(aromatic_flags)), mask
    )
    chem_comp_bond["pdbx_ordinal"] = np.arange(1, len(rows) + 1)
    logger.add(
        "chem_comp_bond written from the final bonds",
        row_count=len(rows),
        comp_id_count=len({row[0] for row in rows.values()}),
        unknown_order_count=int((mask != pdbx.MaskValue.PRESENT).sum()),
    )
    return chem_comp_bond


def _aromatic_histidine_rings(
    rows: dict[tuple[str, frozenset[str]], tuple[str, str, str, int]],
) -> None:
    """Write the ring bonds of His components as AROM (aromatic, no
    Kekulé order). All tautomers share one HIS component: the CCD Kekulé
    form (ND1=CE1) fits HIE and HIP but not a neutral HID (H on ND1,
    ND1 0 / NE2 0), so it is written for no tautomer. Changes rows in place."""

    changed = 0
    for key, (comp_id, name_1, name_2, bond_type) in rows.items():
        if comp_id in HISTIDINE_RESIDUE_NAMES and key[1] in _HISTIDINE_RING_BONDS:
            rows[key] = (comp_id, name_1, name_2, int(struc.BondType.AROMATIC))
            changed += bond_type != struc.BondType.AROMATIC
    if changed:
        logger.add("chem_comp_bond: histidine ring bonds written as AROM", bond_count=changed)


def _existing_struct_conn_rows(struct_conn: Any, atom_site: Any) -> Any | None:
    """Input struct_conn rows whose two partner atoms exist in the
    (restored) atom_site; the dropped ones are logged. None when no row is
    left."""

    keep = np.ones(struct_conn.row_count, dtype=bool)
    row_ids = (
        struct_conn["id"].as_array(str) if "id" in struct_conn
        else np.arange(1, struct_conn.row_count + 1).astype(str)
    )
    for partner in (1, 2):
        partners, use_auth = struct_conn_partners(struct_conn, partner)
        existing = set(atom_site_identities(atom_site, use_auth))
        for row, identity in enumerate(partners):
            if identity not in existing:
                keep[row] = False
                logger.add_warning(
                    f"Input struct_conn row {row_ids[row]} dropped: partner atom {identity[4]} is not in the result",
                    **_partner_residue_fields(identity, use_auth),
                )

    logger.add(
        "Input struct_conn rows copied to the result",
        input_row_count=struct_conn.row_count,
        copied_row_count=int(keep.sum()),
        dropped_row_count=int((~keep).sum()),
    )
    return take_category_rows(struct_conn, keep) if keep.any() else None


def _warn_hydrogens_at_copied_bonds(struct_conn: Any, atom_site: Any, atoms: Any) -> None:
    """Log copied disulf rows whose partner atom carries a hydrogen in the
    result (the bond and the hydrogen contradict each other). Logged only,
    the chemistry is not changed."""

    conn_types = struct_conn["conn_type_id"].as_array(str)
    row_ids = struct_conn["id"].as_array(str) if "id" in struct_conn else conn_types
    hydrogen_count = np.zeros(atoms.array_length(), dtype=int)
    is_hydrogen = atoms.element == "H"
    for atom_1, atom_2, _ in atoms.bonds.as_array():
        if is_hydrogen[atom_2]:
            hydrogen_count[atom_1] += 1
        if is_hydrogen[atom_1]:
            hydrogen_count[atom_2] += 1

    for partner in (1, 2):
        partners, use_auth = struct_conn_partners(struct_conn, partner)
        index = {
            identity: i
            for i, identity in reversed(list(enumerate(atom_site_identities(atom_site, use_auth))))
        }
        for row, identity in enumerate(partners):
            if str(conn_types[row]) not in _HYDROGEN_FORBIDDING_CONN_TYPES:
                continue
            atom = index.get(identity)
            if atom is not None and hydrogen_count[atom]:
                logger.add_warning(
                    f"Copied struct_conn row {row_ids[row]}: partner atom {identity[4]} carries a hydrogen the bond forbids",
                    **_partner_residue_fields(identity, use_auth),
                )


def _partner_residue_fields(identity: tuple[str, str, str, str, str], use_auth: bool) -> dict[str, object]:
    """Log data of a struct_conn partner, in the original numbering; label fields
    are no author identity, so only the name"""

    chain, seq, ins, comp, _atom = identity
    if not use_auth:
        return {"residue_name": comp}
    return original_residue_fields(comp, chain, seq, ins)

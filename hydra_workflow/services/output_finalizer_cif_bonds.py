"""mmCIF bond categories of the result: _chem_comp_bond and _struct_conn from
the final bond list, and _chem_comp_atom. Called by
services.output_finalizer_cif."""

from typing import Any

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
# private helpers of biotite==1.2.0 (pinned): the BondType -> chem_comp_bond
# and struct_conn mappings, the struct_conn writer that pdbx.set_structure
# uses and its filter of the canonical polymer links
from biotite.structure.io.pdbx.convert import (
    COMP_BOND_TYPE_TO_ORDER,
    PDBX_BOND_TYPE_TO_ORDER,
    PDBX_BOND_TYPE_TO_TYPE_ID,
    _filter_canonical_links,
    _set_inter_residue_bonds,
)

from hydra_workflow.services.histidine_tautomers import HISTIDINE_RESIDUE_NAMES
from hydra_workflow.services.input_metadata import (
    atom_site_identities,
    struct_conn_partners,
    take_category_rows,
)
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.output_finalizer_shared import (
    AtomKey,
    BondEntry,
    append_category_rows,
    atom_key,
)


# copied struct_conn types whose partners are checked for hydrogens
_HYDROGEN_FORBIDDING_CONN_TYPES = ("disulf",)
# the five bonds of the imidazole ring of His, written as AROM in _chem_comp_bond
_HISTIDINE_RING_BONDS = frozenset(
    frozenset(pair) for pair in (
        ("CG", "ND1"), ("CG", "CD2"), ("ND1", "CE1"), ("CD2", "NE2"), ("CE1", "NE2"),
    )
)


def _metal_ligand_pairs(
    metals: tuple[str, ...], ligands: tuple[str, ...]
) -> frozenset[frozenset[str]]:
    """every (metal, ligand) atom-name pair, unordered"""

    return frozenset(frozenset((metal, ligand)) for metal in metals for ligand in ligands)


# comp_id -> its intra-residue metal-ligand bonds written as metalc rows of
# _struct_conn instead of SING in _chem_comp_bond: the CCD
# Kekule form of HEM fits the porphyrinate charges of the curated ligand table
# (NA/NC -1, NB=C4B and ND=C1D 0) only without the four covalent N-Fe bonds.
# The Fe-S clusters: the ionic charges of the curated ligand table
# (S2-, Fe2+/Fe3+) fit only without the covalent Fe-S bonds of the CCD; every
# Fe-S name pair is listed, only the bonds the structure has are moved
_COORDINATION_BONDS = {
    "HEM": _metal_ligand_pairs(("FE",), ("NA", "NB", "NC", "ND")),
    "SF4": _metal_ligand_pairs(("FE1", "FE2", "FE3", "FE4"), ("S1", "S2", "S3", "S4")),
    "F3S": _metal_ligand_pairs(("FE1", "FE3", "FE4"), ("S1", "S2", "S3", "S4")),
    "FES": _metal_ligand_pairs(("FE1", "FE2"), ("S1", "S2")),
}
# the columns biotite's _set_inter_residue_bonds writes, for a _struct_conn
# made from coordination rows alone
_NEW_STRUCT_CONN_COLUMNS = (
    "id", "conn_type_id", "pdbx_value_order",
    "ptnr1_label_asym_id", "ptnr2_label_asym_id",
    "ptnr1_label_comp_id", "ptnr2_label_comp_id",
    "ptnr1_label_seq_id", "ptnr2_label_seq_id",
    "ptnr1_label_atom_id", "ptnr2_label_atom_id",
    "pdbx_ptnr1_PDB_ins_code", "pdbx_ptnr2_PDB_ins_code",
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
        code=EventCode.OUTPUT_BONDS_UNMATCHED,
    )
    return atoms


def write_bonds(
    block: Any,
    atoms: Any | None,
    bond_categories: dict[str, Any],
) -> None:
    """_chem_comp_bond from the final bonds; _struct_conn from the
    input rows whose partners exist (with _struct_conn_type) plus a row for
    every other final inter-residue bond, or, if no input row is
    left, from the final inter-residue bonds. The bonds of
    _COORDINATION_BONDS are written as metalc rows of _struct_conn. A covale row of
    the input whose bond is a double or triple bond in the final bond list gets that pdbx_value_order."""

    atom_site = block["atom_site"]
    if atoms is not None:
        atoms = _mark_coordination_bonds(atoms, atom_site)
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
        struct_conn_type = bond_categories.get("struct_conn_type")
        if atoms is not None:
            struct_conn, struct_conn_type = _add_missing_struct_conn_rows(
                struct_conn, struct_conn_type, atom_site, atoms
            )
            _warn_hydrogens_at_copied_bonds(struct_conn, atom_site, atoms)
            _set_link_value_orders(struct_conn, atom_site, atoms)
        if struct_conn_type is not None:
            block["struct_conn_type"] = struct_conn_type
    elif atoms is not None:
        # labels already restored, biotite reads the partner fields per row
        struct_conn = _set_inter_residue_bonds(atoms, atom_site)
        logger.add(
            "No input struct_conn rows, inter-residue bonds written from the final bond list",
            row_count=struct_conn.row_count if struct_conn is not None else 0,
        )
        # biotite writes inter-residue bonds only
        struct_conn, _ = _add_missing_struct_conn_rows(
            struct_conn, None, atom_site, atoms, coordination_only=True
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
            code=EventCode.OUTPUT_CHEM_COMP_INCONSISTENT,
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
            code=EventCode.OUTPUT_CHEM_COMP_ATOM_MISSING,
        )


def _mark_coordination_bonds(atoms: Any, atom_site: Any) -> Any:
    """atoms, or a copy whose intra-residue bonds listed in
    _COORDINATION_BONDS for their comp_id have the type COORDINATION
    (logged)"""

    comp_ids, atom_ids = _component_atom_ids(atoms, atom_site)
    bond_array = atoms.bonds.as_array()
    residue_starts = struc.get_residue_starts_for(
        atoms, bond_array[:, :2].flatten()
    ).reshape(-1, 2)
    marked = np.zeros(len(bond_array), dtype=bool)
    for row, ((atom_1, atom_2, _), (start_1, start_2)) in enumerate(
        zip(bond_array, residue_starts)
    ):
        pairs = _COORDINATION_BONDS.get(str(comp_ids[atom_1]))
        marked[row] = (
            pairs is not None
            and start_1 == start_2
            and frozenset((str(atom_ids[atom_1]), str(atom_ids[atom_2]))) in pairs
        )
    if not marked.any():
        return atoms
    bond_array[marked, 2] = struc.BondType.COORDINATION
    atoms = atoms.copy()
    atoms.bonds = struc.BondList(atoms.array_length(), bond_array)
    logger.add(
        "Cofactor metal-ligand bonds (HEM N-Fe, Fe-S clusters) written as metalc rows "
        "of struct_conn, not in chem_comp_bond",
        bond_count=int(marked.sum()),
        comp_ids=sorted({str(comp_ids[atom]) for atom in bond_array[marked, 0]}),
    )
    return atoms


def _chem_comp_bond(atoms: Any, atom_site: Any) -> Any | None:
    """Union of the intra-residue bonds over all instances of each comp_id,
    one row per (comp_id, atom pair). Orders and aromatic flags map from
    BondType as in biotite's set_structure; ANY is written as '?'.
    COORDINATION bonds, which chem_comp_bond cannot express, are left to
    _struct_conn. The His ring bonds are written as AROM
    (_aromatic_histidine_rings)."""

    comp_ids, atom_ids = _component_atom_ids(atoms, atom_site)
    bond_array = atoms.bonds.as_array()
    residue_starts = struc.get_residue_starts_for(
        atoms, bond_array[:, :2].flatten()
    ).reshape(-1, 2)

    rows: dict[tuple[str, frozenset[str]], tuple[str, str, str, int]] = {}
    conflicting: set[tuple[str, frozenset[str]]] = set()
    for (atom_1, atom_2, bond_type), (start_1, start_2) in zip(bond_array, residue_starts):
        if start_1 != start_2 or bond_type == struc.BondType.COORDINATION:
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
            code=EventCode.OUTPUT_CHEM_COMP_INCONSISTENT,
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
                    code=EventCode.OUTPUT_STRUCT_CONN_ROW_DROPPED,
                )

    logger.add(
        "Input struct_conn rows copied to the result",
        input_row_count=struct_conn.row_count,
        copied_row_count=int(keep.sum()),
        dropped_row_count=int((~keep).sum()),
    )
    return take_category_rows(struct_conn, keep) if keep.any() else None


def _add_missing_struct_conn_rows(
    struct_conn: Any | None,
    struct_conn_type: Any | None,
    atom_site: Any,
    atoms: Any,
    coordination_only: bool = False,
) -> tuple[Any | None, Any | None]:
    """(struct_conn, struct_conn_type) with one row more per final
    inter-residue bond and per intra-residue coordination bond
    (_COORDINATION_BONDS) that no struct_conn row declares (the
    inter-residue ones are the bonds the PDB result has as CONECT records:
    crosslinks found by distance, diselenides); coordination_only:
    the intra-residue coordination bonds alone. Peptide / phosphodiester
    links between adjacent canonical residues get no row, as in biotite's
    writer. conn_type_id: disulf for S-S, otherwise biotite's type for the
    bond (covale; metalc for a coordination bond); a conn_type_id new to
    struct_conn_type gets a row there. struct_conn None: a new category with
    the columns of biotite's writer. Unchanged when no bond is missing."""

    bond_array = atoms.bonds.as_array()
    residue_starts = struc.get_residue_starts_for(
        atoms, bond_array[:, :2].flatten()
    ).reshape(-1, 2)
    inter_residue = residue_starts[:, 0] != residue_starts[:, 1]
    intra_coordination = ~inter_residue & (bond_array[:, 2] == struc.BondType.COORDINATION)
    intra_pairs = {frozenset(map(int, pair)) for pair in bond_array[intra_coordination, :2]}
    bond_array = bond_array[
        intra_coordination if coordination_only else inter_residue | intra_coordination
    ]
    bond_array = bond_array[~_filter_canonical_links(atoms, bond_array)]
    if len(bond_array) == 0:
        return struct_conn, struct_conn_type

    # atom_site rows of the two partners of every struct_conn row (-1: not found)
    partner_rows: list[list[int]] = [[], []]
    for partner in (1, 2) if struct_conn is not None else ():
        partners, use_auth = struct_conn_partners(struct_conn, partner)
        index: dict[tuple[str, str, str, str, str], int] = {}
        for row, identity in enumerate(atom_site_identities(atom_site, use_auth)):
            index.setdefault(identity, row)
        partner_rows[partner - 1] = [index.get(identity, -1) for identity in partners]
    declared = {frozenset(pair) for pair in zip(*partner_rows)}

    elements = np.char.upper(atoms.element.astype(str))
    missing = []
    for atom_1, atom_2, bond_type in sorted(
        (int(min(i, j)), int(max(i, j)), int(t)) for i, j, t in bond_array
    ):
        if frozenset((atom_1, atom_2)) in declared:
            continue
        bond_type = struc.BondType(bond_type)
        conn_type = (
            "disulf" if elements[atom_1] == elements[atom_2] == "S"
            else PDBX_BOND_TYPE_TO_TYPE_ID[bond_type]
        )
        missing.append((atom_1, atom_2, bond_type, conn_type))
    if not missing:
        return struct_conn, struct_conn_type

    columns = (
        list(struct_conn.keys()) if struct_conn is not None else list(_NEW_STRUCT_CONN_COLUMNS)
    )
    row_ids = (
        struct_conn["id"].as_array(str) if struct_conn is not None and "id" in struct_conn
        else np.array([], dtype=str)
    )
    rows = []
    for atom_1, atom_2, bond_type, conn_type in missing:
        row_id = _next_struct_conn_id(row_ids, conn_type)
        row_ids = np.append(row_ids, row_id)
        distance = float(np.linalg.norm(atoms.coord[atom_1] - atoms.coord[atom_2]))
        order = PDBX_BOND_TYPE_TO_ORDER.get(bond_type, "")
        values: dict[str, tuple[str, Any]] = {
            "id": (row_id, pdbx.MaskValue.PRESENT),
            "conn_type_id": (conn_type, pdbx.MaskValue.PRESENT),
            "pdbx_dist_value": (f"{distance:.3f}", pdbx.MaskValue.PRESENT),
            "pdbx_value_order": (
                (order, pdbx.MaskValue.PRESENT) if order else ("", pdbx.MaskValue.MISSING)
            ),
        }
        for partner, atom in ((1, atom_1), (2, atom_2)):
            values[f"ptnr{partner}_symmetry"] = ("1_555", pdbx.MaskValue.PRESENT)
            for column, source in _STRUCT_CONN_PARTNER_COLUMNS.items():
                values[column.format(n=partner)] = _atom_site_value(atom_site, source, atom)
        rows.append({
            name: values.get(name, ("", pdbx.MaskValue.MISSING)) for name in columns
        })
        kind = (
            "Intra-residue coordination bond added to struct_conn"
            if frozenset((atom_1, atom_2)) in intra_pairs
            else "Inter-residue bond missing from the input struct_conn added"
        )
        logger.add(
            f"{kind} as {row_id}: "
            f"{_atom_site_label(atom_site, atom_1)} - {_atom_site_label(atom_site, atom_2)}, "
            f"{distance:.2f} A",
            level="INFO",
            conn_type_id=conn_type,
            distance=round(distance, 3),
        )

    if struct_conn is not None:
        struct_conn = append_category_rows(struct_conn, rows)
    else:
        struct_conn = pdbx.CIFCategory()
        for name in columns:
            struct_conn[name] = pdbx.CIFColumn(
                pdbx.CIFData(np.array([row[name][0] for row in rows], dtype=str)),
                np.array([row[name][1] for row in rows], dtype=np.uint8),
            )
    if struct_conn_type is not None and "id" in struct_conn_type:
        known_types = set(struct_conn_type["id"].as_array(str))
        new_types = sorted({conn_type for *_, conn_type in missing} - known_types)
        if new_types:
            struct_conn_type = append_category_rows(struct_conn_type, [
                {
                    name: (conn_type, pdbx.MaskValue.PRESENT) if name == "id"
                    else ("", pdbx.MaskValue.MISSING)
                    for name in struct_conn_type.keys()
                }
                for conn_type in new_types
            ])
    logger.add(
        "Bonds missing from struct_conn added",
        added_row_count=len(rows),
        intra_residue_coordination_row_count=sum(
            frozenset((atom_1, atom_2)) in intra_pairs for atom_1, atom_2, *_ in missing
        ),
    )
    return struct_conn, struct_conn_type


# struct_conn partner column ({n}: 1 or 2) -> atom_site column it is copied from
_STRUCT_CONN_PARTNER_COLUMNS = {
    "ptnr{n}_label_asym_id": "label_asym_id",
    "ptnr{n}_label_comp_id": "label_comp_id",
    "ptnr{n}_label_seq_id": "label_seq_id",
    "ptnr{n}_label_atom_id": "label_atom_id",
    "pdbx_ptnr{n}_label_alt_id": "label_alt_id",
    "pdbx_ptnr{n}_PDB_ins_code": "pdbx_PDB_ins_code",
    "ptnr{n}_auth_asym_id": "auth_asym_id",
    "ptnr{n}_auth_comp_id": "auth_comp_id",
    "ptnr{n}_auth_seq_id": "auth_seq_id",
}


def _next_struct_conn_id(row_ids: np.ndarray, conn_type: str) -> str:
    """conn_type followed by 1 + the highest number of the ids of that form"""

    numbers = [
        int(row_id[len(conn_type):])
        for row_id in row_ids
        if row_id.startswith(conn_type) and row_id[len(conn_type):].isdigit()
    ]
    return f"{conn_type}{max(numbers, default=0) + 1}"


def _atom_site_value(atom_site: Any, name: str, row: int) -> tuple[str, Any]:
    """(value, MaskValue) of an atom_site cell; missing ('?') without the column"""

    if name not in atom_site:
        return "", pdbx.MaskValue.MISSING
    column = atom_site[name]
    mask = (
        column.mask.array[row] if column.mask is not None else pdbx.MaskValue.PRESENT
    )
    return str(column.data.array[row]), mask


def _atom_site_label(atom_site: Any, row: int) -> str:
    """chain/comp_id seq_id ins_code/atom_id of an atom_site row, author fields first"""

    def value(*names: str) -> str:
        for name in names:
            text, mask = _atom_site_value(atom_site, name, row)
            if mask == pdbx.MaskValue.PRESENT:
                return text
        return ""

    return (
        f"{value('auth_asym_id', 'label_asym_id')}/{value('label_comp_id', 'auth_comp_id')} "
        f"{value('auth_seq_id', 'label_seq_id')}{value('pdbx_PDB_ins_code')}/"
        f"{value('label_atom_id', 'auth_atom_id')}"
    )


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
                    code=EventCode.OUTPUT_STRUCT_CONN_HYDROGEN_CONFLICT,
                )


#: pdbx_value_order of a copied covale row whose bond is a multiple bond in the final bond list
_LINK_VALUE_ORDERS = {
    struc.BondType.DOUBLE: "doub",
    struc.BondType.AROMATIC_DOUBLE: "doub",
    struc.BondType.TRIPLE: "trip",
    struc.BondType.AROMATIC_TRIPLE: "trip",
}


def _set_link_value_orders(struct_conn: Any, atom_site: Any, atoms: Any) -> None:
    """Set pdbx_value_order of copied covale rows whose bond is a double or
    triple bond in the final bond list (the C=N link of a Schiff base,
    covalent-anchor rule H1). Other rows and values are left as copied."""

    conn_types = struct_conn["conn_type_id"].as_array(str)
    rows = [row for row, conn_type in enumerate(conn_types) if str(conn_type).lower().startswith("covale")]
    if not rows:
        return
    indices = []
    for partner in (1, 2):
        partners, use_auth = struct_conn_partners(struct_conn, partner)
        index = {
            identity: i
            for i, identity in reversed(list(enumerate(atom_site_identities(atom_site, use_auth))))
        }
        indices.append([index.get(identity) for identity in partners])
    updates: dict[int, str] = {}
    for row in rows:
        atom_1, atom_2 = indices[0][row], indices[1][row]
        if atom_1 is None or atom_2 is None:
            continue
        neighbours, bond_types = atoms.bonds.get_bonds(atom_1)
        match = bond_types[neighbours == atom_2]
        if len(match):
            order = _LINK_VALUE_ORDERS.get(struc.BondType(int(match[0])))
            if order is not None:
                updates[row] = order
    if not updates:
        return
    count = struct_conn.row_count
    if "pdbx_value_order" in struct_conn:
        column = struct_conn["pdbx_value_order"]
        values = np.asarray(column.data.array).astype(str).astype(object)
        mask = (
            np.asarray(column.mask.array, dtype=np.uint8).copy()
            if column.mask is not None
            else np.full(count, pdbx.MaskValue.PRESENT, dtype=np.uint8)
        )
    else:
        values = np.full(count, "", dtype=object)
        mask = np.full(count, pdbx.MaskValue.MISSING, dtype=np.uint8)
    for row, order in updates.items():
        values[row] = order
        mask[row] = pdbx.MaskValue.PRESENT
    struct_conn["pdbx_value_order"] = pdbx.CIFColumn(pdbx.CIFData(values.astype(str)), mask)
    logger.add(
        "Value order of covalent struct_conn rows set from the final bonds",
        row_count=len(updates),
    )


def _partner_residue_fields(identity: tuple[str, str, str, str, str], use_auth: bool) -> dict[str, object]:
    """Log data of a struct_conn partner, in the original numbering; label fields
    are no author identity, so only the name"""

    chain, seq, ins, comp, _atom = identity
    if not use_auth:
        return {"residue_name": comp}
    return original_residue_fields(comp, chain, seq, ins)

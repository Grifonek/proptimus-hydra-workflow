"""mmCIF result finalization: the atom_site columns (formal charges,
occupancy, residue identity and labels, B-factors, ids), the input's entity,
metadata and residue scheme categories and the category order. The bond categories are in services.output_finalizer_cif_bonds.
Called by services.output_finalizer.OutputFinalizer."""

from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io.pdbx as pdbx
from biotite.structure.info import get_from_ccd

from hydra_workflow.services.input_metadata import (
    BOND_CATEGORIES,
    DEFAULT_BLOCK_NAME,
    ENTITY_CATEGORIES,
    METADATA_CATEGORIES,
    SCHEME_CATEGORIES,
    anisotrop_site_column,
    normalize_ins_code,
    take_category_rows,
)
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.output_finalizer_cif_bonds import bonded_atoms, write_bonds
from hydra_workflow.services.output_finalizer_shared import (
    AtomKey,
    BFactorLookup,
    BondEntry,
    OccupancyLookup,
    ResidueLookup,
    append_category_rows,
    atom_key,
    heavy_parents,
    match_b_factors,
    match_charge_sources,
    match_charges,
    match_occupancies,
    original_residues,
    residue_key,
)


# atom_site label columns restored from residue_map.json
_LABEL_COLUMNS = ("label_asym_id", "label_entity_id", "label_seq_id")
# input categories fitted to the result instead of copied verbatim
_FITTED_CATEGORIES = ("chem_comp", "atom_type")
# category order of the CIF result; categories not listed follow in
# their current order
_CIF_CATEGORY_ORDER = (
    "entry", "struct", "cell", "symmetry",
    *ENTITY_CATEGORIES,
    "chem_comp", "atom_sites", "atom_type", "atom_site", "atom_site_anisotrop",
)


def finalize_cif(
    path: Path,
    charge_lookup: dict[AtomKey, int] | None,
    residue_lookup: ResidueLookup | None = None,
    preserved_categories: tuple[str, dict[str, Any]] | None = None,
    bonds: list[BondEntry] | None = None,
    b_factor_lookup: BFactorLookup | None = None,
    source_lookup: dict[AtomKey, int] | None = None,
    anisotrop: tuple[list[str], dict[AtomKey, list[str]]] | None = None,
    occupancy_lookup: OccupancyLookup | None = None,
) -> list[int] | None:
    """Returns the charge source code per atom_site row of the first block
    with atoms when source_lookup is given, else None. anisotrop: the
    input's _atom_site_anisotrop columns and data values per original atom key.
    occupancy_lookup: input occupancy per original atom key; None (no
    atom_b_factors.json or a version 1 file of an older run) writes 1.0, as
    HYDRA did before the occupancy was captured."""

    block_name, preserved_categories = preserved_categories or (DEFAULT_BLOCK_NAME, {})
    preserved_categories = dict(preserved_categories)
    bond_categories = {
        name: preserved_categories.pop(name)
        for name in BOND_CATEGORIES
        if name in preserved_categories
    }
    fitted_categories = {
        name: preserved_categories.pop(name)
        for name in _FITTED_CATEGORIES
        if name in preserved_categories
    }
    scheme_categories = {
        name: preserved_categories.pop(name)
        for name in SCHEME_CATEGORIES
        if name in preserved_categories
    }
    cif_file = pdbx.CIFFile.read(str(path))
    result_file = pdbx.CIFFile()
    charge_sources = None
    for name, block in cif_file.items():
        if "atom_site" not in block:
            result_file[name] = block
            continue
        atom_site = block["atom_site"]
        # atoms and bonds in the internal numbering, read before any edit
        atoms = bonded_atoms(block, bonds) if bonds is not None else None
        parents = (
            heavy_parents(*_atom_site_keys(atom_site), bonds) if bonds is not None else None
        )
        if source_lookup is not None and charge_sources is None:
            charge_sources = _match_charge_sources_cif(atom_site, source_lookup)
        if charge_lookup is not None:
            _write_formal_charges_cif(atom_site, charge_lookup)
        if residue_lookup is not None:
            originals = _restore_residue_identity_cif(atom_site, residue_lookup)
            _restore_labels_cif(atom_site, originals)
        # after the restore, keys are the original atom identities
        if b_factor_lookup is not None:
            _set_b_factors_cif(atom_site, b_factor_lookup, parents)
        if occupancy_lookup is not None:
            _set_occupancies_cif(atom_site, occupancy_lookup, parents)
        else:
            _set_full_occupancy_cif(atom_site)
        if preserved_categories:
            _insert_preserved_categories(block, preserved_categories)
        if any(name in preserved_categories for name in ENTITY_CATEGORIES):
            _check_label_consistency(block)
        # after the restore, struct_conn rows match the original identities
        write_bonds(block, atoms, bond_categories)
        # after the restore, scheme rows match the original author identities
        _write_schemes_cif(block, scheme_categories)
        # from the final label_comp_id / type_symbol and _chem_comp_bond
        _write_metadata_cif(block, fitted_categories, block_name)
        # _atom_site.id is the category key, renumber 1..N in file order
        _set_cif_column(
            atom_site, "id", np.arange(1, atom_site.row_count + 1)
        )
        if anisotrop is not None:
            # after the restore and the id renumbering
            _write_anisotrop_cif(block, *anisotrop)
        result_file[block_name] = _ordered_block(block)
    result_file.write(str(path))
    return charge_sources


# --------- atom_site columns ---------
def _atom_site_keys(atom_site: Any) -> tuple[list[AtomKey | None], np.ndarray]:
    """Atom key and element per atom_site row, keyed by the author fields as
    biotite reads them."""

    def column(*names: str) -> np.ndarray:
        for name in names:
            if name in atom_site:
                return atom_site[name].as_array(str)
        return np.full(atom_site.row_count, "")

    keys = [
        atom_key(*fields)
        for fields in zip(
            column("auth_asym_id", "label_asym_id"),
            column("auth_seq_id", "label_seq_id"),
            column("pdbx_PDB_ins_code"),
            column("auth_comp_id", "label_comp_id"),
            column("auth_atom_id", "label_atom_id"),
        )
    ]
    return keys, column("type_symbol")


def _match_charge_sources_cif(atom_site: Any, source_lookup: dict[AtomKey, int]) -> list[int]:
    keys, elements = _atom_site_keys(atom_site)
    return match_charge_sources(keys, elements, source_lookup)


def _write_formal_charges_cif(atom_site: Any, charge_lookup: dict[AtomKey, int]) -> None:
    """Add or replace _atom_site.pdbx_formal_charge (integers, 0 for
    neutral atoms). Keys use the author fields, as biotite reads them."""

    keys, elements = _atom_site_keys(atom_site)
    charges = match_charges(keys, elements, charge_lookup)
    _set_cif_column(atom_site, "pdbx_formal_charge", charges)


def _set_full_occupancy_cif(atom_site: Any) -> None:
    """Occupancy 1.0 on every row (no input occupancies: recompute of a run
    with a version 1 atom_b_factors.json). Adds the column if missing."""

    _set_cif_column(
        atom_site, "occupancy", np.full(atom_site.row_count, 1.0)
    )


def _restore_residue_identity_cif(
    atom_site: Any, lookup: ResidueLookup
) -> list[dict[str, Any] | None]:
    """Original auth_asym_id, auth_seq_id and pdbx_PDB_ins_code.
    Returns the original identity per atom row (None: kept internal)."""

    def column(*names: str) -> np.ndarray:
        for name in names:
            if name in atom_site:
                return atom_site[name].as_array(str)
        return np.full(atom_site.row_count, "")

    chains = column("auth_asym_id", "label_asym_id")
    seq_ids = column("auth_seq_id", "label_seq_id")
    ins_codes = column("pdbx_PDB_ins_code")
    keys = [residue_key(*fields) for fields in zip(chains, seq_ids, ins_codes)]
    originals = original_residues(keys, lookup)

    new_chains, new_seq_ids, new_ins_codes = [], [], []
    for chain, seq_id, ins, original in zip(chains, seq_ids, ins_codes, originals):
        if original is None:
            new_chains.append(str(chain))
            new_seq_ids.append(str(seq_id))
            new_ins_codes.append(normalize_ins_code(ins) or "?")
        else:
            new_chains.append(str(original["auth_asym_id"]))
            new_seq_ids.append(str(original["auth_seq_id"]))
            new_ins_codes.append(original["pdbx_PDB_ins_code"] or "?")
    _set_cif_column(atom_site, "auth_asym_id", np.array(new_chains))
    _set_cif_column(atom_site, "auth_seq_id", np.array(new_seq_ids))
    _set_cif_column(atom_site, "pdbx_PDB_ins_code", np.array(new_ins_codes))
    return originals


def _restore_labels_cif(atom_site: Any, originals: list[dict[str, Any] | None]) -> None:
    """Original label_asym_id, label_entity_id and label_seq_id per
    residue (CIF input only). Hydrogens and added atoms inherit their
    residue's labels. Residues without original labels keep the computed
    ones. A null label_seq_id (non-polymer) is written as '.'."""

    def has_labels(original: dict[str, Any] | None) -> bool:
        # PDB input has no label fields; '.' means the capture found none
        return original is not None and str(
            original.get("label_asym_id", ".")
        ).strip() not in ("", ".", "?")

    labeled = [has_labels(original) for original in originals]
    if not any(labeled):
        logger.add("No original label fields, the computed labels are kept")
        return

    for name in _LABEL_COLUMNS:
        computed = (
            atom_site[name].as_array(str) if name in atom_site
            else np.full(atom_site.row_count, ".")
        )
        labels = np.array([
            str(original[name]).strip() or "." if is_labeled else str(value)
            for original, is_labeled, value in zip(originals, labeled, computed)
        ])
        # '.' and '?' are written unquoted, as deposited, never as a number
        mask = np.select(
            [labels == ".", labels == "?"],
            [pdbx.MaskValue.INAPPLICABLE, pdbx.MaskValue.MISSING],
            pdbx.MaskValue.PRESENT,
        )
        _set_cif_column(atom_site, name, labels, mask)

    # residues are counted by their (restored) author identity
    computed_label_residues = {
        fields
        for fields, is_labeled in zip(
            zip(*(
                atom_site[name].as_array(str)
                for name in ("auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code")
            )),
            labeled,
        )
        if not is_labeled
    }
    if computed_label_residues:
        logger.add(
            "Residues without original label fields keep the computed labels",
            level="INFO",  # residues without an original identity, each one a WARNING of the residue map
            residue_count=len(computed_label_residues),
        )


def _set_b_factors_cif(
    atom_site: Any, lookup: BFactorLookup, parents: list[int | None] | None
) -> None:
    """B_iso_or_equiv from the input (see match_b_factors), never '?'. Run
    after the residue restore, so the author fields hold the original identity."""

    keys, elements = _atom_site_keys(atom_site)
    values = match_b_factors(keys, elements, lookup, parents)
    _set_cif_column(atom_site, "B_iso_or_equiv", np.array([repr(value) for value in values]))


def _set_occupancies_cif(
    atom_site: Any, lookup: OccupancyLookup, parents: list[int | None] | None
) -> None:
    """occupancy from the input (see match_occupancies), never '?'. Run after
    the residue restore, so the author fields hold the original identity."""

    keys, elements = _atom_site_keys(atom_site)
    values = match_occupancies(keys, elements, lookup, parents)
    _set_cif_column(atom_site, "occupancy", np.array([repr(value) for value in values]))


def _write_anisotrop_cif(
    block: Any, columns: list[str], lookup: dict[AtomKey, list[str]]
) -> None:
    """_atom_site_anisotrop with one row per atom_site row whose original
    identity has input data: the data columns verbatim, the identity columns
    from the result's atom_site row. Replaces any category of that name."""

    atom_site = block["atom_site"]
    keys, _ = _atom_site_keys(atom_site)
    rows = np.array([i for i, key in enumerate(keys) if key in lookup], dtype=int)
    values = [lookup[keys[i]] for i in rows]
    category = pdbx.CIFCategory()
    data_index = 0
    for name in columns:
        site_name = anisotrop_site_column(name)
        if site_name is None:
            data = np.array([row[data_index] for row in values], dtype=str)
            data_index += 1
            mask = np.array([
                pdbx.MaskValue.MISSING if value == "?"
                else pdbx.MaskValue.INAPPLICABLE if value == "."
                else pdbx.MaskValue.PRESENT
                for value in data
            ], dtype=np.uint8)
        elif site_name in atom_site:
            column = atom_site[site_name]
            data = column.as_array(str)[rows]
            mask = column.mask.array[rows] if column.mask is not None else None
        else:
            data = np.full(len(rows), "?")
            mask = np.full(len(rows), pdbx.MaskValue.MISSING, dtype=np.uint8)
        category[name] = pdbx.CIFColumn(pdbx.CIFData(data), mask)
    if "atom_site_anisotrop" in block:
        del block["atom_site_anisotrop"]
    if len(rows):
        block["atom_site_anisotrop"] = category
    logger.add(
        "Input anisotropic data written",
        row_count=len(rows),
        unmatched_input_atom_count=len(lookup) - len({keys[i] for i in rows}),
    )


def _set_cif_column(category: Any, name: str, values: Any, mask: Any = None) -> None:
    """Replace one column of a CIF category, leaving the others untouched."""

    if len(values) != category.row_count:
        raise ValueError(
            f"Column '{name}' needs {category.row_count} values, got {len(values)}"
        )
    category[name] = pdbx.CIFColumn(pdbx.CIFData(values), mask)


# --------- entity categories ---------
def _insert_preserved_categories(block: Any, categories: dict[str, Any]) -> None:
    """Copy the input's entity and metadata categories verbatim,
    replacing any of the same name."""

    for name, category in categories.items():
        block[name] = category
    logger.add("Input categories copied to the result", categories=list(categories))


def _check_label_consistency(block: Any) -> None:
    """Every label_entity_id of atom_site exists in _entity, every
    (label_asym_id, label_entity_id) pair in _struct_asym. Logged only."""

    atom_site = block["atom_site"]
    if "label_asym_id" not in atom_site or "label_entity_id" not in atom_site:
        return
    used = set(zip(
        atom_site["label_asym_id"].as_array(str),
        atom_site["label_entity_id"].as_array(str),
    ))
    entities = (
        set(block["entity"]["id"].as_array(str)) if "entity" in block else set()
    )
    asym_pairs = (
        set(zip(
            block["struct_asym"]["id"].as_array(str),
            block["struct_asym"]["entity_id"].as_array(str),
        ))
        if "struct_asym" in block and "entity_id" in block["struct_asym"]
        else set()
    )
    missing_entities = sorted({entity for _, entity in used} - entities)
    missing_pairs = sorted(used - asym_pairs)
    if missing_entities or missing_pairs:
        logger.add(
            "atom_site labels without a parent in _entity / _struct_asym",
            level="WARNING",
            missing_entity_ids=missing_entities,
            missing_asym_entity_pairs=[list(pair) for pair in missing_pairs],
            code=EventCode.OUTPUT_ATOM_SITE_LABELS_ORPHAN,
        )
    else:
        logger.add(
            "atom_site labels consistent with _entity and _struct_asym",
            label_asym_entity_pair_count=len(used),
        )


# --------- residue schemes ---------
def _write_schemes_cif(block: Any, scheme_categories: dict[str, Any]) -> None:
    """The input's _pdbx_poly_seq_scheme, _pdbx_nonpoly_scheme and
    _pdbx_branch_scheme (only when present), reconciled with the result's
    atom_site by author identity (see _scheme_keys).
    poly_seq_scheme: a matched row the input did not model gets its author
    fields filled, an unmatched row the input modelled gets '?'. nonpoly_scheme
    and branch_scheme: unmatched rows are dropped. Result residues without a
    row are logged only."""

    if not scheme_categories:
        logger.add("Input has no residue scheme categories, the result gets none")
        return
    atom_site = block["atom_site"]

    def column(*names: str) -> np.ndarray:
        for name in names:
            if name in atom_site:
                return atom_site[name].as_array(str)
        return np.full(atom_site.row_count, ".")

    # (auth_asym_id, auth_seq_id, pdbx_PDB_ins_code, auth_comp_id) of the result
    present = {
        (str(chain).strip(), str(seq).strip(), normalize_ins_code(ins), str(comp).strip())
        for chain, seq, ins, comp in zip(
            column("auth_asym_id", "label_asym_id"),
            column("auth_seq_id", "label_seq_id"),
            column("pdbx_PDB_ins_code"),
            column("auth_comp_id", "label_comp_id"),
        )
    }
    covered: set[tuple[str, str, str, str]] = set()

    for name, category in scheme_categories.items():
        keys = _scheme_keys(category, name)
        covered.update(keys)
        matched = np.array([key in present for key in keys], dtype=bool)
        if name == "pdbx_poly_seq_scheme":
            # a copy: the preserved category stays unchanged for other blocks
            category = _reconcile_poly_seq_scheme(
                take_category_rows(category, np.ones(category.row_count, dtype=bool)),
                matched,
            )
        else:
            logger.add(
                f"Input _{name} reconciled with the result",
                input_row_count=category.row_count,
                copied_row_count=int(matched.sum()),
                dropped_row_count=int((~matched).sum()),
            )
            for key, m in zip(keys, matched):
                if not m:
                    logger.add_warning(
                        f"Input _{name} row dropped: the residue is not in the result",
                        **_scheme_residue_fields(key),
                        code=EventCode.OUTPUT_SCHEME_ROW_DROPPED,
                    )
            if not matched.any():
                continue
            category = take_category_rows(category, matched)
        block[name] = category

    for key in sorted(present - covered):
        logger.add_warning(
            "Residue has no residue scheme row (no row added)",
            **_scheme_residue_fields(key),
            code=EventCode.OUTPUT_SCHEME_ROW_MISSING,
        )


def _scheme_residue_fields(key: tuple[str, str, str, str]) -> dict[str, object]:
    """Log data of a (chain, seq, ins, comp) scheme key, in the original numbering"""

    chain, seq, ins, comp = key
    return original_residue_fields(comp, chain, seq, ins)


def _scheme_keys(
    category: Any, name: str = "pdbx_poly_seq_scheme"
) -> list[tuple[str, str, str, str]]:
    """(pdb_strand_id, pdb_seq_num, pdb_ins_code, mon_id) per scheme row,
    comparable to the (auth_asym_id, auth_seq_id, pdbx_PDB_ins_code,
    auth_comp_id) of atom_site. _pdbx_branch_scheme has no strand id and no
    insertion code: its atom_site author identity is (pdb_asym_id,
    pdb_seq_num, '', pdb_mon_id); its auth_* columns are the legacy PDB
    format numbering, not atom_site's."""

    def column(name: str) -> np.ndarray:
        return (
            category[name].as_array(str) if name in category
            else np.full(category.row_count, ".")
        )

    if name == "pdbx_branch_scheme":
        chains = column("pdb_asym_id")
        comps = column("pdb_mon_id" if "pdb_mon_id" in category else "mon_id")
    else:
        chains, comps = column("pdb_strand_id"), column("mon_id")
    return [
        (str(chain).strip(), str(seq).strip(), normalize_ins_code(ins), str(comp).strip())
        for chain, seq, ins, comp in zip(
            chains, column("pdb_seq_num"), column("pdb_ins_code"), comps,
        )
    ]


def _reconcile_poly_seq_scheme(category: Any, matched: np.ndarray) -> Any:
    """Fill auth_seq_num, pdb_mon_id and auth_mon_id of matched rows
    the input did not model (from pdb_seq_num / mon_id); set them to '?' in
    unmatched rows the input modelled. Other rows stay verbatim."""

    author_fields = ("auth_seq_num", "pdb_mon_id", "auth_mon_id")
    sources = {"auth_seq_num": "pdb_seq_num", "pdb_mon_id": "mon_id", "auth_mon_id": "mon_id"}
    if "auth_seq_num" in category:
        column = category["auth_seq_num"]
        modelled = (
            column.mask.array == pdbx.MaskValue.PRESENT if column.mask is not None
            else np.ones(category.row_count, dtype=bool)
        )
    else:
        modelled = np.zeros(category.row_count, dtype=bool)
    fill = matched & ~modelled
    unset = ~matched & modelled

    if fill.any() or unset.any():
        for name in author_fields:
            if name not in category or sources[name] not in category:
                continue
            column = category[name]
            values = column.as_array(str).astype(object)
            mask = (
                column.mask.array.copy() if column.mask is not None
                else np.full(category.row_count, pdbx.MaskValue.PRESENT)
            )
            values[fill] = category[sources[name]].as_array(str)[fill]
            mask[fill] = pdbx.MaskValue.PRESENT
            values[unset] = "?"
            mask[unset] = pdbx.MaskValue.MISSING
            _set_cif_column(category, name, values.astype(str), mask)

    keys = _scheme_keys(category)
    logger.add(
        "Input _pdbx_poly_seq_scheme reconciled with the result",
        input_row_count=category.row_count,
        copied_row_count=int(category.row_count - fill.sum() - unset.sum()),
        filled_row_count=int(fill.sum()),
        unset_row_count=int(unset.sum()),
        filled_residues=[" ".join(filter(None, k)) for k, f in zip(keys, fill) if f],
    )
    for key, u in zip(keys, unset):
        if u:
            logger.add_warning(
                "Input _pdbx_poly_seq_scheme author fields set to '?': the residue is not in the result",
                **_scheme_residue_fields(key),
                code=EventCode.OUTPUT_POLY_SEQ_SCHEME_BLANKED,
            )
    return category


# --------- metadata categories ---------
def _write_metadata_cif(
    block: Any, fitted_categories: dict[str, Any], block_name: str
) -> None:
    """_chem_comp and _atom_type fitted to the result (only when the
    input has them), and a log of the copied and absent categories."""

    atom_site = block["atom_site"]
    if "chem_comp" in fitted_categories:
        comp_ids = list(dict.fromkeys(
            str(comp_id).strip() for comp_id in atom_site["label_comp_id"].as_array(str)
        ))
        if "chem_comp_bond" in block:
            # _chem_comp_bond.comp_id is a child of _chem_comp.id as well
            comp_ids.extend(
                comp_id for comp_id in dict.fromkeys(
                    str(comp_id).strip()
                    for comp_id in block["chem_comp_bond"]["comp_id"].as_array(str)
                )
                if comp_id not in comp_ids
            )
        # so are the mon_ids of the sequence, also residues without atoms in the model,
        # and the comp_ids of the branched entities
        for category, column in (
            ("entity_poly_seq", "mon_id"),
            ("pdbx_poly_seq_scheme", "mon_id"),
            ("pdbx_entity_branch_list", "comp_id"),
        ):
            if category in block and column in block[category]:
                comp_ids.extend(
                    comp_id for comp_id in dict.fromkeys(
                        str(comp_id).strip()
                        for comp_id in block[category][column].as_array(str)
                    )
                    if comp_id not in comp_ids
                )
        block["chem_comp"] = _chem_comp(fitted_categories["chem_comp"], comp_ids)
    elif "chem_comp_atom" in block or "chem_comp_bond" in block:
        # accepted edge case, the children are written without parent
        logger.add(
            "Input has no _chem_comp: _chem_comp_atom / _chem_comp_bond written without their parent",
            level="WARNING",
            code=EventCode.OUTPUT_NO_CHEM_COMP,
        )
    if "atom_type" in fitted_categories:
        symbols = list(dict.fromkeys(
            str(symbol).strip() for symbol in atom_site["type_symbol"].as_array(str)
        ))
        block["atom_type"] = _atom_type(fitted_categories["atom_type"], symbols)
    logger.add(
        "Metadata categories written",
        block_name=block_name,
        copied_categories=[name for name in METADATA_CATEGORIES if name in block],
        absent_in_input=[name for name in METADATA_CATEGORIES if name not in block],
    )


def _chem_comp(input_chem_comp: Any, comp_ids: list[str]) -> Any:
    """The input rows of the comp_ids in the result, plus a row from
    biotite's bundled CCD for each comp_id the input did not list (only
    the input's columns; '?' where the CCD has no value or no entry)."""

    input_ids = np.char.strip(input_chem_comp["id"].as_array(str))
    keep = np.isin(input_ids, comp_ids)
    dropped = list(dict.fromkeys(input_ids[~keep].tolist()))
    known = set(input_ids.tolist())
    added = [comp_id for comp_id in comp_ids if comp_id not in known]

    added_rows: list[dict[str, tuple[str, Any]]] = []
    not_in_ccd = []
    for comp_id in added:
        ccd = get_from_ccd("chem_comp", comp_id)
        if ccd is None:
            not_in_ccd.append(comp_id)
        row = {}
        for name in input_chem_comp.keys():
            if name == "id":
                row[name] = (comp_id, pdbx.MaskValue.PRESENT)
            elif ccd is not None and name in ccd:
                column = ccd[name]
                mask = (
                    pdbx.MaskValue(int(column.mask.array[0]))
                    if column.mask is not None else pdbx.MaskValue.PRESENT
                )
                row[name] = (str(column.as_array(str)[0]), mask)
            else:
                row[name] = ("?", pdbx.MaskValue.MISSING)
        added_rows.append(row)

    chem_comp = take_category_rows(input_chem_comp, keep)
    if added_rows:
        chem_comp = append_category_rows(chem_comp, added_rows)
    logger.add(
        "_chem_comp fitted to the result comp_ids",
        level="WARNING" if not_in_ccd else "INFO",
        row_count=chem_comp.row_count,
        dropped_comp_ids=dropped,
        added_comp_ids=added,
        added_comp_ids_not_in_ccd=not_in_ccd,
        code=EventCode.OUTPUT_CHEM_COMP_NOT_IN_CCD,
    )
    return chem_comp


def _atom_type(input_atom_type: Any, symbols: list[str]) -> Any:
    """The input rows, plus a row (symbol, '?' elsewhere) for each
    element of the result the input did not list. Symbols compare case
    insensitively, as the mmCIF dictionary defines them."""

    known = {
        str(symbol).strip().upper()
        for symbol in input_atom_type["symbol"].as_array(str)
    }
    added = [symbol for symbol in symbols if symbol.upper() not in known]
    atom_type = input_atom_type
    if added:
        atom_type = append_category_rows(
            take_category_rows(
                input_atom_type, np.ones(input_atom_type.row_count, dtype=bool)
            ),
            [
                {
                    name: (symbol, pdbx.MaskValue.PRESENT) if name == "symbol"
                    else ("?", pdbx.MaskValue.MISSING)
                    for name in input_atom_type.keys()
                }
                for symbol in added
            ],
        )
    logger.add(
        "_atom_type fitted to the result elements",
        row_count=atom_type.row_count,
        added_symbols=added,
    )
    return atom_type


def _ordered_block(block: Any) -> Any:
    """The block's categories in _CIF_CATEGORY_ORDER, then the rest
    (chem_comp_atom right before chem_comp_bond)."""

    ordered = pdbx.CIFBlock()
    for name in _CIF_CATEGORY_ORDER:
        if name in block:
            ordered[name] = block[name]
    for name in block.keys():
        if name == "chem_comp_atom" and "chem_comp_bond" in block:
            continue
        if name == "chem_comp_bond" and "chem_comp_atom" in block:
            # the parent category right before chem_comp_bond
            ordered["chem_comp_atom"] = block["chem_comp_atom"]
        if name not in ordered:
            ordered[name] = block[name]
    return ordered

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.structure.info import get_from_ccd
from biotite.structure.io.pdb.hybrid36 import decode_hybrid36, encode_hybrid36
# private helpers of biotite==1.2.0 (pinned): the BondType -> chem_comp_bond
# order mapping and the struct_conn writer that pdbx.set_structure uses
from biotite.structure.io.pdbx.convert import (
    COMP_BOND_TYPE_TO_ORDER,
    _set_inter_residue_bonds,
)

from services.input_metadata import (
    BOND_CATEGORIES,
    DEFAULT_BLOCK_NAME,
    ENTITY_CATEGORIES,
    HYDROGEN_ELEMENTS,
    METADATA_CATEGORIES,
    SCHEME_CATEGORIES,
    atom_site_identities,
    load_atom_b_factors,
    load_cryst1,
    load_preserved_categories,
    load_residue_lookup,
    normalize_ins_code,
    struct_conn_partners,
    take_category_rows,
)
from services.logger_services import logger


# PDB fixed columns of the atom serial (ATOM/HETATM/TER), the occupancy
# (ATOM/HETATM, columns 55-60), the formal charge (columns 79-80) and the
# CONECT fields
_SERIAL = slice(6, 11)
_OCCUPANCY = slice(54, 60)
_B_FACTOR = slice(60, 66)
_CHARGE = slice(78, 80)
# chainID, resSeq and iCode of ATOM/HETATM/TER records
_CHAIN_ID = slice(21, 22)
_RES_SEQ = slice(22, 26)
_INS_CODE = slice(26, 27)
_CONECT_FIELDS = range(6, 31, 5)

# (chain_id, res_id, ins_code, res_name, atom_name), internal residue numbering
AtomKey = tuple[str, int, str, str, str]
# (internal chain_id, res_id, ins_code) -> original identity from residue_map.json
# (None: the residue has no original and keeps its internal identity)
ResidueLookup = dict[tuple[str, int, str], dict[str, Any] | None]
# (atom key, atom key, int(BondType)), as returned by the hydride step (F6)
BondEntry = tuple[AtomKey, AtomKey, int]
# atom_site label columns restored from residue_map.json (F3)
_LABEL_COLUMNS = ("label_asym_id", "label_entity_id", "label_seq_id")
# original atom key -> input B-factor (None: '?' / '.' in the input), F2b
BFactorLookup = dict[AtomKey, float | None]
# copied struct_conn types whose partners are checked for hydrogens (F6)
_HYDROGEN_FORBIDDING_CONN_TYPES = ("disulf",)
# input categories fitted to the result instead of copied verbatim (F5)
_FITTED_CATEGORIES = ("chem_comp", "atom_type")
# category order of the CIF result (F5); categories not listed follow in
# their current order
_CIF_CATEGORY_ORDER = (
    "entry", "struct", "cell", "symmetry",
    *ENTITY_CATEGORIES,
    "chem_comp", "atom_type", "atom_site",
)


class OutputFinalizer:
    """Last step on the final result file. Fixes format-level issues
    (atom ids, occupancy, formal charges, restored input metadata, bonds)
    without changing coordinates or which atoms exist.

    Step order: formal charges (C1) -> occupancy (F2) -> numbering/labels
    restore (F4/F3) -> B-factors (F2b) -> bonds (F6, with _chem_comp_atom
    F5b) -> residue schemes (F5c) -> metadata categories (F5) -> atom ids
    (F1, last).
    B-factors are matched by the original atom identity. The charges and
    bonds are matched by atom keys in the internal residue numbering, so the
    keys are read before F4 restores the original numbers.
    """

    def finalize(
        self,
        result_path: str | Path,
        atom_charges: Iterable[tuple[AtomKey, float]] | None = None,
        residue_map_path: str | Path | None = None,
        preserved_blocks_path: str | Path | None = None,
        bonds: Iterable[BondEntry] | None = None,
        atom_b_factors_path: str | Path | None = None,
        cryst1_path: str | Path | None = None,
        **context: Any,
    ) -> str:
        """
        Post-process the final result file in place and return its path.

        atom_charges: final formal charge per atom key, as returned by the
        hydride step ("final_atom_charges"). When given, the charges are
        written to the file; hydrogens and unmatched atoms get 0.

        residue_map_path: input_metadata/residue_map.json of the run. When it
        exists, the original residue numbering, insertion codes and author
        chain IDs are restored (F4); otherwise the step is skipped. For CIF
        input, the label_asym_id, label_entity_id and label_seq_id columns
        are restored from it as well (F3).

        preserved_blocks_path: input_metadata/preserved_blocks.cif of the run
        (CIF input only). When it exists, its entity categories are copied
        into a CIF result (F3), and its struct_conn rows whose partner atoms
        exist replace the result's struct_conn, with struct_conn_type (F6).
        Its _entry, _struct, _cell and _symmetry are copied verbatim, its
        _chem_comp and _atom_type are fitted to the comp_ids and elements of
        the result, and the result's data block gets the input's name (F5).
        Its _pdbx_poly_seq_scheme and _pdbx_nonpoly_scheme are reconciled
        with the result's atom_site (F5c). PDB results ignore it.

        cryst1_path: input_metadata/cryst1.pdb of the run (PDB input only).
        When it exists, its CRYST1 line is written verbatim into a PDB result
        before the first MODEL/ATOM/HETATM record, replacing any CRYST1 there
        (F5). CIF results ignore it.

        bonds: final bond list as returned by the hydride step
        ("final_bonds"). A CIF result gets _chem_comp_bond (union of the
        intra-residue bonds per comp_id) from it, a _chem_comp_atom (union of
        the atom_site atoms per comp_id, F5b), and, when the input has no
        struct_conn, a struct_conn of the inter-residue bonds (F6). PDB
        results ignore it (CONECT records stay as written).

        atom_b_factors_path: input_metadata/atom_b_factors.json of the run.
        When it exists, heavy atoms get their input B-factor, matched by the
        original atom identity (after the F4 restore); hydrogens, atoms added
        by PDBFixer and atoms with a missing input value get '?' (CIF) or
        0.00 (PDB) (F2b). Otherwise the step is skipped with a warning.

        Raises on any failure, so the job fails instead of returning an
        invalid file.
        """

        path = Path(result_path)
        suffix = path.suffix.lower()
        try:
            charge_lookup = (
                self._charge_lookup(atom_charges) if atom_charges is not None else None
            )
            residue_lookup = self._residue_lookup(residue_map_path)
            b_factor_lookup = self._b_factor_lookup(atom_b_factors_path)
            if suffix == ".cif":
                self._finalize_cif(
                    path,
                    charge_lookup,
                    residue_lookup,
                    self._preserved_categories(preserved_blocks_path),
                    list(bonds) if bonds is not None else None,
                    b_factor_lookup,
                )
            elif suffix == ".pdb":
                self._finalize_pdb(
                    path,
                    charge_lookup,
                    residue_lookup,
                    b_factor_lookup,
                    load_cryst1(cryst1_path) if cryst1_path else None,
                )
            else:
                raise ValueError(f"Unsupported result file format: {path.name}")
        except Exception as exc:
            logger.add_exception(exc, message="Failed to finalize the result file")
            raise

        logger.add("Result file finalized", result_path=str(path))
        return str(path)

    # --------- formal charges (C1) ---------
    @staticmethod
    def _atom_key(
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

    def _charge_lookup(
        self, atom_charges: Iterable[tuple[AtomKey, float]]
    ) -> dict[AtomKey, int]:
        """Atom key -> integer charge. Raises on a non-integral charge, that is
        an upstream bug."""

        lookup: dict[AtomKey, int] = {}
        conflicting = 0
        for raw_key, raw_charge in atom_charges:
            charge = float(raw_charge)
            if not charge.is_integer():
                raise ValueError(f"Formal charge {charge} of atom {raw_key} is not an integer")
            key = self._atom_key(*raw_key)
            if key is None:
                continue
            if key in lookup and lookup[key] != int(charge):
                conflicting += 1
                continue
            lookup.setdefault(key, int(charge))
        if conflicting:
            logger.add(
                "Duplicate atom keys with different formal charges, the first one is used",
                level="WARNING",
                conflicting_atom_count=conflicting,
            )
        return lookup

    @staticmethod
    def _match_charges(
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

    # --------- residue identity (F4) ---------
    @staticmethod
    def _residue_lookup(residue_map_path: str | Path | None) -> ResidueLookup | None:
        lookup = load_residue_lookup(residue_map_path) if residue_map_path else None
        if lookup is None:
            logger.add(
                "No residue map, the internal residue numbering is kept",
                residue_map_path=str(residue_map_path) if residue_map_path else None,
            )
        return lookup

    @staticmethod
    def _original_residues(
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
                level="WARNING",
                residue_count=len(kept),
            )
        return originals

    @staticmethod
    def _residue_key(chain_id: Any, res_id: Any, ins_code: Any) -> tuple[str, int, str] | None:
        try:
            residue_number = int(str(res_id).strip())
        except ValueError:
            return None
        return (str(chain_id).strip(), residue_number, normalize_ins_code(ins_code))

    def _restore_residue_identity_cif(
        self, atom_site: Any, lookup: ResidueLookup
    ) -> list[dict[str, Any] | None]:
        """F4: original auth_asym_id, auth_seq_id and pdbx_PDB_ins_code.
        Returns the original identity per atom row (None: kept internal)."""

        def column(*names: str) -> np.ndarray:
            for name in names:
                if name in atom_site:
                    return atom_site[name].as_array(str)
            return np.full(atom_site.row_count, "")

        chains = column("auth_asym_id", "label_asym_id")
        seq_ids = column("auth_seq_id", "label_seq_id")
        ins_codes = column("pdbx_PDB_ins_code")
        keys = [self._residue_key(*fields) for fields in zip(chains, seq_ids, ins_codes)]
        originals = self._original_residues(keys, lookup)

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
        self._set_cif_column(atom_site, "auth_asym_id", np.array(new_chains))
        self._set_cif_column(atom_site, "auth_seq_id", np.array(new_seq_ids))
        self._set_cif_column(atom_site, "pdbx_PDB_ins_code", np.array(new_ins_codes))
        return originals

    # --------- B-factors (F2b) ---------
    @staticmethod
    def _b_factor_lookup(path: str | Path | None) -> BFactorLookup | None:
        lookup = load_atom_b_factors(path) if path else None
        if lookup is None:
            logger.add(
                "No input B-factors, the B-factor column is left as written",
                level="WARNING",
                atom_b_factors_path=str(path) if path else None,
            )
        return lookup

    @staticmethod
    def _match_b_factors(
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

    def _set_b_factors_cif(self, atom_site: Any, lookup: BFactorLookup) -> None:
        """F2b: B_iso_or_equiv from the input, '?' where unknown. Run after
        the F4 restore, so the author fields hold the original identity."""

        def column(*names: str) -> np.ndarray:
            for name in names:
                if name in atom_site:
                    return atom_site[name].as_array(str)
            return np.full(atom_site.row_count, "")

        keys = [
            self._atom_key(*fields)
            for fields in zip(
                column("auth_asym_id", "label_asym_id"),
                column("auth_seq_id", "label_seq_id"),
                column("pdbx_PDB_ins_code"),
                column("auth_comp_id", "label_comp_id"),
                column("auth_atom_id", "label_atom_id"),
            )
        ]
        values = self._match_b_factors(keys, column("type_symbol"), lookup)
        self._set_cif_column(
            atom_site,
            "B_iso_or_equiv",
            np.array(["?" if value is None else repr(value) for value in values]),
            np.array([
                pdbx.MaskValue.MISSING if value is None else pdbx.MaskValue.PRESENT
                for value in values
            ]),
        )

    def _set_b_factors_pdb(
        self,
        lines: list[str],
        models: list[tuple[list[int], Any]],
        residue_lookup: ResidueLookup | None,
        lookup: BFactorLookup,
    ) -> None:
        """F2b: tempFactor (columns 61-66) from the input, 0.00 where unknown
        (the PDB format has no 'unknown'). Atoms are matched by the original
        identity the F4 restore wrote. Only these columns are rewritten."""

        for line_indices, atoms in models:
            keys: list[AtomKey | None] = []
            for chain, res_id, ins, res_name, atom_name in zip(
                atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
            ):
                residue_key = self._residue_key(chain, res_id, ins)
                original = (
                    residue_lookup.get(residue_key)
                    if residue_lookup is not None and residue_key is not None
                    else None
                )
                if original is not None:
                    chain = original["auth_asym_id"]
                    res_id = original["auth_seq_id"]
                    ins = original["pdbx_PDB_ins_code"]
                keys.append(self._atom_key(chain, res_id, ins, res_name, atom_name))
            values = self._match_b_factors(keys, atoms.element, lookup)
            too_wide = 0
            for i, value in zip(line_indices, values):
                text = f"{0.0 if value is None else value:6.2f}"
                if len(text) > 6:
                    too_wide += 1
                    text = f"{0.0:6.2f}"
                line = lines[i]
                lines[i] = line[:_B_FACTOR.start].ljust(_B_FACTOR.start) + text + line[_B_FACTOR.stop:]
            if too_wide:
                logger.add(
                    "B-factors too wide for the PDB format, written as 0.00",
                    level="WARNING",
                    atom_count=too_wide,
                )

    # --------- label columns and entity categories (F3) ---------
    @staticmethod
    def _preserved_categories(path: str | Path | None) -> tuple[str, dict[str, Any]] | None:
        preserved = load_preserved_categories(path) if path else None
        if preserved is None:
            logger.add(
                "No preserved input categories, the result keeps none",
                preserved_blocks_path=str(path) if path else None,
            )
        return preserved

    def _restore_labels_cif(
        self, atom_site: Any, originals: list[dict[str, Any] | None]
    ) -> None:
        """F3: original label_asym_id, label_entity_id and label_seq_id per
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
            self._set_cif_column(atom_site, name, labels, mask)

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
                level="WARNING",
                residue_count=len(computed_label_residues),
            )

    @staticmethod
    def _insert_preserved_categories(block: Any, categories: dict[str, Any]) -> None:
        """F3/F5: copy the input's entity and metadata categories verbatim,
        replacing any of the same name."""

        for name, category in categories.items():
            block[name] = category
        logger.add("Input categories copied to the result", categories=list(categories))

    @staticmethod
    def _check_label_consistency(block: Any) -> None:
        """F3: every label_entity_id of atom_site exists in _entity, every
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
            )
        else:
            logger.add(
                "atom_site labels consistent with _entity and _struct_asym",
                label_asym_entity_pair_count=len(used),
            )

    # --------- CIF ---------
    def _finalize_cif(
        self,
        path: Path,
        charge_lookup: dict[AtomKey, int] | None,
        residue_lookup: ResidueLookup | None = None,
        preserved_categories: dict[str, Any] | None = None,
        bonds: list[BondEntry] | None = None,
        b_factor_lookup: BFactorLookup | None = None,
    ) -> None:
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
        for name, block in cif_file.items():
            if "atom_site" not in block:
                result_file[name] = block
                continue
            atom_site = block["atom_site"]
            # F6: atoms and bonds in the internal numbering, read before any edit
            bonded_atoms = (
                self._bonded_atoms_cif(block, bonds) if bonds is not None else None
            )
            if charge_lookup is not None:
                self._write_formal_charges_cif(atom_site, charge_lookup)
            self._set_full_occupancy_cif(atom_site)
            if residue_lookup is not None:
                originals = self._restore_residue_identity_cif(atom_site, residue_lookup)
                self._restore_labels_cif(atom_site, originals)
            # F2b: after the restore, keys are the original atom identities
            if b_factor_lookup is not None:
                self._set_b_factors_cif(atom_site, b_factor_lookup)
            if preserved_categories:
                self._insert_preserved_categories(block, preserved_categories)
            if any(name in preserved_categories for name in ENTITY_CATEGORIES):
                self._check_label_consistency(block)
            # F6: after the restore, struct_conn rows match the original identities
            self._write_bonds_cif(block, bonded_atoms, bond_categories)
            # F5c: after the restore, scheme rows match the original author identities
            self._write_schemes_cif(block, scheme_categories)
            # F5: from the final label_comp_id / type_symbol and _chem_comp_bond
            self._write_metadata_cif(block, fitted_categories, block_name)
            # F1: _atom_site.id is the category key, renumber 1..N in file order
            self._set_cif_column(
                atom_site, "id", np.arange(1, atom_site.row_count + 1)
            )
            result_file[block_name] = self._ordered_block(block)
        result_file.write(str(path))

    # --------- residue schemes (F5c) ---------
    def _write_schemes_cif(self, block: Any, scheme_categories: dict[str, Any]) -> None:
        """F5c: the input's _pdbx_poly_seq_scheme and _pdbx_nonpoly_scheme
        (only when present), reconciled with the result's atom_site by author
        identity (pdb_strand_id, pdb_seq_num, pdb_ins_code, mon_id).
        poly_seq_scheme: a matched row the input did not model gets its author
        fields filled, an unmatched row the input modelled gets '?'. nonpoly_scheme:
        unmatched rows are dropped. Result residues without a row are logged only."""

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
            keys = self._scheme_keys(category)
            covered.update(keys)
            matched = np.array([key in present for key in keys], dtype=bool)
            if name == "pdbx_poly_seq_scheme":
                # a copy: the preserved category stays unchanged for other blocks
                category = self._reconcile_poly_seq_scheme(
                    take_category_rows(category, np.ones(category.row_count, dtype=bool)),
                    matched,
                )
            else:
                dropped = int((~matched).sum())
                logger.add(
                    "Input _pdbx_nonpoly_scheme reconciled with the result",
                    level="WARNING" if dropped else "INFO",
                    input_row_count=category.row_count,
                    copied_row_count=int(matched.sum()),
                    dropped_row_count=dropped,
                    dropped_residues=[
                        " ".join(filter(None, key)) for key, m in zip(keys, matched) if not m
                    ],
                )
                if not matched.any():
                    continue
                category = take_category_rows(category, matched)
            block[name] = category

        unmatched = sorted(present - covered)
        if unmatched:
            logger.add(
                "Result residues without a residue scheme row (no row added)",
                level="WARNING",
                residue_count=len(unmatched),
                residues=[" ".join(filter(None, key)) for key in unmatched],
            )

    @staticmethod
    def _scheme_keys(category: Any) -> list[tuple[str, str, str, str]]:
        """(pdb_strand_id, pdb_seq_num, pdb_ins_code, mon_id) per scheme row,
        comparable to the (auth_asym_id, auth_seq_id, pdbx_PDB_ins_code,
        auth_comp_id) of atom_site."""

        def column(name: str) -> np.ndarray:
            return (
                category[name].as_array(str) if name in category
                else np.full(category.row_count, ".")
            )

        return [
            (str(chain).strip(), str(seq).strip(), normalize_ins_code(ins), str(comp).strip())
            for chain, seq, ins, comp in zip(
                column("pdb_strand_id"), column("pdb_seq_num"),
                column("pdb_ins_code"), column("mon_id"),
            )
        ]

    def _reconcile_poly_seq_scheme(self, category: Any, matched: np.ndarray) -> Any:
        """F5c: fill auth_seq_num, pdb_mon_id and auth_mon_id of matched rows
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
                self._set_cif_column(category, name, values.astype(str), mask)

        keys = self._scheme_keys(category)
        logger.add(
            "Input _pdbx_poly_seq_scheme reconciled with the result",
            level="WARNING" if unset.any() else "INFO",
            input_row_count=category.row_count,
            copied_row_count=int(category.row_count - fill.sum() - unset.sum()),
            filled_row_count=int(fill.sum()),
            unset_row_count=int(unset.sum()),
            filled_residues=[" ".join(filter(None, k)) for k, f in zip(keys, fill) if f],
            unset_residues=[" ".join(filter(None, k)) for k, u in zip(keys, unset) if u],
        )
        return category

    # --------- metadata categories (F5) ---------
    def _write_metadata_cif(
        self, block: Any, fitted_categories: dict[str, Any], block_name: str
    ) -> None:
        """F5: _chem_comp and _atom_type fitted to the result (only when the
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
            block["chem_comp"] = self._chem_comp(fitted_categories["chem_comp"], comp_ids)
        elif "chem_comp_atom" in block or "chem_comp_bond" in block:
            # F5b: accepted edge case, the children are written without parent
            logger.add(
                "Input has no _chem_comp: _chem_comp_atom / _chem_comp_bond written without their parent",
                level="WARNING",
            )
        if "atom_type" in fitted_categories:
            symbols = list(dict.fromkeys(
                str(symbol).strip() for symbol in atom_site["type_symbol"].as_array(str)
            ))
            block["atom_type"] = self._atom_type(fitted_categories["atom_type"], symbols)
        logger.add(
            "Metadata categories written",
            block_name=block_name,
            copied_categories=[name for name in METADATA_CATEGORIES if name in block],
            absent_in_input=[name for name in METADATA_CATEGORIES if name not in block],
        )

    @staticmethod
    def _chem_comp(input_chem_comp: Any, comp_ids: list[str]) -> Any:
        """F5: the input rows of the comp_ids in the result, plus a row from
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
            chem_comp = OutputFinalizer._append_rows(chem_comp, added_rows)
        logger.add(
            "_chem_comp fitted to the result comp_ids",
            level="WARNING" if not_in_ccd else "INFO",
            row_count=chem_comp.row_count,
            dropped_comp_ids=dropped,
            added_comp_ids=added,
            added_comp_ids_not_in_ccd=not_in_ccd,
        )
        return chem_comp

    @staticmethod
    def _atom_type(input_atom_type: Any, symbols: list[str]) -> Any:
        """F5: the input rows, plus a row (symbol, '?' elsewhere) for each
        element of the result the input did not list. Symbols compare case
        insensitively, as the mmCIF dictionary defines them."""

        known = {
            str(symbol).strip().upper()
            for symbol in input_atom_type["symbol"].as_array(str)
        }
        added = [symbol for symbol in symbols if symbol.upper() not in known]
        atom_type = input_atom_type
        if added:
            atom_type = OutputFinalizer._append_rows(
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

    @staticmethod
    def _append_rows(category: Any, rows: list[dict[str, tuple[str, Any]]]) -> Any:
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

    @staticmethod
    def _ordered_block(block: Any) -> Any:
        """F5: the block's categories in _CIF_CATEGORY_ORDER, then the rest
        (F5b: chem_comp_atom right before chem_comp_bond)."""

        ordered = pdbx.CIFBlock()
        for name in _CIF_CATEGORY_ORDER:
            if name in block:
                ordered[name] = block[name]
        for name in block.keys():
            if name == "chem_comp_atom" and "chem_comp_bond" in block:
                continue
            if name == "chem_comp_bond" and "chem_comp_atom" in block:
                # F5b: the parent category right before chem_comp_bond
                ordered["chem_comp_atom"] = block["chem_comp_atom"]
            if name not in ordered:
                ordered[name] = block[name]
        return ordered

    # --------- bonds (F6) ---------
    def _bonded_atoms_cif(self, block: Any, bonds: list[BondEntry]) -> Any:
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
            key = self._atom_key(*fields)
            if key is not None:
                index.setdefault(key, i)

        pairs: list[tuple[int, int, int]] = []
        unmatched = 0
        for key_1, key_2, bond_type in bonds:
            atom_1 = index.get(self._atom_key(*key_1))
            atom_2 = index.get(self._atom_key(*key_2))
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

    def _write_bonds_cif(
        self,
        block: Any,
        atoms: Any | None,
        bond_categories: dict[str, Any],
    ) -> None:
        """F6: _chem_comp_bond from the final bonds; _struct_conn from the
        input rows whose partners exist (with _struct_conn_type), or, if no
        input row is left, from the final inter-residue bonds."""

        atom_site = block["atom_site"]
        if atoms is not None:
            chem_comp_bond = self._chem_comp_bond(atoms, atom_site)
            if chem_comp_bond is not None:
                block["chem_comp_bond"] = chem_comp_bond
            elif "chem_comp_bond" in block:
                del block["chem_comp_bond"]
            # F5b: the parent of chem_comp_bond (_ordered_block moves it in front)
            chem_comp_atom = self._chem_comp_atom(atoms, atom_site, chem_comp_bond)
            block["chem_comp_atom"] = chem_comp_atom
            self._check_chem_comp_atom_complete(
                chem_comp_atom, atoms, atom_site, chem_comp_bond
            )

        input_struct_conn = bond_categories.get("struct_conn")
        struct_conn = (
            self._existing_struct_conn_rows(input_struct_conn, atom_site)
            if input_struct_conn is not None else None
        )
        if struct_conn is not None:
            if atoms is not None:
                self._warn_hydrogens_at_copied_bonds(struct_conn, atom_site, atoms)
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

    @staticmethod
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

    @staticmethod
    def _chem_comp_atom(atoms: Any, atom_site: Any, chem_comp_bond: Any | None) -> Any:
        """F5b: one row per (comp_id, atom_id) of atom_site, the union over all
        instances of each comp_id, in order of first appearance. The aromatic
        flag is 'Y' when the atom is in a _chem_comp_bond row flagged 'Y'
        (the union of the aromatic intra-residue bonds; on a bond type
        conflict, the type _chem_comp_bond writes). No charge column:
        instances of one comp_id can differ in formal charge (C1)."""

        comp_ids, atom_ids = OutputFinalizer._component_atom_ids(atoms, atom_site)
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

    @staticmethod
    def _check_chem_comp_atom_complete(
        chem_comp_atom: Any, atoms: Any, atom_site: Any, chem_comp_bond: Any | None
    ) -> None:
        """F5b: every (comp_id, atom_id) of atom_site and every (comp_id,
        atom_id_1/2) of _chem_comp_bond must be a _chem_comp_atom row
        (expected by construction, logged as an error otherwise)."""

        known = set(zip(
            chem_comp_atom["comp_id"].as_array(str),
            chem_comp_atom["atom_id"].as_array(str),
        ))
        required = set(zip(*OutputFinalizer._component_atom_ids(atoms, atom_site)))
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

    @staticmethod
    def _chem_comp_bond(atoms: Any, atom_site: Any) -> Any | None:
        """Union of the intra-residue bonds over all instances of each comp_id,
        one row per (comp_id, atom pair). Orders and aromatic flags map from
        BondType as in biotite's set_structure; ANY (and COORDINATION, which
        chem_comp_bond cannot express) is written as '?'."""

        comp_ids, atom_ids = OutputFinalizer._component_atom_ids(atoms, atom_site)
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

    @staticmethod
    def _existing_struct_conn_rows(struct_conn: Any, atom_site: Any) -> Any | None:
        """Input struct_conn rows whose two partner atoms exist in the
        (restored) atom_site; the dropped ones are logged. None when no row is
        left."""

        keep = np.ones(struct_conn.row_count, dtype=bool)
        missing: dict[str, list[str]] = {}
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
                    missing.setdefault(str(row_ids[row]), []).append(" ".join(filter(None, identity)))

        logger.add(
            "Input struct_conn rows copied to the result",
            level="WARNING" if missing else "INFO",
            input_row_count=struct_conn.row_count,
            copied_row_count=int(keep.sum()),
            dropped_row_count=len(missing),
            dropped_rows={
                row_id: f"partner atom not in the result: {', '.join(atoms)}"
                for row_id, atoms in missing.items()
            },
        )
        return take_category_rows(struct_conn, keep) if keep.any() else None

    @staticmethod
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

        conflicts: list[str] = []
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
                    conflicts.append(f"{row_ids[row]}: {' '.join(filter(None, identity))}")
        if conflicts:
            logger.add(
                "Copied struct_conn partner atoms carry a hydrogen the bond forbids",
                level="WARNING",
                conflicts=conflicts,
            )

    def _write_formal_charges_cif(
        self, atom_site: Any, charge_lookup: dict[AtomKey, int]
    ) -> None:
        """C1: add or replace _atom_site.pdbx_formal_charge (integers, 0 for
        neutral atoms). Keys use the author fields, as biotite reads them."""

        def column(*names: str) -> np.ndarray:
            for name in names:
                if name in atom_site:
                    return atom_site[name].as_array(str)
            return np.full(atom_site.row_count, "")

        keys = [
            self._atom_key(*fields)
            for fields in zip(
                column("auth_asym_id", "label_asym_id"),
                column("auth_seq_id", "label_seq_id"),
                column("pdbx_PDB_ins_code"),
                column("auth_comp_id", "label_comp_id"),
                column("auth_atom_id", "label_atom_id"),
            )
        ]
        charges = self._match_charges(keys, column("type_symbol"), charge_lookup)
        self._set_cif_column(atom_site, "pdbx_formal_charge", charges)

    def _set_full_occupancy_cif(self, atom_site: Any) -> None:
        """F2: HYDRA keeps a single conformer, so every written atom is fully
        present. Adds the column if missing; B_iso_or_equiv is set by F2b."""

        self._set_cif_column(
            atom_site, "occupancy", np.full(atom_site.row_count, 1.0)
        )

    @staticmethod
    def _set_cif_column(category: Any, name: str, values: Any, mask: Any = None) -> None:
        """Replace one column of a CIF category, leaving the others untouched."""
        
        if len(values) != category.row_count:
            raise ValueError(
                f"Column '{name}' needs {category.row_count} values, got {len(values)}"
            )
        category[name] = pdbx.CIFColumn(pdbx.CIFData(values), mask)

    # --------- PDB ---------
    def _finalize_pdb(
        self,
        path: Path,
        charge_lookup: dict[AtomKey, int] | None,
        residue_lookup: ResidueLookup | None = None,
        b_factor_lookup: BFactorLookup | None = None,
        cryst1: str | None = None,
    ) -> None:
        pdb_file = pdb.PDBFile.read(str(path))
        lines = pdb_file.lines

        # parse the file before any line is changed
        models = self._parse_models_pdb(pdb_file) if (
            charge_lookup is not None
            or residue_lookup is not None
            or b_factor_lookup is not None
        ) else []
        if charge_lookup is not None:
            self._write_formal_charges_pdb(lines, models, charge_lookup)
        self._set_full_occupancy_pdb(lines)
        if residue_lookup is not None:
            self._restore_residue_identity_pdb(lines, models, residue_lookup)
        if b_factor_lookup is not None:
            # F2b: matched by the original identity the restore wrote
            self._set_b_factors_pdb(lines, models, residue_lookup, b_factor_lookup)
        self._renumber_serials_pdb(lines)
        if cryst1 is not None:
            self._set_cryst1_pdb(lines, cryst1)

        pdb_file.write(str(path))

    @staticmethod
    def _set_cryst1_pdb(lines: list[str], cryst1: str) -> None:
        """F5: the input's CRYST1 line, verbatim, before the first MODEL /
        ATOM / HETATM record. Any CRYST1 already in the file is removed; no
        other line changes."""

        replaced = sum(1 for line in lines if line.startswith("CRYST1"))
        lines[:] = [line for line in lines if not line.startswith("CRYST1")]
        position = next(
            (
                i for i, line in enumerate(lines)
                if line[:6].strip() in ("MODEL", "ATOM", "HETATM")
            ),
            len(lines),
        )
        lines.insert(position, cryst1)
        logger.add("Input CRYST1 record written", line_index=position, replaced_count=replaced)

    @staticmethod
    def _parse_models_pdb(pdb_file: pdb.PDBFile) -> list[tuple[list[int], Any]]:
        """(line indices of the ATOM/HETATM records, parsed atoms) per model"""

        lines = pdb_file.lines
        # line indices of the ATOM/HETATM records, per model
        models: list[list[int]] = []
        current: list[int] | None = None
        for i, line in enumerate(lines):
            record = line[:6].strip()
            if record == "MODEL":
                current = []
                models.append(current)
            elif record == "ENDMDL":
                current = None
            elif record in ("ATOM", "HETATM"):
                if current is None:
                    current = []
                    models.append(current)
                current.append(i)

        parsed = []
        for model, line_indices in enumerate(models, start=1):
            atoms = pdb_file.get_structure(model=model, altloc="all")
            if atoms.array_length() != len(line_indices):
                raise ValueError(
                    f"Model {model}: parsed {atoms.array_length()} atoms "
                    f"but found {len(line_indices)} ATOM/HETATM records"
                )
            parsed.append((line_indices, atoms))
        return parsed

    def _write_formal_charges_pdb(
        self,
        lines: list[str],
        models: list[tuple[list[int], Any]],
        charge_lookup: dict[AtomKey, int],
    ) -> None:
        """C1: formal charge in columns 79-80 ("1+", "2-", blank for 0) of every
        ATOM/HETATM record. Only these columns are rewritten, so atom ids,
        occupancy, B-factor and CONECT records stay as they are."""

        for line_indices, atoms in models:
            keys = [
                self._atom_key(*fields)
                for fields in zip(
                    atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
                )
            ]
            charges = self._match_charges(keys, atoms.element, charge_lookup)
            for i, charge in zip(line_indices, charges):
                text = "  " if charge == 0 else f"{abs(charge)}{'+' if charge > 0 else '-'}"
                line = lines[i]
                lines[i] = line[:_CHARGE.start].ljust(_CHARGE.start) + text + line[_CHARGE.stop:]

    def _restore_residue_identity_pdb(
        self,
        lines: list[str],
        models: list[tuple[list[int], Any]],
        lookup: ResidueLookup,
    ) -> None:
        """F4: original chainID, resSeq and iCode of every ATOM/HETATM record,
        and of each TER record (from the atom record before it). Only these
        columns are rewritten."""

        for line_indices, atoms in models:
            keys = [
                self._residue_key(*fields)
                for fields in zip(atoms.chain_id, atoms.res_id, atoms.ins_code)
            ]
            for i, original in zip(line_indices, self._original_residues(keys, lookup)):
                if original is not None:
                    lines[i] = self._set_residue_fields(
                        lines[i],
                        original["auth_asym_id"],
                        int(original["auth_seq_id"]),
                        original["pdbx_PDB_ins_code"],
                    )

        previous_atom: str | None = None
        for i, line in enumerate(lines):
            record = line[:6].strip()
            if record in ("ATOM", "HETATM"):
                previous_atom = line
            elif record == "TER" and previous_atom is not None and line[_RES_SEQ].strip():
                lines[i] = (
                    line[:_CHAIN_ID.start].ljust(_CHAIN_ID.start)
                    + previous_atom[_CHAIN_ID.start:_INS_CODE.stop]
                    + line[_INS_CODE.stop:]
                )

    @staticmethod
    def _set_residue_fields(line: str, chain_id: str, res_seq: int, ins_code: str) -> str:
        if len(chain_id) > 1 or len(ins_code) > 1:
            raise ValueError(
                f"Residue {chain_id} {res_seq}{ins_code} does not fit the PDB format"
            )
        # a blank PDB chainID is stored as an empty string in the input metadata
        chain_id = chain_id or " "
        res_text = str(res_seq) if res_seq < 0 else encode_hybrid36(res_seq, 4)
        if len(res_text) > 4:
            raise ValueError(f"Residue number {res_seq} does not fit the PDB format")
        return (
            line[:_CHAIN_ID.start].ljust(_CHAIN_ID.start)
            + chain_id
            + res_text.rjust(4)
            + (ins_code or " ")
            + line[_INS_CODE.stop:]
        )

    def _renumber_serials_pdb(self, lines: list[str]) -> None:
        # F1: renumber atom serials 1..N in file order (restarting per model)
        old_to_new: dict[int, int] = {}
        ambiguous: set[int] = set()
        in_first_model = True
        serial = 0
        for i, line in enumerate(lines):
            record = line[:6].strip()
            if record == "MODEL":
                serial = 0
            elif record == "ENDMDL":
                in_first_model = False
            elif record in ("ATOM", "HETATM"):
                serial += 1
                old = self._decode_serial(line[_SERIAL])
                if in_first_model and old is not None:
                    if old in old_to_new:
                        ambiguous.add(old)
                    old_to_new[old] = serial
                lines[i] = self._replace_field(line, _SERIAL, serial)
            elif record == "TER" and line[_SERIAL].strip():
                # the old TER serial would collide with the new atom serials
                lines[i] = self._replace_field(line, _SERIAL, None)

        # CONECT records reference atom serials, remap them to the new ones
        for i, line in enumerate(lines):
            if line[:6] != "CONECT":
                continue
            for start in _CONECT_FIELDS:
                field = slice(start, start + 5)
                old = self._decode_serial(line[field])
                if old is None:
                    continue
                if old in ambiguous or old not in old_to_new:
                    raise ValueError(
                        f"CONECT record references atom serial {old}, which is "
                        "missing or not unique: cannot remap it"
                    )
                line = self._replace_field(line, field, old_to_new[old])
            # PDBFile.read pads lines to 80 columns, CONECT records are written unpadded
            lines[i] = line.rstrip()

    @staticmethod
    def _set_full_occupancy_pdb(lines: list[str]) -> None:
        """F2: occupancy 1.00 on every ATOM/HETATM record. Only columns 55-60
        are rewritten, so the B-factor and all other fields stay as they are."""

        for i, line in enumerate(lines):
            if line[:6].strip() in ("ATOM", "HETATM"):
                lines[i] = (
                    line[:_OCCUPANCY.start].ljust(_OCCUPANCY.start)
                    + f"{1.0:6.2f}"
                    + line[_OCCUPANCY.stop:]
                )

    @staticmethod
    def _decode_serial(text: str) -> int | None:
        text = text.strip()
        return decode_hybrid36(text) if text else None

    @staticmethod
    def _replace_field(line: str, field: slice, value: int | None) -> str:
        width = field.stop - field.start
        text = " " * width if value is None else encode_hybrid36(value, width).rjust(width)
        return line[:field.start].ljust(field.start) + text + line[field.stop:]

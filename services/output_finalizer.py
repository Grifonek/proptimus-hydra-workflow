from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.structure.io.pdb.hybrid36 import decode_hybrid36, encode_hybrid36

from services.input_metadata import (
    load_preserved_categories,
    load_residue_lookup,
    normalize_ins_code,
)
from services.logger_services import logger


# PDB fixed columns of the atom serial (ATOM/HETATM/TER), the occupancy
# (ATOM/HETATM, columns 55-60), the formal charge (columns 79-80) and the
# CONECT fields
_SERIAL = slice(6, 11)
_OCCUPANCY = slice(54, 60)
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
# atom_site label columns restored from residue_map.json (F3)
_LABEL_COLUMNS = ("label_asym_id", "label_entity_id", "label_seq_id")


class OutputFinalizer:
    """Last step on the final result file. Fixes format-level issues
    (atom ids, occupancy, formal charges, restored input metadata, bonds)
    without changing coordinates or which atoms exist.

    Step order: formal charges (C1) -> occupancy (F2) -> numbering/labels
    restore (F4/F3) -> bonds (F6) -> atom ids (F1, last). The charges are
    matched by atom keys in the internal residue numbering, so they must run
    before F4 restores the original numbers.
    """

    def finalize(
        self,
        result_path: str | Path,
        atom_charges: Iterable[tuple[AtomKey, float]] | None = None,
        residue_map_path: str | Path | None = None,
        preserved_blocks_path: str | Path | None = None,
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
        into a CIF result (F3). PDB results ignore it.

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
            if suffix == ".cif":
                self._finalize_cif(
                    path,
                    charge_lookup,
                    residue_lookup,
                    self._preserved_categories(preserved_blocks_path),
                )
            elif suffix == ".pdb":
                self._finalize_pdb(path, charge_lookup, residue_lookup)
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

    # --------- label columns and entity categories (F3) ---------
    @staticmethod
    def _preserved_categories(path: str | Path | None) -> dict[str, Any] | None:
        categories = load_preserved_categories(path) if path else None
        if categories is None:
            logger.add(
                "No preserved entity categories, the result keeps none",
                preserved_blocks_path=str(path) if path else None,
            )
        return categories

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
        """F3: copy the input's entity categories, replacing any of the same name."""

        for name, category in categories.items():
            block[name] = category
        logger.add("Entity categories copied to the result", categories=list(categories))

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
    ) -> None:
        cif_file = pdbx.CIFFile.read(str(path))
        for block in cif_file.values():
            if "atom_site" not in block:
                continue
            atom_site = block["atom_site"]
            if charge_lookup is not None:
                self._write_formal_charges_cif(atom_site, charge_lookup)
            self._set_full_occupancy_cif(atom_site)
            if residue_lookup is not None:
                originals = self._restore_residue_identity_cif(atom_site, residue_lookup)
                self._restore_labels_cif(atom_site, originals)
            if preserved_categories is not None:
                self._insert_preserved_categories(block, preserved_categories)
                self._check_label_consistency(block)
            # F1: _atom_site.id is the category key, renumber 1..N in file order
            self._set_cif_column(
                atom_site, "id", np.arange(1, atom_site.row_count + 1)
            )
        cif_file.write(str(path))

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
        present. Adds the column if missing, B_iso_or_equiv stays untouched."""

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
    ) -> None:
        pdb_file = pdb.PDBFile.read(str(path))
        lines = pdb_file.lines

        # parse the file before any line is changed
        models = self._parse_models_pdb(pdb_file) if (
            charge_lookup is not None or residue_lookup is not None
        ) else []
        if charge_lookup is not None:
            self._write_formal_charges_pdb(lines, models, charge_lookup)
        self._set_full_occupancy_pdb(lines)
        if residue_lookup is not None:
            self._restore_residue_identity_pdb(lines, models, residue_lookup)
        self._renumber_serials_pdb(lines)

        pdb_file.write(str(path))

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
        if len(chain_id) != 1 or len(ins_code) > 1:
            raise ValueError(
                f"Residue {chain_id} {res_seq}{ins_code} does not fit the PDB format"
            )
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

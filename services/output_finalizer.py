from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.structure.io.pdb.hybrid36 import decode_hybrid36, encode_hybrid36

from services.logger_services import logger


# PDB fixed columns of the atom serial (ATOM/HETATM/TER), the occupancy
# (ATOM/HETATM, columns 55-60), the formal charge (columns 79-80) and the
# CONECT fields
_SERIAL = slice(6, 11)
_OCCUPANCY = slice(54, 60)
_CHARGE = slice(78, 80)
_CONECT_FIELDS = range(6, 31, 5)

# (chain_id, res_id, ins_code, res_name, atom_name), internal residue numbering
AtomKey = tuple[str, int, str, str, str]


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
        **context: Any,
    ) -> str:
        """
        Post-process the final result file in place and return its path.

        atom_charges: final formal charge per atom key, as returned by the
        hydride step ("final_atom_charges"). When given, the charges are
        written to the file; hydrogens and unmatched atoms get 0.

        Raises on any failure, so the job fails instead of returning an
        invalid file.
        """

        path = Path(result_path)
        suffix = path.suffix.lower()
        try:
            charge_lookup = (
                self._charge_lookup(atom_charges) if atom_charges is not None else None
            )
            if suffix == ".cif":
                self._finalize_cif(path, charge_lookup)
            elif suffix == ".pdb":
                self._finalize_pdb(path, charge_lookup)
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

    # --------- CIF ---------
    def _finalize_cif(self, path: Path, charge_lookup: dict[AtomKey, int] | None) -> None:
        cif_file = pdbx.CIFFile.read(str(path))
        for block in cif_file.values():
            if "atom_site" not in block:
                continue
            atom_site = block["atom_site"]
            if charge_lookup is not None:
                self._write_formal_charges_cif(atom_site, charge_lookup)
            self._set_full_occupancy_cif(atom_site)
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
    def _set_cif_column(category: Any, name: str, values: Any) -> None:
        """Replace one column of a CIF category, leaving the others untouched."""
        
        if len(values) != category.row_count:
            raise ValueError(
                f"Column '{name}' needs {category.row_count} values, got {len(values)}"
            )
        category[name] = pdbx.CIFColumn(pdbx.CIFData(values))

    # --------- PDB ---------
    def _finalize_pdb(self, path: Path, charge_lookup: dict[AtomKey, int] | None) -> None:
        pdb_file = pdb.PDBFile.read(str(path))
        lines = pdb_file.lines

        # parses the file, so it runs before any line is changed
        if charge_lookup is not None:
            self._write_formal_charges_pdb(pdb_file, charge_lookup)
        self._set_full_occupancy_pdb(lines)
        self._renumber_serials_pdb(lines)

        pdb_file.write(str(path))

    def _write_formal_charges_pdb(
        self, pdb_file: pdb.PDBFile, charge_lookup: dict[AtomKey, int]
    ) -> None:
        """C1: formal charge in columns 79-80 ("1+", "2-", blank for 0) of every
        ATOM/HETATM record. Only these columns are rewritten, so atom ids,
        occupancy, B-factor and CONECT records stay as they are."""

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

        for model, line_indices in enumerate(models, start=1):
            atoms = pdb_file.get_structure(model=model, altloc="all")
            if atoms.array_length() != len(line_indices):
                raise ValueError(
                    f"Model {model}: parsed {atoms.array_length()} atoms "
                    f"but found {len(line_indices)} ATOM/HETATM records"
                )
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

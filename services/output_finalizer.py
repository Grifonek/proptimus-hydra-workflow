from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.structure.io.pdb.hybrid36 import decode_hybrid36, encode_hybrid36

from services.logger_services import logger


# PDB fixed columns of the atom serial (ATOM/HETATM/TER), the occupancy
# (ATOM/HETATM, columns 55-60) and the CONECT fields
_SERIAL = slice(6, 11)
_OCCUPANCY = slice(54, 60)
_CONECT_FIELDS = range(6, 31, 5)


class OutputFinalizer:
    """Last step on the final result file. Fixes format-level issues
    (atom ids, occupancy, formal charges, restored input metadata, bonds)
    without changing coordinates or which atoms exist."""

    def finalize(self, result_path: str | Path, **context: Any) -> str:
        """
        Post-process the final result file in place and return its path.

        Raises on any failure, so the job fails instead of returning an
        invalid file.
        """

        path = Path(result_path)
        suffix = path.suffix.lower()
        try:
            if suffix == ".cif":
                self._finalize_cif(path)
            elif suffix == ".pdb":
                self._finalize_pdb(path)
            else:
                raise ValueError(f"Unsupported result file format: {path.name}")
        except Exception as exc:
            logger.add_exception(exc, message="Failed to finalize the result file")
            raise

        logger.add("Result file finalized", result_path=str(path))
        return str(path)

    # --------- CIF ---------
    def _finalize_cif(self, path: Path) -> None:
        cif_file = pdbx.CIFFile.read(str(path))
        for block in cif_file.values():
            if "atom_site" not in block:
                continue
            atom_site = block["atom_site"]
            # F1: _atom_site.id is the category key, renumber 1..N in file order
            self._set_cif_column(
                atom_site, "id", np.arange(1, atom_site.row_count + 1)
            )
            self._set_full_occupancy_cif(atom_site)
        cif_file.write(str(path))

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
    def _finalize_pdb(self, path: Path) -> None:
        pdb_file = pdb.PDBFile.read(str(path))
        lines = pdb_file.lines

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

        self._set_full_occupancy_pdb(lines)

        pdb_file.write(str(path))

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

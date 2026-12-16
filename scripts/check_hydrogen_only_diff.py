"""Check that an optimised result differs from the non-optimised one only in hydrogen coordinates.

Hydrogen optimisation (--optimize-hydrogens) promises that MAIN_RESULT_optimized.* of a run with
the flag is the MAIN_RESULT.* of a run without it, with only the x/y/z of hydrogen atoms changed.
This script checks that promise on two result files of the same input, both PDB or both mmCIF:

    python scripts/check_hydrogen_only_diff.py OPTIMISED NOT_OPTIMISED [--max-diffs N]

    e.g. OPTIMISED     = <out>/hydrogen_optimization/final/MAIN_RESULT_optimized.cif
         NOT_OPTIMISED = <out without the flag>/main_results/MAIN_RESULT.cif

The files are compared line by line. Every line must be byte-identical (header records, CONECT,
LINK, every mmCIF category, the line count, the final newline), except the atom lines of hydrogens:

- PDB: in an ATOM/HETATM line whose element (columns 77-78) is H or D, columns 31-54 (x, y, z) may
  differ; the rest of the line must be identical.
- mmCIF: a row of an _atom_site loop is compared field by field (the loop header gives the column
  order); in a row whose type_symbol is H or D, Cartn_x/y/z may differ, every other field must be
  identical. The whitespace between fields is not compared, because a writer may re-pad a column
  when a coordinate gets wider.

Exit 0 and one OK line with the number of moved hydrogens when the check passes; exit 1 and the
first differences when it fails; exit 2 on bad arguments. Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

HYDROGEN_SYMBOLS = {"H", "D"}
PDB_SUFFIXES = {".pdb", ".ent"}
CIF_SUFFIXES = {".cif", ".mmcif"}
_CIF_TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+""")


@dataclass
class Comparison:
    differences: list[str] = field(default_factory=list)
    moved_hydrogens: int = 0

    @property
    def ok(self) -> bool:
        return not self.differences


@dataclass
class _AtomRow:
    """One _atom_site row: its fields and the indices of type_symbol and Cartn_x/y/z."""

    fields: list[str]
    symbol_index: int
    coordinate_indices: tuple[int, int, int]


def _file_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in PDB_SUFFIXES:
        return "pdb"
    if suffix in CIF_SUFFIXES:
        return "cif"
    raise ValueError(f"{path}: unknown format (expected {sorted(PDB_SUFFIXES | CIF_SUFFIXES)})")


def _read_lines(path: Path) -> list[str]:
    # split on "\n" only: a missing final newline or a "\r" stays visible as a difference
    return path.read_bytes().decode("utf-8", errors="surrogateescape").split("\n")


def _cif_atom_rows(lines: list[str]) -> dict[int, _AtomRow | str]:
    """Map line index -> parsed row, for the data rows of every _atom_site loop.

    A row that cannot be parsed (wrong field count, no type_symbol or coordinate column) maps to an
    error message instead.
    """
    rows: dict[int, _AtomRow | str] = {}
    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        tags = []
        while i < len(lines) and lines[i].lstrip().startswith("_"):
            tags.append(lines[i].strip())
            i += 1
        if not tags or not tags[0].startswith("_atom_site."):
            continue
        columns = {tag[len("_atom_site."):]: n for n, tag in enumerate(tags)}
        missing = [name for name in ("type_symbol", "Cartn_x", "Cartn_y", "Cartn_z") if name not in columns]
        while i < len(lines):
            stripped = lines[i].strip()
            if stripped.startswith(("#", "_", "loop_", "data_")) or (stripped == "" and i == len(lines) - 1):
                break
            if missing:
                rows[i] = f"_atom_site loop without {', '.join(missing)}"
            else:
                fields = _CIF_TOKEN.findall(lines[i])
                if len(fields) != len(tags):
                    rows[i] = f"_atom_site row with {len(fields)} fields, the loop has {len(tags)}"
                else:
                    rows[i] = _AtomRow(
                        fields,
                        columns["type_symbol"],
                        (columns["Cartn_x"], columns["Cartn_y"], columns["Cartn_z"]),
                    )
            i += 1
    return rows


def _compare_pdb_line(a: str, b: str) -> tuple[str | None, bool]:
    """(difference or None, hydrogen moved) for two different lines of a PDB file."""
    if not (a.startswith(("ATOM  ", "HETATM")) and b.startswith(("ATOM  ", "HETATM"))):
        return "line differs", False
    if a[:30] != b[:30] or a[54:] != b[54:]:
        return "atom line differs outside the coordinates (columns 31-54)", False
    element = a[76:78].strip().upper()
    if element not in HYDROGEN_SYMBOLS:
        return f"coordinates of a non-hydrogen atom (element {element or '?'!r}) differ", False
    return None, True


def _compare_cif_row(a: _AtomRow | str | None, b: _AtomRow | str | None) -> tuple[str | None, bool]:
    """(difference or None, hydrogen moved) for two different lines of an mmCIF file."""
    if a is None or b is None:
        return "line differs", False
    if isinstance(a, str) or isinstance(b, str):
        return a if isinstance(a, str) else b, False
    if (a.symbol_index, a.coordinate_indices) != (b.symbol_index, b.coordinate_indices):
        return "_atom_site loops have different columns", False
    coordinates = set(a.coordinate_indices)
    other = [n for n in range(len(a.fields)) if n not in coordinates and a.fields[n] != b.fields[n]]
    if other:
        return f"_atom_site fields differ at column(s) {', '.join(str(n + 1) for n in other)}", False
    if all(a.fields[n] == b.fields[n] for n in coordinates):
        return None, False  # only the whitespace between fields differs
    symbol = a.fields[a.symbol_index].upper()
    if symbol not in HYDROGEN_SYMBOLS:
        return f"coordinates of a non-hydrogen atom (type_symbol {symbol!r}) differ", False
    return None, True


def compare(optimised: Path, not_optimised: Path, max_diffs: int = 10) -> Comparison:
    """Compare two result files; keeps at most max_diffs differences (all are counted)."""
    fmt_a, fmt_b = _file_format(optimised), _file_format(not_optimised)
    if fmt_a != fmt_b:
        raise ValueError(f"the files have different formats: {optimised.name} ({fmt_a}), {not_optimised.name} ({fmt_b})")
    lines_a, lines_b = _read_lines(optimised), _read_lines(not_optimised)
    rows_a = _cif_atom_rows(lines_a) if fmt_a == "cif" else {}
    rows_b = _cif_atom_rows(lines_b) if fmt_a == "cif" else {}

    result = Comparison()
    total = 0

    def add(text: str) -> None:
        nonlocal total
        total += 1
        if len(result.differences) < max_diffs:
            result.differences.append(text)

    if len(lines_a) != len(lines_b):
        add(f"line count differs: {len(lines_a)} (optimised) vs {len(lines_b)} (not optimised)")
    for i, (a, b) in enumerate(zip(lines_a, lines_b)):
        if a == b:
            continue
        if fmt_a == "pdb":
            reason, moved = _compare_pdb_line(a, b)
        else:
            reason, moved = _compare_cif_row(rows_a.get(i), rows_b.get(i))
        if reason is not None:
            add(f"line {i + 1}: {reason}\n  optimised:     {a!r}\n  not optimised: {b!r}")
        elif moved:
            result.moved_hydrogens += 1
    if total > len(result.differences):
        result.differences.append(f"... and {total - len(result.differences)} more difference(s)")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that two results differ only in hydrogen x/y/z (see the module docstring)."
    )
    parser.add_argument("optimised", type=Path, help="MAIN_RESULT_optimized.pdb|.cif")
    parser.add_argument("not_optimised", type=Path, help="MAIN_RESULT.pdb|.cif of a run without --optimize-hydrogens")
    parser.add_argument("--max-diffs", type=int, default=10, help="differences to print (default 10)")
    args = parser.parse_args(argv)
    try:
        result = compare(args.optimised, args.not_optimised, args.max_diffs)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not result.ok:
        print(f"FAIL: {args.optimised} and {args.not_optimised} differ in more than hydrogen coordinates:")
        for text in result.differences:
            print(text)
        return 1
    print(f"OK: only hydrogen coordinates differ ({result.moved_hydrogens} hydrogen(s) moved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

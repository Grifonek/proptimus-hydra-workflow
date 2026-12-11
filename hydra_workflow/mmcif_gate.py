"""Validation gate: does a HYDRA mmCIF result introduce PDBx/mmCIF dictionary errors?

Used in two ways:

* by the workflow: ``validate_result_cif`` (``check_result``) is called once at the end of
  ``MainRunner._run_steps`` for CIF inputs when ``--validate-mmcif`` is given (off by default,
  never in the app).
  It runs ``gemmi validate -d DICT`` and pdbe-mmcif-validator (errors only) on the input and the
  result, writes ``analysis/mmcif_validation.json`` and raises ``MmcifValidationError`` (the job
  fails) when the result has issue kinds the input does not;
* by hand, as the command-line script below (gemmi only).

The output file is validated against the PDBx/mmCIF dictionary with gemmi in two modes:

* ``dictionary``: types, enumerations, ranges, unique keys, mandatory items and unknown tags
  (the ``gemmi validate -d DICT`` equivalent);
* ``parents``: the same plus parent/child (item-linked-group) checks
  (the ``gemmi validate -p -d DICT`` equivalent).

With ``--input`` the input file is validated the same way. Every message is normalised to an error
*kind* (block name, counts and offending values removed; tag and category names kept) and the gate
fails only on kinds that the output has and the input does not ("introduced"). Kinds that the input
has and the output does not are reported as "resolved". Without ``--input`` the gate passes only when
the output has no error at all.

Exit codes: 0 pass, 1 fail, 2 usage or I/O error.

Usage (with the workflow's dependencies installed, which pin gemmi)::

    python -m hydra_workflow.mmcif_gate --input 1ca2.cif --output MAIN_RESULT.cif
    python -m hydra_workflow.mmcif_gate --output MAIN_RESULT.cif
    python -m hydra_workflow.mmcif_gate --self-test

The dictionary is ``hydra_workflow/dictionaries/mmcif_pdbx_v50.dic`` (version 5.419, kept in git).
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
import tempfile
from pathlib import Path

import gemmi
# pdbe-mmcif-validator installs top-level modules (validate_mmcif, metadata_completeness, ...)
from metadata_completeness import compute_metadata_completeness
from validate_mmcif import ValidatorFactory

DEFAULT_DICT = Path(__file__).resolve().parent / "dictionaries" / "mmcif_pdbx_v50.dic"
MMCIF_VALIDATION_FILENAME = "mmcif_validation.json"

# gemmi.cif.Ddl flags per mode. The other flags keep the gemmi defaults, which match the
# `gemmi validate` CLI defaults (context checks are off there unless -c is given).
MODES = {
    "dictionary": {"use_linked_groups": False, "use_context": False},
    "parents": {"use_linked_groups": True, "use_context": False},
}


class GateError(Exception):
    """Usage or I/O problem (exit code 2)."""


class MmcifValidationError(Exception):
    """The result introduces mmCIF issues, or the validation could not run (the job fails)."""


# --------------------------------------------------------------------------- normalisation
#
# A gemmi message looks like  "[path:line ][BLOCK] text"  where text may span several lines.
# A kind is the text with:
#   1. the "path:line " and "[BLOCK] " prefixes removed; when the text names no tag, the tag
#      written on that line of the file is prepended (gemmi omits it for non-looped items);
#   2. offending values replaced by "<v>": everything after "got:", "range:", "1st miss:",
#      "first one:" (the value ends the message and may span lines), "key(s):" lines
#      ("id=0" -> "id=<v>"), and the value before "is not one of the allowed values";
#   3. the list of allowed enumeration values dropped (it is fixed by the dictionary);
#   4. stand-alone numbers (counts) replaced by "N" and "keys"/"key" unified to "key(s)";
#      digits inside names (_database_2, ptnr1_...) are kept;
#   5. continuation lines stripped and joined with " | ".

_PREFIX_RE = re.compile(r"^(?:(?P<path>.+?):(?P<line>\d+) )?\[[^\]\n]*\] ")
_TAG_RE = re.compile(r"_[A-Za-z0-9_\[\]]+\.[A-Za-z0-9_\[\]%/-]+")
_ENUM_RE = re.compile(r"^(?P<tag>.*?: )?(?P<value>.*?) is not one of the allowed values:.*", re.S)
_VALUE_AFTER_RE = re.compile(r"(got: |range: |1st miss: |first one: ).*", re.S)
_KEY_VALUE_RE = re.compile(r"^(\s*[A-Za-z0-9_]+)=.*$")
_NUMBER_RE = re.compile(r"(?<![\w.+-])[-+]?\d+(?:\.\d+)?(?![\w.])")


@functools.lru_cache(maxsize=4)
def _file_lines(path: str) -> tuple[str, ...]:
    try:
        return tuple(Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return ()


def _tag_on_line(path: str, line_no: int) -> str | None:
    lines = _file_lines(path)
    if not 1 <= line_no <= len(lines):
        return None
    match = _TAG_RE.match(lines[line_no - 1].strip())
    return match.group(0) if match else None


def normalise(message: str) -> str:
    """Return the error kind of one gemmi validation message."""
    
    match = _PREFIX_RE.match(message)
    text = message[match.end():] if match else message
    if match and match.group("path") and not _TAG_RE.search(text.split("\n", 1)[0]):
        tag = _tag_on_line(match.group("path"), int(match.group("line")))
        if tag:
            text = f"{tag}: {text}"

    enum = _ENUM_RE.match(text)
    if enum:
        text = f"{enum.group('tag') or ''}<v> is not one of the allowed values"
    # The value is always last in the message and may be a multi-line text field.
    text = _VALUE_AFTER_RE.sub(r"\1<v>", text)

    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        line = _KEY_VALUE_RE.sub(r"\1=<v>", line)
        line = _NUMBER_RE.sub("N", line)
        line = re.sub(r"\bkeys?\b", "key(s)", line)
        lines.append(line)
    return " | ".join(lines)


def self_test() -> None:
    cases = {
        "[1CA2] category atom_site has 2330 duplicated keys:\n  id=0":
            "category atom_site has N duplicated key(s): | id=<v>",
        "[X] category atom_site has 1 duplicated key:\n  id=7":
            "category atom_site has N duplicated key(s): | id=<v>",
        "[1CA2] category atom_site has 2330 duplicated keys, first one: id=0":
            "category atom_site has N duplicated key(s), first one: <v>",
        "[TEST] missing mandatory tag: _atom_site.label_seq_id":
            "missing mandatory tag: _atom_site.label_seq_id",
        "[TEST] unknown tag _foo.bar": "unknown tag _foo.bar",
        "f.cif:7 [TEST] _atom_site.group_PDB: FOO is not one of the allowed values:\n\tATOM\n\tHETATM":
            "_atom_site.group_PDB: <v> is not one of the allowed values",
        "f.cif:7 [TEST] _atom_site.occupancy: expected number, got: 'x y'":
            "_atom_site.occupancy: expected number, got: <v>",
        "[1CA2] 168 missing parent(s) in item-linked-group atom_site 8:\n"
        "  child:  _atom_site.label_comp_id+label_entity_id+label_seq_id\n"
        "  parent: _entity_poly_seq.mon_id+entity_id+num\n"
        "  1st miss: ZN+2+.":
            "N missing parent(s) in item-linked-group atom_site N: | "
            "child:  _atom_site.label_comp_id+label_entity_id+label_seq_id | "
            "parent: _entity_poly_seq.mon_id+entity_id+num | 1st miss: <v>",
        "[TEST] missing _entity.id\n  parent of _atom_site.label_entity_id":
            "missing _entity.id | parent of _atom_site.label_entity_id",
        "[TEST] parent tag of _database_2.database_id is absent: _x_1.y":
            "parent tag of _database_2.database_id is absent: _x_1.y",
    }
    for message, expected in cases.items():
        got = normalise(message)
        assert got == expected, f"normalise({message!r})\n  got:      {got!r}\n  expected: {expected!r}"

    # Same kind across different blocks, counts and values.
    assert normalise("[A] category atom_site has 5 duplicated keys:\n  id=1") == normalise(
        "[B] category atom_site has 9 duplicated keys:\n  id=3"
    )
    # Different tags stay different kinds.
    assert normalise("[A] missing mandatory tag: _atom_site.id") != normalise(
        "[A] missing mandatory tag: _atom_site.type_symbol"
    )

    # A message without a tag gets the tag written on the reported line.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "t.cif"
        path.write_text("data_T\n_cell.entry_id T\n_cell.length_b -5\n", encoding="utf-8")
        assert normalise(f"{path}:3 [T] value out of expected range: -5") == (
            "_cell.length_b: value out of expected range: <v>"
        )
        assert normalise(f"{path}:3 [T] expected number, got: abc") == (
            "_cell.length_b: expected number, got: <v>"
        )
        # A multi-line text-field value is one value.
        assert normalise(f"{path}:3 [T] expected number, got: ;\n-5\n;") == (
            "_cell.length_b: expected number, got: <v>"
        )
    pdbe_cases = {
        ("_chem_comp_bond.value_order", "Value 'SING' is not in enumeration examples: ['arom', 'sing']"):
            "_chem_comp_bond.value_order: Value <v> is not in enumeration examples: <list>",
        ("_atom_site.label_asym_id", "Foreign key value 'B' in '_atom_site.label_asym_id' does not exist "
         "in parent item '_struct_asym.id' (parent category 'struct_asym')"):
            "_atom_site.label_asym_id: Foreign key value <v> in '_atom_site.label_asym_id' does not exist "
            "in parent item '_struct_asym.id' (parent category 'struct_asym')",
        ("_atom_site.id", "Duplicate item '_atom_site.id' (first occurrence at line 12)"):
            "_atom_site.id: Duplicate item '_atom_site.id' (first occurrence at line N)",
        ("_atom_site.label_seq_id", "Composite key (A, 5) does not exist in parent category 'entity_poly_seq' "
         "(expected combination of _entity_poly_seq.entity_id, _entity_poly_seq.num)"):
            "_atom_site.label_seq_id: Composite key (<v>) does not exist in parent category 'entity_poly_seq' "
            "(expected combination of <v>)",
    }
    for (item, message), expected in pdbe_cases.items():
        got = normalise_pdbe(item, message)
        assert got == expected, f"normalise_pdbe({item!r}, {message!r})\n  got:      {got!r}\n  expected: {expected!r}"
    print("self-test: ok")


# --------------------------------------------------------------------------- validation


def read_cif(path: Path) -> gemmi.cif.Document:
    if not path.is_file():
        raise GateError(f"file not found: {path}")
    try:
        return gemmi.cif.read(str(path))
    except (RuntimeError, ValueError) as exc:
        raise GateError(f"cannot read {path}: {exc}") from exc


class Validator:
    """One gemmi Ddl per mode, the dictionary read once per mode."""

    def __init__(self, dict_path: Path, verbose: bool = False, modes: tuple[str, ...] = tuple(MODES)):
        self._messages: list[str] = []
        self._ddls = {}
        for mode in modes:
            flags = MODES[mode]
            ddl = gemmi.cif.Ddl(logger=self._messages.append, **flags)
            # read_ddl consumes the document, so each mode reads its own copy.
            ddl.read_ddl(read_cif(dict_path))
            # Notes about the dictionary itself (e.g. "Bad DDL2: different parents for
            # _diffrn_refln.frame_id"), not about the validated files.
            for note in self._messages if verbose else []:
                print(f"note ({mode} dictionary): {note}", file=sys.stderr)
            self._messages.clear()
            self._ddls[mode] = ddl

    def validate(self, path: Path) -> dict[str, list[str]]:
        """Return the raw messages per mode."""
        reports = {}
        for mode, ddl in self._ddls.items():
            doc = read_cif(path)
            self._messages.clear()
            ddl.validate_cif(doc)
            reports[mode] = list(self._messages)
        self._messages.clear()
        return reports


def kinds(messages: list[str]) -> set[str]:
    return {normalise(message) for message in messages}


def _print_list(title: str, items: list[str]) -> None:
    print(f"  {title} ({len(items)})")
    for item in items:
        print(f"    - {item}")


def run_gate(input_path: Path | None, output_path: Path, dict_path: Path, verbose: bool) -> bool:
    for path in (input_path, output_path):
        if path is not None and not path.is_file():
            raise GateError(f"file not found: {path}")
    validator = Validator(dict_path, verbose)
    output_reports = validator.validate(output_path)
    input_reports = validator.validate(input_path) if input_path else None

    passed = True
    summary = []
    for mode in MODES:
        out_kinds = kinds(output_reports[mode])
        print(f"\n=== mode: {mode} ===")
        if verbose:
            if input_reports is not None:
                _print_list(f"input messages ({input_path})", input_reports[mode])
            _print_list(f"output messages ({output_path})", output_reports[mode])
        if input_reports is None:
            introduced, resolved, in_count = sorted(out_kinds), [], None
            _print_list("output kinds", sorted(out_kinds))
        else:
            in_kinds = kinds(input_reports[mode])
            introduced = sorted(out_kinds - in_kinds)
            resolved = sorted(in_kinds - out_kinds)
            in_count = len(in_kinds)
            _print_list("input kinds", sorted(in_kinds))
            _print_list("output kinds", sorted(out_kinds))
            _print_list("introduced kinds (FAIL)", introduced)
            _print_list("resolved kinds (info)", resolved)
        passed = passed and not introduced
        summary.append((mode, in_count, len(out_kinds), len(introduced), len(resolved)))

    print("\n=== summary ===")
    print(f"  {'mode':<11} {'input':>6} {'output':>7} {'introduced':>11} {'resolved':>9}")
    for mode, in_count, out_count, introduced_count, resolved_count in summary:
        in_text = "-" if in_count is None else str(in_count)
        print(f"  {mode:<11} {in_text:>6} {out_count:>7} {introduced_count:>11} {resolved_count:>9}")
    print(f"\nRESULT: {'PASS' if passed else 'FAIL'}")
    return passed


# --------------------------------------------------------------------------- workflow gate
#
# A pdbe-mmcif-validator issue has no code; its kind is "item: message" with the offending
# values, list contents and line numbers replaced (names of items and categories are kept).

_PDBE_VALUE_RES = (
    (re.compile(r"((?:value|expression|ID) )'[^']*'", re.I), r"\1<v>"),
    (re.compile(r"\(value=[^,]*,"), "(value=<v>,"),
    (re.compile(r"Composite key \(.*?\) does"), "Composite key (<v>) does"),
    (re.compile(r"expected combination of .*\)$"), "expected combination of <v>)"),
    (re.compile(r"(examples|Valid IDs|one of): .*$"), r"\1: <list>"),
    (re.compile(r"line \d+"), "line N"),
)


_PDBE_ENUM_RE = re.compile(r"Value '(.*)' is not in enumeration examples: ")


def _ucode_case_only(issue, dictionary) -> bool:
    """pdbe-mmcif-validator 0.2.1 compares enumerations case-sensitively, but ucode items are not."""
    item_def = dictionary.items.get(issue.item, {})
    match = _PDBE_ENUM_RE.match(issue.message)
    return (
        match is not None
        and item_def.get("type") == "ucode"
        and match.group(1).lower() in {value.lower() for value in item_def.get("enumerations", [])}
    )


def normalise_pdbe(item: str, message: str) -> str:
    """Return the error kind of one pdbe-mmcif-validator issue."""
    for pattern, replacement in _PDBE_VALUE_RES:
        message = pattern.sub(replacement, message)
    return f"{item}: {message}"


def _issues(validator: Validator, dict_path: Path, path: Path) -> tuple[set[str], set[str], float]:
    """Error kinds (gemmi + pdbe), pdbe warning kinds and the pdbe metadata completeness of one file."""
    errors = {f"gemmi: {kind}" for kind in kinds(validator.validate(path)["dictionary"])}
    pdbe_issues, dictionary, mmcif = ValidatorFactory.validate(dict_path, path)
    warnings = set()
    for issue in pdbe_issues:
        if _ucode_case_only(issue, dictionary):
            continue
        kind = f"pdbe: {normalise_pdbe(issue.item, issue.message)}"
        (errors if issue.severity == "error" else warnings).add(kind)
    completeness = compute_metadata_completeness(dictionary, mmcif, validation_errors=pdbe_issues)
    return errors, warnings, completeness.percentage


def check_result(input_path: Path, output_path: Path, report_path: Path, dict_path: Path = DEFAULT_DICT) -> None:
    """Fail when the result has error kinds its input does not; the report is written either way."""
    try:
        validator = Validator(dict_path, modes=("dictionary",))
        in_errors, in_warnings, in_completeness = _issues(validator, dict_path, input_path)
        out_errors, out_warnings, out_completeness = _issues(validator, dict_path, output_path)
    except Exception as exc:
        raise MmcifValidationError(f"mmCIF validation could not run: {exc}") from exc

    introduced = sorted(out_errors - in_errors)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "passed": not introduced,
        "dictionary": dict_path.name,
        "introduced_errors": introduced,
        "resolved_errors": sorted(in_errors - out_errors),
        "input_errors": sorted(in_errors),
        "output_errors": sorted(out_errors),
        "input_warnings": sorted(in_warnings),
        "output_warnings": sorted(out_warnings),
        "metadata_completeness": {"input": in_completeness, "output": out_completeness},
    }, indent=2), encoding="utf-8")

    if introduced:
        shown = "; ".join(introduced[:3]) + ("; ..." if len(introduced) > 3 else "")
        raise MmcifValidationError(
            f"Result failed mmCIF validation: {len(introduced)} new issue type(s): {shown}"
        )


def validate_result_cif(input_path: str, suffix: str, result_path: str, output_dir: str | Path) -> None:
    """Fail the run when a CIF result has mmCIF issues its CIF input does not (PDB inputs are
    skipped); the report is analysis/mmcif_validation.json"""

    if suffix != "cif" or Path(result_path).suffix != ".cif":
        return
    check_result(
        Path(input_path),
        Path(result_path),
        Path(output_dir) / "analysis" / MMCIF_VALIDATION_FILENAME,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that a HYDRA mmCIF result introduces no PDBx/mmCIF dictionary errors "
        "compared with its input."
    )
    parser.add_argument("--input", type=Path, help="Input mmCIF given to HYDRA.")
    parser.add_argument("--output", type=Path, help="HYDRA mmCIF result (MAIN_RESULT.cif).")
    parser.add_argument(
        "--dict",
        type=Path,
        default=DEFAULT_DICT,
        help=f"PDBx/mmCIF dictionary (default: {DEFAULT_DICT}).",
    )
    parser.add_argument("--verbose", action="store_true", help="Also print the raw gemmi messages.")
    parser.add_argument("--self-test", action="store_true", help="Run the normalisation self-checks.")
    args = parser.parse_args(argv)  # exits 2 on usage errors

    if args.self_test:
        self_test()
        return 0
    if args.output is None:
        parser.print_usage(sys.stderr)
        print("error: --output is required", file=sys.stderr)
        return 2

    try:
        return 0 if run_gate(args.input, args.output, args.dict, args.verbose) else 1
    except GateError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

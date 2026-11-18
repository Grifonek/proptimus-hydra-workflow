"""Validation gate: does a HYDRA mmCIF result introduce PDBx/mmCIF dictionary errors?

Dev script, used by hand. It is not run by the worker, the API or CI.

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

Usage (with the API venv, which has gemmi pinned)::

    api/hydra-api-venv/bin/python workflow/validate_mmcif.py --input 1ca2.cif --output MAIN_RESULT.cif
    api/hydra-api-venv/bin/python workflow/validate_mmcif.py --output MAIN_RESULT.cif
    api/hydra-api-venv/bin/python workflow/validate_mmcif.py --self-test

The dictionary defaults to ``workflow/.cache/mmcif_pdbx_v50.dic``; it is downloaded from wwPDB and
gunzipped there when missing, and reused afterwards.
"""

from __future__ import annotations

import argparse
import functools
import gzip
import re
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import gemmi

DICT_URL = "https://mmcif.wwpdb.org/dictionaries/ascii/mmcif_pdbx_v50.dic.gz"
DEFAULT_DICT = Path(__file__).resolve().parent / ".cache" / "mmcif_pdbx_v50.dic"

# gemmi.cif.Ddl flags per mode. The other flags keep the gemmi defaults, which match the
# `gemmi validate` CLI defaults (context checks are off there unless -c is given).
MODES = {
    "dictionary": {"use_linked_groups": False, "use_context": False},
    "parents": {"use_linked_groups": True, "use_context": False},
}


class GateError(Exception):
    """Usage or I/O problem (exit code 2)."""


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
    print("self-test: ok")


# --------------------------------------------------------------------------- validation


def ensure_dictionary(path: Path) -> Path:
    if path.is_file():
        return path
    print(f"Dictionary not found at {path}; downloading {DICT_URL}", file=sys.stderr)
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
            with urllib.request.urlopen(DICT_URL, timeout=120) as response:
                with gzip.GzipFile(fileobj=response) as unzipped:
                    shutil.copyfileobj(unzipped, tmp)
        tmp_path.chmod(0o644)
        tmp_path.replace(path)
    except (OSError, EOFError) as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise GateError(f"cannot download the dictionary: {exc}") from exc
    return path


def read_cif(path: Path) -> gemmi.cif.Document:
    if not path.is_file():
        raise GateError(f"file not found: {path}")
    try:
        return gemmi.cif.read(str(path))
    except (RuntimeError, ValueError) as exc:
        raise GateError(f"cannot read {path}: {exc}") from exc


class Validator:
    """One gemmi Ddl per mode, the dictionary read once per mode."""

    def __init__(self, dict_path: Path, verbose: bool = False):
        self._messages: list[str] = []
        self._ddls = {}
        for mode, flags in MODES.items():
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
    validator = Validator(ensure_dictionary(dict_path), verbose)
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
        help=f"PDBx/mmCIF dictionary (default: {DEFAULT_DICT}; downloaded when missing).",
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

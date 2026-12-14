#!/usr/bin/env python3
"""Sorts the differences between the port run and the baseline (ADR-0001).

    test_structures/compare_port.py [--baseline B] [--port P] [--before R0] [--reference R1]
                                    [--exceptions FILE]

Defaults: baseline/, after/, reference/ce29a87/, reference/f8625f2/ next to this script.
Every file in which the port run differs from the baseline (compared as compare.sh does) is
printed with one label:

  INTENDED    the reference run (f8625f2) also differs from ce29a87's output in that file,
              or the file matches a line of the decided-exceptions list (ADR-0003, ADR-0004);
  UNVERIFIED  ce29a87 or f8625f2 failed on a run of that entry, or did not run it;
  REGRESSION  anything else.

The exceptions file has one `<glob><TAB><reason>` per line (glob over the path relative to the
tree, e.g. `*/input_metadata/covalent_links.json`), `#` starts a comment line.
Entries that a routine run left out (`SKIPPED` in the summary.txt of the baseline or the port
run) are not compared and are named in a `SKIPPED` line.
Exit code: 0 no regression, 1 at least one regression, 2 usage error.
"""

import argparse
import fnmatch
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Files compare.sh does not compare: they differ between two runs of the same code.
SKIP = re.compile(r"(\.stdout\.log|\.result\.json|(^|/)summary\.txt|/analysis/benchmark\.json"
                  r"|/analysis/run_log\.json|/hydride_(ligands|whole_structure)\.log)$")


def files(tree):
    return {p.relative_to(tree).as_posix() for p in tree.rglob("*")
            if p.is_file() and not SKIP.search(p.relative_to(tree).as_posix())}


def content(path):
    """The file's bytes without the lines compare.sh ignores (run path, run date)."""
    data = path.read_bytes()
    rel = path.as_posix()
    if rel.endswith("/protein_atom_audit.json"):
        drop = lambda line: b'"source_structure":' in line
    elif rel.endswith("/fixed_structure/pdbfixer.pdb"):
        drop = lambda line: line.startswith(b"REMARK   1 CREATED WITH OPENMM")
    else:
        return data
    return b"".join(line for line in data.splitlines(keepends=True) if not drop(line))


def differs(a, b, rel):
    pa, pb = a / rel, b / rel
    if pa.is_file() != pb.is_file():
        return True
    if not pa.is_file():
        return False
    return content(pa) != content(pb)


def verified_entries(tree):
    """Entries <ID> whose runs are all `ok` in the tree's summary.txt."""
    status = {}
    summary = tree / "summary.txt"
    lines = summary.read_text().splitlines() if summary.is_file() else []
    for line in lines:
        word, _, run = line.partition(" ")
        if word in ("ok", "FAILED"):
            entry = run.split("/", 1)[0]
            status[entry] = status.get(entry, True) and word == "ok"
    return {entry for entry, ok in status.items() if ok}


def skipped_entries(tree):
    """Entries <ID> that a routine run of run_workflow.sh left out (`SKIPPED` in summary.txt)."""
    summary = tree / "summary.txt"
    lines = summary.read_text().splitlines() if summary.is_file() else []
    return {line.split(" ", 1)[1].split("/", 1)[0] for line in lines if line.startswith("SKIPPED ")}


def read_exceptions(path):
    """Decided exceptions: lines `<glob><TAB><reason>`, `#` starts a comment line."""
    if path is None:
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        glob, _, reason = line.partition("\t")
        out.append((glob.strip(), reason.strip()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, default=HERE / "baseline")
    ap.add_argument("--port", type=Path, default=HERE / "after")
    ap.add_argument("--before", type=Path, default=HERE / "reference" / "ce29a87")
    ap.add_argument("--reference", type=Path, default=HERE / "reference" / "f8625f2")
    ap.add_argument("--exceptions", type=Path, default=None)
    args = ap.parse_args(argv)
    exceptions = read_exceptions(args.exceptions)

    base, port = args.baseline.resolve(), args.port.resolve()
    before, ref = args.before.resolve(), args.reference.resolve()
    for tree in (base, port, before, ref):
        if not tree.is_dir():
            ap.error(f"no tree at {tree}")
    skipped = skipped_entries(base) | skipped_entries(port)
    if skipped:
        print(f"SKIPPED {' '.join(sorted(skipped))} (not run; FULL=1 run_workflow.sh runs them)")
    both = {f for f in files(base) | files(port) if f.split("/", 1)[0] not in skipped}
    diff = sorted(f for f in both if differs(base, port, f))
    if not diff:
        print(f"NO DIFFERENCE: {len(both)} files")
        return 0
    verified = verified_entries(before) & verified_entries(ref)
    counts = {"INTENDED": 0, "REGRESSION": 0, "UNVERIFIED": 0}
    for rel in diff:
        note = ""
        if rel.split("/", 1)[0] not in verified:
            label = "UNVERIFIED"
        elif differs(before, ref, rel):
            label = "INTENDED"
        elif reason := next((r for g, r in exceptions if fnmatch.fnmatchcase(rel, g)), None):
            label, note = "INTENDED", f" (exception: {reason})"
        else:
            label = "REGRESSION"
        counts[label] += 1
        print(f"{label} {rel}{note}")
    print(f"{len(diff)} differing files: {counts['INTENDED']} intended, "
          f"{counts['REGRESSION']} regression, {counts['UNVERIFIED']} unverified by reference")
    return 1 if counts["REGRESSION"] else 0


if __name__ == "__main__":
    sys.exit(main())

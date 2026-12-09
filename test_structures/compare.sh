#!/usr/bin/env bash
# Compares two outputs of run_workflow.sh byte for byte.
#
#   test_structures/compare.sh [A] [B]     (default: baseline after)
#
# Not compared, because they differ between two runs of the same code:
#   *.stdout.log, summary.txt, analysis/benchmark.json (run times),
#   analysis/run_log.json (timestamps), *.result.json (manifests: run times).
# Not compared because the baseline (made before the split, when Hydride wrote them to
# the working directory) lacks them: hydride_ligands.log, hydride_whole_structure.log.
# formal_charges/protein_atom_audit.json is compared without its "source_structure"
# line (absolute path of the run's output folder), fixed_structure/pdbfixer.pdb without
# its "REMARK   1 CREATED WITH OPENMM <version>, <date>" line (date of the run).
# Files that exist in only one of the two trees are listed and fail the check.
# Entries a routine run of run_workflow.sh left out (`SKIPPED` in either summary.txt) are not
# compared and are named in a SKIPPED line.
# compare_port.py repeats these rules (skipped files, ignored lines): change both together.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
A=$(realpath "${1:-$HERE/baseline}")
B=$(realpath "${2:-$HERE/after}")

skip='(\.stdout\.log|\.result\.json|(^|/)summary\.txt|/analysis/benchmark\.json|/analysis/run_log\.json|/hydride_(ligands|whole_structure)\.log)$'
fail=0

skipped=$(cat "$A/summary.txt" "$B/summary.txt" 2>/dev/null \
    | sed -n 's#^SKIPPED \([^/]*\)/.*#\1#p' | sort -u | tr '\n' ' ')
skip_entries=$(for id in $skipped; do printf '|^%s/' "$id"; done)
if [ -n "$skipped" ]; then
    echo "SKIPPED ${skipped% } (not run; FULL=1 run_workflow.sh runs them)"
fi

list() {
    (cd "$1" && find . -type f | sed 's#^\./##' | grep -Ev "$skip${skip_entries}" | sort)
}

only=$(comm -3 <(list "$A") <(list "$B"))
if [ -n "$only" ]; then
    echo "Files in only one tree (left: $A, right: $B):"
    echo "$only"
    fail=1
fi

while IFS= read -r f; do
    if [[ $f == */protein_atom_audit.json ]]; then
        cmp -s <(grep -v '"source_structure":' "$A/$f") <(grep -v '"source_structure":' "$B/$f") \
            || { echo "DIFFERS $f"; fail=1; }
    elif [[ $f == */fixed_structure/pdbfixer.pdb ]]; then
        cmp -s <(grep -v '^REMARK   1 CREATED WITH OPENMM' "$A/$f") \
               <(grep -v '^REMARK   1 CREATED WITH OPENMM' "$B/$f") \
            || { echo "DIFFERS $f"; fail=1; }
    else
        cmp -s "$A/$f" "$B/$f" || { echo "DIFFERS $f"; fail=1; }
    fi
done < <(comm -12 <(list "$A") <(list "$B"))

if [ $fail -eq 0 ]; then
    echo "IDENTICAL: $(list "$A" | wc -l) files"
fi
exit $fail

#!/usr/bin/env bash
# Regression check, step 1: runs `hydra-workflow run` on every structure in inputs/ with
# the web app's parameters (radius 12.0, PDBFixer on, no H optimisation, auxiliary files
# kept) at pH 7.0, the CLI default, and stores each output dir in OUT/<ID>/<file>_<ext>/.
# Step 2 is compare.sh against baseline/ (output of the last accepted version).
#
#   test_structures/run_workflow.sh [OUT]        (default OUT: test_structures/after)
#   env: PY (python with the workflow's dependencies, default: python3)
#        HYDRA_CCD_PATH (default: CCD/components-pub.sdf in the repo root)
#        JOBS (parallel runs, default 6)
#        FULL (1: also run the slow entries of SLOW_ENTRIES; default: a routine run leaves them
#              out and lists them as SKIPPED in summary.txt; a new baseline needs FULL=1)
#        INPUTS (folder with one subfolder <ID>/ per entry, default: test_structures/inputs;
#                another folder is used by docs/covalent_rules/extended_validation.py)
#        PH (pH of the runs, default 7.0, the CLI default and the pH of the baseline; only the
#            reference trees of the finished port of f8625f2 were made at PH=7.2, see the README)
#
# The package is taken from this checkout (PYTHONPATH), not from an installed copy.
# Every run starts in its own empty working directory under .work/, so a run that
# still read or wrote anything relative to the working directory would show up.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
PY=${PY:-python3}
HYDRA_CCD_PATH=${HYDRA_CCD_PATH:-$REPO/CCD/components-pub.sdf}
OUT=$(realpath -m "${1:-$HERE/after}")
JOBS=${JOBS:-6}
FULL=${FULL:-0}
# 6YFN (deposited mmCIF, 90 chains) is the only input of the chunked protein path and takes
# about 20 minutes, as long as all the other runs together.
SLOW_ENTRIES="6YFN"
INPUTS=$(realpath "${INPUTS:-$HERE/inputs}")
PH=${PH:-7.0}

if [ ! -f "$HYDRA_CCD_PATH" ]; then
    echo "CCD file not found: $HYDRA_CCD_PATH (set HYDRA_CCD_PATH)" >&2
    exit 1
fi
if [ -e "$OUT" ]; then
    echo "$OUT already exists, remove it or pass another OUT" >&2
    exit 1
fi
mkdir -p "$OUT"

run_one() {
    local input=$1
    local id ext name work
    id=$(basename "$(dirname "$input")")
    ext=${input##*.}
    name="$(basename "$input" ."$ext")_$ext"
    work="$HERE/.work/$id/$name"
    rm -rf "$work"
    mkdir -p "$work" "$OUT/$id"
    local status=ok
    (cd "$work" && PYTHONPATH="$REPO" "$PY" -m hydra_workflow run \
        --input-protein "$input" \
        --output-dir "$work/out" \
        --manifest "$OUT/$id/$name.result.json" \
        --cutoff-radius 12.0 \
        --ph "$PH" \
        --keep-auxiliary-files) >"$OUT/$id/$name.stdout.log" 2>&1 || status=FAILED
    if [ -d "$work/out" ]; then
        mv "$work/out" "$OUT/$id/$name"
    fi
    if [ -n "$(ls -A "$work")" ]; then
        echo "WROTE TO CWD $id/$name: $(ls -A "$work" | tr '\n' ' ')"
    fi
    rm -rf "$work"
    echo "$status $id/$name"
}
export -f run_one
export HERE REPO PY OUT HYDRA_CCD_PATH PH

# Largest input first, so the slowest runs start at once instead of last; the order
# changes nothing in the outputs, only the wall time.
inputs=$(find "$INPUTS" -type f \( -name '*.pdb' -o -name '*.cif' \) -printf '%s\t%p\n' \
    | sort -t "$(printf '\t')" -k1,1nr -k2,2 | cut -f2-)
: >"$OUT/summary.txt"
if [ "$FULL" != 1 ]; then
    for id in $SLOW_ENTRIES; do
        while IFS= read -r input; do
            [ "$(basename "$(dirname "$input")")" = "$id" ] || continue
            ext=${input##*.}
            echo "SKIPPED $id/$(basename "$input" ."$ext")_$ext" | tee -a "$OUT/summary.txt"
        done <<<"$inputs"
        inputs=$(grep -v "/$id/[^/]*$" <<<"$inputs" || true)
    done
fi
[ -z "$inputs" ] || printf '%s\n' "$inputs" \
    | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {} | tee -a "$OUT/summary.txt"
rm -rf "$HERE/.work"

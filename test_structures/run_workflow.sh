#!/usr/bin/env bash
# Regression check, step 1: runs `hydra-workflow run` on every structure in inputs/ with
# the web app's parameters (radius 12.0, pH 7.2, PDBFixer on, no H optimisation,
# auxiliary files kept) and stores each output dir in OUT/<ID>/<file>_<ext>/.
# Step 2 is compare.sh against baseline/ (output of the last accepted version).
#
#   test_structures/run_workflow.sh [OUT]        (default OUT: test_structures/after)
#   env: PY (python with the workflow's dependencies, default: python3)
#        HYDRA_CCD_PATH (default: CCD/components-pub.sdf in the repo root)
#        JOBS (parallel runs, default 4)
#        INPUTS (folder with one subfolder <ID>/ per entry, default: test_structures/inputs;
#                another folder is used by docs/covalent_rules/extended_validation.py)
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
JOBS=${JOBS:-4}
INPUTS=$(realpath "${INPUTS:-$HERE/inputs}")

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
        --ph 7.2 \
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
export HERE REPO PY OUT HYDRA_CCD_PATH

find "$INPUTS" -type f \( -name '*.pdb' -o -name '*.cif' \) | sort \
    | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {} | tee "$OUT/summary.txt"
rm -rf "$HERE/.work"

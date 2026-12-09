#!/usr/bin/env bash
# Output trees for the validation of the metal-site rules (validation.py,
# pipeline_benchmark.py). Runs `hydra_workflow run` on the mmCIF inputs of the
# validation sets only (test_structures/inputs/<ID>/<ID>.cif, IDs of XRAY and NEUTRON
# in validation.py), with the parameters and output layout of
# test_structures/run_workflow.sh (OUT/<ID>/<ID>_cif/, radius 12.0, PDBFixer on, no
# H optimisation, auxiliary files kept, own empty working dir per run, summary.txt).
#
#   docs/metal_rules/run_validation_trees.sh without OUT
#       all 40 entries at pH 7.2 with the metal-site step bypassed (python_without_rules)
#   docs/metal_rules/run_validation_trees.sh crystal-ph OUT
#       the 21 neutron entries with the rules, each at its _exptl_crystal_grow.pH from
#       data/neutron (7.2 where none is recorded; no pD correction); OUT/ph.tsv lists them
#
#   env: PY (python with the workflow's dependencies, default: python3)
#        HYDRA_CCD_PATH (default: CCD/components-pub.sdf in the repo root)
#        JOBS (parallel runs, default 4)
#
# The tree with the rules at pH 7.2 is the regression tree of PH=7.2 run_workflow.sh.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PY:-python3}
HYDRA_CCD_PATH=${HYDRA_CCD_PATH:-$REPO/CCD/components-pub.sdf}
JOBS=${JOBS:-4}
MODE=${1:-}
if [ $# -ne 2 ] || { [ "$MODE" != without ] && [ "$MODE" != crystal-ph ]; }; then
    echo "usage: $0 without|crystal-ph OUT" >&2
    exit 2
fi
OUT=$(realpath -m "$2")

if [ ! -f "$HYDRA_CCD_PATH" ]; then
    echo "CCD file not found: $HYDRA_CCD_PATH (set HYDRA_CCD_PATH)" >&2
    exit 1
fi
if [ -e "$OUT" ]; then
    echo "$OUT already exists, remove it or pass another OUT" >&2
    exit 1
fi
mkdir -p "$OUT"
WORK=$(mktemp -d "$OUT/.work.XXXXXX")

# "<ID> <pH>" per run
if [ "$MODE" = without ]; then
    RUNNER="$PY $HERE/python_without_rules"
    (cd "$HERE" && "$PY" -c 'from validation import XRAY, NEUTRON
for pdb in [*XRAY, *NEUTRON]: print(pdb, 7.2)') >"$WORK/runs"
else
    RUNNER="$PY"
    (cd "$HERE" && "$PY" -c 'from validation import NEUTRON, crystal_ph
for pdb in NEUTRON:
    ph = crystal_ph(pdb)
    print(pdb, 7.2 if ph is None else ph, "recorded" if ph is not None else "none recorded, 7.2 used")
') >"$WORK/ph"
    printf 'pdb\tpH\tsource\n' >"$OUT/ph.tsv"
    awk '{s=$3; for (i=4; i<=NF; i++) s=s" "$i; print $1"\t"$2"\t"s}' "$WORK/ph" >>"$OUT/ph.tsv"
    cut -d' ' -f1,2 "$WORK/ph" >"$WORK/runs"
fi

run_one() {
    local id=$1 ph=$2
    local input="$REPO/test_structures/inputs/$id/$id.cif"
    local name="${id}_cif"
    local work="$WORK/$id/$name"
    mkdir -p "$work" "$OUT/$id"
    local status=ok
    # shellcheck disable=SC2086  # RUNNER is "PY [wrapper]"
    (cd "$work" && PYTHONPATH="$REPO" $RUNNER -m hydra_workflow run \
        --input-protein "$input" \
        --output-dir "$work/out" \
        --manifest "$OUT/$id/$name.result.json" \
        --cutoff-radius 12.0 \
        --ph "$ph" \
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
export REPO RUNNER OUT WORK HYDRA_CCD_PATH

sort "$WORK/runs" | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _ | tee "$OUT/summary.txt"
rm -rf "$WORK"

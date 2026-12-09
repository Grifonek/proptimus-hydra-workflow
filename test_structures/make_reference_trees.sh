#!/usr/bin/env bash
# Makes the reference trees of the port of f8625f2 (ADR-0001): runs the test set with the
# code of ce29a87 (the commit f8625f2 was written on) and of f8625f2 itself. f8625f2's
# output is the reference run; compare_port.py compares it with ce29a87's output.
#
#   test_structures/make_reference_trees.sh [COMMIT...]     (default: ce29a87 f8625f2)
#   env: PY, HYDRA_CCD_PATH, JOBS as for run_workflow.sh (always the full set, FULL=1)
#
# For each commit, a clean export (git archive, not this checkout) is unpacked into
# reference/src-<commit>/, this checkout's run_workflow.sh (develop's parameters) is copied
# into it, and it is run at PH=7.2 on this checkout's inputs/ into reference/<commit>/. Next to
# the tree, reference/<commit>.commit records the commit and the script used, and
# reference/<commit>.failed lists the FAILED and WROTE TO CWD runs (empty when none).
# The export is removed afterwards. reference/ is gitignored and made once; every port
# ticket reuses it. An existing reference/<commit>/ is refused.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
REF="$HERE/reference"
REF_PH=7.2
export HYDRA_CCD_PATH=${HYDRA_CCD_PATH:-$REPO/CCD/components-pub.sdf}

if [ ! -f "$HYDRA_CCD_PATH" ]; then
    echo "CCD file not found: $HYDRA_CCD_PATH (set HYDRA_CCD_PATH)" >&2
    exit 1
fi
if ! grep -q -- '--ph "$PH" ' "$HERE/run_workflow.sh"; then
    echo "run_workflow.sh no longer takes the pH from PH; the reference trees are made at pH 7.2 (ADR-0001)" >&2
    exit 1
fi

commits=("$@")
[ ${#commits[@]} -gt 0 ] || commits=(ce29a87 f8625f2)

for c in "${commits[@]}"; do
    git -C "$REPO" rev-parse --verify --quiet "$c^{commit}" >/dev/null \
        || { echo "not a commit: $c" >&2; exit 1; }
    if [ -e "$REF/$c" ]; then
        echo "$REF/$c already exists, remove it first" >&2
        exit 1
    fi
done

script_commit=$(git -C "$REPO" rev-parse HEAD)
script_dirty=$(git -C "$REPO" status --porcelain -- test_structures/run_workflow.sh)

for c in "${commits[@]}"; do
    full=$(git -C "$REPO" rev-parse --verify "$c^{commit}")
    src="$REF/src-$c"
    rm -rf "$src"
    mkdir -p "$src"
    git -C "$REPO" archive "$full" | tar -x -C "$src"
    mkdir -p "$src/test_structures"
    cp "$HERE/run_workflow.sh" "$src/test_structures/run_workflow.sh"
    echo "== $c: running the test set into $REF/$c"
    FULL=1 PH="$REF_PH" INPUTS="$HERE/inputs" "$src/test_structures/run_workflow.sh" "$REF/$c" >/dev/null
    {
        echo "commit $full"
        echo "subject $(git -C "$REPO" log -1 --format=%s "$full")"
        echo "export git archive $full"
        echo "run_workflow.sh from $script_commit${script_dirty:+ (uncommitted changes)}"
        echo "inputs $HERE/inputs"
        echo "pH $REF_PH"
        echo "ccd $HYDRA_CCD_PATH"
        echo "made $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    } >"$REF/$c.commit"
    grep -E '^(FAILED|WROTE TO CWD) ' "$REF/$c/summary.txt" >"$REF/$c.failed" || true
    rm -rf "$src"
    echo "== $c: $(grep -c '^ok ' "$REF/$c/summary.txt") ok, $(wc -l <"$REF/$c.failed") failed or wrote to cwd"
done

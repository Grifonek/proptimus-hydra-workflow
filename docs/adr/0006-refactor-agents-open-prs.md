# Refactor tickets: agents commit and open PRs into the integration branch

The cleanup of the orchestration layer (dead code, a readable `main.py`, one owner of the output
layout, named hand-offs between steps) is split into four tickets handed to fresh agents, like the
port tickets of ADR-0005. AGENTS.md makes agents git-read-only, so the same scoped exception is
extended to these four tickets: the agent may create `refactor/<n>-<slug>` from a freshly fetched
`origin/port/covalent-bonds-rules`, commit, push it to `origin` and open a PR with base
`port/covalent-bonds-rules`. It never merges, never pushes to develop or main and never force-pushes.
Because auto mode refuses git writes authorised only by issue text, the agent finishes all checks,
then asks the user in chat before it commits, pushes and opens the PR. The user merges each PR by
hand.

## Consequences

- The tickets form a chain (1 → 2 → 3 → 4), each started only after the one before it is merged,
  because they all edit `main.py` (and 2–4 also `recompute.py`).
- None of them may change a result: each must reproduce the accepted baseline byte for byte with the
  FULL regression check (6YFN included), and an extra before/after check covers what the
  regression check does not run (`recompute` and `--delete-auxiliary-files`). Only the measured
  seconds in `benchmark.json` and the timestamps in `run_log.json` may differ.
- The command line, `result.json`, `request.json` and the output dir layout stay as they are, so the
  web app needs no change.

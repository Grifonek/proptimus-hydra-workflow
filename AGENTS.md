# AGENTS.md

Rules for every coding agent working in this repository (Claude, Codex, Cursor, ...).
Setup, CLI, output formats and the regression check are documented in [README.md](README.md). Read it
before touching installation, the command line or the outputs.

## What this repository is

- `hydra_workflow/` is the scientific pipeline of HYDRA (hydrogens and formal charges for PDB and mmCIF
  structures): `MainRunner` in `hydra_workflow/main.py`, the recompute in `hydra_workflow/recompute.py`,
  the steps in `hydra_workflow/services/`.
- The web app [proptimus-hydra](https://gitlab.ics.muni.cz/ceitec-cf-biodata/proptimus-hydra) pins one
  commit of this repository (`api/workflow.ref` there) and runs it in its workers as a subprocess:
  `python -m hydra_workflow run|recompute ...`.
- Remotes: GitHub `origin` is the main one, GitLab is a second remote. The user pushes by hand.

## Git: read-only

The user does every git write. Agents use only read-only git: `status`, `diff`, `log`, `show`, `blame`.
Never run `git add`, `commit`, `push`, `stash`, `reset`, `restore`, `checkout`/`switch`, `rebase`, `merge`,
`cherry-pick`, `branch -d/-D`, `tag`, `clean`, or anything else that changes the index, history, branches
or the working tree through git. Leave changes uncommitted in the working tree.

Scoped exception, for the port of f8625f2 only (ADR-0005): an agent working on a port ticket may
create `port/<ticket-slug>` from `port/covalent-bonds-rules`, commit, push it to `origin` and open a PR
with base `port/covalent-bonds-rules`. It never merges, never pushes to develop or main and never
force-pushes. The user merges each PR by hand and finally merges `port/covalent-bonds-rules` into
develop.

## Results stay byte-identical

- The output of the workflow is the scientific result. Keep it byte-identical unless the user explicitly
  asks for a change in results (protonation, charges, hydrogen optimisation, the MoleculeKit patch
  behaviour).
- After every change in `hydra_workflow/`, run the regression check and report the outcome (README,
  "Regression check"): from the repository root, with the environment active,
  `rm -rf test_structures/after && PY=python test_structures/run_workflow.sh`, then
  `test_structures/compare.sh`, then `python test_structures/check_invariants.py`. `compare.sh` must
  print `IDENTICAL` and `check_invariants.py` must print `INVARIANTS PASSED`, every run in
  `after/summary.txt` must be `ok` (or `SKIPPED`), and no run may print `WROTE TO CWD`. Always run this
  routine check: it leaves out the slow 6YFN (the only input of the chunked protein path). Run the
  full check (`FULL=1` in front of `run_workflow.sh`) only when the user asks for it in chat; if a
  change can reach the protein charge step or its chunked path, say so in the report and leave the
  decision to the user. If it needs the CCD file or the environment and they are
  missing, tell the user instead of skipping silently.
- Never overwrite or delete `test_structures/baseline/`; only the user accepts a new baseline.
- Never add lines to `test_structures/known_violations.tsv` or change their reasons on your own; only
  the user accepts a known violation. A fix that removes violations may drop their lines
  (`--write-known`); say so in the report.
- Optionally, for results the web app shows, also compare with `api/precomputed_results/` (`1h2o`,
  `2pws`) of `proptimus-hydra` using `compare_two_structures.py`.
- Nothing may read or write relative to the working directory: inputs come from arguments, the
  environment (`HYDRA_CCD_PATH`) or package data (`hydra_workflow/data/`, `hydra_workflow/dictionaries/`),
  and all outputs go into `--output-dir`.

## Interface to the web app

The command line (`hydra_workflow/cli.py`: options, exit codes), the manifest (`result.json`),
`request.json` of `recompute`, the output dir layout the app reads (`main_results/`, `formal_charges/`,
`hydride/`, `input_metadata/`, `analysis/`, what `--delete-auxiliary-files` keeps) and the module
`hydra_workflow.contract` are an interface used by proptimus-hydra (`api/backend/services/pipeline.py`,
`api/backend/worker.py`, `api/backend/domain.py`). Changes there must stay backward compatible, or be
coordinated with a change in the app; say so in the final report. Everything else in the package is
internal. Keep the README in sync with any change of this interface.

## Dependencies

- Python is 3.12 (`requires-python = ">=3.12,<3.13"` in `pyproject.toml`).
- Ask before adding a dependency. Pin every dependency to an exact version in `pyproject.toml`; the
  result depends on these versions, so changing a pin is a change that needs the regression check.
- Install nothing globally or system-wide and create no new venvs; syncing the existing environment
  (`uv pip install -e .`) is fine.
- A new system binary or runtime file also needs a change in the app's `api/Dockerfile`; tell the user.

## Secrets

Never print or copy secret values (`GITLAB_TOKEN` and other tokens). The CCD file (`CCD/`) is large and
not in git; do not add it.

## How to work

- Make minimal, focused diffs. Leave unrelated code, formatting and naming as they are.
- When the request is ambiguous, ask instead of guessing.
- When a change affects installation, the CLI, the outputs or the regression check, update README.md in
  the same change.

## Checks before reporting done

- `python -m compileall -q hydra_workflow` with the environment active.
- Import the entry modules:
  `python -c "import hydra_workflow.main, hydra_workflow.recompute, hydra_workflow.cli, hydra_workflow.contract"`.
- The unit tests, with the environment active: `python -m unittest discover -s tests` (unittest only,
  README, "Regression check"). Every test must pass.
- After a change in `hydra_workflow/` or in a dependency pin: the regression check above, including
  `check_invariants.py`.

## Final report

End every task with:

- the changed files,
- which checks ran and their result, and which checks did not run and why,
- what the user must do by hand: new env vars to set, processes to restart, `npm install` or
  `pip install` to re-run, anything to commit.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues of Grifonek/proptimus-hydra-workflow (`gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Default labels: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

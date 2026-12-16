# HYDRA workflow

The scientific pipeline of HYDRA: it adds hydrogens and formal charges to a protein structure in PDB or
mmCIF format. It is a Python package (`hydra_workflow`) with a command line (`hydra-workflow`).
How the pipeline works is described in the project wiki.

## Installation

Requirements:

- Python 3.12 (newer versions are not supported by the scientific dependencies).
- Git and a C compiler (`hydride` is installed from Git and builds a C extension; PROPTIMUS RAPHAN,
  not on PyPI, is installed from Git too).
- The CCD file, see [CCD file](#ccd-file).

From the repository root:

```bash
uv venv --python 3.12 .venv        # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -e .                # or: pip install -e .   (dev tools: -e ".[dev]")
```

All dependencies are pinned to exact versions in `pyproject.toml`, because the result depends on them.

### MoleculeKit settings

The workflow changes MoleculeKit 1.10.5 (pinned) at run time, for its own `systemPrepare` calls only
(`hydra_workflow/services/system_prepare_chunks.py`, `system_prepare`): no pdb2pqr debumping, pdb2pqr's
H-bond optimisation only in the histidine step, the termini protonated for the pH and the force-field
charges kept. No manual patch of the installed MoleculeKit is needed; a MoleculeKit patched by hand
with the former `sed` commands (`debump=False`, `opt=False`, `("ffcharge", "charge")`) gives the same result.

### CCD file

The pipeline reads the wwPDB Chemical Component Dictionary `components-pub.sdf` (about 160 MB, not in
git). Pass it with `--ccd-path` or set `HYDRA_CCD_PATH`.

The results are tested with the snapshot of 2025-11-14. Download it from the GitLab package registry
(needs a GitLab token with the `read_api` scope):

```bash
mkdir -p CCD
curl --fail --header "PRIVATE-TOKEN: $GITLAB_TOKEN" -o CCD/components-pub.sdf \
  "https://gitlab.ics.muni.cz/api/v4/projects/ceitec-cf-biodata%2Fproptimus-hydra/packages/generic/ccd/2025.11.14/components-pub.sdf"
sha256sum CCD/components-pub.sdf   # 6d8a93f29028d8c60bd998ab518468705fa0ef13673678ffd2fa94c87222f0a8
export HYDRA_CCD_PATH="$PWD/CCD/components-pub.sdf"
```

The current release is also available from wwPDB
(`curl --fail https://files.wwpdb.org/pub/pdb/data/monomers/components-pub.sdf.gz | gunzip > CCD/components-pub.sdf`);
it is updated weekly, so it can change the results of structures with new or revised components.

## Usage

`hydra-workflow` and `python -m hydra_workflow` are the same command. Both subcommands write everything
into `--output-dir` and finish with a JSON manifest; they do not depend on the working directory.

### `hydra-workflow run`

```bash
hydra-workflow run --input-protein 1h2o.cif --output-dir out/1h2o --ccd-path CCD/components-pub.sdf
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--input-protein F` | required | input structure (`.pdb`, `.cif` or `.mmcif`) |
| `--output-dir D` | required | output directory, created if missing |
| `--ccd-path P` | `$HYDRA_CCD_PATH` | CCD file `components-pub.sdf`; required |
| `--ph X` | `7.0` | pH of the protonation and formal charge estimation (0 to 14) |
| `--cutoff-radius R` | `12.0` | context shell (Å) of the chain chunks of the protein charge step; a structure that fits one pdb2pqr input is one chunk without one |
| `--no-fix` | PDBFixer on | skip the PDBFixer structure repair |
| `--add-missing-heteroatoms` | off | let PDBFixer also add missing heavy atoms of hetero residues (from the CCD) |
| `--optimize-hydrogens` | off | optimise hydrogen positions with PROPTIMUS RAPHAN, see [Hydrogen optimisation](#hydrogen-optimisation) |
| `--hydrogen-optimisation-cpus N` | `1` | worker processes of PROPTIMUS RAPHAN in the hydrogen optimisation (integer ≥ 1, else exit code 2); no effect without `--optimize-hydrogens`; the result does not depend on it |
| `--validate-mmcif` | off | fail a CIF run if the result has mmCIF errors the input does not have |
| `--keep-auxiliary-files` | default | keep all intermediate files |
| `--delete-auxiliary-files` | | after success, delete intermediate files not needed by `recompute` |
| `--run-id ID` | output dir name | run id in the logs |
| `--manifest M` | `<output-dir>/result.json` | path of the manifest |

Only model 1 of a multi-model input is used, and of alternate locations one conformer is kept.

Main outputs:

| Path | Content |
| --- | --- |
| `main_results/MAIN_RESULT.pdb\|cif` | the result, in the input's format (with `--optimize-hydrogens`: the unfinalised input of the hydrogen optimisation, see below) |
| `main_results/charge_sources.json` | where each formal charge comes from |
| `formal_charges/` | formal charges, histidine tautomers, audits of metal sites and covalent links |
| `hydride/` | source structure of the final hydrogenation (`protein_w_hs_on_ligands.cif`, mmCIF for every input, original chain IDs) and the inputs of `recompute` |
| `input_metadata/` | data of the input preserved for the output (numbering, records) |
| `analysis/run_log.json`, `analysis/benchmark.json` | run log with warnings, step timings |
| `hydrogen_optimization/final/MAIN_RESULT_optimized.*` | the result with `--optimize-hydrogens` |

With `--optimize-hydrogens` the result is `hydrogen_optimization/final/MAIN_RESULT_optimized.*` (the
manifest's `result_path`), and `charge_sources.json` is written next to it. Only that file is finalised:
`main_results/MAIN_RESULT.*` then stays the final hydrogenation's raw output, the input of the hydrogen
optimisation, without formal charges, bonds, CRYST1 or the input's B-factors and occupancies. Read the
result from `result_path`, not from `main_results/`.

`python scripts/check_hydrogen_only_diff.py OPTIMISED NOT_OPTIMISED` checks an optimised result
against `main_results/MAIN_RESULT.*` of a run of the same input without `--optimize-hydrogens`: it passes
(exit 0) only if every line is identical except the x/y/z of hydrogen atoms, and otherwise prints the
first differences (exit 1).

#### Hydrogen optimisation

With `--optimize-hydrogens`, after the final hydrogenation and before the result is finalised,
[PROPTIMUS RAPHAN](https://github.com/sb-ncbr/proptimus_raphan) (GFN-FF through the `gfnff` and `ase`
packages, installed with the workflow; no system binaries) moves the hydrogens of the whole final system
(protein, ligands, water) in its hydrogens-only mode. It runs in a child process
(`python -m hydra_workflow.services.raphan_runner`, `OMP_NUM_THREADS=1`, no timeout) on a copy of the
structure that carries the formal charges of the final hydrogenation. RAPHAN uses
`--hydrogen-optimisation-cpus` worker processes (default 1, each single-threaded); the result is
byte-identical for any number (`tests/test_raphan_runner.py` checks 1 against 2 on a peptide), only the
run time changes. The run log's metadata records it as `hydrogen_optimisation_cpus`. Only the new hydrogen x/y/z
are copied into the workflow's own structure, matched by chain, residue number, insertion code, residue
name and atom name; RAPHAN's rewritten file is not used. Its scratch dir
`hydrogen_optimization/<stem>_<timestamp>/` (input copy, log, one folder per residue) is deleted after
the step. `hydrogen_optimization/final/MAIN_RESULT_optimized.*` is then finalised like `MAIN_RESULT.*`,
so it differs from the result of a run without the flag only in hydrogen coordinates. When RAPHAN fails
or its output cannot be mapped safely, the run log gets `hydrogen_optimisation.command_failed` (its
`error` says why) and the structure passes through unchanged; the run stays `ok`. That is the case on a
non-zero exit, an exit 0 without the result JSON (RAPHAN's bare `exit()`), a missing optimised file, a
different atom count, an atom key missing or duplicated in either file, or a heavy atom of RAPHAN's
output more than 0.002 Å from ours (RAPHAN rounds coordinates to 0.001 Å). Residues whose substructure
RAPHAN reports as unconverged keep RAPHAN's hydrogen positions and are listed in
`hydrogen_optimisation.hydrogens_not_optimised` (`data`: `residue_count`, `residues` as
`{chain_id, residue_id, residue_name}`, no insertion code). Heavy atoms without a formal charge are taken
as neutral (`hydrogen_optimisation.neutral_charges`).

`hydra_workflow/output_layout.py` defines every path of this layout that another step, `recompute` or
the web app reads, and `not_auxiliary_files`, the files `--delete-auxiliary-files` keeps (the result
and its `charge_sources.json`, the source structure, the `formal_charges/`, `hydride/` and
`input_metadata/` inputs of `recompute`, the normalised input and the `analysis/` files).

Every `WARNING` and `ERROR` event of `run_log.json` carries a top-level `code` next to `level` and
`message`, e.g. `pdbfixer.atoms_added`: one code per family of events, defined in
`hydra_workflow/services/event_codes.py` (`EventCode`, exported by `hydra_workflow.contract`). The
variants of a family differ in the message and in `data`. Readers select events by code, never by
message; a code keeps its value once used. `tests/test_event_codes.py` fails on a WARNING or ERROR
logged without a known code.

### `hydra-workflow recompute`

Recomputes the hydrogens of an earlier run with changed formal charges (e.g. after a manual
charge edit). `--output-dir` must already contain the `hydride/`, `formal_charges/` and `input_metadata/` files
of the earlier run; the new result is written there too.

```bash
hydra-workflow recompute --output-dir out/1h2o-edit --request request.json --parent-dir out/1h2o
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--output-dir D` | required | directory with the inherited inputs; results go into it |
| `--request R` | required | `request.json`, see below |
| `--parent-dir P` | none | output dir of the earlier run (fallback reference for water hydrogens of old jobs) |
| `--run-id ID` | output dir name | as for `run` |
| `--manifest M` | `<output-dir>/result.json` | as for `run` |

`request.json` (see the docstring of `hydra_workflow.recompute.recompute`):

| Field | Required | Meaning |
| --- | --- | --- |
| `formal_charges` | yes | new charge of every atom of the source structure (list) |
| `selected_atom_indices` | yes | atoms whose charge the user may have changed (no hydrogens) |
| `parent_formal_charges` | no | charges of the earlier run, to mark changed atoms as `Manual` |
| `histidine_tautomers` | no | ring N atom indices chosen to carry the H |
| `pH` | no | default `7.0` |
| `output_format` | no | `"pdb"` or `"cif"`; default: format of the original input |
| `log_metadata` | no | metadata of `run_log.json` |
| `log_events` | no | events copied to the start of `run_log.json` |

A recompute reads the CCD file from `HYDRA_CCD_PATH`.

### Manifest and exit codes

The manifest (`<output-dir>/result.json` by default) is written as the last step; its paths are
relative to the output dir.

```text
completed: {"status": "completed", "result_path", "source_structure_path",
            "formal_charges_path" (run only), "formal_charges", "hydride_warnings", "benchmark"}
failed:    {"status": "failed", "error", "error_detail", "traceback", "benchmark" (recompute only)}
```

| Exit code | Meaning |
| --- | --- |
| `0` | completed (manifest written) |
| `1` | failed (manifest written) |
| `2` | argument error, no manifest |
| `3` | the manifest could not be written; traceback on stderr |

Any other code means the process died before writing the manifest.

### Python API

`hydra_workflow.contract` is the only module meant for import by other code: histidine
tautomer helpers (`HISTIDINE_TAUTOMERS_FILENAME`, `histidine_h_atom`, `histidine_rings`,
`parse_histidine_tautomers`, `substituted_ring_nitrogen`) and `apply_struct_conn_bond_orders`, which
restores the bond orders of `_struct_conn` links that biotite reads as single bonds, and `EventCode` /
`ALL_EVENT_CODES`, the codes of the run log's WARNING and ERROR events. Everything else is
internal. The command line, the manifest, `request.json` and `contract` form the stable interface and
change only backward compatibly.

## Development

Repository layout:

```text
hydra_workflow/          the package:
  cli.py                 the command line (hydra-workflow run|recompute) and the manifest
  main.py                MainRunner: run() does the bookkeeping, _run_steps() lists the pipeline steps
  recompute.py           hydra-workflow recompute
  run_record.py          step timings, analysis/benchmark.json and the run log of run and recompute
  output_layout.py       the output dir layout (paths read across steps) and the files that are not auxiliary
  mmcif_gate.py          the optional mmCIF validation gate (--validate-mmcif)
  contract.py            the names the web app imports
  services/              the pipeline steps
  data/, dictionaries/   ligand and cofactor charge tables, PDBx/mmCIF dictionary
tests/                   unit tests
test_structures/         regression check (inputs, scripts, known violations)
scripts/                 dev tools (valence, H...H contacts, metal rules, ligand table PDF,
                         check_hydrogen_only_diff.py: optimised result differs only in hydrogen x/y/z)
docs/                    ADRs and the metal-site / covalent-anchor rule documents with their validation
diagrams/                diagrams of the pipeline steps
compare_two_structures.py, run_pdb_cif_comparison.py, comparison/   result comparison tools
```

### Tests

```bash
python -m unittest discover -s tests     # from the repository root
python -m pyflakes hydra_workflow tests  # no unused imports or locals (pyflakes is in the dev extra)
```

### Regression check

Results must stay byte-identical unless a change in results is intended. After a change in
`hydra_workflow/` or in a dependency pin, run the workflow on `test_structures/inputs/` and compare it
with `test_structures/baseline/` (the last accepted output, gitignored):

```bash
rm -rf test_structures/after
PY=python test_structures/run_workflow.sh      # writes test_structures/after/ (FULL=1: also the slow 6YFN, the only input split into several chunks)
test_structures/compare.sh                     # baseline/ vs after/
python test_structures/check_invariants.py     # chemical checks against known_violations.tsv
```

It passes when `compare.sh` prints `IDENTICAL`, `check_invariants.py` prints `INVARIANTS PASSED`,
every run in `after/summary.txt` is `ok` (or `SKIPPED`) and no run prints `WROTE TO CWD`.
`run_workflow.sh` reads `PY`, `HYDRA_CCD_PATH` (default `CCD/components-pub.sdf`), `JOBS` (default 6),
`FULL` and `PH` (default 7.0). After a change of the ligand step also run
`python test_structures/check_ligand_paths.py`.

When a change in results is intended, review the differences; a new baseline must be a `FULL=1` run
and is accepted by the maintainer.

`run_workflow.sh` runs only `run --keep-auxiliary-files`. For a change that must not change results
in the other entry points (e.g. a refactor of `main.py`, `recompute.py` or the output layout), also
compare them with a base commit:

```bash
rm -rf test_structures/entrypoints
python test_structures/check_entrypoints.py --base <commit>   # default HEAD; about a minute
```

It runs the package of `<commit>` (a clean `git archive` export) and a copy of the working tree's
`hydra_workflow/` (untracked files included, `__pycache__` left out) on 1H2O (PDB), 2PWS (mmCIF) and
4EIC (mmCIF; heme Fe, two Cys–heme links declared in `_struct_conn`): `run --delete-auxiliary-files`
(same kept files, same bytes), `run --keep-auxiliary-files`, and `recompute` on a copy of that run's
`hydride/`, `formal_charges/` and `input_metadata/` with a fixed `request.json` (two changed
charges, one chosen histidine tautomer, `parent_formal_charges`; built from the base's run, kept in
`entrypoints/requests/`). The output dirs and the manifests are compared byte for byte, ignoring
only the seconds in `benchmark.json` (and its copy in the manifests), the timestamps in
`run_log.json` and the run date in the OpenMM remark of `pdbfixer.pdb`. It passes when it prints
`ENTRYPOINTS IDENTICAL`; otherwise it lists every difference, failed run or `WROTE TO CWD`. Outputs
go to `test_structures/entrypoints/` (gitignored; `--out` for another folder, not on a small tmpfs
such as `/tmp`; the runs' `TMPDIR` is inside it); `--compare-only` compares an existing
`entrypoints/base` and `entrypoints/work` again.

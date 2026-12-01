# Workflow (scientific pipeline)

The pipeline that adds hydrogens to a structure: `MainRunner` in `main.py`, with the steps in
`services/`. The worker in `api/` imports and runs it; it uses the API's Python environment
(`api/requirements.txt`, see [api/README.md](../api/README.md#development-setup)).

Steps of a run, in order (`MainRunner.run`): optional PDBFixer repair, saving the input metadata,
residue renumbering, ligand extraction and formal charges, Hydride on ligands, protein formal charges,
Hydride on the whole structure, optional xtb hydrogen optimisation, output finalisation (PDB or mmCIF).

Run it standalone from this folder (API venv active; options: `python main.py --help`):

```bash
python main.py --input-protein protein_structures/<file>.cif --ph 7.2
```

## CCD file

The pipeline reads the wwPDB Chemical Component Dictionary from `CCD/components-pub.sdf` (about 160 MB,
not in git). Use the pinned snapshot from the project's GitLab Generic Package Registry (package `ccd`,
version `2025.11.14`; CI downloads it the same way, see `.gitlab-ci.yml`), with a GitLab token that has
the `read_api` scope. From the repository root:

```bash
mkdir -p workflow/CCD
curl --fail --header "PRIVATE-TOKEN: $GITLAB_TOKEN" -o workflow/CCD/components-pub.sdf \
  "https://gitlab.ics.muni.cz/api/v4/projects/ceitec-cf-biodata%2Fproptimus-hydra/packages/generic/ccd/2025.11.14/components-pub.sdf"
sha256sum workflow/CCD/components-pub.sdf   # must equal CCD_SHA256 in api/Dockerfile
```

The API image build fails if the file is missing or its checksum differs.

## Output: formal charge sources

Each run records which tool or data set gave every atom its formal charge (`services/charge_sources.py`):
`MoleculeKit` (protein step), `Curated table`, `CCD` or `Dimorphite-DL` (ligands, per atom from the
Dimorphite-DL mask) and `Manual` (atoms whose charge a recompute changed); hydrogens have none. It is written
twice as `{"labels": [...], "codes": [...]}`: `formal_charges/charge_sources.json` in the hydride source
order (like `formal_charges.npy`; recomputes inherit and update it) and `charge_sources.json` next to the
result file, in its atom order (served to the viewer). It does not change the result.

## Output: numbering and preserved input data

Residues are numbered internally 1..n per chain (in file order, no insertion codes), so residue keys
never collide. Before anything changes the input, the original identity of every residue is saved in
`run/input_metadata/residue_map.json` (schema in `services/input_metadata.py`), and the last step
restores the original author chain, `auth_seq_id` and insertion code in the result file. The map is
always kept (also with `keep_auxiliary_files=false`) and recompute jobs inherit it.

For CIF input, the result also gets the input's `label_asym_id`, `label_entity_id` and `label_seq_id`
back (`.` for waters, ions and ligands) and the input's `_entity`, `_struct_asym`, `_entity_poly` and
`_entity_poly_seq` categories, saved at the start in `run/input_metadata/preserved_blocks.cif` (kept and
inherited like the residue map). PDB results are unchanged.

Bonds in a CIF result: `_chem_comp_bond` lists every intra-residue bond of the final structure (HYDRA's
hydrogen names included, orders from the workflow's bond list). `_struct_conn` (with `_struct_conn_type`)
holds the input's rows whose two partner atoms exist in the result, copied verbatim, also saved in
`preserved_blocks.cif`. Without input `_struct_conn` rows, it lists the workflow's inter-residue bonds
instead. PDB results keep their CONECT records.

Disulfides: the disulfide bonds the input declares (`_struct_conn` rows of type `disulf`, PDB `SSBOND`
records) are saved at the start in `run/input_metadata/disulfides.json` (kept and inherited like the
residue map). The final Hydride step gives their sulfurs no hydrogen, whatever the S-S distance up to
3.5 Å; without a declaration, two cysteine sulfurs at most 2.7 Å apart count as a disulfide.

B-factors: every heavy atom of the input keeps its input B-factor, matched by its original identity and
saved at the start in `run/input_metadata/atom_b_factors.json` (kept and inherited like the residue map).
Each hydrogen gets the B-factor of its bonded heavy atom (from the final bond list). Atoms added by PDBFixer,
atoms without an input value and hydrogens whose parent has no value get `0.0` in both formats, never `?`
(Biopython and ProDy reject `?` in `B_iso_or_equiv`). Recomputes of jobs created before this file existed leave the B-factor column as written.

Anisotropic displacement data: when the input has it (`_atom_site_anisotrop`, PDB `ANISOU`), every heavy
atom of the input that has a row keeps it, matched by its original identity (model 1, first altloc, as
for the B-factors) and saved at the start in `run/input_metadata/atom_anisotrop.json` (kept and inherited
like the residue map; not written for inputs without such data). A CIF result gets `_atom_site_anisotrop`
with the input's columns: the tensor values (and their esds) verbatim, the id and atom identity columns
from the result's `atom_site`. A PDB result gets an `ANISOU` record after each matched `ATOM`/`HETATM`
record, with the input's six values verbatim. Hydrogens and atoms added by PDBFixer get none.

Metadata: a CIF result gets the input's `_entry`, `_struct`, `_cell` and `_symmetry` verbatim, and its
data block is named like the input's (`data_1CA2`; `structure` when the input's name is empty or
invalid). `_chem_comp` keeps the input rows of the comp_ids still in the result, drops the others and
adds rows for new comp_ids from biotite's bundled CCD; `_atom_type` gets a row for each new element (in
practice `H`). A category the input lacks is not written. These are saved in `preserved_blocks.cif` as
well. A PDB result gets the input's `CRYST1` record verbatim, saved at the start in
`run/input_metadata/cryst1.pdb` (kept and inherited like the residue map); no other header record is
added.

Residue schemes: a CIF result gets the input's `_pdbx_poly_seq_scheme` and `_pdbx_nonpoly_scheme` (saved
in `preserved_blocks.cif`), matched to the result's residues by author identity. A sequence position the
input did not model but the result has gets its author fields filled; one the input modelled but the
result lacks gets `?`. A `_pdbx_nonpoly_scheme` row without its residue in the result is dropped. No rows
are added; an input without these categories gives a result without them.

## Dev tools

These are not run by the worker or CI. Use the API venv (`api/hydra-api-venv/bin/python`).

### Comparing results

After a change in this folder, compare the results for the precomputed structures in
`api/precomputed_results/` (`1h2o`, `2pws`) with a fresh run (from this folder):

```bash
python compare_two_structures.py <new>/main_results/MAIN_RESULT.pdb \
  ../api/precomputed_results/1h2o/main_results/MAIN_RESULT.pdb
```

The mismatches go to `comparison/two_structures_comparison.json` (`--output` changes it).

### Validating mmCIF results

With `--validate-mmcif` (`mmcif_validation_enabled=True` in `MainRunner.run`; off by default and
always off in the app) a job with a CIF input ends with an mmCIF validation gate
(`mmcif_gate.check_result`, called once in `MainRunner.run` right after `finalize_output`). It
validates the input and `MAIN_RESULT.cif` with
`gemmi validate -d` and with pdbe-mmcif-validator against `dictionaries/mmcif_pdbx_v50.dic`
(PDBx/mmCIF 5.419, kept in git). The job **fails** when the result has an error kind that the input does
not have. pdbe warnings and its metadata completeness score are only reported. The full report is
`analysis/mmcif_validation.json`. PDB inputs and manual recompute jobs (`SELECTED_MAIN_RESULT.cif`)
are not checked. Without the flag the gate does not run and no report is written.

`mmcif_gate.py` also works by hand (gemmi only) and fails only on errors that HYDRA **introduced**,
i.e. error kinds the result has and its input does not:

```bash
python mmcif_gate.py --input 1ca2.cif --output MAIN_RESULT.cif
python mmcif_gate.py --output MAIN_RESULT.cif   # no input: pass = no errors
python mmcif_gate.py --self-test
```

It runs two modes, dictionary checks only (`gemmi validate -d`) and with parent/child checks
(`gemmi validate -p -d`), and prints the input, output, introduced and resolved error kinds per mode
(`--verbose` adds the raw messages). Exit code: 0 pass, 1 introduced errors, 2 usage or I/O error.
`--dict PATH` uses another dictionary than `dictionaries/mmcif_pdbx_v50.dic`.

With `--optimize-hydrogens` the result is `hydrogen_optimization/final/MAIN_RESULT_optimized.cif` in the
run directory, not `main_results/MAIN_RESULT.cif`. The optimisation needs `xtb` on `PATH`; without it
the step is skipped.

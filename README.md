# HYDRA workflow

The scientific pipeline of HYDRA: it adds hydrogens and formal charges to a PDB or mmCIF structure.
It is a Python package (`hydra_workflow`) with a command line (`hydra-workflow`). The web app
[proptimus-hydra](https://gitlab.ics.muni.cz/ceitec-cf-biodata/proptimus-hydra) runs it as a subprocess
in its workers, pinned to one commit of this repository (`api/workflow.ref` there).

Steps of a run, in order (`MainRunner.run` in `hydra_workflow/main.py`): choice of one conformer
(altlocs, see [Alternate locations and occupancy](#alternate-locations-and-occupancy)), saving the input
metadata, conversion of a PDB input to the internal mmCIF format (see
[One internal format, no network](#one-internal-format-no-network)), optional PDBFixer repair, residue renumbering, ligand extraction and formal charges, Hydride on ligands,
protein formal charges, formal charges at covalent links between protein and hetero residues (empirical
rules, see [Output: covalent anchors](#output-covalent-anchors)), formal charges at metal sites (empirical rules, see
[Output: metal sites](#output-metal-sites)), Hydride on the whole structure (with the polar-hydrogen
network, see [Polar hydrogens](#polar-hydrogens), and a valence check after it), optional xtb hydrogen optimisation, output finalisation (PDB or mmCIF), optional mmCIF validation. The steps live in
`hydra_workflow/services/`; diagrams of the main steps are in `diagrams/`. Both Hydride steps first
check the bonds between residues (see [Inter-residue bonds](#inter-residue-bonds)).

Layout:

```text
hydra_workflow/              the package
  cli.py                     command line (hydra-workflow run|recompute), writes the manifest
  main.py                    MainRunner: the main pipeline
  recompute.py               recompute of an earlier run with changed formal charges
  contract.py                the only module the web app imports
  mmcif_gate.py              mmCIF validation gate
  services/                  pipeline steps
  services/covalent_anchors/              empirical rules for covalent links to hetero residues (registry: rules.py)
  services/metal_protonation/             empirical rules at metal sites (registry: rules.py)
  data/ligand_protonation_table_v1.json   curated ligand charge table (package data)
  data/cofactor_charges_v1.json           cofactor charge table (package data), see [Cofactor table](#cofactor-table)
  dictionaries/mmcif_pdbx_v50.dic         PDBx/mmCIF dictionary (package data)
scripts/build_ligand_table_pdf.py         renders the curated table as a PDF
scripts/hh_contacts.py                    H...H contact rate against the neutron models
scripts/check_cif_valence.py              RDKit valence check of the CIF results
scripts/check_metal_rules.py              checks of the metal-site rules (P10 sensitivity, idempotence, audit)
scripts/check_ligand_bond_sources.py      do biotite's CCD and the pinned CCD SDF give the same ligand bonds
scripts/compare_chunked_path.py           chunked vs whole-structure systemPrepare path on the same structures
docs/metal_rules/            PDF of the metal-site rules, its sources and validation
docs/covalent_rules/         PDF of the covalent-anchor rules, its sources and validation
test_structures/             regression check (inputs/, run_workflow.sh, compare.sh, check_invariants.py,
                             check_ligand_paths.py; make_reference_trees.sh, compare_port.py for the port)
tests/                       unit tests (python -m unittest discover -s tests)
compare_two_structures.py, run_pdb_cif_comparison.py, comparison/   dev tools
diagrams/                    step diagrams
pyproject.toml               package metadata, exact dependency pins
```

## Installation

Requirements:

- Python 3.12.x (`requires-python = ">=3.12,<3.13"`). Do not use a newer Python; the scientific
  dependencies have no builds for it. [uv](https://docs.astral.sh/uv/) can install 3.12 next to it.
- Git and a C compiler (`hydride` is installed from Git and compiles a C extension).
- Open Babel (`obabel` on `PATH`), e.g. the `openbabel` system package. Used by the hydrogen
  optimisation.
- xtb 6.7.1 (`xtb` on `PATH`), used by the hydrogen optimisation: download the release archive from
  <https://github.com/grimme-lab/xtb/releases/tag/v6.7.1>, unpack it and set `PATH="<xtb>/bin:$PATH"`
  and `XTBPATH=<xtb>/share/xtb`. Without `obabel` or `xtb` the optimisation step is skipped.
- the CCD file, see [CCD file](#ccd-file).

Standalone, in a virtual environment of this repository (from the repository root):

```bash
uv venv --python 3.12 .venv        # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install -e .                # or: pip install -e .
```

Into the web app's environment instead (clone this repository next to `proptimus-hydra`, then from
`proptimus-hydra/api/` with `hydra-api-venv` active):

```bash
uv pip install -e ../../proptimus-hydra-workflow
```

All dependencies are pinned to exact versions in `pyproject.toml`, because the scientific result depends
on them. Development tools (`pyflakes`) are in the `dev` extra: `uv pip install -e ".[dev]"`.

### MoleculeKit patch

The pipeline needs a patch of MoleculeKit 1.10.5: it turns off pdb2pqr's H-bond network optimisation
and debumping (`opt=False`, `debump=False`) as defaults of `systemPrepare`, which the charge runs use,
and maps the force-field charges. The states of histidines (HID, HIE, HIP) are set in
`hydra_workflow/services/histidine_optimisation.py` (issue #31): HIP where PROPKA puts the pKa at or
above the pH (charge run); otherwise a ring N carries H when an acceptor-only atom of an amino acid
(backbone O, Asp/Glu carboxylate O, Asn OD1, Gln OE1, Met SD) lies within 3.0 Å, at most 35° off its
exterior bisector: both ring N give HIP, ND1 alone (no donor-only atom facing it) HID, anything else
HIE. A His with a ring N within 3.0 Å of a metal or a symmetry copy of one keeps pdb2pqr's state and
is decided by the metal-site step. One extra whole-structure `systemPrepare` run on a copy with the
optimisation on (`opt=True` is bound to the private `_pdb2pqr` for that call only) holds these His
at their states (`force_protonation`, `no_opt`) and optimises the rest of the H-bond network around
them. From that run HYDRA takes the hydrogen positions of the groups pdb2pqr optimises (see
[Polar hydrogens](#polar-hydrogens)), no heavy-atom coordinates and no side-chain flips (pdb2pqr's
Asn/Gln flips contradict the deuterium positions of the neutron structures). The patch itself is unchanged. Apply the patch once per virtual environment, after the install. The commands are for
`.venv` of this repository; for the app's venv use
`P=hydra-api-venv/lib/python3.12/site-packages/moleculekit/tools/preparation.py` from
`proptimus-hydra/api/` (Windows: `<venv>\Lib\site-packages\...`, make the same edits by hand):

```bash
P=.venv/lib/python3.12/site-packages/moleculekit/tools/preparation.py
sed -i 's/^    debump=True,$/    debump=False,/; s/^    opt=True,$/    opt=False,/' "$P"
sed -i 's/^        ("charge", "formalcharge"),$/&\n        ("ffcharge", "charge")/' "$P"
grep -c '^    debump=False,$\|^    opt=False,$\|^        ("ffcharge", "charge")$' "$P"   # prints 3
```

### CCD file

The pipeline reads the wwPDB Chemical Component Dictionary `components-pub.sdf` (about 160 MB, not in
git). Its path comes from `--ccd-path` or the environment variable `HYDRA_CCD_PATH`; nothing is read
relative to the working directory. The usual place for development is `CCD/components-pub.sdf` in this
repository's root (gitignored; `test_structures/run_workflow.sh` uses it by default). A run indexes the
file once in memory (record offsets by component code, `hydra_workflow/services/ccd_records.py`) and
reads only the records of its ligands; it writes no cache or index file. The radical centres of hetero
residues (see [Radicals](#radicals)), the components the covalent-anchor rules read (see
[Output: covalent anchors](#output-covalent-anchors)) and the heavy atoms the warning about incomplete
hetero residues compares with (see [One internal format, no network](#one-internal-format-no-network))
also come from this file; a recompute reads it from
`HYDRA_CCD_PATH`.

Use the pinned snapshot from the app project's GitLab Generic Package Registry (package `ccd`, version
`2025.11.14`; the app's CI downloads it the same way, see `.gitlab-ci.yml` in `proptimus-hydra`), with a
GitLab token that has the `read_api` scope. From this repository's root:

```bash
mkdir -p CCD
curl --fail --header "PRIVATE-TOKEN: $GITLAB_TOKEN" -o CCD/components-pub.sdf \
  "https://gitlab.ics.muni.cz/api/v4/projects/ceitec-cf-biodata%2Fproptimus-hydra/packages/generic/ccd/2025.11.14/components-pub.sdf"
sha256sum CCD/components-pub.sdf   # must equal CCD_SHA256 in proptimus-hydra/api/Dockerfile
export HYDRA_CCD_PATH="$PWD/CCD/components-pub.sdf"
```

The app's image build fails if the file is missing or its checksum differs.

## Command line

`hydra-workflow` (console script) and `python -m hydra_workflow` are the same command. Both subcommands
write their results directly into `--output-dir` (no timestamped subfolder) and, as their last step, a
JSON manifest. They do not depend on the working directory.

### `hydra-workflow run`

```bash
hydra-workflow run --input-protein 1h2o.cif --output-dir out/1h2o --ccd-path CCD/components-pub.sdf
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--input-protein F` | required | PDB or mmCIF input structure (`.pdb`, `.cif` or `.mmcif`, any case) |
| `--output-dir D` | required | output directory, created if missing |
| `--ccd-path P` | `$HYDRA_CCD_PATH` | CCD file `components-pub.sdf`; the run fails without one |
| `--cutoff-radius R` | `12.0` | width in Å of the context shell of the chunked protein charge assignment (finite, > 0); no effect on structures that fit one whole-structure run, see [Output: protein formal charges](#output-protein-formal-charges) |
| `--ph X` | `7.0` | pH of the formal charge and protonation estimation (0 to 14) |
| `--no-fix` | PDBFixer on | skip the PDBFixer structure repair |
| `--optimize-hydrogens` | off | run the xtb hydrogen optimisation |
| `--validate-mmcif` | off | run the mmCIF validation gate on CIF results, see [Validating mmCIF results](#validating-mmcif-results) |
| `--add-missing-heteroatoms` | off | let PDBFixer also add the missing heavy atoms of hetero residues, from the CCD file, offline (also accepted as `--add_missing_heteroatoms`), see [One internal format, no network](#one-internal-format-no-network) |
| `--keep-auxiliary-files` | default | keep all intermediate files |
| `--delete-auxiliary-files` | | after a successful run, delete the generated files that neither the web app nor a later recompute needs |
| `--run-id ID` | output dir name | id of the run in `analysis/run_log.json` and `analysis/benchmark.json` |
| `--manifest M` | `<output-dir>/result.json` | path of the manifest |

The web app runs it with radius 12.0, PDBFixer on, no hydrogen optimisation, no mmCIF
validation and no completion of hetero residues. It always passes the pH explicitly, so the CLI default of 7.0 does not change its results;
whether the app's own default moves to 7.0 is the app's decision. `analysis/run_log.json` records the options in its
metadata (`add_missing_heteroatoms` for the last one).

Only model 1 of a multi-model input is used; `analysis/run_log.json` then has a WARNING with the number
of models and of dropped models. An input whose suffix is not exactly `.cif` or `.pdb` (`.mmcif`,
`X.CIF`, `X.PDB`), or an mmCIF with several data blocks (e.g. Phenix output with restraint blocks), is
first copied to `input_metadata/<input stem>.cif|.pdb` (`input_<stem>...` if the name is taken by another
`input_metadata/` file), and the run uses that copy. A suffix-only difference copies the bytes; of a
multi-block mmCIF only the data block with `atom_site` is copied, verbatim and under its name. No block
or more than one block with `atom_site` fails the run. Plain single-block `.cif`/`.pdb` inputs are used
as they are.

Main contents of the output dir: `main_results/MAIN_RESULT.pdb|cif` (the result, in the input's format)
with `main_results/charge_sources.json`, `hydride/protein_w_hs_on_ligands.*` (source structure of the
final Hydride step), `formal_charges/` (charges, charge sources, histidine tautomers, the MoleculeKit
results `after_system_prepare.pdb` and `after_system_prepare_optimised.pdb` (`opt=True`, source of the
polar hydrogens), the covalent-anchor audit `covalent_anchors.json` of a structure with bonds between
protein and hetero residues, the metal-site audit `metal_sites.json` of a structure with metals),
`input_metadata/` (preserved input data, see below, the normalised input copy, if any, and
`<input stem>.internal.cif`, the internal mmCIF copy of a PDB input),
`altlocs/<input stem>.cif|.pdb` (the single-conformer copy of the input, only for inputs with altlocs
or unlabelled alternatives, see [Alternate locations and occupancy](#alternate-locations-and-occupancy)),
`fixed_structure/` (PDBFixer's mmCIF files), `formal_charges/chunks/` (the prepared chunks of a
structure that does not fit one whole-structure run), `analysis/run_log.json` and
`analysis/benchmark.json`, and the Hydride logs `hydride_ligands.log` and `hydride_whole_structure.log`.
With `--optimize-hydrogens` the result is `hydrogen_optimization/final/MAIN_RESULT_optimized.<ext>`
instead. The optimisation moves only hydrogens: for every heavy atom with H within 3 Å it cuts a
fragment around it (C-C cuts capped with H by obabel), passes the fragment's total formal charge to xtb
(`--chrg`) and relaxes the H with GFN-FF, all other atoms constrained; the `rf` engine is tried first
and `lbfgs` only when `rf` fails. See [Hydrogen optimisation check](#hydrogen-optimisation-check).

`--delete-auxiliary-files` keeps the result and its `charge_sources.json`, the source structure, the
`formal_charges/` files `formal_charges.npy`, `formal_charges.json`, `after_system_prepare.pdb`,
`after_system_prepare_optimised.pdb`, `charge_sources.json` and `histidine_tautomers.json`, the recompute inputs in `hydride/`
(`chain_id_map.json`, `dimorphite_charge_mask.npy`, `interresidual_targets.json` and, when the run
wrote it, `ligand_bonds.json`, see [Ligand bonds](#ligand-bonds)), the files of
`input_metadata/` (including the normalised input copy) except the internal mmCIF copy
`<input stem>.internal.cif`, and `analysis/` (the list is in `MainRunner.run`); `altlocs/`,
`fixed_structure/` and `formal_charges/chunks/` are deleted.

### `hydra-workflow recompute`

Recomputes the hydrogens of an earlier run with changed formal charges (the web app's manual charge
edit). The output dir must already hold the inputs inherited from the earlier run (`hydride/`,
`formal_charges/`, `input_metadata/`); the result is written into it as well. The whole source structure
is re-hydrogenated with the main pipeline's final Hydride step; the request only changes the charge
vector and the chosen histidine tautomers. No mmCIF validation runs. The polar hydrogens are placed as
in a run (see [Polar hydrogens](#polar-hydrogens)) from the inherited
`formal_charges/after_system_prepare_optimised.pdb`. Older jobs without that file get the water
hydrogens from `formal_charges/after_system_prepare.pdb` (else from the result in `--parent-dir`) and
the same relax of the other hydrogens. Waters of the result in `--parent-dir` (original numbering)
are matched through `input_metadata/residue_map.json` and `hydride/chain_id_map.json`. With every
reference only the two water hydrogens are taken, and only when the reference O is within 0.1 Å of the
water's own O; heavy atoms never move. A water without such a partner keeps Hydride's hydrogens
(relaxed with the others), and a `WARNING` in `run_log.json` counts and lists these waters; the
recompute still completes (issue #10). The web app copies only the files it lists as recompute inputs:
`run/formal_charges/after_system_prepare_optimised.pdb` must be listed there (optional entry), and so
must `hydride/ligand_bonds.json` (optional entry; the SDF bonds and no-hydrogen atoms of ligands, see
[Ligand bonds](#ligand-bonds)). Without it a recompute behaves as before. Likewise
`input_metadata/pdb_records.pdb` (optional, inherited; PDB jobs since issue #25): without it a recompute of a
PDB job writes no `LINK`, metal `CONECT` or `TER` records. And `input_metadata/covalent_links.json`
(optional, inherited): without it a recompute adds no declared covalent links. A recompute finds the
radical centres of hetero residues in the CCD file of `HYDRA_CCD_PATH` (as a run, see [Radicals](#radicals));
without it a `WARNING` is logged and Hydride may add hydrogens to them. The covalent-anchor rules `H1`
and `H2` read the same file (see [Output: covalent anchors](#output-covalent-anchors)).

```bash
hydra-workflow recompute --output-dir out/1h2o-edit --request request.json --parent-dir out/1h2o
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--output-dir D` | required | directory with the inherited inputs; results go into it |
| `--request R` | required | `request.json`, see below |
| `--parent-dir P` | none | output dir of the earlier run, searched for `main_results/MAIN_RESULT.*` (water coordinate reference) when the output dir has neither `formal_charges/after_system_prepare_optimised.pdb` nor `formal_charges/after_system_prepare.pdb` |
| `--run-id ID` | output dir name | as for `run` |
| `--manifest M` | `<output-dir>/result.json` | as for `run` |

`request.json` is a JSON object (documented in the docstring of `hydra_workflow.recompute.recompute`):

| Field | Required | Meaning |
| --- | --- | --- |
| `formal_charges` | yes | new charge of every atom of the source structure (list) |
| `selected_atom_indices` | yes | atoms whose charge the user may have changed (list of indices; no hydrogens) |
| `parent_formal_charges` | no | charges of the earlier run, to mark changed atoms with the charge source `Manual` |
| `histidine_tautomers` | no | ring N atom indices chosen to carry the H |
| `pH` | no | default `7.0` |
| `output_format` | no | `"pdb"` or `"cif"`; default: format of the job's original input (`input_format` of `input_metadata/residue_map.json`), else of the source structure |
| `log_metadata` | no | metadata of `run_log.json` |
| `log_events` | no | events copied to the start of `run_log.json` |

### Manifest and exit codes

The manifest (default `<output-dir>/result.json`) is written atomically as the last step. Paths in it
are relative to the output dir.

```text
completed: {"status": "completed", "result_path", "source_structure_path",
            "formal_charges_path" (run only), "formal_charges", "hydride_warnings", "benchmark"}
failed:    {"status": "failed", "error", "error_detail", "traceback", "benchmark" (recompute only)}
```

`formal_charges` are the charges written to the result, in source structure order (like
`formal_charges/formal_charges.npy`); `benchmark` is the content of `analysis/benchmark.json`.
`hydride_warnings` lists the atoms Hydride warned about (one entry per atom and stage, schema in
`hydra_workflow/services/hydride_warnings.py`; each also logged as a WARNING). A "Missing fragment"
warning for an atom that must carry no hydrogen (a metal, or an O/N/S/Se whose valence its formal charge
and bonds already fill, e.g. the amidate N of metal-site rule P6) gives no entry, only a DEBUG event.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | completed (manifest written) |
| `1` | failed (manifest written) |
| `2` | argument error (argparse), no manifest |
| `3` | the manifest could not be written; the traceback is on stderr |

Any other exit code means the process died before it could write the manifest.

## Python API for the web app

`hydra_workflow.contract` is the only module the web app imports (histidine tautomer helpers used by
the API on every request): `HISTIDINE_TAUTOMERS_FILENAME`, `histidine_h_atom`, `histidine_rings`,
`parse_histidine_tautomers`, `substituted_ring_nitrogen`. It also offers
`apply_struct_conn_bond_orders(block, atoms)` for readers of the mmCIF result: biotite 1.2.0 reads every
`covale` row of `_struct_conn` as a single bond and ignores `pdbx_value_order`; the function sets the
bond type of every row with `doub`, `trip` or `quad` in `atoms.bonds` (atoms read from that block with
`include_bonds=True`, author fields; a missing bond is added) and returns the number of bonds set.
Everything else in the package is internal.
The command line, the manifest, `request.json` and `contract` are the interface to the web app; change
them only backward compatibly or together with the app.

## Output: protein formal charges

The protein step (`ProteinService` in `hydra_workflow/services/protein_services.py`) runs MoleculeKit
`systemPrepare` (PROPKA + pdb2pqr) at the run's pH on the whole structure, for every input size
(issue #8). Ligand atoms keep their charges from the ligand step.

- A structure fits one whole-structure run when the ligand Hydride step writes it as the PDB
  intermediate `hydride/protein_w_hs_on_ligands.pdb` (fewer than 100,000 heavy atoms and at most 62
  chains after the one-character chain remap): one `systemPrepare` run, `--cutoff-radius` has no effect.
- Otherwise (`hydride/protein_w_hs_on_ligands.cif`) the same method runs on chunks of whole chains
  (`hydra_workflow/services/system_prepare_chunks.py`), because pdb2pqr's input is a PDB file (at most
  99,999 atoms, one-character chain IDs). Chains are added in file order to a chunk while the chunk plus
  its context shell has at most 62 chains and 99,999 atoms. The context shell holds the whole residues
  of other chains with a heavy atom within `--cutoff-radius` Å of a heavy atom of the chunk's chains;
  it is prepared with the chunk, but each residue's state comes from the chunk that holds its chain.
  Each chunk's chain IDs are remapped to one character and mapped back. A chain that does not fit by
  itself fails the run with an error naming the chain and its atom count. `analysis/run_log.json` has an
  INFO event per chunk (`systemPrepare chunk prepared`: chains, context chain count, core and context
  atom counts, seconds), for the charge run and for the His `opt=True` run, which uses the same chunks.
  The chunks' prepared files are in `formal_charges/chunks/`. `after_system_prepare.pdb` and
  `after_system_prepare_optimised.pdb` hold the merged chains, with the first character of the chain
  ID in the chain column and the full chain ID in SEGID (the readers take the chain ID from SEGID when
  it is set); residue numbers above 9999 are cut to 4 digits there (one WARNING per chain), and those
  residues keep Hydride's hydrogens.
- Chunked vs whole (issue #27, `scripts/compare_chunked_path.py`, see
  [Chunked vs whole-structure path](#chunked-vs-whole-structure-path)): with one chain per chunk at
  12 Å, 12 runs (1A6M, 6L9C, 2SOD cif/pdb, 1K4C, 1T6U, 7KML cif/pdb, 3Q3L, 4AZU, 1RLA, 1ALK) give the
  same per-atom formal charges and the same residue states of the result (residue name, H names,
  charge) as the whole-structure path; 9 of them are identical in every compared respect. The
  differences are context-shell effects at chain interfaces:
  - 1T6U: in 11 of its 12 chains, systemPrepare (PROPKA/pdb2pqr) swaps which of the two Ni-bound Cys
    (2 and 6, 3.5-4 Å from the next chain) is deprotonated; the metal-site rules then set the charges
    of both, so the result is the same. 108 waters (86 within 5 Å of another chain, all within 11 Å)
    and 12 other H groups (e.g. Ser 56 HG of chain B 1.6 Å, the NH3+ of Lys 44 of chain E 1.5 Å) are
    oriented differently.
  - 7KML: one Tyr HH of the `opt=True` run moves 0.33 Å. Hydride's hill-climbing relax of the final
    step is global, so such a change also turns other rotatable H elsewhere by one 10° step
    (0.16-0.18 Å: methyl, NH3+, NAG CH2 and Ser OH groups, up to 26 Å from another chain).

  A wider context removes them: at 20 Å 7KML is identical and 1T6U keeps 61 water orientations and 4
  H groups (no state difference); at 100 Å (every chain in every chunk) both are identical, so the
  chunk mechanics (chain remap, merge, SEGID) add no difference. The price is time: the protein step
  of 1T6U took 81 s at 12 Å, 129 s at 20 Å and 400 s at 100 Å (39 s whole); of 7KML 98, 129 and
  1574 s (113 s whole), measured with other runs in parallel. Water H1/H2 come out of pdb2pqr in
  either order; the script counts residues with the same H positions under permuted names, but does
  not report them as differences.
- The former per-residue method (`systemPrepare` on the 12 Å neighbourhood of each amino acid) is kept,
  unused, as `__assign_charges_to_cif`.

- Protonation states: read from MoleculeKit's output, per residue, from the hydrogens MoleculeKit put
  on that residue (by atom name, no distances): Lys NZ +1 (HZ1-3), Arg NH2 +1, Asp OD2 -1 / Glu OE2 -1
  unless protonated (ASH/GLH), Cys SG -1 without HG (CYM; never a disulfide: CYX or declared by the
  input), Tyr OH -1 without HH (TYM, which MoleculeKit still names TYR), His as HID/HIE/HIP
  (HID = ND1 +1 / NE2 -1, HIE = 0 / 0, HIP = ND1 +1 / NE2 0; the final Hydride step puts the H on ND1
  for HID), N-terminus N +1 (H1-H3; Pro H2, H3), C-terminus OXT -1 unless MoleculeKit protonated it.
- Nucleic-acid phosphates (`hydra_workflow/services/nucleotide_phosphates.py`, issue #34; MoleculeKit
  gives nucleotides no charges): every nucleotide, i.e. `DA DC DG DT DU A C G U DI I` and every residue
  whose CCD link type is a DNA/RNA one (`DNA LINKING`, `RNA LINKING`, `L-DNA LINKING`, ...; from
  biotite's bundled CCD, the pinned SDF has no types), so modified nucleotides (5MC, PSU, OMG, ...) too,
  if that CCD gives the code the standard phosphate (P=OP1, P-OP2, P-O5', P-OP3 single) and the
  residue has P, OP1, OP2 and O5'; phosphorothioates (PST, AS, SSU, ...) keep their ligand-step charges.
  A 3'-terminal phosphate is no nucleotide's own P group (it is a separate residue, e.g. PO4, charged
  by the ligand step), so the rule does not cover it.
  A phosphodiester (P within 2.0 A of the O3' of the previous residue) gets OP2 -1, also when the residue
  has an OP3 (left neutral, WARNING; e.g. a leaving atom PDBFixer added on top of that O3'); a
  5'-terminal phosphate (not linked, with OP3) gets OP2 -1, and OP3 -1 at pH >= 6.5 (pKa2); a phosphate
  without OP3 that is not linked gets no charge from the rule (WARNING; neutral in the protein step,
  the CCD / Dimorphite-DL charges in the ligand step). Nucleotides in pdb2pqr's residue set are
  charged in the protein step (both paths); the others (modified ones, `DU`, `DI`, `I`) in the ligand
  step, before its Hydride run, where the rule sets the charges of P, OP1, OP2 and OP3 in place of the
  CCD / Dimorphite-DL ones (for the free CCD molecule at pH <= 6 Dimorphite-DL charges OP3 of some codes,
  a leaving atom in a chain). Their charge source is
  `MoleculeKit`, as for standard nucleotides. Hydride then puts no H on OP1/OP2 (and OP3). A
  5'-terminal hydroxyl (no P) gets its H named `HO5'` (CCD name; the C5'
  hydrogens stay `H5'`, `H5''`), for any residue whose O5' Hydride's name library does not know.
- Log: an INFO event per residue (`log_type: "residue"`, `assignment_tool`, `partial_charge_sum`,
  `kdtree_formal_charge` = the residue's formal charge) and a WARNING when that charge differs from the
  rounded MoleculeKit partial-charge sum.

## One internal format, no network

From PDBFixer on, PDB and mmCIF inputs take one code path in mmCIF (issue #8): right after the input
metadata are saved, a PDB input is converted with gemmi to `input_metadata/<input stem>.internal.cif`
(atom order, author chain IDs, residue numbers, insertion codes and names kept; LINK/SSBOND as
`_struct_conn`, CRYST1 as `_cell`/`_symmetry`). A CIF input is used as it is. The input metadata
(residue map, B-factors, occupancies, ANISOU, CRYST1/SCALE, LINK/TER, disulfides, covalent links) are still read from the input-format
copy, and the result keeps the input's format.

The pipeline makes no network access. PDBFixer completes standard residues from its own templates (and
adds a missing C-terminal OXT). By default a hetero residue (nonstandard residue, ligand) keeps the atoms
of the input (ADR-0004); Hydride fills its open valences with hydrogens. Each hetero residue of the ligand
step of Hydride that lacks heavy atoms of its CCD component gets a WARNING in `analysis/run_log.json`
(`Heavy atom(s) ... of the component are missing in the structure and were not added.`, with
`residue_id` in the internal numbering like the other warnings of that step). Atoms are compared by name
with the component in `HYDRA_CCD_PATH` (atom names as for the templates below). A component that is not
in that file, or whose atoms cannot be named, is not checked and gets one WARNING per component name
(`Component XYZ was not checked for missing atoms: not in the pinned CCD.`, or `...: its atoms could
not be named from the pinned CCD (<reason>).`); UNX and UNL are not checked and get none. Missing atoms
next to an atom bonded to another residue get a warning of their own
(`... are missing next to a bond to another residue (probably leaving atoms) and were not added.`):
the link probably replaced them (OXT of a modified residue inside a chain, O1 of a linked sugar, the
leaving Cl of the covalently bound ligand of 6Y7A). A residue with at least as many heavy atoms as its
component is not reported. These atoms were not modelled by the depositor: they can be leaving atoms
that are no longer there, and large added parts can overlap the protein.

With `--add-missing-heteroatoms` (`add_missing_heteroatoms=True` in `MainRunner.run`) PDBFixer also
completes nonstandard residues and ligands, for PDB and mmCIF input alike, from templates built offline from the pinned CCD (issue #26,
`hydra_workflow/services/ccd_templates.py`): coordinates (CCD ideal coordinates), elements and bonds
from the record of `HYDRA_CCD_PATH`, atom names and leaving-atom flags from biotite's bundled CCD, used
only when both describe the same atoms and bonds (otherwise a WARNING and no template). Deuterium is a
hydrogen there, so no D is added to DOD. Leaving atoms (OXT, the O1 of a sugar) are not added at an atom
the input links to another residue (declared links of `input_metadata/covalent_links.json` without a
metal partner, the same for PDB LINK and CIF `_struct_conn`, and the bonds PDBFixer's topology has), and a leaving atom present at a
linked atom stands for the missing non-leaving atom of the same element there (2JT9 ABU/ACA, whose
carbonyl O is named OXT, get no second O). Added atoms get occupancy 0 and B-factor 0 like every atom
PDBFixer adds. Side chains PDBFixer adds to standard amino acids are then checked against their
environment, including the symmetry copies from the input's `_cell`/`_symmetry` (gemmi), and against
ideal geometry (issue #30, `hydra_workflow/services/added_atom_relaxation.py`). A residue whose added
atoms overlap another atom or are distorted gets them rebuilt with the template's bond lengths and
angles and the side-chain rotamer of least overlap. Only added atoms move, and the search is
deterministic; one INFO event per rebuilt residue gives the largest overlap before and after.
Ligand charges of incomplete instances that PDBFixer does not complete come from the
per-instance mapping to the CCD. Duplicate atom names in a residue keep the first atom, with one WARNING
per residue. The former PDB-only PDBFixer steps (Biopython re-save with record realignment, Biopython +
biotite round trip) are kept, unused, in `hydra_workflow/services/pdbfixer_optional.py`, whose
docstrings say how to switch them back on.

## Output: formal charge sources

Each run records which tool or data set gave every atom its formal charge
(`hydra_workflow/services/charge_sources.py`): `MoleculeKit` (protein step, including the nucleic-acid
phosphate rule, also on the phosphates of modified nucleotides of the ligand step), `Curated table`
(`hydra_workflow/data/ligand_protonation_table_v1.json`), `CCD` or `Dimorphite-DL` (ligands, per atom
from the Dimorphite-DL mask), `Manual` (atoms whose charge a recompute changed), `Empirical rule`
(atoms whose charge a metal-site rule changed), `Cofactor table` (heavy atoms of residues charged from
the [cofactor table](#cofactor-table)), `Unassigned` and `Covalent rule` (code 8: atoms whose charge a
covalent-anchor rule changed, on either side of a link); hydrogens have none.

`Unassigned` marks the heavy atoms of a residue the ligand step handles (not in pdb2pqr's residue set,
not water) that no table, CCD or Dimorphite-DL assignment reached: the code is missing from the CCD
file, its SDF molecule cannot be loaded, UNX/UNL, the mapping to the CCD molecule failed or was
incomplete, the atoms could not be mapped to array indices, or the residue has no bond information
(see [Ligand bonds](#ligand-bonds)). Their charge stays 0; an atom the protein step (MoleculeKit) later
gives a non-zero charge is `MoleculeKit`. Each such residue instance gets a WARNING residue event in
`run_log.json` (`assignment_tool: "Unassigned"`, original identity), next to the warning that gives
the reason.
It is written twice as `{"labels": [...], "codes": [...]}`: `formal_charges/charge_sources.json` in the
hydride source order (like `formal_charges.npy`; recomputes inherit and update it) and
`charge_sources.json` next to the result file, in its atom order (served to the viewer). Labels are only
appended: a file of an older run (e.g. without `Empirical rule`, `Cofactor table`, `Unassigned` or
`Covalent rule`) is still read by a recompute. It does not change the result.

## Cofactor table

`hydra_workflow/data/cofactor_charges_v1.json` (issue #6) holds literature-sourced atom charges of
common cofactors and modified residues: FAD, FMN, NAD, NAI, NAP, NDP, HEM, HEC, SF4, F3S, FES, KCX,
SEC, TPQ, PLP and LLP. It is a JSON object keyed by CCD code; each entry has `name`, `state` (the
chemical state it describes, at physiological pH), `atom_charges` (CCD atom name -> non-zero integer charge; other
atoms 0; a metal's oxidation state is its charge here), `total_charge`, `sources` (DOIs as `doi:...`,
else author/title text or a reference key such as `lide2003`) and `note`.

- Precedence in the ligand step: cofactor table, then the curated ligand table, then CCD, then
  Dimorphite-DL. Charges are assigned by atom name on the residue instance. Polymer residues (KCX, SEC,
  TPQ, LLP) list only side-chain atoms; their backbone N/C at peptide links are set neutral by the
  inter-residue correction, so a C-terminal one gets no OXT -1 / N +1 from the table. That correction
  also sets a table charge to 0 on an atom bonded to another residue's non-metal atom (e.g. the SE of
  a diselenide-linked Sec); bonds to metals (KCX O-Ni, SF4 Fe-SG) keep the table charges.
- Hydride's fragment library adds an H to a selenolate as to a selenol, so Se atoms with a negative
  charge are kept out of the mask of both Hydride steps.
- Loading fails the run with a clear error when an entry's atom charges do not sum to its
  `total_charge`, a key is listed twice, a code is also in the curated ligand table, or an entry is
  malformed (missing key, non-integer or zero charge).
- Log per instance: an INFO residue event (`assignment_tool: "CofactorTable"`); a WARNING naming the
  table atoms missing from the instance, with the expected `total_charge` and the instance's total; a
  WARNING when the run's pH is outside 6.0-8.5 (the table state assumes neutral pH; the charges are
  applied anyway); and for HEM/HEC a WARNING that the heme Fe is taken as Fe(II).
- PLP is the zwitterion of free PLP at pH 7.0 (phosphate dianion, 3-phenolate, pyridinium N1; total
  -2) and LLP, the Lys-PLP internal aldimine, adds the protonated Schiff base NZ (+1; total -1). The
  Schiff base pKa depends on the enzyme, so some LLP instances are really neutral imines; the entry's
  note says so.
- Metal charges from the table drive no metal-site rule: metals of multi-atom components keep an
  unknown oxidation state (rule `D1`).

## Ligand bonds

Biotite gives a residue missing from its bundled CCD no intra-residue bonds, without a warning. For
such a residue with more than one heavy atom the ligand step takes the bonds, with their orders (1/2/3
as the pinned SDF file gives them), from the pinned CCD SDF molecule, through the atom map between the
residue and that molecule (the map of the charge assignment, or one computed for the bonds only for
codes in a table); bonds with an unmapped atom are left out (`services/ligand_bonds.py`). Residues
biotite knows keep its bonds; where an SDF map exists and the bond topology differs, one WARNING per
residue code is logged. A residue with no bond information anywhere (in neither CCD) gets no
hydrogens in any Hydride step, charge 0, the source `Unassigned` and a WARNING per instance.

The PDB intermediate keeps these bonds only as untyped CONECT records and the CIF intermediate not at
all, so the ligand step writes them to `hydride/ligand_bonds.json`, only when some residue needed it:

```json
{"version": 1, "bonds": [[i, j, order], ...], "no_hydrogens": [k, ...]}
```

`i`, `j`, `k` are atom indices of the hydride source structure (`hydride/protein_w_hs_on_ligands.*`,
the order of `formal_charges.npy`). The final Hydride step of a run and of a recompute sets these
bonds right after loading the source structure and keeps the `no_hydrogens` atoms out of Hydride's
mask. Without the file (older runs) nothing changes.

Charges come from the pinned SDF and bonds from biotite's CCD for residues biotite knows, so the two
must describe the same molecule. `python scripts/check_ligand_bond_sources.py [INPUT_OR_DIR ...]`
(default `test_structures/inputs`; `HYDRA_CCD_PATH` as for a run) compares, for every residue code
the ligand step handles in the inputs, the heavy atoms, bonded pairs and bond orders of biotite's
CCD (aromatic bonds as their Kekulé order) with the pinned SDF record. It prints `same`,
`DIFFERENT` (with the differences), `biotite only`, `SDF only`, `in neither`, `biotite: no bonds` or
`SDF unreadable` per code and `BOND SOURCES AGREE` (exit 0) when no code differs. For the regression
inputs of issue #23, biotite 1.2.0 and the pinned `components-pub.sdf` agree for all 58 codes, so bonds and charges come from the
same molecule definition and biotite's bonds are kept. Run it again after a change of the biotite
pin, of the CCD file or of `inputs/`. The run itself keeps biotite's bonds for a code biotite knows
and only warns when the bonded pairs differ (not when only orders differ), so a code reported
`DIFFERENT` needs a code change that takes its bonds from the pinned SDF.

Input hydrogens (H, D) of a ligand-step residue, e.g. of an NMR structure, are ignored when the
residue is matched to the hydrogen-free structure, so such residues are charged and hydrogenated like
those of an X-ray structure.

## Output: covalent anchors

After the protein formal charges and before the metal sites, the empirical rules of
`hydra_workflow/services/covalent_anchors/` (step `services/covalent_services.py`) set the formal
charges at covalent links between canonical amino acids and hetero residues (ligand, cofactor,
inhibitor): the protein step assigns protonation states as if the residue were free, and the ligand step
gives a hetero residue the charges and bond orders of its free CCD component. The rules come from
f8625f2 and are documented in `docs/covalent_rules/covalent_anchor_rules.pdf` (see
[Covalent-anchor rules PDF](#covalent-anchor-rules-pdf)); each rule has an identifier (e.g. `P2`), listed in
`hydra_workflow/services/covalent_anchors/rules.py`.

- An anchor (rule `D1`) is a bond of the source structure of the final Hydride step between an anchor
  atom of a canonical amino acid (His ring N, Lys NZ, N-terminal N, carboxyl O, Met SD, Cys SG, Ser OG,
  Thr OG1, Tyr OH, Asn ND2, Gln NE2, Trp NE1) and a hetero residue that is neither water nor a metal,
  whose length lies between the sum of the triple-bond covalent radii and the sum of the single-bond
  covalent radii + 0.40 Å, with one such partner per atom (an amine N: up to four substituents in all);
  peptide bonds to caps and modified residues are not anchors. Other such bonds (e.g. overlapping atoms)
  are reported, as are anchors the input does not declare (`input_metadata/covalent_links.json`) and
  declared links that are missing from the bond list. A hetero residue with such a bond shorter than the
  sum of the triple-bond radii overlaps the protein: its bonds to the protein that are not anchors are
  contacts and are removed from the bond list (rules `D1`, `H1`); other rejected bonds stay.
- Protein side (rules `P`): a His with a substituted ring N is an imidazolium (+1) when the free N
  donates a hydrogen bond to an anionic acceptor (rule `P2`), otherwise by the pKa of the substituted
  imidazole (rule `P3`); Lys NZ and an N-terminal N are neutral amides when acylated (rule `P4`), an
  ammonium or an amine by pH and pKa when alkylated (quaternary: +1), and a protonated Schiff base with a
  C=N double bond when bound to an imine carbon (warning; rule `P6`, also for a lysine deposited with its
  aldehyde as one modified residue, e.g. LLP); an esterified Asp, Glu or C-terminus has no hydrogen; a
  bound Cys SG, Met SD, Ser OG, Thr OG1 or Tyr OH carries no hydrogen (Met SD: sulfonium, +1; rule
  `P8`).
- Partner side (rules `L`): an addition to a C=O, C=N or C≡N group or to an activated C=C or C≡C bond
  lowers the order of that bond (two aromatic ring carbons that lose a double bond this way get one of
  the ring, e.g. heme c deposited as HEC); an acyl group whose model kept the hydroxyl oxygen of the
  acid gets its C=O on that oxygen (rule `L5`); the oxygen of a tetrahedral adduct is an oxyanion or a
  hydroxyl by its pKa and the oxyanion hole (rule `L3`); a boron with four bonds is a boronate (-1).
- Charges are those for the bond orders of the result (CCD bond orders of the residues plus the bond
  changes): e.g. a neutral His with an alkylated ND1 is ND1 +1 / NE2 -1 (the histidine tautomer step
  leaves it so), an ester of Asp OD1, Glu OE1 or a C-terminal O is bound O +1 / free O -1. Changed
  atoms get the charge source `Covalent rule`. The final Hydride step keeps the charges of the
  covalent-anchor and metal-site rules through its inter-residual correction and the link chemistry of
  [Inter-residue bonds](#inter-residue-bonds) (run and recompute).
- The metal-site step keeps the charges of anchored protein groups and does not flip anchored side
  chains (metal rule `P12`).
- Hydrogens (final Hydride step, also in recomputes): the contacts of overlapping hetero residues are
  removed and the bond orders of the partner side and of Schiff bases are set before Hydride, both kept
  in the result (rule `H1`); afterwards the charges of the atoms at every bond between a canonical
  amino acid and a hetero residue of the written structure are checked against their hydrogens and
  bond orders, and the hydrogens of their carbons with aromatic bonds against the CCD definition of
  the component (rule `H2`, one warning per residue).
- Components: bond orders and hydrogens of a partner component come from its record in the pinned CCD
  file (`HYDRA_CCD_PATH`); the atom names and the aromatic flags, which the record lacks, come from
  biotite's CCD only when it has the same atoms and bonds as the record (as for the PDBFixer templates
  and [Radicals](#radicals)). A component without such a record is classified by geometry (rule `D2`).
- After an error the step logs it and keeps the charges of the protein step.
- Log: an INFO event per changed charge and bond order, a WARNING per decision to review, with the
  original residue identity. The full audit trail is `formal_charges/covalent_anchors.json`, version 2
  (anchors with partner, bond length and declaration, bond changes, rule applications, states of
  substituted histidines, rejected and missing links, warnings; schema in `services/covalent_services.py`),
  written only for structures with bonds between protein and hetero residues or with the Schiff base of
  a modified lysine, and not kept by `--delete-auxiliary-files`. The web app does not read the file.
  Structures without such bonds keep their results; only the label list of their `charge_sources.json`
  files gains `Covalent rule`.

## Output: metal sites

After the protein formal charges, the empirical rules of `hydra_workflow/services/metal_protonation/`
(step `services/metal_services.py`) correct the formal charges of metal-binding groups, which the
earlier steps assign without regard to metals (MoleculeKit/PROPKA, curated table, CCD, Dimorphite-DL).
The rules, their sources and their validation are documented in
`docs/metal_rules/metal_protonation_rules.pdf`; each rule has an identifier (e.g. `P2`), listed in
`hydra_workflow/services/metal_protonation/rules.py`.

- Only atoms of metal-binding groups change: the coordinating atom, the other oxygens of its
  carboxylate or oxo-acid group, the other N of its imidazole ring and the N-O oxygen of a hydroxamate
  (e.g. thiolate of a metal-bound Cys, His tautomer with the H on the non-coordinating N, hydroxide on
  Fe(III)). Metal charges and bond orders are never changed; a tautomer is encoded in the charges for
  the CCD bond orders (HID = ND1 +1 / NE2 -1, the convention of the protein step). Changed atoms get
  the charge source `Empirical rule`. The oxidation state of a metal ion is its formal charge from the
  ligand step. A Cys bound only to s-block metals is set to a neutral thiol (rule `P1`), also when the
  protein step made it a thiolate.
- Side-chain flips: an Asn/Gln amide or His ring whose N or C atom faces a metal is flipped (rule
  `P10`): the atoms of each pair exchange positions in the source structure of the final Hydride step,
  and the input B-factors, anisotropic data, `_struct_conn` rows and PDB `LINK` records saved in `input_metadata/` follow
  the positions, so the result keeps the heavy-atom positions of the input. Neutron structures are not
  flipped. Nothing else is flipped.
- Groups covalently bound to a hetero residue keep the charges of the covalent-anchor step and their
  side chains are not flipped (rule `P12`, see [Output: covalent anchors](#output-covalent-anchors)).
- Low-occupancy ions (rule `D6`): a metal ion with an input occupancy below 0.20
  (`MIN_METAL_OCCUPANCY`, read from `input_metadata/atom_b_factors.json` by original identity) is not a
  metal centre: no contacts are evaluated for it, no rule uses it (also not `H1`, in runs and
  recomputes), it keeps its charge and stays in the result, and a `D6` warning is logged and written to
  `metal_sites.json`. Recomputes of jobs whose `atom_b_factors.json` is version 1 use every ion.
  Alternative positions of an ion are resolved before, by the altloc step.
- Hydrogens (final Hydride step, also in recomputes): Hydride gets fragments for metal-induced states
  its library lacks (rule `H3`); after the water and OH/SH hydrogens are taken from MoleculeKit, the
  hydrogens of metal-bound water, hydroxide, rotatable X-H groups and secondary amines are turned away
  from the metal (`H1`). The hydrogen relax that follows keeps them (see [Polar hydrogens](#polar-hydrogens)).
- Amines (`P7`, `P8`, `L8`) in contact with s-block ions only keep the charge of the earlier steps
  (warned); at other metals they are neutral.
- Hydroxyl groups (`P5`, `L7`): a metal-bound alcohol is as acidic as the water bound to the same
  metal, so it is an alkoxide only when pKa1 of the metal is below the pH; there is no geometric
  alkoxide.
- Radical centres of hetero residues (e.g. the N of nitric oxide) carry no hydrogen in the rules either
  (`L11`); they are read from the CCD file of the run, as in the Hydride step (see [Radicals](#radicals)).
- Decisions the literature leaves open are flagged for review, not changed: e.g. a phenolate or
  sulfonamide anion at a metal where it is not documented (`P4`, `L5`, `L6`), a tyrosinate at Cu(II)
  (`P4`), an amidate decided by Fe(III) or Co(III) only (`P6`, `L9`), a hydroxamate at Zn (`L3`), and a
  single O or S atom bound to a metal (components `O` and `H2S`: an oxo, hydroxo or aqua ligand, a
  sulfido or hydrosulfido ligand), whose protonation state no rule decides (`L11`).
- Oxidation states: a decision of an oxidation-state-dependent rule (`P4`, `P5`, `L5`-`L7` through
  the aqua pKa1; `P6`/`L9` through amide deprotonation; `W1` water/hydroxide) that involves a free ion
  of a redox-variable element (Fe 2/3, Mn 2/3, Co 2/3, Cu 1/2) is evaluated again with the element's
  other common oxidation state (tabulated pKa1, or the class default where none is tabulated). When
  the outcome differs, a WARNING names the rule, the atom, the CCD code the state was taken from and
  the other outcome (log and `warnings` of `metal_sites.json`). No decision changes.
- Log: an INFO event per changed charge, a WARNING per flip and per decision to review (e.g. a
  hydrogen that still points at a metal, `H2`), with the original residue identity. The full audit
  trail (metals, contacts with distances and symmetry operators, rejected contacts, rule applications, flips, His states,
  warnings) is `formal_charges/metal_sites.json` (schema in `services/metal_services.py`), written
  only for structures with metals and not kept by `--delete-auxiliary-files`. Structures without
  metals are not changed. Its version 2 (issue #13) and the INFO events give the charges as
  `formal_charges/formal_charges.npy` holds them (a neutral His ring N is 0, also HID; version 1
  wrote HID as ND1 +1 / NE2 -1), and `his_states` names the state set by `P2` (`HID`, `HIE`,
  `HIS-`, `HIS (substituted N)`). The web app does not read the file.
- Contacts (`D3`): a contact with an X-D-M angle below 70 deg is rejected, and so is a contact to an
  aromatic ring N when the metal lies more than 45 deg out of the ring plane. A water bridging two free
  d/p-block ions is a hydroxide (`W2`) at any distance the contact rules accept.
- Oxo-acids (rule `L2`, phosphate, arsenate, sulfate, selenate, ...): the group loses the H of a
  coordinated O-H or, if no coordinated O carries one, of its O-H closest to the metal, only while the
  estimated pKa of that dissociation (pKa of the free acid at the group's charge, lowered by the metal
  as in `P4`) is below the pH. A ring N with a heavy-atom substituent
  outside the ring (e.g. a His-Tyr crosslink) never gets the hydrogen of `P2`/`L12`.
- Crystal symmetry (rule `D7`, issue #29): for a crystal structure the contacts are also searched
  between the atoms of the model and the symmetry copies of the metals (all space-group operations
  and lattice translations; unit cell and space group from `input_metadata/cryst1.pdb` of a PDB input
  or `_cell`/`_symmetry` in `input_metadata/preserved_blocks.cif` of a CIF input; a 1 x 1 x 1 A cell
  means no symmetry). Such a donor is treated like any other (charges, `H1`, `H2`), e.g. 6D54 DOD236
  (Mg of a symmetry copy), 6L46 Glu53 (Cu403) and His294 (Cu402). In `metal_sites.json` such a contact
  has `symmetry` (operator mapping the metal of the model to the copy, e.g. `-y+1/2,x-1/2,z-1/4`) and
  `metal_position` (position of the copy); a rejected one has `symmetry`. An image closer than 2.8 A to
  a metal of the model (special position) is not a second metal. Side-chain flips (`P10`) and the
  steps before the metal step (protein charges, Hydride) still see the model only.

## Inter-residue bonds

Both Hydride steps (ligands and whole structure, so also recompute) treat the bonds between residues
in `hydra_workflow/services/interresidue_bonds.py` before Hydride runs (issue #7; the declared links in
`hydra_workflow/services/hydride_services.py`):

- Cutoff: an inter-residue bond between two non-metals longer than r_cov(a) + r_cov(b) + 0.4 Å
  (Cordero 2008 single-bond radii, `COVALENT_RADII` in `services/metal_protonation/data.py`; C–N
  1.87 Å, C–S 2.21 Å, S–S 2.50 Å) is dropped and logged with the original identities and its
  length. This removes the peptide or nucleotide "bonds" biotite makes across a chain gap after the
  residues are renumbered 1..n. A disulfide the input declares stays bonded up to 3.5 Å, and so does
  any disulfide the final Hydride step prepares (see Disulfides below). Bonds with a metal are not
  touched. In both steps the cutoff is applied again after the RDKit proximity correction of
  ligands, so CONECT records and a `_struct_conn` written from the bond list hold no longer bond.
  Declared links to another symmetry copy are not saved.
- Gap ends: the residues at a gap stay neutral and no atoms are added; Hydride fills the valences
  (C(=O)H at the C end, NH2 at the N end). Each gap is logged.
- Declared links (`input_metadata/covalent_links.json`) are mapped by original identity (residue name
  included) to the heavy atoms and added with their bond order (`doub` double, `trip` triple, else
  single); a bond already there keeps its type, except one of undefined order (a CONECT record read
  back), which gets the declared order. A link is added only between two residues, between elements with
  covalent radii (no metal) and at a covalent length: from the sum of the triple-bond radii (Pyykkö
  2005) to the sum of the single-bond radii plus 0.4 Å (`services/covalent_anchors/data.py`); a link of
  another length is logged (INFO) and not added. At an amide C–N link with exactly one O within 1.3 Å
  of the C, the C, N and that O get charge 0; a charge Dimorphite-DL set on a linked atom is reset to 0.
  Other charges at declared links are kept.
- OXT as carbonyl O (after the ligand inter-residual correction, which may add the peptide bond): a
  residue with `OXT` but no `O` whose C is bonded to the N of another residue gets a C=OXT double bond
  and OXT charge 0 (2JT9 ABU/ACA).
- Crosslinks by distance: Cys SG or Sec SE within r_cov + r_cov(partner) + 0.2 Å of a C atom of
  another non-water residue (C–S 2.01 Å, e.g. the Cys–Tyr thioether of 1GOF) or of the SG / SE of
  another Cys or Sec (S–Se 2.45 Å, Se–Se 2.60 Å, e.g. the diselenides of 3U5S), not declared and not
  bonded, is bonded and logged as a WARNING; two Cys sulfurs are left to the disulfide step (see
  Disulfides below). Every other undeclared inter-residue contact between non-metal heavy atoms closer
  than the cutoff is only logged as a WARNING in `run_log.json` (whole-structure step), never bonded.
- At an applied crosslink both atoms get formal charge 0, and a link C with exactly one terminal O
  bonded by a single bond (and at most three heavy neighbours) gets a C=O double bond with the O at
  charge 0. The charge sources do not change.
- Valence check: after the final Hydride run and the polar-hydrogen steps, every heavy non-metal atom
  with more bonds (hydrogens included, bonds to metals not counted) than its element and formal
  charge allow, every C, N, O, P, S, Se or halogen atom whose bond orders (hydrogens included) sum to
  less than its formal charge needs (a radical: C 4 − |q|, N and P 3 + q, O, S and Se 2 + q, halogens
  1 + q; atoms with a bond of unknown order, His ring atoms (one Kekulé form for every tautomer) and
  atoms without a bond to a non-metal are not checked), and every H closer than 1.0 Å to a heavy atom
  it is not bonded to, is logged as a WARNING in `run_log.json` with a summary count. It never fails a
  run and changes no output.

## Polar hydrogens

The final Hydride step (`services/polar_hydrogens.py`, run and recompute) places hydrogens in five
stages; heavy atoms never move:

1. Transfer from MoleculeKit: Hydride places every hydrogen, then the hydrogens of the groups pdb2pqr
   optimises are taken from the `systemPrepare` run with `opt=True`
   (`formal_charges/after_system_prepare_optimised.pdb`): water/DOD (the two H, matched by residue,
   only when the two O are within 0.1 Å; the O stays),
   Ser/Thr/Tyr/Cys OH/SH, ASH/GLH and C-terminal COOH. For these groups only the direction of each
   X–H bond is taken from that run; the hydrogen keeps the bond length Hydride placed from the CCD
   (S–H 1.34 Å, O–H 0.97 Å), since pdb2pqr builds every polar X–H at 1.00 Å (issue #84); a
   group whose optimised hydrogen sits on its parent keeps Hydride's placement. A hydrogen is
   transferred only when both structures have the same number of hydrogens on the same parent heavy
   atom (residue key and the
   parent's position within 0.01 Å, not its name: pdb2pqr swaps the names of the two carboxyl O when it
   protonates the first one, issue #33); otherwise Hydride's placement stays (e.g. a metal-site
   thiolate or a changed Asp). His, Asn
   and Gln flips of that run are not applied, and Lys/Arg/N-terminal hydrogens are not taken from it.
2. Metal sites: rule `H1` (see [Output: metal sites](#output-metal-sites)).
3. Relax: `hydride.relax_hydrogen` rotates every other rotatable terminal group (Lys and N-terminal
   NH3, ligand OH/NH3/SH, methyl groups) with the transferred hydrogens and the metal-bound donors
   frozen. PEOE partial charges with metals at their formal charge; no periodic box. The relax runs in
   chunks of 10 iterations and stops at the first chunk that does not lower the energy (at most 1000
   iterations): Hydride's own stop, no hydrogen moves, never comes on some structures. Transferred
   hydrogens still closer than 1.5 Å to a hydrogen of another parent atom are then freed for a second
   relax (metal-bound donors stay frozen). If the partial charges or the relax fail, the error is
   logged and the unrelaxed hydrogens are kept.
4. Carboxyl H and short contacts (`services/rotatable_hydrogens.py`, issue #33): the H of a protonated
   amino-acid carboxyl (ASH, GLH, C-terminal COOH) not transferred in stage 1 stays on the O the
   template names (OD2, OE2, OXT) and is set in the plane of the group, syn (dihedral O=C-O-H 0°) or
   anti (180°), whichever has the lower energy in Hydride's potential (syn on a tie). Then the single
   H of an OH/SH group with one heavy neighbour (rotatable about that bond; metal-bound donors
   excluded) that is closer than 1.3 Å to a heavy atom or 1.0 Å to a hydrogen (bonded and 1-3 pairs
   and metals excluded; the `clash_h` thresholds of `check_invariants.py`) is turned about its bond,
   in 10° steps, to the lowest-energy position free of such contacts (a carboxyl H first tries its
   two positions in the plane); with none it stays. Bond
   lengths and angles are kept. Counts are INFO events of `run_log.json`; if the step fails, this is
   logged and the hydrogens before it are kept; without partial charges the stage is skipped (logged).
5. Water orientation (`services/water_orientation.py`, issue #32): Hydride's relax rotates hydrogens
   only about terminal heavy-atom bonds and never moves a water H, so after the relax every water
   (one O, two H, no bond to another heavy atom, not a metal-bound donor) is turned as a rigid body
   about its O, its O-H lengths and H-O-H angle kept, to the orientation of the lowest energy in
   Hydride's own potential, against all neighbouring atoms (Coulomb with the partial charges of the
   relax plus the UFF Lennard-Jones term with Hydride's H-bond radii, 10 Å cutoff). Candidates are
   pairs of directions of a fixed grid of 1500 directions on the sphere at the water's own angle
   (within 4°); the 20 best by their grid energy (float32) are rebuilt with the exact geometry and
   scored again, and a water moves only when that lowers its energy by more than 0.01 kcal/mol.
   Waters are visited in atom order, in sweeps, until none moves (at most 20 sweeps); a water is
   visited again only when a water within the cutoff moved. Deterministic on one machine (the
   ranking uses BLAS, whose rounding may differ between CPUs). The count of oriented and moved
   waters is an INFO event of `run_log.json`; if the step fails, or the partial charges failed,
   this is logged and the water hydrogens of stage 1 are kept.

H...heavy-atom contacts still under 1.3 Å (bonded, 1-3 and metal pairs excluded; mostly riding
hydrogens of input heavy atoms that are already too close) and H...H contacts still under 1.5 Å after
these stages are reported in one WARNING each of `analysis/run_log.json` with the original residue
identities; nothing is removed.

## Output: numbering and preserved input data

Residues are numbered internally 1..n per chain (in file order, no insertion codes), so residue keys
never collide. Before anything changes the input, the original identity of every residue is saved in
`input_metadata/residue_map.json` of the output dir (schema in
`hydra_workflow/services/input_metadata.py`), and the last step restores the original author chain,
`auth_seq_id` and insertion code in the result file. The map is always kept (also with
`--delete-auxiliary-files`) and recomputes inherit it.

For CIF input, the result also gets the input's `label_asym_id`, `label_entity_id` and `label_seq_id`
back (`.` for waters, ions and ligands) and the input's `_entity`, `_struct_asym`, `_entity_poly`,
`_entity_poly_seq` and `_pdbx_entity_branch_list` categories, saved at the start in `input_metadata/preserved_blocks.cif` (kept and
inherited like the residue map). PDB results are unchanged.

Bonds in a CIF result: `_chem_comp_bond` lists every intra-residue bond of the final structure (HYDRA's
hydrogen names included, orders from the workflow's bond list). The five ring bonds of His are written
as `AROM` (flag `Y`): one `HIS` component serves every tautomer, and the CCD Kekulé form (ND1=CE1)
contradicts a neutral HID (H on ND1, ND1 0 / NE2 0). The four N–Fe bonds of HEM are not in
`_chem_comp_bond` but in `_struct_conn` as `metalc` rows (partners in the same residue): the CCD Kekulé
form of HEM (NB=C4B, ND=C1D) fits the porphyrinate charges of the cofactor table (NA, NC −1) only
without covalent N–Fe bonds. Likewise the Fe–S bonds of the iron–sulfur clusters SF4, F3S and FES are
`metalc` rows of `_struct_conn`, not in `_chem_comp_bond`: the cofactor table's ionic charges (S −2,
Fe +2/+3) fit only without covalent Fe–S bonds. `_struct_conn` (with `_struct_conn_type`)
holds the input's rows whose two partner atoms exist in the result, copied verbatim, also saved in
`preserved_blocks.cif`, followed by a row for every other inter-residue bond of the workflow's bond list
(a crosslink found by distance, an undeclared diselenide; peptide and phosphodiester links between
adjacent canonical residues excepted, as in a PDB result's CONECT records) and for every HEM N–Fe or
Fe–S cluster bond the input does not declare: `conn_type_id` `disulf` for
S–S, `metalc` for a coordination bond, otherwise `covale`, id `<conn_type_id><n>` after the input's ids,
partner fields from `_atom_site`, symmetry `1_555`, `pdbx_dist_value` and `pdbx_value_order`, every
other column `?`; a `conn_type_id` new to the input's `_struct_conn_type` gets a row there. Each added
row is logged. A copied `covale` row whose bond is a double or triple bond in the final bond list gets
`pdbx_value_order` `doub` or `trip` (e.g. the C=N of a Schiff base); its other values stay as copied. Without input `_struct_conn` rows, it lists the
workflow's inter-residue bonds and the HEM N–Fe and Fe–S cluster bonds instead (biotite's columns: id,
type, order and the label fields of the partners). PDB results keep their CONECT records (remapped to
the final atom serials) and get the input's `LINK` records with `CONECT` for metal coordination, see
[Output: numbering and preserved input data](#output-numbering-and-preserved-input-data).

<a id="radicals"></a>Radicals: a hetero residue whose CCD component has an odd number of electrons (nitric oxide `NO`,
nitrogen dioxide `2NO`, nitroxide spin labels, ...) keeps its unpaired electron: its radical centre, the
atom whose valence the CCD definition leaves unsatisfied (no hydrogen and fewer bonds than its valence
for its formal charge), gets no hydrogen from the final Hydride step of a run and of a recompute
(`hydra_workflow/services/radicals.py`, logged as INFO), and the metal-site and covalent-anchor rules
count none on it. Without this, Hydride would turn NO into HNO.
The definition is the component's record in the pinned CCD file (`HYDRA_CCD_PATH`): elements, formal
charges, bond orders and hydrogens. Atom names come from biotite's CCD, only when it has the same atoms
and bonds as the record (as for the PDBFixer templates); a radical component whose atoms cannot be
named this way gets a WARNING and is not masked. The valence check still logs such a centre as a
radical (see [Inter-residue bonds](#inter-residue-bonds)).

Disulfides: the disulfide bonds the input declares (`_struct_conn` rows of type `disulf`, PDB `SSBOND`
records) are saved at the start in `input_metadata/disulfides.json` (kept and inherited like the
residue map). The final Hydride step gives their sulfurs no hydrogen, whatever the S-S distance up to
3.5 Å; without a declaration, two cysteine sulfurs at most 2.7 Å apart count as a disulfide (logged as a
WARNING when not already bonded).

Covalent links: the other covalent bonds the input declares within the asymmetric unit (`_struct_conn`
rows whose type starts with `covale`, from `preserved_blocks.cif`, so of the chosen conformer; PDB `LINK`
and `LINKR` records; both partners with symmetry `1_555` or none) are saved at the start in
`input_metadata/covalent_links.json`, version 2:

```json
{"version": 2,
 "links": [{"atom_1": ["A", 216, "", "LYS", "NZ"], "atom_2": ["B", 301, "", "RET", "C15"], "order": "doub"}]}
```

`atom_1`, `atom_2` are original identities `[chain, auth_seq_id, ins_code, comp_id, atom_name]`, `order`
is `doub` or `trip` from `_struct_conn.pdbx_value_order`, else `""` (PDB records always `""`). The file
is written whenever the input can declare links, also with an empty list; it is missing when it cannot
(a CIF `_struct_conn` without author fields of both partners). Links with a metal partner are in the
file; its users leave them out. It is kept and inherited like the residue map. Both Hydride steps add
the links to the bond list, see [Inter-residue bonds](#inter-residue-bonds). A recompute of a run
without the file adds no declared links. A version 1 file (develop only, never deployed: `conn_type` in
place of `order`, no metal partners) is read with order `""`.

B-factors: every heavy atom of the input keeps its input B-factor, matched by its original identity and
saved at the start in `input_metadata/atom_b_factors.json` (kept and inherited like the residue map).
Each hydrogen gets the B-factor of its bonded heavy atom (from the final bond list). Atoms added by PDBFixer,
atoms without an input value and hydrogens whose parent has no value get `0.0` in both formats, never `?`
(Biopython and ProDy reject `?` in `B_iso_or_equiv`). Recomputes of jobs created before this file existed leave the B-factor column as written.

Occupancy: every heavy atom of the input keeps its input occupancy (`1.00` when the input value is
`?`/`.`), saved with the B-factor in `input_metadata/atom_b_factors.json` (version 2: one occupancy per
atom entry after the B-factor; version 1 files of older runs have none). Atoms added by PDBFixer get
`0.00` (the wwPDB convention for unobserved atoms; their B-factor stays `0.00`), each hydrogen gets the
occupancy of its bonded heavy atom, so hydrogens on added atoms get `0.00` too. Recomputes keep the
occupancies of the run; recomputes of jobs whose file is version 1 write `1.00` for every atom, as
before.

Anisotropic displacement data: when the input has it (`_atom_site_anisotrop`, PDB `ANISOU`), every heavy
atom of the input that has a row keeps it, matched by its original identity (model 1 of the
single-conformer copy, as for the B-factors) and saved at the start in `input_metadata/atom_anisotrop.json` (kept and inherited
like the residue map; not written for inputs without such data). A CIF result gets `_atom_site_anisotrop`
with the input's columns: the tensor values (and their esds) verbatim, the id and atom identity columns
from the result's `atom_site`. A PDB result gets an `ANISOU` record after each matched `ATOM`/`HETATM`
record, with the input's six values verbatim. Hydrogens and atoms added by PDBFixer get none.

Metadata: a CIF result gets the input's `_entry`, `_struct`, `_cell`, `_symmetry` and `_atom_sites` (the
fractionalisation matrix and vector) verbatim, and its
data block is named like the input's (`data_1CA2`; `structure` when the input's name is empty or
invalid). `_chem_comp` keeps the input rows of the comp_ids still in the result, drops the others and
adds rows for new comp_ids from biotite's bundled CCD; `_atom_type` gets a row for each new element (in
practice `H`). A category the input lacks is not written. These are saved in `preserved_blocks.cif` as
well. A PDB result gets the input's `CRYST1` and `SCALE1`–`SCALE3` records verbatim, saved at the start
in `input_metadata/cryst1.pdb` (kept and inherited like the residue map; the file of a run made before
issue #24 holds only `CRYST1`, so a recompute of such a run writes no `SCALE`); no other header record
is added.

PDB chain ends, links and END: the input's `LINK` records and the `TER` records of its model 1 are saved
at the start in `input_metadata/pdb_records.pdb` (verbatim, in file order; a `TER` without residue
fields gets those of the atom record before it; written only when there are any, kept and inherited like
the residue map; a side-chain flip at a metal site renames the flipped atoms in its `LINK` records, as in
`_struct_conn`). A PDB result gets:

- the `LINK` records whose two partner atoms exist in the result (matched by original identity),
  verbatim, before `CRYST1`. The source is what the input declares; coordination the metal step finds by
  distance (`formal_charges/metal_sites.json`) adds no `LINK`. A CIF result keeps the input's `metalc`
  rows of `_struct_conn` the same way.
- `CONECT` records for each such `LINK` with a metal partner whose two partners have the same symmetry
  operator (coordination within the model), unless the two atoms are already bonded. Covalent `LINK`
  bonds are already in the CONECT records written from the workflow's bond list. With such an addition the
  `CONECT` block is rewritten in atom serial order, the new partners after the old ones of an atom.
- a `TER` record after the last atom of each residue a saved `TER` names (the last residue of a polymer
  chain), with that atom's residue fields. As the PDB format defines it, a `TER` record takes the next
  serial number, so every atom after it has a serial one higher per `TER` before it; `CONECT` and `ANISOU`
  use the final serials, and `charge_sources.json` (file order, not serials) is not affected.
- an `END` record as the last line.

A recompute of a run without `pdb_records.pdb` (made before issue #25) writes no `LINK`, metal `CONECT`
or `TER`, only `END`.

Residue schemes: a CIF result gets the input's `_pdbx_poly_seq_scheme`, `_pdbx_nonpoly_scheme` and
`_pdbx_branch_scheme` (glycans; saved in `preserved_blocks.cif`), matched to the result's residues by
author identity (for the branch scheme `pdb_asym_id`, `pdb_seq_num`, `pdb_mon_id`, which the dictionary
links to `atom_site`'s author columns). A sequence position the input did not model but the result has
gets its author fields filled; one the input modelled but the result lacks gets `?`. A
`_pdbx_nonpoly_scheme` or `_pdbx_branch_scheme` row without its residue in the result is dropped. The
`preserved_blocks.cif` of a run made before issue #24 lacks `_atom_sites`, `_pdbx_entity_branch_list`
and `_pdbx_branch_scheme`, so a recompute of such a run writes none of them. No rows
are added; an input without these categories gives a result without them.

## Alternate locations and occupancy

The first step after the input normalisation (`services/altlocs.py`, `select_conformers`) picks one
conformer, before PDBFixer and before the `--no-fix` path, identically for PDB and CIF input. It writes
`altlocs/<input stem>.cif|.pdb`, a copy of the input made by filtering the input's own rows/lines (model
1 only; the alt ids of the kept atoms become `.` / blank, `_atom_site_anisotrop` / `ANISOU`,
`_struct_conn` / `LINK` and `CONECT` follow the removed atoms), and every later step reads it: the
residue map, B-factors, occupancies, anisotropic data, disulfides, PDBFixer and the residue numbering.
The `_struct_conn` saved in `preserved_blocks.cif` comes from it, all other preserved categories
verbatim from the input. The metal step's neutron detection and the mmCIF gate read the input itself.
An input without altlocs whose unlabelled alternatives (below) remove nothing is used as it is (no
copy).

- A residue position is (author chain, `auth_seq_id`, insertion code). Positions whose heavy altloc
  atoms of different letters are closer than 2.2 Å form a group (e.g. peptide neighbours, a side chain
  and a water). Per group the letter with the highest sum, over the group's positions, of the mean
  occupancy of its atoms wins; a tie goes to the letter with the fewest clashes (heavy atoms closer
  than 2.2 Å, the same exclusions as below, plus neighbouring polymer residues of a chain) with heavy
  atoms without an altloc of other positions, then to the alphabetically first letter. Atoms without
  an altloc and atoms of the chosen letter are kept, all other altloc atoms are removed; a position
  that consists only of altloc atoms of other letters disappears.
- Microheterogeneity (two comp_ids at one position): choosing the letter chooses the component; the
  other component is removed entirely.
- Unlabelled alternatives: a non-polymer residue (water, ion, ligand) without altloc labels and with
  every occupancy below 1 is removed when one of its heavy atoms is closer than 2.2 Å to a kept heavy
  atom of another residue (polymer residues win; between two such residues the one with the lower mean
  occupancy is removed, a tie removes the later one). Pairs with a metal atom and pairs bonded by an
  input `_struct_conn` / `LINK` row are not clashes. Two single-atom metal ions without altloc labels
  closer than 2.8 Å whose occupancies sum to at most 1 are two positions of one ion: the one with the
  lower occupancy is removed.
- Waters of another conformer, after that: a kept water without altloc labels (any occupancy) closer
  than 2.2 Å to a kept heavy atom of the chosen letter is removed when every such position has another
  letter whose atoms do not clash with it (e.g. a full-occupancy water modelled next to the minor
  conformer).
- Log (`analysis/run_log.json`): an INFO summary, an INFO per group of more than one position and per
  tie (letter scores, clash counts when they decided the tie, chosen letter), an INFO per microheterogeneous position, a WARNING per position
  removed completely and per unlabelled alternative removed, with the original identity and occupancy.

The input occupancy is written into the result (see Occupancy in
[Output: numbering and preserved input data](#output-numbering-and-preserved-input-data)).

## Validating mmCIF results

With `--validate-mmcif` (`mmcif_validation_enabled=True` in `MainRunner.run`; off by default and
always off in the app) a run with a CIF input ends with an mmCIF validation gate
(`hydra_workflow/mmcif_gate.py`, `check_result`, called once in `MainRunner.run` right after
`finalize_output`). It validates the input and `MAIN_RESULT.cif` with `gemmi validate -d` and with
pdbe-mmcif-validator against `hydra_workflow/dictionaries/mmcif_pdbx_v50.dic` (PDBx/mmCIF 5.419, kept
in git). The run **fails** when the result has an error kind that the input does not have. pdbe warnings
and its metadata completeness score are only reported. The full report is
`analysis/mmcif_validation.json`. PDB inputs and recomputes are not checked. Without the flag the gate
does not run and no report is written.

The gate also works by hand (gemmi only) and fails only on errors that HYDRA **introduced**, i.e. error
kinds the result has and its input does not:

```bash
python -m hydra_workflow.mmcif_gate --input 1ca2.cif --output MAIN_RESULT.cif
python -m hydra_workflow.mmcif_gate --output MAIN_RESULT.cif   # no input: pass = no errors
python -m hydra_workflow.mmcif_gate --self-test
```

It runs two modes, dictionary checks only (`gemmi validate -d`) and with parent/child checks
(`gemmi validate -p -d`), and prints the input, output, introduced and resolved error kinds per mode
(`--verbose` adds the raw messages). Exit code: 0 pass, 1 introduced errors, 2 usage or I/O error.
`--dict PATH` uses another dictionary than `hydra_workflow/dictionaries/mmcif_pdbx_v50.dic`.

## Regression check

Results must stay byte-identical unless a change in results is intended. After every change, run the
workflow on the structures in `test_structures/inputs/` and compare the output with
`test_structures/baseline/`, the output of the last accepted version (`baseline/` and `after/` are
gitignored; the first `baseline/` was made with the code from before the split out of `proptimus-hydra`).
From the repository root, with the environment active:

```bash
PY=python test_structures/run_workflow.sh      # writes test_structures/after/ (FULL=1: with 6YFN)
test_structures/compare.sh                     # compares baseline/ with after/
python test_structures/check_invariants.py     # checks after/ against known_violations.tsv
python -m unittest discover -s tests           # unit tests of the rule modules
```

`baseline/` and `known_violations.tsv` are made at the default pH 7.0 (a `FULL=1` tree, #86; the
baseline before was at pH 7.2), so a routine run needs no `PH`.

The check passes when `compare.sh` prints `IDENTICAL`, `check_invariants.py` prints
`INVARIANTS PASSED` and every unit test passes (`OK`). The unit tests in `tests/` use `unittest`
only and check the rules on small structures through their public functions; the rules' tests come
with the code of the port of f8625f2 (the first test in the folder is the one of `compare_port.py`,
see [Port of f8625f2: three trees](#port-of-f8625f2-three-trees)). Run the command from the
repository root: where no `tests/` folder is found, `unittest` imports the package `tests` that the
dependency propka installs into site-packages and reports its two tests as `OK`.

After a change of the ligand step (`charges_services.py`, the ligand part of
`hydride_services.py`, `ligand_bonds.py`, the cofactor table), also run
`python test_structures/check_ligand_paths.py` (seconds; see [Ligand-step paths](#ligand-step-paths)).

`run_workflow.sh [OUT]` runs `python -m hydra_workflow run` on every `.pdb` and `.cif` in `inputs/` with
the web app's parameters (radius 12.0, PDBFixer on, no hydrogen optimisation, auxiliary files kept) at
pH 7.0, the CLI default, and stores each output dir as `OUT/<ID>/<file>_<ext>/` with its manifest
(`<file>_<ext>.result.json`) and console output (`<file>_<ext>.stdout.log`); `OUT/summary.txt` lists
`ok`/`FAILED` per run. It refuses an existing `OUT`, so remove `after/` first. It starts the runs
largest input first, so the slowest ones start at once instead of last; the order does not change the
outputs. A routine run leaves out the slow entries of `SLOW_ENTRIES` in the script (now `6YFN`, about
20 minutes, as long as all other runs together) and lists their runs as `SKIPPED` in `summary.txt`;
`FULL=1` runs them too. The routine run is the regression check; the maintainer decides when a
`FULL=1` run is needed (for example after a change that can reach the chunked protein path), and a
tree that is to become the baseline must be a `FULL=1` run.
Environment: `PY`
(Python with the workflow's dependencies, default `python3`), `HYDRA_CCD_PATH` (default
`CCD/components-pub.sdf`), `JOBS` (parallel runs, default 6), `FULL` (see above), `INPUTS` (folder with one subfolder
`<ID>/` per entry, default `test_structures/inputs`; another folder is used by
`docs/covalent_rules/extended_validation.py`), `PH` (pH of the runs, default `7.0`, the pH of the
baseline and of the rule PDFs; only the reference trees of the finished port were made at `PH=7.2`,
see below). The package is taken from this checkout
(`PYTHONPATH`), not from an installed copy. Every run starts in its own empty working directory, and a
run that writes anything there is reported as `WROTE TO CWD`.

`python scripts/check_metal_rules.py test_structures/after` checks the metal-site rules on an output
tree in seconds: P10 sensitivity (each metal-bound His/Asn/Gln of the X-ray mmCIF runs is flipped on
its own and must be flipped back; gated on 1ALK), idempotence (the rules applied to their own result
change nothing) and the audit (`metal_sites.json` equals `formal_charges.npy`); radical centres come
from `HYDRA_CCD_PATH` when it is set, as in a run. It prints
`ALL GATES PASSED` and exits 0 when all three pass.

Inputs with metal sites (each folder `<PDB ID>/`): 19 X-ray structures (mmCIF and PDB format; 1AAY
mmCIF only) and 21
neutron structures (mmCIF), the validation sets of the metal-site rules (`docs/metal_rules`); a
structure that repeats the protein and the rules of another input is not included. The
neutron inputs are the deposited mmCIF files without their H/D atoms (the workflow adds all hydrogens
and cannot read deuterium); the deposited files are in `docs/metal_rules/data/neutron/`. `6YFN/6YFN.cif`
(the deposited mmCIF; X-ray, 101,490 heavy atoms, 90 two-character chains, only CA ions as ligands)
covers the chunked protein charge path; it takes much longer than the other inputs. `1EHZ` (tRNA-Phe,
mmCIF and PDB, issue #34) covers RNA, modified nucleotides of the ligand step (PSU, 5MC, OMG, 2MG, H2U,
M2G, 1MA, 7MG, OMC, 5MU, YYG) and a 5'-terminal phosphate (G1).

The 23 entries 1C3W, 1CXP, 1EXP, 1WVF, 2AHJ, 2QXI, 2W8T, 2ZOI, 3HGN, 3I03, 3KAN, 4BD1, 4EIC, 5A93,
5INH, 5KSC, 6H5G, 6Y7A, 7LB7, 7QOV, 7TDU, 8AFB and 9SYN come from f8625f2 ("better rules for metals,
rules for covalent bonds"): the validation structures of its covalent-anchor rules, proteins with a
ligand covalently linked to a canonical amino acid (an X-ray set, one entry per anchor type, and a
neutron set; mmCIF, 16 of them also PDB format). They were added before the port, with baseline
outputs from develop, so that the port's result changes can be checked on them (ADR-0001).

A run is deterministic, so two runs of the same code give identical output: PDBFixer places the atoms
it adds with a fixed random seed (`PDBFIXER_SEED` in `hydra_workflow/services/protein_services.py`).

`compare.sh [A] [B]` (default `baseline after`) compares the two trees byte for byte and prints
`IDENTICAL: <n> files` (exit 0), or the files that differ or exist in only one tree (exit 1). Not
compared:

- `*.stdout.log`, `summary.txt`, `analysis/benchmark.json` (run times), `analysis/run_log.json`
  (timestamps) and `*.result.json` (manifests, which carry the benchmark): they differ between two runs
  of the same code;
- `hydride_ligands.log` and `hydride_whole_structure.log`: the baseline lacks them (before the split,
  Hydride wrote them to the working directory);
- the `"source_structure"` line of `formal_charges/protein_atom_audit.json` (absolute path of the run's
  output dir); the rest of the file is compared;
- the `REMARK   1 CREATED WITH OPENMM <version>, <date>` line of `fixed_structure/pdbfixer.pdb` (date
  of the run); the rest of the file is compared;
- the entries a routine run left out (`SKIPPED` in the `summary.txt` of either tree): it names them in
  a `SKIPPED <IDs>` line before the result.

When a change in results is intended, review the differences, then make the new output the baseline
(replace `baseline/` with `after/`). Only a `FULL=1` run may become the baseline: a routine run lacks
6YFN.

### Port of f8625f2: three trees

Historical: this section and its tools (`make_reference_trees.sh`, `compare_port.py` and its unit
test, `reference/`) belong to the finished port of f8625f2 (ADR-0001) and are kept for the record.
They were made at pH 7.2 by design and stay at 7.2; they are not part of the regression check, whose
baseline is at pH 7.0 since #86.

While f8625f2 ("better rules for metals, rules for covalent bonds", written on ce29a87) is ported
onto develop, the port changes results on purpose, so `compare.sh` alone cannot tell an intended change
from a regression (ADR-0001). Three trees, all made with `run_workflow.sh`'s parameters at pH 7.2 on
the whole of `inputs/`, are compared (the port's science was checked at pH 7.2; the default moved to
7.0 in the last, separate step, so the port run is made with `PH=7.2`):

- the **baseline**, `baseline/` (develop; at pH 7.2 until #86);
- the **port run**, `after/` (this checkout, `PH=7.2 PY=python test_structures/run_workflow.sh`);
- the **reference run**, `reference/f8625f2/` (f8625f2 itself), against `reference/ce29a87/` (the
  commit it was written on).

The two reference trees are made once and reused by every port ticket (`reference/` is gitignored):

```bash
PY=python test_structures/make_reference_trees.sh    # both; or name one: ... make_reference_trees.sh f8625f2
```

For each commit it unpacks a clean export (`git archive`, not this checkout) into
`reference/src-<commit>/`, copies this checkout's `run_workflow.sh` into it (it refuses to run when that
script no longer takes the pH from `PH`), runs it at `PH=7.2` on this checkout's `inputs/` into
`reference/<commit>/` and removes the export. Next to each tree, `reference/<commit>.commit` records the full commit, the commit
of `run_workflow.sh`, the inputs, the pH, the CCD and the date, and `reference/<commit>.failed` lists the
runs that `FAILED` or `WROTE TO CWD` (empty when none). It refuses an existing `reference/<commit>/`.
Environment as for `run_workflow.sh` (`PY`, `HYDRA_CCD_PATH`, `JOBS`); the trees always hold the
full set (`FULL=1`).

After the regression check of a port ticket:

```bash
python test_structures/compare_port.py [--exceptions FILE]
```

compares `baseline/` with `after/` file by file, as `compare.sh` does (same files skipped, same lines
ignored; `compare.sh` and `compare_port.py` must be changed together), and prints each differing file
with one label:

- `INTENDED`: `reference/f8625f2/` also differs from `reference/ce29a87/` in that file, or the file
  matches a line of the decided-exceptions list (`--exceptions FILE`, one `<glob><TAB><reason>` per
  line over the path in the tree, such as `*/input_metadata/covalent_links.json`, `#` starts a comment
  line; the PR names the file and each exception of ADR-0003/ADR-0004 it uses);
- `UNVERIFIED`: ce29a87 or f8625f2 failed on a run of that entry or did not run it (a `FAILED` line
  or no line in their `summary.txt`; a `WROTE TO CWD` run is listed in `.failed` but still verifies);
  this is decided first, so neither the reference run nor an exception makes such a file intended:
  the user accepts or rejects each one by hand;
- `REGRESSION`: anything else.

It ends with the counts per label and exits 1 when there is a regression, else 0; when the two trees
do not differ it prints `NO DIFFERENCE: <n> files`. Entries a routine run left out are not compared
and are named in a `SKIPPED` line, as in `compare.sh`. Exit 2 when a tree is missing. `--baseline`,
`--port`, `--before` and `--reference` take other trees (defaults `baseline/`, `after/`,
`reference/ce29a87/`, `reference/f8625f2/`). A port PR lists the three groups.

### Ligand-step paths

No regression input has a ligand missing from biotite's CCD, a ligand with no bond information, an
atom with the charge source `Unassigned` or PLP. `python test_structures/check_ligand_paths.py [OUT]`
(default: a temporary directory, removed; `HYDRA_CCD_PATH` as for `run_workflow.sh`) builds one
input from `inputs/1IRO/1IRO.pdb` with three HETATM residues added far from the protein, runs
`python -m hydra_workflow run` on it in an empty working directory with the regression parameters and
checks:

- `ZI0` (in the pinned SDF, not in biotite 1.2.0's CCD): `hydride/ligand_bonds.json` holds every bond
  between its heavy atoms with the SDF's order, its charges come from `CCD`/`Dimorphite-DL`, and the
  result has the SDF's H count corrected by its formal charge, every H next to a ZI0 heavy atom;
- `XAB` (in neither CCD, three atoms): the WARNING `Ligand XAB has no bond information ... no
  hydrogens added`, its atoms in `no_hydrogens`, no H on it, charge 0, the source `Unassigned` on
  every atom and the WARNING residue event with `assignment_tool: "Unassigned"`;
- `PLP`: charged from the cofactor table (total -2), the CCD's H count corrected by its charge, one H
  on N1 and none on O3.

It prints `ok`/`FAIL` per check and `LIGAND PATHS PASSED` (exit 0), else exit 1; exit 2 when the CCD
file is missing or the codes no longer fit (ZI0 in biotite's CCD after a biotite update, XAB in a CCD).

### Chemical invariants

A byte-identical result keeps its errors too, so `check_invariants.py [TREE]` (default
`test_structures/after`; `--inputs DIR`, default `test_structures/inputs`) checks every run
`<ID>/<file>_<ext>/` of the tree against its input `inputs/<ID>/<file>.<ext>`:

| check | runs | fails on |
|---|---|---|
| `valence` | CIF | an atom RDKit reports in a valence or kekulization problem (`Chem.DetectChemistryProblems`; bonds from `_chem_comp_bond` with the aromatic flag and `_struct_conn`, metal coordination bonds and bonds of unknown order dropped, as in `scripts/check_cif_valence.py`) |
| `charge_h` | CIF | a non-metal atom with radical electrons, i.e. fewer bonds and H than its formal charge allows (aromatic bonds counted as their Kekulé bond; an atom whose only missing bonds are dropped bonds of unknown order is counted as unchecked); an H not bonded to exactly one atom; an element RDKit does not know; a formal charge with \|q\| > 3 |
| `residue_set` | CIF, PDB | a residue position (author chain, number, insertion code) of model 1 of the input (all altlocs) missing from the result, unless the run logged its removal; a position of the result not in the input; a residue renamed other than within the His family or DOD → HOH (not compared where the run logged a microheterogeneity choice) |
| `clash_heavy` | CIF, PDB | two heavy atoms closer than 2.2 Å |
| `clash_h` | CIF, PDB | H···heavy closer than 1.3 Å, H···H closer than 1.0 Å |
| `clash_conformer` | CIF, PDB | a clash (thresholds above) of two input atoms that the conformer selection put together: one has an altloc label in the input and the other none or another letter |

The thresholds are loose on purpose: this is an impossibility check, not a clash score. Clashes
exclude bonded pairs, 1–3 pairs (metal coordination bonds do not count) and every pair with a metal. Bonds of a CIF result come from
`_chem_comp_bond` and `_struct_conn`, whose `pdbx_value_order` (e.g. the C=N of a Schiff base) is
applied with `apply_struct_conn_bond_orders` because biotite reads every link as single; a PDB
result has no bond orders and CONECT only for HETATM, so
its bonds are the templates of the CCD bundled with biotite (`connect_via_residue_names`) plus
CONECT. Peptide and phosphodiester links join residues that are consecutive by `label_seq_id` (CIF)
or by their order in a PDB chain, also across a numbering skip. Bonds are never inferred from
distances, which would hide exactly the short contacts the check is for; pairs inside a PDB residue
whose atoms get no template bonds are skipped, and such residues are counted per run. The workflow
never moves heavy atoms of the input, so an atom with an input atom (model 1, any altloc) within
0.002 Å is "from the input": a clash of two such atoms that are both without an altloc label, or
that have the same letter, is the depositors' geometry, counted per run as an input clash and never
failed; a clash of two input atoms of which one has an altloc label and the other none or another
letter is a `clash_conformer` violation (the selection kept an atom next to an atom that may belong
to a conformer it removed); a clash with an atom HYDRA added (PDBFixer, Hydride) is a violation. Removals the run logged in `analysis/run_log.json` ("Unlabelled alternative removed: …",
"Residue exists only in alternate locations that were not chosen, it is removed") are counted per
run, never failed.

Before the checks a self-test takes the first CIF result of the tree with a Lys NZ with three H and a
Ser HG and mutates it in memory: NZ charge set to 0 (`valence` must report NZ), HG deleted (`charge_h`
must report OG), NZ moved to 1.0 Å from its nearest non-bonded heavy atom (`clash_heavy` must report
the pair; taken as an input pair, `clash_conformer` must report it when NZ has altloc A and its
partner none, and nothing when neither has a label) and the Ser dropped (`residue_set` must report it
missing). It prints `self-test passed (5/5)` or `SELF-TEST FAILED: <which>`. This is how the check shows on every run that
a structure with an impossible valence fails.

Known violations are listed in `test_structures/known_violations.tsv` (tracked), one per finding:
`run<TAB>check<TAB>key<TAB>reason` (plus the header line and `#` comments), e.g.
`1K4C/1K4C_cif<TAB>clash_heavy<TAB>A/LYS 74/CB A/LYS 74/CE<TAB>PDBFixer-added side chain / terminus not
relaxed`. Keys are atom labels `chain/RES number[ins]/ATOM` without distances (a pair: two labels in
sorted order; `valence` and `charge_h`: the label and the problem), or residue labels with `missing`,
`extra` or `renamed IN->OUT`. A finding passes only if its line exists and its reason is not
`UNREVIEWED`, so a new violation fails even in a run with listed ones. Listed lines of a run of the
tree that no longer occur are printed as `fixed, remove from list: …` without failing.
`--write-known` rewrites the TSV from the current findings: it keeps the reason of every line that
still occurs, gives new lines the reason `UNREVIEWED` (which fails until a person writes the reason),
drops lines that no longer occur and leaves lines of runs that are not in the tree untouched.

Output: one row per run (input clashes, logged removals, unchecked residues and atoms, findings),
the findings per check with their reasons, the unlisted and `UNREVIEWED` findings, then
`INVARIANTS PASSED` (exit 0) or `INVARIANTS FAILED` (exit 1: an unlisted or `UNREVIEWED` violation, or
a failed self-test). Exit 2: wrong call, missing tree, a run dir without its input, an unreadable
file, or no CIF result with a Lys NZ with three H and a Ser HG for the self-test.

A change that affects histidine states must also pass the His neutron benchmark:
`python docs/metal_rules/his_benchmark.py test_structures/after` compares the His states of the CIF
runs of the 21 neutron inputs with the deposited models and prints `GATE PASSED` (exit 0) when the
His agreement, over all His and over the His more than 3.0 Å from a metal, is at least that of the
naive "every His is HIE", the agreement within 3.0 Å of a metal is at least 97.7 %, and both HIE and
HIP appear away from metals. It also prints the HIP recall, which is not gated.

## Dev tools

These are not used by the web app. Run them from the repository root with the environment active.

### H...H contacts against the neutron models

`python scripts/hh_contacts.py test_structures/after [OTHER_TREE ...]` counts H...H contacts under
1.5 Å per 1000 H in the CIF runs of the 21 neutron inputs and in the deposited models
(`docs/metal_rules/data/neutron/`), per structure and pooled, with the same definition on both sides:
first model, first altloc, D counted as H, no symmetry copies; the parent of an H is the nearest heavy
atom within 1.3 Å; H/D at the same site (same parent, within 0.5 Å) count once; pairs with the same
parent are excluded. It also prints the pooled rate of all other runs of the tree (not gated) and
`GATE PASSED` (exit 0) when the pooled run rate is at most 3x the deposited rate. It is not part of
the regression check: impossible H···H pairs (< 1.0 Å) fail there through `check_invariants.py`,
while this rate gate stays a dev tool.

### Hydrogen optimisation check

`python scripts/check_hydrogen_optimisation.py INPUT OUT` runs `run --optimize-hydrogens` on one
structure into `OUT/run` (from an empty working directory) with every xtb call recorded by a wrapper
first on `PATH`, and prints (and writes to `OUT/report.json`) the runtime of the run and of the
`optimise_hydrogens` step, the xtb calls per engine and how many failed, the `--chrg` values, how many
H moved and how far, and the warnings of the step. It needs `obabel` and `xtb` on `PATH` (see
[Installation](#installation)). `--fake-xtb ok` replaces xtb by a stub that returns the fragment
unchanged and `--fake-xtb fail-rf` one where every `rf` call fails: both check the call order,
`--chrg` and the runtime around xtb without xtb installed. `--package-root DIR` runs the package from
`DIR`, e.g. an older version from `git archive <rev> hydra_workflow | tar -x -C DIR`, for a before/after
comparison. It is not part of the regression check, which runs without the optimisation.

### Valence check of the CIF results

`python scripts/check_cif_valence.py test_structures/after` reads every CIF result of the tree with
biotite (bonds from `_chem_comp_bond` and `_struct_conn`, charges from `pdbx_formal_charge`, metal
coordination bonds and bonds of unknown order dropped), converts it to RDKit with explicit hydrogens and lists the residues with
a valence or kekulization problem. It reads `_chem_comp_bond` twice: with the aromatic flag (as biotite
does) and by `value_order` alone (`SING`/`DOUB` with flag `Y` as Kekulé bonds, `AROM` aromatic). It
prints `GATE PASSED` (exit 0) when no His fails in either reading; other residues are listed but not
gated (His by `label_comp_id`); exit 2 on a wrong call or a tree without CIF results. It is not part
of the regression check: the per-atom valence of every residue is checked there by
`check_invariants.py`, while this His-only gate stays a dev tool.

### Chunked vs whole-structure path

`python scripts/compare_chunked_path.py --out DIR INPUT ...` runs each input twice with the
regression's parameters (pH from `PH`, default 7.0, so that a `--whole-dir` tree made with `PH` matches), the normal way and with the chunked protein path forced, and compares per-atom
formal charges (`formal_charges/formal_charges.npy`), the states systemPrepare chose
(`after_system_prepare.pdb` and `after_system_prepare_optimised.pdb`: residue name and H names, which
a later step such as the metal-site rules can hide), residue states of the result (residue name, H
names, total charge) and H positions (`--tolerance`, default 0.01 Å; H matched by position within a
residue, so a permutation of names is counted but not reported). Every difference names the residue and
its distance to the nearest heavy atom of another chain. `--chunk-chains N` (default 1) sets the core
chains per chunk, `--cutoff-radius R` (default 12.0) the context shell of the chunked runs, `--whole-dir
TREE` takes the whole-structure runs from a `run_workflow.sh` tree instead of running them; runs whose
output has `main_results/` are reused, not rerun. Prints `CHUNKED == WHOLE` (exit 0) or `CHUNKED !=
WHOLE` (exit 1, also when a run fails or writes to its working directory); exit 2 on a wrong call or
without `HYDRA_CCD_PATH`. Keep `DIR` outside the repository. Results: see
[Output: protein formal charges](#output-protein-formal-charges).

The chunked path is forced by the environment variable `HYDRA_SYSTEM_PREPARE_CHUNK_CHAINS=N` (testing
only, not a CLI option; the web app never sets it): every structure, also one that fits one
whole-structure run, is prepared in chunks of at most N core chains (a WARNING in the run log says so).

### Comparing two results

`compare_two_structures.py` compares two result structures atom by atom (heavy atoms by coordinates
within `--compare-radius`, default 0.1 Å; hydrogens around them within `--hydrogen-radius`, default
1.3 Å). The mismatches go to `comparison/two_structures_comparison.json` (`--output` changes it). For
example, against the precomputed examples of the web app (`proptimus-hydra/api/precomputed_results/`,
`1h2o` and `2pws`):

```bash
python compare_two_structures.py out/1h2o/main_results/MAIN_RESULT.cif \
  ../proptimus-hydra/api/precomputed_results/1h2o/main_results/MAIN_RESULT.cif
```

`run_pdb_cif_comparison.py` runs the pipeline on the PDB and CIF input of each folder under
`--root` (default `protein_structures/`, gitignored; each folder holds one `.pdb`, one `.cif` and one
`*pdbcharges*.cif`) and compares the results with each other and with the `pdbcharges` reference; `--protein`
limits it to one folder. It reads the CCD from `HYDRA_CCD_PATH` (default `CCD/components-pub.sdf`). The
comparison code is in `comparison/`.

### Ligand table PDF

`scripts/build_ligand_table_pdf.py [OUTPUT_PDF]` renders the curated ligand table
(`hydra_workflow/data/ligand_protonation_table_v1.json`) as a readable PDF (default
`hydra-ligand-table.pdf` in the current directory; ligand names, atom names and bonds from the CCD
bundled with biotite, offline). The web app serves it as `ui/public/docs/hydra-ligand-table.pdf`; after
a change in the table, rebuild it there:

```bash
python scripts/build_ligand_table_pdf.py ../proptimus-hydra/ui/public/docs/hydra-ligand-table.pdf
```

### Metal-site rules PDF

`docs/metal_rules/metal_protonation_rules.pdf` documents every metal-site rule with its sources; its
tables are generated from `hydra_workflow/services/metal_protonation/` (`rules.py`, `data.py`,
`references.py`) and from the validation results, so rebuild it after a change in the rules. Every
number of its validation section is a macro that `build_docs.py` writes from the generated JSON.

Both rule PDFs are validated at the default pH 7.0 (#86; before, at 7.2).

The validation compares, on the same inputs, the regression tree of `run_workflow.sh` with
the same commit with only the metal-site step bypassed: `docs/metal_rules/python_without_rules` is
used like a Python interpreter (`python_without_rules -m hydra_workflow run ...`, with the environment
active) and makes `MetalService.assign_formal_charges_to_metal_sites` return the charges unchanged,
so the run writes no `metal_sites.json` and differs from the normal run only in that step (earlier
versions compared against commit `0018ec7`). `docs/metal_rules/run_validation_trees.sh without|crystal-ph
OUT` runs the 41 mmCIF inputs of the validation sets (`XRAY` and `NEUTRON` in `validation.py`) with
the parameters and layout of `run_workflow.sh` (`OUT/<ID>/<ID>_cif/`, `summary.txt`, `WROTE TO CWD`;
`PY`, `HYDRA_CCD_PATH`, `JOBS` as there): `without` all 41 at pH 7.0 through the wrapper; `crystal-ph`
the 21 neutron inputs with the rules, each at the `_exptl_crystal_grow.pH` of its deposited file
(`OUT/ph.tsv`; pH 7.0 where none is recorded; no pD correction).

`validation.py` scores the metal-bound donors of the neutron structures and the atoms the rules
changed without coordinating (decisive pairs, cluster bootstrap over the 21 entries with a fixed seed,
exact McNemar test, leave-one-structure-out, per-rule accuracy with Clopper-Pearson intervals,
uninformative zeros kept apart, atoms of residues without H/D listed as not compared,
threshold-margin sensitivity), the effect on the X-ray structures and the PDB run against the CIF run
of every entry: `generated/neutron.json`, `neutron_stats.json` (with the commit), `validation.json`
and `formats.json`. `pipeline_benchmark.py` scores every protonatable group of the neutron structures
against a naive baseline, near and far from metals, at pH 7.0 and at crystal pH:
`generated/pipeline.json`. `sensitivity.py` re-runs the metal-site step on its stored inputs of tree A
with one threshold changed at a time: `generated/sensitivity.json`. `extended_validation.py` runs the
workflow on the extended set (`data/extended/*.cif.gz`, not part of the regression inputs) and checks
it against `data/extended/expectations.json`: `generated/extended.json`. The expectations, the
selection and the first run of that set (`expectations.json`, `selection.json`, `first_run.json`)
are not in the repository yet; without `generated/extended.json`, `build_docs.py` leaves the section
on the extended set out of the PDF. The neutron entries were used while D6 was set, and the
thresholds of D2, D3 and D6 are not validated on external data; the PDF says which parameter was
fixed after looking at them and repeats the statistics without the atoms near a threshold. The build
needs the `tectonic` LaTeX engine (not a Python package, e.g. from conda-forge or the static release
binary); the workflow itself does not; `--tex-only` writes the generated files without it.

```bash
PY=python test_structures/run_workflow.sh                                 # A: test_structures/after/
docs/metal_rules/run_validation_trees.sh without /tmp/without              # B: step bypassed, pH 7.0
docs/metal_rules/run_validation_trees.sh crystal-ph /tmp/crystal           # C: crystal pH
python docs/metal_rules/validation.py --with test_structures/after --without /tmp/without
python docs/metal_rules/pipeline_benchmark.py --with test_structures/after --crystal /tmp/crystal
python docs/metal_rules/sensitivity.py --tree test_structures/after
python docs/metal_rules/extended_validation.py --tree /tmp/extended --run \
    --regression-tree test_structures/after                     # needs data/extended/expectations.json
python docs/metal_rules/build_docs.py [--tectonic PATH]
python docs/metal_rules/update_structure_references.py   # only after a change of the validation sets (network)
```

### Covalent-anchor rules PDF

`docs/covalent_rules/covalent_anchor_rules.pdf` documents every covalent-anchor rule with its sources;
its tables are generated from `hydra_workflow/services/covalent_anchors/` and from the validation
results, as for the metal-site rules. `validation.py` compares tree A with the output of commit
`ce29a87`, from before the step was added, on the same inputs and at the same pH, so its
differences also contain the other changes since `ce29a87`: `generated/neutron.json`,
`validation.json`, `formats.json`. `reference/ce29a87/` of `make_reference_trees.sh` is at pH 7.2,
so the comparator at pH 7.0 is its own tree, made from a clean export like the reference trees (the
first command below; `CE29` is any folder outside the checkout).
`sensitivity.py` re-runs the step on its stored inputs of tree A with one threshold changed at a
time, and `extended_validation.py` runs the workflow on the extended set (`data/extended/`, with
its expectations and selection) and on the literature test of rule L3: `generated/sensitivity.json`,
`extended.json`.

```bash
CE29=../hydra-ce29a87-ph7   # outside the checkout
mkdir -p $CE29/src && git archive ce29a87 | tar -x -C $CE29/src \
    && cp test_structures/run_workflow.sh $CE29/src/test_structures/ \
    && INPUTS=$PWD/test_structures/inputs HYDRA_CCD_PATH=$PWD/CCD/components-pub.sdf \
       PY=python $CE29/src/test_structures/run_workflow.sh $CE29/tree
HYDRA_CCD_PATH=... python docs/covalent_rules/validation.py --with test_structures/after \
    --without $CE29/tree
python docs/covalent_rules/sensitivity.py --tree test_structures/after
python docs/covalent_rules/extended_validation.py --tree /tmp/cov-extended --run \
    --regression-tree test_structures/after
python docs/covalent_rules/build_docs.py [--tectonic PATH] [--tex-only]
python docs/covalent_rules/update_structure_references.py   # only after a change of the validation sets (network)
```

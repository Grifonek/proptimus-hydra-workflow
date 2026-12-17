## The result structure

The result contains the hydrogens and formal charges HYDRA could assign, in the format of the input (PDB in,
PDB out; mmCIF in, mmCIF out). Some hydrogens may be missing and some charges unassigned; inspect the warnings.
The workflow attempts to preserve chain IDs, residue numbering, B-factors, occupancies and selected metadata; see [Input](Input#what-is-carried-into-the-result-and-what-is-not) for what is
carried over and what is not.

- **Formal charges**: in mmCIF in `_atom_site.pdbx_formal_charge`; in PDB in columns 79–80 of the `ATOM`/`HETATM`
  records (for example `N1+`, `O1-`).
- **Bonds**: in mmCIF the bonds of the hetero residues are in `_chem_comp_bond` and the links between residues in
  `_struct_conn`; in PDB the links are `LINK` records and the bonds of hetero residues and metal links are
  `CONECT` records.
- **Hydrogens** follow the residue's charge: a charged lysine has three hydrogens on NZ, a deprotonated aspartate
  none on its carboxylate, a neutral histidine one on the ring nitrogen HYDRA chose (HID or HIE). Hydrogens get the
  B-factor and occupancy of the heavy atom they are bound to.

With [Hydrogen optimisation](Settings#hydrogen-optimisation) on, the result has the optimised hydrogen positions
and is otherwise identical to the result without it.

## Charge sources

For every heavy atom HYDRA records **where its formal charge comes from**. In the web app, point at an atom in the
viewer: the label shows its formal charge and its charge source.

| Charge source | Meaning |
| --- | --- |
| MoleculeKit | protein residues: PROPKA pKa and pdb2pqr through MoleculeKit ([How it works](How-it-works#5-formal-charges-of-the-protein)) |
| Curated table | a ligand, cofactor or modified residue of the curated ligand table, in its state at the requested pH |
| CCD | the formal charges of the component in the Chemical Component Dictionary |
| Dimorphite-DL | the protonation state predicted by Dimorphite-DL at the requested pH |
| Empirical rule | changed by a metal-site rule ([How it works](How-it-works#7-metal-sites)) |
| Covalent rule | changed by a covalent-anchor rule ([How it works](How-it-works#6-covalent-anchors)) |
| Manual | changed by you in a manual charge edit |
| Unassigned | a hetero residue no source could charge; its atoms have charge 0 ([`ligand.unassigned`](Warnings#ligandunassigned)) |

Hydrogens have no charge source of their own. The sources are stored in `charge_sources.json` next to the result
file (one code per atom, in the order of the result file).

## The result page

![Result page of the web app](images/result-page.png)

The result page has:

- **Summary**: the link to the result, the source of the input, the pH and the total charge of the structure.
  **Calculation settings** shows the settings of the job, **Structure info** details of the loaded result structure.
- **Manual formal charge settings**: change the formal charges of selected atoms and recompute (see below), and
  **View history**, the results computed from this one.
- The **Mol\* viewer** with the result. **Color by formal charge** colours the charged atoms,
  **Highlight protein titratable atoms** marks the atoms whose protonation depends on pH, and pointing at an atom
  shows its formal charge and charge source.
- **Warnings**: residue-specific errors and selected warnings about atoms added or removed by PDBFixer and
  residues removed during alternate-location selection. **Show** can focus a residue that is present in the
  result; a removed residue cannot be displayed. Other events are in the run log; see [Warnings](Warnings).
- **Residues**: residue-level charge assignments, with total formal charge and assignment source where available.
  If any atom in a residue was manually changed, its residue-level source is Manual. The viewer’s atom-level
  source can differ within the residue.
- **Download Output**: the result archive, see [Downloaded files](#downloaded-files).

![Mol* viewer with the result](images/result-viewer.png)

### Changing a charge by hand

You can select atoms in the viewer, change their formal charges (or choose which ring nitrogen of a neutral
histidine carries the hydrogen) and recompute. HYDRA then adds the hydrogens again with your charges, as a new
result that you can compare with the original one. Formal charges must be whole numbers from −4 to +4. The
default selection limit is 1,000 atoms per edit and can be configured by the server. A histidine tautomer can be
changed only for a neutral histidine without a substituent on either ring nitrogen. See
[How it works](How-it-works#manual-charge-edits-recompute) for what is and is not repeated.

## Downloaded files

**Download Output** gives a ZIP archive with the result structure, `added_hydrogens.pdb` or `added_hydrogens.cif`.
With [Keep auxiliary files](Settings#keep-auxiliary-files) on, it also holds available files from the run under
`all_workflow_results/`:

| Path | Contents |
| --- | --- |
| `main_results/MAIN_RESULT.pdb` or `.cif` | the result (the same as `added_hydrogens.*`); with hydrogen optimisation, see below |
| `main_results/charge_sources.json` | the charge source of every atom of the result |
| `hydrogen_optimization/final/MAIN_RESULT_optimized.*` | the result, with hydrogen optimisation only |
| `analysis/run_log.json` | the run log, including warnings and errors not shown in the app; current events have codes |
| `analysis/benchmark.json` | the time each step took |
| `formal_charges/` | the formal charges, the histidine states (`histidine_tautomers.json`), the audits of the metal sites (`metal_sites.json`) and of the covalent links (`covalent_anchors.json`), MoleculeKit's prepared structures |
| `hydride/` | the source structure of the final hydrogenation (`protein_w_hs_on_ligands.cif`) and the files a recompute reads |
| `input_metadata/` | the data of the input kept for the result (numbering, B-factors, occupancies, records) |
| `altlocs/`, `fixed_structure/`, `normalized_input/` | intermediate structures: after the conformer choice, after PDBFixer, after the internal renumbering |

The files present depend on the run, its settings and workflow version; recomputes and older jobs may have a
different set. Public downloads scrub server paths and may translate residue numbering in the run log.

With hydrogen optimisation on, the result is `hydrogen_optimization/final/MAIN_RESULT_optimized.*` (with its own
`charge_sources.json` next to it); `main_results/MAIN_RESULT.*` is then the unfinished structure that went into the
optimisation, without formal charges, bonds and the input's metadata. `added_hydrogens.*` is always the finished
result.

### Reading the run log

`analysis/run_log.json` holds a list of events. Each warning and error has a `level` (`WARNING` or `ERROR`), a
`code` in current runs (look it up on the [Warnings](Warnings) page), a `message` and `data` with the details,
usually the residue (`chain_id`, `residue_name`, `residue_id`) and the atoms concerned. Look up a warning by its code: the
messages of one code can differ.

The settings are in the **Options** window of the web app's input form. Each setting there has an info button that
links to its section on this page.

![Options window of the web app](images/options.png)

| Setting | Default | Command line |
| --- | --- | --- |
| [PDBFixer preprocessing](#pdbfixer-preprocessing) | on | `--no-fix` turns it off |
| [pH](#ph) | 7.0 | `--ph` |
| [Hydrogen optimisation](#hydrogen-optimisation) | off | `--optimize-hydrogens` |
| [Keep auxiliary files](#keep-auxiliary-files) | off | `--keep-auxiliary-files` / `--delete-auxiliary-files` |
| [Restricted to this browser](#restricted-to-this-browser) | off | web app only |
| [Cutoff radius](#cutoff-radius) | 12 Å, fixed in the web app | `--cutoff-radius` |

The settings of a finished job are shown on its result page under **Calculation settings**.

![Calculation settings of a result](images/calculation-settings.png)

## PDBFixer preprocessing

**On** (default): before protonation, [PDBFixer](https://github.com/openmm/pdbfixer) adds the missing heavy atoms
of standard residues (for example the atoms of a side chain that is cut short in the deposited model, or a missing
terminal OXT) and removes duplicate atoms. HYDRA can then assign hydrogens and charges to complete residues.
Missing residues are not built. Each added atom is reported as
[`pdbfixer.atoms_added`](Warnings#pdbfixeratoms_added) and shown in the web app.

**Off**: PDBFixer does not add missing heavy atoms or remove duplicates. A residue with missing heavy atoms gets
hydrogens and charges for the atoms that are there, which can give unusual protonation states (for example a lysine without
NZ cannot be charged) and warnings from the hydrogen step.

Turn it off when missing atoms are missing on purpose. This does not guarantee an unchanged heavy-atom
structure: model and alternate-location selection can remove atoms or residues, and metal-site rules can flip
side chains. See [Input](Input) and [Limitations](Limitations#input-structure).

Command line: `--no-fix`. The command line option `--add-missing-heteroatoms` also lets PDBFixer add missing heavy
atoms of hetero residues from the CCD; the web app does not use it.

## pH

The pH (0–14, default 7.0) at which the protonation states are assigned: the pKa values of the protein from
PROPKA are compared with it, Dimorphite-DL predicts the ligand states at it, the curated ligand table gives the
state of its ligands at it, and the protonation of the termini follows it.

**Results are most reliable around pH 7.** The empirical rules and the histidine choice were developed and
validated at pH 7.0. Far from neutral pH, check the protonation states of the residues and ligands that matter to
you. See [Limitations](Limitations#ph).

Command line: `--ph`.

## Hydrogen optimisation

Shown as *Hydrogen optimization* in the web app.

**Off** (default): the hydrogens are placed by Hydride, with the polar hydrogens and water oriented into a
hydrogen-bond network (see [How it works](How-it-works#8-final-hydrogenation)).

**On**: afterwards, [PROPTIMUS RAPHAN](https://github.com/sb-ncbr/proptimus_raphan) optimises the positions of all
hydrogens (protein, ligands, water) with the GFN-FF force field. Heavy atoms, formal charges and bonds do not
change; the result differs from a run without the setting only in the hydrogen coordinates. It takes noticeably
longer, especially for large structures.

If the optimisation fails, the run still succeeds with the hydrogens of the run without optimisation, and the
warning [`hydrogen_optimisation.command_failed`](Warnings#hydrogen_optimisationcommand_failed) says so. Residues
whose optimisation did not converge are listed in
[`hydrogen_optimisation.hydrogens_not_optimised`](Warnings#hydrogen_optimisationhydrogens_not_optimised). A manual
charge edit of an optimised result recomputes the hydrogens and optimises them again, so it also takes longer.

Command line: `--optimize-hydrogens`, with `--hydrogen-optimisation-cpus N` for the number of worker processes (it
changes only the run time, not the result).

## Keep auxiliary files

**Off** (default): the downloaded archive holds only the result structure, `added_hydrogens.pdb` or
`added_hydrogens.cif`.

**On**: a completed job’s archive also holds the available run files under `all_workflow_results/`, including
intermediate structures and `analysis/run_log.json`. Original runs can include formal charge sources and audits
of metal sites and covalent links; recomputes contain the files produced or retained for that recompute. Older
jobs and precomputed examples may have a different set of files. The run log includes warnings the app does not
show. See [Results](Results#downloaded-files).

The setting does not change the result. Turn it on when you want to inspect the run or read all its warnings.

Command line: the command line keeps every file by default (`--keep-auxiliary-files`); `--delete-auxiliary-files`
deletes the intermediate files that a later recompute does not need.

## Restricted to this browser

**Off** (default): anyone with the link to the result page can open the results.

**On**: access requires the submitting browser’s access cookie; the link alone is not enough. A manual edit of a
restricted result creates another restricted job with its own cookie. Access expires after seven days by default
(the server can configure this period). Clearing the cookie or using another browser prevents access; the link
alone cannot restore it. Download results you need before access expires. An unrestricted result is accessible
to anyone with its link, so treat that link as private.

This is a setting of the web app; it does not exist on the command line and does not change the result.

## Cutoff radius

The protein charge step prepares large structures in chunks of whole chains (see
[How it works](How-it-works#5-formal-charges-of-the-protein)). Each chunk is prepared together with the residues of
other chains that have an atom within the cutoff radius of the chunk, so that residues at chain interfaces see
their neighbours. A structure that fits in one chunk is prepared as a whole and the radius has no effect.

The web app always uses 12 Å. On the command line it is `--cutoff-radius`.

## Command line only

`--validate-mmcif` (fail an mmCIF run if the result has mmCIF errors the input does not have),
`--add-missing-heteroatoms` and `--hydrogen-optimisation-cpus` are described in the
[README](https://github.com/Grifonek/proptimus-hydra-workflow#hydra-workflow-run).

## Which pH should I use?

The pH of the conditions you want to model; 7.0 if you are not sure. Results are most reliable around pH 7; see
[Limitations](Limitations#ph).

## My structure has several models. Which one is used?

Model 1 only; see [Input](Input#only-model-1-is-used). Save another model as a separate file to protonate it.

## A residue or a water is missing from the result.

It probably existed only in an alternate location that was not chosen, or was an unlabelled alternative that
clashed with the chosen conformer. Look for [`altloc.residue_removed`](Warnings#altlocresidue_removed) and
[`altloc.unlabelled_alternative_removed`](Warnings#altlocunlabelled_alternative_removed) in the warnings; see
[Input](Input#one-conformer-per-residue-alternate-locations).

## The result has atoms that are not in my input.

Besides the hydrogens, PDBFixer adds missing heavy atoms of standard residues; each is reported as
[`pdbfixer.atoms_added`](Warnings#pdbfixeratoms_added). Turn off
[PDBFixer preprocessing](Settings#pdbfixer-preprocessing) to prevent these additions. Other steps can still
remove alternate locations or flip side chains; see [Limitations](Limitations#input-structure).

## A ligand has charge 0 or no hydrogens.

See the `ligand.*` entries of the [Warnings](Warnings#ligands), in particular
[`ligand.unassigned`](Warnings#ligandunassigned) and [`ligand.no_bond_information`](Warnings#ligandno_bond_information).
You can set the charges by hand in the web app.

## I disagree with a protonation state.

Change the formal charge in the web app and recompute; HYDRA adds the hydrogens again with your charges. For a
neutral histidine you can also choose which ring nitrogen carries the hydrogen. If HYDRA is clearly wrong for a
common case, please report it.

## Where are all the warnings?

The app lists residue-specific errors and selected warnings about changed or removed atoms and residues. For a
completed run, turn on [Keep auxiliary files](Settings#keep-auxiliary-files) before submitting and open
`all_workflow_results/analysis/run_log.json` in the downloaded archive. Current coded events can be looked up on
the [Warnings](Warnings) page; older logs may contain warnings without codes. A failed web job cannot download
the result archive: use the displayed failure detail and contact the operator or report the problem. A local CLI
run can be inspected in its output directory.

## Does hydrogen optimisation change the charges?

No. It moves only hydrogens; atoms, charges and bonds stay the same. See
[Settings](Settings#hydrogen-optimisation).

## Can I run HYDRA on my own computer?

Yes. The workflow is a Python package with a command line; the
[README](https://github.com/Grifonek/proptimus-hydra-workflow#readme) describes the installation and every option.

## How do I report a bug?

Open an issue on the [GitHub issues page](https://github.com/Grifonek/proptimus-hydra-workflow/issues). Include:

- the PDB ID or UniProt accession, or the input file,
- the settings (pH, PDBFixer, hydrogen optimisation),
- the link to the result, if it is not restricted to your browser,
- the warning code or the residue that looks wrong, and what you expected.

**PROPTIMUS HYDRA** adds hydrogen atoms and formal charges to a protein structure. You give it a structure from
the PDB, from AlphaFold DB or your own PDB/mmCIF file, choose a pH, and get a structure with hydrogens
and formal charges assigned where the workflow can determine them. Some atoms may lack hydrogens or have
unassigned charges; inspect the warnings and check the sites important to your work. Ligands, cofactors, metal
sites, covalently bound groups and water are handled, not only the standard amino acids.

The web app runs the HYDRA workflow described in this wiki. The workflow can also be run on your own computer from
the command line; see the [README](https://github.com/Grifonek/proptimus-hydra-workflow#readme) for installation,
the command line options and the result manifest.

![Result of 2PWS in the web app](images/result-viewer.png)

## What HYDRA does, in short

1. **Reads the input** and keeps one model and one conformer of every residue ([Input](Input)).
2. **Repairs missing heavy atoms** of residues with PDBFixer, unless you turn it off ([Settings](Settings#pdbfixer-preprocessing)).
3. **Assigns formal charges**: to ligands from curated tables, the Chemical Component Dictionary (CCD) and
   Dimorphite-DL; to the protein from PROPKA pKa values through MoleculeKit; then empirical rules adjust groups
   that bind metals or are covalently bound to a hetero residue ([How it works](How-it-works)).
4. **Adds the hydrogens** with Hydride so that they agree with the charges, and orients the polar hydrogens and
   water to form a good hydrogen-bond network.
5. Optionally **optimises the hydrogen positions** with PROPTIMUS RAPHAN (GFN-FF) ([Settings](Settings#hydrogen-optimisation)).
6. **Writes the result** in the format of the input, with the input's numbering, B-factors, occupancies and
   metadata restored ([Results](Results)).

The run log records the workflow’s decisions and warnings. Current coded events are described on the
[Warnings](Warnings) page, sometimes under a shared step-failure entry. Older logs may have warnings without
codes. The web app shows residue-specific errors and selected warnings next to the structure.

## Pages

| Page | Contents |
| --- | --- |
| [Input](Input) | accepted inputs, which model and conformer are used, what is not carried into the result |
| [How it works](How-it-works) | the steps of the workflow and the tools behind them |
| [Settings](Settings) | every option of the web app and what it changes |
| [Warnings](Warnings) | coded warnings and errors: what they mean, their effect and what to do |
| [Results](Results) | the result file, the charge sources, the viewer and the downloaded files |
| [Limitations](Limitations) | where the results are reliable and where to be careful (pH, unusual chemistry) |
| [FAQ](FAQ) | common questions and how to report a bug |

## Before you rely on a result

- Results are most reliable **around pH 7**; see [Limitations](Limitations#ph).
- Look at the warnings of your run. A warning does not mean the result is wrong, but it marks the places where
  HYDRA had to choose, guess or leave something out.
- Check the formal charges of the residues that matter for your work. In the web app you can change a charge by
  hand; HYDRA then recomputes the hydrogens of the structure with the new charges.

## Bug reports

Please report problems and wrong results on the
[GitHub issues page](https://github.com/Grifonek/proptimus-hydra-workflow/issues). Include the PDB ID or the input
file, the settings, and the warning or the residue that looks wrong.

HYDRA is developed at CEITEC and the National Centre for Biomolecular Research (NCBR), Masaryk University, Brno.

# Hetero residues are not completed by default; one pinned CCD

f8625f2 stops PDBFixer from rebuilding missing heavy atoms of hetero residues (it had put back the
leaving Cl of 6Y7A in the PDB path only) and adds `--add-missing-heteroatoms` /
`--add_missing_heteroatoms` to turn it back on, with templates downloaded from the RCSB at runtime.
Develop (#26) had instead completed hetero residues by default from the pinned CCD, offline. We keep
f8625f2's behaviour (off by default, a warning for each incomplete hetero residue, the switch turns
completion on for PDB and mmCIF alike) but complete through develop's offline pinned-CCD route, so
workers need no network and the result depends only on pinned inputs.

For the same reason, the code from f8625f2 that reads biotite's bundled CCD (`radicals.py`,
`_component_heavy_atoms`, `covalent_anchors`) reads the pinned `HYDRA_CCD_PATH` instead. Differences
this causes against the reference run are intended changes.

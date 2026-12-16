# HYDRA workflow

The scientific pipeline that adds hydrogens and assigns formal charges to PDB and mmCIF structures.

## Language

### Chemistry

**Declared covalent link**:
A covalent bond between two residues that the input file states (mmCIF `_struct_conn` covale rows, PDB `LINK`/`LINKR`), as opposed to one inferred from geometry.
_Avoid_: struct_conn bond, LINK record (as a name for the concept)

**Covalent anchor**:
A covalent link between a canonical amino acid and a hetero residue, whose formal charges are set by an empirical covalent-anchor rule.
_Avoid_: covalent ligand, crosslink

**Charge source**:
The tool or data that assigned an atom's formal charge (MoleculeKit, curated table, CCD, Dimorphite, manual, empirical rule, cofactor table, unassigned, covalent rule). It is shown to the user and never changes a result.
_Avoid_: charge origin, charge label

### Pipeline

**Ligand hydrogenation**:
The first Hydride pass, which adds hydrogens to hetero residues only, before the protein's formal charges are assigned.
_Avoid_: first hydride step, ligand step

**Source structure**:
The structure after ligand hydrogenation: the formal charges index its atoms, and the final hydrogenation (also of a recompute) reads it.
_Avoid_: full protein, prepared structure

**Final hydrogenation**:
The second Hydride pass, which adds all hydrogens to the source structure with its formal charges and produces the result.
_Avoid_: second hydride step

**Hydrogen optimisation**:
The optional last step that moves only the hydrogen positions of the final hydrogenation's whole system (protein, ligands, water), using PROPTIMUS RAPHAN; atoms, charges, bonds and heavy-atom positions stay as the result had them.
_Avoid_: H-bond optimisation (that is the protonation-time hydrogen-bond network optimisation, a different step), post-workflow optimisation

**Auxiliary file**:
An intermediate file of a run that `--delete-auxiliary-files` removes; nothing the web app shows or a recompute reads is auxiliary.
_Avoid_: temp file, intermediate (alone)

### Verification

**Baseline**:
The accepted output of the test set (`test_structures/baseline/`); only the user replaces it.
_Avoid_: reference (alone), golden output

**Reference run**:
The output of the supervisor's commit f8625f2 on the test set, compared with ce29a87's output to show which results that commit changes on purpose.
_Avoid_: his run, branch output

**Port run**:
The output of the port of f8625f2 onto develop on the test set.

**Intended change**:
A difference between the port run and the baseline that the reference run also shows, or that is on the list of decided exceptions.

**Unverified by reference**:
A difference between the port run and the baseline in an entry on which ce29a87 or f8625f2 failed, so the reference run cannot explain it; the user decides it by hand, it is never an intended change.

**Regression**:
A difference between the port run and the baseline that is not an intended change.
_Avoid_: diff (alone), breakage

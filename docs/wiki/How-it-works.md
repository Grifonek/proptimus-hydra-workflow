This page follows a structure through the HYDRA workflow, step by step. The names of the steps match the step
names in the run log (`analysis/run_log.json`) and in the step timings (`analysis/benchmark.json`).

```mermaid
flowchart TD
    A[Input structure<br>PDB or mmCIF] --> B[Read the input<br>model 1, one conformer]
    B --> C{PDBFixer<br>preprocessing?}
    C -- on --> D[PDBFixer:<br>add missing heavy atoms]
    C -- off --> E
    D --> E[Internal residue numbering]
    E --> F[Ligands: formal charges<br>curated table,<br>CCD + Dimorphite-DL]
    F --> G[Ligand hydrogenation<br>Hydride, ligands only]
    G --> H[Protein: formal charges<br>PROPKA + pdb2pqr via MoleculeKit]
    H --> I[Covalent-anchor rules]
    I --> J[Metal-site rules]
    J --> K[Final hydrogenation<br>Hydride, whole structure,<br>polar H network, water]
    K --> L{Hydrogen<br>optimisation?}
    L -- on --> M[PROPTIMUS RAPHAN<br>GFN-FF, hydrogens only]
    L -- off --> N
    M --> N[Write the result<br>input numbering and metadata restored]
    N --> O[Result + charge sources + run log]
```

## 1. Reading the input

`detect_input_format`, `normalize_input`, `select_conformers`, `capture_input_metadata`

HYDRA reads the PDB or mmCIF file, keeps **model 1** and chooses **one conformer** of every residue with alternate
locations (see [Input](Input#one-conformer-per-residue-alternate-locations) for the rules). Before anything is
changed, it records what the result must keep from the input: the original chain IDs and residue numbering, the
B-factors, occupancies and anisotropic data, the unit cell, the declared covalent links and disulfide bonds and,
for mmCIF, the entry's metadata categories. From here on the structure is handled as mmCIF internally, whatever
the input format.

## 2. Repairing missing atoms (PDBFixer)

`fix_structure` (only with [PDBFixer preprocessing](Settings#pdbfixer-preprocessing))

Completing residues helps HYDRA assign hydrogens and charges accurately. [PDBFixer](https://github.com/openmm/pdbfixer)
adds the **missing heavy atoms** of standard residues (for example a lysine side chain cut after CB, or the
terminal OXT) and removes duplicate atoms. Missing residues (gaps in the chain) are not built. Other workflow
steps can remove alternate locations or flip side chains at metal sites. Every added atom is reported as
[`pdbfixer.atoms_added`](Warnings#pdbfixeratoms_added)
and shown in the web app.

The residues are then renumbered internally (`normalize_residue_ids`), so that every residue has a unique key;
the original numbering is restored in the result.

## 3. Formal charges of ligands

`extract_ligands`, `assign_formal_charges_to_ligands`

Every hetero residue that is not water (ligands, cofactors, ions, modified residues) gets formal charges from the
first source that knows it:

1. **Curated ligand table**: hand-checked protonation states of frequent ligands, cofactors (for example FAD,
   NAD⁺/NADH, heme as Fe(II), iron–sulfur clusters, PLP) and modified residues, each state with its literature
   source. The states of a ligand cover the whole pH range 0–14; the one whose range `[lower, upper)` contains the
   requested pH is used. Table charges on an atom bonded to another residue (for example the N⁺ of a modified
   amino acid in a peptide bond) are set to 0, unless the bond is to a metal.
2. **CCD + Dimorphite-DL**: the component is taken from the wwPDB Chemical Component Dictionary (CCD), its
   protonation state at the requested pH is predicted by [Dimorphite-DL](https://github.com/durrantlab/dimorphite_dl)
   and mapped back onto the atoms of the structure.

A residue none of them can handle keeps charge 0 and is reported
([`ligand.unassigned`](Warnings#ligandunassigned)). The phosphates of nucleotides are charged by their own rule.

## 4. Hydrogens on the ligands

`add_hs_to_ligands_only_with_hydride`

[Hydride](https://github.com/biotite-dev/hydride) adds hydrogens to the hetero residues only, consistently with the
charges from step 3. The hydrogens of the input are removed first: HYDRA attempts to place the hydrogens itself;
some can be missing if Hydride cannot handle an atom. The structure after this step is the **source structure**: every later step, and every manual charge edit in the web app, works
on its atoms.

## 5. Formal charges of the protein

`assign_formal_charges_to_protein`

The protein's protonation states come from [MoleculeKit](https://github.com/Acellera/moleculekit)'s
`systemPrepare`, which computes the pKa values of the titratable groups with
[PROPKA](https://github.com/jensengroup/propka) and assigns the states at the requested pH with
[pdb2pqr](https://github.com/Electrostatics/pdb2pqr). The ligands, with their hydrogens from step 4, are part of
the system, so they affect the pKa values around them.

HYDRA runs MoleculeKit with its own settings: no debumping (no atoms are moved to resolve clashes), pdb2pqr's
hydrogen-bond optimisation only for the histidine step below, the termini protonated for the requested pH, and
the force-field charges kept.

**Histidines.** A histidine is charged (HIP) where PROPKA's pKa is at or above the pH. For a neutral histidine,
HYDRA decides which ring nitrogen carries the hydrogen (HID or HIE) from the surrounding heavy atoms: a ring
nitrogen facing an acceptor (a backbone O, a carboxylate O, …) gets the hydrogen. A histidine next to a metal is
decided by the metal-site rules in step 7. HYDRA's histidine choice was validated against neutron structures,
where the hydrogen (deuterium) positions are observed.

**Large structures** are prepared in chunks of whole chains. Each chunk is prepared together with the residues of
other chains within the [cutoff radius](Settings#cutoff-radius) (12 Å), so that every residue sees its
environment, and the states of each residue are taken from the chunk it belongs to.

## 6. Covalent anchors

`assign_formal_charges_to_covalent_anchors`

Where a protein residue is covalently bound to a hetero residue (for example a lysine bound to PLP, a cysteine
bound to a heme or an inhibitor), the charges that the protein step and the ligand step gave each side separately
no longer fit the bond. Empirical **covalent-anchor rules** decide the charges of the anchored protein group and
of the partner atoms. The atoms changed by a rule have the charge source *Covalent rule*. The rules are described
in the [covalent-anchor rule document](https://github.com/Grifonek/proptimus-hydra-workflow/blob/main/docs/covalent_rules/covalent_anchor_rules.pdf).

## 7. Metal sites

`assign_formal_charges_to_metal_sites`

Groups that bind a metal ion (histidine, cysteine, aspartate, glutamate, water, ligand atoms, …) are often
deprotonated or protonated differently than PROPKA predicts. Empirical **metal-site rules** set the charges of the
metal-binding groups, choose which histidine nitrogen binds the metal, and may flip a side chain (for example
exchange the two ring positions of a histidine, or the O and N of an asparagine) when the flipped orientation
binds the metal better. Ions with low occupancy are not treated as metal centres, and in crystal structures the
symmetry copies of the metals are taken into account. The atoms changed by a rule have the charge source
*Empirical rule*. The rules are described in the
[metal-site rule document](https://github.com/Grifonek/proptimus-hydra-workflow/blob/main/docs/metal_rules/metal_protonation_rules.pdf).

## 8. Final hydrogenation

`add_hs_with_hydride`

Hydride attempts to add hydrogens to the source structure consistently with the final formal charges: a deprotonated
aspartate gets no hydrogen on its carboxylate, a charged lysine gets three on NZ, and so on. Then the **polar
hydrogens** are arranged into a hydrogen-bond network:

- the orientations of the OH and SH hydrogens (Ser, Thr, Tyr, Cys, protonated Asp/Glu, the C-terminus) and of the
  water molecules are taken from pdb2pqr's hydrogen-bond optimisation;
- the hydrogens of groups bound to a metal are turned away from the metal;
- the polar hydrogens that still clash are relaxed, and every water is turned to its best orientation against its
  neighbours.

Only hydrogens move in this step. Short contacts that remain are reported
([`hydrogens.short_hh_contacts`](Warnings#hydrogensshort_hh_contacts),
[`hydrogens.short_heavy_contacts`](Warnings#hydrogensshort_heavy_contacts)).

## 9. Hydrogen optimisation (optional)

`optimise_hydrogens` (only with [Hydrogen optimisation](Settings#hydrogen-optimisation))

[PROPTIMUS RAPHAN](https://github.com/sb-ncbr/proptimus_raphan) optimises the positions of all hydrogens of the
system (protein, ligands, water) with the GFN-FF force field, residue by residue, with the formal charges of the
final hydrogenation. Heavy atoms, charges and bonds are not changed; only the new hydrogen coordinates are copied
into the structure. If RAPHAN fails, or its output cannot be matched safely to the structure, the structure keeps
the hydrogens of step 8 and the run log says so
([`hydrogen_optimisation.command_failed`](Warnings#hydrogen_optimisationcommand_failed)); the run still succeeds.
Residues whose optimisation did not converge are listed in
[`hydrogen_optimisation.hydrogens_not_optimised`](Warnings#hydrogen_optimisationhydrogens_not_optimised).

## 10. Writing the result

`finalize_output`

The result is written in the format of the input. HYDRA writes the assigned formal charges, restores the
original chain IDs and residue numbering, the B-factors, occupancies and anisotropic data, the unit cell, the
declared covalent links and, for mmCIF, the metadata categories, and writes the bonds of the hetero residues and
the links. Coordinates and the set of atoms are not changed in this step. See [Results](Results).

## Manual charge edits (recompute)

In the web app you can change the formal charge of an atom, or choose the protonated ring nitrogen of a histidine,
and recompute. HYDRA repeats the final hydrogenation (step 8) and writes the result (step 10) from the source
structure of the original run, with your charges. The changed atoms get the charge source *Manual*.
The other charge-assignment steps are not repeated: the charges you did not change stay as they were. If the
parent job used hydrogen optimisation, step 9 runs again on the recomputed structure; otherwise it is skipped.
The optimisation can fall back to the unoptimised hydrogen positions if it fails.

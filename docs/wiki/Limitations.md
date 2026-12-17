HYDRA assigns protonation states and formal charges from predictions (PROPKA, Dimorphite-DL), curated tables and
empirical rules. They are good defaults, not measurements. This page lists where to be careful.

## pH

**Results are most reliable around pH 7.**

- The metal-site rules, the covalent-anchor rules and HYDRA's choice of the histidine tautomers were developed and
  validated at pH 7.0, and the regression tests of the workflow run at pH 7.0.
- The curated ligand table gives a state for every pH from 0 to 14, from the pKa values of its sources; a ligand
  whose pKa lies close to the chosen pH is the least certain.
- The protein states follow PROPKA's pKa values at any pH, but residues whose pKa is close to the chosen pH are the
  least certain at every pH.

Far from neutral pH, check the protonation states of the residues and ligands that matter to you, and change them
by hand where you know better.

## Size of the structure

The server defaults are **250,000 atoms** and **50 MiB** per file or downloaded structure; deployments can
configure these limits. The web form also limits uploads to 50 MiB. Structures exceeding the applicable limit are
rejected before the run starts. These limits apply to the web app: the workflow run on your own computer
has no size limit (see [Can I run HYDRA on my own computer?](FAQ#can-i-run-hydra-on-my-own-computer)). Large
structures take longer, most of all with [Hydrogen optimisation](Settings#hydrogen-optimisation) on.

## Input structure

- **Only model 1** of a multi-model file is used, and **one conformer** of residues with alternate locations; see
  [Input](Input). The other models and conformers are not in the result.
- **Missing residues are not built.** PDBFixer adds missing heavy atoms of standard residues only (and only with
  [PDBFixer preprocessing](Settings#pdbfixer-preprocessing) on).
- **Heavy atoms are not moved** to resolve clashes or to improve the geometry. The only exceptions are the atoms
  added by PDBFixer and side-chain flips at metal sites (a histidine ring or an Asn/Gln amide turned by 180°, see
  [How it works](How-it-works#7-metal-sites)).
- **Predicted structures** (AlphaFold DB) are protonated like experimental ones. Regions with low confidence can
  have unrealistic contacts and therefore unusual protonation states.
- **Large structures**: the PDB format limits residue numbers to 4 digits and chain IDs to one character. Use
  mmCIF for large structures. The protein charge step processes very large structures in chunks of whole chains;
  a single chain that is too large for one chunk fails the run.

## Ligands and unusual chemistry

- A hetero residue is recognised by its code in the **Chemical Component Dictionary** (CCD). Residues that are not
  in the CCD, and `UNL`/`UNX`, cannot get reliable hydrogens and charges; they are reported in the run log.
- **Ligands without bond information** get no hydrogens.
- **Metal oxidation states** are not in the CCD code. HYDRA uses the common state (for example heme iron is taken
  as Fe(II)); check sites where the oxidation state matters, such as heme in Fe(III) or Fe(IV) forms.
- **Unusual covalent chemistry** between protein and ligands is covered by the covalent-anchor rules for the common
  cases. Links the rules do not cover keep the charges of the protein and ligand steps.
- Dimorphite-DL predicts **one protonation state** per ligand at the requested pH; tautomers and charge states
  with similar populations are not distinguished.

## Hydrogen positions

- Hydrogens are placed by Hydride and the polar hydrogens and water are oriented into a hydrogen-bond network,
  but without [Hydrogen optimisation](Settings#hydrogen-optimisation) their positions are not energy-minimised.
- Short hydrogen contacts that remain are reported in the run log, not hidden.

## What HYDRA does not do

HYDRA does not optimise heavy atoms, add missing loops, predict binding sites, compute partial charges for a force
field, or prepare a system for molecular dynamics (no solvent box, no counter-ions). Its result is a protonated
structure with formal charges, meant as a starting point for such work.

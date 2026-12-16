HYDRA assigns protonation states and formal charges from predictions (PROPKA, Dimorphite-DL), curated tables and
empirical rules. They are good defaults, not measurements. This page lists where to be careful.

## pH

**Results are most reliable around pH 7.**

- The metal-site rules, the covalent-anchor rules and HYDRA's choice of the histidine tautomers were developed and
  validated at pH 7.0, and the regression tests of the workflow run at pH 7.0.
- The cofactor table (FAD, NAD, heme, iron–sulfur clusters, …) describes the states at neutral pH. Outside pH
  6.0–8.5 it is still applied, and every such cofactor gets a warning
  ([`ligand.charge_assignment_note`](Warnings#ligandcharge_assignment_note)).
- Entries of the curated ligand table are used only within their own pH ranges; outside them the ligand falls back
  to the CCD and Dimorphite-DL.
- The protein states follow PROPKA's pKa values at any pH, but residues whose pKa is close to the chosen pH are the
  least certain at every pH.

Far from neutral pH, check the protonation states of the residues and ligands that matter to you, and change them
by hand where you know better.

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
- A manual charge edit recomputes the hydrogens without hydrogen optimisation.

## What HYDRA does not do

HYDRA does not optimise heavy atoms, add missing loops, predict binding sites, compute partial charges for a force
field, or prepare a system for molecular dynamics (no solvent box, no counter-ions). Its result is a protonated
structure with formal charges, meant as a starting point for such work.

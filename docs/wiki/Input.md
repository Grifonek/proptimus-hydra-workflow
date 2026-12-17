## Accepted inputs

The web app accepts:

- a **PDB ID** (for example `1H2O`), downloaded from RCSB PDB,
- a **UniProt accession** (for example `P69905`), whose predicted structure is downloaded from AlphaFold DB,
- your own **file** in PDB (`.pdb`) or PDBx/mmCIF (`.cif`) format.

The default server limits are 50 MiB and 250,000 atoms; deployments can configure their limits. The web form
also limits uploads to 50 MiB. See [Limitations](Limitations#size-of-the-structure).

Structures entered by ID are downloaded in mmCIF format. A file you upload keeps its format: a PDB file gives a PDB
result, an mmCIF file an mmCIF result. If you have the choice, use mmCIF: it describes chains, entities, bonds
and large structures without the limits of the PDB format (for example residue numbers above 9999 or more than 62
chains).

![Input box of the web app](images/input.png)

## Only model 1 is used

A file can hold several **models** of the same structure, as most NMR structures do. HYDRA works with **model 1
only**. The other models are not protonated and are not in the result. The run log then has the warning
[`input.multiple_models`](Warnings#inputmultiple_models), which says how many models were dropped.

To protonate another model, save it as a separate file (as model 1) and upload that file.

## One conformer per residue (alternate locations)

Crystal structures often give a residue, a water or a ligand in two or more **alternate locations** (altlocs,
labelled A, B, …) with partial occupancies. Protonation needs one structure, so HYDRA keeps **one conformer**.
HYDRA makes this choice itself, before PDBFixer or any other tool sees the structure:

- Residues whose alternate locations come close to each other (closer than 2.2 Å between atoms of different
  letters) form a group, and one letter is chosen for the whole group, so the chosen conformers of neighbouring
  residues fit together.
- The letter with the **highest occupancy** over the group wins. On a tie, the letter whose atoms clash less with
  the surrounding atoms wins, then the alphabetically first letter.
- At a **microheterogeneous** position, where different letters are different residue types, choosing the letter
  chooses the residue type.
- **Unlabelled alternatives**: waters, ions and ligands with occupancy below 1 that clash with the kept structure
  are removed, as are two half-occupied positions of one ion (the lower occupancy one goes) and waters that
  belong to a conformer that was not chosen.

Every atom of a conformer that was not chosen is removed. The alternate location labels are not written to the
result; the kept atoms keep their input occupancies. A residue that exists only in a conformer that was not
chosen disappears from the result ([`altloc.residue_removed`](Warnings#altlocresidue_removed)); an unlabelled
alternative that was removed is reported as
[`altloc.unlabelled_alternative_removed`](Warnings#altlocunlabelled_alternative_removed). Both are shown in the web
app.

If you need another conformer, edit the file so that it holds only that conformer (or give it the highest
occupancy) and upload it again.

## What is carried into the result, and what is not

The result is the input structure with hydrogens and formal charges added. HYDRA restores the following from the
input:

| Kept | Notes |
| --- | --- |
| Chain IDs, residue numbers, insertion codes, residue and atom names | the original numbering, also for residues HYDRA renumbered internally |
| B-factors, occupancies | heavy atoms keep their input values; a hydrogen gets the values of the heavy atom it is bound to; heavy atoms added by PDBFixer get B-factor 0 and occupancy 0 (the wwPDB convention for atoms that were not observed) |
| Anisotropic displacement parameters | `ANISOU` records, `_atom_site_anisotrop` |
| Unit cell | PDB `CRYST1` and `SCALE1`–`SCALE3`; mmCIF `_cell`, `_symmetry` |
| Covalent links | PDB `LINK` records and mmCIF `_struct_conn` rows whose atoms are still in the structure |
| mmCIF entry metadata | `_entry`, `_struct`, `_atom_sites`, `_entity`, `_entity_poly`, `_entity_poly_seq`, `_struct_asym`, `_chem_comp`, `_atom_type`, and the residue schemes (`_pdbx_poly_seq_scheme`, `_pdbx_nonpoly_scheme`, `_pdbx_branch_scheme`), brought in line with the result |

Not in the result:

- **models other than model 1**, and **conformers that were not chosen** (see above), with their alternate
  location labels;
- **hydrogen and deuterium atoms of the input**: HYDRA removes them and attempts to place hydrogens itself, consistently
  with the formal charges it assigns;
- **PDB header records** (`HEADER`, `TITLE`, `COMPND`, `SOURCE`, `REMARK`, `SEQRES`, `HET`, `HETNAM`, `FORMUL`,
  `HELIX`, `SHEET`, `SSBOND` and the like). Disulfide bonds declared by `SSBOND` are used during the run (their
  sulfur atoms get no hydrogen) but the records are not written;
- **other mmCIF categories**, for example the experimental and refinement data, secondary structure, assemblies,
  citations and validation data;
- residues and atoms that HYDRA removed or could not handle; each of them has a warning in the run log.

Keep your original file: the result is meant for work that needs hydrogens and charges, not as a replacement of
the deposited entry.

## Ligands and unusual residues

Ligands, cofactors, modified residues and other hetero residues are recognised by their three-letter code in the
wwPDB [Chemical Component Dictionary](https://www.wwpdb.org/data/ccd) (CCD). A residue whose code is not in the
CCD, or `UNL`/`UNX` (unknown ligand or atom), cannot get reliable hydrogens and charges; see
[Limitations](Limitations#ligands-and-unusual-chemistry) and the `ligand.*` entries on the [Warnings](Warnings)
page.

## Missing atoms

With [PDBFixer preprocessing](Settings#pdbfixer-preprocessing) on (the default), missing heavy atoms of standard
residues are added, so that hydrogens and charges can be assigned to complete residues. Missing residues (gaps in
the chain) are **not** built. Missing atoms of hetero residues are reported but added only when the command line
option `--add-missing-heteroatoms` is used.

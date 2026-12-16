Every warning and error that HYDRA logs has a **code**, for example `pdbfixer.atoms_added`. This page has one
entry per code (the internal errors of one part of the workflow share one entry). The codes never change, so the
links to this page stay valid; the messages of one code can differ in their details.

**Where to see the warnings.** The web app lists the errors and the warnings about residues that were changed or
removed (codes marked *Shown in the web app* below) in the **Warnings** list of the result page, where **Show**
zooms the viewer to the residue. Every other warning is only in the run log: turn on
[Keep auxiliary files](Settings#keep-auxiliary-files) and open `all_workflow_results/analysis/run_log.json` in the
downloaded archive. See [Reading the run log](Results#reading-the-run-log).

**Warning or error.** A *warning* marks a place where HYDRA had to choose, guess or leave something out; the run
goes on and the result is complete apart from what the warning says. An *error* means a step failed: the run either
stops (the job fails, there is no result) or goes on without that step, as each entry says.

**Each entry says**: what the message means, why it happens, the effect on the result, and what you can do.

| Section | Part of the workflow |
| --- | --- |
| [Run failures](#run-failures) | the run as a whole |
| [Input](#input) | reading the input file |
| [Alternate locations](#alternate-locations) | the choice of one conformer |
| [PDBFixer](#pdbfixer) | repair of missing atoms |
| [Structure files and numbering](#structure-files-and-numbering) | intermediate files, residue numbering |
| [Protein charges](#protein-charges) | formal charges of the protein |
| [Ligands](#ligands) | formal charges and hydrogens of ligands, cofactors and nucleotides |
| [Metal sites](#metal-sites) | metal-site rules |
| [Covalent anchors and links](#covalent-anchors-and-links) | covalent-anchor rules, links between protein and hetero residues |
| [Inter-residue bonds](#inter-residue-bonds) | disulfides and other bonds between residues |
| [Hydrogens](#hydrogens) | adding and placing the hydrogens, water |
| [Hydrogen optimisation](#hydrogen-optimisation) | the optional optimisation with PROPTIMUS RAPHAN |
| [Result file](#result-file) | writing the result |

## Run failures

### pipeline.failed

**Level:** error. The web app shows the job as failed.

Example: `Pipeline failed` (the run log adds the exception type and message, e.g. `RuntimeError: Input file should be a .pdb, .cif or .mmcif file!`)

**What it means.** The run stopped and produced no result structure. The job is marked as failed.

**Why it happens.** One of the steps raised an error that HYDRA cannot recover from. In most cases a more specific ERROR entry with its own code is logged just before this one and names the step (for example [pdbfixer.failed](#pdbfixer-step-failures) or [input.data_blocks_ambiguous](#inputdata_blocks_ambiguous)).

**Effect on the result.** There is no result. The run log (run_log.json) is still written.

**What you can do.** Read the preceding ERROR entry and follow its advice. If it concerns PDBFixer, run again with PDBFixer preprocessing switched off ([Settings](Settings)). If the input is valid and the error persists, report a bug on the GitHub issues page and attach the input file.

### recompute.failed

**Level:** error. The web app shows the job as failed.

Example: `Selective hydrogenation failed` (the run log adds the exception type and message)

**What it means.** A manual edit (changed formal charges or histidine tautomers, after which HYDRA recomputes the hydrogens) failed. The job of this edit is marked as failed.

**Why it happens.** One of the steps of the recomputation raised an error, for example while adding hydrogens with the edited charges or while writing the result file.

**Effect on the result.** The edit produces no new structure. The job it was made from and its result are not changed.

**What you can do.** Check that the edited charges are chemically possible for the selected atoms and try the edit again with other values. If a reasonable edit fails, report a bug on the GitHub issues page with the input file and the edit.

## Input

### input.unsupported_suffix

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

Example: `Unsupported input file suffix` (data: `"suffix": ".ent"`)

**What it means.** HYDRA did not recognise the file type of the input from its file name.

**Why it happens.** The file name does not end in `.pdb`, `.cif` or `.mmcif` (upper or lower case). HYDRA decides between PDB and mmCIF from this suffix only.

**Effect on the result.** The run fails ([pipeline.failed](#pipelinefailed)).

**What you can do.** Rename the file so that its suffix matches its format (`.pdb` for PDB, `.cif` or `.mmcif` for mmCIF) and upload it again. See [Input](Input).

### input.data_blocks_ambiguous

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

Example: `Input CIF has several data blocks and not exactly one with atom_site` (data: `"data_blocks": ["1ABC", "1ABC_sf"], "atom_site_blocks": []`)

**What it means.** The mmCIF file contains more than one data block, and HYDRA cannot tell which one holds the structure.

**Why it happens.** HYDRA accepts a file with several data blocks only if exactly one of them contains `_atom_site` (atom coordinates); that block is then used and the others are ignored. Here none or more than one block contains coordinates.

**Effect on the result.** The run fails ([pipeline.failed](#pipelinefailed)).

**What you can do.** Keep only the data block with the structure you want protonated (one model of coordinates) and upload the file again. See [Input](Input).

### input.block_name_invalid

Example: `Input data block name is not a valid CIF block name, the result uses the default`

**What it means.** The name after `data_` in the input mmCIF is not a valid CIF data block name.

**Why it happens.** A valid name is 1 to 75 printable ASCII characters without spaces. The input name is empty, too long, or contains spaces or non-ASCII characters.

**Effect on the result.** The data block of the result mmCIF is named `data_structure` instead of the input's name. Atoms, charges and the preserved metadata are not affected.

**What you can do.** Nothing is needed. To keep your own block name, correct it in the input and upload again.

### input.duplicate_atom_keys

Example: `Duplicate input atom keys, the first B-factor and occupancy are kept` (data: `"duplicate_atom_count": 3`)

**What it means.** After the choice of alternate locations, the input still contains several heavy atoms with the same chain, residue number, insertion code, residue name and atom name.

**Why it happens.** Usually an error in the input file, for example a residue written twice or two atoms with the same name in one residue.

**Effect on the result.** HYDRA copies the input B-factor and occupancy of each atom into the result. For a duplicated atom it uses the values of the first one in the file. Duplicate atoms themselves are removed later by PDBFixer if it is on ([pdbfixer.duplicate_atoms_removed](#pdbfixerduplicate_atoms_removed)).

**What you can do.** Check the residues with duplicated atoms in the input, remove or rename the extra atoms and upload again.

### input.atom_site_without_id

Example: `Input atom_site has no id column, missing B_iso_or_equiv values are read as 0.0`

**What it means.** The mmCIF input has no `_atom_site.id` column, so HYDRA cannot tell a missing B-factor or occupancy (`?` or `.`) from a value of 0.0.

**Why it happens.** The file was written by a program that leaves out the atom serial column. The message names the column concerned (`B_iso_or_equiv` or `occupancy`).

**Effect on the result.** In the result file, atoms whose B-factor or occupancy was missing in the input get 0.0. Coordinates, hydrogens and charges are not affected.

**What you can do.** If the B-factors or occupancies matter, add an `_atom_site.id` column (unique atom serials) to the input and upload again.

### input.multiple_models

Example: `Input has more than one model, only model 1 is used` (data: `"model_count": 5, "dropped_model_count": 4`)

**What it means.** The input contains several models (for example an NMR ensemble). HYDRA protonates only the first model.

**Why it happens.** HYDRA works on one set of coordinates. The other models are dropped.

**Effect on the result.** The result contains only model 1 with its hydrogens and charges.

**What you can do.** To protonate another model, save that model alone in a new file and upload it.

## Alternate locations

HYDRA itself chooses one conformer of the input before PDBFixer runs (and also when PDBFixer preprocessing is off); every later step works on this single-conformer structure. Conformers are chosen per group of residues whose alternate atoms lie closer than 2.2 Å to alternate atoms of another letter. In each group, the letter with the highest summed occupancy wins; a tie goes to the letter with fewer clashes with atoms without a label, then to the alphabetically first letter. Atoms without a label and atoms of the chosen letter are kept; all other alternate atoms are removed. After that, HYDRA removes unlabelled alternatives: partially occupied waters, ions and ligands without altloc labels that clash with kept atoms or represent another position of the same ion. See [How it works](How-it-works).

### altloc.residue_removed

**Shown in the web app** (Warnings list).

Example: `Residue exists only in alternate locations that were not chosen, it is removed` (data: `"residue_name": "HOH", "chain_id": "A", "residue_number": 2042, "altloc_letters": ["B"], "chosen_letter": "A"`)

**What it means.** All atoms of this residue carry altloc letters, and none of them has the letter chosen for its group, so the whole residue is removed.

**Why it happens.** Typical cases are waters or ligands modelled only in conformer B (or C) next to residues for which conformer A was chosen, because A has the higher occupancy.

**Effect on the result.** The residue is not in the result and gets no hydrogens or charges.

**What you can do.** If you need this residue, edit the input so that its conformer is the one with the highest occupancy in its group, or remove the altloc labels you do not want, and upload again.

### altloc.unlabelled_alternative_removed

**Shown in the web app** (Warnings list).

Example: `Unlabelled alternative removed: clashes with a kept residue` (data: `"residue_name": "HOH", "chain_id": "A", "residue_number": 1129, "occupancy": 0.47, "distance": 2.045, "kept_residue_name": "GLN", "kept_residue_number": 91`)

**What it means.** A water, ion or ligand without altloc labels was removed because it is an alternative to another atom that HYDRA keeps. The message gives one of four reasons:
- `alternative position of an ion`: two partial ions of the same kind lie closer than 2.8 Å and their occupancies sum to at most 1; the one with the lower occupancy is removed.
- `clashes with a kept residue`: a partially occupied residue has a heavy atom closer than 2.2 Å to a heavy atom of a kept residue (polymer residues always win).
- `clashes with a partial residue of higher occupancy`: two partially occupied residues clash; the one with the lower mean occupancy is removed.
- `water clashes with the chosen conformer and fits another one`: a water clashes with the chosen conformer of a residue but not with another of its conformers, so it belongs to that other conformer.

**Effect on the result.** The removed residue is not in the result. Contacts with metals and bonds declared in the input are never counted as clashes.

**What you can do.** Usually nothing; the removed residue is not part of the chosen conformer. If it should stay, give it an altloc label matching the conformer it belongs to, or set its occupancy to 1, and upload again.

### altloc.links_removed

Example: `struct_conn rows of a dropped alternate location removed` (data: `"dropped_row_count": 2, "kept_row_count": 14`); for PDB input `LINK records of a dropped alternate location removed` (data: `"dropped_record_count": 2`)

**What it means.** Bonds declared in the input (mmCIF `_struct_conn` rows or PDB `LINK` records) that involve an atom of a conformer that was not chosen were removed.

**Why it happens.** The input declares connections (for example metal coordination or covalent links) for several conformers. Only those whose atoms still exist after the choice of one conformer are kept.

**Effect on the result.** The removed connections are not used by HYDRA and are not written to the result file. Connections of the chosen conformer are kept.

**What you can do.** Nothing is needed. If a connection of another conformer matters, make that conformer the chosen one in the input (see [altloc.residue_removed](#altlocresidue_removed)).

## PDBFixer

### pdbfixer.atoms_added

**Shown in the web app** (Warnings list).

Example: `Atom(s) CG CD CE NZ were added by PDBFixer.` (data: `"residue_name": "LYS", "chain_id": "A", "residue_number": "45"`)

**What it means.** PDBFixer added the listed heavy atoms to this residue because they were missing in the input. `OXT` is the second oxygen of a C-terminal carboxylate.

**Why it happens.** Side-chain atoms that were not resolved in the experiment are often left out of deposited structures. PDBFixer completes standard residues from its templates. HYDRA does not add missing residues, and in the web app it does not complete hetero residues (ligands).

**Effect on the result.** The added atoms are modelled, not experimental. Their positions come from PDBFixer's templates, after which HYDRA relaxes them to remove clashes. They get hydrogens and charges like the other atoms.

**What you can do.** Treat the positions of the listed atoms with care. To keep only the atoms of the input, run with PDBFixer preprocessing switched off ([Settings](Settings)); incomplete residues may then get unusual hydrogens or charges.

### pdbfixer.duplicate_atoms_removed

**Shown in the web app** (Warnings list).

Example: `Duplicate atom(s) CB were removed, the first one is kept.` (data: `"residue_name": "SER", "chain_id": "A", "residue_number": "12"`)

**What it means.** The residue contained two or more atoms with the same name. Only the first atom of each name is kept.

**Why it happens.** Usually an error in the input (a residue or atom written twice, or alternate positions without altloc labels).

**Effect on the result.** The later atoms of each listed name are not in the result. The structure file is re-saved without them, which may also log [structure.atom_count_changed](#structureatom_count_changed).

**What you can do.** Check the residue in the input; if the wrong copy was kept, remove the unwanted atom or give it a distinct name or altloc label, and upload again.

### pdbfixer.no_ccd_template

Example: `No CCD template for this residue name; PDBFixer does not complete it` (data: `"residue_name": "XYZ", "reason": "the CCD file has no record for this component"`)

**What it means.** PDBFixer was asked to complete hetero residues, but there is no usable template for this residue name in the Chemical Component Dictionary (CCD).

**Why it happens.** The component is not in the CCD file HYDRA uses, or its CCD entry cannot be turned into a template (the `reason` field says why). This message appears only when completion of hetero residues is switched on, which is a command-line option and not a setting of the web app.

**Effect on the result.** Residues with this name keep only the atoms of the input. Missing atoms of these residues are reported in the ligand step.

**What you can do.** Complete the residue in the input yourself if its missing atoms matter, and upload again.

### PDBFixer: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

- `pdbfixer.failed` (`Failed to fix structure with PDBFixer`): PDBFixer could not read the structure, complete missing atoms, or write the completed structure. The run fails ([pipeline.failed](#pipelinefailed)). Run again with PDBFixer preprocessing switched off ([Settings](Settings)), or fix the input. If the input is valid, report a bug on the GitHub issues page.

## Structure files and numbering

### structure.atom_count_changed

Example: `Atom count changed after saving with Biopython` (data: `"source_atom_count": 2104, "destination_atom_count": 2102`); also `Atom count changed after saving with Biotite`

**What it means.** After PDBFixer, HYDRA re-saves the structure file twice to normalise its format. The number of atoms changed in one of these re-saves.

**Why it happens.** Most often the structure contains atoms with the same name in one residue; the re-save keeps only the first of them (see [pdbfixer.duplicate_atoms_removed](#pdbfixerduplicate_atoms_removed)). This step runs only with PDBFixer preprocessing on.

**Effect on the result.** The atoms lost in the re-save are not in the result.

**What you can do.** Compare the atom counts in the message and look for a duplicate-atom warning. If there is none, report a bug on the GitHub issues page with the input file.

### structure.chain_id_mapping

Example: `Too many unique chain IDs to create a collision-free one-char PDB mapping` (data: `"unique_chain_count": 80`)

**What it means.** To match a ligand to its CCD entry, HYDRA writes the ligand temporarily in PDB format, which allows only one-character chain IDs. The structure has more chains than can be given distinct one-character IDs (62: A–Z, a–z, 0–9).

**Why it happens.** Very large assemblies with many chains, mostly with multi-character chain IDs.

**Effect on the result.** The ligand cannot be mapped to its CCD entry, so its formal charges are not taken from the CCD; the ligand step reports this for each affected ligand. Chain IDs in the result are not changed.

**What you can do.** Split the assembly into smaller parts (fewer chains) and upload each part, or check the charges of the affected ligands and edit them manually in the app.

### residue_map.discontinuities

Example: `Residue-ID discontinuities remain after Biotite normalization` (data: `"discontinuity_atom_indices": [260, 505]`)

**What it means.** HYDRA renumbers residues internally 1, 2, 3, … within each chain. After this renumbering, the residue number still drops or jumps between some consecutive atoms.

**Why it happens.** This is expected at the start of each new chain (the numbering starts again at 1) and where residues of a chain appear again after another chain in the file (for example waters listed at the end). It appears for most structures with more than one chain.

**Effect on the result.** None. The internal numbers are used only during the run; the result file has the original chain IDs, residue numbers and insertion codes.

**What you can do.** Nothing.

### residue_map.no_input_match

Example: `Residue has no match in the input, it keeps the internal numbering` (data: `"residue_name": "ALA", "chain_id": "A", "residue_id": 57`)

**What it means.** HYDRA could not find which input residue this residue corresponds to, so it cannot restore the original residue number.

**Why it happens.** HYDRA matches residues to the input by chain, number, insertion code and name, then by chain, number and insertion code, then by aligning the residue-name sequences within the chain. None of these found a match, for example because an earlier step renamed and renumbered the residue.

**Effect on the result.** In the result, this residue has the internal number (counted 1, 2, 3, … within its chain) and no insertion code instead of its input number. Its atoms, hydrogens and charges are not affected.

**What you can do.** Identify the residue in the result by its chain and neighbours. If this happens on an ordinary input, report a bug on the GitHub issues page.

### Structure files: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

- `structure.atom_id_reset_failed` (`Failed to reset atom IDs sequentially before save`): before saving the structure with hydrogens (in the ligand step, the final hydrogenation, or a manual edit), HYDRA renumbers all atom serials 1, 2, 3, …. This failed. The run fails.
- `structure.atom_serial_invalid` (`Failed to convert atom serial to integer`): in the ligand step, an atom serial number could not be read as an integer. The run continues; this atom cannot be found by its serial when ligand charges and bonds are mapped.
- `residue_map.normalization_failed` (`Biotite residue-id normalization failed; continuing with the original input file`): the internal renumbering of residues failed. The run continues with the structure as it was, with its original residue numbering.
- `residue_map.build_failed` (`Failed to build the identity residue map; saving an empty map`): after a failed renumbering, the map between internal and original residue numbers could not be built either. The run continues with an empty map; residue numbers in the result are not translated.

If any of these appears, report a bug on the GitHub issues page with the input file.

## Protein charges

### protein.charge_partial_sum_mismatch

Example: `Formal charge 0 differs from the MoleculeKit partial charge sum -1.00` (data: `"residue_name": "RG", "chain_id": "A", "residue_id": 3`)

**What it means.** For this residue, the formal charge that HYDRA derived from the protonation state chosen by MoleculeKit differs from the rounded sum of MoleculeKit's force-field partial charges.

**Why it happens.** The two values come from different descriptions of the residue. In the regression structures it appears on nucleotides: the formal charge in the message does not yet include the phosphate charge, which a separate nucleic-acid phosphate rule assigns afterwards.

**Effect on the result.** None; the partial charges are used only for this comparison. The result keeps the formal charges assigned by HYDRA's rules (see charge_sources.json).

**What you can do.** For a protein residue, check its formal charge in the result; if it is wrong, edit it manually in the app. For nucleotides, check the phosphate charge in the result.

### protein.charge_array_length

Example: `Formal charge array length differs from original atom count` (data: `"original_atom_count": 2104, "formal_charge_count": 2100`)

**What it means.** The list of formal charges of the protein does not have one entry per atom of the structure.

**Why it happens.** This is an internal consistency check; it is not expected to appear.

**Effect on the result.** The run continues; the protein charges of this run were not checked against the structure.

**What you can do.** Check the formal charges in the result before using them. Report a bug on the GitHub issues page with the input file.

### protein.hydride_mask_mismatch

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

Example: `Atom count mismatch between structure and hydride_mask` (data: `"num_of_atoms": 2104, "hydride_mask_len": 2110`)

**What it means.** The structure read for the protein charge step has a different number of atoms than the ligand step recorded for its list of ligand atoms (whose charges come from the ligand step).

**Why it happens.** An internal inconsistency between two steps, for example a different reading of an unusual input file.

**Effect on the result.** The run fails ([protein.charges_failed](#protein-charges-step-failures), then [pipeline.failed](#pipelinefailed)).

**What you can do.** Try the run with PDBFixer preprocessing switched off or on ([Settings](Settings)). Report a bug on the GitHub issues page with the input file.

### Protein charges: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

- `protein.charges_failed` (`Failed to assign formal charges to protein structure`): assigning protonation states and formal charges to the polymer residues (MoleculeKit and pdb2pqr at the chosen pH, including the choice of histidine tautomers) failed. The run fails ([pipeline.failed](#pipelinefailed)). Check the input for unusual residues or geometry, try another pH ([Settings](Settings#ph)), or report a bug on the GitHub issues page with the input file.

## Ligands

In HYDRA, a "ligand" is every residue that the protein charge step does not handle: small molecules, ions, cofactors, modified amino acids and modified nucleotides. Their formal charges come, in this order, from the cofactor table, the curated ligand table, or the CCD combined with Dimorphite-DL (see [How it works](How-it-works)).

### ligand_table.problem

**Level:** error when the curated ligand table cannot be read, warning otherwise.

Example: `Curated ligand table entry for SO4 skipped: invalid pH range`

**What it means.** An entry of the curated ligand table shipped with HYDRA is malformed, or the whole table is missing or unreadable. Problems of single entries are reported only for ligands present in the structure.

**Why it happens.** A defect in the installed table; it does not depend on the input structure.

**Effect on the result.** The skipped entry (or the whole table) is not used; the ligand gets its charges from the CCD and Dimorphite-DL instead. A single non-integer atom charge is dropped and the rest of the entry is used.

**What you can do.** Check the charges of the affected ligand in the result, edit them manually in the app if needed, and report a bug on the GitHub issues page.

### ligand_table.invalid_atom_charge

Example: `Skipping invalid formal charge of atom O1 in curated ligand table assignment`

**What it means.** An atom charge of a table entry is not an integer when it is applied to a residue.

**Why it happens.** A defect in the curated ligand table. Both tables are checked when they are loaded, so this message is not expected in normal runs.

**Effect on the result.** That atom keeps charge 0; the other charges of the entry are applied.

**What you can do.** Edit the charge manually in the app if needed and report a bug on the GitHub issues page.

### ligand.charge_assignment_note

Example: `Some curated ligand table atom names were not found in the residue: OXT`

**What it means.** A note about how the formal charges of one ligand residue were obtained. It is logged once for each residue of the ligand. The variants are:

- `Multiple curated ligand states matched the requested pH; …`: the pH lies in the range of more than one table entry; the entry with the highest lower pH bound is used.
- `Some curated ligand table atom names were not found in the residue: …`: atoms named in the table are absent from the residue (often an OXT or a leaving atom); the charges of the atoms present are applied.
- `Some cofactor table atoms are missing from the residue: …; expected total charge …, instance total …`: as above for a cofactor; the total charge of this residue differs from that of the complete cofactor.
- `Curated ligand table atom names did not match residue atom names` (or `Cofactor table …`): no table atom name was found in the residue; the residue gets no charges, and [ligand.unassigned](#ligandunassigned) follows.
- `The molecule cannot be loaded by RDKit …` or `The ligand is not in the CCD file, …`: no charges can be derived; [ligand.unassigned](#ligandunassigned) follows.
- `MCS mapping between structure residue and CCD failed` or `Incomplete mapping between residue and CCD atoms (12/15 atoms)`: the atoms of the residue could not be matched to the CCD molecule (at most one unmatched atom is tolerated); [ligand.unassigned](#ligandunassigned) follows.
- `Dimorphite-DL returned no protonation variants; …`, `All Dimorphite-DL variants failed to parse; …` or `Mapping of formal charges from Dimorphite-DL to CCD failed …`: the pH-dependent step did not work, and the charges written in the CCD are used unchanged.
- `pH 9.0 is outside 6.0-8.5: the cofactor table state of NAD (…) assumes neutral pH; its charges are applied anyway`: cofactor table entries describe the state at neutral pH.
- `heme Fe taken as Fe(II) (cofactor table); the oxidation state (Fe(III) met/resting forms, Fe(IV) compounds I/II) is not encoded in the CCD code`: HEM and HEC are always charged as Fe(II).

**Effect on the result.** As stated for each variant.

**What you can do.** Check the charges of the residue in the result (charge_sources.json gives the source of each charge) and edit them manually in the app if they do not match the expected state, e.g. the iron charge of a ferric heme.

### ligand.charge_bond_order_conflict

Example: `Negatively charged atoms with a double bond: O1, O2`

**What it means.** After the charges were assigned, an O or S atom of the ligand residue has a negative charge and a double bond.

**Why it happens.** The atom matching between the residue and the CCD molecule, or the charge source, put a charge on an atom that the bond orders describe as a carbonyl or similar group.

**Effect on the result.** The charges are kept as assigned. Hydrogens for that atom may be wrong and the total charge of the ligand may be off by one per listed atom.

**What you can do.** Check the listed atoms in the result and correct their charges manually in the app.

### ligand.unknown_residue_skipped

Example: `Skipping unknown residue`

**What it means.** The residue is UNX (unknown atom or ion) or UNL (unknown ligand).

**Why it happens.** These placeholder codes have no defined chemistry in the CCD.

**Effect on the result.** The residue gets no charges from the ligand step and stays at charge 0.

**What you can do.** If the identity of the molecule is known, rename it to its CCD code in the input and upload it again (see [Input](Input)).

### ligand.atom_mapping_incomplete

Example: `Could not map all structure atoms to array indices`

**What it means.** Some heavy atoms of the ligand residue could not be found again in HYDRA's internal copy of the structure.

**Why it happens.** Usually an inconsistency in the input, such as duplicate or unusual atom serial numbers; it indicates an internal problem.

**Effect on the result.** The residue gets no charges and is reported as [ligand.unassigned](#ligandunassigned).

**What you can do.** Check the residue in the input file. If the input looks correct, report a bug on the GitHub issues page.

### ligand.no_bond_information

Example: `Ligand XYZ has no bond information (not in the pinned CCD or biotite's CCD); no hydrogens added`

**What it means.** HYDRA has no bonds for this multi-atom residue: it is absent from both CCD copies HYDRA uses (the CCD file and the copy bundled with the Biotite library), or its CCD molecule could not be matched to the residue, and the input declares no bonds inside it.

**Why it happens.** The residue code is new, private or misspelt, or the residue's atoms differ too much from the CCD definition.

**Effect on the result.** All atoms of the residue get charge 0 and no hydrogens.

**What you can do.** Use the CCD code of the molecule in the input, or give the residue's bonds in the input file (e.g. CONECT records or `_chem_comp_bond`), and upload again.

### ligand.unassigned

Example: `Ligand XYZ has no formal charge assignment (no table, CCD or Dimorphite-DL assignment); its atoms are left at charge 0`

**What it means.** None of the charge sources gave charges for this residue. An earlier warning on the same residue usually gives the reason (see [ligand.charge_assignment_note](#ligandcharge_assignment_note)).

**Effect on the result.** All atoms of the residue have charge 0 (charge source "Unassigned" in charge_sources.json). Hydrogens are still added for that neutral state where bonds are known, so charged groups (carboxylates, phosphates, amines) are protonated as neutral.

**What you can do.** Edit the charges manually in the app if the neutral state is wrong.

### ligand.missing_heavy_atoms

Example: `Heavy atom(s) C44 C49 C14 C19 C24 of the component are missing in the structure and were not added.`

**What it means.** The ligand residue has fewer heavy atoms than its CCD definition. A second variant, `… are missing next to a bond to another residue (probably leaving atoms) and were not added.`, lists missing atoms bonded, in the CCD, to an atom that is linked to another residue.

**Why it happens.** Atoms were not modelled (disordered parts, e.g. lipid tails), or they left when the residue was linked (OXT of a residue inside a chain, OP3 of a nucleotide, the halogen of an alkylating ligand). The second variant is normally expected.

**Effect on the result.** HYDRA does not add missing atoms to ligands. Hydrogens are added to the atoms present; an atom next to a gap may get a hydrogen in place of the missing atom.

**What you can do.** For the first variant, check the hydrogens next to the gap, or complete the residue in the input and upload again.

### ligand.missing_atoms_not_checked

Example: `Component XYZ was not checked for missing atoms: not in the pinned CCD.`

**What it means.** HYDRA could not compare the residue with its CCD definition, so missing atoms are not reported for it. Other reasons are that the CCD record cannot be read or its atoms cannot be named.

**Why it happens.** The residue code is not in the CCD file HYDRA uses, or the record is unusual.

**Effect on the result.** None by itself; the check is skipped. It is logged once per residue code.

**What you can do.** Check the residue yourself for missing atoms.

### ligand.ccd_topology_differs

Example: `Bond topology of XYZ in the pinned CCD differs from biotite's CCD; biotite's bonds are kept`

**What it means.** The two CCD copies HYDRA uses (the CCD file and the copy bundled with the Biotite library) define different bonds for this residue code.

**Why it happens.** The CCD definition of the component changed between the two releases.

**Effect on the result.** The bonds of the Biotite copy are used for hydrogens and the written bonds. Logged once per residue code.

**What you can do.** Check the hydrogens of the residue in the result; if they are wrong, report a bug on the GitHub issues page.

### nucleotide.phosphate_left_neutral

Example: `Phosphate without OP3 is not linked to the O3' of the previous residue; left neutral`

**What it means.** The phosphate of a nucleotide could not be classified. A second variant, `Phosphate linked to the O3' of the previous residue has an OP3; charged as a phosphodiester, OP3 left neutral`, reports a linked phosphate that also carries an OP3 atom.

**Why it happens.** The first: a chain break, a missing previous residue or a P-O3' distance over 2.0 Å. The second: an extra OP3 atom on top of the link, e.g. added by PDBFixer.

**Effect on the result.** The first variant leaves the whole phosphate group at charge 0. In the second, OP2 gets -1 as in a phosphodiester and the OP3 stays neutral.

**What you can do.** Check the phosphate and edit its charges manually in the app if needed. For the second variant, a run without [PDBFixer preprocessing](Settings#pdbfixer-preprocessing) can avoid the extra atom.

### Ligands: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

- `ligand.extraction_failed` (`Failed to extract ligands from CIF structure`): reading the input structure to list its ligand residue codes failed. The run fails; check that the file is a valid PDB or mmCIF file (see [Input](Input)).
- `ligand.dimorphite_probe_failed` (`Dimorphite-DL broad pH probe failed for XYZ; continuing with requested pH`): the test of whether a ligand has one protonation state over pH 0-14 failed. The run continues and computes the ligand's state at the requested pH as usual.

## Metal sites

Formal charges of groups that coordinate a metal are set by empirical rules after the protein and ligand steps. Each decision is recorded in `formal_charges/metal_sites.json` (kept with [Keep auxiliary files](Settings#keep-auxiliary-files)).

### metal_site.rule

Example: `Metal site, rule W1 (Terminal water): Rule W1 water on A/HOH 708/O depends on the oxidation state: MN taken as Mn2+ from CCD code MN; as Mn3+ it would be hydroxide`

**What it means.** A metal-site rule made a decision that should be reviewed. The message names the rule, its title and the reason, e.g. a decision that would change with the other oxidation state of the metal, a state reported both ways in the literature, a probable side-chain flip, or a contact the rules cannot decide.

**Why it happens.** The oxidation state of a free metal ion is taken from its CCD code (FE is Fe(III), FE2 is Fe(II)), the structure does not show hydrogens, and some rules are uncertain by nature.

**Effect on the result.** The charge set by the rule is used. Only the warning is added; the decision is not changed.

**What you can do.** Check the site. If you know the correct state (e.g. the oxidation state of the metal), edit the formal charges manually in the app; the rules are not applied again after a manual edit.

The full description of each rule, with references, is in the rule document: https://github.com/Grifonek/proptimus-hydra-workflow/blob/main/docs/metal_rules/metal_protonation_rules.pdf

| Rule | Meaning | Can warn |
|---|---|---|
| D1 | Metal classes and oxidation states, taken from the CCD code | no |
| D2 | A donor (N, O, S, Se) coordinates a metal if within the reference distance + 0.75 Å; warns when a free ion has no coordinating atom | yes |
| D3 | Rejects a contact whose metal lies between the donor's bonds (X-D-M angle < 70°) | no |
| D4 | Bonds and charges inside multi-atom components (heme, Fe-S clusters) are taken from the CCD | no |
| D5 | Reference distances for metal-donor pairs without tabulated values | no |
| D6 | An ion with occupancy below 0.20 is not used as a metal centre | yes |
| D7 | Contacts to symmetry copies of metals in crystal structures | no |
| P1 | Metal-bound Cys SG is a thiolate (-1) | yes |
| P2 | Metal-bound His ring N carries no H; the other ring N is protonated | yes |
| P3 | Metal-bound Asp, Glu or C-terminal carboxyl is deprotonated | yes |
| P4 | Metal-bound Tyr is a phenolate if its estimated pKa is below the pH | yes |
| P5 | Metal-bound Ser/Thr hydroxyl is an alkoxide if the metal's pKa1 is below the pH | yes |
| P6 | Backbone amide N bound to Cu(II), Ni, Pd, Pt, Fe(III) or Co(III) is deprotonated | yes |
| P7 | Metal-bound N-terminal amine is neutral | yes |
| P8 | Metal-bound Lys amine is neutral | yes |
| P9 | Donors without exchangeable hydrogen (carbonyl O, Asn OD1, Gln OE1, Met SD): no change | no |
| P10 | Asn, Gln or His side chain probably flipped at a metal; flipped (not in neutron structures) | yes |
| P11 | Implausible donor (Arg N, Trp NE1, other N-H) at a metal: no change | yes |
| P12 | Donors of covalently anchored groups keep the covalent-anchor charge; flips not applied | yes |
| W1 | Water on free metal ion(s) is hydroxide if the ion's pKa1 is below the pH, else water | yes |
| W2 | Water bridging two or more free d/p-block ions is hydroxide | no |
| W3 | Water on a metal of a multi-atom component (e.g. heme iron) stays water | yes |
| L1 | Metal-bound carboxylic or carbamic acid of a ligand is deprotonated | yes |
| L2 | Metal-bound phosphate, phosphonate, sulfate or sulfonate loses an H if its estimated pKa is below the pH | yes |
| L3 | Metal-bound hydroxamic acid is a hydroxamate (-1 on the N-O oxygen) | yes |
| L4 | Metal-bound thiol or selenol is a thiolate or selenolate | yes |
| L5 | Metal-bound sulfonamide N-H is an anion if its estimated pKa is below the pH | yes |
| L6 | Metal-bound phenol or enol is a phenolate if its estimated pKa is below the pH | yes |
| L7 | Metal-bound alcohol is an alkoxide if the metal's pKa1 is below the pH | yes |
| L8 | Metal-bound ammonium N is a neutral amine | yes |
| L9 | Amide N-H bound to Cu(II), Ni, Pd, Pt, Fe(III) or Co(III) is an amidate | yes |
| L10 | Other N-H donors at a metal: no change | yes |
| L11 | Donors without exchangeable hydrogen: no change; a single-atom O, S or Se ligand without charge is flagged | yes |
| L12 | Heteroaromatic N-H (imidazole, pyrazole, triazole, ...) at a metal loses its H | yes |
| H1 | Hydrogens of metal-bound donors are turned away from the metal | see [metal_site.hydrogen_orientation](#metal_sitehydrogen_orientation) |
| H2 | Check that no hydrogen points at the metal | see [metal_site.hydrogen_orientation](#metal_sitehydrogen_orientation) |
| H3 | Hydrogen-placement fragments for charge states set by the rules | no |

### metal_site.hydrogen_orientation

Example: `Metal site, rule H2 (Validation): hydrogen HG points at the metal A/ZN 451/ZN (M-D-H 87 deg)`

**What it means.** A hydrogen on a metal-bound donor points towards the metal. Rule H2 reports a hydrogen with a metal-donor-hydrogen angle below 90°. Rule H1 (`no orientation keeps every hydrogen at M-D-H >= 100 deg; …`) reports a donor for which no orientation keeps all its hydrogens at 100° or more; the best one found is used.

**Why it happens.** The donor is crowded, binds several metals, or its protonation state is wrong (a hydrogen that should not be there).

**Effect on the result.** The hydrogen stays where it was placed.

**What you can do.** Check whether the donor should carry that hydrogen; if not, change its formal charge manually in the app (e.g. a hydroxide instead of a water).

### Metal sites: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

- `metal_site.method_unreadable`: the experimental method of the input could not be read. The run continues and treats the structure as not a neutron structure, so probable side-chain flips at metals (rule P10) are applied.
- `metal_site.unit_cell_unreadable`: the unit cell or space group could not be read. The run continues without symmetry copies of metals (rule D7); contacts across the crystal lattice are missed.
- `metal_site.peoe_failed`: the partial charges used to orient hydrogens at metal sites could not be computed. The run continues; the hydrogens are oriented by repulsion only.
- `metal_site.failed`: the metal-site rules failed. The run fails.

## Covalent anchors and links

Formal charges of amino-acid groups covalently bound to a ligand ("covalent anchors") are set by empirical rules after the ligand step. Each decision is recorded in `formal_charges/covalent_anchors.json` (kept with [Keep auxiliary files](Settings#keep-auxiliary-files)).

### covalent_anchor.rule

Example: `Covalent anchor, rule P6 (Schiff base): Lys NZ bound to the imine carbon of A/RET 301/C15 (Schiff base C=N, 1.34 A): protonated Schiff base (review: …)`

**What it means.** A covalent-anchor rule made a decision that should be reviewed, or the covalent link itself is doubtful. The rule D1 variants report a link not declared in the input, a declared link missing from the bonds, or bonds rejected as anchors (often overlapping atoms; the contacts of a residue that overlaps the protein are removed from the bonds).

**Why it happens.** The protonation state of such groups depends on the chemistry of the adduct and is not visible in the structure; links can be wrong in the input.

**Effect on the result.** The charge set by the rule is used; only the warning is added.

**What you can do.** Check the anchor. If you know the correct state (e.g. a neutral Schiff base), edit the formal charges manually in the app, as the message may suggest.

The full description of each rule, with references, is in the rule document: https://github.com/Grifonek/proptimus-hydra-workflow/blob/main/docs/covalent_rules/covalent_anchor_rules.pdf

| Rule | Meaning | Can warn |
|---|---|---|
| D1 | Which bonds between an amino acid and a ligand are covalent anchors | yes |
| D2 | Classification of the partner atom (carbonyl, imine, alkyl, aryl, boron, sulfonyl, ...) | no |
| P1 | Substituted His whose other ring N binds a metal: neutral | no |
| P2 | Substituted His whose free ring N donates a hydrogen bond to an anionic O: imidazolium | no |
| P3 | Other substituted His: imidazolium or neutral by the pKa of the substituted ring | yes |
| P4 | Acylated Lys or N-terminal amine: neutral amide | yes |
| P5 | Alkylated or arylated amine: ammonium or neutral amine by pKa | yes |
| P6 | Schiff base (Lys bound to an imine carbon): C=N, protonated | yes |
| P7 | Esterified Asp, Glu or C-terminal carboxyl: no hydrogen | yes |
| P8 | Bound Cys, Met, Ser, Thr or Tyr: no hydrogen on the anchor | no |
| P9 | Bound Asn, Gln or Trp N: no change | no |
| P10 | Unsupported anchor: no change | yes |
| L1 | Addition to a C=O, C=N or C≡N of the partner: that bond order lowered by one | no |
| L2 | Michael addition: the C=C bond order lowered by one | no |
| L3 | Hydroxyl or oxyanion of a tetrahedral adduct | yes |
| L4 | Tetrahedral boronate: -1 on boron | no |
| L5 | Acyl group that lost its carbonyl O: the remaining O is the carbonyl | no |
| M1 | Metal-site rules keep the charges of anchored groups | no |
| H1 | Bonds of covalent links prepared for hydrogen placement | no |
| H2 | Valence check of the written links | see [covalent_link.valence](#covalent_linkvalence) |

### covalent_anchor.skipped

Example: `Covalent-anchor rules skipped after an error: the formal charges of covalently bound groups are those of the protein step`

**What it means.** The covalent-anchor rules failed (see [Covalent anchors and links: step failures](#covalent-anchors-and-links-step-failures)) and were not applied.

**Effect on the result.** Amino acids bound to ligands keep the charges of the protein step, as if unbound; e.g. a Lys in a Schiff base or an acylated Lys may be charged +1 and carry an extra hydrogen.

**What you can do.** Check the charges of the anchored residues and edit them manually in the app. Report the error on the GitHub issues page.

### covalent_link.valence

Example: `Covalent link, rule H2 (Valence check): A/SV6 401: C12: formal charge +0, but 1 H and bond order sum 4 imply +1`

**What it means.** At a bond between an amino acid and a ligand, an atom's formal charge does not match its hydrogens and bond orders in the written result, or an aromatic carbon has more hydrogens than in the CCD definition. One warning is logged per ligand residue, with up to eight atoms.

**Why it happens.** The link is unusual, the bond orders of the ligand did not adapt to the link, or the link atoms overlap.

**Effect on the result.** Nothing is changed; the atom may have a wrong number of hydrogens.

**What you can do.** Check the listed atoms and correct their charges manually in the app.

### Covalent anchors and links: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

- `covalent_anchor.failed`: the covalent-anchor rules failed. The run continues without them; [covalent_anchor.skipped](#covalent_anchorskipped) follows.
- `covalent_link.bonds_failed`: preparing the bonds of covalent links for hydrogen placement (rule H1) failed. The run continues; overlapping contacts are not removed and the bond orders of the links are not adjusted, so hydrogens at the links may be wrong.
- `covalent_link.valence_check_failed`: the final valence check at covalent links (rule H2) failed. The run continues; the check is skipped.

## Inter-residue bonds

### disulfide.input_ignored

Example: `Input disulfide bond ('A', 26, '') - ('A', 84, '') ignored: S-S distance 3.81 A is longer than 3.5 A`

**What it means.** The input declares a disulfide bond (SSBOND or `_struct_conn`), but the two sulfur atoms are more than 3.5 Å apart.

**Why it happens.** An error in the input, or the bond is broken in this model (e.g. reduced or radiation-damaged).

**Effect on the result.** The bond is not made; both cysteines are treated as free thiols and get hydrogens.

**What you can do.** If the disulfide is real, check the coordinates of the two cysteines.

### disulfide.undeclared_applied

Example: `Undeclared disulfide applied: A/CYS 26/SG - A/CYS 84/SG, 2.05 A`

**What it means.** Two cysteine sulfurs within 2.7 Å are bonded as a disulfide although the input does not declare the bond.

**Why it happens.** The input lacks SSBOND or `_struct_conn` records for this bond.

**Effect on the result.** The disulfide bond is written and neither sulfur gets a hydrogen.

**What you can do.** Nothing is needed if the disulfide is real. If not, correct the coordinates and upload again.

### bonds.declared_bond_dropped

Example: `Inter-residue bond longer than the covalent cutoff dropped: A/LYS 216/NZ - A/RET 301/C15, 2.45 A > 1.87 A`

**What it means.** A bond between two residues is longer than the covalent cutoff (sum of the covalent radii + 0.4 Å) and is removed. Bonds to metals are not checked. A polymer bond across a chain gap is dropped as well, but logged only as information.

**Why it happens.** The input declares a link (LINK or `_struct_conn`) that the coordinates do not support, or CONECT records join distant atoms.

**Effect on the result.** The two atoms are treated as unbound, with the charges and hydrogens of unbound atoms.

**What you can do.** If the link is real, check the coordinates; otherwise nothing is needed.

### bonds.undeclared_crosslink_applied

Example: `Undeclared crosslink applied: A/CYS 228/SG - A/TYR 272/CE1, 1.83 A`

**What it means.** A Cys SG or Sec SE is bonded to a carbon of another residue, or to the SG or SE of another Cys or Sec (S-Se, Se-Se), because the atoms are at bonding distance, although the input declares no such bond.

**Why it happens.** The input lacks the LINK or `_struct_conn` record of a real crosslink (e.g. the Cys-Tyr thioether of galactose oxidase).

**Effect on the result.** The bond is made, both link atoms get charge 0, and their hydrogens are placed for the bonded state.

**What you can do.** Nothing is needed if the crosslink is real. Otherwise check the coordinates of the two residues.

### bonds.undeclared_contact_not_bonded

Example: `Undeclared inter-residue contact not bonded: A/ILE 419/O - A/GLY 420/CA, 1.78 A < 1.82 A`

**What it means.** Two heavy atoms of different residues are closer than a covalent bond length, but no bond is declared and the pair is not one of the crosslinks HYDRA applies.

**Why it happens.** Usually a clash in the input: overlapping alternate conformations, waters too close to other atoms, or poorly modelled regions.

**Effect on the result.** No bond is made. Both atoms get hydrogens as unbound atoms, which may leave close contacts.

**What you can do.** Check the region in the input. If it is a real covalent bond, declare it in the input (LINK or `_struct_conn`) and upload again.

### bond_correction.skipped

Example: `Skipped inter-residual bond correction because the structure is too large for PDB serialization`

**What it means.** The step that detects covalent bonds between ligands (and the first residue of each nucleic-acid chain) and their neighbours was skipped. Other variants report atom serial numbers outside 1-99999, an empty neighbourhood, or a failure to build or read the neighbourhood.

**Why it happens.** The step works on PDB-format text, which allows at most 99,999 atoms; very large structures exceed it.

**Effect on the result.** Bonds from ligands to neighbouring residues are not detected by this step, and charges that Dimorphite-DL placed on the link atoms are not reset to 0. Linked ligands may then carry an extra charge or hydrogen at the link. Declared links and the crosslinks above are handled separately and are not affected.

**What you can do.** Check the charges of ligands bound to the protein and edit them manually in the app if needed.

## Hydrogens

### hydride.warning

Example: `Hydride warning (final stage): <text of the Hydride warning>`

**What it means.** Hydride, the program that places the hydrogens, issued a warning that is not about a specific atom. The message after the colon is Hydride's own text. The stage says which hydrogenation produced it: `ligands` (hydrogens of the ligands and other hetero residues) or `final` (hydrogens of the whole structure).

**Why it happens.** Hydride warns about conditions HYDRA does not recognise as one of the known per-atom warnings (see [hydride.atom_warning](#hydrideatom_warning)).

**Effect on the result.** The run continues with Hydride's output. Depending on the text, some hydrogens may be missing or misplaced.

**What you can do.** Inspect the hydrogens of the residues the message names in the result. If the message is unclear or the result is wrong, report it on the GitHub issues page with the input structure.

### hydride.atom_warning

Example: `Atom C31 may have wrong hydrogens (Hydride, ligands stage): Missing fragment for atom 'C31' at position 1852`

**What it means.** Hydride could not place hydrogens on the named atom and left it without hydrogens. The event data give the residue (name, chain, number and insertion code as in the input). Hydride's reason is one of:
- `Missing fragment for atom …`: Hydride's fragment library has no entry for this combination of element, formal charge and bond orders;
- `… has an undefined bond type and is ignored`: a bond of the atom has no known bond order;
- `… has more than 4 bonds to heavy atoms (n) and is ignored`.

**Why it happens.** Usually an unusual formal charge, a bond with an unknown order in the component definition or a covalent link, or input geometry that creates extra bonds. A "Missing fragment" warning for an atom that should carry no hydrogen anyway (a metal, or an atom whose bonds and charge already fill its valence) is not reported.

**Effect on the result.** The atom has no hydrogens in the result, which may be wrong for it.

**What you can do.** Check the formal charge of the atom in the app and edit it if it is wrong (this recomputes the hydrogens). Check the geometry around the atom in the input; fix the input and upload it again if needed.

### hydride.warning_count_mismatch

Example: `Hydride warning count does not match the atoms found in the structure`

**What it means.** HYDRA assigns each of Hydride's "undefined bond type" or "more than 4 bonds" warnings to an atom. The number of such warnings (`warning_count`) differs from the number of atoms HYDRA finds with that problem (`atoms_found`); `warning_kind` says which of the two kinds is affected.

**Why it happens.** An internal inconsistency between HYDRA's and Hydride's view of the bonds.

**Effect on the result.** The atoms named in the [hydride.atom_warning](#hydrideatom_warning) events of this stage may be assigned to the wrong atoms of the same name. The hydrogens themselves are not changed by this check.

**What you can do.** Treat the atom identities of those warnings with caution and report the case on the GitHub issues page.

### radicals.no_ccd

Example: `No CCD file (HYDRA_CCD_PATH): radical centres of hetero residues not found, Hydride may add hydrogens to them`

**What it means.** HYDRA needs the Chemical Component Dictionary (CCD) to find radical centres (atoms with an unpaired electron, e.g. the N of nitric oxide NO) and to keep hydrogens off them. The CCD file was not available to this run.

**Why it happens.** A configuration problem of the server that runs HYDRA, not a property of the input.

**Effect on the result.** Radical centres of hetero residues may get a hydrogen (NO becomes HNO).

**What you can do.** Report it on the GitHub issues page; the result of a structure with radical ligands should not be used until the server is fixed.

### radicals.not_found

Example: `Radical centres of MTN not found: the bonds of the CCD SDF record and of biotite's CCD differ`

**What it means.** The component (here MTN) is a radical according to its CCD definition, but HYDRA could not determine which atoms of the residue are its radical centres. The reason after the colon says why: the CCD record cannot be matched to atom names (for example `no atom names for this component (biotite's CCD does not know it)`).

**Why it happens.** The radical centres are found in the CCD record, which carries no atom names; the names come from a second copy of the CCD bundled with HYDRA, and the two copies must agree on atoms and bonds.

**Effect on the result.** The radical centres of this component are not protected: Hydride may add hydrogens to them.

**What you can do.** Inspect the hydrogens of this component in the result and remove or ignore any hydrogen on the radical centre in further work. Report the component on the GitHub issues page.

### valence.impossible

Example: `Impossible valence after hydrogenation: A/LIG 301/N1 has 4 bonds, at most 3 expected`

**What it means.** After the hydrogens were added, a heavy non-metal atom has more bonds (hydrogens included, bonds to metals not counted) than its element and formal charge allow, e.g. a neutral N with four bonds.

**Why it happens.** Usually a wrong formal charge on the atom, an extra bond (two atoms so close in the input that they were bonded), or a hydrogen added to an atom whose valence was already full.

**Effect on the result.** The result is written as it is; the atom is chemically impossible.

**What you can do.** Check the atom's formal charge and edit it in the app if it is wrong. Check the input geometry around the atom; fix the input and upload it again if two atoms are too close.

### valence.radical

Example: `Radical after hydrogenation: A/NO 301/N has bond orders summing to 2, at least 3 expected for its charge`

**What it means.** After the hydrogens were added, the bond orders of a heavy non-metal atom (hydrogens included, bonds to metals not counted) add up to less than its element and formal charge need, so the atom is drawn with an unpaired electron. Atoms with a bond of unknown order are not checked.

**Why it happens.** Either the molecule is a real radical (nitric oxide NO, nitroxide spin labels), or the bonds of the atom to a metal carry part of its valence (e.g. NB and ND of a heme, the CO and CN ligands of a metal cluster), or the formal charge does not fit the bonds.

**Effect on the result.** None; this is a check of the finished structure.

**What you can do.** For real radicals and metal-bound atoms no action is needed. Otherwise check the formal charge of the atom and edit it in the app if needed.

### hydrogens.too_close

Example: `Hydrogen too close to a non-bonded atom after hydrogenation: Y/ARG 113/HH22 - Y/SER 109/O, 0.92 A`

**What it means.** In the finished structure, a hydrogen lies closer than 1.0 Å to a heavy atom it is not bonded to.

**Why it happens.** Mostly the two heavy atoms are already too close in the input, so no position of the hydrogen avoids the contact. A wrong protonation state can also put a hydrogen between two acceptors.

**Effect on the result.** The hydrogen is written at this position. The same contact is normally also listed in [hydrogens.short_heavy_contacts](#hydrogensshort_heavy_contacts).

**What you can do.** Check the input geometry of the two residues. If the hydrogen should not be there, edit the formal charge of the donor or acceptor in the app.

### hydrogens.short_heavy_contacts

Example: `2 H...heavy-atom contacts under 1.3 A remain after the hydrogen placement (mostly H between input heavy atoms that are already too close)`

**What it means.** After the hydrogens were turned to their best positions, some hydrogens are still closer than 1.3 Å to a heavy atom that is neither their own atom nor its direct neighbour (metals excluded). The event data list each contact (`hydrogen`, `heavy_atom`, `distance`).

**Why it happens.** Mostly the donor and the contacted atom are already too close in the input. Heavy atoms are never moved, so the hydrogen cannot escape.

**Effect on the result.** The hydrogens stay at the best position found.

**What you can do.** Check the input geometry of the listed residues. Enabling [Hydrogen optimisation](Settings) may improve hydrogen positions; it does not move heavy atoms either.

### hydrogens.short_hh_contacts

Example: `2 H...H contacts under 1.5 A remain after the hydrogen relax`

**What it means.** After the hydrogens were turned to their best positions, some pairs of hydrogens on different heavy atoms are still closer than 1.5 Å. The event data list each pair (`atom_1`, `atom_2`, `distance`).

**Why it happens.** Crowded regions or close heavy atoms in the input; only rotatable hydrogens (OH, SH, NH3+, CH3, water) can move, and heavy atoms never move.

**Effect on the result.** The hydrogens stay at the best position found. Contacts between 1.0 and 1.5 Å are common in crystal structures.

**What you can do.** Usually nothing. For short contacts in a region of interest, check the input geometry; [Hydrogen optimisation](Settings) may improve the positions.

### hydrogens.residue_numbers_truncated

Example: `Residue numbers above 9999 are cut to 4 digits in the prepared structure; residues with such numbers keep Hydride's hydrogens`

**What it means.** HYDRA numbers the residues of each chain 1, 2, 3, … internally. A chain has more than 9999 residues (often a chain of waters), and the PDB file used by the MoleculeKit/pdb2pqr step stores only four digits of the residue number.

**Why it happens.** A very large chain in the input.

**Effect on the result.** Residues of this chain with internal numbers above 9999 do not get the hydrogen positions of the MoleculeKit/pdb2pqr hydrogen-bond optimisation (OH, SH and water hydrogens); they keep the positions Hydride gave them and are then relaxed like the others. The original residue numbers in the result are not affected.

**What you can do.** Usually nothing. If the hydrogen network of these residues matters, split the chain in the input.

### water.reference_mismatch

Example: `Some waters did not match their reference water; they keep the Hydride hydrogens`

**What it means.** Water hydrogens are normally taken from the MoleculeKit/pdb2pqr run (or, when recomputing an older job without that run's files, from the earlier result). Some waters had no partner in that reference (`unmatched_water_count`), or the partner's oxygen lay more than 0.1 Å away (`distant_water_count`). Up to ten examples of each are listed in the event data.

**Why it happens.** The reference structure differs from the current one for those waters, for example because waters were renumbered, removed or moved between the two.

**Effect on the result.** These waters keep the hydrogens Hydride placed. All waters are afterwards turned to their lowest-energy orientation, so the effect is usually small.

**What you can do.** Usually nothing.

### Hydrogens: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

These codes mean that an internal step of the hydrogen placement raised an error. The event data contain the exception and its traceback. Please report them on the GitHub issues page with the input structure.

- `hydrogens.relax_failed` (`Hydrogen relax failed; keeping the unrelaxed hydrogens`): the relaxation of rotatable hydrogens around the optimised hydrogen-bond network failed. The run continues with the hydrogens as placed; if the failure happened before partial charges were computed, the carboxyl/short-contact steps and the water orientation are skipped as well.
- `hydrogens.step_failed`: the in-plane placement of carboxyl hydrogens (`Carboxyl H placement failed; keeping the relaxed hydrogens`) or the rotation of hydrogens out of short contacts (`Short-contact H rotation failed; keeping the hydrogens`) failed. The hydrogens are reset to their positions before that step and the run continues.
- `polar_hydrogens.transfer_failed` (`Polar hydrogen transfer from MoleculeKit failed; keeping Hydride coordinates`): the OH and SH hydrogens from the MoleculeKit/pdb2pqr hydrogen-bond optimisation could not be copied. These hydrogens keep Hydride's positions and are relaxed with the others; the run continues.
- `histidine_optimisation.save_failed` (`Failed to save the optimised systemPrepare result`): the structure from the MoleculeKit/pdb2pqr run with hydrogen-bond optimisation could not be saved. Histidine tautomers are still taken from it; water hydrogens are then taken from the other MoleculeKit run and the OH/SH hydrogen transfer is skipped. The run continues.
- `water.coordinate_update_failed` (`MoleculeKit water coordinate update failed; keeping Hydride coordinates`): the water hydrogens could not be taken from the reference. Waters keep Hydride's hydrogens, are still oriented afterwards, and the run continues.
- `water.orientation_failed` (`Water orientation failed; keeping the water hydrogens`): the orientation of water molecules failed. The water hydrogens are reset to their positions before the step and the run continues.

## Hydrogen optimisation

These codes appear only when the Hydrogen optimisation setting is on. It runs PROPTIMUS RAPHAN (GFN-FF force field), which moves only the hydrogens of the final structure; heavy atoms are not changed (see [Settings](Settings) and [How it works](How-it-works)).

### hydrogen_optimisation.command_failed

Example: `Hydrogen optimisation failed, the structure keeps the hydrogen positions of the final hydrogenation`

**What it means.** RAPHAN produced no usable result. The `error` field of the event says why: RAPHAN ended with an error, wrote no result, or its output could not be matched safely to the structure (different number of atoms, missing or duplicated atoms, or a heavy atom moved by more than 0.002 Å).

**Why it happens.** RAPHAN cannot handle the structure, or an internal problem of the optimisation.

**Effect on the result.** The optimised result is a copy of the structure without optimisation: the hydrogens are as placed by HYDRA's own steps. The run itself finishes normally.

**What you can do.** Use the result as it is, or run the job again without Hydrogen optimisation. If the error persists, report it on the GitHub issues page with the input structure and the `error` text.

### hydrogen_optimisation.neutral_charges

Example: `Heavy atoms without a formal charge in the hydrogen optimisation are taken as neutral`

**What it means.** RAPHAN reads the formal charges from its input. The listed heavy atoms (`atoms`) had no formal charge from HYDRA and were passed as neutral. A second variant, `Formal charges not given to the hydrogen optimisation, every fragment is optimised as neutral`, means that no charges were passed at all.

**Why it happens.** An internal mismatch between the atoms of the structure and HYDRA's charge list; not expected in normal runs.

**Effect on the result.** The hydrogens near these atoms are optimised with a wrong charge, so their positions may be less accurate. The formal charges written in the result are not affected.

**What you can do.** Report it on the GitHub issues page.

### hydrogen_optimisation.hydrogens_not_optimised

Example: `Hydrogen optimisation did not converge for 3 residues; their hydrogens keep RAPHAN's last positions`

**What it means.** RAPHAN optimises the structure residue by residue. For the listed residues (`residues`: chain, residue number, residue name; no insertion code) the optimisation did not converge.

**Why it happens.** Difficult local environments, for example crowded regions, unusual ligands or close contacts in the input.

**Effect on the result.** The hydrogens of these residues are at RAPHAN's last positions, which may not be optimal. All other hydrogens are optimised.

**What you can do.** Inspect the hydrogens of the listed residues. If they look wrong, compare with a run without Hydrogen optimisation.

### hydrogen_optimisation.skipped

This code appears only in logs of old runs, made with a former optimisation program that is no longer used.

## Result file

These codes come from the last step, which writes the result file (MAIN_RESULT.cif or MAIN_RESULT.pdb): it restores the original numbering, B-factors, occupancies and metadata of the input and writes the formal charges and bonds. This step does not change coordinates or which atoms exist.

### output.duplicate_atom_keys

Example: `Duplicate atom keys with different formal charges, the first one is used`

**What it means.** Several atoms share the same identity (chain, residue number, insertion code, residue name, atom name) but received different formal charges; `conflicting_atom_count` gives their number. Each of them is written with the charge of the first.

**Why it happens.** Atoms with duplicate names within one residue in the input.

**Effect on the result.** The formal charge of some of these atoms may be wrong in the result file.

**What you can do.** Check the input for duplicate atom names in a residue, rename or remove them, and upload again.

### output.no_input_bfactors

Example: `No input B-factors, the B-factor column is left as written`

**What it means.** The B-factors of the input atoms, which HYDRA records at the start of the run, were not available when the result file was written.

**Why it happens.** Not expected in a normal run; the record of the input B-factors is missing from the job's files.

**Effect on the result.** The B-factor (and occupancy) columns are not restored from the input; they keep the values written by the hydrogenation step, and every atom gets occupancy 1.00.

**What you can do.** Run the job again from the original input. If the warning returns, report it on the GitHub issues page.

### output.bfactors_too_wide

Example: `B-factors too wide for the PDB format, written as 0.00`

**What it means.** Only for PDB results. Some B-factors (`atom_count` atoms) do not fit in the six characters of the PDB B-factor column (values of 1000 or more, or -100 or less), so they were written as 0.00.

**Why it happens.** The input contains such B-factors (for example values that are not real B-factors).

**Effect on the result.** These atoms have B-factor 0.00 in the result; coordinates and charges are not affected.

**What you can do.** Upload the structure as mmCIF, which has no width limit (an mmCIF input gives an mmCIF result).

### output.formal_charge_unmatched

Example: `Heavy atoms without a formal charge match, written as 0`

**What it means.** Some heavy atoms of the result file (`unmatched_heavy_atom_count`) could not be matched to a formal charge and were written with charge 0.

**Why it happens.** An internal mismatch between the atoms of the file and HYDRA's charge list; not expected.

**Effect on the result.** The formal charge of these atoms may be wrong in the result file.

**What you can do.** Report it on the GitHub issues page with the input structure.

### output.no_final_bonds

Example: `No final bond list: hydrogen B-factors written as 0.0`

**What it means.** The bond list of the final structure was not available, so HYDRA could not tell which heavy atom each hydrogen belongs to.

**Why it happens.** An internal problem; not expected in normal runs.

**Effect on the result.** All hydrogens get B-factor 0.0 and occupancy 0.0 instead of the values of their heavy atom. In an mmCIF result the bond categories (`_chem_comp_bond`, `_struct_conn`) are not rewritten.

**What you can do.** Report it on the GitHub issues page.

### output.atom_site_labels_orphan

Example: `atom_site labels without a parent in _entity / _struct_asym`

**What it means.** Only for mmCIF results. Some `label_entity_id` values of `_atom_site` are not defined in `_entity`, or some pairs of `label_asym_id` and `label_entity_id` are not listed in `_struct_asym` (`missing_entity_ids`, `missing_asym_entity_pairs`).

**Why it happens.** The labels and categories are copied from the input; the input already had this inconsistency, or atoms were added to a residue without an input counterpart.

**Effect on the result.** The atoms are written correctly; strict mmCIF validators may report the missing parent rows.

**What you can do.** Usually nothing. If a validator rejects the file, check the `_entity` and `_struct_asym` categories of the input.

### output.scheme_row_dropped

Example: `Input _pdbx_nonpoly_scheme row dropped: the residue is not in the result`

**What it means.** Only for mmCIF results. A row of the input's `_pdbx_nonpoly_scheme` or `_pdbx_branch_scheme` was not copied because its residue (given in the event data) is not in the result.

**Why it happens.** An earlier step removed the residue, most often a water removed during the handling of alternate locations or clashes (see the warnings of those steps).

**Effect on the result.** None beyond the missing row; the scheme stays consistent with the atoms.

**What you can do.** Nothing, unless the residue should not have been removed; then see the warning of the step that removed it.

### output.scheme_row_missing

Example: `Residue has no residue scheme row (no row added)`

**What it means.** Only for mmCIF results. A residue of the result (given in the event data) is not listed in any residue scheme category of the input (`_pdbx_poly_seq_scheme`, `_pdbx_nonpoly_scheme`, `_pdbx_branch_scheme`), and HYDRA does not add a row for it.

**Why it happens.** The input's scheme categories were incomplete, or the residue has a different identity in the result than in the input's schemes.

**Effect on the result.** The atoms of the residue are written normally; only the scheme row is missing.

**What you can do.** Usually nothing.

### output.poly_seq_scheme_blanked

Example: `Input _pdbx_poly_seq_scheme author fields set to '?': the residue is not in the result`

**What it means.** Only for mmCIF results. A polymer residue that the input modelled is not in the result, so its row in `_pdbx_poly_seq_scheme` is kept (the sequence does not change) but its author fields (`auth_seq_num`, `pdb_mon_id`, `auth_mon_id`) are set to `?`, the mark of an unmodelled residue.

**Why it happens.** An earlier step removed the residue, for example a residue that exists only in alternate locations that were not chosen.

**Effect on the result.** The residue appears as unmodelled in the sequence scheme.

**What you can do.** Look for the warning of the step that removed the residue.

### output.no_chem_comp

Example: `Input has no _chem_comp: _chem_comp_atom / _chem_comp_bond written without their parent`

**What it means.** Only for mmCIF results. The input mmCIF has no `_chem_comp` category, but the result gets `_chem_comp_atom` and `_chem_comp_bond`, whose rows refer to `_chem_comp`.

**Why it happens.** Some programs write mmCIF files without `_chem_comp`.

**Effect on the result.** The bond and atom information is complete; strict mmCIF validators may report the missing parent category.

**What you can do.** Usually nothing. If needed, add a `_chem_comp` category to the input and upload it again.

### output.chem_comp_not_in_ccd

Example: `_chem_comp fitted to the result comp_ids`

**What it means.** Only for mmCIF results. The `_chem_comp` category is fitted to the components of the result; components the input did not list get a row from the Chemical Component Dictionary (CCD) bundled with HYDRA. The components in `added_comp_ids_not_in_ccd` are not in that CCD, so their rows contain only the ID and `?` elsewhere. (The same event at level INFO, without such components, is normal.)

**Why it happens.** A component of the result is neither in the input's `_chem_comp` nor in the bundled CCD, for example a new or locally defined ligand.

**Effect on the result.** The `_chem_comp` row of the component has no name, type or formula.

**What you can do.** Usually nothing.

### output.chem_comp_inconsistent

Example: `Residues of the same comp_id differ in a bond type, the first one is written`

**What it means.** Only for mmCIF results. `_chem_comp_bond` and `_chem_comp_atom` describe each component once, but the copies of a component in the structure differ: in the order of a bond (this message), or in the element of an atom (`Residues of the same comp_id differ in an atom type_symbol, the first one is written`). The components are listed in `comp_ids`.

**Why it happens.** Copies of one component received different bond orders (for example different protonation or charge states), or the input gives different elements for the same atom name.

**Effect on the result.** The component-level categories describe the first copy only. The atoms, charges and coordinates of every copy are written correctly in `_atom_site`.

**What you can do.** Usually nothing. If you use `_chem_comp_bond` in further work, take the bond orders of the other copies from their own chemistry.

### output.chem_comp_atom_missing

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

Example: `atom_site / chem_comp_bond atoms missing from chem_comp_atom`

**What it means.** Only for mmCIF results. Some atoms of `_atom_site` or `_chem_comp_bond` have no row in `_chem_comp_atom` (`missing_atom_count`, `comp_ids`).

**Why it happens.** An internal error; this should not happen.

**Effect on the result.** The result file is written, but its `_chem_comp_atom` category is incomplete and validators may reject it.

**What you can do.** Report it on the GitHub issues page with the input structure.

### output.bonds_unmatched

Example: `Final bonds attached to the result atoms`

**What it means.** Only for mmCIF results. Some bonds of the final bond list (`unmatched_bond_count`) refer to atoms that were not found in the result file. (The same event at level INFO, with no unmatched bonds, is normal.)

**Why it happens.** An internal mismatch between the bond list and the atoms of the file; not expected.

**Effect on the result.** These bonds are missing from `_chem_comp_bond` and `_struct_conn` of the result.

**What you can do.** Report it on the GitHub issues page with the input structure.

### output.struct_conn_row_dropped

Example: `Input struct_conn row metalc3 dropped: partner atom O is not in the result`

**What it means.** Only for mmCIF results. A connection row of the input's `_struct_conn` (a disulfide, covalent link, metal coordination or hydrogen bond) names an atom that is not in the result, so the row was not copied. The event data give the partner's residue.

**Why it happens.** An earlier step removed the atom or its residue, for example a water removed during the handling of alternate locations, or a leaving atom of a covalently linked component.

**Effect on the result.** The connection is not listed in the result. Connections between atoms that are present are kept, and bonds HYDRA itself found are added.

**What you can do.** Nothing, unless the atom should not have been removed; then see the warning of the step that removed it.

### output.struct_conn_hydrogen_conflict

Example: `Copied struct_conn row disulf2: partner atom SG carries a hydrogen the bond forbids`

**What it means.** Only for mmCIF results. The input declares a disulfide bond, and the row is copied to the result, but in the result the sulfur atom carries a hydrogen, so it was treated as a free thiol.

**Why it happens.** HYDRA did not form this disulfide, for example because the two sulfur atoms are farther apart than the 3.5 Å HYDRA accepts for a declared disulfide.

**Effect on the result.** The result is inconsistent: `_struct_conn` lists the disulfide while the cysteine has an SH hydrogen. HYDRA does not change the chemistry here.

**What you can do.** Check the S–S distance in the input. If the disulfide is real, correct the geometry and upload again; if it is not, remove the `_struct_conn` row from the input.

### Result file: step failures

**Level:** error. Shown in the web app's Warnings list when it concerns one residue.

- `output.finalize_failed` (`Failed to finalize the result file`): writing the final result file (restoring numbering, B-factors, occupancies, metadata, formal charges and bonds) raised an error. The event data contain the exception and its traceback. The run fails and no result is produced. Report it on the GitHub issues page with the input structure.


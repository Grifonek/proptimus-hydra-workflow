"""Codes of the run log's WARNING and ERROR events.

Every WARNING and ERROR event carries one of these codes in its top-level "code"
field: one code per family of events, so a reader (the web app) can tell events apart
without matching their messages. Variants of a family differ in the message and in
"data". A code, once used, keeps its value: readers select events by it. The web app
imports EventCode through hydra_workflow.contract.
"""

from __future__ import annotations


class EventCode:
    # pipeline
    PIPELINE_FAILED = "pipeline.failed"
    RECOMPUTE_FAILED = "recompute.failed"

    # input structure and its metadata
    INPUT_UNSUPPORTED_SUFFIX = "input.unsupported_suffix"
    INPUT_DATA_BLOCKS_AMBIGUOUS = "input.data_blocks_ambiguous"
    INPUT_BLOCK_NAME_INVALID = "input.block_name_invalid"
    INPUT_DUPLICATE_ATOM_KEYS = "input.duplicate_atom_keys"
    INPUT_ATOM_SITE_WITHOUT_ID = "input.atom_site_without_id"
    INPUT_MULTIPLE_MODELS = "input.multiple_models"

    # alternate locations
    ALTLOC_RESIDUE_REMOVED = "altloc.residue_removed"
    ALTLOC_UNLABELLED_ALTERNATIVE_REMOVED = "altloc.unlabelled_alternative_removed"
    ALTLOC_LINKS_REMOVED = "altloc.links_removed"

    # PDBFixer
    PDBFIXER_ATOMS_ADDED = "pdbfixer.atoms_added"
    PDBFIXER_DUPLICATE_ATOMS_REMOVED = "pdbfixer.duplicate_atoms_removed"
    PDBFIXER_NO_CCD_TEMPLATE = "pdbfixer.no_ccd_template"
    PDBFIXER_FAILED = "pdbfixer.failed"

    # intermediate structure files and residue numbering
    STRUCTURE_ATOM_COUNT_CHANGED = "structure.atom_count_changed"
    STRUCTURE_CHAIN_ID_MAPPING = "structure.chain_id_mapping"
    STRUCTURE_ATOM_ID_RESET_FAILED = "structure.atom_id_reset_failed"
    STRUCTURE_ATOM_SERIAL_INVALID = "structure.atom_serial_invalid"
    RESIDUE_MAP_DISCONTINUITIES = "residue_map.discontinuities"
    RESIDUE_MAP_NORMALIZATION_FAILED = "residue_map.normalization_failed"
    RESIDUE_MAP_BUILD_FAILED = "residue_map.build_failed"
    RESIDUE_MAP_NO_INPUT_MATCH = "residue_map.no_input_match"

    # protein formal charges
    PROTEIN_CHARGES_FAILED = "protein.charges_failed"
    PROTEIN_CHARGE_PARTIAL_SUM_MISMATCH = "protein.charge_partial_sum_mismatch"
    PROTEIN_CHARGE_ARRAY_LENGTH = "protein.charge_array_length"
    PROTEIN_HYDRIDE_MASK_MISMATCH = "protein.hydride_mask_mismatch"

    # ligands and the curated ligand table
    LIGAND_EXTRACTION_FAILED = "ligand.extraction_failed"
    LIGAND_TABLE_PROBLEM = "ligand_table.problem"
    LIGAND_TABLE_INVALID_ATOM_CHARGE = "ligand_table.invalid_atom_charge"
    LIGAND_DIMORPHITE_PROBE_FAILED = "ligand.dimorphite_probe_failed"
    LIGAND_CHARGE_ASSIGNMENT_NOTE = "ligand.charge_assignment_note"
    LIGAND_CHARGE_BOND_ORDER_CONFLICT = "ligand.charge_bond_order_conflict"
    LIGAND_UNKNOWN_RESIDUE_SKIPPED = "ligand.unknown_residue_skipped"
    LIGAND_ATOM_MAPPING_INCOMPLETE = "ligand.atom_mapping_incomplete"
    LIGAND_NO_BOND_INFORMATION = "ligand.no_bond_information"
    LIGAND_UNASSIGNED = "ligand.unassigned"
    LIGAND_MISSING_HEAVY_ATOMS = "ligand.missing_heavy_atoms"
    LIGAND_MISSING_ATOMS_NOT_CHECKED = "ligand.missing_atoms_not_checked"
    LIGAND_CCD_TOPOLOGY_DIFFERS = "ligand.ccd_topology_differs"
    NUCLEOTIDE_PHOSPHATE_LEFT_NEUTRAL = "nucleotide.phosphate_left_neutral"

    # metal sites
    METAL_SITE_RULE = "metal_site.rule"
    METAL_SITE_HYDROGEN_ORIENTATION = "metal_site.hydrogen_orientation"
    METAL_SITE_METHOD_UNREADABLE = "metal_site.method_unreadable"
    METAL_SITE_UNIT_CELL_UNREADABLE = "metal_site.unit_cell_unreadable"
    METAL_SITE_PEOE_FAILED = "metal_site.peoe_failed"
    METAL_SITE_FAILED = "metal_site.failed"

    # covalent anchors and links
    COVALENT_ANCHOR_RULE = "covalent_anchor.rule"
    COVALENT_ANCHOR_SKIPPED = "covalent_anchor.skipped"
    COVALENT_ANCHOR_FAILED = "covalent_anchor.failed"
    COVALENT_LINK_VALENCE = "covalent_link.valence"
    COVALENT_LINK_BONDS_FAILED = "covalent_link.bonds_failed"
    COVALENT_LINK_VALENCE_CHECK_FAILED = "covalent_link.valence_check_failed"

    # inter-residue bonds
    DISULFIDE_INPUT_IGNORED = "disulfide.input_ignored"
    DISULFIDE_UNDECLARED_APPLIED = "disulfide.undeclared_applied"
    BONDS_DECLARED_BOND_DROPPED = "bonds.declared_bond_dropped"
    BONDS_UNDECLARED_CROSSLINK_APPLIED = "bonds.undeclared_crosslink_applied"
    BONDS_UNDECLARED_CONTACT_NOT_BONDED = "bonds.undeclared_contact_not_bonded"
    BOND_CORRECTION_SKIPPED = "bond_correction.skipped"

    # hydrogens
    HYDRIDE_WARNING = "hydride.warning"
    HYDRIDE_ATOM_WARNING = "hydride.atom_warning"
    HYDRIDE_WARNING_COUNT_MISMATCH = "hydride.warning_count_mismatch"
    RADICALS_NO_CCD = "radicals.no_ccd"
    RADICALS_NOT_FOUND = "radicals.not_found"
    VALENCE_IMPOSSIBLE = "valence.impossible"
    VALENCE_RADICAL = "valence.radical"
    HYDROGENS_TOO_CLOSE = "hydrogens.too_close"
    HYDROGENS_SHORT_HEAVY_CONTACTS = "hydrogens.short_heavy_contacts"
    HYDROGENS_SHORT_HH_CONTACTS = "hydrogens.short_hh_contacts"
    HYDROGENS_RELAX_FAILED = "hydrogens.relax_failed"
    HYDROGENS_STEP_FAILED = "hydrogens.step_failed"
    HYDROGENS_RESIDUE_NUMBERS_TRUNCATED = "hydrogens.residue_numbers_truncated"
    POLAR_HYDROGENS_TRANSFER_FAILED = "polar_hydrogens.transfer_failed"
    HISTIDINE_OPTIMISATION_SAVE_FAILED = "histidine_optimisation.save_failed"
    WATER_COORDINATE_UPDATE_FAILED = "water.coordinate_update_failed"
    WATER_REFERENCE_MISMATCH = "water.reference_mismatch"
    WATER_ORIENTATION_FAILED = "water.orientation_failed"
    HYDROGEN_OPTIMISATION_COMMAND_FAILED = "hydrogen_optimisation.command_failed"
    HYDROGEN_OPTIMISATION_NEUTRAL_CHARGES = "hydrogen_optimisation.neutral_charges"
    # no longer logged (missing obabel/xtb of the former optimiser); kept for stored run logs
    HYDROGEN_OPTIMISATION_SKIPPED = "hydrogen_optimisation.skipped"
    HYDROGEN_OPTIMISATION_HYDROGENS_NOT_OPTIMISED = "hydrogen_optimisation.hydrogens_not_optimised"

    # result file
    OUTPUT_FINALIZE_FAILED = "output.finalize_failed"
    OUTPUT_DUPLICATE_ATOM_KEYS = "output.duplicate_atom_keys"
    OUTPUT_NO_INPUT_BFACTORS = "output.no_input_bfactors"
    OUTPUT_BFACTORS_TOO_WIDE = "output.bfactors_too_wide"
    OUTPUT_FORMAL_CHARGE_UNMATCHED = "output.formal_charge_unmatched"
    OUTPUT_NO_FINAL_BONDS = "output.no_final_bonds"
    OUTPUT_ATOM_SITE_LABELS_ORPHAN = "output.atom_site_labels_orphan"
    OUTPUT_SCHEME_ROW_DROPPED = "output.scheme_row_dropped"
    OUTPUT_SCHEME_ROW_MISSING = "output.scheme_row_missing"
    OUTPUT_POLY_SEQ_SCHEME_BLANKED = "output.poly_seq_scheme_blanked"
    OUTPUT_NO_CHEM_COMP = "output.no_chem_comp"
    OUTPUT_CHEM_COMP_NOT_IN_CCD = "output.chem_comp_not_in_ccd"
    OUTPUT_CHEM_COMP_INCONSISTENT = "output.chem_comp_inconsistent"
    OUTPUT_CHEM_COMP_ATOM_MISSING = "output.chem_comp_atom_missing"
    OUTPUT_BONDS_UNMATCHED = "output.bonds_unmatched"
    OUTPUT_STRUCT_CONN_ROW_DROPPED = "output.struct_conn_row_dropped"
    OUTPUT_STRUCT_CONN_HYDROGEN_CONFLICT = "output.struct_conn_hydrogen_conflict"


ALL_EVENT_CODES = frozenset(
    value for name, value in vars(EventCode).items() if name.isupper()
)

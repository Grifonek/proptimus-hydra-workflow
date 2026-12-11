"""The output dir layout: every path of the output dir that another step, ``recompute`` or the
web app reads, as plain functions of the output dir, and the files that are not auxiliary.

Writers and readers both take their paths from here. The layout is part of the interface to the
web app (proptimus-hydra): a renamed or moved file needs a coordinated change there.
"""

from __future__ import annotations

from pathlib import Path

INPUT_METADATA_DIRNAME = "input_metadata"
HYDRIDE_DIRNAME = "hydride"
FORMAL_CHARGES_DIRNAME = "formal_charges"
MAIN_RESULTS_DIRNAME = "main_results"
ANALYSIS_DIRNAME = "analysis"

# input_metadata/: captured from the input, restored into the result (inherited by recompute)
RESIDUE_MAP_FILENAME = "residue_map.json"
PRESERVED_BLOCKS_FILENAME = "preserved_blocks.cif"
CRYST1_FILENAME = "cryst1.pdb"
PDB_RECORDS_FILENAME = "pdb_records.pdb"
DISULFIDES_FILENAME = "disulfides.json"
COVALENT_LINKS_FILENAME = "covalent_links.json"
ATOM_B_FACTORS_FILENAME = "atom_b_factors.json"
ATOM_ANISOTROP_FILENAME = "atom_anisotrop.json"

# hydride/: written by ligand hydrogenation, read by the protein charge step and final hydrogenation
SOURCE_STRUCTURE_STEM = "protein_w_hs_on_ligands"
HYDRIDE_MASK_FILENAME = "hydride_mask.npy"
LIGAND_CHARGES_FILENAME = "ligand_charges.npy"
CHAIN_ID_MAP_FILENAME = "chain_id_map.json"
DIMORPHITE_CHARGE_MASK_FILENAME = "dimorphite_charge_mask.npy"
INTERRESIDUAL_TARGETS_FILENAME = "interresidual_targets.json"
LIGAND_BONDS_FILENAME = "ligand_bonds.json"

# formal_charges/
PREPARED_STRUCTURE_FILENAME = "after_system_prepare.pdb"
OPTIMISED_STRUCTURE_FILENAME = "after_system_prepare_optimised.pdb"
CHARGE_SOURCES_FILENAME = "charge_sources.json"
HISTIDINE_TAUTOMERS_FILENAME = "histidine_tautomers.json"
FORMAL_CHARGES_FILENAME = "formal_charges.npy"

# main_results/
MAIN_RESULT_STEM = "MAIN_RESULT"

# analysis/
BENCHMARK_FILENAME = "benchmark.json"
RUN_LOG_FILENAME = "run_log.json"
MMCIF_VALIDATION_FILENAME = "mmcif_validation.json"

# the output dir itself: manifest of the command line (cli --manifest default)
MANIFEST_FILENAME = "result.json"


# --------- input_metadata/ ---------
def input_metadata_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME


def residue_map_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / RESIDUE_MAP_FILENAME


def preserved_blocks_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / PRESERVED_BLOCKS_FILENAME


def atom_b_factors_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / ATOM_B_FACTORS_FILENAME


def atom_anisotrop_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / ATOM_ANISOTROP_FILENAME


def cryst1_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / CRYST1_FILENAME


def pdb_records_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / PDB_RECORDS_FILENAME


def disulfides_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / DISULFIDES_FILENAME


def covalent_links_path(output_dir: str | Path) -> Path:
    return input_metadata_dir(output_dir) / COVALENT_LINKS_FILENAME


# --------- hydride/ ---------
def hydride_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / HYDRIDE_DIRNAME


def source_structure_path(output_dir: str | Path, structure_format: str) -> Path:
    """hydride/protein_w_hs_on_ligands.pdb|.cif: the source structure ("pdb" or "cif")"""

    return hydride_dir(output_dir) / f"{SOURCE_STRUCTURE_STEM}.{structure_format}"


def source_structure_candidates(output_dir: str | Path) -> tuple[Path, Path]:
    """The source structure paths recompute looks for, in this order"""

    return source_structure_path(output_dir, "pdb"), source_structure_path(output_dir, "cif")


def hydride_mask_path(output_dir: str | Path) -> Path:
    return hydride_dir(output_dir) / HYDRIDE_MASK_FILENAME


def ligand_charges_path(output_dir: str | Path) -> Path:
    return hydride_dir(output_dir) / LIGAND_CHARGES_FILENAME


def chain_id_map_path(output_dir: str | Path) -> Path:
    return hydride_dir(output_dir) / CHAIN_ID_MAP_FILENAME


def dimorphite_charge_mask_path(output_dir: str | Path) -> Path:
    return hydride_dir(output_dir) / DIMORPHITE_CHARGE_MASK_FILENAME


def interresidual_targets_path(output_dir: str | Path) -> Path:
    return hydride_dir(output_dir) / INTERRESIDUAL_TARGETS_FILENAME


def ligand_bonds_path(output_dir: str | Path) -> Path:
    return hydride_dir(output_dir) / LIGAND_BONDS_FILENAME


# --------- formal_charges/ ---------
def formal_charges_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / FORMAL_CHARGES_DIRNAME


def prepared_structure_path(output_dir: str | Path) -> Path:
    """formal_charges/after_system_prepare.pdb: the systemPrepare result"""

    return formal_charges_dir(output_dir) / PREPARED_STRUCTURE_FILENAME


def optimised_structure_path(output_dir: str | Path) -> Path:
    """formal_charges/after_system_prepare_optimised.pdb: the systemPrepare result with opt=True"""

    return formal_charges_dir(output_dir) / OPTIMISED_STRUCTURE_FILENAME


def charge_sources_path(output_dir: str | Path) -> Path:
    """formal_charges/charge_sources.json: the sources of the source structure's charges"""

    return formal_charges_dir(output_dir) / CHARGE_SOURCES_FILENAME


def histidine_tautomers_path(output_dir: str | Path) -> Path:
    return formal_charges_dir(output_dir) / HISTIDINE_TAUTOMERS_FILENAME


def formal_charges_path(output_dir: str | Path) -> Path:
    """formal_charges/formal_charges.npy: the source structure's final formal charges"""

    return formal_charges_dir(output_dir) / FORMAL_CHARGES_FILENAME


# --------- main_results/ ---------
def main_results_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / MAIN_RESULTS_DIRNAME


def main_result_path(output_dir: str | Path, result_format: str) -> Path:
    """main_results/MAIN_RESULT.pdb|.cif: the result ("pdb" or "cif")"""

    return main_results_dir(output_dir) / f"{MAIN_RESULT_STEM}.{result_format}"


def main_result_candidates(output_dir: str | Path) -> tuple[Path, Path]:
    return main_result_path(output_dir, "pdb"), main_result_path(output_dir, "cif")


def result_charge_sources_path(result_path: str | Path) -> Path:
    """charge_sources.json next to a result file: the sources of its charges, in its atom order"""

    return Path(result_path).parent / CHARGE_SOURCES_FILENAME


# --------- analysis/ ---------
def analysis_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / ANALYSIS_DIRNAME


def benchmark_path(output_dir: str | Path) -> Path:
    return analysis_dir(output_dir) / BENCHMARK_FILENAME


def run_log_path(output_dir: str | Path) -> Path:
    return analysis_dir(output_dir) / RUN_LOG_FILENAME


def mmcif_validation_path(output_dir: str | Path) -> Path:
    return analysis_dir(output_dir) / MMCIF_VALIDATION_FILENAME


def manifest_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / MANIFEST_FILENAME


# --------- files that are not auxiliary ---------
def not_auxiliary_files(
    output_dir: str | Path,
    result_path: str | Path,
    source_structure_path: str | Path,
    formal_charges_path: str | Path,
    normalized_input_path: str | Path | None = None,
) -> set[Path]:
    """The files of a finished run that ``--delete-auxiliary-files`` keeps: the web app uses them
    for viewing, logging, downloads and ``recompute``. Every other file is an auxiliary file.

    result_path, source_structure_path, formal_charges_path: as the run returned them;
    normalized_input_path: the normalised copy of the input, None if the run made none.
    """

    kept = [
        result_path,
        source_structure_path,
        formal_charges_path,
        prepared_structure_path(output_dir),
        optimised_structure_path(output_dir),
        charge_sources_path(output_dir),
        histidine_tautomers_path(output_dir),
        result_charge_sources_path(result_path),
        # inputs of a later recompute (hydra_workflow.recompute)
        chain_id_map_path(output_dir),
        dimorphite_charge_mask_path(output_dir),
        interresidual_targets_path(output_dir),
        ligand_bonds_path(output_dir),
        normalized_input_path,
        residue_map_path(output_dir),
        preserved_blocks_path(output_dir),
        atom_b_factors_path(output_dir),
        atom_anisotrop_path(output_dir),
        cryst1_path(output_dir),
        pdb_records_path(output_dir),
        disulfides_path(output_dir),
        covalent_links_path(output_dir),
        benchmark_path(output_dir),
        run_log_path(output_dir),
        mmcif_validation_path(output_dir),
    ]
    return {Path(path) for path in kept if path is not None}

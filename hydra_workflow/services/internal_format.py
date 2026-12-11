"""The internal structure format of the pipeline.

From PDBFixer on, every input goes through one code path in mmCIF: a PDB input is
converted right after the input metadata are captured (``MainRunner._run_steps``), a CIF input
is used as it is. mmCIF, not PDB, because PDB cannot hold every structure (one-character
chain IDs, atom serials up to 99,999).

The metadata steps (residue map, B-factors, ANISOU, CRYST1/SCALE, disulfides) still read the
input-format copy, so the PDB result restores the same PDB-specific data as before.
"""

from pathlib import Path

import gemmi

from hydra_workflow.output_layout import input_metadata_dir
from hydra_workflow.services.logger_services import logger

# the steps from PDBFixer on read and write this format
INTERNAL_SUFFIX = "cif"


def internal_cif_path(output_dir: str | Path, stem: str) -> Path:
    """input_metadata/<stem>.internal.cif: the internal copy of a PDB input (auxiliary file)."""

    return input_metadata_dir(output_dir) / f"{stem}.internal.cif"


def to_internal_format(structure_path: str, suffix: str, output_dir: str | Path) -> str:
    """mmCIF copy of a PDB input (input_metadata/<stem>.internal.cif), so PDB and CIF
    inputs take the same code path from PDBFixer on; a CIF input is used as it is."""

    if suffix == "pdb":
        return pdb_to_internal_cif(structure_path, output_dir)
    return structure_path


def pdb_to_internal_cif(pdb_path: str | Path, output_dir: str | Path) -> str:
    """Write the internal mmCIF copy of a PDB file and return its path.

    gemmi keeps the atom order and the author chain IDs, residue numbers, insertion
    codes, residue and atom names (``merge_chain_parts=False``: a chain split by TER or
    by other chains stays in file order). LINK/SSBOND become ``_struct_conn`` and CRYST1
    becomes ``_cell``/``_symmetry``; the CIF branch of PDBFixer copies them back over its
    output and biotite reads the inter-residue bonds from ``_struct_conn``. biotite is not
    used here: it drops the links.
    """

    source = Path(pdb_path)
    destination = internal_cif_path(output_dir, source.stem)
    destination.parent.mkdir(parents=True, exist_ok=True)

    structure = gemmi.read_structure(str(source), merge_chain_parts=False)
    # entities and label_asym_id / label_seq_id, as a deposited mmCIF has them
    structure.setup_entities()
    structure.assign_label_seq_id(False)
    document = structure.make_mmcif_document(gemmi.MmcifOutputGroups(True, auth_all=True))
    document.write_file(str(destination))

    logger.add(
        "Converted the PDB input to the internal mmCIF format",
        source_path=str(source),
        internal_path=str(destination),
        connection_count=len(structure.connections),
    )
    return str(destination)

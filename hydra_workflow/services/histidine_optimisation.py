"""His states from the pdb2pqr H-bond network optimisation (issue #2).

The MoleculeKit patch (README) turns pdb2pqr's optimisation off (opt=False) for the
charge runs, so they would give HID for every neutral His. One extra systemPrepare
run with opt=True on a copy of the whole structure picks the state of each His
(HID, HIE or HIP); only those states are taken from it, no flips. The prepared molecule
is also saved (OPTIMISED_STRUCTURE_FILENAME): the final Hydride step takes the H of the
optimised groups from it (services/polar_hydrogens.py, issue #12).
A structure that does not fit one systemPrepare input is prepared in the same chain chunks
as the charge run (services/system_prepare_chunks.py, issue #8).
The formal charges of ND1/NE2 are overwritten with the encoding of
protein_services.HISTIDINE_VARIANT_ATOM_CHARGES (HID = ND1 +1 / NE2 -1, HIE = 0 / 0,
HIP = +1 / 0). The metal-site step runs afterwards and overrides His at metal sites.
"""

import functools
from pathlib import Path

import numpy as np
from moleculekit.molecule import Molecule
from moleculekit.tools import preparation
from moleculekit.tools.preparation import systemPrepare

from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.residue_names import rename_heavy_water_for_system_prepare
from hydra_workflow.services.system_prepare_chunks import (
    Chunk,
    run_chunked_system_prepare,
    write_prepared_molecule,
)

HIS_NAMES = frozenset({"HIS", "HID", "HIE", "HIP"})
# in formal_charges/; kept by --delete-auxiliary-files and inherited by recomputes
OPTIMISED_STRUCTURE_FILENAME = "after_system_prepare_optimised.pdb"


def _residue_key(mol: Molecule, index: int) -> tuple[str, int, str]:
    return (str(mol.chain[index]).strip(), int(mol.resid[index]), str(mol.insertion[index]).strip())


def optimised_histidine_variants(
    structure_path: str,
    hydride_mask: np.ndarray,
    pH: float,
    output_path: str | None = None,
    chunks: list[Chunk] | None = None,
    chunk_dir: str | Path | None = None,
) -> tuple[Molecule, dict[tuple[str, int, str], str]]:
    """The source molecule and {(chain, resid, insertion): HID/HIE/HIP} from systemPrepare with opt=True.

    output_path: where the prepared molecule is written (a failed write is only logged).
    chunks: the chain chunks of the charge run (None: one whole-structure run); their
    prepared molecules are written to chunk_dir.
    """

    source = Molecule(str(structure_path))
    copy = source.copy()
    copy.charge[hydride_mask] = 0.0
    rename_heavy_water_for_system_prepare(copy)
    # systemPrepare has no opt argument: the patch sets it as a default of the private
    # _pdb2pqr (MoleculeKit 1.10.5, pinned), so only this call gets opt=True
    original_pdb2pqr = preparation._pdb2pqr
    preparation._pdb2pqr = functools.partial(original_pdb2pqr, opt=True)

    def prepare(molecule: Molecule) -> Molecule:
        return systemPrepare(
            molecule,
            verbose=False,
            pH=pH,
            hold_nonpeptidic_bonds=False,
            ignore_ns=True,
        )

    try:
        if chunks is None:
            prepared = prepare(copy)
        else:
            prepared = run_chunked_system_prepare(
                copy, chunks, prepare, "system_prepare_optimised", chunk_dir=chunk_dir
            )
    finally:
        preparation._pdb2pqr = original_pdb2pqr

    if output_path is not None:
        try:
            if chunks is None:
                prepared.write(str(output_path))
            else:
                # the charge run already warned about cut residue numbers
                write_prepared_molecule(prepared, output_path, warn=False)
        except Exception as exc:
            logger.add_exception(exc, message="Failed to save the optimised systemPrepare result")

    hydrogens: dict[tuple[str, int, str], set[str]] = {}
    for index in np.flatnonzero(np.isin(prepared.resname, list(HIS_NAMES))):
        hydrogens.setdefault(_residue_key(prepared, index), set()).add(str(prepared.name[index]).strip())

    variants = {}
    for key, names in hydrogens.items():
        has_hd1, has_he2 = "HD1" in names, "HE2" in names
        if has_hd1 or has_he2:
            variants[key] = "HIP" if has_hd1 and has_he2 else "HID" if has_hd1 else "HIE"
    return source, variants


def apply_optimised_histidine_states(
    structure_path: str,
    hydride_mask: np.ndarray,
    formal_charges: np.ndarray,
    variant_atom_charges: dict[tuple[str, str], int],
    pH: float,
    output_path: str | None = None,
    chunks: list[Chunk] | None = None,
    chunk_dir: str | Path | None = None,
) -> np.ndarray:
    """Formal charges with ND1/NE2 of every non-ligand His set from the optimised run.

    formal_charges is in the atom order of structure_path (as MoleculeKit reads it).
    chunks, chunk_dir: see optimised_histidine_variants.
    """

    source, variants = optimised_histidine_variants(
        structure_path, hydride_mask, pH, output_path, chunks=chunks, chunk_dir=chunk_dir
    )
    if source.numAtoms != len(formal_charges):
        raise ValueError(
            f"Atom count mismatch between {structure_path} ({source.numAtoms}) "
            f"and the formal charges ({len(formal_charges)})"
        )

    charges = np.array(formal_charges, dtype=float, copy=True)
    counts = {"HID": 0, "HIE": 0, "HIP": 0}
    for index in np.flatnonzero(np.isin(source.resname, list(HIS_NAMES)) & ~hydride_mask):
        atom_name = str(source.name[index]).strip()
        if atom_name not in ("ND1", "NE2"):
            continue
        variant = variants.get(_residue_key(source, index))
        if variant is None:
            continue
        charges[index] = float(variant_atom_charges[(variant, atom_name)])
        if atom_name == "ND1":
            counts[variant] += 1

    logger.add("Histidine states from the optimised H-bond network applied", **counts)
    return charges

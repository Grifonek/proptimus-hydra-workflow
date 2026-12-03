"""His states from the pdb2pqr H-bond network optimisation (issue #2).

The MoleculeKit patch (README) turns pdb2pqr's optimisation off (opt=False) for the
charge runs, so they would give HID for every neutral His. One extra systemPrepare
run with opt=True on a copy of the whole structure picks the state of each His
(HID, HIE or HIP); only those states are taken from it, no coordinates and no flips.
The formal charges of ND1/NE2 are overwritten with the encoding of
protein_services.HISTIDINE_VARIANT_ATOM_CHARGES (HID = ND1 +1 / NE2 -1, HIE = 0 / 0,
HIP = +1 / 0). The metal-site step runs afterwards and overrides His at metal sites.
"""

import functools

import numpy as np
from moleculekit.molecule import Molecule
from moleculekit.tools import preparation
from moleculekit.tools.preparation import systemPrepare

from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.residue_names import rename_heavy_water_for_system_prepare

HIS_NAMES = frozenset({"HIS", "HID", "HIE", "HIP"})


def _residue_key(mol: Molecule, index: int) -> tuple[str, int, str]:
    return (str(mol.chain[index]).strip(), int(mol.resid[index]), str(mol.insertion[index]).strip())


def optimised_histidine_variants(
    structure_path: str, hydride_mask: np.ndarray, pH: float
) -> tuple[Molecule, dict[tuple[str, int, str], str]]:
    """The source molecule and {(chain, resid, insertion): HID/HIE/HIP} from systemPrepare with opt=True."""

    source = Molecule(str(structure_path))
    copy = source.copy()
    copy.charge[hydride_mask] = 0.0
    rename_heavy_water_for_system_prepare(copy)
    # systemPrepare has no opt argument: the patch sets it as a default of the private
    # _pdb2pqr (MoleculeKit 1.10.5, pinned), so only this call gets opt=True
    original_pdb2pqr = preparation._pdb2pqr
    preparation._pdb2pqr = functools.partial(original_pdb2pqr, opt=True)
    try:
        prepared = systemPrepare(
            copy,
            verbose=False,
            pH=pH,
            hold_nonpeptidic_bonds=False,
            ignore_ns=True,
        )
    finally:
        preparation._pdb2pqr = original_pdb2pqr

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
) -> np.ndarray:
    """Formal charges with ND1/NE2 of every non-ligand His set from the optimised run.

    formal_charges is in the atom order of structure_path (as MoleculeKit reads it).
    """

    source, variants = optimised_histidine_variants(structure_path, hydride_mask, pH)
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

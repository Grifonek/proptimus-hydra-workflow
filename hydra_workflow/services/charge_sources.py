"""Per-atom source of the formal charges: the tool or data that assigned each
atom's charge. Shown in the result viewer, it does not change any result.

Stored as JSON {"labels": [...], "codes": [...]}: one code per atom, an index
into labels, or NO_SOURCE (-1) for hydrogens and unmatched atoms. Labels are
only appended, so the labels of an older file are a prefix of the current ones.
"Empirical rule" marks atoms whose charge a metal-site rule changed
(services/metal_services.py), "Covalent rule" atoms whose charge a
covalent-anchor rule changed (services/covalent_services.py). "Cofactor table" marks atoms of residues charged
from the cofactor table (data/cofactor_charges_v1.json). "Unassigned" marks
atoms of residues handled by the ligand step that no table, CCD or
Dimorphite-DL assignment reached (charge 0); one the protein step gives a
non-zero charge is "MoleculeKit" again (unassigned_to_moleculekit).
- formal_charges/charge_sources.json: hydride source atom order, like
  formal_charges.npy; inherited and updated by manual recomputes.
- charge_sources.json next to the result file: result file atom order, read
  by the viewer.
"""

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from hydra_workflow.services.input_metadata import HYDROGEN_ELEMENTS


CHARGE_SOURCES_FILENAME = "charge_sources.json"

MOLECULEKIT = 0
CURATED_TABLE = 1
CCD = 2
DIMORPHITE = 3
MANUAL = 4
EMPIRICAL_RULE = 5
COFACTOR_TABLE = 6
UNASSIGNED = 7
COVALENT_RULE = 8
NO_SOURCE = -1
# append only: the labels of an older file must stay a prefix of these
CHARGE_SOURCE_LABELS = (
    "MoleculeKit", "Curated table", "CCD", "Dimorphite-DL", "Manual", "Empirical rule",
    "Cofactor table", "Unassigned", "Covalent rule",
)


def hydrogen_mask(elements: Iterable[object]) -> np.ndarray:
    return np.asarray(
        [str(element).strip().upper() in HYDROGEN_ELEMENTS for element in elements],
        dtype=bool,
    )


def build_charge_sources(
    elements: Iterable[object],
    ligand_mask: np.ndarray,
    curated_mask: np.ndarray,
    dimorphite_mask: np.ndarray,
    cofactor_mask: np.ndarray | None = None,
    unassigned_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Source per atom after the ligand stage. Ligand atoms (ligand_mask) come
    from the cofactor table (cofactor_mask), the curated table, from
    Dimorphite-DL (dimorphite_mask) or else from the CCD; atoms of ligand-step
    residues nothing assigned (unassigned_mask) are Unassigned; every other
    heavy atom gets its charge from MoleculeKit in the protein stage.
    Hydrogens have no source."""

    ligand_mask = np.asarray(ligand_mask, dtype=bool)
    codes = np.full(ligand_mask.shape[0], MOLECULEKIT, dtype=int)
    codes[ligand_mask] = CCD
    codes[ligand_mask & np.asarray(dimorphite_mask, dtype=bool)] = DIMORPHITE
    codes[ligand_mask & np.asarray(curated_mask, dtype=bool)] = CURATED_TABLE
    if cofactor_mask is not None:
        codes[ligand_mask & np.asarray(cofactor_mask, dtype=bool)] = COFACTOR_TABLE
    if unassigned_mask is not None:
        codes[np.asarray(unassigned_mask, dtype=bool)] = UNASSIGNED
    codes[hydrogen_mask(elements)] = NO_SOURCE
    return codes


def unassigned_to_moleculekit(codes: np.ndarray | None, charges: np.ndarray) -> np.ndarray | None:
    """Unassigned atoms the protein step (MoleculeKit) gave a non-zero charge
    take MoleculeKit as their source"""

    if codes is None:
        return None
    codes = np.asarray(codes, dtype=int).copy()
    charges = np.asarray(charges, dtype=float)
    if charges.shape[0] == codes.shape[0]:
        codes[(codes == UNASSIGNED) & (charges != 0)] = MOLECULEKIT
    return codes


def write_charge_sources(path: str | Path, codes: Iterable[int]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "labels": list(CHARGE_SOURCE_LABELS),
                "codes": [int(code) for code in codes],
            },
            file,
        )


def load_charge_sources(path: str | Path) -> np.ndarray | None:
    """Codes of a charge_sources.json; None when the file is missing or invalid.
    A file written before a label was added (a prefix of the labels) is valid."""

    try:
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    labels = payload.get("labels")
    if (
        not isinstance(labels, list)
        or not labels
        or labels != list(CHARGE_SOURCE_LABELS[:len(labels)])
    ):
        return None
    codes = payload.get("codes")
    if not isinstance(codes, list) or not all(isinstance(code, int) for code in codes):
        return None
    return np.asarray(codes, dtype=int)

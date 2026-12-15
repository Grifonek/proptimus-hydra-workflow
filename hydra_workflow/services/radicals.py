"""Radical centres of hetero residues.

A component of the Chemical Component Dictionary (CCD) is a radical if it
has an odd number of electrons (sum of the atomic numbers minus the sum of
the formal charges of its definition), e.g. nitric oxide (NO), nitrogen
dioxide (2NO) or a nitroxide spin label (MTN). Its radical centre is the atom
whose usual valence the CCD definition leaves unsatisfied: no hydrogen, and
fewer bonds (sum of bond orders) than its valence for its formal charge,
e.g. the N of N=O or the O of N-O*. Hydride derives the hydrogens from formal
charges and bond orders, which cannot express an unpaired electron, so it
would turn such an atom into an X-H group (NO into HNO). The final hydrogen
step gives radical centres no hydrogen.

The definition is the component's record in the pinned CCD file
(``HYDRA_CCD_PATH``): elements, formal charges, bonds with their
(Kekulé) orders and hydrogens. The record has no atom names; they come from
biotite's CCD only when it has the same atoms and bonds as the record
(services/ccd_templates.py), and the atoms of a residue are
matched by these names. Atoms of canonical amino acids, water, components
without a record in the pinned CCD and components with metals or other
elements outside _ATOMIC_NUMBER (whose electron count the definition does
not fix) are never radical centres.
"""

from __future__ import annotations

import functools

import biotite.structure as struc
import numpy as np

from hydra_workflow.services.ccd_records import ccd_records, normalize_ccd_name
from hydra_workflow.services.ccd_templates import sdf_atom_names
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger

__all__ = ["radical_atom_mask", "radical_atom_names"]

_CANONICAL = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})
_WATER = frozenset({"HOH", "DOD", "WAT", "H2O", "D2O", "SOL", "TIP", "TIP3"})
#: Bond orders of the MOL block bond types; any other type (aromatic without
#: Kekulé order, 'any') leaves the order of the atom's bonds undefined.
_ORDER = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3, "QUADRUPLE": 4}
#: Valence of the closed-shell neutral atom; a formal charge q changes it to
#: v + q (N, O, S, Se, halogens), 3 - q (B) or 4 - |q| (C).
_VALENCE = {"N": 3, "O": 2, "S": 2, "SE": 2, "F": 1, "CL": 1, "BR": 1, "I": 1}
#: Atomic numbers of the non-metal elements of organic components.
_ATOMIC_NUMBER = {
    "H": 1, "D": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "SI": 14, "P": 15, "S": 16,
    "CL": 17, "AS": 33, "SE": 34, "BR": 35, "TE": 52, "I": 53,
}


def _expected_bonds(element: str, charge: int) -> int | None:
    if element == "C":
        return 4 - abs(charge)
    if element == "B":
        return 3 - charge
    if element in _VALENCE:
        return _VALENCE[element] + charge
    return None


@functools.lru_cache(maxsize=None)
def _radical_centres(res_name: str, ccd_path: str) -> tuple[frozenset[str], str]:
    """Names of the radical centres of ``res_name`` in the pinned CCD, and the reason
    when the component has radical centres that cannot be named."""

    from rdkit import Chem, rdBase

    if res_name in _CANONICAL or res_name in _WATER:
        return frozenset(), ""
    records = ccd_records(ccd_path, [normalize_ccd_name(res_name)])
    if not records:
        return frozenset(), ""
    # the CCD records are tagged 2D with 3D coordinates: RDKit warns once per record
    with rdBase.BlockLogs():
        mol = Chem.MolFromMolBlock(records[0], sanitize=False, removeHs=False)
    if mol is None:
        return frozenset(), ""
    atoms = list(mol.GetAtoms())
    elements = [atom.GetSymbol().strip().upper() for atom in atoms]
    if any(element not in _ATOMIC_NUMBER for element in elements):
        return frozenset(), ""
    charges = [atom.GetFormalCharge() for atom in atoms]
    if (sum(_ATOMIC_NUMBER[e] for e in elements) - sum(charges)) % 2 == 0:
        return frozenset(), ""

    centres = []
    for i, atom in enumerate(atoms):
        expected = _expected_bonds(elements[i], charges[i])
        if expected is None:
            continue
        order_sum, hydrogens, defined = 0, 0, True
        for bond in atom.GetBonds():
            if elements[bond.GetOtherAtomIdx(i)] in ("H", "D"):
                hydrogens += 1
                continue
            order = _ORDER.get(str(bond.GetBondType()))
            if order is None:
                defined = False
                break
            order_sum += order
        if defined and hydrogens == 0 and order_sum < expected:
            centres.append(i)
    if not centres:
        return frozenset(), ""

    graph_elements = ["H" if element in ("D", "T") else element for element in elements]
    bonds = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}
    named, reason = sdf_atom_names(res_name, graph_elements, bonds)
    if named is None:
        return frozenset(), reason
    names = named[0]
    return frozenset(names[i] for i in centres), ""


def radical_atom_names(res_name: str, ccd_path: str) -> frozenset[str]:
    """Names of the radical centres in the pinned CCD definition of ``res_name``.

    The component must have an odd number of electrons; an atom of it is a
    radical centre if the CCD gives it no hydrogen and the sum of its bond
    orders is smaller than its valence for its formal charge. Atoms with a
    bond of unspecified order (aromatic without Kekulé order, 'any') are
    never counted.
    """
    return _radical_centres(str(res_name), str(ccd_path))[0]


def radical_atom_mask(atoms: struc.AtomArray, ccd_path: str) -> np.ndarray:
    """Boolean mask of the radical centres of hetero residues in ``atoms``
    (see :func:`radical_atom_names`), from the pinned CCD file ``ccd_path``.
    A radical component whose atoms cannot be named gets a WARNING and no mask."""
    mask = np.zeros(atoms.array_length(), dtype=bool)
    if atoms.array_length() == 0:
        return mask
    res_names = atoms.res_name
    for res_name in sorted(set(np.unique(res_names).tolist()) - _CANONICAL - _WATER):
        names, reason = _radical_centres(str(res_name), str(ccd_path))
        if reason:
            logger.add(
                f"Radical centres of {res_name} not found: {reason}",
                level="WARNING",
                residue_name=str(res_name),
                code=EventCode.RADICALS_NOT_FOUND,
            )
        if names:
            mask |= (res_names == res_name) & np.isin(atoms.atom_name, list(names))
    return mask

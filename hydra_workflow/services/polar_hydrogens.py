"""Polar-hydrogen network of the final Hydride step.

Hydride places every hydrogen; the groups pdb2pqr optimises get their H from the
MoleculeKit systemPrepare run with opt=True (formal_charges/after_system_prepare_optimised.pdb,
written by histidine_optimisation). Order in HydrideService.add_hs_with_hydride:

1. water H (and O) from that run (HydrideService.apply_system_prepare_water_coordinates),
   then the OH/SH H of Ser/Thr/Tyr/Cys, ASH/GLH and C-terminal COOH
   (transfer_optimised_hydrogens): only the X-H direction, at the bond length Hydride placed
   (pdb2pqr puts every X-H at 1.00 A), only when both structures have the same number
   of H on the same parent heavy atom (residue key + position, not name: pdb2pqr swaps the
   names of the carboxyl O);
2. rule H1 at metal sites (metal_services.place_metal_site_hydrogens);
3. relax_polar_network: hydride.relax_hydrogen with the transferred H and the H1 donors
   frozen; transferred H that still clash are freed for a second relax; then the waters
   turned to their lowest-energy orientation against all neighbouring atoms
   (water_orientation.orient_waters; Hydride's relax never moves a water H). Before
   the waters, the carboxyl H not transferred are set syn or anti in the plane and rotatable H
   are turned out of short contacts (rotatable_hydrogens). H...heavy contacts under
   SHORT_H_HEAVY and H...H contacts under CLASH_DISTANCE still left are reported as one WARNING
   each. Heavy atoms never move.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydride
import numpy as np
from moleculekit.molecule import Molecule
from scipy.spatial import cKDTree

from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.metal_protonation import metal_aware_partial_charges
from hydra_workflow.services.residue_names import standard_residue_name
from hydra_workflow.services.rotatable_hydrogens import (
    SHORT_H_HEAVY,
    clear_short_contacts,
    place_carboxyl_hydrogens,
    short_heavy_contacts,
)
from hydra_workflow.services.system_prepare_chunks import prepared_chain_ids
from hydra_workflow.services.water_orientation import orient_waters

CLASH_DISTANCE = 1.5  # Angstrom, H...H contacts of different parent heavy atoms
MOLECULEKIT_PARENT_DISTANCE = 1.3  # Angstrom, nearest heavy atom of an H in the MoleculeKit file
SAME_POSITION = 0.01  # Angstrom, a MoleculeKit heavy atom this close to ours is the same atom

AMINO_ACIDS = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})
# parents of the H pdb2pqr optimises (Alcoholic, Carboxylic incl. CTR); water is handled apart
_OPTIMISED_PARENT_ELEMENTS = frozenset({"O", "S"})


def _is_hydrogen(elements: np.ndarray) -> np.ndarray:
    return np.isin(np.char.upper(np.char.strip(elements.astype(str))), ["H", "D"])


def hydrogen_parents(atoms: Any) -> np.ndarray:
    """Bonded heavy atom of every H of atoms (-1 for heavy atoms and unbonded H)."""

    parents = np.full(atoms.array_length(), -1, dtype=int)
    if atoms.bonds is None:
        return parents
    is_h = _is_hydrogen(atoms.element)
    for i, j, _ in atoms.bonds.as_array():
        if is_h[i] and not is_h[j]:
            parents[i] = j
        elif is_h[j] and not is_h[i]:
            parents[j] = i
    return parents


def _residue_key(chain: Any, resid: Any, insertion: Any) -> tuple[str, int, str]:
    return (str(chain).strip(), int(resid), str(insertion).strip())


def transfer_optimised_hydrogens(atoms: Any, optimised_structure_path: str | Path) -> np.ndarray:
    """Turn the H of optimised OH/SH groups to the MoleculeKit opt=True result, in place.

    Each H takes the direction of its MoleculeKit counterpart from the parent and keeps its
    own (Hydride, CCD) bond length; a group whose MoleculeKit H sits on the parent is kept.

    Returns the indices of the transferred H. Waters are not handled here.
    """

    molecule = Molecule(str(optimised_structure_path))
    coords = np.asarray(molecule.coords)
    if coords.ndim == 3:
        coords = coords[:, :, molecule.frame]
    mk_is_h = _is_hydrogen(np.asarray(molecule.element))
    insertion = getattr(molecule, "insertion", np.full(molecule.numAtoms, "", dtype=str))
    # full chain ID from SEGID when set in a PDB file (chunked path), else the
    # chain column; MoleculeKit fills SEGID of an mmCIF from label_asym_id
    if Path(optimised_structure_path).suffix.lower() == ".pdb":
        mk_chains = prepared_chain_ids(molecule)
    else:
        mk_chains = np.asarray(molecule.chain, dtype=object)

    # residue key -> {parent heavy atom: H indices} of the MoleculeKit result. The parent is
    # matched to ours by position, not by name: pdb2pqr swaps the names of the two carboxyl O
    # when it protonates the first one (OE1/OD1/O), so that its H stays on OE2/OD2/OXT
    mk_heavy = np.flatnonzero(~mk_is_h)
    mk_hydrogens: dict[tuple[str, int, str], dict[int, list[int]]] = {}
    if len(mk_heavy) and mk_is_h.any():
        tree = cKDTree(coords[mk_heavy])
        h_indices = np.flatnonzero(mk_is_h)
        distances, nearest = tree.query(coords[h_indices], distance_upper_bound=MOLECULEKIT_PARENT_DISTANCE)
        for h_index, distance, k in zip(h_indices, distances, nearest):
            if not np.isfinite(distance):
                continue
            parent = int(mk_heavy[k])
            key = _residue_key(mk_chains[parent], molecule.resid[parent], insertion[parent])
            mk_hydrogens.setdefault(key, {}).setdefault(parent, []).append(int(h_index))

    parents = hydrogen_parents(atoms)
    elements = np.char.upper(np.char.strip(atoms.element.astype(str)))
    hydride_hydrogens: dict[int, list[int]] = {}
    for h_index in np.flatnonzero(parents >= 0):
        hydride_hydrogens.setdefault(int(parents[h_index]), []).append(int(h_index))

    transferred: list[int] = []
    skipped = 0
    for parent, h_list in sorted(hydride_hydrogens.items()):
        if elements[parent] not in _OPTIMISED_PARENT_ELEMENTS:
            continue
        if standard_residue_name(str(atoms.res_name[parent])) not in AMINO_ACIDS:
            continue
        key = _residue_key(atoms.chain_id[parent], atoms.res_id[parent], atoms.ins_code[parent])
        mk_parent, mk_list = None, None
        for candidate, mk_h in mk_hydrogens.get(key, {}).items():
            if np.linalg.norm(coords[candidate] - atoms.coord[parent]) <= SAME_POSITION:
                mk_parent, mk_list = candidate, mk_h
                break
        if mk_list is None or len(mk_list) != len(h_list):
            skipped += 1
            continue
        h_list = sorted(h_list, key=lambda index: (str(atoms.atom_name[index]), index))
        mk_list = sorted(mk_list, key=lambda index: (str(molecule.name[index]), index))
        # only the direction comes from pdb2pqr, which puts every X-H at 1.00 A; the bond
        # length stays the one Hydride placed from the CCD (S-H 1.34 A, O-H 0.96 A)
        directions = coords[mk_list] - coords[mk_parent]
        norms = np.linalg.norm(directions, axis=1)
        if not np.all(np.isfinite(directions)) or not np.all(norms > 0):
            skipped += 1
            continue
        lengths = np.linalg.norm(atoms.coord[h_list] - atoms.coord[parent], axis=1)
        atoms.coord[h_list] = atoms.coord[parent] + directions / norms[:, None] * lengths[:, None]
        transferred.extend(h_list)

    logger.add(
        "Polar hydrogens updated from the optimised MoleculeKit H-bond network",
        transferred_hydrogen_count=len(transferred),
        kept_hydride_group_count=skipped,
    )
    return np.asarray(sorted(transferred), dtype=int)


def hydrogen_clashes(atoms: Any, parents: np.ndarray | None = None) -> list[tuple[int, int, float]]:
    """H...H pairs closer than CLASH_DISTANCE whose parent heavy atoms differ."""

    if parents is None:
        parents = hydrogen_parents(atoms)
    h_indices = np.flatnonzero(_is_hydrogen(atoms.element))
    if len(h_indices) < 2:
        return []
    coords = np.asarray(atoms.coord[h_indices], dtype=float)
    own = np.where(parents[h_indices] >= 0, parents[h_indices], h_indices)
    clashes = []
    for a, b in sorted(cKDTree(coords).query_pairs(CLASH_DISTANCE)):
        if own[a] == own[b]:
            continue
        i, j = int(h_indices[a]), int(h_indices[b])
        clashes.append((i, j, float(np.linalg.norm(coords[a] - coords[b]))))
    return clashes


RELAX_CHUNK = 10  # iterations between two energy checks
RELAX_MAX_ITERATIONS = 1000  # safety limit


def _relax(atoms: Any, partial: np.ndarray, frozen_parents: np.ndarray) -> None:
    """hydride.relax_hydrogen until the energy stops decreasing.

    Hydride stops only when no hydrogen moves; on some structures (8RK1, 3Q3L) hydrogens
    keep swapping between states of equal energy and it never returns. So it runs in
    chunks of RELAX_CHUNK iterations and stops at the first chunk that does not lower the
    energy (or when Hydride converges), at most RELAX_MAX_ITERATIONS. Deterministic.
    """

    mask = np.ones(atoms.array_length(), dtype=bool)
    mask[frozen_parents] = False
    for _ in range(0, RELAX_MAX_ITERATIONS, RELAX_CHUNK):
        # no box: CRYST1 periodicity on an asymmetric unit would be wrong
        coords, energies = hydride.relax_hydrogen(
            atoms,
            iterations=RELAX_CHUNK,
            mask=mask,
            partial_charges=partial,
            return_energies=True,
        )
        atoms.coord = coords
        if len(energies) < RELAX_CHUNK or not energies[-1] < energies[0]:
            break


def relax_polar_network(
    atoms: Any,
    transferred_hydrogens: np.ndarray,
    metal_donors: list[int] | np.ndarray,
    identity: Any,
    water_mask: np.ndarray | None = None,
) -> None:
    """Relax every rotatable terminal group around the fixed network, in place.

    atoms carries the formal-charge annotation. identity (metal_services._Identity)
    labels the remaining contacts with their original residue identities. water_mask:
    atoms of water residues, oriented after the relax (metal donors keep their H).
    """

    parents = hydrogen_parents(atoms)
    transferred_hydrogens = np.asarray(transferred_hydrogens, dtype=int)
    metal_donors = np.asarray(metal_donors, dtype=int)
    transferred_parents = np.unique(parents[transferred_hydrogens[parents[transferred_hydrogens] >= 0]])

    partial = None
    try:
        partial = metal_aware_partial_charges(atoms, np.asarray(atoms.charge, dtype=float))
        _relax(atoms, partial, np.union1d(transferred_parents, metal_donors).astype(int))

        # transferred H that still clash are freed for a second relax
        transferred_set = set(transferred_hydrogens.tolist())
        clashing_parents = {
            int(parents[h])
            for i, j, _ in hydrogen_clashes(atoms, parents)
            for h in (i, j)
            if h in transferred_set and parents[h] >= 0
        }
        if clashing_parents:
            still_frozen = np.setdiff1d(transferred_parents, list(clashing_parents))
            _relax(atoms, partial, np.union1d(still_frozen, metal_donors).astype(int))
        logger.add(
            "Hydrogens relaxed around the optimised H-bond network",
            frozen_transferred_group_count=int(len(transferred_parents)),
            frozen_metal_donor_count=int(len(metal_donors)),
            freed_clashing_group_count=len(clashing_parents),
        )
    except Exception as exc:
        logger.add_exception(exc, message="Hydrogen relax failed; keeping the unrelaxed hydrogens", code=EventCode.HYDROGENS_RELAX_FAILED)

    # carboxyl H in the plane, rotatable H out of short contacts
    if partial is None:
        logger.add("Carboxyl and short-contact H placement skipped: no partial charges")
    else:
        kept = np.union1d(transferred_hydrogens, np.flatnonzero(np.isin(parents, metal_donors)))
        for step, args, failure in (
            (place_carboxyl_hydrogens, (kept,), "Carboxyl H placement failed; keeping the relaxed hydrogens"),
            (clear_short_contacts, (metal_donors,), "Short-contact H rotation failed; keeping the hydrogens"),
        ):
            coords = atoms.coord.copy()
            try:
                step(atoms, partial, parents, *args)
            except Exception as exc:
                atoms.coord = coords
                logger.add_exception(exc, message=failure, code=EventCode.HYDROGENS_STEP_FAILED)

    # waters last, against every other atom (Hydride's relax never moves a water H)
    if partial is None and water_mask is not None and np.any(water_mask):
        logger.add("Water orientation skipped: no partial charges; keeping the water hydrogens")
    elif partial is not None and water_mask is not None and np.any(water_mask):
        coords = atoms.coord.copy()
        try:
            orient_waters(atoms, partial, np.asarray(water_mask, dtype=bool), parents, metal_donors)
        except Exception as exc:
            atoms.coord = coords
            logger.add_exception(exc, message="Water orientation failed; keeping the water hydrogens", code=EventCode.WATER_ORIENTATION_FAILED)

    contacts = short_heavy_contacts(atoms, parents)
    if contacts:
        logger.add_warning(
            f"{len(contacts)} H...heavy-atom contacts under {SHORT_H_HEAVY} A remain after the "
            "hydrogen placement (mostly H between input heavy atoms that are already too close)",
            contact_count=len(contacts),
            contacts=[
                {
                    "hydrogen": identity.label(i),
                    "heavy_atom": identity.label(j),
                    "distance": round(distance, 2),
                }
                for i, j, distance in contacts
            ],
            code=EventCode.HYDROGENS_SHORT_HEAVY_CONTACTS,
        )

    clashes = hydrogen_clashes(atoms, parents)
    if clashes:
        logger.add_warning(
            f"{len(clashes)} H...H contacts under {CLASH_DISTANCE} A remain after the hydrogen relax",
            contact_count=len(clashes),
            contacts=[
                {
                    "atom_1": identity.label(i),
                    "atom_2": identity.label(j),
                    "distance": round(distance, 2),
                }
                for i, j, distance in clashes
            ],
            code=EventCode.HYDROGENS_SHORT_HH_CONTACTS,
        )

"""
Hydrogens at metal sites (rules H1-H3), used by the final Hydride step of the
workflow (run and recompute).

* H1 :func:`orient_metal_site_hydrogens` turns the hydrogens of metal-bound
  water, hydroxide, rotatable X-H groups and secondary amines away from the
  metal, with the partial charges of :func:`metal_aware_partial_charges`;
* H2 :func:`check_metal_site_hydrogens` lists hydrogens that still point at a
  coordinated metal;
* H3 :func:`extended_fragment_library` adds Hydride fragments for protonation
  states set by the metal-site rules that the standard library lacks.
"""

from __future__ import annotations

import warnings

import biotite.structure as struc
import biotite.structure.info as info
import hydride
import numpy as np
from biotite.structure import BondType

from .data import DEFAULT_MIN_H_ANGLE, H_POINTING_MAX_ANGLE, METAL_CLASS

__all__ = [
    "metal_aware_partial_charges",
    "orient_metal_site_hydrogens",
    "check_metal_site_hydrogens",
    "extended_fragment_library",
]

_COULOMB = 332.0637  # kcal/mol * A / e^2
_K_REP = 50.0        # kcal/mol/A^2, soft repulsion (rule H1)
_VALENCE = {"O": 2, "N": 3, "S": 2, "SE": 2}


def metal_aware_partial_charges(atoms: struc.AtomArray, charges) -> np.ndarray:
    """PEOE partial charges with metals represented by their formal charge (H1).

    ``charges`` are the formal charges in ``atoms`` order. Atoms without PEOE
    parameters get 0.
    """
    charges = np.rint(np.asarray(charges, dtype=float)).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # biotite uses the given formal charges as a float32 buffer
        partial = struc.partial_charges(atoms, charges=charges.astype(np.float32))
    partial = np.nan_to_num(np.asarray(partial, dtype=float), nan=0.0)
    elements = np.char.upper(atoms.element.astype(str))
    metal = np.isin(elements, list(METAL_CLASS))
    partial[metal] = charges[metal]
    return partial


def extended_fragment_library(atoms: struc.AtomArray, changed_mask):
    """Hydride's standard library plus fragments for rule-set states (H3).

    For every component containing an atom of ``changed_mask`` (charge set by
    a metal-site rule), the CCD definition of the component is protonated
    accordingly (hydrogens removed, charge set from ``atoms.charge``) and its
    fragments are added to a copy of the standard library, only for fragment
    keys the standard library lacks, so all other hydrogen positions are
    unaffected. Returns None when nothing is added (then Hydride uses its
    standard library).

    Hydride offers no public way to merge libraries without overwriting
    existing keys, so its internal fragment dictionary is used; if that
    attribute is missing (other Hydride version) None is returned.
    """
    elements = np.char.upper(atoms.element.astype(str))
    changed: dict[str, set[tuple[str, int]]] = {}
    for i in np.flatnonzero(np.asarray(changed_mask, dtype=bool)):
        if elements[i] not in _VALENCE:
            continue
        changed.setdefault(str(atoms.res_name[i]), set()).add(
            (str(atoms.atom_name[i]), int(round(float(atoms.charge[i])))))
    if not changed:
        return None
    standard = hydride.FragmentLibrary.standard_library()
    if not isinstance(getattr(standard, "_frag_dict", None), dict):
        return None
    library = hydride.FragmentLibrary()
    library._frag_dict = dict(standard._frag_dict)
    added = 0
    for res_name, modifications in sorted(changed.items()):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = info.residue(res_name)
        except Exception:
            continue
        ref = ref.copy()
        bond_idx, _ = ref.bonds.get_all_bonds()
        remove = np.zeros(ref.array_length(), dtype=bool)
        for atom_name, charge in sorted(modifications):
            hit = np.flatnonzero(ref.atom_name == atom_name)
            if len(hit) == 0 or str(ref.element[hit[0]]).upper() not in _VALENCE:
                continue
            i = hit[0]
            hs = [j for j in bond_idx[i] if j != -1 and ref.element[j] == "H"]
            n_remove = len(hs) - (len(hs) + charge - int(ref.charge[i]))
            if n_remove < 0:
                continue  # protonation would need an added H: not needed here
            remove[hs[:n_remove]] = True
            ref.charge[i] = charge
        temp = hydride.FragmentLibrary()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                temp.add_molecule(ref[~remove])
            except Exception:
                continue
        for key, value in temp._frag_dict.items():
            if key not in library._frag_dict:
                library._frag_dict[key] = value
                added += 1
    return library if added else None


def _fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(phi)], axis=-1)


def _rotation_matrices(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rotation matrices about unit vectors ``axis`` (k,3) by ``angles``."""
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(angles), np.sin(angles)
    C = 1 - c
    return np.stack([
        np.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
        np.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
        np.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1),
    ], -2)


def _rigid_candidates(center, h_coord):
    """Orientations of a free water (2 H) or hydroxide (1 H) molecule."""
    vecs = h_coord - center
    lengths = np.linalg.norm(vecs, axis=-1)
    if len(vecs) == 1:
        dirs = _fibonacci_sphere(2000)
        return center + dirs[:, None, :] * lengths[0]
    cos_hoh = np.dot(vecs[0], vecs[1]) / (lengths[0] * lengths[1])
    hoh = np.arccos(np.clip(cos_hoh, -1, 1))
    d1 = _fibonacci_sphere(400)
    # a vector perpendicular to each d1
    ref = np.where(np.abs(d1[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    perp = np.cross(d1, ref)
    perp /= np.linalg.norm(perp, axis=-1, keepdims=True)
    phis = np.radians(np.arange(0, 360, 15))
    d1r = np.repeat(d1, len(phis), axis=0)
    perpr = np.repeat(perp, len(phis), axis=0)
    rot = _rotation_matrices(d1r, np.tile(phis, len(d1)))
    perp_rot = np.einsum("kij,kj->ki", rot, perpr)
    d2 = np.cos(hoh) * d1r + np.sin(hoh) * perp_rot
    h1 = center + d1r * lengths[0]
    h2 = center + d2 * lengths[1]
    return np.stack([h1, h2], axis=1)


def _rotor_candidates(axis_atom, center, h_coord, step=5):
    axis = center - axis_atom
    phis = np.radians(np.arange(0, 360, step))
    rot = _rotation_matrices(np.repeat(axis[None], len(phis), 0), phis)
    rel = h_coord - center
    return center + np.einsum("kij,hj->khi", rot, rel)


def _inversion_candidates(neighbour_1, neighbour_2, center, h_coord):
    """The hydrogen of an sp3 N-H with two heavy neighbours and its mirror
    image in the plane of the N and these neighbours (the lone-pair position)."""
    normal = np.cross(neighbour_1 - center, neighbour_2 - center)
    length = np.linalg.norm(normal)
    if length < 1e-6:
        return None
    normal = normal / length
    rel = h_coord - center
    mirrored = rel - 2.0 * (rel @ normal)[:, None] * normal
    return center + np.stack([rel, mirrored])


def orient_metal_site_hydrogens(atoms, pairs, partial_charges,
                                min_h_angle=DEFAULT_MIN_H_ANGLE,
                                cutoff=8.0, sweeps=2, metal_positions=None):
    """Re-orient hydrogens of metal-coordinating donors (rule H1), in place.

    ``pairs`` are ``(metal, donor)`` indices into ``atoms``. For metal-bound
    water/hydroxide all rigid-body orientations (uniform sampling), for
    donors with one heavy neighbour all rotations about the X-D bond (5 deg
    steps) and for the single hydrogen of an sp3 N with two heavy neighbours
    its position and the mirror image in the plane of the N and its
    neighbours (inversion at N) are scored with a Coulomb + soft repulsion
    energy. Only candidates
    with M-D-H >= ``min_h_angle`` for every coordinated metal are admissible;
    if none is, the candidate maximising the smallest M-D-H angle is chosen.

    ``metal_positions`` (optional, one entry per pair): None for the metal
    of the model, a Cartesian position for a symmetry copy of it (rule D7);
    a copy enters the angle constraint and, with the partial charge of its
    metal, the energy.

    Returns the number of oriented groups and the donor indices for which the
    angle constraint could not be met.
    """
    elements = np.char.upper(atoms.element.astype(str))
    bond_idx, bond_types = atoms.bonds.get_all_bonds()
    metal_mask = np.isin(elements, list(METAL_CLASS))
    if metal_positions is None:
        metal_positions = [None] * len(pairs)
    metals_of: dict[int, list[tuple[int, np.ndarray | None]]] = {}
    for (m, d), position in zip(pairs, metal_positions):
        metals_of.setdefault(int(d), []).append((int(m), position))
    cell_list = struc.CellList(atoms, cell_size=cutoff)
    rep_radius = np.where(np.isin(elements, ["O", "N"]), 1.5,
                          np.where(elements == "H", 1.8, 2.2))
    oriented, unconstrained = 0, set()

    def bonded(i):
        return [(int(j), BondType(int(t))) for j, t in zip(bond_idx[i], bond_types[i])
                if j != -1 and t != BondType.COORDINATION and not metal_mask[j]]

    for _ in range(sweeps):
        for donor, metal_list in metals_of.items():
            nbrs = bonded(donor)
            hs = [j for j, _ in nbrs if elements[j] == "H"]
            heavy = [(j, t) for j, t in nbrs if elements[j] != "H"]
            if not hs:
                continue
            center = atoms.coord[donor]
            h_coord = atoms.coord[hs]
            if len(heavy) == 0:
                cand = _rigid_candidates(center, h_coord)
            elif (len(heavy) == 1 and heavy[0][1] in (BondType.SINGLE, BondType.ANY)
                  and not (elements[donor] == "N"
                           and _conjugated(heavy[0][0], bonded, elements))):
                cand = _rotor_candidates(atoms.coord[heavy[0][0]], center, h_coord)
            elif (len(heavy) == 2 and len(hs) == 1 and elements[donor] == "N"
                  and all(t in (BondType.SINGLE, BondType.ANY) for _, t in heavy)
                  and not any(_conjugated(j, bonded, elements) for j, _ in heavy)):
                cand = _inversion_candidates(atoms.coord[heavy[0][0]],
                                             atoms.coord[heavy[1][0]], center, h_coord)
                if cand is None:
                    continue
            else:
                continue
            # environment: exclude the donor, its H, and 1-2/1-3 neighbours
            excluded = {donor, *hs}
            for j, _ in heavy:
                excluded.add(j)
                excluded.update(k for k, _ in bonded(j))
            env = np.array([j for j in cell_list.get_atoms(center, cutoff)
                            if j not in excluded], dtype=int)
            # symmetry copies of metals (rule D7) are not in the model
            copies = [(m, p) for m, p in metal_list if p is not None]
            # angle constraint
            metal_coord = (atoms.coord[[m for m, _ in metal_list]] if not copies else
                           np.array([atoms.coord[m] if p is None else p
                                     for m, p in metal_list], dtype=atoms.coord.dtype))
            v_h = cand - center                                    # (k, h, 3)
            v_m = metal_coord - center                             # (m, 3)
            cos = np.einsum("khi,mi->khm", v_h, v_m) / (
                np.linalg.norm(v_h, axis=-1)[..., None]
                * np.linalg.norm(v_m, axis=-1)[None, None, :])
            min_ang = np.degrees(np.arccos(np.clip(cos, -1, 1))).min(axis=(1, 2))
            ok = min_ang >= min_h_angle
            if not ok.any():
                unconstrained.add(donor)
                best = int(np.argmax(min_ang))
            else:
                admissible = np.flatnonzero(ok)
                env_coord, env_q, env_rep = (atoms.coord[env], partial_charges[env],
                                             rep_radius[env])
                if copies:
                    env_coord = np.concatenate([env_coord, [p for _, p in copies]])
                    env_q = np.concatenate([env_q, [partial_charges[m] for m, _ in copies]])
                    env_rep = np.concatenate([env_rep, [rep_radius[m] for m, _ in copies]])
                energy = _group_energy(cand[admissible], env_coord,
                                       partial_charges[hs], env_q, env_rep)
                best = int(admissible[np.argmin(energy)])
            atoms.coord[hs] = cand[best]
            oriented += 1
    return oriented // sweeps, sorted(unconstrained)


def _group_energy(cand, env_coord, q_h, q_env, rep_env, chunk=512):
    """Coulomb + soft-repulsion energy of candidate H positions (k, h, 3)."""
    energy = np.zeros(len(cand))
    if len(env_coord) == 0:
        return energy
    env_coord = env_coord.astype(np.float32)
    qq = (_COULOMB * q_h[:, None] * q_env[None, :]).astype(np.float32)   # (h, e)
    for s in range(0, len(cand), chunk):
        block = cand[s:s + chunk].astype(np.float32)
        r = np.linalg.norm(block[:, :, None, :] - env_coord[None, None], axis=-1)
        r = np.maximum(r, 0.5)
        e = (qq[None] / r).sum(axis=(1, 2))
        overlap = np.maximum(rep_env[None, None, :] - r, 0)
        energy[s:s + chunk] = e + (_K_REP * overlap ** 2).sum(axis=(1, 2))
    return energy


def _conjugated(atom, bonded, elements):
    """True if ``atom`` is an sp2 carbon (planar amide, amidine, aniline N)."""
    return elements[atom] == "C" and any(
        t in (BondType.DOUBLE, BondType.AROMATIC_DOUBLE, BondType.AROMATIC,
              BondType.AROMATIC_SINGLE) for _, t in bonded(atom))


def check_metal_site_hydrogens(atoms, pairs, max_angle=H_POINTING_MAX_ANGLE,
                               metal_positions=None):
    """Hydrogens that point at a coordinated metal (rule H2).

    ``metal_positions`` as in :func:`orient_metal_site_hydrogens`. Returns a
    list of ``(metal, donor, hydrogen, angle)`` with M-D-H angle below
    ``max_angle`` degrees.
    """
    elements = np.char.upper(atoms.element.astype(str))
    bond_idx, _ = atoms.bonds.get_all_bonds()
    if metal_positions is None:
        metal_positions = [None] * len(pairs)
    violations = []
    for (m, d), position in zip(pairs, metal_positions):
        metal = atoms.coord[m] if position is None else position
        for h in bond_idx[d]:
            if h == -1 or elements[h] != "H":
                continue
            v1 = metal - atoms.coord[d]
            v2 = atoms.coord[h] - atoms.coord[d]
            ang = np.degrees(np.arccos(np.clip(
                np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))
            if ang < max_angle:
                violations.append((int(m), int(d), int(h), float(ang)))
    return violations

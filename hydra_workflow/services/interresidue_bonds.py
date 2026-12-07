"""Bonds between residues (issue #7).

The bond list Hydride gets holds inter-residue bonds from three trusted sources:

- the input's declarations: disulfides (input_metadata/disulfides.json, added
  by the Hydride service) and the other covalent links
  (input_metadata/covalent_links.json, added here);
- biotite's CCD polymer links (peptide / nucleotide), which biotite also makes
  across a gap in the chain because residues are renumbered 1..n;
- a narrow class of crosslinks found by distance: Cys SG or Sec SE bonded to a
  C atom of another non-water residue (e.g. the Cys-Tyr thioether of 1GOF) or
  to the SG / SE of another Cys or Sec (diselenides and Cys-Sec S-Se bonds, e.g.
  3U5S, issue #20; Cys-Cys disulfides are the disulfide step's).

Every inter-residue bond between two non-metals is checked against the
covalent cutoff r_cov(a) + r_cov(b) + COVALENT_TOLERANCE (Cordero 2008 radii,
metal_protonation.data.COVALENT_RADII); a longer one is dropped, which removes
the bonds across chain gaps. Declared disulfides keep their own limit,
MAX_DECLARED_DISULFIDE_DISTANCE. Bonds with a metal are not touched here.

At a declared link or an applied crosslink both link atoms get formal charge 0,
and a link C with a single terminal O gets a C=O double bond (a peptide
carbonyl O the depositor named OXT), so Hydride adds no H to them.

After the final Hydride run, valence_problems() lists atoms with more bonds
than their element and charge allow, atoms with fewer (radicals, e.g. an S of
a crosslink the bond list lost) and H atoms too close to an atom they are not
bonded to; they are logged as warnings only.

Atoms are always visited in index order, so the result is deterministic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import biotite.structure as struc
from biotite.structure import BondList, BondType

from hydra_workflow.services.histidine_tautomers import (
    HISTIDINE_RESIDUE_NAMES,
    RING_ATOM_NAMES,
)
from hydra_workflow.services.input_metadata import (
    covalent_links_path,
    disulfides_path,
    is_non_metal_element,
    load_covalent_links,
    load_disulfides,
)
from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.metal_protonation.data import COVALENT_RADII, METAL_CLASS

# an inter-residue bond longer than r_cov(a) + r_cov(b) + this is dropped (A)
COVALENT_TOLERANCE = 0.4
# an undeclared Cys/Sec crosslink is applied up to r_cov(S/Se) + r_cov(C) + this (A)
CROSSLINK_TOLERANCE = 0.2
# an input-declared disulfide longer than this is treated as a free thiol pair
MAX_DECLARED_DISULFIDE_DISTANCE = 3.5
# an H closer than this to a heavy atom it is not bonded to is reported (A)
HYDROGEN_CONTACT_DISTANCE = 1.0

HYDROGEN_ELEMENTS = frozenset({"H", "D"})
CROSSLINK_ATOMS = frozenset({("CYS", "SG"), ("SEC", "SE")})
DISULFIDE_ATOMS = frozenset({("CYS", "SG"), ("CYX", "SG"), ("CYS", "S"), ("CYX", "S")})
# polymer links biotite makes from the CCD; across a gap they are logged as gaps
POLYMER_LINK_ATOMS = (frozenset({"C", "N"}), frozenset({"O3'", "P"}))
SINGLE_BOND_TYPES = (BondType.SINGLE, BondType.ANY)


def covalent_cutoff(element_1: str, element_2: str, tolerance: float = COVALENT_TOLERANCE) -> float | None:
    """r_cov(a) + r_cov(b) + tolerance, None when either element is a metal or
    has no radius (such bonds are not checked)."""

    if not (is_non_metal_element(element_1) and is_non_metal_element(element_2)):
        return None
    return COVALENT_RADII[element_1] + COVALENT_RADII[element_2] + tolerance


def _upper(values: Any) -> np.ndarray:
    return np.char.upper(np.char.strip(np.asarray(values).astype(str)))


def _residue_positions(atoms: Any) -> np.ndarray:
    return struc.get_residue_positions(atoms, np.arange(atoms.array_length()))


def _distance(atoms: Any, atom_1: int, atom_2: int) -> float:
    return float(np.linalg.norm(atoms.coord[atom_1] - atoms.coord[atom_2]))


def _bond_pairs(atoms: Any) -> set[tuple[int, int]]:
    if atoms.bonds is None:
        return set()
    return {
        (int(min(i, j)), int(max(i, j)))
        for i, j in atoms.bonds.as_array()[:, :2]
    }


def _declared_disulfide_residues(output_dir: str | Path) -> set[frozenset]:
    return {
        frozenset(pair) for pair in load_disulfides(disulfides_path(output_dir))
    }


def filter_interresidue_bonds(
    atoms: Any,
    identity: Any,
    output_dir: str | Path,
    stage: str,
    disulfide_mask: np.ndarray | None = None,
) -> int:
    """Drop every inter-residue bond between two non-metals longer than
    covalent_cutoff(), except an S-S bond of a disulfide the input declares
    (up to MAX_DECLARED_DISULFIDE_DISTANCE) or of a disulfide the Hydride
    service prepared (both sulfurs set in disulfide_mask). Each dropped bond is logged with
    the original identities and its length. Returns the number dropped.

    identity: metal_services._Identity of ``atoms`` (original residue identities)."""

    if atoms.bonds is None or atoms.bonds.get_bond_count() == 0:
        return 0

    bond_array = atoms.bonds.as_array()
    bond_array = bond_array[np.lexsort((bond_array[:, 1], bond_array[:, 0]))]
    first, second = bond_array[:, 0], bond_array[:, 1]
    residues = _residue_positions(atoms)
    elements = _upper(atoms.element)
    atom_names = _upper(atoms.atom_name)
    res_names = _upper(atoms.res_name)
    declared_disulfides = None

    drop = np.zeros(len(bond_array), dtype=bool)
    for row in np.flatnonzero(residues[first] != residues[second]):
        atom_1, atom_2 = int(first[row]), int(second[row])
        cutoff = covalent_cutoff(elements[atom_1], elements[atom_2])
        if cutoff is None:
            continue
        distance = _distance(atoms, atom_1, atom_2)
        if distance <= cutoff:
            continue
        if (
            (res_names[atom_1], atom_names[atom_1]) in DISULFIDE_ATOMS
            and (res_names[atom_2], atom_names[atom_2]) in DISULFIDE_ATOMS
            and distance <= MAX_DECLARED_DISULFIDE_DISTANCE
        ):
            if disulfide_mask is not None and disulfide_mask[atom_1] and disulfide_mask[atom_2]:
                continue
            if declared_disulfides is None:
                declared_disulfides = _declared_disulfide_residues(output_dir)
            if frozenset((identity.residue(atom_1), identity.residue(atom_2))) in declared_disulfides:
                continue
        drop[row] = True

        same_chain = str(atoms.chain_id[atom_1]) == str(atoms.chain_id[atom_2])
        polymer_link = frozenset((atom_names[atom_1], atom_names[atom_2])) in POLYMER_LINK_ATOMS
        message = (
            "Polymer bond across a chain gap dropped"
            if same_chain and polymer_link
            else "Inter-residue bond longer than the covalent cutoff dropped"
        )
        logger.add(
            f"{message}: {identity.label(atom_1)} - {identity.label(atom_2)}, "
            f"{distance:.2f} A > {cutoff:.2f} A",
            level="INFO" if same_chain and polymer_link else "WARNING",
            stage=stage,
            distance=round(distance, 3),
            cutoff=round(cutoff, 3),
        )

    if drop.any():
        atoms.bonds = BondList(atoms.array_length(), bond_array[~drop])
    return int(drop.sum())


def add_declared_links(
    atoms: Any,
    identity: Any,
    output_dir: str | Path,
    stage: str,
) -> list[tuple[int, int]]:
    """Add the covalent links of input_metadata/covalent_links.json to the bond
    list (single bonds; an existing bond keeps its type), matched by original
    atom identity. A pair with an atom that is not found, or longer than
    covalent_cutoff(), is skipped and logged. Returns the atom index pairs."""

    links = load_covalent_links(covalent_links_path(output_dir))
    if not links:
        return []

    elements = _upper(atoms.element)
    atom_by_identity: dict[tuple[str, int, str, str], int] = {}
    for index in range(atoms.array_length()):
        if elements[index] in HYDROGEN_ELEMENTS:
            continue
        atom_by_identity.setdefault(
            (*identity.residue(index), str(atoms.atom_name[index]).strip()), index
        )

    if atoms.bonds is None:
        atoms.bonds = BondList(atoms.array_length())
    existing = _bond_pairs(atoms)

    pairs: list[tuple[int, int]] = []
    for conn_type, atom_1_identity, atom_2_identity in links:
        atom_1 = atom_by_identity.get((*atom_1_identity[:3], atom_1_identity[4]))
        atom_2 = atom_by_identity.get((*atom_2_identity[:3], atom_2_identity[4]))
        described = (
            f"{_identity_text(atom_1_identity)} - {_identity_text(atom_2_identity)} ({conn_type})"
        )
        if atom_1 is None or atom_2 is None or atom_1 == atom_2:
            logger.add(
                f"Declared covalent link {described} skipped: atom not found",
                level="WARNING",
                stage=stage,
            )
            continue
        distance = _distance(atoms, atom_1, atom_2)
        cutoff = covalent_cutoff(elements[atom_1], elements[atom_2])
        if cutoff is None or distance > cutoff:
            logger.add(
                f"Declared covalent link {described} ignored: distance {distance:.2f} A "
                + (f"is longer than {cutoff:.2f} A" if cutoff is not None else "involves a metal"),
                level="WARNING",
                stage=stage,
                distance=round(distance, 3),
            )
            continue
        pair = (min(atom_1, atom_2), max(atom_1, atom_2))
        _add_single_bond(atoms, pair, existing)
        pairs.append(pair)

    logger.add(
        "Declared covalent links added to the bond list",
        stage=stage,
        declared_link_count=len(links),
        applied_link_count=len(pairs),
    )
    return pairs


def _add_single_bond(atoms: Any, pair: tuple[int, int], existing: set[tuple[int, int]]) -> None:
    """Add a single bond, or make an existing bond of unknown order (a PDB CONECT
    record read back) single: Hydride ignores atoms with an undefined bond type."""

    if pair in existing:
        neighbours, types = atoms.bonds.get_bonds(pair[0])
        bond_type = next(
            (int(t) for n, t in zip(neighbours, types) if int(n) == pair[1]), None
        )
        if bond_type != BondType.ANY:
            return
    atoms.bonds.add_bond(pair[0], pair[1], BondType.SINGLE)
    existing.add(pair)


def _is_crosslink(
    sulfur: int, partner: int, distance: float,
    elements: np.ndarray, res_names: np.ndarray, atom_names: np.ndarray, water_names: set[str],
) -> bool:
    """Cys SG / Sec SE and a C atom of a non-water residue, or Cys SG / Sec SE
    and the SG / SE of another Cys or Sec (not two Cys: the disulfide step's),
    within the crosslink distance."""

    sulfur_atom = (res_names[sulfur], atom_names[sulfur])
    partner_atom = (res_names[partner], atom_names[partner])
    if sulfur_atom not in CROSSLINK_ATOMS:
        return False
    if elements[partner] == "C":
        if res_names[partner] in water_names:
            return False
    elif partner_atom not in CROSSLINK_ATOMS or (
        sulfur_atom in DISULFIDE_ATOMS and partner_atom in DISULFIDE_ATOMS
    ):
        return False
    return distance <= covalent_cutoff(elements[sulfur], elements[partner], CROSSLINK_TOLERANCE)


def _identity_text(atom_identity: tuple[str, int, str, str, str]) -> str:
    chain, number, ins_code, comp_id, atom_name = atom_identity
    return f"{chain}/{comp_id} {number}{ins_code}/{atom_name}"


def apply_crosslinks(
    atoms: Any,
    identity: Any,
    water_residue_names: Iterable[str],
    stage: str,
    warn_contacts: bool,
) -> list[tuple[int, int]]:
    """Find inter-residue contacts between two non-metal heavy atoms that are
    not bonded and closer than covalent_cutoff(). Cys SG / Sec SE to a C atom of
    another non-water residue or to the SG / SE of another Cys / Sec (S-Se,
    Se-Se), up to the cutoff with CROSSLINK_TOLERANCE, is applied as a single
    bond (the closest partner per S/Se, one link per atom). Every
    other contact (Cys SG - SG pairs aside, which the disulfide step handles) is
    logged as a WARNING when warn_contacts is set, never applied. Returns the
    applied atom index pairs."""

    elements = _upper(atoms.element)
    heavy = np.array(
        [is_non_metal_element(element) and element not in HYDROGEN_ELEMENTS for element in elements],
        dtype=bool,
    )
    if heavy.sum() < 2:
        return []

    if atoms.bonds is None:
        atoms.bonds = BondList(atoms.array_length())
    residues = _residue_positions(atoms)
    atom_names = _upper(atoms.atom_name)
    res_names = _upper(atoms.res_name)
    water_names = {str(name).strip().upper() for name in water_residue_names}
    existing = _bond_pairs(atoms)
    max_radius = max(COVALENT_RADII[element] for element in set(elements[heavy]))
    search_radius = 2 * max_radius + COVALENT_TOLERANCE

    heavy_indices = np.flatnonzero(heavy)
    cell_list = struc.CellList(atoms, cell_size=search_radius, selection=heavy)
    neighbours = cell_list.get_atoms(atoms.coord[heavy_indices], search_radius)

    candidates: list[tuple[float, int, int]] = []
    contacts: list[tuple[int, int, float, float]] = []
    for row, atom_1 in enumerate(heavy_indices):
        atom_1 = int(atom_1)
        for atom_2 in neighbours[row]:
            atom_2 = int(atom_2)
            if atom_2 <= atom_1 or residues[atom_1] == residues[atom_2]:
                continue
            if (atom_1, atom_2) in existing:
                continue
            cutoff = covalent_cutoff(elements[atom_1], elements[atom_2])
            distance = _distance(atoms, atom_1, atom_2)
            if distance > cutoff:
                continue
            residue_atom_1 = (res_names[atom_1], atom_names[atom_1])
            residue_atom_2 = (res_names[atom_2], atom_names[atom_2])
            if residue_atom_1 in DISULFIDE_ATOMS and residue_atom_2 in DISULFIDE_ATOMS:
                continue
            for sulfur, partner in ((atom_1, atom_2), (atom_2, atom_1)):
                if _is_crosslink(sulfur, partner, distance, elements, res_names, atom_names, water_names):
                    candidates.append((distance, sulfur, partner))
                    break
            else:
                contacts.append((atom_1, atom_2, distance, cutoff))

    # atoms that already have a bond to another residue get no new crosslink; a
    # crosslink already in the bond list (the ligand step's CONECT record, read
    # back in the final step) is kept, as a single bond, and returned again
    linked = set()
    applied: list[tuple[int, int]] = []
    for atom_1, atom_2 in sorted(existing):
        if residues[atom_1] == residues[atom_2]:
            continue
        linked.update((atom_1, atom_2))
        distance = _distance(atoms, atom_1, atom_2)
        if any(
            _is_crosslink(sulfur, partner, distance, elements, res_names, atom_names, water_names)
            for sulfur, partner in ((atom_1, atom_2), (atom_2, atom_1))
        ):
            _add_single_bond(atoms, (atom_1, atom_2), existing)
            applied.append((atom_1, atom_2))

    for distance, sulfur, partner in sorted(candidates):
        if sulfur in linked or partner in linked:
            contacts.append((min(sulfur, partner), max(sulfur, partner), distance,
                             covalent_cutoff(elements[sulfur], elements[partner])))
            continue
        atoms.bonds.add_bond(sulfur, partner, BondType.SINGLE)
        linked.update((sulfur, partner))
        applied.append((min(sulfur, partner), max(sulfur, partner)))
        logger.add(
            f"Undeclared crosslink applied: {identity.label(sulfur)} - {identity.label(partner)}, "
            f"{distance:.2f} A",
            level="WARNING",
            stage=stage,
            distance=round(distance, 3),
        )

    if warn_contacts:
        for atom_1, atom_2, distance, cutoff in sorted(contacts):
            logger.add(
                f"Undeclared inter-residue contact not bonded: {identity.label(atom_1)} - "
                f"{identity.label(atom_2)}, {distance:.2f} A < {cutoff:.2f} A",
                level="WARNING",
                stage=stage,
                distance=round(distance, 3),
                cutoff=round(cutoff, 3),
            )
    logger.add(
        "Inter-residue contacts checked",
        stage=stage,
        applied_crosslink_count=len(applied),
        unbonded_contact_count=len(contacts),
    )
    return applied


def apply_link_chemistry(
    atoms: Any,
    charges: np.ndarray,
    pairs: Iterable[tuple[int, int]],
    identity: Any,
    stage: str,
) -> int:
    """Make charges and bond orders at link atoms consistent with the link:
    both link atoms get charge 0; a link C with exactly one terminal O (no
    other heavy neighbour) bonded by a single bond, and at most three heavy
    neighbours, gets C=O and the O charge 0. ``charges`` is aligned with
    ``atoms`` and changed in place. Returns the number of changed charges."""

    elements = _upper(atoms.element)
    changed = 0

    def neutralise(index: int) -> None:
        nonlocal changed
        if charges[index] != 0:
            logger.add(
                f"Formal charge at a covalent link set to 0: {identity.label(index)} "
                f"(was {int(charges[index]):+d})",
                level="INFO",
                stage=stage,
            )
            charges[index] = 0
            changed += 1

    def heavy_neighbours(index: int) -> list[tuple[int, int]]:
        neighbours, types = atoms.bonds.get_bonds(index)
        return [
            (int(neighbour), int(bond_type))
            for neighbour, bond_type in zip(neighbours, types)
            if elements[neighbour] not in HYDROGEN_ELEMENTS
        ]

    for pair in sorted(set(pairs)):
        for index in pair:
            neutralise(index)
        for carbon in pair:
            if elements[carbon] != "C":
                continue
            neighbours = heavy_neighbours(carbon)
            terminal_oxygens = [
                (oxygen, bond_type)
                for oxygen, bond_type in neighbours
                if elements[oxygen] == "O" and len(heavy_neighbours(oxygen)) == 1
            ]
            if len(neighbours) > 3 or len(terminal_oxygens) != 1:
                continue
            oxygen, bond_type = terminal_oxygens[0]
            if bond_type not in SINGLE_BOND_TYPES:
                continue
            atoms.bonds.add_bond(carbon, oxygen, BondType.DOUBLE)
            neutralise(oxygen)
            logger.add(
                f"Carbonyl at a covalent link made a double bond: {identity.label(carbon)} = "
                f"{identity.label(oxygen)}",
                level="INFO",
                stage=stage,
            )
    return changed


def prepare_interresidue_bonds(
    atoms: Any,
    charges: np.ndarray,
    identity: Any,
    output_dir: str | Path,
    water_residue_names: Iterable[str],
    stage: str,
) -> None:
    """The inter-residue bond steps both Hydride stages run before Hydride:
    drop gap and over-long bonds, add the declared links and the Cys/Sec
    crosslinks, then fix charges and bond orders at those links. Undeclared
    contacts are warned about in the final stage only (it also runs in
    recompute), so they are not logged twice."""

    dropped = filter_interresidue_bonds(atoms, identity, output_dir, stage)
    links = add_declared_links(atoms, identity, output_dir, stage)
    crosslinks = apply_crosslinks(
        atoms, identity, water_residue_names, stage, warn_contacts=stage == "final"
    )
    changed = apply_link_chemistry(atoms, charges, links + crosslinks, identity, stage)
    logger.add(
        "Inter-residue bonds prepared",
        stage=stage,
        dropped_bond_count=dropped,
        declared_link_count=len(links),
        crosslink_count=len(crosslinks),
        link_charge_change_count=changed,
    )


def _max_bond_count(element: str, charge: int, neighbour_elements: list[str]) -> int | None:
    """Most bonds (counted, not weighted by order) an atom of this element and
    formal charge can have; None for an element that is not checked."""

    if element == "C":
        return 4
    if element == "N":
        return 4 if charge == 1 else 3
    if element == "O":
        return 2 + charge
    if element in ("S", "SE"):
        if any(other in ("O", "N") for other in neighbour_elements):
            return 6
        return 3 if charge == 1 else 2
    if element == "P":
        base = 4 if "O" in neighbour_elements else 3
        return base + (1 if charge == 1 else 0)
    if element in ("F", "CL", "BR", "I"):
        return 1
    if element in ("B", "SI"):
        return 4
    return None


# bond order per BondType for the radical check; ANY, AROMATIC and
# COORDINATION have none (an atom with such a bond is not checked), and
# neither has a bond inside a His ring: the bond list keeps the CCD Kekule
# form (ND1=CE1) for every tautomer, which a neutral HID contradicts
_BOND_ORDERS = {
    BondType.SINGLE: 1,
    BondType.DOUBLE: 2,
    BondType.TRIPLE: 3,
    BondType.QUADRUPLE: 4,
    BondType.AROMATIC_SINGLE: 1,
    BondType.AROMATIC_DOUBLE: 2,
    BondType.AROMATIC_TRIPLE: 3,
}


def _min_valence(element: str, charge: int) -> int | None:
    """Smallest sum of bond orders (H included) an atom of this element and
    formal charge has without radical electrons; None for an element that is
    not checked."""

    if element == "C":
        return 4 - abs(charge)
    if element in ("N", "P"):
        return 3 + charge
    if element in ("O", "S", "SE"):
        return 2 + charge
    if element in ("F", "CL", "BR", "I"):
        return 1 + charge
    return None


def valence_problems(atoms: Any) -> list[dict[str, Any]]:
    """Valence problems of a hydrogenated structure with bonds and a charge
    annotation, in atom-index order:

    - ``{"atom": i, "problem": "bond_count", "bond_count": n, "max_bond_count": m}``:
      a heavy non-metal atom with more bonds (hydrogens included, bonds to
      metals not counted) than its element and formal charge allow;
    - ``{"atom": i, "problem": "radical", "valence": v, "min_valence": m}``:
      a heavy non-metal atom bonded to at least one non-metal whose bond
      orders (hydrogens included, bonds to metals not counted) sum to less
      than its element and formal charge need; atoms with a bond of unknown
      order (His ring bonds included) are not checked;
    - ``{"atom": h, "problem": "hydrogen_contact", "partner": j, "distance": d}``:
      an H closer than HYDROGEN_CONTACT_DISTANCE to a heavy atom it is not
      bonded to.
    """

    elements = _upper(atoms.element)
    n_atoms = atoms.array_length()
    charges = (
        np.rint(np.asarray(atoms.charge, dtype=float)).astype(int)
        if "charge" in atoms.get_annotation_categories()
        else np.zeros(n_atoms, dtype=int)
    )
    is_metal = np.array([element in METAL_CLASS for element in elements], dtype=bool)
    is_hydrogen = np.isin(elements, list(HYDROGEN_ELEMENTS))
    neighbour_elements: list[list[str]] = [[] for _ in range(n_atoms)]
    valences = np.zeros(n_atoms, dtype=int)
    unknown_order = np.zeros(n_atoms, dtype=bool)
    histidine_ring = np.isin(_upper(atoms.res_name), list(HISTIDINE_RESIDUE_NAMES)) & np.isin(
        _upper(atoms.atom_name), list(RING_ATOM_NAMES)
    )
    residues = _residue_positions(atoms)
    bonded = set()
    if atoms.bonds is not None:
        for atom_1, atom_2, bond_type in atoms.bonds.as_array():
            atom_1, atom_2 = int(atom_1), int(atom_2)
            bonded.add((min(atom_1, atom_2), max(atom_1, atom_2)))
            if is_metal[atom_1] or is_metal[atom_2]:
                continue
            neighbour_elements[atom_1].append(elements[atom_2])
            neighbour_elements[atom_2].append(elements[atom_1])
            order = _BOND_ORDERS.get(BondType(int(bond_type)))
            if order is None or (
                histidine_ring[atom_1] and histidine_ring[atom_2]
                and residues[atom_1] == residues[atom_2]
            ):
                unknown_order[[atom_1, atom_2]] = True
            else:
                valences[[atom_1, atom_2]] += order

    problems: list[dict[str, Any]] = []
    for index in range(n_atoms):
        if is_hydrogen[index] or is_metal[index]:
            continue
        maximum = _max_bond_count(elements[index], int(charges[index]), neighbour_elements[index])
        if maximum is not None and len(neighbour_elements[index]) > maximum:
            problems.append({
                "atom": index,
                "problem": "bond_count",
                "bond_count": len(neighbour_elements[index]),
                "max_bond_count": maximum,
            })
        minimum = _min_valence(elements[index], int(charges[index]))
        if (
            minimum is not None
            and neighbour_elements[index]
            and not unknown_order[index]
            and valences[index] < minimum
        ):
            problems.append({
                "atom": index,
                "problem": "radical",
                "valence": int(valences[index]),
                "min_valence": minimum,
            })

    heavy = ~is_hydrogen & ~is_metal
    hydrogen_indices = np.flatnonzero(is_hydrogen)
    if heavy.any() and len(hydrogen_indices):
        cell_list = struc.CellList(atoms, cell_size=3.0, selection=heavy)
        neighbours = cell_list.get_atoms(atoms.coord[hydrogen_indices], HYDROGEN_CONTACT_DISTANCE)
        for row, hydrogen in enumerate(hydrogen_indices):
            hydrogen = int(hydrogen)
            for partner in sorted(int(atom) for atom in neighbours[row] if atom >= 0):
                if (min(hydrogen, partner), max(hydrogen, partner)) in bonded:
                    continue
                problems.append({
                    "atom": hydrogen,
                    "problem": "hydrogen_contact",
                    "partner": partner,
                    "distance": round(_distance(atoms, hydrogen, partner), 3),
                })

    problems.sort(key=lambda problem: problem["atom"])
    return problems


def log_valence_problems(problems: list[dict[str, Any]], identity: Any, stage: str) -> None:
    """One WARNING per problem of valence_problems(), with original identities,
    and an INFO summary."""

    for problem in problems:
        atom = problem["atom"]
        if problem["problem"] == "bond_count":
            logger.add(
                f"Impossible valence after hydrogenation: {identity.label(atom)} has "
                f"{problem['bond_count']} bonds, at most {problem['max_bond_count']} expected",
                level="WARNING",
                stage=stage,
            )
        elif problem["problem"] == "radical":
            logger.add(
                f"Radical after hydrogenation: {identity.label(atom)} has bond orders summing to "
                f"{problem['valence']}, at least {problem['min_valence']} expected for its charge",
                level="WARNING",
                stage=stage,
            )
        else:
            logger.add(
                f"Hydrogen too close to a non-bonded atom after hydrogenation: "
                f"{identity.label(atom)} - {identity.label(problem['partner'])}, "
                f"{problem['distance']:.2f} A",
                level="WARNING",
                stage=stage,
            )
    logger.add(
        "Valence check after hydrogenation",
        stage=stage,
        bond_count_problem_count=sum(1 for p in problems if p["problem"] == "bond_count"),
        radical_problem_count=sum(1 for p in problems if p["problem"] == "radical"),
        hydrogen_contact_problem_count=sum(1 for p in problems if p["problem"] == "hydrogen_contact"),
    )

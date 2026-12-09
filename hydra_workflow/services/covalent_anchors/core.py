"""
Formal charges at covalent links between canonical amino acids and hetero
residues ("covalent anchors"; rules D, P, L of
:data:`~hydra_workflow.services.covalent_anchors.rules.RULES`).

The protein step of the workflow (MoleculeKit/PROPKA) assigns protonation
states without regard to covalent bonds to ligands, cofactors or inhibitors,
and the ligand step gives a hetero residue the charges and bond orders of its
free component (CCD). :func:`assign_covalent_anchor_charges` takes a
heavy-atom structure with its bond list (the source structure of the final
Hydride step without hydrogens) and the formal charges of the earlier steps,
and changes only atoms at covalent links:

- protein side (rules P): the anchor atom, the other oxygen of its carboxyl
  group and the other N of its imidazole ring;
- partner side (rules L): the oxygen of a tetrahedral adduct (oxyanion or
  hydroxyl), the boron of a tetrahedral boronate and the remaining oxygen of
  an acyl group whose CCD carbonyl oxygen is missing.

Bond orders are changed only where the link requires it
(:func:`partner_bond_changes`): an addition to a C=O, C=N or C#N double or
triple bond of the partner (L1, with the double bonds of an aromatic ring
moved where a ring carbon would lose its fourth bond), a conjugate addition
to an activated C=C or C#C bond (L2), the C=N double bond of a Schiff
base (P6) and the C=O double bond of an acyl group that kept the other
oxygen of its carboxyl group (L5). The final Hydride step applies the same changes (rule H1,
hydrogens.py) and keeps them in the result. Everything else is encoded in
the formal charges for the bond orders of the structure (charge = hydrogens
+ sum of bond orders - valence):
an N-alkylated His is ND1 +1 / NE2 0 when cationic and neutral with ND1 0 /
NE2 0 (NE2 substituted) or ND1 +1 / NE2 -1 (ND1 substituted, CCD double bond
ND1=CE1); an ester of the CCD double-bonded oxygen (Asp OD1, Glu OE1,
C-terminal O) is bound O +1 / free O -1.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace

import biotite.structure as struc
import numpy as np
from biotite.structure import BondType

from hydra_workflow.services.metal_protonation.core import (
    CANONICAL_AA,
    HYDROGEN_ELEMENTS,
    WATER_NAMES,
    Topology,
    _radical_mask,
    atom_label,
    find_metal_contacts,
)
from hydra_workflow.services.metal_protonation.data import METAL_CLASS

from .data import (
    ADDUCT_PKA,
    ADDUCT_PKA_RANGE,
    CARBONYL_MAX_DISTANCE,
    CARBOXYL_CARBON,
    CARBOXYL_GROUPS,
    COVALENT_RADII,
    EWG_MIN_HALOGENS,
    GROUP_PKA,
    HBOND_MAX_ANGLE,
    HBOND_MAX_DISTANCE,
    HIS_RING,
    HIS_RING_N,
    HIS_SUBSTITUENT_PKA,
    HYDROXYL_ANGLE,
    IMINE_MAX_DISTANCE,
    LINK_LENGTH_TOLERANCE,
    LYSINE_SIDE_CHAIN,
    MAX_PARTNERS,
    NEUTRAL_ANCHORS,
    NH_DONORS,
    NO_HYDROGEN_ANCHORS,
    OH_DONORS,
    OXYANION_MIN_DONORS,
    PROPKA_MODEL_PKA,
    PYRAMIDAL_MIN_HEIGHT,
    RING_MAX_PLANE_DEVIATION,
    SULFONIUM_ANCHORS,
    TRIPLE_BOND_RADII,
)

__all__ = [
    "Anchor",
    "BondChange",
    "RejectedLink",
    "RuleApplication",
    "RuleWarning",
    "CovalentAnchorResult",
    "find_links",
    "find_covalent_anchors",
    "remove_overlap_links",
    "partner_bond_changes",
    "anchored_group_atoms",
    "assign_covalent_anchor_charges",
]


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Anchor:
    """A covalent bond between a protein atom and a hetero-residue atom (D1, D2)."""

    atom: int        # heavy atom of a canonical amino acid
    partner: int     # heavy atom of a hetero residue
    distance: float
    partner_kind: str  # D2: carbonyl, aryl, imine, alkyl, sulfonyl/phosphoryl, boron, other


@dataclass(frozen=True)
class RejectedLink:
    """A bond of the bond list between a protein atom and a hetero residue
    that is not a covalent anchor (D1). ``overlap``: the hetero residue
    overlaps the protein, so the link is a contact and not a bond (removed
    from the bond list, :func:`remove_overlap_links`)."""

    atom: int
    partner: int
    distance: float
    reason: str
    overlap: bool = False


@dataclass(frozen=True)
class BondChange:
    """A bond order changed for a covalent link (L1, L2, P6)."""

    rule: str
    atom_1: int
    atom_2: int
    old_type: int
    new_type: int
    message: str = ""


@dataclass(frozen=True)
class RuleApplication:
    """One application of a rule to one atom (audit trail)."""

    rule: str
    atom: int
    partners: tuple[int, ...]
    old_charge: int
    new_charge: int
    message: str = ""


@dataclass(frozen=True)
class RuleWarning:
    """A decision that should be reviewed; ``atom`` may be None."""

    rule: str
    atom: int | None
    message: str


@dataclass
class CovalentAnchorResult:
    """Output of :func:`assign_covalent_anchor_charges` (indices into its atoms)."""

    charges: np.ndarray
    anchors: list[Anchor]
    applications: list[RuleApplication]
    his_states: dict[int, str]
    warnings: list[RuleWarning]
    bond_changes: list[BondChange] = field(default_factory=list)
    rejected: list[RejectedLink] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Bond orders
# ---------------------------------------------------------------------------
_ORDER = {
    BondType.ANY: 1, BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3,
    BondType.QUADRUPLE: 4, BondType.AROMATIC_SINGLE: 1, BondType.AROMATIC_DOUBLE: 2,
    BondType.AROMATIC_TRIPLE: 3, BondType.AROMATIC: 1, BondType.COORDINATION: 0,
}
_DOUBLE_TYPES = frozenset({BondType.DOUBLE, BondType.AROMATIC_DOUBLE})
_AROMATIC_TYPES = frozenset({BondType.AROMATIC_SINGLE, BondType.AROMATIC_DOUBLE,
                             BondType.AROMATIC_TRIPLE, BondType.AROMATIC})
#: Non-aromatic multiple bonds and their order after an addition.
_LOWERED = {BondType.DOUBLE: BondType.SINGLE, BondType.TRIPLE: BondType.DOUBLE}
#: Single and double bonds exchanged when the double bonds of a conjugated
#: system are moved (:func:`_restore_ring_double_bonds`).
_TO_DOUBLE = {BondType.SINGLE: BondType.DOUBLE, BondType.AROMATIC_SINGLE: BondType.AROMATIC_DOUBLE}
_TO_SINGLE = {BondType.DOUBLE: BondType.SINGLE, BondType.AROMATIC_DOUBLE: BondType.AROMATIC_SINGLE}
#: Paths examined per ring atom in the search for a path of alternating bonds.
_MAX_ALTERNATING_PATHS = 20000
_HALOGENS = frozenset({"F", "CL", "BR", "I"})


def _upper_elements(atoms):
    return np.char.upper(atoms.element.astype(str))


class _Bonds:
    """Heavy-atom bonds of a structure with pending bond-order changes."""

    def __init__(self, atoms, elements):
        self.atoms = atoms
        self.elements = elements
        self.override: dict[frozenset, BondType] = {}

    def heavy(self, i):
        neighbours, types = self.atoms.bonds.get_bonds(i)
        out = []
        for j, t in zip(neighbours, types):
            j, t = int(j), BondType(int(t))
            if (t == BondType.COORDINATION or self.elements[j] in HYDROGEN_ELEMENTS
                    or self.elements[j] in METAL_CLASS):
                continue
            out.append((j, self.override.get(frozenset((i, j)), t)))
        return out

    def type(self, i, j):
        for k, t in self.heavy(i):
            if k == j:
                return t
        return None

    def order_sum(self, i):
        return sum(_ORDER[t] for _, t in self.heavy(i))

    def has_multiple_bond_to(self, i, elements, types=(BondType.DOUBLE, BondType.TRIPLE)):
        return any(t in types and self.elements[j] in elements for j, t in self.heavy(i))


# ---------------------------------------------------------------------------
# Detection (rules D1, D2)
# ---------------------------------------------------------------------------
def _residue_bounds(atoms):
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)

    def bounds(i):
        k = np.searchsorted(starts, i, side="right") - 1
        return int(starts[k]), int(starts[k + 1])
    return bounds


def _residue_atoms(atoms, i):
    """Atom name -> index of the residue of atom ``i``."""
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    k = np.searchsorted(starts, i, side="right") - 1
    return {str(atoms.atom_name[x]): int(x) for x in range(starts[k], starts[k + 1])}


def _same_residue(atoms, i, j):
    return (atoms.chain_id[i] == atoms.chain_id[j] and atoms.res_id[i] == atoms.res_id[j]
            and atoms.ins_code[i] == atoms.ins_code[j])


def _is_n_terminal(atoms, i):
    """Backbone N without a bond to the C of another residue."""
    neighbours, _ = atoms.bonds.get_bonds(i)
    return not any(str(atoms.atom_name[j]) == "C" and not _same_residue(atoms, i, j)
                   for j in neighbours)


def anchor_family(atoms, i):
    """Rule family of a protein atom that can be a covalent anchor, or None (D1)."""
    res_name, name = str(atoms.res_name[i]), str(atoms.atom_name[i])
    if res_name == "HIS" and name in HIS_RING_N:
        return "his"
    if (res_name, name) == ("LYS", "NZ"):
        return "amine"
    if name == "N":
        return "amine" if _is_n_terminal(atoms, i) else None
    if name in CARBOXYL_GROUPS.get(res_name, ()):
        return "carboxyl"
    if name in ("O", "OXT") and "OXT" in _residue_atoms(atoms, i):
        return "carboxyl"
    if (res_name, name) in SULFONIUM_ANCHORS:
        return "sulfonium"
    if (res_name, name) in NO_HYDROGEN_ANCHORS:
        return "no_h"
    if (res_name, name) in NEUTRAL_ANCHORS:
        return "neutral"
    return None


def expected_link_length(element_1, element_2):
    """Sum of the single-bond covalent radii (A) of two elements, None if one is unknown."""
    r1, r2 = COVALENT_RADII.get(element_1), COVALENT_RADII.get(element_2)
    return None if r1 is None or r2 is None else r1 + r2


def shortest_link_length(element_1, element_2):
    """Sum of the triple-bond covalent radii (A) of two elements, the shortest
    covalent bond between them; None if one is unknown."""
    r1, r2 = TRIPLE_BOND_RADII.get(element_1), TRIPLE_BOND_RADII.get(element_2)
    return None if r1 is None or r2 is None else r1 + r2


def _in_planar_ring(atoms, elements, start):
    """True if ``start`` belongs to a planar ring of 5 or 6 heavy atoms (rule D2)."""
    bonds = _Bonds(atoms, elements)
    coord = atoms.coord
    stack = [(start, [start])]
    while stack:
        atom, path = stack.pop()
        for j, _ in bonds.heavy(atom):
            if j == start and len(path) in (5, 6):
                points = coord[path]
                centred = points - points.mean(axis=0)
                normal = np.linalg.svd(centred)[2][-1]
                if np.max(np.abs(centred @ normal)) <= RING_MAX_PLANE_DEVIATION:
                    return True
            elif j not in path and len(path) < 6:
                stack.append((j, path + [j]))
    return False


#: Bond types of the MOL block bond orders (Kekule) of the pinned CCD records,
#: without and with the aromatic flag of the CCD (``pdbx_aromatic_flag``).
_SDF_BOND_TYPES = {
    (1, False): BondType.SINGLE, (2, False): BondType.DOUBLE, (3, False): BondType.TRIPLE,
    (1, True): BondType.AROMATIC_SINGLE, (2, True): BondType.AROMATIC_DOUBLE,
    (3, True): BondType.AROMATIC_TRIPLE,
}


def _aromatic_bonds(res_name: str) -> set[frozenset[str]]:
    """Bonds (pairs of atom names) of a component that biotite's CCD flags as aromatic."""
    import biotite.structure.info as info

    try:
        category = info.get_from_ccd("chem_comp_bond", res_name)
    except Exception:
        return set()
    if category is None or category.row_count == 0 or "pdbx_aromatic_flag" not in category:
        return set()
    return {
        frozenset((str(a), str(b)))
        for a, b, flag in zip(category["atom_id_1"].as_array(str),
                              category["atom_id_2"].as_array(str),
                              category["pdbx_aromatic_flag"].as_array(str))
        if str(flag).strip().upper() == "Y"
    }


@functools.lru_cache(maxsize=None)
def _ccd_component(res_name: str, ccd_path: str | None):
    """Atoms of a component in the pinned CCD file ``ccd_path``
    (``HYDRA_CCD_PATH``, ADR-0004): atom name -> (heavy neighbours ((name,
    element, BondType), ...), number of hydrogens); None if the component is
    unknown, its atoms cannot be named or there is no CCD file.

    Elements, hydrogens and the (Kekule) bond orders come from the record of
    the pinned CCD. The record has no atom names and no aromatic flags: they
    come from biotite's CCD only when it has the same atoms and bonds as the
    record (the rule of services/ccd_templates.py, issue #26); a flagged bond
    gets the aromatic type of its order (AROMATIC_SINGLE, AROMATIC_DOUBLE)."""
    if not ccd_path:
        return None
    # imported here: ccd_templates -> input_metadata imports metal_protonation
    from rdkit import Chem, rdBase

    from hydra_workflow.services.ccd_records import ccd_records, normalize_ccd_name
    from hydra_workflow.services.ccd_templates import sdf_atom_names

    records = ccd_records(str(ccd_path), [normalize_ccd_name(res_name)])
    if not records:
        return None
    # the CCD records are tagged 2D with 3D coordinates: RDKit warns once per record
    with rdBase.BlockLogs():
        mol = Chem.MolFromMolBlock(records[0], sanitize=False, removeHs=False)
    if mol is None:
        return None
    elements = [atom.GetSymbol().strip().upper() for atom in mol.GetAtoms()]
    graph_elements = ["H" if element in ("D", "T") else element for element in elements]
    pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    named, _ = sdf_atom_names(res_name, graph_elements, {frozenset(pair) for pair in pairs})
    if named is None:
        return None
    names = [str(name) for name in named[0]]
    orders = [{Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
               Chem.BondType.TRIPLE: 3}.get(b.GetBondType()) for b in mol.GetBonds()]
    if any(order is None for order in orders):
        return None
    aromatic = _aromatic_bonds(res_name)
    neighbours: list[list[tuple[int, BondType]]] = [[] for _ in elements]
    for (i, j), order in zip(pairs, orders):
        bond_type = _SDF_BOND_TYPES[(order, frozenset((names[i], names[j])) in aromatic)]
        neighbours[i].append((j, bond_type))
        neighbours[j].append((i, bond_type))
    out = {}
    for i in range(len(elements)):
        heavy = tuple((names[j], elements[j], t)
                      for j, t in neighbours[i] if elements[j] not in HYDROGEN_ELEMENTS)
        n_h = sum(1 for j, _ in neighbours[i] if elements[j] in HYDROGEN_ELEMENTS)
        out[names[i]] = (heavy, n_h)
    return out


def _ccd_hydrogens(atoms, i, ccd_path=None):
    """Hydrogens of atom ``i`` in the CCD definition of its component (None if unknown)."""
    component = _ccd_component(str(atoms.res_name[i]), ccd_path)
    entry = None if component is None else component.get(str(atoms.atom_name[i]))
    return None if entry is None else entry[1]


def _acyl_oxygen(atoms, elements, partner, bounds, ccd_path=None):
    """Oxygen that takes the place of the missing carbonyl O of an acyl partner
    (rule L5), or None.

    In the CCD definition of the component the partner carbon belongs to a
    carboxyl group: one doubly bonded O and one singly bonded O that has no
    other heavy neighbour. A condensation (amide, ester, thioester) removes
    one of the two; if the structure lacks the doubly bonded one and keeps
    the other, that oxygen is the carbonyl O of the acyl group.
    """
    if elements[partner] != "C":
        return None
    component = _ccd_component(str(atoms.res_name[partner]), ccd_path)
    entry = None if component is None else component.get(str(atoms.atom_name[partner]))
    if entry is None:
        return None
    start, stop = bounds(partner)
    present = {str(atoms.atom_name[k]): k for k in range(start, stop)}
    oxygens = [(name, bond_type) for name, element, bond_type in entry[0] if element == "O"]
    double = [name for name, bond_type in oxygens if bond_type in _DOUBLE_TYPES]
    single = [name for name, bond_type in oxygens
              if bond_type == BondType.SINGLE and len(component[name][0]) == 1]
    if len(double) != 1 or len(single) != 1 or double[0] in present or single[0] not in present:
        return None
    return int(present[single[0]])


def _partner_kind(atoms, elements, anchor_atom, partner, bounds, ccd_path=None):
    """Chemical class of the partner of an anchor (rule D2), before bond changes.

    The bond orders of a ligand are those of its component in the CCD: a
    carbon whose doubly bonded atom is missing from the structure (the leaving
    atom of the link) forms the double bond to an anchor N (imine, e.g. the
    aldehyde of retinal or PLP); a carbon doubly bonded to an O of the
    structure is a carbonyl; a carbon with aromatic bonds is an aryl carbon;
    otherwise alkyl. Without a CCD entry the class is decided geometrically.
    """
    element = elements[partner]
    if element in ("S", "P"):
        return "sulfonyl/phosphoryl"
    if element == "B":
        return "boron"
    if element != "C":
        return "other"
    start, stop = bounds(partner)
    component = _ccd_component(str(atoms.res_name[partner]), ccd_path)
    entry = None if component is None else component.get(str(atoms.atom_name[partner]))
    if entry is not None:
        heavy, _ = entry
        present = {str(atoms.atom_name[k]) for k in range(start, stop)}
        if _acyl_oxygen(atoms, elements, partner, bounds, ccd_path) is not None:
            return "carbonyl"  # acyl group that kept the other O of its carboxyl group (L5)
        if elements[anchor_atom] == "N" and any(
                name not in present and bond_type in _DOUBLE_TYPES for name, _, bond_type in heavy):
            return "imine"
        if any(el == "O" and name in present and bond_type in _DOUBLE_TYPES
               for name, el, bond_type in heavy):
            return "carbonyl"
        if any(bond_type in _AROMATIC_TYPES for _, _, bond_type in heavy):
            return "aryl"
        return "alkyl"
    coord = atoms.coord
    oxygens = [k for k in range(start, stop) if elements[k] == "O"]
    if any(np.linalg.norm(coord[k] - coord[partner]) <= CARBONYL_MAX_DISTANCE for k in oxygens):
        return "carbonyl"
    if _in_planar_ring(atoms, elements, partner):
        return "aryl"
    if (elements[anchor_atom] == "N"
            and np.linalg.norm(coord[anchor_atom] - coord[partner]) <= IMINE_MAX_DISTANCE):
        return "imine"
    return "alkyl"


def _max_partners(atoms, elements, a, family):
    """Hetero partners an anchor atom can have (D1): an amine N up to four
    substituents in all (quaternary ammonium), every other anchor one."""
    if family != "amine":
        return MAX_PARTNERS["other"]
    neighbours, _ = atoms.bonds.get_bonds(a)
    own = sum(1 for j in neighbours
              if not atoms.hetero[j] and elements[j] not in HYDROGEN_ELEMENTS
              and elements[j] not in METAL_CLASS)
    return max(0, MAX_PARTNERS["amine"] - own)


def find_links(atoms: struc.AtomArray, ccd_path=None) -> tuple[list[Anchor], list[RejectedLink]]:
    """Covalent anchors and the other bonds between protein and hetero residues (rule D1).

    A bond of ``atoms.bonds`` (any type except coordination) between a heavy
    atom of a canonical amino acid (ATOM record) and a heavy atom of a hetero
    residue that is neither water nor a metal is a covalent anchor if

    - the protein atom is one of the anchor atoms the rules know
      (:func:`anchor_family`),
    - its length is at least the sum of the triple-bond covalent radii and at
      most the sum of the single-bond covalent radii + LINK_LENGTH_TOLERANCE,
      and
    - the protein atom has no more such bonds than it can have (an amine N
      up to four substituents in all, every other anchor atom one).

    Backbone links (protein N to a partner atom named C, protein C to a
    partner atom named N) are peptide bonds to caps or modified residues and
    are not considered. The other bonds are returned as rejected links. A
    hetero residue with a rejected link shorter than the sum of the
    triple-bond covalent radii overlaps the protein (atoms built through it,
    alternate conformations): all its rejected links are marked ``overlap``
    (contacts, not bonds). The decision depends on the structure only, so the
    charge step and the hydrogen step find the same anchors.
    """
    if atoms.bonds is None or atoms.array_length() == 0:
        return [], []
    elements = _upper_elements(atoms)
    heavy = ~np.isin(elements, HYDROGEN_ELEMENTS)
    metal = np.isin(elements, list(METAL_CLASS))
    water = np.isin(atoms.res_name, list(WATER_NAMES))
    hetero = np.asarray(atoms.hetero, dtype=bool)
    protein = np.isin(atoms.res_name, list(CANONICAL_AA)) & ~hetero & heavy
    partner_ok = hetero & ~water & ~metal & heavy
    bond_array = atoms.bonds.as_array()
    if len(bond_array) == 0:
        return [], []

    candidates: dict[int, list[tuple[int, float]]] = {}
    for i, j, bond_type in bond_array:
        if bond_type == BondType.COORDINATION:
            continue
        for a, b in ((int(i), int(j)), (int(j), int(i))):
            if not (protein[a] and partner_ok[b]):
                continue
            if (str(atoms.atom_name[a]), str(atoms.atom_name[b])) in (("N", "C"), ("C", "N")):
                continue
            candidates.setdefault(a, []).append(
                (b, float(np.linalg.norm(atoms.coord[a] - atoms.coord[b]))))

    bounds = _residue_bounds(atoms)
    anchors: list[Anchor] = []
    rejected: list[RejectedLink] = []
    for a, partners in sorted(candidates.items()):
        plausible = []
        for b, distance in sorted(partners):
            expected = expected_link_length(elements[a], elements[b])
            shortest = shortest_link_length(elements[a], elements[b])
            if expected is None or shortest is None:
                rejected.append(RejectedLink(a, b, distance,
                                             f"no covalent radius for {elements[a]}-{elements[b]}"))
            elif not shortest <= distance <= expected + LINK_LENGTH_TOLERANCE:
                rejected.append(RejectedLink(
                    a, b, distance,
                    f"length {distance:.2f} A, a covalent {elements[a]}-{elements[b]} bond "
                    f"is {shortest:.2f}-{expected + LINK_LENGTH_TOLERANCE:.2f} A"))
            else:
                plausible.append((b, distance))
        if not plausible:
            continue
        family = anchor_family(atoms, a)
        if family is None:
            rejected.extend(RejectedLink(a, b, d, "no rule for this protein atom")
                            for b, d in plausible)
            continue
        limit = _max_partners(atoms, elements, a, family)
        if len(plausible) > limit:
            rejected.extend(RejectedLink(a, b, d, f"{len(plausible)} hetero partners, at most {limit}")
                            for b, d in plausible)
            continue
        for b, distance in plausible:
            anchors.append(Anchor(a, b, distance, _partner_kind(atoms, elements, a, b, bounds, ccd_path)))
    anchors.sort(key=lambda anchor: (anchor.atom, anchor.partner))
    return anchors, _mark_overlaps(elements, bounds, rejected)


def _mark_overlaps(elements, bounds, rejected):
    """Mark the rejected links of hetero residues that overlap the protein:
    residues with a link shorter than any covalent bond, i.e. than the sum of
    the triple-bond covalent radii (D1)."""
    overlapping = set()
    for link in rejected:
        shortest = shortest_link_length(elements[link.atom], elements[link.partner])
        if shortest is not None and link.distance < shortest:
            overlapping.add(bounds(link.partner)[0])
    if not overlapping:
        return rejected
    return [replace(link, overlap=bounds(link.partner)[0] in overlapping) for link in rejected]


def find_covalent_anchors(atoms: struc.AtomArray, ccd_path=None) -> list[Anchor]:
    """The covalent anchors of :func:`find_links`."""
    return find_links(atoms, ccd_path)[0]


def remove_overlap_links(atoms: struc.AtomArray, rejected: list[RejectedLink]) -> list[RejectedLink]:
    """Remove the rejected links marked ``overlap`` (:func:`find_links`) from
    ``atoms.bonds`` (in place) and return them: contacts of a hetero residue
    that overlaps the protein, which neither the rules nor Hydride treat as
    bonds (rules D1, H1). The other rejected links stay in the bond list: a
    link that is only too long, or a bond of plausible length to a protein
    atom without a rule (e.g. C-mannosyl Trp CD1), may be a real bond."""
    removed = [link for link in rejected if link.overlap]
    for link in removed:
        atoms.bonds.remove_bond(link.atom, link.partner)
    return removed


# ---------------------------------------------------------------------------
# Bond orders of the partner (rules L1, L2, P6)
# ---------------------------------------------------------------------------
def _pyramid_height(atoms, centre, neighbours):
    """Distance of ``centre`` from the plane of its three neighbours (A)."""
    p = atoms.coord[neighbours]
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    norm = np.linalg.norm(normal)
    if norm == 0:
        return 0.0
    return float(abs(np.dot(atoms.coord[centre] - p[0], normal / norm)))


def _activating(bonds, carbon, exclude):
    """True if ``carbon`` carries an electron-withdrawing group of a Michael
    acceptor (C=O, C=N, aromatic C=N or C#N carbon; S=O, P=O or N=O)."""
    elements = bonds.elements
    for k, _ in bonds.heavy(carbon):
        if k == exclude:
            continue
        if elements[k] == "C" and (bonds.has_multiple_bond_to(k, ("O", "N"), (BondType.DOUBLE,))
                                   or bonds.has_multiple_bond_to(k, ("N",), (BondType.AROMATIC_DOUBLE,))
                                   or bonds.has_multiple_bond_to(k, ("N",), (BondType.TRIPLE,))):
            return True
        if elements[k] in ("S", "P", "N") and bonds.has_multiple_bond_to(k, ("O",), (BondType.DOUBLE,)):
            return True
    return False


def _alternating_path(atoms, bonds, start, targets, fixed):
    """Shortest path ``start`` - x = y - ... - target over alternating single
    and double bonds (the first and the last one single) to an atom of
    ``targets``; None if there is none. Bonds of ``fixed`` are not used.
    Neighbours are tried in the order of their atom names, so the path does
    not depend on the order of the atoms."""
    def step(i, types, path):
        found = [(str(atoms.atom_name[j]), j) for j, t in bonds.heavy(i)
                 if t in types and j not in path and frozenset((i, j)) not in fixed]
        return [j for _, j in sorted(found)]

    paths = [(start,)]
    examined = 0
    while paths and examined < _MAX_ALTERNATING_PATHS:
        longer = []
        for path in paths:
            examined += 1
            for j in step(path[-1], _TO_DOUBLE, path):
                if j in targets:
                    return path + (j,)
                longer.extend(path + (j, k) for k in step(j, _TO_SINGLE, path))
        paths = longer
    return None


def _restore_ring_double_bonds(atoms, bonds, changes, links, ccd_path=None):
    """Move double bonds so that ring carbons keep their four bonds (rule L1).

    A lowered bond (L1, L2) leaves the atom at its other end with one bond
    less, which the hydrogen step fills with a hydrogen (the hydroxyl of a
    hemiketal, the methyl of a heme c thioether). A carbon of an aromatic
    ring (a carbon with aromatic bonds) cannot take that hydrogen: the
    component describes the link carbon with a double bond into the ring
    (heme c as HEC: CAB=C3B and CAC=C3C), and with the link the ring has
    another Kekule structure. Two such ring carbons joined by a path of
    alternating single and double bonds exchange the single and the double
    bonds of that path, after which both have four bonds again and every
    atom between them keeps its bond order sum. A ring carbon without a
    second one is left as it is (reported by rule H2).
    """
    open_ring = []
    for change in changes:
        j = change.atom_2
        if (change.rule in ("L1", "L2") and bonds.elements[j] == "C" and j not in open_ring
                and any(t in _AROMATIC_TYPES for _, t in bonds.heavy(j))
                and bonds.order_sum(j) + (_ccd_hydrogens(atoms, j, ccd_path) or 0) < 4):
            open_ring.append(j)
    if len(open_ring) < 2:
        return
    fixed = set(links) | set(bonds.override)

    def name(i):
        return f"{atoms.res_name[i]} {atoms.atom_name[i]}"

    while open_ring:
        start = open_ring.pop(0)
        path = _alternating_path(atoms, bonds, start, set(open_ring), fixed)
        if path is None:
            continue
        open_ring.remove(path[-1])
        message = (f"ring carbons {name(start)} and {name(path[-1])} keep four bonds without "
                   f"a hydrogen: double bonds moved along "
                   f"{'-'.join(str(atoms.atom_name[i]) for i in path)} (Kekule structure)")
        for k, (i, j) in enumerate(zip(path, path[1:])):
            old = bonds.type(i, j)
            new = (_TO_SINGLE if k % 2 else _TO_DOUBLE)[old]
            bonds.override[frozenset((i, j))] = new
            fixed.add(frozenset((i, j)))
            changes.append(BondChange("L1", int(i), int(j), int(old), int(new), message))


def partner_bond_changes(atoms: struc.AtomArray, anchors: list[Anchor],
                         ccd_path=None) -> list[BondChange]:
    """Bond orders the covalent links require (rules L1, L2, P6).

    - L1: a partner carbon with more than four bonds (sum of bond orders,
      link included) was the carbon of a C=O, C=N or C#N group that the anchor
      added to (ketone -> hemiketal, nitrile -> thioimidate): the order of
      that bond is lowered by one. The same for a partner carbon with four
      bonds and three heavy neighbours that keeps a hydrogen of its component
      when it is tetrahedral (PYRAMIDAL_MIN_HEIGHT): its double bond (C=O
      first, else C=C) becomes single (aldehyde -> hemiacetal, vinyl ->
      thioether of heme c); an acyl carbon is planar and keeps its C=O.
      Carbons of aromatic rings that lose a double bond this way get one
      back from the ring (:func:`_restore_ring_double_bonds`: heme c
      deposited as HEC).
    - L2: a partner carbon in a non-aromatic C=C or C#C bond whose other
      carbon carries an electron-withdrawing group (Michael acceptor:
      acrylamide, vinyl sulfone, maleimide, ynamide) took the anchor in a
      conjugate addition: the order of that bond is lowered by one.
    - P6: the link of an amine anchor to an imine carbon (D2) is a C=N
      double bond (Schiff base).
    - L5: a partner carbon of a carboxyl group whose CCD carbonyl O is
      missing while the other O of the group is present (:func:`_acyl_oxygen`)
      is an acyl carbon: its bond to the remaining O is a C=O double bond.

    The changes depend on the structure only; the hydrogen step applies them
    to its bond list (rule H1).
    """
    if not anchors:
        return []
    elements = _upper_elements(atoms)
    bonds = _Bonds(atoms, elements)
    bounds = _residue_bounds(atoms)
    changes: list[BondChange] = []
    links = {frozenset((a.atom, a.partner)) for a in anchors}

    def lower(rule, i, j, message):
        old = bonds.type(i, j)
        new = _LOWERED.get(old)
        if new is None:
            return
        bonds.override[frozenset((i, j))] = new
        changes.append(BondChange(rule, int(i), int(j), int(old), int(new), message))

    def name(i):
        return f"{atoms.res_name[i]} {atoms.atom_name[i]}"

    for anchor in anchors:
        a, b = anchor.atom, anchor.partner
        if elements[b] != "C":
            continue
        # L5: acyl group whose CCD carbonyl O is missing
        oxygen = _acyl_oxygen(atoms, elements, b, bounds, ccd_path)
        if oxygen is not None:
            old = bonds.type(b, oxygen)
            if old == BondType.SINGLE and bonds.order_sum(b) + 1 <= 4:
                bonds.override[frozenset((b, oxygen))] = BondType.DOUBLE
                changes.append(BondChange(
                    "L5", int(b), int(oxygen), int(old), int(BondType.DOUBLE),
                    f"acyl group {name(b)}={name(oxygen)}: the carbonyl O of the component is "
                    f"missing, {name(oxygen)} takes its place"))
            continue
        # P6: Schiff base
        if anchor.partner_kind == "imine" and anchor_family(atoms, a) == "amine":
            old = bonds.type(a, b)
            if (old is not None and old not in _DOUBLE_TYPES
                    and bonds.order_sum(b) + 1 <= 4 and bonds.order_sum(a) + 1 <= 4):
                bonds.override[frozenset((a, b))] = BondType.DOUBLE
                changes.append(BondChange(
                    "P6", int(a), int(b), int(old), int(BondType.DOUBLE),
                    f"imine {name(a)}={name(b)} (Schiff base)"))
            continue
        # L1: addition to a C=O, C=N or C#N group of the partner
        multiple = [(j, t) for j, t in bonds.heavy(b)
                    if t in _LOWERED and frozenset((b, j)) not in links]
        hetero_multiple = sorted((x for x in multiple if elements[x[0]] in ("O", "N", "S")),
                                 key=lambda x: ("O", "N", "S").index(elements[x[0]]))
        if bonds.order_sum(b) > 4:
            for j, _ in hetero_multiple + [x for x in multiple if elements[x[0]] == "C"]:
                if bonds.order_sum(b) <= 4:
                    break
                lower("L1", b, j, f"{name(b)} has {bonds.order_sum(b)} bonds with the link to "
                                  f"{name(a)}: addition to {name(b)}-{name(j)}")
            continue
        n_heavy = len(bonds.heavy(b))
        doubles = [x for x in hetero_multiple if x[1] == BondType.DOUBLE]
        doubles += [x for x in multiple if x[1] == BondType.DOUBLE and elements[x[0]] == "C"]
        if (bonds.order_sum(b) == 4 and n_heavy == 3 and doubles
                and (_ccd_hydrogens(atoms, b, ccd_path) or 0) > 0):
            height = _pyramid_height(atoms, b, [j for j, _ in bonds.heavy(b)])
            if height >= PYRAMIDAL_MIN_HEIGHT:
                # a tetrahedral carbon with three heavy neighbours keeps its
                # hydrogen and has no double bond (aldehyde -> hemiacetal,
                # vinyl -> thioether of heme c)
                j = doubles[0][0]
                lower("L1", b, j, f"{name(b)} keeps a hydrogen and is tetrahedral "
                                  f"({height:.2f} A from the plane of its neighbours): "
                                  f"addition of {name(a)} to {name(b)}-{name(j)}")
                continue
        # L2: conjugate addition to an activated C=C or C#C bond
        for j, t in multiple:
            if elements[j] == "C" and _activating(bonds, j, exclude=b):
                lower("L2", b, j, f"conjugate addition of {name(a)} to {name(b)}-{name(j)} "
                                  f"(Michael acceptor)")
                break
    _restore_ring_double_bonds(atoms, bonds, changes, links, ccd_path)
    return changes


def apply_bond_changes(atoms, changes):
    """Set the bond types of ``changes`` in ``atoms.bonds`` (in place)."""
    for change in changes:
        atoms.bonds.add_bond(change.atom_1, change.atom_2, BondType(change.new_type))


# ---------------------------------------------------------------------------
# Groups protected from the metal-site rules (rule M1)
# ---------------------------------------------------------------------------
def _carboxyl_group(atoms, i):
    """Both oxygens of the carboxyl group of anchor ``i``, or None."""
    res_name = str(atoms.res_name[i])
    name = str(atoms.atom_name[i])
    names = _residue_atoms(atoms, i)
    pair = CARBOXYL_GROUPS.get(res_name)
    if pair is not None and name in pair:
        if all(n in names for n in pair):
            return [names[n] for n in pair]
        return None
    if name in ("O", "OXT") and "O" in names and "OXT" in names:
        return [names["O"], names["OXT"]]
    return None


def anchored_group_atoms(atoms: struc.AtomArray, anchors=None,
                         ccd_path=None) -> tuple[set[int], set[int]]:
    """Atoms and residues of anchored groups (protected from the metal-site rules).

    Returns the atom indices whose charge the covalent-anchor rules decide
    (the anchor, the other O of its carboxyl group, both N of its imidazole
    ring) and the residue start indices of all anchored residues (no side-chain
    flips; covalent-anchor rule M1).
    """
    if anchors is None:
        anchors = find_covalent_anchors(atoms, ccd_path)
    group: set[int] = set()
    residues: set[int] = set()
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    for anchor in anchors:
        i = anchor.atom
        k = np.searchsorted(starts, i, side="right") - 1
        residues.add(int(starts[k]))
        group.add(i)
        res_name = str(atoms.res_name[i])
        name = str(atoms.atom_name[i])
        if res_name == "HIS" and name in HIS_RING_N:
            names = _residue_atoms(atoms, i)
            group.update(names[n] for n in HIS_RING_N if n in names)
        else:
            carboxyl = _carboxyl_group(atoms, i)
            if carboxyl is not None:
                group.update(carboxyl)
    return group, residues


# ---------------------------------------------------------------------------
# Rule implementation helpers
# ---------------------------------------------------------------------------
class _State:
    def __init__(self, atoms, charges, topo, ph, label):
        self.atoms = atoms
        self.charges = charges
        self.topo = topo
        self.ph = ph
        self.label = label
        self.elements = topo.elements
        self.applications: list[RuleApplication] = []
        self.warnings: list[RuleWarning] = []

    def set(self, rule, atom, new_charge, partners, message=""):
        old = int(self.charges[atom])
        self.charges[atom] = new_charge
        self.applications.append(RuleApplication(
            rule, int(atom), tuple(int(p) for p in partners), old, int(new_charge), message))

    def note(self, rule, atom, partners, message="", warn=False):
        """Record a rule that leaves the charge unchanged."""
        charge = int(self.charges[atom])
        self.applications.append(RuleApplication(
            rule, int(atom), tuple(int(p) for p in partners), charge, charge, message))
        if warn:
            self.warn(rule, atom, message)

    def set_or_note(self, rule, atom, new_charge, partners, message="", warn=False):
        if int(self.charges[atom]) != int(new_charge):
            self.set(rule, atom, new_charge, partners, message)
            if warn:
                self.warn(rule, atom, message)
        else:
            self.note(rule, atom, partners, message, warn=warn)

    def warn(self, rule, atom, message):
        self.warnings.append(RuleWarning(rule, None if atom is None else int(atom), message))


def _partner_text(state, partners):
    return ", ".join(state.label(p) for p in partners)


def _unit(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def _nh_direction(state, n):
    """Direction of the N-H bond of ``n``: bisector of the exterior angle of its
    two heavy neighbours (None for another number of neighbours)."""
    neighbours = [j for j, _ in state.topo.neighbors(n)]
    if len(neighbours) != 2:
        return None
    coord = state.atoms.coord
    return _unit(_unit(coord[n] - coord[neighbours[0]]) + _unit(coord[n] - coord[neighbours[1]]))


def _angle_to(direction, origin, target):
    v = _unit(target - origin)
    return float(np.degrees(np.arccos(np.clip(np.dot(direction, v), -1.0, 1.0))))


def _oh_can_point_at(state, o, target):
    """True if the hydrogen of the hydroxyl O ``o`` can point at ``target``: it
    lies on a cone around the C-O bond (C-O-H angle HYDROXYL_ANGLE), so the
    smallest angle between the O-H and the O->target direction is the
    difference between the C-O...target angle and HYDROXYL_ANGLE."""
    neighbours = [j for j, _ in state.topo.neighbors(o)]
    if len(neighbours) != 1:
        return False
    coord = state.atoms.coord
    c_o_target = _angle_to(_unit(coord[neighbours[0]] - coord[o]), coord[o], coord[target])
    return abs(c_o_target - HYDROXYL_ANGLE) <= HBOND_MAX_ANGLE


def _oxyanion_donors(state, oxygen):
    """N-H and O-H donors of hydrogen bonds to ``oxygen`` (oxyanion hole, rule
    L3): list of (atom, distance)."""
    atoms, elements = state.atoms, state.elements
    coord = atoms.coord
    candidates = np.flatnonzero((elements == "N") | (elements == "O"))
    distances = np.linalg.norm(coord[candidates] - coord[oxygen], axis=1)
    donors = []
    for k, distance in zip(candidates[distances <= HBOND_MAX_DISTANCE],
                           distances[distances <= HBOND_MAX_DISTANCE]):
        k = int(k)
        res_name, name = str(atoms.res_name[k]), str(atoms.atom_name[k])
        if atoms.hetero[k] or res_name not in CANONICAL_AA:
            continue
        if elements[k] == "O":
            if (res_name, name) not in OH_DONORS:
                continue
            if state.topo.n_hydrogens(k, state.charges) == 0:
                continue  # bound (anchor) or deprotonated
            if not _oh_can_point_at(state, k, oxygen):
                continue
            donors.append((k, float(distance)))
            continue
        backbone = name == "N" and res_name != "PRO"
        if not (backbone or (res_name, name) in NH_DONORS):
            continue
        if state.topo.n_hydrogens(k, state.charges) == 0:
            continue
        direction = _nh_direction(state, k)
        if direction is not None and _angle_to(direction, coord[k], coord[oxygen]) > HBOND_MAX_ANGLE:
            continue
        donors.append((k, float(distance)))
    return donors


def _fluoroalkyl(state, carbon, exclude):
    """A carbon neighbour of ``carbon`` (not in ``exclude``) with at least
    EWG_MIN_HALOGENS halogens (CF3, CHF2; rule L3), or None."""
    topo, elements = state.topo, state.elements
    for k, _ in topo.neighbors(carbon):
        if k in exclude or elements[k] != "C":
            continue
        if sum(1 for j, _ in topo.neighbors(k) if elements[j] in _HALOGENS) >= EWG_MIN_HALOGENS:
            return k
    return None


def _aldehyde_carbon(state, carbon, exclude):
    """A carbon neighbour of ``carbon`` (not in ``exclude``) that is an aldehyde
    carbon (one doubly bonded O) or its hydrate (two hydroxyl O) and has no
    other heavy neighbour: the second carbon of an alpha-ketoaldehyde (glyoxal)
    whose keto carbon forms the adduct (rule L3). Returns its index or None."""
    topo, elements = state.topo, state.elements
    for k, _ in topo.neighbors(carbon):
        if k in exclude or elements[k] != "C":
            continue
        others = [(j, t) for j, t in topo.neighbors(k) if j != carbon]
        if not others or any(elements[j] != "O" or len(topo.neighbors(j)) != 1 for j, _ in others):
            continue
        types = [t for _, t in others]
        aldehyde = types == [BondType.DOUBLE]
        hydrate = len(types) == 2 and all(t in (BondType.SINGLE, BondType.ANY) for t in types)
        if aldehyde or hydrate:
            return k
    return None


def _electron_withdrawing(state, carbon, exclude):
    """A neighbour of ``carbon`` (not in ``exclude``) that withdraws electrons:
    a carbon with EWG_MIN_HALOGENS halogens (CF3, CHF2) or with a C=O, C=N or
    C#N bond (carbonyl, imine, nitrile; also an aromatic C=N, e.g. the carbon of
    a thiazole or pyridine next to the ring N). Returns its index or None."""
    topo, elements = state.topo, state.elements
    for k, _ in topo.neighbors(carbon):
        if k in exclude or elements[k] != "C":
            continue
        neighbours = topo.neighbors(k)
        if sum(1 for j, _ in neighbours if elements[j] in _HALOGENS) >= EWG_MIN_HALOGENS:
            return k
        if any((t in _DOUBLE_TYPES and elements[j] in ("O", "N"))
               or (t == BondType.TRIPLE and elements[j] == "N") for j, t in neighbours):
            return k
    return None


# ---------------------------------------------------------------------------
# Partner atoms (rules L3, L4)
# ---------------------------------------------------------------------------
def _apply_partner_rules(state, anchors, changes=()):
    """Oxyanions of tetrahedral adducts (L3), tetrahedral boronates (L4) and
    the carbonyl O of acyl groups without their CCD carbonyl O (L5)."""
    topo, elements = state.topo, state.elements
    acyl_oxygen = {c.atom_1: c.atom_2 for c in changes if c.rule == "L5"}
    done = set()
    for anchor in anchors:
        a, b = anchor.atom, anchor.partner
        if b in done:
            continue
        done.add(b)
        if b in acyl_oxygen:
            state.set_or_note("L5", acyl_oxygen[b], 0, [a],
                              f"carbonyl O of the acyl group bound to {state.label(a)}: the "
                              "carbonyl O of the component is missing (no hydrogen)")
            continue
        if elements[b] == "B":
            n_bonds = topo.bond_order_sum(b)
            if n_bonds == 4:
                state.set_or_note("L4", b, -1, [a],
                                  f"tetrahedral boronate: B bound to {state.label(a)} and three "
                                  "other atoms")
            continue
        if elements[b] != "C":
            continue
        neighbours = topo.neighbors(b)
        if any(t != BondType.SINGLE and t != BondType.ANY for _, t in neighbours):
            continue  # not a tetrahedral adduct carbon
        # terminal O of the partner residue (hemiketal, hemithioketal, carbinolamine)
        oxygens = [j for j, _ in neighbours
                   if j != a and elements[j] == "O" and state.atoms.hetero[j]
                   and len(topo.neighbors(j)) == 1]
        for o in oxygens:
            donors = _oxyanion_donors(state, o)
            donor_text = ", ".join(f"{state.label(k)} {d:.2f} A" for k, d in donors) or "none"
            # the hydroxyl donors of an oxyanion hole are named only where one is found
            donor_kind = "N-H/O-H" if any(elements[k] == "O" for k, _ in donors) else "N-H"
            if elements[a] in ("S", "SE"):
                message = (f"hydroxyl of the hemithioketal/hemithioacetal of {state.label(a)}: no "
                           f"measured pKa, both states observed ({donor_kind} donors {donor_text}; "
                           "review)")
                state.set_or_note("L3", o, 0, [a], message, warn=True)
                continue
            fluoro = _fluoroalkyl(state, b, exclude={a, o})
            aldehyde = None if fluoro is not None else _aldehyde_carbon(state, b, exclude={a, o})
            if fluoro is not None:
                kind = "fluoroalkyl"
                substituent = f"fluoroalkyl {state.atoms.atom_name[fluoro]}"
            elif aldehyde is not None:
                kind = "aldehyde"
                substituent = (f"aldehyde carbon {state.atoms.atom_name[aldehyde]} "
                               "(alpha-ketoaldehyde adduct)")
            else:
                kind = "other"
                substituent = "no fluoroalkyl substituent"
            pka, _ = ADDUCT_PKA[kind]
            needed = OXYANION_MIN_DONORS
            if len(donors) >= needed and state.ph > pka:
                state.set_or_note(
                    "L3", o, -1, [a],
                    f"oxyanion of the tetrahedral adduct of {state.label(a)}: {substituent}, "
                    f"pKa {pka:.1f} < pH {state.ph:g}, {donor_kind} donors {donor_text}")
            else:
                reason = (f"{len(donors)} {donor_kind} donor(s) ({donor_text}), {needed} needed"
                          if len(donors) < needed else f"pKa {pka:.1f} >= pH {state.ph:g}")
                state.set_or_note(
                    "L3", o, 0, [a],
                    f"hydroxyl of the tetrahedral adduct of {state.label(a)}: {substituent}, {reason}")
            if kind != "other" or len(donors) < needed:
                continue
            # the pKa of the class "other" decides: flag what the measurements leave open
            withdrawing = _electron_withdrawing(state, b, exclude={a, o})
            low, high = ADDUCT_PKA_RANGE
            if withdrawing is not None and state.ph <= pka:
                state.warn("L3", o,
                           f"hydroxyl of the tetrahedral adduct of {state.label(a)}: the adduct "
                           f"carbon carries an electron-withdrawing group "
                           f"({state.atoms.atom_name[withdrawing]}); pKa {pka:.1f} was measured "
                           "for a chloromethyl ketone adduct, and the adducts measured with "
                           f"such groups are more acidic (fluoroalkyl "
                           f"{ADDUCT_PKA['fluoroalkyl'][0]:.1f}, aldehyde "
                           f"{ADDUCT_PKA['aldehyde'][0]:.1f}) (review)")
            elif low <= state.ph <= high:
                state.warn("L3", o,
                           f"tetrahedral adduct of {state.label(a)}: pKa {pka:.1f} is that of a "
                           "chloromethyl ketone adduct of trypsin; the measured values of such "
                           f"adducts range from {low:.2f} to {high:.1f}, which includes pH "
                           f"{state.ph:g} (review)")


# ---------------------------------------------------------------------------
# Protein anchor atoms (rules P1-P10)
# ---------------------------------------------------------------------------
def _final_kind(state, anchor, changed_partners):
    """Partner class after the bond changes: an adduct carbon (L1, L2) is sp3."""
    if anchor.partner in changed_partners and anchor.partner_kind in ("carbonyl", "alkyl"):
        return "alkyl"
    return anchor.partner_kind


def _withdrawn_partner(state, anchor_atom, partner):
    """Description of an electron-withdrawing neighbour of an alkyl partner
    carbon (heteroatom, carbonyl or fluoroalkyl carbon), or None."""
    elements = state.elements
    for k, _ in state.topo.neighbors(partner):
        if k == anchor_atom:
            continue
        if elements[k] in ("O", "N", "S") or elements[k] in _HALOGENS:
            return f"{state.atoms.atom_name[k]} on {state.atoms.atom_name[partner]}"
    ewg = _electron_withdrawing(state, partner, exclude={anchor_atom})
    return None if ewg is None else f"{state.atoms.atom_name[ewg]} next to {state.atoms.atom_name[partner]}"


_SCHIFF_BASE_REVIEW = ("protonated Schiff base (review: internal aldimines of aminotransferases "
                       "have pKa 6.3-6.8 and may be neutral; for a neutral Schiff base set the "
                       "charge of this N to 0 in a recompute, the C=N bond stays)")


def _ortho_hydroxyl(state, nitrogen, carbon):
    """Oxygen of the hydroxyl group ortho to the imine carbon ``carbon`` on a
    pyridine ring (O3 of pyridoxal phosphate), or None: a terminal O on a ring
    carbon next to the ring carbon that carries the imine carbon."""
    topo, elements = state.topo, state.elements
    for ring_carbon, _ in topo.neighbors(carbon):
        if ring_carbon == nitrogen or elements[ring_carbon] != "C":
            continue
        ring = topo.ring(ring_carbon, max_size=6)
        if (ring is None or len(ring) != 6 or not all(topo.is_aromatic(k) for k in ring)
                or not any(elements[k] == "N" for k in ring)):
            continue
        for ortho, _ in topo.neighbors(ring_carbon):
            if ortho not in ring:
                continue
            for o, bond_type in topo.neighbors(ortho):
                if (elements[o] == "O" and len(topo.neighbors(o)) == 1
                        and bond_type in (BondType.SINGLE, BondType.ANY)):
                    return o
    return None


def _schiff_base(state, nitrogen, carbons, what, text, distance):
    """Protonated Schiff base of ``nitrogen`` with its imine carbon(s) (rule P6);
    with pyridoxal phosphate the ketoenamine form, i.e. the hydroxyl ortho to
    the imine carbon is the phenolate."""
    state.set_or_note("P6", nitrogen, 1, carbons,
                      f"{what} bound to the imine carbon of {text} (Schiff base C=N, "
                      f"{distance:.2f} A): {_SCHIFF_BASE_REVIEW}", warn=True)
    for carbon in carbons:
        oxygen = _ortho_hydroxyl(state, nitrogen, carbon)
        if oxygen is None:
            continue
        if state.topo.n_hydrogens(oxygen, state.charges) > 0:
            state.set("P6", oxygen, int(state.charges[oxygen]) - 1, [nitrogen],
                      f"phenolate of the ketoenamine form of the Schiff base of "
                      f"{state.label(nitrogen)}: the proton of the hydroxyl ortho to the imine "
                      "carbon is the one on the Schiff base N")
        else:
            state.note("P6", oxygen, [nitrogen],
                       f"phenolate ortho to the imine carbon of the Schiff base of "
                       f"{state.label(nitrogen)} (ketoenamine form)")


def _modified_lysine_schiff_bases(state):
    """Schiff bases inside modified lysine residues (rule P6): the NZ of a
    hetero residue with the side chain of lysine (LYSINE_SIDE_CHAIN, bonded in
    this order) whose only other heavy neighbour is a carbon of the same
    residue, doubly bonded to it. Returns [(NZ, carbon, distance)]."""
    atoms, topo, elements = state.atoms, state.topo, state.elements
    found = []
    for nz in np.flatnonzero(np.asarray(atoms.hetero, dtype=bool)
                             & (atoms.atom_name == LYSINE_SIDE_CHAIN[-1]) & (elements == "N")):
        nz = int(nz)
        names = _residue_atoms(atoms, nz)
        chain = [names.get(name) for name in LYSINE_SIDE_CHAIN]
        if any(k is None for k in chain):
            continue
        if not all(any(j == b for j, _ in topo.neighbors(a)) for a, b in zip(chain, chain[1:])):
            continue
        others = [(j, t) for j, t in topo.neighbors(nz) if j != chain[-2]]
        if len(others) != 1:
            continue
        carbon, bond_type = others[0]
        if (elements[carbon] != "C" or bond_type != BondType.DOUBLE
                or not _same_residue(atoms, carbon, nz)):
            continue
        found.append((nz, carbon, float(np.linalg.norm(atoms.coord[nz] - atoms.coord[carbon]))))
    return found


def _amine_rule(state, atom, anchors, what, changed_partners):
    """Lys NZ or N-terminal N bound to hetero residue(s) (rules P4-P6)."""
    partners = [a.partner for a in anchors]
    kinds = {_final_kind(state, a, changed_partners) for a in anchors}
    text = _partner_text(state, partners)
    if kinds & {"carbonyl", "sulfonyl/phosphoryl"}:
        kind = "acyl" if "carbonyl" in kinds else "sulfonyl/phosphoryl"
        state.set_or_note("P4", atom, 0, partners,
                          f"{what} bound to the {kind} group of {text}: neutral amide")
        for partner in partners:
            # -NH-PO3: no ester or other substituent on the phosphorus
            if (state.topo.elements[partner] == "P"
                    and len(state.topo.terminal_oxygens(partner)) >= 3):
                state.warn("P4", atom,
                           f"{what} bound to the unsubstituted phosphoryl group of "
                           f"{state.label(partner)}: the N of such a phosphoramidate is "
                           "basic in solution (pKa about 9.6, zwitterion); kept neutral "
                           "(review)")
        return
    if "imine" in kinds:
        distance = min(a.distance for a in anchors if a.partner_kind == "imine")
        _schiff_base(state, atom, partners, what, text, distance)
        return
    if kinds <= {"alkyl", "aryl"}:
        n_heavy = len(state.topo.neighbors(atom))
        if n_heavy >= 4:
            state.set_or_note("P5", atom, 1, partners,
                              f"{what} bound to {text}: quaternary ammonium (four substituents)")
            return
        aryl = "aryl" in kinds
        lysine = what.startswith("Lys")
        model = PROPKA_MODEL_PKA["LYS" if lysine else "N+"]
        pka = GROUP_PKA["arylammonium"][0] if aryl else model
        kind = "aryl" if aryl else "alkyl"
        basis = f"pKa {pka:.1f} ({'anilinium' if aryl else 'amine'})"
        if state.ph < pka:
            state.set_or_note("P5", atom, 1, partners,
                              f"{what} bound to the {kind} carbon of {text}: ammonium "
                              f"(pH {state.ph:g} < {basis})")
        else:
            state.set_or_note("P5", atom, 0, partners,
                              f"{what} bound to the {kind} carbon of {text}: neutral amine "
                              f"(pH {state.ph:g} >= {basis})")
        for anchor in anchors:
            withdrawn = _withdrawn_partner(state, atom, anchor.partner)
            if withdrawn is not None and not aryl:
                state.warn("P5", atom,
                           f"{what} bound to {state.label(anchor.partner)} with an "
                           f"electron-withdrawing group ({withdrawn}): its pKa is probably "
                           "lower than assumed")
        return
    state.note("P10", atom, partners,
               f"{what} bound to {text} (unsupported partner); charge left unchanged",
               warn=True)


def _ester_rule(state, atom, anchors, anchored_atoms):
    """Esterified carboxyl group of Asp, Glu or the C-terminus (rule P7)."""
    partners = [a.partner for a in anchors]
    group = _carboxyl_group(state.atoms, atom)
    if group is None:
        state.note("P10", atom, partners,
                   "carboxyl oxygen bound to a hetero residue but the group is "
                   "incomplete; charge left unchanged", warn=True)
        return
    if any(a.rule == "P7" and a.atom in group for a in state.applications):
        return  # handled with the other O of the group
    if all(o in anchored_atoms for o in group):
        for o in group:
            state.note("P7", o, partners,
                       "both carboxyl oxygens bound to hetero residues; "
                       "left unchanged", warn=True)
        return
    text = _partner_text(state, partners)
    free = next(o for o in group if o != atom)
    names = _residue_atoms(state.atoms, atom)
    carbon = names.get(CARBOXYL_CARBON[str(state.atoms.atom_name[atom])])
    double_on_bound = carbon is not None and any(
        j == atom and t in _DOUBLE_TYPES for j, t in state.topo.neighbors(carbon))
    if double_on_bound:
        state.set_or_note("P7", atom, 1, partners,
                          f"ester with {text}; the CCD double bond is on this O: +1 for the "
                          "CCD bond orders (ester resonance form, no hydrogen)")
        state.set_or_note("P7", free, -1, partners,
                          f"free O of the ester of {state.atoms.atom_name[atom]} with {text}: "
                          "-1 for the CCD bond orders (no hydrogen)")
    else:
        state.set_or_note("P7", atom, 0, partners, f"ester with {text}")
        state.set_or_note("P7", free, 0, partners,
                          f"carbonyl O of the ester of {state.atoms.atom_name[atom]} with {text}")


def _ring_neighbours(topo, n, ring_set):
    return [j for j, _ in topo.neighbors(n) if j in ring_set]


def _acceptor_group_charge(state, o):
    """Formal charge of the group of an acceptor O: the O, the atom it is bound
    to and the other oxygens of that atom (-1 for either O of a carboxylate or
    of a phosphate diester, 0 for a carbonyl, a nitro group or an ester, also
    one written as bound O +1 / free O -1 by rule P7)."""
    topo = state.topo
    charge = int(state.charges[o])
    neighbours = topo.neighbors(o)
    if len(neighbours) == 1:
        centre = neighbours[0][0]
        charge += int(state.charges[centre])
        charge += sum(int(state.charges[k]) for k, _ in topo.neighbors(centre)
                      if k != o and state.elements[k] == "O")
    return charge


def _hbond_acceptor(state, n, ring_set):
    """O acceptor of a hydrogen bond from the free ring N (rules P2, P3), or None:
    (atom, distance, deviation from the N-H direction, charge of its group).

    The acceptor carries no hydrogen (from the charges and bond orders), is not
    water, belongs to another residue, lies within HBOND_MAX_DISTANCE and within
    HBOND_MAX_ANGLE of the N-H direction (bisector of the exterior ring angle).
    The closest anionic acceptor (:func:`_acceptor_group_charge` < 0) is
    returned if there is one, otherwise the closest neutral one.
    """
    atoms = state.atoms
    elements = state.elements
    coord = atoms.coord
    candidates = np.flatnonzero(elements == "O")
    if len(candidates) == 0:
        return None
    neighbours = _ring_neighbours(state.topo, n, ring_set)
    if len(neighbours) != 2:
        return None
    direction = _unit(_unit(coord[n] - coord[neighbours[0]]) + _unit(coord[n] - coord[neighbours[1]]))
    distances = np.linalg.norm(coord[candidates] - coord[n], axis=1)
    neutral = None
    for k in np.argsort(distances):
        if distances[k] > HBOND_MAX_DISTANCE:
            break
        o = int(candidates[k])
        if str(atoms.res_name[o]) in WATER_NAMES or _same_residue(atoms, o, n):
            continue
        if state.topo.n_hydrogens(o, state.charges) > 0:
            continue
        deviation = _angle_to(direction, coord[n], coord[o])
        if deviation > HBOND_MAX_ANGLE:
            continue
        charge = _acceptor_group_charge(state, o)
        if charge < 0:
            return o, float(distances[k]), deviation, charge
        if neutral is None:
            neutral = (o, float(distances[k]), deviation, charge)
    return neutral


def _his_substituent_pka(state, ring_n, partners):
    """pKa of the imidazolium of a His with one substituted ring N (rule P3):
    (pKa, description of the substituent, True if the value is tabulated for
    its class in HIS_SUBSTITUENT_PKA)."""
    topo, elements = state.topo, state.elements
    key = basis = None
    for p in partners:
        if elements[p] != "C":
            basis = f"{elements[p].capitalize()} substituent"
            break
        neighbours = topo.neighbors(p)
        if any(t in _DOUBLE_TYPES and elements[j] == "O" for j, t in neighbours):
            key, basis = "acyl", "acyl substituent"
        elif any(t in _AROMATIC_TYPES for _, t in neighbours):
            key, basis = "electron_withdrawing", "aryl substituent"
        elif _electron_withdrawing(state, p, exclude={ring_n}) is not None:
            key, basis = "electron_withdrawing", "carbonylmethyl substituent"
        elif any(j != ring_n and elements[j] == "C" and topo.is_aromatic(j)
                 for j, _ in neighbours):
            key, basis = "arylmethyl", "arylmethyl substituent"
        else:
            name = str(state.atoms.atom_name[ring_n])
            key, basis = f"alkyl_{name}", f"alkyl substituent on {name}"
        break
    if key is None:
        return PROPKA_MODEL_PKA["HIS"], f"{basis}, no pKa for this class: as His", False
    return HIS_SUBSTITUENT_PKA[key][0], basis, True


def _apply_his_rules(state, his_anchors, metal_donors):
    """His with substituted ring N (rules P1-P3)."""
    his_states = {}
    atoms = state.atoms
    for start, anchored in sorted(his_anchors.items()):
        names = _residue_atoms(atoms, start)
        partners = [a.partner for anchors in anchored.values() for a in anchors]
        first = next(iter(anchored))
        if not all(n in names for n in HIS_RING):
            state.note("P10", first, partners,
                       "incomplete imidazole bound to a hetero residue; left unchanged",
                       warn=True)
            continue
        nd1, ne2 = names["ND1"], names["NE2"]
        ring_set = {names[n] for n in HIS_RING}
        substituted = sorted(anchored)
        text = _partner_text(state, partners)
        sub_names = "/".join(str(atoms.atom_name[i]) for i in substituted)

        def apply(rule, cationic, message):
            if cationic:
                charge_nd1, charge_ne2 = 1, 0
                encoding = "imidazolium"
            elif substituted == [nd1]:
                # neutral, no H on either N: with the CCD double bond ND1=CE1
                # the substituted ND1 has four bonds (+1) and NE2 two (-1)
                charge_nd1, charge_ne2 = 1, -1
                encoding = "neutral (ND1 +1 / NE2 -1 for the CCD bond orders)"
            else:
                charge_nd1, charge_ne2 = 0, 0
                encoding = "neutral"
            state.set_or_note(rule, nd1, charge_nd1, partners, message)
            state.set_or_note(rule, ne2, charge_ne2, partners, message)
            his_states[start] = f"{encoding} ({sub_names}-substituted)"

        if len(substituted) == 2:
            apply("P3", True, f"both ring N bound to hetero residues ({text}): imidazolium")
            continue
        free = ne2 if substituted[0] == nd1 else nd1
        free_name = str(atoms.atom_name[free])
        if free in metal_donors:
            apply("P1", False,
                  f"{sub_names} bound to {text}, {free_name} coordinates a metal: "
                  "neutral, no H on either N")
            continue
        acceptor = _hbond_acceptor(state, free, ring_set)
        if acceptor is not None and acceptor[3] < 0:
            o, distance, deviation, charge = acceptor
            apply("P2", True,
                  f"{sub_names} bound to {text}, {free_name}-H...{state.label(o)} "
                  f"{distance:.2f} A, {deviation:.0f} deg from the N-H direction "
                  f"(anionic acceptor, group charge {charge:+d}): imidazolium")
            continue
        pka, basis, tabulated = _his_substituent_pka(state, substituted[0], partners)
        if state.ph < pka:
            apply("P3", True, f"{sub_names} bound to {text}: imidazolium "
                              f"(pH {state.ph:g} < pKa {pka:.1f}: {basis})")
        else:
            apply("P3", False, f"{sub_names} bound to {text}: neutral, no H on "
                               f"{free_name} (pH {state.ph:g} >= pKa {pka:.1f}: {basis})")
        if acceptor is not None:
            o, distance, deviation, _ = acceptor
            state.warn("P3", free,
                       f"{free_name} of the His bound to {text} is {distance:.2f} A from the "
                       f"neutral acceptor {state.label(o)} ({deviation:.0f} deg from the N-H "
                       "direction): an imidazolium would donate this hydrogen bond, but P2 "
                       "applies to anionic acceptors only; decided by the pKa (review)")
        if not tabulated:
            state.warn("P3", free,
                       f"His bound to {text}: no pKa is tabulated for an imidazole with this "
                       f"substituent; the model pKa of His ({pka:.1f}) was used (review)")
    return his_states


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def assign_covalent_anchor_charges(
    atoms: struc.AtomArray,
    charges,
    ph: float,
    *,
    label=None,
    ccd_path=None,
) -> CovalentAnchorResult:
    """Formal charges at covalent links between protein and hetero residues.

    Parameters
    ----------
    atoms
        Heavy-atom structure with a :class:`~biotite.structure.BondList`
        (CCD bond orders for the residues, the covalent links), as the source
        structure of the final Hydride step without hydrogens.
    charges
        Formal charges of the earlier steps, in ``atoms`` order.
    ph
        pH of the decisions P3, P5 and L3.
    label
        Function atom index -> label used in messages (default
        :func:`~hydra_workflow.services.metal_protonation.core.atom_label`).
    ccd_path
        The pinned CCD file (``HYDRA_CCD_PATH``): bond orders and hydrogens
        of the partner components, radical centres for the metal contacts
        of rule P3. None: no component is known (geometric classes, D2) and
        there are no radical centres.

    Returns
    -------
    CovalentAnchorResult
        ``charges`` (int, in ``atoms`` order), the anchors, the bond changes,
        rule applications, states of substituted histidines, warnings and the
        rejected links.
    """
    if not isinstance(atoms, struc.AtomArray):
        raise TypeError("An AtomArray (single model) is required")
    if atoms.bonds is None:
        raise ValueError("The structure needs a BondList (include_bonds=True)")
    charges = np.rint(np.asarray(charges, dtype=float)).astype(int)
    if charges.shape != (atoms.array_length(),):
        raise ValueError("charges must have one entry per atom")
    if label is None:
        def label(i, _atoms=atoms):
            return atom_label(_atoms, i)

    anchors, rejected = find_links(atoms, ccd_path)
    modified_lysine = np.any(np.asarray(atoms.hetero, dtype=bool)
                             & (atoms.atom_name == LYSINE_SIDE_CHAIN[-1]))
    if not anchors and not modified_lysine:
        return CovalentAnchorResult(charges, [], [], {}, [], [], rejected)

    # the same bond list as the hydrogen step (rule H1): without the contacts
    # of overlapping residues, with the bond orders the links require
    work = atoms.copy()
    work.bonds = atoms.bonds.copy()
    remove_overlap_links(work, rejected)
    changes = partner_bond_changes(work, anchors, ccd_path)
    apply_bond_changes(work, changes)
    # partner carbons that an addition (L1, L2) made sp3 (D2)
    changed_partners = {atom for c in changes if c.rule in ("L1", "L2")
                        for atom in (c.atom_1, c.atom_2)}

    elements = _upper_elements(work)
    # radical centres of hetero residues carry no hydrogen (services/radicals.py)
    topo = Topology(work, work.bonds, np.isin(elements, list(METAL_CLASS)),
                    _radical_mask(work, ccd_path))
    state = _State(work, charges, topo, ph, label)

    # partner side first: the acceptors of P2 may be adduct oxyanions
    _apply_partner_rules(state, anchors, changes)

    # the Schiff base of a lysine deposited with its aldehyde as one modified residue
    for nz, carbon, distance in _modified_lysine_schiff_bases(state):
        _schiff_base(state, nz, [carbon], "NZ of the modified lysine", state.label(carbon),
                     distance)

    by_atom: dict[int, list[Anchor]] = {}
    for anchor in anchors:
        by_atom.setdefault(anchor.atom, []).append(anchor)
    anchored_atoms = set(by_atom)

    his_anchors: dict[int, dict[int, list[Anchor]]] = {}
    starts = struc.get_residue_starts(work, add_exclusive_stop=True)
    for atom, atom_anchors in sorted(by_atom.items()):
        family = anchor_family(work, atom)
        partners = [a.partner for a in atom_anchors]
        if family == "his":
            k = np.searchsorted(starts, atom, side="right") - 1
            his_anchors.setdefault(int(starts[k]), {})[atom] = atom_anchors
        elif family == "amine":
            what = "Lys NZ" if str(work.res_name[atom]) == "LYS" else "N-terminal N"
            _amine_rule(state, atom, atom_anchors, what, changed_partners)
        elif family == "carboxyl":
            _ester_rule(state, atom, atom_anchors, anchored_atoms)
        elif family == "sulfonium":
            state.set_or_note("P8", atom, 1, partners,
                              f"sulfonium: S bound to {_partner_text(state, partners)}")
        elif family == "no_h":
            state.set_or_note("P8", atom, 0, partners,
                              f"bound to {_partner_text(state, partners)}: no hydrogen")
        elif family == "neutral":
            state.note("P9", atom, partners,
                       f"bound to {_partner_text(state, partners)}: "
                       "no exchangeable hydrogen involved")

    metal_donors = set()
    if his_anchors:
        metal_donors = {int(d) for _, d in find_metal_contacts(work, state.charges,
                                                               ccd_path=ccd_path)}
    his_states = _apply_his_rules(state, his_anchors, metal_donors)

    return CovalentAnchorResult(
        charges=state.charges,
        anchors=anchors,
        applications=state.applications,
        his_states=his_states,
        warnings=state.warnings,
        bond_changes=changes,
        rejected=rejected,
    )

"""
Formal charges at metal-binding sites (empirical rules D, P, W, L of
:data:`~hydra_workflow.services.metal_protonation.rules.RULES`).

:func:`assign_metal_site_charges` takes a heavy-atom structure with its bond
list and the formal charges assigned by the earlier steps of the workflow
(MoleculeKit for the protein; curated table, CCD or Dimorphite-DL for ligands
and metal ions) and changes only atoms of metal-binding groups: the
coordinating atom, the other oxygens of its carboxylate or oxo-acid group, the
other N of its imidazole ring and the N-O oxygen of a hydroxamate. Metal
charges are never changed.

Bond orders are never changed either: the workflow takes them from the CCD
again before adding hydrogens, so a tautomer is encoded in the charges for the
bond orders of the structure (charge = hydrogens + sum of bond orders -
valence; HID of His = ND1 +1 / NE2 -1, the convention of the protein charge
step).

Probable side-chain flips at metal sites (rule P10) are applied by exchanging
the coordinates of the atom pairs before the contacts are evaluated.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace

import biotite.structure as struc
import numpy as np
from biotite.structure import BondType

from .data import (
    AMIDE_REVIEW,
    AQUA_PKA1,
    COVALENT_RADII,
    DEFAULT_MIN_ANGLE,
    DEFAULT_TOLERANCE,
    DOCUMENTED_ANIONS,
    FALLBACK_PKA1,
    FLIP_MARGIN,
    FLIP_MAX_PLANE_DISTANCE,
    FLIP_MIN_ANGLE,
    GROUP_PKA,
    HYDROXAMATE_REVIEW,
    METAL_CLASS,
    MIN_METAL_OCCUPANCY,
    OXOACID_PKA,
    PKW,
    PROXY_DISTANCES,
    REFERENCE_DISTANCES,
    RING_MAX_OUT_OF_PLANE_ANGLE,
    SINGLE_ATOM_LIGANDS,
    SYMMETRY_SAME_ION_DISTANCE,
    TYROSINE_REVIEW,
    ZN_THIOL_MARKER,
    DonorType,
    MetalClass,
    amide_deprotonating,
)

__all__ = [
    "Metal",
    "Contact",
    "RuleApplication",
    "RuleWarning",
    "FlipCandidate",
    "MetalSiteResult",
    "assign_metal_site_charges",
    "find_metal_contacts",
    "metal_contacts",
    "flip_side_chains",
    "atom_label",
    "WATER_NAMES",
    "HYDROGEN_ELEMENTS",
    "CANONICAL_AA",
    "Topology",
]

WATER_NAMES = frozenset({"HOH", "DOD", "WAT", "H2O", "D2O", "SOL", "TIP", "TIP3"})
HYDROGEN_ELEMENTS = ("H", "D")
CANONICAL_AA = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
})
DONOR_ELEMENTS = frozenset({"N", "O", "S", "SE"})

_BOND_ORDER = {
    BondType.ANY: 1, BondType.SINGLE: 1, BondType.DOUBLE: 2,
    BondType.TRIPLE: 3, BondType.QUADRUPLE: 4, BondType.AROMATIC_SINGLE: 1,
    BondType.AROMATIC_DOUBLE: 2, BondType.AROMATIC_TRIPLE: 3,
    BondType.AROMATIC: 1, BondType.COORDINATION: 0,
}
_AROMATIC_TYPES = {BondType.AROMATIC_SINGLE, BondType.AROMATIC_DOUBLE,
                   BondType.AROMATIC_TRIPLE, BondType.AROMATIC}
_DOUBLE_TYPES = {BondType.DOUBLE, BondType.AROMATIC_DOUBLE}
_OXOACID_CENTRES = frozenset(OXOACID_PKA)
_VALENCE = {"O": 2, "N": 3, "S": 2, "SE": 2}

#: Donor types and elements whose reference distances bound the search radius.
_DONOR_KINDS = ((DonorType.WATER, "O"), (DonorType.CARBOXYLATE, "O"),
                (DonorType.CARBONYL, "O"), (DonorType.HYDROXYL, "O"),
                (DonorType.PHENOL, "O"), (DonorType.NITROGEN, "N"),
                (DonorType.SULFUR, "S"), (DonorType.SELENIUM, "SE"))


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Metal:
    """A metal atom considered by the rules (rule D1)."""

    index: int
    element: str
    metal_class: MetalClass
    oxidation_state: int | None
    free_ion: bool          # single-atom component (e.g. ZN, CA, FE2)


@dataclass(frozen=True)
class Contact:
    """A metal-donor pair that satisfies rules D2 and D3.

    ``symmetry``: None for a pair of the model; for a symmetry copy of the
    metal (rule D7) the operator that maps the metal of the model to the
    copy (e.g. ``-y+1/2,x-1/2,z-1/4``), and ``metal_position`` the
    Cartesian position of the copy.
    """

    metal: int
    donor: int
    distance: float
    reference_distance: float
    reference_source: str
    donor_type: DonorType
    min_angle: float | None
    symmetry: str | None = None
    metal_position: np.ndarray | None = field(default=None, compare=False, repr=False)

    def position(self, coord):
        """Position of the metal (of its symmetry copy) in ``coord``'s frame"""
        return coord[self.metal] if self.symmetry is None else self.metal_position


@dataclass(frozen=True)
class RuleApplication:
    """One application of a rule to one atom (audit trail)."""

    rule: str
    atom: int
    metals: tuple[int, ...]
    old_charge: int
    new_charge: int
    message: str = ""


@dataclass(frozen=True)
class RuleWarning:
    """A decision that should be reviewed; ``atom`` may be None."""

    rule: str
    atom: int | None
    message: str


@dataclass(frozen=True)
class FlipCandidate:
    """A side chain that is probably flipped by 180 degrees (rule P10)."""

    residue_start: int
    res_name: str
    swap: tuple[tuple[int, int], ...]
    metal: int
    reason: str = ""
    applied: bool = False


@dataclass
class MetalSiteResult:
    """Output of :func:`assign_metal_site_charges` (indices into its atoms)."""

    charges: np.ndarray
    coord: np.ndarray            # coordinates after the applied flips
    metals: list[Metal]
    contacts: list[Contact]
    # (metal, donor, distance, reason, symmetry operator or None)
    rejected_contacts: list[tuple[int, int, float, str, str | None]]
    applications: list[RuleApplication]
    flips: list[FlipCandidate]
    his_states: dict[int, str]
    warnings: list[RuleWarning]


def atom_label(atoms, i):
    """chain/RES number/ATOM label of an atom (identity of ``atoms``)."""
    ins = atoms.ins_code[i]
    return (f"{atoms.chain_id[i]}/{atoms.res_name[i]} {atoms.res_id[i]}"
            f"{ins if ins else ''}/{atoms.atom_name[i]}")


# ---------------------------------------------------------------------------
# Helpers on the covalent topology
# ---------------------------------------------------------------------------
class _Topology:
    """Covalent neighbourhood ignoring metals and coordination bonds."""

    def __init__(self, atoms, bonds, metal_mask, radical=None):
        self.atoms = atoms
        self.elements = np.char.upper(atoms.element.astype(str))
        idx, types = bonds.get_all_bonds()
        self._idx = idx
        self._types = types
        self.metal_mask = metal_mask
        # radical centres of hetero residues carry no hydrogen (services/radicals.py,
        # see _radical_mask); None: no radical centres
        self.radical = (np.zeros(atoms.array_length(), dtype=bool) if radical is None
                        else np.asarray(radical, dtype=bool))

    def neighbors(self, i, include_h=False):
        """Covalently bound (non-metal) atoms of ``i`` with their bond types."""
        out = []
        for j, t in zip(self._idx[i], self._types[i]):
            if j == -1 or t == BondType.COORDINATION or self.metal_mask[j]:
                continue
            if not include_h and self.elements[j] in HYDROGEN_ELEMENTS:
                continue
            out.append((int(j), BondType(int(t))))
        return out

    def n_explicit_h(self, i):
        return sum(1 for j in self._idx[i]
                   if j != -1 and self.elements[j] in HYDROGEN_ELEMENTS)

    def bond_order_sum(self, i):
        return sum(_BOND_ORDER[t] for _, t in self.neighbors(i))

    def n_hydrogens(self, i, charges):
        """Number of hydrogens implied by formal charge and bond orders (none
        on a radical centre)."""
        explicit = self.n_explicit_h(i)
        if explicit:
            return explicit
        if self.radical[i]:
            return 0
        valence = _VALENCE.get(self.elements[i])
        if valence is None:
            return 0
        return max(0, valence + int(charges[i]) - self.bond_order_sum(i))

    def is_aromatic(self, i):
        return any(t in _AROMATIC_TYPES for _, t in self.neighbors(i))

    def has_double_bond_to(self, i, elements):
        return any(t in _DOUBLE_TYPES and self.elements[j] in elements
                   for j, t in self.neighbors(i))

    def substituted(self, i, ring):
        """True if ring atom ``i`` has a heavy-atom neighbour outside ``ring``.

        Same test as histidine_tautomers.substituted_ring_nitrogen, but metals
        and coordination bonds do not count as substituents. Such a ring N
        (e.g. His NE2 of a His-Tyr crosslink) cannot take an H (rule P2).
        """
        ring = set(ring)
        return any(j not in ring for j, _ in self.neighbors(i))

    def terminal_oxygens(self, centre):
        """Oxygens bound only to ``centre`` (the O of an oxo-acid group)."""
        return [j for j, _ in self.neighbors(centre)
                if self.elements[j] == "O" and len(self.neighbors(j)) == 1]

    def ring(self, start, max_size=6):
        """Smallest ring (ordered atom list starting at ``start``) or None."""
        best = None
        stack = [(start, [start])]
        while stack:
            atom, path = stack.pop()
            if best is not None and len(path) >= len(best):
                continue
            for j, _ in self.neighbors(atom):
                if j == start and len(path) >= 3:
                    if best is None or len(path) < len(best):
                        best = list(path)
                elif j not in path and len(path) < max_size:
                    stack.append((j, path + [j]))
        return best


def _angle(a, b, c):
    """Angle a-b-c in degrees."""
    v1 = a - b
    v2 = c - b
    cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))


# ---------------------------------------------------------------------------
# Detection (rules D1-D5)
# ---------------------------------------------------------------------------
@dataclass
class _Frame:
    """Residue and element bookkeeping shared by all rules."""

    residue_starts: np.ndarray
    residue_index: np.ndarray
    residue_start: np.ndarray
    elements: np.ndarray
    metal_mask: np.ndarray
    is_water: np.ndarray
    metals: list[Metal]
    # metal atoms with an occupancy below MIN_METAL_OCCUPANCY (rule D6)
    low_occupancy_metals: list[int]


def _occupancy(atoms, occupancy):
    """Per-atom occupancy array; None: all 1.0 (every metal is used)."""
    if occupancy is None:
        return np.ones(atoms.array_length(), dtype=float)
    occupancy = np.asarray(occupancy, dtype=float)
    if occupancy.shape != (atoms.array_length(),):
        raise ValueError("occupancy must have one entry per atom")
    return occupancy


def _frame(atoms, charges, occupancy=None):
    residue_starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    residue_index = np.repeat(np.arange(len(residue_starts) - 1),
                              np.diff(residue_starts))
    elements = np.char.upper(atoms.element.astype(str))
    heavy = ~np.isin(elements, HYDROGEN_ELEMENTS)
    # heavy atoms per residue: a free metal ion is a single-atom component
    residue_sizes = np.bincount(residue_index[heavy],
                                minlength=len(residue_starts) - 1)
    metal_mask = np.isin(elements, list(METAL_CLASS))
    is_water = np.isin(atoms.res_name, list(WATER_NAMES)) & (elements == "O")
    occupancy = _occupancy(atoms, occupancy)
    metals, low_occupancy = [], []
    for i in np.flatnonzero(metal_mask):
        if occupancy[i] < MIN_METAL_OCCUPANCY:
            low_occupancy.append(int(i))  # not a metal centre (rule D6)
            continue
        free_ion = bool(residue_sizes[residue_index[i]] == 1)
        # the oxidation state of a free ion is its formal charge (rule D1)
        charge = int(charges[i])
        oxidation = charge if free_ion and charge > 0 else None
        metals.append(Metal(int(i), str(elements[i]), METAL_CLASS[str(elements[i])],
                            oxidation, free_ion))
    return _Frame(residue_starts, residue_index, residue_starts[residue_index],
                  elements, metal_mask, is_water, metals, low_occupancy)


def _donor_type(res_name, atom_name, element, topo, i, charges, is_water):
    if element == "S":
        return DonorType.SULFUR
    if element == "SE":
        return DonorType.SELENIUM
    if element == "N":
        return DonorType.NITROGEN
    # oxygen
    if is_water:
        return DonorType.WATER
    if res_name in CANONICAL_AA:
        if atom_name == "O":
            return DonorType.CARBONYL
        if (res_name, atom_name) in (("SER", "OG"), ("THR", "OG1")):
            return DonorType.HYDROXYL
        if (res_name, atom_name) == ("TYR", "OH"):
            return DonorType.PHENOL
        return DonorType.CARBOXYLATE  # Asp/Glu/OXT; Asn/Gln O (Harding 2006)
    neighbors = topo.neighbors(i)
    if len(neighbors) == 1:
        j, _ = neighbors[0]
        if topo.elements[j] == "C" and topo.n_hydrogens(i, charges) > 0:
            if topo.is_aromatic(j):
                return DonorType.PHENOL
            if len(topo.terminal_oxygens(j)) < 2:
                return DonorType.HYDROXYL
    return DonorType.CARBOXYLATE


def _reference_distance(metal_element, donor_type, donor_element):
    """Reference distance and its source (rules D2, D5)."""
    hit = REFERENCE_DISTANCES.get((metal_element, donor_type))
    if hit is not None:
        return hit
    hit = PROXY_DISTANCES.get((metal_element, donor_type))
    if hit is not None:
        return hit
    r_m = COVALENT_RADII.get(metal_element)
    r_d = COVALENT_RADII.get(donor_element)
    if r_m is None or r_d is None:
        return None
    return (round(r_m + r_d, 3), "cordero2008")


def _radical_mask(atoms, ccd_path):
    """Radical centres of the hetero residues of ``atoms`` from the pinned CCD
    (services/radicals.py); None without a CCD file."""
    if not ccd_path:
        return None
    # imported here: radicals -> ccd_templates -> input_metadata imports this package
    from hydra_workflow.services.radicals import radical_atom_mask
    return radical_atom_mask(atoms, ccd_path)


@functools.lru_cache(maxsize=None)
def _max_reference_distance(metal_element):
    values = [ref[0] for ref in (_reference_distance(metal_element, t, e)
                                 for t, e in _DONOR_KINDS) if ref is not None]
    return max(values) if values else 0.0


def _out_of_plane_angle(donor, neighbour_1, neighbour_2, metal):
    """Angle (deg) between the donor->metal direction and the plane of the
    donor and its two neighbours (rule D3)."""
    normal = np.cross(neighbour_1 - donor, neighbour_2 - donor)
    norm = np.linalg.norm(normal)
    direction = metal - donor
    length = np.linalg.norm(direction)
    if norm == 0 or length == 0:
        return 0.0
    sine = abs(float(np.dot(direction, normal))) / (norm * length)
    return float(np.degrees(np.arcsin(min(1.0, sine))))


def _find_contacts(atoms, metals, topo, charges, residue_index, is_water,
                   tolerance=DEFAULT_TOLERANCE, min_angle=DEFAULT_MIN_ANGLE,
                   max_out_of_plane=RING_MAX_OUT_OF_PLANE_ANGLE, symmetry=None):
    elements = topo.elements
    candidate = np.isin(elements, list(DONOR_ELEMENTS))
    contacts, rejected = [], []
    if not candidate.any():
        return contacts, rejected
    cell_list = struc.CellList(atoms, cell_size=4.0, selection=candidate)
    coord = atoms.coord

    def evaluate(metal, d, position, operator):
        m = metal.index
        dtype = _donor_type(str(atoms.res_name[d]), str(atoms.atom_name[d]),
                            elements[d], topo, d, charges, is_water[d])
        ref = _reference_distance(metal.element, dtype, elements[d])
        if ref is None:
            rejected.append((m, d, float("nan"), "no reference distance", operator))
            return
        d_ref, source = ref
        dist = float(np.linalg.norm(coord[d] - position))
        if dist > d_ref + tolerance:
            return
        neighbours = [x for x, _ in topo.neighbors(d)]
        angles = [_angle(coord[x], coord[d], position) for x in neighbours]
        amin = min(angles) if angles else None
        if amin is not None and amin < min_angle:
            rejected.append((m, d, dist,
                             f"direction: X-D-M angle {amin:.0f} deg < {min_angle:.0f}",
                             operator))
            return
        if elements[d] == "N" and len(neighbours) == 2 and topo.is_aromatic(d):
            # ring nitrogen: its lone pair lies in the ring plane
            out = _out_of_plane_angle(coord[d], coord[neighbours[0]],
                                      coord[neighbours[1]], position)
            if out > max_out_of_plane:
                rejected.append((m, d, dist,
                                 f"direction: metal {out:.0f} deg out of the ring plane "
                                 f"> {max_out_of_plane:.0f}", operator))
                return
        contacts.append(Contact(m, d, dist, d_ref, source, dtype, amin, operator,
                                None if operator is None else position))

    for metal in metals:
        m = metal.index
        radius = _max_reference_distance(metal.element) + tolerance
        if radius <= tolerance:
            continue
        for d in cell_list.get_atoms(coord[m], radius=radius):
            d = int(d)
            if residue_index[d] == residue_index[m]:
                continue  # intra-component (rule D4)
            evaluate(metal, d, coord[m], None)
    if symmetry is not None:
        _find_symmetry_contacts(atoms, metals, topo, cell_list, candidate, tolerance,
                                symmetry, evaluate)
    contacts.sort(key=lambda c: (c.donor, c.metal, c.symmetry is not None, c.symmetry or ""))
    return contacts, rejected


def _find_symmetry_contacts(atoms, metals, topo, cell_list, candidate, tolerance,
                            symmetry, evaluate):
    """Donors of the model near symmetry copies of the metals (rule D7).

    An image closer than SYMMETRY_SAME_ION_DISTANCE to a metal atom of the
    model is that ion itself (special position) or an alternative position of
    it, not a second metal, and is skipped. Rule D4 does not apply: the
    component of the donor is another copy than the one of the metal.
    """
    coord = atoms.coord
    fractional = symmetry.fractional(coord[candidate])
    low, high = fractional.min(axis=0), fractional.max(axis=0)
    metal_coord = coord[topo.metal_mask]
    for metal in metals:
        radius = _max_reference_distance(metal.element) + tolerance
        if radius <= tolerance:
            continue
        margin = symmetry.margin(radius)
        for operator, image in symmetry.images(coord[metal.index], low - margin,
                                                high + margin):
            image = image.astype(coord.dtype)
            if np.min(np.linalg.norm(metal_coord - image, axis=1)) < SYMMETRY_SAME_ION_DISTANCE:
                continue
            for d in cell_list.get_atoms(image, radius=radius):
                evaluate(metal, int(d), image, operator)


def metal_contacts(atoms: struc.AtomArray, charges, occupancy=None,
                   symmetry=None, ccd_path=None) -> list[Contact]:
    """Accepted metal-donor contacts (rules D1-D7).

    ``atoms`` may contain hydrogens (they are not donors); ``charges`` are the
    formal charges in ``atoms`` order. ``occupancy``: input occupancy per atom
    (default all 1.0); metals below MIN_METAL_OCCUPANCY are skipped (rule D6).
    ``symmetry``: :class:`~.symmetry.CrystalSymmetry` of a crystal structure;
    contacts with symmetry copies of the metals are added (rule D7).
    ``ccd_path``: the pinned CCD file; radical centres of hetero residues
    carry no hydrogen (default None: no radical centres).
    """
    charges = np.rint(np.asarray(charges, dtype=float)).astype(int)
    frame = _frame(atoms, charges, occupancy)
    if not frame.metals or atoms.bonds is None:
        return []
    topo = _Topology(atoms, atoms.bonds, frame.metal_mask, _radical_mask(atoms, ccd_path))
    contacts, _ = _find_contacts(atoms, frame.metals, topo, charges,
                                 frame.residue_index, frame.is_water,
                                 symmetry=symmetry)
    return contacts


def find_metal_contacts(atoms: struc.AtomArray, charges, occupancy=None,
                        ccd_path=None) -> np.ndarray:
    """Accepted metal-donor contacts of the model (rules D1-D6) as ``(metal, donor)`` pairs.

    Arguments as :func:`metal_contacts`; contacts with symmetry copies are
    not included.
    """
    contacts = metal_contacts(atoms, charges, occupancy, ccd_path=ccd_path)
    return np.array([(c.metal, c.donor) for c in contacts], dtype=int).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Flips (rule P10)
# ---------------------------------------------------------------------------
_FLIP_DEFS = {
    "ASN": (("OD1",), ("ND2",), (("OD1", "ND2"),), DonorType.CARBOXYLATE, "CG"),
    "GLN": (("OE1",), ("NE2",), (("OE1", "NE2"),), DonorType.CARBOXYLATE, "CD"),
    "HIS": (("ND1", "NE2"), ("CD2", "CE1"), (("ND1", "CD2"), ("NE2", "CE1")),
            DonorType.NITROGEN, None),
}
# thresholds of the flip detection (data.py)
_FLIP_MARGIN = FLIP_MARGIN
_FLIP_MIN_ANGLE = FLIP_MIN_ANGLE
_FLIP_MAX_PLANE_DISTANCE = FLIP_MAX_PLANE_DISTANCE


def _plane_distance(points, x):
    centre = points.mean(axis=0)
    normal = np.linalg.svd(points - centre)[2][-1]
    return float(abs(np.dot(x - centre, normal)))


def _detect_flips(atoms, metals, residue_starts, tolerance=DEFAULT_TOLERANCE):
    flips = []
    if len(metals) == 0:
        return flips
    coord = atoms.coord
    for start, stop in zip(residue_starts[:-1], residue_starts[1:]):
        res_name = str(atoms.res_name[start])
        if res_name not in _FLIP_DEFS or atoms.hetero[start]:
            continue
        good, bad, pairs, dtype, carbon = _FLIP_DEFS[res_name]
        names = {str(atoms.atom_name[i]): i for i in range(start, stop)}
        needed = {n for pair in pairs for n in pair} | ({carbon} if carbon else
                                                         {"CG", "ND1", "CD2", "CE1", "NE2"})
        if not all(n in names for n in needed):
            continue
        for metal in metals:
            if res_name == "HIS" and metal.metal_class != MetalClass.DP_BLOCK:
                continue
            mc = coord[metal.index]
            d_good = min(np.linalg.norm(coord[names[n]] - mc) for n in good)
            d_bad, bad_name = min((np.linalg.norm(coord[names[n]] - mc), n) for n in bad)
            ref = _reference_distance(metal.element, dtype,
                                      "N" if dtype == DonorType.NITROGEN else "O")
            if ref is None or d_bad > ref[0] + tolerance or d_good - d_bad < _FLIP_MARGIN:
                continue
            if carbon is not None:
                if _angle(coord[names[carbon]], coord[names[bad_name]], mc) < _FLIP_MIN_ANGLE:
                    continue
            else:
                ring = coord[[names[n] for n in ("CG", "ND1", "CD2", "CE1", "NE2")]]
                if _plane_distance(ring, mc) > _FLIP_MAX_PLANE_DISTANCE:
                    continue
            swap = tuple((names[a], names[b]) for a, b in pairs)
            flips.append(FlipCandidate(
                int(start), res_name, swap, metal.index,
                f"d({bad_name}) = {d_bad:.2f} A < d({'/'.join(good)}) = {d_good:.2f} A"))
            break
    return flips


def flip_side_chains(atoms: struc.AtomArray, flips) -> struc.AtomArray:
    """Copy of ``atoms`` with the side chains of ``flips`` flipped.

    The atoms of each pair exchange their coordinates (OD1/ND2 for Asn,
    OE1/NE2 for Gln, ND1/CD2 and NE2/CE1 for His): the heavy-atom positions
    stay where they are, only the assignment of N, O or C to them changes
    (Word et al. 1999). Per-position annotations (occupancy, B-factor) are
    exchanged with the coordinates.
    """
    out = atoms.copy()
    categories = [c for c in ("occupancy", "b_factor")
                  if c in out.get_annotation_categories()]
    for flip in flips:
        for a, b in flip.swap:
            out.coord[[a, b]] = out.coord[[b, a]]
            for category in categories:
                values = out.get_annotation(category)
                values[[a, b]] = values[[b, a]]
    return out


# ---------------------------------------------------------------------------
# Rule implementation helpers
# ---------------------------------------------------------------------------
class _State:
    def __init__(self, atoms, charges, topo, metals_by_index, contacts_by_donor,
                 ph, residue_start, label):
        self.atoms = atoms
        self.label = label
        self.charges = charges
        self.topo = topo
        self.metals = metals_by_index
        self.contacts_by_donor = contacts_by_donor
        self.ph = ph
        self.residue_start = residue_start
        self.applications: list[RuleApplication] = []
        self.warnings: list[RuleWarning] = []

    def metals_of(self, donor):
        """Metals bound to ``donor``, each once (also when bound to several copies)"""
        metals = {}
        for c in self.contacts_by_donor.get(donor, []):
            metals.setdefault(c.metal, self.metals[c.metal])
        return list(metals.values())

    def metal_positions(self, donor, metals=None):
        """Positions of the metals (or their symmetry copies) bound to ``donor``;
        ``metals``: only those of these metals"""
        indices = None if metals is None else {m.index for m in metals}
        return [c.position(self.atoms.coord) for c in self.contacts_by_donor.get(donor, [])
                if indices is None or c.metal in indices]

    def set(self, rule, atom, new_charge, metals, message=""):
        old = int(self.charges[atom])
        self.charges[atom] = new_charge
        self.applications.append(RuleApplication(
            rule, int(atom), tuple(m.index for m in metals), old, int(new_charge),
            message))

    def note(self, rule, atom, metals, message="", warn=False):
        """Record a rule that leaves the charge unchanged."""
        charge = int(self.charges[atom])
        self.applications.append(RuleApplication(
            rule, int(atom), tuple(m.index for m in metals), charge, charge,
            message))
        if warn:
            self.warn(rule, atom, message)

    def set_or_note(self, rule, atom, new_charge, metals, message="", warn=False):
        if int(self.charges[atom]) != int(new_charge):
            self.set(rule, atom, new_charge, metals, message)
            if warn:
                self.warn(rule, atom, message)
        else:
            self.note(rule, atom, metals, message, warn=warn)

    def set_hydrogens(self, rule, atom, n_hydrogens, metals, message=""):
        """Set the charge that gives ``atom`` ``n_hydrogens`` hydrogens.

        The bond orders are kept (the hydrogen step takes them from the CCD
        again), so the tautomer is encoded in the charge: charge = hydrogens
        + sum of bond orders - valence (rules P2, L12).
        """
        topo = self.topo
        charge = (n_hydrogens + topo.bond_order_sum(atom)
                  - _VALENCE[topo.elements[atom]])
        self.set_or_note(rule, atom, charge, metals, message)

    def warn(self, rule, atom, message):
        self.warnings.append(RuleWarning(rule, None if atom is None else int(atom),
                                         message))

    def match_bond_orders(self, rule, oxygens, coordinated, metals):
        """Move a negative charge from a doubly bonded O to an O-H oxygen.

        The input may put the charge of a carboxylate (or oxo-acid) group on
        the oxygen that is doubly bonded in the bond list. Counted per atom,
        such a group looks protonated and would be deprotonated a second
        time; moving the charge keeps the group charge and makes it
        consistent with the bond orders.
        """
        topo = self.topo

        def implicit_h(o):  # negative if the O has more bonds than allowed
            if topo.n_explicit_h(o):
                return None
            return _VALENCE["O"] + int(self.charges[o]) - topo.bond_order_sum(o)

        for o in oxygens:
            excess = implicit_h(o)
            if excess is None or excess >= 0:
                continue
            receivers = sorted((x for x in oxygens
                                if (implicit_h(x) or 0) > 0),
                               key=lambda x: (x not in coordinated, x))
            if not receivers:
                continue
            r = receivers[0]
            message = (f"charge moved from {self.atoms.atom_name[o]} (doubly "
                       f"bonded) to {self.atoms.atom_name[r]} to match the "
                       "bond orders")
            self.set(rule, o, int(self.charges[o]) + 1, metals, message)
            self.set(rule, r, int(self.charges[r]) - 1, metals, message)
            self.warn(rule, o, "input charge on a doubly bonded O; " + message)

    def deprotonate_acid_group(self, rule, donor, oxygens, metals, pkas=None):
        """Deprotonate the oxo-acid / carboxyl group containing ``donor``.

        Every coordinating O that carries H loses it; if none does, the O-H
        oxygen of the group closest to the metal(s) is deprotonated.

        ``pkas`` (rule L2): successive pKa values of the free acid; the n-th
        value is the dissociation of a group whose oxygens already carry n
        negative charges. A proton is then removed only while the estimated
        pKa of the bound group (:func:`_bound_pka`) is below the pH. None: no
        condition (carboxyl groups, hydroxamic acids).
        """
        topo = self.topo
        if any(a.atom == donor and a.rule == rule for a in self.applications):
            return  # already handled while processing another O of the group
        coordinated = [o for o in oxygens if o in self.contacts_by_donor]
        if donor not in coordinated:
            coordinated.append(donor)
        self.match_bond_orders(rule, oxygens, coordinated, metals)
        protonated = [o for o in oxygens if topo.n_hydrogens(o, self.charges) > 0]
        targets = [o for o in coordinated if o in protonated]
        if protonated and not targets:
            metal_coord = np.array(self.metal_positions(donor))
            targets = [min(protonated, key=lambda o: np.min(np.linalg.norm(
                metal_coord - self.atoms.coord[o], axis=1)))]
        kept = None
        if pkas is not None:
            allowed = []
            for o in targets:
                step = sum(1 for x in oxygens if int(self.charges[x]) < 0) + len(allowed)
                if step >= len(pkas):
                    break
                best = _bound_pka(pkas[step], metals)
                if best[0] >= self.ph:
                    kept = best
                    break
                allowed.append(o)
            targets = allowed
        for o in targets:
            self.set(rule, o, int(self.charges[o]) - 1, metals,
                     "group deprotonated" + ("" if o == donor else
                                             f" (metal bound to {self.atoms.atom_name[donor]})"))
        if donor not in targets:
            if kept is not None:
                self.note(rule, donor, metals,
                          f"O-H of the group kept: {_pka_text(kept)} >= pH {self.ph:g}")
            else:
                self.note(rule, donor, metals,
                          "group deprotonated" if targets else "already deprotonated")


def _dp(metals):
    return any(m.metal_class == MetalClass.DP_BLOCK for m in metals)


def _only_s_block(metals):
    return all(m.metal_class == MetalClass.S_BLOCK for m in metals)


def _amidate_metals(metals):
    return any(amide_deprotonating(m.element, m.oxidation_state) for m in metals)


def _amidate_review(state, rule, donor, metals):
    """Flag an amidate decided only by metals of AMIDE_REVIEW (rules P6, L9)."""
    deciding = [m for m in metals if amide_deprotonating(m.element, m.oxidation_state)]
    if deciding and all(m.element in AMIDE_REVIEW for m in deciding):
        ions = ", ".join(sorted({_ion_label(m) for m in deciding}))
        state.warn(rule, donor, f"amidate at {ions}: in proteins documented only at nitrile "
                                "hydratase-type sites (review)")


def _pka1(metal):
    """Aqua-ion pKa1 of a metal (tabulated, or class fallback)."""
    if metal.free_ion:
        value = AQUA_PKA1.get((metal.element, metal.oxidation_state))
        if value is not None:
            return value, True
    return FALLBACK_PKA1[metal.metal_class], False


def _ion_label(metal):
    ox = metal.oxidation_state
    if ox is None:
        return metal.element.capitalize()
    return f"{metal.element.capitalize()}{ox}+"


#: Redox-variable elements and their two common oxidation states. A decision
#: that depends on the oxidation state of such a free ion (taken from the CCD
#: code by rule D1) is re-evaluated with the other state and warned about when
#: the outcome differs; the decision itself is not changed.
REDOX_STATES: dict[str, tuple[int, int]] = {
    "FE": (2, 3), "MN": (2, 3), "CO": (2, 3), "CU": (1, 2),
}


def _redox_alternatives(metals):
    """(metal, other oxidation state, metals with that state) per free redox-variable ion"""
    for m in metals:
        states = REDOX_STATES.get(m.element)
        if not m.free_ion or states is None or m.oxidation_state not in states:
            continue
        other = states[1] if m.oxidation_state == states[0] else states[0]
        alternative = replace(m, oxidation_state=other)
        yield m, other, [alternative if x is m else x for x in metals]


def _warn_oxidation_state_dependency(state, rule, donor, metals, decide, outcomes):
    """Warn when decide(metals) changes under another oxidation state of a free ion.

    outcomes = (text when decide is True, text when it is False).
    """
    actual = decide(metals)
    for m, other, alternative in _redox_alternatives(metals):
        if decide(alternative) == actual:
            continue
        code = str(state.atoms.res_name[m.index]).strip()
        state.warn(rule, donor, (
            f"Rule {rule} {outcomes[0] if actual else outcomes[1]} on {state.label(donor)} "
            f"depends on the oxidation state: {m.element} taken as {_ion_label(m)} from "
            f"CCD code {code}; as {m.element.capitalize()}{other}+ it would be "
            f"{outcomes[1] if actual else outcomes[0]}"
        ))


def _bound_pka(group_pka, metals):
    """Estimated pKa of an X-H acid bound to the most acidifying metal.

    pKa(M-XH) = pKa(XH) - (pKw - pKa1(M)) (rules P4, L5, L6); ``group_pka``
    None: pKa(M-XH) = pKa1(M), the bound alcohol (rules P5, L7).
    """
    best = None
    for m in metals:
        pka1, tabulated = _pka1(m)
        estimate = pka1 if group_pka is None else group_pka - (PKW - pka1)
        if best is None or estimate < best[0]:
            best = (estimate, m, pka1, tabulated)
    return best


def _pka_text(best):
    estimate, metal, pka1, tabulated = best
    source = "" if tabulated else ", class default"
    return f"estimated pKa {estimate:.1f} (pKa1 {_ion_label(metal)} = {pka1:.2f}{source})"


def _documented(group, metals):
    """True if the anion of ``group`` is documented at one of ``metals``
    (DOCUMENTED_ANIONS; rules P4, L5, L6)."""
    known = DOCUMENTED_ANIONS[group]
    return any((m.element, m.oxidation_state) in known for m in metals)


def _documented_text(group):
    """Metals of DOCUMENTED_ANIONS[group] for messages, e.g. 'Fe3+, Cu2+'."""
    names = []
    for element, oxidation in DOCUMENTED_ANIONS[group]:
        name = element.capitalize()
        names.append(f"{name}{oxidation}+" if oxidation is not None
                     else f"{name} of unknown oxidation state (e.g. heme)")
    return ", ".join(names)


def _already_anionic(state, donor):
    """True if an O-H/N-H acid is already deprotonated in the input charges.

    The metal rules only remove hydrogens from such acids, never a second one
    and never add one back.
    """
    return (int(state.charges[donor]) < 0
            or state.topo.n_hydrogens(donor, state.charges) == 0)


def _acid_rule(state, rule, donor, metals, group, anion, kept):
    """Phenol or sulfonamide decided by the estimated pKa of the bound group
    (rules P4, L5, L6); ``group`` is a key of GROUP_PKA and DOCUMENTED_ANIONS
    (Tyr: "tyrosine", documented as "phenol")."""
    if _already_anionic(state, donor):
        state.note(rule, donor, metals, f"{anion} already in the input (kept)")
        return
    best = _bound_pka(GROUP_PKA[group][0], metals)
    _warn_oxidation_state_dependency(
        state, rule, donor, metals,
        lambda ms: _bound_pka(GROUP_PKA[group][0], ms)[0] < state.ph, (anion, kept))
    if best[0] < state.ph:
        message = f"{anion}: {_pka_text(best)} < pH {state.ph:g}"
        state.set_or_note(rule, donor, int(state.charges[donor]) - 1, metals, message)
        documented = "phenol" if group == "tyrosine" else group
        if not _documented(documented, metals):
            state.warn(rule, donor, f"{message}; in proteins this anion is documented only at "
                                    f"{_documented_text(documented)} (review)")
        elif group == "tyrosine":
            review = [c for c in state.contacts_by_donor.get(donor, [])
                      if (state.metals[c.metal].element,
                          state.metals[c.metal].oxidation_state) in TYROSINE_REVIEW]
            if review:
                contacts = ", ".join(f"{_ion_label(state.metals[c.metal])}-O {c.distance:.2f} A"
                                     for c in review)
                state.warn(rule, donor,
                           f"{message}; at Cu(II) a protonated tyrosine is documented as well "
                           "(axial Tyr of a polysaccharide monooxygenase, Cu-O 2.68 A, neutron "
                           f"structure 5TKI); here {contacts} (review)")
    else:
        state.note(rule, donor, metals,
                   f"{kept}: {_pka_text(best)} >= pH {state.ph:g}")


def _hydroxyl_rule(state, rule, donor, metals):
    """Hydroxyl bound to a metal: retained or alkoxide (rules P5, L7); the
    bound alcohol is as acidic as the bound water (pKa = pKa1 of the metal)."""
    if _already_anionic(state, donor):
        state.note(rule, donor, metals, "alkoxide already in the input (kept)")
        return
    best = _bound_pka(None, metals)
    _warn_oxidation_state_dependency(
        state, rule, donor, metals,
        lambda ms: _bound_pka(None, ms)[0] < state.ph,
        ("alkoxide", "hydroxyl retained"))
    if best[0] < state.ph:
        state.set(rule, donor, -1, metals,
                  f"alkoxide: {_pka_text(best)} < pH {state.ph:g}")
        return
    state.note(rule, donor, metals, f"hydroxyl retained ({_pka_text(best)})",
               warn=_dp(metals))


def _zn_thiol_marker(state, donor):
    """Flag long Zn-S(Cys) contacts as possible thiols (rule P1)."""
    for c in state.contacts_by_donor.get(donor, []):
        if state.metals[c.metal].element != "ZN":
            continue
        excess = c.distance - c.reference_distance
        if excess >= ZN_THIOL_MARKER:
            state.warn("P1", donor,
                       f"Zn-S = {c.distance:.2f} A exceeds d_ref by {excess:.2f} A; "
                       "at high resolution this suggests a thiol (kept as thiolate)")


# ---------------------------------------------------------------------------
# Protein rules (P1-P11)
# ---------------------------------------------------------------------------
def _apply_protein_rule(state, donor, res_name, atom_name, metals,
                        n_terminal, c_terminal_group, his_contacts):
    topo = state.topo
    if res_name == "CYS" and atom_name == "SG":
        if _only_s_block(metals):
            # the protein step may have made it a thiolate (MoleculeKit CYM)
            state.set_or_note("P1", donor, 0, metals,
                              "Cys bound only to s-block metal(s): left as thiol", warn=True)
        else:
            state.set_or_note("P1", donor, -1, metals, "thiolate")
            _zn_thiol_marker(state, donor)
        return
    if res_name == "HIS" and atom_name in ("ND1", "NE2"):
        his_contacts.setdefault(state.residue_start[donor], {})[atom_name] = (donor, metals)
        return
    if (res_name, atom_name) in (("ASP", "OD1"), ("ASP", "OD2"),
                                 ("GLU", "OE1"), ("GLU", "OE2")):
        carbon = topo.neighbors(donor)[0][0]
        state.deprotonate_acid_group("P3", donor, topo.terminal_oxygens(carbon), metals)
        return
    if atom_name in ("O", "OXT") and c_terminal_group is not None:
        state.deprotonate_acid_group("P3", donor, c_terminal_group, metals)
        return
    if res_name == "TYR" and atom_name == "OH":
        _acid_rule(state, "P4", donor, metals, "tyrosine", "tyrosinate", "Tyr stays protonated")
        return
    if (res_name, atom_name) in (("SER", "OG"), ("THR", "OG1")):
        _hydroxyl_rule(state, "P5", donor, metals)
        return
    if atom_name == "N":
        if n_terminal:
            if _only_s_block(metals):
                state.note("P7", donor, metals,
                           "N-terminal amine in contact with s-block metal(s) only: "
                           "charge kept", warn=True)
            else:
                state.set_or_note("P7", donor, 0, metals, "neutral N-terminal amine")
        elif res_name == "PRO":
            state.note("P9", donor, metals, "Pro N carries no hydrogen")
        elif _amidate_metals(metals):
            anionic = _already_anionic(state, donor)
            if anionic:
                state.note("P6", donor, metals, "amidate already in the input (kept)")
            else:
                state.set("P6", donor, int(state.charges[donor]) - 1, metals,
                          "deprotonated peptide nitrogen")
                _warn_oxidation_state_dependency(
                    state, "P6", donor, metals, _amidate_metals, ("amidate", "amide N-H"))
            _amidate_review(state, "P6", donor, metals)
        elif _dp(metals):
            ions = ", ".join(sorted({_ion_label(m) for m in metals}))
            state.note("P11", donor, metals,
                       f"peptide N-H within coordination distance of {ions}: amide "
                       "deprotonation is restricted to Cu(II), Ni, Pd, Pt, Fe(III), "
                       "Co(III); left unchanged", warn=True)
            if not _already_anionic(state, donor):
                _warn_oxidation_state_dependency(
                    state, "P6", donor, metals, _amidate_metals, ("amidate", "amide N-H"))
        else:
            state.note("P11", donor, metals,
                       "peptide N-H bound to s-block/f-block metal", warn=True)
        return
    if res_name == "LYS" and atom_name == "NZ":
        if _only_s_block(metals):
            state.note("P8", donor, metals,
                       "Lys amine in contact with s-block metal(s) only: charge kept",
                       warn=True)
        else:
            state.set_or_note("P8", donor, 0, metals, "neutral amine")
        return
    if atom_name == "O" or (res_name, atom_name) in (
            ("ASN", "OD1"), ("GLN", "OE1"), ("MET", "SD")):
        state.note("P9", donor, metals, "no exchangeable hydrogen")
        return
    if (res_name, atom_name) in (("ASN", "ND2"), ("GLN", "NE2")):
        state.note("P10", donor, metals,
                   "metal faces the amide nitrogen: side chain probably flipped",
                   warn=True)
        return
    state.note("P11", donor, metals, "implausible metal ligand", warn=True)


def _apply_his_rules(state, his_contacts):
    his_states = {}
    for start, bound in his_contacts.items():
        names = {}
        i = start
        while i < state.atoms.array_length() and state.residue_start[i] == start:
            names[str(state.atoms.atom_name[i])] = i
            i += 1
        if not all(n in names for n in ("CG", "ND1", "CD2", "CE1", "NE2")):
            state.warn("P2", start, "incomplete imidazole, skipped")
            continue
        nd1, ne2 = names["ND1"], names["NE2"]
        if len(bound) == 2:
            metals_d = bound["ND1"][1]
            metals_e = bound["NE2"][1]
            if _dp(metals_d) and _dp(metals_e):
                state.set_hydrogens("P2", nd1, 0, metals_d, "bridging imidazolate")
                state.set_hydrogens("P2", ne2, 0, metals_e, "bridging imidazolate")
                his_states[start] = "HIS-"
                continue
            if _dp(metals_d) != _dp(metals_e):
                # one d/p-block ion: its contact is the coordinating one
                keep = "ND1" if _dp(metals_d) else "NE2"
                state.warn("P2", start, "both ring N in contact with metals, only one of "
                                        f"them a d/p-block ion; {keep} treated as coordinating")
            else:
                # both metals s-block/lanthanide: keep the tighter contact
                def rel(donor):
                    return min(c.distance - c.reference_distance
                               for c in state.contacts_by_donor[donor])
                keep = "ND1" if rel(nd1) <= rel(ne2) else "NE2"
                state.warn("P2", start, "both ring N near s-block/f-block metals; "
                                        f"{keep} treated as coordinating")
            bound = {keep: bound[keep]}
        (atom_name, (donor, metals)), = bound.items()
        other = ne2 if donor == nd1 else nd1
        other_name = "NE2" if atom_name == "ND1" else "ND1"
        ring = [names[n] for n in ("CG", "ND1", "CD2", "CE1", "NE2")]
        if state.topo.substituted(other, ring):
            # the other N is covalently substituted: neither ring N takes an H
            state.set_hydrogens("P2", donor, 0, metals,
                                f"coordinating {atom_name} without H")
            state.set_hydrogens("P2", other, 0, metals,
                                f"{other_name} substituted: no H")
            his_states[start] = "HIS (substituted N)"
            continue
        tautomer = "HIE" if atom_name == "ND1" else "HID"
        state.set_hydrogens("P2", donor, 0, metals,
                            f"{tautomer}: coordinating {atom_name} without H")
        state.set_hydrogens("P2", other, 1, metals, f"{tautomer}: H on {other_name}")
        his_states[start] = tautomer
    return his_states


# ---------------------------------------------------------------------------
# Water rules (W1-W3)
# ---------------------------------------------------------------------------
def _apply_water_rule(state, donor, metals, ph):
    free = [m for m in metals if m.free_ion]
    # one entry per bound copy: a water between a metal and its symmetry copy bridges
    bridged = [c for c in state.contacts_by_donor.get(donor, [])
               if state.metals[c.metal].free_ion
               and state.metals[c.metal].metal_class == MetalClass.DP_BLOCK]
    if len(bridged) >= 2:
        state.set_or_note("W2", donor, -1, metals, "bridging hydroxide")
        return
    if not free:
        state.set_or_note("W3", donor, 0, metals,
                          "water on a cofactor metal kept as H2O", warn=True)
        return
    def hydroxide(ms):
        tabulated = [AQUA_PKA1[(m.element, m.oxidation_state)] for m in ms
                     if m.free_ion and (m.element, m.oxidation_state) in AQUA_PKA1]
        return bool(tabulated) and min(tabulated) < ph

    _warn_oxidation_state_dependency(state, "W1", donor, metals, hydroxide,
                                     ("hydroxide", "water"))
    pkas = [(AQUA_PKA1[(m.element, m.oxidation_state)], m) for m in free
            if (m.element, m.oxidation_state) in AQUA_PKA1]
    if not pkas:
        state.set_or_note("W1", donor, 0, metals,
                          "no aqua-ion pKa available: kept as H2O", warn=True)
        return
    pka, m = min(pkas, key=lambda x: x[0])
    if pka < ph:
        state.set_or_note("W1", donor, -1, metals,
                          f"hydroxide: pKa1({_ion_label(m)}) = {pka:.2f} < pH {ph:g}")
    else:
        state.set_or_note("W1", donor, 0, metals,
                          f"water: pKa1({_ion_label(m)}) = {pka:.2f} >= pH {ph:g}")


# ---------------------------------------------------------------------------
# Ligand rules (L1-L12)
# ---------------------------------------------------------------------------
def _reaches_ring(topo, start, exclude, ring_set, depth=6):
    """True if ``start`` is connected to ``ring_set`` other than via ``exclude``."""
    seen = {start, exclude}
    frontier = [start]
    for _ in range(depth):
        nxt = []
        for x in frontier:
            for y, _ in topo.neighbors(x):
                if y in ring_set and y != exclude:
                    return True
                if y not in seen:
                    seen.add(y)
                    nxt.append(y)
        frontier = nxt
    return False


def _is_simple_aromatic_ring(topo, ring):
    """Aromatic 5/6-ring without fusion, bridges or exocyclic double bonds."""
    ring_set = set(ring)
    n = len(ring)
    ring_types = []
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        t = next((t for j, t in topo.neighbors(a) if j == b), None)
        if t is None:
            return False
        ring_types.append(t)
    aromatic = all(t in _AROMATIC_TYPES for t in ring_types)
    n_double = sum(1 for t in ring_types if t in _DOUBLE_TYPES)
    if not aromatic and n_double != n // 2:
        return False
    for a in ring:
        for j, t in topo.neighbors(a):
            if j in ring_set:
                continue
            if t in _DOUBLE_TYPES or t in _AROMATIC_TYPES:
                return False  # exocyclic double bond or fused aromatic ring
            if _reaches_ring(topo, j, a, ring_set):
                return False  # fused or bridged ring system
    return True


def _coordinating_ring_nitrogens(state, a, b):
    """Of the two N of an azole ring, those treated as coordinating (as P2).

    Both if each binds a d/p-block ion; with two contacts otherwise the N in
    contact with a d/p-block ion or, without one, the tighter contact
    (distance minus reference distance).
    """
    bound = [x for x in sorted((a, b)) if state.contacts_by_donor.get(x)]
    if len(bound) < 2:
        return bound
    dp = [x for x in bound if _dp(state.metals_of(x))]
    if len(dp) == 2:
        return bound
    if len(dp) == 1:
        return dp

    def rel(x):
        return min(c.distance - c.reference_distance for c in state.contacts_by_donor[x])
    return [min(bound, key=rel)]


def _heteroaromatic_n(state, donor, metals):
    """Rule L12: N of a non-fused heteroaromatic ring coordinating a metal.

    Applied to an N-H donor and, in a five-membered ring with two N, also to
    an N without hydrogen whose ring has to change (azolate of the earlier
    steps at a single metal contact). Returns True if the rule was applied.
    """
    topo = state.topo
    charges = state.charges
    n_h = topo.n_hydrogens(donor, charges)
    ring = topo.ring(donor, max_size=6)
    if ring is None or len(ring) not in (5, 6) or not _is_simple_aromatic_ring(topo, ring):
        return False
    if len(ring) == 6:
        if n_h > 0 and charges[donor] > 0:
            state.set("L12", donor, 0, metals, "cationic aromatic N-H deprotonated")
            return True
        return False
    others = [a for a in ring[1:] if topo.elements[a] == "N"]
    if not others:
        return False
    protonated = [a for a in others if topo.n_hydrogens(a, charges) > 0]
    tautomer = "(tautomer encoded in the charges for the bond orders of the component)"
    if len(others) > 1 or len(topo.neighbors(others[0])) != 2:
        # triazole, tetrazole or an N-substituted azole: the hydrogen of the
        # donor can only go to a ring N that is already protonated
        if n_h == 0 or len(protonated) > 1 or (len(others) > 1 and not protonated):
            return False  # no N-H at the donor, or an ambiguous tautomer
        state.set_hydrogens("L12", donor, 0, metals, "coordinating ring N without H")
        for p in protonated:
            state.set_hydrogens("L12", p, 1, metals,
                                f"H on {state.atoms.atom_name[p]} {tautomer}")
        return True
    # imidazole, pyrazole: one hydrogen on the two ring N, none if both coordinate
    other = others[0]
    coordinating = _coordinating_ring_nitrogens(state, donor, other)
    if n_h == 0:
        # a donor without hydrogen: only in a ring that has one N-H when it is
        # neutral (a pyrrole-type and a pyridine-type N, neither substituted)
        if (len(topo.neighbors(donor)) != 2
                or sorted(topo.bond_order_sum(x) for x in (donor, other)) != [2, 3]):
            return False
        if donor in coordinating and len(protonated) == int(other not in coordinating):
            return False  # the ring is already in the state of the rule (L11)
    donor_name, other_name = state.atoms.atom_name[donor], state.atoms.atom_name[other]
    if len(coordinating) == 2:
        state.set_hydrogens("L12", donor, 0, metals,
                            "bridging azolate: both ring N bind d/p-block ions")
        return True
    if state.contacts_by_donor.get(other):
        keep = donor_name if donor in coordinating else other_name
        if not any(w.rule == "L12" and w.atom in (donor, other) for w in state.warnings):
            state.warn("L12", min(donor, other),
                       "both ring N in contact with metals, at most one of them a "
                       f"d/p-block ion; {keep} treated as coordinating")
    if donor not in coordinating:
        state.set_hydrogens("L12", donor, 1, metals,
                            f"H on {donor_name}: {other_name} is the coordinating ring N")
        state.set_hydrogens("L12", other, 0, state.metals_of(other),
                            "coordinating ring N without H")
        return True
    azolate = n_h == 0 and not protonated
    state.set_hydrogens("L12", donor, 0, metals, "coordinating ring N without H")
    state.set_hydrogens("L12", other, 1, metals,
                        f"H on {other_name} {tautomer}"
                        + ("; the azolate of the earlier steps is not kept, only one "
                           "ring N binds a metal" if azolate else ""))
    return True


def _hydroxamate_rule(state, donor, oxygen, metals):
    """Hydroxamic acid bound to a metal (rule L3): hydroxamate, -1 on the N-O
    oxygen; flagged where the state is disputed (HYDROXAMATE_REVIEW)."""
    state.deprotonate_acid_group("L3", donor, [oxygen], metals)
    disputed = sorted({_ion_label(m) for m in metals if m.element in HYDROXAMATE_REVIEW})
    if disputed and not any(w.rule == "L3" and w.atom == oxygen for w in state.warnings):
        state.warn("L3", oxygen,
                   f"hydroxamate anion at {', '.join(disputed)}: both the anion and the "
                   "neutral hydroxamic acid have been reported for zinc enzymes (review)")


def _apply_ligand_rule(state, donor, metals):
    topo = state.topo
    el = topo.elements[donor]
    charges = state.charges
    neighbors = topo.neighbors(donor)
    n_h = topo.n_hydrogens(donor, charges)

    def no_hydrogen():
        state.note("L11", donor, metals, "no exchangeable hydrogen"
                   + (" (anion in the input)" if charges[donor] < 0 else ""))
        if not neighbors and el in SINGLE_ATOM_LIGANDS and charges[donor] == 0:
            # a single atom without covalent bonds: the hydrogen step completes an
            # uncharged O as water and adds no hydrogen to an uncharged S or Se
            hydrogens = ("becomes a water molecule" if el == "O"
                         else "gets no hydrogen")
            state.warn("L11", donor,
                       f"single-atom {el.capitalize()} ligand without a formal charge: "
                       f"{SINGLE_ATOM_LIGANDS[el]} cannot be told apart; no rule decides its "
                       f"protonation state, it keeps charge 0 and {hydrogens} in the hydrogen "
                       "step (review)")

    if el in ("S", "SE"):
        anion = "thiolate" if el == "S" else "selenolate"
        if n_h > 0 and len(neighbors) == 1:
            if _only_s_block(metals):
                state.note("L4", donor, metals,
                           f"{anion[:-4]}ol bound only to s-block metal(s): unchanged",
                           warn=True)
            else:
                state.set("L4", donor, int(charges[donor]) - 1, metals, anion)
            return
        return no_hydrogen()  # thioether, thiolate, sulfide, selenoether

    if el == "O":
        if len(neighbors) != 1:
            return no_hydrogen()  # free O (ion) or ether/ester O
        x, bond = neighbors[0]
        xel = topo.elements[x]
        if xel == "C":
            oxygens = topo.terminal_oxygens(x)
            if len(oxygens) >= 2 and topo.has_double_bond_to(x, {"O"}):
                state.deprotonate_acid_group("L1", donor, oxygens, metals)
                return
            if bond in _DOUBLE_TYPES:
                # carbonyl O of a hydroxamic acid C(=O)-N-OH ?
                for n_idx, _ in topo.neighbors(x):
                    if topo.elements[n_idx] != "N":
                        continue
                    for o_idx, _ in topo.neighbors(n_idx):
                        if (topo.elements[o_idx] == "O"
                                and len(topo.neighbors(o_idx)) == 1):
                            _hydroxamate_rule(state, donor, o_idx, metals)
                            return
                return no_hydrogen()  # plain carbonyl
            if n_h > 0:
                enol = topo.has_double_bond_to(x, {"C", "N"})
                if topo.is_aromatic(x) or enol:
                    _acid_rule(state, "L6", donor, metals, "phenol",
                               "phenolate/enolate", "phenol/enol retained")
                else:
                    _hydroxyl_rule(state, "L7", donor, metals)
                return
            return no_hydrogen()
        if xel in _OXOACID_CENTRES:
            oxygens = topo.terminal_oxygens(x)
            if xel in ("S", "SE") and len(oxygens) < 2:
                return no_hydrogen()  # sulfoxide etc.
            state.deprotonate_acid_group("L2", donor, oxygens, metals,
                                         pkas=OXOACID_PKA[xel][0])
            return
        if xel == "N":
            acyl = any(topo.elements[c] == "C" and topo.has_double_bond_to(c, {"O"})
                       for c, _ in topo.neighbors(x))
            if acyl:
                _hydroxamate_rule(state, donor, donor, metals)
            elif n_h > 0:
                state.note("L7", donor, metals, "N-OH retained")
            else:
                no_hydrogen()
            return
        return no_hydrogen()

    if el == "N":
        if n_h == 0:
            if topo.is_aromatic(donor) and _heteroaromatic_n(state, donor, metals):
                return  # azolate of the earlier steps, second ring contact
            return no_hydrogen()  # pyridine-type or tertiary N
        sulfonyl = [s for s, _ in neighbors if topo.elements[s] == "S"
                    and sum(1 for o, t in topo.neighbors(s)
                            if topo.elements[o] == "O" and t in _DOUBLE_TYPES) >= 2]
        if sulfonyl:
            _acid_rule(state, "L5", donor, metals, "sulfonamide",
                       "sulfonamide anion", "sulfonamide N-H retained")
            return
        if topo.is_aromatic(donor) or topo.ring(donor, 6) is not None:
            if _heteroaromatic_n(state, donor, metals):
                return
        all_single = all(t == BondType.SINGLE for _, t in neighbors)
        conjugated = any(topo.has_double_bond_to(c, {"O", "N", "C", "S"})
                         for c, _ in neighbors) or topo.is_aromatic(donor)
        if all_single and not conjugated:
            if _only_s_block(metals):
                state.note("L8", donor, metals,
                           "amine in contact with s-block metal(s) only: charge kept",
                           warn=True)
            else:
                state.set_or_note("L8", donor, 0, metals, "neutral amine")
            return
        amide = any(topo.elements[c] == "C" and topo.has_double_bond_to(c, {"O"})
                    for c, _ in neighbors)
        hydroxamate = any(topo.elements[o] == "O" for o, _ in neighbors)
        if amide and not hydroxamate and all_single:
            anionic = _already_anionic(state, donor)
            if _amidate_metals(metals) and anionic:
                state.note("L9", donor, metals, "amidate already in the input (kept)")
                _amidate_review(state, "L9", donor, metals)
            elif _amidate_metals(metals):
                state.set("L9", donor, int(charges[donor]) - 1, metals, "amidate")
                _amidate_review(state, "L9", donor, metals)
            else:
                state.note("L10", donor, metals,
                           "amide N-H: deprotonation restricted to Cu(II), Ni, Pd, "
                           "Pt, Fe(III), Co(III); unchanged", warn=True)
            if not anionic:
                _warn_oxidation_state_dependency(
                    state, "L9", donor, metals, _amidate_metals, ("amidate", "amide N-H"))
            return
        state.note("L10", donor, metals,
                   "N-H donor coordinated; tautomer/protonation not decidable",
                   warn=True)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def assign_metal_site_charges(
    atoms: struc.AtomArray,
    charges,
    ph: float,
    *,
    apply_flips: bool = True,
    label=None,
    occupancy=None,
    symmetry=None,
    anchored_atoms=frozenset(),
    anchored_residues=frozenset(),
    ccd_path=None,
) -> MetalSiteResult:
    """Formal charges consistent with metal coordination.

    Parameters
    ----------
    atoms
        Heavy-atom structure (no hydrogens) with a
        :class:`~biotite.structure.BondList` with bond orders and standard
        residue names. Coordination bonds may or may not be present; the
        decision is made geometrically (rules D2, D3).
    charges
        Formal charges of the earlier steps, in ``atoms`` order. Metal
        charges are read as oxidation states (rule D1) and never changed.
    ph
        pH of the water/hydroxide decision (W1) and of the estimated pKa of
        metal-bound acids (P4, P5, L5-L7).
    apply_flips
        Apply probable side-chain flips (rule P10) before the contacts are
        evaluated; otherwise they are only reported (neutron structures).
    label
        Function atom index -> label used in messages (default
        :func:`atom_label`, i.e. the identity of ``atoms``).
    occupancy
        Input occupancy per atom (default all 1.0). Metals with an occupancy
        below MIN_METAL_OCCUPANCY are not metal centres (rule D6): they are
        not in ``metals``, no rule uses them and a warning is issued.
    symmetry
        :class:`~.symmetry.CrystalSymmetry` of a crystal structure (default
        None: no symmetry). Donors bound to symmetry copies of the metals are
        treated like the other donors (rule D7); flips (P10) are detected in
        the model only.
    anchored_atoms, anchored_residues
        Atom indices of protein groups covalently bound to hetero residues and
        start indices of their residues (rule P12). Their charges are left
        unchanged and their side chains are not flipped.
    ccd_path
        The pinned CCD file (``HYDRA_CCD_PATH``): radical centres of hetero
        residues carry no hydrogen (rule L11). None: no radical centres.

    Returns
    -------
    MetalSiteResult
        ``charges`` (int) and ``coord`` (after the applied flips) in ``atoms``
        order, the metals, contacts, rule applications, flips and warnings.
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
    frame = _frame(atoms, charges, occupancy)
    occupancy = _occupancy(atoms, occupancy)
    warnings: list[RuleWarning] = [
        RuleWarning("D6", i, f"occupancy {occupancy[i]:.2f} < {MIN_METAL_OCCUPANCY:.2f}: "
                             "not used as a metal centre; the ion keeps its charge")
        for i in frame.low_occupancy_metals
    ]
    flips = _detect_flips(atoms, frame.metals, frame.residue_starts)
    for flip in [flip for flip in flips if flip.residue_start in anchored_residues]:
        warnings.append(RuleWarning(
            "P12", flip.residue_start,
            f"probable {flip.res_name} side-chain flip not applied: the residue is "
            f"covalently bound to a hetero residue (metal {label(flip.metal)}; {flip.reason})"))
    flips = [flip for flip in flips if flip.residue_start not in anchored_residues]
    if flips and apply_flips:
        atoms = flip_side_chains(atoms, flips)
    flips = [replace(flip, applied=apply_flips) for flip in flips]
    for flip in flips:
        pairs = ", ".join(f"{atoms.atom_name[a]}<->{atoms.atom_name[b]}"
                          for a, b in flip.swap)
        metal = label(flip.metal)
        if flip.applied:
            message = (f"{flip.res_name} side chain flipped by 180 deg: {pairs} "
                       f"exchanged positions (metal {metal}; before the flip "
                       f"{flip.reason})")
        else:
            message = (f"probable {flip.res_name} side-chain flip not applied, "
                       f"neutron structure (metal {metal}; {flip.reason})")
        warnings.append(RuleWarning("P10", flip.residue_start, message))

    metals = frame.metals
    topo = _Topology(atoms, atoms.bonds, frame.metal_mask, _radical_mask(atoms, ccd_path))
    contacts, rejected = _find_contacts(atoms, metals, topo, charges,
                                        frame.residue_index, frame.is_water,
                                        symmetry=symmetry)
    contacts_by_donor: dict[int, list[Contact]] = {}
    for c in contacts:
        contacts_by_donor.setdefault(c.donor, []).append(c)
    state = _State(atoms, charges, topo, {m.index: m for m in metals},
                   contacts_by_donor, ph, frame.residue_start, label)
    state.warnings = warnings

    his_contacts: dict[int, dict] = {}
    for donor in sorted(contacts_by_donor):
        metals_d = state.metals_of(donor)
        res_name = str(atoms.res_name[donor])
        atom_name = str(atoms.atom_name[donor])
        if frame.is_water[donor]:
            _apply_water_rule(state, donor, metals_d, ph)
        elif donor in anchored_atoms:
            state.note("P12", donor, metals_d,
                       "group covalently bound to a hetero residue: charge left as set "
                       "by the covalent-anchor rules")
        elif res_name in CANONICAL_AA and not atoms.hetero[donor]:
            # peptide topology: N-termini and C-terminal carboxyl groups
            n_terminal = False
            c_terminal_group = None
            if atom_name == "N":
                n_terminal = not any(
                    topo.elements[j] == "C"
                    and frame.residue_index[j] != frame.residue_index[donor]
                    for j, _ in topo.neighbors(donor))
            if atom_name in ("O", "OXT"):
                carbon = topo.neighbors(donor)[0][0] if topo.neighbors(donor) else None
                if carbon is not None:
                    oxy = topo.terminal_oxygens(carbon)
                    if len(oxy) == 2:
                        c_terminal_group = oxy
            _apply_protein_rule(state, donor, res_name, atom_name, metals_d,
                                n_terminal, c_terminal_group, his_contacts)
        else:
            _apply_ligand_rule(state, donor, metals_d)
    his_states = _apply_his_rules(state, his_contacts)

    for metal in metals:
        if _max_reference_distance(metal.element) == 0.0:
            state.warn("D2", metal.index,
                       f"no reference distance for {metal.element}; contacts not evaluated")
        elif metal.free_ion and not any(c.metal == metal.index for c in contacts):
            state.warn("D2", metal.index, "no coordinating atom found")

    return MetalSiteResult(
        charges=state.charges,
        coord=atoms.coord,
        metals=metals,
        contacts=contacts,
        rejected_contacts=rejected,
        applications=state.applications,
        flips=flips,
        his_states=his_states,
        warnings=state.warnings,
    )


# Public names of helpers shared with the covalent-anchor rules
# (services/covalent_anchors); the private names stay for this module.
Topology = _Topology

"""
Numerical data used by the metal-site rules: metal classes, reference
metal-donor distances, ionic and covalent radii, first hydrolysis constants of
metal aqua ions and representative pKa values of acidic groups.

All values carry the key of the publication they are taken from
(see :mod:`hydra_workflow.services.metal_protonation.references`).
"""

from __future__ import annotations

import math
from enum import Enum

__all__ = [
    "MetalClass",
    "METAL_CLASS",
    "DonorType",
    "REFERENCE_DISTANCES",
    "PROXY_DISTANCES",
    "IONIC_PROXY",
    "SHANNON_RADII",
    "COVALENT_RADII",
    "AQUA_PKA1",
    "AQUA_PKA1_SOURCE",
    "FALLBACK_PKA1",
    "PKW",
    "GROUP_PKA",
    "OXOACID_PKA",
    "AMIDE_DEPROTONATING",
    "AMIDE_REVIEW",
    "amide_deprotonating",
    "DOCUMENTED_ANIONS",
    "HYDROXAMATE_REVIEW",
    "DEFAULT_TOLERANCE",
    "DEFAULT_MIN_ANGLE",
    "RING_MAX_OUT_OF_PLANE_ANGLE",
    "FLIP_MARGIN",
    "FLIP_MIN_ANGLE",
    "FLIP_MAX_PLANE_DISTANCE",
    "H_POINTING_MAX_ANGLE",
    "CHELATE_GEOMETRY",
    "chelate_angle",
    "DEFAULT_MIN_H_ANGLE",
    "ZN_THIOL_MARKER",
    "MIN_METAL_OCCUPANCY",
    "SYMMETRY_SAME_ION_DISTANCE",
    "metal_class",
]


class MetalClass(str, Enum):
    """Coarse chemical class of a metal ion (rule D1)."""

    S_BLOCK = "s-block"          # alkali and alkaline-earth metals
    LANTHANIDE = "lanthanide"    # La-Lu and the rare-earth metals Sc, Y
    ACTINIDE = "actinide"        # Th-Cm
    DP_BLOCK = "d/p-block"       # transition and post-transition metals


_S_BLOCK = ("LI", "NA", "K", "RB", "CS", "BE", "MG", "CA", "SR", "BA")
_LANTHANIDE = ("SC", "Y", "LA", "CE", "PR", "ND", "PM", "SM", "EU", "GD", "TB",
               "DY", "HO", "ER", "TM", "YB", "LU")
_ACTINIDE = ("TH", "PA", "U", "NP", "PU", "AM", "CM")
_DP_BLOCK = ("TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "ZR", "NB",
             "MO", "TC", "RU", "RH", "PD", "AG", "CD", "HF", "TA", "W", "RE",
             "OS", "IR", "PT", "AU", "HG", "AL", "GA", "IN", "TL", "SN", "PB",
             "BI")

#: Element symbol (upper case) -> :class:`MetalClass`.
METAL_CLASS: dict[str, MetalClass] = {
    **{e: MetalClass.S_BLOCK for e in _S_BLOCK},
    **{e: MetalClass.LANTHANIDE for e in _LANTHANIDE},
    **{e: MetalClass.ACTINIDE for e in _ACTINIDE},
    **{e: MetalClass.DP_BLOCK for e in _DP_BLOCK},
}


def metal_class(element: str) -> MetalClass | None:
    """Return the :class:`MetalClass` of ``element`` or ``None`` for non-metals."""
    return METAL_CLASS.get(element.upper())


class DonorType(str, Enum):
    """Donor categories for which reference distances are tabulated."""

    WATER = "O(water)"
    CARBOXYLATE = "O(carboxylate)"   # also used for other anionic/oxo O
    CARBONYL = "O(main-chain C=O)"
    HYDROXYL = "O(Ser/Thr)"
    PHENOL = "O(Tyr)"
    NITROGEN = "N(His)"              # also used for all other N donors
    SULFUR = "S(Cys)"                # also used for all other S donors
    SELENIUM = "Se"                  # selenocysteine, selenoethers (no table)


#: O donor types (used by the ionic-radius proxies, rule D5).
O_DONORS = (DonorType.WATER, DonorType.CARBOXYLATE, DonorType.CARBONYL,
            DonorType.HYDROXYL, DonorType.PHENOL)

# ---------------------------------------------------------------------------
# Reference metal-donor distances (Angstrom), rule D2
# ---------------------------------------------------------------------------
# Harding (2006), Acta Cryst D62, 678-682, Table 4 ("target distances").
# Ser/Thr and Tyr have no numerical targets in Table 4; the footnotes state
# that M-O(Ser/Thr) lies between the water and the monodentate carboxylate
# value (here: their mean) and that M-O(Tyr) is ~0.1 A shorter than the
# monodentate carboxylate value. Asn/Gln O is "about the monodentate
# carboxylate value" and is therefore mapped to CARBOXYLATE.
_H = "harding2006"
_HD = "harding2006 (footnote rule)"
_HARDING_2006 = {
    #       water  carboxylate  main-chain O  His N  Cys S
    "NA": (2.41,  2.41,        2.38,         None,  None),
    "MG": (2.07,  2.07,        2.26,         None,  None),
    "K":  (2.81,  2.82,        2.74,         None,  None),
    "CA": (2.39,  2.36,        2.36,         None,  None),
    "MN": (2.19,  2.15,        2.19,         2.21,  2.35),
    "FE": (2.09,  2.04,        2.04,         2.16,  2.30),
    "CO": (2.09,  2.05,        2.08,         2.14,  2.25),
    "CU": (2.13,  1.99,        2.04,         2.02,  2.15),
    "ZN": (2.09,  1.99,        2.07,         2.03,  2.31),
}
# Ni is not covered by Harding (2006). Values: CSD survey reported by the
# CheckMyMetal paper, Zheng et al. (2017), Acta Cryst D73, 223-233, Table 3,
# which gives two clusters for Ni-O(C), Ni-N and Ni-S. For O and N the longer
# value (as in the octahedral Ni(II) sites of urease or glyoxalase) and for S
# the shorter value (Ni-Cys sites in proteins are square planar, low spin, as
# in Ni-SOD or [NiFe] hydrogenase) are used; with the 0.75 A tolerance of D2
# both clusters are covered in either case.
_NI_ZHENG_2017 = {"NI": (2.08, 2.07, 2.07, 2.09, 2.18)}

#: (element, DonorType) -> (distance in Angstrom, source)
REFERENCE_DISTANCES: dict[tuple[str, DonorType], tuple[float, str]] = {}
for _table, _src in ((_HARDING_2006, _H), (_NI_ZHENG_2017, "zheng2017")):
    for _el, (_w, _c, _mc, _n, _s) in _table.items():
        for _donor, _value in ((DonorType.WATER, _w),
                               (DonorType.CARBOXYLATE, _c),
                               (DonorType.CARBONYL, _mc),
                               (DonorType.NITROGEN, _n),
                               (DonorType.SULFUR, _s)):
            if _value is not None:
                REFERENCE_DISTANCES[(_el, _donor)] = (_value, _src)
        REFERENCE_DISTANCES[(_el, DonorType.HYDROXYL)] = (
            round((_w + _c) / 2, 3), _HD if _src == _H else _src)
        REFERENCE_DISTANCES[(_el, DonorType.PHENOL)] = (
            round(_c - 0.10, 3), _HD if _src == _H else _src)

# ---------------------------------------------------------------------------
# Ionic-radius proxies for O donors of hard ions not in the tables (rule D5)
# ---------------------------------------------------------------------------
# Effective ionic radii (Angstrom) for coordination number 6 of Shannon
# (1976), Acta Cryst A32, 751-767. The bonds of these hard ions to O are
# essentially ionic, so d_ref(M, O) = d_ref(P, O) + r(M) - r(P), where P is a
# proxy ion of Harding (2006) of the same charge type (Na for Li, K for Rb and
# Cs) or, for the 2+ and 3+ ions, Ca2+, which trivalent lanthanides replace
# in Ca-binding sites.
SHANNON_RADII: dict[str, float] = {
    # proxies
    "NA": 1.02, "K": 1.38, "CA": 1.00,
    # s-block
    "LI": 0.76, "RB": 1.52, "CS": 1.67, "SR": 1.18, "BA": 1.35,
    # Sc, Y, lanthanides (3+)
    "SC": 0.745, "Y": 0.900, "LA": 1.032, "CE": 1.01, "PR": 0.99,
    "ND": 0.983, "PM": 0.97, "SM": 0.958, "EU": 0.947, "GD": 0.938,
    "TB": 0.923, "DY": 0.912, "HO": 0.901, "ER": 0.890, "TM": 0.880,
    "YB": 0.868, "LU": 0.861,
}
#: Metal -> proxy metal of Harding (2006).
IONIC_PROXY: dict[str, str] = {
    "LI": "NA", "RB": "K", "CS": "K", "SR": "CA", "BA": "CA",
    **{el: "CA" for el in ("SC", "Y", "LA", "CE", "PR", "ND", "PM", "SM", "EU",
                           "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU")},
}

#: (element, DonorType) -> (distance in Angstrom, source); O donors only.
PROXY_DISTANCES: dict[tuple[str, DonorType], tuple[float, str]] = {}
for _metal, _proxy in IONIC_PROXY.items():
    _shift = SHANNON_RADII[_metal] - SHANNON_RADII[_proxy]
    for _donor in O_DONORS:
        _value, _ = REFERENCE_DISTANCES[(_proxy, _donor)]
        PROXY_DISTANCES[(_metal, _donor)] = (
            round(_value + _shift, 3), f"shannon1976 (proxy {_proxy.capitalize()})")


# ---------------------------------------------------------------------------
# Single-bond covalent radii (Angstrom), Cordero et al. (2008), Table 2.
# Fallback for all remaining metal/donor pairs (rule D5): d_ref = r(M) + r(D).
# For Mn, Fe and Co the high-spin radius is used.
# ---------------------------------------------------------------------------
COVALENT_RADII: dict[str, float] = {
    # donors
    "N": 0.71, "O": 0.66, "S": 1.05, "SE": 1.20,
    # other non-metals (C: sp3); not metal donors, used by the inter-residue
    # bond cutoff (services/interresidue_bonds.py)
    "H": 0.31, "B": 0.84, "C": 0.76, "SI": 1.11, "P": 1.07,
    "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39,
    # s-block
    "LI": 1.28, "NA": 1.66, "K": 2.03, "RB": 2.20, "CS": 2.44,
    "BE": 0.96, "MG": 1.41, "CA": 1.76, "SR": 1.95, "BA": 2.15,
    # lanthanides, Sc, Y
    "SC": 1.70, "Y": 1.90, "LA": 2.07, "CE": 2.04, "PR": 2.03, "ND": 2.01,
    "PM": 1.99, "SM": 1.98, "EU": 1.98, "GD": 1.96, "TB": 1.94, "DY": 1.92,
    "HO": 1.92, "ER": 1.89, "TM": 1.90, "YB": 1.87, "LU": 1.87,
    # actinides
    "TH": 2.06, "PA": 2.00, "U": 1.96, "NP": 1.90, "PU": 1.87, "AM": 1.80,
    "CM": 1.69,
    # d-block (Mn, Fe, Co: high-spin values)
    "TI": 1.60, "V": 1.53, "CR": 1.39, "MN": 1.61, "FE": 1.52, "CO": 1.50,
    "NI": 1.24, "CU": 1.32, "ZN": 1.22, "ZR": 1.75, "NB": 1.64, "MO": 1.54,
    "TC": 1.47, "RU": 1.46, "RH": 1.42, "PD": 1.39, "AG": 1.45, "CD": 1.44,
    "HF": 1.75, "TA": 1.70, "W": 1.62, "RE": 1.51, "OS": 1.44, "IR": 1.41,
    "PT": 1.36, "AU": 1.36, "HG": 1.32,
    # p-block metals
    "AL": 1.21, "GA": 1.22, "IN": 1.42, "TL": 1.45, "SN": 1.39, "PB": 1.46,
    "BI": 1.48,
}


# ---------------------------------------------------------------------------
# First hydrolysis constants of metal aqua ions, pKa1 = -log *K1 for
# M(H2O)n(z+) = M(H2O)(n-1)(OH)((z-1)+) + H+  (25 C, infinite dilution).
# Values of the critical compilation of Brown & Ekberg (2016), taken from the
# tables of the NECTAR (COST Action CA18202) compilation, which lists them
# next to Baes & Mesmer (1976). The two compilations agree within 0.3 units
# except for Cr3+, La3+ and Yb3+ (0.4) and Cu2+ (Baes & Mesmer give only a
# bound, pKa1 > 8); for Mn3+ and Co3+ the compilation lists only Brown &
# Ekberg. Key: (element, oxidation state).
# ---------------------------------------------------------------------------
AQUA_PKA1: dict[tuple[str, int], float] = {
    ("LI", 1): 13.84, ("NA", 1): 14.4, ("K", 1): 14.5,
    ("BE", 2): 5.39, ("MG", 2): 11.70, ("CA", 2): 12.57, ("SR", 2): 13.15, ("BA", 2): 13.32,
    ("MN", 2): 10.58, ("FE", 2): 9.43, ("CO", 2): 9.61, ("NI", 2): 9.90,
    ("CU", 2): 7.64,
    ("ZN", 2): 8.94, ("CD", 2): 9.81, ("HG", 2): 3.40, ("PB", 2): 7.49,
    ("AL", 3): 4.98, ("GA", 3): 2.74, ("CR", 3): 3.60, ("FE", 3): 2.20,
    ("MN", 3): -0.75, ("CO", 3): 1.07,
    ("LA", 3): 8.89, ("CE", 3): 8.31, ("ND", 3): 8.13, ("EU", 3): 7.66,
    ("GD", 3): 7.87, ("YB", 3): 7.31,
}
AQUA_PKA1_SOURCE = "brown2016"

#: pKa1 assumed for metals without a tabulated value (cofactor metals, whose
#: oxidation state is unknown, or ions missing from AQUA_PKA1); chosen within
#: the range of the class in AQUA_PKA1 (rules P4, P5, L5-L7).
FALLBACK_PKA1: dict[MetalClass, float] = {
    MetalClass.S_BLOCK: 13.0,
    MetalClass.LANTHANIDE: 8.0,
    MetalClass.ACTINIDE: 8.0,
    MetalClass.DP_BLOCK: 9.0,
}

# ---------------------------------------------------------------------------
# Acidity of metal-bound O-H and N-H groups (rules P4, P5, L5-L7)
# ---------------------------------------------------------------------------
# Metal-bound water is the reference acid (the aqua-ion pKa1 stands for the
# water bound to the metal, as in rule W1).
# - Alcohols (P5, L7): a metal-bound alcohol is about as acidic as water bound
#   to the same metal (Zn(II)-[12]aneN3: alcohol pendant 7.4, water 7.30), so
#   pKa(M-OH, alcohol) = pKa1(M).
# - Phenols and sulfonamides (P4, L5, L6): the metal is assumed to lower the
#   pKa of the bound group by as much as that of water,
#   pKa(M-XH) = pKa(XH) - (pKw - pKa1(M)); the free phenol is then ~4 units
#   more acidic than the bound alcohol, as observed on one Fe(III) complex
#   (phenol 1.7, alcohol 6.3).
PKW = 14.0
#: Representative pKa values of free X-H acids, 25 C: (pKa, source). The
#: alcohol value is quoted in the documentation only (P5 and L7 use pKa1).
GROUP_PKA: dict[str, tuple[float, str]] = {
    "alcohol": (15.9, "ballinger1960"),       # ethanol
    "tyrosine": (10.1, "lide2003"),           # Tyr side chain
    "phenol": (10.0, "lide2003"),             # phenol 9.99
    "sulfonamide": (10.1, "krishnamurthy2008"),  # benzenesulfonamide
}

#: Successive pKa values (25 C) of the free oxo acids whose groups rule L2
#: treats, by central atom: the n-th value is the dissociation of a group whose
#: terminal oxygens already carry n negative charges (phosphoric acid for P,
#: also used for phosphate esters and phosphonates; arsenic acid for As). The
#: first dissociation of sulfuric and selenic acid (and of sulfonic acids) is
#: that of a strong acid: no value is tabulated, it is always complete.
OXOACID_PKA: dict[str, tuple[tuple[float, ...], str]] = {
    "P": ((2.16, 7.21, 12.32), "lide2003"),
    "AS": ((2.26, 6.76, 11.29), "lide2003"),
    "S": ((float("-inf"), 1.99), "lide2003"),
    "SE": ((float("-inf"), 1.7), "lide2003"),
}

#: Metals at which the anion of a bound group is documented in proteins:
#: group -> ((element, oxidation state or None for unknown), ...). A phenolate
#: or sulfonamide anion assigned at other metals is flagged for review (rules
#: P4, L5, L6): tyrosinates of Fe(III) (transferrins, catechol dioxygenases)
#: and of the heme iron of catalases (cofactor metal, oxidation state not
#: known to the rules), of Cu(II) (galactose oxidase); sulfonamide anions of
#: Zn(II) (carbonic anhydrase).
DOCUMENTED_ANIONS: dict[str, tuple[tuple[str, int | None], ...]] = {
    "phenol": (("FE", 3), ("FE", None), ("CU", 2)),
    "sulfonamide": (("ZN", 2),),
}

#: Metals at which a bound tyrosine is documented in both states (rule P4):
#: the tyrosinate is assigned and flagged for review. At Cu(II) the tyrosines
#: of galactose oxidase are tyrosinates, whereas the axial Tyr168 of a lytic
#: polysaccharide monooxygenase (Cu-O 2.68 A) carries a deuterium on its
#: hydroxyl in the neutron structure (PDB 5TKI).
TYROSINE_REVIEW = frozenset({("CU", 2)})

#: Elements of single-atom ligands (a component of one non-hydrogen atom,
#: without covalent bonds) whose protonation state the rules do not decide
#: (rule L11): oxo, hydroxo and aqua ligands deposited as a single O (component
#: O), sulfido and hydrosulfido ligands deposited as a single S (component
#: H2S) and their selenium analogues. An uncharged one is flagged for review.
#: Value: the ligands that cannot be told apart, for the message.
SINGLE_ATOM_LIGANDS: dict[str, str] = {
    "O": "an oxo, hydroxo or aqua ligand",
    "S": "a sulfido or hydrosulfido ligand",
    "SE": "a selenido or hydroselenido ligand",
}

#: Metals at which the protonation state of a bound hydroxamic acid is
#: disputed in the literature (rule L3): the hydroxamate anion is assigned and
#: flagged for review. For zinc enzymes both the anion and the neutral acid
#: have been reported (histone deacetylase 8, matrix metalloproteinases).
HYDROXAMATE_REVIEW = frozenset({"ZN"})

# ---------------------------------------------------------------------------
# Metals that bind deprotonated amide nitrogens (rules P6, L9)
# ---------------------------------------------------------------------------
#: element -> allowed oxidation states (None: any, including unknown)
AMIDE_DEPROTONATING: dict[str, tuple[int | None, ...] | None] = {
    "CU": (2, None),      # ATCUN motif (Cu(II)); Cu(I) does not
    "NI": None,           # ATCUN motif, Ni-SOD, acetyl-CoA synthase
    "PD": None,
    "PT": None,
    "FE": (3,),           # carboxamido Fe(III) complexes; Fe-type nitrile hydratase
    "CO": (3,),           # carboxamido Co(III) complexes; Co-type nitrile hydratase
}
#: Metals of AMIDE_DEPROTONATING whose amidate is documented in proteins only
#: at nitrile hydratase-type sites: the decision is flagged for review.
AMIDE_REVIEW = frozenset({"FE", "CO"})


def amide_deprotonating(element: str, oxidation_state: int | None) -> bool:
    """True if ``element`` in ``oxidation_state`` deprotonates amide N-H."""
    if element not in AMIDE_DEPROTONATING:
        return False
    allowed = AMIDE_DEPROTONATING[element]
    return allowed is None or oxidation_state in allowed


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
#: Distance tolerance added to the reference distance (rule D2), Angstrom.
DEFAULT_TOLERANCE = 0.75
#: Minimum X-D-M angle for an accepted contact (rule D3), degrees. Chosen for
#: this implementation (no published value): below the angles of genuine
#: contacts (bidentate carboxylates about 90 deg; 74 deg for the most
#: asymmetric Zn/Cu chelate with the geometry of CHELATE_GEOMETRY that D2
#: accepts) and far above those of atoms between the donor's bonds (~36 deg).
DEFAULT_MIN_ANGLE = 70.0
#: Carboxylate geometry for the chelate angles quoted by rule D3: C-O (A) and
#: O-C-O (deg) of Asp/Glu (Engh & Huber 1991).
CHELATE_GEOMETRY = (1.249, 122.9)
#: Maximum angle (deg) between the D->M direction and the ring plane for an
#: aromatic ring nitrogen with two ring neighbours (rule D3). The lone pair of
#: such a nitrogen lies in the ring plane; beyond 45 deg the metal is closer
#: to the ring normal (the pi face) than to the plane. Chosen for this
#: implementation (no published value).
RING_MAX_OUT_OF_PLANE_ANGLE = 45.0


def chelate_angle(d_near: float, d_far: float, geometry=CHELATE_GEOMETRY) -> float:
    """Angle C-O-M (deg) at the more distant O of a planar bidentate
    carboxylate chelate with M-O distances ``d_near`` and ``d_far`` (rule D3)."""
    c_o, o_c_o = geometry
    o_o = 2.0 * c_o * math.sin(math.radians(o_c_o / 2.0))
    in_triangle = math.degrees(math.acos((o_o ** 2 + d_far ** 2 - d_near ** 2) / (2.0 * o_o * d_far)))
    return in_triangle + (180.0 - o_c_o) / 2.0
#: Minimum M-D-H angle aimed at when orienting hydrogens (rule H1), degrees.
DEFAULT_MIN_H_ANGLE = 100.0
#: A hydrogen with an M-D-H angle below this value points at the metal
#: (rule H2), degrees.
H_POINTING_MAX_ANGLE = 90.0

# ---------------------------------------------------------------------------
# Side-chain flips at metal sites (rule P10); chosen for this implementation
# ---------------------------------------------------------------------------
#: The misassigned atom (Asn ND2, Gln NE2, His CD2/CE1) must be closer to the
#: metal than the donor atom (OD1, OE1, ND1/NE2) by at least this much (A).
FLIP_MARGIN = 0.5
#: Minimum C-X-M angle of the misassigned amide atom X (deg).
FLIP_MIN_ANGLE = 100.0
#: Maximum distance of the metal from the imidazole plane for a His flip (A).
FLIP_MAX_PLANE_DISTANCE = 1.0
#: Zn-S distance excess over d_ref (Angstrom) flagged as possible thiol
#: (rule P1; Simonson & Calimet 2002: protonation lengthens Zn-S by 0.3-0.4 A).
ZN_THIOL_MARKER = 0.3
#: Metal ions with an input occupancy below this are not metal centres (rule D6).
MIN_METAL_OCCUPANCY = 0.20
#: A symmetry image of a metal closer than this to a metal atom of the model is
#: that ion itself (special position) or an alternative position of it, not a
#: second metal (rule D7); the value of services/altlocs.ION_ALTERNATIVE_DISTANCE.
SYMMETRY_SAME_ION_DISTANCE = 2.8

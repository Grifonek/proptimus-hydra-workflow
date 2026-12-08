"""
Numerical data used by the metal-site rules: metal classes, reference
metal-donor distances, ionic and covalent radii, first hydrolysis constants of
metal aqua ions and representative pKa values of acidic groups.

All values carry the key of the publication they are taken from
(see :mod:`hydra_workflow.services.metal_protonation.references`).
"""

from __future__ import annotations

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
    "AMIDE_DEPROTONATING",
    "amide_deprotonating",
    "DEFAULT_TOLERANCE",
    "DEFAULT_MIN_ANGLE",
    "DEFAULT_MIN_H_ANGLE",
    "ZN_THIOL_MARKER",
    "BRIDGE_TOLERANCE",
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
    ("MG", 2): 11.70, ("CA", 2): 12.57, ("SR", 2): 13.15, ("BA", 2): 13.32,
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
#: the range of the class in AQUA_PKA1 (rules P5, P6, L5-L7).
FALLBACK_PKA1: dict[MetalClass, float] = {
    MetalClass.S_BLOCK: 13.0,
    MetalClass.LANTHANIDE: 8.0,
    MetalClass.ACTINIDE: 8.0,
    MetalClass.DP_BLOCK: 9.0,
}

# ---------------------------------------------------------------------------
# Acidity of metal-bound O-H and N-H groups (rules P5, P6, L5-L7)
# ---------------------------------------------------------------------------
# Metal-bound water is the reference acid: the metal lowers the pKa of water
# from pKw = 14.0 to pKa1(M), and a bound X-H acid is assumed to be lowered by
# the same amount: pKa(M-XH) = pKa(XH) - (pKw - pKa1(M)).
PKW = 14.0
#: Representative pKa values of free X-H acids, 25 C: (pKa, source).
GROUP_PKA: dict[str, tuple[float, str]] = {
    "alcohol": (15.9, "ballinger1960"),       # ethanol
    "tyrosine": (10.1, "lide2003"),           # Tyr side chain
    "phenol": (10.0, "lide2003"),             # phenol 9.99
    "sulfonamide": (10.1, "krishnamurthy2008"),  # benzenesulfonamide
}

# ---------------------------------------------------------------------------
# Metals that bind deprotonated amide nitrogens (rules P7, L9)
# ---------------------------------------------------------------------------
#: element -> allowed oxidation states (None: any, including unknown)
AMIDE_DEPROTONATING: dict[str, tuple[int | None, ...] | None] = {
    "CU": (2, None),      # ATCUN motif (Cu(II)); Cu(I) does not
    "NI": None,           # ATCUN motif, Ni-SOD, acetyl-CoA synthase
    "PD": None,
    "PT": None,
    "FE": (3,),           # Fe-type nitrile hydratase
    "CO": (3,),           # Co-type nitrile hydratase
}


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
#: Minimum X-D-M angle for an accepted contact (rule D3), degrees.
DEFAULT_MIN_ANGLE = 75.0
#: Minimum M-D-H angle aimed at when orienting hydrogens (rule H1), degrees.
DEFAULT_MIN_H_ANGLE = 100.0
#: Zn-S distance excess over d_ref (Angstrom) flagged as possible thiol
#: (rule P1; Simonson & Calimet 2002: protonation lengthens Zn-S by 0.3-0.4 A).
ZN_THIOL_MARKER = 0.3
#: A water bridges two metals (rule W2) only if both M-O distances are within
#: d_ref + this value (Angstrom). A water whose second M-O contact exceeds its
#: reference distance by more than this is at most semi-bridging: the second
#: metal polarises it too weakly to make it a mu-hydroxide, so it stays a
#: water (W1). Alternative positions of one ion (e.g. 3KCO Ni391/Ni392, 0.5 +
#: 0.5 occupancy, 1.89 A apart) are reduced to one ion before (services/altlocs.py).
#: Re-evaluated in issue #29 (0, 0.25, 0.5, 0.75 A on the regression set): only
#: the arginase waters (1RLA, Mn-O 0.03-0.36 A above d_ref) depend on it, 0.5 and
#: 0.75 give identical charges, 0.25 makes one of them a water; kept at 0.5.
BRIDGE_TOLERANCE = 0.5
#: Metal ions with an input occupancy below this are not metal centres (rule D6).
MIN_METAL_OCCUPANCY = 0.20
#: A symmetry image of a metal closer than this to a metal atom of the model is
#: that ion itself (special position) or an alternative position of it, not a
#: second metal (rule D7); the value of services/altlocs.ION_ALTERNATIVE_DISTANCE.
SYMMETRY_SAME_ION_DISTANCE = 2.8

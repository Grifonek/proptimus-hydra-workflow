"""
Numerical data and atom tables of the covalent-anchor rules.

Every value used by a rule is defined here and quoted in the rule text of
:mod:`~hydra_workflow.services.covalent_anchors.rules` (f-strings), so the
documentation (docs/covalent_rules) cannot drift from the code.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Detection (rules D1, D2)
# ---------------------------------------------------------------------------
#: Single-bond covalent radii (A) of Cordero et al. 2008 (C: sp3 value); a link
#: of the bond list is plausible if it is at most LINK_LENGTH_TOLERANCE longer
#: than their sum.
COVALENT_RADII: dict[str, float] = {
    "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "SI": 1.11, "P": 1.07,
    "S": 1.05, "CL": 1.02, "GE": 1.20, "AS": 1.19, "SE": 1.20, "BR": 1.20,
    "SB": 1.39, "TE": 1.38, "I": 1.39,
}

#: Triple-bond covalent radii (A) of Pyykko et al. 2005; no covalent bond
#: between two elements is shorter than the sum, so a shorter link is a contact
#: of overlapping atoms.
TRIPLE_BOND_RADII: dict[str, float] = {
    "B": 0.73, "C": 0.60, "N": 0.54, "O": 0.53, "F": 0.53, "SI": 1.02, "P": 0.94,
    "S": 0.95, "CL": 0.93, "GE": 1.14, "AS": 1.06, "SE": 1.07, "BR": 1.10,
    "SB": 1.27, "TE": 1.21, "I": 1.25,
}

#: A link may be at most this much (A) longer than the sum of the single-bond
#: covalent radii: the tolerance of the bond criterion of the Cambridge
#: Structural Database, applied here to the radii of Cordero et al. (the CSD
#: uses its own radii for the non-metals, e.g. 0.68 A for C, N and O).
LINK_LENGTH_TOLERANCE = 0.40

#: Partner carbon with an oxygen this close is a carbonyl (acyl) carbon (A);
#: the same criterion as the workflow's inter-residue C-N correction.
CARBONYL_MAX_DISTANCE = 1.3

#: Geometric fallback for partners without a CCD entry: a partner carbon in a
#: ring of 5 or 6 heavy atoms whose atoms deviate from their best plane by at
#: most this much (A) is an aryl carbon (saturated rings pucker by ~0.2-0.3 A).
RING_MAX_PLANE_DEVIATION = 0.10

#: Geometric fallback: an N-C bond at most this long (A) to a carbon without a
#: carbonyl O, outside an aromatic ring, is an imine (C=N 1.28 A, amine C-N
#: 1.47 A).
IMINE_MAX_DISTANCE = 1.37

# ---------------------------------------------------------------------------
# Partner atoms (rules L1-L4)
# ---------------------------------------------------------------------------
#: Distance (A) of a partner carbon from the plane of its three heavy-atom
#: neighbours above which it is tetrahedral (sp3) and not trigonal (sp2): an
#: ideal tetrahedral carbon lies a third of its bond length (~0.5 A) above the
#: plane of three neighbours, a trigonal carbon in it; the value is halfway.
PYRAMIDAL_MIN_HEIGHT = 0.25

#: Hemiketal / hemiacetal oxygen of a tetrahedral adduct of Ser/Thr: pKa in the
#: oxyanion hole of a serine protease with a fluoroalkyl substituent on the
#: adduct carbon (trifluoromethyl ketone in chymotrypsin), with an aldehyde
#: carbon or its hydrate next to the adduct carbon (hemiketal of a peptide
#: glyoxal, an alpha-ketoaldehyde, in delta-chymotrypsin; 3.9 in subtilisin)
#: and otherwise (chloromethyl ketone: 7.9 in trypsin, 8.9 in
#: delta-chymotrypsin, Finucane & Malthouse 1992; earlier 7.88 in trypsin,
#: Malthouse 1985, and 8.67 in alpha-chymotrypsin, Finucane 1989).
ADDUCT_PKA: dict[str, tuple[float, str]] = {
    "fluoroalkyl": (4.9, "liang1987"),
    "aldehyde": (4.5, "djurdjevicpahl2002"),
    "other": (7.9, "finucane1992"),
}

#: Lowest and highest measured pKa of chloromethyl ketone adducts, the class
#: "other": 7.04 in subtilisin (O'Connell & Malthouse 1996) and 8.9 in
#: delta-chymotrypsin (Finucane & Malthouse 1992). A decision of this class
#: at a pH inside the range is flagged.
ADDUCT_PKA_RANGE = (7.04, 8.9)

#: Oxyanion-hole donors (N-H or O-H within HBOND_MAX_DISTANCE and
#: HBOND_MAX_ANGLE) an adduct oxyanion needs: the two backbone N-H of the
#: oxyanion hole of serine proteases.
OXYANION_MIN_DONORS = 2

#: Minimum number of halogen atoms on a carbon next to the adduct carbon that
#: make it a fluoroalkyl substituent (trifluoro- and difluoromethyl ketones).
EWG_MIN_HALOGENS = 2

# ---------------------------------------------------------------------------
# Histidine with a substituted ring nitrogen (rules P1-P3), hydrogen bonds
# ---------------------------------------------------------------------------
#: Maximum N...O distance of a hydrogen bond (A): upper limit of moderate
#: hydrogen bonds (Jeffrey 1997).
HBOND_MAX_DISTANCE = 3.2

#: Maximum angle (deg) between the N-H direction (bisector of the exterior
#: angle at N) and the N->O direction: an N-H...O angle of at least about
#: 120 deg (Baker & Hubbard 1984) for N...O 2.8-3.2 A.
HBOND_MAX_ANGLE = 40.0

# ---------------------------------------------------------------------------
# pKa values (rules P3, P5): value and reference key
# ---------------------------------------------------------------------------
GROUP_PKA: dict[str, tuple[float, str]] = {
    # His alkylated by a chloromethyl ketone (carbonylmethyl substituent),
    # measured after denaturation of the enzyme (5.27 chymotrypsin-TPCK, 5.26
    # trypsin-CMK)
    "alkylated_histidine": (5.3, "finucane1989"),
    # anilinium (amine N bound to an aromatic carbon); N-methylaniline 4.85,
    # N,N-dimethylaniline 5.07
    "arylammonium": (4.6, "perrin1972"),
}

#: pKa of the imidazolium of a His with one substituted ring N (rule P3) by
#: the class of the substituent: value and reference key.
HIS_SUBSTITUENT_PKA: dict[str, tuple[float, str]] = {
    # N-acetylimidazole (from the rate of hydrolysis, 25 C)
    "acyl": (3.6, "jencks1959"),
    # carbonylmethyl group left by a chloromethyl ketone; used for an aryl
    # substituent too (1-phenylimidazole 5.1-5.8)
    "electron_withdrawing": GROUP_PKA["alkylated_histidine"],
    # methylene carbon bound to an aromatic ring, the 8alpha-carbon of the
    # histidyl-flavins: 8alpha-N-imidazolylriboflavin 6.02 +/- 0.03 (oxidised
    # flavin); flavin peptide 5.8, enzyme-bound 5.4 and 6.2
    "arylmethyl": (6.0, "williamson1985"),
    # N(pi)-methylhistidine ("1-methylhistidine", methyl on ND1) and
    # N(tau)-methylhistidine ("3-methylhistidine", methyl on NE2): free amino
    # acids, titration at 25 C; histidine has 6.0 in the same study
    "alkyl_ND1": (6.2, "walker1972"),
    "alkyl_NE2": (5.6, "walker1972"),
}

#: Model pKa values of PROPKA 3 (free residue in water), used for a His whose
#: substituent has no value in HIS_SUBSTITUENT_PKA (P3) and for alkylated
#: amines (P5).
PROPKA_MODEL_PKA: dict[str, float] = {"HIS": 6.5, "LYS": 10.5, "N+": 8.0}

# ---------------------------------------------------------------------------
# Anchor atoms of canonical amino acids (rules P1-P10)
# ---------------------------------------------------------------------------
HIS_RING_N = ("ND1", "NE2")
HIS_RING = ("CG", "ND1", "CD2", "CE1", "NE2")

#: Oxygen pairs of side-chain carboxyl groups (the C-terminal pair is O, OXT).
CARBOXYL_GROUPS: dict[str, tuple[str, str]] = {
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
}

#: Carbon of the carboxyl group of each anchor oxygen.
CARBOXYL_CARBON: dict[str, str] = {
    "OD1": "CG", "OD2": "CG", "OE1": "CD", "OE2": "CD", "O": "C", "OXT": "C",
}

#: Anchors that carry no hydrogen once bound (thioether, ether, ester,
#: boronate): charge 0 (rule P8).
NO_HYDROGEN_ANCHORS = frozenset({
    ("CYS", "SG"), ("SER", "OG"), ("THR", "OG1"), ("TYR", "OH"),
})

#: Sulfonium anchors: charge +1 (rule P8).
SULFONIUM_ANCHORS = frozenset({("MET", "SD")})

#: Anchors whose protonation state does not change (rule P9): amide N and
#: indole N stay neutral.
NEUTRAL_ANCHORS = frozenset({
    ("ASN", "ND2"), ("GLN", "NE2"), ("TRP", "NE1"),
})

#: Substituents of an amine anchor N in all (protein neighbours and hetero
#: partners; quaternary ammonium) and hetero partners of every other anchor
#: atom (D1).
MAX_PARTNERS: dict[str, int] = {"amine": 4, "other": 1}

#: Hydrogen-bond donors N-H of canonical amino acids for the oxyanion hole
#: (backbone N of non-proline residues is always included).
NH_DONORS = frozenset({
    ("ASN", "ND2"), ("GLN", "NE2"), ("TRP", "NE1"), ("ARG", "NE"),
    ("ARG", "NH1"), ("ARG", "NH2"), ("LYS", "NZ"), ("HIS", "ND1"), ("HIS", "NE2"),
})

#: Hydroxyl groups of canonical amino acids that donate a hydrogen bond to the
#: oxyanion in the oxyanion hole of some hydrolases: Tyr473 of prolyl
#: oligopeptidase, Ser42 of cutinase, the corresponding Ser/Thr of lipases.
OH_DONORS = frozenset({("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")})

#: C-O-H angle of a hydroxyl group (deg; tetrahedral value): its hydrogen lies
#: on a cone around the C-O bond, so an O-H can point at an acceptor if the
#: C-O...acceptor angle is within HBOND_MAX_ANGLE of this value.
HYDROXYL_ANGLE = 109.5

#: Atoms of the side chain of lysine, in bonding order from CA: a hetero
#: residue with this chain is a modified lysine (rule P6).
LYSINE_SIDE_CHAIN = ("CA", "CB", "CG", "CD", "CE", "NZ")

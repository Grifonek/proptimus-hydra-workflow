"""
Registry of the empirical rules applied at metal-binding sites.

Each rule has a stable identifier (e.g. ``"P1"``) that is written to the run
log and to ``formal_charges/metal_sites.json``, a precise statement of its
condition and action, a short rationale and the literature or software it is
taken from.

``origin`` states where the rule comes from:

``"literature"``
    The rule is stated or directly demonstrated in the cited publications.
``"tool"``
    The rule reproduces the behaviour of cited software/database.
``"derived"``
    The rule is a decision made for this implementation (e.g. a numerical
    threshold), justified by the cited publications but not stated there in
    this exact form.

The PDF documentation (``docs/metal_rules/build_docs.py``) is generated from
this module.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import (
    CHELATE_GEOMETRY,
    DEFAULT_MIN_ANGLE,
    DEFAULT_MIN_H_ANGLE,
    DEFAULT_TOLERANCE,
    FALLBACK_PKA1,
    FLIP_MARGIN,
    FLIP_MAX_PLANE_DISTANCE,
    FLIP_MIN_ANGLE,
    GROUP_PKA,
    H_POINTING_MAX_ANGLE,
    MIN_METAL_OCCUPANCY,
    OXOACID_PKA,
    PKW,
    REFERENCE_DISTANCES,
    RING_MAX_OUT_OF_PLANE_ANGLE,
    SYMMETRY_SAME_ION_DISTANCE,
    ZN_THIOL_MARKER,
    DonorType,
    MetalClass,
    chelate_angle,
)
from .references import REFERENCES

__all__ = ["Rule", "RULES", "CATEGORIES"]


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    title: str
    condition: str
    action: str
    rationale: str
    references: tuple[str, ...]
    origin: str = "literature"

    def __post_init__(self):
        unknown = [k for k in self.references if k not in REFERENCES]
        if unknown:
            raise ValueError(f"Rule {self.id}: unknown reference keys {unknown}")
        if self.origin not in ("literature", "tool", "derived"):
            raise ValueError(f"Rule {self.id}: invalid origin {self.origin!r}")


CATEGORIES = {
    "D": "Detection of metal coordination",
    "P": "Protein donor atoms",
    "W": "Metal-bound water",
    "L": "Ligands, cofactors and modified residues",
    "H": "Hydrogens at metal sites",
}

_FB = FALLBACK_PKA1
_FALLBACK = (f"metals without a tabulated pKa1 use {_FB[MetalClass.DP_BLOCK]:.1f} "
             f"(d/p-block), {_FB[MetalClass.LANTHANIDE]:.1f} (lanthanides, "
             f"actinides) or {_FB[MetalClass.S_BLOCK]:.1f} (s-block)")
_ESTIMATE = "pKa(XH) - (pKw - pKa1(M))"
_PKA_P = ", ".join(f"{v:.2f}" for v in OXOACID_PKA["P"][0])
_PKA_AS = ", ".join(f"{v:.2f}" for v in OXOACID_PKA["AS"][0])

# Smallest chelate angle of a bidentate carboxylate at the distance limit of D2
# over the metals of the reference-distance table (rule D3).
_C_O, _O_C_O = CHELATE_GEOMETRY
_CHELATE = min((chelate_angle(d, d + DEFAULT_TOLERANCE), d)
               for (_, donor), (d, _) in REFERENCE_DISTANCES.items()
               if donor == DonorType.CARBOXYLATE)

_RULE_LIST = [
    # ------------------------------------------------------------------ D ---
    Rule(
        "D1", "D", "Metal atoms, metal classes and oxidation states",
        "Atom whose element is a metal (alkali, alkaline-earth, d-block, "
        "post-transition, lanthanide, actinide).",
        "Assign class: s-block (Li-Cs, Be-Ba), lanthanide (La-Lu, Sc, Y), "
        "actinide (Th-Cm) or d/p-block (all other metals, e.g. Mn, Fe, Co, "
        "Ni, Cu, Zn, Cd, Hg, Mo, W, Al, Ga, Pb). The class decides the thiol "
        "rules (P1, L4) and the acidity assumed for metals without a "
        "tabulated pKa1 (P4, P5, L2, L5-L7). The oxidation state of a single-atom "
        "metal component is its formal charge assigned by the ligand step of "
        "the workflow (curated ligand table or CCD, e.g. FE = Fe3+, FE2 = "
        "Fe2+, CU1 = Cu1+); it is unknown for metals of multi-atom components "
        "and for ions with charge <= 0. Metal charges are never changed.",
        "s-block cations are hard and weakly Lewis-acidic (aqua pKa1 >= 11.7 "
        "for Mg-Ba) and do not deprotonate thiols. Trivalent lanthanides are "
        "hard and oxophilic but as acidic as Zn2+ or Cu2+ (pKa1 7.3-8.9). "
        "d/p-block ions also bind N/S donors and polarise their ligands "
        "strongly. Ab initio calculations predict cysteine deprotonation by "
        "transition-metal dications and trivalent cations but not by Mg2+. "
        "The coordinates alone do not reveal the oxidation state; the CCD "
        "component code chosen by the depositors is the only machine-readable "
        "source.",
        ("holm1996", "dudev2003", "dudev2002", "harding2010", "brown2016",
         "westbrook2015")),
    Rule(
        "D2", "D", "Distance criterion",
        "Metal M and donor atom D (N, O, S or Se) of a different component.",
        f"D coordinates M if d(M,D) <= d_ref(M,D) + {DEFAULT_TOLERANCE:.2f} A. "
        "d_ref is the target distance of Harding (2006, Table 4) for the metal "
        "and donor type (Ni: CSD values quoted by Zheng et al. 2017); other "
        "pairs follow D5. The search radius is the largest d_ref of the metal "
        f"+ {DEFAULT_TOLERANCE:.2f} A.",
        "Harding (2004) counts an atom as a donor if it lies within the target "
        "distance + 0.75 A; the tolerance was set from the distribution of "
        "observed minus target distances in structures at a resolution of "
        "2.5 A or better and is expected to give no wrong decisions below "
        "1.8 A and well under 5% of wrong decisions up to 2.5 A. The target "
        "distances (Harding 2001, revised 2006) are weighted means of "
        "small-molecule (CSD) and high-resolution protein observations.",
        ("harding2004", "harding2001", "harding2006", "zheng2017")),
    Rule(
        "D3", "D", "Direction criterion",
        "A contact accepted by D2 whose donor D has covalently bound heavy "
        "atoms X (e.g. the C of a carboxylate or hydroxyl O, the two ring C "
        "of a His N).",
        "The contact is rejected if any angle X-D-M is smaller than "
        f"{DEFAULT_MIN_ANGLE:.0f} deg, i.e. if the metal lies between the bonds "
        "of the donor instead of on the side of its lone pairs. A contact to "
        "an aromatic ring nitrogen with two ring neighbours (His ND1/NE2, "
        "imidazole or pyridine N of a ligand) is also rejected if the "
        "direction D-M makes an angle of more than "
        f"{RING_MAX_OUT_OF_PLANE_ANGLE:.0f} deg with the plane of the N and its "
        "two neighbours, i.e. if the metal lies over the ring face. Both "
        "thresholds were chosen for this implementation; they are not "
        "published values (see the rationale). Rejected contacts are listed "
        "in the audit trail.",
        "A metal binds a donor through a lone pair: in protein structures, "
        "cations bound to His lie in the imidazole plane along the lone pair "
        "of the N, and metals approach carboxylate O along lone-pair "
        "directions or along the C-O bond. The smallest X-D-M angles of "
        "genuine contacts occur in four-membered chelate rings: in "
        "small-molecule crystal structures bidentate Ca2+ carboxylates have "
        "Ca-O-C of about 90 deg and monodentate ones 110-170 deg (Einspahr & "
        "Bugg, quoted by Grabarek); in proteins the angle is 93.6 ± 11.3 deg "
        "(non-EF-hand) or 92.9 ± 6.8 deg (EF-hand sites) for bidentate and "
        "140.4 ± 15.2 or 136.7 ± 16.0 deg for monodentate side-chain "
        "carboxylates (Kirberger et al. 2008, quoted in their 2010 review). "
        "For the carboxylate geometry "
        f"of Asp/Glu (C-O {_C_O:.2f} A, O-C-O {_O_C_O:.0f} deg) and the longer "
        f"M-O contact at the limit of D2 (d_ref + {DEFAULT_TOLERANCE:.2f} A) "
        f"the angle at the more distant O is {_CHELATE[0]:.0f} deg or more for "
        "the metals of the reference-distance table (Zn, Cu: "
        f"{_CHELATE[1]:.2f} and {_CHELATE[1] + DEFAULT_TOLERANCE:.2f} A). An "
        "atom two bonds away from the metal in a five-membered chelate ring, "
        "such as the N of an O,O-chelating hydroxamate, has an X-D-M angle of "
        "about 36 deg (regular pentagon). No threshold has been published; "
        f"we chose {DEFAULT_MIN_ANGLE:.0f} deg to lie below the angles of "
        "genuine contacts (more than two standard deviations below the mean "
        "of bidentate Ca2+ carboxylates in proteins and "
        f"{_CHELATE[0] - DEFAULT_MIN_ANGLE:.0f} deg below the most asymmetric "
        "chelate that D2 accepts) and far above those of atoms that lie "
        "between the bonds. A contact rejected near the threshold is "
        "typically the more distant O of a strongly asymmetric bidentate "
        "carboxylate, whose group is deprotonated through the other O anyway "
        "(P3). The lone pair of an imidazole nitrogen lies in the ring plane; "
        "a cation over the ring face is a cation-pi contact, not "
        f"coordination. Beyond {RING_MAX_OUT_OF_PLANE_ANGLE:.0f} deg the metal "
        "is closer to the ring normal than to the plane.",
        ("chakrabarti1990a", "chakrabarti1990b", "grabarek2011", "einspahr1981",
         "kirberger2010", "kirberger2008", "harding1999", "engh1991"), "derived"),
    Rule(
        "D4", "D", "Metals inside multi-atom components",
        "Metal belonging to a multi-atom component (heme, Fe-S cluster, "
        "chlorophyll, cobalamin, ...).",
        "Bonds and charges inside the component are taken from the CCD and "
        "not re-evaluated; contacts to atoms of other components are treated "
        "by the rules below.",
        "The CCD already describes e.g. the porphyrin nitrogens of heme as "
        "metal-bound atoms without hydrogen.",
        ("westbrook2015",), "tool"),
    Rule(
        "D5", "D", "Reference distances for other pairs",
        "Metal-donor pair without a value of Harding (2006) or Zheng et al. "
        "(2017).",
        "O donors of hard ions: d_ref = d_ref(P, donor) + r(M) - r(P) with the "
        "effective ionic radii (coordination number 6) of Shannon (1976) and "
        "the proxy P = Na for Li, K for Rb and Cs, and Ca for Sr, Ba, Sc, Y "
        "and the lanthanides. All other pairs: r(M) + r(D), single-bond "
        "covalent radii of Cordero et al. (2008), high-spin for Mn, Fe, Co.",
        "The bonds of hard ions to O are essentially ionic, so ionic radii "
        "scale them better than covalent radii (Gd-O: 2.33 A from the Ca "
        "proxy, 2.62 A from covalent radii); the proxy carries the "
        "protein-specific target distance.",
        ("shannon1976", "harding2006", "cordero2008"), "derived"),
    Rule(
        "D6", "D", "Low-occupancy ions",
        f"Metal atom with an input occupancy below {MIN_METAL_OCCUPANCY:.2f}.",
        "Not a metal centre: no contacts are evaluated for it and no other rule "
        "(P, W, L, H) uses it. It keeps its formal charge, stays in the result "
        "and is reported in a warning.",
        "An ion modelled at a small fraction of the unit cells is absent from "
        "most of them, so it cannot decide the charges of the groups around it "
        "(e.g. Cu404 at 0.10 and Na405 at 0.16 in 6L46 would make a water a "
        "bridging hydroxide). The threshold lies below the partial K+ sites of "
        "the KcsA selectivity filter (1K4C, 0.25), which are real metal sites. "
        "Alternative conformers of ions are resolved before, by the altloc step "
        "of the workflow (highest occupancy).",
        (), "derived"),
    Rule(
        "D7", "D", "Crystal symmetry",
        "Crystal structure: the input has a unit cell (CRYST1, _cell; not the "
        "1 x 1 x 1 A cell of NMR and electron-microscopy models) and a space "
        "group.",
        "Contacts (D2, D3, D5) are also searched between the atoms of the model "
        "and the symmetry copies of the metals: the images of every metal under "
        "all space-group operations combined with the lattice translations "
        "that bring them near the model. A donor of the model bound to a copy "
        "of a metal is treated by the rules P, W, L and H like any other donor; "
        "a donor of a symmetry copy bound to a metal of the model is the same "
        "pair seen from the other side, so the donor of the model is changed. "
        "An image closer than "
        f"{SYMMETRY_SAME_ION_DISTANCE:.1f} A to a metal atom of the model is "
        "that ion itself (special position) or an alternative position of it "
        "and is not used. Side-chain flips (P10) are detected within the model "
        "only.",
        "The model of a crystal structure is one asymmetric unit; metals at "
        "crystal contacts or on symmetry axes are coordinated partly by atoms "
        "of the neighbouring copies (6D54: water DOD236 2.14 A from the Mg of a "
        "symmetry copy; 6L46: Glu53 of a symmetry copy 1.96 A from Cu403, His294 "
        "NE2 of the neighbouring subunit of the trimer 1.96 A from Cu402). "
        "The operations and the cell are applied with GEMMI.",
        ("wojdyr2022",), "derived"),
    # ------------------------------------------------------------------ P ---
    Rule(
        "P1", "P", "Cysteine thiolate",
        "Cys SG coordinates any metal.",
        "SG formal charge -1 (thiolate); no hydrogen. If all bound metals are "
        "s-block ions the thiol is kept and a warning is issued. A Zn-S "
        f"distance exceeding d_ref by {ZN_THIOL_MARKER:.1f} A or more is "
        "flagged as a possible thiol.",
        "Metal-bound cysteines are modelled as thiolates for Zn (ZAFF), Fe "
        "(rubredoxin, Fe-S clusters) and Cu sites; Mg2+ does not induce "
        "cysteine deprotonation. The protein charge step never charges Cys. "
        "Known exception: in Cys4 and Cys3His zinc sites lacking compensating "
        "positive groups one Cys may remain a thiol; protonation lengthens "
        "the Zn-S bond by 0.3-0.4 A, which is the marker used for the "
        "warning.",
        ("holm1996", "peters2010", "labute2009", "beinert1997", "dudev2002",
         "simonson2002")),
    Rule(
        "P2", "P", "Histidine",
        "A ring nitrogen (ND1 or NE2) of His coordinates a metal.",
        "A coordinating ring N carries no hydrogen. If one N coordinates, the "
        "other ring N is protonated: neutral HID if NE2 binds, neutral HIE if "
        "ND1 binds; the doubly protonated HIP state is excluded. If both N "
        "coordinate (different) metals that are both d/p-block ions, the "
        "ring is an imidazolate (-1, no hydrogen on either N); otherwise the "
        "contact to the d/p-block ion or, without one, the tighter contact "
        "(distance minus d_ref) is treated as the coordinating one and a "
        "warning is issued. The states are encoded in the formal charges for the bond "
        "orders of the structure: each ring N gets charge = H + sum of bond "
        "orders - 3. With the CCD Kekule structure (ND1=CE1) this gives HIE = "
        "ND1 0 / NE2 0, HID = ND1 +1 / NE2 -1 (the convention of the protein "
        "charge step, which the hydrogen step of the workflow turns into the "
        "hydrogen on ND1) and the imidazolate ND1 0 / NE2 -1. A ring N with a "
        "heavy-atom substituent outside the ring (e.g. a His-Tyr crosslink) "
        "gets no hydrogen; then neither ring N carries H.",
        "The metal occupies the lone pair of a pyridine-type nitrogen, so "
        "this N cannot carry a hydrogen: ZAFF names Zn-bound His after the "
        "protonated N, Protoss penalises hydrogen-metal contacts. With "
        "one N coordinating the other keeps its hydrogen: the pyrrole-type "
        "N-H of an imidazole bound to Zn(II) ionises with pKa about 13 (14.2 "
        "in free imidazole). With both N "
        "coordinating no N-H remains, as in the His that bridges Cu(II) and "
        "Zn(II) in Cu,Zn superoxide dismutase; the bridge is broken for Cu(I), "
        "which the distance criterion (D2) recognises. An imidazolate bridge "
        "to an s-block or f-block ion is not documented, so such a second "
        "contact does not remove the hydrogen of the other N (flagged). The "
        "pKa predictor of the protein charge step does not see the metal.",
        ("holm1996", "peters2010", "labute2009", "bietz2014", "martin1974",
         "richardson1975", "hart1999")),
    Rule(
        "P3", "P", "Carboxylates",
        "Any oxygen of Asp, Glu or of the C-terminal carboxyl group "
        "coordinates a metal.",
        "The carboxyl group is deprotonated (formal charge -1 on the oxygen "
        "that carried the H) regardless of pH and of the input charges. A "
        "charge on an oxygen that is doubly bonded in the bond list is moved "
        "to a singly bonded oxygen of the group (flagged).",
        "Metal binding stabilises the carboxylate; mono- and bidentate "
        "carboxylates are the most common protein ligands of Mg, Ca and Mn.",
        ("dudev2003", "harding2004", "labute2009")),
    Rule(
        "P4", "P", "Tyrosinate",
        "Tyr OH coordinates a metal.",
        "Phenolate (-1) if the estimated pKa of the bound phenol, "
        f"{_ESTIMATE} with pKa(Tyr) = {GROUP_PKA['tyrosine'][0]:.1f} and "
        f"pKw = {PKW:.1f}, is below the pH, for the most acidifying "
        f"coordinated metal ({_FALLBACK}); otherwise phenol. At pH 7 this "
        "gives phenolate for all d/p-block ions and lanthanides and phenol "
        "for s-block ions. A phenolate is flagged unless a coordinated metal "
        "is Fe(III) or Fe of unknown oxidation state (e.g. heme), where only "
        "the tyrosinate is documented; at Cu(II), where both states are "
        "documented, it is flagged with the Cu-O distance. A phenolate already "
        "present in the input charges is kept: binding to a metal can only "
        "lower the pKa.",
        "Metal-bound water is the reference acid: a metal is assumed to lower "
        "the pKa of a bound phenol by as much as that of water (pKw -> pKa1). "
        "On one Fe(III) complex a bound phenol (pKa 1.7) is 4.6 units more "
        "acidic than a bound alcohol (6.3), close to the difference of 4 "
        "between this estimate and that of P5. Tyrosinates are documented at "
        "Fe(III) (transferrins, catechol dioxygenases), at the heme iron of "
        "catalases and at Cu(II) (galactose oxidase); for tyrosines bound to "
        "other metals no measured state is available, so these are flagged. "
        "At Cu(II) a protonated tyrosine is documented too: the axial Tyr168 of "
        "a lytic polysaccharide monooxygenase (Cu-O 2.68 A) carries a deuterium "
        "on its hydroxyl in the neutron structure (PDB 5TKI), so a tyrosinate "
        "at Cu(II) is assigned and flagged for review.",
        ("holm1996", "anderson1987", "zamocky2008", "whittaker1993", "odell2017",
         "kras2024", "brown2016", "lide2003"), "derived"),
    Rule(
        "P5", "P", "Serine/threonine hydroxyl",
        "Ser OG or Thr OG1 coordinates a metal.",
        "Alkoxide (-1) if the pKa of the bound hydroxyl, taken equal to pKa1 "
        f"of the most acidifying coordinated metal ({_FALLBACK}), is below "
        "the pH (at pH 7: Fe3+, Ga3+, Hg2+, Cr3+, Al3+, Mn3+, Co3+). "
        "Otherwise the hydroxyl stays protonated and its H is oriented away "
        "from the metal (H1); d/p-block cases are flagged. A hydroxyl bridging "
        "two metals is treated alike; its hydrogen cannot avoid both metals "
        "and is reported by H2. An alkoxide in the input charges is kept.",
        "A metal-bound alcohol is about as acidic as water bound to the same "
        "metal: in Zn(II) complexes of a macrocyclic triamine the alcohol "
        "pendant has pKa 7.4 and the bound water 7.30, and the similarity holds "
        "for other model complexes. The aqua-ion pKa1 stands for the bound "
        "water, as in W1. The estimate of P4 would make the alcohol (pKa "
        f"{GROUP_PKA['alcohol'][0]:.1f}) {GROUP_PKA['alcohol'][0] - PKW:.1f} units "
        "less acidic than the bound water, which the measurements contradict. "
        "The hydroxyl is kept for the biologically common divalent ions, so "
        "catalytic alkoxides, such as Ser102 of alkaline phosphatase bound to "
        "Zn(II), are not recognised and are flagged; no criterion distinguishes "
        "a bridging alkoxide from a bridging hydroxyl.",
        ("kimura1990", "kimura1991", "kimura1994", "diezcastellnou2019", "ballinger1960",
         "brown2016", "coleman1992", "kim1991"), "derived"),
    Rule(
        "P6", "P", "Deprotonated backbone amide",
        "Backbone N of a peptide bond (not the N-terminus, not Pro) "
        "coordinates Cu(II), Ni, Pd, Pt, Fe(III) or Co(III).",
        "N formal charge -1 (amidate); no hydrogen. If the amidate is decided "
        "by Fe(III) or Co(III) only, a warning is issued. A backbone N in "
        "contact with any other metal keeps its hydrogen and is flagged (P11). "
        "An amidate in the input charges is kept.",
        "Cu(II), Ni(II) and Pd(II) deprotonate and bind peptide nitrogens "
        "(ATCUN motif, Ni superoxide dismutase). Fe(III) and Co(III) form "
        "stable complexes with deprotonated carboxamide nitrogens (tetraamido "
        "macrocycles, models of nitrile hydratase); in proteins such ligation "
        "is rare and documented only for the Fe(III) and Co(III) centres of "
        "nitrile hydratases and thiocyanate hydrolase, which bind two backbone "
        "amide nitrogens, hence the warning. For other metals an apparent "
        "backbone-N contact more likely indicates a modelling error.",
        ("sigel1982", "harford1997", "barondeau2004", "wuerges2004",
         "pal2023", "harrop2004", "kovacs2004", "huang1997", "miyanaga2001",
         "arakawa2007")),
    Rule(
        "P7", "P", "N-terminal amine",
        "Alpha-amino nitrogen of a chain N-terminus coordinates a metal.",
        "Formal charge 0 (neutral -NH2, two hydrogens). If only s-block "
        "metals are in contact, the charge of the earlier steps is kept and a "
        "warning is issued.",
        "Binding of a metal to the N-terminal amine requires its deprotonation: "
        "the metal competes with the amine proton, so only the neutral amine "
        "coordinates. The N-terminal amine is the anchor of the ATCUN motif and "
        "of the Ni-SOD hook. The documented cases are transition-metal ions; "
        "the weakly Lewis-acidic s-block ions (D1) are not known to displace "
        "the proton of an ammonium group, so a contact within the distance "
        "limit is flagged instead, as for thiols (P1).",
        ("gonzalez2018", "sigel1982", "harford1997", "wuerges2004", "barondeau2004")),
    Rule(
        "P8", "P", "Lysine amine",
        "Lys NZ coordinates a metal.",
        "Formal charge 0 (neutral -NH2). If only s-block metals are in "
        "contact, the charge of the earlier steps is kept and a warning is "
        "issued.",
        "Lys binds a metal in its deprotonated (neutral) form: the Lys ligands "
        "of the heme iron of cytochrome c in its alkaline forms bind only after "
        "deprotonation, protonated lysines do not ligate the iron. For s-block "
        "ions see P7.",
        ("amacher2015", "weinkam2008")),
    Rule(
        "P9", "P", "Donors without exchangeable hydrogen",
        "Backbone carbonyl O, Asn OD1, Gln OE1 or Met SD coordinates a metal.",
        "No change.",
        "These atoms carry no hydrogen in any relevant protonation state.",
        ("harding2004",)),
    Rule(
        "P10", "P", "Flipped amide or imidazole",
        "A metal (Asn/Gln: any metal; His: d/p-block ions only) is closer to "
        "Asn ND2/Gln NE2 than to OD1/OE1, or to His CD2/CE1 than to ND1/NE2, "
        f"by at least {FLIP_MARGIN:.1f} A and within coordination distance; for "
        f"Asn/Gln the angle C-X-M is >= {FLIP_MIN_ANGLE:.0f} deg, for His the "
        f"metal lies within {FLIP_MAX_PLANE_DISTANCE:.1f} A of the ring plane.",
        "The side chain is flipped by 180 deg before the charges are "
        "assigned: the atoms of each pair (OD1/ND2, OE1/NE2; ND1/CD2 and "
        "NE2/CE1) exchange their coordinates, so the heavy-atom positions of "
        "the model stay where they are and only the assignment of N, O or C "
        "to them changes. B-factor, occupancy and anisotropic displacement "
        "parameters stay with the position; _struct_conn rows that refer to "
        "these atoms are changed accordingly. Every flip is logged as a "
        "warning. Neutron structures are not flipped (warning only).",
        "N/O and N/C differ by one electron and are indistinguishable by "
        "X-ray at typical resolution; the amide orientation is a modelling "
        "choice, wrong for about 20% of the Asn/Gln side chains in the PDB, "
        "and is corrected by keeping the heavy atoms in place (Reduce, "
        "NQ-Flipper). The criterion used here, the distances to a metal with "
        "its thresholds, is a decision of this implementation: a metal must "
        "bind the O of an amide and an imidazole N in the ring plane; the "
        "angle and plane conditions exclude cation-pi contacts. Neutron "
        "scattering lengths of N, O and C differ strongly, so there the "
        "assignment is experimental. Other side chains are never flipped by "
        "the workflow.",
        ("word1999", "weichenberger2006", "sears1992"), "derived"),
    Rule(
        "P11", "P", "Implausible donor",
        "Arg N, Trp NE1 or another N-H donor without a lone pair coordinates "
        "a metal, or a backbone N-H is in contact with a metal not covered by "
        "P6 (s-block, lanthanides, most d/p-block ions).",
        "No change; a warning is issued.",
        "Such contacts indicate a modelling error or a misassigned metal.",
        (), "derived"),
    Rule(
        "P12", "P", "Covalently anchored donors",
        "A donor of a canonical amino acid belongs to a group covalently "
        "bound to a hetero residue (ligand, cofactor, inhibitor): the bound "
        "atom, the other oxygen of its carboxyl group or the other N of its "
        "imidazole ring (covalent-anchor rules D1 and M1, "
        "docs/covalent_rules).",
        "The charge set by the covalent-anchor step, which runs before the "
        "metal-site rules, is kept and the contact is only recorded. A "
        "probable side-chain flip (P10) of a covalently bound residue is "
        "reported but not applied.",
        "The covalent bond fixes the hydrogens of the group (a thioether S, "
        "an esterified carboxyl, an N-alkylated imidazole carry no H on the "
        "bound atom) and the position of the side chain; P1-P11 assume a free "
        "donor group and would, e.g., turn a thioether into a thiolate or put "
        "an H on an alkylated ring N.",
        (), "derived"),
    # ------------------------------------------------------------------ W ---
    Rule(
        "W1", "W", "Terminal water",
        "Water O coordinates free metal ion(s) (single-atom components), but "
        "not two or more free d/p-block ions (W2).",
        "Hydroxide (formal charge -1, one H) if the lowest pKa1 of the "
        "coordinated free ions with a tabulated value (Table pKa) is below "
        "the pH; otherwise water (two H). Water with a warning if no value "
        "is tabulated (e.g. unknown oxidation state).",
        "The acidity of metal-bound water scales with the Lewis acidity of the "
        "metal; e.g. Fe(III) (pKa1 2.2) carries hydroxide, Mg(II) (11.7) and "
        "Zn(II) (8.9) carry water at pH 7. Protein ligands shift these values, "
        "so the rule is a first approximation: the Zn-bound water of human "
        "carbonic anhydrase II has pKa 6.8, and ZAFF parameterises this site "
        "in both states.",
        ("brown2016", "nectar2024", "baes1976", "christianson1999",
         "krishnamurthy2008", "peters2010"),
        "derived"),
    Rule(
        "W2", "W", "Bridging water",
        "Water O coordinates two or more free d/p-block metal ions (D2).",
        "Hydroxide (mu-hydroxo; formal charge -1, one H).",
        "The metal-activated solvent molecule that bridges the two Mn(II) ions "
        "of arginase is a hydroxide, and spectroscopic and crystallographic data "
        "favour a bridging hydroxide in purple acid phosphatases and protein "
        "phosphatases; the asymmetric bridge of B1 metallo-beta-lactamases, "
        "with one short (1.9-2.0 A) and one long (2.5-3.0 A) Zn-O distance, is "
        "described as a hydroxide too. Bridging water molecules are proposed for "
        "some binuclear enzymes and the protonation state of a bridging solvent "
        "is not always certain, so the rule is a first approximation.",
        ("kanyo1996", "christianson1999", "wilcox1996", "mitic2006", "meini2015"),
        "derived"),
    Rule(
        "W3", "W", "Water on cofactor metals",
        "Water O coordinates only metals that belong to multi-atom components "
        "(e.g. heme iron).",
        "Water (no change); flagged for review.",
        "Aqua-ion pKa values are not transferable to metals in macrocycles. "
        "Water is the main form at neutral pH for the cofactors with a "
        "measured value: the water on the ferric heme iron has pKa 8.9-9.0 in "
        "sperm-whale and horse myoglobin and 8.0 in haemoglobin (acid-alkaline "
        "transition), aquacobalamin 7.8. Exceptions exist (Lucina pectinata "
        "haemoglobins 5.9-6.8, Aplysia myoglobin 7.5) and other oxidation "
        "states (ferryl heme) are not covered, hence the flag.",
        ("sanna2005", "frankenfield2021", "derevenkov2022"), "derived"),
    # ------------------------------------------------------------------ L ---
    Rule(
        "L1", "L", "Carboxylic and carbamic acids",
        "Any O of a -C(=O)OH group (incl. carbamylated Lys, KCX) coordinates a "
        "metal.",
        "Carboxylate: -1 on the O that carries H in the input; a charge on "
        "the doubly bonded O is moved as in P3.",
        "As P3; carbamylated lysine bridges the Ni ions of urease.",
        ("jabri1995", "jacobsen2007", "labute2009")),
    Rule(
        "L2", "L", "Phosphate, phosphonate, sulfate, sulfonate",
        "Any O of a P-, As-, S- or Se-centred oxo-acid group coordinates a "
        "metal.",
        "The group loses the H of a coordinated O-H or, if no coordinated O "
        "carries one, of its O-H oxygen closest to the metal(s), "
        f"provided the estimated pKa of this dissociation, {_ESTIMATE} for "
        "the most acidifying coordinated metal (fallbacks as in P4), is "
        "below the pH. pKa(XH) is that of the free acid for a group whose "
        "terminal oxygens already carry n negative charges: phosphoric acid "
        f"{_PKA_P} for P (n = 0, 1, 2; also phosphate esters and "
        f"phosphonates), arsenic acid {_PKA_AS} for As, "
        f"{OXOACID_PKA['S'][0][1]:.2f} and {OXOACID_PKA['SE'][0][1]:.1f} for the "
        "second dissociation of sulfuric and selenic acid (the first is that "
        "of a strong acid and always complete). Charges on doubly bonded O "
        "are moved as in P3.",
        "Metal-coordinated phosphate oxygens (e.g. of Mg-ATP) are "
        "deprotonated at physiological pH: the first and the second "
        "dissociation of a phosphate group are complete at pH 7 with Mg2+, "
        "Ca2+ and all d/p-block ions. The third dissociation of "
        "orthophosphate (pKa 12.3) is not: bound to Mg2+, Ca2+, Mn2+ or Zn2+ "
        "hydrogen phosphate keeps its hydrogen, bound to Fe3+ or Al3+ it "
        "loses it. The estimate is that of P4, with bound water as the "
        "reference acid.",
        ("sigel2005", "brown2016", "lide2003"), "derived"),
    Rule(
        "L3", "L", "Hydroxamic acid",
        "O of a C(=O)-N-OH group coordinates a metal.",
        "Hydroxamate: -1 on the N-O oxygen. The N-H is retained. Flagged for "
        "review if a coordinated metal is Zn.",
        "Hydroxamates are described as O,O-chelating anions in inhibitor "
        "complexes of zinc enzymes. Their state is disputed for zinc, "
        "though: calorimetry finds a release of 0.7 protons when SAHA binds "
        "histone deacetylase 8 but none for other hydroxamic acids, and "
        "binding of the protonated acid to stromelysin-1; QM/MM calculations "
        "of histone deacetylase 8 give the neutral acid or the anion "
        "depending on the model. The anion is kept and flagged.",
        ("jacobsen2007", "singh2014", "parker1999", "wu2011", "chen2014")),
    Rule(
        "L4", "L", "Thiol, selenol",
        "S-H or Se-H of a ligand or modified residue (e.g. selenocysteine) "
        "coordinates a metal.",
        "Thiolate/selenolate (-1); kept with a warning if only s-block ions "
        "are bound.",
        "As P1.",
        ("jacobsen2007", "holm1996", "dudev2002")),
    Rule(
        "L5", "L", "Sulfonamide",
        "N-H nitrogen bound to a sulfonyl S coordinates a metal.",
        "Sulfonamide anion (-1, one H fewer) if the estimated pKa "
        f"{_ESTIMATE} with pKa(sulfonamide) = "
        f"{GROUP_PKA['sulfonamide'][0]:.1f} is below the pH (as P4); "
        "otherwise unchanged. An anion is flagged unless a coordinated metal "
        "is Zn(II). An anion in the input charges is kept.",
        "Aryl sulfonamides bind the zinc of carbonic anhydrase as R-SO2NH(-); "
        "the estimate gives the anion for Zn(II). Sulfonamide anions bound to "
        "other metals are not documented in proteins.",
        ("krishnamurthy2008", "brown2016"), "derived"),
    Rule(
        "L6", "L", "Phenol / enol",
        "O-H oxygen bound to an aromatic or C=C/C=N carbon coordinates a "
        "metal.",
        f"As P4 with pKa(phenol) = {GROUP_PKA['phenol'][0]:.1f}: phenolate "
        "(-1) if the estimated pKa is below the pH, flagged as in P4.",
        "As P4 (also catecholates).",
        ("holm1996", "anderson1987", "kras2024", "lide2003"), "derived"),
    Rule(
        "L7", "L", "Alcohol",
        "O-H oxygen bound to a saturated carbon coordinates a metal.",
        "As P5: alkoxide (-1) if pKa1 of the most acidifying coordinated "
        "metal is below the pH; otherwise unchanged and the H is oriented away "
        "from the metal (H1).",
        "As P5.",
        ("kimura1994", "diezcastellnou2019", "brown2016"), "derived"),
    Rule(
        "L8", "L", "Ammonium",
        "Positively charged sp3 nitrogen coordinates a metal.",
        "Neutral amine (charge 0). If only s-block metals are in contact, "
        "the charge of the earlier steps is kept and a warning is issued.",
        "As P7 and P8: protonated amines cannot coordinate metal ions, e.g. in "
        "Cu(II) complexes of polyamine macrocycles the protonated amines stay "
        "unbound.",
        ("bonastre2026", "gonzalez2018")),
    Rule(
        "L9", "L", "Amide N-H",
        "N-H nitrogen adjacent to C=O (not a hydroxamate) coordinates Cu(II), "
        "Ni, Pd, Pt, Fe(III) or Co(III).",
        "Amidate (-1, one H fewer), flagged as in P6 if decided by Fe(III) or "
        "Co(III) only; an amidate in the input charges is kept. Other metals: "
        "unchanged, flagged (L10).",
        "As P6.",
        ("sigel1982", "pal2023", "harrop2004")),
    Rule(
        "L10", "L", "Other N-H donors",
        "Any other hydrogen-bearing N (imine, guanidine, fused or ambiguous "
        "heteroaromatic N-H, amide N-H on other metals, ...) coordinates a "
        "metal.",
        "No change; a warning is issued (a tautomer change may be required).",
        "Not decidable from the topology alone.",
        (), "derived"),
    Rule(
        "L11", "L", "Donors without exchangeable hydrogen",
        "Carbonyl, ether, ester, nitro, P=O, pyridine-type N, thioether, "
        "ionic O/S or the radical centre of a radical (e.g. the N of nitric "
        "oxide) of a ligand coordinates a metal; also a single-atom O, S or Se "
        "ligand (a component of one non-hydrogen atom without covalent bonds, "
        "e.g. O, OH, H2S).",
        "No change. A single-atom O, S or Se ligand without a formal charge is "
        "flagged: no rule decides its protonation state.",
        "No hydrogen can be removed; recorded for completeness of the audit "
        "trail. A single O or S atom at a metal stands for an oxo, hydroxo or "
        "aqua ligand, or for a sulfido or hydrosulfido ligand, and the "
        "component does not tell which: the ordered bridging oxygen of the "
        "dimanganese site of Mn catalase, deposited as the component O, "
        "carries no hydrogen in the neutron structure, and hydrogen sulfide "
        "binds to the zinc of carbonic anhydrase II as HS-. Such a ligand "
        "keeps the charge of the earlier steps; with charge 0 the hydrogen "
        "step completes a single O as a water molecule and adds no hydrogen "
        "to a single S or Se. The radical centre of an odd-electron component carries no "
        "hydrogen, also when it binds a metal: the axial NO of ferrous "
        "nitrosyl heme proteins keeps its unpaired electron, and no "
        "description of a metal-NO unit puts a hydrogen on the N; the "
        "hydrogen step gives it none either (services/radicals.py).",
        ("desimone2024", "yamada2019", "mangani1992"), "derived"),
    Rule(
        "L12", "L", "Heteroaromatic N-H",
        "N-H of a non-fused five-membered heteroaromatic ring with another "
        "ring N (imidazole, pyrazole, triazole, tetrazole), or a cationic N-H "
        "of a non-fused six-membered aromatic ring, coordinates a metal; also "
        "a ring N without hydrogen of an imidazole or pyrazole ring that the "
        "earlier steps left without any N-H (azolate), or whose other ring N "
        "is in contact with a metal as well.",
        "The coordinating N loses its hydrogen. Imidazole and pyrazole rings "
        "(two ring N) are treated as histidine in P2: with one N coordinating, "
        "the other ring N carries the H, also when the earlier steps had "
        "removed it; with both N binding d/p-block ions the ring is an azolate "
        "(no hydrogen on either N); with two contacts otherwise the contact "
        "to the d/p-block ion or, without one, the tighter contact is treated "
        "as the coordinating one (flagged). Both charges follow from the bond "
        "orders as in P2 (charge = H + sum of bond orders - 3): 0/0 if the "
        "coordinating N is doubly bonded in the Kekule structure of the "
        "component, otherwise -1 on the coordinating N and +1 on the other N. "
        "Rings with three or four N: the hydrogen stays on the one other ring "
        "N that is protonated; without such an N the tautomer is not decided "
        "(L10). A substituted ring N never receives a hydrogen. Six-membered "
        "rings: charge 0.",
        "As P2 for histidine: the metal occupies the lone pair of a "
        "pyridine-type N, and the N-H of the other ring N of a metal-bound "
        "imidazole does not ionise (pKa about 13 at Zn(II), 14.2 in free "
        "imidazole), so an azolate assigned by the earlier steps is kept only "
        "where it bridges two metals. Imidazole, a common crystallisation "
        "additive, is deposited in the CCD as the imidazolium cation (IMD). "
        "The workflow takes the bond orders from the CCD, identical for all "
        "copies of a component (also in _chem_comp_bond), so the tautomer of "
        "one copy can only be expressed by the charges.",
        ("holm1996", "martin1974", "westbrook2015"), "derived"),
    # ------------------------------------------------------------------ H ---
    Rule(
        "H1", "H", "Hydrogens at metal-bound donors",
        "Hydrogens of metal-bound water, hydroxide, rotatable O-H, S-H, "
        "N-H2 groups and secondary amines (sp3 N-H with two heavy "
        "neighbours), after the hydrogen step of the workflow has added all "
        "hydrogens (and taken the water hydrogens from MoleculeKit).",
        "Orientation chosen by exhaustive search minimising Coulomb + "
        f"repulsion energy subject to M-D-H >= {DEFAULT_MIN_H_ANGLE:.0f} deg "
        "for every coordinated metal; if no orientation reaches this, the one "
        "maximising the smallest M-D-H angle is used and the donor is "
        "reported. The candidates are all orientations of a water molecule "
        "or hydroxide ion, the rotations about the X-D bond of a donor with "
        "one heavy neighbour and, for a secondary amine, the position of its "
        "hydrogen and the mirror image in the plane of the N and its two "
        "neighbours (inversion at N). Partial charges: PEOE "
        "(Gasteiger-Marsili), metals represented by their formal charge.",
        "Hydride places hydrogens from fragments and does not rotate water "
        "molecules, and the water hydrogens taken from MoleculeKit are not "
        "oriented with respect to the metal, so a hydrogen may point at it. "
        "The hydrogen and the lone pair of a secondary amine are mirror "
        "images in the plane of the N and its neighbours; the fragment does "
        "not tell which of the two positions the metal occupies. "
        "PEOE has no parameters for metals; Protonate3D and non-bonded "
        "force-field models represent the ion by a point charge equal to its "
        f"formal charge. The target of {DEFAULT_MIN_H_ANGLE:.0f} deg keeps a "
        f"margin above the limit of {H_POINTING_MAX_ANGLE:.0f} deg used by H2.",
        ("kunzmann2022", "labute2009", "li2013", "gasteiger1980"), "derived"),
    Rule(
        "H2", "H", "Validation",
        "Every accepted metal-donor contact after H1.",
        "A warning is issued for every hydrogen on the donor with M-D-H < "
        f"{H_POINTING_MAX_ANGLE:.0f} deg.",
        "A hydrogen must not occupy the lone pair used for coordination. It "
        "remains on donors whose hydrogen cannot rotate (planar N-H, flagged "
        "by P10, P11 or L10) or cannot avoid all bound metals, e.g. a "
        "hydroxyl bridging two metals.",
        (), "derived"),
    Rule(
        "H3", "H", "Fragments for metal-induced protonation states",
        "Hydride's fragment library lacks the fragment of an atom whose "
        "charge was set by a rule (charge source 'Empirical rule'), e.g. a "
        "sulfonamide anion.",
        "A fragment is derived from the CCD definition of the same component "
        "with the hydrogen(s) removed and the charge set; it is added only "
        "for keys missing from the library. Missing fragments of atoms that "
        "must carry no hydrogen (metals, amidate N) are benign.",
        "Without the fragment Hydride would place no hydrogen at all.",
        ("kunzmann2022", "westbrook2015"), "derived"),
]

RULES: dict[str, Rule] = {rule.id: rule for rule in _RULE_LIST}
if len(RULES) != len(_RULE_LIST):
    raise RuntimeError("Duplicate rule identifiers")

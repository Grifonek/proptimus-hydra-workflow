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
    DEFAULT_MIN_ANGLE,
    DEFAULT_MIN_H_ANGLE,
    DEFAULT_TOLERANCE,
    FALLBACK_PKA1,
    GROUP_PKA,
    MIN_METAL_OCCUPANCY,
    PKW,
    SYMMETRY_SAME_ION_DISTANCE,
    ZN_THIOL_MARKER,
    MetalClass,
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
        "tabulated pKa1 (P5, P6, L5-L7). The oxidation state of a single-atom "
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
        "distance + 0.75 A and validated this for structures at a resolution "
        "of 2.5 A or better (no wrong decisions below 1.8 A). The target "
        "distances (Harding 2001, revised 2006) are weighted means of "
        "small-molecule (CSD) and high-resolution protein observations.",
        ("harding2004", "harding2001", "harding2006", "zheng2017")),
    Rule(
        "D3", "D", "Direction criterion",
        "Contact accepted by D2 where the donor has covalently bound heavy "
        "atoms X.",
        f"Reject the contact if any angle X-D-M is smaller than "
        f"{DEFAULT_MIN_ANGLE:.0f} deg (the metal must face a lone pair, not lie "
        "between the donor's bonds).",
        "Inter-bond angles at the donor atom are well defined in "
        "small-molecule complexes (Harding 1999). In the X-ray and neutron "
        "structures examined the accepted contacts have X-D-M >= 75 deg "
        "(bidentate carboxylates and phosphates; 76 deg within the current "
        "validation sets, Glu53 OE1 of a symmetry copy at Cu403 of 6L46, D7; "
        "81 deg without the symmetry contacts), the rejected ones <= 70 deg, "
        "e.g. the hydroxamate N of SAHA 2.5 A from the zinc (50 deg); the "
        "threshold has a margin of only 1 deg on the accepted side.",
        ("harding1999",), "derived"),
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
        "and is not used. Side-chain flips (P11) are detected within the model "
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
        "P2", "P", "Histidine tautomer",
        "Exactly one ring nitrogen (ND1 or NE2) of His coordinates a metal.",
        "The coordinating N carries no hydrogen; the other ring N is "
        "protonated. Neutral HID if NE2 binds, neutral HIE if ND1 binds; the "
        "doubly protonated HIP state is excluded. The tautomer is encoded in "
        "the formal charges for the bond orders of the structure: each ring N "
        "gets charge = H + sum of bond orders - 3. With the CCD Kekule "
        "structure (ND1=CE1) this gives HIE = ND1 0 / NE2 0 and HID = ND1 +1 "
        "/ NE2 -1, the convention of the protein charge step, which the "
        "hydrogen step of the workflow turns into the hydrogen on ND1. A "
        "ring N with a heavy-atom substituent outside the ring (e.g. a "
        "His-Tyr crosslink) gets no hydrogen; then neither ring N carries H.",
        "The metal occupies the lone pair of the pyridine-type nitrogen; "
        "ZAFF names Zn-bound His after the protonated N, Protoss penalises "
        "hydrogen-metal contacts. The pKa predictor of the protein charge "
        "step does not see the metal.",
        ("holm1996", "peters2010", "labute2009", "bietz2014")),
    Rule(
        "P3", "P", "Bridging imidazolate",
        "Both ND1 and NE2 of one His coordinate (different) metals, at least "
        "one of them a d/p-block ion.",
        "Imidazolate: formal charge -1, no hydrogen on either ring N (CCD "
        "bond orders: ND1 0 / NE2 -1). If both metals are s-block/f-block "
        "ions, the tighter contact is treated by P2.",
        "Cu,Zn superoxide dismutase: one His bridges Cu and Zn. The bridge "
        "exists for Cu(II) and is broken for Cu(I); the geometric criterion "
        "(D2) distinguishes the two cases.",
        ("richardson1975", "hart1999", "holm1996")),
    Rule(
        "P4", "P", "Carboxylates",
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
        "P5", "P", "Tyrosinate",
        "Tyr OH coordinates a metal.",
        "Phenolate (-1) if the estimated pKa of the bound phenol, "
        f"{_ESTIMATE} with pKa(Tyr) = {GROUP_PKA['tyrosine'][0]:.1f} and "
        f"pKw = {PKW:.1f}, is below the pH, for the most acidifying "
        f"coordinated metal ({_FALLBACK}); otherwise phenol. At pH 7 this "
        "gives phenolate for all d/p-block ions and lanthanides and phenol "
        "for s-block ions. A phenolate already present in the input charges "
        "is kept: binding to a metal can only lower the pKa.",
        "Metal-bound water is the reference acid: a metal is assumed to lower "
        "the pKa of a bound O-H acid by as much as that of water (pKw -> "
        "pKa1). Tyrosinate ligands are found at Fe(III) (transferrins, "
        "catechol dioxygenases) and Cu (galactose oxidase) sites.",
        ("holm1996", "anderson1987", "brown2016", "lide2003"), "derived"),
    Rule(
        "P6", "P", "Serine/threonine hydroxyl",
        "Ser OG or Thr OG1 coordinates a metal.",
        "Alkoxide (-1) if (a) the estimated pKa "
        f"{_ESTIMATE} with pKa(alcohol) = {GROUP_PKA['alcohol'][0]:.1f} is "
        "below the pH (as P5; at pH 7 Fe3+, Ga3+, Hg2+, Cr3+, Al3+, Mn3+, "
        "Co3+), or (b) C-O-M > 160.5 deg for a d/p-block metal, so that no H "
        "position with M-O-H >= 90 deg exists (tetrahedral C-O-H). Case (b) "
        "is extended to the same residue of other chains bound to the same "
        "metal, so that copies of one site are treated alike. Otherwise the "
        "hydroxyl stays protonated and its H is oriented away from the metal "
        "(H1); d/p-block cases are flagged. An alkoxide in the input charges "
        "is kept.",
        "Same reference-acid argument as P5, which keeps the hydroxyl for the "
        "biologically common divalent ions. Catalytic alkoxides such as "
        "Ser102 of alkaline phosphatase (C-O-Zn 164 deg in one chain of 1ALK) "
        "are recognised by (b). No bridging rule analogous to W2 is applied: "
        "in the neutron structure of xylose isomerase (3KCO) the glucose O2 "
        "bridging two Ni2+ ions carries a D atom.",
        ("ballinger1960", "brown2016", "coleman1992", "kim1991",
         "kovalevsky2010"), "derived"),
    Rule(
        "P7", "P", "Deprotonated backbone amide",
        "Backbone N of a peptide bond (not the N-terminus, not Pro) "
        "coordinates Cu(II), Ni, Pd, Pt, Fe(III) or Co(III).",
        "N formal charge -1 (amidate); no hydrogen. A backbone N in contact "
        "with any other metal keeps its hydrogen and is flagged (P12). An "
        "amidate in the input charges is kept.",
        "Cu(II), Ni(II) and Pd(II) deprotonate and bind peptide nitrogens "
        "(ATCUN motif, Ni superoxide dismutase); the Fe(III) and Co(III) "
        "centres of nitrile hydratases bind two backbone amide nitrogens. For "
        "other metals an apparent backbone-N contact more likely indicates a "
        "modelling error.",
        ("sigel1982", "harford1997", "barondeau2004", "wuerges2004",
         "huang1997", "miyanaga2001")),
    Rule(
        "P8", "P", "N-terminal amine",
        "Alpha-amino nitrogen of a chain N-terminus coordinates a metal.",
        "Formal charge 0 (neutral -NH2, two hydrogens); flagged if only "
        "s-block metals are bound.",
        "Only the neutral amine has a free lone pair; the N-terminal amine is "
        "the anchor of the ATCUN motif and of the Ni-SOD hook.",
        ("sigel1982", "harford1997", "wuerges2004", "barondeau2004")),
    Rule(
        "P9", "P", "Lysine amine",
        "Lys NZ coordinates a metal.",
        "Formal charge 0 (neutral -NH2); flagged if only s-block metals are "
        "bound.",
        "Same lone-pair argument as P8; an ammonium group cannot coordinate.",
        (), "derived"),
    Rule(
        "P10", "P", "Donors without exchangeable hydrogen",
        "Backbone carbonyl O, Asn OD1, Gln OE1 or Met SD coordinates a metal.",
        "No change.",
        "These atoms carry no hydrogen in any relevant protonation state.",
        ("harding2004",)),
    Rule(
        "P11", "P", "Flipped amide or imidazole",
        "A metal (Asn/Gln: any metal; His: d/p-block ions only) is closer to "
        "Asn ND2/Gln NE2 than to OD1/OE1, or to His CD2/CE1 than to ND1/NE2, "
        "by at least 0.5 A and within coordination distance; for Asn/Gln the "
        "angle C-X-M is >= 100 deg, for His the metal lies within 1.0 A of "
        "the ring plane.",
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
        "and is corrected by keeping the heavy atoms in place (Reduce). A "
        "metal must bind the O of an amide and an imidazole N in the ring "
        "plane; the angle and plane conditions exclude cation-pi contacts. "
        "Neutron scattering lengths of N, O and C differ strongly, so there "
        "the assignment is experimental. Other side chains are never flipped "
        "by the workflow.",
        ("word1999", "weichenberger2006", "sears1992"), "tool"),
    Rule(
        "P12", "P", "Implausible donor",
        "Arg N, Trp NE1 or another N-H donor without a lone pair coordinates "
        "a metal, or a backbone N-H is in contact with a metal not covered by "
        "P7 (s-block, lanthanides, most d/p-block ions).",
        "No change; a warning is issued.",
        "Such contacts indicate a modelling error or a misassigned metal.",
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
        "Water O within d_ref + 0.5 A of two or more free d/p-block metal "
        "ions.",
        "Hydroxide (mu-hydroxo; formal charge -1, one H). A water with a "
        "longer second contact is semi-bridging and treated by W1.",
        "The metal-activated solvent molecule that bridges the two Mn(II) ions "
        "of arginase is a hydroxide; bridging hydroxides are common in "
        "binuclear metallohydrolases, although enzymes differ in whether the "
        "nucleophile is terminal or bridging. The 0.5 A limit was introduced "
        "after the neutron comparison for a water of xylose isomerase (3KCO) "
        "that carries two D atoms; its two Ni are now one ion in two "
        "alternative positions. Re-evaluated with 0, 0.25, 0.5 and 0.75 A: "
        "only the waters between the Mn ions of arginase (1RLA, 0.03-0.36 A "
        "above d_ref) depend on it; 0.5 is the smallest value that keeps "
        "their bridging hydroxide in all three subunits.",
        ("kanyo1996", "christianson1999", "wilcox1996", "kovalevsky2010"),
        "derived"),
    Rule(
        "W3", "W", "Water on cofactor metals",
        "Water O coordinates only metals that belong to multi-atom components "
        "(e.g. heme iron).",
        "Water (no change); flagged for review.",
        "Aqua-ion pKa values are not transferable to metals in macrocycles; "
        "the conservative choice is retained.",
        (), "derived"),
    # ------------------------------------------------------------------ L ---
    Rule(
        "L1", "L", "Carboxylic and carbamic acids",
        "Any O of a -C(=O)OH group (incl. carbamylated Lys, KCX) coordinates a "
        "metal.",
        "Carboxylate: -1 on the O that carries H in the input; a charge on "
        "the doubly bonded O is moved as in P4.",
        "As P4; carbamylated lysine bridges the Ni ions of urease.",
        ("jabri1995", "jacobsen2007", "labute2009")),
    Rule(
        "L2", "L", "Phosphate, phosphonate, sulfate, sulfonate",
        "Any O of a P- or S-centred oxo-acid group coordinates a metal.",
        "Every coordinated O-H of the group loses its H. O-H oxygens that "
        "are not bound to a metal keep the state of the earlier steps (curated "
        "table, CCD or Dimorphite-DL at the pH of the run). Charges on doubly "
        "bonded O are moved as in P4.",
        "Metal-coordinated phosphate oxygens (e.g. of Mg-ATP) are "
        "deprotonated at physiological pH.",
        ("sigel2005",)),
    Rule(
        "L3", "L", "Hydroxamic acid",
        "O of a C(=O)-N-OH group coordinates a metal.",
        "Hydroxamate: -1 on the N-O oxygen. The N-H is retained.",
        "Hydroxamates bind zinc as O,O-chelating anions.",
        ("jacobsen2007",)),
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
        f"{GROUP_PKA['sulfonamide'][0]:.1f} is below the pH (as P5); "
        "otherwise unchanged. An anion in the input charges is kept.",
        "Aryl sulfonamides bind the zinc of carbonic anhydrase as R-SO2NH(-).",
        ("krishnamurthy2008", "brown2016"), "derived"),
    Rule(
        "L6", "L", "Phenol / enol",
        "O-H oxygen bound to an aromatic or C=C/C=N carbon coordinates a "
        "metal.",
        f"As P5 with pKa(phenol) = {GROUP_PKA['phenol'][0]:.1f}: phenolate "
        "(-1) if the estimated pKa is below the pH.",
        "As P5 (also catecholates).",
        ("holm1996", "anderson1987", "lide2003"), "derived"),
    Rule(
        "L7", "L", "Alcohol",
        "O-H oxygen bound to a saturated carbon coordinates a metal.",
        "As P6 (estimated pKa, geometry); otherwise unchanged and the H is "
        "oriented away from the metal (H1).",
        "As P6.",
        ("ballinger1960", "brown2016"), "derived"),
    Rule(
        "L8", "L", "Ammonium",
        "Positively charged sp3 nitrogen coordinates a metal.",
        "Neutral amine (charge 0); flagged if only s-block metals are bound.",
        "As P8.",
        (), "derived"),
    Rule(
        "L9", "L", "Amide N-H",
        "N-H nitrogen adjacent to C=O (not a hydroxamate) coordinates Cu(II), "
        "Ni, Pd, Pt, Fe(III) or Co(III).",
        "Amidate (-1, one H fewer); an amidate in the input charges is kept. "
        "Other metals: unchanged, flagged (L10).",
        "As P7.",
        ("sigel1982", "huang1997")),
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
        "Carbonyl, ether, ester, nitro, P=O, pyridine-type N, thioether or "
        "ionic O/S of a ligand coordinates a metal.",
        "No change.",
        "No hydrogen can be removed; recorded for completeness of the audit "
        "trail.",
        (), "derived"),
    Rule(
        "L12", "L", "Heteroaromatic N-H",
        "N-H of a non-fused five-membered heteroaromatic ring with another "
        "ring N (imidazole, pyrazole, triazole), or a cationic N-H of a "
        "non-fused six-membered aromatic ring, coordinates a metal.",
        "The coordinating N loses its hydrogen. Five-membered rings: the "
        "other ring N (the protonated one, if any; never one with a "
        "heavy-atom substituent outside the ring) carries the H; both "
        "charges follow from the bond orders as in P2 (charge = H + sum of "
        "bond orders - 3): 0/0 if the coordinating N is doubly bonded in the "
        "Kekule structure of the component, otherwise -1 on the coordinating "
        "N and +1 on the other N. Six-membered rings: charge 0.",
        "As P2 for histidine: the metal occupies the lone pair of a "
        "pyridine-type N. Imidazole, a common crystallisation additive, is "
        "deposited in the CCD as the imidazolium cation (IMD). The workflow "
        "takes the bond orders from the CCD, identical for all copies of a "
        "component (also in _chem_comp_bond), so the tautomer of one copy can "
        "only be expressed by the charges.",
        ("holm1996", "westbrook2015"), "derived"),
    # ------------------------------------------------------------------ H ---
    Rule(
        "H1", "H", "Hydrogens at metal-bound donors",
        "Hydrogens of metal-bound water, hydroxide and rotatable O-H, S-H, "
        "N-H2 groups, after the hydrogen step of the workflow has added all "
        "hydrogens (and taken the water hydrogens from MoleculeKit).",
        "Orientation chosen by exhaustive search minimising Coulomb + "
        f"repulsion energy subject to M-D-H >= {DEFAULT_MIN_H_ANGLE:.0f} deg "
        "for every coordinated metal; if no orientation reaches this, the one "
        "maximising the smallest M-D-H angle is used and the donor is "
        "reported. Partial charges: PEOE (Gasteiger-Marsili), metals "
        "represented by their formal charge.",
        "Hydride places hydrogens from fragments and does not rotate water "
        "molecules, and the water hydrogens taken from MoleculeKit are not "
        "oriented with respect to the metal, so a hydrogen may point at it. "
        "PEOE has no parameters for metals; Protonate3D and non-bonded "
        "force-field models represent the ion by a point charge equal to its "
        f"formal charge. The target of {DEFAULT_MIN_H_ANGLE:.0f} deg keeps a "
        "margin above the limit of 90 deg used by H2 and P6.",
        ("kunzmann2022", "labute2009", "li2013", "gasteiger1980"), "derived"),
    Rule(
        "H2", "H", "Validation",
        "Every accepted metal-donor contact after H1.",
        "A warning is issued for every hydrogen on the donor with M-D-H < "
        "90 deg.",
        "A hydrogen must not occupy the lone pair used for coordination. It "
        "remains on donors whose hydrogen cannot rotate (planar N-H, flagged "
        "by P11, P12 or L10) or cannot avoid all bound metals, e.g. a "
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

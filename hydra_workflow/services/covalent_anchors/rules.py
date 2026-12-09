"""
Registry of the empirical rules for formal charges at covalent links between
canonical amino acids and hetero residues ("covalent anchors").

Each rule has a stable identifier (e.g. ``"P2"``) that is written to the run
log and to ``formal_charges/covalent_anchors.json``, a precise statement of
its condition and action, a short rationale and the literature it is taken
from. ``origin`` is ``"literature"``, ``"tool"`` or ``"derived"`` as in the
metal-site rules (:mod:`hydra_workflow.services.metal_protonation.rules`).

The PDF documentation (``docs/covalent_rules/build_docs.py``) is generated from
this module.
"""

from __future__ import annotations

from hydra_workflow.services.metal_protonation.rules import Rule as _MetalRule

from .data import (
    ADDUCT_PKA,
    ADDUCT_PKA_RANGE,
    CARBONYL_MAX_DISTANCE,
    EWG_MIN_HALOGENS,
    GROUP_PKA,
    HBOND_MAX_ANGLE,
    HBOND_MAX_DISTANCE,
    HIS_SUBSTITUENT_PKA,
    HYDROXYL_ANGLE,
    IMINE_MAX_DISTANCE,
    LINK_LENGTH_TOLERANCE,
    MAX_PARTNERS,
    OXYANION_MIN_DONORS,
    PROPKA_MODEL_PKA,
    PYRAMIDAL_MIN_HEIGHT,
    RING_MAX_PLANE_DEVIATION,
)
from .references import REFERENCES

__all__ = ["Rule", "RULES", "CATEGORIES"]


class Rule(_MetalRule):
    """A rule of this registry (fields as the metal-site ``Rule``); its
    reference keys are checked against this package's REFERENCES."""

    def __post_init__(self):
        unknown = [k for k in self.references if k not in REFERENCES]
        if unknown:
            raise ValueError(f"Rule {self.id}: unknown reference keys {unknown}")
        if self.origin not in ("literature", "tool", "derived"):
            raise ValueError(f"Rule {self.id}: invalid origin {self.origin!r}")


CATEGORIES = {
    "D": "Detection of covalent anchors",
    "P": "Protein anchor atoms",
    "L": "Partner atoms of the hetero residue",
    "M": "Interaction with the metal-site rules",
    "H": "Hydrogen step",
}

_PKA_IM, _ = GROUP_PKA["alkylated_histidine"]
_PKA_AR, _PKA_AR_SOURCE = GROUP_PKA["arylammonium"]
_PKA_FLUORO, _ = ADDUCT_PKA["fluoroalkyl"]
_PKA_ALDEHYDE, _ = ADDUCT_PKA["aldehyde"]
_PKA_ADDUCT, _ = ADDUCT_PKA["other"]
_ADDUCT_LOW, _ADDUCT_HIGH = ADDUCT_PKA_RANGE
_MODEL = PROPKA_MODEL_PKA
_HIS = {key: value for key, (value, _) in HIS_SUBSTITUENT_PKA.items()}

_RULE_LIST = [
    # ------------------------------------------------------------------ D ---
    Rule(
        "D1", "D", "Covalent anchors",
        "A bond of the structure's bond list (any type except coordination) "
        "joins a heavy atom of a canonical amino acid (ATOM record) and a "
        "heavy atom of a hetero residue (HETATM) that is neither water nor a "
        "metal; peptide bonds to caps or modified residues (protein N to a "
        "partner atom named C, protein C to a partner atom named N) are not "
        "considered. The bonds are those of the source structure of the final "
        "hydrogen step: the input's CONECT/_struct_conn bonds and the links "
        "the ligand step detects between ligands and their neighbours by "
        "distance.",
        "The bond is a covalent anchor if (1) the protein atom is an anchor "
        "atom of rules P1-P9 (His ND1/NE2, Lys NZ, N-terminal N, Asp/Glu/"
        "C-terminal carboxyl O, Met SD, Cys SG, Ser OG, Thr OG1, Tyr OH, Asn "
        "ND2, Gln NE2, Trp NE1), (2) its length is at least the sum of the "
        "triple-bond covalent radii and at most the sum of the single-bond "
        f"covalent radii + {LINK_LENGTH_TOLERANCE:.2f} A and "
        f"(3) an amine N (Lys NZ, N-terminal N) has at most {MAX_PARTNERS['amine']} "
        f"substituents in all, every other anchor atom {MAX_PARTNERS['other']} "
        "such bond. Other bonds are not anchors "
        "and are reported, as are anchors the input does not declare "
        "(_struct_conn covale rows, LINK records) and declared links missing "
        "from the bond list. A hetero residue with such a bond shorter than the "
        "sum of the triple-bond covalent radii overlaps the protein: its bonds "
        "that are not anchors are contacts and are removed from the bond list "
        "of the rules and of Hydride (H1).",
        "The protein step (MoleculeKit/PROPKA) assigns protonation states "
        "residue by residue without regard to covalent bonds, and Hydride "
        "derives the hydrogens from the formal charges and bond orders, so an "
        "anchor keeps the hydrogens of the free residue. The ligand step "
        "connects ligands to every atom within bonding distance, so atoms that "
        "overlap (alternate conformations, atoms built by PDBFixer) look "
        "bonded; such contacts are too short or too long for a covalent bond, "
        "involve atoms that cannot be bound (backbone O, aliphatic C) or "
        "several partners. The upper limit adds the tolerance of the bond "
        "criterion of the Cambridge Structural Database (0.4 A) to the sum of "
        "the single-bond covalent radii of Cordero et al.; the database "
        "itself uses its own radii for the non-metals (0.68 A for C, N and "
        "O), so its limit is 0.06-0.16 A lower for links to carbon. As the "
        "lower limit the rules use the triple bond: no "
        "covalent bond between two elements is shorter, so a shorter contact "
        "shows that the residue overlaps the protein (e.g. "
        "a residue completed through the protein from a template), and none of "
        "its rejected bonds is real. A bond that is only too long (a stretched "
        "declared link) or a bond of plausible length to an atom without a rule "
        "(C-mannosyl Trp CD1, a C-terminal carbonyl C) can be real and stays "
        "in the bond list. The criteria depend on the structure only, so the "
        "charge step and the hydrogen step find the same anchors.",
        ("westbrook2015", "kunzmann2022", "cordero2008", "pyykko2005", "ccdc2011"),
        "derived"),
    Rule(
        "D2", "D", "Partner classification",
        "Partner atom of an anchor, in particular of Lys NZ or an N-terminal N.",
        "The partner is boron, sulfonyl/phosphoryl (S or P) or other for "
        "elements other than C. A carbon is classified from the CCD definition "
        "of its component: carbonyl (acyl) if it is the carbon of a carboxyl "
        "group that lost its doubly bonded O and kept the other O (L5); imine "
        "if an atom doubly bonded to it is missing from the structure (the "
        "leaving atom of the link) and the anchor is N; carbonyl (acyl) if it "
        "is doubly bonded to an O of the structure; aryl if it has aromatic "
        "bonds; alkyl otherwise. A carbonyl or alkyl partner "
        "whose bond orders rules L1 or L2 change is an alkyl (sp3) carbon. For "
        "a component without a CCD entry: carbonyl if an O lies within "
        f"{CARBONYL_MAX_DISTANCE:.1f} A, aryl if the carbon belongs to a ring of "
        f"5 or 6 heavy atoms within {RING_MAX_PLANE_DEVIATION:.2f} A of their "
        f"plane, imine if the N-C bond is at most {IMINE_MAX_DISTANCE:.2f} A, "
        "alkyl otherwise.",
        "The bond orders of a ligand are those of the CCD definition of its "
        "component, which describes the free compound. The link replaces the "
        "leaving atom, so a carbon that loses its doubly bonded O (the aldehyde "
        "of retinal or pyridoxal phosphate) forms C=N to the amine. The "
        "geometry alone is unreliable: the lengths of C=N (1.28 A), C(aryl)-N "
        "(1.36-1.40 A) and C(sp3)-N (1.47 A) bonds differ by little more than "
        "the coordinate errors of protein structures at medium resolution.",
        ("westbrook2015", "allen1987", "cruickshank1999"), "derived"),
    # ------------------------------------------------------------------ P ---
    Rule(
        "P1", "P", "Substituted histidine bound to a metal",
        "One ring N of His is bound to a hetero residue and the other ring N "
        "coordinates a metal (metal-site rules D1-D5).",
        "Neutral imidazole, no hydrogen on either ring N: ND1 0 / NE2 0 if NE2 "
        "is substituted, ND1 +1 / NE2 -1 if ND1 is substituted (charges for the "
        "CCD double bond ND1=CE1).",
        "The coordinating N uses its lone pair for the metal and the "
        "substituted N carries the substituent instead of a hydrogen.",
        ("harding2004",), "derived"),
    Rule(
        "P2", "P", "Substituted histidine with a hydrogen-bonded free N",
        "One ring N of His is bound to a hetero residue and the other (free) "
        f"ring N has an anionic oxygen acceptor within {HBOND_MAX_DISTANCE:.1f} A "
        f"and within {HBOND_MAX_ANGLE:.0f} deg of its N-H direction (bisector of "
        "the exterior ring angle): an O without hydrogen of another residue "
        "(not water) that belongs to an anionic group in the current charges "
        "(carboxylate, phosphate, sulfonate, adduct oxyanion, phenolate: the "
        "charges of the O, of the atom it is bound to and of the other oxygens "
        "of that atom sum to less than zero).",
        "Imidazolium (+1): hydrogen on the free N (ND1 +1 / NE2 0 for the CCD "
        "bond orders, for either substituted N). A neutral acceptor (carbonyl, "
        "ester or amide O) in the same geometry does not count: P3 decides and "
        "flags the contact.",
        "The neutral form of an N-substituted imidazole has no N-H, so a "
        "hydrogen bond to an acceptor without hydrogen can only exist if the "
        "free N carries the H. 3.2 A is the upper limit of moderate hydrogen "
        "bonds; the angle limit corresponds to an N-H...O angle of about 120 "
        "deg. The decision depends on the protonation state of the acceptor, "
        "taken from the earlier steps (e.g. PROPKA for Asp). The measured case "
        "has an anionic acceptor: peptidyl chloromethyl ketones alkylate NE2 "
        "of the catalytic His57 of serine proteases, whose ND1 stays "
        "hydrogen-bonded to the carboxylate of Asp102; NMR of chloromethyl "
        "ketone complexes of chymotrypsin, trypsin and subtilisin and of a "
        "trifluoromethyl ketone complex of chymotrypsin shows an imidazolium "
        "(pKa above 10 in the latter). For a neutral acceptor no measured "
        "state is available, so the rule is limited to anionic ones.",
        ("stevenson1965", "finucane1989", "oconnell1996", "liang1987", "bode1989",
         "jeffrey1997", "baker1984"), "derived"),
    Rule(
        "P3", "P", "Substituted histidine, otherwise",
        "One ring N of His is bound to a hetero residue and neither P1 nor P2 "
        "applies, or both ring N are bound to hetero residues.",
        "Imidazolium (+1) if pH < pKa of the substituted imidazole, otherwise "
        "neutral with no hydrogen on the free N (charges as in P1). The pKa "
        "depends on the substituent: "
        f"{_HIS['acyl']:.1f} for an acyl group (carbonyl carbon); "
        f"{_HIS['electron_withdrawing']:.1f} for a carbonylmethyl group (as left "
        "by chloromethyl ketones; a carbon next to a C=O, C=N, C#N or "
        "polyhalogenated carbon) or an aryl carbon; "
        f"{_HIS['arylmethyl']:.1f} for a methylene carbon bound to an aromatic "
        "ring (the 8α-carbon of a flavin); for other alkyl carbons "
        f"{_HIS['alkyl_ND1']:.1f} on ND1 and {_HIS['alkyl_NE2']:.1f} on NE2. A "
        "substituent bound through another element (e.g. a phosphoryl or "
        f"sulfonyl group) has no value: the model pKa of His, {_MODEL['HIS']:.1f}, "
        "is used with a warning. If both ring N are substituted, imidazolium. "
        "A warning if the free N is in the geometry of P2 with a neutral "
        "acceptor.",
        "After denaturation of chloromethyl ketone-inhibited chymotrypsin and "
        "trypsin the alkylated His has a pKa of 5.27 and 5.26; the "
        "carbonylmethyl group withdraws electrons. 1-Phenylimidazole has a pKa "
        "of 5.1-5.8, N-acetylimidazole 3.6 (from the rate of hydrolysis). The "
        "imidazole of 8α-N-imidazolylriboflavin, the model of the "
        "histidyl-flavins, has a pKa of 6.02 with the oxidised flavin; a flavin "
        "peptide of thiamin dehydrogenase has 5.8, the 8α-N1-histidyl-FAD "
        "of two cholesterol oxidases 5.4 and 6.2 in the enzyme, and the free "
        "aminoacylriboflavins have lower values (4.7 for the N3 and 5.2 for "
        "the N1 isomer). The methylhistidines have 6.2 (1-methylhistidine, "
        "methyl on the N next to the side chain, ND1) and 5.6 "
        "(3-methylhistidine, methyl on NE2) as free amino acids at 25 C, "
        "where histidine has 6.0; an NMR study finds the same difference "
        "between the two positions (microscopic pK 6.73 and 6.12). These are "
        "the pKa values of the free groups; the effect of the protein "
        "environment on a substituted His is not known in general (in the "
        "folded chloromethyl ketone complexes the hydrogen bond to Asp102 "
        "raises it above 11, which P2 covers). With two substituents the ring "
        "has no N-H and carries the positive charge of the quaternised N.",
        ("finucane1989", "malthouse1985", "perrin1972", "perrin1965", "jencks1959",
         "williamson1985", "kenney1976", "defrancesco1988", "walker1972", "tanokura1983",
         "olsson2011"),
        "derived"),
    Rule(
        "P4", "P", "Acylated amine",
        "Lys NZ or an N-terminal N is bound to a carbonyl, sulfonyl or "
        "phosphoryl partner (D2).",
        "Neutral amide (formal charge 0; one hydrogen on NZ). A warning is "
        "issued for a phosphoryl group without a substituent (three terminal "
        "O on the P).",
        "Amides are not protonated at physiological pH (pKa of the conjugate "
        "acid of acetamide about -0.6), nor are sulfonamides "
        "(N-methylbenzenesulfonamides -3.5 to -6.0); carbamates are treated "
        "alike. The N of a phosphoramidate monoester anion, the group of the "
        "adenylylated lysine of ligases, is a weak base as well (4.3 in an "
        "amino acid nucleoside phosphoramidate). The N of an unsubstituted "
        "phosphoramidate is basic (pKa 9.64 in a phospholysine peptide), so "
        "that such a group is a zwitterion at physiological pH in solution; "
        "it is kept neutral here and flagged. "
        "The workflow's inter-residue correction already neutralises amide "
        "bonds formed with a carbonyl carbon.",
        ("perrin1965", "moreira2011", "maiti2012", "hauser2021"),
        "literature"),
    Rule(
        "P5", "P", "Alkylated or arylated amine",
        "Lys NZ or an N-terminal N is bound to alkyl or aryl partner(s) only "
        "(D2).",
        "Quaternary ammonium (+1) with four substituents. Otherwise ammonium "
        "(+1) if pH < pKa, else neutral amine: pKa "
        f"{_MODEL['LYS']:.1f} (Lys) or {_MODEL['N+']:.1f} (N-terminus) for alkyl "
        f"partners, {_PKA_AR:.1f} if a partner is an aryl carbon. A warning if "
        "an alkyl partner carries an electron-withdrawing group (O, N, S, "
        "halogen, carbonyl).",
        "Alkylation changes the pKa of an aliphatic amine by less than about "
        "one unit (secondary amines are about as basic as primary ones), so "
        "the model pKa of the amine is used; alkylated lysines in proteins are "
        "protonated (N,N-dimethyllysines of calmodulin 9.29-10.23, "
        "trimethyllysine permanently charged). An amine N bound to an aromatic "
        "ring (aniline type) is a weak base.",
        ("hall1957", "zhang1993", "zhang1994", _PKA_AR_SOURCE, "olsson2011"),
        "literature"),
    Rule(
        "P6", "P", "Schiff base",
        "Lys NZ or an N-terminal N is bound to an imine carbon (D2); or the NZ "
        "of a modified lysine (a hetero residue with the side chain of lysine, "
        "CA to NZ) is doubly bonded to a carbon of its own residue and has no "
        "other heavy neighbour than CE (the lysine and its aldehyde deposited "
        "as one component, e.g. LLP).",
        "The link is a C=N double bond (rule H1) and the N a protonated Schiff "
        "base (+1, one hydrogen); a warning is issued for review. If the imine "
        "carbon is bound to a pyridine ring with a hydroxyl group ortho to it "
        "(pyridoxal phosphate), that oxygen is a phenolate (-1, ketoenamine "
        "form). For a neutral Schiff base set the charge of the N to 0 in a "
        "recompute: H1 keeps C=N and the N gets no hydrogen (for the enolimine "
        "form of a pyridoxal Schiff base also set the phenolate O to 0, which "
        "gives it its hydrogen back).",
        "The leaving atom of the link is the doubly bonded O of the aldehyde, "
        "so the carbon keeps one hydrogen and forms C=N to the amine. "
        "Protonated Schiff bases are the common state: the retinal Schiff base "
        "of bacteriorhodopsin has an apparent pKa of 13.3, the Schiff base N "
        "of the aldimine of PLP with methylamine does not deprotonate below pH "
        "11.4 in water, and the internal aldimines of several PLP enzymes stay "
        "protonated up to high pH (O-acetylserine sulfhydrylase: spectrum "
        "unchanged up to pH 10.8; cystathionine beta-synthase: protonated "
        "below pH 11; cystathionine gamma-synthase: below pH 10.5; tryptophan "
        "synthase: protonated in 15N solid-state NMR); that of ACC synthase "
        "has pKa 9.3. Aminotransferases are the documented exception: the "
        "internal aldimine of aspartate aminotransferase has pKa 6.8 "
        "(Escherichia coli) or 6.3 (pig, cytosolic) and is neutral at pH 7.5 "
        "in the neutron structure of the pig enzyme; an unprotonated Schiff "
        "base was also reported for the resting aspartate beta-decarboxylase "
        "and a neutral enolimine for glycogen phosphorylase. The state is "
        "therefore flagged for review. In the internal aldimine of tryptophan "
        "synthase the NMR chemical shifts show, together with the protonated "
        "Schiff base, a deprotonated phenolic oxygen, a deprotonated pyridine "
        "N and a dianionic phosphate: the proton of the Schiff base is the "
        "one of the 3-hydroxyl group of the coenzyme, so the phenolate is "
        "assigned with it whatever the ligand step gave. The same aldimine is "
        "deposited either as LYS and PLP with a link or as one modified "
        "residue (LLP); both get the same state.",
        ("druckmann1982", "sharif2007", "cook1992", "aitken2003a", "aitken2003b",
         "caulkins2014", "eliot2002", "inoue1991", "higaki1991", "dajnowicz2017",
         "phillips2010", "chang1985"),
        "derived"),
    Rule(
        "P7", "P", "Esterified carboxyl group",
        "An oxygen of Asp, Glu or of the C-terminal carboxyl group is bound "
        "to a hetero residue.",
        "No hydrogen on either oxygen. If the bound O carries the CCD double "
        "bond (Asp OD1, Glu OE1, C-terminal O), bound O +1 and free O -1 (the "
        "charges for the CCD bond orders); otherwise both O 0. If both "
        "oxygens are bound, no change and a warning.",
        "An ester carries no hydrogen and no net charge. The bonds of a "
        "standard residue are written with the CCD bond orders, which put the "
        "double bond on OD1, OE1 or O; with the link on that O the charges "
        "+1/-1 describe the ester (its O+=C-O- resonance form) with these bond "
        "orders, so the written bonds and charges agree. Examples are the "
        "heme-Asp94/Glu242 ester bonds of myeloperoxidase and the covalent "
        "2-fluoroglycosyl-Glu233 intermediate of a retaining β-glycosidase.",
        ("fiedler2000", "kooter1999a", "white1996", "westbrook2015"), "literature"),
    Rule(
        "P8", "P", "Bound sulfur and hydroxyl groups",
        "Cys SG, Met SD, Ser OG, Thr OG1 or Tyr OH is bound to a hetero "
        "residue (thioether, sulfonium, ether, ester, thioester, hemiketal, "
        "boronate).",
        "No hydrogen on the anchor; formal charge = number of bonds minus 2: 0 for "
        "Cys SG, Ser OG, Thr OG1 and Tyr OH (two bonds), +1 for Met SD "
        "(sulfonium, three bonds).",
        "The substituent replaces the S-H or O-H hydrogen, or the lone pair of "
        "the thioether S: a sulfur with three carbon substituents is a "
        "sulfonium cation, as in the Met243-heme linkage of myeloperoxidase. "
        "Covalent inhibitors bind this way, e.g. bortezomib to Thr1 OG1 of the "
        "proteasome; the negative charge of a tetrahedral boronate belongs to "
        "the boron of the ligand (L4).",
        ("groll2006", "singh2011", "fiedler2000", "kooter1999b"), "literature"),
    Rule(
        "P9", "P", "Anchors without exchangeable hydrogen",
        "Asn ND2, Gln NE2 or Trp NE1 is bound to a hetero residue (e.g. "
        "N-glycosylated Asn).",
        "No change; the anchor is recorded.",
        "The anchor is neutral in the free and in the bound residue; the "
        "hydrogen step gives it the right number of hydrogens from the bond "
        "list.",
        (), "derived"),
    Rule(
        "P10", "P", "Unsupported anchor",
        "An anchored amine with a partner of another element (not C, S, P), an "
        "incomplete carboxyl group or imidazole ring.",
        "No change; a warning is issued.",
        "No rule covers the chemistry of the link; the charge of the protein "
        "step is kept and the anchor is reported for review.",
        (), "derived"),
    # ------------------------------------------------------------------ L ---
    Rule(
        "L1", "L", "Addition to a multiple bond of the partner",
        "The partner carbon has more than four bonds (sum of bond orders, link "
        "included), or exactly four with three heavy-atom neighbours, a "
        "hydrogen in its CCD definition, a non-aromatic double bond and a "
        f"distance of at least {PYRAMIDAL_MIN_HEIGHT:.2f} A from the plane of "
        "its neighbours (tetrahedral).",
        "The order of the C=O, C=N or C#N bond of the partner carbon (without "
        "one, of its C=C bond) is lowered by one: ketone or aldehyde to "
        "hemiketal or hemiacetal (Ser, Thr, Tyr), hemithioketal or "
        "hemithioacetal (Cys), carbinolamine (Lys); nitrile to thioimidate; the "
        "vinyl group of heme to the thioether of heme c. A carbon with aromatic "
        "bonds that is left with three bonds and no hydrogen of its component "
        "gets its fourth bond from the ring: two such carbons joined by a path "
        "of alternating single and double bonds exchange the single and double "
        "bonds of the shortest such path (heme c deposited as HEC, whose link "
        "carbons the CCD draws as CAB=C3B and CAC=C3C).",
        "The CCD describes the free ligand; when the anchor adds to a carbonyl, "
        "nitrile or vinyl group the carbon becomes tetrahedral and the double "
        "bond a single one, as in the hemiketals of ketone inhibitors and the "
        "thioether links of heme c. Without the change the carbon would have "
        "five bonds, or a tetrahedral carbon a double bond. An acyl carbon "
        "(ester, thioester, amide of an acyl-enzyme) is trigonal and keeps its "
        "C=O. An ideal tetrahedral carbon lies a third of its bond length "
        "(about 0.5 A) above the plane of three of its neighbours, a trigonal "
        "carbon in that plane; the threshold is halfway. The atom at the other "
        "end of the lowered bond takes a hydrogen (hydroxyl, methyl); a carbon "
        "of an aromatic ring cannot, and the double bond the component draws "
        "from the link carbon into the ring is one Kekule structure of the "
        "conjugated system, which has another one with the link. A single such "
        "ring carbon has none and is left to the valence check (H2).",
        ("liang1987", "imperiali1986", "bowman2008", "kranz2009", "westbrook2015"),
        "derived"),
    Rule(
        "L2", "L", "Conjugate (Michael) addition",
        "The partner carbon is in a non-aromatic C=C or C#C bond whose other "
        "carbon carries an electron-withdrawing group (C=O, C=N or C#N carbon, "
        "S=O, P=O or N=O).",
        "The order of the C=C (C#C) bond is lowered by one: acrylamide, vinyl "
        "sulfone or maleimide to the saturated adduct, ynamide to the vinyl "
        "adduct.",
        "Covalent inhibitors with acrylamide warheads bind Cys by conjugate "
        "addition to the beta-carbon, which saturates the double bond; the CCD "
        "often describes the unreacted warhead, and the deposited geometry of "
        "the adduct may follow it.",
        ("singh2011", "westbrook2015"), "derived"),
    Rule(
        "L3", "L", "Oxyanion of a tetrahedral adduct",
        "An oxygen with no other heavy-atom neighbour is bound to the partner "
        "carbon of an anchor, which has only single bonds (hemiketal, "
        "hemiacetal, hemithioketal, carbinolamine).",
        "Bound to a Cys SG (hemithioketal, hemithioacetal): hydroxyl (0) and a "
        "warning. Otherwise oxyanion (-1, no hydrogen) if pH > pKa and the O "
        f"accepts hydrogen bonds from at least {OXYANION_MIN_DONORS} donors of "
        f"canonical amino acids (an oxyanion hole): N-H within "
        f"{HBOND_MAX_DISTANCE:.1f} A and {HBOND_MAX_ANGLE:.0f} deg of the N-H "
        "direction, or the hydroxyl of Ser, Thr or Tyr within the same "
        f"distance whose C-O...O angle is within {HBOND_MAX_ANGLE:.0f} deg of "
        f"{HYDROXYL_ANGLE:.1f} deg, so that its hydrogen can point at the O. pKa "
        f"{_PKA_FLUORO:.1f} with a fluoroalkyl substituent on the adduct carbon "
        f"(a carbon with at least {EWG_MIN_HALOGENS} halogens, as in "
        f"trifluoro- and difluoromethyl ketones); {_PKA_ALDEHYDE:.1f} if a "
        "carbon next to the adduct carbon is an aldehyde carbon or its hydrate "
        "(adduct of an alpha-ketoaldehyde, a glyoxal); otherwise "
        f"{_PKA_ADDUCT:.1f}. Otherwise hydroxyl (0). Where this last value "
        "decides, a warning is issued if the pH lies within the measured range "
        f"of {_ADDUCT_LOW:.2f}-{_ADDUCT_HIGH:.1f}, or if a hydroxyl is assigned "
        "although the adduct carbon carries another electron-withdrawing group "
        "(a carbon with a C=O, C=N or C#N bond, as in alpha-ketoamides).",
        "In serine-protease adducts the oxyanion hole, formed by two backbone "
        "N-H groups, and the imidazolium of His57 lower the pKa of the "
        "hemiketal hydroxyl: 4.9 for a trifluoromethyl ketone in chymotrypsin "
        "(4.2 units below model hemiketals), 7.9 and 8.9 for chloromethyl "
        "ketones in trypsin and delta-chymotrypsin (13C-NMR; earlier studies "
        "gave 7.88 in trypsin and 8.67 in alpha-chymotrypsin). Fluorine "
        "substituents make fluoromethyl ketones strongly electrophilic and "
        "their adducts acidic. The hemiketal that Ser195 forms with the keto "
        "carbon of a peptide glyoxal (alpha-ketoaldehyde), whose aldehyde "
        "carbon is hydrated in the complex, has pKa about 4.5 in "
        "delta-chymotrypsin and 3.9 in subtilisin. The value of trypsin "
        "stands for all other adducts, although the measured values depend on "
        "the enzyme and on the inhibitor: the chloromethyl ketone adduct of "
        "subtilisin has pKa 7.04 and the hemiacetals of a peptide aldehyde "
        "about 7 in alpha-chymotrypsin; decisions inside this range are "
        "therefore flagged, and so is a hydroxyl next to another "
        "electron-withdrawing group, for which the measured classes "
        "(fluoroalkyl, aldehyde) suggest a lower pKa. In some hydrolases a "
        "hydroxyl group is a donor of the oxyanion hole: Tyr473 of prolyl "
        "oligopeptidase, Ser42 of cutinase and the corresponding Ser or Thr "
        "of lipases; the position of a hydroxyl hydrogen is not fixed by the "
        "heavy atoms, so the test is whether it can point at the oxygen. "
        "For hemithioketals of cysteine "
        "proteases no pKa has been measured, and neutron structures of the "
        "SARS-CoV-2 main protease show both states (an oxyanion with one "
        "inhibitor, a hydroxyl with telaprevir), so the state is flagged.",
        ("liang1987", "finucane1992", "malthouse1985", "finucane1989", "oconnell1996",
         "djurdjevicpahl2002", "howe2009", "cleary2014", "imperiali1986",
         "szeltner2002", "nicolas1996",
         "kneller2021", "kneller2022", "jeffrey1997", "baker1984"), "derived"),
    Rule(
        "L4", "L", "Tetrahedral boronate",
        "The partner is a boron atom with four bonds (sum of bond orders, link "
        "included).",
        "Formal charge -1 on the boron; its hydroxyl groups keep their "
        "hydrogens.",
        "A boronic acid bound to Ser or Thr forms a tetrahedral boronate "
        "anion; a neutral boron has three bonds. The charge belongs to the "
        "boron of the ligand, not to the anchor (P8).",
        ("groll2006",), "literature"),
    Rule(
        "L5", "L", "Acyl group without its carbonyl oxygen",
        "The partner carbon of an anchor is, in the CCD definition of its "
        "component, the carbon of a carboxyl group (one doubly bonded O, one "
        "singly bonded O without another heavy neighbour); the structure "
        "lacks the doubly bonded O and has the other one.",
        "The remaining O is the carbonyl O of the acyl group: its bond to the "
        "partner carbon is a C=O double bond (H1), its formal charge 0 and it "
        "carries no hydrogen. The partner is an acyl carbon (D2): amide with "
        "Lys NZ or an N-terminal N (P4), ester or thioester with an O or S "
        "anchor.",
        "The condensation that forms an amide, ester or thioester removes one "
        "oxygen of the carboxyl group, and its two oxygens are equivalent: "
        "which of the two names the model keeps is a choice of the depositor. "
        "The CCD draws the free acid with the double bond on one of them; "
        "when the model keeps the other, the bond orders of the component "
        "would leave the acyl carbon with three single bonds (a hydrogen from "
        "Hydride) and, with an amine anchor, classify the link as a Schiff "
        "base. The workflow treats a peptide C-terminus that kept OXT instead "
        "of O in the same way.",
        ("westbrook2015",), "derived"),
    # ------------------------------------------------------------------ M ---
    Rule(
        "M1", "M", "Metal-site rules on anchored groups",
        "A donor of an anchored group (the anchor, the other O of its "
        "carboxyl group, the other N of its imidazole ring) is in contact "
        "with a metal, or the side chain of an anchored residue is a "
        "probable flip at a metal site.",
        "The metal-site rules keep the charge set by this step (metal rule "
        "P12) and do not apply the flip (reported).",
        "The covalent-anchor step runs before the metal-site rules; the "
        "covalent bond fixes the hydrogens and the position of the group, "
        "which the metal rules for free donors (P1-P11) would change, e.g. a "
        "thioether into a thiolate.",
        (), "derived"),
    # ------------------------------------------------------------------ H ---
    Rule(
        "H1", "H", "Bonds of covalent links",
        "The final Hydride step (run and recompute), for the links of D1 in "
        "its structure.",
        "Before Hydride the contacts of hetero residues that overlap the "
        "protein (D1) are removed from the bond list and the bond orders of "
        "rules L1, L2, L5 and P6 are set in it; both changes stay in the written "
        "result (no bond for a contact; _chem_comp_bond of the partner "
        "component, value order of the copied _struct_conn row of a C=N link).",
        "Hydride derives the hydrogens from charges and bond orders, and the "
        "result should state the bonds the charges were assigned for: a "
        "contact kept as a bond would take hydrogens from both atoms and give "
        "them impossible valences. The changes depend on the structure only, "
        "so a recompute with manually changed charges gets the same bonds.",
        ("kunzmann2022", "westbrook2015"), "derived"),
    Rule(
        "H2", "H", "Valence check",
        "The written structure: both atoms of every bond between a canonical "
        "amino acid and a hetero residue (peptide bonds to caps and modified "
        "residues included), the heavy neighbours of the hetero atom and the "
        "other atoms of an anchored carboxyl group or imidazole ring.",
        "A warning per hetero residue if the formal charge of such an atom "
        "differs from hydrogens + sum of bond orders - valence (C 4, N 3, O 2, "
        "S 2, halogens 1; boron 3 - bonds), or if such a carbon with aromatic "
        "bonds has more hydrogens than in the CCD definition of its component.",
        "Flags links whose charges, hydrogens and bonds disagree: charges "
        "edited by hand, chemistry the rules do not cover, or bonds between "
        "overlapping atoms. A ring carbon that took a hydrogen in place of a "
        "bond has a valid valence and would otherwise pass.",
        (), "derived"),
]

RULES: dict[str, Rule] = {rule.id: rule for rule in _RULE_LIST}
if len(RULES) != len(_RULE_LIST):
    raise RuntimeError("Duplicate rule identifiers")

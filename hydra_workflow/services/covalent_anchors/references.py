"""
Bibliography of the covalent-anchor rules.

Every :class:`~hydra_workflow.services.covalent_anchors.rules.Rule` cites one
or more keys of :data:`REFERENCES`. The same dictionary is used to typeset the
bibliography of the PDF document (docs/covalent_rules), so code and
documentation cannot drift apart. DOIs and bibliographic fields were checked
against Crossref; records shared with the metal-site rules are taken from
:mod:`hydra_workflow.services.metal_protonation.references`.
"""

from __future__ import annotations

from hydra_workflow.services.metal_protonation.references import REFERENCES as _METAL_REFERENCES
from hydra_workflow.services.metal_protonation.references import Reference

__all__ = ["Reference", "REFERENCES", "format_reference", "cite"]


REFERENCES: dict[str, Reference] = {
    # --- Tools and dictionaries (shared with the metal-site rules) -------------
    "westbrook2015": _METAL_REFERENCES["westbrook2015"],
    "kunzmann2022": _METAL_REFERENCES["kunzmann2022"],
    "harding2004": _METAL_REFERENCES["harding2004"],
    # --- Geometry ----------------------------------------------------------------
    "allen1987": Reference(
        "Allen FH, Kennard O, Watson DG, Brammer L, Orpen AG, Taylor R", 1987,
        "Tables of bond lengths determined by X-ray and neutron diffraction. Part 1. "
        "Bond lengths in organic compounds",
        "Journal of the Chemical Society, Perkin Transactions 2", "", "S1-S19",
        "10.1039/P298700000S1"),
    "baker1984": Reference(
        "Baker EN, Hubbard RE", 1984,
        "Hydrogen bonding in globular proteins",
        "Progress in Biophysics and Molecular Biology", "44", "97-179",
        "10.1016/0079-6107(84)90007-5"),
    "jeffrey1997": Reference(
        "Jeffrey GA", 1997,
        "An Introduction to Hydrogen Bonding",
        "Oxford University Press, New York", kind="book"),
    "pyykko2005": Reference(
        "Pyykkö P, Riedel S, Patzschke M", 2005,
        "Triple-bond covalent radii",
        "Chemistry – A European Journal", "11", "3511-3520",
        "10.1002/chem.200401299"),
    "ccdc2011": Reference(
        "Cambridge Crystallographic Data Centre", 2011,
        "Element data and radii",
        "Documentation of the Cambridge Structural Database, archived 11 June 2011",
        kind="database",
        url="https://web.archive.org/web/20110611073745/http://www.ccdc.cam.ac.uk/products/csd/radii/"),
    "cruickshank1999": Reference(
        "Cruickshank DWJ", 1999,
        "Remarks about protein structure precision",
        "Acta Crystallographica Section D", "55", "583-601",
        "10.1107/S0907444998012645"),
    "cordero2008": Reference(
        "Cordero B, Gómez V, Platero-Prats AE, Revés M, Echeverría J, Cremades E, "
        "Barragán F, Alvarez S", 2008,
        "Covalent radii revisited",
        "Dalton Transactions", "", "2832-2838",
        "10.1039/b801115j"),
    # --- pKa model -------------------------------------------------------------
    "olsson2011": Reference(
        "Olsson MHM, Søndergaard CR, Rostkowski M, Jensen JH", 2011,
        "PROPKA3: consistent treatment of internal and surface residues in "
        "empirical pKa predictions",
        "Journal of Chemical Theory and Computation", "7", "525-537",
        "10.1021/ct100578z"),
    "hall1957": Reference(
        "Hall HK", 1957,
        "Correlation of the base strengths of amines",
        "Journal of the American Chemical Society", "79", "5441-5444",
        "10.1021/ja01577a030"),
    # --- Tetrahedral adducts (oxyanions) -----------------------------------------
    "liang1987": Reference(
        "Liang TC, Abeles RH", 1987,
        "Complex of α-chymotrypsin and N-acetyl-L-leucyl-L-phenylalanyl trifluoromethyl "
        "ketone: structural studies with NMR spectroscopy",
        "Biochemistry", "26", "7603-7608",
        "10.1021/bi00398a011"),
    "imperiali1986": Reference(
        "Imperiali B, Abeles RH", 1986,
        "Inhibition of serine proteases by peptidyl fluoromethyl ketones",
        "Biochemistry", "25", "3760-3767",
        "10.1021/bi00361a005"),
    "djurdjevicpahl2002": Reference(
        "Djurdjevic-Pahl A, Hewage C, Malthouse JPG", 2002,
        "13C-NMR study of the inhibition of δ-chymotrypsin by a tripeptide-glyoxal inhibitor",
        "Biochemical Journal", "362", "339-347",
        "10.1042/bj3620339"),
    "howe2009": Reference(
        "Howe N, Rogers L, Hewage C, Malthouse JPG", 2009,
        "Oxyanion and tetrahedral intermediate stabilisation by subtilisin: detection of a "
        "new tetrahedral adduct",
        "Biochimica et Biophysica Acta - Proteins and Proteomics", "1794", "1251-1258",
        "10.1016/j.bbapap.2009.04.007"),
    "cleary2014": Reference(
        "Cleary JA, Doherty W, Evans P, Malthouse JPG", 2014,
        "Hemiacetal stabilization in a chymotrypsin inhibitor complex and the reactivity of "
        "the hydroxyl group of the catalytic serine residue of chymotrypsin",
        "Biochimica et Biophysica Acta - Proteins and Proteomics", "1844", "1119-1127",
        "10.1016/j.bbapap.2014.03.008"),
    "kneller2021": Reference(
        "Kneller DW, Phillips G, Weiss KL, Zhang Q, Coates L, Kovalevsky A", 2021,
        "Direct observation of protonation state modulation in SARS-CoV-2 main "
        "protease upon inhibitor binding with neutron crystallography",
        "Journal of Medicinal Chemistry", "64", "4991-5000",
        "10.1021/acs.jmedchem.1c00058"),
    "kneller2022": Reference(
        "Kneller DW, Li H, Phillips G, Weiss KL, Zhang Q, Arnould MA, Jonsson CB, "
        "Surendranathan S, Parvathareddy J, Blakeley MP, Coates L, Louis JM, Bonnesen PV, "
        "Kovalevsky A", 2022,
        "Covalent narlaprevir- and boceprevir-derived hybrid inhibitors of SARS-CoV-2 main "
        "protease",
        "Nature Communications", "13", "2268",
        "10.1038/s41467-022-29915-z"),
    "szeltner2002": Reference(
        "Szeltner Z, Rea D, Renner V, Fülöp V, Polgár L", 2002,
        "Electrostatic effects and binding determinants in the catalysis of prolyl "
        "oligopeptidase. Site specific mutagenesis at the oxyanion binding site",
        "Journal of Biological Chemistry", "277", "42613-42622",
        "10.1074/jbc.M208043200"),
    "nicolas1996": Reference(
        "Nicolas A, Egmond M, Verrips CT, de Vlieg J, Longhi S, Cambillau C, Martinez C",
        1996,
        "Contribution of cutinase serine 42 side chain to the stabilization of the "
        "oxyanion transition state",
        "Biochemistry", "35", "398-410",
        "10.1021/bi9515578"),
    # --- Substituted histidine --------------------------------------------------
    "stevenson1965": Reference(
        "Stevenson KJ, Smillie LB", 1965,
        "The reaction of phenoxymethyl chloromethyl ketone with nitrogen 3 of "
        "histidine-57 of chymotrypsin",
        "Journal of Molecular Biology", "12", "937-941",
        "10.1016/S0022-2836(65)80342-4"),
    "malthouse1985": Reference(
        "Malthouse JPG, Primrose WU, Mackenzie NE, Scott AI", 1985,
        "Carbon-13 NMR study of the ionizations within a trypsin-chloromethyl "
        "ketone inhibitor complex",
        "Biochemistry", "24", "3478-3487",
        "10.1021/bi00335a014"),
    "finucane1989": Reference(
        "Finucane MD, Hudson EA, Malthouse JPG", 1989,
        "A 13C-n.m.r. investigation of the ionizations within an "
        "inhibitor-α-chymotrypsin complex. Evidence that both α-chymotrypsin and "
        "trypsin stabilize a hemiketal oxyanion by similar mechanisms",
        "Biochemical Journal", "258", "853-859",
        "10.1042/bj2580853"),
    "finucane1992": Reference(
        "Finucane MD, Malthouse JPG", 1992,
        "A study of the stabilization of tetrahedral adducts by trypsin and "
        "δ-chymotrypsin",
        "Biochemical Journal", "286", "889-900",
        "10.1042/bj2860889"),
    "oconnell1996": Reference(
        "O'Connell TP, Malthouse JPG", 1996,
        "Determination of the ionization state of the active-site histidine in a "
        "subtilisin-(chloromethane inhibitor) derivative by 13C-NMR",
        "Biochemical Journal", "317", "35-40",
        "10.1042/bj3170035"),
    "jencks1959": Reference(
        "Jencks WP, Carriuolo J", 1959,
        "Imidazole catalysis. II. Acyl transfer and the reactions of acetyl imidazole "
        "with water and oxygen anions",
        "Journal of Biological Chemistry", "234", "1272-1279",
        "10.1016/S0021-9258(18)98172-X"),
    "walker1972": Reference(
        "Walker WH, Singer TP, Ghisla S, Hemmerich P", 1972,
        "Studies on succinate dehydrogenase. 8α-Histidyl-FAD as the active center of "
        "succinate dehydrogenase",
        "European Journal of Biochemistry", "26", "279-289",
        "10.1111/j.1432-1033.1972.tb01766.x"),
    "kenney1976": Reference(
        "Kenney WC, Edmondson DE, Seng RL", 1976,
        "Identification of the covalently bound flavin of thiamin dehydrogenase",
        "Journal of Biological Chemistry", "251", "5386-5390",
        "10.1016/S0021-9258(17)33173-3"),
    "williamson1985": Reference(
        "Williamson G, Edmondson DE", 1985,
        "Effect of pH on oxidation-reduction potentials of 8α-N-imidazole-substituted "
        "flavins",
        "Biochemistry", "24", "7790-7797",
        "10.1021/bi00347a043"),
    "defrancesco1988": Reference(
        "De Francesco R, Edmondson DE", 1988,
        "pKa values of the 8α-imidazole substituents in selected flavoenzymes containing "
        "8α-histidylflavins",
        "Archives of Biochemistry and Biophysics", "264", "281-287",
        "10.1016/0003-9861(88)90595-4"),
    "tanokura1983": Reference(
        "Tanokura M", 1983,
        "1H-NMR study on the tautomerism of the imidazole ring of histidine residues. "
        "I. Microscopic pK values and molar ratios of tautomers in histidine-containing "
        "peptides",
        "Biochimica et Biophysica Acta", "742", "576-585",
        "10.1016/0167-4838(83)90276-5"),
    "bode1989": Reference(
        "Bode W, Mayr I, Baumann U, Huber R, Stone SR, Hofsteenge J", 1989,
        "The refined 1.9 Å crystal structure of human α-thrombin: interaction with "
        "D-Phe-Pro-Arg chloromethylketone and significance of the Tyr-Pro-Pro-Trp "
        "insertion segment",
        "The EMBO Journal", "8", "3467-3475",
        "10.1002/j.1460-2075.1989.tb08511.x"),
    # --- Amides and alkylated amines ------------------------------------------
    "zhang1993": Reference(
        "Zhang M, Vogel HJ", 1993,
        "Determination of the side chain pKa values of the lysine residues in "
        "calmodulin",
        "Journal of Biological Chemistry", "268", "22420-22428",
        "10.1016/S0021-9258(18)41546-3"),
    "zhang1994": Reference(
        "Zhang M, Huque E, Vogel HJ", 1994,
        "Characterization of trimethyllysine 115 in calmodulin by 14N and 13C NMR "
        "spectroscopy",
        "Journal of Biological Chemistry", "269", "5099-5105",
        "10.1016/S0021-9258(17)37660-3"),
    "perrin1965": Reference(
        "Perrin DD", 1965,
        "Dissociation Constants of Organic Bases in Aqueous Solution",
        "IUPAC, Butterworths, London", kind="book"),
    "perrin1972": Reference(
        "Perrin DD", 1972,
        "Dissociation Constants of Organic Bases in Aqueous Solution: Supplement 1972",
        "IUPAC, Butterworths, London", kind="book"),
    "moreira2011": Reference(
        "Moreira JA, Rosa da Costa AM, García-Río L, Pessêgo M", 2011,
        "Equilibrium constants and protonation site for N-methylbenzenesulfonamides",
        "Beilstein Journal of Organic Chemistry", "7", "1732-1738",
        "10.3762/bjoc.7.203"),
    "maiti2012": Reference(
        "Maiti M, Michielssens S, Dyubankova N, Maiti M, Lescrinier E, Ceulemans A, "
        "Herdewijn P", 2012,
        "Influence of the nucleobase and anchimeric assistance of the carboxyl acid "
        "groups in the hydrolysis of amino acid nucleoside phosphoramidates",
        "Chemistry – A European Journal", "18", "857-868",
        "10.1002/chem.201102279"),
    "hauser2021": Reference(
        "Hauser A, Poulou E, Müller F, Schmieder P, Hackenberger CPR", 2021,
        "Synthesis and evaluation of non-hydrolyzable phospho-lysine peptide mimics",
        "Chemistry – A European Journal", "27", "2326-2331",
        "10.1002/chem.202003947"),
    # --- Schiff bases -----------------------------------------------------------
    "druckmann1982": Reference(
        "Druckmann S, Ottolenghi M, Pande A, Pande J, Callender RH", 1982,
        "Acid-base equilibrium of the Schiff base in bacteriorhodopsin",
        "Biochemistry", "21", "4953-4959",
        "10.1021/bi00263a019"),
    "inoue1991": Reference(
        "Inoue K, Kuramitsu S, Okamoto A, Hirotsu K, Higuchi T, Morino Y, Kagamiyama H", 1991,
        "Tyr225 in aspartate aminotransferase: contribution of the hydrogen bond between "
        "Tyr225 and coenzyme to the catalytic reaction",
        "The Journal of Biochemistry", "109", "570-576",
        "10.1093/oxfordjournals.jbchem.a123421"),
    "higaki1991": Reference(
        "Higaki T, Tanase S, Nagashima F, Morino Y, Scott AI, Williams HJ, Stolowich NJ", 1991,
        "Porcine cytosolic aspartate aminotransferase reconstituted with "
        "[4'-13C]pyridoxal phosphate. pH and ligand-induced changes of the coenzyme "
        "observed by carbon-13 NMR spectroscopy",
        "Biochemistry", "30", "2519-2526",
        "10.1021/bi00223a032"),
    "sharif2007": Reference(
        "Sharif S, Huot MC, Tolstoy PM, Toney MD, Jonsson KHM, Limbach HH", 2007,
        "15N nuclear magnetic resonance studies of acid-base properties of "
        "pyridoxal-5'-phosphate aldimines in aqueous solution",
        "Journal of Physical Chemistry B", "111", "3869-3876",
        "10.1021/jp067334g"),
    "cook1992": Reference(
        "Cook PF, Hara S, Nalabolu S, Schnackerz KD", 1992,
        "pH dependence of the absorbance and 31P NMR spectra of O-acetylserine "
        "sulfhydrylase in the absence and presence of O-acetyl-L-serine",
        "Biochemistry", "31", "2298-2303",
        "10.1021/bi00123a013"),
    "aitken2003a": Reference(
        "Aitken SM, Kirsch JF", 2003,
        "Kinetics of the yeast cystathionine beta-synthase forward and reverse "
        "reactions: continuous assays and the equilibrium constant for the reaction",
        "Biochemistry", "42", "571-578",
        "10.1021/bi026681n"),
    "aitken2003b": Reference(
        "Aitken SM, Kim DH, Kirsch JF", 2003,
        "Escherichia coli cystathionine gamma-synthase does not obey ping-pong "
        "kinetics. Novel continuous assays for the elimination and substitution reactions",
        "Biochemistry", "42", "11297-11306",
        "10.1021/bi035107o"),
    "caulkins2014": Reference(
        "Caulkins BG, Bastin B, Yang C, Neubauer TJ, Young RP, Hilario E, Huang YM, "
        "Chang CA, Fan L, Dunn MF, Marsella MJ, Mueller LJ", 2014,
        "Protonation states of the tryptophan synthase internal aldimine active site "
        "from solid-state NMR spectroscopy: direct observation of the protonated "
        "Schiff base linkage to pyridoxal-5'-phosphate",
        "Journal of the American Chemical Society", "136", "12824-12827",
        "10.1021/ja506267d"),
    "eliot2002": Reference(
        "Eliot AC, Kirsch JF", 2002,
        "Modulation of the internal aldimine pKa's of 1-aminocyclopropane-1-carboxylate "
        "synthase and aspartate aminotransferase by specific active site residues",
        "Biochemistry", "41", "3836-3842",
        "10.1021/bi016084l"),
    "phillips2010": Reference(
        "Phillips RS, Lima S, Khristoforov R, Sudararaju B", 2010,
        "Insights into the mechanism of Pseudomonas dacunhae aspartate "
        "beta-decarboxylase from rapid-scanning stopped-flow kinetics",
        "Biochemistry", "49", "5066-5073",
        "10.1021/bi100272g"),
    "chang1985": Reference(
        "Chang YC, Graves DJ", 1985,
        "Use of 6-fluoroderivatives of pyridoxal and pyridoxal phosphate in the study "
        "of the coenzyme function in glycogen phosphorylase",
        "Journal of Biological Chemistry", "260", "2709-2714",
        "10.1016/S0021-9258(18)89419-4"),
    "dajnowicz2017": Reference(
        "Dajnowicz S, Johnston RC, Parks JM, Blakeley MP, Keen DA, Weiss KL, Gerlits O, "
        "Kovalevsky A, Mueser TC", 2017,
        "Direct visualization of critical hydrogen atoms in a pyridoxal 5'-phosphate enzyme",
        "Nature Communications", "8", "955",
        "10.1038/s41467-017-01060-y"),
    # --- Heme c ----------------------------------------------------------------
    "bowman2008": Reference(
        "Bowman SEJ, Bren KL", 2008,
        "The chemistry and biochemistry of heme c: functional bases for covalent "
        "attachment",
        "Natural Product Reports", "25", "1118-1130",
        "10.1039/b717196j"),
    "kranz2009": Reference(
        "Kranz RG, Richard-Fogal C, Taylor JS, Frawley ER", 2009,
        "Cytochrome c biogenesis: mechanisms for covalent modifications and trafficking "
        "of heme and for heme-iron redox control",
        "Microbiology and Molecular Biology Reviews", "73", "510-528",
        "10.1128/MMBR.00001-09"),
    # --- Esters and sulfonium -------------------------------------------------
    "fiedler2000": Reference(
        "Fiedler TJ, Davey CA, Fenna RE", 2000,
        "X-ray crystal structure and characterization of halide-binding sites of "
        "human myeloperoxidase at 1.8 Å resolution",
        "Journal of Biological Chemistry", "275", "11964-11971",
        "10.1074/jbc.275.16.11964"),
    "kooter1999a": Reference(
        "Kooter IM, Moguilevsky N, Bollen A, Sijtsema NM, Otto C, Dekker HL, Wever R", 1999,
        "Characterization of the Asp94 and Glu242 mutants in myeloperoxidase, the "
        "residues linking the heme group via ester bonds",
        "European Journal of Biochemistry", "264", "211-217",
        "10.1046/j.1432-1327.1999.00606.x"),
    "kooter1999b": Reference(
        "Kooter IM, Moguilevsky N, Bollen A, van der Veen LA, Otto C, Dekker HL, Wever R", 1999,
        "The sulfonium ion linkage in myeloperoxidase",
        "Journal of Biological Chemistry", "274", "26794-26802",
        "10.1074/jbc.274.38.26794"),
    "white1996": Reference(
        "White A, Tull D, Johns K, Withers SG, Rose DR", 1996,
        "Crystallographic observation of a covalent catalytic intermediate in a "
        "β-glycosidase",
        "Nature Structural Biology", "3", "149-154",
        "10.1038/nsb0296-149"),
    # --- Covalent inhibitors ------------------------------------------------------
    "groll2006": Reference(
        "Groll M, Berkers CR, Ploegh HL, Ovaa H", 2006,
        "Crystal structure of the boronic acid-based proteasome inhibitor bortezomib "
        "in complex with the yeast 20S proteasome",
        "Structure", "14", "451-456",
        "10.1016/j.str.2005.11.019"),
    "singh2011": Reference(
        "Singh J, Petter RC, Baillie TA, Whitty A", 2011,
        "The resurgence of covalent drugs",
        "Nature Reviews Drug Discovery", "10", "307-317",
        "10.1038/nrd3410"),
}


def format_reference(key: str) -> str:
    """Return a one-line human readable citation for ``key``."""
    ref = REFERENCES[key]
    parts = [f"{ref.authors} ({ref.year}). {ref.title}. {ref.source}"]
    if ref.volume:
        parts.append(f" {ref.volume}")
    if ref.pages:
        parts.append(f", {ref.pages}" if ref.volume else f" {ref.pages}")
    text = "".join(parts) + "."
    if ref.doi:
        text += f" doi:{ref.doi}"
    if ref.url:
        text += f" {ref.url}"
    return text


def cite(keys: tuple[str, ...] | list[str]) -> str:
    """Short author-year citation, e.g. ``"Finucane et al. 1989; Baker & Hubbard 1984"``."""
    out = []
    for key in keys:
        ref = REFERENCES[key]
        first = ref.authors.split(",")[0].split()[0]
        n_authors = ref.authors.count(",") + 1
        if n_authors == 1:
            out.append(f"{first} {ref.year}")
        elif n_authors == 2:
            second = ref.authors.split(",")[1].split()[0]
            out.append(f"{first} & {second} {ref.year}")
        else:
            out.append(f"{first} et al. {ref.year}")
    return "; ".join(out)

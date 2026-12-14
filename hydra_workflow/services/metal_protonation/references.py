"""
Bibliography of the metal-site rules.

Every :class:`~hydra_workflow.services.metal_protonation.rules.Rule` cites one
or more keys of :data:`REFERENCES`. The same dictionary is used to typeset the
bibliography of the PDF document (docs/metal_rules), so code and documentation
cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Reference", "REFERENCES", "format_reference", "cite"]


@dataclass(frozen=True)
class Reference:
    """A bibliographic record.

    Attributes
    ----------
    authors
        Author list in "Surname AB, Surname CD" form.
    year
        Year of the issue in which the work appeared.
    title
        Title of the article, chapter or book.
    source
        Journal name, or publisher for books.
    volume, pages
        Volume and page range or article number (empty for books).
    doi
        Digital Object Identifier, if any.
    kind
        ``"article"``, ``"book"`` or ``"database"`` (online compilation,
        identified by ``url``).
    url
        Address of an online resource (databases only).
    """

    authors: str
    year: int
    title: str
    source: str
    volume: str = ""
    pages: str = ""
    doi: str = ""
    kind: str = "article"
    url: str = ""


REFERENCES: dict[str, Reference] = {
    # --- Metal-site geometry and validation ---------------------------------
    "harding1999": Reference(
        "Harding MM", 1999,
        "The geometry of metal-ligand interactions relevant to proteins",
        "Acta Crystallographica Section D", "55", "1432-1443",
        "10.1107/S0907444999007374"),
    "harding2001": Reference(
        "Harding MM", 2001,
        "Geometry of metal-ligand interactions in proteins",
        "Acta Crystallographica Section D", "57", "401-411",
        "10.1107/S0907444900019168"),
    "harding2004": Reference(
        "Harding MM", 2004,
        "The architecture of metal coordination groups in proteins",
        "Acta Crystallographica Section D", "60", "849-859",
        "10.1107/S0907444904004081"),
    "harding2006": Reference(
        "Harding MM", 2006,
        "Small revisions to predicted distances around metal sites in proteins",
        "Acta Crystallographica Section D", "62", "678-682",
        "10.1107/S0907444906014594"),
    "harding2010": Reference(
        "Harding MM, Nowicki MW, Walkinshaw MD", 2010,
        "Metals in protein structures: a review of their principal features",
        "Crystallography Reviews", "16", "247-302",
        "10.1080/0889311X.2010.485616"),
    "zheng2017": Reference(
        "Zheng H, Cooper DR, Porebski PJ, Shabalin IG, Handing KB, Minor W", 2017,
        "CheckMyMetal: a macromolecular metal-binding validation tool",
        "Acta Crystallographica Section D", "73", "223-233",
        "10.1107/S2059798317001061"),
    "cordero2008": Reference(
        "Cordero B, Gómez V, Platero-Prats AE, Revés M, Echeverría J, "
        "Cremades E, Barragán F, Alvarez S", 2008,
        "Covalent radii revisited",
        "Dalton Transactions", "", "2832-2838",
        "10.1039/b801115j"),
    "chakrabarti1990a": Reference(
        "Chakrabarti P", 1990,
        "Interaction of metal ions with carboxylic and carboxamide groups in protein "
        "structures",
        "Protein Engineering", "4", "49-56",
        "10.1093/protein/4.1.49"),
    "chakrabarti1990b": Reference(
        "Chakrabarti P", 1990,
        "Geometry of interaction of metal ions with histidine residues in protein "
        "structures",
        "Protein Engineering", "4", "57-63",
        "10.1093/protein/4.1.57"),
    "kirberger2010": Reference(
        "Kirberger M, Wang X, Zhao K, Tang S, Chen G, Yang JJ", 2010,
        "Integration of diverse research methods to analyze and engineer Ca2+-binding "
        "proteins: from prediction to production",
        "Current Bioinformatics", "5", "68-80",
        "10.2174/157489310790596358"),
    "grabarek2011": Reference(
        "Grabarek Z", 2011,
        "Insights into modulation of calcium signaling by magnesium in calmodulin, "
        "troponin C and related EF-hand proteins",
        "Biochimica et Biophysica Acta - Molecular Cell Research", "1813", "913-921",
        "10.1016/j.bbamcr.2011.01.017"),
    "einspahr1981": Reference(
        "Einspahr H, Bugg CE", 1981,
        "The geometry of calcium carboxylate interactions in crystalline complexes",
        "Acta Crystallographica Section B", "37", "1044-1052",
        "10.1107/S0567740881005037"),
    "kirberger2008": Reference(
        "Kirberger M, Wang X, Deng H, Yang W, Chen G, Yang JJ", 2008,
        "Statistical analysis of structural characteristics of protein Ca2+-binding sites",
        "Journal of Biological Inorganic Chemistry", "13", "1169-1181",
        "10.1007/s00775-008-0402-7"),
    "engh1991": Reference(
        "Engh RA, Huber R", 1991,
        "Accurate bond and angle parameters for X-ray protein structure "
        "refinement",
        "Acta Crystallographica Section A", "47", "392-400",
        "10.1107/S0108767391001071"),
    "shannon1976": Reference(
        "Shannon RD", 1976,
        "Revised effective ionic radii and systematic studies of interatomic "
        "distances in halides and chalcogenides",
        "Acta Crystallographica Section A", "32", "751-767",
        "10.1107/S0567739476001551"),
    # --- General bioinorganic chemistry -------------------------------------
    "holm1996": Reference(
        "Holm RH, Kennepohl P, Solomon EI", 1996,
        "Structural and functional aspects of metal sites in biology",
        "Chemical Reviews", "96", "2239-2314",
        "10.1021/cr9500390"),
    "dudev2003": Reference(
        "Dudev T, Lim C", 2003,
        "Principles governing Mg, Ca, and Zn binding and selectivity in proteins",
        "Chemical Reviews", "103", "773-788",
        "10.1021/cr020467n"),
    "baes1976": Reference(
        "Baes CF Jr, Mesmer RE", 1976,
        "The Hydrolysis of Cations",
        "John Wiley & Sons, New York", kind="book"),
    "brown2016": Reference(
        "Brown PL, Ekberg C", 2016,
        "Hydrolysis of Metal Ions",
        "Wiley-VCH, Weinheim", kind="book"),
    "nectar2024": Reference(
        "NECTAR Working Group 1 (COST Action CA18202)", 2024,
        "Metal hydrolysis and associated equilibrium constants",
        "Equilibrium data, online compilation (accessed 1 December 2026)",
        kind="database",
        url="https://equilibriumdata.github.io/hydrolysis.html"),
    "ballinger1960": Reference(
        "Ballinger P, Long FA", 1960,
        "Acid ionization constants of alcohols. II. Acidities of some "
        "substituted methanols and related compounds",
        "Journal of the American Chemical Society", "82", "795-798",
        "10.1021/ja01489a008"),
    "gonzalez2018": Reference(
        "Gonzalez P, Bossak K, Stefaniak E, Hureau C, Raibaut L, Bal W, Faller P", 2018,
        "N-terminal Cu-binding motifs (Xxx-Zzz-His, Xxx-His) and their derivatives: "
        "chemistry, biology and medicinal applications",
        "Chemistry - A European Journal", "24", "8029-8041",
        "10.1002/chem.201705398"),
    "amacher2015": Reference(
        "Amacher JF, Zhong F, Lisi GP, Zhu MQ, Alden SL, Hoke KR, Madden DR, Pletneva EV", 2015,
        "A compact structure of cytochrome c trapped in a lysine-ligated state: loop "
        "refolding and functional implications of a conformational switch",
        "Journal of the American Chemical Society", "137", "8435-8449",
        "10.1021/jacs.5b01493"),
    "weinkam2008": Reference(
        "Weinkam P, Zimmermann J, Sagle LB, Matsuda S, Dawson PE, Wolynes PG, Romesberg FE", 2008,
        "Characterization of alkaline transitions in ferricytochrome c using "
        "carbon-deuterium infrared probes",
        "Biochemistry", "47", "13470-13480",
        "10.1021/bi801223n"),
    "bonastre2026": Reference(
        "Bonastre-Sabater I, Lopera A, Blasco S, Llinares JM, Inclán M, Doménech-Carbó A, "
        "García-España E, Clares MP", 2026,
        "Scorpiand pyrazole azacyclophanes: synthesis, protonation behavior, and Cu2+ "
        "coordination chemistry",
        "Inorganic Chemistry", "65", "20898-20912",
        "10.1021/acs.inorgchem.6c02243"),
    "christianson1999": Reference(
        "Christianson DW, Cox JD", 1999,
        "Catalysis by metal-activated hydroxide in zinc and manganese "
        "metalloenzymes",
        "Annual Review of Biochemistry", "68", "33-57",
        "10.1146/annurev.biochem.68.1.33"),
    # --- Cysteine / zinc sites ----------------------------------------------
    "dudev2002": Reference(
        "Dudev T, Lim C", 2002,
        "Factors governing the protonation state of cysteines in proteins: "
        "an ab initio/CDM study",
        "Journal of the American Chemical Society", "124", "6759-6766",
        "10.1021/ja012620l"),
    "simonson2002": Reference(
        "Simonson T, Calimet N", 2002,
        "Cys(x)His(y)-Zn2+ interactions: thiol vs. thiolate coordination",
        "Proteins: Structure, Function, and Bioinformatics", "49", "37-48",
        "10.1002/prot.10200"),
    "peters2010": Reference(
        "Peters MB, Yang Y, Wang B, Füsti-Molnár L, Weaver MN, Merz KM Jr", 2010,
        "Structural survey of zinc-containing proteins and development of the "
        "zinc AMBER force field (ZAFF)",
        "Journal of Chemical Theory and Computation", "6", "2935-2947",
        "10.1021/ct1002626"),
    "beinert1997": Reference(
        "Beinert H, Holm RH, Münck E", 1997,
        "Iron-sulfur clusters: nature's modular, multipurpose structures",
        "Science", "277", "653-659",
        "10.1126/science.277.5326.653"),
    # --- Histidine ------------------------------------------------------------
    "martin1974": Reference(
        "Martin RB", 1974,
        "Pyrrole hydrogen ionization of imidazole derivatives in metal ion "
        "complexes and carbonic anhydrase",
        "Proceedings of the National Academy of Sciences USA", "71",
        "4346-4347",
        "10.1073/pnas.71.11.4346"),
    "richardson1975": Reference(
        "Richardson J, Thomas KA, Rubin BH, Richardson DC", 1975,
        "Crystal structure of bovine Cu,Zn superoxide dismutase at 3 A "
        "resolution: chain tracing and metal ligands",
        "Proceedings of the National Academy of Sciences USA", "72",
        "1349-1353",
        "10.1073/pnas.72.4.1349"),
    "hart1999": Reference(
        "Hart PJ, Balbirnie MM, Ogihara NL, Nersissian AM, Weiss MS, "
        "Valentine JS, Eisenberg D", 1999,
        "A structure-based mechanism for copper-zinc superoxide dismutase",
        "Biochemistry", "38", "2167-2178",
        "10.1021/bi982284u"),
    # --- Amide nitrogen / N-terminus ------------------------------------------
    "sigel1982": Reference(
        "Sigel H, Martin RB", 1982,
        "Coordinating properties of the amide bond. Stability and structure of "
        "metal ion complexes of peptides and related ligands",
        "Chemical Reviews", "82", "385-426",
        "10.1021/cr00050a003"),
    "harford1997": Reference(
        "Harford C, Sarkar B", 1997,
        "Amino terminal Cu(II)- and Ni(II)-binding (ATCUN) motif of proteins "
        "and peptides: metal binding, DNA cleavage, and other properties",
        "Accounts of Chemical Research", "30", "123-130",
        "10.1021/ar9501535"),
    "barondeau2004": Reference(
        "Barondeau DP, Kassmann CJ, Bruns CK, Tainer JA, Getzoff ED", 2004,
        "Nickel superoxide dismutase structure and mechanism",
        "Biochemistry", "43", "8038-8047",
        "10.1021/bi0496081"),
    "wuerges2004": Reference(
        "Wuerges J, Lee JW, Yim YI, Yim HS, Kang SO, Djinović Carugo K", 2004,
        "Crystal structure of nickel-containing superoxide dismutase reveals "
        "another type of active site",
        "Proceedings of the National Academy of Sciences USA", "101",
        "8569-8574",
        "10.1073/pnas.0308514101"),
    "huang1997": Reference(
        "Huang W, Jia J, Cummings J, Nelson M, Schneider G, Lindqvist Y", 1997,
        "Crystal structure of nitrile hydratase reveals a novel iron centre in "
        "a novel fold",
        "Structure", "5", "691-699",
        "10.1016/S0969-2126(97)00223-2"),
    "harrop2004": Reference(
        "Harrop TC, Mascharak PK", 2004,
        "Fe(III) and Co(III) centers with carboxamido nitrogen and modified "
        "sulfur coordination: lessons learned from nitrile hydratase",
        "Accounts of Chemical Research", "37", "253-260",
        "10.1021/ar0301532"),
    "pal2023": Reference(
        "Pal P, Schafer MG, Hendrich MP, Ryabov AD, Collins TJ", 2023,
        "The mechanism of formation of active Fe-TAMLs using HClO enlightens design "
        "for maximizing catalytic activity at environmentally optimal, circumneutral pH",
        "Inorganic Chemistry", "62", "5586-5592",
        "10.1021/acs.inorgchem.3c00104"),
    "kovacs2004": Reference(
        "Kovacs JA", 2004,
        "Synthetic analogues of cysteinate-ligated non-heme iron and "
        "non-corrinoid cobalt enzymes",
        "Chemical Reviews", "104", "825-848",
        "10.1021/cr020619e"),
    "miyanaga2001": Reference(
        "Miyanaga A, Fushinobu S, Ito K, Wakagi T", 2001,
        "Crystal structure of cobalt-containing nitrile hydratase",
        "Biochemical and Biophysical Research Communications", "288",
        "1169-1174",
        "10.1006/bbrc.2001.5897"),
    "arakawa2007": Reference(
        "Arakawa T, Kawano Y, Kataoka S, Katayama Y, Kamiya N, Yohda M, Odaka M", 2007,
        "Structure of thiocyanate hydrolase: a new nitrile hydratase family protein with a "
        "novel five-coordinate cobalt(III) center",
        "Journal of Molecular Biology", "366", "1497-1509",
        "10.1016/j.jmb.2006.12.011"),
    # --- Tyrosinate -----------------------------------------------------------
    "anderson1987": Reference(
        "Anderson BF, Baker HM, Dodson EJ, Norris GE, Rumball SV, Waters JM, "
        "Baker EN", 1987,
        "Structure of human lactoferrin at 3.2-A resolution",
        "Proceedings of the National Academy of Sciences USA", "84",
        "1769-1773",
        "10.1073/pnas.84.7.1769"),
    "desimone2024": Reference(
        "De Simone G, di Masi A, Sbardella D, Ascenzi P, Coletta M", 2024,
        "Nitric oxide binding geometry in heme-proteins: relevance for signal "
        "transduction",
        "Antioxidants", "13", "666",
        "10.3390/antiox13060666"),
    "yamada2019": Reference(
        "Yamada T, Yano N, Hosoya T, Kusaka K", 2019,
        "Single-crystal time-of-flight neutron Laue methods: application to manganese "
        "catalase from Thermus thermophilus HB27",
        "Journal of Applied Crystallography", "52", "972-983",
        "10.1107/S1600576719010239"),
    "mangani1992": Reference(
        "Mangani S, Håkansson K", 1992,
        "Crystallographic studies of the binding of protonated and unprotonated "
        "inhibitors to carbonic anhydrase using hydrogen sulphide and nitrate anions",
        "European Journal of Biochemistry", "210", "867-871",
        "10.1111/j.1432-1033.1992.tb17490.x"),
    "zamocky2008": Reference(
        "Zamocky M, Furtmüller PG, Obinger C", 2008,
        "Evolution of catalases from bacteria to humans",
        "Antioxidants & Redox Signaling", "10", "1527-1548",
        "10.1089/ars.2008.2046"),
    "whittaker1993": Reference(
        "Whittaker MM, Whittaker JW", 1993,
        "Ligand interactions with galactose oxidase: mechanistic insights",
        "Biophysical Journal", "64", "762-772",
        "10.1016/S0006-3495(93)81437-1"),
    "odell2017": Reference(
        "O'Dell WB, Agarwal PK, Meilleur F", 2017,
        "Oxygen activation at the active site of a fungal lytic polysaccharide "
        "monooxygenase",
        "Angewandte Chemie International Edition", "56", "767-770",
        "10.1002/anie.201610502"),
    "kras2024": Reference(
        "Kras EA, Cineus R, Crawley MR, Morrow JR", 2024,
        "Macrocyclic complexes of Fe(III) with mixed hydroxypropyl and phenolate or "
        "amide pendants as T1 MRI probes",
        "Dalton Transactions", "53", "4154-4164",
        "10.1039/d3dt04013e"),
    # --- Hydroxyl groups ------------------------------------------------------
    "kimura1990": Reference(
        "Kimura E, Shiota T, Koike T, Shiro M, Kodama M", 1990,
        "A zinc(II) complex of 1,5,9-triazacyclododecane ([12]aneN3) as a model "
        "for carbonic anhydrase",
        "Journal of the American Chemical Society", "112", "5805-5811",
        "10.1021/ja00171a020"),
    "kimura1991": Reference(
        "Kimura E, Koike T", 1991,
        "Macrocyclic polyamines as a probe for equilibrium study of the acid "
        "functions of zinc(II) ion in hydrolysis enzymes",
        "Comments on Inorganic Chemistry", "11", "285-301",
        "10.1080/02603599108035829"),
    "kimura1994": Reference(
        "Kimura E, Nakamura I, Koike T, Shionoya M, Kodama Y, Ikeda T, Shiro M", 1994,
        "Carboxyester hydrolysis promoted by a new zinc(II) macrocyclic triamine "
        "complex with an alkoxide pendant: a model study for the serine "
        "alkoxide nucleophile in zinc enzymes",
        "Journal of the American Chemical Society", "116", "4764-4771",
        "10.1021/ja00090a024"),
    "diezcastellnou2019": Reference(
        "Diez-Castellnou M, Salassa G, Mancin F, Scrimin P", 2019,
        "The Zn(II)-1,4,7-trimethyl-1,4,7-triazacyclononane complex: a monometallic "
        "catalyst active in two protonation states",
        "Frontiers in Chemistry", "7", "469",
        "10.3389/fchem.2019.00469"),
    "kim1991": Reference(
        "Kim EE, Wyckoff HW", 1991,
        "Reaction mechanism of alkaline phosphatase based on crystal "
        "structures. Two-metal ion catalysis",
        "Journal of Molecular Biology", "218", "449-464",
        "10.1016/0022-2836(91)90724-K"),
    "coleman1992": Reference(
        "Coleman JE", 1992,
        "Structure and mechanism of alkaline phosphatase",
        "Annual Review of Biophysics and Biomolecular Structure", "21",
        "441-483",
        "10.1146/annurev.bb.21.060192.002301"),
    # --- Water / hydroxide ----------------------------------------------------
    "wilcox1996": Reference(
        "Wilcox DE", 1996,
        "Binuclear metallohydrolases",
        "Chemical Reviews", "96", "2435-2458",
        "10.1021/cr950043b"),
    "kovalevsky2010": Reference(
        "Kovalevsky AY, Hanson L, Fisher SZ, Mustyakimov M, Mason SA, "
        "Forsyth VT, Blakeley MP, Keen DA, Wagner T, Carrell HL, Katz AK, "
        "Glusker JP, Langan P", 2010,
        "Metal ion roles and the movement of hydrogen during reaction "
        "catalyzed by D-xylose isomerase: a joint X-ray and neutron "
        "diffraction study",
        "Structure", "18", "688-699",
        "10.1016/j.str.2010.03.011"),
    "mitic2006": Reference(
        "Mitić N, Smith SJ, Neves A, Guddat LW, Gahan LR, Schenk G", 2006,
        "The catalytic mechanisms of binuclear metallohydrolases",
        "Chemical Reviews", "106", "3338-3363",
        "10.1021/cr050318f"),
    "meini2015": Reference(
        "Meini MR, Llarrull LI, Vila AJ", 2015,
        "Overcoming differences: the catalytic mechanism of metallo-β-lactamases",
        "FEBS Letters", "589", "3419-3432",
        "10.1016/j.febslet.2015.08.015"),
    "kanyo1996": Reference(
        "Kanyo ZF, Scolnick LR, Ash DE, Christianson DW", 1996,
        "Structure of a unique binuclear manganese cluster in arginase",
        "Nature", "383", "554-557",
        "10.1038/383554a0"),
    "sanna2005": Reference(
        "Sanna MT, Manconi B, Castagnola M, Giardina B, Masia D, Messana I, Olianas A, "
        "Patamia M, Petruzzelli R, Pellegrini M", 2005,
        "Functional and structural characterization of the myoglobin from the polychaete "
        "Ophelia bicornis",
        "Biochemical Journal", "389", "497-505",
        "10.1042/bj20050267"),
    "frankenfield2021": Reference(
        "Frankenfield K, Marchany-Rivera D, Flanders KG, Cruz-Balberdy A, Lopez-Garriga J, "
        "Cerda JF", 2021,
        "Fluoride binding to characteristic heme-pocket centers: insights into ligand stability",
        "Journal of Inorganic Biochemistry", "224", "111578",
        "10.1016/j.jinorgbio.2021.111578"),
    "derevenkov2022": Reference(
        "Dereven'kov IA, Sakharova ES, Osokin VS, Makarov SV", 2022,
        "Aquacobalamin accelerates Orange II destruction by peroxymonosulfate via the "
        "transient formation of secocorrinoid: a mechanistic study",
        "International Journal of Molecular Sciences", "23", "11907",
        "10.3390/ijms231911907"),
    # --- Ligands --------------------------------------------------------------
    "krishnamurthy2008": Reference(
        "Krishnamurthy VM, Kaufman GK, Urbach AR, Gitlin I, Gudiksen KL, "
        "Weibel DB, Whitesides GM", 2008,
        "Carbonic anhydrase as a model for biophysical and physical-organic "
        "studies of proteins and protein-ligand binding",
        "Chemical Reviews", "108", "946-1051",
        "10.1021/cr050262p"),
    "jacobsen2007": Reference(
        "Jacobsen FE, Lewis JA, Cohen SM", 2007,
        "The design of inhibitors for medicinally relevant metalloproteins",
        "ChemMedChem", "2", "152-171",
        "10.1002/cmdc.200600204"),
    "wu2011": Reference(
        "Wu R, Lu Z, Cao Z, Zhang Y", 2011,
        "Zinc chelation with hydroxamate in histone deacetylases modulated by water access "
        "to the linker binding channel",
        "Journal of the American Chemical Society", "133", "6110-6113",
        "10.1021/ja111104p"),
    "chen2014": Reference(
        "Chen K, Zhang X, Wu YD, Wiest O", 2014,
        "Inhibition and mechanism of HDAC8 revisited",
        "Journal of the American Chemical Society", "136", "11636-11643",
        "10.1021/ja501548p"),
    "singh2014": Reference(
        "Singh RK, Suzuki T, Mandal T, Balsubramanian N, Haldar M, Mueller DJ, Strode JA, "
        "Cook G, Mallik S, Srivastava DK", 2014,
        "Thermodynamics of binding of structurally similar ligands to histone deacetylase 8 "
        "sheds light on challenges in the rational design of potent and isozyme-selective "
        "inhibitors of the enzyme",
        "Biochemistry", "53", "7445-7458",
        "10.1021/bi500711x"),
    "parker1999": Reference(
        "Parker MH, Lunney EA, Ortwine DF, Pavlovsky AG, Humblet C, Brouillette CG", 1999,
        "Analysis of the binding of hydroxamic acid and carboxylic acid inhibitors to the "
        "stromelysin-1 (matrix metalloproteinase-3) catalytic domain by isothermal titration "
        "calorimetry",
        "Biochemistry", "38", "13592-13601",
        "10.1021/bi991222g"),
    "sigel2005": Reference(
        "Sigel H, Griesser R", 2005,
        "Nucleoside 5'-triphosphates: self-association, acid-base, and "
        "metal ion-binding properties in solution",
        "Chemical Society Reviews", "34", "875-900",
        "10.1039/b505986k"),
    "jabri1995": Reference(
        "Jabri E, Carr MB, Hausinger RP, Karplus PA", 1995,
        "The crystal structure of urease from Klebsiella aerogenes",
        "Science", "268", "998-1004",
        "10.1126/science.7754395"),
    # --- Protonation / hydrogen placement tools --------------------------------
    "word1999": Reference(
        "Word JM, Lovell SC, Richardson JS, Richardson DC", 1999,
        "Asparagine and glutamine: using hydrogen atom contacts in the choice "
        "of side-chain amide orientation",
        "Journal of Molecular Biology", "285", "1735-1747",
        "10.1006/jmbi.1998.2401"),
    "weichenberger2006": Reference(
        "Weichenberger CX, Sippl MJ", 2006,
        "NQ-Flipper: validation and correction of asparagine/glutamine amide "
        "rotamers in protein crystal structures",
        "Bioinformatics", "22", "1397-1398",
        "10.1093/bioinformatics/btl128"),
    "bietz2014": Reference(
        "Bietz S, Urbaczek S, Schulz B, Rarey M", 2014,
        "Protoss: a holistic approach to predict tautomers and protonation "
        "states in protein-ligand complexes",
        "Journal of Cheminformatics", "6", "12",
        "10.1186/1758-2946-6-12"),
    "labute2009": Reference(
        "Labute P", 2009,
        "Protonate3D: assignment of ionization states and hydrogen coordinates "
        "to macromolecular structures",
        "Proteins: Structure, Function, and Bioinformatics", "75", "187-205",
        "10.1002/prot.22234"),
    "li2013": Reference(
        "Li P, Roberts BP, Chakravorty DK, Merz KM Jr", 2013,
        "Rational design of particle mesh Ewald compatible Lennard-Jones "
        "parameters for +2 metal cations in explicit solvent",
        "Journal of Chemical Theory and Computation", "9", "2733-2748",
        "10.1021/ct400146w"),
    "kunzmann2022": Reference(
        "Kunzmann P, Anter JM, Hamacher K", 2022,
        "Adding hydrogen atoms to molecular models via fragment superimposition",
        "Algorithms for Molecular Biology", "17", "7",
        "10.1186/s13015-022-00215-x"),
    "kunzmann2023": Reference(
        "Kunzmann P, Müller TD, Greil M, Krumbach JH, Anter JM, Bauer D, "
        "Islam F, Hamacher K", 2023,
        "Biotite: new tools for a versatile Python bioinformatics library",
        "BMC Bioinformatics", "24", "236",
        "10.1186/s12859-023-05345-6"),
    "gasteiger1980": Reference(
        "Gasteiger J, Marsili M", 1980,
        "Iterative partial equalization of orbital electronegativity - a rapid "
        "access to atomic charges",
        "Tetrahedron", "36", "3219-3228",
        "10.1016/0040-4020(80)80168-2"),
    "wojdyr2022": Reference(
        "Wojdyr M", 2022,
        "GEMMI: a library for structural biology",
        "Journal of Open Source Software", "7", "4200",
        "10.21105/joss.04200"),
    # --- Chemical Component Dictionary / PDBx ----------------------------------
    "westbrook2015": Reference(
        "Westbrook JD, Shao C, Feng Z, Zhuravleva M, Velankar S, Young J", 2015,
        "The chemical component dictionary: complete descriptions of "
        "constituent molecules in experimentally determined 3D macromolecules "
        "in the Protein Data Bank",
        "Bioinformatics", "31", "1274-1278",
        "10.1093/bioinformatics/btu789"),
    "lide2003": Reference(
        "Lide DR (ed.)", 2003,
        "CRC Handbook of Chemistry and Physics, 84th edition",
        "CRC Press, Boca Raton", kind="book"),
    # --- Neutron scattering ------------------------------------------------------
    "sears1992": Reference(
        "Sears VF", 1992,
        "Neutron scattering lengths and cross sections",
        "Neutron News", "3", "26-37",
        "10.1080/10448639208218770"),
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
    """Short author-year citation, e.g. ``"Harding 2006; Holm et al. 1996"``."""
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

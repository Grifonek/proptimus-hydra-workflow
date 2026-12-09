"""
Selection of the extended validation set of the covalent-anchor rules.

The extended set tests on deposited structures the branches of the rules that
the validation set of the regression inputs does not reach, and holds the
structures of the literature test of rule L3 (the types and the expected
results are in ``data/extended/expectations.json``, written before the
workflow was run). It is not part of the regression check. This script needs
network access (RCSB search and data services, file download). It writes
``data/extended/selection.json`` and the deposited mmCIF files
``data/extended/<ID>.cif.gz``; ``extended_validation.py`` runs the workflow on
them and checks the expectations.

Selection, the same for every type:

1. Search (RCSB search service): X-ray structures with a resolution of at most
   MAX_RESOLUTION, one model, no deposited hydrogens, at most MAX_ATOMS atoms
   and a polymer instance with the RCSB feature LIGAND_COVALENT_LINKAGE.
2. Links (RCSB data service, rcsb_nonpolymer_struct_conn of every non-polymer
   instance): covalent bonds between an atom of a canonical amino acid and an
   atom of a non-polymer component, both without alternate location, within the
   asymmetric unit. The chemistry of the partner atom is taken from biotite's
   bundled CCD, as in the rules. Types:

   aldehyde_ser    Ser OG, Thr OG1, Tyr OH - carbon with C=O and one H whose
                   deposited bond to that O is at least ALDEHYDE_MIN_CO (hemiacetal)
   aldehyde_cys    Cys SG - the same (hemithioacetal)
   acyl_formyl     Ser OG, Thr OG1, Tyr OH, Cys SG - carbon with C=O and one H
                   whose deposited bond to that O is at most ACYL_MAX_CO (the
                   acyl carbon of an acyl-enzyme defined as a formyl group)
   nitrile_cys     Cys SG - carbon with C#N
   heme_c_hec      Cys SG - CAB/CAC of HEC
   heme_c_hem      Cys SG - CAB/CAC of HEM
   his_nd1_flavin  His ND1 - C8M of a flavin (component with C8M, C8, N5, N10, C4X)
   his_ne2_flavin  His NE2 - C8M of a flavin
   his_metal       His ring N - any partner, the other ring N in a deposited
                   metal-coordination row
   his_other       His ring N - any other partner
   amine_multi     Lys NZ or backbone N with two or more partners
   amine_other     Lys NZ or backbone N - partner atom other than C, S, P (no metal)

3. Ranking within a type: resolution, then number of atoms, then PDB ID. One
   entry per protein (UniProt accession of the anchored chain, else its
   description); for partners that are not cofactors of one kind (all types
   except heme and flavin) also one entry per partner component. Entries of
   the regression inputs and of the literature test are excluded.
4. The first PER_TYPE entries whose deposited file confirms the link are kept:
   the _struct_conn row (covale) is present, both atoms exist without
   alternate location, the deposited link length lies within the limits of
   rule D1 (a longer "covalent" row, e.g. a salt bridge, never reaches the
   rules P and L tested here), the atoms of the reacting group exist (carbonyl
   O, nitrile N, CBB/CBC and C3B/C3C of the heme, C8 of the flavin), the
   deposited C-O bond of a formyl carbon decides between aldehyde adduct and
   acyl (the limits lie between the C=O and C-O lengths of Allen et al. 1987;
   in between the link is dropped) and a backbone N is N-terminal (no C of
   another residue within 2.0 A).

Every link of a type found in a selected entry is recorded, also of types the
entry was not selected for; extended_validation.py checks all of them. The
selection records the SHA-256 of expectations.json, so a change of the
expectations after the selection can be detected. The search statistics count
the carbons with C=O and one H of both kinds together (formyl_ser,
formyl_cys): telling them apart needs the deposited file.

Usage (from the repository root, environment of the workflow active)::

    python docs/covalent_rules/select_extended.py [--cache DIR]
"""

from __future__ import annotations

import argparse
import datetime
import functools
import gzip
import hashlib
import http.client
import io
import json
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data" / "extended"
sys.path.insert(0, str(ROOT))

import biotite.structure.info as info  # noqa: E402
import biotite.structure.io.pdbx as pdbx  # noqa: E402
from biotite.structure import BondType  # noqa: E402

from hydra_workflow.services.covalent_anchors.data import (  # noqa: E402
    COVALENT_RADII,
    LINK_LENGTH_TOLERANCE,
    TRIPLE_BOND_RADII,
)
from hydra_workflow.services.metal_protonation.core import CANONICAL_AA, WATER_NAMES  # noqa: E402
from hydra_workflow.services.metal_protonation.data import METAL_CLASS  # noqa: E402

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
FILE_URL = "https://files.rcsb.org/download/{}.cif.gz"
HEADERS = {"User-Agent": "hydra-workflow-docs", "Content-Type": "application/json"}

MAX_RESOLUTION = 2.5
MAX_ATOMS = 20000
PER_TYPE = 4
BATCH = 100
#: Deposited C-O bond of a formyl carbon (A): single (hemiacetal) at least
#: ALDEHYDE_MIN_CO, double (acyl) at most ACYL_MAX_CO; C=O 1.19-1.23 A and
#: C-O 1.41-1.43 A in organic compounds (Allen et al. 1987).
ALDEHYDE_MIN_CO = 1.33
ACYL_MAX_CO = 1.30

TYPES = (
    "aldehyde_ser", "aldehyde_cys", "acyl_formyl", "nitrile_cys", "heme_c_hec", "heme_c_hem",
    "his_nd1_flavin", "his_ne2_flavin", "his_metal", "his_other", "amine_multi", "amine_other",
)
#: Classes of the search (before the deposited file is read) that can give each type.
SOURCES = {"aldehyde_ser": ("formyl_ser",), "aldehyde_cys": ("formyl_cys",),
           "acyl_formyl": ("formyl_ser", "formyl_cys")}
#: Types whose partner is a cofactor of one kind: no limit of one entry per component.
COFACTOR_TYPES = frozenset({"heme_c_hec", "heme_c_hem", "his_nd1_flavin", "his_ne2_flavin"})
FLAVIN_ATOMS = frozenset({"C8M", "C8", "N5", "N10", "C4X"})
HEMES = {"HEC": "heme_c_hec", "HEM": "heme_c_hem"}
#: Atoms of the reacting group that the deposited file must contain: per type,
#: partner atom -> required atoms of the partner residue (None: from the CCD).
HEME_GROUP = {"CAB": ("CBB", "C3B"), "CAC": ("CBC", "C3C")}

GRAPHQL_QUERY = """
query ($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_entry_info { resolution_combined deposited_atom_count }
    polymer_entities {
      rcsb_polymer_entity { pdbx_description }
      rcsb_polymer_entity_container_identifiers { asym_ids uniprot_ids }
    }
    nonpolymer_entities {
      nonpolymer_entity_instances {
        rcsb_nonpolymer_struct_conn {
          connect_type
          connect_target { label_comp_id label_atom_id label_alt_id label_asym_id auth_seq_id symmetry }
          connect_partner { label_comp_id label_atom_id label_alt_id label_asym_id label_seq_id symmetry }
        }
      }
    }
  }
}
"""


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
def _post(url, payload, attempts=4):
    data = json.dumps(payload).encode()
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, data=data, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=300) as response:
                if response.status == 204:
                    return None
                return json.load(response)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            if attempt == attempts - 1:
                raise
            print(f"  retry after {exc!r}", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def _terminal(attribute, operator, value):
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attribute, "operator": operator, "value": value}}


SEARCH_FILTERS = (
    ("rcsb_entry_info.experimental_method", "exact_match", "X-ray"),
    ("rcsb_entry_info.resolution_combined", "less_or_equal", MAX_RESOLUTION),
    ("rcsb_entry_info.deposited_model_count", "equals", 1),
    ("rcsb_entry_info.deposited_hydrogen_atom_count", "equals", 0),
    ("rcsb_entry_info.deposited_atom_count", "less_or_equal", MAX_ATOMS),
    ("rcsb_polymer_instance_feature_summary.type", "exact_match", "LIGAND_COVALENT_LINKAGE"),
)


def search_entries():
    query = {"query": {"type": "group", "logical_operator": "and",
                       "nodes": [_terminal(*f) for f in SEARCH_FILTERS]},
             "return_type": "entry",
             "request_options": {"return_all_hits": True, "results_verbosity": "compact"}}
    result = _post(SEARCH_URL, query)
    return sorted(result["result_set"]) if result else []


def fetch_entries(ids, cache):
    """GraphQL records of the entries (cached per batch in ``cache``)"""
    out = {}
    for start in range(0, len(ids), BATCH):
        batch = ids[start:start + BATCH]
        key = hashlib.sha256((GRAPHQL_QUERY + ",".join(batch)).encode()).hexdigest()[:16]
        path = cache / f"graphql_{key}.json" if cache else None
        if path is not None and path.exists():
            data = json.loads(path.read_text())
        else:
            data = _post(GRAPHQL_URL, {"query": GRAPHQL_QUERY, "variables": {"ids": batch}})
            if "errors" in data:
                raise RuntimeError(data["errors"])
            if path is not None:
                path.write_text(json.dumps(data))
            time.sleep(0.2)
        for entry in data["data"]["entries"] or []:
            if entry is not None:
                out[entry["rcsb_id"]] = entry
        print(f"  {min(start + BATCH, len(ids))}/{len(ids)} entries", flush=True)
    return out


def download(pdb_id, cache):
    path = cache / f"{pdb_id}.cif.gz" if cache else None
    if path is not None and path.exists():
        return path.read_bytes()
    for attempt in range(4):
        try:
            request = urllib.request.Request(FILE_URL.format(pdb_id), headers={"User-Agent": HEADERS["User-Agent"]})
            with urllib.request.urlopen(request, timeout=300) as response:
                payload = response.read()
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    if path is not None:
        path.write_bytes(payload)
    return payload


# --------------------------------------------------------------------------
# Chemistry of the partner atom (biotite's bundled CCD, as in the rules)
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def ccd(comp):
    """atom name -> (element, hydrogens, ((neighbour, element, BondType), ...)); None if unknown"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            residue = info.residue(comp)
    except Exception:
        return None
    if residue.bonds is None:
        return None
    elements = np.char.upper(residue.element.astype(str))
    out = {}
    for i in range(residue.array_length()):
        neighbours, types = residue.bonds.get_bonds(i)
        heavy = tuple((str(residue.atom_name[j]), str(elements[j]), BondType(int(t)))
                      for j, t in zip(neighbours, types) if elements[j] not in ("H", "D"))
        n_h = sum(1 for j in neighbours if elements[j] in ("H", "D"))
        out[str(residue.atom_name[i])] = (str(elements[i]), n_h, heavy)
    return out


def carbonyl_oxygen(comp, atom):
    """The O of a formyl carbon (C=O and one H in the CCD: an aldehyde, or an
    acyl carbon whose component is defined with a formyl group), or None"""
    entry = (ccd(comp) or {}).get(atom)
    if entry is None or entry[0] != "C" or entry[1] != 1:
        return None
    return next((name for name, element, t in entry[2] if element == "O" and t == BondType.DOUBLE), None)


def nitrile_nitrogen(comp, atom):
    entry = (ccd(comp) or {}).get(atom)
    if entry is None or entry[0] != "C":
        return None
    return next((name for name, element, t in entry[2] if element == "N" and t == BondType.TRIPLE), None)


def is_flavin(comp):
    return FLAVIN_ATOMS <= set(ccd(comp) or {})


# --------------------------------------------------------------------------
# Links of an entry
# --------------------------------------------------------------------------
@dataclass
class Link:
    pdb: str
    type: str
    protein_asym: str
    protein_seq: int
    protein_comp: str
    protein_atom: str
    partner_asym: str
    partner_comp: str
    partner_atom: str
    group: list = field(default_factory=list)   # atoms of the reacting group that must exist
    element: str = ""                            # element of the partner atom (CCD)

    def key(self):
        return (self.protein_asym, self.protein_seq, self.protein_atom, self.partner_asym, self.partner_atom)


def _blank(value):
    return value in (None, "", ".", "?")


def entry_links(entry):
    """Covalent links of an entry classified by type, and the number of all
    links (any type) found"""
    covalent, metal_his = [], set()
    for entity in entry.get("nonpolymer_entities") or []:
        for instance in entity.get("nonpolymer_entity_instances") or []:
            for conn in instance.get("rcsb_nonpolymer_struct_conn") or []:
                target, partner = conn.get("connect_target"), conn.get("connect_partner")
                if not target or not partner:
                    continue
                if conn["connect_type"] == "metal coordination" and partner["label_comp_id"] == "HIS":
                    metal_his.add((partner["label_asym_id"], partner["label_seq_id"], partner["label_atom_id"]))
                if conn["connect_type"] != "covalent bond" or partner["label_comp_id"] not in CANONICAL_AA:
                    continue
                if target["label_comp_id"] in WATER_NAMES or target["label_comp_id"] in CANONICAL_AA:
                    continue
                if not (_blank(target.get("label_alt_id")) and _blank(partner.get("label_alt_id"))):
                    continue
                if any(not _blank(x.get("symmetry")) and x.get("symmetry") != "1_555" for x in (target, partner)):
                    continue
                covalent.append((partner["label_asym_id"], int(partner["label_seq_id"] or 0),
                                 partner["label_comp_id"], partner["label_atom_id"],
                                 target["label_asym_id"], target["label_comp_id"], target["label_atom_id"]))
    covalent = sorted(set(covalent))
    amine_partners = defaultdict(int)
    for asym, seq, comp, atom, *_ in covalent:
        amine_partners[(asym, seq, atom)] += 1
    links = []
    for asym, seq, comp, atom, p_asym, p_comp, p_atom in covalent:
        kind, group = classify(comp, atom, p_comp, p_atom, metal_his, amine_partners[(asym, seq, atom)],
                               (asym, seq))
        if kind is not None:
            element = ccd(p_comp)[p_atom][0]
            links.append(Link(entry["rcsb_id"], kind, asym, seq, comp, atom, p_asym, p_comp, p_atom, group,
                              element))
    return links, len(covalent)


def classify(comp, atom, p_comp, p_atom, metal_his, n_partners, residue):
    """Type of a link and the atoms of its reacting group, or (None, [])"""
    entry = (ccd(p_comp) or {}).get(p_atom)
    if entry is None:
        return None, []
    element = entry[0]
    if element in METAL_CLASS:
        return None, []
    if comp == "HIS" and atom in ("ND1", "NE2"):
        other = "NE2" if atom == "ND1" else "ND1"
        if (*residue, other) in metal_his:
            return "his_metal", []
        if is_flavin(p_comp):
            if p_atom == "C8M":
                return ("his_nd1_flavin" if atom == "ND1" else "his_ne2_flavin"), ["C8"]
            return None, []
        return "his_other", []
    if (comp, atom) == ("LYS", "NZ") or atom == "N":
        if element not in ("C", "S", "P"):
            return "amine_other", []
        if n_partners >= 2:
            return "amine_multi", []
        return None, []
    if (comp, atom) == ("CYS", "SG"):
        if p_comp in HEMES and p_atom in HEME_GROUP:
            return HEMES[p_comp], list(HEME_GROUP[p_atom])
        oxygen = carbonyl_oxygen(p_comp, p_atom)
        if oxygen is not None:
            return "formyl_cys", [oxygen]
        nitrogen = nitrile_nitrogen(p_comp, p_atom)
        if nitrogen is not None:
            return "nitrile_cys", [nitrogen]
        return None, []
    if (comp, atom) in (("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")):
        oxygen = carbonyl_oxygen(p_comp, p_atom)
        if oxygen is not None:
            return "formyl_ser", [oxygen]
    return None, []


def protein_of(entry, asym):
    for entity in entry.get("polymer_entities") or []:
        ids = entity["rcsb_polymer_entity_container_identifiers"]
        if asym in (ids.get("asym_ids") or []):
            uniprot = ids.get("uniprot_ids") or []
            description = (entity.get("rcsb_polymer_entity") or {}).get("pdbx_description") or ""
            return (uniprot[0] if uniprot else f"description:{description.lower()}"), description
    return f"asym:{asym}", ""


# --------------------------------------------------------------------------
# Verification on the deposited file
# --------------------------------------------------------------------------
class Deposited:
    """atom_site and _struct_conn of a deposited mmCIF file"""

    def __init__(self, payload):
        with gzip.open(io.BytesIO(payload), "rt") as handle:
            block = pdbx.CIFFile.read(handle).block
        site = block["atom_site"]

        def column(name):
            return site[name].as_array(str)

        self.atoms = {}
        model = column("pdbx_PDB_model_num")
        first = model[0]
        coords = np.stack([site[c].as_array(float) for c in ("Cartn_x", "Cartn_y", "Cartn_z")], axis=1)
        rows = zip(column("label_asym_id"), column("label_seq_id"), column("label_comp_id"),
                   column("label_atom_id"), column("label_alt_id"), column("auth_asym_id"),
                   column("auth_seq_id"), column("pdbx_PDB_ins_code"), column("group_PDB"), model, coords)
        self.polymer_c = []
        for asym, seq, comp, atom, alt, a_asym, a_seq, ins, group, m, xyz in rows:
            if m != first:
                continue
            ins = "" if _blank(ins) else ins
            label = f"{a_asym}/{comp} {a_seq}{ins}/{atom}"
            self.atoms.setdefault((asym, seq, atom), []).append((alt, label, xyz))
            if atom == "C" and group == "ATOM":
                self.polymer_c.append(((asym, seq), xyz))
        self.struct_conn = set()
        if "struct_conn" in block:
            sc = block["struct_conn"]
            for row in range(sc.row_count):
                if not sc["conn_type_id"].as_array(str)[row].lower().startswith("covale"):
                    continue
                ends = []
                for k in (1, 2):
                    seq = sc[f"ptnr{k}_label_seq_id"].as_array(str)[row]
                    ends.append((sc[f"ptnr{k}_label_asym_id"].as_array(str)[row], "" if _blank(seq) else seq,
                                 sc[f"ptnr{k}_label_atom_id"].as_array(str)[row]))
                self.struct_conn.add(frozenset(ends))

    def atom(self, asym, seq, name):
        """(label, coordinates) of an atom without alternate location, else None"""
        records = self.atoms.get((asym, str(seq), name)) or []
        if len(records) != 1 or not _blank(records[0][0]):
            return None
        return records[0][1], records[0][2]

    def nonpolymer_atom(self, asym, name):
        records = [r for (a, s, n), rs in self.atoms.items() if a == asym and n == name for r in rs]
        if len(records) != 1 or not _blank(records[0][0]):
            return None
        return records[0][1], records[0][2]


def d1_limits(element_1, element_2):
    """Length limits (A) of a covalent link in rule D1, None for unknown elements"""
    if not all(e in COVALENT_RADII and e in TRIPLE_BOND_RADII for e in (element_1, element_2)):
        return None
    return (TRIPLE_BOND_RADII[element_1] + TRIPLE_BOND_RADII[element_2],
            COVALENT_RADII[element_1] + COVALENT_RADII[element_2] + LINK_LENGTH_TOLERANCE)


def verify(link, deposited):
    """(labels of the link in the workflow's notation, final type, measured
    values) or (None, reason, None)"""
    protein = deposited.atom(link.protein_asym, link.protein_seq, link.protein_atom)
    if protein is None:
        return None, f"{link.protein_comp} {link.protein_atom} missing or with alternate locations", None
    partner = deposited.nonpolymer_atom(link.partner_asym, link.partner_atom)
    if partner is None:
        return None, f"{link.partner_comp} {link.partner_atom} missing or with alternate locations", None
    if frozenset(((link.protein_asym, str(link.protein_seq), link.protein_atom),
                  (link.partner_asym, "", link.partner_atom))) not in deposited.struct_conn:
        return None, "no covale row in _struct_conn", None
    length = float(np.linalg.norm(protein[1] - partner[1]))
    limits = d1_limits(link.protein_atom[0], link.element)
    if limits is None or not limits[0] <= length <= limits[1]:
        return None, f"deposited length {length:.2f} A outside the limits of D1", None
    measured = {"length": round(length, 3)}
    for name in link.group:
        atom = deposited.nonpolymer_atom(link.partner_asym, name)
        if atom is None:
            return None, f"{link.partner_comp} {name} of the reacting group missing", None
        if name == (link.group or [None])[0]:
            measured["group_distance"] = round(float(np.linalg.norm(atom[1] - partner[1])), 3)
    if link.protein_atom == "N":
        for residue, xyz in deposited.polymer_c:
            if residue != (link.protein_asym, str(link.protein_seq)) and np.linalg.norm(xyz - protein[1]) < 2.0:
                return None, "backbone N bound to the C of another residue (not N-terminal)", None
    kind = link.type
    if kind in ("formyl_ser", "formyl_cys"):
        co = measured["group_distance"]
        if co >= ALDEHYDE_MIN_CO:
            kind = "aldehyde_ser" if kind == "formyl_ser" else "aldehyde_cys"
        elif co <= ACYL_MAX_CO:
            kind = "acyl_formyl"
        else:
            return None, f"deposited C-O {co:.2f} A between the limits of aldehyde adduct and acyl", None
    return (protein[0], partner[0]), kind, measured


# --------------------------------------------------------------------------
def regression_ids():
    inputs = ROOT / "test_structures" / "inputs"
    return {p.name.upper() for p in inputs.iterdir() if p.is_dir()} if inputs.is_dir() else set()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, help="directory for downloaded records and files (reused)")
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    expectations_path = DATA / "expectations.json"
    expectations = json.loads(expectations_path.read_text())
    literature = [e["pdb"] for e in expectations["literature_l3"]["entries"]]
    excluded = regression_ids() | set(literature)

    ids = search_entries()
    print(f"{len(ids)} entries found by the search", flush=True)
    records = fetch_entries(ids, args.cache)

    candidates = defaultdict(list)   # class of the search -> [(rank key, entry id)]
    links_by_entry = {}
    statistics = defaultdict(lambda: {"links": 0, "entries": 0})
    all_links = 0
    for pdb_id, entry in sorted(records.items()):
        links, n_covalent = entry_links(entry)
        all_links += n_covalent
        links_by_entry[pdb_id] = links
        info_ = entry.get("rcsb_entry_info") or {}
        resolution = min(info_.get("resolution_combined") or [99.0])
        rank = (resolution, info_.get("deposited_atom_count") or 0, pdb_id)
        for kind in sorted({link.type for link in links}):
            statistics[kind]["entries"] += 1
            statistics[kind]["links"] += sum(1 for link in links if link.type == kind)
            if pdb_id not in excluded:
                candidates[kind].append(rank)

    selected = {}     # pdb -> record
    verified = {}     # pdb -> (confirmed links, reasons)
    per_type = {}
    for kind in TYPES:
        chosen, skipped = [], []
        proteins, components = set(), set()
        sources = SOURCES.get(kind, (kind,))
        ranked = sorted({rank for source in sources for rank in candidates[source]})
        for resolution, atoms, pdb_id in ranked:
            if len(chosen) >= PER_TYPE:
                break
            entry = records[pdb_id]
            links = [link for link in links_by_entry[pdb_id] if link.type in sources]
            protein, description = protein_of(entry, links[0].protein_asym)
            comps = {link.partner_comp for link in links}
            if protein in proteins:
                continue
            if kind not in COFACTOR_TYPES and comps & components:
                continue
            if pdb_id not in verified:
                deposited = Deposited(download(pdb_id, args.cache))
                confirmed, reasons = [], []
                for link in links_by_entry[pdb_id]:
                    labels, final, measured = verify(link, deposited)
                    if labels is None:
                        reasons.append(f"{link.type} {link.protein_comp} {link.protein_atom} - "
                                       f"{link.partner_comp} {link.partner_atom}: {final}")
                        continue
                    confirmed.append({"type": final, "protein": labels[0], "partner": labels[1],
                                      "partner_comp": link.partner_comp, "group": link.group, **measured})
                verified[pdb_id] = (confirmed, reasons)
            confirmed, reasons = verified[pdb_id]
            if not any(c["type"] == kind for c in confirmed):
                kinds = sorted({c["type"] for c in confirmed if c["type"] in TYPES})
                skipped.append({"pdb": pdb_id, "reasons": reasons, "confirmed_types": kinds})
                print(f"{kind}: {pdb_id} skipped: {reasons[:2] or kinds}", flush=True)
                continue
            comps = {c["partner_comp"] for c in confirmed if c["type"] == kind}
            proteins.add(protein)
            components |= comps
            chosen.append(pdb_id)
            record = selected.setdefault(pdb_id, {
                "pdb": pdb_id, "resolution": resolution, "atoms": atoms,
                "protein": description, "uniprot": protein if not protein.startswith(("description:", "asym:")) else None,
                "selected_for": [], "links": confirmed, "unconfirmed": reasons,
            })
            record["selected_for"].append(kind)
            print(f"{kind}: {pdb_id} ({resolution:.2f} A, {description}; "
                  f"{', '.join(sorted(comps))})", flush=True)
        per_type[kind] = {"selected": chosen, "skipped": skipped,
                          "candidates": len(ranked), "search_classes": list(sources),
                          **{key: sum(statistics[source][key] for source in sources)
                             for key in ("links", "entries")}}

    payloads = {pdb_id: download(pdb_id, args.cache) for pdb_id in selected}
    for pdb_id in literature:
        payloads[pdb_id] = download(pdb_id, args.cache)
    DATA.mkdir(parents=True, exist_ok=True)
    for old in DATA.glob("*.cif.gz"):
        if old.name.split(".")[0] not in payloads:
            old.unlink()
    for pdb_id, payload in sorted(payloads.items()):
        (DATA / f"{pdb_id}.cif.gz").write_bytes(payload)
    selection = {
        "date": datetime.date.today().isoformat(),
        "expectations_sha256": hashlib.sha256(expectations_path.read_bytes()).hexdigest(),
        "search": {"filters": [list(f) for f in SEARCH_FILTERS], "entries": len(ids),
                   "covalent_links": all_links,
                   "classes": {k: dict(v) for k, v in sorted(statistics.items())}},
        "limits": {"aldehyde_min_co": ALDEHYDE_MIN_CO, "acyl_max_co": ACYL_MAX_CO},
        "per_type_limit": PER_TYPE,
        "excluded": sorted(excluded),
        "types": per_type,
        "entries": [selected[k] for k in sorted(selected)],
        "literature_l3": literature,
        "files_sha256": {pdb_id: hashlib.sha256(payload).hexdigest() for pdb_id, payload in sorted(payloads.items())},
    }
    (DATA / "selection.json").write_text(json.dumps(selection, indent=1))
    print("written", DATA / "selection.json", f"({len(selected)} entries + {len(literature)} literature)")


if __name__ == "__main__":
    main()

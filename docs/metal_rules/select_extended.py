"""
Selection of the extended validation set of the metal-site rules.

The extended set gives deposited examples to the rules that no regression
input exercises (P8, P10, P11, L4, L6, L8, L10, L12; the types and the
expected results are in ``data/extended/expectations.json``, written before
the selection and before the workflow was run on any entry). It is not part
of the regression check. This script needs network access (RCSB search and
data services, file download). It writes ``data/extended/selection.json`` and
the deposited mmCIF files ``data/extended/<ID>.cif.gz``;
``extended_validation.py`` runs the workflow on them and checks the
expectations.

Selection, the same for every type:

1. Search (RCSB search service): X-ray structures with a resolution of at most
   MAX_RESOLUTION, one model, no deposited hydrogens, at most MAX_ATOMS atoms
   and a free d/p-block ion (a single-atom component of IONS).
2. Contacts (RCSB data service, rcsb_nonpolymer_struct_conn of every instance
   of such an ion): the metal-coordination rows of the deposited file, both
   atoms without alternate location and within the asymmetric unit. The
   chemistry of the donor atom is taken from the residue name (protein) or
   from biotite's bundled CCD (ligands), independently of the rules. Types:

   lys_amine      Lys NZ
   amide_flip     Asn ND2 or Gln NE2
   his_flip       His CD2 or CE1
   implausible_n  Arg NE/NH1/NH2 or Trp NE1
   ligand_thiol   S with a hydrogen and one heavy neighbour
   ligand_phenol  O with a hydrogen on a carbon with aromatic bonds or with a
                  C=C or C=N double bond (not a carboxyl group)
   ligand_azole   N of a five-membered aromatic ring that is not fused and has
                  exactly one other ring N, one of the two carrying a hydrogen
   ligand_amine   N with a hydrogen, single bonds only, no neighbour with a
                  double or aromatic bond
   ligand_nh      any other N with a hydrogen (not a sulfonamide N)

3. Ranking within a type: resolution, then number of atoms, then PDB ID. One
   entry per protein (UniProt accession of the first polymer entity, else its
   description) and, for the ligand types, per ligand component. Entries of
   the regression inputs are excluded.
4. The first PER_TYPE entries whose deposited file confirms the contact are
   kept: both atoms exist without alternate location and their distance is
   within the limit of rule D2 for the donor element (reference distance +
   tolerance). For amide_flip the deposited coordinates must also meet the
   conditions of P10 (amide O farther from the metal than the N by the flip
   margin, angle C-N-M above the flip angle).

Every contact of a type found in a selected entry is recorded, also of types
the entry was not selected for; extended_validation.py checks all of them.
The selection records the SHA-256 of expectations.json, so a change of the
expectations after the selection can be detected.

Usage (from the repository root, environment of the workflow active)::

    python docs/metal_rules/select_extended.py [--cache DIR]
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
from pathlib import Path

import numpy as np
import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx
from biotite.structure import BondType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data" / "extended"
sys.path.insert(0, str(ROOT))

from hydra_workflow.services.metal_protonation import core  # noqa: E402
from hydra_workflow.services.metal_protonation.core import CANONICAL_AA, WATER_NAMES  # noqa: E402
from hydra_workflow.services.metal_protonation.data import (  # noqa: E402
    DEFAULT_TOLERANCE,
    FLIP_MARGIN,
    FLIP_MIN_ANGLE,
    METAL_CLASS,
    DonorType,
)

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
FILE_URL = "https://files.rcsb.org/download/{}.cif.gz"
HEADERS = {"User-Agent": "hydra-workflow-docs", "Content-Type": "application/json"}

MAX_RESOLUTION = 1.5
MAX_ATOMS = 12000
PER_TYPE = 3
BATCH = 100
#: Free d/p-block ions (single-atom components) whose contacts are searched.
IONS = ("ZN", "CU", "CU1", "FE", "FE2", "NI", "CO", "3CO", "MN", "MN3", "CD", "HG")

TYPES = ("lys_amine", "amide_flip", "his_flip", "implausible_n", "ligand_thiol",
         "ligand_phenol", "ligand_azole", "ligand_amine", "ligand_nh")
LIGAND_TYPES = frozenset(t for t in TYPES if t.startswith("ligand_"))
PROTEIN_ATOMS = {
    ("LYS", "NZ"): "lys_amine",
    ("ASN", "ND2"): "amide_flip", ("GLN", "NE2"): "amide_flip",
    ("HIS", "CD2"): "his_flip", ("HIS", "CE1"): "his_flip",
    ("ARG", "NE"): "implausible_n", ("ARG", "NH1"): "implausible_n",
    ("ARG", "NH2"): "implausible_n", ("TRP", "NE1"): "implausible_n",
}
#: Amide N -> (amide O, amide C) of the flip types.
AMIDE = {("ASN", "ND2"): ("OD1", "CG"), ("GLN", "NE2"): ("OE1", "CD")}

_AROMATIC = frozenset({BondType.AROMATIC_SINGLE, BondType.AROMATIC_DOUBLE,
                       BondType.AROMATIC_TRIPLE, BondType.AROMATIC})
_DOUBLE = frozenset({BondType.DOUBLE, BondType.AROMATIC_DOUBLE})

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
    ("rcsb_nonpolymer_entity_container_identifiers.nonpolymer_comp_id", "in", list(IONS)),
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
            request = urllib.request.Request(FILE_URL.format(pdb_id),
                                             headers={"User-Agent": HEADERS["User-Agent"]})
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
# Chemistry of a ligand donor atom (biotite's bundled CCD)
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


def _five_ring(component, atom):
    """Atoms of a five-membered ring through ``atom`` whose ring bonds are all aromatic, or None"""
    def walk(path):
        last = path[-1]
        for name, _, bond_type in component[last][2]:
            if bond_type not in _AROMATIC:
                continue
            if name == atom and len(path) == 5:
                return path
            if name not in path and len(path) < 5:
                found = walk(path + [name])
                if found:
                    return found
        return None
    return walk([atom])


def azole_partner(comp, atom):
    """Name of the other ring N if ``atom`` is the N of a five-membered aromatic
    ring that is not fused and has exactly one other ring N, one of the two
    carrying a hydrogen; else None"""
    component = ccd(comp)
    if component is None or atom not in component or component[atom][0] != "N":
        return None
    ring = _five_ring(component, atom)
    if ring is None:
        return None
    for name in ring:   # no aromatic bond out of the ring (fused ring systems)
        if any(t in _AROMATIC and other not in ring for other, _, t in component[name][2]):
            return None
    others = [name for name in ring if name != atom and component[name][0] == "N"]
    if len(others) != 1 or (component[atom][1] == 0 and component[others[0]][1] == 0):
        return None
    return others[0]


def classify_ligand(comp, atom):
    """Type of a ligand donor atom and details for the checks, or (None, {})"""
    component = ccd(comp)
    if component is None or atom not in component:
        return None, {}
    element, n_h, heavy = component[atom]
    if element == "S":
        return ("ligand_thiol", {}) if n_h >= 1 and len(heavy) == 1 else (None, {})
    if element == "O":
        if n_h < 1 or len(heavy) != 1 or heavy[0][1] != "C":
            return None, {}
        carbon = component[heavy[0][0]][2]
        carboxyl = (any(e == "O" and t in _DOUBLE for _, e, t in carbon)
                    and sum(1 for name, e, _ in carbon if e == "O" and len(component[name][2]) == 1) >= 2)
        unsaturated = any(t in _AROMATIC or (t in _DOUBLE and e in ("C", "N")) for _, e, t in carbon)
        return ("ligand_phenol", {}) if unsaturated and not carboxyl else (None, {})
    if element != "N":
        return None, {}
    other = azole_partner(comp, atom)
    if other is not None:
        return "ligand_azole", {"other_ring_n": other}
    if n_h < 1:
        return None, {}
    for name, e, _ in heavy:    # sulfonamide N: rule L5, exercised by the regression inputs
        if e == "S" and sum(1 for _, e2, t in component[name][2] if e2 == "O" and t in _DOUBLE) >= 2:
            return None, {}
    single = all(t == BondType.SINGLE for _, _, t in heavy)
    conjugated = any(t2 in _DOUBLE or t2 in _AROMATIC
                     for name, _, _ in heavy for _, _, t2 in component[name][2])
    if single and not conjugated:
        return "ligand_amine", {"heavy_neighbours": len(heavy)}
    amide = any(e == "C" and any(e2 == "O" and t2 in _DOUBLE for _, e2, t2 in component[name][2])
                for name, e, _ in heavy)
    return "ligand_nh", {"amide": bool(amide and single)}


# --------------------------------------------------------------------------
# Contacts of an entry
# --------------------------------------------------------------------------
def _blank(value):
    return value in (None, "", ".", "?")


def entry_contacts(entry):
    """Deposited metal-coordination rows of the free d/p-block ions of an entry,
    classified by type: list of dicts"""
    out, seen = [], set()
    for entity in entry.get("nonpolymer_entities") or []:
        for instance in entity.get("nonpolymer_entity_instances") or []:
            for conn in instance.get("rcsb_nonpolymer_struct_conn") or []:
                metal, donor = conn.get("connect_target"), conn.get("connect_partner")
                if not metal or not donor or conn["connect_type"] != "metal coordination":
                    continue
                if metal["label_comp_id"] not in IONS:
                    continue
                if not (_blank(metal["label_alt_id"]) and _blank(donor["label_alt_id"])):
                    continue
                if metal.get("symmetry") != "1_555" or donor.get("symmetry") != "1_555":
                    continue
                comp, atom = donor["label_comp_id"], donor["label_atom_id"]
                polymer = donor.get("label_seq_id") is not None
                details = {}
                if polymer:
                    kind = PROTEIN_ATOMS.get((comp, atom)) if comp in CANONICAL_AA else None
                elif comp in WATER_NAMES or comp in IONS or comp.upper() in METAL_CLASS:
                    kind = None
                else:
                    kind, details = classify_ligand(comp, atom)
                if kind is None:
                    continue
                key = (metal["label_asym_id"], donor["label_asym_id"], donor.get("label_seq_id"), atom)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"type": kind, "metal_asym": metal["label_asym_id"],
                            "metal_comp": metal["label_comp_id"],
                            "metal_atom": metal["label_atom_id"],
                            "donor_asym": donor["label_asym_id"],
                            "donor_seq": donor.get("label_seq_id"), "donor_comp": comp,
                            "donor_atom": atom, **details})
    return out


def protein_of(entry):
    for entity in entry.get("polymer_entities") or []:
        ids = entity["rcsb_polymer_entity_container_identifiers"]
        uniprot = ids.get("uniprot_ids") or []
        description = (entity.get("rcsb_polymer_entity") or {}).get("pdbx_description") or ""
        return (uniprot[0] if uniprot else f"description:{description.lower()}"), description
    return f"entry:{entry['rcsb_id']}", ""


# --------------------------------------------------------------------------
# Verification on the deposited file
# --------------------------------------------------------------------------
class Deposited:
    """Atoms of the first model of a deposited mmCIF file"""

    def __init__(self, payload):
        with gzip.open(io.BytesIO(payload), "rt") as handle:
            block = pdbx.CIFFile.read(handle).block
        site = block["atom_site"]

        def column(name):
            return site[name].as_array(str)

        model = column("pdbx_PDB_model_num")
        coords = np.stack([site[c].as_array(float) for c in ("Cartn_x", "Cartn_y", "Cartn_z")], axis=1)
        self.atoms = defaultdict(list)
        rows = zip(column("label_asym_id"), column("label_seq_id"), column("label_comp_id"),
                   column("label_atom_id"), column("label_alt_id"), column("auth_asym_id"),
                   column("auth_seq_id"), column("pdbx_PDB_ins_code"), column("type_symbol"), model, coords)
        for asym, seq, comp, atom, alt, a_asym, a_seq, ins, element, m, xyz in rows:
            if m != model[0]:
                continue
            ins = "" if _blank(ins) else ins
            label = f"{a_asym}/{comp} {a_seq}{ins}/{atom}"
            self.atoms[(asym, "" if _blank(seq) else seq, atom)].append((alt, label, xyz, element.upper()))

    def atom(self, asym, seq, name):
        """(label, coordinates, element) of an atom without alternate location, else None.
        ``seq`` None: an atom of a non-polymer instance (one residue per label_asym_id)."""
        if seq is None:
            records = [r for (a, s, n), rs in self.atoms.items() if a == asym and n == name for r in rs]
        else:
            records = self.atoms.get((asym, str(seq), name)) or []
        if len(records) != 1 or not _blank(records[0][0]):
            return None
        return records[0][1], records[0][2], records[0][3]


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cosine = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def distance_limit(metal_element, donor_element):
    """Largest metal-donor distance rule D2 accepts for a donor element (the
    smallest reference distance of its donor types + tolerance)"""
    kinds = {"N": (DonorType.NITROGEN,), "S": (DonorType.SULFUR,),
             "O": (DonorType.PHENOL, DonorType.HYDROXYL)}.get(donor_element, ())
    values = [core._reference_distance(metal_element, kind, donor_element) for kind in kinds]
    values = [v[0] for v in values if v is not None]
    return (min(values) + DEFAULT_TOLERANCE) if values else None


def verify(contact, deposited):
    """Reasons why the deposited file does not confirm a contact ([] if it does);
    fills the labels and the deposited distance"""
    metal = deposited.atom(contact["metal_asym"], None, contact["metal_atom"])
    donor = deposited.atom(contact["donor_asym"], contact["donor_seq"], contact["donor_atom"])
    if metal is None or donor is None:
        return ["atom missing or with alternate locations"]
    distance = float(np.linalg.norm(metal[1] - donor[1]))
    contact.update(metal=metal[0], donor=donor[0], distance=round(distance, 3),
                   metal_element=metal[2])
    reasons = []
    kind = contact["type"]
    if kind in ("amide_flip", "his_flip"):
        limit = distance_limit(metal[2], "O" if kind == "amide_flip" else "N")
    else:
        limit = distance_limit(metal[2], donor[2])
    if limit is None or distance > limit:
        reasons.append(f"distance {distance:.2f} A beyond the limit of D2")
    if kind == "amide_flip":
        oxygen_name, carbon_name = AMIDE[(contact["donor_comp"], contact["donor_atom"])]
        oxygen = deposited.atom(contact["donor_asym"], contact["donor_seq"], oxygen_name)
        carbon = deposited.atom(contact["donor_asym"], contact["donor_seq"], carbon_name)
        if oxygen is None or carbon is None:
            reasons.append("amide O or C missing or with alternate locations")
        else:
            d_oxygen = float(np.linalg.norm(metal[1] - oxygen[1]))
            angle = _angle(carbon[1], donor[1], metal[1])
            contact.update(oxygen_distance=round(d_oxygen, 3), angle=round(angle, 1),
                           flipped_donor=oxygen[0])
            if d_oxygen - distance < FLIP_MARGIN:
                reasons.append(f"amide O only {d_oxygen - distance:.2f} A farther from the metal")
            if angle < FLIP_MIN_ANGLE:
                reasons.append(f"angle C-N-M {angle:.0f} deg")
    if kind == "ligand_azole":
        other = deposited.atom(contact["donor_asym"], contact["donor_seq"], contact["other_ring_n"])
        if other is None:
            reasons.append("other ring N missing or with alternate locations")
        else:
            contact["other_ring_n_label"] = other[0]
    return reasons


def regression_ids():
    return {p.name.upper() for p in (ROOT / "test_structures" / "inputs").iterdir() if p.is_dir()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, help="directory for downloaded records and files (reused)")
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    expectations = (DATA / "expectations.json").read_bytes()
    missing = [t for t in TYPES if t not in json.loads(expectations)["types"]]
    if missing:
        raise SystemExit(f"types without expectations: {missing}")

    ids = search_entries()
    print(f"search: {len(ids)} entries", flush=True)
    records = fetch_entries(ids, args.cache)
    excluded = regression_ids()

    by_type = defaultdict(list)       # type -> [(resolution, atoms, pdb)]
    contacts_of = {}
    classes = {t: {"contacts": 0, "entries": 0} for t in TYPES}
    for pdb_id, entry in sorted(records.items()):
        contacts = entry_contacts(entry)
        contacts_of[pdb_id] = contacts
        info_ = entry.get("rcsb_entry_info") or {}
        resolution = min(info_.get("resolution_combined") or [99.0])
        for kind in {c["type"] for c in contacts}:
            classes[kind]["contacts"] += sum(1 for c in contacts if c["type"] == kind)
            classes[kind]["entries"] += 1
            if pdb_id not in excluded:
                by_type[kind].append((resolution, info_.get("deposited_atom_count") or 0, pdb_id))
    for kind in TYPES:
        print(f"{kind}: {classes[kind]['contacts']} contacts in {classes[kind]['entries']} entries", flush=True)

    selected, types = {}, {}
    for kind in TYPES:
        chosen, skipped, proteins, ligands = [], [], set(), set()
        for resolution, n_atoms, pdb_id in sorted(by_type[kind]):
            if len(chosen) == PER_TYPE:
                break
            entry = records[pdb_id]
            protein, description = protein_of(entry)
            mine = [c for c in contacts_of[pdb_id] if c["type"] == kind]
            components = {c["donor_comp"] for c in mine} if kind in LIGAND_TYPES else set()
            if protein in proteins or (components and components <= ligands):
                continue
            deposited = Deposited(download(pdb_id, args.cache))
            confirmed, reasons = [], []
            for contact in contacts_of[pdb_id]:
                problems = verify(contact, deposited)
                if not problems:
                    confirmed.append(contact)
                elif contact["type"] == kind:
                    reasons += problems
            if not any(c["type"] == kind for c in confirmed):
                skipped.append({"pdb": pdb_id, "reasons": sorted(set(reasons))})
                continue
            proteins.add(protein)
            ligands |= {c["donor_comp"] for c in confirmed if c["type"] == kind and kind in LIGAND_TYPES}
            chosen.append(pdb_id)
            record = selected.setdefault(pdb_id, {
                "pdb": pdb_id, "resolution": resolution, "atoms": n_atoms, "protein": description,
                "selected_for": [], "contacts": confirmed})
            record["selected_for"].append(kind)
        types[kind] = {"selected": chosen, "skipped": skipped}
        print(f"{kind}: selected {chosen}, skipped {len(skipped)}", flush=True)

    DATA.mkdir(parents=True, exist_ok=True)
    files = {}
    for old in DATA.glob("*.cif.gz"):
        if old.name.split(".")[0] not in selected:
            old.unlink()
    for pdb_id in sorted(selected):
        payload = download(pdb_id, args.cache)
        (DATA / f"{pdb_id}.cif.gz").write_bytes(payload)
        files[pdb_id] = hashlib.sha256(payload).hexdigest()
    selection = {
        "date": datetime.date.today().isoformat(),
        "expectations_sha256": hashlib.sha256(expectations).hexdigest(),
        "search": {"filters": [list(f) for f in SEARCH_FILTERS], "entries": len(ids), "classes": classes},
        "per_type_limit": PER_TYPE, "excluded": sorted(excluded), "types": types,
        "entries": [selected[p] for p in sorted(selected)], "files_sha256": files,
    }
    (DATA / "selection.json").write_text(json.dumps(selection, indent=1))
    print(f"written {DATA / 'selection.json'}: {len(selected)} entries")


if __name__ == "__main__":
    main()

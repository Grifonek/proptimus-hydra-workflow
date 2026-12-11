"""Original residue identity of the input structure.

The workflow renumbers residues internally (1..n per chain_id, in file order),
so that residue keys never collide. This module records the original identity
of every residue before PDBFixer runs, joins the internal residues to it and
writes the result to ``<run>/input_metadata/residue_map.json``. The
OutputFinalizer restores the original numbering from that file, and the API
translates residue references (resolve-atom, logs) with it.

residue_map.json schema (version 1)::

    {
      "version": 1,
      "input_format": "cif",            # or "pdb"
      "residues": [                     # one entry per internal residue, file order
        {"internal": {"chain_id": "A", "res_id": 1, "ins_code": "", "res_name": "MET"},
         "original": {"auth_asym_id": "A", "auth_seq_id": 0, "pdbx_PDB_ins_code": "",
                      "label_comp_id": "MET", "label_asym_id": "A",
                      "label_entity_id": "1", "label_seq_id": "1"}}
      ]
    }

- ``internal`` is the identity the pipeline uses from the normalisation step on
  (author chain ID, before any 1-character chain remap). ``ins_code`` is empty
  after a successful normalisation; it is only set in the identity map written
  when normalisation fails.
- ``original`` is ``null`` for a residue without an input counterpart (e.g. a
  residue added by PDBFixer); such a residue keeps its internal identity.
- For PDB input the label fields are absent; ``label_comp_id`` holds resName.
- Insertion codes are stored as "" when absent ("?" / "." in mmCIF).

For CIF input, ``<run>/input_metadata/preserved_blocks.cif`` holds the
input's metadata (``_entry``, ``_struct``, ``_cell``, ``_symmetry``,
``_atom_sites``, ``_chem_comp``, ``_atom_type``), entity (``_entity``, ``_struct_asym``,
``_entity_poly``, ``_entity_poly_seq``, ``_pdbx_entity_branch_list``), bond (``_struct_conn``,
``_struct_conn_type``) and residue scheme (``_pdbx_poly_seq_scheme``,
``_pdbx_nonpoly_scheme``, ``_pdbx_branch_scheme``) categories verbatim, each only if present, in one
data block named like the input's (``preserved`` when the input has no valid
block name). The OutputFinalizer copies the metadata and entity categories
into the CIF result, so the restored ``atom_site`` labels point to existing
parents, fits ``_chem_comp`` and ``_atom_type`` to the result, gives the
result the input's block name, keeps the ``_struct_conn`` rows whose partner
atoms still exist and reconciles the residue schemes with ``atom_site``.

For PDB input, ``<run>/input_metadata/cryst1.pdb`` holds the input's
``CRYST1`` record and its ``SCALE1``-``SCALE3`` records verbatim (one line
each, in this order), only when the input has any of them. The
OutputFinalizer copies them into the PDB result. A file of an older run holds
the CRYST1 line only.

For PDB input, ``<run>/input_metadata/pdb_records.pdb`` holds the input's
``LINK`` records verbatim and the ``TER`` records of model 1 (one line each,
in file order; a ``TER`` without residue fields gets those of the atom record
before it), only when the input has any of them. The OutputFinalizer writes
the ``LINK`` records whose partners exist in the PDB result, ``CONECT``
records for those with a metal partner, and a ``TER`` after each residue a
saved ``TER`` names.

``<run>/input_metadata/disulfides.json`` holds the disulfide bonds the input
declares (CIF ``_struct_conn`` rows of type ``disulf``, PDB ``SSBOND``
records) as pairs of original residue identities, only when there are any.
The final Hydride step keeps these sulfurs free of hydrogens.

``<run>/input_metadata/covalent_links.json`` holds the covalent links the
input declares within the asymmetric unit (CIF ``_struct_conn`` rows of type
``covale*`` of preserved_blocks.cif with their ``pdbx_value_order``, PDB ``LINK``
and ``LINKR`` records) as pairs of original atom identities with their bond
order, whenever the input can declare links (also with none). Both Hydride
steps add them to their bond lists (services/hydride_services.py); PDBFixer
keeps leaving atoms off their atoms (services/ccd_templates.py). Links with a
metal partner are in the file; both users leave them out.

``<run>/input_metadata/atom_anisotrop.json`` holds the input's anisotropic
displacement data (CIF ``_atom_site_anisotrop``, PDB ``ANISOU``) per heavy
atom, only when the input has any. The OutputFinalizer copies it to the result.
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.structure.io import load_structure
from biotite.structure.io.pdb.hybrid36 import decode_hybrid36

from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.metal_protonation.data import COVALENT_RADII, METAL_CLASS


RESIDUE_MAP_VERSION = 1
INPUT_METADATA_DIRNAME = "input_metadata"
RESIDUE_MAP_FILENAME = "residue_map.json"
PRESERVED_BLOCKS_FILENAME = "preserved_blocks.cif"
CRYST1_FILENAME = "cryst1.pdb"
PDB_RECORDS_FILENAME = "pdb_records.pdb"
DISULFIDES_FILENAME = "disulfides.json"
COVALENT_LINKS_FILENAME = "covalent_links.json"
COVALENT_LINKS_VERSION = 2
ATOM_B_FACTORS_FILENAME = "atom_b_factors.json"
ATOM_B_FACTORS_VERSION = 2
ATOM_ANISOTROP_FILENAME = "atom_anisotrop.json"
ATOM_ANISOTROP_VERSION = 1
PDB_ANISOU_VALUES = slice(28, 70)
HYDROGEN_ELEMENTS = ("H", "D")
METADATA_CATEGORIES = (
    "entry", "struct", "cell", "symmetry", "atom_sites", "chem_comp", "atom_type"
)
ENTITY_CATEGORIES = (
    "entity", "struct_asym", "entity_poly", "entity_poly_seq", "pdbx_entity_branch_list"
)
BOND_CATEGORIES = ("struct_conn", "struct_conn_type")
SCHEME_CATEGORIES = ("pdbx_poly_seq_scheme", "pdbx_nonpoly_scheme", "pdbx_branch_scheme")
PRESERVED_CATEGORIES = (
    METADATA_CATEGORIES + ENTITY_CATEGORIES + BOND_CATEGORIES + SCHEME_CATEGORIES
)
DEFAULT_BLOCK_NAME = "structure"
_UNNAMED_PRESERVED_BLOCK = "preserved"
_BLOCK_NAME_PATTERN = re.compile(r"[!-~]{1,75}")

_CIF_LABEL_FIELDS = (
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
)


def residue_map_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / RESIDUE_MAP_FILENAME


def preserved_blocks_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / PRESERVED_BLOCKS_FILENAME


def atom_b_factors_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / ATOM_B_FACTORS_FILENAME


def atom_anisotrop_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / ATOM_ANISOTROP_FILENAME


def cryst1_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / CRYST1_FILENAME


def pdb_records_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / PDB_RECORDS_FILENAME


def disulfides_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / DISULFIDES_FILENAME


def covalent_links_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / COVALENT_LINKS_FILENAME


def is_valid_block_name(name: str) -> bool:
    return bool(_BLOCK_NAME_PATTERN.fullmatch(name))


def save_preserved_blocks(
    structure_path: str | Path,
    output_dir: str | Path,
    struct_conn_path: str | Path | None = None,
) -> Path | None:
    """Copy the PRESERVED_CATEGORIES present in the data block of a
    CIF input to preserved_blocks.cif, under the input's block name. Returns
    its path, or None when the input has none of them and no valid block name
    (no file is written).

    struct_conn_path: the single-conformer copy of the input
    (services.altlocs), whose _struct_conn keeps only the rows of the chosen
    conformer; the other categories are copied verbatim from structure_path."""

    source_file = pdbx.CIFFile.read(str(structure_path))
    source = source_file.block
    source_name = next(iter(source_file.keys()))
    block = pdbx.CIFBlock()
    for name in PRESERVED_CATEGORIES:
        if name in source:
            block[name] = source[name]
    if struct_conn_path is not None and Path(struct_conn_path) != Path(structure_path):
        selected = pdbx.CIFFile.read(str(struct_conn_path)).block
        if "struct_conn" in selected:
            block["struct_conn"] = selected["struct_conn"]
        elif "struct_conn" in block:
            del block["struct_conn"]
    valid_name = is_valid_block_name(source_name)
    if not valid_name:
        logger.add(
            "Input data block name is not a valid CIF block name, the result uses the default",
            level="WARNING",
            input_block_name=source_name,
            result_block_name=DEFAULT_BLOCK_NAME,
        )
    if not len(block) and not valid_name:
        logger.add("Input has no metadata, entity or struct_conn categories to preserve")
        return None

    preserved = pdbx.CIFFile()
    preserved[source_name if valid_name else _UNNAMED_PRESERVED_BLOCK] = block
    path = preserved_blocks_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    preserved.write(str(path))
    logger.add(
        "Input metadata, entity and struct_conn categories preserved",
        categories=list(block.keys()),
        absent_categories=[name for name in PRESERVED_CATEGORIES if name not in block],
        input_block_name=source_name,
        preserved_blocks_path=str(path),
    )
    return path


CRYSTAL_RECORDS = ("CRYST1", "SCALE1", "SCALE2", "SCALE3")


def save_cryst1(structure_path: str | Path, output_dir: str | Path) -> Path | None:
    """Copy the first CRYST1, SCALE1, SCALE2 and SCALE3 record of a PDB input
    verbatim to cryst1.pdb, in this order. Returns its path, or None when the
    input has none of them (no file is written)."""

    records: dict[str, str] = {}
    with open(structure_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            name = line[:6]
            if name in CRYSTAL_RECORDS and name not in records:
                records[name] = line.rstrip("\r\n")
    if not records:
        logger.add("Input has no CRYST1 or SCALE records, the result gets none")
        return None
    lines = [records[name] for name in CRYSTAL_RECORDS if name in records]
    path = cryst1_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    logger.add(
        "Input CRYST1 and SCALE records preserved",
        records=[line[:6] for line in lines],
        absent_records=[name for name in CRYSTAL_RECORDS if name not in records],
        cryst1_path=str(path),
    )
    return path


def load_crystal_records(path: str | Path) -> list[str]:
    """The CRYST1 and SCALEn lines of cryst1.pdb (without line breaks), in
    file order; [] when the file does not exist. A file of an older run holds
    the CRYST1 line only."""

    path = Path(path)
    if not path.is_file():
        return []
    return [
        line.rstrip("\r")
        for line in path.read_text(encoding="utf-8").split("\n")
        if line[:6] in CRYSTAL_RECORDS
    ]


PDB_LINK_RECORD = "LINK  "
PDB_TER_RECORD = "TER   "
# resName, chainID, resSeq and iCode of an ATOM/HETATM/TER record
PDB_RESIDUE_FIELDS = slice(17, 27)


def save_pdb_records(structure_path: str | Path, output_dir: str | Path) -> Path | None:
    """Copy the LINK records and the TER records of model 1 of a PDB input to
    pdb_records.pdb, in file order. LINK records verbatim; a TER record verbatim
    when it names its residue, else with the residue fields (columns 18-27) of
    the atom record before it. Returns its path, or None when the input has
    neither (no file is written)."""

    records: list[str] = []
    previous_atom: str | None = None
    with open(structure_path, encoding="utf-8", errors="replace") as handle:
        in_model_1 = True
        for raw in handle:
            line = raw.rstrip("\r\n")
            record = line[:6]
            if record == PDB_LINK_RECORD:
                records.append(line)
            elif record == "ENDMDL":
                in_model_1 = False
            elif not in_model_1:
                continue
            elif record in ("ATOM  ", "HETATM"):
                previous_atom = line
            elif record.rstrip() == "TER":
                line = line.ljust(80)
                if not line[PDB_RESIDUE_FIELDS].strip():
                    if previous_atom is None:
                        continue
                    line = (
                        line[:PDB_RESIDUE_FIELDS.start]
                        + previous_atom.ljust(80)[PDB_RESIDUE_FIELDS]
                        + line[PDB_RESIDUE_FIELDS.stop:]
                    )
                records.append(PDB_TER_RECORD + line[6:])
    if not records:
        logger.add("Input has no LINK or TER records, the result gets none")
        return None
    path = pdb_records_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in records), encoding="utf-8")
    logger.add(
        "Input LINK and TER records preserved",
        link_count=sum(1 for line in records if line[:6] == PDB_LINK_RECORD),
        ter_count=sum(1 for line in records if line[:6] == PDB_TER_RECORD),
        pdb_records_path=str(path),
    )
    return path


def load_pdb_records(path: str | Path) -> tuple[list[str], list[str]]:
    """The LINK lines and the TER lines of pdb_records.pdb (without line
    breaks), each in file order; both [] when the file does not exist (runs
    made before it existed)."""

    path = Path(path)
    if not path.is_file():
        return [], []
    lines = [line.rstrip("\r") for line in path.read_text(encoding="utf-8").split("\n")]
    return (
        [line for line in lines if line[:6] == PDB_LINK_RECORD],
        [line for line in lines if line[:6] == PDB_TER_RECORD],
    )


ResidueIdentity = tuple[str, int, str]


def _residue_identity_or_none(chain: str, seq_id: str, ins_code: str) -> ResidueIdentity | None:
    try:
        return chain.strip(), int(seq_id), normalize_ins_code(ins_code)
    except ValueError:
        return None


def save_disulfides(structure_path: str | Path, suffix: str, output_dir: str | Path) -> Path | None:
    """Save the disulfide bonds the input declares to disulfides.json as pairs
    of original (author chain, auth_seq_id, insertion code). CIF: _struct_conn
    rows of type disulf with author fields; PDB: SSBOND records. Returns its
    path, or None when the input declares none (no file is written)."""

    pairs: list[tuple[ResidueIdentity | None, ResidueIdentity | None]] = []
    if suffix == "cif":
        block = pdbx.CIFFile.read(str(structure_path)).block
        if "struct_conn" in block:
            struct_conn = block["struct_conn"]
            partners_1, use_auth = struct_conn_partners(struct_conn, 1)
            partners_2, _ = struct_conn_partners(struct_conn, 2)
            if use_auth:
                conn_types = _column(struct_conn, "conn_type_id")
                pairs = [
                    (_residue_identity_or_none(*p1[:3]), _residue_identity_or_none(*p2[:3]))
                    for conn_type, p1, p2 in zip(conn_types, partners_1, partners_2)
                    if str(conn_type).strip().lower() == "disulf"
                ]
    else:
        with open(structure_path, encoding="utf-8", errors="replace") as handle:
            # SSBOND columns: chain 16, residue 18-21, insertion code 22; partner at 30, 32-35, 36
            pairs = [
                (
                    _residue_identity_or_none(line[15], line[17:21], line[21]),
                    _residue_identity_or_none(line[29], line[31:35], line[35]),
                )
                for line in (raw.ljust(36) for raw in handle)
                if line.startswith("SSBOND")
            ]

    pairs = [pair for pair in pairs if None not in pair]
    if not pairs:
        return None
    path = disulfides_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pairs": pairs}, indent=1), encoding="utf-8")
    logger.add("Input disulfide bonds saved", disulfide_count=len(pairs), disulfides_path=str(path))
    return path


def load_disulfides(path: str | Path) -> list[tuple[ResidueIdentity, ResidueIdentity]]:
    """Residue identity pairs of disulfides.json, [] when the file does not exist."""

    path = Path(path)
    if not path.is_file():
        return []
    return [
        tuple((str(chain), int(seq_id), normalize_ins_code(ins_code)) for chain, seq_id, ins_code in pair)
        for pair in json.loads(path.read_text(encoding="utf-8"))["pairs"]
    ]


AtomIdentity = tuple[str, int, str, str, str]


def _atom_identity_or_none(
    chain: str, seq_id: str, ins_code: str, comp_id: str, atom_name: str
) -> AtomIdentity | None:
    residue = _residue_identity_or_none(chain, seq_id, ins_code)
    if residue is None or not atom_name.strip():
        return None
    return (*residue, comp_id.strip(), atom_name.strip())


def is_non_metal_element(element: str | None) -> bool:
    """Whether an element forms the covalent bonds the workflow checks
    (services/interresidue_bonds.py): a non-metal of the covalent radii table."""

    return element in COVALENT_RADII and element not in METAL_CLASS


# atom name fields of the two partners of a PDB LINK record
PDB_LINK_NAMES = (slice(12, 16), slice(42, 46))


def pdb_link_partners(line: str) -> tuple[AtomIdentity | None, AtomIdentity | None]:
    """Original atom identities of both partners of a PDB LINK record (None for
    a partner without a valid identity), whatever their symmetry operators."""

    line = line.rstrip("\r\n").ljust(80)
    return (
        _atom_identity_or_none(line[21], line[22:26], line[26], line[17:20], line[12:16]),
        _atom_identity_or_none(line[51], line[52:56], line[56], line[47:50], line[42:46]),
    )


def pdb_link_same_copy(line: str) -> bool:
    """Whether both partners of a PDB LINK record have the same symmetry operator"""

    line = line.rstrip("\r\n").ljust(80)
    return line[59:65].strip() == line[66:72].strip()


#: Symmetry operators of declared links within the asymmetric unit
#: (_struct_conn ptnr*_symmetry, PDB LINK sym1/sym2).
_IDENTITY_OPERATORS = {"1_555", "1555", "?", ".", ""}

#: Declared covalent link: (original author chain, auth_seq_id, insertion
#: code, residue name, atom name) of both atoms and the bond order ("doub",
#: "trip" from _struct_conn.pdbx_value_order, else "").
CovalentLink = tuple[AtomIdentity, AtomIdentity, str]


def _link_atom(chain: str, seq_id: str, ins_code: str, res_name: str, atom_name: str):
    residue = _residue_identity_or_none(chain, seq_id, ins_code)
    if residue is None or not str(res_name).strip() or not str(atom_name).strip():
        return None
    return (*residue, str(res_name).strip(), str(atom_name).strip())


def _declared_covalent_links(
    structure_path: str | Path, suffix: str, output_dir: str | Path
) -> list[CovalentLink] | None:
    """Covalent links the input declares within the asymmetric unit, None when
    the input cannot declare them (CIF _struct_conn without author fields or
    a CIF input without preserved categories). CIF: _struct_conn rows of type
    covale* of preserved_blocks.cif (the rows of the kept altlocs); PDB: LINK
    and LINKR records."""

    links: list[CovalentLink] = []
    if suffix == "cif":
        preserved = preserved_blocks_path(output_dir)
        if not preserved.exists():
            return None
        block = pdbx.CIFFile.read(str(preserved)).block
        if "struct_conn" not in block:
            return links
        struct_conn = block["struct_conn"]
        partners_1, use_auth_1 = struct_conn_partners(struct_conn, 1)
        partners_2, use_auth_2 = struct_conn_partners(struct_conn, 2)
        if not (use_auth_1 and use_auth_2):
            return None
        conn_types = _column(struct_conn, "conn_type_id")
        symmetry_1 = _column(struct_conn, "ptnr1_symmetry", default="1_555")
        symmetry_2 = _column(struct_conn, "ptnr2_symmetry", default="1_555")
        orders = _column(struct_conn, "pdbx_value_order", default="?")
        for row, conn_type in enumerate(conn_types):
            if not str(conn_type).strip().lower().startswith("covale"):
                continue
            if str(symmetry_1[row]).strip() not in _IDENTITY_OPERATORS \
                    or str(symmetry_2[row]).strip() not in _IDENTITY_OPERATORS:
                continue
            atom_1, atom_2 = _link_atom(*partners_1[row]), _link_atom(*partners_2[row])
            if atom_1 is None or atom_2 is None:
                continue
            order = str(orders[row]).strip().lower()
            links.append((atom_1, atom_2, order if order in ("doub", "trip") else ""))
        return links
    with open(structure_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith(("LINK  ", "LINKR ")):
                continue
            line = line.rstrip("\n").ljust(80)
            if line[59:65].strip() not in _IDENTITY_OPERATORS or line[66:72].strip() not in _IDENTITY_OPERATORS:
                continue
            atom_1 = _link_atom(line[21], line[22:26], line[26], line[17:20], line[12:16])
            atom_2 = _link_atom(line[51], line[52:56], line[56], line[47:50], line[42:46])
            if atom_1 is None or atom_2 is None:
                continue
            links.append((atom_1, atom_2, ""))
    return links


def save_covalent_links(structure_path: str | Path, suffix: str, output_dir: str | Path) -> Path | None:
    """Save the covalent links the input declares (see _declared_covalent_links)
    to covalent_links.json; for CIF input after save_preserved_blocks. The file
    is written whenever the input can declare links, also with none. Links
    with a metal partner are kept; their users filter them. Returns its path,
    or None (no file).

    covalent_links.json schema (version 2)::

        {"version": 2,
         "links": [{"atom_1": ["A", 216, "", "LYS", "NZ"],
                    "atom_2": ["B", 301, "", "RET", "C15"],
                    "order": "doub"}]}
    """

    links = _declared_covalent_links(structure_path, suffix, output_dir)
    if links is None:
        return None
    path = covalent_links_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": COVALENT_LINKS_VERSION,
        "links": [{"atom_1": list(a), "atom_2": list(b), "order": order} for a, b, order in links],
    }
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    logger.add("Input covalent links saved", covalent_link_count=len(links), covalent_links_path=str(path))
    return path


def load_covalent_links(path: str | Path) -> list[CovalentLink] | None:
    """Links of covalent_links.json, None when the file does not exist (the
    input could not declare links, or a run made before the file existed)."""

    path = Path(path)
    if not path.is_file():
        return None

    def atom(values: list[Any]) -> AtomIdentity:
        chain, seq_id, ins_code, res_name, atom_name = values
        return str(chain), int(seq_id), normalize_ins_code(ins_code), str(res_name), str(atom_name)

    return [
        (atom(link["atom_1"]), atom(link["atom_2"]), str(link.get("order", "")))
        for link in json.loads(path.read_text(encoding="utf-8"))["links"]
    ]


def _column(category: Any, *names: str, default: str = ".") -> np.ndarray:
    """First present column of ``names`` as strings, else ``default`` per row."""

    for name in names:
        if name in category:
            return category[name].as_array(str)
    return np.full(category.row_count, default)


def _identities(*columns: np.ndarray) -> list[tuple[str, str, str, str, str]]:
    """(chain, seq_id, ins_code, comp_id, atom_id) per row of the given columns."""

    return [
        (str(c).strip(), str(s).strip(), normalize_ins_code(i), str(comp).strip(), str(a).strip())
        for c, s, i, comp, a in zip(*columns)
    ]


def struct_conn_partners(
    struct_conn: Any, partner: int
) -> tuple[list[tuple[str, str, str, str, str]], bool]:
    """(chain, seq_id, ins_code, comp_id, atom_id) of partner 1 or 2 of every
    struct_conn row, and whether the author fields are used (True) or the
    label fields, when the author fields are absent (False)."""

    ptnr = f"ptnr{partner}"
    use_auth = f"{ptnr}_auth_asym_id" in struct_conn and f"{ptnr}_auth_seq_id" in struct_conn
    prefix = "auth" if use_auth else "label"
    partners = _identities(
        _column(struct_conn, f"{ptnr}_{prefix}_asym_id"),
        _column(struct_conn, f"{ptnr}_{prefix}_seq_id"),
        _column(struct_conn, f"pdbx_{ptnr}_PDB_ins_code"),
        _column(struct_conn, f"{ptnr}_label_comp_id", f"{ptnr}_auth_comp_id"),
        _column(struct_conn, f"{ptnr}_label_atom_id"),
    )
    return partners, use_auth


def atom_site_identities(atom_site: Any, use_auth: bool) -> list[tuple[str, str, str, str, str]]:
    """(chain, seq_id, ins_code, comp_id, atom_id) of every atom_site row, in
    the same fields struct_conn_partners uses."""

    if use_auth:
        chains = _column(atom_site, "auth_asym_id", "label_asym_id")
        seq_ids = _column(atom_site, "auth_seq_id", "label_seq_id")
    else:
        chains = _column(atom_site, "label_asym_id", "auth_asym_id")
        seq_ids = _column(atom_site, "label_seq_id", "auth_seq_id")
    return _identities(
        chains,
        seq_ids,
        _column(atom_site, "pdbx_PDB_ins_code"),
        _column(atom_site, "label_comp_id", "auth_comp_id"),
        _column(atom_site, "label_atom_id", "auth_atom_id"),
    )


def take_category_rows(category: Any, keep: np.ndarray) -> Any:
    """New CIFCategory with the rows of ``category`` where ``keep`` is True,
    values and masks copied unchanged."""

    taken = pdbx.CIFCategory()
    for name in category.keys():
        column = category[name]
        mask = column.mask.array[keep] if column.mask is not None else None
        taken[name] = pdbx.CIFColumn(pdbx.CIFData(column.data.array[keep]), mask)
    return taken


def load_preserved_categories(path: str | Path) -> tuple[str, dict[str, Any]] | None:
    """(input data block name, category name -> CIFCategory) from
    preserved_blocks.cif, None when the file does not exist. A file without
    the input's block name gives DEFAULT_BLOCK_NAME."""

    path = Path(path)
    if not path.is_file():
        return None
    preserved = pdbx.CIFFile.read(str(path))
    name = next(iter(preserved.keys()))
    block = preserved.block
    if name == _UNNAMED_PRESERVED_BLOCK or not is_valid_block_name(name):
        name = DEFAULT_BLOCK_NAME
    return name, {category: block[category] for category in block.keys()}


def normalize_ins_code(value: Any) -> str:
    text = str(value).strip()
    return "" if text in (".", "?") else text


def _residue_identity(atoms: Any, start: int) -> tuple[str, int, str, str]:
    return (
        str(atoms.chain_id[start]).strip(),
        int(atoms.res_id[start]),
        normalize_ins_code(atoms.ins_code[start]),
        str(atoms.res_name[start]).strip(),
    )


def _first_model(atoms: Any) -> Any:
    return atoms[0] if isinstance(atoms, struc.AtomArrayStack) else atoms


def count_input_models(structure_path: str | Path, suffix: str) -> int:
    """Number of models in the input (PDB MODEL records, CIF pdbx_PDB_model_num)."""

    if suffix == "cif":
        return pdbx.get_model_count(pdbx.CIFFile.read(str(structure_path)))
    return pdb.PDBFile.read(str(structure_path)).get_model_count()


def capture_input_residues(structure_path: str | Path, suffix: str) -> list[dict[str, Any]]:
    """Original identity of every residue of the input (model 1 of the
    single-conformer copy, services.altlocs), in file order. Each entry has the ``original`` fields of
    residue_map.json plus ``res_name`` (author residue name, used for joining)."""

    path = Path(structure_path)
    if suffix == "cif":
        cif = pdbx.CIFFile.read(str(path))
        atoms = pdbx.get_structure(cif, model=1, use_author_fields=True)
        atom_site = cif.block["atom_site"]

        def column(name: str, fallback: str | None = None) -> np.ndarray:
            for candidate in (name, fallback):
                if candidate and candidate in atom_site:
                    return atom_site[candidate].as_array(str)
            return np.full(atom_site.row_count, ".")

        # label fields of the first atom_site row of each author residue
        auth_keys = zip(
            column("auth_asym_id", "label_asym_id"),
            column("auth_seq_id", "label_seq_id"),
            column("pdbx_PDB_ins_code"),
            column("auth_comp_id", "label_comp_id"),
        )
        label_columns = [column(name) for name in _CIF_LABEL_FIELDS]
        labels: dict[tuple[str, str, str, str], dict[str, str]] = {}
        for row, (chain, seq, ins, comp) in enumerate(auth_keys):
            key = (chain.strip(), seq.strip(), normalize_ins_code(ins), comp.strip())
            if key not in labels:
                labels[key] = {
                    name: str(values[row]).strip()
                    for name, values in zip(_CIF_LABEL_FIELDS, label_columns)
                }
    else:
        atoms = _first_model(load_structure(str(path), model=1))
        labels = {}

    entries: list[dict[str, Any]] = []
    for start in struc.get_residue_starts(atoms):
        chain, res_id, ins, res_name = _residue_identity(atoms, int(start))
        entry: dict[str, Any] = {
            "auth_asym_id": chain,
            "auth_seq_id": res_id,
            "pdbx_PDB_ins_code": ins,
        }
        if suffix == "cif":
            entry.update(
                labels.get((chain, str(res_id), ins, res_name))
                or {name: "." for name in _CIF_LABEL_FIELDS}
            )
        else:
            entry["label_comp_id"] = res_name
        entry["res_name"] = res_name
        entries.append(entry)

    logger.add(
        "Original residue identities captured",
        input_format=suffix,
        residue_count=len(entries),
    )
    return entries


def internal_residue_ids(atoms: Any) -> np.ndarray:
    """Per-atom internal residue numbers: 1..n per chain_id in order of
    appearance, never restarting within a chain_id."""

    starts = struc.get_residue_starts(atoms)
    res_ids = np.zeros(atoms.array_length(), dtype=int)
    counters: dict[str, int] = {}
    bounds = list(starts) + [atoms.array_length()]
    for start, stop in zip(bounds[:-1], bounds[1:]):
        chain = str(atoms.chain_id[start]).strip()
        counters[chain] = counters.get(chain, 0) + 1
        res_ids[start:stop] = counters[chain]
    return res_ids


def _join(
    residues: list[tuple[str, int, str, str]],
    originals: list[dict[str, Any]],
) -> tuple[list[int | None], dict[str, int]]:
    """Index of the original entry of each residue (None if unmatched).

    Passes, each only on what is still unmatched: (1) chain + number + ins
    code + name; (2) chain + number + ins code (renamed residue); (3) in-chain
    alignment of the residue-name sequences (renumbered residue)."""

    matched: list[int | None] = [None] * len(residues)
    used = [False] * len(originals)
    counts = {"exact": 0, "renamed": 0, "aligned": 0}

    def original_key(entry: dict[str, Any]) -> tuple[str, int, str]:
        return (
            entry["auth_asym_id"], int(entry["auth_seq_id"]), entry["pdbx_PDB_ins_code"]
        )

    by_full: dict[tuple[str, int, str, str], list[int]] = {}
    by_position: dict[tuple[str, int, str], list[int]] = {}
    for j, entry in enumerate(originals):
        by_full.setdefault((*original_key(entry), entry["res_name"]), []).append(j)
        by_position.setdefault(original_key(entry), []).append(j)

    def take(candidates: list[int] | None) -> int | None:
        for j in candidates or []:
            if not used[j]:
                used[j] = True
                return j
        return None

    for i, residue in enumerate(residues):
        j = take(by_full.get(residue))
        if j is not None:
            matched[i] = j
            counts["exact"] += 1

    for i, residue in enumerate(residues):
        if matched[i] is None:
            candidates = [j for j in by_position.get(residue[:3], []) if not used[j]]
            if len(candidates) == 1:
                matched[i] = take(candidates)
                counts["renamed"] += 1

    chains = dict.fromkeys(residue[0] for residue in residues)
    for chain in chains:
        free_residues = [
            i for i, residue in enumerate(residues) if residue[0] == chain and matched[i] is None
        ]
        free_originals = [
            j for j, entry in enumerate(originals) if entry["auth_asym_id"] == chain and not used[j]
        ]
        if not free_residues or not free_originals:
            continue
        matcher = difflib.SequenceMatcher(
            a=[residues[i][3] for i in free_residues],
            b=[originals[j]["res_name"] for j in free_originals],
            autojunk=False,
        )
        for block in matcher.get_matching_blocks():
            for offset in range(block.size):
                i = free_residues[block.a + offset]
                j = free_originals[block.b + offset]
                matched[i] = j
                used[j] = True
                counts["aligned"] += 1

    return matched, counts


def build_residue_map(
    atoms: Any,
    internal_ids: np.ndarray | None,
    originals: list[dict[str, Any]] | None,
    input_format: str,
) -> dict[str, Any]:
    """residue_map.json payload. ``atoms`` holds the residue identities before
    renumbering (as they appear after the optional PDBFixer step);
    ``internal_ids`` the per-atom internal numbers, or None for an identity map
    (internal identity = the identity in ``atoms``)."""

    atoms = _first_model(atoms)
    starts = [int(start) for start in struc.get_residue_starts(atoms)]
    residues = [_residue_identity(atoms, start) for start in starts]
    matched, counts = _join(residues, originals or [])

    entries = []
    for start, residue, j in zip(starts, residues, matched):
        chain, res_id, ins, res_name = residue
        if internal_ids is None:
            internal = {"chain_id": chain, "res_id": res_id, "ins_code": ins, "res_name": res_name}
        else:
            internal = {
                "chain_id": chain,
                "res_id": int(internal_ids[start]),
                "ins_code": "",
                "res_name": res_name,
            }
        original = None
        if j is not None:
            original = {
                key: value for key, value in originals[j].items() if key != "res_name"
            }
        entries.append({"internal": internal, "original": original})
        if original is None:
            logger.add_warning(
                "Residue has no match in the input, it keeps the internal numbering",
                residue_name=res_name,
                chain_id=internal["chain_id"],
                residue_id=internal["res_id"],
            )

    unmatched = matched.count(None)
    logger.add(
        "Residue map built",
        residue_count=len(entries),
        exact_matches=counts["exact"],
        renamed_matches=counts["renamed"],
        aligned_matches=counts["aligned"],
        unmatched_residue_count=unmatched,
        identity_map=internal_ids is None,
    )
    return {
        "version": RESIDUE_MAP_VERSION,
        "input_format": input_format,
        "residues": entries,
    }


def write_residue_map(output_dir: str | Path, payload: dict[str, Any]) -> Path:
    path = residue_map_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    logger.add("Residue map saved", residue_map_path=str(path))
    return path


def load_residue_lookup(
    path: str | Path,
) -> dict[tuple[str, int, str], dict[str, Any] | None] | None:
    """(internal chain_id, res_id, ins_code) -> original identity (None when the
    residue has no original). None when the file does not exist."""

    path = Path(path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, int, str], dict[str, Any] | None] = {}
    for entry in payload.get("residues", []):
        internal = entry["internal"]
        key = (
            str(internal["chain_id"]),
            int(internal["res_id"]),
            normalize_ins_code(internal.get("ins_code", "")),
        )
        lookup.setdefault(key, entry.get("original"))
    return lookup


def capture_atom_b_factors(
    structure_path: str | Path, suffix: str, output_dir: str | Path
) -> Path:
    """B-factor and occupancy of every heavy atom of the input (model 1 of
    the single-conformer copy, services.altlocs, author fields), keyed by its
    original identity, written to atom_b_factors.json. A missing input value
    ('?' / '.') is stored as null.

    atom_b_factors.json schema (version 2)::

        {"version": 2, "input_format": "cif",
         "atoms": [["A", 1, "", "MET", "N", 23.45, 1.0], ...]}  # chain, res_id, ins_code,
                                                               # res_name, atom_name,
                                                               # B or null, occupancy or null

    Version 1 files (older runs) have no occupancy: [..., atom_name, B].
    """

    path = Path(structure_path)
    if suffix == "cif":
        cif = pdbx.CIFFile.read(str(path))
        atoms = pdbx.get_structure(
            cif, model=1, use_author_fields=True,
            extra_fields=["b_factor", "occupancy", "atom_id"],
        )
        atom_site = cif.block["atom_site"]
        # biotite reads '?' and '.' as 0.0: take the raw columns with their masks
        b_factors = _raw_atom_site_values(atom_site, "B_iso_or_equiv", atoms, atoms.b_factor)
        occupancies = _raw_atom_site_values(atom_site, "occupancy", atoms, atoms.occupancy)
    else:
        atoms = _first_model(
            load_structure(str(path), model=1, extra_fields=["b_factor", "occupancy"])
        )
        b_factors = [float(value) for value in atoms.b_factor]
        occupancies = [float(value) for value in atoms.occupancy]

    entries: list[list[Any]] = []
    seen: set[tuple[str, int, str, str, str]] = set()
    duplicates = 0
    hydrogens = 0
    for i, (b_factor, occupancy) in enumerate(zip(b_factors, occupancies)):
        if str(atoms.element[i]).strip().upper() in HYDROGEN_ELEMENTS:
            hydrogens += 1
            continue
        key = (
            str(atoms.chain_id[i]).strip(),
            int(atoms.res_id[i]),
            normalize_ins_code(atoms.ins_code[i]),
            str(atoms.res_name[i]).strip(),
            str(atoms.atom_name[i]).strip(),
        )
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        entries.append([*key, b_factor, occupancy])

    out_path = atom_b_factors_path(output_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({
            "version": ATOM_B_FACTORS_VERSION,
            "input_format": suffix,
            "atoms": entries,
        }),
        encoding="utf-8",
    )
    if duplicates:
        logger.add(
            "Duplicate input atom keys, the first B-factor and occupancy are kept",
            level="WARNING",
            duplicate_atom_count=duplicates,
        )
    logger.add(
        "Input B-factors and occupancies captured",
        heavy_atom_count=len(entries),
        missing_b_factor_count=sum(1 for entry in entries if entry[5] is None),
        missing_occupancy_count=sum(1 for entry in entries if entry[6] is None),
        partial_occupancy_count=sum(
            1 for entry in entries if entry[6] is not None and entry[6] < 1.0
        ),
        skipped_hydrogen_count=hydrogens,
        atom_b_factors_path=str(out_path),
    )
    return out_path


def _raw_atom_site_values(
    atom_site: Any, name: str, atoms: Any, parsed: np.ndarray
) -> list[float | None]:
    """Value of an atom_site float column per atom of ``atoms`` (read with
    the atom_id extra field), None where the input has '?' / '.'."""

    if name not in atom_site:
        return [None] * atoms.array_length()
    if "id" not in atom_site:
        # no _atom_site.id to join the raw column on: biotite's values are
        # used, so an input '?' / '.' cannot be told apart from 0.0
        logger.add(
            f"Input atom_site has no id column, missing {name} values are read as 0.0",
            level="WARNING",
        )
        return [float(value) for value in parsed]
    column = atom_site[name]
    present = (
        column.mask.array == pdbx.MaskValue.PRESENT
        if column.mask is not None
        else np.ones(atom_site.row_count, dtype=bool)
    )
    raw_values = column.as_array(float, masked_value=0.0)
    by_id = {
        int(atom_id): (float(value) if is_present else None)
        for atom_id, value, is_present in zip(
            atom_site["id"].as_array(int), raw_values, present
        )
    }
    return [by_id.get(int(atom_id)) for atom_id in atoms.atom_id]


def _atom_b_factor_entries(path: str | Path) -> tuple[int, list[list[Any]]] | None:
    path = Path(path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return int(payload.get("version", 1)), payload.get("atoms", [])


def load_atom_b_factors(
    path: str | Path,
) -> dict[tuple[str, int, str, str, str], float | None] | None:
    """Original atom key -> input B-factor (None: missing in the input). None
    when the file does not exist."""

    loaded = _atom_b_factor_entries(path)
    if loaded is None:
        return None
    lookup: dict[tuple[str, int, str, str, str], float | None] = {}
    for chain, res_id, ins_code, res_name, atom_name, b_factor, *_ in loaded[1]:
        key = (str(chain), int(res_id), normalize_ins_code(ins_code), str(res_name), str(atom_name))
        lookup.setdefault(key, None if b_factor is None else float(b_factor))
    return lookup


def load_atom_occupancies(
    path: str | Path,
) -> dict[tuple[str, int, str, str, str], float | None] | None:
    """Original atom key -> input occupancy (None: missing in the input).
    None when the file does not exist or is version 1 (no occupancy)."""

    loaded = _atom_b_factor_entries(path)
    if loaded is None or loaded[0] < 2:
        return None
    lookup: dict[tuple[str, int, str, str, str], float | None] = {}
    for chain, res_id, ins_code, res_name, atom_name, _, occupancy in loaded[1]:
        key = (str(chain), int(res_id), normalize_ins_code(ins_code), str(res_name), str(atom_name))
        lookup.setdefault(key, None if occupancy is None else float(occupancy))
    return lookup


def anisotrop_site_column(name: str) -> str | None:
    """The _atom_site column an _atom_site_anisotrop identity column copies
    (pdbx_label_atom_id -> label_atom_id, ...); None for a data column
    (U[i][j], B[i][j], their esds)."""

    if name in ("id", "type_symbol", "pdbx_PDB_ins_code"):
        return name
    for prefix in ("pdbx_label_", "pdbx_auth_"):
        if name.startswith(prefix):
            return name[len("pdbx_"):]
    return None


def capture_atom_anisotrop(
    structure_path: str | Path, suffix: str, output_dir: str | Path
) -> Path | None:
    """Anisotropic displacement data of every heavy atom of the input that has
    it (model 1 of the single-conformer copy, services.altlocs, author fields), keyed by its
    original identity, written to atom_anisotrop.json. Nothing is written when
    the input has no anisotropic data.

    atom_anisotrop.json schema (version 1)::

        {"version": 1, "input_format": "cif",
         "columns": ["id", "type_symbol", ..., "U[1][1]", ...],  # CIF input only
         "atoms": [["A", 1, "", "MET", "N", <values>], ...]}

    <values> are the input's raw texts: for CIF the data columns of
    _atom_site_anisotrop (see anisotrop_site_column) in column order, for PDB
    columns 29-70 of the ANISOU record.
    """

    path = Path(structure_path)
    columns = None
    if suffix == "cif":
        cif = pdbx.CIFFile.read(str(path))
        if "atom_site_anisotrop" not in cif.block:
            return None
        anisotrop = cif.block["atom_site_anisotrop"]
        columns = list(anisotrop.keys())
        data_columns = [
            anisotrop[name].as_array(str)
            for name in columns
            if anisotrop_site_column(name) is None
        ]
        by_id = {
            atom_id: [str(column[row]) for column in data_columns]
            for row, atom_id in enumerate(anisotrop["id"].as_array(str))
        }
        atoms = pdbx.get_structure(cif, model=1, use_author_fields=True, extra_fields=["atom_id"])
    else:
        pdb_file = pdb.PDBFile.read(str(path))
        by_id = {}
        for line in pdb_file.lines:
            if line.startswith("ENDMDL"):
                break
            if line.startswith("ANISOU") and line[6:11].strip():
                by_id.setdefault(
                    str(decode_hybrid36(line[6:11].strip())),
                    line.ljust(80)[PDB_ANISOU_VALUES],
                )
        if not by_id:
            return None
        atoms = _first_model(pdb_file.get_structure(model=1, extra_fields=["atom_id"]))

    entries: list[list[Any]] = []
    seen: set[tuple[str, int, str, str, str]] = set()
    for i, atom_id in enumerate(atoms.atom_id):
        values = by_id.get(str(atom_id))
        if values is None or str(atoms.element[i]).strip().upper() in HYDROGEN_ELEMENTS:
            continue
        key = (
            str(atoms.chain_id[i]).strip(),
            int(atoms.res_id[i]),
            normalize_ins_code(atoms.ins_code[i]),
            str(atoms.res_name[i]).strip(),
            str(atoms.atom_name[i]).strip(),
        )
        if key not in seen:
            seen.add(key)
            entries.append([*key, values])

    out_path = atom_anisotrop_path(output_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({
            "version": ATOM_ANISOTROP_VERSION,
            "input_format": suffix,
            "columns": columns,
            "atoms": entries,
        }),
        encoding="utf-8",
    )
    logger.add(
        "Input anisotropic data captured",
        heavy_atom_count=len(entries),
        input_row_count=len(by_id),
        atom_anisotrop_path=str(out_path),
    )
    return out_path


def load_atom_anisotrop(
    path: str | Path,
) -> tuple[str, list[str] | None, dict[tuple[str, int, str, str, str], Any]] | None:
    """(input format, CIF columns, original atom key -> values) from
    atom_anisotrop.json; None when the file does not exist."""

    path = Path(path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, int, str, str, str], Any] = {}
    for chain, res_id, ins_code, res_name, atom_name, values in payload["atoms"]:
        key = (str(chain), int(res_id), normalize_ins_code(ins_code), str(res_name), str(atom_name))
        lookup.setdefault(key, values)
    return payload["input_format"], payload["columns"], lookup


def capture_input_metadata(
    structure_path: str | Path, suffix: str, input_path: str | Path, output_dir: str | Path
) -> list[dict[str, Any]]:
    """Capture the input metadata the later steps and the OutputFinalizer restore; return the
    original residue identities (capture_input_residues). structure_path: the single-conformer
    copy of the input (services.altlocs); input_path: the input itself."""

    if suffix == "cif":
        # metadata, entity and struct_conn categories and the data block name,
        # copied to the CIF result by the OutputFinalizer; struct_conn of the
        # chosen conformer, everything else verbatim from the input
        save_preserved_blocks(input_path, output_dir, struct_conn_path=structure_path)
    else:
        # CRYST1 and SCALEn records, copied to the PDB result by the OutputFinalizer
        save_cryst1(structure_path, output_dir)
        # LINK and TER records, written to the PDB result by the OutputFinalizer
        save_pdb_records(structure_path, output_dir)
    # per-atom input B-factors and occupancies, restored by the OutputFinalizer
    capture_atom_b_factors(structure_path, suffix, output_dir)
    # per-atom input anisotropic data, copied by the OutputFinalizer
    capture_atom_anisotrop(structure_path, suffix, output_dir)
    # declared disulfide bonds, kept free of hydrogens by the final Hydride step
    save_disulfides(structure_path, suffix, output_dir)
    # other declared covalent links (covale rows, LINK/LINKR records) with their
    # bond orders, added to the bond list by both Hydride steps; after
    # save_preserved_blocks, whose struct_conn rows it reads
    # (services/hydride_services.py)
    save_covalent_links(structure_path, suffix, output_dir)
    # only model 1 is used; warn about the dropped ones
    model_count = count_input_models(structure_path, suffix)
    if model_count > 1:
        logger.add(
            "Input has more than one model, only model 1 is used",
            level="WARNING",
            model_count=model_count,
            dropped_model_count=model_count - 1,
        )
    return capture_input_residues(structure_path=structure_path, suffix=suffix)

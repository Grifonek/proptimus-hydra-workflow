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
``_chem_comp``, ``_atom_type``), entity (``_entity``, ``_struct_asym``,
``_entity_poly``, ``_entity_poly_seq``), bond (``_struct_conn``,
``_struct_conn_type``) and residue scheme (``_pdbx_poly_seq_scheme``,
``_pdbx_nonpoly_scheme``) categories verbatim, each only if present, in one
data block named like the input's (``preserved`` when the input has no valid
block name). The OutputFinalizer copies the metadata and entity categories
into the CIF result, so the restored ``atom_site`` labels point to existing
parents, fits ``_chem_comp`` and ``_atom_type`` to the result, gives the
result the input's block name, keeps the ``_struct_conn`` rows whose partner
atoms still exist and reconciles the residue schemes with ``atom_site``.

For PDB input, ``<run>/input_metadata/cryst1.pdb`` holds the input's
``CRYST1`` record verbatim (one line), only when the input has one. The
OutputFinalizer copies it into the PDB result.

``<run>/input_metadata/disulfides.json`` holds the disulfide bonds the input
declares (CIF ``_struct_conn`` rows of type ``disulf``, PDB ``SSBOND``
records) as pairs of original residue identities, only when there are any.
The final Hydride step keeps these sulfurs free of hydrogens.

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


RESIDUE_MAP_VERSION = 1
INPUT_METADATA_DIRNAME = "input_metadata"
RESIDUE_MAP_FILENAME = "residue_map.json"
PRESERVED_BLOCKS_FILENAME = "preserved_blocks.cif"
CRYST1_FILENAME = "cryst1.pdb"
DISULFIDES_FILENAME = "disulfides.json"
ATOM_B_FACTORS_FILENAME = "atom_b_factors.json"
ATOM_B_FACTORS_VERSION = 1
ATOM_ANISOTROP_FILENAME = "atom_anisotrop.json"
ATOM_ANISOTROP_VERSION = 1
PDB_ANISOU_VALUES = slice(28, 70)
HYDROGEN_ELEMENTS = ("H", "D")
METADATA_CATEGORIES = ("entry", "struct", "cell", "symmetry", "chem_comp", "atom_type")
ENTITY_CATEGORIES = ("entity", "struct_asym", "entity_poly", "entity_poly_seq")
BOND_CATEGORIES = ("struct_conn", "struct_conn_type")
SCHEME_CATEGORIES = ("pdbx_poly_seq_scheme", "pdbx_nonpoly_scheme")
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


def disulfides_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / INPUT_METADATA_DIRNAME / DISULFIDES_FILENAME


def is_valid_block_name(name: str) -> bool:
    return bool(_BLOCK_NAME_PATTERN.fullmatch(name))


def save_preserved_blocks(structure_path: str | Path, output_dir: str | Path) -> Path | None:
    """Copy the PRESERVED_CATEGORIES present in the data block of a
    CIF input to preserved_blocks.cif, under the input's block name. Returns
    its path, or None when the input has none of them and no valid block name
    (no file is written)."""

    source_file = pdbx.CIFFile.read(str(structure_path))
    source = source_file.block
    source_name = next(iter(source_file.keys()))
    block = pdbx.CIFBlock()
    for name in PRESERVED_CATEGORIES:
        if name in source:
            block[name] = source[name]
    if "struct_conn" in block and "atom_site" in source:
        struct_conn = _struct_conn_for_kept_altlocs(block["struct_conn"], source["atom_site"])
        if struct_conn is None:
            del block["struct_conn"]
        else:
            block["struct_conn"] = struct_conn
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


def save_cryst1(structure_path: str | Path, output_dir: str | Path) -> Path | None:
    """Copy the first CRYST1 record of a PDB input verbatim to cryst1.pdb.
    Returns its path, or None when the input has none (no file is written)."""

    with open(structure_path, encoding="utf-8", errors="replace") as handle:
        line = next((line for line in handle if line.startswith("CRYST1")), None)
    if line is None:
        logger.add("Input has no CRYST1 record, the result gets none")
        return None
    path = cryst1_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(line.rstrip("\r\n") + "\n", encoding="utf-8")
    logger.add("Input CRYST1 record preserved", cryst1_path=str(path))
    return path


def load_cryst1(path: str | Path) -> str | None:
    """The CRYST1 line of cryst1.pdb (without the line break), None when the
    file does not exist or holds no CRYST1 record."""

    path = Path(path)
    if not path.is_file():
        return None
    line = path.read_text(encoding="utf-8").split("\n", 1)[0].rstrip("\r")
    return line if line.startswith("CRYST1") else None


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


_NULL_ALT_IDS = ("", ".", "?")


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


def _struct_conn_for_kept_altlocs(struct_conn: Any, atom_site: Any) -> Any | None:
    """HYDRA keeps the first altloc of each residue (model 1), as biotite
    reads it. Drop struct_conn rows whose partner has another alt ID and write
    '.' as the alt ID of the kept ones. None when no row is left."""

    if "pdbx_PDB_model_num" in atom_site:
        models = atom_site["pdbx_PDB_model_num"].as_array(str)
        in_first_model = models == models[0]
    else:
        in_first_model = np.ones(atom_site.row_count, dtype=bool)
    atom_alt_ids = _column(atom_site, "label_alt_id")

    keep = np.ones(struct_conn.row_count, dtype=bool)
    for partner in (1, 2):
        alt_name = f"pdbx_ptnr{partner}_label_alt_id"
        if alt_name not in struct_conn:
            continue
        partners, use_auth = struct_conn_partners(struct_conn, partner)
        # first alt ID per residue (chain, seq_id, ins_code), in file order
        kept_alt: dict[tuple[str, str, str], str] = {}
        for identity, alt, in_model_1 in zip(
            atom_site_identities(atom_site, use_auth), atom_alt_ids, in_first_model
        ):
            alt = str(alt).strip()
            if in_model_1 and alt not in _NULL_ALT_IDS:
                kept_alt.setdefault(identity[:3], alt)
        alt_ids = struct_conn[alt_name].as_array(str)
        for row, (identity, alt) in enumerate(zip(partners, alt_ids)):
            alt = str(alt).strip()
            if alt not in _NULL_ALT_IDS and kept_alt.get(identity[:3]) != alt:
                keep[row] = False

    dropped = int((~keep).sum())
    if dropped:
        logger.add(
            "struct_conn rows of a dropped alternate location removed",
            level="WARNING",
            dropped_row_count=dropped,
            kept_row_count=int(keep.sum()),
        )
    if not keep.any():
        return None
    taken = take_category_rows(struct_conn, keep)
    for partner in (1, 2):
        alt_name = f"pdbx_ptnr{partner}_label_alt_id"
        if alt_name not in taken:
            continue
        alt_ids = taken[alt_name].as_array(str)
        # the result has a single conformer: kept alt IDs become '.'
        taken[alt_name] = pdbx.CIFColumn(pdbx.CIFData(
            np.where(np.isin(np.char.strip(alt_ids), _NULL_ALT_IDS[1:]), alt_ids, ".")
        ))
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
    """Original identity of every residue of the input (model 1, first altloc,
    as HYDRA reads it), in file order. Each entry has the ``original`` fields of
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
    """B-factor of every heavy atom of the input (model 1, first altloc,
    author fields, as HYDRA reads it), keyed by its original identity, written
    to atom_b_factors.json. A missing input value ('?' / '.') is stored as null.

    atom_b_factors.json schema (version 1)::

        {"version": 1, "input_format": "cif",
         "atoms": [["A", 1, "", "MET", "N", 23.45], ...]}   # chain, res_id, ins_code,
                                                            # res_name, atom_name, B or null
    """

    path = Path(structure_path)
    if suffix == "cif":
        cif = pdbx.CIFFile.read(str(path))
        atoms = pdbx.get_structure(
            cif, model=1, use_author_fields=True, extra_fields=["b_factor", "atom_id"]
        )
        atom_site = cif.block["atom_site"]
        # biotite reads '?' and '.' as 0.0: take the raw column with its mask
        b_factors: list[float | None] = [float(value) for value in atoms.b_factor]
        if "B_iso_or_equiv" in atom_site and "id" in atom_site:
            column = atom_site["B_iso_or_equiv"]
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
            b_factors = [by_id.get(int(atom_id)) for atom_id in atoms.atom_id]
        elif "B_iso_or_equiv" not in atom_site:
            b_factors = [None] * atoms.array_length()
        else:
            # no _atom_site.id to join the raw column on: biotite's values are
            # used, so an input '?' / '.' cannot be told apart from 0.0
            logger.add(
                "Input atom_site has no id column, missing B-factors are read as 0.0",
                level="WARNING",
            )
    else:
        atoms = _first_model(load_structure(str(path), model=1, extra_fields=["b_factor"]))
        b_factors = [float(value) for value in atoms.b_factor]

    entries: list[list[Any]] = []
    seen: set[tuple[str, int, str, str, str]] = set()
    duplicates = 0
    hydrogens = 0
    for i, b_factor in enumerate(b_factors):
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
        entries.append([*key, b_factor])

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
            "Duplicate input atom keys, the first B-factor is kept",
            level="WARNING",
            duplicate_atom_count=duplicates,
        )
    logger.add(
        "Input B-factors captured",
        heavy_atom_count=len(entries),
        missing_b_factor_count=sum(1 for entry in entries if entry[-1] is None),
        skipped_hydrogen_count=hydrogens,
        atom_b_factors_path=str(out_path),
    )
    return out_path


def load_atom_b_factors(
    path: str | Path,
) -> dict[tuple[str, int, str, str, str], float | None] | None:
    """Original atom key -> input B-factor (None: missing in the input). None
    when the file does not exist."""

    path = Path(path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, int, str, str, str], float | None] = {}
    for chain, res_id, ins_code, res_name, atom_name, b_factor in payload.get("atoms", []):
        key = (str(chain), int(res_id), normalize_ins_code(ins_code), str(res_name), str(atom_name))
        lookup.setdefault(key, None if b_factor is None else float(b_factor))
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
    it (model 1, first altloc, author fields, as HYDRA reads it), keyed by its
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

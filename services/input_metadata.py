"""Original residue identity of the input structure (F4).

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

For CIF input, ``<run>/input_metadata/preserved_blocks.cif`` (F3) holds the
input's ``_entity``, ``_struct_asym``, ``_entity_poly`` and ``_entity_poly_seq``
categories verbatim (each only if present), in one data block. The
OutputFinalizer copies them into the CIF result, so the restored label columns
of ``atom_site`` point to existing parents.
"""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from biotite.structure.io import load_structure

from services.logger_services import logger


RESIDUE_MAP_VERSION = 1
INPUT_METADATA_DIRNAME = "input_metadata"
RESIDUE_MAP_FILENAME = "residue_map.json"
PRESERVED_BLOCKS_FILENAME = "preserved_blocks.cif"
# input categories copied verbatim to the CIF result (F3)
PRESERVED_CATEGORIES = ("entity", "struct_asym", "entity_poly", "entity_poly_seq")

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


def save_preserved_blocks(structure_path: str | Path, output_dir: str | Path) -> Path | None:
    """F3: copy the PRESERVED_CATEGORIES present in the first data block of a
    CIF input to preserved_blocks.cif. Returns its path, or None when the input
    has none of them (no file is written)."""

    source = pdbx.CIFFile.read(str(structure_path)).block
    block = pdbx.CIFBlock()
    for name in PRESERVED_CATEGORIES:
        if name in source:
            block[name] = source[name]
    if not len(block):
        logger.add("Input has no entity categories to preserve")
        return None

    preserved = pdbx.CIFFile()
    preserved["preserved"] = block
    path = preserved_blocks_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    preserved.write(str(path))
    logger.add(
        "Input entity categories preserved",
        categories=list(block.keys()),
        preserved_blocks_path=str(path),
    )
    return path


def load_preserved_categories(path: str | Path) -> dict[str, Any] | None:
    """Category name -> CIFCategory from preserved_blocks.cif, None when the
    file does not exist."""

    path = Path(path)
    if not path.is_file():
        return None
    block = pdbx.CIFFile.read(str(path)).block
    return {name: block[name] for name in block.keys()}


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

    unmatched = matched.count(None)
    logger.add(
        "Residue map built",
        level="WARNING" if unmatched else "INFO",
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

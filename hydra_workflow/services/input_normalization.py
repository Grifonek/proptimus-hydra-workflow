"""Normalisation of unusual input files into a plain single-block .cif/.pdb copy.

Every later step (biotite, gemmi, PDBFixer, MoleculeKit, Hydride) expects a
file with the suffix ``.cif`` or ``.pdb`` and, for mmCIF, a single data block.
An input that differs (``.mmcif``, an upper-case suffix, a CIF with several data
blocks, e.g. Phenix output with restraint blocks) is copied once, at the start
of the run, to ``<run>/input_metadata/<input stem>.cif`` or ``.pdb``, and the
pipeline uses that copy. Inputs that are already plain are used as they are.

- A suffix-only difference copies the bytes unchanged.
- A multi-block CIF is reduced to the text of the one data block that holds the
  ``atom_site`` category, verbatim and under its original block name. No such
  block, or more than one, is an error.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from hydra_workflow.output_layout import (
    CRYST1_FILENAME,
    PRESERVED_BLOCKS_FILENAME,
    input_metadata_dir,
)
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger

# suffix (lower case) -> normalised suffix
INPUT_SUFFIXES = {".pdb": ".pdb", ".cif": ".cif", ".mmcif": ".cif"}

_DATA_BLOCK = re.compile(r"data_", re.IGNORECASE)
_ATOM_SITE = re.compile(r"_atom_site\.", re.IGNORECASE)


def _split_cif_blocks(text: str) -> tuple[str, list[str]]:
    """Split CIF text at its ``data_`` headers, outside semicolon text fields.

    Returns the text before the first block and the text of each block (from its
    ``data_`` line up to the next one), so that the parts concatenate to ``text``.
    """

    head: list[str] = []
    blocks: list[list[str]] = []
    in_text_field = False
    for line in text.splitlines(keepends=True):
        if line.startswith(";"):
            in_text_field = not in_text_field
        elif not in_text_field and _DATA_BLOCK.match(line.lstrip()):
            blocks.append([])
        (blocks[-1] if blocks else head).append(line)
    return "".join(head), ["".join(block) for block in blocks]


def _has_atom_site(block: str) -> bool:
    in_text_field = False
    for line in block.splitlines():
        if line.startswith(";"):
            in_text_field = not in_text_field
        elif not in_text_field and _ATOM_SITE.match(line.lstrip()):
            return True
    return False


def _block_name(block: str) -> str:
    return block.partition("\n")[0].strip()[len("data_"):]


def normalized_input_path(input_path: str | Path, output_dir: str | Path) -> Path:
    """Path of the normalised copy of an input: input_metadata/<stem>.cif|.pdb
    (input_<stem>... when that name is taken by another input_metadata file)."""

    source = Path(input_path)
    name = f"{source.stem}{INPUT_SUFFIXES[source.suffix.lower()]}"
    if name in (CRYST1_FILENAME, PRESERVED_BLOCKS_FILENAME):
        name = f"input_{name}"
    return input_metadata_dir(output_dir) / name


def normalize_input(input_path: str | Path, output_dir: str | Path) -> Path | None:
    """Write a plain single-block .cif/.pdb copy of the input when it needs one.

    Returns the path of the copy, or None when the input is used as it is. An
    unsupported suffix is left to the format detection, which reports it.
    """

    source = Path(input_path)
    suffix = INPUT_SUFFIXES.get(source.suffix.lower())
    if suffix is None:
        return None

    block_text = None
    block_count = 1
    if suffix == ".cif":
        with source.open("r", encoding="utf-8", errors="surrogateescape", newline="") as file:
            text = file.read()
        _, blocks = _split_cif_blocks(text)
        block_count = len(blocks)
        if block_count > 1:
            atom_site_blocks = [block for block in blocks if _has_atom_site(block)]
            names = [_block_name(block) for block in blocks]
            if len(atom_site_blocks) != 1:
                logger.add(
                    "Input CIF has several data blocks and not exactly one with atom_site",
                    level="ERROR",
                    path=str(source),
                    data_blocks=names,
                    atom_site_blocks=[_block_name(block) for block in atom_site_blocks],
                    code=EventCode.INPUT_DATA_BLOCKS_AMBIGUOUS,
                )
                raise ValueError(
                    f"Input CIF has {block_count} data blocks and {len(atom_site_blocks)} of them "
                    "contain atom_site; exactly one data block must contain the atom coordinates "
                    f"(data blocks: {', '.join(names)})"
                )
            block_text = atom_site_blocks[0]

    if source.suffix == suffix and block_text is None:
        return None

    target = normalized_input_path(source, output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    if block_text is None:
        shutil.copyfile(source, target)
    else:
        with target.open("w", encoding="utf-8", errors="surrogateescape", newline="") as file:
            file.write(block_text)

    logger.add(
        "Input normalised to a plain single-block copy, used by the pipeline",
        input_protein_path=str(source),
        normalized_input_path=str(target),
        data_block_count=block_count,
        data_block=_block_name(block_text) if block_text is not None else None,
    )
    return target

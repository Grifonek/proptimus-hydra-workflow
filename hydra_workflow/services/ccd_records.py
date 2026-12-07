"""Records of the CCD SDF file (components-pub.sdf), read by component code (issue #17).

The file is indexed once per process (record offsets by normalised first line,
found with one memory-mapped search for the separator), and only the records a
structure needs are read. Nothing is written to disk.
"""

import mmap
import os
from typing import Iterable

SEPARATOR = "$$$$\n"
_SEPARATOR_BYTES = SEPARATOR.encode()

# (real path, size, mtime) -> {normalised name: [(start, end) byte offsets, in file order]},
# or None when the file needs the text-mode fallback
_index_cache: dict[tuple[str, int, int], dict[str, list[tuple[int, int]]] | None] = {}


def normalize_ccd_name(value: object) -> str:
    return str(value).strip().upper()


def _build_index(path: str, size: int) -> dict[str, list[tuple[int, int]]] | None:
    """Byte offsets of every record, keyed by its normalised first line;
    None when the file has a carriage return (text mode would translate it)."""

    index: dict[str, list[tuple[int, int]]] = {}
    if size == 0:
        index[normalize_ccd_name("")] = [(0, 0)]
        return index

    with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data.find(b"\r") != -1:
            return None
        start = 0
        while True:
            separator = data.find(_SEPARATOR_BYTES, start)
            end = size if separator == -1 else separator
            line_end = data.find(b"\n", start, end)
            first_line = data[start: end if line_end == -1 else line_end].decode("utf-8")
            index.setdefault(normalize_ccd_name(first_line), []).append((start, end))
            if separator == -1:
                return index
            start = separator + len(_SEPARATOR_BYTES)


def ccd_records(ccd_path: str, names: Iterable[str]) -> list[str]:
    """Records of the CCD file whose first line (normalised name) is in names,
    in file order.

    Each record is exactly what ``open(ccd_path, encoding="utf-8").read().split("$$$$\\n")``
    gives (text between separators, without the separator).
    """

    wanted = set(names)
    real_path = os.path.realpath(ccd_path)
    stat = os.stat(real_path)
    key = (real_path, stat.st_size, stat.st_mtime_ns)
    if key not in _index_cache:
        _index_cache[key] = _build_index(real_path, stat.st_size)
    index = _index_cache[key]

    if index is None:
        # universal newlines change the text: read it the way the records are defined
        with open(real_path, "r", encoding="utf-8") as file:
            return [
                record
                for record in file.read().split(SEPARATOR)
                if normalize_ccd_name(record.partition("\n")[0]) in wanted
            ]

    spans = sorted(span for name in wanted for span in index.get(name, ()))
    records = []
    with open(real_path, "rb") as file:
        for start, end in spans:
            file.seek(start)
            records.append(file.read(end - start).decode("utf-8"))
    return records

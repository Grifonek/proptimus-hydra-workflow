"""
Collect the primary citations of the structures used for validation.

For every PDB entry of ``validation.py`` and of the extended set
(``data/extended/selection.json``) the DOI of the primary citation
is taken from the RCSB Data API and the bibliographic record from Crossref
(entries without DOI use the RCSB record). The result is written to
``data/structure_references.json``, which ``build_docs.py`` typesets.
This script needs network access; the documentation build does not.
With ``--only-missing`` the records already in the file are kept and only
new entries are looked up.

Usage::

    python docs/covalent_rules/update_structure_references.py [--only-missing]
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS))

from validation import NEUTRON, XRAY  # noqa: E402

HEADERS = {"User-Agent": "hydra-workflow-docs"}

#: DOIs missing from the RCSB records (checked by title against Crossref).
DOI_FALLBACK: dict[str, str] = {"1PPB": "10.1002/j.1460-2075.1989.tb08511.x"}


def _words(text):
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _get(url):
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


#: Corrections of author names that are split wrongly in Crossref.
AUTHOR_FIXES = {"Trevor Forsyth V": "Forsyth VT"}


def _clean(text):
    text = html.unescape(text or "")                       # &amp; -> &
    text = re.sub(r"</?(sub|sup)>", "", text)              # Cys<sub>x</sub> -> Cysx
    text = re.sub(r"<[^>]+>", " ", text)                   # italics: keep word breaks
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return re.sub(r"[,;]+$", "", text)                     # footnote marks left a trailing comma


def _initials(given):
    parts = re.split(r"[\s.\-]+", given or "")
    return "".join(p[0] for p in parts if p)


def from_crossref(doi):
    message = _get("https://api.crossref.org/works/" + doi)["message"]
    authors = ", ".join(
        AUTHOR_FIXES.get(name, name) for name in (
            f"{a['family']} {_initials(a.get('given', ''))}".strip() if "family" in a
            else a.get("name", "") for a in message.get("author", [])))
    year = (message.get("published-print") or message.get("issued"))["date-parts"][0][0]
    return {
        "authors": authors, "year": year, "title": _clean(message["title"][0]),
        "source": _clean((message.get("container-title") or [""])[0]),
        "volume": message.get("volume", ""),
        "pages": (message.get("page") or message.get("article-number") or "").replace("–", "-"),
        "doi": message["DOI"],
    }


def from_rcsb(citation):
    first, last = citation.get("page_first"), citation.get("page_last")
    pages = f"{first}-{last}" if first and last else (first or "")
    return {
        "authors": ", ".join(citation.get("rcsb_authors") or []),
        "year": citation.get("year"), "title": _clean(citation.get("title")),
        "source": citation.get("rcsb_journal_abbrev") or citation.get("journal_abbrev", ""),
        "volume": citation.get("journal_volume", "") or "", "pages": pages, "doi": "",
    }


def extended_entries():
    """PDB IDs of the extended set (selected entries and the literature test of L3)"""
    path = DOCS / "data" / "extended" / "selection.json"
    if not path.exists():
        return []
    selection = json.loads(path.read_text())
    return [e["pdb"] for e in selection["entries"]] + list(selection["literature_l3"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only-missing", action="store_true",
                        help="keep the records already in the file, look up new entries only")
    args = parser.parse_args()
    out = DOCS / "data" / "structure_references.json"
    known = json.loads(out.read_text()) if args.only_missing and out.exists() else {}
    records = {}
    for pdb_id in dict.fromkeys(list(XRAY) + list(NEUTRON) + extended_entries()):
        if pdb_id in known:
            records[pdb_id] = known[pdb_id]
            continue
        entry = _get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}")
        citation = entry.get("rcsb_primary_citation", {})
        doi = citation.get("pdbx_database_id_DOI") or DOI_FALLBACK.get(pdb_id)
        record = from_crossref(doi) if doi else from_rcsb(citation)
        record["rcsb_title"] = _clean(citation.get("title"))
        # the Crossref record must describe the paper cited by the PDB entry
        a, b = _words(record["title"]), _words(record["rcsb_title"])
        overlap = len(a & b) / max(1, min(len(a), len(b)))
        if overlap < 0.6:
            raise SystemExit(f"{pdb_id}: Crossref title does not match RCSB title "
                             f"({record['title']!r} vs {record['rcsb_title']!r})")
        records[pdb_id] = record
        print(pdb_id, record["authors"].split(",")[0], record["year"], record["doi"] or "(no DOI)",
              f"title overlap {overlap:.2f}")
        time.sleep(0.3)
    out.write_text(json.dumps(records, indent=1, ensure_ascii=False))
    print("written", out)


if __name__ == "__main__":
    main()

"""Links into the project wiki for the run log's event codes and for the settings.

The wiki pages are written in docs/wiki/ and published as the repository's wiki. Every
event code has a heading on the Warnings page; the anchor of a heading is its text in
lower case without characters other than letters, digits, "_", "-" and spaces, spaces
turned into "-" (the rule of GitHub and GitLab), so the anchor of ``pdbfixer.atoms_added``
is ``pdbfixeratoms_added``. The internal errors of one part of the pipeline share one
heading (STEP_FAILURE_HEADINGS). tests/test_wiki_links.py checks that every anchor exists.

The base URL is a parameter: the wiki can move (another GitHub repository, GitLab), and a
reader such as the web app passes its own configured base.
"""

from __future__ import annotations

import re

from hydra_workflow.services.event_codes import ALL_EVENT_CODES, EventCode

WIKI_BASE_URL = "https://github.com/Grifonek/proptimus-hydra-workflow/wiki"
"""Default base URL of the wiki: the page name is appended after a "/"."""

WARNINGS_PAGE = "Warnings"
SETTINGS_PAGE = "Settings"

STEP_FAILURE_HEADINGS: dict[str, tuple[str, ...]] = {
    "Structure files: step failures": (
        EventCode.STRUCTURE_ATOM_ID_RESET_FAILED,
        EventCode.STRUCTURE_ATOM_SERIAL_INVALID,
        EventCode.RESIDUE_MAP_NORMALIZATION_FAILED,
        EventCode.RESIDUE_MAP_BUILD_FAILED,
    ),
    "PDBFixer: step failures": (EventCode.PDBFIXER_FAILED,),
    "Protein charges: step failures": (EventCode.PROTEIN_CHARGES_FAILED,),
    "Ligands: step failures": (
        EventCode.LIGAND_EXTRACTION_FAILED,
        EventCode.LIGAND_DIMORPHITE_PROBE_FAILED,
    ),
    "Metal sites: step failures": (
        EventCode.METAL_SITE_METHOD_UNREADABLE,
        EventCode.METAL_SITE_UNIT_CELL_UNREADABLE,
        EventCode.METAL_SITE_PEOE_FAILED,
        EventCode.METAL_SITE_FAILED,
    ),
    "Covalent anchors and links: step failures": (
        EventCode.COVALENT_ANCHOR_FAILED,
        EventCode.COVALENT_LINK_BONDS_FAILED,
        EventCode.COVALENT_LINK_VALENCE_CHECK_FAILED,
    ),
    "Hydrogens: step failures": (
        EventCode.HYDROGENS_RELAX_FAILED,
        EventCode.HYDROGENS_STEP_FAILED,
        EventCode.POLAR_HYDROGENS_TRANSFER_FAILED,
        EventCode.HISTIDINE_OPTIMISATION_SAVE_FAILED,
        EventCode.WATER_COORDINATE_UPDATE_FAILED,
        EventCode.WATER_ORIENTATION_FAILED,
    ),
    "Result file: step failures": (EventCode.OUTPUT_FINALIZE_FAILED,),
}
"""Heading of the Warnings page for each group of internal errors: an error a step catches,
after which the run goes on without that step's result."""

SETTINGS_HEADINGS: dict[str, str] = {
    "pdbfixer": "PDBFixer preprocessing",
    "ph": "pH",
    "hydrogen_optimisation": "Hydrogen optimisation",
    "keep_auxiliary_files": "Keep auxiliary files",
    "restricted_to_browser": "Restricted to this browser",
    "cutoff_radius": "Cutoff radius",
}
"""Heading of the Settings page for each setting of the web app's form (and the fixed cutoff
radius), by a stable key."""


def heading_anchor(heading: str) -> str:
    """The anchor GitHub and GitLab give a Markdown heading."""

    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def _code_headings() -> dict[str, str]:
    headings = {code: code for code in ALL_EVENT_CODES}
    for heading, codes in STEP_FAILURE_HEADINGS.items():
        for code in codes:
            headings[code] = heading
    return headings


CODE_HEADINGS: dict[str, str] = _code_headings()
"""Heading of the Warnings page for every event code."""


def _page_url(base_url: str, page: str, heading: str) -> str:
    return f"{base_url.rstrip('/')}/{page}#{heading_anchor(heading)}"


def warning_doc_url(code: str, base_url: str = WIKI_BASE_URL) -> str:
    """URL of the wiki entry of a run log event code (EventCode); KeyError for an unknown code."""

    return _page_url(base_url, WARNINGS_PAGE, CODE_HEADINGS[code])


def settings_doc_url(setting: str, base_url: str = WIKI_BASE_URL) -> str:
    """URL of the wiki entry of a setting (a key of SETTINGS_HEADINGS); KeyError for an unknown one."""

    return _page_url(base_url, SETTINGS_PAGE, SETTINGS_HEADINGS[setting])

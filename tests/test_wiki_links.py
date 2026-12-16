import re
import unittest
from pathlib import Path

from hydra_workflow.contract import (
    ALL_EVENT_CODES,
    EventCode,
    WIKI_BASE_URL,
    settings_doc_url,
    warning_doc_url,
)
from hydra_workflow.wiki_links import (
    CODE_HEADINGS,
    SETTINGS_HEADINGS,
    STEP_FAILURE_HEADINGS,
    heading_anchor,
)

WIKI = Path(__file__).resolve().parent.parent / "docs" / "wiki"


def _anchors(page: str) -> set[str]:
    """anchors of the Markdown headings of a wiki page (fenced code left out)"""

    text = re.sub(r"^```.*?^```", "", (WIKI / f"{page}.md").read_text(encoding="utf-8"),
                  flags=re.MULTILINE | re.DOTALL)
    return {heading_anchor(m.group(1)) for m in re.finditer(r"^#{1,6}\s+(.+?)\s*#*\s*$", text, re.MULTILINE)}


class WikiLinksTest(unittest.TestCase):
    def test_heading_anchor_follows_github(self):
        self.assertEqual(heading_anchor("pdbfixer.atoms_added"), "pdbfixeratoms_added")
        self.assertEqual(heading_anchor("Metal sites: step failures"), "metal-sites-step-failures")
        self.assertEqual(heading_anchor("pH"), "ph")

    def test_urls(self):
        self.assertEqual(
            warning_doc_url(EventCode.PDBFIXER_ATOMS_ADDED),
            f"{WIKI_BASE_URL}/Warnings#pdbfixeratoms_added",
        )
        self.assertEqual(
            warning_doc_url(EventCode.METAL_SITE_FAILED, base_url="https://gitlab.example/g/p/-/wikis/"),
            "https://gitlab.example/g/p/-/wikis/Warnings#metal-sites-step-failures",
        )
        self.assertEqual(settings_doc_url("ph"), f"{WIKI_BASE_URL}/Settings#ph")
        with self.assertRaises(KeyError):
            warning_doc_url("no.such_code")

    def test_every_code_has_a_heading(self):
        self.assertEqual(set(CODE_HEADINGS), set(ALL_EVENT_CODES))
        grouped = [code for codes in STEP_FAILURE_HEADINGS.values() for code in codes]
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertLessEqual(set(grouped), set(ALL_EVENT_CODES))
        anchors = _anchors("Warnings")
        missing = sorted(code for code, heading in CODE_HEADINGS.items() if heading_anchor(heading) not in anchors)
        self.assertEqual(missing, [])

    def test_grouped_codes_have_no_own_heading(self):
        anchors = _anchors("Warnings")
        own = sorted(code for codes in STEP_FAILURE_HEADINGS.values() for code in codes
                     if heading_anchor(code) in anchors)
        self.assertEqual(own, [])

    def test_every_setting_has_a_heading(self):
        anchors = _anchors("Settings")
        missing = sorted(key for key, heading in SETTINGS_HEADINGS.items() if heading_anchor(heading) not in anchors)
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()

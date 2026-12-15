"""Codes of the run log's WARNING and ERROR events: every such call passes a known code."""

import ast
import re
import unittest
from pathlib import Path

from hydra_workflow.services.event_codes import ALL_EVENT_CODES, EventCode
from hydra_workflow.services.logger_services import GlobalLogger

PACKAGE = Path(__file__).resolve().parent.parent / "hydra_workflow"
# the logger's own helpers pass the code on
HELPERS = {PACKAGE / "services" / "logger_services.py"}


def _logging_calls_without_code() -> list[str]:
    """file:line of every add_warning / add_exception call, and of every add call whose level is
    not a literal INFO or DEBUG, that passes no code=EventCode.<NAME> (or code=code in a helper
    that takes the code as a parameter)"""

    missing = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path in HELPERS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            keywords = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
            if node.func.attr == "add":
                level = keywords.get("level")
                if level is None:
                    continue
                if isinstance(level, ast.Constant) and str(level.value).upper() in {"INFO", "DEBUG"}:
                    continue
            elif node.func.attr not in {"add_warning", "add_exception"}:
                continue
            code = keywords.get("code")
            known = (
                isinstance(code, ast.Attribute)
                and isinstance(code.value, ast.Name)
                and code.value.id == "EventCode"
                and hasattr(EventCode, code.attr)
            ) or (isinstance(code, ast.Name) and code.id == "code")
            if not known:
                missing.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    return missing


class EventCodeTest(unittest.TestCase):
    def test_every_warning_and_error_call_passes_a_known_code(self):
        self.assertEqual(_logging_calls_without_code(), [])

    def test_codes_are_unique_dotted_lowercase(self):
        names = [name for name in vars(EventCode) if name.isupper()]
        self.assertEqual(len(ALL_EVENT_CODES), len(names))
        for code in ALL_EVENT_CODES:
            self.assertRegex(code, re.compile(r"^[a-z_]+\.[a-z_]+$"))

    def test_code_is_a_top_level_field_of_the_event(self):
        log = GlobalLogger()
        log.add_warning("w", code=EventCode.PDBFIXER_ATOMS_ADDED, residue_name="LYS")
        log.add("i")
        try:
            raise ValueError("boom")
        except ValueError as exc:
            log.add_exception(exc, message="e", code=EventCode.PIPELINE_FAILED)
        warning, info, error = log._events
        self.assertEqual(warning["code"], "pdbfixer.atoms_added")
        self.assertEqual(warning["data"], {"residue_name": "LYS"})
        self.assertNotIn("code", info)
        self.assertEqual(error["code"], "pipeline.failed")
        self.assertNotIn("code", error["data"])


if __name__ == "__main__":
    unittest.main()

"""The curated ligand table (data/ligand_protonation_table_v2.json): only a missing
file fails the run; every other problem is logged and the ligand concerned goes
to the CCD + Dimorphite-DL fallback; a state covers [lower, upper)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hydra_workflow.services import charges_services
from hydra_workflow.services.charges_services import (
    LIGAND_TABLE_PATH,
    ChargesService,
    LigandTableError,
    load_ligand_table,
    select_table_state,
)


def state(lower, upper, charges=None):
    return {"source": "test", "pH_range": [lower, upper], "formal_charges_map": charges or {}}


SO4 = [state(0.0, 1.99, {"O3": -1}), state(1.99, 14.0, {"O3": -1, "O4": -1})]


class TableFile:
    """A table file in a temporary directory, from a dict or raw text"""

    def __init__(self, content):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "table.json"
        self.path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")

    def __enter__(self):
        return self.path

    def __exit__(self, *exc):
        self.directory.cleanup()


class LoadLigandTableTest(unittest.TestCase):
    def test_shipped_table_has_no_problems(self):
        table, problems = load_ligand_table(LIGAND_TABLE_PATH)
        self.assertEqual(problems, [])
        self.assertIn("SEC", table)
        self.assertIn("HEM", table)

    def test_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(LigandTableError):
                load_ligand_table(Path(directory) / "missing.json")
            with self.assertRaises(LigandTableError):
                ChargesService(ligand_table_path=Path(directory) / "missing.json")

    def test_invalid_json_gives_an_empty_table(self):
        for content in ("{not json", "[1, 2]"):
            with TableFile(content) as path:
                table, problems = load_ligand_table(path)
            self.assertEqual(table, {})
            self.assertEqual([(name, level) for name, level, _ in problems], [(None, "ERROR")])

    def test_states_are_sorted_and_totalled(self):
        with TableFile({" so4 ": list(reversed(SO4))}) as path:
            table, problems = load_ligand_table(path)
        self.assertEqual(problems, [])
        self.assertEqual([s["pH_range"] for s in table["SO4"]], [[0.0, 1.99], [1.99, 14.0]])
        self.assertEqual([s["total_charge"] for s in table["SO4"]], [-1, -2])

    def test_bad_ligand_is_skipped_and_the_others_kept(self):
        bad_entries = {
            "EMPTY": [],
            "NOTLIST": {"pH_range": [0, 14]},
            "GAP": [state(0.0, 5.0), state(6.0, 14.0)],
            "OVERLAP": [state(0.0, 6.0), state(5.0, 14.0)],
            "SHORT": [state(0.0, 13.0)],
            "REVERSED": [state(14.0, 0.0)],
            "RANGE": [{"pH_range": [0.0], "formal_charges_map": {}}],
            "ZERO": [state(0.0, 14.0, {"O1": 0})],
            "FLOAT": [state(0.0, 14.0, {"O1": -1.0})],
            "BOOL": [state(0.0, 14.0, {"O1": True})],
            "NOMAP": [{"pH_range": [0.0, 14.0]}],
            "BLANKATOM": [state(0.0, 14.0, {" ": -1})],
        }
        with TableFile({"SO4": SO4, **bad_entries}) as path:
            table, problems = load_ligand_table(path)
        self.assertEqual(set(table), {"SO4"})
        self.assertEqual(sorted(name for name, _, _ in problems), sorted(bad_entries))
        self.assertTrue(all(level == "WARNING" for _, level, _ in problems))

    def test_duplicate_atom_in_a_state_skips_the_ligand(self):
        text = '{"SO4": [{"pH_range": [0, 14], "formal_charges_map": {"O3": -1, "O3": -1}}]}'
        with TableFile(text) as path:
            table, problems = load_ligand_table(path)
        self.assertEqual(table, {})
        self.assertEqual([name for name, _, _ in problems], ["SO4"])

    def test_code_listed_twice_keeps_the_first(self):
        text = (
            '{"SO4": [{"pH_range": [0, 14], "formal_charges_map": {"O3": -1}}],'
            ' "so4": [{"pH_range": [0, 14], "formal_charges_map": {"O4": -1}}]}'
        )
        with TableFile(text) as path:
            table, problems = load_ligand_table(path)
        self.assertEqual(table["SO4"][0]["formal_charges_map"], {"O3": -1})
        self.assertEqual([(name, level) for name, level, _ in problems], [("SO4", "WARNING")])

    def test_the_file_is_not_changed(self):
        content = json.dumps({"SO4": SO4, "GAP": [state(0.0, 5.0)]})
        with TableFile(content) as path:
            load_ligand_table(path)
            self.assertEqual(path.read_text(encoding="utf-8"), content)


class SelectTableStateTest(unittest.TestCase):
    def setUp(self):
        with TableFile({"SO4": SO4}) as path:
            self.states = load_ligand_table(path)[0]["SO4"]

    def selected(self, pH):
        return select_table_state(self.states, pH)["pH_range"]

    def test_lower_bound_is_included_and_upper_excluded(self):
        self.assertEqual(self.selected(0.0), [0.0, 1.99])
        self.assertEqual(self.selected(1.98), [0.0, 1.99])
        self.assertEqual(self.selected(1.99), [1.99, 14.0])
        self.assertEqual(self.selected(7.0), [1.99, 14.0])

    def test_last_range_includes_14(self):
        self.assertEqual(self.selected(14.0), [1.99, 14.0])


class LoggedProblemsTest(unittest.TestCase):
    def run_service(self, ligands):
        content = {"SO4": SO4, "GAP": [state(0.0, 5.0)], "": SO4}
        with TableFile(content) as path:
            service = ChargesService(ligand_table_path=path)
        with mock.patch.object(charges_services.logger, "add") as add, mock.patch.object(
            service, "_ChargesService__assign_remaining_ligands_from_ccd_and_dimo", return_value={}
        ) as fallback:
            results = service.assign_formal_charges_to_ligands("unused.sdf", ligands, pH=7.0)
        warnings = [call.args[0] for call in add.call_args_list if call.kwargs.get("level") == "WARNING"]
        return results, warnings, fallback

    def test_ligand_problem_logged_only_with_the_ligand(self):
        _, warnings, fallback = self.run_service(["SO4"])
        self.assertEqual(len(warnings), 1)  # the file-wide problem: the empty code
        fallback.assert_not_called()

        results, warnings, fallback = self.run_service(["SO4", "GAP"])
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("GAP" in warning for warning in warnings))
        self.assertEqual(fallback.call_args.kwargs["ligands_list"], {"GAP"})
        self.assertEqual(results["SO4"]["formal_charges_map"], {"O3": -1, "O4": -1})
        self.assertEqual(results["SO4"]["total_charge"], -2)


if __name__ == "__main__":
    unittest.main()

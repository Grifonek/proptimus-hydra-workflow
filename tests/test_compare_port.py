"""test_structures/compare_port.py, run as a script on small fake trees (ADR-0001)."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "test_structures" / "compare_port.py"
RUN = "1ABC/1abc_cif"
TREES = ("baseline", "port", "before", "reference")


class ComparePortTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name)
        self.fresh_trees()

    def fresh_trees(self):
        """Four new trees, each with one `ok` run, in a new folder under the test's temp dir."""
        self.root = Path(tempfile.mkdtemp(dir=self.top))
        for tree in TREES:
            self.write(tree, "summary.txt", f"ok {RUN}\n")

    def write(self, tree, rel, text):
        path = self.root / tree / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def write_all(self, rel, text):
        for tree in TREES:
            self.write(tree, rel, text)

    def run_script(self, *extra):
        r = self.root
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), "--baseline", str(r / "baseline"), "--port", str(r / "port"),
             "--before", str(r / "before"), "--reference", str(r / "reference"), *extra],
            capture_output=True, text=True)
        return proc.returncode, proc.stdout

    def test_identical_trees_report_no_difference(self):
        self.write_all(f"{RUN}/main_results/MAIN_RESULT.cif", "same\n")
        code, out = self.run_script()
        self.assertEqual(code, 0, out)
        self.assertIn("NO DIFFERENCE", out)

    def test_entry_skipped_in_a_routine_run_is_left_out_and_named(self):
        slow = "6YFN/6YFN_cif"
        self.write_all(f"{RUN}/main_results/MAIN_RESULT.cif", "same\n")
        self.write("baseline", f"{slow}/main_results/MAIN_RESULT.cif", "full run only\n")
        self.write("port", "summary.txt", f"SKIPPED {slow}\nok {RUN}\n")
        code, out = self.run_script()
        self.assertEqual(code, 0, out)
        self.assertIn("NO DIFFERENCE", out)
        self.assertIn("SKIPPED 6YFN", out)

    def test_missing_tree_is_a_usage_error(self):
        for tree in TREES:
            with self.subTest(tree=tree):
                self.fresh_trees()
                (self.root / tree / "summary.txt").unlink()
                (self.root / tree).rmdir()
                code, out = self.run_script()
                self.assertEqual(code, 2, out)

    def test_lines_compare_sh_ignores_are_ignored(self):
        audit = f"{RUN}/formal_charges/protein_atom_audit.json"
        self.write_all(audit, '{\n  "x": 1\n}\n')
        self.write("baseline", audit, '{\n  "source_structure": "/a/out",\n  "x": 1\n}\n')
        self.write("port", audit, '{\n  "source_structure": "/b/out",\n  "x": 1\n}\n')
        fixer = f"{RUN}/fixed_structure/pdbfixer.pdb"
        self.write("baseline", fixer, "REMARK   1 CREATED WITH OPENMM 8.1, 2026-12-01\nATOM\n")
        self.write("port", fixer, "REMARK   1 CREATED WITH OPENMM 8.1, 2026-12-09\nATOM\n")
        self.write("port", f"{RUN}/analysis/run_log.json", "timestamps\n")
        self.write("port", f"{RUN}.stdout.log", "console\n")
        code, out = self.run_script()
        self.assertEqual(code, 0, out)
        self.assertIn("NO DIFFERENCE", out)

    def test_difference_the_reference_run_also_shows_is_intended(self):
        rel = f"{RUN}/formal_charges/formal_charges.npy"
        self.write("baseline", rel, "develop\n")
        self.write("port", rel, "port\n")
        self.write("before", rel, "ce29a87\n")
        self.write("reference", rel, "f8625f2\n")
        code, out = self.run_script()
        self.assertEqual(code, 0, out)
        self.assertIn(f"INTENDED {rel}", out)
        self.assertNotIn("REGRESSION", out)

    def test_difference_the_reference_run_does_not_show_is_a_regression(self):
        rel = f"{RUN}/main_results/MAIN_RESULT.cif"
        self.write_all(rel, "same\n")
        self.write("port", rel, "changed\n")
        code, out = self.run_script()
        self.assertEqual(code, 1, out)
        self.assertIn(f"REGRESSION {rel}", out)

    def test_entry_a_reference_commit_failed_on_is_unverified(self):
        for failed_tree in ("before", "reference"):
            with self.subTest(failed_tree=failed_tree):
                self.fresh_trees()
                rel = f"{RUN}/main_results/MAIN_RESULT.cif"
                self.write("baseline", rel, "develop\n")
                self.write("port", rel, "port\n")
                self.write("before", rel, "ce29a87\n")
                self.write("reference", rel, "f8625f2\n")
                # the other run of the same entry failed
                self.write(failed_tree, "summary.txt", f"ok {RUN}\nFAILED 1ABC/1abc_pdb\n")
                code, out = self.run_script()
                self.assertEqual(code, 0, out)
                self.assertIn(f"UNVERIFIED {rel}", out)
                self.assertNotIn("INTENDED", out)

    def test_entry_missing_from_a_reference_tree_is_unverified(self):
        rel = f"{RUN}/main_results/MAIN_RESULT.cif"
        self.write_all(rel, "same\n")
        self.write("port", rel, "changed\n")
        self.write("before", "summary.txt", "")
        code, out = self.run_script()
        self.assertEqual(code, 0, out)
        self.assertIn(f"UNVERIFIED {rel}", out)

    def test_decided_exception_is_intended_with_its_reason(self):
        rel = f"{RUN}/input_metadata/covalent_links.json"
        self.write_all(rel, '{"version": 1}\n')
        self.write("port", rel, '{"version": 2}\n')
        exceptions = self.root / "exceptions.tsv"
        exceptions.write_text("# decided exceptions\n*/input_metadata/covalent_links.json\tADR-0003: schema v2\n")
        code, out = self.run_script("--exceptions", str(exceptions))
        self.assertEqual(code, 0, out)
        self.assertIn(f"INTENDED {rel} (exception: ADR-0003: schema v2)", out)


if __name__ == "__main__":
    unittest.main()

"""hydra_workflow.services.raphan_runner with real PROPTIMUS RAPHAN on a small hydrogenated peptide.

P0DL07 (192 atoms) is the example structure of the RAPHAN repository. Skipped when RAPHAN or gfnff
is not installed.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from Bio.PDB import MMCIFParser, PDBParser

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data" / "raphan"
RAPHAN_MISSING = any(importlib.util.find_spec(name) is None for name in ("gfnff", "proptimus_raphan"))


def atoms(path):
    """{(chain, residue number, insertion code, residue name, atom name): (element, coordinates)}"""
    parser = MMCIFParser(QUIET=True) if path.suffix == ".cif" else PDBParser(QUIET=True)
    result = {}
    for atom in parser.get_structure("s", str(path))[0].get_atoms():
        residue = atom.get_parent()
        key = (residue.get_parent().id, residue.id[1], residue.id[2], residue.resname, atom.get_id())
        result[key] = (atom.element, atom.coord)
    return result


@unittest.skipIf(RAPHAN_MISSING, "PROPTIMUS RAPHAN or gfnff not installed")
class RaphanRunnerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.top = Path(tmp.name)
        self.cwd = self.top / "cwd"
        self.cwd.mkdir()

    def run_runner(self, structure, name, cpu=1):
        data_dir = self.top / name / "raphan"
        result_json = self.top / name / "result.json"
        result_json.parent.mkdir()
        env = dict(os.environ, PYTHONPATH=str(REPO))
        proc = subprocess.run(
            [sys.executable, "-m", "hydra_workflow.services.raphan_runner",
             str(structure), str(data_dir), str(cpu), str(result_json)],
            cwd=self.cwd, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(list(self.cwd.iterdir()), [], "runner wrote to the working directory")
        self.assertEqual(sorted(p.name for p in result_json.parent.iterdir()), ["raphan", "result.json"])
        return json.loads(result_json.read_text()), data_dir

    def check_only_hydrogens_moved(self, structure, optimised):
        before, after = atoms(structure), atoms(optimised)
        self.assertEqual(list(before), list(after))
        hydrogens_moved = 0
        for key, (element, coord) in before.items():
            shift = abs(after[key][1] - coord).max()
            if element == "H":
                hydrogens_moved += shift > 0.0005
            else:
                self.assertLess(shift, 0.0005, key)
        self.assertGreater(hydrogens_moved, 0)

    def test_pdb_and_cif(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                structure = DATA / f"P0DL07{suffix}"
                result, data_dir = self.run_runner(structure, suffix[1:])
                self.assertEqual(set(result), {"optimised_file", "unconverged_residues"})
                optimised = Path(result["optimised_file"])
                self.assertTrue(optimised.is_file())
                self.assertEqual(optimised.suffix, suffix)
                self.assertTrue(optimised.is_relative_to(data_dir))
                self.assertEqual(result["unconverged_residues"], [])
                self.check_only_hydrogens_moved(structure, optimised)

    def test_cpu_count_does_not_change_result(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                structure = DATA / f"P0DL07{suffix}"
                one, _ = self.run_runner(structure, f"cpu1{suffix}", cpu=1)
                two, _ = self.run_runner(structure, f"cpu2{suffix}", cpu=2)
                self.assertEqual(Path(one["optimised_file"]).read_bytes(),
                                 Path(two["optimised_file"]).read_bytes())


if __name__ == "__main__":
    unittest.main()

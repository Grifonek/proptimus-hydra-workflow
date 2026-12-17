"""recompute with request field optimize_hydrogens: the new result is optimised again with RAPHAN.

Hydride and the output finalizer are replaced by stubs and RAPHAN by the fake runner of
test_hydrogen_optimisation, so the test needs neither the CCD nor RAPHAN.

    python -m unittest discover -s tests
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import biotite.structure.io as strucio
import numpy as np

import hydra_workflow.output_layout as layout
from hydra_workflow.cli import _parser, main
from hydra_workflow.recompute import recompute
from test_hydrogen_optimisation import DATA, FAKE_RUNNER, SHIFT, atoms

RECOMPUTE = ["recompute", "--output-dir", "out", "--request", "request.json"]


class RecomputeHydrogenOptimisationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cwd = self.root / "cwd"
        self.cwd.mkdir()
        old_cwd = os.getcwd()
        os.chdir(self.cwd)
        self.addCleanup(os.chdir, old_cwd)

        self.output_dir = self.root / "out"
        self.record_dir = self.root / "record"
        self.record_dir.mkdir()
        self.runner = self.root / "fake_runner.py"
        self.runner.write_text(FAKE_RUNNER)

        # the inherited source structure and Hydride's result: P0DL07 as biotite writes it
        source = layout.source_structure_path(self.output_dir)
        source.parent.mkdir(parents=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # P0DL07.cif has no auth_comp_id / auth_atom_id
            structure = strucio.load_structure(str(DATA / "P0DL07.cif"), extra_fields=["b_factor", "occupancy"])
        strucio.save_structure(str(source), structure)
        self.hydride_result = layout.main_result_path(self.output_dir, "cif")
        self.hydride_result.parent.mkdir(parents=True)
        self.n_atoms = structure.array_length()
        self.first_heavy = int(np.flatnonzero(structure.element != "H")[0])
        self.atom_charges = [(key, 0.0) for key in atoms(source)]

    def add_hs_with_hydride(self, **kwargs):
        shutil.copy(kwargs["structure_path"], self.hydride_result)
        return SimpleNamespace(
            result_path=str(self.hydride_result),
            formal_charges=list(kwargs["formal_charges_arr"]),
            hydride_warnings=[],
            final_atom_charges=self.atom_charges,
            final_bonds=None,
            final_atom_charge_sources=None,
        )

    def recompute(self, **request_fields):
        request = {
            "formal_charges": [0.0] * self.n_atoms,
            "selected_atom_indices": [self.first_heavy],
            **request_fields,
        }
        finalized = []

        def finalize(_self, result_path, output_dir, **kwargs):
            finalized.append(Path(result_path))
            return str(result_path)

        with mock.patch("hydra_workflow.recompute.HydrideService.add_hs_with_hydride",
                        side_effect=self.add_hs_with_hydride), \
                mock.patch("hydra_workflow.recompute.OutputFinalizer.finalize", finalize), \
                contextlib.redirect_stdout(io.StringIO()):
            manifest = recompute(
                self.output_dir,
                request,
                hydrogen_optimisation_cpus=3,
                hydrogen_optimisation_command=[sys.executable, str(self.runner), "ok", str(self.record_dir)],
            )
        self.assertEqual(list(self.cwd.iterdir()), [], "wrote to the working directory")
        return manifest, finalized

    def run_log_metadata(self):
        run_log = json.loads(layout.run_log_path(self.output_dir).read_text(encoding="utf-8"))
        return run_log["metadata"]

    def test_optimize_hydrogens_optimises_the_result(self):
        manifest, finalized = self.recompute(optimize_hydrogens=True)

        self.assertEqual(manifest["status"], "completed", manifest)
        optimised = self.output_dir / "hydrogen_optimization" / "final" / "MAIN_RESULT_optimized.cif"
        self.assertEqual(finalized, [optimised])
        self.assertEqual(manifest["result_path"], "hydrogen_optimization/final/MAIN_RESULT_optimized.cif")
        self.assertIn("optimise_hydrogens", manifest["benchmark"]["step_runtime_seconds"])
        self.assertEqual((self.record_dir / "cpu").read_text(), "3")
        before, after = atoms(self.hydride_result), atoms(optimised)
        self.assertEqual(before.keys(), after.keys())
        for key, (element, coordinates) in before.items():
            expected = coordinates + SHIFT if element == "H" else coordinates
            np.testing.assert_allclose(after[key][1], expected, atol=1e-3, err_msg=str(key))
        metadata = self.run_log_metadata()
        self.assertIs(metadata["optimize_hydrogens_enabled"], True)
        self.assertEqual(metadata["hydrogen_optimisation_cpus"], 3)

    def test_without_the_field_nothing_is_optimised(self):
        for request_fields in ({}, {"optimize_hydrogens": False}):
            with self.subTest(request_fields=request_fields):
                manifest, finalized = self.recompute(**request_fields)

                self.assertEqual(manifest["status"], "completed", manifest)
                self.assertEqual(finalized, [self.hydride_result])
                self.assertEqual(manifest["result_path"], "main_results/MAIN_RESULT.cif")
                self.assertNotIn("optimise_hydrogens", manifest["benchmark"]["step_runtime_seconds"])
                self.assertFalse((self.output_dir / "hydrogen_optimization").exists())
                self.assertFalse((self.record_dir / "cpu").exists())
                self.assertIs(self.run_log_metadata()["optimize_hydrogens_enabled"], False)

    def test_non_boolean_flag_fails(self):
        for value in ("true", 1, None):
            with self.subTest(value=value):
                manifest, finalized = self.recompute(optimize_hydrogens=value)

                self.assertEqual(manifest["status"], "failed")
                self.assertIn("optimize_hydrogens", manifest["error_detail"])
                self.assertEqual(finalized, [])


class RecomputeCpusOptionTest(unittest.TestCase):
    def test_default_is_1(self):
        self.assertEqual(_parser().parse_args(RECOMPUTE).hydrogen_optimisation_cpus, 1)

    def test_accepts_at_least_1(self):
        args = _parser().parse_args(RECOMPUTE + ["--hydrogen-optimisation-cpus", "4"])
        self.assertEqual(args.hydrogen_optimisation_cpus, 4)

    def test_rejects_below_1(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            main(RECOMPUTE + ["--hydrogen-optimisation-cpus", "0"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--hydrogen-optimisation-cpus", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

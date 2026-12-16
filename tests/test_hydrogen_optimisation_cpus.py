"""--hydrogen-optimisation-cpus of hydra-workflow run: default 1, N < 1 is a usage error (exit 2)."""

import contextlib
import io
import unittest

from hydra_workflow.cli import _parser, main

RUN = ["run", "--input-protein", "in.pdb", "--output-dir", "out"]


class HydrogenOptimisationCpusTest(unittest.TestCase):
    def test_default_is_1(self):
        self.assertEqual(_parser().parse_args(RUN).hydrogen_optimisation_cpus, 1)

    def test_accepts_at_least_1(self):
        for value in ("1", "2", "16"):
            with self.subTest(value=value):
                args = _parser().parse_args(RUN + ["--hydrogen-optimisation-cpus", value])
                self.assertEqual(args.hydrogen_optimisation_cpus, int(value))

    def test_rejects_below_1_and_non_integers(self):
        for value in ("0", "-1", "1.5", "two", ""):
            with self.subTest(value=value):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                    main(RUN + ["--hydrogen-optimisation-cpus", value])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("--hydrogen-optimisation-cpus", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()

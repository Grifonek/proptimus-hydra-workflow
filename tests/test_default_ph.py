"""Default pH of the command line and of recompute (issue #66): 7.0, an explicit --ph wins."""

import unittest

from hydra_workflow import recompute
from hydra_workflow.cli import _parser

RUN = ["run", "--input-protein", "in.pdb", "--output-dir", "out"]


class DefaultPhTest(unittest.TestCase):
    def test_run_default_is_7_0(self):
        self.assertEqual(_parser().parse_args(RUN).pH, 7.0)

    def test_explicit_ph_wins(self):
        self.assertEqual(_parser().parse_args(RUN + ["--ph", "7.2"]).pH, 7.2)

    def test_recompute_default_is_7_0(self):
        self.assertEqual(recompute.DEFAULT_PH, 7.0)


if __name__ == "__main__":
    unittest.main()

"""HydrogenOptimisationService.optimise_hydrogens: RAPHAN in a child process, only hydrogen x/y/z change.

Most tests replace RAPHAN by a fake runner (the service's command argument), so they need neither
RAPHAN nor gfnff; one test runs the real RAPHAN on a small peptide and is skipped without it.

    python -m unittest discover -s tests
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import biotite.structure.io as strucio
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.hydrogen_optimisation_services import HydrogenOptimisationService
from hydra_workflow.services.logger_services import GlobalLogger

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "tests" / "data" / "raphan"
RAPHAN_MISSING = any(importlib.util.find_spec(name) is None for name in ("gfnff", "proptimus_raphan"))

SCRIPT = REPO / "scripts" / "check_hydrogen_only_diff.py"
_spec = importlib.util.spec_from_file_location("check_hydrogen_only_diff", SCRIPT)
check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check  # its dataclasses look the module up
_spec.loader.exec_module(check)

# A stand-in for hydra_workflow.services.raphan_runner, called as
#   fake_runner.py MODE RECORD_DIR structure data_dir cpu result_json
# It copies the structure it gets into RECORD_DIR and, like RAPHAN, writes a Biopython rewrite of it
# (hydrogens shifted by SHIFT) into data_dir. MODE: ok, fail, no_json, no_file, missing_hydrogen.
FAKE_RUNNER = r'''
import json, shutil, sys
from pathlib import Path
from Bio.PDB import MMCIFIO, MMCIFParser, PDBIO, PDBParser

SHIFT = (0.25, -0.125, 0.5)
mode, record_dir, structure, data_dir, cpu, result_json = sys.argv[1:]
shutil.copy(structure, Path(record_dir) / ("received" + Path(structure).suffix))
print("fake RAPHAN progress")
if mode == "fail":
    print("ERROR! fake failure", file=sys.stderr)
    sys.exit(1)
if mode == "no_json":
    sys.exit(0)
cif = Path(structure).suffix == ".cif"
model = (MMCIFParser(QUIET=True) if cif else PDBParser(QUIET=True)).get_structure("s", structure)[0]
for atom in list(model.get_atoms()):
    if atom.element == "H":
        atom.coord = atom.coord + SHIFT
if mode == "missing_hydrogen":
    hydrogen = next(atom for atom in model.get_atoms() if atom.element == "H")
    hydrogen.get_parent().detach_child(hydrogen.get_id())
out = Path(data_dir) / "optimised" / ("optimised" + Path(structure).suffix)
out.parent.mkdir(parents=True)
io = MMCIFIO() if cif else PDBIO()
io.set_structure(model)
if mode != "no_file":
    io.save(str(out))
Path(result_json).write_text(json.dumps({"optimised_file": str(out), "unconverged_residues": []}))
'''

SHIFT = (0.25, -0.125, 0.5)


def atoms(path: Path) -> dict:
    """{(chain, residue number, insertion code, residue name, atom name): (element, coordinates)}"""
    parser = MMCIFParser(QUIET=True) if path.suffix == ".cif" else PDBParser(QUIET=True)
    result = {}
    for atom in parser.get_structure("s", str(path))[0].get_atoms():
        residue = atom.get_parent()
        key = (residue.get_parent().id, residue.id[1], residue.id[2].strip(), residue.resname, atom.get_id())
        result[key] = (atom.element, atom.coord)
    return result


def received_charges(path: Path) -> dict:
    """Formal charges of the file RAPHAN got, as RAPHAN reads them: {(chain, residue, atom name): charge}"""
    charges = {}
    if path.suffix == ".cif":
        cif = MMCIF2Dict(str(path))
        for chain, residue, name, charge in zip(cif["_atom_site.auth_asym_id"], cif["_atom_site.auth_seq_id"],
                                                cif["_atom_site.label_atom_id"], cif["_atom_site.pdbx_formal_charge"]):
            charges[(chain, int(residue), name)] = int(charge)
        return charges
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            field = line[78:80].strip()
            charge = int(field[:-1]) * (1 if field[-1] == "+" else -1) if field else 0
            charges[(line[21], int(line[22:26]), line[12:16].strip())] = charge
    return charges


class HydrogenOptimisationTestBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cwd = self.root / "cwd"
        self.cwd.mkdir()
        old_cwd = os.getcwd()
        os.chdir(self.cwd)
        self.addCleanup(os.chdir, old_cwd)
        self.cases = 0
        self.new_case()

    def new_case(self):
        """Fresh output, input and record dirs and logger, for one subtest."""
        self.cases += 1
        self.top = self.root / f"case{self.cases}"
        self.output_dir = self.top / "out"
        self.inputs = self.top / "inputs"
        self.record_dir = self.top / "record"
        for path in (self.output_dir, self.inputs, self.record_dir):
            path.mkdir(parents=True)
        self.logger = GlobalLogger()

    def structure(self, suffix: str) -> Path:
        """P0DL07 as the workflow writes its final structure (biotite), in the input dir."""
        path = self.inputs / f"MAIN_RESULT{suffix}"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # P0DL07.cif has no auth_comp_id / auth_atom_id
            strucio.save_structure(str(path), strucio.load_structure(str(DATA / f"P0DL07{suffix}"),
                                                                    extra_fields=["b_factor", "occupancy"]))
        return path

    def charges(self, path: Path) -> list:
        """Charges in the workflow's form: every atom 0, the N-terminal N +1, the C-terminal OXT -1."""
        result = []
        for (chain, residue, ins, name, atom), (element, _) in atoms(path).items():
            charge = {("A", 1, "N"): 1.0, ("A", 18, "OXT"): -1.0}.get((chain, residue, atom), 0.0)
            result.append(((chain, residue, ins, name, atom), charge))
        return result

    def events(self, code=None):
        return [event for event in self.logger._events if code is None or event.get("code") == code]

    def completed(self):
        [event] = [event for event in self.logger._events if event["message"] == "Hydrogen optimisation completed"]
        return event["data"]["optimized"]

    def assert_only_result_left(self, result: Path):
        files = sorted(str(path.relative_to(self.output_dir)) for path in self.output_dir.rglob("*"))
        self.assertEqual(files, ["hydrogen_optimization", "hydrogen_optimization/final",
                                 f"hydrogen_optimization/final/{result.name}"])
        self.assertEqual(list(self.cwd.iterdir()), [], "wrote to the working directory")


class FakeRunnerTest(HydrogenOptimisationTestBase):
    def setUp(self):
        super().setUp()
        self.runner = self.root / "fake_runner.py"
        self.runner.write_text(FAKE_RUNNER)

    def optimise(self, structure: Path, charges, mode="ok") -> Path:
        service = HydrogenOptimisationService(output_path=str(self.output_dir), logger=self.logger,
                                              command=[sys.executable, str(self.runner), mode, str(self.record_dir)])
        return Path(service.optimise_hydrogens(str(structure), charges))

    def test_only_hydrogen_coordinates_change(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.new_case()
                structure = self.structure(suffix)
                result = self.optimise(structure, self.charges(structure))
                self.assertEqual(result, self.output_dir / "hydrogen_optimization" / "final"
                                 / f"MAIN_RESULT_optimized{suffix}")
                comparison = check.compare(result, structure)
                self.assertTrue(comparison.ok, comparison.differences)
                before, after = atoms(structure), atoms(result)
                hydrogens = [key for key, (element, _) in before.items() if element == "H"]
                self.assertEqual(comparison.moved_hydrogens, len(hydrogens))
                for key in hydrogens:
                    for axis in range(3):
                        self.assertAlmostEqual(float(after[key][1][axis]),
                                               float(before[key][1][axis]) + SHIFT[axis], delta=0.0011)
                self.assertTrue(self.completed())
                self.assertEqual(self.events(EventCode.HYDROGEN_OPTIMISATION_COMMAND_FAILED), [])
                self.assertEqual(self.events(EventCode.HYDROGEN_OPTIMISATION_NEUTRAL_CHARGES), [])
                self.assert_only_result_left(result)

    def test_charges_reach_raphan_input(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.new_case()
                structure = self.structure(suffix)
                self.optimise(structure, self.charges(structure))
                charges = received_charges(self.record_dir / f"received{suffix}")
                self.assertEqual(len(charges), len(atoms(structure)))
                self.assertEqual({key: charge for key, charge in charges.items() if charge},
                                 {("A", 1, "N"): 1, ("A", 18, "OXT"): -1})

    def test_missing_charge_is_neutral_with_warning(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.new_case()
                structure = self.structure(suffix)
                charges = [entry for entry in self.charges(structure) if entry[0][4] not in ("N", "OXT")]
                self.optimise(structure, charges)
                [warning] = self.events(EventCode.HYDROGEN_OPTIMISATION_NEUTRAL_CHARGES)
                self.assertEqual(warning["data"], {"atoms": 19})  # 18 backbone N and the OXT
                self.assertEqual(set(received_charges(self.record_dir / f"received{suffix}").values()), {0})
                self.assertTrue(self.completed())

    def test_no_charges_is_neutral_with_warning(self):
        structure = self.structure(".pdb")
        self.optimise(structure, None)
        [warning] = self.events(EventCode.HYDROGEN_OPTIMISATION_NEUTRAL_CHARGES)
        self.assertIn("not given", warning["message"])
        self.assertTrue(self.completed())

    def test_failure_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            for mode in ("fail", "no_json", "no_file", "missing_hydrogen"):
                with self.subTest(suffix=suffix, mode=mode):
                    self.new_case()
                    structure = self.structure(suffix)
                    result = self.optimise(structure, self.charges(structure), mode=mode)
                    self.assertEqual(result.read_bytes(), structure.read_bytes())
                    [warning] = self.events(EventCode.HYDROGEN_OPTIMISATION_COMMAND_FAILED)
                    self.assertEqual(warning["level"], "WARNING")
                    if mode == "fail":
                        self.assertIn("exit status 1", warning["data"]["error"])
                        self.assertIn("ERROR! fake failure", warning["data"]["error"])
                    self.assertFalse(self.completed())
                    self.assert_only_result_left(result)


@unittest.skipIf(RAPHAN_MISSING, "PROPTIMUS RAPHAN or gfnff not installed")
class RealRaphanTest(HydrogenOptimisationTestBase):
    def test_only_hydrogen_coordinates_change(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.new_case()
                structure = self.structure(suffix)
                # the child imports this checkout's runner
                with mock.patch.dict(os.environ, {"PYTHONPATH": str(REPO)}):
                    service = HydrogenOptimisationService(output_path=str(self.output_dir), logger=self.logger)
                    result = Path(service.optimise_hydrogens(str(structure), self.charges(structure)))
                self.assertEqual(self.events(EventCode.HYDROGEN_OPTIMISATION_COMMAND_FAILED), [])
                self.assertTrue(self.completed())
                comparison = check.compare(result, structure)
                self.assertTrue(comparison.ok, comparison.differences)
                self.assertGreater(comparison.moved_hydrogens, 0)
                self.assert_only_result_left(result)


if __name__ == "__main__":
    unittest.main()

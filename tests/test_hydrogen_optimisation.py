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
# It copies the structure it gets into RECORD_DIR, writes the cpu it got to RECORD_DIR/cpu and, like RAPHAN, writes a Biopython rewrite of it
# (hydrogens shifted by SHIFT) into data_dir. MODE: ok, fail (exit 1), no_json (exit 0 without the JSON),
# no_file (JSON without the optimised file), missing_hydrogen / extra_atom (one atom less / more),
# renamed_hydrogen / renamed_heavy (an atom of residue 2 renamed), duplicate_atom (HB3 of residue 2 renamed
# to HB2), copy (the structure itself as the optimised file), moved_heavy (CA of residue 2 moved by MOVE), unconverged (residues 2 and 5 reported unconverged).
FAKE_RUNNER = r'''
import json, shutil, sys
from pathlib import Path
from Bio.PDB import MMCIFIO, MMCIFParser, PDBIO, PDBParser

SHIFT = (0.25, -0.125, 0.5)
MOVE = (0.003, 0.0, 0.0)
mode, record_dir, structure, data_dir, cpu, result_json = sys.argv[1:]
shutil.copy(structure, Path(record_dir) / ("received" + Path(structure).suffix))
(Path(record_dir) / "cpu").write_text(cpu)
print("fake RAPHAN progress")
if mode == "fail":
    print("ERROR! fake failure", file=sys.stderr)
    sys.exit(1)
if mode == "no_json":
    print("ERROR! fake bare exit()")
    sys.exit(0)
if mode == "copy":
    out = Path(data_dir) / ("optimised" + Path(structure).suffix)
    out.parent.mkdir(parents=True)
    shutil.copy(structure, out)
    Path(result_json).write_text(json.dumps({"optimised_file": str(out), "unconverged_residues": []}))
    sys.exit(0)
cif = Path(structure).suffix == ".cif"
model = (MMCIFParser(QUIET=True) if cif else PDBParser(QUIET=True)).get_structure("s", structure)[0]
for atom in list(model.get_atoms()):
    if atom.element == "H":
        atom.coord = atom.coord + SHIFT
residue = model["A"][2]


def rename(atom, name):
    atom.name, atom.fullname, atom.id = name, f" {name:<3}", name


if mode == "missing_hydrogen":
    hydrogen = next(atom for atom in model.get_atoms() if atom.element == "H")
    hydrogen.get_parent().detach_child(hydrogen.get_id())
if mode == "extra_atom":
    extra = residue["HB3"].copy()
    rename(extra, "HX9")
    residue.add(extra)
if mode == "renamed_hydrogen":
    rename(residue["HB3"], "HX9")
if mode == "renamed_heavy":
    rename(residue["CB"], "CX9")
if mode == "duplicate_atom":
    residue["HB3"].name, residue["HB3"].fullname = "HB2", " HB2"  # the id stays, Biopython refuses a duplicate
if mode == "moved_heavy":
    residue["CA"].coord = residue["CA"].coord + MOVE
out = Path(data_dir) / "optimised" / ("optimised" + Path(structure).suffix)
out.parent.mkdir(parents=True)
io = MMCIFIO() if cif else PDBIO()
io.set_structure(model)
if mode != "no_file":
    io.save(str(out))
unconverged = []
if mode == "unconverged":
    unconverged = [{"chain_id": "A", "residue_id": number, "residue_name": model["A"][number].resname}
                   for number in (2, 5)]
Path(result_json).write_text(json.dumps({"optimised_file": str(out), "unconverged_residues": unconverged}))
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

    def optimise(self, structure: Path, charges, mode="ok", **kwargs) -> Path:
        service = HydrogenOptimisationService(output_path=str(self.output_dir), logger=self.logger,
                                              command=[sys.executable, str(self.runner), mode, str(self.record_dir)])
        return Path(service.optimise_hydrogens(str(structure), charges, **kwargs))

    def test_cpu_reaches_runner(self):
        for kwargs, expected in (({}, "1"), ({"cpu": 4}, "4")):
            with self.subTest(**kwargs):
                self.new_case()
                structure = self.structure(".pdb")
                self.optimise(structure, self.charges(structure), **kwargs)
                self.assertEqual((self.record_dir / "cpu").read_text(), expected)
                self.assertTrue(self.completed())

    def test_cpu_below_one_is_rejected(self):
        structure = self.structure(".pdb")
        for cpu in (0, -1, 1.5, True):
            with self.subTest(cpu=cpu), self.assertRaises(ValueError):
                self.optimise(structure, self.charges(structure), cpu=cpu)
        self.assertFalse((self.record_dir / "cpu").exists())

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

    def assert_passed_through(self, suffix: str, mode: str, error: str, structure: Path | None = None,
                              charges: list | None = None):
        """The fake runner in mode on the structure (default: P0DL07 in a new case): the result is a
        copy of the structure and the COMMAND_FAILED warning's error contains error."""
        if structure is None:
            self.new_case()
            structure = self.structure(suffix)
        result = self.optimise(structure, charges or self.charges(structure), mode=mode)
        self.assertEqual(result.read_bytes(), structure.read_bytes())
        [warning] = self.events(EventCode.HYDROGEN_OPTIMISATION_COMMAND_FAILED)
        self.assertEqual(warning["level"], "WARNING")
        self.assertEqual(warning["data"]["source_path"], str(structure))
        self.assertEqual(warning["data"]["output_path"], str(result))
        self.assertIn(error, warning["data"]["error"])
        self.assertEqual(self.events(EventCode.HYDROGEN_OPTIMISATION_HYDROGENS_NOT_OPTIMISED), [])
        self.assertFalse(self.completed())
        self.assert_only_result_left(result)
        return warning["data"]["error"]

    def test_non_zero_exit_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                error = self.assert_passed_through(suffix, "fail", "exit status 1")
                self.assertIn("ERROR! fake failure", error)

    def test_exit_zero_without_json_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                error = self.assert_passed_through(suffix, "no_json", "exit status 0 but no result JSON written")
                self.assertIn("ERROR! fake bare exit()", error)

    def test_missing_optimised_file_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.assert_passed_through(suffix, "no_file", "optimised file not found")

    def test_atom_count_mismatch_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            for mode, count in (("missing_hydrogen", 191), ("extra_atom", 193)):
                with self.subTest(suffix=suffix, mode=mode):
                    self.assert_passed_through(suffix, mode, f"RAPHAN's output has {count} atoms, the structure 192")

    def test_missing_key_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            for mode, ours, theirs in (("renamed_hydrogen", "A/HIS2/HB3", "A/HIS2/HX9"),
                                       ("renamed_heavy", "A/HIS2/CB", "A/HIS2/CX9")):
                with self.subTest(suffix=suffix, mode=mode):
                    self.assert_passed_through(
                        suffix, mode, f"atoms of the structure not in RAPHAN's output: {ours}; "
                                      f"atoms of RAPHAN's output not in the structure: {theirs}")

    def test_duplicate_key_in_raphan_output_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.assert_passed_through(suffix, "duplicate_atom", "RAPHAN's output has the atom A/HIS2/HB2 more than once")

    def test_duplicate_key_in_structure_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.new_case()
                structure = self.structure(suffix)
                charges = self.charges(structure)
                # HB3 of residue 2 renamed to HB2 in our own file; RAPHAN's output is that file
                text = structure.read_text()
                if suffix == ".pdb":
                    old, new = " HB3 HIS A   2", " HB2 HIS A   2"
                    self.assertEqual(text.count(old), 1)
                    text = text.replace(old, new)
                else:
                    lines = text.split("\n")
                    [row] = [i for i, line in enumerate(lines) if line.startswith("ATOM")
                             and line.split()[2] == "HB3" and line.split()[7] == "2"]
                    lines[row] = lines[row].replace(" HB3 ", " HB2 ")
                    text = "\n".join(lines)
                structure.write_text(text)
                self.assert_passed_through(suffix, "copy", "the structure has the atom A/HIS2/HB2 more than once",
                                           structure=structure, charges=charges)

    def test_moved_heavy_atom_passes_structure_through(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.assert_passed_through(suffix, "moved_heavy", "RAPHAN moved 1 heavy atoms by more than 0.002 A")

    def test_unconverged_residues_are_reported_and_used(self):
        for suffix in (".pdb", ".cif"):
            with self.subTest(suffix=suffix):
                self.new_case()
                structure = self.structure(suffix)
                result = self.optimise(structure, self.charges(structure), mode="unconverged")
                [warning] = self.events(EventCode.HYDROGEN_OPTIMISATION_HYDROGENS_NOT_OPTIMISED)
                self.assertEqual(warning["level"], "WARNING")
                residue_names = {number: name for (_, number, _, name, _) in atoms(structure)}
                self.assertEqual(warning["data"], {
                    "residue_count": 2,
                    "residues": [{"chain_id": "A", "residue_id": 2, "residue_name": residue_names[2]},
                                 {"chain_id": "A", "residue_id": 5, "residue_name": residue_names[5]}]})
                self.assertEqual(self.events(EventCode.HYDROGEN_OPTIMISATION_COMMAND_FAILED), [])
                self.assertTrue(self.completed())
                before, after = atoms(structure), atoms(result)
                for key, (element, coordinates) in before.items():
                    if element == "H" and key[1] in (2, 5):
                        for axis in range(3):
                            self.assertAlmostEqual(float(after[key][1][axis]),
                                                   float(coordinates[axis]) + SHIFT[axis], delta=0.0011)

    def test_converged_run_has_no_unconverged_warning(self):
        structure = self.structure(".pdb")
        self.optimise(structure, self.charges(structure))
        self.assertEqual(self.events(EventCode.HYDROGEN_OPTIMISATION_HYDROGENS_NOT_OPTIMISED), [])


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

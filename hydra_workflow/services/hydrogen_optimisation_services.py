"""Hydrogen optimisation (--optimize-hydrogens) with PROPTIMUS RAPHAN.

RAPHAN runs in a child process (hydra_workflow.services.raphan_runner) on a copy of the final
hydrogenation's result that carries the formal charges. Only the hydrogen coordinates of RAPHAN's
output are copied back into a copy of the workflow's own file; RAPHAN's rewritten file is never used
as the result, so the optimised result differs from its input only in hydrogen x/y/z.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import biotite.structure.io.pdbx as pdbx
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.output_finalizer_shared import AtomKey, atom_key

# the child process, called with the arguments structure, data_dir, cpu and result_json
RAPHAN_RUNNER = (sys.executable, "-m", "hydra_workflow.services.raphan_runner")
HYDROGEN_SYMBOLS = {"H", "D"}
# lines of the child's log kept in the warning of a failed run (the log is deleted with the scratch dir)
LOG_TAIL_LINES = 20
# atom keys listed in the error of a mismatch
KEYS_SHOWN = 5
# largest distance (A) a heavy atom of RAPHAN's output may lie from ours: RAPHAN writes coordinates
# rounded to 0.001 A, so a heavy atom it kept lies up to 0.0005 A per axis (0.00087 A in space) from
# ours (exact in PDB, float32 in our mmCIF); anything farther was moved
HEAVY_ATOM_TOLERANCE = 0.002
# one mmCIF value: a quoted string or a bare word
_CIF_TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+""")

Coordinates = dict[AtomKey, tuple[float, float, float]]
Atoms = dict[AtomKey, tuple[bool, tuple[float, float, float]]]  # key: (is hydrogen, (x, y, z))


class OptimisationFailed(Exception):
    """RAPHAN gave no usable result; the structure passes through unchanged."""


class HydrogenOptimisationService:
    """Optimises the hydrogen positions of the final structure with PROPTIMUS RAPHAN (hydrogens only)."""

    def __init__(self,
                 output_path: str | None = None,
                 logger: Any = None,
                 command: list[str] | tuple[str, ...] | None = None) -> None:
        """
        :param output_path: the run's output dir; the scratch dir and the result go to its
            hydrogen_optimization/
        :param logger: logger of the workflow (default: the process-wide logger)
        :param command: the child command, called with the arguments structure, data_dir, cpu and
            result_json (see hydra_workflow.services.raphan_runner); default: the RAPHAN runner.
            Tests pass a fake runner.
        """
        self.logger = logger or __import__("hydra_workflow.services.logger_services", fromlist=["logger"]).logger
        self.workflow_output_path = Path(output_path) if output_path else None
        self.command = list(command) if command is not None else list(RAPHAN_RUNNER)

    def _log_optimization_completed(self, optimized: bool, result_path: str) -> None:
        self.logger.add(
            "Hydrogen optimisation completed",
            optimized=optimized,
            optimized_result_path=result_path,
        )

    def optimise_hydrogens(
        self,
        structure_path: str,
        atom_charges: list[tuple[tuple[Any, ...], float]] | None = None,
        cpu: int = 1,
    ) -> str:
        """Optimise the hydrogens; only hydrogen_optimization/final/<stem>_optimized<suffix> is kept.
        Returns its path (a copy of the input when the optimisation failed).

        atom_charges: formal charges of the structure as
        ((chain_id, res_id, ins_code, res_name, atom_name), charge); RAPHAN reads them from its input
        file. cpu: number of RAPHAN's worker processes (each single-threaded); the result does not
        depend on it. The scratch dir hydrogen_optimization/<stem>_<timestamp>/ (RAPHAN's input, log
        and data_dir) is deleted after the step.
        """

        if isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 1:
            raise ValueError(f"cpu must be an integer of at least 1, got {cpu!r}")
        if self.workflow_output_path is None:
            raise ValueError("workflow output_path was not configured for HydrogenOptimisationService")

        source_path = Path(structure_path)
        self.logger.add("Optimizing final hydrogenated structure")

        optimization_root = self.workflow_output_path / "hydrogen_optimization"
        scratch_dir = optimization_root / f"{source_path.stem}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')}"

        output_dir = optimization_root / "final"
        output_dir.mkdir(parents=True, exist_ok=True)
        final_output_path = output_dir / f"{source_path.stem}_optimized{source_path.suffix}"

        # RAPHAN overwrites an existing data_dir, so the scratch dir must be new
        scratch_dir.mkdir()
        try:
            optimised_text = self._optimise(source_path, atom_charges, scratch_dir, cpu)
        except OptimisationFailed as exc:
            self.logger.add_warning(
                "Hydrogen optimisation failed, the structure keeps the hydrogen positions of the final hydrogenation",
                source_path=str(source_path),
                output_path=str(final_output_path),
                error=str(exc),
                code=EventCode.HYDROGEN_OPTIMISATION_COMMAND_FAILED,
            )
            shutil.copy2(source_path, final_output_path)
            self._log_optimization_completed(optimized=False, result_path=str(final_output_path))
            return str(final_output_path)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

        with open(final_output_path, "w", encoding="utf-8", newline="") as handle:
            handle.write(optimised_text)
        self._log_optimization_completed(optimized=True, result_path=str(final_output_path))
        return str(final_output_path)

    def _optimise(
        self,
        source_path: Path,
        atom_charges: list[tuple[tuple[Any, ...], float]] | None,
        scratch_dir: Path,
        cpu: int,
    ) -> str:
        """Run RAPHAN in scratch_dir with cpu worker processes; return the text of source_path with
        RAPHAN's hydrogen coordinates."""

        raphan_input = scratch_dir / source_path.name
        data_dir = scratch_dir / "raphan"
        result_json = scratch_dir / "result.json"
        log_path = scratch_dir / "raphan.log"
        is_cif = source_path.suffix.lower() in (".cif", ".mmcif")

        charges = self._charge_lookup(atom_charges)
        if is_cif:
            missing = _write_cif_with_charges(source_path, raphan_input, charges)
        else:
            missing = _write_pdb_with_charges(source_path, raphan_input, charges)
        if missing:
            self.logger.add_warning(
                "Heavy atoms without a formal charge in the hydrogen optimisation are taken as neutral",
                atoms=missing,
                code=EventCode.HYDROGEN_OPTIMISATION_NEUTRAL_CHARGES,
            )

        command = self.command + [str(raphan_input), str(data_dir), str(cpu), str(result_json)]
        env = dict(os.environ, OMP_NUM_THREADS="1")
        with open(log_path, "w", encoding="utf-8") as log:
            # cwd: whatever the child writes into its working dir is deleted with the scratch dir
            try:
                process = subprocess.run(command, cwd=scratch_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
            except OSError as exc:
                raise OptimisationFailed(f"could not start {command[0]}: {exc}") from None
        if process.returncode != 0:
            raise OptimisationFailed(f"exit status {process.returncode}: {_log_tail(log_path)}")
        if not result_json.is_file():
            # RAPHAN's bare exit() on an error ends the child with status 0 before the JSON is written
            raise OptimisationFailed(f"exit status 0 but no result JSON written: {_log_tail(log_path)}")
        try:
            result = json.loads(result_json.read_text(encoding="utf-8"))
            optimised_file = Path(result["optimised_file"])
        except (ValueError, KeyError, TypeError) as exc:
            raise OptimisationFailed(f"unreadable result JSON: {exc!r}") from None
        unconverged = _unconverged_residues(result)
        if not optimised_file.is_file():
            raise OptimisationFailed(f"optimised file not found: {optimised_file}")

        read_atoms = _read_cif_atoms if is_cif else _read_pdb_atoms
        ours = read_atoms(source_path, "the structure")
        coordinates = _check_match(ours, read_atoms(optimised_file, "RAPHAN's output"))
        lines = source_path.read_text(encoding="utf-8").split("\n")
        if is_cif:
            _transplant_cif(lines, coordinates)
        else:
            _transplant_pdb(lines, coordinates)
        if unconverged:
            self.logger.add_warning(
                f"Hydrogen optimisation did not converge for {len(unconverged)} residues; "
                "their hydrogens keep RAPHAN's last positions",
                residue_count=len(unconverged),
                residues=unconverged,
                code=EventCode.HYDROGEN_OPTIMISATION_HYDROGENS_NOT_OPTIMISED,
            )
        return "\n".join(lines)

    def _charge_lookup(self, atom_charges: list[tuple[tuple[Any, ...], float]] | None) -> dict[AtomKey, int] | None:
        """{atom key: formal charge}; None (with a warning) when no charges are given."""

        if atom_charges is None:
            self.logger.add_warning(
                "Formal charges not given to the hydrogen optimisation, every fragment is optimised as neutral",
                code=EventCode.HYDROGEN_OPTIMISATION_NEUTRAL_CHARGES,
            )
            return None
        charges = {}
        for key, charge in atom_charges:
            normalized = atom_key(*key)
            if normalized is not None:
                charges[normalized] = int(round(float(charge)))
        return charges


# --------- RAPHAN's input: the structure with formal charges ---------
def _is_hydrogen(element: str) -> bool:
    return element.strip().upper() in HYDROGEN_SYMBOLS


def _pdb_atom_key(line: str) -> AtomKey | None:
    return atom_key(line[21:22], line[22:26], line[26:27], line[17:20], line[12:16])


def _pdb_charge_field(charge: int) -> str:
    if charge == 0:
        return "  "
    return f"{abs(charge)}{'+' if charge > 0 else '-'}"


def _write_pdb_with_charges(source: Path, target: Path, charges: dict[AtomKey, int] | None) -> int:
    """Copy of source with the formal charges in columns 79-80 (blank for neutral atoms); return the
    number of heavy atoms without a charge (0 when no charges are given)."""

    missing = 0
    lines = source.read_text(encoding="utf-8").split("\n")
    for i, line in enumerate(lines):
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        charge = 0
        if charges is not None:
            key = _pdb_atom_key(line)
            if key in charges:
                charge = charges[key]
            elif not _is_hydrogen(line[76:78]):
                missing += 1
        lines[i] = line[:78].ljust(78) + _pdb_charge_field(charge) + line[80:]
    target.write_text("\n".join(lines), encoding="utf-8")
    return missing


def _cif_column(atom_site: Any, *names: str) -> np.ndarray:
    for name in names:
        if name in atom_site:
            return atom_site[name].as_array(str)
    return np.full(atom_site.row_count, "")


def _write_cif_with_charges(source: Path, target: Path, charges: dict[AtomKey, int] | None) -> int:
    """Copy of source with _atom_site.pdbx_formal_charge (0 for neutral atoms); return the number of
    heavy atoms without a charge (0 when no charges are given). Keys use the author fields, as RAPHAN
    (Biopython) reads them."""

    cif_file = pdbx.CIFFile.read(str(source))
    missing = 0
    for block in cif_file.values():
        if "atom_site" not in block:
            continue
        atom_site = block["atom_site"]
        keys = [
            atom_key(*fields)
            for fields in zip(
                _cif_column(atom_site, "auth_asym_id", "label_asym_id"),
                _cif_column(atom_site, "auth_seq_id", "label_seq_id"),
                _cif_column(atom_site, "pdbx_PDB_ins_code"),
                _cif_column(atom_site, "auth_comp_id", "label_comp_id"),
                _cif_column(atom_site, "auth_atom_id", "label_atom_id"),
            )
        ]
        elements = _cif_column(atom_site, "type_symbol")
        values = np.zeros(len(keys), dtype=int)
        if charges is not None:
            for i, (key, element) in enumerate(zip(keys, elements)):
                if key in charges:
                    values[i] = charges[key]
                elif not _is_hydrogen(element):
                    missing += 1
        atom_site["pdbx_formal_charge"] = pdbx.CIFColumn(pdbx.CIFData(values))
    cif_file.write(str(target))
    return missing


# --------- RAPHAN's output and our structure: atoms by atom key ---------
def _add_atom(atoms: Atoms, key: AtomKey | None, hydrogen: bool, xyz: tuple[float, float, float],
              source: str) -> None:
    if key is None:
        raise OptimisationFailed(f"{source} has an atom with a non-integer residue number")
    if key in atoms:
        raise OptimisationFailed(f"{source} has the atom {_key_label(key)} more than once")
    atoms[key] = (hydrogen, xyz)


def _read_pdb_atoms(path: Path, source: str) -> Atoms:
    """{atom key: (is hydrogen, (x, y, z))} of every atom of the first model of a PDB file; source
    names the file in errors."""

    atoms: Atoms = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "HETATM")):
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                raise OptimisationFailed(f"unreadable coordinates in {source}: {line!r}") from None
            _add_atom(atoms, _pdb_atom_key(line), _is_hydrogen(line[76:78]), xyz, source)
    return atoms


def _read_cif_atoms(path: Path, source: str) -> Atoms:
    """{atom key: (is hydrogen, (x, y, z))} of every atom of the first model of an mmCIF file; source
    names the file in errors."""

    try:
        cif = MMCIF2Dict(str(path))
    except Exception as exc:  # Biopython raises several types on a broken file
        raise OptimisationFailed(f"unreadable {source}: {exc!r}") from None
    if "_atom_site.Cartn_x" not in cif:
        raise OptimisationFailed(f"{source} has no _atom_site")
    rows = len(cif["_atom_site.Cartn_x"])

    def column(*names: str) -> list[str]:
        for name in names:
            values = cif.get(f"_atom_site.{name}")
            if values is not None and len(values) == rows:
                return values
        return [""] * rows

    models = column("pdbx_PDB_model_num")
    atoms: Atoms = {}
    for *key, element, x, y, z, model in zip(
        column("auth_asym_id", "label_asym_id"),
        column("auth_seq_id", "label_seq_id"),
        column("pdbx_PDB_ins_code"),
        column("auth_comp_id", "label_comp_id"),
        column("auth_atom_id", "label_atom_id"),
        column("type_symbol"),
        column("Cartn_x"), column("Cartn_y"), column("Cartn_z"),
        models,
    ):
        if model != models[0]:
            break
        try:
            xyz = (float(x), float(y), float(z))
        except ValueError:
            raise OptimisationFailed(f"unreadable coordinates in {source}: {key}") from None
        _add_atom(atoms, atom_key(*key), _is_hydrogen(element), xyz, source)
    return atoms


def _key_label(key: AtomKey) -> str:
    chain, residue, ins, name, atom = key
    return f"{chain}/{name}{residue}{ins}/{atom}"


def _keys_label(keys: set[AtomKey]) -> str:
    labels = [_key_label(key) for key in sorted(keys)]
    shown = ", ".join(labels[:KEYS_SHOWN])
    return shown if len(labels) <= KEYS_SHOWN else f"{shown} and {len(labels) - KEYS_SHOWN} more"


def _check_match(ours: Atoms, theirs: Atoms) -> Coordinates:
    """Fail unless RAPHAN's output has exactly our atoms and every heavy atom where we have it;
    return the hydrogen coordinates of RAPHAN's output."""

    if len(ours) != len(theirs):
        raise OptimisationFailed(f"RAPHAN's output has {len(theirs)} atoms, the structure {len(ours)}")
    missing = ours.keys() - theirs.keys()
    if missing:
        extra = theirs.keys() - ours.keys()
        raise OptimisationFailed(f"atoms of the structure not in RAPHAN's output: {_keys_label(missing)}; "
                                 f"atoms of RAPHAN's output not in the structure: {_keys_label(extra)}")
    moved = {}
    for key, (hydrogen, xyz) in ours.items():
        if not hydrogen:
            distance = float(np.linalg.norm(np.subtract(theirs[key][1], xyz)))
            if distance > HEAVY_ATOM_TOLERANCE:
                moved[key] = distance
    if moved:
        largest = max(moved, key=moved.get)
        raise OptimisationFailed(f"RAPHAN moved {len(moved)} heavy atoms by more than {HEAVY_ATOM_TOLERANCE} A "
                                 f"(at most {moved[largest]:.3f} A, {_key_label(largest)}): {_keys_label(set(moved))}")
    return {key: xyz for key, (hydrogen, xyz) in theirs.items() if hydrogen}


def _unconverged_residues(result: Any) -> list[dict[str, Any]]:
    """The result JSON's unconverged_residues as [{"chain_id", "residue_id", "residue_name"}]."""

    residues = result.get("unconverged_residues", [])
    if not isinstance(residues, list):
        raise OptimisationFailed("unreadable result JSON: unconverged_residues is not a list")
    try:
        return [{"chain_id": str(residue["chain_id"]), "residue_id": int(residue["residue_id"]),
                 "residue_name": str(residue["residue_name"])} for residue in residues]
    except (KeyError, TypeError, ValueError) as exc:
        raise OptimisationFailed(f"unreadable result JSON: unconverged_residues: {exc!r}") from None


# --------- transplant: our file with RAPHAN's hydrogen coordinates ---------
def _hydrogen_coordinates(coordinates: Coordinates, key: AtomKey | None) -> tuple[float, float, float]:
    if key is None or key not in coordinates:
        raise OptimisationFailed(f"hydrogen {key} not found in RAPHAN's output")
    return coordinates[key]


def _transplant_pdb(lines: list[str], coordinates: Coordinates) -> None:
    """Columns 31-54 of every hydrogen atom line of the first model set from coordinates (%8.3f, as
    the file has them)."""

    for i, line in enumerate(lines):
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "HETATM")) and _is_hydrogen(line[76:78]):
            x, y, z = _hydrogen_coordinates(coordinates, _pdb_atom_key(line))
            lines[i] = f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"


def _cif_number(value: float) -> str:
    """A coordinate as biotite writes it into the workflow's mmCIF files (float32, shortest form)."""

    return str(np.array([value], dtype=np.float32).astype(str)[0])


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        return token[1:-1]
    return token


def _transplant_cif(lines: list[str], coordinates: Coordinates) -> None:
    """Cartn_x/y/z of every hydrogen row of the first model of the _atom_site loop set from
    coordinates. A shorter value is padded, and the padding after a longer one shortened (to one
    space at least), so the following columns keep their place where they can."""

    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        tags = []
        while i < len(lines) and lines[i].lstrip().startswith("_"):
            tags.append(lines[i].strip())
            i += 1
        if not tags or not tags[0].startswith("_atom_site."):
            continue
        columns = {tag[len("_atom_site."):]: n for n, tag in enumerate(tags)}
        if any(name not in columns for name in ("type_symbol", "Cartn_x", "Cartn_y", "Cartn_z")):
            raise OptimisationFailed("the structure's _atom_site has no type_symbol or coordinate column")

        def column(*names: str) -> int | None:
            return next((columns[name] for name in names if name in columns), None)

        key_columns = (column("auth_asym_id", "label_asym_id"), column("auth_seq_id", "label_seq_id"),
                       column("pdbx_PDB_ins_code"), column("auth_comp_id", "label_comp_id"),
                       column("auth_atom_id", "label_atom_id"))
        model_column = column("pdbx_PDB_model_num")
        first_model = None
        while i < len(lines):
            stripped = lines[i].strip()
            if stripped == "" or stripped.startswith(("#", "_", "loop_", "data_")):
                break
            matches = list(_CIF_TOKEN.finditer(lines[i]))
            if len(matches) != len(tags):
                raise OptimisationFailed(f"_atom_site row on line {i + 1} has {len(matches)} values, "
                                         f"the loop {len(tags)}")
            values = [_unquote(match.group()) for match in matches]
            if model_column is not None:
                first_model = first_model or values[model_column]
                if values[model_column] != first_model:
                    break
            if _is_hydrogen(values[columns["type_symbol"]]):
                key = atom_key(*(values[n] if n is not None else "" for n in key_columns))
                x, y, z = _hydrogen_coordinates(coordinates, key)
                lines[i] = _replace_cif_values(lines[i], matches, {columns["Cartn_x"]: _cif_number(x),
                                                                   columns["Cartn_y"]: _cif_number(y),
                                                                   columns["Cartn_z"]: _cif_number(z)})
            i += 1


def _replace_cif_values(line: str, matches: list[re.Match[str]], new_values: dict[int, str]) -> str:
    parts = []
    position = 0
    excess = 0  # characters the new line is longer than the old one up to here
    for n, match in enumerate(matches):
        gap = line[position:match.start()]
        if excess > 0 and n > 0:
            removed = min(excess, len(gap) - 1)  # one space stays between two values
            gap = gap[:len(gap) - removed]
            excess -= removed
        old = match.group()
        new = new_values.get(n, old)
        excess += len(new) - len(old)
        if excess < 0:
            new += " " * -excess
            excess = 0
        parts += [gap, new]
        position = match.end()
    parts.append(line[position:])
    return "".join(parts)


def _log_tail(log_path: Path) -> str:
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-LOG_TAIL_LINES:])

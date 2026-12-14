"""
Fast check of the ligand-step paths no regression input reaches.

Builds one input from ``inputs/1IRO/1IRO.pdb`` (rubredoxin, a few seconds per run) with three HETATM
residues added far from the protein and from each other, runs ``python -m hydra_workflow run`` on it
(in an empty working directory, the regression parameters) and checks:

1. ``ZI0`` (heavy atoms of its pinned CCD SDF record; the code is missing from biotite's bundled CCD):
   its bonds come from the pinned SDF (``hydride/ligand_bonds.json`` holds every SDF bond between its
   heavy atoms with the SDF order), its charges from the CCD path (source ``CCD``/``Dimorphite-DL``,
   not ``Unassigned``), and the result has the SDF's hydrogen count corrected by its formal charge
   (one H per unit of charge: an anionic O has none) with every H bonded to a ZI0 heavy atom.
2. ``XAB`` (three atoms; the code is in neither CCD, so the residue has no bond information): the run
   logs the WARNING ``Ligand XAB has no bond information``, ``ligand_bonds.json`` lists its atoms in
   ``no_hydrogens`` and the result has no hydrogens on it.
3. The ``Unassigned`` charge source: every XAB atom has it in ``main_results/charge_sources.json``, its
   charge is 0, and ``run_log.json`` has the WARNING residue event with ``assignment_tool:
   "Unassigned"``.
4. ``PLP`` (heavy atoms of biotite's CCD residue, no regression input has it): charged from the cofactor
   table (source ``Cofactor table``, total -2), with the CCD's hydrogen count corrected by its charge,
   an H on the pyridinium N1 and none on the phenolate O3.

Prints ``LIGAND PATHS PASSED`` and exits 0, or the failed checks and exits 1; exit 2 when the CCD file
is missing or ZI0/XAB are not what the test needs (in biotite's CCD, missing from the pinned SDF).
Nothing is written to the working directory.

Usage (from the repository root, environment of the workflow active)::

    python test_structures/check_ligand_paths.py [OUT]   (default OUT: a temporary directory, removed)

env: ``HYDRA_CCD_PATH`` (default ``CCD/components-pub.sdf`` in the repository root).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import biotite.structure as struc  # noqa: E402
import biotite.structure.info as structure_info  # noqa: E402
import biotite.structure.io.pdb as pdb  # noqa: E402
import biotite.structure.io.pdbx as pdbx  # noqa: E402
from rdkit import Chem  # noqa: E402

from hydra_workflow.services.ccd_records import ccd_records  # noqa: E402
from hydra_workflow.services.charge_sources import (  # noqa: E402
    CHARGE_SOURCE_LABELS,
    CCD,
    COFACTOR_TABLE,
    DIMORPHITE,
    UNASSIGNED,
)

BASE_INPUT = HERE / "inputs" / "1IRO" / "1IRO.pdb"
SDF_CODE = "ZI0"  # in the pinned SDF, not in biotite's CCD
NO_BONDS_CODE = "XAB"  # in neither
NO_BONDS_ATOMS = (("C1", "C"), ("C2", "C"), ("O3", "O"))
COFACTOR_CODE = "PLP"  # an entry of the cofactor table
RDKIT_ORDERS = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}


def hetatm(serial: int, name: str, resname: str, res_id: int, xyz, element: str) -> str:
    # one-letter elements and names of up to 3 characters (ZI0 has 14 heavy atoms, PLP 16)
    assert len(name) <= 3 and len(element) == 1, (name, element)
    return (
        f"HETATM{serial:5d}  {name:<3} {resname:>3} B{res_id:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {element:>2}"
    )


def build_input(path: Path, sdf_mol: Chem.Mol) -> None:
    """1IRO.pdb with ZI0, XAB and PLP as chain B, at least 20 A beyond the protein's box"""

    records = [
        line.rstrip("\n")
        for line in BASE_INPUT.read_text().splitlines()
        if line.startswith(("CRYST1", "ATOM", "HETATM", "TER"))
    ]
    coords = np.array([
        [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        for line in records if line.startswith(("ATOM", "HETATM"))
    ])
    corner = coords.max(axis=0)
    serial = max(int(line[6:11]) for line in records if line.startswith(("ATOM", "HETATM")))

    positions = sdf_mol.GetConformer().GetPositions()
    positions = positions - positions.mean(axis=0) + corner + 20.0
    for index, atom in enumerate(sdf_mol.GetAtoms()):
        serial += 1
        element = atom.GetSymbol().upper()
        records.append(hetatm(serial, f"{element}{index + 1}", SDF_CODE, 901, positions[index], element))

    origin = corner + np.array([40.0, 0.0, 0.0])
    for index, (name, element) in enumerate(NO_BONDS_ATOMS):
        serial += 1
        records.append(
            hetatm(serial, name, NO_BONDS_CODE, 902, origin + [1.45 * index, 0.0, 0.0], element)
        )

    plp = structure_info.residue(COFACTOR_CODE)
    plp = plp[plp.element != "H"]
    plp_coords = plp.coord - plp.coord.mean(axis=0) + corner + np.array([0.0, 40.0, 0.0])
    for name, element, xyz in zip(plp.atom_name, plp.element, plp_coords):
        serial += 1
        records.append(hetatm(serial, str(name), COFACTOR_CODE, 903, xyz, str(element)))
    records.append("END")
    path.write_text("\n".join(records) + "\n")


def main(arguments: list[str]) -> int:
    ccd_path = Path(os.environ.get("HYDRA_CCD_PATH", REPO / "CCD" / "components-pub.sdf"))
    if not ccd_path.is_file():
        print(f"CCD file not found: {ccd_path} (set HYDRA_CCD_PATH)", file=sys.stderr)
        return 2
    known = set(structure_info.all_residues())
    records = ccd_records(str(ccd_path), [SDF_CODE, NO_BONDS_CODE])
    if SDF_CODE in known or NO_BONDS_CODE in known or len(records) != 1:
        print(
            f"{SDF_CODE} must be in the pinned SDF only and {NO_BONDS_CODE} in neither CCD; "
            "pick other codes for this biotite / CCD version",
            file=sys.stderr,
        )
        return 2
    sdf_with_hs = Chem.MolFromMolBlock(records[0], removeHs=False)
    sdf_mol = Chem.RemoveHs(sdf_with_hs)
    neutral_h_count = sdf_with_hs.GetNumAtoms() - sdf_mol.GetNumAtoms()
    # SDF bonds between heavy atoms, by heavy-atom index (the order of sdf_mol and of the input names)
    raw = Chem.MolFromMolBlock(records[0], sanitize=False, removeHs=False)
    heavy_index = {
        atom.GetIdx(): index
        for index, atom in enumerate(a for a in raw.GetAtoms() if a.GetAtomicNum() > 1)
    }
    sdf_heavy_bonds = {
        frozenset((heavy_index[bond.GetBeginAtomIdx()], heavy_index[bond.GetEndAtomIdx()])):
            RDKIT_ORDERS[bond.GetBondType()]
        for bond in raw.GetBonds()
        if bond.GetBeginAtomIdx() in heavy_index and bond.GetEndAtomIdx() in heavy_index
    }

    temporary = None
    if arguments:
        out = Path(arguments[0]).resolve()
        if out.exists():
            print(f"{out} already exists, remove it or pass another OUT", file=sys.stderr)
            return 2
        out.mkdir(parents=True)
    else:
        temporary = out = Path(tempfile.mkdtemp(prefix="hydra_ligand_paths_"))

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("ok    " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    try:
        input_path = out / "ligand_paths.pdb"
        build_input(input_path, sdf_mol)
        work = out / "cwd"
        work.mkdir()
        run_dir = out / "run"
        env = {**os.environ, "HYDRA_CCD_PATH": str(ccd_path), "PYTHONPATH": str(REPO)}
        completed = subprocess.run(
            [
                sys.executable, "-m", "hydra_workflow", "run",
                "--input-protein", str(input_path),
                "--output-dir", str(run_dir),
                "--cutoff-radius", "12.0",
                "--ph", "7.0",
                "--keep-auxiliary-files",
            ],
            cwd=work, env=env, capture_output=True, text=True,
        )
        (out / "stdout.log").write_text(completed.stdout + completed.stderr)
        check(completed.returncode == 0, f"run exits 0 (got {completed.returncode}, see {out / 'stdout.log'})")
        check(not any(work.iterdir()), "nothing written to the working directory")
        if completed.returncode != 0:
            return 1

        # bonds of ZI0 from the pinned SDF, no hydrogens on XAB (ligand_bonds.json, hydride source order)
        source = pdbx.get_structure(
            pdbx.CIFFile.read(str(run_dir / "hydride" / "protein_w_hs_on_ligands.cif")), model=1
        )
        ligand_bonds = json.loads((run_dir / "hydride" / "ligand_bonds.json").read_text())
        zi0_source = np.flatnonzero(source.res_name == SDF_CODE)
        xab_source = np.flatnonzero(source.res_name == NO_BONDS_CODE)
        sdf_index = {
            int(index): int(str(source.atom_name[index])[1:]) - 1
            for index in zi0_source if source.element[index] != "H"
        }
        written = {
            frozenset((sdf_index[i], sdf_index[j])): order
            for i, j, order in ligand_bonds["bonds"]
            if i in sdf_index and j in sdf_index
        }
        check(
            written == sdf_heavy_bonds,
            f"ligand_bonds.json holds the {len(sdf_heavy_bonds)} SDF bonds of {SDF_CODE} with their orders "
            f"(got {len(written)})",
        )
        check(
            len(xab_source) == len(NO_BONDS_ATOMS)
            and sorted(ligand_bonds["no_hydrogens"]) == sorted(int(i) for i in xab_source),
            f"ligand_bonds.json lists the {len(NO_BONDS_ATOMS)} {NO_BONDS_CODE} atoms in no_hydrogens",
        )

        # the result
        result_file = pdb.PDBFile.read(str(run_dir / "main_results" / "MAIN_RESULT.pdb"))
        result = result_file.get_structure(model=1, include_bonds=True)
        charges = result_file.get_structure(model=1, extra_fields=["charge"]).charge
        sources = json.loads((run_dir / "main_results" / "charge_sources.json").read_text())
        check(
            sources["labels"] == list(CHARGE_SOURCE_LABELS) and len(sources["codes"]) == result.array_length(),
            "charge_sources.json matches the result",
        )
        codes = np.asarray(sources["codes"])

        zi0 = result.res_name == SDF_CODE
        zi0_heavy = zi0 & (result.element != "H")
        zi0_h = zi0 & (result.element == "H")
        zi0_charge = int(charges[zi0].sum())
        expected_h = neutral_h_count + zi0_charge
        check(
            int(zi0_heavy.sum()) == sdf_mol.GetNumAtoms(),
            f"{SDF_CODE} keeps its {sdf_mol.GetNumAtoms()} heavy atoms",
        )
        check(
            int(zi0_h.sum()) == expected_h,
            f"{SDF_CODE} has {expected_h} H (SDF {neutral_h_count}, charge {zi0_charge:+d}), "
            f"got {int(zi0_h.sum())}",
        )
        cell = struc.CellList(result, cell_size=2.0)
        heavy_index = set(np.flatnonzero(zi0_heavy).tolist())
        unbound = [
            int(h) for h in np.flatnonzero(zi0_h)
            if not set(int(i) for i in cell.get_atoms(result.coord[h], radius=1.2)) & heavy_index
        ]
        check(not unbound, f"every {SDF_CODE} H is within 1.2 A of a {SDF_CODE} heavy atom")
        check(
            bool(zi0_heavy.any()) and set(codes[zi0_heavy].tolist()) <= {CCD, DIMORPHITE},
            f"{SDF_CODE} charges come from the CCD / Dimorphite-DL "
            f"(sources {sorted(set(CHARGE_SOURCE_LABELS[c] for c in codes[zi0_heavy]))})",
        )

        xab = result.res_name == NO_BONDS_CODE
        check(
            int((xab & (result.element != "H")).sum()) == len(NO_BONDS_ATOMS)
            and int((xab & (result.element == "H")).sum()) == 0,
            f"{NO_BONDS_CODE} has its {len(NO_BONDS_ATOMS)} atoms and no H",
        )
        check(
            bool(xab.any()) and set(codes[xab].tolist()) == {UNASSIGNED},
            f"every {NO_BONDS_CODE} atom has the source Unassigned",
        )
        check(bool(xab.any()) and not charges[xab].any(), f"{NO_BONDS_CODE} charges are 0")

        events = json.loads((run_dir / "analysis" / "run_log.json").read_text())["events"]
        warnings = [event for event in events if event.get("level") == "WARNING"]
        check(
            any(
                event["message"].startswith(f"Ligand {NO_BONDS_CODE} has no bond information")
                and "no hydrogens added" in event["message"]
                for event in warnings
            ),
            f"WARNING: Ligand {NO_BONDS_CODE} has no bond information ... no hydrogens added",
        )
        check(
            any(
                event.get("data", {}).get("assignment_tool") == "Unassigned"
                and event.get("data", {}).get("residue_name") == NO_BONDS_CODE
                for event in warnings
            ),
            f"WARNING residue event of {NO_BONDS_CODE} with assignment_tool Unassigned",
        )
        check(
            not any(
                event.get("data", {}).get("residue_name") == SDF_CODE
                and event.get("data", {}).get("assignment_tool") == "Unassigned"
                for event in warnings
            ),
            f"{SDF_CODE} is not Unassigned",
        )

        plp = result.res_name == COFACTOR_CODE
        plp_heavy = plp & (result.element != "H")
        plp_ccd = structure_info.residue(COFACTOR_CODE)
        plp_charge = int(charges[plp].sum())
        plp_expected_h = int((plp_ccd.element == "H").sum()) + plp_charge
        check(
            set(codes[plp_heavy].tolist()) == {COFACTOR_TABLE} and plp_charge == -2,
            f"{COFACTOR_CODE} is charged from the cofactor table, total -2 (got {plp_charge:+d})",
        )
        check(
            int((plp & (result.element == "H")).sum()) == plp_expected_h,
            f"{COFACTOR_CODE} has {plp_expected_h} H, got {int((plp & (result.element == 'H')).sum())}",
        )

        def hydrogens_on(atom_name: str) -> int:
            atom = np.flatnonzero(plp & (result.atom_name == atom_name))
            if atom.size != 1:
                return -1
            near = cell.get_atoms(result.coord[atom[0]], radius=1.1)
            return int(sum(1 for i in near if result.element[i] == "H" and plp[i]))

        check(
            hydrogens_on("N1") == 1 and hydrogens_on("O3") == 0,
            f"{COFACTOR_CODE} N1 has one H, O3 none (got {hydrogens_on('N1')}, {hydrogens_on('O3')})",
        )
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)

    if failures:
        print(f"{len(failures)} check(s) FAILED")
        return 1
    print("LIGAND PATHS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

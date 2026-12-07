"""
Do biotite's bundled CCD and the pinned CCD SDF give the same bonds? (issue #23)

The ligand step takes a residue's formal charges from the pinned CCD SDF (``HYDRA_CCD_PATH``), but the
bonds of a residue biotite's bundled CCD knows come from biotite (``services/ligand_bonds.py``); only
residues missing from biotite's CCD take their bonds from the pinned SDF. This script checks that the
two molecule definitions agree for every residue code the ligand step handles in the given inputs, so
charges and bonds describe the same molecule.

For each code (residues not processed by pdb2pqr and not water, as ``GettingLigands`` extracts them)
the heavy atoms of ``biotite.structure.info.residue(code)`` are compared, in CCD order, with the heavy
atoms of the code's pinned SDF record (``sdf_bond_mol``, the molecule the ligand step reads): the
elements, the bonded pairs and the bond orders. Biotite's aromatic bonds count as their Kekulé order
(``AROMATIC_SINGLE`` 1, ``AROMATIC_DOUBLE`` 2), as the SDF file gives them.

Per code it prints one of: ``same`` (elements, topology and orders agree), ``DIFFERENT`` (with the
differences), ``biotite only``, ``SDF only`` (bonds come from the pinned SDF in the run), ``in
neither``, ``biotite: no bonds`` (a multi-atom residue biotite knows without bonds; the run takes the
SDF bonds) or ``SDF unreadable`` (the record ``sdf_bond_mol`` cannot read; biotite's bonds are used). Exit 0 and ``BOND SOURCES AGREE`` when no code is ``DIFFERENT``, else exit 1; exit 2 on
a wrong call or a missing CCD file.

Usage (from the repository root, environment of the workflow active)::

    python scripts/check_ligand_bond_sources.py [INPUT_OR_DIR ...]   (default: test_structures/inputs)

env: ``HYDRA_CCD_PATH`` (default ``CCD/components-pub.sdf`` in the repository root).
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import biotite.structure as struc  # noqa: E402
import biotite.structure.info as structure_info  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

from hydra_workflow.services.ccd_records import ccd_records, normalize_ccd_name  # noqa: E402
from hydra_workflow.services.charges_services import sdf_bond_mol  # noqa: E402
from hydra_workflow.services.ligand_bonds import biotite_knows_residue  # noqa: E402
from hydra_workflow.services.ligands_services import GettingLigands  # noqa: E402

BIOTITE_ORDERS = {
    struc.BondType.SINGLE: 1,
    struc.BondType.DOUBLE: 2,
    struc.BondType.TRIPLE: 3,
    struc.BondType.AROMATIC_SINGLE: 1,
    struc.BondType.AROMATIC_DOUBLE: 2,
    struc.BondType.AROMATIC_TRIPLE: 3,
}
RDKIT_ORDERS = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}


def input_files(arguments: list[str]) -> list[Path]:
    paths = [Path(argument) for argument in arguments] or [REPO / "test_structures" / "inputs"]
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(
                file for file in path.rglob("*") if file.suffix.lower() in (".pdb", ".cif")
            ))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(path)
    return files


def biotite_bonds(code: str) -> tuple[list[str], dict[frozenset[int], int | None]] | None:
    """Heavy-atom elements and bonds (pair -> order, None if unknown) of biotite's CCD; None when
    biotite does not know the code"""

    try:
        residue = structure_info.residue(code)
    except KeyError:
        return None
    heavy = residue[residue.element != "H"]
    bonds = {
        frozenset((int(i), int(j))): BIOTITE_ORDERS.get(struc.BondType(int(bond_type)))
        for i, j, bond_type in (heavy.bonds.as_array() if heavy.bonds is not None else [])
    }
    return [str(element).upper() for element in heavy.element], bonds


def sdf_bonds(mol: Chem.Mol) -> tuple[list[str], dict[frozenset[int], int | None]]:
    return (
        [atom.GetSymbol().upper() for atom in mol.GetAtoms()],
        {
            frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())):
                RDKIT_ORDERS.get(bond.GetBondType())
            for bond in mol.GetBonds()
        },
    )


def differences(biotite, sdf) -> list[str]:
    (biotite_elements, biotite_pairs), (sdf_elements, sdf_pairs) = biotite, sdf
    found = []
    if biotite_elements != sdf_elements:
        found.append(
            f"heavy atoms differ: biotite {len(biotite_elements)} {''.join(biotite_elements)}, "
            f"SDF {len(sdf_elements)} {''.join(sdf_elements)}"
        )
        return found
    only_biotite = sorted(tuple(sorted(pair)) for pair in biotite_pairs.keys() - sdf_pairs.keys())
    only_sdf = sorted(tuple(sorted(pair)) for pair in sdf_pairs.keys() - biotite_pairs.keys())
    if only_biotite:
        found.append(f"bonds only in biotite: {only_biotite}")
    if only_sdf:
        found.append(f"bonds only in the SDF: {only_sdf}")
    orders = sorted(
        (tuple(sorted(pair)), biotite_pairs[pair], sdf_pairs[pair])
        for pair in biotite_pairs.keys() & sdf_pairs.keys()
        if biotite_pairs[pair] != sdf_pairs[pair]
    )
    if orders:
        found.append(f"orders differ (pair, biotite, SDF): {orders}")
    return found


def main(arguments: list[str]) -> int:
    ccd_path = Path(os.environ.get("HYDRA_CCD_PATH", REPO / "CCD" / "components-pub.sdf"))
    if not ccd_path.is_file():
        print(f"CCD file not found: {ccd_path} (set HYDRA_CCD_PATH)", file=sys.stderr)
        return 2
    try:
        files = input_files(arguments)
    except FileNotFoundError as exc:
        print(f"no such input: {exc}", file=sys.stderr)
        return 2
    if not files:
        print("no .pdb or .cif inputs found", file=sys.stderr)
        return 2

    RDLogger.DisableLog("rdApp.*")
    extractor = GettingLigands()
    codes: dict[str, list[str]] = {}
    for file in files:
        for code in extractor.extract_ligands(str(file), file.suffix.lower().lstrip(".")):
            if code not in GettingLigands.WATER_NAMES:
                codes.setdefault(code, []).append(file.parent.name)

    records = {
        normalize_ccd_name(record.partition("\n")[0]): record
        for record in ccd_records(str(ccd_path), codes)
    }
    different = 0
    for code in sorted(codes):
        where = ", ".join(sorted(set(codes[code])))
        biotite = biotite_bonds(code)
        mol = sdf_bond_mol(records[code]) if code in records else None
        details: list[str] = []
        if biotite is None and code not in records:
            status = "in neither"
        elif code not in records:
            status = "biotite only"
        elif biotite is None:
            status = "SDF only"
        elif len(biotite[0]) > 1 and not biotite_knows_residue(code):
            # the run treats the code as missing from biotite and takes the SDF bonds
            status = "biotite: no bonds"
        elif mol is None:
            status = "SDF unreadable"
        else:
            details = differences(biotite, sdf_bonds(mol))
            status = "DIFFERENT" if details else "same"
            different += bool(details)
        print(f"{code:5} {status:13} {where}")
        for detail in details:
            print(f"      {detail}")

    if different:
        print(f"{different} code(s) with DIFFERENT bonds in biotite's CCD and the pinned SDF")
        return 1
    print(f"BOND SOURCES AGREE: {len(codes)} codes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

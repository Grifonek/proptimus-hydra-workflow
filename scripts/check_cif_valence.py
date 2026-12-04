"""
RDKit valence check of the CIF results of an output tree (issue #11).

Every ``<ID>/<run>_cif/main_results/*.cif`` of the tree is read with biotite (bonds from the file's
``_chem_comp_bond`` and ``_struct_conn``, formal charges from ``_atom_site.pdbx_formal_charge``),
metal coordination bonds and bonds of unknown order are dropped, and the molecule is converted with
``biotite.interface.rdkit.to_mol`` (explicit hydrogens only). ``Chem.DetectChemistryProblems`` lists
the atoms with a valence or kekulization problem; a residue fails when one of its atoms is listed.

Two readings of ``_chem_comp_bond``:

- ``aromatic flag``: as biotite reads it, ``SING``/``DOUB`` with ``pdbx_aromatic_flag`` Y are aromatic.
- ``value_order``: the aromatic flag is ignored, ``SING Y``/``DOUB Y`` are Kekulé single/double bonds;
  ``AROM`` stays aromatic.

Every failing residue is printed per reading. Gate: no His fails in either reading (exit 0, prints
``GATE PASSED``); other residues are printed but not gated. His and the residue names printed are
``label_comp_id`` (the key of ``_chem_comp_bond``). Exit 2 on a wrong call or a tree without CIF results.

Usage (from the repository root, environment of the workflow active)::

    python scripts/check_cif_valence.py test_structures/after
"""

import collections
import sys
from pathlib import Path

import numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from biotite.interface.rdkit import to_mol
from rdkit import Chem, RDLogger

HIS_NAMES = {"HIS", "HID", "HIE", "HIP"}
DROPPED_BOND_TYPES = [struc.BondType.COORDINATION, struc.BondType.ANY]
AROMATIC_TO_KEKULE = {
    struc.BondType.AROMATIC_SINGLE: struc.BondType.SINGLE,
    struc.BondType.AROMATIC_DOUBLE: struc.BondType.DOUBLE,
    struc.BondType.AROMATIC_TRIPLE: struc.BondType.TRIPLE,
}
# reading name -> value_order only (aromatic flag ignored)
READINGS = {"aromatic flag": False, "value_order": True}


def problem_atoms(atoms) -> set[int]:
    """Indices of the atoms RDKit reports in a valence or kekulization problem"""

    mol = to_mol(atoms, explicit_hydrogen=True)
    found: set[int] = set()
    for problem in Chem.DetectChemistryProblems(mol):
        if hasattr(problem, "GetAtomIdx"):
            found.add(problem.GetAtomIdx())
        if hasattr(problem, "GetAtomIndices"):
            found.update(problem.GetAtomIndices())
    return found


def check(atoms, comp_ids, value_order_only: bool) -> tuple[int, int, list[tuple[str, str]]]:
    """(His count, failing His count, (residue name, failing atoms) per failing residue)"""

    bonds = atoms.bonds.as_array()
    bonds = bonds[~np.isin(bonds[:, 2], DROPPED_BOND_TYPES)]
    if value_order_only:
        for aromatic, kekule in AROMATIC_TO_KEKULE.items():
            bonds[bonds[:, 2] == aromatic, 2] = kekule
    atoms = atoms.copy()
    atoms.bonds = struc.BondList(atoms.array_length(), bonds)

    starts = struc.get_residue_starts(atoms)
    failing: dict[int, list[str]] = {}
    for index in problem_atoms(atoms):
        residue = int(np.searchsorted(starts, index, side="right") - 1)
        failing.setdefault(residue, []).append(
            f"{atoms.atom_name[index]}{int(atoms.charge[index]):+d}"
        )
    his = [r for r, start in enumerate(starts) if comp_ids[start] in HIS_NAMES]
    failing_his = sum(r in failing for r in his)
    residues = [
        (str(comp_ids[starts[r]]), " ".join(sorted(names)))
        for r, names in sorted(failing.items())
    ]
    return len(his), failing_his, residues


def main(root: Path) -> int:
    RDLogger.DisableLog("rdApp.*")
    paths = sorted(root.glob("*/*_cif/main_results/*.cif"))
    if not paths:
        print(f"no CIF results under {root}")
        return 2
    totals = {reading: [0, 0] for reading in READINGS}
    failing_residues = {reading: collections.Counter() for reading in READINGS}
    print("run\tHis\t" + "\t".join(f"His failing ({r})\tresidues failing ({r})" for r in READINGS))
    for path in paths:
        block = pdbx.CIFFile.read(path).block
        atoms = pdbx.get_structure(
            block, model=1, include_bonds=True, extra_fields=["charge"], use_author_fields=True,
        )
        # residue names as _chem_comp_bond keys them (the result has one model, no altlocs)
        comp_ids = block["atom_site"]["label_comp_id"].as_array(str)
        if len(comp_ids) != atoms.array_length():
            print(f"{path}: atom_site rows do not match model 1, skipped")
            return 2
        row = [str(path.relative_to(root).parents[1])]
        for reading, value_order_only in READINGS.items():
            his, failing_his, residues = check(atoms, comp_ids, value_order_only)
            totals[reading][0] += his
            totals[reading][1] += failing_his
            failing_residues[reading].update(residues)
            if len(row) == 1:
                row.append(str(his))
            row += [str(failing_his), str(len(residues))]
        print("\t".join(row))

    passed = True
    for reading in READINGS:
        his, failing_his = totals[reading]
        print(f"\n== reading: {reading}: His {his}, His failing {failing_his}")
        for (name, atom_names), count in failing_residues[reading].most_common():
            print(f"  {count}x {name} {atom_names}")
        passed &= failing_his == 0
    print("\nGATE PASSED" if passed else "\nGATE FAILED: His with a valence problem")
    return 0 if passed else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1])))

"""
Checks of the metal-site rules on an output tree of ``test_structures/run_workflow.sh`` (issue #13).

For every ``<ID>/<run>/`` of the tree with ``formal_charges/metal_sites.json``, the source structure
of the final Hydride step (``hydride/protein_w_hs_on_ligands.*``, flips of rule P10 already applied)
is read as the metal step reads it (heavy atoms, bonds, input occupancy of the metals, crystal symmetry
of rule D7), and:

1. P10 sensitivity (mmCIF runs of X-ray structures, one run per structure): each His bound to a
   d/p-block metal through ND1 or NE2 and each Asn/Gln bound through OD1/OE1 (accepted contacts,
   rules D1-D6) is flipped by 180 deg on its own (the atom pairs of P10 exchange positions), the
   rules are applied, and the site counts as restored when P10 flips exactly that residue back to the
   original positions. Prints the recall per residue type and every site that is not restored. Gate:
   every site of 1ALK is restored.
2. Idempotence: the rules applied to their own result (charges and coordinates) change no charge and
   flip nothing. Starting charges: ``formal_charges/formal_charges.npy``. Gate: no run changes.
3. Audit: the charge of the last rule application per atom in ``metal_sites.json`` equals
   ``formal_charges.npy`` at its ``atom_index``. Gate: no mismatch.

Exit 0 and ``ALL GATES PASSED`` when every gate passes, 1 when one fails, 2 on a wrong call or a tree
without metal runs.

Usage (from the repository root, environment of the workflow active)::

    python scripts/check_metal_rules.py test_structures/after
"""

import collections
import json
import os
import sys
from pathlib import Path

import numpy as np
import biotite.structure.io as strucio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydra_workflow.services.metal_protonation import (  # noqa: E402
    assign_metal_site_charges,
    find_metal_contacts,
)
from hydra_workflow.services.metal_protonation.core import HYDROGEN_ELEMENTS  # noqa: E402
from hydra_workflow.services.metal_protonation.data import METAL_CLASS, MetalClass  # noqa: E402
from hydra_workflow.services.metal_services import (  # noqa: E402
    METAL_SITES_FILENAME,
    _Identity,
    crystal_symmetry,
    load_short_to_original,
)

PINNED_P10_STRUCTURE = "1ALK"
# residue -> (coordinating atoms, atom pairs exchanged by P10), core._FLIP_DEFS
FLIP_PAIRS = {
    "HIS": (("ND1", "NE2"), (("ND1", "CD2"), ("NE2", "CE1"))),
    "ASN": (("OD1",), (("OD1", "ND2"),)),
    "GLN": (("OE1",), (("OE1", "NE2"),)),
}


class Run:
    def __init__(self, run_dir: Path) -> None:
        self.dir = run_dir
        self.name = f"{run_dir.parent.name}/{run_dir.name}"
        self.audit = json.loads((run_dir / "formal_charges" / METAL_SITES_FILENAME).read_text())
        self.charges = np.load(run_dir / "formal_charges" / "formal_charges.npy")
        source = next((run_dir / "hydride").glob("protein_w_hs_on_ligands.*"))
        atoms = strucio.load_structure(
            str(source), model=1, include_bonds=True, extra_fields=["atom_id", "b_factor", "occupancy"]
        )
        elements = np.char.upper(atoms.element.astype(str))
        self.heavy_indices = np.flatnonzero(~np.isin(elements, HYDROGEN_ELEMENTS))
        self.heavy = atoms[self.heavy_indices]
        identity = _Identity(
            self.heavy, load_short_to_original(run_dir / "hydride" / "chain_id_map.json"), run_dir
        )
        self.label = identity.label
        self.occupancy = identity.metal_occupancy(run_dir)
        self.symmetry = crystal_symmetry(run_dir)
        self.heavy_charges = np.rint(self.charges[self.heavy_indices]).astype(int)
        # radical centres of hetero residues from the pinned CCD, as in the run (rule L11)
        self.ccd_path = os.environ.get("HYDRA_CCD_PATH")
        # pH of the run, as metal_sites.json records it
        self.ph = float(self.audit["pH"])

    def apply(self, atoms, charges):
        return assign_metal_site_charges(
            atoms, charges, self.ph, apply_flips=True, label=self.label, occupancy=self.occupancy,
            symmetry=self.symmetry, ccd_path=self.ccd_path,
        )


def p10_sites(run: Run):
    """(residue start, residue name) of each His/Asn/Gln site P10 could restore"""

    atoms = run.heavy
    elements = np.char.upper(atoms.element.astype(str))
    pairs = find_metal_contacts(atoms, run.heavy_charges, run.occupancy, ccd_path=run.ccd_path)
    sites = {}
    for metal, donor in pairs:
        res_name = str(atoms.res_name[donor])
        if res_name not in FLIP_PAIRS or atoms.hetero[donor]:
            continue
        if str(atoms.atom_name[donor]) not in FLIP_PAIRS[res_name][0]:
            continue
        if res_name == "HIS" and METAL_CLASS[str(elements[metal])] != MetalClass.DP_BLOCK:
            continue  # P10 flips His only at d/p-block ions
        same = (atoms.chain_id == atoms.chain_id[donor]) & (atoms.res_id == atoms.res_id[donor]) & (
            atoms.ins_code == atoms.ins_code[donor]
        )
        sites[int(np.flatnonzero(same)[0])] = res_name
    return sorted(sites.items())


def check_p10(run: Run) -> tuple[collections.Counter, collections.Counter, list[str]]:
    total, restored, missed = collections.Counter(), collections.Counter(), []
    atoms = run.heavy
    for start, res_name in p10_sites(run):
        names = {}
        i = start
        while i < atoms.array_length() and atoms.res_id[i] == atoms.res_id[start] and (
            atoms.chain_id[i] == atoms.chain_id[start]
        ):
            names[str(atoms.atom_name[i])] = i
            i += 1
        swap = [(names[a], names[b]) for a, b in FLIP_PAIRS[res_name][1] if a in names and b in names]
        if len(swap) != len(FLIP_PAIRS[res_name][1]):
            continue
        perturbed = atoms.copy()
        for a, b in swap:
            perturbed.coord[[a, b]] = perturbed.coord[[b, a]]
        result = run.apply(perturbed, run.heavy_charges)
        moved = [i for i in np.flatnonzero(np.any(result.coord != atoms.coord, axis=1))]
        flipped = [f.residue_start for f in result.flips]
        total[res_name] += 1
        if flipped == [start] and not moved:
            restored[res_name] += 1
        else:
            missed.append(
                f"{run.name}: {run.label(start).rsplit('/', 1)[0]} not restored "
                f"(flips {[run.label(s).rsplit('/', 1)[0] for s in flipped]}, {len(moved)} atoms off)"
            )
    return total, restored, missed


def check_idempotence(run: Run) -> list[str]:
    first = run.apply(run.heavy, run.heavy_charges)
    atoms = run.heavy.copy()
    atoms.coord = first.coord
    second = run.apply(atoms, first.charges)
    problems = [
        f"{run.name}: {run.label(int(i))} {first.charges[i]} -> {second.charges[i]} in the second pass"
        for i in np.flatnonzero(second.charges != first.charges)
    ]
    problems += [
        f"{run.name}: {run.label(f.residue_start).rsplit('/', 1)[0]} flipped in the second pass"
        for f in second.flips
    ]
    return problems


def check_audit(run: Run) -> tuple[int, list[str]]:
    last = {}
    for application in run.audit["applications"]:
        last[application["atom_index"]] = application
    problems = [
        f"{run.name}: {a['atom']} ({a['rule']}) metal_sites.json {a['new_charge']}, "
        f"formal_charges.npy {int(round(run.charges[index]))}"
        for index, a in sorted(last.items())
        if int(round(run.charges[index])) != a["new_charge"]
    ]
    return len(last), problems


def main() -> int:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    tree = Path(sys.argv[1])
    run_dirs = sorted(p.parents[1] for p in tree.glob(f"*/*/formal_charges/{METAL_SITES_FILENAME}"))
    if not run_dirs:
        print(f"no runs with {METAL_SITES_FILENAME} in {tree}", file=sys.stderr)
        return 2

    total, restored, missed, pinned_missed = collections.Counter(), collections.Counter(), [], []
    idempotence, audit, audit_atoms = [], [], 0
    for run_dir in run_dirs:
        run = Run(run_dir)
        if run_dir.name.endswith("_cif") and not run.audit["neutron_structure"]:
            t, r, m = check_p10(run)
            total += t
            restored += r
            missed += m
            if run_dir.parent.name.upper() == PINNED_P10_STRUCTURE and (sum(t.values()) == 0 or m):
                pinned_missed.append(run.name)
        idempotence += check_idempotence(run)
        n, problems = check_audit(run)
        audit_atoms += n
        audit += problems

    print(f"1. P10 sensitivity ({PINNED_P10_STRUCTURE} gated):")
    for res_name in FLIP_PAIRS:
        if total[res_name]:
            print(f"   {res_name}: {restored[res_name]}/{total[res_name]} flipped sites restored")
    for line in missed:
        print(f"   {line}")
    print(f"2. Idempotence: {len(run_dirs)} runs, {len(idempotence)} changes in the second pass")
    for line in idempotence:
        print(f"   {line}")
    print(f"3. Audit: {audit_atoms} atoms with a rule application, {len(audit)} mismatches")
    for line in audit:
        print(f"   {line}")

    gates = {
        f"P10 ({PINNED_P10_STRUCTURE})": not pinned_missed and total["HIS"] > 0,
        "idempotence": not idempotence,
        "audit": not audit,
    }
    failed = [name for name, ok in gates.items() if not ok]
    print("ALL GATES PASSED" if not failed else "FAILED: " + ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

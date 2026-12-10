"""
Whole-pipeline benchmark on the 21 neutron structures of the metal-site validation.

Every protonatable group of the deposited neutron models (all residues, not only
metal sites) is compared with the CIF result of the workflow and with a naive
baseline:

* groups: His (ring N), Asp/Glu (carboxylate O), Lys (NZ), Cys (SG, not in a
  disulfide), Tyr (OH), Arg (NE, NH1, NH2), N-terminus (N of label_seq_id 1) and
  C-terminus (O, OXT of the last residue of the entity sequence);
* observed: the H/D positions of the deposited model with the clustering,
  occupancy threshold and ambiguity exclusion of validation.observed_hydrogens
  (residues without any H/D and ambiguous occupancies excluded). His counts by
  which ring N carry H/D; every other group by its number of H/D. A group with no
  H/D at all is an uninformative zero (deprotonated or not modelled), except His,
  which is informative when one ring N carries H/D; main numbers use the
  informative groups, a second set includes the zeros;
* predicted: the hydrogen count of the result;
* naive baseline: His HIE; Asp/Glu deprotonated; Lys, Arg and N-terminus charged;
  C-terminus COO-; Cys and Tyr neutral;
* split: groups with a titratable heavy atom within 3.0 A of a metal vs farther.

Two settings: A, the regression tree at pH 7.0 (``--with``); B, the tree at each
entry's crystal growth pH (``--crystal``, run_validation_trees.sh crystal-ph;
``_exptl_crystal_grow.pH`` of the deposited file, no pD correction, 7.0 where
none is recorded). Accuracies and HYDRA - naive differences with the cluster
bootstrap over the 21 entries of validation.py. Results: ``generated/pipeline.json``.

Usage (from the repository root, environment of the workflow active)::

    python docs/metal_rules/pipeline_benchmark.py --with test_structures/after --crystal CRYSTAL_TREE
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import Counter

import numpy as np
import biotite.structure.io.pdbx as pdbx

from validation import (
    AMBIGUOUS,
    GEN,
    METAL_CLASS_ELEMENTS,
    NEUTRON,
    N_BOOT,
    SEED,
    crystal_ph,
    load_run,
    observed_hydrogens,
    paired,
    read_neutron,
)

NEAR_METAL = 3.0  # A
DEFAULT_PH = 7.0
GROUPS = ("His", "Asp/Glu", "Lys", "Cys", "Tyr", "Arg", "N-terminus", "C-terminus")
SIDE_CHAINS = {
    "HIS": ("His", ("ND1", "NE2")),
    "ASP": ("Asp/Glu", ("OD1", "OD2")),
    "GLU": ("Asp/Glu", ("OE1", "OE2")),
    "LYS": ("Lys", ("NZ",)),
    "CYS": ("Cys", ("SG",)),
    "TYR": ("Tyr", ("OH",)),
    "ARG": ("Arg", ("NE", "NH1", "NH2")),
}
#: Naive state: hydrogens per group (His: H on (ND1, NE2)).
NAIVE = {"His": (False, True), "Asp/Glu": 0, "Lys": 3, "Cys": 1, "Tyr": 1, "Arg": 5,
         "N-terminus": 3, "C-terminus": 0}
SETTINGS = {"A": "pH 7.0", "B": "crystal pH"}


def residues(deposited):
    """(chain, res_name, number, ins, label_seq_id, entity) per residue of model 1"""
    seen = {}
    for i in range(deposited.array_length()):
        key = (str(deposited.chain_id[i]), str(deposited.res_name[i]), int(deposited.res_id[i]),
               str(deposited.ins_code[i]).strip())
        if key not in seen:
            seq = str(deposited.label_seq_id[i])
            seen[key] = (*key, int(seq) if seq.isdigit() else None, str(deposited.label_entity_id[i]))
    return list(seen.values())


def groups_of(deposited, block):
    """(group, residue label, atom names) of every protonatable group"""
    length = {}
    if "entity_poly_seq" in block:
        seq = block["entity_poly_seq"]
        for entity, num in zip(seq["entity_id"].as_array(str), seq["num"].as_array(int)):
            length[entity] = max(length.get(entity, 0), int(num))
    sg = deposited[(deposited.res_name == "CYS") & (deposited.atom_name == "SG")]
    found = []
    for chain, res_name, number, ins, seq_id, entity in residues(deposited):
        label = f"{chain}/{res_name} {number}{ins}"
        if res_name in SIDE_CHAINS:
            group, atoms = SIDE_CHAINS[res_name]
            if res_name == "CYS":
                own = sg[(sg.chain_id == chain) & (sg.res_id == number)]
                if len(own) and np.any((np.linalg.norm(sg.coord - own.coord[0], axis=1) < 2.5)
                                       & ~((sg.chain_id == chain) & (sg.res_id == number))):
                    continue  # disulfide
            found.append((group, label, atoms))
        if seq_id is None or entity not in length:
            continue
        if seq_id == 1:
            found.append(("N-terminus", label, ("N",)))
        if seq_id == length[entity]:
            found.append(("C-terminus", label, ("O", "OXT")))
    return found


def state(group, counts):
    if group == "His":
        return (counts[0] > 0, counts[1] > 0)
    return sum(counts)


def naive_state(group, label):
    if group == "N-terminus" and label.split("/")[1].startswith("PRO "):
        return 2
    return NAIVE[group]


def benchmark_entry(pdb_id, results):
    """Scored groups of one entry: dict per group with the state per setting"""
    cif = read_neutron(pdb_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deposited = pdbx.get_structure(cif, model=1, altloc="all",
                                       extra_fields=["occupancy", "label_seq_id",
                                                     "label_entity_id"])
    reference = results["A"]
    metal = np.isin(np.char.upper(reference.atoms.element.astype(str)), METAL_CLASS_ELEMENTS)
    metal_coord = reference.atoms.coord[metal]
    scored, skipped = [], Counter()
    for group, residue, atoms in groups_of(deposited, cif.block):
        observed, occupancies = [], []
        for atom in atoms:
            n, occ = observed_hydrogens(deposited, f"{residue}/{atom}")
            observed.append(n)
            occupancies += occ
        present = [o for o in observed if o is not None]
        if not present:
            skipped["residue without H/D"] += 1
            continue
        if any(AMBIGUOUS[0] < o < AMBIGUOUS[1] for o in occupancies):
            skipped["ambiguous"] += 1
            continue
        observed = [o or 0 for o in observed]
        predicted = {}
        for setting, result in results.items():
            counts = [result.count(f"{residue}/{atom}") for atom in atoms]
            if group != "C-terminus" and None in counts:
                break
            predicted[setting] = state(group, [c or 0 for c in counts])
        if len(predicted) != len(results):
            skipped["group missing in a result"] += 1
            continue
        heavy = [reference.index.get(f"{residue}/{atom}") for atom in atoms]
        heavy = [h for h in heavy if h is not None]
        near = bool(len(metal_coord) and heavy and np.min(np.linalg.norm(
            reference.atoms.coord[heavy][:, None, :] - metal_coord[None, :, :], axis=2)) <= NEAR_METAL)
        obs = state(group, observed)
        scored.append({
            "group": group, "residue": residue, "near_metal": near,
            "observed": obs, "informative": any(observed),
            "predicted": predicted, "naive": naive_state(group, residue),
        })
    return scored, skipped


def summarise(items_by_entry, setting, informative_only):
    pdbs = list(items_by_entry)

    def items(select):
        return [{"pdb": p, "a": g["predicted"][setting] == g["observed"],
                 "b": g["naive"] == g["observed"]}
                for p, groups in items_by_entry.items() for g in groups
                if (g["informative"] or not informative_only) and select(g)]

    out = {"total": paired(items(lambda g: True), pdbs),
           "near": paired(items(lambda g: g["near_metal"]), pdbs),
           "far": paired(items(lambda g: not g["near_metal"]), pdbs),
           "groups": {}}
    for group in GROUPS:
        out["groups"][group] = {
            "all": paired(items(lambda g, group=group: g["group"] == group), pdbs),
            "near": paired(items(lambda g, group=group: g["group"] == group and g["near_metal"]), pdbs),
            "far": paired(items(lambda g, group=group: g["group"] == group and not g["near_metal"]),
                          pdbs),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--with", dest="with_tree", required=True,
                        help="output tree of run_workflow.sh (pH 7.0)")
    parser.add_argument("--crystal", dest="crystal_tree", required=True,
                        help="output tree of run_validation_trees.sh crystal-ph")
    args = parser.parse_args()
    trees = {"A": args.with_tree, "B": args.crystal_tree}

    items_by_entry, ph, skipped = {}, {}, Counter()
    for pdb_id in NEUTRON:
        value = crystal_ph(pdb_id)
        ph[pdb_id] = {"pH": DEFAULT_PH if value is None else value, "recorded": value is not None}
        results = {s: load_run(tree, pdb_id)[1] for s, tree in trees.items()}
        items_by_entry[pdb_id], entry_skipped = benchmark_entry(pdb_id, results)
        skipped.update(entry_skipped)
        groups = items_by_entry[pdb_id]
        print(f"{pdb_id} (pH {ph[pdb_id]['pH']}): {len(groups)} groups, "
              f"{sum(g['informative'] for g in groups)} informative", flush=True)

    out = {
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "neutron entry",
                      "entries": len(items_by_entry), "interval": "95 % percentile"},
        "near_metal": NEAR_METAL, "settings": SETTINGS, "ph": ph,
        "skipped": dict(skipped),
        "counts": {group: {kind: sum(g["group"] == group and g["informative"] == (kind == "informative")
                                     for groups in items_by_entry.values() for g in groups)
                           for kind in ("informative", "uninformative")} for group in GROUPS},
        "informative": {s: summarise(items_by_entry, s, True) for s in trees},
        "with_uninformative": {s: summarise(items_by_entry, s, False) for s in trees},
        "groups": items_by_entry,
    }
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "pipeline.json").write_text(json.dumps(out, indent=1))
    for s in trees:
        t = out["informative"][s]["total"]
        print(SETTINGS[s], {k: t.get(k) for k in ("n", "acc_with", "acc_without", "diff")},
              t.get("bootstrap"))


if __name__ == "__main__":
    main()

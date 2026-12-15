"""Formal charges of nucleotide phosphates.

A nucleotide is a residue with a standard nucleotide name or a DNA/RNA link type in the
CCD (biotite's bundled CCD; the pinned SDF file has no types), so modified nucleotides
(5MC, PSU, OMG, ...) are covered, if its CCD phosphate is the standard one (P=OP1, P-OP2,
P-O5', P-OP3; not e.g. the phosphorothioates PST, AS, SSU). Its phosphate is charged by
nucleic_acid_phosphate_charges: a phosphodiester -1, a 5'-terminal phosphate monoester
-1 or -2 by pH. Each residue is charged by the step that handles its P atom: nucleotides
in pdb2pqr's residue set by the protein step (MoleculeKit gives them no charges), the
others (modified ones, DU, DI, I) by the ligand step, where the rule replaces the CCD /
Dimorphite-DL charges of the phosphate group.
"""

from functools import lru_cache
from typing import Any

import biotite.structure.info as structure_info
import numpy as np

from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger


# standard nucleotides, charged by the phosphate rule also without a CCD link type
NUCLEOTIDE_RESIDUE_NAMES = frozenset({"DA", "DC", "DG", "DT", "DU", "A", "C", "G", "U", "DI", "I"})
# pKa2 of a 5'-terminal phosphate monoester: dianion at pH >= this value
PHOSPHATE_MONOESTER_PKA2 = 6.5
# largest P - O3'(previous residue) distance of a phosphodiester link (Å)
MAX_PHOSPHODIESTER_LINK_DISTANCE = 2.0
# atoms of a nucleotide's phosphate group (CCD names); the rule sets all their charges
PHOSPHATE_GROUP_ATOM_NAMES = ("P", "OP1", "OP2", "OP3")


# bond orders of P in the CCD phosphate the rule charges (OP3, if present, single)
STANDARD_PHOSPHATE_BOND_ORDERS = {"OP1": 2, "OP2": 1, "O5'": 1}


@lru_cache(maxsize=None)
def is_nucleotide(residue_name: str) -> bool:
    """A standard nucleotide name, or a DNA/RNA link type in the CCD ('DNA LINKING',
    'RNA LINKING', 'L-DNA LINKING', 'RNA OH 3 PRIME TERMINUS', ...), whose CCD
    phosphate is the standard one (STANDARD_PHOSPHATE_BOND_ORDERS, OP3 single)."""

    name = str(residue_name).strip().upper()
    link_type = str(structure_info.link_type(name) or "").upper()
    if name not in NUCLEOTIDE_RESIDUE_NAMES and "DNA" not in link_type and "RNA" not in link_type:
        return False
    component = structure_info.residue(name)
    index = {str(atom_name): i for i, atom_name in enumerate(component.atom_name)}
    if "P" not in index:
        return False
    bonded, bond_types = component.bonds.get_bonds(index["P"])
    p_bond_orders = {
        str(component.atom_name[atom]): int(bond_type)
        for atom, bond_type in zip(bonded, bond_types)
    }
    expected = dict(STANDARD_PHOSPHATE_BOND_ORDERS)
    if "OP3" in index:
        expected["OP3"] = 1
    return all(p_bond_orders.get(atom_name) == order for atom_name, order in expected.items())


def _residues(
    chain_ids: Any,
    residue_ids: Any,
    residue_names: Any,
    atom_names: Any,
) -> list[tuple[tuple[str, int], str, dict[str, int]]]:
    """Residues in atom order: ((chain, residue id), residue name, {atom name: index})."""

    residues: list[tuple[tuple[str, int], str, dict[str, int]]] = []
    for index, (chain_id, residue_id, residue_name, atom_name) in enumerate(
        zip(chain_ids, residue_ids, residue_names, atom_names)
    ):
        key = (str(chain_id).strip(), int(residue_id))
        if not residues or residues[-1][0] != key:
            residues.append((key, str(residue_name).strip().upper(), {}))
        residues[-1][2].setdefault(str(atom_name).strip().upper(), index)
    return residues


def nucleic_acid_phosphate_charges(
    chain_ids: Any,
    residue_ids: Any,
    residue_names: Any,
    atom_names: Any,
    coords: np.ndarray,
    ligand_mask: np.ndarray,
    pH: float,
    ligand_step: bool = False,
) -> dict[int, tuple[int, str]]:
    """
    Formal charges of nucleotide phosphates of the source structure (original atom
    names), independent of MoleculeKit. Returns {atom index: (formal charge, rule)}.

    Phosphodiester (P, OP1, OP2, O5', P linked to the O3' of the previous residue of
    the chain; an OP3 there stays neutral, with a warning): OP2 -1. 5'-terminal
    phosphate (not linked, OP3 present): OP2 -1 and OP3 -1 at
    pH >= PHOSPHATE_MONOESTER_PKA2. The CCD has P=OP1, so OP2/OP3 carry the charge.
    Only residues whose P is ligand-masked (ligand_step) or not (protein step) are
    charged, so each residue is charged, and warned about, by one step.
    """

    charges: dict[int, tuple[int, str]] = {}
    previous_by_chain: dict[str, dict[str, int]] = {}
    for (chain_id, residue_id), residue_name, atoms in _residues(
        chain_ids, residue_ids, residue_names, atom_names
    ):
        previous = previous_by_chain.get(chain_id)
        previous_by_chain[chain_id] = atoms
        if (
            not {"P", "OP1", "OP2", "O5'"} <= atoms.keys()
            or bool(ligand_mask[atoms["P"]]) != ligand_step
            or not is_nucleotide(residue_name)
        ):
            continue

        # the previous residue may be any residue, e.g. a modified nucleotide
        o3_index = previous.get("O3'") if previous else None
        linked = o3_index is not None and float(
            np.linalg.norm(coords[atoms["P"]] - coords[o3_index])
        ) <= MAX_PHOSPHODIESTER_LINK_DISTANCE
        if linked:
            if "OP3" in atoms:
                # e.g. a leaving atom PDBFixer added on top of the O3' (1D40 DU)
                logger.add_warning(
                    "Phosphate linked to the O3' of the previous residue has an OP3; "
                    "charged as a phosphodiester, OP3 left neutral",
                    residue_name=residue_name,
                    chain_id=chain_id,
                    residue_id=residue_id,
                    code=EventCode.NUCLEOTIDE_PHOSPHATE_LEFT_NEUTRAL,
                )
            charged = [("OP2", -1)]
            rule = "phosphodiester"
        elif "OP3" in atoms:
            charged = [("OP2", -1)]
            if pH >= PHOSPHATE_MONOESTER_PKA2:
                charged.append(("OP3", -1))
            rule = "phosphate_5prime"
        else:
            logger.add_warning(
                "Phosphate without OP3 is not linked to the O3' of the previous residue; left neutral",
                residue_name=residue_name,
                chain_id=chain_id,
                residue_id=residue_id,
                code=EventCode.NUCLEOTIDE_PHOSPHATE_LEFT_NEUTRAL,
            )
            continue

        for atom_name, charge in charged:
            index = atoms[atom_name]
            if bool(ligand_mask[index]) == ligand_step:
                charges[index] = (charge, rule)

    return charges


def phosphate_group_atoms(
    chain_ids: Any,
    residue_ids: Any,
    residue_names: Any,
    atom_names: Any,
    charged_indices: Any,
) -> np.ndarray:
    """Indices of the phosphate group atoms (PHOSPHATE_GROUP_ATOM_NAMES) of the residues
    that hold one of charged_indices, the atoms nucleic_acid_phosphate_charges charged."""

    charged = {int(index) for index in charged_indices}
    group: list[int] = []
    for _, _, atoms in _residues(chain_ids, residue_ids, residue_names, atom_names):
        if charged.isdisjoint(atoms.values()):
            continue
        group.extend(atoms[name] for name in PHOSPHATE_GROUP_ATOM_NAMES if name in atoms)
    return np.asarray(sorted(group), dtype=int)

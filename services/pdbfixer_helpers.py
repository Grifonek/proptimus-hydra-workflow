"""Helpers around PDBFixer: mmCIF input preparation, chain ID restoration and
C-terminal OXT geometry.

Typical mmCIF use:

    write_first_model_cif(source_path, prepared_path)
    fixer = PDBFixer(filename=prepared_path)
    restore_author_chain_ids(fixer.topology, prepared_path)
    ...
    fixer.findMissingAtoms()
    drop_oxt_of_linked_residues(fixer)
    added_oxt = residues_with_missing_oxt(fixer)
    fixer.addMissingAtoms()
    fix_added_oxt_geometry(fixer, added_oxt)
"""

from typing import Any

import numpy as np
from biotite.structure.io import pdbx as biotite_mmCIF
from openmm import Vec3, unit


def write_first_model_cif(source_path: str, prepared_path: str) -> None:
    """Write a copy of an mmCIF file that keeps only the 1st model in atom_site.

    All columns and categories are preserved. Round-tripping via
    load_structure/save_structure must not be used here: biotite rewrites
    label_asym_id from the author chain ID, so the protein, ligands and waters
    end up in a single chain for OpenMM. PDBFixer then sees e.g. HOH as the last
    residue of the chain and does not add OXT.
    """

    cif = biotite_mmCIF.CIFFile.read(str(source_path))
    block = cif.block
    atom_site = block["atom_site"]
    if "pdbx_PDB_model_num" in atom_site:
        models = atom_site["pdbx_PDB_model_num"].as_array(str)
        mask = models == models[0]
        if not mask.all():
            block["atom_site"] = biotite_mmCIF.CIFCategory({
                name: biotite_mmCIF.CIFColumn(
                    biotite_mmCIF.CIFData(column.data.array[mask]),
                    None if column.mask is None
                    else biotite_mmCIF.CIFData(column.mask.array[mask]),
                )
                for name, column in atom_site.items()
            })
    cif.write(str(prepared_path))


def restore_author_chain_ids(topology: Any, cif_path: str) -> None:
    """Set the ID of every OpenMM chain read from ``cif_path`` to its author chain ID.

    OpenMM starts a new chain whenever auth_asym_id or label_asym_id changes, but
    uses label_asym_id as the chain ID when it has more distinct values. Written
    back with keepIds=True, the result would then carry label chain IDs as author
    chain IDs. The chain groups are rebuilt here in the same way OpenMM builds
    them, so the n-th group belongs to the n-th OpenMM chain. Several OpenMM
    chains (protein, ligands, waters) may end up with the same author ID.
    """

    atom_site = biotite_mmCIF.CIFFile.read(str(cif_path)).block["atom_site"]
    if "auth_asym_id" not in atom_site or "label_asym_id" not in atom_site:
        return

    auth_ids = atom_site["auth_asym_id"].as_array(str)
    label_ids = atom_site["label_asym_id"].as_array(str)
    if "pdbx_PDB_model_num" in atom_site:
        models = atom_site["pdbx_PDB_model_num"].as_array(str)
        mask = models == models[0]
        auth_ids, label_ids = auth_ids[mask], label_ids[mask]

    group_auth_ids = []
    last = None
    for key in zip(auth_ids, label_ids):
        if key != last:
            group_auth_ids.append(key[0])
            last = key

    chains = list(topology.chains())
    if len(chains) != len(group_auth_ids):
        raise ValueError(
            f"Cannot restore author chain IDs: OpenMM read {len(chains)} chains, "
            f"atom_site of {cif_path} defines {len(group_auth_ids)}"
        )
    for chain, auth_id in zip(chains, group_auth_ids):
        chain.id = auth_id


def drop_oxt_of_linked_residues(fixer: Any, cutoff_nm: float = 0.2) -> list[Any]:
    """Remove OXT from fixer.missingTerminals for residues whose C atom is
    covalently linked to another residue. Call after findMissingAtoms().

    PDBFixer treats an amino acid as a C-terminus when the next residue is not a
    standard amino acid (e.g. 2JT9 LEU6 bonded to ACA7, or an NH2 cap) and adds an
    OXT that overlaps the linked atom. A heavy atom of another residue within
    ``cutoff_nm`` of C means such a link. Returns the residues left without OXT.
    """

    positions = np.array(fixer.positions.value_in_unit(unit.nanometer))
    heavy = np.array([
        atom.element is not None and atom.element.symbol != "H"
        for atom in fixer.topology.atoms()
    ])

    linked = []
    for residue, terminals in list(fixer.missingTerminals.items()):
        if "OXT" not in terminals:
            continue
        carbon = next((atom for atom in residue.atoms() if atom.name == "C"), None)
        if carbon is None:
            continue
        distances = np.linalg.norm(positions - positions[carbon.index], axis=1)
        distances[~heavy] = np.inf
        distances[[atom.index for atom in residue.atoms()]] = np.inf
        if distances.min() >= cutoff_nm:
            continue
        remaining = [name for name in terminals if name != "OXT"]
        if remaining:
            fixer.missingTerminals[residue] = remaining
        else:
            del fixer.missingTerminals[residue]
        linked.append(residue)
    return linked


def residues_with_missing_oxt(fixer: Any) -> set[int]:
    """Indices of the residues PDBFixer will add OXT to. Call after
    findMissingAtoms() and before addMissingAtoms(); the indices stay valid
    afterwards as long as no residues are added (missingResidues is empty)."""

    return {
        residue.index
        for residue, atoms in fixer.missingTerminals.items()
        if "OXT" in atoms
    }


def fix_added_oxt_geometry(fixer: Any, residue_indices: set[int]) -> list[Any]:
    """Re-place the OXT atoms PDBFixer added to the given residues.

    PDBFixer's own placement and minimisation can leave OXT far off the
    carboxylate geometry (e.g. 1QNE ILE B 198: O-C-OXT 58 deg), and the charge
    assignment then treats the group as a neutral COOH. OXT is placed as the
    mirror image of O across the CA->C axis: in the CA-C-O plane, at the C-O
    bond length, with CA-C-OXT equal to CA-C-O. Returns the moved residues.
    """

    positions = fixer.positions.value_in_unit(unit.nanometer)
    positions = [np.array([p[0], p[1], p[2]]) for p in positions]

    moved = []
    for residue in fixer.topology.residues():
        if residue.index not in residue_indices:
            continue
        atoms = {atom.name: atom.index for atom in residue.atoms()}
        if not {"CA", "C", "O", "OXT"} <= atoms.keys():
            continue
        ca, c, o = (positions[atoms[name]] for name in ("CA", "C", "O"))
        axis = (c - ca) / np.linalg.norm(c - ca)
        c_o = o - c
        positions[atoms["OXT"]] = c + 2 * np.dot(c_o, axis) * axis - c_o
        moved.append(residue)

    fixer.positions = unit.Quantity([Vec3(*p) for p in positions], unit.nanometer)
    return moved

"""PDBFixer templates for nonstandard residues, built offline from the pinned CCD.

PDBFixer completes a residue only from a registered template. Standard residues have
built-in ones; every other residue name gets one here:

- coordinates (CCD ideal coordinates), elements and bonds come from the record of the
  pinned CCD SDF (``HYDRA_CCD_PATH``, the file the charges use; services/ccd_records.py);
- the SDF carries no atom names and no leaving-atom flags, so they come from biotite's
  bundled CCD (``chem_comp_atom``: ``atom_id``, ``pdbx_leaving_atom_flag``). They are used
  only when biotite's entry has the same atoms in the same order (elements) and the same
  bonds as the SDF record; otherwise no template is registered and a WARNING says why.

Deuterium (``D``) is a hydrogen in the template, so PDBFixer does not add D atoms as
heavy atoms (e.g. to DOD).

PDBFixer itself leaves out a leaving atom whose bonded atom has a bond to another
residue in its topology. OpenMM's topology misses some of the bonds the input declares
(the glycosidic bond of a branched entity: OpenMM keys ``_struct_conn`` by
label_seq_id, which is ``.`` there), so ``drop_leaving_atoms_of_linked_atoms`` applies
the same rule to the input's declared covalent links (input_metadata/covalent_links.json),
the same for PDB (LINK) and CIF (``_struct_conn``) inputs. A leaving atom present in the
input at a linked atom (a carbonyl O the depositor named OXT, 2JT9 ABU/ACA) stands for
the missing non-leaving atom of the same element there, which is then not added.

Typical use (between ``PDBFixer(...)`` and ``addMissingAtoms()``)::

    names = register_ccd_templates(fixer, ccd_path)
    fixer.findMissingAtoms()
    linked = linked_atoms_of_declared_links(fixer, links) | linked_atoms_of_topology(fixer)
    drop_leaving_atoms_of_linked_atoms(fixer, linked)
    kept = drop_unused_templates(fixer, names)
    place_added_atoms_locally(fixer, kept)
    fixer.addMissingAtoms()

PDBFixer places the missing atoms of a residue by overlaying the whole template on the
atoms present, which puts a missing tail of a flexible ligand at a wrong angle (1K4C
DGA: C-C-C 46 and 21 degrees at the junctions); its minimisation has no angle terms.
``place_added_atoms_locally`` places each missing fragment from the template atoms
around its attachment instead, before that minimisation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from hydra_workflow.services.ccd_records import ccd_records, normalize_ccd_name
from hydra_workflow.services.input_metadata import is_non_metal_element
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger


def _element_symbol(symbol: str) -> str:
    """Upper-case element symbol, deuterium and tritium as H."""

    symbol = str(symbol).strip().upper()
    return "H" if symbol in ("D", "T") else symbol


def sdf_record_graph(record: str) -> tuple[list[str], np.ndarray, set[frozenset[int]]] | None:
    """(element symbols, coordinates in Å, bonds as index pairs) of one CCD SDF record,
    None when RDKit cannot read it."""

    from rdkit import Chem, rdBase

    # the CCD records are tagged 2D with 3D coordinates: RDKit warns once per record
    with rdBase.BlockLogs():
        mol = Chem.MolFromMolBlock(record, sanitize=False, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    elements = [_element_symbol(atom.GetSymbol()) for atom in mol.GetAtoms()]
    coordinates = np.array(mol.GetConformer().GetPositions(), dtype=float)
    bonds = {frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())) for bond in mol.GetBonds()}
    return elements, coordinates, bonds


def _biotite_ccd_entry(
    name: str,
) -> tuple[list[str], list[str], list[bool], list[tuple[str, str]]] | None:
    """(atom names, element symbols, leaving flags, bonds by name) of biotite's CCD entry."""

    import biotite.structure.info as info

    try:
        atoms = info.get_from_ccd("chem_comp_atom", name)
    except Exception:
        return None
    if atoms is None or atoms.row_count == 0:
        return None
    names = [str(value) for value in atoms["atom_id"].as_array(str)]
    symbols = [_element_symbol(value) for value in atoms["type_symbol"].as_array(str)]
    if "pdbx_leaving_atom_flag" in atoms:
        leaving = [
            str(value).strip().upper() == "Y"
            for value in atoms["pdbx_leaving_atom_flag"].as_array(str)
        ]
    else:
        leaving = [False] * len(names)
    bonds: list[tuple[str, str]] = []
    try:
        bond_category = info.get_from_ccd("chem_comp_bond", name)
    except Exception:
        bond_category = None
    if bond_category is not None and bond_category.row_count > 0:
        bonds = list(zip(
            (str(value) for value in bond_category["atom_id_1"].as_array(str)),
            (str(value) for value in bond_category["atom_id_2"].as_array(str)),
        ))
    return names, symbols, leaving, bonds


def sdf_atom_names(
    name: str, elements: list[str], sdf_bonds: set[frozenset[int]]
) -> tuple[tuple[list[str], list[bool]] | None, str]:
    """(atom names, leaving flags) of the atoms of a CCD SDF record, in record order, and
    the reason when there are none: from biotite's CCD, only when it has the same atoms in
    the same order (elements) and the same bonds as the record."""

    named = _biotite_ccd_entry(name)
    if named is None:
        return None, "no atom names for this component (biotite's CCD does not know it)"
    names, symbols, leaving, named_bonds = named
    if symbols != elements:
        return None, "the atoms of the CCD SDF record and of biotite's CCD differ"
    index = {atom_name: i for i, atom_name in enumerate(names)}
    if len(index) != len(names) or any(a not in index or b not in index for a, b in named_bonds):
        return None, "biotite's CCD entry has duplicate or unknown atom names"
    if {frozenset((index[a], index[b])) for a, b in named_bonds} != sdf_bonds:
        return None, "the bonds of the CCD SDF record and of biotite's CCD differ"
    return (names, leaving), ""


def ccd_template(name: str, record: str) -> tuple[tuple[Any, Any, list[bool]] | None, str]:
    """PDBFixer template (topology, positions, terminal flags) of a residue, and the reason
    when there is none. Geometry, elements and bonds from the SDF record, atom names and
    leaving flags from biotite's CCD when both describe the same atoms and bonds."""

    from openmm import Vec3, app, unit

    graph = sdf_record_graph(record)
    if graph is None:
        return None, "the CCD SDF record cannot be read"
    elements, coordinates, sdf_bonds = graph

    named, reason = sdf_atom_names(name, elements, sdf_bonds)
    if named is None:
        return None, reason
    names, leaving = named

    try:
        element_objects = [app.Element.getBySymbol(symbol.capitalize()) for symbol in elements]
    except KeyError:
        return None, "the CCD SDF record has an element OpenMM does not know"

    topology = app.Topology()
    residue = topology.addResidue(name, topology.addChain())
    atoms = [
        topology.addAtom(atom_name, element, residue)
        for atom_name, element in zip(names, element_objects)
    ]
    for bond in sorted(tuple(sorted(pair)) for pair in sdf_bonds):
        topology.addBond(atoms[bond[0]], atoms[bond[1]])
    positions = [Vec3(*(float(value) * 0.1 for value in xyz)) for xyz in coordinates]
    return (topology, positions * unit.nanometers, list(leaving)), ""


def register_ccd_templates(fixer: Any, ccd_path: str) -> set[str]:
    """Register a CCD template for every residue name of the topology that has none.
    Returns the names registered here. One WARNING per residue name left without one."""

    missing = sorted({
        residue.name for residue in fixer.topology.residues()
        if residue.name not in fixer.templates
    })
    if not missing:
        return set()

    records: dict[str, str] = {}
    for record in ccd_records(ccd_path, {normalize_ccd_name(name) for name in missing}):
        records.setdefault(normalize_ccd_name(record.partition("\n")[0]), record)

    registered = set()
    for name in missing:
        record = records.get(normalize_ccd_name(name))
        if record is None:
            template, reason = None, "the CCD file has no record for this component"
        else:
            template, reason = ccd_template(normalize_ccd_name(name), record)
        if template is None:
            logger.add_warning(
                "No CCD template for this residue name; PDBFixer does not complete it",
                residue_name=name,
                reason=reason,
                code=EventCode.PDBFIXER_NO_CCD_TEMPLATE,
            )
            continue
        topology, positions, terminal = template
        for residue in topology.residues():
            residue.name = name
        fixer.registerTemplate(topology, positions, terminal)
        registered.add(name)
    if registered:
        logger.add(
            "CCD templates registered for PDBFixer",
            residue_names=sorted(registered),
        )
    return registered


def linked_atoms_of_declared_links(
    fixer: Any, links: Iterable[tuple[tuple, tuple, str]] | None
) -> set[tuple[Any, str]]:
    """(OpenMM residue, atom name) of both atoms of every declared covalent link
    (input_metadata.load_covalent_links; None: no file), matched by author chain,
    auth_seq_id, insertion code and residue name. PDBFixer runs before renumbering, so
    the OpenMM residue identities are the original ones. A link whose atoms are not
    both present non-metals (a metal partner: a coordination bond) is left out."""

    residues: dict[tuple[str, int, str, str], list[Any]] = defaultdict(list)
    for residue in fixer.topology.residues():
        try:
            seq_id = int(residue.id)
        except (TypeError, ValueError):
            continue
        key = (str(residue.chain.id).strip(), seq_id, (residue.insertionCode or "").strip(), residue.name)
        residues[key].append(residue)

    def element(atom: tuple) -> str | None:
        """element of the first atom of that identity, None when there is none"""

        chain, seq_id, ins_code, comp_id, atom_name = atom
        for residue in residues.get((chain, seq_id, ins_code, comp_id), ()):
            for residue_atom in residue.atoms():
                if residue_atom.name == atom_name:
                    return residue_atom.element.symbol.upper() if residue_atom.element else None
        return None

    linked = set()
    for atom_1, atom_2, _order in links or ():
        if atom_1[:4] == atom_2[:4]:
            continue
        if not (is_non_metal_element(element(atom_1)) and is_non_metal_element(element(atom_2))):
            continue
        for chain, seq_id, ins_code, comp_id, atom_name in (atom_1, atom_2):
            for residue in residues.get((chain, seq_id, ins_code, comp_id), ()):
                linked.add((residue, atom_name))
    return linked


def linked_atoms_of_topology(fixer: Any) -> set[tuple[Any, str]]:
    """(OpenMM residue, atom name) of both atoms of every bond between two residues in
    PDBFixer's topology (the bonds OpenMM read from ``_struct_conn``)."""

    linked = set()
    for atom_1, atom_2 in fixer.topology.bonds():
        if atom_1.residue != atom_2.residue:
            linked.add((atom_1.residue, atom_1.name))
            linked.add((atom_2.residue, atom_2.name))
    return linked


def drop_leaving_atoms_of_linked_atoms(
    fixer: Any, linked_atoms: set[tuple[Any, str]]
) -> list[tuple[Any, list[str]]]:
    """Remove from fixer.missingAtoms the atoms a declared link rules out. Call after
    findMissingAtoms().

    For each atom of a residue that has a bond to another residue (``linked_atoms``: the
    input's declared links and the bonds of PDBFixer's topology):
    - its leaving neighbours in the template, and the leaving atoms bonded to those, are
      not added (PDBFixer's own rule, applied to the declared bonds);
    - each leaving neighbour present in the input stands for one missing non-leaving
      neighbour of the same element, which is not added.
    Returns (residue, dropped atom names) per changed residue.
    """

    by_residue: dict[Any, set[str]] = defaultdict(set)
    for residue, atom_name in linked_atoms:
        by_residue[residue].add(atom_name)

    dropped_per_residue = []
    for residue, missing in list(fixer.missingAtoms.items()):
        linked_names = by_residue.get(residue)
        if not linked_names:
            continue
        template = fixer.templates.get(residue.name)
        if template is None:
            continue
        template_atoms = list(template.topology.atoms())
        terminal = {atom: bool(flag) for atom, flag in zip(template_atoms, template.terminal)}
        bonded = defaultdict(list)
        for atom_1, atom_2 in template.topology.bonds():
            bonded[atom_1].append(atom_2)
            bonded[atom_2].append(atom_1)
        present = {atom.name for atom in residue.atoms()}
        missing_names = {atom.name for atom in missing}

        skip: set[str] = set()
        for atom in template_atoms:
            if atom.name not in linked_names:
                continue
            leaving_neighbours = [other for other in bonded[atom] if terminal[other]]
            stack = list(leaving_neighbours)
            while stack:
                other = stack.pop()
                if other.name in skip:
                    continue
                skip.add(other.name)
                stack.extend(next_atom for next_atom in bonded[other] if terminal[next_atom])
            for leaving in leaving_neighbours:
                if leaving.name not in present:
                    continue
                substitute = next(
                    (
                        other for other in bonded[atom]
                        if not terminal[other]
                        and other.name in missing_names
                        and other.name not in skip
                        and other.element == leaving.element
                    ),
                    None,
                )
                if substitute is not None:
                    skip.add(substitute.name)

        dropped = [atom.name for atom in missing if atom.name in skip]
        if not dropped:
            continue
        remaining = [atom for atom in missing if atom.name not in skip]
        if remaining:
            fixer.missingAtoms[residue] = remaining
        else:
            del fixer.missingAtoms[residue]
        dropped_per_residue.append((residue, dropped))
    return dropped_per_residue


def drop_unused_templates(fixer: Any, names: Iterable[str]) -> set[str]:
    """Unregister the given templates of residue names that get no atoms. Call after
    the missingAtoms / missingTerminals filters and before addMissingAtoms(): a
    template also makes addMissingAtoms keep that residue's chain in the minimisation
    of added atoms, which then stays as it was for residues that are complete.
    Returns the names kept."""

    used = {
        residue.name
        for residue in list(fixer.missingAtoms) + list(fixer.missingTerminals)
    }
    kept = set()
    for name in names:
        if name in used:
            kept.add(name)
        else:
            fixer.templates.pop(name, None)
    return kept


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation that map source points onto target points
    (least squares): x -> rotation @ x + translation."""

    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return rotation, target_center - rotation @ source_center


def _rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix by ``angle`` (radians) about the unit vector ``axis``."""

    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])


# torsion scan of a placed fragment: 30-degree steps about the bond to the attachment
# atom and about the attachment bond; a contact is a heavy atom within 0.3 nm
SCAN_STEPS = 12
CONTACT_NM = 0.3


def _scan_torsions(
    coordinates: np.ndarray,
    pivot: np.ndarray,
    first: int,
    environment: np.ndarray,
    neighbours: np.ndarray,
    axis_1: np.ndarray | None = None,
) -> np.ndarray:
    """Turn a placed fragment away from other atoms, keeping its bond lengths and angles.

    ``pivot`` is the attachment atom and ``coordinates[first]`` the fragment atom bonded
    to it. The fragment is rotated about the attachment bond (pivot -> first) and, when
    ``axis_1`` is given (the attachment atom has a single present heavy neighbour), also
    about ``axis_1`` through the pivot, the bond from that neighbour to the attachment
    atom. Returns the rotation with the fewest contacts (atoms within CONTACT_NM):
    fragment atoms with ``environment``, fragment atoms other than ``first`` with
    ``neighbours`` (the attachment atom's bonded heavy atoms, whose distance to ``first``
    the rotations keep). Ties go to the largest closest distance, then to the first in
    scan order (no rotation first).
    """

    reach = np.linalg.norm(coordinates - pivot, axis=1).max() + CONTACT_NM
    nearby = environment[np.linalg.norm(environment - pivot, axis=1) <= reach]
    others = np.arange(len(coordinates)) != first
    if nearby.size == 0 and (neighbours.size == 0 or not others.any()):
        return coordinates

    angles = [2.0 * np.pi * step / SCAN_STEPS for step in range(SCAN_STEPS)]
    best = coordinates
    best_score = None
    for angle_1 in (angles if axis_1 is not None else [0.0]):
        rotated_1 = coordinates
        if axis_1 is not None:
            rotated_1 = (coordinates - pivot) @ _rotation_about(axis_1, angle_1).T + pivot
        axis_2 = rotated_1[first] - pivot
        axis_2 = axis_2 / np.linalg.norm(axis_2)
        for angle_2 in angles:
            rotated = (rotated_1 - pivot) @ _rotation_about(axis_2, angle_2).T + pivot
            distances = np.concatenate([
                np.linalg.norm(rotated[:, None, :] - nearby[None, :, :], axis=2).ravel(),
                np.linalg.norm(rotated[others][:, None, :] - neighbours[None, :, :], axis=2).ravel(),
            ])
            if distances.size == 0:
                return coordinates
            score = (int((distances < CONTACT_NM).sum()), -round(float(distances.min()), 6))
            if best_score is None or score < best_score:
                best, best_score = rotated, score
    return best


def local_fragment_positions(
    template: Any, present: dict[str, np.ndarray], added: list[str], depth: int = 2,
    environment: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Positions (nm) of the added heavy atoms of one residue, fragment by fragment.

    A fragment is a connected group of added atoms (template bonds). Its frame is the
    present heavy atoms bonded to it and the present heavy atoms up to ``depth`` bonds
    further; the template coordinates of the frame are fitted onto their positions in
    the structure and the fragment follows that fit, so the bond, angle and torsion at
    the attachment are the CCD's ideal ones. A fragment whose frame has fewer than three
    atoms, or only collinear ones, is left out of the result (PDBFixer's placement stays).

    A fragment bonded by one atom to one attachment atom is then turned away from the
    heavy atoms of ``environment`` (nm; the other residues), of the residue's present
    atoms and of the fragments placed before it (``_scan_torsions``): about the
    attachment bond, and, when the attachment atom has a single present heavy
    neighbour, also about the bond from that neighbour. Bond lengths and the angles at
    the attachment atom stay the CCD's.
    """

    from openmm import app, unit

    template_atoms = list(template.topology.atoms())
    by_name = {atom.name: atom for atom in template_atoms}
    template_positions = np.array(template.positions.value_in_unit(unit.nanometer), dtype=float)
    bonded: dict[str, list[str]] = defaultdict(list)
    for atom_1, atom_2 in template.topology.bonds():
        bonded[atom_1.name].append(atom_2.name)
        bonded[atom_2.name].append(atom_1.name)

    def heavy(name: str) -> bool:
        return name in by_name and by_name[name].element != app.element.hydrogen

    added_set = {name for name in added if name in by_name}
    frame_atoms = {name for name in present if heavy(name)}

    placed: dict[str, np.ndarray] = {}
    remaining = [name for name in (atom.name for atom in template_atoms) if name in added_set]
    while remaining:
        # one fragment, in template order
        fragment = []
        stack = [remaining[0]]
        seen = {remaining[0]}
        while stack:
            name = stack.pop()
            fragment.append(name)
            for other in bonded[name]:
                if other in added_set and other not in seen:
                    seen.add(other)
                    stack.append(other)
        remaining = [name for name in remaining if name not in seen]

        frame: list[str] = []
        layer = sorted(
            {other for name in fragment for other in bonded[name] if other in frame_atoms},
            key=lambda name: by_name[name].index,
        )
        for _ in range(depth + 1):
            for name in layer:
                if name not in frame:
                    frame.append(name)
            layer = sorted(
                {
                    other for name in layer for other in bonded[name]
                    if other in frame_atoms and other not in frame
                },
                key=lambda name: by_name[name].index,
            )
        if len(frame) < 3:
            continue
        target = np.array([present[name] for name in frame], dtype=float)
        if np.linalg.matrix_rank(target - target.mean(axis=0), tol=1e-4) < 2:
            continue
        source = np.array([template_positions[by_name[name].index] for name in frame])
        rotation, translation = _kabsch(source, target)
        coordinates = np.array([
            rotation @ template_positions[by_name[name].index] + translation for name in fragment
        ])

        anchors = [name for name in frame if any(other in seen for other in bonded[name])]
        attached = [i for i, name in enumerate(fragment) if anchors and anchors[0] in bonded[name]]
        if len(anchors) == 1 and len(attached) == 1:
            anchor = anchors[0]
            neighbour_names = [name for name in bonded[anchor] if name in frame_atoms]
            surroundings = [
                present[name] for name in sorted(frame_atoms, key=lambda n: by_name[n].index)
                if name != anchor and name not in neighbour_names
            ]
            surroundings.extend(placed.values())
            parts = [np.array(surroundings, dtype=float).reshape(-1, 3)]
            if environment is not None:
                parts.append(np.asarray(environment, dtype=float).reshape(-1, 3))
            axis_1 = None
            if len(neighbour_names) == 1:
                axis_1 = present[anchor] - present[neighbour_names[0]]
                axis_1 = axis_1 / np.linalg.norm(axis_1)
            coordinates = _scan_torsions(
                coordinates,
                present[anchor],
                attached[0],
                np.concatenate(parts),
                np.array([present[name] for name in neighbour_names], dtype=float).reshape(-1, 3),
                axis_1,
            )
        for name, xyz in zip(fragment, coordinates):
            placed[name] = xyz
    return placed


def place_added_atoms_locally(fixer: Any, names: Iterable[str]) -> None:
    """Make this PDBFixer instance place the added heavy atoms of residues with the given
    template names by ``local_fragment_positions`` instead of its whole-residue overlay.
    Call before addMissingAtoms(); the minimisation that follows starts from these
    positions.

    Wraps ``PDBFixer._addAtomsToTopology`` of this instance (pdbfixer 1.12.0, pinned):
    it builds the topology with the added atoms and their overlay positions, which
    addMissingAtoms then minimises."""

    from openmm import Vec3, app, unit

    names = set(names)
    if not names:
        return
    original = fixer._addAtomsToTopology

    # heavy atoms of the input structure, for the torsion scan (waters and ligands
    # included, which the first topology of addMissingAtoms leaves out)
    input_atoms = [
        atom for atom in fixer.topology.atoms()
        if atom.element not in (None, app.element.hydrogen)
    ]
    input_positions = np.array(
        [fixer.positions[atom.index].value_in_unit(unit.nanometer) for atom in input_atoms], dtype=float
    ).reshape(-1, 3)
    input_residue_keys = [
        (atom.residue.chain.index, atom.residue.index) for atom in input_atoms
    ]
    residue_key_by_identity = {
        (residue.chain.id, residue.name, residue.id, residue.insertionCode):
            (residue.chain.index, residue.index)
        for residue in fixer.topology.residues()
        if residue.name in names
    }

    def add_atoms_to_topology(heavyAtomsOnly: bool, omitUnknownMolecules: bool) -> Any:
        topology, positions, new_atoms, existing = original(heavyAtomsOnly, omitUnknownMolecules)
        new_by_residue: dict[Any, list[Any]] = defaultdict(list)
        for atom in new_atoms:
            if atom.residue.name in names:
                new_by_residue[atom.residue].append(atom)
        for residue, added_atoms in new_by_residue.items():
            added_indices = {atom.index for atom in added_atoms}
            present = {
                atom.name: np.array(positions[atom.index].value_in_unit(unit.nanometer), dtype=float)
                for atom in residue.atoms()
                if atom.index not in added_indices and atom.element not in (None, app.element.hydrogen)
            }
            key = residue_key_by_identity.get(
                (residue.chain.id, residue.name, residue.id, residue.insertionCode)
            )
            # without its input residue the scan would count the residue's own atoms
            environment = (
                None if key is None
                else input_positions[[k != key for k in input_residue_keys]]
            )
            placed = local_fragment_positions(
                fixer.templates[residue.name], present, [atom.name for atom in added_atoms],
                environment=environment,
            )
            for atom in added_atoms:
                if atom.name in placed:
                    positions[atom.index] = Vec3(*map(float, placed[atom.name])) * unit.nanometer
        return topology, positions, new_atoms, existing

    fixer._addAtomsToTopology = add_atoms_to_topology

"""His states (HID, HIE, HIP) and the pdb2pqr H-bond network optimisation (issues #2, #31).

The MoleculeKit patch (README) turns pdb2pqr's optimisation off (opt=False) for the
charge runs, so they give HID for every neutral His. The state of each His is set here:

- HIP where the charge run made it HIP (PROPKA pKa >= pH);
- otherwise from the heavy atoms of the structure (geometric_histidine_states): a ring N
  carries H when an acceptor-only atom of an amino acid (backbone O/OXT, Asp/Glu
  carboxylate O, Asn OD1, Gln OE1, Met SD) lies within HBOND_DISTANCE of it, at most
  HBOND_ANGLE off its exterior bisector. Both ring N -> HIP; ND1 only, with no
  donor-only atom (backbone N, Lys NZ, Arg NE/NH1/NH2, Asn ND2, Gln NE2, Trp NE1) facing
  it -> HID; otherwise HIE. pdb2pqr's own choice was worse than "every His HIE" against
  the neutron structures (docs/metal_rules, issue #31): its undecided His default to HID
  and it accepts N...acceptor contacts up to ~4.3 A;
- a His with a ring N within METAL_DISTANCE of a metal atom, or of a symmetry copy of one
  (rule D7), keeps pdb2pqr's state (the metal-site step decides it afterwards).

One extra systemPrepare run with opt=True on a copy of the whole structure, with every
His of the first two kinds held at its state (force_protonation and no_opt: no re-titration, no ring flip),
optimises the rest of the H-bond network around them. Nothing is flipped in the result:
pdb2pqr's Asn/Gln flips contradict the deuterium positions of the neutron structures.
The prepared molecule is saved (OPTIMISED_STRUCTURE_FILENAME): the final Hydride step
takes the H of the optimised groups from it (services/polar_hydrogens.py, issue #12).
A structure that does not fit one systemPrepare input is prepared in the same chain chunks
as the charge run (services/system_prepare_chunks.py, issue #8).
The formal charges of ND1/NE2 are overwritten with the encoding of
protein_services.HISTIDINE_VARIANT_ATOM_CHARGES (HID = ND1 +1 / NE2 -1, HIE = 0 / 0,
HIP = +1 / 0). The metal-site step runs afterwards and overrides His at metal sites.
"""

import functools
from pathlib import Path

import numpy as np
from moleculekit.molecule import Molecule
from moleculekit.tools import preparation
from moleculekit.tools.preparation import systemPrepare
from scipy.spatial import cKDTree

from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.metal_protonation.data import METAL_CLASS
from hydra_workflow.services.metal_protonation.symmetry import CrystalSymmetry
from hydra_workflow.services.residue_names import rename_heavy_water_for_system_prepare
from hydra_workflow.services.system_prepare_chunks import (
    Chunk,
    run_chunked_system_prepare,
    write_prepared_molecule,
)

HIS_NAMES = frozenset({"HIS", "HID", "HIE", "HIP"})
# in formal_charges/; kept by --delete-auxiliary-files and inherited by recomputes
OPTIMISED_STRUCTURE_FILENAME = "after_system_prepare_optimised.pdb"

# geometric tautomer rule (issue #31); far-from-metal His of the neutron benchmark: 57.6 %
# here, 56.1-58.3 % for 2.9-3.2 A and 25-35 deg
HBOND_DISTANCE = 3.0  # Angstrom, ring N ... acceptor/donor heavy atom
HBOND_ANGLE = 35.0  # degrees between N -> partner and the exterior bisector of the ring N
METAL_DISTANCE = 3.0  # Angstrom, ring N ... metal atom (as in docs/metal_rules/his_benchmark.py)
# ring N -> the two ring atoms bonded to it
RING_NITROGENS = {"ND1": ("CG", "CE1"), "NE2": ("CD2", "CE1")}
AMINO_ACID_NAMES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "ASH", "CYS", "CYX", "CYM", "GLN", "GLU", "GLH", "GLY",
    "HIS", "HID", "HIE", "HIP", "ILE", "LEU", "LYS", "LYN", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL",
})
ACCEPTOR_ONLY = frozenset({
    ("ASP", "OD1"), ("ASP", "OD2"), ("ASH", "OD1"), ("ASH", "OD2"),
    ("GLU", "OE1"), ("GLU", "OE2"), ("GLH", "OE1"), ("GLH", "OE2"),
    ("ASN", "OD1"), ("GLN", "OE1"), ("MET", "SD"),
})
DONOR_ONLY = frozenset({
    ("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2"),
    ("ASN", "ND2"), ("GLN", "NE2"), ("TRP", "NE1"),
})


def _residue_key(mol: Molecule, index: int) -> tuple[str, int, str]:
    return (str(mol.chain[index]).strip(), int(mol.resid[index]), str(mol.insertion[index]).strip())


def _partner_kind(resname: str, name: str) -> str | None:
    """'A' acceptor-only, 'D' donor-only, None otherwise (amino acids only)."""

    if resname not in AMINO_ACID_NAMES:
        return None
    if name in ("O", "OXT") or (resname, name) in ACCEPTOR_ONLY:
        return "A"
    if (name == "N" and resname != "PRO") or (resname, name) in DONOR_ONLY:
        return "D"
    return None


def geometric_histidine_states(
    mol: Molecule,
    his_mask: np.ndarray,
    hip_keys: set[tuple[str, int, str]],
    symmetry: CrystalSymmetry | None = None,
) -> dict[tuple[str, int, str], str]:
    """{(chain, resid, insertion): HID/HIE/HIP} of the His residues of his_mask (module docstring).

    hip_keys: His made HIP by PROPKA. A His near a metal (with symmetry: also near the
    symmetry copies of the metals) or without all ring atoms gets no state.
    """

    is_metal = np.isin(np.char.upper(np.char.strip(np.asarray(mol.element, dtype=str))), list(METAL_CLASS))
    is_heavy = np.char.upper(np.asarray(mol.element, dtype=str)) != "H"
    resnames = np.asarray(mol.resname, dtype=str)
    names = np.asarray(mol.name, dtype=str)
    kinds = np.array(
        [_partner_kind(r.strip(), n.strip()) if h else None for r, n, h in zip(resnames, names, is_heavy)],
        dtype=object,
    )
    partners = np.flatnonzero(kinds != None)  # noqa: E711 (element-wise)
    coords = np.asarray(mol.coords)
    coords = coords[:, :, mol.frame] if coords.ndim == 3 else coords
    tree = cKDTree(coords[partners]) if len(partners) else None
    metal_positions = [coords[i] for i in np.flatnonzero(is_metal)]
    ring_n = np.isin(names, list(RING_NITROGENS)) & his_mask
    if symmetry is not None and is_metal.any() and ring_n.any():
        fractional = symmetry.fractional(coords[ring_n])
        margin = symmetry.margin(METAL_DISTANCE)
        low, high = fractional.min(axis=0) - margin, fractional.max(axis=0) + margin
        for i in np.flatnonzero(is_metal):
            metal_positions += [image for _, image in symmetry.images(coords[i], low, high)]
    metals = cKDTree(np.array(metal_positions)) if metal_positions else None

    residues: dict[tuple[str, int, str], dict[str, int]] = {}
    for index in np.flatnonzero(his_mask & is_heavy):
        residues.setdefault(_residue_key(mol, index), {}).setdefault(names[index].strip(), index)

    states = {}
    for key, atoms in residues.items():
        if metals is not None and any(
            metals.query_ball_point(coords[atoms[ring_n]], METAL_DISTANCE)
            for ring_n in RING_NITROGENS if ring_n in atoms
        ):
            continue
        if key in hip_keys:
            states[key] = "HIP"
            continue
        if any(name not in atoms for name in ("CG", "ND1", "CD2", "CE1", "NE2")):
            continue
        facing = {}
        for ring_n, (left, right) in RING_NITROGENS.items():
            position = coords[atoms[ring_n]]
            outward = position - (coords[atoms[left]] + coords[atoms[right]]) / 2.0
            outward /= np.linalg.norm(outward)
            found = set()
            for j in tree.query_ball_point(position, HBOND_DISTANCE) if tree is not None else []:
                atom = partners[j]
                if _residue_key(mol, atom) == key:
                    continue
                vector = coords[atom] - position
                cosine = float(vector @ outward) / max(float(np.linalg.norm(vector)), 1e-6)
                if cosine >= np.cos(np.radians(HBOND_ANGLE)):
                    found.add(kinds[atom])
            facing[ring_n] = found
        if "A" in facing["ND1"] and "A" in facing["NE2"]:
            states[key] = "HIP"
        elif "A" in facing["ND1"] and "D" not in facing["ND1"]:
            states[key] = "HID"
        else:
            states[key] = "HIE"
    return states


def _hold_histidines(molecule: Molecule) -> tuple[list[tuple[str, str]], list[str]]:
    """force_protonation and no_opt selections for every His named HID/HIE/HIP in molecule."""

    forced, held = [], []
    seen = set()
    for index in np.flatnonzero(np.isin(molecule.resname, ["HID", "HIE", "HIP"])):
        chain, resid, insertion = _residue_key(molecule, index)
        state = str(molecule.resname[index])
        if (chain, resid, insertion, state) in seen:
            continue
        seen.add((chain, resid, insertion, state))
        selection = f"chain '{chain}' and resid '{resid}' and insertion '{insertion}' and resname {state}"
        forced.append((selection, state))
        held.append(selection)
    return forced, held


def optimised_histidine_variants(
    structure_path: str,
    hydride_mask: np.ndarray,
    pH: float,
    output_path: str | None = None,
    chunks: list[Chunk] | None = None,
    chunk_dir: str | Path | None = None,
    states: dict[tuple[str, int, str], str] | None = None,
) -> tuple[Molecule, dict[tuple[str, int, str], str]]:
    """The source molecule and {(chain, resid, insertion): HID/HIE/HIP} from systemPrepare with opt=True.

    states: His held at these states in the run (residue keys of structure_path).
    output_path: where the prepared molecule is written (a failed write is only logged).
    chunks: the chain chunks of the charge run (None: one whole-structure run); their
    prepared molecules are written to chunk_dir.
    """

    source = Molecule(str(structure_path))
    copy = source.copy()
    copy.charge[hydride_mask] = 0.0
    rename_heavy_water_for_system_prepare(copy)
    if states:
        his = np.isin(copy.resname, list(HIS_NAMES)) & ~hydride_mask
        for index in np.flatnonzero(his):
            state = states.get(_residue_key(copy, index))
            if state is not None:
                copy.resname[index] = state
    # systemPrepare has no opt argument: the patch sets it as a default of the private
    # _pdb2pqr (MoleculeKit 1.10.5, pinned), so only this call gets opt=True
    original_pdb2pqr = preparation._pdb2pqr
    preparation._pdb2pqr = functools.partial(original_pdb2pqr, opt=True)

    def prepare(molecule: Molecule) -> Molecule:
        forced, held = _hold_histidines(molecule) if states else ([], [])
        return systemPrepare(
            molecule,
            verbose=False,
            pH=pH,
            hold_nonpeptidic_bonds=False,
            ignore_ns=True,
            force_protonation=forced or None,
            no_opt=held or None,
        )

    try:
        if chunks is None:
            prepared = prepare(copy)
        else:
            prepared = run_chunked_system_prepare(
                copy, chunks, prepare, "system_prepare_optimised", chunk_dir=chunk_dir
            )
    finally:
        preparation._pdb2pqr = original_pdb2pqr

    if output_path is not None:
        try:
            if chunks is None:
                prepared.write(str(output_path))
            else:
                # the charge run already warned about cut residue numbers
                write_prepared_molecule(prepared, output_path, warn=False)
        except Exception as exc:
            logger.add_exception(exc, message="Failed to save the optimised systemPrepare result")

    hydrogens: dict[tuple[str, int, str], set[str]] = {}
    for index in np.flatnonzero(np.isin(prepared.resname, list(HIS_NAMES))):
        hydrogens.setdefault(_residue_key(prepared, index), set()).add(str(prepared.name[index]).strip())

    variants = {}
    for key, names in hydrogens.items():
        has_hd1, has_he2 = "HD1" in names, "HE2" in names
        if has_hd1 or has_he2:
            variants[key] = "HIP" if has_hd1 and has_he2 else "HID" if has_hd1 else "HIE"
    return source, variants


def apply_optimised_histidine_states(
    structure_path: str,
    hydride_mask: np.ndarray,
    formal_charges: np.ndarray,
    variant_atom_charges: dict[tuple[str, str], int],
    pH: float,
    output_path: str | None = None,
    chunks: list[Chunk] | None = None,
    chunk_dir: str | Path | None = None,
    symmetry: CrystalSymmetry | None = None,
) -> np.ndarray:
    """Formal charges with ND1/NE2 of every non-ligand His set to its state (module docstring).

    formal_charges is in the atom order of structure_path (as MoleculeKit reads it) and
    holds the charge run's His states (HIP from PROPKA). A His near a metal or without all
    ring atoms keeps the state of the optimised run.
    chunks, chunk_dir: see optimised_histidine_variants. symmetry: the crystal symmetry
    of the input (metal_services.crystal_symmetry), None without one.
    """

    source = Molecule(str(structure_path))
    if source.numAtoms != len(formal_charges):
        raise ValueError(
            f"Atom count mismatch between {structure_path} ({source.numAtoms}) "
            f"and the formal charges ({len(formal_charges)})"
        )
    his_mask = np.isin(source.resname, list(HIS_NAMES)) & ~hydride_mask
    ring_charges: dict[tuple[str, int, str], dict[str, float]] = {}
    for index in np.flatnonzero(his_mask):
        atom_name = str(source.name[index]).strip()
        if atom_name in ("ND1", "NE2"):
            ring_charges.setdefault(_residue_key(source, index), {})[atom_name] = float(formal_charges[index])
    hip_keys = {
        key for key, charges in ring_charges.items()
        if (charges.get("ND1"), charges.get("NE2"))
        == (float(variant_atom_charges[("HIP", "ND1")]), float(variant_atom_charges[("HIP", "NE2")]))
    }
    states = geometric_histidine_states(source, his_mask, hip_keys, symmetry)

    _, variants = optimised_histidine_variants(
        structure_path, hydride_mask, pH, output_path, chunks=chunks, chunk_dir=chunk_dir,
        states=states,
    )

    charges = np.array(formal_charges, dtype=float, copy=True)
    counts = {"HID": 0, "HIE": 0, "HIP": 0}
    for index in np.flatnonzero(his_mask):
        atom_name = str(source.name[index]).strip()
        if atom_name not in ("ND1", "NE2"):
            continue
        key = _residue_key(source, index)
        variant = states.get(key, variants.get(key))
        if variant is None:
            continue
        charges[index] = float(variant_atom_charges[(variant, atom_name)])
        if atom_name == "ND1":
            counts[variant] += 1

    logger.add("Histidine states applied (PROPKA HIP, H-bond geometry)", **counts)
    return charges

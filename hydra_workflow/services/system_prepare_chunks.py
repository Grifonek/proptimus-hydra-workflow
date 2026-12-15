"""MoleculeKit systemPrepare on chain chunks: the one path of the protein charge step.

systemPrepare hands its input to pdb2pqr as a temporary PDB file. That file holds at most
99,999 atoms (larger serials become ``*****`` and pdb2pqr fails) and one-character chain
IDs (longer ones are cut to their first character). The source structure (mmCIF, original
chain IDs) is therefore prepared in chunks of whole chains; a structure that fits one such
input is one chunk without a context shell:

- chains are added greedily, in file order, to the current chunk while the chunk plus its
  context shell has at most MAX_CHUNK_CHAINS distinct chains and MAX_CHUNK_ATOMS atoms
  (every atom passed to systemPrepare, ligand hydrogens included);
- the context shell: whole residues of other chains with a heavy atom within the cutoff
  radius (``--cutoff-radius``) of a heavy atom of the chunk's core chains; they are
  prepared with the chunk, but their states come from the chunk whose core holds them;
- within a chunk the chain IDs are remapped to one character
  (hydride_services.build_short_chain_id_map) and mapped back afterwards;
- a chain that does not fit by itself fails the run; chains are never split.

The prepared core residues of all chunks are merged into one molecule with the original
chain IDs. write_prepared_molecule writes it as PDB with the full chain ID in SEGID;
prepared_chain_ids reads it back.
"""

import functools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from moleculekit.molecule import Molecule
from moleculekit.tools import preparation
from scipy.spatial import cKDTree

from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger

# one-character chain IDs build_short_chain_id_map can assign (A-Z, a-z, 0-9)
MAX_CHUNK_CHAINS = 62
# largest atom serial of a PDB file
MAX_CHUNK_ATOMS = 99_999
# largest residue number of a PDB file; MoleculeKit's writer keeps the last 4 digits
MAX_PDB_RESID = 9999


# PROPKA's model pKa values of the termini (propka.cfg: N+ 8.00, C- 3.20). MoleculeKit drops
# PROPKA's terminal pKa values, so pdb2pqr would build NH3+ and COO- at every pH.
N_TERMINUS_PKA = 8.0
C_TERMINUS_PKA = 3.2


def neutral_termini(pH: float) -> tuple[bool, bool]:
    """(neutral N-terminus, neutral C-terminus) of every chain at pH, by pdb2pqr's own
    rule for titrated termini: the amine is neutral at pH >= pKa, the carboxyl at pH < pKa."""

    return pH >= N_TERMINUS_PKA, pH < C_TERMINUS_PKA


def _with_force_field_charges(biomolecule_to_molecule: Callable[[Any], Molecule]) -> Callable[[Any], Molecule]:
    """MoleculeKit's pdb2pqr result converter, also keeping each atom's force-field charge
    (pdb2pqr ffcharge) in Molecule.charge; MoleculeKit itself leaves Molecule.charge empty"""

    def convert(biomolecule: Any) -> Molecule:
        molecule = biomolecule_to_molecule(biomolecule)
        for index, atom in enumerate(biomolecule.atoms):
            molecule.charge[index] = atom.ffcharge
        return molecule

    return convert


def system_prepare(molecule: Molecule, *, pH: float, opt: bool = False, **kwargs: Any) -> Any:
    """MoleculeKit systemPrepare as the workflow needs it. Every systemPrepare call of the
    workflow goes through here.

    Changes to MoleculeKit 1.10.5 (pinned), made for this call only, as defaults of its private
    _pdb2pqr and around its _biomolecule_to_molecule (systemPrepare has no arguments for them):
    - no pdb2pqr debumping, and no pdb2pqr H-bond optimisation unless opt is set
      (histidine_optimisation runs the one optimised systemPrepare);
    - the termini protonated for pH (neutral_termini);
    - the force-field partial charges kept in Molecule.charge.
    They replace the manual patch of moleculekit/tools/preparation.py, and give the same
    result on a MoleculeKit with or without that patch.
    """

    neutraln, neutralc = neutral_termini(pH)
    original_pdb2pqr = preparation._pdb2pqr
    original_biomolecule_to_molecule = preparation._biomolecule_to_molecule
    preparation._pdb2pqr = functools.partial(
        original_pdb2pqr, debump=False, opt=opt, neutraln=neutraln, neutralc=neutralc
    )
    preparation._biomolecule_to_molecule = _with_force_field_charges(original_biomolecule_to_molecule)
    try:
        return preparation.systemPrepare(molecule, pH=pH, **kwargs)
    finally:
        preparation._pdb2pqr = original_pdb2pqr
        preparation._biomolecule_to_molecule = original_biomolecule_to_molecule


@dataclass
class Chunk:
    """One systemPrepare input: the core chains and the context shell around them."""

    index: int
    core_chains: list[str]
    context_chains: list[str]
    # atoms of the systemPrepare input (core and context), in file order
    atom_indices: np.ndarray
    core_atom_count: int
    context_atom_count: int


def prepared_chain_ids(molecule: Molecule) -> np.ndarray:
    """Chain ID of every atom of a prepared structure read by MoleculeKit.

    The full chain ID is in SEGID (write_prepared_molecule); where SEGID is empty the
    chain column is used.
    """

    chains = np.asarray(molecule.chain, dtype=object).astype(str)
    segids = np.char.strip(np.asarray(molecule.segid, dtype=object).astype(str))
    return np.where(segids != "", segids, chains)


def _chain_ids(molecule: Molecule) -> np.ndarray:
    return np.char.strip(np.asarray(molecule.chain, dtype=object).astype(str))


def _residue_indices(molecule: Molecule, chains: np.ndarray) -> np.ndarray:
    """Per-atom index of its residue (chain, resid, insertion), in order of appearance."""

    keys: dict[tuple[str, int, str], int] = {}
    indices = np.empty(molecule.numAtoms, dtype=int)
    for i, key in enumerate(zip(chains, molecule.resid.tolist(), molecule.insertion.tolist())):
        indices[i] = keys.setdefault((key[0], int(key[1]), str(key[2]).strip()), len(keys))
    return indices


def plan_chunks(molecule: Molecule, cutoff_radius: float) -> list[Chunk]:
    """Chain chunks of ``molecule`` for systemPrepare (module docstring).

    Raises ValueError when a single chain with its context shell exceeds the limits.
    """

    chains = _chain_ids(molecule)
    residues = _residue_indices(molecule, chains)
    chain_order = list(dict.fromkeys(chains.tolist()))
    elements = np.char.upper(np.char.strip(np.asarray(molecule.element, dtype=object).astype(str)))
    heavy = ~np.isin(elements, ["H", "D"])
    coords = np.asarray(molecule.coords)
    coords = coords[:, :, molecule.frame] if coords.ndim == 3 else coords

    atoms_of_chain = {chain: np.flatnonzero(chains == chain) for chain in chain_order}
    residue_chain = {}
    for residue, chain in zip(residues.tolist(), chains.tolist()):
        residue_chain.setdefault(residue, chain)
    residue_atom_counts = np.bincount(residues)

    # residues of other chains with a heavy atom within cutoff_radius of each chain
    heavy_indices = np.flatnonzero(heavy)
    heavy_coords = coords[heavy_indices]
    neighbours: dict[str, set[int]] = {}
    for chain in chain_order:
        own = atoms_of_chain[chain]
        own_heavy = coords[own[heavy[own]]]
        if len(own_heavy) == 0:
            neighbours[chain] = set()
            continue
        # candidates inside the chain's bounding box grown by the radius
        low = own_heavy.min(axis=0) - cutoff_radius
        high = own_heavy.max(axis=0) + cutoff_radius
        candidates = np.flatnonzero(
            np.all((heavy_coords >= low) & (heavy_coords <= high), axis=1)
            & (chains[heavy_indices] != chain)
        )
        if len(candidates) == 0:
            neighbours[chain] = set()
            continue
        distances, _ = cKDTree(own_heavy).query(heavy_coords[candidates], k=1)
        close = heavy_indices[candidates[distances <= cutoff_radius]]
        neighbours[chain] = set(residues[close].tolist())

    def selection(core: list[str]) -> tuple[list[int], list[str], int, int]:
        core_set = set(core)
        context = sorted(
            {r for chain in core for r in neighbours[chain] if residue_chain[r] not in core_set}
        )
        context_chains = list(dict.fromkeys(residue_chain[r] for r in context))
        core_atoms = sum(len(atoms_of_chain[chain]) for chain in core)
        context_atoms = int(residue_atom_counts[context].sum()) if context else 0
        return context, context_chains, core_atoms, context_atoms

    def fits(core: list[str]) -> bool:
        _, context_chains, core_atoms, context_atoms = selection(core)
        return (
            len(core) + len(context_chains) <= MAX_CHUNK_CHAINS
            and core_atoms + context_atoms <= MAX_CHUNK_ATOMS
        )

    def make_chunk(core: list[str]) -> Chunk:
        context, context_chains, core_atoms, context_atoms = selection(core)
        mask = np.isin(chains, core) | np.isin(residues, context)
        return Chunk(
            index=len(chunks),
            core_chains=list(core),
            context_chains=context_chains,
            atom_indices=np.flatnonzero(mask),
            core_atom_count=core_atoms,
            context_atom_count=context_atoms,
        )

    chunks: list[Chunk] = []
    current: list[str] = []
    for chain in chain_order:
        if fits(current + [chain]):
            current.append(chain)
            continue
        if current:
            chunks.append(make_chunk(current))
        if not fits([chain]):
            _, context_chains, core_atoms, context_atoms = selection([chain])
            raise ValueError(
                f"Chain {chain} does not fit one systemPrepare (pdb2pqr) input: "
                f"{core_atoms} atoms, {core_atoms + context_atoms} with its "
                f"{cutoff_radius} Å context shell of {len(context_chains)} other chains "
                f"(limits: {MAX_CHUNK_ATOMS} atoms, {MAX_CHUNK_CHAINS} chains)"
            )
        current = [chain]
    if current:
        chunks.append(make_chunk(current))
    return chunks


def run_chunked_system_prepare(
    molecule: Molecule,
    chunks: list[Chunk],
    prepare: Callable[[Molecule], Molecule],
    run_name: str,
    chunk_dir: str | Path | None = None,
) -> Molecule:
    """Run ``prepare`` (a systemPrepare call) on every chunk of ``molecule``; return the
    prepared core residues of all chunks merged, with the original chain IDs.

    run_name names the run in the log events; with chunk_dir, each chunk's prepared
    molecule (one-character chain IDs) is written there as <run_name>_<index>.pdb.
    """

    from hydra_workflow.services.hydride_services import build_short_chain_id_map

    if chunk_dir is not None:
        Path(chunk_dir).mkdir(parents=True, exist_ok=True)

    merged: Molecule | None = None
    for chunk in chunks:
        started = time.perf_counter()
        part = molecule.copy(sel=chunk.atom_indices)
        original_chains = _chain_ids(part)
        original_to_short = build_short_chain_id_map(original_chains.tolist())
        short_to_original = {short: original for original, short in original_to_short.items()}
        part.chain = np.array([original_to_short[c] for c in original_chains], dtype=object)
        # MoleculeKit reads label_asym_id of an mmCIF into SEGID; systemPrepare gets none
        part.segid = np.array([""] * part.numAtoms, dtype=object)

        prepared = prepare(part)
        if chunk_dir is not None:
            prepared.write(str(Path(chunk_dir) / f"{run_name}_{chunk.index:03d}.pdb"))

        prepared_chains = np.array(
            [short_to_original.get(c, c) for c in _chain_ids(prepared)], dtype=object
        )
        prepared.chain = prepared_chains
        core = prepared.copy(sel=np.flatnonzero(np.isin(prepared_chains, chunk.core_chains)))
        if merged is None:
            merged = core
        else:
            merged.append(core)

        logger.add(
            "systemPrepare chunk prepared",
            level="INFO",
            run=run_name,
            chunk_index=chunk.index,
            chunk_count=len(chunks),
            core_chains=chunk.core_chains,
            context_chain_count=len(chunk.context_chains),
            core_atom_count=chunk.core_atom_count,
            context_atom_count=chunk.context_atom_count,
            seconds=round(time.perf_counter() - started, 3),
        )
    if merged is None:
        raise ValueError("No chunks to prepare")
    return merged


def write_prepared_molecule(molecule: Molecule, path: str | Path, warn: bool = True) -> None:
    """Write a merged prepared molecule (run_chunked_system_prepare) as PDB.

    The chain column gets the first character of the chain ID and SEGID the full chain
    ID (prepared_chain_ids reads it back). Serials above 99,999 become ``*****``, which
    MoleculeKit reads. Residue numbers keep their last 4 digits: one WARNING per chain
    with a residue number above 9999 (those residues keep Hydride's hydrogens); warn=False
    for a second file of the same chains, so the WARNING is logged once.
    """

    chains = np.asarray(molecule.chain, dtype=object).astype(str)
    for chain in dict.fromkeys(chains.tolist()):
        largest = int(np.max(molecule.resid[chains == chain]))
        if warn and largest > MAX_PDB_RESID:
            logger.add_warning(
                "Residue numbers above 9999 are cut to 4 digits in the prepared structure; "
                "residues with such numbers keep Hydride's hydrogens",
                chain_id=chain,
                largest_residue_id=largest,
                path=str(path),
                code=EventCode.HYDROGENS_RESIDUE_NUMBERS_TRUNCATED,
            )

    output = molecule.copy()
    output.segid = np.array(chains, dtype=object)
    output.chain = np.array([chain[:1] for chain in chains], dtype=object)
    output.write(str(path))

"""Alternative locations (altlocs), microheterogeneity and unlabelled
alternatives: the single place where HYDRA picks one conformer of the input.

:func:`select_conformers` runs right after the input normalisation and before
PDBFixer (and before the ``--no-fix`` path), identically for PDB and CIF. It
writes a single-conformer copy of the input, ``<run>/altlocs/<stem>.<ext>``,
that every later step reads (the input metadata captures, PDBFixer, the
residue numbering). The metal step's neutron detection and the mmCIF gate
keep reading the original input. Only model 1 is changed; the copy is made by
filtering the input's own rows/lines, every other line stays as it is.

Rules (heavy atoms, i.e. not H/D, of model 1):

- A residue position is (author chain, auth_seq_id, insertion code), not the
  comp_id: at a microheterogeneous position every altloc letter carries its
  own comp_id, so choosing the letter chooses the component.
- Conformer choice per group of clashing positions: two positions are linked
  when an altloc atom of one is closer than LINK_DISTANCE to an altloc atom
  of the other with a different letter; groups are the connected components.
  The score of a letter is the sum over the group's positions of the mean
  occupancy of that letter's atoms at the position (0 when absent). The
  highest score wins; a tie (TIE_TOLERANCE) goes to the letter with the
  fewest unlabelled clashes over the group's positions, then to the
  alphabetically first letter. An unlabelled clash is a heavy atom of a
  letter closer than CLASH_DISTANCE to a heavy atom without an altloc of
  another position; pairs with a metal atom, pairs bonded by an input
  _struct_conn / LINK row, S-S pairs (disulfides, which a PDB input lists in
  SSBOND, not LINK) and pairs of two polymer residues next to each other in
  a chain (file order) are not clashes. Atoms without an altloc and atoms of
  the chosen letter are kept, every other altloc atom is removed (a position without the chosen letter
  loses all its altloc atoms). At a microheterogeneous position, atoms
  without an altloc whose comp_id is not the chosen one are removed too.
- Unlabelled alternatives, applied after the conformer choice on the kept
  atoms. Candidates are whole non-polymer residues (waters, ions, ligands)
  without altloc labels whose atoms all have an occupancy below 1.
  - Ion alternatives: two single-atom metal residues without altloc labels
    closer than ION_ALTERNATIVE_DISTANCE whose occupancies sum to at most
    1 (+ ION_OCCUPANCY_TOLERANCE) are two positions of one ion; the one with
    the lower occupancy is removed (tie: the later one in file order).
  - Clash rule: a candidate with a heavy atom closer than CLASH_DISTANCE to a
    kept heavy atom of another residue is removed; polymer residues always
    win, between two candidates the one with the lower mean occupancy is
    removed (tie: the later one in file order). Pairs with a metal atom and
    pairs bonded by an input _struct_conn / LINK row are not clashes.
  - Waters of another conformer, after the two rules above: a kept water
    without altloc labels (any occupancy) with an unlabelled clash with a
    kept atom of the chosen letter is removed when every position it clashes
    with in the chosen letter has another letter that has its own copy (same
    atom name) of every clashing atom and no clash with the water: the water
    belongs to that other conformer.

The decisions are logged to analysis/run_log.json: one INFO summary, one INFO
per group of more than one position and per tie, one WARNING per position
removed completely and per unlabelled alternative removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure as struc
import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx

from hydra_workflow.services.input_metadata import (
    HYDROGEN_ELEMENTS,
    _column as _cif_column,
    atom_site_identities,
    normalize_ins_code,
    struct_conn_partners,
    take_category_rows,
)
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.metal_protonation.core import WATER_NAMES
from hydra_workflow.services.metal_protonation.data import METAL_CLASS


ALTLOCS_DIRNAME = "altlocs"
#: Altloc atoms of two positions closer than this with different letters link the positions (A).
LINK_DISTANCE = 2.2
#: A candidate heavy atom closer than this to a kept heavy atom of another residue clashes (A).
CLASH_DISTANCE = 2.2
#: Two partial ions closer than this are candidate positions of one ion (A).
ION_ALTERNATIVE_DISTANCE = 2.8
#: ... if their occupancies sum to at most 1 + this tolerance.
ION_OCCUPANCY_TOLERANCE = 0.01
#: Letter scores closer than this are a tie.
TIE_TOLERANCE = 1e-6

_BLANK_ALT_IDS = ("", ".", "?")
# PDB records that belong to the preceding ATOM/HETATM record
_PDB_ATOM_DETAIL_RECORDS = ("ANISOU", "SIGATM", "SIGUIJ")

Position = tuple[str, str, str]
Identity = tuple[str, str, str, str, str]


def altlocs_dir(output_dir: str | Path) -> Path:
    return Path(output_dir) / ALTLOCS_DIRNAME


def _blank(alt: Any) -> str:
    text = str(alt).strip()
    return "" if text in _BLANK_ALT_IDS else text


def _occupancy(text: Any) -> float:
    """Occupancy of an input value; missing ('?', '.', blank) is 1.0."""

    try:
        return float(str(text).strip())
    except ValueError:
        return 1.0


@dataclass
class _Atoms:
    """Model-1 atoms of the input in file order. ``rows`` are atom_site row
    indices (CIF) or line indices (PDB); ``bonded`` holds the atom index
    pairs (i < j) bonded by an input _struct_conn / LINK row."""

    rows: np.ndarray
    chain: np.ndarray
    seq: np.ndarray
    ins: np.ndarray
    comp: np.ndarray
    name: np.ndarray
    element: np.ndarray
    alt: np.ndarray
    occupancy: np.ndarray
    coord: np.ndarray
    polymer_record: np.ndarray
    bonded: set[tuple[int, int]]

    def __len__(self) -> int:
        return len(self.rows)

    def position(self, i: int) -> Position:
        return (str(self.chain[i]), str(self.seq[i]), str(self.ins[i]))

    def identity(self, i: int) -> Identity:
        return (*self.position(i), str(self.comp[i]), str(self.name[i]))


def _bonded_pairs(
    identities: list[Identity], partner_pairs: list[tuple[Identity, Identity]]
) -> set[tuple[int, int]]:
    by_identity: dict[Identity, list[int]] = {}
    for i, identity in enumerate(identities):
        by_identity.setdefault(identity, []).append(i)
    pairs: set[tuple[int, int]] = set()
    for first, second in partner_pairs:
        for i in by_identity.get(first, []):
            for j in by_identity.get(second, []):
                if i != j:
                    pairs.add((min(i, j), max(i, j)))
    return pairs


# --------- reading ---------
def _cif_model_1(atom_site: Any) -> np.ndarray:
    if "pdbx_PDB_model_num" in atom_site:
        models = atom_site["pdbx_PDB_model_num"].as_array(str)
        return models == models[0]
    return np.ones(atom_site.row_count, dtype=bool)


def _read_cif(block: Any) -> tuple[_Atoms, bool]:
    """Model-1 atoms of a CIF block, and whether the struct_conn partners
    use the author fields."""

    atom_site = block["atom_site"]
    rows = np.flatnonzero(_cif_model_1(atom_site))
    struct_conn = block["struct_conn"] if "struct_conn" in block else None
    use_auth = True
    partner_pairs: list[tuple[Identity, Identity]] = []
    if struct_conn is not None:
        partners_1, use_auth = struct_conn_partners(struct_conn, 1)
        partners_2, _ = struct_conn_partners(struct_conn, 2)
        partner_pairs = list(zip(partners_1, partners_2))
    all_identities = atom_site_identities(atom_site, use_auth)
    identities = [all_identities[row] for row in rows]

    def column(*names: str, default: str = ".") -> np.ndarray:
        return _cif_column(atom_site, *names, default=default)[rows]

    atoms = _Atoms(
        rows=rows,
        chain=np.array([c.strip() for c in column("auth_asym_id", "label_asym_id")], dtype=object),
        seq=np.array([s.strip() for s in column("auth_seq_id", "label_seq_id")], dtype=object),
        ins=np.array([normalize_ins_code(i) for i in column("pdbx_PDB_ins_code")], dtype=object),
        comp=np.array([c.strip() for c in column("label_comp_id", "auth_comp_id")], dtype=object),
        name=np.array([a.strip() for a in column("label_atom_id", "auth_atom_id")], dtype=object),
        element=np.array([e.strip().upper() for e in column("type_symbol")], dtype=object),
        alt=np.array([_blank(a) for a in column("label_alt_id")], dtype=object),
        occupancy=np.array([_occupancy(o) for o in column("occupancy")], dtype=float),
        coord=np.stack([
            column(f"Cartn_{axis}").astype(float)
            for axis in "xyz"
        ], axis=-1).reshape(-1, 3),
        polymer_record=column("group_PDB", default="HETATM") == "ATOM",
        bonded=set(),
    )
    atoms.bonded = _bonded_pairs(identities, partner_pairs)
    return atoms, use_auth


def _pdb_model_1_end(lines: list[str]) -> int:
    """Index of the first line after model 1 (the first ENDMDL), else len(lines)."""

    return next((i for i, line in enumerate(lines) if line.startswith("ENDMDL")), len(lines))


def _pdb_element(line: str) -> str:
    element = line[76:78].strip().upper()
    if element:
        return element
    # no element column: PDB atom name alignment (a one-letter element is in
    # column 14); a two-letter metal starts in column 13 and names its own
    # single-atom residue (e.g. ZN of ZN, CA of CA)
    name = line[12:16]
    if name[:1].isalpha():
        candidate = name[:2].strip().upper()
        if candidate in METAL_CLASS and line[17:20].strip().upper() == candidate:
            return candidate
        return name[:1].upper()
    return name.strip().lstrip("0123456789")[:1].upper()


def _pdb_link_partners(line: str) -> tuple[tuple[Identity, str], tuple[Identity, str]]:
    """(identity, altLoc) of both partners of a LINK record."""

    line = line.rstrip("\r\n").ljust(80)
    return (
        ((line[21].strip(), line[22:26].strip(), normalize_ins_code(line[26]),
          line[17:20].strip(), line[12:16].strip()), _blank(line[16])),
        ((line[51].strip(), line[52:56].strip(), normalize_ins_code(line[56]),
          line[47:50].strip(), line[42:46].strip()), _blank(line[46])),
    )


def _read_pdb(lines: list[str]) -> _Atoms:
    end = _pdb_model_1_end(lines)
    rows = np.array(
        [i for i, line in enumerate(lines[:end]) if line.startswith(("ATOM  ", "HETATM"))],
        dtype=int,
    )
    records = [lines[i].rstrip("\r\n").ljust(80) for i in rows]
    atoms = _Atoms(
        rows=rows,
        chain=np.array([r[21].strip() for r in records], dtype=object),
        seq=np.array([r[22:26].strip() for r in records], dtype=object),
        ins=np.array([normalize_ins_code(r[26]) for r in records], dtype=object),
        comp=np.array([r[17:20].strip() for r in records], dtype=object),
        name=np.array([r[12:16].strip() for r in records], dtype=object),
        element=np.array([_pdb_element(r) for r in records], dtype=object),
        alt=np.array([_blank(r[16]) for r in records], dtype=object),
        occupancy=np.array([_occupancy(r[54:60]) for r in records], dtype=float),
        coord=np.array(
            [[float(r[30:38]), float(r[38:46]), float(r[46:54])] for r in records],
            dtype=float,
        ).reshape(-1, 3),
        polymer_record=np.array([r.startswith("ATOM  ") for r in records], dtype=bool),
        bonded=set(),
    )
    identities = [atoms.identity(i) for i in range(len(atoms))]
    partner_pairs = [
        (first[0], second[0])
        for first, second in (_pdb_link_partners(line) for line in lines if line.startswith("LINK  "))
    ]
    atoms.bonded = _bonded_pairs(identities, partner_pairs)
    return atoms


# --------- selection ---------
@dataclass
class _Selection:
    keep: np.ndarray
    # chosen letter per position with altloc atoms
    chosen: dict[Position, str]
    labelled_position_count: int
    group_count: int
    multi_group_count: int
    tie_count: int
    microheterogeneous_count: int
    # (labelled atom, unlabelled atom, distance) of every unlabelled clash
    unlabelled_clashes: list[tuple[int, int, float]]

    @property
    def removed_count(self) -> int:
        return int((~self.keep).sum())


def _close_pairs(coord: np.ndarray, distance: float) -> list[tuple[int, int]]:
    """Index pairs (i < j) of points closer than distance."""

    if len(coord) < 2:
        return []
    cell_list = struc.CellList(coord.astype(np.float32), cell_size=max(distance, 1.0))
    pairs = []
    for i, neighbours in enumerate(cell_list.get_atoms(coord.astype(np.float32), radius=distance)):
        for j in neighbours:
            j = int(j)
            if j > i and np.linalg.norm(coord[i] - coord[j]) < distance:
                pairs.append((i, j))
    return pairs


def _residue_fields(atoms: _Atoms, i: int) -> dict[str, object]:
    chain, seq, ins = atoms.position(i)
    try:
        number: object = int(seq)
    except ValueError:
        number = seq
    return original_residue_fields(str(atoms.comp[i]), chain, number, ins)


def _unlabelled_clashes(
    atoms: _Atoms, heavy: np.ndarray, labelled: np.ndarray, positions: list[Position]
) -> list[tuple[int, int, float]]:
    """(labelled atom, unlabelled atom, distance) of the heavy atom pairs of
    two positions closer than CLASH_DISTANCE (module docstring)."""

    metal = np.array([e in METAL_CLASS for e in atoms.element], dtype=bool)
    polymer_names = _polymer_names()
    polymer = np.array(
        [
            bool(atoms.polymer_record[i]) or str(atoms.comp[i]) in polymer_names
            for i in range(len(atoms))
        ],
        dtype=bool,
    )
    order = {position: k for k, position in enumerate(dict.fromkeys(positions))}
    indices = np.flatnonzero(heavy & ~metal)
    clashes = []
    for a, b in _close_pairs(atoms.coord[indices], CLASH_DISTANCE):
        i, j = int(indices[a]), int(indices[b])
        if labelled[i] == labelled[j] or positions[i] == positions[j]:
            continue
        if (min(i, j), max(i, j)) in atoms.bonded:
            continue
        if atoms.element[i] == atoms.element[j] == "S":
            continue
        # neighbours in a polymer chain: the peptide / phosphodiester link
        if (
            polymer[i] and polymer[j] and positions[i][0] == positions[j][0]
            and abs(order[positions[i]] - order[positions[j]]) <= 1
        ):
            continue
        if labelled[j]:
            i, j = j, i
        clashes.append((i, j, float(np.linalg.norm(atoms.coord[i] - atoms.coord[j]))))
    return clashes


def _choose_conformers(atoms: _Atoms) -> _Selection:
    n = len(atoms)
    heavy = np.array([e not in HYDROGEN_ELEMENTS for e in atoms.element], dtype=bool)
    labelled = np.array([bool(a) for a in atoms.alt], dtype=bool)
    positions = [atoms.position(i) for i in range(n)]
    keep = np.ones(n, dtype=bool)

    alt_positions = list(dict.fromkeys(positions[i] for i in np.flatnonzero(labelled)))
    if not alt_positions:
        return _Selection(keep, {}, 0, 0, 0, 0, 0, [])
    unlabelled_clashes = _unlabelled_clashes(atoms, heavy, labelled, positions)
    clash_counts: dict[tuple[Position, str], int] = {}
    for i, _, _ in unlabelled_clashes:
        key = (positions[i], str(atoms.alt[i]))
        clash_counts[key] = clash_counts.get(key, 0) + 1
    position_index = {position: k for k, position in enumerate(alt_positions)}

    # groups: positions linked by altloc atoms of different letters (union-find)
    parent = list(range(len(alt_positions)))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    linking = np.flatnonzero(heavy & labelled)
    for a, b in _close_pairs(atoms.coord[linking], LINK_DISTANCE):
        i, j = int(linking[a]), int(linking[b])
        if positions[i] != positions[j] and atoms.alt[i] != atoms.alt[j]:
            parent[find(position_index[positions[i]])] = find(position_index[positions[j]])
    groups: dict[int, list[Position]] = {}
    for position in alt_positions:
        groups.setdefault(find(position_index[position]), []).append(position)

    # mean occupancy per position and letter (heavy atoms; all atoms of a
    # position whose altloc atoms are hydrogens only)
    occupancies: dict[Position, dict[str, list[float]]] = {}
    heavy_labelled_positions = {positions[i] for i in linking}
    comps: dict[Position, dict[str, str]] = {}
    for i in np.flatnonzero(labelled):
        position = positions[i]
        comps.setdefault(position, {}).setdefault(str(atoms.alt[i]), str(atoms.comp[i]))
        if heavy[i] or position not in heavy_labelled_positions:
            occupancies.setdefault(position, {}).setdefault(str(atoms.alt[i]), []).append(
                float(atoms.occupancy[i])
            )

    chosen: dict[Position, str] = {}
    tie_count = multi_group_count = 0
    for group in groups.values():
        scores: dict[str, float] = {}
        for position in group:
            for letter, values in occupancies.get(position, {}).items():
                scores[letter] = scores.get(letter, 0.0) + float(np.mean(values))
        best = max(scores.values())
        candidates = sorted(letter for letter, score in scores.items() if abs(score - best) < TIE_TOLERANCE)
        # a tie goes to the letter with the fewest clashes with unlabelled atoms
        group_clashes = {
            letter: sum(clash_counts.get((position, letter), 0) for position in group)
            for letter in candidates
        }
        letter = min(candidates, key=lambda letter: (group_clashes[letter], letter))
        for position in group:
            chosen[position] = letter
        tie = len(candidates) > 1
        by_clashes = tie and len(set(group_clashes.values())) > 1
        tie_count += tie
        multi_group_count += len(group) > 1
        if len(group) > 1 or tie:
            clash_fields = {"letter_clash_counts": group_clashes} if by_clashes else {}
            logger.add(
                "Altloc group: tie, letter with the fewest clashes with unlabelled atoms chosen" if by_clashes
                else "Altloc group: tie, alphabetically first letter chosen" if tie
                else "Altloc group: conformer of the highest occupancy chosen",
                positions=[
                    {"chain_id": c, "residue_number": s, "insertion_code": ins,
                     "residue_names": sorted(set(comps.get((c, s, ins), {}).values()))}
                    for c, s, ins in group
                ],
                letter_scores={key: round(value, 4) for key, value in sorted(scores.items())},
                **clash_fields,
                chosen_letter=letter,
            )

    microheterogeneous = {
        position for position, by_letter in comps.items() if len(set(by_letter.values())) > 1
    }
    for i in range(n):
        position = positions[i]
        if position not in chosen:
            continue
        if labelled[i]:
            keep[i] = atoms.alt[i] == chosen[position]
        elif position in microheterogeneous:
            chosen_comp = comps[position].get(chosen[position])
            keep[i] = chosen_comp is None or atoms.comp[i] == chosen_comp

    atoms_of: dict[Position, list[int]] = {}
    for i, position in enumerate(positions):
        if position in position_index:
            atoms_of.setdefault(position, []).append(i)
    for position in alt_positions:
        indices = atoms_of[position]
        if not keep[indices].any():
            first = indices[0]
            logger.add_warning(
                "Residue exists only in alternate locations that were not chosen, it is removed",
                **_residue_fields(atoms, first),
                altloc_letters=sorted(occupancies.get(position, {}) or comps.get(position, {})),
                chosen_letter=chosen[position],
                occupancy={
                    letter: round(float(np.mean(values)), 4)
                    for letter, values in sorted(occupancies.get(position, {}).items())
                },
                code=EventCode.ALTLOC_RESIDUE_REMOVED,
            )
    for position in sorted(microheterogeneous, key=alt_positions.index):
        logger.add(
            "Microheterogeneity: one component chosen",
            chain_id=position[0], residue_number=position[1], insertion_code=position[2],
            components={letter: comp for letter, comp in sorted(comps[position].items())},
            chosen_letter=chosen[position],
            chosen_residue_name=comps[position].get(chosen[position]),
        )

    return _Selection(
        keep=keep,
        chosen=chosen,
        labelled_position_count=len(alt_positions),
        group_count=len(groups),
        multi_group_count=multi_group_count,
        tie_count=tie_count,
        microheterogeneous_count=len(microheterogeneous),
        unlabelled_clashes=unlabelled_clashes,
    )


def _polymer_names() -> frozenset[str]:
    return frozenset(info.amino_acid_names()) | frozenset(info.nucleotide_names())


def _remove_unlabelled_alternatives(atoms: _Atoms, keep: np.ndarray) -> None:
    """Remove partial-occupancy non-polymer residues without altloc labels
    that are alternatives of kept atoms (module docstring). Changes keep."""

    n = len(atoms)
    heavy = np.array([e not in HYDROGEN_ELEMENTS for e in atoms.element], dtype=bool)
    metal = np.array([e in METAL_CLASS for e in atoms.element], dtype=bool)
    polymer_names = _polymer_names()

    # residues (position + comp_id) of the kept atoms, in file order
    residue_of = np.full(n, -1, dtype=int)
    residues: dict[tuple[Position, str], int] = {}
    for i in np.flatnonzero(keep):
        key = (atoms.position(i), str(atoms.comp[i]))
        residue_of[i] = residues.setdefault(key, len(residues))
    members: list[list[int]] = [[] for _ in residues]
    for i in np.flatnonzero(keep):
        members[residue_of[i]].append(int(i))

    def heavy_members(r: int) -> list[int]:
        return [i for i in members[r] if heavy[i]]

    def mean_occupancy(r: int) -> float:
        return float(np.mean(atoms.occupancy[heavy_members(r)]))

    candidate = np.zeros(len(members), dtype=bool)
    for r, atom_indices in enumerate(members):
        heavy_atoms = heavy_members(r)
        if not heavy_atoms:
            continue
        polymer = any(atoms.polymer_record[i] for i in atom_indices) or str(
            atoms.comp[atom_indices[0]]
        ) in polymer_names
        candidate[r] = (
            not polymer
            and not any(atoms.alt[i] for i in atom_indices)
            and bool((atoms.occupancy[heavy_atoms] < 1.0).all())
        )

    removed: dict[int, tuple[str, int | None, float]] = {}

    def remove(r: int, reason: str, partner: int | None, distance: float) -> None:
        removed[r] = (reason, partner, distance)

    # ion alternatives: single-atom metal residues closer than ION_ALTERNATIVE_DISTANCE
    ions = [
        r for r in range(len(members))
        if len(heavy_members(r)) == 1 and metal[heavy_members(r)[0]]
        and not any(atoms.alt[i] for i in members[r])
        and atoms.occupancy[heavy_members(r)[0]] < 1.0
    ]
    if len(ions) > 1:
        ion_atoms = np.array([heavy_members(r)[0] for r in ions])
        close: dict[int, list[tuple[int, float]]] = {}
        for a, b in _close_pairs(atoms.coord[ion_atoms], ION_ALTERNATIVE_DISTANCE):
            distance = float(np.linalg.norm(atoms.coord[ion_atoms[a]] - atoms.coord[ion_atoms[b]]))
            close.setdefault(ions[a], []).append((ions[b], distance))
            close.setdefault(ions[b], []).append((ions[a], distance))
        kept_ions: list[int] = []
        for r in sorted(ions, key=lambda r: (-mean_occupancy(r), r)):
            for other, distance in close.get(r, []):
                if other in kept_ions and (
                    mean_occupancy(r) + mean_occupancy(other) <= 1.0 + ION_OCCUPANCY_TOLERANCE
                ):
                    remove(r, "alternative position of an ion", other, distance)
                    break
            else:
                kept_ions.append(r)

    # clash rule
    def clash_partners(r: int, others: set[int]) -> tuple[int, float] | None:
        for i in heavy_members(r):
            for j in cell_list.get_atoms(atoms.coord[i].astype(np.float32), radius=CLASH_DISTANCE):
                j = int(heavy_indices[j])
                s = residue_of[j]
                if s == r or s not in others or metal[i] or metal[j]:
                    continue
                if (min(i, j), max(i, j)) in atoms.bonded:
                    continue
                distance = float(np.linalg.norm(atoms.coord[i] - atoms.coord[j]))
                if distance < CLASH_DISTANCE:
                    return s, distance
        return None

    candidates = [r for r in range(len(members)) if candidate[r] and r not in removed]
    if candidates:
        heavy_indices = np.array([i for i in np.flatnonzero(keep) if heavy[i]], dtype=int)
        cell_list = struc.CellList(atoms.coord[heavy_indices].astype(np.float32), cell_size=CLASH_DISTANCE)
        fixed = {r for r in range(len(members)) if not candidate[r] and r not in removed}
        remaining = []
        for r in candidates:
            hit = clash_partners(r, fixed)
            if hit is None:
                remaining.append(r)
            else:
                remove(r, "clashes with a kept residue", *hit)
        kept_candidates: set[int] = set()
        for r in sorted(remaining, key=lambda r: (-mean_occupancy(r), r)):
            hit = clash_partners(r, kept_candidates)
            if hit is None:
                kept_candidates.add(r)
            else:
                remove(r, "clashes with a partial residue of higher occupancy", *hit)

    for r in sorted(removed):
        reason, partner, distance = removed[r]
        first = members[r][0]
        partner_fields = {}
        if partner is not None:
            p = members[partner][0]
            partner_fields = {
                "kept_" + key: value for key, value in _residue_fields(atoms, p).items()
            }
            partner_fields["kept_occupancy"] = round(mean_occupancy(partner), 4)
        logger.add_warning(
            f"Unlabelled alternative removed: {reason}",
            **_residue_fields(atoms, first),
            altloc_letter=None,
            occupancy=round(mean_occupancy(r), 4),
            distance=round(distance, 3),
            **partner_fields,
            code=EventCode.ALTLOC_UNLABELLED_ALTERNATIVE_REMOVED,
        )
        keep[members[r]] = False


def _remove_waters_of_other_conformers(atoms: _Atoms, selection: _Selection) -> None:
    """Remove kept waters without altloc labels that clash with atoms of
    the chosen letter but fit another letter of each such position (module
    docstring). Changes selection.keep."""

    keep = selection.keep
    Water = tuple[Position, str]
    # atom names of every letter of a position
    names: dict[Position, dict[str, set[str]]] = {}
    for i in np.flatnonzero([bool(a) for a in atoms.alt]):
        names.setdefault(atoms.position(i), {}).setdefault(str(atoms.alt[i]), set()).add(
            str(atoms.name[i])
        )
    # per water: {position: letters clashing with it}, the names of the chosen
    # letter's clashing atoms per position, and the first clash with a kept atom
    clashing: dict[Water, dict[Position, set[str]]] = {}
    chosen_names: dict[Water, dict[Position, set[str]]] = {}
    first_hit: dict[Water, tuple[int, float]] = {}
    for i, j, distance in selection.unlabelled_clashes:
        if str(atoms.comp[j]) not in WATER_NAMES or not keep[j]:
            continue
        water = (atoms.position(j), str(atoms.comp[j]))
        position = atoms.position(i)
        clashing.setdefault(water, {}).setdefault(position, set()).add(str(atoms.alt[i]))
        if keep[i]:
            chosen_names.setdefault(water, {}).setdefault(position, set()).add(str(atoms.name[i]))
            first_hit.setdefault(water, (i, distance))
    if not first_hit:
        return

    def fitting(water: Water, position: Position) -> list[str]:
        """Other letters of the position with every clashing atom and no clash."""
        return sorted(
            letter for letter, letter_names in names[position].items()
            if letter not in clashing[water][position]
            and chosen_names[water][position] <= letter_names
        )

    members: dict[Water, list[int]] = {water: [] for water in first_hit}
    for i in np.flatnonzero(keep):
        water = (atoms.position(i), str(atoms.comp[i]))
        if water in members:
            members[water].append(int(i))

    for water in sorted(first_hit, key=lambda w: first_hit[w][0]):
        if not all(fitting(water, position) for position in chosen_names[water]):
            continue
        if any(atoms.alt[i] for i in members[water]):
            continue
        i, distance = first_hit[water]
        heavy = [
            k for k in members[water] if atoms.element[k] not in HYDROGEN_ELEMENTS
        ] or members[water]
        logger.add_warning(
            "Unlabelled alternative removed: water clashes with the chosen conformer and fits another one",
            **_residue_fields(atoms, members[water][0]),
            altloc_letter=None,
            occupancy=round(float(np.mean(atoms.occupancy[heavy])), 4),
            distance=round(distance, 3),
            **{"kept_" + key: value for key, value in _residue_fields(atoms, i).items()},
            kept_altloc_letter=str(atoms.alt[i]),
            kept_occupancy=round(float(atoms.occupancy[i]), 4),
            fitting_letters=fitting(water, atoms.position(i)),
            code=EventCode.ALTLOC_UNLABELLED_ALTERNATIVE_REMOVED,
        )
        keep[members[water]] = False


def _select(atoms: _Atoms) -> _Selection:
    selection = _choose_conformers(atoms)
    _remove_unlabelled_alternatives(atoms, selection.keep)
    _remove_waters_of_other_conformers(atoms, selection)
    return selection


# --------- writing ---------
def _blank_alt_column(category: Any, name: str, rows: np.ndarray) -> None:
    """Write '.' (inapplicable) as the alt id of the given rows."""

    if name not in category or not len(rows):
        return
    column = category[name]
    values = column.as_array(str).copy()
    mask = (
        column.mask.array.copy() if column.mask is not None
        else np.full(category.row_count, pdbx.MaskValue.PRESENT)
    )
    values[rows] = "."
    mask[rows] = pdbx.MaskValue.INAPPLICABLE
    category[name] = pdbx.CIFColumn(pdbx.CIFData(values), mask)


def _keep_partner(
    identity: Identity,
    alt: str,
    present: set[Identity],
    kept: set[Identity],
    chosen: dict[Position, str],
) -> bool:
    """Whether a struct_conn / LINK partner still exists in the single-conformer copy."""

    if identity in present and identity not in kept:
        return False
    position = identity[:3]
    return not (alt and position in chosen and alt != chosen[position])


def _filter_struct_conn(
    block: Any, atoms: _Atoms, keep: np.ndarray, chosen: dict[Position, str], use_auth: bool
) -> None:
    """Drop _struct_conn rows whose partner atom was removed or has a
    non-chosen alt id, write '.' as the alt id of the kept ones."""

    if "struct_conn" not in block:
        return
    struct_conn = block["struct_conn"]
    identities = atom_site_identities(block["atom_site"], use_auth)
    present = {identities[row] for row in atoms.rows}
    kept = {identities[row] for row in atoms.rows[keep]}
    chosen = {
        (chain, seq, ins): letter for (chain, seq, ins), letter in chosen.items()
    } if use_auth else _label_positions(block["atom_site"], atoms, chosen)
    rows = np.ones(struct_conn.row_count, dtype=bool)
    for partner in (1, 2):
        partners, _ = struct_conn_partners(struct_conn, partner)
        alt_ids = _cif_column(struct_conn, f"pdbx_ptnr{partner}_label_alt_id")
        for row, (identity, alt) in enumerate(zip(partners, alt_ids)):
            if not _keep_partner(identity, _blank(alt), present, kept, chosen):
                rows[row] = False

    dropped = int((~rows).sum())
    if dropped:
        logger.add(
            "struct_conn rows of a dropped alternate location removed",
            level="WARNING",
            dropped_row_count=dropped,
            kept_row_count=int(rows.sum()),
            code=EventCode.ALTLOC_LINKS_REMOVED,
        )
    if not rows.any():
        del block["struct_conn"]
        return
    taken = take_category_rows(struct_conn, rows) if dropped else struct_conn
    for partner in (1, 2):
        name = f"pdbx_ptnr{partner}_label_alt_id"
        if name in taken:
            alt_ids = taken[name].as_array(str)
            # the copy has a single conformer: kept alt IDs become '.'
            _blank_alt_column(
                taken, name,
                np.flatnonzero(~np.isin(np.char.strip(alt_ids), _BLANK_ALT_IDS)),
            )
    block["struct_conn"] = taken


def _label_positions(
    atom_site: Any, atoms: _Atoms, chosen: dict[Position, str]
) -> dict[Position, str]:
    """Chosen letters keyed by (label_asym_id, label_seq_id, ins code), for
    struct_conn rows without author fields."""

    labels = atom_site_identities(atom_site, use_auth=False)
    result: dict[Position, str] = {}
    for k, row in enumerate(atoms.rows):
        position = atoms.position(k)
        if position in chosen:
            result.setdefault(labels[row][:3], chosen[position])
    return result


def _write_cif(
    cif: Any, atoms: _Atoms, selection: _Selection, use_auth: bool, out_path: Path
) -> None:
    block = cif.block
    atom_site = block["atom_site"]
    removed_rows = atoms.rows[~selection.keep]
    keep_rows = np.ones(atom_site.row_count, dtype=bool)
    keep_rows[removed_rows] = False

    # struct_conn first: it is matched against the input atom_site
    _filter_struct_conn(block, atoms, selection.keep, selection.chosen, use_auth)

    if "atom_site_anisotrop" in block and "id" in block["atom_site_anisotrop"] and "id" in atom_site:
        anisotrop = block["atom_site_anisotrop"]
        removed_ids = set(atom_site["id"].as_array(str)[removed_rows])
        keep_aniso = ~np.isin(anisotrop["id"].as_array(str), list(removed_ids))
        if not keep_aniso.all():
            anisotrop = take_category_rows(anisotrop, keep_aniso)
        for name in ("pdbx_label_alt_id", "pdbx_auth_alt_id"):
            if name in anisotrop:
                values = np.char.strip(anisotrop[name].as_array(str))
                _blank_alt_column(anisotrop, name, np.flatnonzero(~np.isin(values, _BLANK_ALT_IDS)))
        if anisotrop.row_count:
            block["atom_site_anisotrop"] = anisotrop
        else:
            del block["atom_site_anisotrop"]

    taken = take_category_rows(atom_site, keep_rows) if len(removed_rows) else atom_site
    # rows of model 1 in the filtered category
    kept_model_1 = np.flatnonzero(_cif_model_1(taken))
    for name in ("label_alt_id", "pdbx_auth_alt_id"):
        if name in taken:
            values = np.char.strip(taken[name].as_array(str)[kept_model_1])
            _blank_alt_column(taken, name, kept_model_1[~np.isin(values, _BLANK_ALT_IDS)])
    block["atom_site"] = taken
    cif.write(str(out_path))


def _write_pdb(lines: list[str], atoms: _Atoms, selection: _Selection, out_path: Path) -> None:
    keep = selection.keep
    end = _pdb_model_1_end(lines)
    keep_line = {int(row): bool(k) for row, k in zip(atoms.rows, keep)}
    removed_serials = {lines[int(row)][6:11].strip() for row in atoms.rows[~keep]}
    present = {atoms.identity(i) for i in range(len(atoms))}
    kept = {atoms.identity(i) for i in np.flatnonzero(keep)}

    def blank_alt(line: str, column: int) -> str:
        return line[:column] + " " + line[column + 1:] if len(line) > column else line

    out: list[str] = []
    current = True
    dropped_links = 0
    for i, line in enumerate(lines):
        record = line[:6]
        if i < end and record in ("ATOM  ", "HETATM"):
            current = keep_line[i]
            if current:
                out.append(blank_alt(line, 16))
            continue
        if i < end and record.strip() in _PDB_ATOM_DETAIL_RECORDS:
            if current:
                out.append(blank_alt(line, 16))
            continue
        if record == "LINK  ":
            (first, alt_1), (second, alt_2) = _pdb_link_partners(line)
            if not (
                _keep_partner(first, alt_1, present, kept, selection.chosen)
                and _keep_partner(second, alt_2, present, kept, selection.chosen)
            ):
                dropped_links += 1
                continue
            out.append(blank_alt(blank_alt(line, 16), 46))
            continue
        if record == "CONECT" and removed_serials:
            text = line.rstrip("\r\n")
            ending = line[len(text):]
            fields = [text[start:start + 5] for start in range(6, 31, 5)]
            if fields[0].strip() in removed_serials:
                continue
            partners = [f for f in fields[1:] if f.strip() and f.strip() not in removed_serials]
            if len(partners) != sum(1 for f in fields[1:] if f.strip()):
                if not partners:
                    continue
                line = "CONECT" + fields[0] + "".join(f.strip().rjust(5) for f in partners) + ending
            out.append(line)
            continue
        out.append(line)
    if dropped_links:
        logger.add(
            "LINK records of a dropped alternate location removed",
            level="WARNING",
            dropped_record_count=dropped_links,
            code=EventCode.ALTLOC_LINKS_REMOVED,
        )
    with open(out_path, "w", encoding="utf-8", errors="surrogateescape", newline="") as handle:
        handle.write("".join(out))


# --------- entry point ---------
def select_conformers(structure_path: str | Path, suffix: str, output_dir: str | Path) -> str:
    """Single-conformer copy of the input (module docstring), written to
    <output_dir>/altlocs/<stem>.<suffix>. Returns its path, or the input path
    unchanged when model 1 has no altloc labels and no unlabelled
    alternative is removed (no copy is written)."""

    path = Path(structure_path)
    if suffix == "cif":
        cif = pdbx.CIFFile.read(str(path))
        if "atom_site" not in cif.block:
            return str(path)
        atoms, use_auth = _read_cif(cif.block)
        lines: list[str] = []
    else:
        # surrogateescape: bytes that are not UTF-8 are written back unchanged
        with open(path, encoding="utf-8", errors="surrogateescape", newline="") as handle:
            lines = handle.read().splitlines(keepends=True)
        atoms = _read_pdb(lines)
        use_auth = True

    selection = _select(atoms)
    if not selection.labelled_position_count and selection.keep.all():
        logger.add("Input has no alternate locations or unlabelled alternatives, used as it is")
        return str(path)

    out_path = altlocs_dir(output_dir) / f"{path.stem}.{suffix}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == "cif":
        _write_cif(cif, atoms, selection, use_auth, out_path)
    else:
        _write_pdb(lines, atoms, selection, out_path)

    logger.add(
        "Single conformer selected",
        altloc_position_count=selection.labelled_position_count,
        group_count=selection.group_count,
        multi_position_group_count=selection.multi_group_count,
        tie_count=selection.tie_count,
        microheterogeneous_position_count=selection.microheterogeneous_count,
        removed_atom_count=selection.removed_count,
        single_conformer_path=str(out_path),
    )
    return str(out_path)

"""PDB result finalization: formal charges, occupancy, residue identity
restore, B-factors, the input ANISOU records, TER records, atom serials and
CONECT, the input LINK records (with CONECT for metal coordination), the input
CRYST1 and SCALEn records and the END record.
Only fixed columns of the records are rewritten.
Called by services.output_finalizer.OutputFinalizer."""

from pathlib import Path
from typing import Any

import biotite.structure.io.pdb as pdb
from biotite.structure.io.pdb.hybrid36 import decode_hybrid36, encode_hybrid36

from hydra_workflow.services.input_metadata import (
    CRYSTAL_RECORDS,
    PDB_ANISOU_VALUES,
    PDB_LINK_NAMES,
    PDB_LINK_RECORD,
    PDB_TER_RECORD,
    PDB_RESIDUE_FIELDS,
    pdb_link_same_copy,
)
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.metal_protonation.data import METAL_CLASS
from hydra_workflow.services.output_finalizer_shared import (
    AtomKey,
    BFactorLookup,
    BondEntry,
    OccupancyLookup,
    ResidueLookup,
    atom_key,
    heavy_parents,
    match_b_factors,
    match_charge_sources,
    match_charges,
    match_occupancies,
    original_residues,
    residue_key,
)


# PDB fixed columns of the atom serial (ATOM/HETATM/TER), the occupancy
# (ATOM/HETATM, columns 55-60), the formal charge (columns 79-80) and the
# CONECT fields
_SERIAL = slice(6, 11)
_OCCUPANCY = slice(54, 60)
_B_FACTOR = slice(60, 66)
_CHARGE = slice(78, 80)
# chainID, resSeq and iCode of ATOM/HETATM/TER records
_CHAIN_ID = slice(21, 22)
_RES_SEQ = slice(22, 26)
_INS_CODE = slice(26, 27)
_CONECT_FIELDS = range(6, 31, 5)
_ELEMENT = slice(76, 78)
# header records the LINK records follow, coordinate section records they precede
_HEADER_BEFORE_LINK = ("HEADER", "OBSLTE", "TITLE", "SPLIT", "CAVEAT", "COMPND", "SOURCE",
                "KEYWDS", "EXPDTA", "NUMMDL", "MDLTYP", "AUTHOR", "REVDAT", "SPRSDE",
                "JRNL", "REMARK", "DBREF", "DBREF1", "DBREF2", "SEQADV", "SEQRES",
                "MODRES", "HET", "HETNAM", "HETSYN", "FORMUL", "HELIX", "SHEET",
                "SSBOND")


def finalize_pdb(
    path: Path,
    charge_lookup: dict[AtomKey, int] | None,
    residue_lookup: ResidueLookup | None = None,
    b_factor_lookup: BFactorLookup | None = None,
    crystal_records: list[str] | None = None,
    source_lookup: dict[AtomKey, int] | None = None,
    anisotrop_lookup: dict[AtomKey, str] | None = None,
    bonds: list[BondEntry] | None = None,
    occupancy_lookup: OccupancyLookup | None = None,
    link_records: list[str] | None = None,
    ter_records: list[str] | None = None,
) -> list[int] | None:
    """Returns the charge source code per atom of the first model when
    source_lookup is given, else None. crystal_records: the input's CRYST1 and
    SCALEn lines (input_metadata/cryst1.pdb). anisotrop_lookup: the input's ANISOU
    columns 29-70 per original atom key. bonds: the final bond list, used for
    the hydrogen B-factors and occupancies. occupancy_lookup: input occupancy
    per original atom key; None (no atom_b_factors.json or a version 1 file
    of an older run) writes 1.00, as HYDRA did before the occupancy was captured.
    link_records, ter_records: the input's LINK and TER lines
    (input_metadata/pdb_records.pdb); None or [] writes no LINK and metal
    CONECT, or no TER records. END is always written."""

    pdb_file = pdb.PDBFile.read(str(path))
    lines = pdb_file.lines

    # parse the file before any line is changed
    models = _parse_models_pdb(pdb_file) if (
        charge_lookup is not None
        or residue_lookup is not None
        or b_factor_lookup is not None
        or occupancy_lookup is not None
        or source_lookup is not None
        or anisotrop_lookup is not None
    ) else []
    charge_sources = None
    if source_lookup is not None and models:
        _, atoms = models[0]
        charge_sources = match_charge_sources(
            [
                atom_key(*fields)
                for fields in zip(
                    atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
                )
            ],
            atoms.element,
            source_lookup,
        )
    if charge_lookup is not None:
        _write_formal_charges_pdb(lines, models, charge_lookup)
    if residue_lookup is not None:
        _restore_residue_identity_pdb(lines, models, residue_lookup)
    if b_factor_lookup is not None:
        # matched by the original identity the restore wrote
        _set_b_factors_pdb(lines, models, residue_lookup, b_factor_lookup, bonds)
    if occupancy_lookup is not None:
        _set_occupancies_pdb(lines, models, residue_lookup, occupancy_lookup, bonds)
    else:
        _set_full_occupancy_pdb(lines)
    if anisotrop_lookup is not None:
        # inserts lines, so after every step that uses the line indices of models
        _insert_anisou_pdb(lines, models, residue_lookup, anisotrop_lookup)
    if ter_records:
        # matched by the original identity the restore wrote; before the
        # renumbering, as a TER record takes a serial
        _insert_ter_pdb(lines, ter_records)
    _renumber_serials_pdb(lines)
    if link_records:
        # needs the final serials for the CONECT records
        _set_link_records_pdb(lines, link_records)
    if crystal_records:
        _set_crystal_records_pdb(lines, crystal_records)
    lines[:] = [line for line in lines if line[:6].strip() != "END"]
    lines.append("END".ljust(80))

    pdb_file.write(str(path))
    return charge_sources


def _residue_fields(line: str) -> tuple[str, str, str, str]:
    """resName, chainID, resSeq and iCode of an ATOM/HETATM/TER record, as written"""

    text = line.ljust(80)[PDB_RESIDUE_FIELDS]
    return text[0:3].strip(), text[4].strip(), text[5:9].strip(), text[9].strip()


def _atom_fields(line: str) -> tuple[str, str, str, str, str]:
    """chainID, resSeq, iCode, resName and atom name of an ATOM/HETATM record, as written"""

    res_name, chain, res_seq, ins_code = _residue_fields(line)
    return chain, res_seq, ins_code, res_name, line[12:16].strip()


def _insert_ter_pdb(lines: list[str], ter_records: list[str]) -> None:
    """A TER record (residue fields of the atom before it, serial set by the
    renumbering) after the last ATOM/HETATM record, and its ANISOU record, of
    each residue an input TER record names, in every model. The residue is
    matched by the original identity the restore wrote."""

    wanted = {_residue_fields(line) for line in ter_records}
    # (model, residue) -> index of the last line of the residue
    last_line: dict[tuple[int, tuple[str, str, str, str]], int] = {}
    model = 0
    residue = None
    for i, line in enumerate(lines):
        record = line[:6].strip()
        if record == "MODEL":
            model += 1
            residue = None
        elif record in ("ATOM", "HETATM"):
            residue = _residue_fields(line)
            if residue in wanted:
                last_line[(model, residue)] = i
        elif record == "ANISOU" and residue in wanted:
            last_line[(model, residue)] = i
        else:
            residue = None

    for i in sorted(last_line.values(), reverse=True):
        atom = next(lines[j] for j in range(i, -1, -1) if lines[j][:6] in ("ATOM  ", "HETATM"))
        lines.insert(i + 1, (PDB_TER_RECORD + " " * 11 + atom.ljust(80)[PDB_RESIDUE_FIELDS]).ljust(80))
    found = {residue for _, residue in last_line}
    logger.add(
        "TER records written",
        record_count=len(last_line),
        unmatched_input_ter_count=len(wanted - found),
    )


def _set_link_records_pdb(lines: list[str], link_records: list[str]) -> None:
    """The input LINK records whose two partner atoms are in model 1 of the
    result, verbatim and in their order, after the header records (before
    CRYST1 and the coordinates); for those with a metal partner and the same
    symmetry operator on both sides, CONECT records between the two atoms,
    unless they are already bonded. Partners are matched by the original
    identity the restore wrote; any LINK record already in the file is removed."""

    serials: dict[tuple[str, str, str, str, str], int | None] = {}
    elements: dict[int, str] = {}
    for line in lines:
        record = line[:6].strip()
        if record == "ENDMDL":
            break
        if record not in ("ATOM", "HETATM"):
            continue
        key = _atom_fields(line)
        serial = _decode_serial(line[_SERIAL])
        # an identity on two atoms cannot be linked
        serials[key] = None if key in serials else serial
        if serial is not None:
            elements[serial] = line.ljust(80)[_ELEMENT].strip().upper()

    kept: list[str] = []
    metal_pairs: list[tuple[int, int]] = []
    for line in link_records:
        atom_1, atom_2 = (serials.get(key) for key in _link_partner_fields(line))
        if atom_1 is None or atom_2 is None:
            continue
        kept.append(line)
        if pdb_link_same_copy(line) and (
            elements.get(atom_1) in METAL_CLASS or elements.get(atom_2) in METAL_CLASS
        ):
            metal_pairs.append((atom_1, atom_2))

    lines[:] = [line for line in lines if line[:6] != PDB_LINK_RECORD]
    position = next(
        (i for i, line in enumerate(lines) if line[:6].strip() not in _HEADER_BEFORE_LINK),
        len(lines),
    )
    lines[position:position] = kept
    added = _add_conect_pairs_pdb(lines, metal_pairs)
    logger.add(
        "Input LINK records written",
        record_count=len(kept),
        dropped_record_count=len(link_records) - len(kept),
        metal_conect_bond_count=added,
    )


def _link_partner_fields(line: str) -> list[tuple[str, str, str, str, str]]:
    """chainID, resSeq, iCode, resName and atom name of both partners of a LINK
    record, as written (the layout of _atom_fields)"""

    line = line.ljust(80)
    return [
        (
            line[name.start + 9].strip(),
            line[name.start + 10:name.start + 14].strip(),
            line[name.start + 14].strip(),
            line[name.start + 5:name.start + 8].strip(),
            line[name].strip(),
        )
        for name in PDB_LINK_NAMES
    ]


def _add_conect_pairs_pdb(lines: list[str], pairs: list[tuple[int, int]]) -> int:
    """Add atom serial pairs to the CONECT records, both directions, unless
    already there. The CONECT records are rewritten only when a pair is
    added: per atom in serial order, its partners in their order (new ones
    last), at most four per record. Returns the number of added pairs."""

    partners: dict[int, list[int]] = {}
    for line in lines:
        if line[:6] != "CONECT":
            continue
        fields = [_decode_serial(line.ljust(31)[start:start + 5]) for start in _CONECT_FIELDS]
        if fields[0] is None:
            continue
        partners.setdefault(fields[0], []).extend(f for f in fields[1:] if f is not None)

    added = 0
    for a, b in pairs:
        if b in partners.get(a, []) and a in partners.get(b, []):
            continue
        for center, partner in ((a, b), (b, a)):
            if partner not in partners.setdefault(center, []):
                partners[center].append(partner)
        added += 1
    if not added:
        return 0

    position = next(
        (i for i, line in enumerate(lines) if line[:6] in ("CONECT", "MASTER")),
        len(lines),
    )
    records = []
    for center in sorted(partners):
        bonded = partners[center]
        for start in range(0, len(bonded), 4):
            records.append(
                "CONECT" + _serial_text(center)
                + "".join(_serial_text(p) for p in bonded[start:start + 4])
            )
    lines[:] = [line for line in lines if line[:6] != "CONECT"]
    lines[position:position] = records
    return added


def _set_crystal_records_pdb(lines: list[str], records: list[str]) -> None:
    """The input's CRYST1 and SCALEn lines, verbatim and in their order,
    before the first MODEL / ATOM / HETATM record. Any CRYST1 or SCALEn
    already in the file is removed; no other line changes."""

    replaced = sum(1 for line in lines if line[:6] in CRYSTAL_RECORDS)
    lines[:] = [line for line in lines if line[:6] not in CRYSTAL_RECORDS]
    position = next(
        (
            i for i, line in enumerate(lines)
            if line[:6].strip() in ("MODEL", "ATOM", "HETATM")
        ),
        len(lines),
    )
    lines[position:position] = records
    logger.add(
        "Input CRYST1 and SCALE records written",
        records=[line[:6] for line in records],
        line_index=position,
        replaced_count=replaced,
    )


def _parse_models_pdb(pdb_file: pdb.PDBFile) -> list[tuple[list[int], Any]]:
    """(line indices of the ATOM/HETATM records, parsed atoms) per model"""

    lines = pdb_file.lines
    models: list[list[int]] = []
    current: list[int] | None = None
    for i, line in enumerate(lines):
        record = line[:6].strip()
        if record == "MODEL":
            current = []
            models.append(current)
        elif record == "ENDMDL":
            current = None
        elif record in ("ATOM", "HETATM"):
            if current is None:
                current = []
                models.append(current)
            current.append(i)

    parsed = []
    for model, line_indices in enumerate(models, start=1):
        atoms = pdb_file.get_structure(model=model, altloc="all")
        if atoms.array_length() != len(line_indices):
            raise ValueError(
                f"Model {model}: parsed {atoms.array_length()} atoms "
                f"but found {len(line_indices)} ATOM/HETATM records"
            )
        parsed.append((line_indices, atoms))
    return parsed


def _write_formal_charges_pdb(
    lines: list[str],
    models: list[tuple[list[int], Any]],
    charge_lookup: dict[AtomKey, int],
) -> None:
    """Formal charge in columns 79-80 ("1+", "2-", blank for 0) of every
    ATOM/HETATM record. Only these columns are rewritten, so atom ids,
    occupancy, B-factor and CONECT records stay as they are."""

    for line_indices, atoms in models:
        keys = [
            atom_key(*fields)
            for fields in zip(
                atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
            )
        ]
        charges = match_charges(keys, atoms.element, charge_lookup)
        for i, charge in zip(line_indices, charges):
            text = "  " if charge == 0 else f"{abs(charge)}{'+' if charge > 0 else '-'}"
            line = lines[i]
            lines[i] = line[:_CHARGE.start].ljust(_CHARGE.start) + text + line[_CHARGE.stop:]


def _restore_residue_identity_pdb(
    lines: list[str],
    models: list[tuple[list[int], Any]],
    lookup: ResidueLookup,
) -> None:
    """Original chainID, resSeq and iCode of every ATOM/HETATM record,
    and of each TER record (from the atom record before it). Only these
    columns are rewritten."""

    for line_indices, atoms in models:
        keys = [
            residue_key(*fields)
            for fields in zip(atoms.chain_id, atoms.res_id, atoms.ins_code)
        ]
        for i, original in zip(line_indices, original_residues(keys, lookup)):
            if original is not None:
                lines[i] = _set_residue_fields(
                    lines[i],
                    original["auth_asym_id"],
                    int(original["auth_seq_id"]),
                    original["pdbx_PDB_ins_code"],
                )

    previous_atom: str | None = None
    for i, line in enumerate(lines):
        record = line[:6].strip()
        if record in ("ATOM", "HETATM"):
            previous_atom = line
        elif record == "TER" and previous_atom is not None and line[_RES_SEQ].strip():
            lines[i] = (
                line[:_CHAIN_ID.start].ljust(_CHAIN_ID.start)
                + previous_atom[_CHAIN_ID.start:_INS_CODE.stop]
                + line[_INS_CODE.stop:]
            )


def _set_residue_fields(line: str, chain_id: str, res_seq: int, ins_code: str) -> str:
    if len(chain_id) > 1 or len(ins_code) > 1:
        raise ValueError(
            f"Residue {chain_id} {res_seq}{ins_code} does not fit the PDB format"
        )
    # a blank PDB chainID is stored as an empty string in the input metadata
    chain_id = chain_id or " "
    res_text = str(res_seq) if res_seq < 0 else encode_hybrid36(res_seq, 4)
    if len(res_text) > 4:
        raise ValueError(f"Residue number {res_seq} does not fit the PDB format")
    return (
        line[:_CHAIN_ID.start].ljust(_CHAIN_ID.start)
        + chain_id
        + res_text.rjust(4)
        + (ins_code or " ")
        + line[_INS_CODE.stop:]
    )


def _set_b_factors_pdb(
    lines: list[str],
    models: list[tuple[list[int], Any]],
    residue_lookup: ResidueLookup | None,
    lookup: BFactorLookup,
    bonds: list[BondEntry] | None,
) -> None:
    """TempFactor (columns 61-66) from the input (see match_b_factors).
    Atoms are matched by the original identity the residue restore wrote,
    hydrogen parents by the internal keys the models were parsed with. Only
    these columns are rewritten."""

    for line_indices, atoms in models:
        keys = _original_keys_pdb(atoms, residue_lookup)
        parents = heavy_parents(
            [
                atom_key(*fields)
                for fields in zip(
                    atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
                )
            ],
            atoms.element,
            bonds,
        ) if bonds is not None else None
        values = match_b_factors(keys, atoms.element, lookup, parents)
        too_wide = 0
        for i, value in zip(line_indices, values):
            text = f"{value:6.2f}"
            if len(text) > 6:
                too_wide += 1
                text = f"{0.0:6.2f}"
            line = lines[i]
            lines[i] = line[:_B_FACTOR.start].ljust(_B_FACTOR.start) + text + line[_B_FACTOR.stop:]
        if too_wide:
            logger.add(
                "B-factors too wide for the PDB format, written as 0.00",
                level="WARNING",
                atom_count=too_wide,
                code=EventCode.OUTPUT_BFACTORS_TOO_WIDE,
            )


def _set_occupancies_pdb(
    lines: list[str],
    models: list[tuple[list[int], Any]],
    residue_lookup: ResidueLookup | None,
    lookup: OccupancyLookup,
    bonds: list[BondEntry] | None,
) -> None:
    """Occupancy (columns 55-60) from the input (see match_occupancies),
    matched as in _set_b_factors_pdb. Only these columns are rewritten."""

    for line_indices, atoms in models:
        keys = _original_keys_pdb(atoms, residue_lookup)
        parents = heavy_parents(
            [
                atom_key(*fields)
                for fields in zip(
                    atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
                )
            ],
            atoms.element,
            bonds,
        ) if bonds is not None else None
        values = match_occupancies(keys, atoms.element, lookup, parents)
        for i, value in zip(line_indices, values):
            line = lines[i]
            lines[i] = (
                line[:_OCCUPANCY.start].ljust(_OCCUPANCY.start)
                + f"{value:6.2f}"
                + line[_OCCUPANCY.stop:]
            )


def _original_keys_pdb(atoms: Any, residue_lookup: ResidueLookup | None) -> list[AtomKey | None]:
    """Atom key per atom in the original identity the residue restore wrote."""

    keys: list[AtomKey | None] = []
    for chain, res_id, ins, res_name, atom_name in zip(
        atoms.chain_id, atoms.res_id, atoms.ins_code, atoms.res_name, atoms.atom_name
    ):
        key = residue_key(chain, res_id, ins)
        original = (
            residue_lookup.get(key)
            if residue_lookup is not None and key is not None
            else None
        )
        if original is not None:
            chain = original["auth_asym_id"]
            res_id = original["auth_seq_id"]
            ins = original["pdbx_PDB_ins_code"]
        keys.append(atom_key(chain, res_id, ins, res_name, atom_name))
    return keys


def _insert_anisou_pdb(
    lines: list[str],
    models: list[tuple[list[int], Any]],
    residue_lookup: ResidueLookup | None,
    lookup: dict[AtomKey, str],
) -> None:
    """An ANISOU record right after each ATOM/HETATM record whose original
    identity has input data: columns 29-70 verbatim from the input, the
    serial and atom/residue fields (columns 7-27) and element and charge
    (columns 77-80) from the atom record."""

    insertions: list[tuple[int, str]] = []
    matched: set[AtomKey] = set()
    for line_indices, atoms in models:
        for i, key in zip(line_indices, _original_keys_pdb(atoms, residue_lookup)):
            if key not in lookup:
                continue
            matched.add(key)
            atom_line = lines[i].ljust(80)
            insertions.append((
                i + 1,
                "ANISOU" + atom_line[6:PDB_ANISOU_VALUES.start] + lookup[key]
                + " " * 6 + atom_line[76:80],
            ))
    for position, line in reversed(insertions):
        lines.insert(position, line)
    logger.add(
        "Input anisotropic data written",
        record_count=len(insertions),
        unmatched_input_atom_count=len(lookup) - len(matched),
    )


def _renumber_serials_pdb(lines: list[str]) -> None:
    # renumber atom and TER serials 1..N in file order (restarting per model);
    # an ANISOU record gets the serial of its atom
    old_to_new: dict[int, int] = {}
    ambiguous: set[int] = set()
    in_first_model = True
    serial = 0
    for i, line in enumerate(lines):
        record = line[:6].strip()
        if record == "MODEL":
            serial = 0
        elif record == "ENDMDL":
            in_first_model = False
        elif record in ("ATOM", "HETATM"):
            serial += 1
            old = _decode_serial(line[_SERIAL])
            if in_first_model and old is not None:
                if old in old_to_new:
                    ambiguous.add(old)
                old_to_new[old] = serial
            lines[i] = _replace_field(line, _SERIAL, serial)
        elif record == "ANISOU":
            # the serial of the atom record before it
            lines[i] = _replace_field(line, _SERIAL, serial)
        elif record == "TER":
            # a TER record takes the serial after the last atom of its chain
            serial += 1
            lines[i] = _replace_field(line, _SERIAL, serial)

    # CONECT records reference atom serials, remap them to the new ones
    for i, line in enumerate(lines):
        if line[:6] != "CONECT":
            continue
        for start in _CONECT_FIELDS:
            field = slice(start, start + 5)
            old = _decode_serial(line[field])
            if old is None:
                continue
            if old in ambiguous or old not in old_to_new:
                raise ValueError(
                    f"CONECT record references atom serial {old}, which is "
                    "missing or not unique: cannot remap it"
                )
            line = _replace_field(line, field, old_to_new[old])
        # PDBFile.read pads lines to 80 columns, CONECT records are written unpadded
        lines[i] = line.rstrip()


def _set_full_occupancy_pdb(lines: list[str]) -> None:
    """Occupancy 1.00 on every ATOM/HETATM record (no input occupancies:
    recompute of a run with a version 1 atom_b_factors.json). Only columns
    55-60 are rewritten."""

    for i, line in enumerate(lines):
        if line[:6].strip() in ("ATOM", "HETATM"):
            lines[i] = (
                line[:_OCCUPANCY.start].ljust(_OCCUPANCY.start)
                + f"{1.0:6.2f}"
                + line[_OCCUPANCY.stop:]
            )


def _decode_serial(text: str) -> int | None:
    text = text.strip()
    return decode_hybrid36(text) if text else None


def _serial_text(value: int) -> str:
    return encode_hybrid36(value, 5).rjust(5)


def _replace_field(line: str, field: slice, value: int | None) -> str:
    width = field.stop - field.start
    text = " " * width if value is None else encode_hybrid36(value, width).rjust(width)
    return line[:field.start].ljust(field.start) + text + line[field.stop:]

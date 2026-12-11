"""Formal charges and hydrogens at metal-binding sites (empirical rules).

The rules are in services/metal_protonation (registry: rules.py) and are
documented in docs/metal_rules/metal_protonation_rules.pdf.

- MetalService.assign_formal_charges_to_metal_sites: step of MainRunner._run_steps
  after the protein formal charges and before the final Hydride step. It
  changes the charges of metal-binding groups only (rules D, P, W, L), in the
  convention of the protein step (HID = ND1 +1 / NE2 -1), marks the changed
  atoms with the charge source "Empirical rule" and applies probable
  side-chain flips at metal sites (rule P10): the atoms of a pair exchange
  their positions in the source structure of the Hydride step, and the input
  B-factors (with the occupancies), anisotropic data and _struct_conn rows
  saved in input_metadata/ follow the positions.
- Metal ions with an input occupancy below MIN_METAL_OCCUPANCY (from
  input_metadata/atom_b_factors.json, version 2) are not metal centres (rule
  D6), in both functions; with a version 1 file every ion is used.
- Crystal structures (rule D7): the unit cell and space group of the input
  (input_metadata/cryst1.pdb or preserved_blocks.cif) add contacts of the
  donors of the model with symmetry copies of the metals, in both functions;
  metal_sites.json marks them with the operator.
- place_metal_site_hydrogens: called by HydrideService.add_hs_with_hydride (run
  and recompute) after the hydrogens have been added; turns the hydrogens of
  metal-bound donors away from the metal (rule H1) and reports the ones that
  still point at it (rule H2).

Every changed charge is logged (INFO), every flip and every decision to
review is logged as a WARNING. The audit trail of a structure with metals is
written to formal_charges/metal_sites.json (schema in _write_audit).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io as strucio
import biotite.structure.io.pdbx as pdbx

from hydra_workflow.services.charge_sources import EMPIRICAL_RULE
from hydra_workflow.services.covalent_anchors import anchored_group_atoms
from hydra_workflow.services.histidine_tautomers import histidine_rings
from hydra_workflow.services.hydride_warnings import original_identity
from hydra_workflow.output_layout import (
    atom_anisotrop_path,
    atom_b_factors_path,
    cryst1_path,
    formal_charges_dir,
    pdb_records_path,
    preserved_blocks_path,
    residue_map_path,
)
from hydra_workflow.services.input_metadata import (
    load_atom_occupancies,
    load_residue_lookup,
    normalize_ins_code,
    PDB_LINK_NAMES,
    PDB_LINK_RECORD,
    pdb_link_partners,
    struct_conn_partners,
)
from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.metal_protonation import (
    RULES,
    assign_metal_site_charges,
    check_metal_site_hydrogens,
    load_crystal_symmetry,
    metal_aware_partial_charges,
    metal_contacts,
    orient_metal_site_hydrogens,
)
from hydra_workflow.services.metal_protonation.core import HYDROGEN_ELEMENTS
from hydra_workflow.services.metal_protonation.data import DEFAULT_MIN_H_ANGLE, METAL_CLASS
from hydra_workflow.services.metal_protonation.symmetry import CrystalSymmetry

METAL_SITES_FILENAME = "metal_sites.json"
METAL_SITES_VERSION = 2

# PDB ATOM/HETATM columns 31-66: x, y, z, occupancy, B-factor
_PDB_POSITION_COLUMNS = slice(30, 66)
_CIF_POSITION_COLUMNS = ("Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv")


def load_short_to_original(chain_id_map_path: str | Path | None) -> dict[str, str]:
    """1-character chain IDs of a remapped structure -> original chain IDs"""

    if not chain_id_map_path or not Path(chain_id_map_path).is_file():
        return {}
    with open(chain_id_map_path, "r", encoding="utf-8") as file:
        return json.load(file).get("short_to_original", {}) or {}


def is_neutron_structure(structure_path: str | Path) -> bool:
    """True if the experimental method of the input includes neutron diffraction"""

    path = Path(structure_path)
    try:
        if path.suffix.lower() in (".cif", ".mmcif"):
            block = pdbx.CIFFile.read(str(path)).block
            if "exptl" not in block or "method" not in block["exptl"]:
                return False
            methods = block["exptl"]["method"].as_array(str)
        else:
            with open(path, "r", encoding="utf-8", errors="replace") as file:
                methods = [line[10:].strip() for line in file if line.startswith("EXPDTA")]
    except Exception as exc:
        logger.add_exception(exc, message="Experimental method of the input could not be read")
        return False
    return any("NEUTRON" in str(method).upper() for method in methods)


def crystal_symmetry(output_dir: str | Path) -> CrystalSymmetry | None:
    """CrystalSymmetry of the input (rule D7) from input_metadata/cryst1.pdb (PDB
    input) or preserved_blocks.cif (CIF input); None for a structure without a
    crystal cell or space group, or when the cell cannot be read (logged)."""

    try:
        symmetry = load_crystal_symmetry(cryst1_path(output_dir), preserved_blocks_path(output_dir))
    except Exception as exc:
        logger.add_exception(exc, message="Unit cell of the input could not be read; "
                                          "symmetry copies of metals not considered")
        return None
    if symmetry is not None:
        logger.add("Symmetry copies of metals considered", crystal_symmetry=repr(symmetry))
    return symmetry


class _Identity:
    """Original identity (chain, number, insertion code) of atoms of the
    workflow's internal structure, as the user sees them."""

    def __init__(self, atoms: Any, short_to_original: dict[str, str], output_dir: str | Path) -> None:
        self.atoms = atoms
        self.short_to_original = short_to_original
        self.residue_lookup = load_residue_lookup(residue_map_path(output_dir))

    def residue(self, i: int) -> tuple[str, int, str]:
        return original_identity(
            str(self.atoms.chain_id[i]),
            int(self.atoms.res_id[i]),
            normalize_ins_code(self.atoms.ins_code[i]),
            self.short_to_original,
            self.residue_lookup,
        )

    def fields(self, i: int) -> dict[str, object]:
        chain, number, ins_code = self.residue(i)
        return {
            **original_residue_fields(str(self.atoms.res_name[i]), chain, number, ins_code),
            "atom_name": str(self.atoms.atom_name[i]),
        }

    def key(self, i: int) -> tuple[str, int, str, str, str]:
        """Key of input_metadata/atom_b_factors.json and atom_anisotrop.json"""
        chain, number, ins_code = self.residue(i)
        return (chain, number, ins_code, str(self.atoms.res_name[i]), str(self.atoms.atom_name[i]))

    def metal_occupancy(self, output_dir: str | Path) -> np.ndarray | None:
        """Input occupancy of the metal atoms (1.0 for every other atom and
        for metals not found), from input_metadata/atom_b_factors.json. The
        structure after PDBFixer has occupancy 1.00 everywhere, so the input
        value is matched by the original identity. None without a version 2
        file (every metal is used)."""

        lookup = load_atom_occupancies(atom_b_factors_path(output_dir))
        if lookup is None:
            return None
        occupancy = np.ones(self.atoms.array_length(), dtype=float)
        elements = np.char.upper(self.atoms.element.astype(str))
        for i in np.flatnonzero(np.isin(elements, list(METAL_CLASS))):
            value = lookup.get(self.key(int(i)))
            if value is not None:
                occupancy[i] = value
        return occupancy

    def label(self, i: int) -> str:
        """chain/RES number[ins]/ATOM, e.g. A/HIS 94/NE2"""
        return f"{self.residue_label(i)}/{self.atoms.atom_name[i]}"

    def metal_label(self, i: int, symmetry: str | None) -> str:
        """label of a metal; of a symmetry copy (rule D7) with its operator"""
        return self.label(i) if symmetry is None else f"{self.label(i)} [{symmetry}]"

    def residue_label(self, i: int) -> str:
        chain, number, ins_code = self.residue(i)
        return f"{chain}/{self.atoms.res_name[i]} {number}{ins_code}"


#: Public name of the identity helper, shared with services/covalent_services.py
Identity = _Identity


class MetalService:
    """Formal charges of metal-binding groups (empirical rules, see module docstring)."""

    def __init__(self, output_dir: str, ccd_path: str | None = None) -> None:
        self.output_dir = Path(output_dir)
        # pinned CCD: radical centres of hetero residues carry no hydrogen (rule L11),
        # partner components of the covalent anchors (rule P12)
        self.ccd_path = ccd_path

    def assign_formal_charges_to_metal_sites(
        self,
        structure_path: str,
        formal_charges_arr: list[float] | np.ndarray,
        pH: float,
        input_structure_path: str,
        charge_sources: list[int] | np.ndarray | None = None,
        chain_id_map_path: str | None = None,
    ) -> dict[str, object]:
        """Charges of metal-binding groups for the source structure of the final Hydride step.

        structure_path: that source structure (hydride/protein_w_hs_on_ligands.*);
        formal_charges_arr and charge_sources are in its atom order.
        input_structure_path: the input of the run (experimental method).
        Returns formal_charges, charge_sources (updated copies), changed_atom_count,
        flip_count and metal_sites_path (None without metals).
        """

        logger.add("Assigning formal charges to metal sites")

        charges = np.asarray(formal_charges_arr, dtype=float).copy()
        codes = None if charge_sources is None else np.asarray(charge_sources, dtype=int).copy()
        unchanged = {
            "formal_charges": charges,
            "charge_sources": codes,
            "changed_atom_count": 0,
            "flip_count": 0,
            "metal_sites_path": None,
        }

        try:
            atoms = strucio.load_structure(
                structure_path,
                model=1,
                include_bonds=True,
                extra_fields=["atom_id", "b_factor", "occupancy"],
            )
            if atoms.array_length() != len(charges):
                raise ValueError(
                    f"formal_charges_arr length mismatch: expected {atoms.array_length()}, got {len(charges)}"
                )
            elements = np.char.upper(atoms.element.astype(str))
            heavy_indices = np.flatnonzero(~np.isin(elements, HYDROGEN_ELEMENTS))
            if not np.isin(elements, list(METAL_CLASS)).any():
                logger.add("No metal atoms found; metal-site rules skipped", level="INFO")
                return unchanged

            neutron = is_neutron_structure(input_structure_path)
            heavy = atoms[heavy_indices]
            identity = _Identity(heavy, load_short_to_original(chain_id_map_path), self.output_dir)
            # groups covalently bound to hetero residues keep the charges of the
            # covalent-anchor step and are not flipped (rule P12)
            anchored_atoms, anchored_residues = anchored_group_atoms(heavy, ccd_path=self.ccd_path)
            result = assign_metal_site_charges(
                heavy,
                charges[heavy_indices],
                pH,
                apply_flips=not neutron,
                label=identity.label,
                occupancy=identity.metal_occupancy(self.output_dir),
                symmetry=crystal_symmetry(self.output_dir),
                ccd_path=self.ccd_path,
                anchored_atoms=frozenset(anchored_atoms),
                anchored_residues=frozenset(anchored_residues),
            )

            old = np.rint(charges[heavy_indices]).astype(int)
            changed = np.flatnonzero(result.charges != old)
            charges[heavy_indices] = result.charges
            if codes is not None:
                codes[heavy_indices[changed]] = EMPIRICAL_RULE

            applied = [flip for flip in result.flips if flip.applied]
            if applied:
                swaps = [
                    (int(heavy_indices[a]), int(heavy_indices[b]))
                    for flip in applied
                    for a, b in flip.swap
                ]
                _swap_positions_in_structure(structure_path, atoms.array_length(), swaps)
                _swap_input_metadata(
                    self.output_dir,
                    [(identity.key(a), identity.key(b)) for flip in applied for a, b in flip.swap],
                )

            # charges as formal_charges.npy holds them (neutral His 0/0)
            shown = _ChargesAsWritten(heavy, old, result.charges)
            _log_result(result, identity, old, shown)
            metal_sites_path = formal_charges_dir(self.output_dir) / METAL_SITES_FILENAME
            _write_audit(metal_sites_path, result, identity, heavy_indices, pH, neutron, shown)
        except Exception as exc:
            logger.add_exception(exc, message="Failed to assign formal charges to metal sites")
            raise

        logger.add(
            "Metal-site formal charge assignment completed",
            metal_count=len(result.metals),
            contact_count=len(result.contacts),
            changed_atom_count=int(len(changed)),
            flip_count=len(applied),
            metal_sites_path=str(metal_sites_path),
        )
        return {
            "formal_charges": charges,
            "charge_sources": codes,
            "changed_atom_count": int(len(changed)),
            "flip_count": len(applied),
            "metal_sites_path": str(metal_sites_path),
        }


class _ChargesAsWritten:
    """Charges of the metal step as formal_charges.npy holds them.

    The rules encode HID in the convention of the protein step (ND1 +1 /
    NE2 -1); the final Hydride step (histidine_tautomers.prepare_histidines)
    writes it as ND1 0 / NE2 0 with the H in histidine_tautomers.json. The
    log and metal_sites.json show the written values, so they match
    formal_charges.npy."""

    def __init__(self, atoms: Any, old_charges: np.ndarray, new_charges: np.ndarray) -> None:
        self.old = np.asarray(old_charges, dtype=int).copy()
        self.new = np.asarray(new_charges, dtype=int).copy()
        self.ring_nitrogens: set[int] = set()
        for ring in histidine_rings(atoms):
            pair = [ring["ND1"], ring["NE2"]]
            self.ring_nitrogens.update(pair)
            for charges in (self.old, self.new):
                if tuple(charges[pair]) == (1, -1):
                    charges[pair] = 0

    def application(self, application: Any) -> tuple[int, int]:
        """old and new charge of a rule application as written"""
        if application.atom in self.ring_nitrogens:
            return int(self.old[application.atom]), int(self.new[application.atom])
        return application.old_charge, application.new_charge


def _log_result(
    result: Any, identity: _Identity, old_charges: np.ndarray, shown: _ChargesAsWritten
) -> None:
    """INFO per changed charge (final value as written), WARNING per decision to review"""

    for contact in result.contacts:
        if contact.symmetry is None:
            continue
        logger.add(
            f"Metal site, rule {RULES['D7'].id} ({RULES['D7'].title}): donor bound to a symmetry copy "
            f"of a metal ({contact.distance:.2f} A)",
            level="INFO",
            rule="D7",
            metals=[identity.metal_label(contact.metal, contact.symmetry)],
            **identity.fields(contact.donor),
        )
    final: dict[int, Any] = {}
    for application in result.applications:
        final[application.atom] = application
    for atom, application in sorted(final.items()):
        if int(result.charges[atom]) == int(old_charges[atom]):
            continue
        logger.add(
            f"Formal charge set by the metal-site rule {application.rule} "
            f"({RULES[application.rule].title})",
            level="INFO",
            rule=application.rule,
            old_formal_charge=int(shown.old[atom]),
            new_formal_charge=int(shown.new[atom]),
            metals=[identity.label(m) for m in application.metals],
            detail=application.message,
            **identity.fields(atom),
        )
    for warning in result.warnings:
        fields = identity.fields(warning.atom) if warning.atom is not None else {}
        if warning.rule in ("P10", "P12") and warning.atom is not None:
            fields.pop("atom_name", None)
        logger.add_warning(
            f"Metal site, rule {warning.rule} ({RULES[warning.rule].title}): {warning.message}",
            rule=warning.rule,
            **fields,
        )


def _write_audit(
    path: Path,
    result: Any,
    identity: _Identity,
    heavy_indices: np.ndarray,
    pH: float,
    neutron: bool,
    shown: _ChargesAsWritten,
) -> None:
    """formal_charges/metal_sites.json (version 2)::

        {"version": 2, "pH": 7.0, "neutron_structure": false,
         "metals": [{"atom": "A/ZN 301/ZN", "atom_index": 2310, "element": "ZN",
                     "metal_class": "d/p-block", "oxidation_state": 2, "free_ion": true}],
         "contacts": [{"metal", "donor", "donor_index", "distance", "reference_distance",
                       "reference_source", "donor_type", "min_angle"
                       [, "symmetry", "metal_position"]}],
         "rejected_contacts": [{"metal", "donor", "distance", "reason" [, "symmetry"]}],
         "applications": [{"rule", "rule_title", "atom", "atom_index", "metals",
                           "old_charge", "new_charge", "message"}],
         "flips": [{"residue", "residue_name", "pairs", "metal", "reason", "applied"}],
         "his_states": [{"residue": "A/HIS 94", "state": "HID"}],
         "warnings": [{"rule", "atom", "message"}]}

    Atom labels are chain/RES number/ATOM in the original numbering; atom
    indices are positions in the source structure of the Hydride step (the
    order of formal_charges.npy). old_charge/new_charge are the charges as
    formal_charges.npy holds them: a neutral His ring N is 0 (version 1 wrote
    HID as ND1 +1 / NE2 -1); his_states gives the state the rule P2 sets
    (HID, HIE, HIS- or "HIS (substituted N)").

    A contact with a symmetry copy of the metal (rule D7) has "symmetry", the
    operator that maps the metal of the model ("metal") to the copy, e.g.
    "-y+1/2,x-1/2,z-1/4", and "metal_position", the Cartesian position of the
    copy; a rejected one has "symmetry". Contacts within the model have
    neither key."""

    def index(i: int) -> int:
        return int(heavy_indices[i])

    def rounded(value: float | None) -> float | None:
        return None if value is None or not np.isfinite(value) else round(float(value), 3)

    def symmetry_fields(symmetry: str | None, position: Any = None) -> dict[str, object]:
        if symmetry is None:
            return {}
        fields: dict[str, object] = {"symmetry": symmetry}
        if position is not None:
            fields["metal_position"] = [round(float(x), 3) for x in position]
        return fields

    payload = {
        "version": METAL_SITES_VERSION,
        "pH": pH,
        "neutron_structure": neutron,
        "metals": [
            {
                "atom": identity.label(metal.index),
                "atom_index": index(metal.index),
                "element": metal.element,
                "metal_class": metal.metal_class.value,
                "oxidation_state": metal.oxidation_state,
                "free_ion": metal.free_ion,
            }
            for metal in result.metals
        ],
        "contacts": [
            {
                "metal": identity.label(contact.metal),
                "donor": identity.label(contact.donor),
                "donor_index": index(contact.donor),
                "distance": rounded(contact.distance),
                "reference_distance": rounded(contact.reference_distance),
                "reference_source": contact.reference_source,
                "donor_type": contact.donor_type.value,
                "min_angle": rounded(contact.min_angle),
                **symmetry_fields(contact.symmetry, contact.metal_position),
            }
            for contact in result.contacts
        ],
        "rejected_contacts": [
            {
                "metal": identity.label(metal),
                "donor": identity.label(donor),
                "distance": rounded(distance),
                "reason": reason,
                **symmetry_fields(symmetry),
            }
            for metal, donor, distance, reason, symmetry in result.rejected_contacts
        ],
        "applications": [
            {
                "rule": application.rule,
                "rule_title": RULES[application.rule].title,
                "atom": identity.label(application.atom),
                "atom_index": index(application.atom),
                "metals": [identity.label(m) for m in application.metals],
                "old_charge": shown.application(application)[0],
                "new_charge": shown.application(application)[1],
                "message": application.message,
            }
            for application in result.applications
        ],
        "flips": [
            {
                "residue": identity.residue_label(flip.residue_start),
                "residue_name": flip.res_name,
                "pairs": [
                    [str(identity.atoms.atom_name[a]), str(identity.atoms.atom_name[b])]
                    for a, b in flip.swap
                ],
                "metal": identity.label(flip.metal),
                "reason": flip.reason,
                "applied": flip.applied,
            }
            for flip in result.flips
        ],
        "his_states": [
            {"residue": identity.residue_label(start), "state": state}
            for start, state in sorted(result.his_states.items())
        ],
        "warnings": [
            {
                "rule": warning.rule,
                "atom": None if warning.atom is None else identity.label(warning.atom),
                "message": warning.message,
            }
            for warning in result.warnings
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


# --------- side-chain flips (rule P10): positions follow the atoms ---------
def _swap_positions_in_structure(path: str | Path, atom_count: int, swaps: list[tuple[int, int]]) -> None:
    """Exchange coordinates, occupancy and B-factor of atom pairs in the PDB or
    CIF file (indices in the order biotite reads model 1 of it)"""

    path = Path(path)
    if path.suffix.lower() == ".pdb":
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        records = [i for i, line in enumerate(lines) if line.startswith(("ATOM  ", "HETATM"))]
        if len(records) != atom_count:
            raise ValueError(
                f"{path.name}: {len(records)} ATOM/HETATM records for {atom_count} atoms"
            )
        for a, b in swaps:
            line_a, line_b = lines[records[a]], lines[records[b]]
            lines[records[a]] = line_a[:30] + line_b[_PDB_POSITION_COLUMNS] + line_a[66:]
            lines[records[b]] = line_b[:30] + line_a[_PDB_POSITION_COLUMNS] + line_b[66:]
        path.write_text("".join(lines), encoding="utf-8")
        return

    cif = pdbx.CIFFile.read(str(path))
    atom_site = cif.block["atom_site"]
    if atom_site.row_count != atom_count:
        raise ValueError(f"{path.name}: {atom_site.row_count} atom_site rows for {atom_count} atoms")
    for name in _CIF_POSITION_COLUMNS:
        if name not in atom_site:
            continue
        values = atom_site[name].as_array(str).copy()
        for a, b in swaps:
            values[[a, b]] = values[[b, a]]
        atom_site[name] = pdbx.CIFColumn(pdbx.CIFData(values))
    cif.write(str(path))


def _swap_keyed_entries(path: Path, key_pairs: list[tuple[tuple, tuple]]) -> bool:
    """Exchange the values of atom keys in atom_b_factors.json (B-factor and,
    from version 2, occupancy) / atom_anisotrop.json"""

    if not path.is_file():
        return False
    payload = json.loads(path.read_text(encoding="utf-8"))
    values: dict[tuple, Any] = {}
    for chain, res_id, ins_code, res_name, atom_name, *value in payload.get("atoms", []):
        key = (str(chain), int(res_id), normalize_ins_code(ins_code), str(res_name), str(atom_name))
        values.setdefault(key, value)
    changed = False
    for key_a, key_b in key_pairs:
        value_a, value_b = values.pop(key_a, None), values.pop(key_b, None)
        if value_b is not None:
            values[key_a] = value_b
        if value_a is not None:
            values[key_b] = value_a
        changed = changed or value_a is not None or value_b is not None
    if changed:
        payload["atoms"] = [[*key, *value] for key, value in values.items()]
        path.write_text(json.dumps(payload), encoding="utf-8")
    return changed


def _swap_struct_conn_atoms(path: Path, key_pairs: list[tuple[tuple, tuple]]) -> bool:
    """Exchange atom names of flipped atoms in the saved _struct_conn rows"""

    if not path.is_file():
        return False
    cif = pdbx.CIFFile.read(str(path))
    block = cif.block
    if "struct_conn" not in block:
        return False
    struct_conn = block["struct_conn"]
    partner_names: dict[tuple, str] = {}
    for key_a, key_b in key_pairs:
        partner_names[key_a] = key_b[4]
        partner_names[key_b] = key_a[4]
    changed = False
    for partner in (1, 2):
        partners, use_auth = struct_conn_partners(struct_conn, partner)
        if not use_auth:
            continue  # the flipped atoms are known by their author identity
        columns = [
            name
            for name in (f"ptnr{partner}_label_atom_id", f"ptnr{partner}_auth_atom_id",
                         f"pdbx_ptnr{partner}_auth_atom_id")
            if name in struct_conn
        ]
        updates = {}
        for row, (chain, seq_id, ins_code, comp_id, atom_id) in enumerate(partners):
            try:
                key = (chain, int(seq_id), ins_code, comp_id, atom_id)
            except ValueError:
                continue
            if key in partner_names:
                updates[row] = partner_names[key]
        if not updates:
            continue
        for name in columns:
            values = struct_conn[name].as_array(str).copy()
            for row, atom_name in updates.items():
                values[row] = atom_name
            struct_conn[name] = pdbx.CIFColumn(pdbx.CIFData(values))
        changed = True
    if changed:
        block["struct_conn"] = struct_conn
        cif.write(str(path))
    return changed


def _swap_link_atoms(path: Path, key_pairs: list[tuple[tuple, tuple]]) -> bool:
    """Exchange atom names of flipped atoms in the saved PDB LINK records"""

    if not path.is_file():
        return False
    partner_names: dict[tuple, str] = {}
    for key_a, key_b in key_pairs:
        partner_names[key_a] = key_b[4]
        partner_names[key_b] = key_a[4]
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = False
    for i, line in enumerate(lines):
        if line[:6] != PDB_LINK_RECORD:
            continue
        original = line.rstrip("\r\n")
        text = original.ljust(80)
        for name_field, atom in zip(PDB_LINK_NAMES, pdb_link_partners(text)):
            if atom is None or atom not in partner_names:
                continue
            new = partner_names[atom]
            # same alignment as the old name: column 13 or 14
            new = (" " + new if text[name_field].startswith(" ") and len(new) < 4 else new).ljust(4)
            text = text[:name_field.start] + new + text[name_field.stop:]
            changed = True
        lines[i] = text[:max(len(original), PDB_LINK_NAMES[1].stop)] + line[len(original):]
    if changed:
        path.write_text("".join(lines), encoding="utf-8")
    return changed


def _swap_input_metadata(output_dir: Path, key_pairs: list[tuple[tuple, tuple]]) -> None:
    """Make the input B-factors, anisotropic data, _struct_conn rows and PDB
    LINK records follow the positions of flipped atoms (restored on the result
    by the OutputFinalizer)"""

    for path in (atom_b_factors_path(output_dir), atom_anisotrop_path(output_dir)):
        if _swap_keyed_entries(Path(path), key_pairs):
            logger.add("Input per-atom data of flipped atoms exchanged", path=str(path))
    if _swap_struct_conn_atoms(Path(preserved_blocks_path(output_dir)), key_pairs):
        logger.add("struct_conn rows of flipped atoms updated", path=str(preserved_blocks_path(output_dir)))
    if _swap_link_atoms(Path(pdb_records_path(output_dir)), key_pairs):
        logger.add("LINK records of flipped atoms updated", path=str(pdb_records_path(output_dir)))


# --------- hydrogens at metal sites (rules H1, H2), final Hydride step ---------
def place_metal_site_hydrogens(
    atoms: Any,
    output_dir: str | Path,
    short_to_original: dict[str, str] | None = None,
    ccd_path: str | None = None,
) -> list[int]:
    """Turn the hydrogens of metal-bound donors away from the metal (rule H1)
    and warn about hydrogens that still point at it (rule H2). Changes
    atoms.coord in place; atoms has hydrogens and the formal charge annotation.
    ccd_path: the pinned CCD file, for the radical centres of hetero residues.
    Returns the metal-bound donors (atom indices), whose H the later relax keeps."""

    elements = np.char.upper(atoms.element.astype(str))
    if not np.isin(elements, list(METAL_CLASS)).any():
        return []
    charges = np.asarray(atoms.charge, dtype=float)
    identity = _Identity(atoms, short_to_original or {}, output_dir)
    # ions below MIN_METAL_OCCUPANCY are not metal centres (rule D6); symmetry copies (D7)
    contacts = metal_contacts(
        atoms, charges, identity.metal_occupancy(output_dir), crystal_symmetry(output_dir),
        ccd_path=ccd_path,
    )
    if not contacts:
        return []
    pairs = np.array([(c.metal, c.donor) for c in contacts], dtype=int).reshape(-1, 2)
    positions = [c.metal_position for c in contacts]  # None within the model
    try:
        partial = metal_aware_partial_charges(atoms, charges)
    except Exception as exc:
        logger.add_exception(
            exc, message="PEOE partial charges failed; hydrogens at metal sites oriented by repulsion only"
        )
        partial = np.where(np.isin(elements, list(METAL_CLASS)), np.rint(charges), 0.0)

    oriented, unconstrained = orient_metal_site_hydrogens(
        atoms, pairs, partial, metal_positions=positions
    )
    violations = check_metal_site_hydrogens(atoms, pairs, metal_positions=positions)

    metals_of: dict[int, list[str]] = {}
    for contact in contacts:
        metals_of.setdefault(int(contact.donor), []).append(
            identity.metal_label(contact.metal, contact.symmetry)
        )
    for donor in unconstrained:
        logger.add_warning(
            "Metal site, rule H1 (Hydrogens at metal-bound donors): no orientation keeps "
            f"every hydrogen at M-D-H >= {DEFAULT_MIN_H_ANGLE:.0f} deg; the one with the largest "
            "smallest angle is used",
            rule="H1",
            metals=metals_of.get(donor, []),
            **identity.fields(donor),
        )
    for metal, donor, hydrogen, angle in violations:
        logger.add_warning(
            f"Metal site, rule H2 (Validation): hydrogen {atoms.atom_name[hydrogen]} points at "
            f"the metal {identity.label(metal)} (M-D-H {angle:.0f} deg)",
            rule="H2",
            **identity.fields(donor),
        )
    logger.add(
        "Hydrogens at metal sites oriented",
        contact_count=int(len(pairs)),
        oriented_group_count=int(oriented),
        unconstrained_donor_count=len(unconstrained),
        hydrogens_pointing_at_metal=len(violations),
    )
    return sorted({int(donor) for _, donor in pairs})

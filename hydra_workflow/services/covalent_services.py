"""Formal charges at covalent links between canonical amino acids and hetero
residues (covalent-anchor rules).

The rules are in services/covalent_anchors (registry: rules.py) and are
documented in docs/covalent_rules/covalent_anchor_rules.pdf.

- CovalentService.assign_formal_charges_to_covalent_anchors: step of
  MainRunner._run_steps after the protein formal charges and before the metal-site
  rules. It finds the covalent anchors (rule D1) of the source structure of
  the final Hydride step and decides the charges of the anchored protein
  groups (rules P) and of the partner atoms (rules L) in the convention of
  the protein step (charges for the bond orders of the structure, with the
  bond changes the hydrogen step applies), and marks the changed atoms with
  the charge source "Covalent rule". The metal-site rules leave the anchored
  protein groups alone (rule M1, metal rule P12).
  On an error the step logs it and keeps the charges of the protein step.
- The hydrogen step (HydrideService.add_hs_with_hydride, run and recompute)
  removes the contacts of hetero residues that overlap the protein and sets
  the bond orders of the links (rule H1, prepare_covalent_partner_bonds), and
  checks the valences at the links of the written structure (rule H2,
  check_covalent_anchor_valences).

Every changed charge and bond order is logged (INFO), every decision to
review as a WARNING. The audit trail of a structure with links between
protein and hetero residues is written to formal_charges/covalent_anchors.json
(schema in _write_audit).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import biotite.structure.io as strucio
from biotite.structure import BondType

from hydra_workflow.services.charge_sources import COVALENT_RULE
from hydra_workflow.services.covalent_anchors import (
    RULES,
    assign_covalent_anchor_charges,
    check_link_valences,
    prepare_partner_bonds,
)
from hydra_workflow.output_layout import covalent_links_path, formal_charges_dir
from hydra_workflow.services.input_metadata import load_covalent_links
from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.metal_protonation.core import CANONICAL_AA, WATER_NAMES
from hydra_workflow.services.metal_protonation.data import METAL_CLASS
from hydra_workflow.services.metal_services import Identity, load_short_to_original

COVALENT_ANCHORS_FILENAME = "covalent_anchors.json"
COVALENT_ANCHORS_VERSION = 2


class CovalentService:
    """Formal charges at covalent links (see module docstring)."""

    def __init__(self, output_dir: str, ccd_path: str | None = None) -> None:
        self.output_dir = Path(output_dir)
        # pinned CCD (HYDRA_CCD_PATH): bond orders and hydrogens of the partner
        # components, radical centres of hetero residues
        self.ccd_path = ccd_path

    def assign_formal_charges_to_covalent_anchors(
        self,
        structure_path: str,
        formal_charges_arr: list[float] | np.ndarray,
        pH: float,
        charge_sources: list[int] | np.ndarray | None = None,
        chain_id_map_path: str | None = None,
    ) -> dict[str, object]:
        """Charges at covalent links for the source structure of the final Hydride step.

        structure_path: that source structure (hydride/protein_w_hs_on_ligands.*);
        formal_charges_arr and charge_sources are in its atom order.
        The declared links come from input_metadata/covalent_links.json.
        Returns formal_charges, charge_sources (updated copies), anchor_count,
        changed_atom_count and covalent_anchors_path (None without links).
        """

        logger.add("Assigning formal charges to covalent anchors")

        charges = np.asarray(formal_charges_arr, dtype=float).copy()
        codes = None if charge_sources is None else np.asarray(charge_sources, dtype=int).copy()
        unchanged = {
            "formal_charges": charges.copy(),
            "charge_sources": None if codes is None else codes.copy(),
            "anchor_count": 0,
            "changed_atom_count": 0,
            "covalent_anchors_path": None,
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
            heavy_indices = np.flatnonzero(~np.isin(elements, ["H", "D"]))
            heavy = atoms[heavy_indices]
            identity = Identity(heavy, load_short_to_original(chain_id_map_path), self.output_dir)
            old = np.rint(charges[heavy_indices]).astype(int)
            result = assign_covalent_anchor_charges(
                heavy, old, pH, label=identity.label, ccd_path=self.ccd_path
            )
            declared_available, declared = _declared_links(self.output_dir, heavy, identity)
            bonded = {frozenset((int(i), int(j))) for i, j, _ in heavy.bonds.as_array()}
            missing = sorted(tuple(sorted(pair)) for pair in declared - bonded)
            if (not result.anchors and not result.rejected and not missing
                    and not result.applications):
                logger.add("No covalent anchors found; covalent-anchor rules skipped", level="INFO")
                return unchanged

            changed = np.flatnonzero(result.charges != old)
            charges[heavy_indices[changed]] = result.charges[changed]
            if codes is not None:
                codes[heavy_indices[changed]] = COVALENT_RULE

            _log_result(result, identity, old, declared_available, declared, missing)
            path = formal_charges_dir(self.output_dir) / COVALENT_ANCHORS_FILENAME
            _write_audit(path, result, identity, pH, heavy_indices,
                         declared_available, declared, missing)
        except Exception as exc:
            logger.add_exception(exc, message="Failed to assign formal charges to covalent anchors")
            logger.add_warning(
                "Covalent-anchor rules skipped after an error: the formal charges of covalently "
                "bound groups are those of the protein step"
            )
            return unchanged

        logger.add(
            "Covalent-anchor formal charge assignment completed",
            anchor_count=len(result.anchors),
            changed_atom_count=int(len(changed)),
            bond_change_count=len(result.bond_changes),
            rejected_link_count=len(result.rejected),
            covalent_anchors_path=str(path),
        )
        return {
            "formal_charges": charges,
            "charge_sources": codes,
            "anchor_count": len(result.anchors),
            "changed_atom_count": int(len(changed)),
            "covalent_anchors_path": str(path),
        }


# --------- links the input declares (rule D1 report) ---------
def _normalize_identity(chain: Any, number: Any, ins_code: Any, res_name: Any, atom_name: Any) -> tuple:
    ins = str(ins_code).strip()
    if ins in ("?", "."):
        ins = ""
    return (str(chain).strip(), str(number).strip(), ins, str(res_name).strip(), str(atom_name).strip())


def _declared_identity_pairs(output_dir: Path) -> tuple[bool, list]:
    """Pairs of original atom identities of the covalent links the input
    declares (input_metadata/covalent_links.json: mmCIF _struct_conn rows of
    type covale* within the asymmetric unit, PDB LINK records). The flag tells
    whether the input could declare links."""
    links = load_covalent_links(covalent_links_path(output_dir))
    if links is None:
        return False, []
    return True, [(_normalize_identity(*atom_1), _normalize_identity(*atom_2)) for atom_1, atom_2, _ in links]


def _declared_links(output_dir: Path, atoms: Any, identity: Identity) -> tuple[bool, set[frozenset]]:
    """Heavy-atom index pairs of the declared covalent links between a
    canonical amino acid and a hetero residue that is neither water nor a
    metal (both atoms present)."""
    available, pairs = _declared_identity_pairs(output_dir)
    if not pairs:
        return available, set()
    index = {}
    for i in range(atoms.array_length()):
        chain, number, ins_code, res_name, atom_name = identity.key(i)
        index.setdefault(_normalize_identity(chain, number, ins_code, res_name, atom_name), i)
    elements = np.char.upper(atoms.element.astype(str))
    hetero = np.asarray(atoms.hetero, dtype=bool)
    protein = np.isin(atoms.res_name, list(CANONICAL_AA)) & ~hetero
    partner_ok = (hetero & ~np.isin(atoms.res_name, list(WATER_NAMES))
                  & ~np.isin(elements, list(METAL_CLASS)))
    out = set()
    for first, second in pairs:
        i, j = index.get(first), index.get(second)
        if i is None or j is None:
            continue
        if (protein[i] and partner_ok[j]) or (protein[j] and partner_ok[i]):
            out.add(frozenset((i, j)))
    return available, out


# --------- log and audit ---------
def _bond_name(bond_type: int) -> str:
    return BondType(int(bond_type)).name.lower()


def _log_result(result: Any, identity: Identity, old_charges: np.ndarray,
                declared_available: bool, declared: set[frozenset], missing: list) -> None:
    """INFO per changed charge and bond order (final value), WARNING per decision to review"""

    for change in result.bond_changes:
        logger.add(
            f"Bond order set by the covalent-anchor rule {change.rule} ({RULES[change.rule].title})",
            level="INFO",
            rule=change.rule,
            atom_1=identity.label(change.atom_1),
            atom_2=identity.label(change.atom_2),
            old_order=_bond_name(change.old_type),
            new_order=_bond_name(change.new_type),
            detail=change.message,
        )
    final: dict[int, Any] = {}
    for application in result.applications:
        final[application.atom] = application
    for atom, application in sorted(final.items()):
        if int(result.charges[atom]) == int(old_charges[atom]):
            continue
        logger.add(
            f"Formal charge set by the covalent-anchor rule {application.rule} "
            f"({RULES[application.rule].title})",
            level="INFO",
            rule=application.rule,
            old_formal_charge=int(old_charges[atom]),
            new_formal_charge=int(result.charges[atom]),
            partners=[identity.label(p) for p in application.partners],
            detail=application.message,
            **identity.fields(atom),
        )
    for warning in result.warnings:
        fields = identity.fields(warning.atom) if warning.atom is not None else {}
        logger.add_warning(
            f"Covalent anchor, rule {warning.rule} ({RULES[warning.rule].title}): {warning.message}",
            rule=warning.rule,
            **fields,
        )

    title = RULES["D1"].title
    if declared_available:
        for anchor in result.anchors:
            if frozenset((anchor.atom, anchor.partner)) not in declared:
                logger.add_warning(
                    f"Covalent anchor, rule D1 ({title}): link to {identity.label(anchor.partner)} "
                    f"({anchor.distance:.2f} A) is not declared in the input; it comes from the "
                    "bond list of the ligand step",
                    rule="D1",
                    **identity.fields(anchor.atom),
                )
    for i, j in missing:
        logger.add_warning(
            f"Covalent anchor, rule D1 ({title}): the input declares a covalent link "
            f"{identity.label(i)} - {identity.label(j)} that is not in the bond list; the "
            "charges and hydrogens of both atoms are those of unbound atoms",
            rule="D1",
        )
    # rejected links: declared ones one by one, the others per hetero residue;
    # the contacts of a residue that overlaps the protein are removed from the
    # bond list (rules D1, H1), all its rejected links are marked alike
    removed_text = ("; the residue overlaps the protein (a contact shorter than a covalent bond), "
                    "so its contacts are removed from the bond list and both atoms keep the "
                    "hydrogens of unbound atoms")
    undeclared = defaultdict(list)
    for link in result.rejected:
        if frozenset((link.atom, link.partner)) in declared:
            carbon = str(identity.atoms.element[link.atom]).upper() == "C"
            logger.add(
                f"Covalent anchor, rule D1 ({title}): declared link to "
                f"{identity.label(link.partner)} ({link.distance:.2f} A) is not a covalent anchor: "
                f"{link.reason}{removed_text if link.overlap else ''}",
                level="INFO" if carbon and not link.overlap else "WARNING",
                rule="D1",
                **identity.fields(link.atom),
            )
        else:
            undeclared[identity.residue_label(link.partner)].append(link)
    for residue, links in sorted(undeclared.items()):
        atoms_text = ", ".join(
            f"{identity.label(link.atom)} ({link.distance:.2f} A, {link.reason})" for link in links[:6]
        )
        more = f" and {len(links) - 6} more" if len(links) > 6 else ""
        if links[0].overlap:
            summary = f"{len(links)} contact(s) of {residue} with protein atoms are not bonds{removed_text}"
        else:
            summary = (f"{len(links)} bond(s) of {residue} to protein atoms are not covalent anchors "
                       "(probably overlapping atoms; they stay in the bond list)")
        logger.add_warning(
            f"Covalent anchor, rule D1 ({title}): {summary}: {atoms_text}{more}",
            rule="D1",
        )


def _write_audit(path: Path, result: Any, identity: Identity, pH: float, source_indices: np.ndarray,
                 declared_available: bool, declared: set[frozenset], missing: list) -> None:
    """formal_charges/covalent_anchors.json (version 2)::

        {"version": 2, "pH": 7.0,
         "anchors": [{"atom": "H/HIS 57/NE2", "atom_index": 431, "partner": "H/0G6 1/C3",
                      "partner_index": 2290, "distance": 1.494, "partner_kind": "alkyl",
                      "declared": true}],
         "bond_changes": [{"rule", "rule_title", "atoms", "atom_indices", "old_order",
                           "new_order", "message"}],
         "applications": [{"rule", "rule_title", "atom", "atom_index", "partners",
                           "old_charge", "new_charge", "message"}],
         "histidines": [{"residue", "state"}],
         "rejected_links": [{"atom", "partner", "distance", "reason", "declared", "overlap"}],
         "declared_links_missing": [["A/LYS 216/NZ", "A/RET 301/C15"]],
         "warnings": [{"rule", "atom", "message"}]}

    Atom labels are chain/RES number/ATOM in the original numbering; atom
    indices are positions in the source structure of the Hydride step (the
    order of formal_charges.npy). "declared" is null when the input could
    not declare links. "overlap" is true for the contacts of a hetero residue
    that overlaps the protein, which are removed from the bond list (rules
    D1, H1)."""

    def index(i):
        return int(source_indices[i])

    def is_declared(i, j):
        return (frozenset((i, j)) in declared) if declared_available else None

    payload = {
        "version": COVALENT_ANCHORS_VERSION,
        "pH": pH,
        "anchors": [
            {
                "atom": identity.label(anchor.atom),
                "atom_index": index(anchor.atom),
                "partner": identity.label(anchor.partner),
                "partner_index": index(anchor.partner),
                "distance": round(float(anchor.distance), 3),
                "partner_kind": anchor.partner_kind,
                "declared": is_declared(anchor.atom, anchor.partner),
            }
            for anchor in result.anchors
        ],
        "bond_changes": [
            {
                "rule": change.rule,
                "rule_title": RULES[change.rule].title,
                "atoms": [identity.label(change.atom_1), identity.label(change.atom_2)],
                "atom_indices": [index(change.atom_1), index(change.atom_2)],
                "old_order": _bond_name(change.old_type),
                "new_order": _bond_name(change.new_type),
                "message": change.message,
            }
            for change in result.bond_changes
        ],
        "applications": [
            {
                "rule": application.rule,
                "rule_title": RULES[application.rule].title,
                "atom": identity.label(application.atom),
                "atom_index": index(application.atom),
                "partners": [identity.label(p) for p in application.partners],
                "old_charge": application.old_charge,
                "new_charge": application.new_charge,
                "message": application.message,
            }
            for application in result.applications
        ],
        "histidines": [
            {"residue": identity.residue_label(start), "state": state}
            for start, state in sorted(result.his_states.items())
        ],
        "rejected_links": [
            {
                "atom": identity.label(link.atom),
                "partner": identity.label(link.partner),
                "distance": round(float(link.distance), 3),
                "reason": link.reason,
                "declared": is_declared(link.atom, link.partner),
                "overlap": link.overlap,
            }
            for link in result.rejected
        ],
        "declared_links_missing": [[identity.label(i), identity.label(j)] for i, j in missing],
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


# --------- final Hydride step (rules H1, H2) ---------
def prepare_covalent_partner_bonds(
    atoms: Any,
    output_dir: str | Path,
    short_to_original: dict[str, str] | None = None,
    ccd_path: str | None = None,
) -> list:
    """Prepare the bonds of the covalent links in ``atoms`` (heavy atoms
    passed to Hydride; rule H1): remove the contacts of hetero residues that
    overlap the protein, set the bond orders, and log both. ``ccd_path``: the
    pinned CCD file. Returns the anchors ([] after an error, which is logged)."""

    try:
        anchors, changes, removed = prepare_partner_bonds(atoms, ccd_path)
    except Exception as exc:
        logger.add_exception(exc, message="Bonds of covalent links (rule H1) not prepared after an error")
        return []
    if changes or removed:
        identity = Identity(atoms, short_to_original or {}, output_dir)
        for change in changes:
            logger.add(
                f"Bond order of a covalent link set for Hydride, rule {change.rule} "
                f"({RULES[change.rule].title})",
                level="INFO",
                rule=change.rule,
                atom_1=identity.label(change.atom_1),
                atom_2=identity.label(change.atom_2),
                old_order=_bond_name(change.old_type),
                new_order=_bond_name(change.new_type),
            )
        by_residue: dict[str, list] = defaultdict(list)
        for link in removed:
            by_residue[identity.residue_label(link.partner)].append(link)
        for residue, links in sorted(by_residue.items()):
            logger.add(
                f"Contacts of {residue} with protein atoms removed from the bond list for Hydride, "
                f"rule H1 ({RULES['H1'].title}): the residue overlaps the protein (rule D1)",
                level="INFO",
                rule="H1",
                contact_count=len(links),
            )
    return anchors


def check_covalent_anchor_valences(
    atoms: Any,
    output_dir: str | Path,
    short_to_original: dict[str, str] | None = None,
    ccd_path: str | None = None,
) -> int:
    """Warn about atoms at protein-hetero bonds whose charge disagrees with
    their hydrogens and bond orders in the written structure (rule H2), one
    warning per residue. ``atoms`` has hydrogens, the formal charge
    annotation and the bonds that are written. ``ccd_path``: the pinned CCD
    file. Returns the number of atoms."""

    try:
        warnings = check_link_valences(atoms, ccd_path)
    except Exception as exc:
        logger.add_exception(exc, message="Valence check at covalent links (rule H2) failed")
        return 0
    if not warnings:
        return 0
    identity = Identity(atoms, short_to_original or {}, output_dir)
    by_residue: dict[str, list] = defaultdict(list)
    for warning in warnings:
        by_residue[identity.residue_label(warning.atom)].append(warning)
    for residue, items in sorted(by_residue.items()):
        fields = identity.fields(items[0].atom)
        fields.pop("atom_name", None)
        text = "; ".join(f"{identity.atoms.atom_name[w.atom]}: {w.message}" for w in items[:8])
        more = f"; and {len(items) - 8} more" if len(items) > 8 else ""
        logger.add_warning(
            f"Covalent link, rule H2 ({RULES['H2'].title}): {residue}: {text}{more}",
            rule="H2",
            atom_count=len(items),
            **fields,
        )
    return len(warnings)

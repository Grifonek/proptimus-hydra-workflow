"""Public entry point of the result finalization: OutputFinalizer.finalize
loads the run's lookups and dispatches by file format to
services.output_finalizer_pdb or services.output_finalizer_cif."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import hydra_workflow.output_layout as layout
from hydra_workflow.services.input_metadata import (
    load_atom_anisotrop,
    load_atom_b_factors,
    load_atom_occupancies,
    load_crystal_records,
    load_pdb_records,
    load_preserved_categories,
    load_residue_lookup,
)
from hydra_workflow.services.charge_sources import write_charge_sources
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.output_finalizer_cif import finalize_cif
from hydra_workflow.services.output_finalizer_pdb import finalize_pdb
from hydra_workflow.services.output_finalizer_shared import (
    AtomKey,
    BFactorLookup,
    BondEntry,
    ResidueLookup,
    atom_key,
)


class OutputFinalizer:
    """Last step on the final result file. Fixes format-level issues
    (atom ids, occupancy, formal charges, restored input metadata, bonds)
    without changing coordinates or which atoms exist.

    Step order: formal charges -> residue numbering/labels
    restore -> B-factors -> occupancy -> bonds (with _chem_comp_atom) -> residue schemes
    -> metadata categories -> atom ids -> anisotropic data (needs the final ids).
    A PDB result gets its ANISOU and TER records before the atom ids, then the
    LINK records (with metal CONECT records, which need the final ids) and END.
    B-factors, occupancies and anisotropic data are matched by the original atom identity. The charges and
    bonds are matched by atom keys in the internal residue numbering, so the
    keys are read before the original numbers are restored.
    """

    def finalize(
        self,
        result_path: str | Path,
        output_dir: str | Path,
        atom_charges: Iterable[tuple[AtomKey, float]] | None = None,
        bonds: Iterable[BondEntry] | None = None,
        atom_charge_sources: Iterable[tuple[AtomKey, int]] | None = None,
    ) -> str:
        """
        Post-process the final result file in place and return its path.

        output_dir: the run's output dir; the input metadata below are read from its
        input_metadata/ (paths from hydra_workflow.output_layout).

        atom_charges: final formal charge per atom key, as returned by the
        hydride step ("final_atom_charges"). When given, the charges are
        written to the file; hydrogens and unmatched atoms get 0.

        input_metadata/residue_map.json: when it exists, the original residue numbering, insertion codes and author
        chain IDs are restored; otherwise the step is skipped. For CIF
        input, the label_asym_id, label_entity_id and label_seq_id columns
        are restored from it as well.

        input_metadata/preserved_blocks.cif (CIF input only): when it exists, its entity categories are copied
        into a CIF result, and its struct_conn rows whose partner atoms
        exist replace the result's struct_conn, with struct_conn_type.
        Its _entry, _struct, _cell, _symmetry and _atom_sites are copied verbatim, its
        _chem_comp and _atom_type are fitted to the comp_ids and elements of
        the result, and the result's data block gets the input's name.
        Its _pdbx_poly_seq_scheme, _pdbx_nonpoly_scheme and _pdbx_branch_scheme are reconciled
        with the result's atom_site. PDB results ignore it.

        input_metadata/cryst1.pdb (PDB input only): when it exists, its CRYST1 and SCALE1-SCALE3 lines are written verbatim
        into a PDB result before the first MODEL/ATOM/HETATM record, replacing
        any CRYST1/SCALEn there. CIF results ignore it.

        input_metadata/pdb_records.pdb (PDB input only): when it exists, a PDB result gets its LINK records whose two
        partner atoms exist (verbatim, before CRYST1), CONECT records for those
        of them with a metal partner and the same symmetry operator on both
        sides, and a TER record after the last atom of each residue a saved
        TER record names. A TER record takes the serial after its atom, so the
        atom serials after it are one higher. CIF results ignore it. Every PDB
        result ends with an END record.

        bonds: final bond list as returned by the hydride step
        ("final_bonds"). A CIF result gets _chem_comp_bond (union of the
        intra-residue bonds per comp_id) from it, a _chem_comp_atom (union of
        the atom_site atoms per comp_id), and, when the input has no
        struct_conn, a struct_conn of the inter-residue bonds. Both formats
        use it for the hydrogen B-factors; PDB CONECT records stay as written
        (remapped to the final serials), plus the metal ones of pdb_records.pdb.

        input_metadata/atom_b_factors.json: when it exists, heavy atoms get their input B-factor, matched by the
        original atom identity (after the residue restore); hydrogens get the
        B-factor of their bonded heavy atom (from bonds). Unknown values
        (atoms added by PDBFixer, missing input values, hydrogens without a
        parent value) are 0.0, never '?'. Otherwise the step is skipped with a warning.
        A version 2 file also gives the occupancy: heavy atoms get their input
        occupancy (1.0 when missing in the input), heavy atoms not in the input
        (added by PDBFixer) 0.0, hydrogens the occupancy of their bonded heavy
        atom. Without the file or with a version 1 file (runs before the
        occupancy was captured) every atom gets 1.00, as before.

        input_metadata/atom_anisotrop.json: when it exists, heavy atoms matched by the original atom identity get
        the input's anisotropic data copied verbatim: a CIF result gets
        _atom_site_anisotrop (identity columns from its atom_site), a PDB
        result an ANISOU record after each matched ATOM/HETATM record.

        atom_charge_sources: formal charge source code per atom key, as
        returned by the hydride step (FinalHydrogenation.final_atom_charge_sources). When
        given, the codes in the result file's atom order are written to
        charge_sources.json next to the result (see services.charge_sources).

        Raises on any failure, so the job fails instead of returning an
        invalid file.
        """

        path = Path(result_path)
        suffix = path.suffix.lower()
        residue_map_path = layout.residue_map_path(output_dir)
        preserved_blocks_path = layout.preserved_blocks_path(output_dir)
        atom_b_factors_path = layout.atom_b_factors_path(output_dir)
        cryst1_path = layout.cryst1_path(output_dir)
        atom_anisotrop_path = layout.atom_anisotrop_path(output_dir)
        pdb_records_path = layout.pdb_records_path(output_dir)
        try:
            charge_lookup = (
                self._charge_lookup(atom_charges) if atom_charges is not None else None
            )
            residue_lookup = self._residue_lookup(residue_map_path)
            b_factor_lookup = self._b_factor_lookup(atom_b_factors_path)
            occupancy_lookup = self._occupancy_lookup(atom_b_factors_path)
            anisotrop = load_atom_anisotrop(atom_anisotrop_path) if atom_anisotrop_path else None
            if anisotrop is not None and f".{anisotrop[0]}" != suffix:
                anisotrop = None
            source_lookup = (
                self._source_lookup(atom_charge_sources)
                if atom_charge_sources is not None
                else None
            )
            if suffix == ".cif":
                charge_sources = finalize_cif(
                    path,
                    charge_lookup,
                    residue_lookup,
                    self._preserved_categories(preserved_blocks_path),
                    list(bonds) if bonds is not None else None,
                    b_factor_lookup,
                    source_lookup,
                    anisotrop[1:] if anisotrop is not None else None,
                    occupancy_lookup,
                )
            elif suffix == ".pdb":
                charge_sources = finalize_pdb(
                    path,
                    charge_lookup,
                    residue_lookup,
                    b_factor_lookup,
                    load_crystal_records(cryst1_path) if cryst1_path else [],
                    source_lookup,
                    anisotrop[2] if anisotrop is not None else None,
                    list(bonds) if bonds is not None else None,
                    occupancy_lookup,
                    *(load_pdb_records(pdb_records_path) if pdb_records_path else ([], [])),
                )
            else:
                raise ValueError(f"Unsupported result file format: {path.name}")
            if charge_sources is not None:
                write_charge_sources(layout.result_charge_sources_path(path), charge_sources)
        except Exception as exc:
            logger.add_exception(exc, message="Failed to finalize the result file", code=EventCode.OUTPUT_FINALIZE_FAILED)
            raise

        logger.add("Result file finalized", result_path=str(path))
        return str(path)

    # --------- lookups loaded from the run's input metadata ---------
    def _charge_lookup(
        self, atom_charges: Iterable[tuple[AtomKey, float]]
    ) -> dict[AtomKey, int]:
        """Atom key -> integer charge. Raises on a non-integral charge, that is
        an upstream bug."""

        lookup: dict[AtomKey, int] = {}
        conflicting = 0
        for raw_key, raw_charge in atom_charges:
            charge = float(raw_charge)
            if not charge.is_integer():
                raise ValueError(f"Formal charge {charge} of atom {raw_key} is not an integer")
            key = atom_key(*raw_key)
            if key is None:
                continue
            if key in lookup and lookup[key] != int(charge):
                conflicting += 1
                continue
            lookup.setdefault(key, int(charge))
        if conflicting:
            logger.add(
                "Duplicate atom keys with different formal charges, the first one is used",
                level="WARNING",
                conflicting_atom_count=conflicting,
                code=EventCode.OUTPUT_DUPLICATE_ATOM_KEYS,
            )
        return lookup

    @staticmethod
    def _source_lookup(atom_charge_sources: Iterable[tuple[AtomKey, int]]) -> dict[AtomKey, int]:
        """Atom key -> charge source code; the first one wins, as for the charges."""

        lookup: dict[AtomKey, int] = {}
        for raw_key, code in atom_charge_sources:
            key = atom_key(*raw_key)
            if key is not None:
                lookup.setdefault(key, int(code))
        return lookup

    @staticmethod
    def _residue_lookup(residue_map_path: str | Path | None) -> ResidueLookup | None:
        lookup = load_residue_lookup(residue_map_path) if residue_map_path else None
        if lookup is None:
            logger.add(
                "No residue map, the internal residue numbering is kept",
                residue_map_path=str(residue_map_path) if residue_map_path else None,
            )
        return lookup

    @staticmethod
    def _b_factor_lookup(path: str | Path | None) -> BFactorLookup | None:
        lookup = load_atom_b_factors(path) if path else None
        if lookup is None:
            logger.add(
                "No input B-factors, the B-factor column is left as written",
                level="WARNING",
                atom_b_factors_path=str(path) if path else None,
                code=EventCode.OUTPUT_NO_INPUT_BFACTORS,
            )
        return lookup

    @staticmethod
    def _occupancy_lookup(path: str | Path | None) -> dict[AtomKey, float | None] | None:
        lookup = load_atom_occupancies(path) if path else None
        if lookup is None:
            logger.add(
                "No input occupancies (no atom_b_factors.json or version 1), "
                "every atom gets occupancy 1.00",
                atom_b_factors_path=str(path) if path else None,
            )
        return lookup

    @staticmethod
    def _preserved_categories(path: str | Path | None) -> tuple[str, dict[str, Any]] | None:
        preserved = load_preserved_categories(path) if path else None
        if preserved is None:
            logger.add(
                "No preserved input categories, the result keeps none",
                preserved_blocks_path=str(path) if path else None,
            )
        return preserved

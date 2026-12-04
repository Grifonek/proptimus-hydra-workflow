"""PDBFixer steps that the pipeline no longer runs (issue #8), kept to be switched back on.

Until issue #8, PDB inputs had their own PDBFixer branch in ``ProteinService.fix_structure``.
Since then every input is converted to the internal mmCIF (services/internal_format.py)
and takes the former CIF branch, with no network access and no templates for
nonstandard residues. Nothing in the pipeline calls the functions below.

To switch one back on, call it from ``ProteinService.fix_structure``:

- ``download_rcsb_templates(fixer)`` after ``PDBFixer(...)`` and before
  ``findMissingAtoms()``: registers RCSB templates for nonstandard residues (network!).
  ``register_biotite_ccd_templates(fixer)`` does the same offline.
- ``resave_pdb_without_duplicate_atoms`` and ``pdb_round_trip_with_biopython_and_biotite``
  only apply to a PDB intermediate, i.e. a PDB branch that writes PDBFixer's output with
  ``openmm.app.PDBFile.writeFile``.
"""

from pathlib import Path
from typing import Any

import numpy as np
from Bio.PDB import PDBIO, PDBParser
from biotite.structure.io import load_structure, save_structure

from hydra_workflow.services.logger_services import logger, original_residue_fields
from hydra_workflow.services.pdb_alignment import align_biopython_pdb_records


def _openmm_residue_fields(residue: Any) -> dict[str, object]:
    return original_residue_fields(
        residue.name, residue.chain.id, residue.id, (residue.insertionCode or "").strip()
    )


def download_rcsb_templates(fixer: Any) -> None:
    """Former PDB-branch step: ``fixer.downloadTemplate`` for every residue without a template.

    Downloads the residue's CCD entry from files.rcsb.org, so PDBFixer completes
    nonstandard residues and ligands from the ideal coordinates. A failed download is
    logged per residue and the run goes on. Turned off by issue #8: the result depended
    on network access and on RCSB's current CCD, and PDB and CIF inputs differed
    (1K4C DGA tail carbons, 2JT9 second carbonyl O on ABU/ACA).
    """

    for residue in fixer.topology.residues():
        if residue.name not in fixer.templates.keys():
            try:
                fixer.downloadTemplate(residue.name)
            except Exception as exc:
                logger.add_exception(
                    exc,
                    message="PDBFixer could not download the template for this residue",
                    **_openmm_residue_fields(residue),
                )
                print("PDBFixer could not download the template for this residue.")


def biotite_ccd_template(residue_name: str) -> tuple[Any, Any, list[bool]] | None:
    """PDBFixer template (topology, positions, terminal) of a residue from biotite's bundled CCD.

    Offline equivalent of ``PDBFixer.downloadTemplate`` (pdbfixer 1.12.0): every
    ``chem_comp_atom`` row, hydrogens included; element from ``type_symbol``; positions
    = ideal coordinates (``pdbx_model_Cartn_*_ideal``) x 0.1 nm; terminal flag =
    ``pdbx_leaving_atom_flag == 'Y'``; bonds from ``chem_comp_bond``. Returns None when
    the CCD does not know the name or its ideal coordinates are missing (``?``).
    biotite 1.2.0 bundles a CCD snapshot of about 2025-03-07; for the regression set it
    gives the same templates as RCSB.

    Not used (issue #8, option A: no templates for nonstandard residues). With these
    templates the CIF path would get:
    - D1/D2 added as heavy atoms to every DOD (deuterium is not treated as hydrogen),
      in 15 neutron inputs;
    - the leaving O1 added to the first NAG of each glycan in 7KML and 5TKI (35 NAGs):
      OpenMM's PDBxFile keys ``struct_conn`` by label_seq_id, which is ``.`` for
      branched entities, so the glycosidic bond is not seen;
    - a second carbonyl O on ABU/ACA in 2JT9, whose carbonyl oxygen is named OXT
      (impossible valence, cf. issue #7).
    """

    import biotite.structure.info as info
    from openmm import Vec3, app, unit

    def column(category: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
        col = category[name]
        values = col.as_array()
        valid = np.ones(len(values), dtype=bool) if col.mask is None else col.mask.array == 0
        return values, valid

    name = residue_name.upper()
    try:
        atoms = info.get_from_ccd("chem_comp_atom", name)
    except Exception:
        return None
    if atoms is None or atoms.row_count == 0:
        return None

    atom_names, _ = column(atoms, "atom_id")
    symbols, _ = column(atoms, "type_symbol")
    leaving, _ = column(atoms, "pdbx_leaving_atom_flag")
    coords = []
    for axis in "xyz":
        values, valid = column(atoms, f"pdbx_model_Cartn_{axis}_ideal")
        if not valid.all():
            return None
        coords.append(values.astype(float))
    coords = np.stack(coords, axis=1) * 0.1

    topology = app.Topology()
    residue = topology.addResidue(name, topology.addChain())
    by_name = {}
    terminal = []
    positions = []
    for atom_name, symbol, leave, xyz in zip(atom_names, symbols, leaving, coords):
        by_name[str(atom_name)] = topology.addAtom(
            str(atom_name), app.Element.getBySymbol(str(symbol)), residue
        )
        terminal.append(str(leave) == "Y")
        positions.append(Vec3(*map(float, xyz)))

    bonds = info.get_from_ccd("chem_comp_bond", name)
    if bonds is not None and bonds.row_count > 0:
        first, _ = column(bonds, "atom_id_1")
        second, _ = column(bonds, "atom_id_2")
        for a, b in zip(first, second):
            topology.addBond(by_name[str(a)], by_name[str(b)])
    return topology, positions * unit.nanometers, terminal


def register_biotite_ccd_templates(fixer: Any) -> None:
    """Offline drop-in for ``download_rcsb_templates``: registers ``biotite_ccd_template``
    for every residue without a template (see its docstring for the known pitfalls)."""

    for residue in fixer.topology.residues():
        if residue.name in fixer.templates:
            continue
        template = biotite_ccd_template(residue.name)
        if template is None:
            logger.add_warning(
                "No offline CCD template for this residue",
                **_openmm_residue_fields(residue),
            )
            continue
        fixer.registerTemplate(*template)


def resave_pdb_without_duplicate_atoms(source_path: str, destination_path: str) -> str:
    """Former PDB-branch step: re-save a PDB file with Biopython, which keeps the first atom
    of a duplicated name in a residue, then realign the records (Biopython's PDBIO shifts
    the element column, align_biopython_pdb_records). Since issue #8 the duplicates are
    dropped by the Biopython re-save of the mmCIF branch."""

    structure = PDBParser(QUIET=True).get_structure(id="structure", file=source_path)[0]
    io = PDBIO()
    io.set_structure(structure)
    io.save(file=destination_path)
    align_biopython_pdb_records(destination_path)
    return destination_path


def pdb_round_trip_with_biopython_and_biotite(
    source_path: str, biopython_destination_path: str, biotite_destination_path: str
) -> str:
    """Former PDB-branch step: Biopython re-save (with realignment), then biotite re-save,
    which normalised problematic PDB files. Warns when either changes the atom count."""

    def check(step: str, source: str, destination: str, before: int, after: int) -> None:
        if before != after:
            logger.add_warning(
                f"Atom count changed after saving with {step}",
                source_path=source,
                destination_path=destination,
                source_atom_count=before,
                destination_atom_count=after,
            )

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("structure", source_path)
    before = sum(1 for _ in structure.get_atoms())
    io = PDBIO()
    io.set_structure(structure)
    io.save(biopython_destination_path)
    align_biopython_pdb_records(biopython_destination_path)
    after = sum(1 for _ in parser.get_structure("saved", biopython_destination_path).get_atoms())
    check("Biopython", source_path, biopython_destination_path, before, after)

    atoms = load_structure(biopython_destination_path)
    save_structure(biotite_destination_path, atoms)
    saved = load_structure(biotite_destination_path)
    check(
        "Biotite", biopython_destination_path, biotite_destination_path,
        atoms.array_length(), saved.array_length(),
    )
    return str(Path(biotite_destination_path))

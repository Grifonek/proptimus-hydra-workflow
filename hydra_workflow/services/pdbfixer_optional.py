"""PDBFixer steps that the pipeline no longer runs (issue #8), kept to be switched back on.

Until issue #8, PDB inputs had their own PDBFixer branch in ``ProteinService.fix_structure``.
Since then every input is converted to the internal mmCIF (services/internal_format.py)
and takes the former CIF branch. Nothing in the pipeline calls the functions below.
Templates for nonstandard residues come from the pinned CCD, offline
(services/ccd_templates.py, issue #26); the former RCSB download and the builder from
biotite's CCD alone are gone.

To switch one back on, call it from ``ProteinService.fix_structure``:
``resave_pdb_without_duplicate_atoms`` and ``pdb_round_trip_with_biopython_and_biotite``
only apply to a PDB intermediate, i.e. a PDB branch that writes PDBFixer's output with
``openmm.app.PDBFile.writeFile``.
"""

from pathlib import Path

from Bio.PDB import PDBIO, PDBParser
from biotite.structure.io import load_structure, save_structure

from hydra_workflow.services.logger_services import logger
from hydra_workflow.services.pdb_alignment import align_biopython_pdb_records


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

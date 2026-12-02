from pathlib import Path

from hydra_workflow.services.logger_services import logger


def align_biopython_pdb_records(pdb_path: str | Path) -> int:
    """Restore strict PDB column alignment after a Biopython PDBIO write.

    The installed PDBIO writer emits 79-character ATOM/HETATM records:
    its segment-ID/element portion is shifted left by one column.  Tools
    such as Biotite read the element exclusively from columns 77-78, so a
    two-character element (e.g. ``SE``) is otherwise read as ``E``.

    Only 79-character atom records are changed.  All other records and
    fields remain unchanged.
    """
    
    path = Path(pdb_path)
    corrected_count = 0
    aligned_lines = []

    with path.open("r", newline="") as file:
        for raw_line in file:
            line = raw_line.rstrip("\r\n")
            line_ending = raw_line[len(line):]

            if line.startswith(("ATOM  ", "HETATM")) and len(line) == 79:
                # PDB columns 1-66 end with the temperature factor.
                # Insert the missing column-67 blank so segment ID and
                # element occupy their required columns (73-76, 77-78).
                line = f"{line[:66]} {line[66:]}"
                corrected_count += 1

            aligned_lines.append(f"{line}{line_ending}")

    if corrected_count:
        with path.open("w", newline="") as file:
            file.writelines(aligned_lines)
        logger.add(
            "Corrected PDB column alignment after Biopython save",
            pdb_path=str(path),
            corrected_atom_records=corrected_count,
        )

    return corrected_count

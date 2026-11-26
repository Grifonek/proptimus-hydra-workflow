"""Standard names for the MoleculeKit protonation variants of residues (HIP -> HIS, CYM -> CYS, ...)"""

_STANDARD_RESIDUE_NAMES = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "CYM": "CYS",
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
    "ARN": "ARG",
    "TYM": "TYR",
}


def standard_residue_name(residue_name: str) -> str:
    """Standard residue name for a protonation variant, any other name unchanged"""

    return _STANDARD_RESIDUE_NAMES.get(residue_name.strip().upper(), residue_name)

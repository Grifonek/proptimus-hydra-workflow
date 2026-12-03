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


def rename_heavy_water_for_system_prepare(molecule) -> None:
    """Rename DOD (heavy water) to HOH in place on a MoleculeKit copy passed to systemPrepare.

    systemPrepare knows only HOH/WAT as water; without this it leaves DOD unprotonated.
    Use it only on copies: every output keeps the residue name DOD.
    """

    is_heavy_water = molecule.resname == "DOD"
    if is_heavy_water.any():
        molecule.resname[is_heavy_water] = "HOH"

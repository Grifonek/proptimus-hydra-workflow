"""Empirical rules for formal charges and hydrogens at metal-binding sites.

The rules are listed in :data:`RULES` (rules.py) and documented in
docs/metal_rules/metal_protonation_rules.pdf; the workflow applies them in
services/metal_services.py.
"""

from .core import (
    Contact,
    FlipCandidate,
    Metal,
    MetalSiteResult,
    RuleApplication,
    RuleWarning,
    assign_metal_site_charges,
    atom_label,
    find_metal_contacts,
    flip_side_chains,
    metal_contacts,
)
from .hydrogens import (
    check_metal_site_hydrogens,
    extended_fragment_library,
    metal_aware_partial_charges,
    orient_metal_site_hydrogens,
)
from .references import REFERENCES, cite
from .rules import RULES
from .symmetry import CrystalSymmetry, load_crystal_symmetry

__all__ = [
    "assign_metal_site_charges",
    "find_metal_contacts",
    "metal_contacts",
    "CrystalSymmetry",
    "load_crystal_symmetry",
    "flip_side_chains",
    "atom_label",
    "check_metal_site_hydrogens",
    "extended_fragment_library",
    "metal_aware_partial_charges",
    "orient_metal_site_hydrogens",
    "MetalSiteResult",
    "Metal",
    "Contact",
    "RuleApplication",
    "RuleWarning",
    "FlipCandidate",
    "RULES",
    "REFERENCES",
    "cite",
]

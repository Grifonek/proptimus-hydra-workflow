"""Link lengths of the covalent-anchor rules (rule D1), also the length window
of the declared covalent links the Hydride service adds."""

from __future__ import annotations

from .data import COVALENT_RADII, TRIPLE_BOND_RADII


def expected_link_length(element_1, element_2):
    """Sum of the single-bond covalent radii (A) of two elements, None if one is unknown."""
    r1, r2 = COVALENT_RADII.get(element_1), COVALENT_RADII.get(element_2)
    return None if r1 is None or r2 is None else r1 + r2


def shortest_link_length(element_1, element_2):
    """Sum of the triple-bond covalent radii (A) of two elements, the shortest
    covalent bond between them; None if one is unknown."""
    r1, r2 = TRIPLE_BOND_RADII.get(element_1), TRIPLE_BOND_RADII.get(element_2)
    return None if r1 is None or r2 is None else r1 + r2

"""Bond orders of _struct_conn rows for readers of the mmCIF result.

The result writes the order of a multiple bond between residues (the C=N link
of a Schiff base, covalent-anchor rule H1) as ``_struct_conn.pdbx_value_order``
of its row (``doub``, ``trip``). biotite 1.2.0 (``pdbx.get_structure`` with
``include_bonds=True``) ignores this column and reads every ``covale`` row as a
single bond. :func:`apply_struct_conn_bond_orders` sets the orders afterwards.
Re-exported by :mod:`hydra_workflow.contract`.
"""

from __future__ import annotations

from typing import Any

import biotite.structure as struc

from hydra_workflow.services.input_metadata import normalize_ins_code, struct_conn_partners

__all__ = ["apply_struct_conn_bond_orders"]

_VALUE_ORDERS = {
    "doub": struc.BondType.DOUBLE,
    "trip": struc.BondType.TRIPLE,
    "quad": struc.BondType.QUADRUPLE,
}


def apply_struct_conn_bond_orders(block: Any, atoms: struc.AtomArray) -> int:
    """Set the bond type of every _struct_conn row with pdbx_value_order
    ``doub``, ``trip`` or ``quad`` in ``atoms.bonds``; return the number of
    bonds set.

    ``block`` is the CIF block (``pdbx.CIFFile.read(path).block``) and
    ``atoms`` the structure read from it with bonds, e.g.
    ``pdbx.get_structure(block, model=1, include_bonds=True)``. A row is
    matched to atoms by chain, residue number, insertion code, residue and
    atom name: the author fields of the row (label fields when they are
    absent) must be the ones ``atoms`` was read with (author fields, the
    biotite default). Rows with other or no value orders and rows whose atoms
    are not found are left alone; a bond missing in ``atoms.bonds`` is added.
    """

    if atoms.bonds is None:
        raise ValueError("atoms have no bond list (read them with include_bonds=True)")
    if "struct_conn" not in block:
        return 0
    struct_conn = block["struct_conn"]
    if "pdbx_value_order" not in struct_conn:
        return 0
    orders = struct_conn["pdbx_value_order"].as_array(str)
    index: dict[tuple[str, str, str, str, str], int] = {}
    for i in range(atoms.array_length()):
        key = (
            str(atoms.chain_id[i]).strip(),
            str(atoms.res_id[i]),
            normalize_ins_code(atoms.ins_code[i]),
            str(atoms.res_name[i]).strip(),
            str(atoms.atom_name[i]).strip(),
        )
        index.setdefault(key, i)
    partners = [struct_conn_partners(struct_conn, partner)[0] for partner in (1, 2)]
    count = 0
    for row, order in enumerate(orders):
        bond_type = _VALUE_ORDERS.get(str(order).strip().lower())
        if bond_type is None:
            continue
        atom_1, atom_2 = index.get(partners[0][row]), index.get(partners[1][row])
        if atom_1 is None or atom_2 is None:
            continue
        atoms.bonds.add_bond(atom_1, atom_2, bond_type)
        count += 1
    return count

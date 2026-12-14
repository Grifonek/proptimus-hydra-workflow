"""plan_chunks: the one systemPrepare path of the protein charge step (issue #100)."""

import unittest

import numpy as np
from moleculekit.molecule import Molecule

from hydra_workflow.services.system_prepare_chunks import plan_chunks


def molecule(chains: list[str], atoms_per_chain: int, spacing: float = 3.0) -> Molecule:
    """Carbon atoms in a row, ``atoms_per_chain`` per chain, one residue per atom."""

    count = len(chains) * atoms_per_chain
    mol = Molecule().empty(count)
    mol.chain[:] = np.repeat(chains, atoms_per_chain)
    mol.resid[:] = np.tile(np.arange(1, atoms_per_chain + 1), len(chains))
    mol.resname[:] = "ALA"
    mol.name[:] = "CA"
    mol.element[:] = "C"
    mol.coords = np.zeros((count, 3, 1), dtype=np.float32)
    mol.coords[:, 0, 0] = np.arange(count) * spacing
    return mol


class PlanChunksTest(unittest.TestCase):
    def test_structure_that_fits_one_input_is_one_chunk_without_context(self):
        # multi-character chain IDs, as the mmCIF source structure keeps them
        chains = ["A", "BB", "AAA"]
        chunks = plan_chunks(molecule(chains, 10), cutoff_radius=12.0)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].core_chains, chains)
        self.assertEqual(chunks[0].context_chains, [])
        self.assertEqual(chunks[0].context_atom_count, 0)
        self.assertEqual(chunks[0].atom_indices.tolist(), list(range(30)))

    def test_more_than_62_chains_are_split(self):
        chains = [f"C{i}" for i in range(70)]
        chunks = plan_chunks(molecule(chains, 1, spacing=100.0), cutoff_radius=12.0)

        self.assertEqual([len(chunk.core_chains) for chunk in chunks], [62, 8])
        self.assertEqual(sum((chunk.core_chains for chunk in chunks), []), chains)


if __name__ == "__main__":
    unittest.main()

"""Dimorphite-DL's amine rule ([C]-[NX3+0]) also protonates N-H-free amides; the ligand
step keeps such an N neutral (is_amide_like_nitrogen).

The 0G6 case (1PPB, PPACK: proline N1 is a tertiary amide N) needs the pinned CCD:
``HYDRA_CCD_PATH``, or ``CCD/components-pub.sdf`` of the repository when it is not set.
"""

import os
import unittest
from pathlib import Path

from rdkit import Chem

from hydra_workflow.services.charges_services import ChargesService, is_amide_like_nitrogen

CCD_PATH = os.environ.get("HYDRA_CCD_PATH") or str(
    Path(__file__).resolve().parents[1] / "CCD" / "components-pub.sdf"
)


def nitrogens(smiles: str) -> list[bool]:
    mol = Chem.MolFromSmiles(smiles)
    return [is_amide_like_nitrogen(atom) for atom in mol.GetAtoms() if atom.GetSymbol() == "N"]


class AmideLikeNitrogenTest(unittest.TestCase):
    def test_amide_like(self):
        for smiles in (
            "CC(=O)N1CCCC1",  # N-acyl pyrrolidine (proline)
            "CC(=O)N(C)C",  # tertiary amide
            "O=C1CCCN1C",  # lactam
            "CN1C(=O)CCC1=O",  # imide
            "COC(=O)N(C)C",  # carbamate
            "CC(=S)N(C)C",  # thioamide
            "CS(=O)(=O)N(C)C",  # sulfonamide
            "CP(=O)(C)N(C)C",  # phosphoramide
            "CC(=O)NC",  # secondary amide
        ):
            with self.subTest(smiles=smiles):
                self.assertEqual(nitrogens(smiles), [True])
        self.assertEqual(nitrogens("CN(C)C(=O)N(C)C"), [True, True])  # urea

    def test_basic_nitrogens(self):
        for smiles in (
            "CN(C)C",  # tertiary amine
            "C1CCNCC1",  # piperidine
            "NCC(=O)O",  # glycine amine (the C=O is two bonds away)
            "NC(=N)NC",  # guanidine
            "CC(=N)N",  # amidine
            "CN(C)c1ccccc1",  # aniline
        ):
            with self.subTest(smiles=smiles):
                self.assertFalse(any(nitrogens(smiles)))


@unittest.skipUnless(Path(CCD_PATH).is_file(), f"no pinned CCD file at {CCD_PATH}")
class TertiaryAmideLigandTest(unittest.TestCase):
    def test_0g6_proline_n_neutral(self):
        result = ChargesService().assign_formal_charges_to_ligands(CCD_PATH, ["0G6"], pH=7.0)["0G6"]
        self.assertEqual(result["source_tool"], "Dimorphite-DL")
        mol = result["ligand"]
        charges = {atom.GetIdx(): atom.GetFormalCharge() for atom in mol.GetAtoms() if atom.GetFormalCharge()}
        self.assertEqual(result["formal_charges"], [atom.GetFormalCharge() for atom in mol.GetAtoms()])
        # proline N1 (tertiary amide) and arginine-like amide N2 neutral, two cations:
        # the D-Phe amine and the guanidinium
        amide_ns = [a for a in mol.GetAtoms() if a.GetSymbol() == "N" and is_amide_like_nitrogen(a)]
        self.assertEqual(len(amide_ns), 2, charges)
        self.assertTrue(all(a.GetFormalCharge() == 0 for a in amide_ns), charges)
        self.assertEqual(sum(a.GetFormalCharge() for a in mol.GetAtoms()), 2, charges)
        self.assertFalse(any(a.GetFormalCharge() < 0 for a in mol.GetAtoms()), charges)


if __name__ == "__main__":
    unittest.main()

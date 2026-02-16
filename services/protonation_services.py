from rdkit import Chem
from rdkit.Chem import rdFMCS
from dimorphite_dl import protonate_smiles

class ProtonationService:
    """
    Service that protonates ligands using dimorphite_dl.
    Methods return an RDKit Mol without explicit hydrogens,
    leaving the addition of hydrogens to the HydrideService.
    """

    def __init__(self, max_variants: int = 5) -> None:
        self.max_variants = max_variants

    def assign_formal_charges_to_ligands(self, ccd_path: str, ligand_names: list, pH_min: float = 7.0, pH_max: float = 7.0) -> dict:
        print("--- Assigning formal charges to ligands ---")

        results = dict()

        for CCD_mol_sdf in open(ccd_path, "r").read().split("$$$$\n"):
            mol_name = CCD_mol_sdf.partition("\n")[0]

            if mol_name in ligand_names:
                # loading molecule
                supplier = Chem.SDMolSupplier()
                supplier.SetData(CCD_mol_sdf)
                ccd_mol = next(supplier)

                # if no ccd_mol or issue, skip
                if ccd_mol is None or mol_name in ["UNX", "UNL"]:
                    results[mol_name] = {
                    "ligand": None,
                    "message": "The molecule cannot be loaded by RDKit and therefore the residue is left neutral."
                    }
                    continue

                # removing Hs
                ccd_mol = Chem.RemoveAllHs(ccd_mol)

                # converting Mol to SMILES
                smiles_ccd = Chem.MolToSmiles(ccd_mol)

                # protonating with Dimorphite-DL
                # protonated molecule
                protonated_smiles = protonate_smiles(
                    smiles_ccd,
                    ph_min=pH_min,
                    ph_max=pH_max,
                    max_variants=self.max_variants
                )[0]
                print(protonated_smiles)

                # getting back Mol from SMILES and removing Hs again
                dim_mol = Chem.MolFromSmiles(protonated_smiles)
                dim_mol = Chem.RemoveAllHs(dim_mol)

                # mapping original molecule and molecule processed by Dimorphite-DL
                params = rdFMCS.MCSParameters()
                params.AtomTyper = rdFMCS.AtomCompare.CompareElements
                params.BondTyper = rdFMCS.BondCompare.CompareOrder
                params.BondCompareParameters.RingMatchesRingOnly = True
                params.BondCompareParameters.CompleteRingsOnly = True
                params.AtomCompareParameters.MatchFormalCharge = False
                params.Timeout = 60
                mcs = rdFMCS.FindMCS([ccd_mol, dim_mol], params)
                atom_indices_map = [x[1] for x in sorted(zip(dim_mol.GetSubstructMatch(mcs.queryMol), ccd_mol.GetSubstructMatch(mcs.queryMol)))]

                if len(dim_mol.GetAtoms()) != len(atom_indices_map):
                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "protonated_ligand": protonated_smiles,
                        "message": "Mapping of formal charges from Dimorphite-DL to CCD failed and therefore formal charges are taken from CCD only."
                        }
                else:
                    dim_formal_charges = list(atom.GetFormalCharge() for _, atom in sorted(zip(atom_indices_map, dim_mol.GetAtoms())))

                    for ccd_atom, dim_formal_charge in zip(ccd_mol.GetAtoms(), dim_formal_charges):
                        ccd_atom.SetProp("ChargedByDimorphite", "0")

                        if ccd_atom.GetFormalCharge() == 0 and dim_formal_charge != 0:
                            bonded_atoms = list(ccd_atom.GetNeighbors())
                            bonded_atoms_over_two_bonds = list()

                            for bonded_atom in bonded_atoms:
                                bonded_atoms_over_two_bonds.extend(bonded_atom.GetNeighbors())
                            
                            if all(list(atom.GetFormalCharge() == 0 for atom in bonded_atoms + bonded_atoms_over_two_bonds)):
                                ccd_atom.SetProp("ChargedByDimorphite", "1")
                                ccd_atom.SetFormalCharge(dim_formal_charge)
                    
                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "formal_charges": dim_formal_charges,
                        "protonated_ligand": protonated_smiles,
                        "message": None
                        }

        return results

    # previous function
    def protonate_with_dimorphite(self, path: str, pH_min: float = 7.0, pH_max: float = 7.0) -> Chem.Mol:
        """
        Function for loading and protonating molecule given by path to PDB file.
        Achieved with dimorphite_dl.
        """

        print("---- [protonation] Loading molecule and preparing SMILES... ----")

        # loading molecule, removing H and generating SMILES
        CCD_mol = [x for x in Chem.SDMolSupplier(path)][0]
        CCD_mol = Chem.RemoveAllHs(CCD_mol)
        CCD_mol_smiles = Chem.MolToSmiles(CCD_mol)
        print(f"---- [protonation] Base SMILES: {CCD_mol_smiles} ----")

        # protonating SMILES with dimorphite
        prot_list = protonate_smiles(CCD_mol_smiles,
                                    ph_min=pH_min,
                                    ph_max=pH_max,
                                    precision=0.5)
        if not prot_list:
            raise RuntimeError(
                "Dimorphite-DL failed to protonate SMILES")

        # protonated SMILES (choosing from variants, taking first variant)
        protonated_smiles = prot_list[0]
        print(
            f"---- [protonation] Protonated SMILES (pH {pH_min, pH_max}): {protonated_smiles} ----")

        # creating Mol from SMILES
        prot_mol_no_h = Chem.MolFromSmiles(protonated_smiles)
        if prot_mol_no_h is None:
            raise RuntimeError(
                "Failed to convert from SMILES to Mol")

        # sanitizing
        try:
            Chem.SanitizeMol(prot_mol_no_h)
        except Exception:
            print("Sanitization failed")

        return prot_mol_no_h
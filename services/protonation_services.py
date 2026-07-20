from rdkit import Chem
from rdkit.Chem import rdFMCS
from dimorphite_dl import protonate_smiles
from services.logger_services import logger


class ProtonationService:
    """
    Service that protonates ligands using dimorphite_dl.
    Methods return an RDKit Mol without explicit hydrogens,
    leaving the addition of hydrogens to the HydrideService.
    """

    def __init__(self, max_variants: int = 128) -> None:
        self.max_variants = max_variants  # 128 is dimorphite default

    # canonical molecules are better for comparison
    def __canonical_smiles_no_h(self, mol: Chem.Mol) -> str:
        mol_no_h = Chem.RemoveAllHs(mol)
        return Chem.MolToSmiles(mol_no_h, canonical=True)

    # getting total charge and count of charged molecules
    def __charge_stats(self, mol: Chem.Mol) -> tuple[int, int]:
        total_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
        charged_atoms_count = sum(
            1 for atom in mol.GetAtoms() if atom.GetFormalCharge() != 0
        )
        return total_charge, charged_atoms_count

    # main function for assigning formal charges to ligands
    def assign_formal_charges_to_ligands(self, ccd_path: str, ligand_names: list | dict, pH_min: float = 7.0, pH_max: float = 7.0) -> dict:
        print("--- Assigning formal charges to ligands ---")

        results = dict()

        # iterating over molecules in CCD
        for CCD_mol_sdf in open(ccd_path, "r").read().split("$$$$\n"):
            mol_name = CCD_mol_sdf.partition("\n")[0]

            # iterating over ligands obtained from previous step
            if mol_name in ligand_names:
                # loading molecule
                supplier = Chem.SDMolSupplier()
                supplier.SetData(CCD_mol_sdf)
                ccd_mol = next(supplier)

                # if no ccd_mol or issue, skip
                if ccd_mol is None or mol_name in ["UNX", "UNL"]:
                    logger.add(
                        "CCD molecule could not be loaded or is unknown residue",
                        level="WARNING",
                        molecule_name=mol_name
                    )
                    results[mol_name] = {
                        "ligand": None,
                        "source_tool": "CCD",
                        "message": "The molecule cannot be loaded by RDKit and therefore the residue is left neutral."
                    }
                    continue

                # removing Hs
                ccd_mol = Chem.RemoveAllHs(ccd_mol)

                # converting Mol to SMILES
                smiles_ccd = Chem.MolToSmiles(ccd_mol)
                canonical_smiles_ccd = self.__canonical_smiles_no_h(ccd_mol)

                # protonating with Dimorphite-DL
                protonated_variants = protonate_smiles(
                    smiles_ccd,
                    ph_min=pH_min,
                    ph_max=pH_max,
                    max_variants=self.max_variants
                )
                # if protonation fails, keep CCD charges
                if not protonated_variants:
                    logger.add(
                        "Dimorphite-DL returned no protonation variants",
                        level="WARNING",
                        molecule_name=mol_name
                    )
                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "source_tool": "CCD",
                        "message": "Dimorphite-DL returned no protonation variants; formal charges are taken from CCD only."
                    }
                    continue

                # there are some variants and we need to select the best one
                selected_variant_smiles = None
                selected_variant_mol = None
                fallback_candidates = list()
                ccd_total_charge, ccd_charged_atoms_count = self.__charge_stats(
                    ccd_mol)

                # special case: keep CCD charged state when a single neutral variant is returned
                if len(protonated_variants) == 1:
                    single_variant_mol = Chem.MolFromSmiles(
                        protonated_variants[0])
                    if single_variant_mol is not None:
                        single_variant_mol = Chem.RemoveAllHs(
                            single_variant_mol)
                        single_total_charge, single_charged_atoms_count = self.__charge_stats(
                            single_variant_mol)
                        if (
                            single_total_charge == 0
                            and single_charged_atoms_count == 0
                            and (ccd_total_charge != 0 or ccd_charged_atoms_count > 0)
                        ):
                            selected_variant_smiles = smiles_ccd
                            selected_variant_mol = ccd_mol

                # iterating over variants
                for variant_smiles in protonated_variants:
                    if selected_variant_smiles is not None:
                        break
                    variant_mol = Chem.MolFromSmiles(variant_smiles)
                    if variant_mol is None:
                        continue

                    variant_mol = Chem.RemoveAllHs(variant_mol)
                    variant_canonical_smiles = self.__canonical_smiles_no_h(
                        variant_mol)
                    variant_total_charge, variant_charged_atoms_count = self.__charge_stats(
                        variant_mol)

                    # if CCD mol is same as one of generated variants, keep CCD mol
                    if variant_canonical_smiles == canonical_smiles_ccd:
                        selected_variant_smiles = variant_smiles
                        selected_variant_mol = variant_mol
                        break

                    # creating list of candidates
                    fallback_candidates.append(
                        (
                            variant_smiles,
                            variant_mol,
                            variant_total_charge,
                            variant_charged_atoms_count
                        )
                    )

                # if there is no match between CCD mol and one of generated variants
                # pick lowest total charge, then fewest charged atoms
                if selected_variant_smiles is None:
                    if not fallback_candidates:
                        logger.add(
                            "All protonation variants failed to parse",
                            level="WARNING",
                            molecule_name=mol_name
                        )
                        results[mol_name] = {
                            "ligand": ccd_mol,
                            "source_tool": "CCD",
                            "message": "All Dimorphite-DL variants failed to parse; formal charges are taken from CCD only."
                        }
                        continue

                    # selecting best candidate
                    selected_variant_smiles, selected_variant_mol, _, _ = min(
                        fallback_candidates,
                        key=lambda x: (abs(x[2]), x[3])
                    )

                protonated_smiles = selected_variant_smiles
                dim_mol = selected_variant_mol

                # mapping original molecule and molecule processed by Dimorphite-DL
                params = rdFMCS.MCSParameters()
                params.AtomTyper = rdFMCS.AtomCompare.CompareElements
                params.BondTyper = rdFMCS.BondCompare.CompareOrder
                params.BondCompareParameters.RingMatchesRingOnly = True
                params.BondCompareParameters.CompleteRingsOnly = True
                params.AtomCompareParameters.MatchFormalCharge = False
                params.Timeout = 60
                mcs = rdFMCS.FindMCS([ccd_mol, dim_mol], params)
                atom_indices_map = [x[1] for x in sorted(zip(dim_mol.GetSubstructMatch(
                    mcs.queryMol), ccd_mol.GetSubstructMatch(mcs.queryMol)))]

                if len(dim_mol.GetAtoms()) != len(atom_indices_map):
                    logger.add(
                        "Formal charge mapping from Dimorphite-DL to CCD failed",
                        level="WARNING",
                        molecule_name=mol_name,
                        dim_atom_count=len(dim_mol.GetAtoms()),
                        mapped_atom_count=len(atom_indices_map)
                    )
                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "protonated_ligand": protonated_smiles,
                        "source_tool": "CCD",
                        "message": "Mapping of formal charges from Dimorphite-DL to CCD failed and therefore formal charges are taken from CCD only."
                    }
                else:
                    dim_formal_charges = list(atom.GetFormalCharge() for _, atom in sorted(
                        zip(atom_indices_map, dim_mol.GetAtoms())))

                    for ccd_atom, dim_formal_charge in zip(ccd_mol.GetAtoms(), dim_formal_charges):
                        ccd_atom.SetProp("ChargedByDimorphite", "0")

                        if ccd_atom.GetFormalCharge() == 0 and dim_formal_charge != 0:
                            bonded_atoms = list(ccd_atom.GetNeighbors())
                            bonded_atoms_over_two_bonds = list()

                            for bonded_atom in bonded_atoms:
                                bonded_atoms_over_two_bonds.extend(
                                    bonded_atom.GetNeighbors())

                            # delete this if, Ondra told to do it :D
                            # if all(list(atom.GetFormalCharge() == 0 for atom in bonded_atoms + bonded_atoms_over_two_bonds)):
                            ccd_atom.SetProp("ChargedByDimorphite", "1")
                            ccd_atom.SetFormalCharge(dim_formal_charge)

                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "formal_charges": dim_formal_charges,
                        "protonated_ligand": protonated_smiles,
                        "source_tool": "Dimorphite-DL",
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
            logger.add(
                "Dimorphite-DL failed to protonate SMILES",
                level="ERROR",
                path=path
            )
            raise RuntimeError(
                "Dimorphite-DL failed to protonate SMILES")

        # protonated SMILES (choosing from variants, taking first variant)
        protonated_smiles = prot_list[0]
        print(
            f"---- [protonation] Protonated SMILES (pH {pH_min, pH_max}): {protonated_smiles} ----")

        # creating Mol from SMILES
        prot_mol_no_h = Chem.MolFromSmiles(protonated_smiles)
        if prot_mol_no_h is None:
            logger.add(
                "Failed to convert protonated SMILES to molecule",
                level="ERROR",
                protonated_smiles=protonated_smiles
            )
            raise RuntimeError(
                "Failed to convert from SMILES to Mol")

        # sanitizing
        try:
            Chem.SanitizeMol(prot_mol_no_h)
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Sanitization failed for protonated molecule"
            )
            print("Sanitization failed")

        return prot_mol_no_h

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dimorphite_dl import protonate_smiles
from rdkit import Chem
from rdkit.Chem import rdFMCS

from hydra_workflow.services.logger_services import logger

# curated ligand protonation table, shipped with the package
LIGAND_TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "ligand_protonation_table_v1.json"


class ChargesService:
    """
    Service that assigns formal charges to ligands.

    The service first checks a curated ligand table and, if there is no match,
    falls back to the existing CCD + Dimorphite-DL workflow.
    """

    def __init__(
        self,
        max_variants: int = 128,
        ligand_table_path: str | Path = LIGAND_TABLE_PATH,
    ) -> None:
        self.max_variants = max_variants  # 128 is dimorphite default
        self.ligand_table_path = Path(ligand_table_path)
        self.ligand_table_problems: list[tuple[str | None, str, str]] = []
        self.ligand_table = self.__load_ligand_table(self.ligand_table_path)

    def __normalize_name(self, value: Any) -> str:
        return str(value).strip().upper()

    # canonical molecules are better for comparison
    def __canonical_smiles_no_h(self, mol: Chem.Mol) -> str:
        mol_no_h = Chem.RemoveAllHs(mol)
        return Chem.MolToSmiles(mol_no_h, canonical=True)

    # total formal charge and number of charged atoms
    def __charge_stats(self, mol: Chem.Mol) -> tuple[int, int]:
        total_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
        charged_atoms_count = sum(
            1 for atom in mol.GetAtoms() if atom.GetFormalCharge() != 0
        )
        return total_charge, charged_atoms_count

    # (lower, upper) with reversed bounds swapped; None if invalid
    def __normalize_pH_range(self, value: Any) -> tuple[float, float] | None:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None

        try:
            lower = float(value[0])
            upper = float(value[1])
        except (TypeError, ValueError):
            return None

        if lower > upper:
            lower, upper = upper, lower

        return lower, upper

    def __load_ligand_table(self, table_path: Path) -> dict[str, list[dict[str, Any]]]:
        problems = self.ligand_table_problems
        if not table_path.exists():
            problems.append((None, "WARNING", "Curated ligand table not found; falling back to CCD/Dimorphite only"))
            return {}

        try:
            payload = json.loads(table_path.read_text(encoding="utf-8"))
        except Exception as exc:
            problems.append((None, "ERROR", f"Failed to load curated ligand table: {exc}"))
            return {}

        if not isinstance(payload, dict):
            problems.append((None, "WARNING", "Curated ligand table must contain a JSON object"))
            return {}

        table: dict[str, list[dict[str, Any]]] = {}

        for raw_ligand_name, raw_entries in payload.items():
            ligand_name = self.__normalize_name(raw_ligand_name)
            if not ligand_name or not isinstance(raw_entries, list):
                problems.append((ligand_name, "WARNING", f"Curated ligand table entry for {raw_ligand_name} skipped: invalid entry"))
                continue

            for raw_entry in raw_entries:
                if not isinstance(raw_entry, dict):
                    problems.append((ligand_name, "WARNING", f"Curated ligand table entry for {ligand_name} skipped: invalid entry"))
                    continue

                # getting pH range e.g. [0.0, 2.0]
                pH_range = self.__normalize_pH_range(raw_entry.get("pH_range"))

                if not pH_range:
                    problems.append((ligand_name, "WARNING", f"Curated ligand table entry for {ligand_name} skipped: invalid pH range"))
                    continue

                raw_charge_map = raw_entry.get("formal_charges_map", {})

                if not isinstance(raw_charge_map, dict):
                    problems.append((ligand_name, "WARNING", f"Curated ligand table entry for {ligand_name} skipped: invalid charge map"))
                    continue

                normalized_charge_map: dict[str, int] = {}
                for atom_name, charge in raw_charge_map.items():
                    normalized_atom_name = self.__normalize_name(atom_name)

                    if not normalized_atom_name:
                        continue

                    try:
                        normalized_charge_map[normalized_atom_name] = int(charge)
                    except (TypeError, ValueError):
                        problems.append((ligand_name, "WARNING", f"Curated ligand table entry for {ligand_name}: non-integer formal charge of atom {atom_name} skipped"))

                normalized_entry = {
                    "ligand_name": ligand_name,
                    "pH_range": [pH_range[0], pH_range[1]],
                    "formal_charges_map": normalized_charge_map,
                }
                table.setdefault(ligand_name, []).append(normalized_entry)

        return table

    def __pH_matches(self, pH: float, pH_range: list[float]) -> bool:
        lower_bound, upper_bound = float(pH_range[0]), float(pH_range[1])
        return lower_bound <= float(pH) <= upper_bound

    def __select_json_entry(
        self,
        ligand_name: str,
        pH: float,
    ) -> dict[str, Any] | None:
        """
        Curated table entry of the ligand whose pH range contains pH, or None.
        """

        entries = self.ligand_table.get(ligand_name, [])

        matches = [
            entry
            for entry in entries
            if self.__pH_matches(pH, entry["pH_range"])
        ]

        if not matches:
            return None

        if len(matches) > 1:
            # highest lower bound wins; on a tie, the lowest upper bound
            selected_match = max(
                matches,
                key=lambda entry: (
                    float(entry["pH_range"][0]),
                    -float(entry["pH_range"][1]),
                ),
            )
            message = "Multiple curated ligand states matched the requested pH; using the most specific highest-pH entry"
            logger.add(
                message,
                level="INFO",
                ligand_name=ligand_name,
                pH=pH,
                match_count=len(matches),
                selected_pH_range=selected_match["pH_range"],
            )
            # the message is logged per ligand instance by the Hydride ligand stage
            return {**selected_match, "message": message}

        return matches[0]

    def __ccd_records(self, ccd_file: Any, ligands_list: set[str]) -> Any:
        """Records of the CCD file whose first line (normalised name) is in
        ligands_list, in file order, scanned line by line.

        Each record is exactly what ``ccd_file.read().split("$$$$\\n")`` gives
        (text between separators, without the separator), without holding the
        whole file in memory.
        """

        parts: list[str] | None = None
        record_start = True
        for line in ccd_file:
            # "$$$$\n" can only end a line; it ends the record, the text before it belongs to it
            record_end = line.endswith("$$$$\n")
            text = line[:-5] if record_end else line
            if record_start:
                record_start = False
                wanted = self.__normalize_name(text.partition("\n")[0]) in ligands_list
                parts = [] if wanted else None
            if parts is not None:
                parts.append(text)
            if record_end:
                if parts is not None:
                    yield "".join(parts)
                parts = None
                record_start = True

        # the text after the last separator is a record too (empty when the file ends with one)
        if record_start:
            if self.__normalize_name("") in ligands_list:
                yield ""
        elif parts is not None:
            yield "".join(parts)

    def __assign_remaining_ligands_from_ccd_and_dimo(
        self,
        ccd_path: str,
        ligands_list: set[str],
        pH: float,
    ) -> dict[str, dict[str, Any]]:
        """
        Function for assigning formal charges to ligands with CCD and Dimorphite
        """

        results: dict[str, dict[str, Any]] = {}

        with open(ccd_path, "r", encoding="utf-8") as ccd_file:
            for CCD_mol_sdf in self.__ccd_records(ccd_file, ligands_list):
                mol_name = self.__normalize_name(CCD_mol_sdf.partition("\n")[0])

                if mol_name not in ligands_list:
                    continue

                supplier = Chem.SDMolSupplier()
                supplier.SetData(CCD_mol_sdf)
                ccd_mol = next(supplier)

                # unloadable molecule or unknown residue (UNX/UNL): left neutral
                if ccd_mol is None or mol_name in {"UNX", "UNL"}:
                    logger.add(
                        "CCD molecule could not be loaded or is unknown residue",
                        level="INFO",
                        molecule_name=mol_name,
                    )
                    results[mol_name] = {
                        "ligand": None,
                        "source_tool": "CCD",
                        "message": "The molecule cannot be loaded by RDKit and therefore the residue is left neutral.",
                    }
                    continue

                ccd_mol = Chem.RemoveAllHs(ccd_mol)
                smiles_ccd = Chem.MolToSmiles(ccd_mol)
                canonical_smiles_ccd = self.__canonical_smiles_no_h(ccd_mol)

                # a single Dimorphite-DL variant over pH 0-14 means the CCD charges are used
                try:
                    broad_pH_variants = protonate_smiles(
                        smiles_ccd,
                        ph_min=0,
                        ph_max=14,
                        max_variants=self.max_variants,
                    )
                except Exception as exc:
                    logger.add_exception(
                        exc,
                        message=f"Dimorphite-DL broad pH probe failed for {mol_name}; continuing with requested pH",
                        molecule_name=mol_name,
                    )
                    broad_pH_variants = None
                if broad_pH_variants is not None and len(broad_pH_variants) == 1:
                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "formal_charges": [
                            atom.GetFormalCharge() for atom in ccd_mol.GetAtoms()
                        ],
                        "source_tool": "CCD",
                        # an expected outcome (INFO below), not a warning for each instance
                        "message": None,
                    }
                    logger.add(
                        "Ligand has a unique Dimorphite-DL state over pH 0-14; using CCD charges",
                        level="INFO",
                        molecule_name=mol_name,
                        pH_range=[0, 14],
                    )
                    continue

                dimo_protonated_variants = protonate_smiles(
                    smiles_ccd,
                    ph_min=pH,
                    ph_max=pH,
                    precision=0.0,
                    max_variants=self.max_variants,
                )

                if not dimo_protonated_variants:
                    logger.add(
                        "Dimorphite-DL returned no protonation variants",
                        level="INFO",
                        molecule_name=mol_name,
                    )
                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "source_tool": "CCD",
                        "message": "Dimorphite-DL returned no protonation variants; formal charges are taken from CCD only.",
                    }
                    continue

                selected_variant_smiles = None
                selected_variant_mol = None
                fallback_candidates = list()

                ccd_total_charge, ccd_charged_atoms_count = self.__charge_stats(ccd_mol)

                # special case: keep CCD charged state when a single neutral variant is returned from Dimorphite
                if len(dimo_protonated_variants) == 1:
                    single_variant_mol = Chem.MolFromSmiles(dimo_protonated_variants[0])
                    if single_variant_mol is not None:
                        single_variant_mol = Chem.RemoveAllHs(single_variant_mol)
                        single_total_charge, single_charged_atoms_count = self.__charge_stats(
                            single_variant_mol
                        )

                        single_variant_has_zero_total_charge = single_total_charge == 0
                        single_variant_has_no_charged_atoms = single_charged_atoms_count == 0
                        ccd_has_any_charge = (
                            ccd_total_charge != 0 or ccd_charged_atoms_count > 0
                        )
                        if (
                            single_variant_has_zero_total_charge
                            and single_variant_has_no_charged_atoms
                            and ccd_has_any_charge
                        ):
                            selected_variant_smiles = smiles_ccd
                            selected_variant_mol = ccd_mol

                # iterate over variants only if the special case above did not select one
                if selected_variant_smiles is None:
                    for variant_smiles in dimo_protonated_variants:
                        variant_mol = Chem.MolFromSmiles(variant_smiles)
                        if variant_mol is None:
                            continue

                        variant_mol = Chem.RemoveAllHs(variant_mol)
                        variant_canonical_smiles = self.__canonical_smiles_no_h(variant_mol)
                        variant_total_charge, variant_charged_atoms_count = self.__charge_stats(
                            variant_mol
                        )

                        # if CCD mol is same as one of generated variants, keep CCD mol
                        if variant_canonical_smiles == canonical_smiles_ccd:
                            selected_variant_smiles = variant_smiles
                            selected_variant_mol = variant_mol
                            break

                        fallback_candidates.append(
                            (
                                variant_smiles,
                                variant_mol,
                                variant_total_charge,
                                variant_charged_atoms_count,
                            )
                        )

                # if there is no match between CCD mol and one of generated variants
                # pick lowest total charge, then fewest charged atoms
                if selected_variant_smiles is None:
                    if not fallback_candidates:
                        logger.add(
                            "All protonation variants failed to parse",
                            level="INFO",
                            molecule_name=mol_name,
                        )
                        results[mol_name] = {
                            "ligand": ccd_mol,
                            "source_tool": "CCD",
                            "message": "All Dimorphite-DL variants failed to parse; formal charges are taken from CCD only.",
                        }
                        continue

                    selected_variant_smiles, selected_variant_mol, _, _ = min(
                        fallback_candidates,
                        key=lambda x: (abs(x[2]), x[3]),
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
                atom_indices_map = [
                    x[1]
                    for x in sorted(
                        zip(
                            dim_mol.GetSubstructMatch(mcs.queryMol),
                            ccd_mol.GetSubstructMatch(mcs.queryMol),
                        )
                    )
                ]

                if len(dim_mol.GetAtoms()) != len(atom_indices_map):
                    logger.add(
                        "Formal charge mapping from Dimorphite-DL to CCD failed",
                        level="INFO",
                        molecule_name=mol_name,
                        dim_atom_count=len(dim_mol.GetAtoms()),
                        mapped_atom_count=len(atom_indices_map),
                    )
                    results[mol_name] = {
                        "ligand": ccd_mol,
                        "protonated_ligand": protonated_smiles,
                        "source_tool": "CCD",
                        "message": "Mapping of formal charges from Dimorphite-DL to CCD failed and therefore formal charges are taken from CCD only.",
                    }
                    continue

                dim_formal_charges = list(
                    atom.GetFormalCharge()
                    for _, atom in sorted(zip(atom_indices_map, dim_mol.GetAtoms()))
                )

                for ccd_atom, dim_formal_charge in zip(ccd_mol.GetAtoms(), dim_formal_charges):
                    ccd_atom.SetProp("ChargedByDimorphite", "0")

                    if ccd_atom.GetFormalCharge() == 0 and dim_formal_charge != 0:
                        bonded_atoms = list(ccd_atom.GetNeighbors())
                        bonded_atoms_over_two_bonds = list()

                        for bonded_atom in bonded_atoms:
                            bonded_atoms_over_two_bonds.extend(bonded_atom.GetNeighbors())

                        # charged regardless of the charges of neighbouring atoms
                        ccd_atom.SetProp("ChargedByDimorphite", "1")
                        ccd_atom.SetFormalCharge(dim_formal_charge)

                results[mol_name] = {
                    "ligand": ccd_mol,
                    "formal_charges": dim_formal_charges,
                    "protonated_ligand": protonated_smiles,
                    "source_tool": "Dimorphite-DL",
                    "message": None,
                }

        # no assignment, as before; the entry only makes the Hydride ligand stage log each instance
        for mol_name in ligands_list - results.keys():
            results[mol_name] = {
                "ligand": None,
                "source_tool": "CCD",
                "message": "The ligand is not in the CCD file, so no formal charges are assigned from CCD or Dimorphite-DL.",
            }

        return results

    def assign_formal_charges_to_ligands(
            self,
            ccd_path: str,
            ligands_list: list[str],
            pH: float = 7.0,
        ) -> dict[str, dict[str, Any]]:
        """
        Function for assigning formal charges to ligands. Ligands are present in the list of ligand names.

        It returns a dictionary in the following form:

        {
            "LIGAND_NAME": {
                "ligand": "RDKit molecule object, or None if it could not be loaded",
                "formal_charges": "list of integer formal charges, when available",
                "formal_charges_map": "mapping of atom names to non-zero formal charges for curated entries",
                "protonated_ligand": "protonated SMILES string, when available",
                "source_tool": "tool or data source used for the assignment",
                "charge_assignment_mode": "assignment strategy, for curated entries",
                "pH_range": "pH range of the matching curated entry",
                "message": "warning logged for each instance of the ligand, or None",
            }
        }

        The outer dictionary key is the normalized ligand name. Optional keys
        are included only when they apply to the selected assignment path.
        """

        logger.add("Assigning formal charges to extracted ligands")

        normalized_ligands = [
            self.__normalize_name(name)
            for name in ligands_list
            if str(name).strip()
        ]

        # table-wide problems always, entry problems only for ligands of this structure
        for ligand_name, level, message in self.ligand_table_problems:
            if ligand_name is None or ligand_name in normalized_ligands:
                logger.add(message, level=level)

        results = dict()
        remaining_ligands = set()

        for ligand_name in normalized_ligands:
            json_entry = self.__select_json_entry(ligand_name, pH)

            if json_entry is not None:
                results[ligand_name] = {
                    "formal_charges_map": dict(json_entry["formal_charges_map"]),
                    "source_tool": "LigandTable",
                    "charge_assignment_mode": "direct_atom_map",
                    "pH_range": list(json_entry["pH_range"]),
                    "message": json_entry.get("message"),
                }

                logger.add(
                    "Ligand matched curated ligand table",
                    level="INFO",
                    ligand_name=ligand_name,
                    pH=pH,
                    pH_range=json_entry["pH_range"],
                    assignment_tool="LigandTable",
                )
                continue

            remaining_ligands.add(ligand_name)

        # ligands missing from the curated table go through CCD and Dimorphite-DL
        if remaining_ligands:
            fallback_results = self.__assign_remaining_ligands_from_ccd_and_dimo(
                ccd_path=ccd_path,
                ligands_list=remaining_ligands,
                pH=pH,
            )

            results.update(fallback_results)
        
        logger.add(
            "Ligand protonation and charge assignment completed",
            ligand_count=len(results)
        )

        return results

    def protonate_with_dimorphite(
        self,
        path: str,
        pH: float = 7.0,
    ) -> Chem.Mol:
        """
        Load the first molecule of an SDF file and protonate it at pH with
        Dimorphite-DL.
        """

        print("---- [protonation] Loading molecule and preparing SMILES... ----")

        CCD_mol = [x for x in Chem.SDMolSupplier(path)][0]
        CCD_mol = Chem.RemoveAllHs(CCD_mol)
        CCD_mol_smiles = Chem.MolToSmiles(CCD_mol)
        print(f"---- [protonation] Base SMILES: {CCD_mol_smiles} ----")

        prot_list = protonate_smiles(
            CCD_mol_smiles,
            ph_min=pH,
            ph_max=pH,
            precision=0.5,
        )
        if not prot_list:
            logger.add(
                "Dimorphite-DL failed to protonate SMILES",
                level="ERROR",
                path=path,
            )
            raise RuntimeError("Dimorphite-DL failed to protonate SMILES")

        # first Dimorphite-DL variant
        protonated_smiles = prot_list[0]
        print(
            f"---- [protonation] Protonated SMILES (pH {pH}): {protonated_smiles} ----"
        )

        prot_mol_no_h = Chem.MolFromSmiles(protonated_smiles)
        if prot_mol_no_h is None:
            logger.add(
                "Failed to convert protonated SMILES to molecule",
                level="ERROR",
                protonated_smiles=protonated_smiles,
            )
            raise RuntimeError("Failed to convert from SMILES to Mol")

        try:
            Chem.SanitizeMol(prot_mol_no_h)
        except Exception as exc:
            logger.add_exception(
                exc,
                message="Sanitization failed for protonated molecule",
            )
            print("Sanitization failed")

        return prot_mol_no_h

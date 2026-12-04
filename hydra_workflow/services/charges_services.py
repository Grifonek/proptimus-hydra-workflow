from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dimorphite_dl import protonate_smiles
from rdkit import Chem
from rdkit.Chem import rdFMCS

from hydra_workflow.services.ligand_bonds import biotite_knows_residue
from hydra_workflow.services.logger_services import logger

# curated ligand protonation table, shipped with the package
LIGAND_TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "ligand_protonation_table_v1.json"
# curated cofactor charges (issue #6), shipped with the package; takes precedence over the table above
COFACTOR_TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "cofactor_charges_v1.json"
COFACTOR_TABLE_KEYS = ("name", "state", "atom_charges", "total_charge", "sources", "note")
# the cofactor table describes the state at physiological pH; outside this range each instance is warned about
COFACTOR_PH_RANGE = (6.0, 8.5)
HEME_CODES = frozenset({"HEM", "HEC"})
# assignment_tool / source_tool of residues charged from the cofactor table
COFACTOR_TABLE_TOOL = "CofactorTable"
HEME_WARNING = (
    "heme Fe taken as Fe(II) (cofactor table); the oxidation state (Fe(III) met/resting forms, "
    "Fe(IV) compounds I/II) is not encoded in the CCD code"
)


class CofactorTableError(ValueError):
    """The cofactor table is malformed; the run fails."""


def load_cofactor_table(table_path: str | Path) -> dict[str, dict[str, Any]]:
    """Entries of the cofactor table keyed by normalised CCD code; raises
    CofactorTableError on a missing or malformed file, a non-integer charge or
    an entry whose atom charges do not sum to its total_charge."""

    table_path = Path(table_path)

    def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in pairs]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            raise CofactorTableError(
                f"Cofactor table {table_path}: key listed twice: {', '.join(duplicates)}"
            )
        return dict(pairs)

    try:
        payload = json.loads(
            table_path.read_text(encoding="utf-8"), object_pairs_hook=no_duplicate_keys
        )
    except CofactorTableError:
        raise
    except (OSError, ValueError) as exc:
        raise CofactorTableError(f"Cofactor table {table_path} could not be read: {exc}") from exc
    if not isinstance(payload, dict):
        raise CofactorTableError(f"Cofactor table {table_path} must contain a JSON object")

    def is_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    table: dict[str, dict[str, Any]] = {}
    for raw_code, entry in payload.items():
        code = str(raw_code).strip().upper()
        where = f"Cofactor table entry {raw_code}"
        if not code:
            raise CofactorTableError(f"{where}: empty CCD code")
        if code in table:
            raise CofactorTableError(f"{where}: CCD code {code} is listed twice")
        if not isinstance(entry, dict):
            raise CofactorTableError(f"{where}: must be a JSON object")
        missing = [key for key in COFACTOR_TABLE_KEYS if key not in entry]
        if missing:
            raise CofactorTableError(f"{where}: missing keys {', '.join(missing)}")
        for key in ("name", "state", "note"):
            if not isinstance(entry[key], str):
                raise CofactorTableError(f"{where}: {key} must be a string")
        if not isinstance(entry["sources"], list) or not all(
            isinstance(source, str) and source.strip() for source in entry["sources"]
        ):
            raise CofactorTableError(f"{where}: sources must be a list of non-empty strings")
        if not is_int(entry["total_charge"]):
            raise CofactorTableError(f"{where}: total_charge must be an integer")
        atom_charges = entry["atom_charges"]
        if not isinstance(atom_charges, dict):
            raise CofactorTableError(f"{where}: atom_charges must be a JSON object")
        charges: dict[str, int] = {}
        for raw_atom, charge in atom_charges.items():
            atom = str(raw_atom).strip().upper()
            if not atom or atom in charges:
                raise CofactorTableError(f"{where}: invalid or duplicate atom name {raw_atom!r}")
            if not is_int(charge) or charge == 0:
                raise CofactorTableError(
                    f"{where}: charge of atom {raw_atom} must be a non-zero integer, got {charge!r}"
                )
            charges[atom] = charge
        if sum(charges.values()) != entry["total_charge"]:
            raise CofactorTableError(
                f"{where}: atom charges sum to {sum(charges.values())}, "
                f"but total_charge is {entry['total_charge']}"
            )
        table[code] = {**entry, "atom_charges": charges}
    return table


def sdf_bond_mol(record: str) -> Chem.Mol | None:
    """Heavy atoms and bonds of one CCD SDF record as the file gives them
    (orders 1/2/3, no sanitisation), or None. Atom indices are those of the
    sanitised molecule without hydrogens used for the charges."""

    supplier = Chem.SDMolSupplier()
    supplier.SetData(record, sanitize=False, removeHs=False)
    try:
        mol = next(supplier)
    except StopIteration:
        return None
    if mol is None:
        return None
    try:
        mol.UpdatePropertyCache(strict=False)
        mol = Chem.RemoveAllHs(mol, sanitize=False)
        Chem.FastFindRings(mol)
    except Exception:
        return None
    if any(
        bond.GetBondType() not in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
        for bond in mol.GetBonds()
    ):
        return None
    return mol


class ChargesService:
    """
    Service that assigns formal charges to ligands.

    The service first checks the cofactor table, then the curated ligand table
    and, if neither matches, falls back to the existing CCD + Dimorphite-DL workflow.
    """

    def __init__(
        self,
        max_variants: int = 128,
        ligand_table_path: str | Path = LIGAND_TABLE_PATH,
        cofactor_table_path: str | Path | None = None,
    ) -> None:
        self.max_variants = max_variants  # 128 is dimorphite default
        self.ligand_table_path = Path(ligand_table_path)
        self.ligand_table_problems: list[tuple[str | None, str, str]] = []
        self.ligand_table = self.__load_ligand_table(self.ligand_table_path)
        # None: the shipped table (COFACTOR_TABLE_PATH, read when the service is created)
        self.cofactor_table_path = Path(cofactor_table_path or COFACTOR_TABLE_PATH)
        self.cofactor_table = load_cofactor_table(self.cofactor_table_path)
        in_both = sorted(self.cofactor_table.keys() & self.ligand_table.keys())
        if in_both:
            raise CofactorTableError(
                "CCD codes in both the cofactor table and the curated ligand table: "
                + ", ".join(in_both)
            )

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

    def __sdf_bond_mols(self, ccd_path: str, ligands: set[str]) -> dict[str, Chem.Mol | None]:
        """SDF bond molecules (sdf_bond_mol) of the ligands, read from the CCD file"""

        mols: dict[str, Chem.Mol | None] = {}
        with open(ccd_path, "r", encoding="utf-8") as ccd_file:
            for record in self.__ccd_records(ccd_file, ligands):
                name = self.__normalize_name(record.partition("\n")[0])
                if name in ligands and name not in mols:
                    mols[name] = sdf_bond_mol(record)
        return mols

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
        # SDF records of the scanned ligands, for their bonds (issue #6)
        sdf_records: dict[str, str] = {}

        with open(ccd_path, "r", encoding="utf-8") as ccd_file:
            for CCD_mol_sdf in self.__ccd_records(ccd_file, ligands_list):
                mol_name = self.__normalize_name(CCD_mol_sdf.partition("\n")[0])

                if mol_name not in ligands_list:
                    continue
                sdf_records[mol_name] = CCD_mol_sdf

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
                        # bonds only (issue #6), for residues missing from biotite's CCD
                        "sdf_mol": None if mol_name in {"UNX", "UNL"} else sdf_bond_mol(CCD_mol_sdf),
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

        # the ligand's SDF molecule as the file gives its bonds: the Hydride ligand stage
        # takes the bonds of residues missing from biotite's CCD from it (issue #6)
        for mol_name, record in sdf_records.items():
            if mol_name in results and "sdf_mol" not in results[mol_name]:
                results[mol_name]["sdf_mol"] = sdf_bond_mol(record)

        # no assignment, as before; the entry only makes the Hydride ligand stage log each instance
        # (no "sdf_mol": the ligand has no SDF record)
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
                "total_charge": "expected total charge, for cofactor table entries",
                "instance_warnings": "warnings logged for each instance, for cofactor table entries",
                "sdf_mol": "the pinned SDF molecule as the file gives its bonds (or None), when the ligand was looked up there",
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
        # table ligands missing from biotite's CCD: their SDF molecule is needed for the bonds
        bond_only_ligands = set()

        for ligand_name in normalized_ligands:
            cofactor_entry = self.cofactor_table.get(ligand_name)
            if cofactor_entry is not None:
                instance_warnings = []
                if not COFACTOR_PH_RANGE[0] <= float(pH) <= COFACTOR_PH_RANGE[1]:
                    instance_warnings.append(
                        f"pH {pH} is outside {COFACTOR_PH_RANGE[0]}-{COFACTOR_PH_RANGE[1]}: the "
                        f"cofactor table state of {ligand_name} ({cofactor_entry['state']}) assumes "
                        "neutral pH; its charges are applied anyway"
                    )
                if ligand_name in HEME_CODES:
                    instance_warnings.append(HEME_WARNING)
                results[ligand_name] = {
                    "formal_charges_map": dict(cofactor_entry["atom_charges"]),
                    "source_tool": COFACTOR_TABLE_TOOL,
                    "charge_assignment_mode": "direct_atom_map",
                    "total_charge": int(cofactor_entry["total_charge"]),
                    "instance_warnings": instance_warnings,
                    "message": None,
                }
                logger.add(
                    "Ligand matched cofactor table",
                    level="INFO",
                    ligand_name=ligand_name,
                    pH=pH,
                    state=cofactor_entry["state"],
                    total_charge=cofactor_entry["total_charge"],
                    sources=cofactor_entry["sources"],
                    assignment_tool=COFACTOR_TABLE_TOOL,
                )
                if not biotite_knows_residue(ligand_name):
                    bond_only_ligands.add(ligand_name)
                continue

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
                if not biotite_knows_residue(ligand_name):
                    bond_only_ligands.add(ligand_name)
                continue

            remaining_ligands.add(ligand_name)

        if bond_only_ligands:
            for ligand_name, sdf_mol in self.__sdf_bond_mols(ccd_path, bond_only_ligands).items():
                results[ligand_name]["sdf_mol"] = sdf_mol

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

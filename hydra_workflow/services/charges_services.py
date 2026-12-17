from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dimorphite_dl import protonate_smiles
from rdkit import Chem
from rdkit.Chem import rdFMCS

from hydra_workflow.services.ccd_records import ccd_records
from hydra_workflow.services.ligand_bonds import biotite_knows_residue
from hydra_workflow.services.event_codes import EventCode
from hydra_workflow.services.logger_services import logger

# curated ligand protonation table, shipped with the package
LIGAND_TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "ligand_protonation_table_v2.json"
# assignment_tool / source_tool of residues charged from the curated ligand table
LIGAND_TABLE_TOOL = "LigandTable"
# every ligand's states must cover this pH range, without gaps or overlaps
TABLE_PH_RANGE = (0.0, 14.0)


def is_amide_like_nitrogen(atom: Chem.Atom) -> bool:
    """An N single-bonded to an atom with a double bond to O or S: amide, lactam, imide,
    carbamate, urea, thioamide, sulfonamide, phosphoramide; its lone pair is delocalised,
    so it is not basic"""

    if atom.GetSymbol() != "N":
        return False
    for bond in atom.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        neighbour = bond.GetOtherAtom(atom)
        for neighbour_bond in neighbour.GetBonds():
            other = neighbour_bond.GetOtherAtom(neighbour)
            if (
                neighbour_bond.GetBondType() == Chem.BondType.DOUBLE
                and other.GetSymbol() in ("O", "S")
            ):
                return True
    return False


class LigandTableError(ValueError):
    """The curated ligand table file is missing; the run fails."""


#: one problem of the curated ligand table: (ligand code or None for the whole
#: file, log level, message); logged by assign_formal_charges_to_ligands
TableProblem = tuple[str | None, str, str]


class _Pairs(dict):
    """A JSON object that keeps every (key, value) pair, so keys listed twice are seen"""

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        super().__init__(pairs)
        self.pairs = pairs

    def duplicates(self) -> list[str]:
        keys = [key for key, _ in self.pairs]
        return sorted({key for key in keys if keys.count(key) > 1})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _table_state(raw_state: Any) -> tuple[dict[str, Any] | None, str | None]:
    """One pH state of a ligand as {"pH_range", "formal_charges_map", "total_charge"},
    or (None, why it is invalid)"""

    if not isinstance(raw_state, dict):
        return None, "a state is not a JSON object"
    if isinstance(raw_state, _Pairs) and raw_state.duplicates():
        return None, f"a state lists {', '.join(raw_state.duplicates())} twice"
    pH_range = raw_state.get("pH_range")
    if (
        not isinstance(pH_range, list)
        or len(pH_range) != 2
        or not all(_is_number(bound) for bound in pH_range)
        or not float(pH_range[0]) < float(pH_range[1])
    ):
        return None, f"invalid pH_range {pH_range!r} (two numbers, lower first)"
    raw_charges = raw_state.get("formal_charges_map")
    if not isinstance(raw_charges, dict):
        return None, f"pH {pH_range}: formal_charges_map is not a JSON object"
    if isinstance(raw_charges, _Pairs) and raw_charges.duplicates():
        return None, f"pH {pH_range}: atom {', '.join(raw_charges.duplicates())} listed twice"
    charges: dict[str, int] = {}
    for raw_atom, charge in raw_charges.items():
        atom = str(raw_atom).strip().upper()
        if not atom or atom in charges:
            return None, f"pH {pH_range}: empty or duplicate atom name {raw_atom!r}"
        if not isinstance(charge, int) or isinstance(charge, bool) or charge == 0:
            return None, f"pH {pH_range}: charge of atom {raw_atom} must be a non-zero integer, got {charge!r}"
        charges[atom] = charge
    return {
        "pH_range": [float(pH_range[0]), float(pH_range[1])],
        "formal_charges_map": charges,
        "total_charge": sum(charges.values()),
    }, None


def _table_states(raw_states: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """The pH states of one ligand sorted by pH, or (None, why they are invalid):
    they must cover TABLE_PH_RANGE without gaps or overlaps"""

    if not isinstance(raw_states, list) or not raw_states:
        return None, "must be a non-empty list of pH states"
    states = []
    for raw_state in raw_states:
        state, problem = _table_state(raw_state)
        if state is None:
            return None, problem
        states.append(state)
    states.sort(key=lambda state: state["pH_range"])
    bounds = [state["pH_range"] for state in states]
    if (
        bounds[0][0] != TABLE_PH_RANGE[0]
        or bounds[-1][1] != TABLE_PH_RANGE[1]
        or any(previous[1] != following[0] for previous, following in zip(bounds, bounds[1:]))
    ):
        return None, (
            f"pH ranges {bounds} must cover {TABLE_PH_RANGE[0]}-{TABLE_PH_RANGE[1]} "
            "without gaps or overlaps"
        )
    return states, None


def load_ligand_table(table_path: str | Path) -> tuple[dict[str, list[dict[str, Any]]], list[TableProblem]]:
    """States of the curated ligand table keyed by normalised CCD code, each list
    sorted by pH, and the problems found. Only a missing file raises
    LigandTableError; an unreadable file gives an empty table, a ligand with an
    invalid entry is left out (it goes to the CCD + Dimorphite-DL fallback) and a
    code listed twice keeps its first entry. The file itself is never changed."""

    table_path = Path(table_path)
    if not table_path.is_file():
        raise LigandTableError(f"Curated ligand table {table_path} not found")

    problems: list[TableProblem] = []
    try:
        payload = json.loads(table_path.read_text(encoding="utf-8"), object_pairs_hook=_Pairs)
    except (OSError, ValueError) as exc:
        problems.append((None, "ERROR", f"Curated ligand table {table_path} could not be read ({exc}); no ligand is charged from it"))
        return {}, problems
    if not isinstance(payload, _Pairs):
        problems.append((None, "ERROR", f"Curated ligand table {table_path} must contain a JSON object; no ligand is charged from it"))
        return {}, problems

    table: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for raw_code, raw_states in payload.pairs:
        code = str(raw_code).strip().upper()
        if not code:
            problems.append((None, "WARNING", f"Curated ligand table entry {raw_code!r} skipped: empty CCD code"))
            continue
        if code in seen:
            problems.append((code, "WARNING", f"Curated ligand table lists {code} more than once; its first entry is used"))
            continue
        seen.add(code)
        states, problem = _table_states(raw_states)
        if states is None:
            problems.append((code, "WARNING", f"Curated ligand table entry for {code} skipped ({problem}); it is charged from CCD / Dimorphite-DL"))
            continue
        table[code] = states
    return table, problems


def select_table_state(states: list[dict[str, Any]], pH: float) -> dict[str, Any] | None:
    """The state whose range [lower, upper) contains pH, the last range also
    including its upper bound; on a shared bound the higher-pH state wins"""

    for index, state in enumerate(states):
        lower, upper = state["pH_range"]
        if lower <= pH < upper or (index == len(states) - 1 and pH == upper):
            return state
    return None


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

    The service first checks the curated ligand table and, if it has no state
    for the ligand, falls back to the existing CCD + Dimorphite-DL workflow.
    """

    def __init__(
        self,
        max_variants: int = 128,
        ligand_table_path: str | Path = LIGAND_TABLE_PATH,
    ) -> None:
        self.max_variants = max_variants  # 128 is dimorphite default
        self.ligand_table_path = Path(ligand_table_path)
        self.ligand_table, self.ligand_table_problems = load_ligand_table(self.ligand_table_path)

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

    def __sdf_bond_mols(self, ccd_path: str, ligands: set[str]) -> dict[str, Chem.Mol | None]:
        """SDF bond molecules (sdf_bond_mol) of the ligands, read from the CCD file"""

        mols: dict[str, Chem.Mol | None] = {}
        for record in ccd_records(ccd_path, ligands):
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
        # SDF records of the scanned ligands, for their bonds
        sdf_records: dict[str, str] = {}

        for CCD_mol_sdf in ccd_records(ccd_path, ligands_list):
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
                    # bonds only, for residues missing from biotite's CCD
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
                    code=EventCode.LIGAND_DIMORPHITE_PROBE_FAILED,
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

            for index, ccd_atom in enumerate(ccd_mol.GetAtoms()):
                # Dimorphite-DL's amine rule also protonates N-H-free amides (tertiary amides,
                # lactams, sulfonamides, ...): such an N stays neutral
                if dim_formal_charges[index] > 0 and is_amide_like_nitrogen(ccd_atom):
                    dim_formal_charges[index] = 0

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
        # takes the bonds of residues missing from biotite's CCD from it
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
                "total_charge": "total charge of the matching curated entry",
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
                logger.add(message, level=level, code=EventCode.LIGAND_TABLE_PROBLEM)

        results = dict()
        remaining_ligands = set()
        # table ligands missing from biotite's CCD: their SDF molecule is needed for the bonds
        bond_only_ligands = set()

        for ligand_name in normalized_ligands:
            table_states = self.ligand_table.get(ligand_name)
            json_entry = select_table_state(table_states, float(pH)) if table_states else None

            if json_entry is not None:
                results[ligand_name] = {
                    "formal_charges_map": dict(json_entry["formal_charges_map"]),
                    "source_tool": LIGAND_TABLE_TOOL,
                    "charge_assignment_mode": "direct_atom_map",
                    "pH_range": list(json_entry["pH_range"]),
                    "total_charge": int(json_entry["total_charge"]),
                    "message": None,
                }

                logger.add(
                    "Ligand matched curated ligand table",
                    level="INFO",
                    ligand_name=ligand_name,
                    pH=pH,
                    pH_range=json_entry["pH_range"],
                    assignment_tool=LIGAND_TABLE_TOOL,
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

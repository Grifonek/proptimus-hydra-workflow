import json
import argparse

from pathlib import Path

from comparison.compare_structures import compare_structures


# comparing 2 protein files exactly like compare_and_save() in run_pdb_cif_comparison.py
def compare_two_structures(
    protein_1: Path,
    protein_2: Path,
    output_json_path: Path,
    radius: float = 0.1,
    hydrogen_radius: float = 1.3,
) -> dict[str, object]:
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    no_matches_arr, no_h_count_matches = compare_structures(
        protein_1=str(protein_1),
        protein_2=str(protein_2),
        radius=radius,
        hydrogen_radius=hydrogen_radius,
        output_json_path=str(output_json_path),
    )

    return {
        "protein_1": str(protein_1),
        "protein_2": str(protein_2),
        "mismatch_json": str(output_json_path),
        "num_no_coordinate_match_atoms": len(no_matches_arr),
        "num_hydrogen_count_mismatches": len(no_h_count_matches),
    }


# custom arguments for running script
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare 2 protein structures (PDB or CIF) the same way as run_pdb_cif_comparison.py"
    )

    parser.add_argument("protein_1", type=str, help="First structure, e.g. local MAIN_RESULT.pdb")
    parser.add_argument("protein_2", type=str, help="Second structure, e.g. server MAIN_RESULT.pdb")

    parser.add_argument(
        "--output",
        type=str,
        default="./comparison/two_structures_comparison.json",
        help="Path of the mismatch JSON",
    )

    parser.add_argument(
        "--compare-radius",
        type=float,
        default=0.1,
        help="Heavy atom coordinate matching radius for compare_structures",
    )

    parser.add_argument(
        "--hydrogen-radius",
        type=float,
        default=1.3,
        help="Hydrogen neighbor search radius for compare_structures",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    summary = compare_two_structures(
        protein_1=Path(args.protein_1),
        protein_2=Path(args.protein_2),
        output_json_path=Path(args.output),
        radius=args.compare_radius,
        hydrogen_radius=args.hydrogen_radius,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

# python .\compare_two_structures.py .\local\MAIN_RESULT.pdb .\server\MAIN_RESULT.pdb

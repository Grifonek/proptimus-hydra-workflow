import json
import shutil
import traceback
import argparse

from pathlib import Path

from main import MainRunner

from comparison.compare_structures import compare_structures


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_file(src: str | Path, dst: str | Path) -> None:
    shutil.copy2(str(src), str(dst))


def safe_name(path: Path) -> str:
    return path.stem.replace(" ", "_")


def clear_results_dirs(protein_dirs: list[Path]) -> None:
    """Remove previous comparison results before starting a new batch."""
    for protein_dir in protein_dirs:
        results_dir = protein_dir / "results"
        if results_dir.is_dir():
            shutil.rmtree(results_dir)
            print(f"Cleared previous results: {results_dir}")


# function for finding protein files in the folder
def find_input_files(protein_dir: Path) -> dict[str, Path]:
    """
    Expected inside one protein folder:
    - exactly 1 pdb file
    - exactly 1 cif file WITHOUT 'pdbcharges' in the name
    - exactly 1 cif file WITH 'pdbcharges' in the name
    """
    all_pdbs = sorted(protein_dir.glob("*.pdb"))
    all_cifs = sorted(protein_dir.glob("*.cif"))

    pdbcharges_cif = list(
        p for p in all_cifs if "pdbcharges" in p.name.lower())
    normal_cif = list(
        p for p in all_cifs if "pdbcharges" not in p.name.lower())

    errors = list()

    # if not exactly 1 pdb file
    if len(all_pdbs) != 1:
        errors.append(f"Expected exactly 1 .pdb file, found {len(all_pdbs)}")

    # if not exactly 1 cif file
    if len(normal_cif) != 1:
        errors.append(
            f"Expected exactly 1 normal .cif file (without 'pdbcharges'), found {len(normal_cif)}"
        )

    # if not exactly 1 pdbcharges cif file
    if len(pdbcharges_cif) != 1:
        errors.append(
            f"Expected exactly 1 pdbcharges .cif file, found {len(pdbcharges_cif)}"
        )

    if errors:
        raise ValueError("; ".join(errors))

    return {
        "pdb": all_pdbs[0],
        "cif": normal_cif[0],
        "pdbcharges_cif": pdbcharges_cif[0],
    }


# function for running analysis for 1 protein file (pdb/cif)
def run_single_analysis(
    input_path: Path,
    base_output_dir: Path,
    fix: bool,
    radius: float,
    pH: float,
    pH_min: float,
    pH_max: float,
) -> tuple[Path, Path]:
    """
    Run one MainRunner analysis and return:
    - result structure path
    - run output directory
    """
    # main function from main.py
    runner = MainRunner(base_output_dir=str(base_output_dir), fix=fix)

    result_path = runner.run(
        input_protein=str(input_path),
        radius=radius,
        pH=pH,
        pH_min=pH_min,
        pH_max=pH_max,
    )

    if not isinstance(result_path, dict):
        raise TypeError(
            "MainRunner.run() is expected to return a result dictionary"
        )

    output_path = result_path.get("result_path")
    if not output_path:
        raise KeyError("MainRunner.run() result is missing 'result_path'")

    return Path(output_path), Path(runner.output_dir)


# function for saving json files
def save_json(path: Path, data: dict | list) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# function for comparison of 2 protein files
def compare_and_save(
    protein_1: Path,
    protein_2: Path,
    output_json_path: Path,
    radius: float = 0.1,
    hydrogen_radius: float = 1.3,
) -> dict:
    # main structures comparison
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


# function for processing 1 protein folder
def process_protein_folder(
    protein_dir: Path,
    fix: bool,
    analysis_radius: float,
    pH: float,
    pH_min: float,
    pH_max: float,
    compare_radius: float = 0.1,
    hydrogen_radius: float = 1.3,
) -> dict:
    """
    Process one protein folder.
    Creates:
      protein_dir/results/
    """
    # creating folders
    protein_name = protein_dir.name
    results_dir = protein_dir / "results"
    analysis_runs_dir = results_dir / "analysis_runs"
    comparison_dir = results_dir / "comparisons"

    ensure_dir(results_dir)
    ensure_dir(analysis_runs_dir)
    ensure_dir(comparison_dir)

    # finding all files with protein structure
    files = find_input_files(protein_dir)
    pdb_input = files["pdb"]
    cif_input = files["cif"]
    pdbcharges_input = files["pdbcharges_cif"]

    print(f"\n{'=' * 80}")
    print(f"Processing protein folder: {protein_name}")
    print(f"PDB:         {pdb_input.name}")
    print(f"CIF:         {cif_input.name}")
    print(f"PDBCHARGES:  {pdbcharges_input.name}")

    # running analysis for pdb file
    print("\n--- Running PDB analysis ---")
    pdb_result_path, pdb_run_dir = run_single_analysis(
        input_path=pdb_input,
        base_output_dir=analysis_runs_dir,
        fix=fix,
        radius=analysis_radius,
        pH=pH,
        pH_min=pH_min,
        pH_max=pH_max,
    )

    # running analysis for cif file
    print("\n--- Running CIF analysis ---")
    cif_result_path, cif_run_dir = run_single_analysis(
        input_path=cif_input,
        base_output_dir=analysis_runs_dir,
        fix=fix,
        radius=analysis_radius,
        pH=pH,
        pH_min=pH_min,
        pH_max=pH_max,
    )

    # copying result structures into the result folder
    pdb_result_copy = results_dir / "MAIN_RESULT_from_pdb.pdb"
    cif_result_copy = results_dir / "MAIN_RESULT_from_cif.cif"
    pdbcharges_copy = results_dir / pdbcharges_input.name

    copy_file(pdb_result_path, pdb_result_copy)
    copy_file(cif_result_path, cif_result_copy)
    copy_file(pdbcharges_input, pdbcharges_copy)

    # saving metadata
    metadata = {
        "protein_name": protein_name,
        "inputs": {
            "pdb_input": str(pdb_input),
            "cif_input": str(cif_input),
            "pdbcharges_input": str(pdbcharges_input),
        },
        "settings": {
            "fix": fix,
            "analysis_radius": analysis_radius,
            "pH": pH,
            "pH_min": pH_min,
            "pH_max": pH_max,
            "compare_radius": compare_radius,
            "hydrogen_radius": hydrogen_radius,
        },
        "analysis_outputs": {
            "pdb_run_dir": str(pdb_run_dir),
            "cif_run_dir": str(cif_run_dir),
            "pdb_result_path_original": str(pdb_result_path),
            "cif_result_path_original": str(cif_result_path),
            "pdb_result_path_copied": str(pdb_result_copy),
            "cif_result_path_copied": str(cif_result_copy),
            "pdbcharges_copy": str(pdbcharges_copy),
        },
    }
    save_json(results_dir / "metadata.json", metadata)

    # running comparison for pdb and cif result
    print("\n--- Comparing PDB result vs CIF result ---")
    summary_pdb_vs_cif = compare_and_save(
        protein_1=pdb_result_copy,
        protein_2=cif_result_copy,
        output_json_path=comparison_dir / "pdb_result_vs_cif_result.json",
        radius=compare_radius,
        hydrogen_radius=hydrogen_radius,
    )

    # running comparison for pdb result and pdbcharges
    print("\n--- Comparing PDB result vs pdbcharges CIF ---")
    summary_pdb_vs_pdbcharges = compare_and_save(
        protein_1=pdb_result_copy,
        protein_2=pdbcharges_copy,
        output_json_path=comparison_dir / "pdb_result_vs_pdbcharges.json",
        radius=compare_radius,
        hydrogen_radius=hydrogen_radius,
    )

    # running comparison for cif result and pdbcharges
    print("\n--- Comparing CIF result vs pdbcharges CIF ---")
    summary_cif_vs_pdbcharges = compare_and_save(
        protein_1=cif_result_copy,
        protein_2=pdbcharges_copy,
        output_json_path=comparison_dir / "cif_result_vs_pdbcharges.json",
        radius=compare_radius,
        hydrogen_radius=hydrogen_radius,
    )

    # creating final summary json file
    final_summary = {
        "protein_name": protein_name,
        "status": "success",
        "comparisons": {
            "pdb_result_vs_cif_result": summary_pdb_vs_cif,
            "pdb_result_vs_pdbcharges": summary_pdb_vs_pdbcharges,
            "cif_result_vs_pdbcharges": summary_cif_vs_pdbcharges,
        },
        "results_dir": str(results_dir),
    }

    save_json(results_dir / "summary.json", final_summary)

    print("\nDone:")
    print(f"  Results dir: {results_dir}")
    print(f"  Summary:     {results_dir / 'summary.json'}")

    return final_summary


# function for selecting protein folder
def get_protein_dirs(root_path: Path, protein_name: str | None = None) -> list[Path]:
    """
    Return either:
    - all subdirectories in root_path
    - one selected protein directory if protein_name is provided
    """
    if protein_name:
        selected_dir = root_path / protein_name

        if not selected_dir.exists():
            raise FileNotFoundError(
                f"Selected protein folder does not exist: {selected_dir}"
            )

        if not selected_dir.is_dir():
            raise NotADirectoryError(
                f"Selected protein path is not a directory: {selected_dir}"
            )

        return [selected_dir]

    return sorted(list(p for p in root_path.iterdir() if p.is_dir()))


def process_all_protein_folders(
    root_dir: str,
    protein_name: str | None = None,
    fix: bool = True,
    analysis_radius: float = 12,
    pH: float = 7.2,
    pH_min: float = 7.2,
    pH_max: float = 7.2,
    compare_radius: float = 0.1,
    hydrogen_radius: float = 1.3,
) -> None:
    # main folder with all proteins
    root_path = Path(root_dir)

    if not root_path.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_path}")

    # getting folder/s with protein/s
    protein_dirs = get_protein_dirs(root_path, protein_name=protein_name)

    if not protein_dirs:
        print(f"No protein folders found in: {root_path}")
        return

    # remove result folders before creating fresh analysis results
    clear_results_dirs(protein_dirs)

    # final result after running all protein folders
    batch_results = {
        "root_dir": str(root_path),
        "selected_protein": protein_name,
        "total_folders": len(protein_dirs),
        "success_count": 0,
        "error_count": 0,
        "successful_folders": list(),
        "failed_folders": list(),
    }

    if protein_name:
        print(f"Processing only selected protein folder: {protein_name}")
    else:
        print(f"Found {len(protein_dirs)} protein folders in {root_path}")

    # iterating over each protein folder
    for protein_dir in protein_dirs:
        try:
            result = process_protein_folder(
                protein_dir=protein_dir,
                fix=fix,
                analysis_radius=analysis_radius,
                pH=pH,
                pH_min=pH_min,
                pH_max=pH_max,
                compare_radius=compare_radius,
                hydrogen_radius=hydrogen_radius,
            )
            batch_results["success_count"] += 1
            batch_results["successful_folders"].append(result)

        except Exception as e:
            error_info = {
                "protein_folder": str(protein_dir),
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }

            batch_results["error_count"] += 1
            batch_results["failed_folders"].append(error_info)

            print(f"\nERROR while processing {protein_dir.name}:")
            print(str(e))
            print("Continuing with next folder...")

            # append error info
            results_dir = protein_dir / "results"
            ensure_dir(results_dir)
            save_json(results_dir / "error.json", error_info)

    summary_name = (
        f"batch_summary_{protein_name}.json" if protein_name else "batch_summary.json"
    )
    save_json(root_path / summary_name, batch_results)

    print(f"\n{'=' * 80}")
    print("BATCH PROCESS FINISHED")
    print(f"Root folder:   {root_path}")
    print(f"Selected:      {protein_name if protein_name else 'ALL'}")
    print(f"Success:       {batch_results['success_count']}")
    print(f"Errors:        {batch_results['error_count']}")
    print(f"Summary file:  {root_path / summary_name}")


# custom arguments for running script
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run analysis for protein folders and compare results:\n"
            "1) processed PDB vs processed CIF\n"
            "2) processed PDB vs pdbcharges CIF\n"
            "3) processed CIF vs pdbcharges CIF"
        )
    )

    parser.add_argument(
        "--root",
        type=str,
        default="./protein_structures",
        help="Root directory containing protein subfolders",
    )

    parser.add_argument(
        "--protein",
        type=str,
        default=None,
        help="Optional single protein folder name to process, e.g. 1H2O",
    )

    parser.add_argument(
        "--fix",
        action="store_true",
        default=True,
        help="Use structure fixing before analysis",
    )

    parser.add_argument(
        "--no-fix",
        dest="fix",
        action="store_false",
        help="Disable structure fixing before analysis",
    )

    parser.add_argument(
        "--analysis-radius",
        type=float,
        default=12,
        help="Radius passed to MainRunner",
    )

    parser.add_argument(
        "--ph",
        type=float,
        default=7.2,
        help="pH passed to MainRunner",
    )

    parser.add_argument(
        "--ph-min",
        type=float,
        default=7.2,
        help="Minimum pH passed to MainRunner",
    )

    parser.add_argument(
        "--ph-max",
        type=float,
        default=7.2,
        help="Maximum pH passed to MainRunner",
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


def main():
    args = parse_args()

    process_all_protein_folders(
        root_dir=args.root,
        protein_name=args.protein,
        fix=args.fix,
        analysis_radius=args.analysis_radius,
        pH=args.ph,
        pH_min=args.ph_min,
        pH_max=args.ph_max,
        compare_radius=args.compare_radius,
        hydrogen_radius=args.hydrogen_radius,
    )


if __name__ == "__main__":
    main()

# python .\run_pdb_cif_comparison.py --protein 2JT9

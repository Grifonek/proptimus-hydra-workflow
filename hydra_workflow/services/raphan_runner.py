"""Run PROPTIMUS RAPHAN (hydrogens only) on one structure; meant to run in a child process.

Usage::

    python -m hydra_workflow.services.raphan_runner <structure> <data_dir> <cpu> <result_json>

- ``structure``: hydrogenated ``.pdb``, ``.cif`` or ``.mmcif`` file; RAPHAN reads the formal charges from
  it (PDB columns 79-80, mmCIF ``_atom_site.pdbx_formal_charge``) and treats atoms without one as neutral.
- ``data_dir``: RAPHAN's scratch dir (input copy, one ``sub_*`` dir per residue, optimised file); all
  files of the run go there.
- ``cpu``: number of RAPHAN worker processes.
- ``result_json``: written only after ``Raphan.optimise()`` has returned, as::

      {"optimised_file": "<absolute path of RAPHAN's optimised structure, in the input format>",
       "unconverged_residues": [{"chain_id": "A", "residue_id": 12, "residue_name": "LYS"}, ...]}

  ``unconverged_residues`` lists, in structure order, the residues whose substructure did not converge
  (their hydrogens are still moved); ``residue_id`` is the author residue number (int), RAPHAN does not
  report insertion codes.

RAPHAN calls a bare ``exit()`` on some errors (exit status 0), so success is: exit status 0 **and**
``result_json`` exists **and** the optimised file exists. RAPHAN prints progress to stdout and stderr;
the caller should redirect them. The optimised file is RAPHAN's Biopython rewrite (renumbered serials,
only ``_atom_site`` in mmCIF), not a copy of the input with new coordinates.
"""
import json
import os
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("usage: python -m hydra_workflow.services.raphan_runner <structure> <data_dir> <cpu> <result_json>",
              file=sys.stderr)
        return 2
    structure_file, data_dir, cpu, result_json = argv
    os.environ["OMP_NUM_THREADS"] = "1"  # read when RAPHAN loads numpy, scipy and libgfnff (OpenMP)
    from proptimus_raphan.raphan import Raphan

    raphan = Raphan(data_dir=str(Path(data_dir).resolve()),
                    structure_file=str(Path(structure_file).resolve()),
                    cpu=int(cpu),
                    only_hydrogens=True)
    raphan.optimise()
    result = {"optimised_file": str(raphan.optimised_file),
              "unconverged_residues": [{"chain_id": str(residue["chain_id"]),
                                        "residue_id": int(residue["residue_id"]),
                                        "residue_name": str(residue["residue_name"])}
                                       for residue in raphan.unconverged_residues_ids]}
    result_path = Path(result_json)
    partial_path = result_path.with_name(result_path.name + ".partial")
    partial_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    partial_path.replace(result_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

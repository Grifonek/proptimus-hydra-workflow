# Port of f8625f2: result changes are verified against the reference run

When f8625f2 ("better rules for metals, rules for covalent bonds", on ce29a87) is ported onto develop,
a diff from the baseline is not enough to tell an intended change from a regression, because the port
changes results on purpose. So three output trees are compared, all with the same parameters:
the **baseline** (develop), the **reference run** (f8625f2 itself, against ce29a87's output) and the
**port run**. A file where the port run differs from the baseline is an **intended change** only if the
reference run also changed it against ce29a87, or if it is on the list of decided exceptions
(ADR-0003, ADR-0004). Otherwise it is a **regression**. The user accepts a new baseline only when every
difference is explained this way, `check_invariants.py` passes, every run is `ok` and nothing is
written to the working directory.

## Consequences

- The reference run and ce29a87's output are made once, from clean exports of the two commits, with
  develop's `run_workflow.sh` parameters and `--ph 7.2`, on the whole test set including the new
  entries.
- The science is ported and checked at pH 7.2. Changing the default pH to 7.0 (cli.py,
  recompute.py `DEFAULT_PH`, run_workflow.sh, run_pdb_cif_comparison.py) is the last, separate step,
  and its diff is accepted as "pH only". The app always passes the pH explicitly and needs no
  change; whether the app's own `DEFAULT_PH` moves to 7.0 is a separate app decision.
- The test set is the union of both sides: develop's inputs (1ALK kept) plus the 23 entries f8625f2
  adds. They are added first, in their own step, with baseline outputs from develop, so the baseline
  exists for them before the port. f8625f2's compare.sh (OpenMM REMARK date ignored) and
  run_workflow.sh (`INPUTS` folder) changes are taken as they are.
- The `# for merging only #` comments of f8625f2 are not ported; their reasons go into the commit
  messages, the PR descriptions and these ADRs.
- An entry on which ce29a87 or f8625f2 fails has no reference run. Its port-run differences are
  listed in the PR as "unverified by reference" and the user accepts or rejects each one by hand;
  agents never count them as intended changes.
- f8625f2's unit tests (`tests/`, unittest only) come in with the code each ticket ports, and
  `python -m unittest discover -s tests` joins the checks in AGENTS.md and the README (first
  ticket, with the exception of ADR-0005). An assertion is changed only where ADR-0003 or ADR-0004
  requires it, and each changed assertion is named in the PR.

## Status after the port (#86)

The port is finished; this decision is a record. The baseline and `known_violations.tsv` are made at
pH 7.0, the only pH of the project, and so are the rule docs; the app's `DEFAULT_PH` moves to 7.0 in
a coordinated change. The tools of this decision (`test_structures/make_reference_trees.sh`,
`compare_port.py` and its unit test, the trees `reference/ce29a87/` and `reference/f8625f2/`) were
made at pH 7.2 by design and stay at 7.2. They are kept for the record and are not part of the
regression check.

# Port of f8625f2: merge rule for code changed on both sides

f8625f2 (the supervisor's metal and covalent-anchor rules, on ce29a87) overlaps develop's fixes
#5–#34 in many places. We merge by one rule instead of deciding hunk by hunk, so that the
supervisor's science is kept and develop's unrelated fixes are not lost:

1. Where f8625f2 and a develop fix change the same behaviour, f8625f2 wins and develop's fix is
   dropped.
2. Where develop fixed code that f8625f2 only touched in passing (refactor, logging, moved code),
   develop's fix stays.
3. Where f8625f2 edits code that develop moved, renamed or removed, its intent and results are
   rebuilt on develop's structure; the old code is not restored.

## Consequences

Under rule 1, f8625f2 wins all of these, against an earlier decision on develop:

- declared covalent links: f8625f2's adder and bond orders replace develop's `add_declared_links`
  (#7), and `input_metadata/covalent_links.json` takes f8625f2's schema (`atom_1, atom_2, order`) as
  `version: 2`. Develop's version 1 was never deployed (the app pins 0018ec7, before #7).
- charges at link atoms: the covalent-anchor rules' charges (e.g. +1 imidazolium, quaternary
  ammonium, iminium) win over develop's link chemistry setting link atoms to 0.
- metal rules: `BRIDGE_TOLERANCE` is removed (#29 had kept 0.5 Å for 1RLA), L2 is decided by the
  pKa of the closest O-H instead of `only_coordinated` (#13), the D3 contact angle is 70° (was 75°),
  and the geometric alkoxide is removed (bound alcohol pKa = pKa1 of the metal; #6/#29 extensions
  go with it).
- radicals: an H is not added to a radical centre (develop #20 only warned).

Under rule 2, develop's D6 (#5) and D7 (#29, symmetry contacts) stay with their IDs; f8625f2's D
series ends at D5, its P renumbering is used. Mechanical fixes: the covalent-rule charge source
gets code 8, after "Unassigned", because labels are only appended. An app ticket adds
`input_metadata/covalent_links.json` to the app's `RECOMPUTE_PARENT_FILES`.

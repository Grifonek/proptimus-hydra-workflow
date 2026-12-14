# Generated rule docs are regenerated, never merged

`docs/metal_rules/generated/*` and `docs/covalent_rules/generated/*` are built by `validation.py`
and `build_docs.py` from the rule code and the validation runs. When develop and f8625f2 both
changed them, only their sources are merged (tex, scripts, data JSON; f8625f2's content wins and
develop's D7/#29 and #31 additions are kept), and the generated files are rebuilt from the ported
code. A hand merge of generated files would describe code that exists on neither side.

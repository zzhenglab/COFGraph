# COFGraph

For screening, training and interpreting COF data, follow the [COFGraph agent guide](.agents/skills/cofgraph/SKILL.md). A user can invoke it with `$cofgraph` in clients that discover repository skills.

For package development, edit the implementation under `src/cofgraph`. Keep the Python and CLI workflows on the same code path. Add regression tests for input validation, numerical changes and output compatibility. Run `python -m pip install -e ".[test]"`, `python -m pytest -q` and `python -m cofgraph demo --check -o outputs/demo-check` in a dedicated environment. Choose another output path for repeat runs.

Keep local catalogs, experimental data and fitted models out of source control. Preserve the bundled model files unless the requested task explicitly updates them. Document endpoint definitions, applicability limits and any changes to saved-model compatibility.

# Contributing to COFGraph

Use Python 3.11 in a clean environment. From the repository root, run

```sh
python -m pip install -e ".[test]"
python -m pytest -q
python -m cofgraph demo --check -o outputs/contributor-demo
```

Use a fresh demo destination for each run. Before submitting a change, describe the task, provide a small reproducible example and include a regression test. Use synthetic or formula-derived data that can be shared. Keep unpublished structures and local model files outside the repository.

## Where changes belong

| Area | Modules under `src/cofgraph` |
| --- | --- |
| CSV parsing, ID lookup and review | `data.py`, `review.py`, `outputs.py` |
| Chemical sites and periodic graphs | `chemistry.py`, `topology.py`, `layer_model.py` |
| Bundled estimates and embeddings | `prediction.py`, `auxiliary.py`, `spacing.py` |
| Scalar models and grouped splits | `learning.py`, `evaluation.py` |
| Command options and dispatch | `arguments.py`, `cli.py` |

Keep model logic in importable functions and reuse those functions in the CLI. Check both explicit SMILES and catalog lookups, row order, warnings, units and failure messages. For model changes, document the training population, leakage controls and checkpoint compatibility. Review numerical changes before updating the demo reference values. Keep the [CLI guide](docs/cli.md), [Python examples](docs/python.md) and [agent skill](.agents/skills/cofgraph/SKILL.md) consistent with tested behavior.

# COFGraph in Python

Use the same tables, weights and group rules as the [command line](cli.md). Run the examples from the repository root. A wheel installation also provides the [offline demo](../README.md#try-it-on-a-cpu) to generate small example inputs.

## Screen a CSV or an in-memory table

```python
import cofgraph as cg

query = cg.Table.read("examples/query.csv")
estimates = cg.screen(query, properties=["pld_A", "lcd_A"], spread=False)
names = cg.write_csv("outputs/python_screen.csv", query.rows, estimates)
print(names["pld_A"], estimates[0]["pld_A"], estimates[0]["model_notes"])
```

`Table.read` accepts a path, an optional local catalog and a `columns` mapping from standard names to exact input headers. Use `Table.from_rows` for dictionaries, including records from a data frame with missing cells replaced by empty strings, as in `df.fillna("").to_dict("records")`. The table retains the original fields under `rows` and resolved structures in the same order under `recipes`.

```python
import cofgraph as cg

records = [
    {"A": "Nc1cc(N)cc(N)c1", "B": "O=Cc1ccc(C=O)cc1", "Bond": "imine", "Net": "hcb"}
]
columns = {"smiles_a": "A", "smiles_b": "B", "linkage": "Bond", "topology": "Net"}
table = cg.Table.from_rows(records, columns=columns)
print(table.recipes[0].inspect()["joins_per_cell"])
print(cg.screen(table, properties="pld_A")[0])
```

Use `cg.check` to collect all row problems before calling a strict table reader. To resolve IDs repeatedly, reuse a `Catalog` instance.

```python
import cofgraph as cg

catalog = cg.Catalog("examples/demo_registry.csv")
source, report = cg.check("examples/by_id.csv", catalog, target="nitrogen_wt_pct")
for row, result in zip(source, report, strict=True):
    if result["review"]:
        print(row["cofex_id"], result["resolution"], result["review"])
```

## Evaluate, train and reuse a model

```python
import cofgraph as cg

data = cg.Table.read("examples/nitrogen.csv")
query = cg.Table.read("examples/query.csv")
target = "nitrogen_wt_pct"

holdout, metrics = cg.evaluate(data, target, test_size=0.2, seed=17)
print(metrics["mae"], metrics["rmse"], metrics["mean_baseline_mae"])
cg.write_csv("outputs/python_holdout.csv", data.rows, holdout)

model = cg.train(data, target, mode="frozen", calibration=0.2)
cg.save(model, "outputs/python_model.pt")
predictions = cg.predict(query, cg.load("outputs/python_model.pt"))
cg.write_csv("outputs/python_predictions.csv", query.rows, predictions)
```

`evaluate` returns one row per input plus a metrics dictionary. `train` fits a separate model and returns a checkpoint dictionary. Set `group="doi"` on both operations if the table has a suitable source column. The same seed and fraction on the same table can reserve the same pairs for two different purposes. The example illustrates two workflows. Keep a separate untouched test set for final performance reporting.

Use the [training guide](tutorial.md) for data requirements and interval interpretation. Load trusted files only. Preserve the matching package and encoder weights for frozen models. The Python API leaves thread settings to the caller. Use `torch.set_num_threads(1)` before CPU prediction to match the CLI on small tables.

## Additional operations

| Call | Return value |
| --- | --- |
| `cg.embed(query, readout="reticular", seed=17)` | NumPy array with 64 values for each reaction role per row |
| `cg.compare(cg.read_candidates("examples/two_nets.csv"))` | Ideal spacings and compatibility decisions for sql and kgm |
| `query.subset([0, 2])` | A new table in the requested order |
| `query.recipes[0].inspect()` | Resolved structures, anchors, graph descriptors and notes |
| `cg.write_csv(path, query.rows, results)` | Final output header mapping after preserving original fields |

Numerical functions accept a PyTorch device such as `device="cpu"` (default) or `device="cuda"` where available. Use [model definitions](models.md) to interpret physical quantities and applicability warnings.

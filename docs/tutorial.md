# Train a model for your laboratory

## Install

Use a fresh Python 3.11 environment from the repository root. On Windows, run

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install .
```

On macOS or Linux, run

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The command `cofgraph --version` should print `0.4.0`. To use [the notebook](../examples/learn.ipynb), install `python -m pip install ".[notebook]"` in the same environment and start `jupyter lab`.

Run `cofgraph demo --check` to verify the installation without downloading data. To keep a previous run, choose another folder with `-o`. If PowerShell blocks activation, run `.venv\Scripts\python.exe -m pip install .` and `.venv\Scripts\python.exe -m cofgraph demo --check` directly.

## Prepare a property table

Decide which measurement you want to predict. For adsorption, choose one gas, temperature, pressure, loading basis and activation procedure. For thermal stability, use one endpoint such as a specified mass-loss temperature under the same atmosphere and heating rate. Put a single scalar value in each training row, in consistent units. Empty labels are rejected. Remove the property column when predicting.

* **Have structures?** Start from [nitrogen.csv](../examples/nitrogen.csv). Supply two intact precursor SMILES and replace the `nitrogen_wt_pct` values with your property under a new column name.
* **Have IDs?** Use [by_id.csv](../examples/by_id.csv). Give `--catalog` the path to a local [mapping table](../examples/demo_registry.csv) containing `cofex_id,smiles_a,smiles_b,linkage,topology` or a COFGraph COFex structure index. The optional `doi` column can distinguish literature sources. An ID alone does not contain a molecular graph. The program never searches a remote service.

To use the same catalog for all commands, set `$env:COFGRAPH_CATALOG = "my_catalog.csv"` in PowerShell or `export COFGRAPH_CATALOG=my_catalog.csv` in a POSIX shell. Explicit `--catalog` takes precedence. Do not supply both an ID and structures in a single row. For a different spreadsheet layout, [map your own headers](cli.md#use-your-own-headers).

## Check the chemistry

```sh
cofgraph check examples/nitrogen.csv --target nitrogen_wt_pct --strict --out outputs/check.csv
cofgraph inspect examples/nitrogen.csv --out outputs/sites.csv
```

Read `resolution` and `review`. If a row needs a topology, check the original structure report. If multiple nets have compatible site counts, an independent structural measurement can help. Correct unresolved rows before modeling. See [chemical scope](models.md). In `sites.csv`, each anchor index is zero-based in the **resolved**, canonical precursor SMILES on that row. The a and b columns follow reaction roles. Inspect mapped dummy atoms in the product fragments to locate new bonds.

## Check generalization

Run `cofgraph evaluate examples/nitrogen.csv -t nitrogen_wt_pct -o outputs/pair_test.csv` to hold out nine complete precursor pairs and fit the other 36. Compare the test MAE to the training-mean baseline. Check the prediction and residual for each test design in `outputs/pair_test.csv`. Add `--group doi` on your own data to keep papers together, after standardizing source identifiers. See [split rules and metrics](cli.md#fit-and-evaluate).

## Fit, predict and assess uncertainty

This separate fitting example uses all 45 rows for fitting or calibration. Do not report the earlier holdout as an independent test of this saved model. Its 45 labels come from the masses of two triamines and three dialdehydes per cell after the loss of six water molecules. Nine queries use a sixth triamine. [Recreate the CSVs](../examples/make_labels.py) by running a copy of the script in an empty directory.

```sh
cofgraph train examples/nitrogen.csv --target nitrogen_wt_pct --calibration 0.2 --out outputs/calibrated.pt
cofgraph predict examples/query.csv --model outputs/calibrated.pt --out outputs/calibrated.csv
```

Open the output and inspect `prediction`, `lower90`, `upper90`, `interval` and `model_notes`. For this example, mass balance gives the answer directly. The notebook deliberately uses that independent calculation to check a learned prediction.

| Mode | Parameters fitted with your labels |
| --- | --- |
| `frozen` (default) | Ridge regression on fixed embeddings. Generalized cross-validation selects the penalty. |
| `head` | New neural readout with both encoders fixed |
| `partial` | Reticular updates, context, pooling and readout with molecular weights fixed |
| `full` | All layers initialized from the supplied encoders, with a fresh readout |
| `scratch` | All layers from random initialization |

The default `--readout spatial` adds six periodic size features. `--readout embedding` omits those six features while keeping molecular context. Use `--readout aperture` only for pore diameters in Å. It fits a correction to the product of the graph span and ideal opening factor with a nominal scale of 1 Å per graph step.

* **Independent groups.** All entries with the same constitutional precursor pair stay together for calibration, even across nets. `--group doi` also joins rows sharing the same DOI, including transitive connections. Each model needs at least three training groups. For a test on new building units, set entire units aside before calling `train`. Keep them out of model and hyperparameter selection.
* **Intervals.** With `--calibration`, at least nine separate calibration groups must remain. The 90% group split-conformal radius uses the largest absolute error in each group, at rank ⌈0.9 × (number of groups + 1)⌉. This assumes exchangeable groups and can fail on new chemistry. At nine groups the radius is the maximum calibration error.
* **Small datasets.** Without a calibration split, `frozen` reports an empirical interval from deleted residuals of the selected ridge fits. It reuses the fitting data and carries no coverage guarantee. Other modes return no interval by default. The sample standard deviation across model initializations, `seed_sd`, describes fit variability only.

For a fair comparison, use the same independent test groups and report mean absolute error in the original units. Check the direction of the effect within each chemical family. Validate experimental labels against the source measurements before fitting.

## Transfer through estimated properties

For a new property related to porosity or adsorption, fit a regression on seven predicted properties and the density derived from them. This mode needs the same molecular inputs as the default model. The example teaches the workflow using formula-derived nitrogen content.

```sh
cofgraph train examples/by_id.csv --catalog examples/demo_registry.csv --target nitrogen_wt_pct --readout auxiliary --calibration 0.2 --out outputs/response.pt
cofgraph predict examples/query.csv --model outputs/response.pt --out outputs/response.csv
cofgraph embed examples/query.csv --readout auxiliary --out outputs/quantities.csv
cofgraph embed examples/query.csv --readout molecular --out outputs/molecules.csv
cofgraph embed examples/query.csv --readout reticular --out outputs/units.csv
```

Use `--mode frozen` with `--readout auxiliary`. The eight named columns from `embed` are predictions from one seed. Training averages separate readouts on seeds 17, 47 and 89 by default. Compare this mode against `--readout spatial` on chemical groups withheld from every fitting stage. If your labels overlap the pretraining data, a downstream split alone cannot establish generalization.

Each row of the molecular and reticular files contains 64 values for each of two units. The role labels `a` and `b` follow `resolved_a` and `resolved_b` from `inspect`, even when input order is reversed. The molecular file gives mean atom states after bond updates. The reticular file gives unit states after inter-unit messages and feedback. For mixed or disordered site orientations, the model uses the average over attachment sites within each unit.

## Reproducibility

The CPU reference environment uses Python 3.11.9, NumPy 2.4.6, RDKit 2026.09.2 and PyTorch 2.7.1. The standard model seeds are 17 and 47. The auxiliary readout also uses 89. Use `--ensemble 1` for seed 17 only. The calibration split defaults to seed 17. Set `--split-seed` to resample whole groups. Neural fits accept `--epochs` and `--batch-size`. For a compatible PyTorch installation, add `--device cuda` to training or prediction. The default is one CPU thread. Record the package version, model file, command, inputs and group definitions. Values may differ slightly between numerical backends.

To check your installation, run `python -m pip install ".[test]"` and `python -m pytest -q`. For a separate workflow check, compare the ID and molecular versions of the frozen model in the notebook. Use only trusted model files. A saved frozen model also needs the matching packaged encoder weights.

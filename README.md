# COFGraph

Predict properties of layered covalent organic frameworks (COFs) from **two precursor SMILES, a linkage and a proposed net**. Use the supplied models to screen designs, or train a model for a property in your own CSV. No crystal coordinates are required.

[Install](docs/tutorial.md#install) · [Command line](docs/cli.md) · [Python API](docs/python.md) · [Notebook](examples/learn.ipynb) · [Model scope and units](docs/models.md) · [Agent skill](.agents/skills/cofgraph/SKILL.md)

## Try it on a CPU

[Download the source](https://github.com/zzhenglab/COFGraph/archive/refs/heads/main.zip) or clone the repository. From the folder containing `pyproject.toml`, run these commands in a Python 3.11 environment.

```sh
python -m pip install .
cofgraph demo --check
```

The demo runs offline after installation. It screens three designs, fits a model to 12 formula-derived nitrogen percentages, reloads it and checks the saved predictions. Look for **Reference checks passed**. Open `outputs/demo/screen.csv` and `outputs/demo/predictions.csv`. The first design, `demo-61`, should give a pore-limiting diameter of about **28.73 Å** and a predicted nitrogen content of **8.58 wt%**. These values check the software on teaching data.

To run again, choose a new directory with `cofgraph demo --check -o outputs/second`. If the shell cannot find `cofgraph`, use `python -m cofgraph` in the same environment.

## Screen your own designs

Start with [query.csv](examples/query.csv). Each row describes a proposed framework. The order of the precursors can be reversed.

```csv
id,smiles_a,smiles_b,linkage,topology
example,Nc1cc(N)cc(N)c1,O=Cc1ccc(C=O)cc1,imine,hcb
```

```sh
cofgraph check examples/query.csv --strict
cofgraph screen examples/query.csv --properties pld_A lcd_A -o outputs/pores.csv
```

Review `outputs/query_check.csv` for unresolved chemistry. In `pores.csv`, read `pld_A` and `lcd_A` in angstroms alongside `model_notes`. Omit `--properties` for the full set of geometry and adsorption estimates. Keep your existing spreadsheet headers with [column options](docs/cli.md#use-your-own-headers), or supply [COFex IDs and a local catalog](docs/tutorial.md#prepare-a-property-table).

## Learn a property

The [training example](examples/nitrogen.csv) contains 45 hypothetical imine COFs with calculated nitrogen mass percentages. Substitute a consistently defined numerical property for your own study.

```sh
cofgraph evaluate examples/nitrogen.csv -t nitrogen_wt_pct
cofgraph train examples/nitrogen.csv -t nitrogen_wt_pct -o outputs/nitrogen.pt
cofgraph predict examples/query.csv -m outputs/nitrogen.pt -o outputs/predictions.csv
```

`evaluate` holds out whole precursor pairs and compares the model with a training-mean baseline. `train` fits a separate model on all supplied labels by default. Start with the frozen encoder for small datasets. See the [training guide](docs/tutorial.md) for source grouping, fine-tuning, training from scratch and interval calibration.

## Use Python

```python
import cofgraph as cg

query = cg.Table.read("examples/query.csv")
results = cg.screen(query, properties=["pld_A", "lcd_A"])
for source, result in zip(query.rows, results, strict=True):
    print(source["id"], round(result["pld_A"], 2), result["model_notes"])
```

## Explore the net

![The same dialdehyde and tetraamine arranged in square and kagome layers.](docs/topology.svg)

One precursor pair can support more than one ideal net. Run `cofgraph compare examples/two_nets.csv` to reproduce the predicted in-plane spacings of **19.6 Å for sql** and **34.0 Å for kgm**. The comparison accepts independently indexed (100) or (010) reflections. Site counts alone cannot identify the net.

| Goal | Start here |
| --- | --- |
| Inspect reaction sites and periodic joins | `cofgraph inspect examples/query.csv` |
| Export vectors for another model | `cofgraph embed examples/query.csv --readout reticular` |
| Examine a chemical substitution | [Fluorine to chlorine](docs/models.md#substituting-chlorine-for-fluorine) |
| Automate validation and prediction | [Agent instructions](.agents/skills/cofgraph/SKILL.md) and [JSON output](docs/cli.md#automation) |

The bundled encoders learned from computed **hcb** and **sql** layers. Other nets are extrapolations. Verify the [chemical scope, units and physical assumptions](docs/models.md) before ranking designs. Predicted pore geometry cannot establish synthesis feasibility, activation state or experimental BET area.

## Research use

Cite [COFGraph](CITATION.cff) with the version and model settings used. The [research and teaching license](LICENSE) covers the software and supplied weights. The examples include no experimental registry. See [contributing](CONTRIBUTING.md) for development and testing.

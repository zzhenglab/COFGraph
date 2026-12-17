# COFGraph: Bottom-Up Prediction of Covalent Organic Framework Properties

Predict a property of a proposed covalent organic framework (COF) from **two molecules, a linkage and a periodic net**. Screen designs with the supplied models or fit a property from a spreadsheet. No crystal coordinates or network connection are needed after installation.

![Terephthalaldehyde and a tetraamine coupled by imine bonds. The same building units give different predicted spacings on square and kagome nets.](docs/topology.svg)

*One precursor pair, two periodic arrangements.* The blue and lavender sites represent the incorporated tetraamine and dialdehyde. For this [example](examples/two_nets.csv), the predicted in-plane spacings are 19.6 Å for **sql** and 34.0 Å for **kgm**. These are predictions under two idealized geometries. Only the site counts are fixed by chemistry.

## Start here

Download [the source](https://github.com/zzhenglab/COFGraph/archive/refs/heads/main.zip), extract it and open a terminal in the folder containing `pyproject.toml`. Use Python 3.11. A CPU is sufficient. Create and activate a virtual environment if desired, then run

```sh
python -m pip install .
cofgraph check examples/query.csv --out outputs/review.csv
cofgraph screen examples/query.csv --out outputs/screen.csv
```

Open `outputs/screen.csv` in your spreadsheet. Find `pld_A` for pore-limiting diameter and `model_notes` for warnings. For imines on hcb and sql, `drawing_edge_A` gives an independent estimate of edge length and `ch4_uptake_5p8_mmol_g` gives predicted methane uptake at 298 K and 5.8 bar. Outputs keep the original row order and columns. Each run needs a new output filename.

## Learn your property

Give each row a **COFex ID** and a numerical value in a consistent unit. Point `--catalog` to a local table mapping IDs to building units, linkage and topology. The included `demo-*` names are teaching IDs and the labels are nitrogen mass percentages calculated from ideal formulas. No experimental data are included.

```sh
cofgraph train examples/by_id.csv --catalog examples/demo_registry.csv --target nitrogen_wt_pct --out outputs/nitrogen.pt
cofgraph predict examples/query_ids.csv --catalog examples/demo_registry.csv --model outputs/nitrogen.pt --out outputs/predictions.csv
```

With **molecular SMILES**, omit the catalog. [The same 45 training examples](examples/nitrogen.csv) use the following columns.

```csv
id,smiles_a,smiles_b,linkage,topology,nitrogen_wt_pct
```

```sh
cofgraph train examples/nitrogen.csv --mode scratch --target nitrogen_wt_pct --out outputs/new.pt
cofgraph predict examples/query.csv --model outputs/new.pt --out outputs/new.csv
```

Start with `frozen` for a small dataset. To learn from predicted properties, try [the auxiliary readout](docs/tutorial.md#transfer-through-estimated-properties). Compare with `head`, `partial`, `full` and `scratch` on independent chemistry. Add `--calibration 0.2` at training to reserve whole molecular pairs for 90% intervals, with at least nine calibration groups. See the [tutorial](docs/tutorial.md) for groups, uncertainty, GPU settings and the [worked notebook](examples/learn.ipynb).

## Explore a proposed COF

| Question | Command |
| --- | --- |
| Which rows need a topology or a chemistry check? | `cofgraph check examples/two_nets.csv --out outputs/review_nets.csv` |
| Which sites and periodic joins did the model use? | `cofgraph inspect examples/query.csv --out outputs/structures.csv` |
| Which proposed net agrees with an indexed in-plane reflection? | `cofgraph compare examples/two_nets.csv --out outputs/spacings.csv` |
| Can I export a framework vector for another model? | `cofgraph embed examples/query.csv --out outputs/vectors.csv` |

The supplied weights were trained on computed layered COFs with **hcb** and **sql** nets. A graph can be chemically admissible and outside that training range. Use the [chemistry and model guide](docs/models.md) to check scope, units and assumptions. Packing, activation and defects can change a measurement even at fixed molecular composition and topology.

## Understand a prediction

[Compare two chemically matched precursors](docs/models.md#substituting-chlorine-for-fluorine) and see how changes in the atomic states and molecular descriptors contribute to three predicted properties. The procedure works locally and reports the two fitted networks separately.

## Reproduce and cite

Install the test dependencies with `python -m pip install ".[test]"` and run `python -m pytest -q`. See [the tutorial](docs/tutorial.md#reproducibility) for the checked environment and seeds. Cite [COFGraph](CITATION.cff) with the version and the models used. The [research use terms](LICENSE) cover the code and the included weights.

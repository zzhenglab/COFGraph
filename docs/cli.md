# COFGraph command line

Run `cofgraph --help` to list commands and `cofgraph train --help` for options and an example. All commands also work through `python -m cofgraph`. Use `cofgraph --version` to record the installed version.

| Command | Input | Result |
| --- | --- | --- |
| `demo --check` | Bundled teaching subset | Reusable input tables, a trained model and two checked result tables |
| `check` | Structures or local IDs, optionally labels and groups | Row status, reasons, supported net candidates and warnings |
| `inspect` | Resolved structures | Role-ordered molecules, products, anchors, site counts and periodic descriptors |
| `screen` | Resolved structures | [Geometry and gas estimates](models.md#supplied-checkpoints), seed spread and applicability notes |
| `compare` | Two- and four-connected units | Ideal sql and kgm spacings and optional compatibility with an indexed observation |
| `embed` | Resolved structures | One feature vector per input row |
| `evaluate` | Labeled rows | Split assignments, held-out predictions, residuals and error summary |
| `train` | Labeled rows | A scalar model in a new `.pt` file |
| `predict` | Resolved structures and a trusted scalar model | Property name, predictions, notes and available uncertainty estimates |

## Read and write files

Supply one UTF-8 CSV as a positional argument or with `-i` / `--data-path`. Use `-o`, `--out` or `--output` to choose a new destination. The default is `outputs/<input-stem>_<command>.csv` under the current directory. Training uses `.pt` and the demo uses `outputs/demo/`. Existing paths are protected. Output CSVs preserve row order and input fields. A name collision adds the prefix `cofgraph_` to the **new** field until it is unique.

```sh
cofgraph check -i examples/nitrogen.csv -t nitrogen_wt_pct --strict -o outputs/labels.csv
cofgraph screen -i examples/query_ids.csv --catalog examples/demo_registry.csv -o outputs/all.csv
cofgraph screen examples/query.csv --properties pld_A lcd_A --no-spread -o outputs/sizes.csv
```

Review `resolution` before modeling. A `ready` row passed input checks and can still carry warnings. For `needs_topology`, verify the net with independent evidence. For `unresolved`, read the reason in `review`. Blank specialized outputs indicate unavailable estimates. A missing numeric label is never treated as zero.

## Use your own headers

For columns named `Monomer 1,Monomer 2,Bond,Net,PLD (A),Paper`, use the following pattern. Replace the example names with exact headers from your file. Repeat the structural flags when reading the table again.

```sh
cofgraph check lab.csv --smiles-columns "Monomer 1" "Monomer 2" --linkage-column Bond --topology-column Net -t "PLD (A)" --group Paper --strict
cofgraph evaluate lab.csv --smiles-columns "Monomer 1" "Monomer 2" --linkage-column Bond --topology-column Net -t "PLD (A)" --group Paper --readout aperture
```

| Standard input | Override |
| --- | --- |
| `smiles_a`, `smiles_b` | `--smiles-columns A B` |
| `linkage`, `topology` | `--linkage-column Bond --topology-column Net` |
| `cofex_id`, optional `doi` | `--id-column Code --doi-column Paper` |
| `d_A`, `hkl` for compare | `--spacing-column d --hkl-column Reflection` |

Mapping affects the input table only. Keep the [local catalog](tutorial.md#prepare-a-property-table) in the standard format. A DOI used to resolve an ID only affects grouping when you explicitly pass the raw header to `--group`.

## Fit and evaluate

```sh
cofgraph evaluate examples/nitrogen.csv -t nitrogen_wt_pct --test-size 0.2 --split-seed 17 --json -o outputs/holdout.csv
cofgraph train examples/nitrogen.csv -t nitrogen_wt_pct --calibration 0.2 -o outputs/nitrogen90.pt
cofgraph predict examples/query.csv -m outputs/nitrogen90.pt -o outputs/nitrogen90.csv
```

`-t` means `--target`. `-m` means `--model` or `--model-path`. Evaluation and training share `--mode`, `--readout`, `--ensemble`, `--group` and `--split-seed`. Neural modes also accept `--epochs` and `--batch-size`. See [fitting choices](tutorial.md#fit-predict-and-assess-uncertainty).

Evaluation samples a fraction of independent groups rounded up, requiring at least one test and three training groups. The example separates 36 training pairs from 9 test pairs. The CSV preserves all rows. Only test rows receive predictions and residuals (prediction minus label). The summary reports row-weighted mean absolute error (MAE), root mean squared error (RMSE) and the MAE of predicting the training mean, all in target units.

Group repeated pairs across topologies and add `--group` for shared sources. Pairs linked by a shared group are kept together transitively. Each precursor can still occur in other pairs on the opposite side. To test transfer to unseen monomers, withhold whole families independently. Evaluation does not save a fitted model. Keep an untouched final test set separate from model selection, fitting and calibration.

## Automation

Append `--json` to any command. On completion, stdout contains one JSON object with `command`, `version`, `ok` and command-specific fields. Read the output file for per-row values. For example, `cofgraph check examples/query.csv --strict --json -o outputs/automation.csv` reports 9 ready rows and 9 flagged rows. All nine contain a site-averaging warning.

| Exit status | Meaning |
| --- | --- |
| 0 | Completed. A normal check can include unresolved rows. |
| 2 | Invalid options or failed execution. Inspect `error` for runtime failures or stderr for usage errors. |
| 3 | Strict check wrote a review CSV with at least one unready row. |

`renamed` maps output keys to the actual headers when a collision occurs. `flagged` counts rows with nonempty review or model notes. `evaluate --json` includes the split seed, group counts and metrics. Direct stdout to a fresh JSON file to keep a record. See the [agent workflow](../.agents/skills/cofgraph/SKILL.md).

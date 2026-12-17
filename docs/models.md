# From two molecules to a layer

## What the model sees

Supply the free, neutral precursors, the linkage that forms and one periodic topology. COFGraph constructs both directions of every bond, identifies reacting atoms and records the change in bonding at those sites. After three molecular updates, each join connects a pair of site representations. Reticular updates sum incoming messages with multiplicity, remove the immediate reverse direction and return information to the site states. The readout combines molecular abundance, reacted mass and path length with information about the proposed net.

[Periodic edges](../src/cofgraph/topology.py) have integer translations. For the supplied two-component layers, equal incoming messages can be evaluated together by chemical role. The weights average over site orientations. Two inequivalent decorations of the same layer may therefore give identical predictions. An ideal net metric at the readout distinguishes some networks with the same local environment.

## Accepted chemistry

Each precursor must be a single molecule. Check the assumed reaction when competing functional groups are present. All participating groups of the assigned type are taken to react.

| CSV linkage | Complementary groups |
| --- | --- |
| `imine` | Aryl aldehyde and primary aromatic amine |
| `acylhydrazone` | Aryl aldehyde and terminal acylhydrazide |
| `azine` | Aryl aldehyde and hydrazine (`NN`) |
| `nitrone` | Aryl aldehyde and N-arylhydroxylamine |
| `beta-ketoenamine` | Triformylphloroglucinol and primary aromatic amine |
| `keto-hydrazide` | Triformylphloroglucinol and terminal acylhydrazide |
| `boronate-ester` | Arylboronic acid and non-overlapping catechol sites, outside pretraining |

For boronate esters one catechol pair makes one connection, with two oxygen anchors. The scope excludes mixed-linkage networks, partial conversion, interpenetration and alternative site assignments. The model does not verify that a proposed material can form.

| Site counts, either order | Available nets |
| --- | --- |
| 2 + 3 | hcb, fes |
| 2 + 4 | sql, kgm |
| 2 + 6 | hxl |
| 3 + 3 | hcb, fes |
| 3 + 4 | mtf |
| 3 + 6 | kgd |
| 4 + 4 | sql |

These are templates for two-dimensional layers. Availability means that the periodic incidence and site counts are defined. The supplied models extrapolate beyond **hcb** and **sql**. A different precursor shape, stacking arrangement or distortion of the ideal net can change the result.

## Supplied checkpoints

The two general [layer models](../src/cofgraph/models) contain weights and training normalizations for seeds 17 and 47. They load locally. Each was trained on 16,707 computed COFdraw layers across the first six linkage classes above. The 12-task fit used a common molecular length, interlayer spacing, four pore-geometry outputs, four auxiliary grid estimates and two adsorption quantities. Missing labels were masked. Native Zeo++ geometry was available for 4,732 layers and both adsorption quantities for 16,623 layers. These training populations overlap.

| Column in `screen` | Definition |
| --- | --- |
| `layer_area_A2_per_vertex` | In-plane area per branching vertex, Å² |
| `spacing_A` | Layer separation, Å |
| `pld_A`, `lcd_A` | Limiting and largest cavity diameters, Å |
| `surface_m2_g` | Geometric accessible surface area, m² g⁻¹ |
| `void_fraction` | Probe-center accessible volume fraction |
| `density_g_cm3` | Stoichiometric crystal density, g cm⁻³ |
| `pore_volume_cm3_g` | Probe-center accessible fraction divided by density, cm³ g⁻¹ |
| `ch4_delivery_mmol_g` | Difference in single-gas methane loading between 65 and 5.8 bar at 298 K, mmol g⁻¹ |
| `henry_ch4_h2` | Ratio of methane and hydrogen Henry coefficients at 298 K, dimensionless |

These ten outputs approximate calculations on rigid models. The surface and volume labels use a 1.82 Å probe. Experimental BET area, finite-pressure mixture selectivity and working capacity on an activated specimen require their own validation. Inspect `model_notes` before ranking. Diameter predictions are bounded below by zero, but their ordering is unconstrained. A small difference between two seeds does not establish accuracy.

### Additional screen outputs for hcb and sql imines

For these models supply the free aryl aldehyde and primary aromatic amine in either order. The additional columns are blank for all other combinations.

* `drawing_edge_A` estimates the length between branch vertices, in Å. Average the distances of the reacting sites from their centroid in a molecular drawing at 1.40 Å per bond. Sum the two averages and add 1.28 Å per imine connection. A two-connected spacer doubles this reference length. Two graph models trained on 4,849 layers predict its log correction. The displayed length comes from their mean predicted area. This estimate concerns the layer metric. For the pore diameter, use the separate `pld_A` prediction.
* `ch4_uptake_5p8_mmol_g` predicts absolute methane loading at **298 K and 5.8 bar**. The three auxiliary networks learned geometry and the Henry coefficient ratio on 8,233 modeled layers, without finite-pressure labels. We fitted one ridge regression per network to the simulated loadings of 5,030 other imines. A regression uses predicted area per vertex, repeat, two grid diameters, grid surface, grid void fraction, density and Henry ratio. Grid geometry and the Zeo++ outputs in the table have different definitions. The displayed loading averages the regressions and has a lower bound of zero. Delivery is estimated separately. The two fits impose no joint isotherm constraint.
* Columns ending in `_seed_sd` give the sample standard deviation between fits in the same physical units. They do not include variability in a sample or uncertainty in the proposed net.

When validating a new predictor, verify that the test structures are independent of the data used for pretraining. The general layer models use the whole source population and are intended for application. Benchmarking on COFdraw requires split-specific retraining or an independent dataset. A random split of repeated preparations can exaggerate generalization.

## Two candidate nets from one pair

Run `cofgraph compare examples/two_nets.csv --out outputs/two_nets.csv`. For an ideal net with a two-connected spacer and a four-connected node, the same effective edge length gives a primitive (100) spacing of one edge length in **sql** and √3 edge lengths in **kgm**. This ratio follows from the lattice metric. The model estimates the length from the chemistry.

Supply `d_A` in Å and `hkl` as `(100)` or `(010)` only if that reflection has been independently indexed in the primitive layer. The nearer spacing on a logarithmic scale is reported if it agrees within a factor of 1.15. Otherwise, the result is `no_call`. The example values are illustrative. Omit both fields for predictions alone. This comparison assumes the indicated two candidates, indexing and ideal metric. It does not assign an unknown diffraction peak or resolve an entire structure.

## Substituting chlorine for fluorine

Run the following command in the repository root after installation.

```sh
python examples/substitution.py substitution.csv
```

This example changes fluorine to chlorine on an imine precursor and retains the amine, linkage, honeycomb net and all heavy-atom connections. Inspect the changes in the limiting diameter, accessible area and methane delivery for each of the two supplied models.

* `y0` and `y1` are the physical predictions for the two molecules paired with the same partner. Each includes the periodic readout.
* Add the `atom`, `mass`, `unit`, `edits` and `context` rows within each seed. Their sum plus the numerical `residual` equals `y1 − y0`. Atom indices refer to the printed parent SMILES, starting at zero.
* The atomic rows resolve where the change appears **after directed bond updates**. A neighboring atom can carry a signal that began at the substitution site. The other rows measure changes in mass weighting, global features of the building unit, reaction descriptors and normalized context.
* `shapley_atom` is a separate check. It averages the change when the atomic states are switched first and when they are switched last. Exclude this row from the sum.

The calculation integrates gradients along a straight line between matched internal states, with 12 Gauss–Legendre points by default. Increase `points` in `trace` if the residual is large relative to the predicted difference. Compare the signs across model seeds. The intermediate states are mathematical inputs. A contribution describes the model response and does not establish an adsorption mechanism. These models do not infer stacking offsets. For equal valencies on **sql** and **kgm**, the ideal opening affects the predicted diameter directly, while the supplied surface and delivery heads can return identical values.

## Further reading

* [Chemprop](https://doi.org/10.1021/acs.jcim.3c01250) describes the molecular directed message-passing approach.
* COFdraw and COFex are resources developed in our laboratory. The underlying databases are separate from this distribution. The tutorial uses independently constructed examples and a local ID table.
* [COFGraph source](../src/cofgraph) contains the reaction definitions, network templates, encoders and fitting methods.

"""Property transfer through predicted quantities and a drawing-based layer length."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdDepictor

from .batches import Graphs
from .layer_model import molecular_context, physical
from .prediction import SEEDS, apply_model

AUX_SEEDS = (17, 47, 89)
AUX_COLUMNS = (
    "area_per_vertex_A2", "spacing_A", "grid_pld_A", "grid_lcd_A",
    "grid_surface_m2_g", "grid_void_fraction", "density_g_cm3", "henry_ch4_h2",
)


@lru_cache(maxsize=5)
def weights(task, seed):
    if task not in ("auxiliary", "drawing") or seed not in (AUX_SEEDS if task == "auxiliary" else SEEDS):
        raise ValueError("Unknown model or seed")
    path = Path(__file__).with_name("models") / f"{task}-{seed}.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


def auxiliary(graphs, seed):
    """Predict seven responses and calculate density from the estimated cell."""
    w = weights("auxiliary", seed)
    raw = apply_model(graphs, w)
    values = raw * np.asarray(w["target_sd"]) + np.asarray(w["target_mean"])
    z = np.zeros((len(values), 12))
    z[:, [0, 1, 6, 7, 8, 9, 11]] = values
    return physical(z, graphs.X)[:, [0, 1, 6, 7, 8, 9, 12, 11]]


def uptake(graphs):
    """Absolute methane uptake at 298 K and 5.8 bar for imine hcb and sql layers."""
    predictions = []
    for seed in AUX_SEEDS:
        fit = weights("auxiliary", seed)["uptake"]
        y = auxiliary(graphs, seed) @ np.asarray(fit["coefficients"]) + fit["intercept"]
        predictions.append(y)
    return np.maximum(0.0, np.mean(predictions, axis=0)), np.std(predictions, axis=0, ddof=1)


def radius(unit):
    """Mean distance of the reacting sites from their centroid in a molecular drawing."""
    molecule = Chem.MolFromSmiles(unit.smiles)
    rdDepictor.Compute2DCoords(molecule, bondLength=1.40, canonOrient=True, forceRDKit=True)
    sites = molecule.GetConformer().GetPositions()[list(unit.anchors)]
    return np.linalg.norm(sites - sites.mean(axis=0), axis=1).mean()


def drawing_length(graphs):
    """Use a drawing to define an imine edge. Keep the original graph inputs intact."""
    from copy import copy

    g = copy(graphs)
    g.X = graphs.X.copy()
    radii = np.array([radius(u) for u in g.units])
    g.X[:, 0] = g.X[:, 7] * (1.28 + radii[g.pairs].sum(axis=1))
    g.context = molecular_context(g.X)
    lengths = []
    for seed in SEEDS:
        w = weights("drawing", seed)
        raw = apply_model(g, w)[:, 0]
        lengths.append(g.X[:, 0] * np.exp(raw * w["target_sd"][0] + w["target_mean"][0]))
    return np.sqrt(np.mean(np.square(lengths), axis=0)), np.std(lengths, axis=0, ddof=1)


def imine_estimates(table, device="cpu", spread=True):
    """Leave the two specialized outputs blank outside the fitted chemistry and nets."""
    fields = ["drawing_edge_A", "ch4_uptake_5p8_mmol_g"]
    columns = fields + ([f"{k}_seed_sd" for k in fields] if spread else [])
    rows = [dict.fromkeys(columns, "") for _ in table.recipes]
    ids = [
        i for i, r in enumerate(table.recipes)
        if r.linkage == "imine" and r.topology in ("hcb", "sql")
    ]
    if ids:
        g = Graphs([table.recipes[i] for i in ids], device)
        for field, function in zip(fields, [drawing_length, uptake]):
            mean, sd = function(g)
            if not np.isfinite(mean).all() or not np.isfinite(sd).all():
                raise ValueError("Non-finite prediction in an imine readout")
            for i, value, deviation in zip(ids, mean, sd):
                rows[i][field] = float(value)
                if spread:
                    rows[i][field + "_seed_sd"] = float(deviation)
    return rows

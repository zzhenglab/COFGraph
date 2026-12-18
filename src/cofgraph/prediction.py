"""Pretrained predictions and graph representations for custom properties."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .batches import Graphs
from .factorized import ChemicalResponse
from .layer_model import physical

SEEDS = (17, 47)
ENDPOINTS = {
    "layer_area_A2_per_vertex": 0,
    "spacing_A": 1,
    "pld_A": 2,
    "lcd_A": 3,
    "surface_m2_g": 4,
    "void_fraction": 5,
    "ch4_delivery_mmol_g": 10,
    "henry_ch4_h2": 11,
    "density_g_cm3": 12,
    "pore_volume_cm3_g": 13,
}


@lru_cache(maxsize=2)
def pretrained(seed):
    if seed not in SEEDS:
        raise ValueError(f"Choose a supplied encoder seed from {SEEDS}")
    path = Path(__file__).with_name("models") / f"layers-{seed}.pt"
    return torch.load(path, weights_only=True, map_location="cpu")


def restore(weights, device):
    model = ChemicalResponse(**weights["config"])
    model.load_state_dict(weights["state"])
    return model.to(device).eval()


@torch.no_grad()
def apply_model(graphs, weights, representation=False, model=None, batch_size=512):
    if model is None:
        model = restore(weights, graphs.device)
    model.eval()
    context = graphs.normalize(weights["input_mean"], weights["input_sd"])[0]
    n = len(context)
    values = []
    for start in range(0, n, batch_size):
        ids = np.arange(start, min(n, start + batch_size))
        mols, frame = graphs.batch(ids, context)
        y = model.encode(mols, frame) if representation else model(mols, frame)
        values.append(y.cpu().numpy())
    result = np.vstack(values).astype(float)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite graph predictions. Check the inputs and model weights")
    return result


def encoded(graphs, weights, readout):
    z = apply_model(graphs, weights, representation=True)
    return np.column_stack((z, graphs.spatial())) if readout == "spatial" else z


@torch.no_grad()
def unit_embedding(graphs, seed, readout):
    """Concatenate two role-ordered vectors for each formula."""
    weights = pretrained(seed)
    model = restore(weights, graphs.device)
    context = graphs.normalize(weights["input_mean"], weights["input_sd"])[0]
    values = []
    for start in range(0, len(context), 512):
        ids = np.arange(start, min(start + 512, len(context)))
        mols, frame = graphs.batch(ids, context)
        site, pooled = model.chemistry(mols)
        if readout == "molecular":
            x = pooled[frame["unit"]]
        else:
            x = model.periodic(site, pooled, model.context(frame["context"]), frame, "exchange")
        values.append(x.reshape(len(ids), -1).cpu().numpy())
    return np.vstack(values).astype(float)


def features(graphs, seed, readout):
    if readout == "auxiliary":
        from .auxiliary import auxiliary

        return auxiliary(graphs, seed)
    if readout in ("molecular", "reticular"):
        return unit_embedding(graphs, seed, readout)
    return encoded(graphs, pretrained(seed), readout)


def embedding(table, seed=17, device="cpu", readout="spatial"):
    """One encoder per embedding. The two seeds do not share latent coordinates."""
    choices = ("spatial", "embedding", "molecular", "reticular", "auxiliary")
    if readout not in choices:
        raise ValueError("Choose an embedding readout from " + ", ".join(choices))
    if seed == 89 and readout != "auxiliary":
        raise ValueError("Seed 89 requires --readout auxiliary")
    graphs = Graphs(table.recipes, device)
    return features(graphs, seed, readout)


SCREEN_PROPERTIES = (*ENDPOINTS, "drawing_edge_A", "ch4_uptake_5p8_mmol_g")


def screen(table, device="cpu", spread=True, *, properties=None):
    """Predict selected properties, keeping applicability notes even for a single field."""
    if isinstance(properties, str):
        properties = [properties]
    if properties is not None:
        properties = tuple(dict.fromkeys(properties))
        if not properties or set(properties).difference(SCREEN_PROPERTIES):
            raise ValueError("Choose screen properties from " + ", ".join(SCREEN_PROPERTIES))
    graphs = Graphs(table.recipes, device)
    estimates = []
    for seed in SEEDS:
        weights = pretrained(seed)
        raw = apply_model(graphs, weights)
        response = raw * np.asarray(weights["target_sd"]) + np.asarray(weights["target_mean"])
        estimates.append(physical(response, graphs.X, "face"))
    x = np.stack(estimates)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite predicted properties")
    means, deviations = x.mean(axis=0), x.std(axis=0, ddof=1)
    outputs = []
    for j, recipe in enumerate(table.recipes):
        row = {name: float(means[j, k]) for name, k in ENDPOINTS.items()}
        if spread:
            row.update({name + "_seed_sd": float(deviations[j, k]) for name, k in ENDPOINTS.items()})
        notes = [recipe.notes()]
        if np.any(x[:, j, 2] > x[:, j, 3]):
            notes.append("predicted PLD exceeds LCD in at least one member")
        if np.any(x[:, j, 10:12] < 0):
            notes.append("negative adsorption prediction in at least one member")
        row["model_notes"] = " | ".join(t for t in notes if t)
        outputs.append(row)
    from .auxiliary import imine_estimates

    if properties is None or set(properties).difference(ENDPOINTS):
        for row, extra in zip(outputs, imine_estimates(table, device, spread), strict=True):
            row.update(extra)
    if properties is not None:
        fields = list(properties)
        if spread:
            fields.extend(k + "_seed_sd" for k in properties)
        fields.append("model_notes")
        return [{k: row[k] for k in fields} for row in outputs]
    return outputs

"""Fit a new scalar property to user labels or adapt the pretrained graph model."""

import math
import pickle
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_ridge import calibrate
from .batches import Graphs
from .data import missing
from .factorized import ChemicalResponse
from .multiscale import tensor
from .auxiliary import AUX_SEEDS
from .prediction import SEEDS, features, pretrained

MODES = ("frozen", "head", "partial", "full", "scratch")
READOUTS = ("spatial", "embedding", "aperture", "auxiliary")
HEADS = ("readout.", "chemical_term.", "net_term.")
FORMAT = "cofgraph.scalar.1"


def grouped_split(table, fraction, seed, group=None, *, evaluation=False):
    """Hold out connected groups of precursor pairs and optional source IDs.

    Round the number of held groups up. Evaluation needs one or more test
    groups, while 90% conformal calibration needs at least nine or none.
    """
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Use a non-negative integer for the split seed")
    if not isinstance(fraction, Real) or not 0 <= fraction < 1 or (evaluation and not fraction):
        if evaluation:
            raise ValueError("Use a test size strictly between 0 and 1")
        raise ValueError("Use a calibration fraction from 0 up to, but excluding, 1")
    n = len(table)
    groups = np.arange(n)

    def root(i):
        while i != groups[i]:
            groups[i] = groups[groups[i]]
            i = groups[i]
        return i

    seen = {}
    for i, (r, recipe) in enumerate(zip(table.rows, table.recipes, strict=True)):
        keys = [("pair", recipe.pair)]
        if group is not None:
            value = r.get(group)
            if missing(value):
                raise ValueError(f"Missing grouping value for {group} on row {i + 2}")
            keys.append(("group", str(value).strip()))
        for key in keys:
            groups[root(i)] = root(seen.setdefault(key, i))
    g = np.array([root(i) for i in range(n)])
    ids = np.unique(g)
    if not fraction:
        return np.arange(n), np.array([], dtype=int), g
    count = math.ceil(len(ids) * fraction)
    if evaluation and len(ids) - count < 3:
        raise ValueError(
            f"Test size reserves {count} of {len(ids)} independent groups. "
            "Keep at least three training groups and one test group."
        )
    if not evaluation and (count < 9 or len(ids) - count < 3):
        raise ValueError(
            "For 90% split calibration provide at least 9 held groups and 3 training groups"
        )
    hold = np.random.default_rng(seed).choice(ids, size=count, replace=False)
    mask = np.isin(g, hold)
    return np.flatnonzero(~mask), np.flatnonzero(mask), g


def target_values(table, name, *, readout=None):
    vals = []
    for i, row in enumerate(table.rows, 2):
        try:
            x = float(row[name])
            if not math.isfinite(x):
                raise ValueError()
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Expected a finite label in column {name!r}, row {i}") from exc
        if readout == "aperture" and x < 0:
            raise ValueError(
                f"The aperture readout expects non-negative diameters in angstrom, row {i}"
            )
        vals.append(x)
    return np.asarray(vals)


class ScalarModel(nn.Module):
    """Learn the property head, optionally including an explicit geometric correction."""

    def __init__(self, readout):
        super().__init__()
        self.encoder = ChemicalResponse(13, width=64, chemical_steps=3, steps=3, targets=1)
        self.spatial = nn.Linear(6, 1, bias=False) if readout == "spatial" else None
        if self.spatial is not None:
            nn.init.zeros_(self.spatial.weight)

    def forward(self, g, frame, spatial):
        val = self.encoder(g, frame)
        if self.spatial is not None:
            val = val + self.spatial(spatial)
        return val.ravel()


def construct(mode, readout, seed, device):
    torch.manual_seed(seed)
    model = ScalarModel(readout).to(device)
    new, transferred = [], []
    if mode != "scratch":
        state = {k: v for k, v in pretrained(seed)["state"].items() if not k.startswith(HEADS)}
        missing, extra = model.encoder.load_state_dict(state, strict=False)
        if extra or set(missing) != {k for k in model.encoder.state_dict() if k.startswith(HEADS)}:
            raise ValueError("Pretrained blocks do not match the requested encoder")
    for name, par in model.encoder.named_parameters():
        if mode == "scratch" or name.startswith(HEADS):
            new.append(par)
        elif mode == "head" or (mode == "partial" and name.startswith("chemistry.")):
            par.requires_grad_(False)
        else:
            transferred.append(par)
    if model.spatial is not None:
        new.extend(model.spatial.parameters())
    return model, new, transferred


def fit_member(graphs, labels, mode, readout, seed, epochs, batch_size):
    y = labels - graphs.offset(readout)
    if mode == "frozen":
        z = features(graphs, seed, readout)
        fit = calibrate(z, y)
        return dict(
            seed=seed,
            weights=fit["weights"].tolist(),
            bias=fit["bias"],
            alpha=fit["alpha"],
            empirical_radius=fit["radius"],
        )
    model, fresh, trained = construct(mode, readout, seed, graphs.device)
    params = [dict(params=fresh, lr=0.0028)]
    if trained:
        params.append(dict(params=trained, lr=0.00065))
    opt = torch.optim.AdamW(params, weight_decay=0.002)
    if mode == "scratch":
        context, mean, sd = graphs.normalize()
    else:
        w = pretrained(seed)
        context, mean, sd = graphs.normalize(w["input_mean"], w["input_sd"])
    spatial = graphs.spatial()
    m, s = spatial.mean(0), spatial.std(0)
    s[s < 1e-7] = 1
    spatial = tensor(((spatial - m) / s).clip(-6.0, 6.0), graphs.device)
    center = float(y.mean())
    scale = float(y.std())
    if scale < 1e-10:
        raise ValueError("Neural fitting requires a target with nonzero residual variance")
    target = tensor((y - center) / scale, graphs.device)
    steps = math.ceil(len(y) / batch_size)
    epochs = max(24, math.ceil(72 / steps)) if epochs is None else epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps, eta_min=4e-5)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for j in range(0, len(y), batch_size):
            ix = order[j : j + batch_size]
            mols, frame = graphs.batch(ix, context)
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(mols, frame, spatial[ix]), target[ix], beta=0.35)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
    return dict(
        seed=seed,
        state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        mean=mean,
        sd=sd,
        spatial_mean=m.tolist(),
        spatial_sd=s.tolist(),
        center=center,
        scale=scale,
        epochs=int(epochs),
    )


@torch.no_grad()
def predict_member(graphs, member, mode, readout):
    if mode == "frozen":
        x = features(graphs, member["seed"], readout)
        y = x @ np.asarray(member["weights"]) + member["bias"]
    else:
        model = ScalarModel(readout).to(graphs.device)
        model.load_state_dict(member["state"])
        model.eval()
        c = graphs.normalize(member["mean"], member["sd"])[0]
        spatial = (graphs.spatial() - member["spatial_mean"]) / member["spatial_sd"]
        spatial = tensor(spatial.clip(-6.0, 6.0), graphs.device)
        preds = []
        for j in range(0, len(c), 512):
            ix = np.arange(j, min(len(c), j + 512))
            mols, frame = graphs.batch(ix, c)
            preds.append(model(mols, frame, spatial[ix]).cpu().numpy())
        y = np.concatenate(preds).astype(float) * member["scale"] + member["center"]
    y += graphs.offset(readout)
    return np.maximum(0.0, y) if readout == "aperture" else y


def distribution(graphs, fit):
    values = np.vstack([predict_member(graphs, m, fit["mode"], fit["readout"]) for m in fit["members"]])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite predictions. Inspect the labels and model")
    return values


def train(
    table,
    target,
    mode="frozen",
    readout="spatial",
    device="cpu",
    ensemble=None,
    epochs=None,
    batch_size=512,
    calibration=0.0,
    group=None,
    seed=17,
):
    """Train on all labels unless the caller explicitly reserves calibration groups.

    Each calibration group contributes its largest absolute residual to
    the conformal radius, so the score covers every observation in the group.
    """
    if group is not None and group == target:
        raise ValueError("Choose a grouping column independent of the target")
    if mode not in MODES or readout not in READOUTS:
        raise ValueError(f"Choose mode from {MODES} and readout from {READOUTS}")
    if readout == "auxiliary" and mode != "frozen":
        raise ValueError("Use --mode frozen with --readout auxiliary")
    seeds = AUX_SEEDS if readout == "auxiliary" else SEEDS
    if ensemble is None:
        ensemble = len(seeds)
    counts = {"batch size": batch_size, "ensemble": ensemble}
    if epochs is not None:
        counts["epochs"] = epochs
    for name, value in counts.items():
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f"Use a positive integer for {name}")
    if ensemble > len(seeds):
        raise ValueError(f"Use 1 to {len(seeds)} model members with the {readout} readout")
    if mode == "frozen" and epochs is not None:
        raise ValueError("The closed-form frozen fit has no epochs")
    labels = target_values(table, target, readout=readout)
    train_ids, cal_ids, groups = grouped_split(table, calibration, seed, group)
    if len(set(groups[train_ids])) < 3:
        raise ValueError("Provide at least three independent training groups")
    graphs = Graphs(table.subset(train_ids).recipes, device)
    members = [
        fit_member(graphs, labels[train_ids], mode, readout, s, epochs, batch_size)
        for s in seeds[:ensemble]
    ]
    fit = dict(
        format=FORMAT,
        target=target,
        mode=mode,
        readout=readout,
        members=members,
        n_train=len(train_ids),
        n_groups=len(set(groups[train_ids])),
        n_cal=len(cal_ids),
        n_cal_groups=len(set(groups[cal_ids])),
        split_seed=int(seed),
        interval=None,
        radius=None,
    )
    if len(cal_ids):
        x = Graphs(table.subset(cal_ids).recipes, device)
        pred = distribution(x, fit).mean(0)
        residual = abs(pred - labels[cal_ids])
        errors = [max(residual[groups[cal_ids] == k]) for k in sorted(set(groups[cal_ids]))]
        rank = math.ceil(0.90 * (len(errors) + 1))
        fit.update(radius=float(sorted(errors)[rank - 1]), interval="group_conformal_90")
    elif mode == "frozen":
        fit.update(
            radius=float(np.mean([m["empirical_radius"] for m in members])),
            interval="empirical_deleted_residual_90",
        )
    return fit


def save(fit, path):
    """Save a trained scalar model to a new path without replacing an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(fit, f)


def load(path):
    """Read a trusted scalar model produced by train, always loading weights on CPU."""
    message = f"Expected a COFGraph scalar property model from 'cofgraph train' at {path}"
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError, LookupError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if (
        not isinstance(saved, dict)
        or saved.get("format") != FORMAT
        or not isinstance(saved.get("target"), str)
        or saved.get("mode") not in MODES
        or saved.get("readout") not in READOUTS
        or not isinstance(saved.get("members"), list)
        or not saved["members"]
        or not {"radius", "interval"} <= saved.keys()
    ):
        raise ValueError(message)
    if saved["mode"] == "frozen":
        keys = {"seed", "weights", "bias"}
    else:
        keys = {"state", "mean", "sd", "spatial_mean", "spatial_sd", "scale", "center"}
    if any(not isinstance(m, dict) or not keys <= m.keys() for m in saved["members"]):
        raise ValueError(message)
    return saved


def predict(table, fit, device="cpu"):
    """Predict a trained scalar property in the original units and input order."""
    members = distribution(Graphs(table.recipes, device), fit)
    mean = members.mean(0)
    deviation = members.std(0, ddof=1) if len(members) > 1 else None
    output = []
    for i, recipe in enumerate(table.recipes):
        row = dict(property=fit["target"], prediction=float(mean[i]), model_notes=recipe.notes())
        if deviation is not None:
            row["seed_sd"] = float(deviation[i])
        if fit["radius"] is not None:
            d = fit["radius"]
            row.update(lower90=float(mean[i] - d), upper90=float(mean[i] + d), interval=fit["interval"])
            if fit["readout"] == "aperture":
                row["lower90"] = max(0.0, row["lower90"])
        output.append(row)
    return output

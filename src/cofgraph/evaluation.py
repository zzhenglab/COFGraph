"""Evaluate a scalar property on unseen precursor pairs."""

import numpy as np

from . import learning


def evaluate(table, target, *, test_size=0.2, group=None, seed=17, **train_options):
    """Return aligned per-row results and row-weighted metrics on a single holdout.

    The split keeps each molecular pair together across nets. A grouping
    column also joins pairs that share a source, including transitive links.
    The test fraction applies to these groups, so row counts can differ.
    A precursor may still occur in different pairs on both sides.

    Only training rows contribute to fitting and to the constant baseline.
    Residuals are prediction minus actual, in the supplied target units.
    Use train separately to calibrate or save a model after evaluation.
    """
    if train_options.pop("calibration", 0) != 0:
        raise ValueError("Use train separately for interval calibration")
    if group == target:
        raise ValueError("Choose a grouping column independent of the target")
    train_ids, test_ids, groups = learning.grouped_split(
        table, test_size, seed, group, evaluation=True
    )
    labels = learning.target_values(table, target, readout=train_options.get("readout"))
    fit = learning.train(table.subset(train_ids), target, group=group, seed=seed, **train_options)
    predictions = learning.predict(
        table.subset(test_ids), fit, device=train_options.get("device", "cpu")
    )
    predicted = np.asarray([row["prediction"] for row in predictions])
    residual = predicted - labels[test_ids]
    training_mean = float(labels[train_ids].mean())
    metrics = dict(
        n_train=len(train_ids),
        n_test=len(test_ids),
        n_train_groups=len(set(groups[train_ids])),
        n_test_groups=len(set(groups[test_ids])),
        split_seed=int(seed),
        training_mean=training_mean,
        mae=float(np.mean(np.abs(residual))),
        rmse=float(np.sqrt(np.mean(residual**2))),
        mean_baseline_mae=float(np.mean(np.abs(training_mean - labels[test_ids]))),
    )
    rows = [
        dict(split="train", actual=float(y), prediction="", residual="", model_notes="")
        for y in labels
    ]
    for i in train_ids:
        rows[i]["model_notes"] = table.recipes[i].notes()
    for i, result, error in zip(test_ids, predictions, residual, strict=True):
        rows[i].update(
            split="test",
            prediction=result["prediction"],
            residual=float(error),
            model_notes=result["model_notes"],
        )
    return rows, metrics

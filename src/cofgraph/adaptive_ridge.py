"""Linear adaptation of graph embeddings at small label budgets."""

import numpy as np


def calibrate(features, target, coverage=0.9):
    """Fit a centered ridge model by generalized cross-validation.

    Returns a linear readout and the empirical absolute deleted-residual
    radius. The encoder remains fixed. For shifted chemistries this radius
    is a diagnostic, with no distribution-free coverage guarantee.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) < 3 or not 0 < coverage < 1:
        raise ValueError("Provide a feature matrix and at least three labels")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Training data must be finite")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    keep = np.flatnonzero(scale > 1.0e-6)
    intercept = y.mean()
    n = len(x)
    z = (x[:, keep] - center[keep]) / scale[keep]
    b = y - intercept
    if len(keep) == 0 or np.ptp(b) < 1.0e-12:
        coef = np.zeros(len(keep))
        lever = np.full(n, 1.0 / n)
        alpha = 0.0
    else:
        # The eigensystem is at most min(number of rows, number of features).
        dual = n <= z.shape[1]
        eigen, vec = np.linalg.eigh(z @ z.T if dual else z.T @ z)
        k = eigen > 1.0e-11 * eigen[-1]
        e = eigen[k]
        root = np.sqrt(e)
        vec = vec[:, k]
        left = vec if dual else (z @ vec) / root
        proj = left.T @ b
        unexplained = max(0.0, b @ b - proj @ proj)
        grid = np.geomspace(1.0e-5, 1.0e3, 25) * z.shape[1]
        weights = e[:, None] / (e[:, None] + grid)
        error = unexplained + (proj**2) @ ((1.0 - weights) ** 2)
        loss = error * n / np.maximum(1.0e-8, n - 1.0 - weights.sum(axis=0)) ** 2
        choice = int(np.argmin(loss))
        alpha = float(grid[choice])
        coef = z.T @ (left @ (proj / (e + alpha))) if dual else vec @ (proj * root / (e + alpha))
        lever = (left**2) @ weights[:, choice] + 1.0 / n
    residual = b - z @ coef
    deleted = residual / np.maximum(1.0 - lever, 1.0e-8)
    rank = min(n, int(np.ceil((n + 1) * coverage)))
    radius = float(np.partition(np.abs(deleted), rank - 1)[rank - 1])
    beta = np.zeros(len(center))
    beta[keep] = coef / scale[keep]
    return dict(
        weights=beta,
        bias=float(intercept - center @ beta),
        alpha=alpha,
        df=float(lever.sum()),
        radius=radius,
        coverage=coverage,
    )


def apply_readout(fit, features):
    """Return the property prediction and empirical lower and upper bounds."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(fit["weights"]) or not np.isfinite(x).all():
        raise ValueError("Features must be finite with the same width as during fitting")
    mu = x @ np.asarray(fit["weights"]) + fit["bias"]
    return mu, mu - fit["radius"], mu + fit["radius"]

"""Run a small offline example with formula-derived labels and bundled encoders."""

import csv
import math
from pathlib import Path

from . import learning
from .data import Table, read_csv
from .outputs import write_csv
from .prediction import screen

TARGET = "nitrogen_wt_pct"
QUERY_IDS = ["demo-61", "demo-63", "demo-66"]
SCREEN_REFERENCE = {
    "pld_A": (28.7284, 26.0769, 41.1276),
    "drawing_edge_A": (20.7683, 20.8224, 27.8983),
    "ch4_uptake_5p8_mmol_g": (1.76767, 3.29623, 2.08088),
}
PREDICTION_REFERENCE = {"prediction": (8.58325, 7.61447, 6.27241)}


def _write_inputs(training, query):
    """Split the teaching subset from examples/make_labels.py into reusable templates."""
    rows = list(read_csv(Path(__file__).with_name("examples") / "demo.csv"))
    for path, labeled in ((training, True), (query, False)):
        fields = [k for k in rows[0] if labeled or k != TARGET]
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(row for row in rows if bool(row[TARGET]) == labeled)


def _verify(path, reference):
    """Check saved predictions against CPU reference outputs, allowing backend roundoff."""
    rows = list(read_csv(path))
    if [row.get("id") for row in rows] != QUERY_IDS:
        raise ValueError(f"Demo check failed for {path.name}. Expected rows {QUERY_IDS}")
    for field, values in reference.items():
        for row, expected in zip(rows, values, strict=True):
            actual = row.get(field, "")
            if not actual or not math.isclose(float(actual), expected, rel_tol=0.002):
                raise ValueError(
                    f"Demo check failed for {row['id']} in {path.name}. "
                    f"Expected {field} near {expected}, got {actual!r}"
                )


def run_demo(output_dir, *, check=False):
    """Screen three designs, fit a frozen readout, then predict from the saved model."""
    directory = Path(output_dir).expanduser()
    try:
        directory.mkdir(parents=True)
    except FileExistsError as exc:
        raise ValueError(f"Output exists. Choose a new demo directory instead of {directory}") from exc

    files = {
        "training": directory / "nitrogen.csv",
        "query": directory / "query.csv",
        "screen": directory / "screen.csv",
        "model": directory / "nitrogen.pt",
        "predictions": directory / "predictions.csv",
    }
    _write_inputs(files["training"], files["query"])
    training = Table.read(files["training"])
    query = Table.read(files["query"])
    screened = screen(query)
    write_csv(files["screen"], query.rows, screened)
    fit = learning.train(training, TARGET)
    learning.save(fit, files["model"])
    predicted = learning.predict(query, learning.load(files["model"]))
    write_csv(files["predictions"], query.rows, predicted)
    if check:
        _verify(files["screen"], SCREEN_REFERENCE)
        _verify(files["predictions"], PREDICTION_REFERENCE)
    return {
        "output_dir": str(directory),
        "files": {key: str(path) for key, path in files.items()},
        "n_train": fit["n_train"],
        "n_query": len(query),
        "target": TARGET,
        "checked": check,
        "id": query.rows[0]["id"],
        "pld_A": screened[0]["pld_A"],
        "prediction": predicted[0]["prediction"],
        "model_notes": screened[0]["model_notes"],
    }

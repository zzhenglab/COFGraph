"""Hold out independent chemical groups and score only unseen rows."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cofgraph import learning
from cofgraph.data import Table
from cofgraph.evaluation import evaluate

TARGET = "nitrogen_wt_pct"


@pytest.fixture(scope="module")
def sample():
    torch.set_num_threads(1)
    path = Path(__file__).resolve().parents[1] / "examples" / "nitrogen.csv"
    return Table.read(path).subset(range(12))


def test_evaluation_scores_only_held_rows(sample):
    rows, metrics = evaluate(sample, TARGET)
    assert [r["actual"] for r in rows] == [float(r[TARGET]) for r in sample.rows]
    assert [r["model_notes"] for r in rows] == [r.notes() for r in sample.recipes]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    assert len(train) == metrics["n_train"] == metrics["n_train_groups"] == 9
    assert len(test) == metrics["n_test"] == metrics["n_test_groups"] == 3
    assert all(r["prediction"] == r["residual"] == "" for r in train)
    errors = np.array([r["prediction"] - r["actual"] for r in test])
    np.testing.assert_allclose([r["residual"] for r in test], errors)
    assert metrics["mae"] == pytest.approx(abs(errors).mean())
    assert metrics["rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    baseline = np.mean([r["actual"] for r in train])
    baseline_error = np.mean([abs(r["actual"] - baseline) for r in test])
    assert metrics["training_mean"] == pytest.approx(baseline)
    assert metrics["mean_baseline_mae"] == pytest.approx(baseline_error)
    json.dumps((rows, metrics), allow_nan=False)


def test_holdout_labels_never_affect_fit(sample):
    rows, original = evaluate(sample, TARGET, seed=23, ensemble=1)
    repeated = Table.from_rows(
        {**src, TARGET: r["actual"] + (100 if r["split"] == "test" else 0)}
        for src, r in zip(sample.rows, rows, strict=True)
    )
    updated, changed = evaluate(repeated, TARGET, seed=23, ensemble=1)
    assert [r["prediction"] for r in rows] == [r["prediction"] for r in updated]
    assert original["training_mean"] == changed["training_mean"]
    assert original["mae"] != changed["mae"]


def test_sources_and_pairs_merge_transitively(sample):
    data = [{**row, "source": str(i // 2)} for i, row in enumerate(sample.rows)]
    data.append({**data[1], "source": data[3]["source"]})
    table = Table.from_rows(data)
    rows, metrics = evaluate(table, TARGET, group="source", test_size=0.4)
    assert metrics["n_train_groups"] == 3
    assert metrics["n_test_groups"] == 2
    assert len({rows[i]["split"] for i in (0, 1, 2, 3, 12)}) == 1
    for i in range(4, 12, 2):
        assert rows[i]["split"] == rows[i + 1]["split"]


def test_one_test_group_is_enough(sample):
    small = sample.subset(range(4))
    _, metrics = evaluate(small, TARGET, mode="scratch", epochs=1, ensemble=1)
    assert metrics["n_test"] == 1
    with pytest.raises(ValueError, match="three training groups"):
        evaluate(small, TARGET, test_size=0.3)


@pytest.mark.parametrize("size", [0, 1, -1, float("nan"), "0.1"])
def test_invalid_test_size(sample, size):
    with pytest.raises(ValueError, match="test size"):
        evaluate(sample, TARGET, test_size=size)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"group": "absent"}, "Missing grouping value"),
        ({"group": TARGET}, "independent"),
        ({"seed": -1}, "split seed"),
        ({"calibration": 0.3}, "calibration"),
        ({"ensemble": 1.5}, "ensemble"),
        ({"batch_size": 0}, "batch size"),
        ({"epochs": 0}, "epochs"),
    ],
)
def test_invalid_settings(sample, options, message):
    with pytest.raises(ValueError, match=message):
        evaluate(sample, TARGET, **options)


def test_invalid_test_label_rejected(sample):
    _, test, _ = learning.grouped_split(sample, 0.2, 17, evaluation=True)
    rows = [dict(row) for row in sample.rows]
    rows[test[0]][TARGET] = "-1"
    with pytest.raises(ValueError, match="non-negative"):
        evaluate(Table.from_rows(rows), TARGET, readout="aperture")


@pytest.mark.parametrize("value", [b"", b"not a model", [], {"format": learning.FORMAT}])
def test_invalid_model(tmp_path, value):
    path = tmp_path / "broken.pt"
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        torch.save(value, path)
    with pytest.raises(ValueError, match="COFGraph scalar property model"):
        learning.load(path)

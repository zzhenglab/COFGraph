"""Check direct inputs, exported roles and property transfer with teaching data."""

from pathlib import Path

import numpy as np
import pytest
import torch

from cofgraph import learning
from cofgraph.data import Table, read_csv
from cofgraph.prediction import embedding, screen

EX = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def queries():
    torch.set_num_threads(1)
    return Table.read(EX / "query.csv"), Table.read(EX / "query_ids.csv", EX / "demo_registry.csv")


@pytest.mark.parametrize("label,width", [("molecular", 128), ("reticular", 128), ("auxiliary", 8)])
def test_id_equivalence(queries, label, width):
    a, b = [embedding(t, readout=label) for t in queries]
    assert a.shape == (9, width)
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, b)


def test_reactant_states(queries):
    t, _ = queries
    # The same amine in different imines has a shared free-molecule state.
    x = embedding(t, readout="molecular")
    y = embedding(t, readout="reticular")
    np.testing.assert_allclose(x[0, 64:], x[2, 64:], atol=1e-6)
    assert np.linalg.norm(y[0, 64:] - y[2, 64:]) > 1e-4


def test_additional_imine_estimates(queries):
    t, ids = queries
    a, b = screen(t), screen(ids)
    assert a == b
    for value in a:
        for key in ("drawing_edge_A", "ch4_uptake_5p8_mmol_g"):
            assert value[key] > 0 and value[key + "_seed_sd"] >= 0
    pair = next(iter(read_csv(EX / "two_nets.csv")))
    rows = screen(Table.from_rows([dict(pair, topology=m) for m in ("kgm", "sql")]), spread=False)
    for k in ("drawing_edge_A", "ch4_uptake_5p8_mmol_g"):
        assert rows[0][k] == "" and rows[1][k] > 0
    assert not any("_seed_sd" in k for k in rows[0])


def test_regression_on_predictions(queries, tmp_path):
    x = Table.read(EX / "nitrogen.csv")
    target = "nitrogen_wt_pct"
    fit = learning.train(x, target, readout="auxiliary", calibration=0.2)
    assert len(fit["members"]) == 3
    path = tmp_path / "example.pt"
    learning.save(fit, path)
    pred = learning.predict(queries[1], learning.load(path))
    assert pred == learning.predict(queries[0], fit)
    assert all(row["lower90"] <= row["prediction"] <= row["upper90"] for row in pred)
    with pytest.raises(ValueError, match="frozen"):
        learning.train(x, target, mode="full", readout="auxiliary")

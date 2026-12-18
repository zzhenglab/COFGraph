"""Check the same offline workflow that runs after a wheel installation."""

import json
from pathlib import Path

import pytest

from cofgraph import demo, learning
from cofgraph.data import Table, read_csv

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_demo_outputs_are_reusable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = demo.run_demo("first run", check=True)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["checked"] is True
    assert result["n_train"] == 12
    assert result["n_query"] == 3
    files = result["files"]
    for name in ("training", "query"):
        path = Path(files[name])
        source = list(read_csv(EXAMPLES / path.name))
        assert all(row in source for row in read_csv(path))
    query = Table.read(files["query"])
    fit = learning.load(files["model"])
    assert fit["mode"] == "frozen"
    assert fit["target"] == "nitrogen_wt_pct"
    assert all(fit["target"] not in row for row in query.rows)
    saved = list(read_csv(files["predictions"]))
    restored = learning.predict(query, fit)
    assert [float(row["prediction"]) for row in saved] == pytest.approx(
        [row["prediction"] for row in restored]
    )
    assert result["id"] == "demo-61"
    assert result["pld_A"] == pytest.approx(28.7284, rel=0.002)
    assert result["prediction"] == pytest.approx(8.58325, rel=0.002)


def test_demo_rejects_existing_directory(tmp_path):
    existing = tmp_path / "query.csv"
    existing.write_text("keep this", encoding="utf-8")
    with pytest.raises(ValueError, match="Output exists"):
        demo.run_demo(tmp_path)
    assert existing.read_text(encoding="utf-8") == "keep this"


def test_demo_check_detects_drift(tmp_path, monkeypatch):
    monkeypatch.setitem(demo.PREDICTION_REFERENCE, "prediction", (8.58325, 7.61447, 42.0))
    with pytest.raises(ValueError, match="demo-66.*prediction"):
        demo.run_demo(tmp_path / "changed", check=True)
    assert demo.run_demo(tmp_path / "unchecked")["checked"] is False

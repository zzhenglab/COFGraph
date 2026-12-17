"""Exercise public entry points with computed nitrogen composition teaching data."""

from pathlib import Path

import numpy as np
import pytest
import torch

from cofgraph import learning
from cofgraph.cli import main
from cofgraph.data import Table, read_csv
from cofgraph.prediction import embedding
from cofgraph.spacing import compare, read_candidates

EX = Path(__file__).resolve().parents[1] / "examples"
LABEL = "nitrogen_wt_pct"


@pytest.fixture(scope="module")
def sample():
    torch.set_num_threads(1)
    return Table.read(EX / "nitrogen.csv")


def test_id_and_explicit(sample):
    ids = Table.read(EX / "by_id.csv", EX / "demo_registry.csv")
    assert sample.recipes == ids.recipes
    np.testing.assert_allclose(embedding(sample), embedding(ids))
    with pytest.raises(ValueError, match="No matching record"):
        Table.from_rows([dict(cofex_id="absent")], EX / "demo_registry.csv")
    first = ids.rows[0]["cofex_id"]
    with pytest.raises(ValueError, match="conflicts"):
        Table.from_rows([dict(cofex_id=first, topology="kgm")], EX / "demo_registry.csv")


@pytest.mark.parametrize("mode", learning.MODES)
def test_roundtrip(mode, sample, tmp_path):
    train = sample.subset(np.arange(12))
    test = sample.subset(np.arange(12, 15))
    fit = learning.train(
        train, LABEL, mode, ensemble=1, epochs=None if mode == "frozen" else 1, batch_size=4
    )
    path = tmp_path / "model.pt"
    original = learning.predict(test, fit)
    learning.save(fit, path)
    restored = learning.predict(test, learning.load(path))
    assert original == restored
    assert len(restored) == 3
    assert np.isfinite([r["prediction"] for r in restored]).all()
    if mode == "frozen":
        assert all(r["interval"] == "empirical_deleted_residual_90" for r in restored)
    with pytest.raises(FileExistsError):
        learning.save(fit, path)


def test_grouped_calibration(sample):
    f = learning.train(sample, LABEL, calibration=0.2)
    assert f["n_cal_groups"] == 9
    assert f["n_groups"] == 36
    assert f["interval"] == "group_conformal_90"
    with pytest.raises(ValueError, match="groups"):
        learning.train(sample, LABEL, calibration=0.1)
    data = [{**r, "batch": str(i // 2)} for i, r in enumerate(sample.rows)]
    data.append({**data[1], "batch": data[3]["batch"]})
    table = Table.from_rows(data)
    tr, hold, g = learning.grouped_split(table, 0.45, 17, "batch")
    assert len(set(g[:4])) == 1
    assert not set(g[tr]) & set(g[hold])


def test_freeze_levels():
    for mode in ["scratch", "head", "partial", "full"]:
        model, _, _ = learning.construct(mode, "spatial", 17, "cpu")
        for name, value in model.encoder.named_parameters():
            frozen = (mode == "head" and not name.startswith(learning.HEADS)) or (
                mode == "partial" and name.startswith("chemistry.")
            )
            assert value.requires_grad != frozen


def test_compatibility(tmp_path):
    table = read_candidates(EX / "two_nets.csv")
    v = compare(table)
    assert [r["compatibility"] for r in v] == ["sql", "kgm", "no_call", "forward_only"]
    assert round(v[-1]["d100_sql_A"], 1) == 19.6
    assert round(v[-1]["d100_kgm_A"], 1) == 34.0
    table.rows[0]["hkl"] = "110"
    with pytest.raises(ValueError, match="hkl"):
        compare(table)
    table.rows[0]["hkl"] = "100"
    table.rows[0]["d_A"] = "nan"
    with pytest.raises(ValueError, match="finite"):
        compare(table)
    path = tmp_path / "result.csv"
    cmd = ["compare", str(EX / "two_nets.csv"), "--out", str(path)]
    assert main(cmd) == 0
    assert main(cmd) == 2
    assert len(list(read_csv(path))) == 4


def test_screen_and_train_cli(sample, tmp_path):
    target = tmp_path / "screen.csv"
    assert main(["screen", str(EX / "query.csv"), "--out", str(target)]) == 0
    assert all(float(r["layer_area_A2_per_vertex"]) > 0 for r in read_csv(target))
    model, pred = tmp_path / "fit.pt", tmp_path / "prediction.csv"
    assert (
        main(
            [
                "train",
                str(EX / "by_id.csv"),
                "--catalog",
                str(EX / "demo_registry.csv"),
                "--target",
                LABEL,
                "--out",
                str(model),
            ]
        )
        == 0
    )
    assert main(["predict", str(EX / "query.csv"), "--model", str(model), "--out", str(pred)]) == 0
    assert [r["property"] for r in read_csv(pred)] == [LABEL] * 9


def test_inspect_reactive_atoms(tmp_path):
    from rdkit import Chem

    out = tmp_path / "review.csv"
    assert main(["inspect", str(EX / "query.csv"), "--out", str(out)]) == 0
    for row in read_csv(out):
        for side, z, count in [("a", 6, 2), ("b", 7, 3)]:
            mol = Chem.MolFromSmiles(row[f"resolved_{side}"])
            ids = list(map(int, row[f"anchor_atoms_{side}"].split()))
            assert len(ids) == count
            assert all(mol.GetAtomWithIdx(i).GetAtomicNum() == z for i in ids)
        assert int(row["joins_per_cell"]) == 6

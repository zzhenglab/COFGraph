"""Public API and command-line contracts on user-style CSV files."""

import csv
import json
import tomllib
from pathlib import Path

import pytest

import cofgraph as cg
from cofgraph.arguments import COMMANDS, parser
from cofgraph.cli import main
from cofgraph.data import read_csv

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
LABEL = "nitrogen_wt_pct"


def invoke(capsys, *args, status=0):
    assert main([*map(str, args), "--json"]) == status
    result = json.loads(capsys.readouterr().out)
    assert result["version"] == cg.__version__
    assert result["ok"] == (status == 0)
    return result


def test_public_names_and_version():
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert cg.__version__ == metadata["project"]["version"]
    assert all(callable(getattr(cg, name)) for name in cg.__all__)
    with pytest.raises(AttributeError):
        getattr(cg, "missing_public_attribute")


def test_help_examples(capsys):
    options = parser()
    for name, (_, example) in COMMANDS.items():
        assert options.parse_args([name, *example.split()]).command == name
        with pytest.raises(SystemExit) as error:
            options.parse_args([name, "--help"])
        assert error.value.code == 0
        assert f"cofgraph {name}" in capsys.readouterr().out


def test_cli_demo_and_defaults(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    demo = invoke(capsys, "demo", "--check")
    assert demo["checked"]
    assert Path(demo["output_dir"]) == Path("outputs/demo")
    data = demo["files"]["query"]
    summary = invoke(capsys, "screen", "-i", data, "--properties", "pld_A", "--no-spread")
    path = Path(summary["output"])
    assert path == Path("outputs/query_screen.csv")
    before = path.read_bytes()
    assert "exists" in invoke(capsys, "screen", data, status=2)["error"]
    assert path.read_bytes() == before
    expected = list(read_csv(demo["files"]["screen"]))
    for row, ref in zip(read_csv(path), expected, strict=True):
        assert row["pld_A"] == ref["pld_A"]
        assert row["model_notes"] == ref["model_notes"]
        assert "pld_A_seed_sd" not in row and "lcd_A" not in row


def test_strict_reports_problem_rows_and_renames(tmp_path, capsys):
    source = tmp_path / "query.csv"
    source.write_text(
        "Registry,Label,Source,Resolution\ndemo-11,1,A,user\ndemo-12,nan,,other\n",
        encoding="utf-8",
    )
    options = ["check", source, "--catalog", EX / "demo_registry.csv", "--id-column", "Registry",
               "--target", "Label", "--group", "Source"]
    report = tmp_path / "review.csv"
    summary = invoke(capsys, *options, "--strict", "-o", report, status=3)
    assert summary["ready"] == summary["unready"] == 1
    assert summary["renamed"] == {"resolution": "cofgraph_resolution"}
    rows = list(read_csv(report))
    assert [r["Resolution"] for r in rows] == ["user", "other"]
    assert [r["cofgraph_resolution"] for r in rows] == ["ready", "unresolved"]
    assert "finite label" in rows[1]["review"] and "grouping" in rows[1]["review"]
    assert invoke(capsys, *options, "-o", tmp_path / "normal.csv")["unready"] == 1


def test_custom_headers_end_to_end(tmp_path, capsys):
    path = tmp_path / "lab inputs.csv"
    table = cg.Table.read(EX / "nitrogen.csv").subset(range(10))
    labels = ["Ref", "A", "B", "Bond", "Net", "Mass %"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(labels)
        writer.writerows(r.values() for r in table.rows)
    fields = ["--smiles-columns", "A", "B", "--linkage-column", "Bond", "--topology-column", "Net"]
    common = ["--data-path", path, *fields, "-t", "Mass %"]
    info = invoke(capsys, "evaluate", *common, "-o", tmp_path / "evaluation.csv")
    assert (info["n_train"], info["n_test"]) == (8, 2)
    assert info["mae"] == pytest.approx(cg.evaluate(table, LABEL)[1]["mae"])
    model = tmp_path / "fit.pt"
    train = invoke(capsys, "train", *common, "--output", model)
    assert train["target"] == "Mass %"
    pred = invoke(capsys, "predict", EX / "query.csv", "--model-path", model, "-o", tmp_path / "p.csv")
    expected = cg.predict(cg.Table.read(EX / "query.csv"), cg.load(model))
    assert pred["rows"] == 9
    for row, actual in zip(read_csv(pred["output"]), expected, strict=True):
        assert float(row["prediction"]) == actual["prediction"]
        assert row["property"] == "Mass %"


def test_output_preserves_overlapping_names(tmp_path):
    path = tmp_path / "nested" / "out.csv"
    names = cg.write_csv(
        path, [{"prediction": "a", "cofgraph_prediction": "b"}], [{"prediction": 2}]
    )
    assert names["prediction"] == "cofgraph_cofgraph_prediction"
    assert list(next(read_csv(path)).values()) == ["a", "b", "2"]
    with pytest.raises(FileExistsError):
        cg.write_csv(path, [{"id": "A"}], [{"prediction": 2}])


def test_selected_estimates_and_errors(tmp_path, capsys):
    table = cg.Table.read(EX / "query.csv")
    selected = cg.screen(table, properties="pld_A")
    assert set(selected[0]) == {"pld_A", "pld_A_seed_sd", "model_notes"}
    assert selected[0]["pld_A"] == pytest.approx(28.7284, rel=0.002)
    out = tmp_path / "bad.csv"
    result = invoke(capsys, "screen", EX / "query.csv", "--properties", "bad", "-o", out, status=2)
    assert "pld_A" in result["error"] and not out.exists()
    with pytest.raises(ValueError, match="readout"):
        cg.embed(table, readout="invalid")
    with pytest.raises(ValueError, match="auxiliary"):
        cg.embed(table, seed=89)
    assert cg.embed(table, readout="auxiliary", seed=89).shape == (9, 8)


def test_label_cannot_define_its_own_groups():
    source = EX / "nitrogen.csv"
    with pytest.raises(ValueError, match="independent"):
        cg.check(source, target=LABEL, group=LABEL)
    with pytest.raises(ValueError, match="independent"):
        cg.train(cg.Table.read(source), LABEL, group=LABEL, calibration=0.2)


def test_mixed_lookup_table_with_absent_cells(tmp_path):
    absent = float("nan")
    original = list(read_csv(EX / "nitrogen.csv"))[:4]
    data = [dict(r, cofex_id=absent, paper=str(i)) for i, r in enumerate(original)]
    data[0].update(smiles_a=absent, smiles_b=absent, cofex_id="demo-11", paper=absent)
    table = cg.Table.from_rows(data, EX / "demo_registry.csv")
    assert table.recipes == cg.Table.from_rows(original).recipes
    assert table.subset(iter([1, 3])).recipes == table.recipes[1::2]
    with pytest.raises(ValueError, match="Missing grouping value"):
        cg.train(table, LABEL, group="paper")
    path = tmp_path / "new" / "run" / "model.pt"
    cg.save(cg.train(table, LABEL), path)
    assert cg.load(path)["target"] == LABEL


@pytest.mark.parametrize("obj", [[], {"format": "cofgraph-cofex-structures-v1"}])
def test_invalid_catalog_has_json_error(capsys, tmp_path, obj):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(obj), encoding="utf-8")
    result = invoke(capsys, "check", EX / "query_ids.csv", "--catalog", path,
                    "-o", tmp_path / "unused.csv", status=2)
    assert "aliases and records" in result["error"]


def test_broken_catalog_reference_is_reported_per_row(tmp_path):
    index = {
        "format": "cofgraph-cofex-structures-v1",
        "aliases": {"DEMO-61": [1], "DEMO-62": [2], "DEMO-63": [3]},
        "records": {
            "1": dict(status="complete", catalogue_catenation="cat0", linkage="imine",
                      reported_net="hcb", smiles=["Nc1cc(N)cc(N)c1", "O=Cc1ccc(C=O)cc1"]),
            "2": {},
        },
    }
    path = tmp_path / "index.json"
    path.write_text(json.dumps(index), encoding="utf-8")
    _, rows = cg.check(EX / "query_ids.csv", path)
    assert rows[0]["resolution"] == "ready"
    assert "incomplete" in rows[1]["review"]
    assert "invalid record" in rows[2]["review"]

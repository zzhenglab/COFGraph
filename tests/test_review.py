from pathlib import Path

import numpy as np
import pytest

from cofgraph.cli import main
from cofgraph.data import Table, read_csv
from cofgraph.review import review
from cofgraph.spacing import compare, read_candidates

EX = Path(__file__).resolve().parents[1] / "examples"


def test_catalog_without_a_net(tmp_path):
    # Synthetic catalog entries, unrelated to any experimental registry.
    r = next(read_csv(EX / "two_nets.csv"))
    cat, query = tmp_path / "cat.csv", tmp_path / "query.csv"
    cat.write_text(
        f"cofex_id,smiles_a,smiles_b,linkage,topology\ndemo-A,{r['smiles_a']},{r['smiles_b']},imine,\n",
        encoding="utf8",
    )
    query.write_text("cofex_id,hkl,d_A\ndemo-A,100,20.0\n", encoding="utf8")
    raw, report = review(query, cat)
    assert report[0]["resolution"] == "needs_topology"
    assert set(report[0]["possible_nets"].split()) == {"sql", "kgm"}
    with pytest.raises(ValueError, match="No reported topology"):
        Table.read(query, cat)
    choice = compare(read_candidates(query, cat))
    assert choice[0]["compatibility"] == "sql"
    assert "no topology on file" in choice[0]["model_notes"]
    assert raw[0]["cofex_id"] == "demo-A"


def test_check_preserves_rows(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text(
        "cofex_id,topology,score\ndemo-11,hcb,3\nabsent,,4\ndemo-12,sql,5\n", encoding="utf8"
    )
    result = tmp_path / "report.csv"
    args = ["check", str(path), "--catalog", str(EX / "demo_registry.csv"), "--out", str(result)]
    assert main(args) == 0
    rows = list(read_csv(result))
    assert [r["score"] for r in rows] == ["3", "4", "5"]
    assert [r["resolution"] for r in rows] == ["ready", "unresolved", "unresolved"]
    assert "conflicts" in rows[2]["review"]
    assert main(args) == 2


def test_shared_and_batched_graphs_agree():
    import torch

    from cofgraph.batches import Graphs
    from cofgraph.prediction import apply_model, pretrained

    torch.set_num_threads(1)
    g = Graphs(Table.read(EX / "nitrogen.csv").recipes)
    assert g.shared is not None
    numbers = apply_model(g, pretrained(17), batch_size=6)
    g.shared = None
    np.testing.assert_allclose(
        numbers, apply_model(g, pretrained(17), batch_size=6), atol=1e-5, rtol=1e-5
    )

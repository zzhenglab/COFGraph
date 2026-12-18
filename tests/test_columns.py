"""Custom spreadsheet headers, row-level validation and indexed spacing inputs."""

import csv
from pathlib import Path

import pytest

from cofgraph.data import Table, read_csv
from cofgraph.review import review
from cofgraph.spacing import compare, read_candidates

EX = Path(__file__).resolve().parents[1] / "examples"
FIELDS = {
    "smiles_a": "Precursor A",
    "smiles_b": "Precursor B",
    "linkage": "Reaction",
    "topology": "Net",
}


def renamed(row, columns):
    return {columns.get(key, key): value for key, value in row.items()}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_mapped_training_data_keeps_headers_and_labels(tmp_path):
    from cofgraph.learning import grouped_split, target_values

    base = Table.read(EX / "nitrogen.csv")
    rows = [renamed(r, {**FIELDS, "nitrogen_wt_pct": "N (%)"}) for r in base.rows[:3]]
    for row, batch in zip(rows, ["A", "A", "B"], strict=True):
        row["Lab batch"] = batch
    path = write_csv(tmp_path / "labels.csv", rows)
    table = Table.read(path, columns=FIELDS)
    assert table.recipes == base.recipes[:3] == Table.from_rows(rows, columns=FIELDS).recipes
    assert table.rows == list(read_csv(path)) == rows
    expected = target_values(base, "nitrogen_wt_pct")[:3]
    assert target_values(table, "N (%)").tolist() == expected.tolist()
    _, _, groups = grouped_split(table, 0, 17, group="Lab batch")
    assert groups[0] == groups[1] != groups[2]


def test_check_preserves_all_training_issues_and_chemistry_warnings(tmp_path):
    row = renamed(next(read_csv(EX / "query.csv")), FIELDS)
    rows = [
        {**row, "Label": x, "Batch": group}
        for x, group in [("0", "A"), ("NaN", ""), ("inf", "B"), ("", "C"), ("abc", "D")]
    ]
    rows[-1]["Net"] = ""
    path = write_csv(tmp_path / "check.csv", rows)
    original, result = review(path, columns=FIELDS, target="Label", group="Batch")
    assert original == rows
    assert [r["resolution"] for r in result] == ["ready"] + ["unresolved"] * 3 + ["needs_topology"]
    assert all("finite label" in r["review"] for r in result[1:])
    assert "Missing grouping value" in result[1]["review"]
    assert "non-equivalent sites" in result[1]["review"]
    assert result[-1]["possible_nets"]
    assert review(path, columns=FIELDS)[1][1]["resolution"] == "ready"


def test_mapped_catalog_and_doi(tmp_path):
    records = list(read_csv(EX / "demo_registry.csv"))[:2]
    for index, record in enumerate(records):
        record.update(cofex_id="demo-A", doi=f"source-{index}")
    catalog = write_csv(tmp_path / "catalog.csv", records)
    rows = [{"Registry": "demo-A", "Paper": "source-1"}]
    path = write_csv(tmp_path / "query.csv", rows)
    columns = {"cofex_id": "Registry", "doi": "Paper"}
    expected = Table.read(EX / "nitrogen.csv").recipes[1:2]
    assert Table.read(path, catalog, columns=columns).recipes == expected
    original, result = review(path, catalog, columns=columns)
    assert original == rows
    assert result[0]["resolution"] == "ready"
    with pytest.raises(ValueError, match="Ambiguous recipe"):
        Table.read(path, catalog, columns={"cofex_id": "Registry"})


def test_spacing_uses_user_headers_after_subsetting(tmp_path):
    columns = {k: v for k, v in FIELDS.items() if k != "topology"}
    columns.update(d_A="d (Å)", hkl="Reflection")
    rows = [renamed(row, columns) for row in read_csv(EX / "two_nets.csv")]
    table = read_candidates(write_csv(tmp_path / "diffraction.csv", rows), columns=columns)
    assert table.rows == rows
    result = compare(table.subset([3, 2, 1, 0]))
    assert [r["compatibility"] for r in result] == ["forward_only", "no_call", "kgm", "sql"]
    table.rows[0]["Reflection"] = "110"
    with pytest.raises(ValueError, match="hkl"):
        compare(table)


@pytest.mark.parametrize(
    "columns, message",
    [
        ({"smiles_a": "precursor a"}, "Missing input column 'precursor a'"),
        ({"smiles_a": "Precursor A", "smiles_b": "Precursor A"}, "more than one field"),
        ({"smile": "Precursor A"}, "Unknown field"),
        ({"linkage": ""}, "non-empty"),
        ({"d_a": "d", "d_A": "d2"}, "Duplicate mapping"),
    ],
)
def test_invalid_column_mapping(columns, message):
    row = renamed(next(read_csv(EX / "query.csv")), FIELDS)
    with pytest.raises(ValueError, match=message):
        Table.from_rows([row], columns=columns)


def test_canonical_and_custom_headers_cannot_silently_collide(tmp_path):
    row = renamed(next(read_csv(EX / "query.csv")), FIELDS)
    row["SMILES A"] = row["Precursor B"]
    path = write_csv(tmp_path / "ambiguous.csv", [row])
    for reader in (Table.read, review, read_candidates):
        with pytest.raises(ValueError, match="Ambiguous columns.*Precursor A.*SMILES A"):
            reader(path, columns=FIELDS)


def test_conflicting_headers_are_named(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text("COFex ID,cofex_id\ndemo-11,demo-12\n", encoding="utf-8")
    with pytest.raises(ValueError, match="COFex ID.*cofex_id.*conflict"):
        Table.read(path)


def test_unicode_headers_remain_distinct(tmp_path):
    columns = {**FIELDS, "smiles_a": "单体甲", "smiles_b": "单体乙"}
    row = next(read_csv(EX / "query.csv"))
    path = write_csv(tmp_path / "unicode.csv", [renamed(row, columns)])
    assert Table.read(path, columns=columns).recipes == Table.from_rows([row]).recipes

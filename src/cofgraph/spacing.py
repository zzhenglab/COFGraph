"""Test the metric compatibility of two proposed layer graphs with a known d spacing."""

import math
from dataclasses import replace

from .data import Table, normalized
from .review import candidates, inputs


def read_candidates(path, catalog=None):
    raw, specs, catalog = inputs(path, catalog)
    for row in specs:
        if row.get("topology"):
            continue
        # For a catalog entry without a net the proposed graphs are hypotheses.
        # A known net, a conflict or missing chemistry must pass regular checks.
        if not row.get("cofex_id") or {"sql", "kgm"}.issubset(candidates(row, catalog)):
            row["topology"] = "sql"
    resolved = Table.from_rows(specs, catalog)
    return Table(raw, resolved.recipes)


def assignment(d, square, kagome):
    """Nearest candidate on a logarithmic scale, with an explicit no-call."""
    if not all(math.isfinite(x) and x > 0 for x in (d, square, kagome)):
        raise ValueError("Each spacing must be positive and finite, in angstrom")
    x, y = (abs(math.log(d) - math.log(p)) for p in (square, kagome))
    return "no_call" if min(x, y) > math.log(1.15) + 1e-12 else ("sql" if x < y else "kgm")


def compare(table, device="cpu"):
    """Compare two forward hypotheses. No unindexed-pattern interpretation."""
    from .prediction import screen

    candidates, obs = [], []
    for i, (raw, recipe) in enumerate(zip(table.rows, table.recipes, strict=True), start=2):
        a, b, net = recipe.build()
        if sorted([a.sites, b.sites]) != [2, 4] or net.layer.net not in {"sql", "kgm"}:
            raise ValueError(f"CSV row {i} needs a 2-connected and a 4-connected unit for sql and kgm")
        row = {normalized(k): v for k, v in raw.items()}
        d = row.get("d_a")
        hkl = str(row.get("hkl", "")).strip().replace(" ", "")
        if d is not None and str(d).strip():
            if hkl not in ("100", "010", "(100)", "(010)"):
                raise ValueError(
                    f"CSV row {i} must identify hkl as (100) or (010) in the primitive layer"
                )
            try:
                d = float(d)
                if not math.isfinite(d) or d <= 0:
                    raise ValueError
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV row {i} needs a positive, finite d_A in angstrom") from exc
        else:
            d = None
            if hkl:
                raise ValueError(f"CSV row {i} gives hkl without d_A")
        obs.append(d)
        candidates.extend(
            replace(recipe, topology=name, assumed_topology=False) for name in ("sql", "kgm")
        )
    pairs = Table([r for row in table.rows for r in (row, row)], candidates)
    values = screen(pairs, device=device, spread=False)
    answer = []
    for i, d in enumerate(obs):
        square = math.sqrt(values[2 * i]["layer_area_A2_per_vertex"])
        kagome = math.sqrt(3 * values[2 * i + 1]["layer_area_A2_per_vertex"] / (2 / math.sqrt(3)))
        if not math.isclose(kagome / square, math.sqrt(3), rel_tol=1e-4):
            raise ValueError("Inconsistent predictions for equivalent local graphs")
        note = candidates[2 * i + 1].notes()
        if table.recipes[i].assumed_topology:
            note += " | no topology on file, testing two hypotheses"
        if candidates[2 * i + 1].linkage != "imine":
            note += " | experimental comparison tested only on imine assignments"
        answer.append(
            dict(
                d100_sql_A=square,
                d100_kgm_A=kagome,
                compatibility=assignment(d, square, kagome) if d is not None else "forward_only",
                model_notes=note,
            )
        )
    return answer

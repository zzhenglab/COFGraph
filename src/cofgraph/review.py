"""Row-wise input review for chemists preparing a training table."""

import math
import os
from pathlib import Path

from .data import Catalog, Table, mapped_rows, read_csv
from .topology import VALENCES


def inputs(path, catalog=None, *, columns=None):
    raw = list(read_csv(path))
    if not raw:
        raise ValueError("No COFs provided")
    specs = list(mapped_rows(raw, columns))
    if any(s.get("cofex_id") for s in specs) and not isinstance(catalog, Catalog):
        selected = catalog or os.environ.get("COFGRAPH_CATALOG")
        if selected:
            catalog = Catalog(Path(selected))
    return raw, specs, catalog


def candidates(row, catalog):
    """Return degree-compatible hypotheses only when the net is unknown."""
    if row.get("topology"):
        return []
    if row.get("cofex_id"):
        if not isinstance(catalog, Catalog):
            return []
        try:
            matches = catalog.matches(row["cofex_id"].upper(), row.get("doi"))
        except ValueError:
            return []
        key = "reported_net" if catalog.native is not None else "topology"
        if any(r.get(key) for r in matches):
            return []
    options = []
    for net in VALENCES:
        try:
            Table.from_rows([{**row, "topology": net}], catalog)
        except ValueError:
            continue
        options.append(net)
    return options


def _training_issues(row, target, group):
    if target is not None:
        try:
            valid = math.isfinite(float(row[target]))
        except (KeyError, ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            yield f"Expected a finite label in column {target!r}"
    if group is not None and not row.get(group):
        yield f"Missing grouping value for {group!r}"


def review(path, catalog=None, *, columns=None, target=None, group=None):
    """Check structures and optional label and group columns without dropping rejected rows."""
    if group is not None and group == target:
        raise ValueError("Choose a grouping column independent of the target")
    raw, specs, catalog = inputs(path, catalog, columns=columns)
    output = []
    for row, spec in zip(raw, specs, strict=True):
        try:
            recipe = Table.from_rows([spec], catalog).recipes[0]
            a, b, _ = recipe.build()
            answer = dict(
                resolution="ready",
                resolved_linkage=recipe.linkage,
                resolved_net=recipe.topology,
                sites_a=a.sites,
                sites_b=b.sites,
                possible_nets="",
                review=recipe.notes(),
            )
        except ValueError as exc:
            options = candidates(spec, catalog)
            answer = dict(
                resolution="needs_topology" if options else "unresolved",
                resolved_linkage="",
                resolved_net="",
                sites_a="",
                sites_b="",
                possible_nets=" ".join(options),
                review="Supply a verified net. Site counts alone do not assign topology."
                if options
                else str(exc).removeprefix("CSV row 2: "),
            )
        issues = list(_training_issues(row, target, group))
        if issues:
            if answer["resolution"] == "ready":
                answer["resolution"] = "unresolved"
            answer["review"] = " | ".join(filter(None, [answer["review"], *issues]))
        output.append(answer)
    return raw, output

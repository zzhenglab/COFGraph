"""Combine input records and model output without replacing user columns."""

import csv
from pathlib import Path

from .data import normalized


def write_csv(path, records, output):
    """Write a new UTF-8 CSV. Return the output field names used after collisions."""
    if not records or len(records) != len(output):
        raise ValueError("Expected one output row per input row and at least one row")
    headers = list(dict.fromkeys(k for record in records for k in record))
    used = {normalized(k) for k in headers}
    aliases = {}
    for key in dict.fromkeys(k for row in output for k in row):
        name = key
        while normalized(name) in used:
            name = "cofgraph_" + name
        aliases[key] = name
        used.add(normalized(name))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers + list(aliases.values()))
        writer.writeheader()
        for source, result in zip(records, output, strict=True):
            writer.writerow({**source, **{aliases[k]: v for k, v in result.items()}})
    return aliases

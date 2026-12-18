"""Read molecular recipes or resolve COFex IDs through a local structure index."""

import csv
import gzip
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

from rdkit import Chem

from .chemistry import ATOMS, canonical, divalent_carbon, linkage, react
from .topology import build_periodic

COLUMN_FIELDS = ("smiles_a", "smiles_b", "linkage", "topology", "cofex_id", "doi", "d_A", "hkl")


def normalized(name):
    return re.sub(r"[\W_]+", "_", name.lower().strip()).strip("_")


def missing(value):
    """Treat blank cells and numeric NaN placeholders as absent in mixed tables."""
    if value is None or isinstance(value, str) and not value.strip():
        return True
    return isinstance(value, Real) and not math.isfinite(value)


def mapped_rows(rows, columns=None):
    """Resolve canonical field names from exact input headers without mutating the table."""
    if columns is not None and not isinstance(columns, Mapping):
        raise ValueError("Map each COFGraph field to its input column name")
    aliases = {}
    for field, header in (columns or {}).items():
        if field not in COLUMN_FIELDS and field != "d_a":
            raise ValueError(f"Unknown field {field!r}. Choose from {', '.join(COLUMN_FIELDS)}")
        if not isinstance(header, str) or not header.strip():
            raise ValueError(f"Supply a non-empty input column name for {field}")
        if header in aliases:
            raise ValueError(f"Input column {header!r} is mapped to more than one field")
        if field.lower() in aliases.values():
            raise ValueError(f"Duplicate mapping for {field!r}")
        aliases[header] = field.lower()

    for number, row in enumerate(rows, 2):
        if not isinstance(row, Mapping) or not all(
            isinstance(name, str) and name.strip() for name in row
        ):
            raise ValueError(f"Row {number} must map non-empty column names to values")
        for header, field in aliases.items():
            if header not in row:
                raise ValueError(
                    f"Missing input column {header!r} for {field} on row {number}. "
                    f"Available columns: {', '.join(row)}"
                )
        resolved = {}
        sources = {}
        for name, value in row.items():
            key = aliases.get(name) or normalized(name)
            if key in sources:
                raise ValueError(f"Ambiguous columns {sources[key]!r} and {name!r} for {key!r}")
            sources[key] = name
            resolved[key] = "" if missing(value) else str(value).strip()
        yield resolved


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        names = [s.strip() for s in next(reader, [])]
        if not names or not all(names):
            raise ValueError("Use a non-empty CSV header with a name for every column")
        headers = {}
        for name in names:
            key = normalized(name)
            if key in headers:
                raise ValueError(f"Use distinct column names. {headers[key]!r} and {name!r} conflict")
            headers[key] = name
        for i, values in enumerate(reader, start=2):
            if not values or not any(v.strip() for v in values):
                continue
            if len(values) != len(names):
                raise ValueError(f"CSV row {i} has {len(values)} fields for {len(names)} columns")
            yield {k: v.strip() for k, v in zip(names, values)}


@dataclass(frozen=True)
class Recipe:
    smiles_a: str
    smiles_b: str
    linkage: str
    topology: str
    assumed_topology: bool = False

    @property
    def pair(self):
        """Constitutional pair for grouping repeated formulations across nets."""
        return tuple(sorted(canonical(x, stereo=False) for x in (self.smiles_a, self.smiles_b)))

    def build(self):
        a, b = react(self.smiles_a, self.smiles_b, self.linkage)
        net = build_periodic(self.topology, a.sites, b.sites)
        return a, b, net

    def inspect(self):
        """Describe the resolved reaction, zero-based anchor indices and periodic graph."""
        a, b, net = self.build()
        features = net.layer.descriptors(a.geometry, b.geometry)
        return dict(
            resolved_a=a.smiles,
            resolved_b=b.smiles,
            resolved_linkage=self.linkage,
            resolved_net=net.layer.net,
            product_a=a.fragment,
            product_b=b.fragment,
            sites_a=a.sites,
            sites_b=b.sites,
            anchor_atoms_a=" ".join(map(str, a.anchors)),
            anchor_atoms_b=" ".join(map(str, b.anchors)),
            joins_per_cell=len(net.edges),
            graph_span=features[0],
            mass_Da_per_vertex=features[1],
            ideal_area_factor=features[2],
            ideal_width_factor=features[3],
            model_notes=self._notes(a, b, net),
        )

    def notes(self):
        """Report applicability and chemical assumptions for this graph."""
        return self._notes(*self.build())

    def _notes(self, a, b, net):
        notes = []
        if a.role == "boronic-acid":
            notes.append("boronate ester linkage outside pretraining")
        if self.linkage == "imine":
            dione = Chem.MolFromSmarts("[#6][CX3](=O)[CX3](=O)[#6]")
            diamine = Chem.MolFromSmarts("[NH2]c:c[NH2]")
            if Chem.MolFromSmiles(a.smiles).HasSubstructMatch(dione) and Chem.MolFromSmiles(
                b.smiles
            ).HasSubstructMatch(diamine):
                notes.append(
                    "check for additional quinoxaline formation before using an imine-only graph"
                )
        if self.assumed_topology:
            notes.append("user-specified topology")
        if net.layer.net not in ("hcb", "sql"):
            notes.append("topology outside pretraining")
        for m in (a, b):
            mol = Chem.MolFromSmiles(m.smiles)
            ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))
            if len({ranks[i] for i in m.anchors}) > 1:
                notes.append("non-equivalent sites averaged")
            if any(divalent_carbon(x) for x in mol.GetAtoms()):
                notes.append("divalent carbon outside pretraining")
            if any(x.GetAtomicNum() not in ATOMS for x in mol.GetAtoms()):
                notes.append("element outside pretraining")
        return " | ".join(dict.fromkeys(notes))


def explicit(row):
    if not all(row.get(k) for k in ("smiles_a", "smiles_b", "linkage", "topology")):
        raise ValueError("Provide cofex_id or smiles_a, smiles_b, linkage and topology")
    a, b = react(row["smiles_a"], row["smiles_b"], row["linkage"])
    net = row["topology"].lower()
    build_periodic(net, a.sites, b.sites)
    return Recipe(a.smiles, b.smiles, linkage(row["linkage"]), net)


class Catalog:
    """Resolve an ID only if it specifies one supported chemical structure."""

    def __init__(self, path):
        self.native = None
        self.records = {}
        path = Path(path).expanduser()
        if path.suffix.lower() == ".csv":
            for raw in read_csv(path):
                r = {normalized(k): v for k, v in raw.items()}
                if not r.get("cofex_id"):
                    raise ValueError("Structure index needs a cofex_id column")
                self.records.setdefault(r["cofex_id"].upper(), []).append(r)
        else:
            opener = gzip.open if path.suffix.lower() == ".gz" else open
            with opener(path, "rt", encoding="utf-8-sig") as f:
                obj = json.load(f)
            if (
                not isinstance(obj, dict)
                or obj.get("format") != "cofgraph-cofex-structures-v1"
                or not isinstance(obj.get("records"), dict)
                or not isinstance(obj.get("aliases"), dict)
            ):
                raise ValueError("Use a structure CSV or a COFGraph index with aliases and records")
            self.native = obj

    def matches(self, code, doi):
        if self.native is None:
            rows = self.records.get(code, [])
        else:
            db = self.native
            ids = db["aliases"].get(code, [])
            if not isinstance(ids, list):
                raise ValueError(f"Invalid COFex index. Expected a list of records for {code}")
            rows = [db["records"].get(str(i)) for i in ids]
            if any(not isinstance(r, dict) for r in rows):
                raise ValueError(f"Invalid COFex index. Missing or invalid record for {code}")
        if doi:
            rows = [r for r in rows if str(r.get("doi") or "").lower() == doi.lower()]
        if not rows:
            raise ValueError(f"No matching record for {code} and the specified source")
        return rows

    def resolve(self, row):
        code = row["cofex_id"].upper()
        alternatives = set()
        for item in self.matches(code, row.get("doi")):
            record = dict(item)
            if self.native is not None:
                if record.get("status") != "complete" or record.get("catalogue_catenation") != "cat0":
                    raise ValueError(f"{code} includes an incomplete, conflicting or catenated record")
                smiles = record.get("smiles")
                if not isinstance(smiles, list) or len(smiles) != 2 or not all(
                    isinstance(s, str) and s.strip() for s in smiles
                ):
                    raise ValueError(f"{code} needs exactly two molecular building units")
                if any(
                    record.get(field) is not None and not isinstance(record[field], str)
                    for field in ("linkage", "reported_net")
                ):
                    raise ValueError(f"Invalid COFex index. Check the linkage and net for {code}")
                record["smiles_a"], record["smiles_b"] = smiles
                record["topology"] = record.get("reported_net") or ""
            assumed = not record.get("topology")
            if assumed and not row.get("topology"):
                raise ValueError(
                    f"No reported topology for {code}. Supply a verified topology for this row"
                )
            for k, convert in (("linkage", linkage), ("topology", str.lower)):
                if row.get(k):
                    if record.get(k) and convert(row[k]) != convert(record[k]):
                        raise ValueError(f"{k} conflicts with {code} in the structure index")
                    record[k] = row[k]
            result = explicit(record)
            alternatives.add(
                Recipe(result.smiles_a, result.smiles_b, result.linkage, result.topology, assumed)
            )
        if len(alternatives) != 1:
            raise ValueError(f"Ambiguous recipe for {code}. Supply a DOI or a synthesis-specific ID")
        return alternatives.pop()


@dataclass
class Table:
    """Original user records and resolved two-component recipes in matching order."""

    rows: list
    recipes: list
    columns: dict[str, str] | None = None

    @classmethod
    def from_rows(cls, rows, catalog=None, *, columns=None):
        """Resolve structures while retaining the original headers, labels and grouping values."""
        rows = list(rows)
        if not rows:
            raise ValueError("No COFs provided")
        recipes = []
        lookup = catalog if isinstance(catalog, Catalog) else None
        for j, r in enumerate(mapped_rows(rows, columns), 2):
            try:
                if not r.get("cofex_id"):
                    result = explicit(r)
                else:
                    if r.get("smiles_a") or r.get("smiles_b"):
                        raise ValueError("Use either a COFex ID or molecular SMILES on a given row")
                    if lookup is None:
                        path = catalog or os.environ.get("COFGRAPH_CATALOG")
                        if not path:
                            raise ValueError(
                                "Specify --catalog or set COFGRAPH_CATALOG to your local structure index"
                            )
                        lookup = Catalog(path)
                    result = lookup.resolve(r)
                recipes.append(result)
            except (ValueError, RuntimeError) as err:
                raise ValueError(f"CSV row {j}: {err}") from err
        return cls(rows, recipes, dict(columns) if columns else None)

    @classmethod
    def read(cls, path, catalog=None, *, columns=None):
        """Read a CSV, optionally mapping COFGraph fields to the table's exact header names."""
        return cls.from_rows(read_csv(path), catalog, columns=columns)

    def __len__(self):
        return len(self.recipes)

    def subset(self, ids):
        """Select rows and corresponding recipes in the requested order."""
        ids = list(ids)
        return Table([self.rows[i] for i in ids], [self.recipes[i] for i in ids], self.columns)

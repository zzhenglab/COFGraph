"""Read molecular recipes or resolve COFex IDs through a local structure index."""

import csv
import gzip
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem

from .chemistry import ATOMS, canonical, divalent_carbon, linkage, react
from .topology import build_periodic


def normalized(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower().strip()).strip("_")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        names = [s.strip() for s in next(reader, [])]
        if not names or not all(names) or len(set(map(normalized, names))) != len(names):
            raise ValueError("Use a non-empty CSV header with distinct column names")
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

    def notes(self):
        a, b, net = self.build()
        notes = []
        if a.role == "boronic-acid":
            notes.append("boronate ester linkage outside pretraining")
        if self.linkage == "imine":
            # This combination can close a quinoxaline in addition to the imines.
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
            if obj.get("format") != "cofgraph-cofex-structures-v1":
                raise ValueError("Use a structure CSV or a COFGraph COFex structure index")
            self.native = obj

    def matches(self, code, doi):
        if self.native is None:
            rows = self.records.get(code, [])
        else:
            db = self.native
            rows = [db["records"][str(i)] for i in db["aliases"].get(code, [])]
        if doi:
            rows = [r for r in rows if r.get("doi", "").lower() == doi.lower()]
        if not rows:
            raise ValueError(f"No matching record for {code} and the specified source")
        return rows

    def resolve(self, row):
        code = row["cofex_id"].upper()
        alternatives = set()
        for item in self.matches(code, row.get("doi")):
            record = dict(item)
            if self.native is not None:
                if record["status"] != "complete" or record["catalogue_catenation"] != "cat0":
                    raise ValueError(f"{code} includes an incomplete, conflicting or catenated record")
                if len(record["smiles"]) != 2:
                    raise ValueError(f"{code} needs exactly two molecular building units")
                record["smiles_a"], record["smiles_b"] = record["smiles"]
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
    rows: list
    recipes: list

    @classmethod
    def from_rows(cls, rows, catalog=None):
        rows = list(rows)
        if not rows:
            raise ValueError("No COFs provided")
        recipes = []
        lookup = catalog if isinstance(catalog, Catalog) else None
        for j, raw in enumerate(rows, 2):
            r = {normalized(k): str(v).strip() if v is not None else "" for k, v in raw.items()}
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
        return cls(rows, recipes)

    @classmethod
    def read(cls, path, catalog=None):
        return cls.from_rows(read_csv(path), catalog)

    def __len__(self):
        return len(self.recipes)

    def subset(self, ids):
        return Table([self.rows[i] for i in ids], [self.recipes[i] for i in ids])

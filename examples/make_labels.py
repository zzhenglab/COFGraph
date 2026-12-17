"""Rebuild the teaching CSVs from the elemental balance of ideal imine formation."""

import csv
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors

AMINES = [
    "Nc1cc(N)cc(N)c1",
    "Nc1nc(N)nc(N)n1",
    "Nc1ccc(-c2cc(-c3ccc(N)cc3)cc(-c3ccc(N)cc3)c2)cc1",
    "Nc1ccc(-c2nc(-c3ccc(N)cc3)nc(-c3ccc(N)cc3)n2)cc1",
    "Nc1ccc(N(c2ccc(N)cc2)c2ccc(N)cc2)cc1",
    "Nc1ccc(-c2cc(-c3ccc(N)cc3)cc(-c3ccc(N)cc3)c2)cc1F",
]
ALDEHYDES = [
    "O=Cc1ccc(C=O)cc1",
    "O=Cc1cc(F)c(C=O)cc1",
    "O=Cc1cc(Cl)c(C=O)cc1",
    "O=Cc1cc(OC)c(C=O)cc1",
    "O=Cc1ccc(-c2ccc(C=O)cc2)cc1",
    "O=Cc1ccc(C#Cc2ccc(C=O)cc2)cc1",
    "O=Cc1ccc(Oc2ccc(C=O)cc2)cc1",
    "O=Cc1ccc(N=Nc2ccc(C=O)cc2)cc1",
    "O=Cc1ccc(-c2cc(-c3ccc(C=O)cc3)nc3ccccc23)cc1",
]


def nitrogen_weight_percent(amine, aldehyde):
    # Two triamines + three dialdehydes give six imines and six water molecules.
    reagents = [(Chem.MolFromSmiles(amine), 2), (Chem.MolFromSmiles(aldehyde), 3)]
    n = sum(k * sum(a.GetAtomicNum() == 7 for a in m.GetAtoms()) for m, k in reagents)
    mass = sum(k * Descriptors.MolWt(m) for m, k in reagents) - 6 * Descriptors.MolWt(
        Chem.MolFromSmiles("O")
    )
    return round(100 * n * Chem.GetPeriodicTable().GetAtomicWeight(7) / mass, 6)


def save(name, rows):
    with Path(__file__).with_name(name).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build():
    formulas, compositions, ids, queries = [], [], [], []
    for i, amine in enumerate(AMINES):
        for j, aldehyde in enumerate(ALDEHYDES):
            key = f"demo-{i + 1}{j + 1}"
            recipe = dict(smiles_a=amine, smiles_b=aldehyde, linkage="imine", topology="hcb")
            formulas.append(dict(cofex_id=key, **recipe))
            if i == len(AMINES) - 1:
                queries.append(dict(cofex_id=key))
                continue
            n = nitrogen_weight_percent(amine, aldehyde)
            compositions.append(dict(id=key, **recipe, nitrogen_wt_pct=n))
            ids.append(dict(cofex_id=key, nitrogen_wt_pct=n))
    save("nitrogen.csv", compositions)
    save("demo_registry.csv", formulas)
    save("by_id.csv", ids)
    save("query_ids.csv", queries)
    save(
        "query.csv",
        [
            dict(id=r["cofex_id"], **{k: v for k, v in r.items() if k != "cofex_id"})
            for r in formulas[-len(queries) :]
        ],
    )


if __name__ == "__main__":
    build()

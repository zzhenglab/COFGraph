"""Explain a terminal fluorine substitution with the two supplied COFGraph models.

Run this file for an example. The atomic values refer to changes in hidden states
after bond message passing. Interpolated states describe the numerical model only.
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from cofgraph.batches import Graphs
from cofgraph.data import Recipe
from cofgraph.layer_model import physical
from cofgraph.prediction import SEEDS, pretrained, restore

LABELS = ("pld_A", "surface_m2_g", "ch4_delivery_mmol_g")
SLOTS = [2, 4, 10]


def substitute(recipe, role, element):
    """Replace every singly bound F on one precursor, keeping its carbon skeleton."""
    if element not in ("Cl", "C") or role not in (0, 1):
        raise ValueError("Choose precursor 0 or 1 in reaction order, and Cl or C (methyl)")
    units = recipe.build()[:2]
    m = Chem.RWMol(Chem.MolFromSmiles(units[role].smiles))
    edits = []
    for atom in m.GetAtoms():
        if atom.GetAtomicNum() == 9:
            if atom.GetDegree() != 1 or atom.GetNeighbors()[0].GetAtomicNum() != 6:
                raise ValueError("Expected terminal C-F")
            edits.append(atom.GetIdx())
            m.ReplaceAtom(atom.GetIdx(), Chem.Atom(element))
    if not edits:
        raise ValueError("Chosen precursor has no C-F")
    Chem.SanitizeMol(m)
    strings = [u.smiles for u in units]
    strings[role] = Chem.MolToSmiles(m)
    new = replace(recipe, smiles_a=strings[0], smiles_b=strings[1])
    target = new.build()[:2]
    other = Chem.MolFromSmiles(target[role].smiles)
    match = other.GetSubstructMatch(m, useChirality=True)
    if len(match) != m.GetNumAtoms() or other.GetNumAtoms() != len(match):
        raise ValueError("Failed to map the heavy atoms")
    if {match[i] for i in units[role].anchors} != set(target[role].anchors):
        raise ValueError("Substitution changes reactive sites")
    return new, edits, match


def endpoints(model, weights, recipe):
    graphs = Graphs([recipe])
    context = graphs.normalize(weights["input_mean"], weights["input_sd"])[0]
    mol, frame = graphs.batch(np.array([0]), context)
    hidden = []
    hook = model.chemistry.atom.register_forward_hook(lambda _, args, out: hidden.append(out))
    try:
        with torch.no_grad():
            raw = model(mol, frame).numpy().astype(float)
    finally:
        hook.remove()
    scale = np.asarray(weights["target_sd"])
    center = np.asarray(weights["target_mean"])
    y = physical(raw * scale + center, graphs.X)[0, SLOTS]
    return mol, frame, graphs.X[0], hidden[0], y


def trace(model, weights, recipe, role=0, element="Cl", points=12):
    """Integrated gradients between matched states, with a two-group ablation check."""
    modified, edits, match = substitute(recipe, role, element)
    mol, frame, x, atom, y0 = endpoints(model, weights, recipe)
    new, alt, x1, other, y1 = endpoints(model, weights, modified)
    if not np.allclose(x[[0, 2, 3]], x1[[0, 2, 3]]):
        raise ValueError("The paths and net must stay fixed")
    order = torch.arange(len(atom))
    which = torch.where(mol["atom_owner"] == role)[0]
    order[which] = which[torch.tensor(match)]
    anchors = new["anchor"].tolist()
    rows = [anchors.index(i) for i in order[mol["anchor"]].tolist()]
    if not torch.equal(new["distance"][rows], mol["distance"]):
        raise ValueError("Reactive distances differ")
    start = (atom, mol["mass"], mol["info"], mol["edit"], frame["context"])
    end = (other[order], new["mass"], new["info"], new["edit"][rows], alt["context"])
    changes = [b - a for a, b in zip(start, end)]
    scale = torch.as_tensor(weights["target_sd"], dtype=torch.float64)
    center = torch.as_tensor(weights["target_mean"], dtype=torch.float64)

    def read(values):
        a, mass, info, edit, context = values
        hook = model.chemistry.atom.register_forward_hook(lambda *args: a)
        try:
            raw = model(dict(mol, mass=mass, info=info, edit=edit), dict(frame, context=context))
        finally:
            hook.remove()
        z = raw[0].double() * scale + center
        ideal = x[3] * x[0] * z[0].exp()
        return torch.stack(((ideal + z[2]).relu(), 1000 * z[4].sinh().relu(), 10 * z[10].sinh()))

    with torch.no_grad():
        np.testing.assert_allclose(read(start).numpy(), y0, rtol=1e-5, atol=3e-5)
        np.testing.assert_allclose(read(end).numpy(), y1, rtol=1e-5, atol=3e-5)
        only_atom = read((end[0], *start[1:])).numpy()
        only_other = read((start[0], *end[1:])).numpy()

    scores = [np.zeros((len(a), len(y0))) for a in start]
    nodes, quadrature = np.polynomial.legendre.leggauss(points)
    for t, w in zip((nodes + 1) / 2, quadrature / 2):
        values = [(a + t * d).requires_grad_() for a, d in zip(start, changes)]
        for i, val in enumerate(read(values)):
            gradients = torch.autograd.grad(val, values, retain_graph=i < len(y0) - 1)
            for score, g, change in zip(scores, gradients, changes):
                score[:, i] += w * (g.double() * change).sum(dim=1).numpy()
    atomic = scores[0][which.numpy()]
    components = np.stack([arr.sum(axis=0) for arr in scores[1:]])
    residual = y1 - y0 - atomic.sum(axis=0) - components.sum(axis=0)
    return dict(
        parent=recipe.build()[role].smiles,
        derivative=modified.build()[role].smiles,
        edits=edits,
        atomic=atomic,
        components=components,
        y0=y0,
        y1=y1,
        only_atom=only_atom,
        only_other=only_other,
        shapley_atom=0.5 * (only_atom - y0 + y1 - only_other),
        residual=residual,
    )


def example(path):
    torch.set_num_threads(1)
    parent = Recipe(
        "O=Cc1cc(F)c(C=O)cc1",
        "Nc1ccc(-c2cc(-c3ccc(N)cc3)cc(-c3ccc(N)cc3)c2)cc1", "imine", "hcb",
    )
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        rows = csv.writer(stream)
        rows.writerow(["seed", "part", "atom_index", "element", *LABELS])
        for seed in SEEDS:
            weights = pretrained(seed)
            model = restore(weights, "cpu")
            result = trace(model, weights, parent)
            print(result["parent"], "to", result["derivative"])
            print("Seed", seed, "largest integration residual", max(abs(result["residual"])))
            for key in ("y0", "y1", "shapley_atom", "residual"):
                rows.writerow([seed, key, "", "", *result[key]])
            for key, item in zip(("mass", "unit", "edits", "context"), result["components"]):
                rows.writerow([seed, key, "", "", *item])
            m = Chem.MolFromSmiles(result["parent"])
            for atom, value in zip(m.GetAtoms(), result["atomic"]):
                rows.writerow([seed, "atom", atom.GetIdx(), atom.GetSymbol(), *value])


if __name__ == "__main__":
    example(sys.argv[1] if len(sys.argv) > 1 else "substitution.csv")

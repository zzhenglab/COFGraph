"""Small, fully specified chemical examples. None is a measured property."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from cofgraph.chemistry import TP, canonical, react
from cofgraph.data import Recipe, Table
from cofgraph.prediction import screen

TRIFORMYL = "O=Cc1cc(C=O)cc(C=O)c1"
DIAMINE = "Nc1ccc(N)cc1"
DIHYDRAZIDE = "NNC(=O)c1ccc(C(=O)NN)cc1"
ACID = "OB(O)c1ccc(B(O)O)cc1"
TRICATECHOL = "Oc1c(O)cc2c(c1)c1cc(O)c(O)cc1c1cc(O)c(O)cc21"


def mass(smiles):
    return Descriptors.MolWt(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize(
    "name,left,right",
    [
        ("imine", TRIFORMYL, DIAMINE),
        ("acylhydrazone", TRIFORMYL, DIHYDRAZIDE),
        ("azine", TRIFORMYL, "NN"),
        ("nitrone", TRIFORMYL, "ONc1ccc(NO)cc1"),
        ("beta-ketoenamine", TP, DIAMINE),
        ("keto-hydrazide", TP, DIHYDRAZIDE),
        ("boronate-ester", ACID, TRICATECHOL),
    ],
)
def test_mass_and_sites(name, left, right):
    a, b = react(right, left, name)
    assert (a.smiles, b.smiles) == (canonical(left), canonical(right))
    assert sorted((a.sites, b.sites)) == [2, 3]
    for unit in (a, b):
        assert np.allclose(unit.paths, unit.paths.T)
        assert np.allclose(np.diag(unit.paths), 0)
        assert unit.graph()["n_sites"] == unit.sites
        assert unit.edits.shape == (len(unit.anchors), 45)
        handles = sum(atom.GetAtomicNum() == 0 for atom in Chem.MolFromSmiles(unit.fragment).GetAtoms())
        assert handles == unit.sites * (2 if name == "boronate-ester" else 1)
    loss = (mass(left) - a.mass) / a.sites + (mass(right) - b.mass) / b.sites
    assert loss == pytest.approx(mass("O") * (2 if name == "boronate-ester" else 1), abs=1e-5)


def test_boronate_orientation():
    # The two oxygens at a catechol represent one connection to its neighbor.
    a, b = react(ACID, TRICATECHOL, "boronate")
    assert len(b.anchors) == 2 * b.sites == 6
    assert a.sites == len(a.anchors) == 2
    specs = [
        dict(smiles_a=x, smiles_b=y, topology="hcb", linkage="boronate")
        for x, y in [(a.smiles, b.smiles), (b.smiles, a.smiles)]
    ]
    table = Table.from_rows(specs)
    assert table.recipes[0] == table.recipes[1]
    left, right = screen(table)
    assert left["pld_A"] == pytest.approx(right["pld_A"], abs=1e-4)
    assert "outside pretraining" in left["model_notes"]
    with pytest.raises(ValueError, match="Overlapping"):
        react(ACID, "Oc1c(O)c(O)ccc1", "boronate-ester")


@pytest.mark.parametrize("smiles", ["*", "[Na+]", "CC.NN", "", "C=C extra"])
def test_single_neutral_molecule(smiles):
    with pytest.raises(ValueError):
        canonical(smiles)


def test_wrong_groups_or_degree():
    with pytest.raises(ValueError, match="assignment"):
        react(TRIFORMYL, "Nc1ccccc1", "imine")
    with pytest.raises(ValueError, match="sites"):
        Recipe(TRIFORMYL, DIAMINE, "imine", "sql").build()


def test_competing_reaction_notice():
    aldehyde = "O=Cc1ccc(C(=O)C(=O)c2ccc(C=O)cc2)cc1"
    tetraamine = "Nc1cc(N)c(N)cc1N"
    assert "quinoxaline" in Recipe(aldehyde, tetraamine, "imine", "sql").notes()

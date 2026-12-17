"""Find reactive atoms and compute the local change in bonding on condensation."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Reactant roles determine edges and bond orders independently of CSV order.
REACTIONS = {
    "imine": ("aldehyde", "amine", 2),
    "acylhydrazone": ("aldehyde", "hydrazide", 2),
    "azine": ("aldehyde", "hydrazine", 2),
    "nitrone": ("aldehyde", "hydroxylamine", 2),
    "beta-ketoenamine": ("tp", "amine", 1),
    "keto-hydrazide": ("tp", "hydrazide", 1),
    "boronate-ester": ("boronic-acid", "catechol", 1),
}
PATTERNS = {
    "boronic-acid": "[BX3;H0;+0](-[OX2;H1;+0])(-[OX2;H1;+0])-[c]",
    "catechol": "[OX2;H1;+0]-[c]:[c]-[OX2;H1;+0]",
    "aldehyde": "[CH1](=[O])-[c]",
    "tp": "[CH1](=[O])-[c]",
    "amine": "[NX3;H2;+0]-[c]",
    "hydrazide": "[NX3;H2;+0]-[NX3;H1]-[CX3](=[OX1])",
    "hydrazine": "[NX3;H2;+0]-[NX3;H2;+0]",
    "hydroxylamine": "[NX3;H1;+0](-[OX2;H1;+0])-[c]",
}
TP = Chem.MolToSmiles(Chem.MolFromSmiles("O=Cc1c(O)c(C=O)c(O)c(C=O)c1O"))
ATOMS = (5, 6, 7, 8, 9, 14, 15, 16, 17, 35)


def linkage(value):
    name = value.strip().lower().replace("_", "-").replace("β", "beta")
    name = {"hydrazone": "acylhydrazone", "acyl-hydrazone": "acylhydrazone"}.get(name, name)
    if name == "boronate":
        name = "boronate-ester"
    if name not in REACTIONS:
        raise ValueError("Choose linkage from " + ", ".join(REACTIONS))
    return name


@lru_cache(maxsize=16384)
def canonical(smiles, stereo=True):
    """Require one complete neutral molecule with no attachment placeholders."""
    if not smiles or any(c.isspace() for c in smiles) or "." in smiles:
        raise ValueError("Supply a single complete precursor SMILES per column")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol):
        raise ValueError(f"Expected a valid, net-neutral molecule: {smiles!r}")
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 or (atom.GetNumRadicalElectrons() and not divalent_carbon(atom)):
            raise ValueError("Unsupported open valence or dummy atom in the precursor")
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=stereo)


def divalent_carbon(atom):
    """A carbon between two ring nitrogens in the N-heterocyclic carbene convention."""
    return (
        atom.GetAtomicNum() == 6
        and atom.GetNumRadicalElectrons() == 2
        and atom.GetDegree() == 2
        and atom.IsInRingSize(5)
        and all(a.GetAtomicNum() == 7 for a in atom.GetNeighbors())
    )


def neighborhood(atom):
    """Identity, charge, H count, aromaticity and heavy-neighbour bond histogram."""
    species = (6, 7, 8, 16)
    bonds = [0] * 15
    for bond in atom.GetBonds():
        z = bond.GetOtherAtom(atom).GetAtomicNum()
        if z <= 1:
            continue
        j = species.index(z) if z in species else len(species)
        order = 2 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble() > 1)
        bonds[3 * j + order] += 1
    return (
        [int(atom.GetAtomicNum() == z) for z in species]
        + [atom.GetFormalCharge(), atom.GetTotalNumHs(), int(atom.GetIsAromatic())]
        + bonds
    )


@lru_cache(maxsize=16384)
def reactive_sites(smiles, role):
    """Return matched groups, always starting with the atom at the future join."""
    if (role == "hydrazine" and smiles != "NN") or (role == "tp" and smiles != TP):
        return ()
    if role == "hydrazine":
        return ((0, 1), (1, 0))
    mol = Chem.MolFromSmiles(smiles)
    hits = mol.GetSubstructMatches(Chem.MolFromSmarts(PATTERNS[role]))
    return tuple(sorted(hits))


def product(molecule, role, groups, order):
    """Use temporary numbered terminal atoms to balance each outgoing valence."""
    rw = Chem.RWMol(molecule)
    remove = []
    if role == "tp":
        # The enamine tautomer contains a quinoid triketone core.
        Chem.Kekulize(rw, clearAromaticFlags=True)
        for bond in rw.GetBonds():
            if bond.IsInRing():
                bond.SetBondType(Chem.BondType.SINGLE)
        for bond in rw.GetBonds():
            if bond.GetBondType() == Chem.BondType.SINGLE and any(
                a.GetAtomicNum() == 8 for a in (bond.GetBeginAtom(), bond.GetEndAtom())
            ):
                bond.SetBondType(Chem.BondType.DOUBLE)
    for n, group in enumerate(groups, 1):
        i = group[0]
        site = rw.GetAtomWithIdx(i)
        if role in ("aldehyde", "tp"):
            remove.append(group[1])
            if role == "tp":
                rw.GetBondBetweenAtoms(i, group[2]).SetBondType(Chem.BondType.DOUBLE)
        else:
            site.SetNoImplicit(True)
            site.SetNumExplicitHs(2 - order)
            if role == "hydroxylamine":
                site.SetFormalCharge(1)
                oxygen = rw.GetAtomWithIdx(group[1])
                oxygen.SetNoImplicit(True)
                oxygen.SetNumExplicitHs(0)
                oxygen.SetFormalCharge(-1)
        marker = Chem.Atom(0)
        marker.SetAtomMapNum(n)
        rw.AddBond(i, rw.AddAtom(marker), Chem.BondType.SINGLE if order == 1 else Chem.BondType.DOUBLE)
    for i in sorted(remove, reverse=True):
        rw.RemoveAtom(i)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


@dataclass(frozen=True)
class Unit:
    smiles: str
    role: str
    order: int
    anchors: tuple
    fragment: str
    mass: float
    paths: np.ndarray
    edits: np.ndarray

    @property
    def sites(self):
        return len(self.paths)

    @property
    def geometry(self):
        d = self.paths[np.triu_indices(self.sites, 1)]
        return dict(sites=self.sites, distance=float(d.mean()), path_sd=float(d.std()), mass=self.mass)

    def graph(self):
        """Keep the original atom and bond graph. Associate the edit with its anchor."""
        mol = Chem.MolFromSmiles(self.smiles)
        atoms, edges, sites = [], [], []
        for a in mol.GetAtoms():
            z = a.GetAtomicNum()
            atoms.append(
                [int(z == e) for e in ATOMS]
                + [
                    z / 35,
                    a.GetDegree() / 4,
                    a.GetTotalNumHs() / 3,
                    int(a.GetIsAromatic()),
                    a.GetFormalCharge(),
                    int(a.GetIdx() in self.anchors),
                ]
            )
        for b in mol.GetBonds():
            bond = [int(b.GetBondTypeAsDouble() == w) for w in (1, 1.5, 2, 3)]
            edges.append([b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond])
        for j, anchor in enumerate(self.anchors):
            site = j // (len(self.anchors) // self.sites)
            d = np.delete(self.paths[site], site)
            sites.append(
                [anchor, (self.edits[j] / 4).tolist(), [d.mean() / 12, d.std() / 4, d.max() / 16]]
            )
        return dict(
            atoms=atoms,
            edges=edges,
            sites=sites,
            n_sites=self.sites,
            info=[math.log(len(atoms)) / 4, self.sites / 4, math.log(self.mass) / 6],
        )


def chelate_unit(smiles, role, groups):
    """Cyclic boronate ester from an arylboronic acid and an ortho-diphenol.

    The two oxygens belong to one reticular site. Each receives its own local
    message. The mean across the pair is invariant to swapping the oxygens.
    """
    mol = Chem.MolFromSmiles(smiles)
    acidic = role == "boronic-acid"
    sites = [(g[0],) if acidic else (g[0], g[-1]) for g in groups]
    anchors = tuple(i for site in sites for i in site)
    if len(set(anchors)) != len(anchors):
        raise ValueError("Overlapping catechols require an explicit reaction assignment")
    if len(sites) not in (2, 3, 4, 6):
        raise ValueError(f"Found {len(sites)} {role} groups, expected 2, 3, 4 or 6")
    rw = Chem.RWMol(mol)
    removed = []
    for j, (group, site) in enumerate(zip(groups, sites)):
        if acidic:
            removed.extend(group[1:3])
        for end in range(2):
            # Two dummy atoms balance the B valence or cap the O pair.
            i = site[0] if acidic else site[end]
            atom = rw.GetAtomWithIdx(i)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            dummy = Chem.Atom(0)
            dummy.SetAtomMapNum(2 * j + end + 1)
            rw.AddBond(i, rw.AddAtom(dummy), Chem.BondType.SINGLE)
    for i in sorted(removed, reverse=True):
        rw.RemoveAtom(i)
    reacted = rw.GetMol()
    Chem.SanitizeMol(reacted)
    after = {
        a.GetAtomMapNum(): a.GetNeighbors()[0] for a in reacted.GetAtoms() if a.GetAtomicNum() == 0
    }
    edits = []
    for j, site in enumerate(sites):
        for offset, i in enumerate(site):
            before = neighborhood(mol.GetAtomWithIdx(i))
            new = neighborhood(after[2 * j + offset + 1])
            edits.append(before + [b - a for a, b in zip(before, new)] + [1])
    distances = Chem.GetDistanceMatrix(mol)
    # Mean distance between anchor sets, without choosing a direction of ligation.
    paths = np.array(
        [
            [0.0 if i == j else distances[np.ix_(a, b)].mean() for j, b in enumerate(sites)]
            for i, a in enumerate(sites)
        ]
    )
    return Unit(
        smiles,
        role,
        1,
        anchors,
        Chem.MolToSmiles(reacted),
        Descriptors.MolWt(reacted),
        paths,
        np.asarray(edits),
    )


@lru_cache(maxsize=8192)
def encode_unit(smiles, role, order):
    smiles = canonical(smiles)
    original = Chem.MolFromSmiles(smiles)
    groups = reactive_sites(smiles, role)
    if role in ("boronic-acid", "catechol"):
        return chelate_unit(smiles, role, groups)
    anchors = tuple(g[0] for g in groups)
    if len(set(anchors)) != len(anchors) or len(anchors) not in (2, 3, 4, 6):
        raise ValueError(f"Expected 2, 3, 4 or 6 unambiguous {role} sites, found {len(anchors)}")
    reacted = product(original, role, groups, order)
    after = {
        a.GetAtomMapNum(): a.GetNeighbors()[0] for a in reacted.GetAtoms() if a.GetAtomicNum() == 0
    }
    edits = []
    for p, i in enumerate(anchors, 1):
        before = neighborhood(original.GetAtomWithIdx(i))
        new = neighborhood(after[p])
        edits.append(before + [u - v for u, v in zip(new, before)] + [order])
    dist = Chem.GetDistanceMatrix(original)[np.ix_(anchors, anchors)]
    return Unit(
        smiles,
        role,
        order,
        anchors,
        Chem.MolToSmiles(reacted),
        Descriptors.MolWt(reacted),
        dist,
        np.asarray(edits),
    )


def react(a, b, family):
    """Identify complementary reactants under the requested condensation."""
    name = linkage(family)
    a, b = canonical(a), canonical(b)
    left, right, order = REACTIONS[name]
    pairs = [
        (x, y)
        for x, y in ((a, b), (b, a))
        if len(reactive_sites(x, left)) >= 2 and len(reactive_sites(y, right)) >= 2
    ]
    if len(pairs) != 1:
        raise ValueError(f"Expected a unique {left} and {right} assignment for {name}")
    x, y = pairs[0]
    return encode_unit(x, left, order), encode_unit(y, right, order)

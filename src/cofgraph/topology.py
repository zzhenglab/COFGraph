"""Two-dimensional periodic net construction with explicit integer translations."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import sqrt

from .layer_model import Layer

# Each row (u, v, i, j) connects vertex u to v in the cell translated by (i, j).
# Vertices are the branching molecules. A ditopic spacer subdivides each edge.
BRANCHES = {
    "hcb": ((0, 1, 0, 0), (0, 1, 1, 0), (0, 1, 0, 1)),
    "sql": ((0, 0, 1, 0), (0, 0, 0, 1)),
    "kgm": ((0, 1, 0, 0), (0, 1, 0, 1), (0, 2, 0, 0), (0, 2, 1, 0), (1, 2, 0, -1), (1, 2, 1, 0)),
    "hxl": ((0, 0, 1, 0), (0, 0, 0, 1), (0, 0, 1, 1)),
    "kgd": ((0, 1, 0, 0), (0, 1, 1, 0), (0, 1, 0, 1), (1, 2, 0, 0), (1, 2, 1, 0), (1, 2, 0, 1)),
    "mtf": (
        (0, 1, 0, 0),
        (0, 2, 0, 0),
        (0, 3, 0, 0),
        (0, 4, 0, 0),
        (1, 5, 0, 0),
        (1, 6, 0, 0),
        (2, 5, 0, 0),
        (2, 6, 1, 0),
        (3, 5, 0, 1),
        (3, 6, 0, 0),
        (4, 5, 0, 1),
        (4, 6, 1, 0),
    ),
    "fes": ((0, 2, 0, 0), (0, 3, 0, 0), (1, 2, 0, 0), (1, 3, 0, 0), (0, 1, 0, 1), (2, 3, 1, 0)),
}
# Area per branching vertex, largest ideal inscribed diameter and largest face.
# mtf uses the same numerical edge-constrained embedding as the supplied weights.
GEOMETRY = {
    "hcb": (3 * sqrt(3) / 4, sqrt(3), 6),
    "sql": (1.0, 1.0, 4),
    "kgm": (2 / sqrt(3), sqrt(3), 6),
    "hxl": (sqrt(3) / 2, 1 / sqrt(3), 3),
    "kgd": (sqrt(3) / 2, sqrt(3) / 2, 4),
    "mtf": (1.1415289713014254, 1.9988375416471515, 8),
    "fes": ((3 + 2 * sqrt(2)) / 4, 1 + sqrt(2), 8),
}
VALENCES = {
    "hcb": {(2, 3), (3, 3)},
    "sql": {(2, 4), (4, 4)},
    "kgm": {(2, 4)},
    "hxl": {(2, 6)},
    "kgd": {(3, 6)},
    "mtf": {(3, 4)},
    "fes": {(2, 3), (3, 3)},
}


@dataclass(frozen=True)
class PeriodicGraph:
    layer: Layer
    species: tuple
    edges: tuple

    def directed(self):
        """Pair every translated chemical join with its exact reverse."""
        for u, v, i, j in self.edges:
            yield u, v, i, j
            yield v, u, -i, -j

    def validate(self):
        counts = Counter(self.species)
        a, b = self.layer.counts
        if counts[0] * b != counts[1] * a:
            raise ValueError("The cell has incompatible stoichiometry")
        degrees = Counter()
        for u, v, _, _ in self.directed():
            if self.species[u] == self.species[v]:
                raise ValueError("A join would couple identical reaction roles")
            degrees[u] += 1
        valence = (self.layer.degree_a, self.layer.degree_b)
        if any(degrees[i] != valence[z] for i, z in enumerate(self.species)):
            raise ValueError("Available sites do not match the periodic graph")

    def orbits(self):
        """Group equal directed joins for a shared, orientation-averaged site state."""
        self.validate()
        return self.layer.template()


@lru_cache(maxsize=48)
def build_periodic(net, degree_a, degree_b):
    """Build the decorated quotient graph without a crystal structure."""
    import math

    net = net.strip().lower()
    if net not in VALENCES:
        raise ValueError("Choose a supported topology: " + ", ".join(VALENCES))
    d = tuple(sorted([degree_a, degree_b]))
    if d not in VALENCES[net]:
        permitted = " or ".join(f"{a}+{b}" for a, b in sorted(VALENCES[net]))
        raise ValueError(f"{net} needs {permitted} sites, received {d[0]}+{d[1]}")
    area, opening, ring = GEOMETRY[net]
    layer = Layer(net, degree_a, degree_b, area, opening, 1 / math.tan(math.pi / ring), ring)
    src = BRANCHES[net]
    n = max(max(u, v) for u, v, _, _ in src) + 1
    if layer.bridge:
        branch = int(degree_a == 2)
        species = (branch,) * n + (1 - branch,) * len(src)
        edges = []
        for k, (u, v, i, j) in enumerate(src, start=n):
            edges.extend([(u, k, 0, 0), (k, v, i, j)])
    elif net in ("sql", "fes"):
        # A primitive translation interchanges the two monomers. Use the two
        # cosets of the sublattice spanned by (1,1) and (1,-1).
        colors = (0,) if net == "sql" else (0, 0, 1, 1)
        species = colors + tuple(1 - c for c in colors)
        edges = []
        for p in (0, 1):
            for u, v, i, j in src:
                q = (p + i + j) % 2
                x = p + i - q
                edges.append((p * n + u, q * n + v, (x + j) // 2, (x - j) // 2))
    else:
        edges = list(src)
        if net == "hcb":
            species = (0, 1)

        else:
            degree = Counter(i for e in edges for i in e[:2])
            species = tuple(int(degree[i] != degree_a) for i in range(n))
    graph = PeriodicGraph(layer, tuple(species), tuple(edges))
    graph.validate()
    return graph

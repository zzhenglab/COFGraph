"""Verify translated bonds, reachability of neighboring cells and face readout."""

from collections import deque
from math import sqrt

import pytest

from cofgraph.spacing import assignment
from cofgraph.topology import VALENCES, build_periodic


def lifted_shells(graph, depth=12):
    edges = list(graph.directed())
    assert len(set(edges)) == 2 * len(graph.edges)
    for u, v, i, j in edges:
        assert (v, u, -i, -j) in edges
        assert graph.species[u] != graph.species[v]
    frontier = deque([(0, 0, 0)])
    distance = {frontier[0]: 0}
    while frontier:
        a, x, y = frontier.popleft()
        if distance[a, x, y] == depth:
            continue
        for u, v, i, j in edges:
            if u != a:
                continue
            new = (v, x + i, y + j)
            if new not in distance:
                distance[new] = distance[a, x, y] + 1
                frontier.append(new)
    return distance


@pytest.mark.parametrize("net", sorted(VALENCES))
def test_primitive_lattice(net):
    for a, b in VALENCES[net]:
        for ka, kb in [(a, b), (b, a)]:
            graph = build_periodic(net, ka, kb)
            distances = lifted_shells(graph)
            assert (0, 1, 0) in distances and (0, 0, 1) in distances
            assert set(u for u, _, _ in distances) == set(range(len(graph.species)))
            assert len(graph.species) * min(ka, kb) <= 2 * len(graph.edges)


def test_same_local_valence_different_view():
    motifs = [build_periodic(name, 2, 4) for name in ("sql", "kgm")]
    areas, openings = [], []
    for graph in motifs:
        x = graph.layer.descriptors(
            dict(sites=2, distance=5.0, path_sd=0.0, mass=100.0),
            dict(sites=4, distance=11.0, path_sd=1.0, mass=320.0),
        )
        areas.append(x[2])
        openings.append(x[3])
    assert areas[1] / areas[0] == pytest.approx(2 / sqrt(3))
    assert openings[1] / openings[0] == pytest.approx(sqrt(3))


def test_decision_boundaries():
    sql, kgm = 20.0, 20.0 * sqrt(3)
    for x, choice in [(sql, "sql"), (kgm, "kgm")]:
        assert assignment(x * 1.15, sql, kgm) == choice
        assert assignment(x / 1.15, sql, kgm) == choice
    assert assignment(sqrt(sql * kgm), sql, kgm) == "no_call"
    assert assignment(2 * kgm, sql, kgm) == "no_call"
    with pytest.raises(ValueError):
        assignment(float("inf"), sql, kgm)

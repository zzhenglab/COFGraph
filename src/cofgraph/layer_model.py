"""Learn effective molecular extension, layer spacing and pore-wall corrections."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TASKS = (
    "reach",
    "spacing",
    "PLD",
    "LCD",
    "surface",
    "void",
    "grid_PLD",
    "grid_LCD",
    "grid_surface",
    "grid_void",
    "methane_delivery",
    "henry_ratio",
)


@dataclass(frozen=True)
class Layer:
    """Two complementary species on a translationally extended layer."""

    net: str
    degree_a: int
    degree_b: int
    area: float
    opening: float
    ring: float
    max_sides: int

    @property
    def counts(self):
        n, m = self.degree_b, self.degree_a
        div = math.gcd(n, m)
        return n // div, m // div

    @property
    def bridge(self):
        return 2 in (self.degree_a, self.degree_b)

    def template(self):
        # Source valence determines the degree of the target orbit of each
        # reversed join. Counts remain per vertex even in a doubled cell.
        first, second = self.degree_a, self.degree_b

        def feat(degree):
            return [0.0, 0.5, 0.5] if degree > 2 else [0.0, 0.0, 1.0]

        return dict(
            counts=list(self.counts),
            nodes=[feat(first), feat(second)],
            directed=[[0, 1, 1, second, 1.0, 1.0, 1.0], [1, 0, 0, first, 1.0, 1.0, 1.0]],
        )

    def descriptors(self, a, b):
        n, m = self.counts
        if a["sites"] != self.degree_a or b["sites"] != self.degree_b:
            raise ValueError("Valence does not match the selected net")
        vertices = (n if self.degree_a > 2 else 0) + (m if self.degree_b > 2 else 0)
        steps = 2 if self.bridge else 1
        L = steps * (1.0 + 0.5 * (a["distance"] + b["distance"]))
        mass = (n * a["mass"] + m * b["mass"]) / vertices
        k = 2 * (n * self.degree_a) / vertices / steps
        regular = math.tan(math.pi / k)
        ref_areal = k * regular / 4.0
        if min(mass, L, self.area, self.opening) <= 0:
            raise ValueError("Nonpositive mass or graph length")
        # The first eight entries have a fixed physical interpretation. Neither
        # layer spacing nor surface area nor atomistic coordinates are inputs.
        return [
            L,
            mass,
            self.area,
            self.opening,
            self.ring,
            regular,
            ref_areal,
            steps,
            self.degree_a,
            self.degree_b,
            a["distance"],
            b["distance"],
            a["path_sd"],
            b["path_sd"],
            n / (n + m),
            n * a["mass"] / (mass * vertices),
        ]


def spec(net, d1, d2, polygons):
    allowed = {
        "hcb": [[2, 3], [3, 3]],
        "sql": [[2, 4], [4, 4]],
        "mtf": [[3, 4]],
        "kgm": [[2, 4]],
        "hxl": [[2, 6]],
        "kgd": [[3, 6]],
        "fes": [[2, 3], [3, 3]],
    }
    if net not in allowed or sorted([d1, d2]) not in allowed[net]:
        raise ValueError(f"Unsupported pairing {d1}+{d2} for {net}")
    g = polygons[net]
    ns = max(z["sides"] for z in g["faces"])
    return Layer(net, d1, d2, g["area"], g["diameter"], 1.0 / math.tan(math.pi / ns), ns)


def molecular_context(a):
    """Shared chemistry inputs. Topology-specific geometry enters only at readout."""
    L, m = a[:, :2].T
    return np.column_stack([np.log(L), np.log(m), 1 / L, np.log(m / (L * L)), a[:, 7:]])


def transform(y, x, form="face"):
    """Factor widths and area in a common effective length. y contains training labels."""
    L, m, area, opening = x[:, :4].T
    A, H, PLD, LCD, ASA, phi, grid_p, grid_l, grid_a, grid_f, deliver, ratio = y.T
    if form == "direct":
        effective = np.sqrt(A)
        diameter = np.zeros_like(L)
    elif form == "face":
        effective = np.sqrt(A / area)
        diameter = opening * effective
    else:
        raise ValueError(form)
    return np.column_stack(
        [
            np.log(effective / L),
            np.log(H),
            PLD - diameter,
            LCD - diameter,
            np.arcsinh(ASA / 1000.0),
            phi,
            grid_p - diameter,
            grid_l - diameter,
            np.arcsinh(grid_a / 1000.0),
            grid_f,
            np.arcsinh(deliver / 10.0),
            np.arcsinh(ratio),
        ]
    )


def physical(z, x, form="face"):
    """Restore physical units using only the model's own predicted length."""
    h = z.astype(float).copy()
    L, m, area, opening, ring, regular, reg_area = x[:, :7].T
    length = L * np.exp(z[:, 0])
    if form == "direct":
        a = length**2
        diameter = np.zeros_like(L)
    else:
        a = length**2 * area
        size = {
            "face": opening,
            "degree": regular,
            "ring": ring,
            "area": regular * np.sqrt(area / reg_area),
        }[form]
        diameter = size * length
    h[:, 0] = a
    h[:, 1] = np.exp(z[:, 1])
    for i in (2, 3, 6, 7):
        h[:, i] = np.maximum(0.0, z[:, i] + diameter)
    for i in (4, 8):
        h[:, i] = np.maximum(0.0, 1000.0 * np.sinh(z[:, i]))
    for i in (5, 9):
        h[:, i] = np.clip(h[:, i], 0.0, 1.0)
    h[:, 10] = 10.0 * np.sinh(z[:, 10])
    h[:, 11] = np.sinh(z[:, 11])
    rho = m / (0.602214076 * h[:, 0] * h[:, 1])
    return np.column_stack((h, rho, h[:, 5] / rho))


OUTPUT = ("area",) + TASKS[1:] + ("density", "pore_volume")

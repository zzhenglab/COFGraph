"""Separate molecular and periodic contributions to an intensive property."""

import torch
from torch import nn
from torch.nn.functional import silu

from .multiscale import MolecularEncoder, ReticularEncoder, collect


def block(dim, width):
    return nn.Sequential(nn.Linear(dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width))


class ChemicalResponse(nn.Module):
    """Combine projected reach, chemical mass and unit abundances.

    A k-connected unit of through-path d contributes k(d+1)/2 graph
    steps across its incident branches. For every join the two extra
    half-steps account for one new bond. This identity yields a reach
    weight, distinct from either unit abundance or a mass fraction.
    """

    def __init__(self, n_context, width=64, mode="exchange", chemical_steps=3, steps=3, targets=5):
        super().__init__()
        if mode not in ("context", "unit", "pooled", "global", "local", "exchange", "noedit", "equal"):
            raise ValueError(mode)
        self.mode = mode
        self.chemistry = MolecularEncoder(width, chemical_steps)
        self.periodic = ReticularEncoder(width, steps)
        self.context = block(n_context, width)
        self.norm = nn.LayerNorm(width)
        self.molecular = block(3 * width, width)
        self.readout = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, targets))
        self.chemical_term = nn.Linear(width, targets, bias=False)
        self.net_term = nn.Linear(width, targets, bias=False)

    def encode(self, mols, frame):
        mode = self.mode
        c = self.context(frame["context"])
        if mode == "unit":
            c = torch.zeros_like(c)
        if mode == "context":
            h = torch.zeros_like(c)
        else:
            site, mol = self.chemistry(mols, True, mode != "noedit")
            z = self.periodic(site, mol, c, frame, "exchange" if mode == "equal" else mode)
            f = silu(self.norm(z))
            owner, u = frame["owner"], frame["unit"]
            weight = frame["weight"]
            amount = weight * mols["mass"][u]
            reach = 0.5 * weight * frame["degree"] * (mols["path"][u] + 1.0)
            abundance = collect(weight * f, owner, len(c))
            if mode == "equal":
                h = self.molecular(torch.cat([abundance] * 3, dim=1))
            else:
                by_mass = collect(amount * f, owner, len(c)) / collect(amount, owner, len(c))
                by_reach = collect(reach * f, owner, len(c)) / collect(reach, owner, len(c))
                h = self.molecular(torch.cat([abundance, by_mass, by_reach], dim=1))
        return torch.cat([h, c, h * c], dim=1)

    def forward(self, mols, frame):
        x = self.encode(mols, frame)
        h, c, _ = x.chunk(3, dim=1)
        return self.chemical_term(h) + self.net_term(c) + self.readout(x)

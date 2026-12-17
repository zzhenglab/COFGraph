"""COFGraph molecular and reticular messages with optional local periodic response."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.functional import silu


def tensor(values, device, integral=False):
    dtype = torch.long if integral else torch.float32
    return torch.as_tensor(values, device=device, dtype=dtype)


def collect(messages, receiver, n):
    return messages.new_zeros((n, messages.shape[-1])).index_add_(0, receiver, messages)


def molecule_tensors(graphs, device):
    """Compile each unique reaction-specific molecular graph exactly once."""
    x, src, dst, bonds, atom_owner = [], [], [], [], []
    anchor, port_owner, edits, distance, info = [], [], [], [], []
    for k, graph in enumerate(graphs):
        offset = len(x)
        x.extend(graph["atoms"])
        atom_owner.extend([k] * len(graph["atoms"]))
        info.append(graph["info"])
        for a, b, f in graph["edges"]:
            src.extend([offset + a, offset + b])
            dst.extend([offset + b, offset + a])
            bonds.extend([f, f])
        for i, edit, span in graph["sites"]:
            anchor.append(offset + i)
            port_owner.append(k)
            edits.append(edit)
            distance.append(span)
    idx = dict(
        src=src,
        dst=dst,
        rev=np.arange(len(src)) ^ 1,
        atom_owner=atom_owner,
        anchor=anchor,
        port_owner=port_owner,
    )
    real = dict(
        x=x,
        bonds=np.asarray(bonds).reshape(-1, 4),
        info=info,
        edit=edits,
        distance=distance,
        n_atoms=np.bincount(atom_owner)[:, None],
        n_anchors=np.bincount(port_owner)[:, None],
        n_sites=np.array([q.get("n_sites", len(q["sites"])) for q in graphs])[:, None],
    )
    return {
        **{k: tensor(np.asarray(v), device, True) for k, v in idx.items()},
        **{k: tensor(np.asarray(v), device) for k, v in real.items()},
    }


class MolecularEncoder(nn.Module):
    """Directed bond states with separate readout at each reactive atom."""

    def __init__(self, width, steps=3):
        super().__init__()
        self.steps = steps
        self.start = nn.Linear(20, width)
        self.transition = nn.Linear(width, width, bias=False)
        self.atom = nn.Linear(16 + width, width)
        self.site = nn.Linear(2 * width + 45 + 3 + 3, width)

    def forward(self, g, include_paths=True, include_edits=True):
        x, src, dst = g["x"], g["src"], g["dst"]
        initial = self.start(torch.cat([x[src], g["bonds"]], dim=1))
        h = silu(initial)
        for _ in range(self.steps):
            messages = collect(h, dst, len(x))[src] - h[g["rev"]]
            h = silu(initial + self.transition(messages))
        atom = silu(self.atom(torch.cat([x, collect(h, dst, len(x))], dim=1)))
        n = len(g["info"])
        pool = collect(atom, g["atom_owner"], n) / g["n_atoms"]
        d = g["distance"] if include_paths else torch.zeros_like(g["distance"])
        edit = g["edit"] if include_edits else torch.zeros_like(g["edit"])
        u = g["port_owner"]
        sites = silu(self.site(torch.cat([atom[g["anchor"]], pool[u], edit, d, g["info"][u]], dim=1)))
        # Average after nonlinear site encoding when an orientation is unspecified.
        # Each catechol contributes two oxygen environments to one reticular site.
        return collect(sites, u, n) / g["n_anchors"], pool


class ReticularEncoder(nn.Module):
    """Directed joins on a periodic cell or an equitable orbit partition."""

    def __init__(self, width, steps=3):
        super().__init__()
        self.steps = steps
        self.node = nn.Linear(3, width, bias=False)
        self.edge = nn.Linear(3, width, bias=False)
        self.condition = nn.Linear(width, width, bias=False)
        self.link = nn.Linear(2 * width + 2, width)
        self.step = nn.Linear(width, width, bias=False)
        self.exchange = nn.Linear(2 * width, width)
        self.update = nn.Linear(width, width, bias=False)
        self.to_node = nn.Linear(width, width, bias=False)

    def forward(self, site, molecular, context, g, mode):
        src, dst, rev = g["src"], g["dst"], g["rev"]
        c = context[g["owner"]]
        site_state = site[g["unit"]]
        geometric = mode in {"local", "exchange", "noedit"}
        if geometric:
            site_state = site_state + self.node(g["node"])
        if mode in {"unit", "pooled", "context"}:
            return site_state
        init = self.link(torch.cat([site_state[src], site_state[dst], g["join"]], 1))
        if geometric:
            init = init + self.edge(g["edge"])
        gated = init * (1 + torch.tanh(self.condition(context))[g["edge_owner"]])
        h = silu(gated)
        for _ in range(self.steps):
            incoming = collect(g["count"] * h, dst, len(site_state))
            # One reversed message is removed, even when several equivalent
            # copies of that directed branch occur at the same vertex.
            forward = incoming[src] - h[rev]
            h = silu(gated + self.step(forward))
        received = collect(g["count"] * h, dst, len(site_state))
        if mode in {"exchange", "noedit"}:
            # Each periodic instance of a molecular unit can receive different
            # framework feedback. The molecular embedding itself remains shared.
            atom_pool = molecular[g["unit"]]
            state = silu(self.exchange(torch.cat([received / g["degree"], atom_pool], dim=1)))
            site_state = site_state + torch.sigmoid(site_state + c) * self.update(state)
            # A second exchange uses both updated attachment environments.
            updated = self.link(torch.cat([site_state[src], site_state[dst], g["join"]], dim=1))
            h = silu(gated + updated + self.step(received[src] - h[rev]))
            received = collect(g["count"] * h, dst, len(site_state))
        return site_state + self.to_node(received)


class MultiscaleGraph(nn.Module):
    """A common encoder for scratch training, fixed embeddings and adaptation."""

    def __init__(self, n_context, targets, mode="exchange", width=48, chemical_steps=3, steps=3):
        super().__init__()
        if mode not in {
            "unit",
            "context",
            "pooled",
            "reticular",
            "global",
            "local",
            "exchange",
            "noedit",
        }:
            raise ValueError(mode)
        self.mode = mode
        self.width = width
        self.chemistry = MolecularEncoder(width, chemical_steps)
        self.periodic = ReticularEncoder(width, steps)
        self.context = nn.Sequential(nn.Linear(n_context, width), nn.SiLU(), nn.Linear(width, width))
        self.readout = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, targets))

    def encode(self, mols, frame):
        c = self.context(frame["context"])
        if self.mode in {"unit", "reticular"}:
            c = torch.zeros_like(c)
        if self.mode == "context":
            p = torch.zeros_like(c)
        else:
            site, mol = self.chemistry(
                mols, self.mode not in {"unit", "reticular"}, self.mode != "noedit"
            )
            h = self.periodic(site, mol, c, frame, self.mode)
            p = collect(frame["weight"] * silu(h + c[frame["owner"]]), frame["owner"], len(c))
        return torch.cat([p, c, p * c], dim=1)

    def forward(self, mols, frame):
        return self.readout(self.encode(mols, frame))

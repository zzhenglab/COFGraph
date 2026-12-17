"""Batches of molecularly decorated net templates with exact branch multiplicities."""

import numpy as np
import torch

from .multiscale import tensor


def packed(start, length):
    """Concatenate disjoint index ranges and label their parent rows."""
    rows = np.repeat(np.arange(len(start)), length)
    end = np.cumsum(length, dtype=np.int64)
    offset = end - length
    local = np.arange(end[-1]) - offset[rows]
    return start[rows] + local, rows, offset


class OrbitBatches:
    def __init__(self, templates, graph_index, unit, unit_ptr, bond_order):
        self.which = np.asarray(graph_index, dtype=np.int64)
        self.sequence = np.asarray(unit, dtype=np.int64)
        self.unit_ptr = np.asarray(unit_ptr, dtype=np.int64)
        self.bond_order = np.asarray(bond_order)
        self.n = np.array([len(t["counts"]) for t in templates])
        self.e = np.array([len(t["directed"]) for t in templates])
        self.voff = self.n.cumsum() - self.n
        self.eoff = self.e.cumsum() - self.e
        if not np.array_equal(self.n[self.which], np.diff(self.unit_ptr)):
            raise ValueError("Framework occupation differs from topology")
        self.node = np.array([q for t in templates for q in t["nodes"]], dtype=np.float32)
        self.weight = np.concatenate([(np.array(t["counts"]) / sum(t["counts"])) for t in templates])
        block = np.array([q for t in templates for q in t["directed"]], dtype=np.float32)
        self.link = block[:, :3].astype(np.int64)
        self.count = block[:, 3:4]
        self.edge = block[:, 4:]
        heads = self.link[:, 1] + np.repeat(self.voff, self.e)
        self.degree = np.bincount(heads, self.count[:, 0])
        if np.any(self.degree < 2):
            raise ValueError("Incomplete periodic degree")

    def batch(self, ids, context, device):
        ids = np.asarray(ids, np.int64)
        t = self.which[ids]
        vertices, owner, offsets = packed(self.voff[t], self.n[t])
        links, member, eoffsets = packed(self.eoff[t], self.e[t])
        unit_offsets = self.unit_ptr[ids] - self.voff[t]
        u = self.sequence[vertices + unit_offsets[owner]]
        src = self.link[links, 0] + offsets[member]
        dst = self.link[links, 1] + offsets[member]
        rev = self.link[links, 2] + eoffsets[member]
        order = self.bond_order[u[src]]
        if not np.array_equal(order, self.bond_order[u[dst]]):
            raise ValueError("Join orders disagree")
        indices = np.vstack([src, dst, rev, member])
        attrs = np.column_stack([order == 1, order == 2, self.edge[links], self.count[links]]).astype(
            np.float32
        )
        node = np.column_stack(
            [self.node[vertices], self.weight[vertices], self.degree[vertices]]
        ).astype(np.float32)
        src, dst, rev, edge_owner = tensor(indices, device, True).unbind(0)
        owner, unit = tensor(np.vstack([owner, u]), device, True).unbind(0)
        edge = tensor(attrs, device)
        v = tensor(node, device)
        return dict(
            unit=unit,
            owner=owner,
            node=v[:, :3],
            weight=v[:, 3:4],
            degree=v[:, 4:],
            src=src,
            dst=dst,
            rev=rev,
            edge_owner=edge_owner,
            join=edge[:, :2],
            edge=edge[:, 2:5],
            count=edge[:, 5:],
            context=tensor(context[ids], device),
        )


def check_frame(frame, mol):
    src, dst, rev = frame["src"], frame["dst"], frame["rev"]
    owner, u = frame["owner"], frame["unit"]
    if not (
        torch.equal(rev[rev], torch.arange(len(rev), device=rev.device))
        and torch.equal(dst, src[rev])
        and torch.equal(owner[src], frame["edge_owner"])
        and torch.equal(owner[dst], frame["edge_owner"])
    ):
        raise ValueError("Invalid reverse edges or disconnected batch")
    total = (
        frame["weight"].new_zeros(len(frame["context"])).index_add_(0, owner, frame["weight"].flatten())
    )
    if not torch.allclose(total, torch.ones_like(total)):
        raise ValueError("Unnormalized composition")
    if not torch.equal(frame["degree"], mol["n_sites"][u]):
        raise ValueError("Degree differs from available molecular sites")
    weight = frame["weight"][dst] * frame["count"]
    if not torch.allclose(weight[rev], weight):
        raise ValueError("Edge counts disagree in reverse direction")

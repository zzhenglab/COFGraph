"""Assemble atom and periodic graph tensors for arbitrary sets of recipes."""

import numpy as np

from .layer_model import molecular_context
from .multiscale import molecule_tensors, tensor
from .orbit_batch import OrbitBatches, check_frame


class Graphs:
    """Cache each distinct reactant once, then batch its occurrences by framework."""

    def __init__(self, recipes, device="cpu"):
        self.device = device
        units, pairs, templates, kinds, descriptors = [], [], [], [], []
        mol_ids, net_ids = {}, {}
        for recipe in recipes:
            a, b, graph = recipe.build()
            indices = []
            for u in (a, b):
                k = (u.smiles, u.role, u.order)
                if k not in mol_ids:
                    mol_ids[k] = len(units)
                    units.append(u)
                indices.append(mol_ids[k])
            if graph.layer not in net_ids:
                net_ids[graph.layer] = len(templates)
                templates.append(graph.orbits())
            kinds.append(net_ids[graph.layer])
            pairs.append(indices)
            descriptors.append(graph.layer.descriptors(a.geometry, b.geometry))
        if not pairs:
            raise ValueError("Provide at least one two-component COF")
        self.units = units
        self.molecules = [unit.graph() for unit in units]
        self.pairs = np.asarray(pairs)
        self.X = np.asarray(descriptors)
        self.context = molecular_context(self.X)
        self.graph = OrbitBatches(
            templates,
            kinds,
            self.pairs.ravel(),
            2 * np.arange(len(pairs) + 1),
            [u.order for u in units],
        )
        # The common small-data path reuses its tensors between minibatches.
        self.shared = None
        if sum(len(v["atoms"]) for v in self.molecules) < 45000:
            self.shared = self.tensors(range(len(units)))
            check_frame(self.graph.batch(np.arange(len(pairs)), self.context, device), self.shared)

    def tensors(self, indices):
        result = molecule_tensors([self.molecules[i] for i in indices], self.device)
        for key, field in (("mass", "mass"), ("path", "distance")):
            vals = [[self.units[i].geometry[field]] for i in indices]
            result[key] = tensor(vals, self.device)
        return result

    def batch(self, ids, context):
        frame = self.graph.batch(ids, context, self.device)
        if self.shared is not None:
            return self.shared, frame
        indices, local = np.unique(self.pairs[ids].ravel(), return_inverse=True)
        frame["unit"] = tensor(local.reshape(-1), self.device, integral=True)
        mols = self.tensors(indices)
        check_frame(frame, mols)
        return mols, frame

    def normalize(self, mean=None, sd=None):
        if mean is None:
            mean = self.context.mean(axis=0)
            sd = self.context.std(axis=0)
            sd[sd < 1e-7] = 1.0
        c = ((self.context - mean) / sd).clip(-6.0, 6.0).astype("f")
        return c, np.asarray(mean).tolist(), np.asarray(sd).tolist()

    def spatial(self):
        """Additional covariates for a general scalar versus the aperture-specific offset."""
        length, mass, area, opening, ring = self.X[:, :5].T
        return np.log(
            np.column_stack(
                (area, opening, ring, length * opening, length**2 * area, mass / (length**2 * area))
            )
        )

    def offset(self, readout):
        if readout == "aperture":
            return self.X[:, 0] * self.X[:, 3]
        return np.zeros(len(self.X))

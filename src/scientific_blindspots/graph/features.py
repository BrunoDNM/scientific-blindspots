"""Create model features using only a historical graph and its work text."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from scientific_blindspots.embeddings.text import semantic_features

GRAPH = ["preferential_attachment", "common_neighbors", "adamic_adar", "resource_allocation",
         "degree_min", "degree_max", "strength_min", "strength_max"]
SEMANTIC = ["semantic_cosine"]
TEMPORAL = [
    "activity_min", "activity_max", "recent_activity_min", "recent_activity_max",
    "growth_min", "growth_max", "recent_degree_min", "recent_degree_max",
    "recent_degree_growth_min", "recent_degree_growth_max", "bridge_velocity",
]
FEATURE_NAMES = GRAPH + SEMANTIC + TEMPORAL


@dataclass
class Features:
    pairs: np.ndarray
    values: np.ndarray
    nodes: np.ndarray
    adjacency: sparse.csr_matrix
    weighted: sparse.csr_matrix

    def select(self, names):
        return self.values[:, [FEATURE_NAMES.index(name) for name in names]]


def pair_lookup(matrix, a, b):
    return np.asarray(matrix[a, b]).ravel()


def bridge_strength(adjacency, a, b):
    logged = adjacency.copy()
    logged.data = np.log1p(logged.data)
    strength = np.asarray(logged.sum(axis=1)).ravel()
    inverse = np.divide(1, strength, out=np.zeros_like(strength), where=strength > 0)
    return pair_lookup(logged @ sparse.diags(inverse) @ logged, a, b)


def cutoff_features(snapshot):
    a, b = snapshot.pairs[["a", "b"]].to_numpy().T
    weighted = snapshot.adjacency
    binary = weighted.copy()
    binary.data.fill(1)
    degree = np.diff(binary.indptr)
    strength = np.asarray(weighted.sum(axis=1)).ravel()
    aa = np.divide(1, np.log(np.maximum(degree, 2)), where=degree > 1, out=np.zeros(len(degree)))
    ra = 1 / np.maximum(degree, 1)
    graph = [
        degree[a] * degree[b],
        pair_lookup(binary @ binary, a, b),
        pair_lookup(binary @ sparse.diags(aa) @ binary, a, b),
        pair_lookup(binary @ sparse.diags(ra) @ binary, a, b),
    ]

    def endpoints(node_values):
        return [np.minimum(node_values[a], node_values[b]), np.maximum(node_values[a], node_values[b])]

    graph += endpoints(degree) + endpoints(strength)
    semantic = semantic_features(snapshot, a, b)
    recent_degree = np.diff(snapshot.recent.indptr)
    previous_degree = np.diff(snapshot.previous.indptr)
    recent_works = snapshot.topics.recent_works.to_numpy()
    prior_works = snapshot.topics.previous_works.to_numpy()
    temporal = (
        endpoints(np.log1p(snapshot.topics.works.to_numpy()))
        + endpoints(np.log1p(recent_works))
        + endpoints(np.log1p(recent_works) - np.log1p(prior_works))
        + endpoints(np.log1p(recent_degree))
        + endpoints(np.log1p(recent_degree) - np.log1p(previous_degree))
    )
    velocity = bridge_strength(snapshot.recent, a, b) - bridge_strength(snapshot.previous, a, b)
    temporal.append(velocity)
    nodes = np.column_stack([np.log1p(degree), np.log1p(strength), np.ones(len(degree))])
    mean_adj = sparse.diags(1 / np.maximum(degree, 1).astype(np.float32)) @ binary
    return Features(
        np.column_stack([a, b]),
        np.column_stack(graph + [semantic] + temporal).astype(np.float32),
        nodes.astype(np.float32),
        mean_adj.tocsr(),
        weighted,
    )

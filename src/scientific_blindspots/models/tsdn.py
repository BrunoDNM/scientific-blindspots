"""Mean-neighbor graph model with a shared, order-invariant link decoder."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from scientific_blindspots.graph.features import GRAPH, SEMANTIC, TEMPORAL

ABLATIONS = {
    "graph_only": GRAPH,
    "semantic_only": SEMANTIC,
    "temporal_only": TEMPORAL,
    "graph_semantic": GRAPH + SEMANTIC,
    "graph_temporal": GRAPH + TEMPORAL,
    "semantic_temporal": SEMANTIC + TEMPORAL,
    "tsdn": GRAPH + SEMANTIC + TEMPORAL,
    "tsdn_no_bridge": GRAPH + SEMANTIC + TEMPORAL[:-1],
}


@dataclass
class GraphTensors:
    nodes: torch.Tensor
    adjacency: torch.Tensor
    pairs: torch.Tensor
    pair_values: torch.Tensor


def tensors(features, row_ids, scaler, names):
    adjacency = features.adjacency.tocoo()
    return GraphTensors(
        torch.from_numpy(features.nodes),
        torch.sparse_coo_tensor(
            np.vstack([adjacency.row, adjacency.col]), adjacency.data, adjacency.shape, check_invariants=True
        ).coalesce(),
        torch.from_numpy(features.pairs[row_ids]),
        torch.from_numpy(scaler.transform(features.select(names)[row_ids])),
    )


class LinkModel(nn.Module):
    def __init__(self, pair_width, graph, hidden=24):
        super().__init__()
        self.encoder = nn.Linear(6, hidden) if graph else None
        self.decoder = nn.Sequential(
            nn.Linear(pair_width + (2 * hidden if graph else 0), hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def encode(self, data):
        if self.encoder is None:
            return None
        neighbors = torch.sparse.mm(data.adjacency, data.nodes)
        return F.relu(self.encoder(torch.cat([data.nodes, neighbors], dim=1)))

    def decode(self, data, embeddings, rows):
        raw = data.pair_values[rows]
        if embeddings is not None:
            a, b = data.pairs[rows].T
            left, right = embeddings[a], embeddings[b]
            raw = torch.cat([raw, left * right, torch.abs(left - right)], dim=1)
        return self.decoder(raw).squeeze(1)


class TSDN:
    def __init__(self, names, seed, epochs):
        self.names = names
        self.epochs = epochs
        self.seed = seed
        torch.manual_seed(seed)
        self.scaler = StandardScaler()
        self.model = LinkModel(len(names), "common_neighbors" in names)

    def fit(self, records):
        self.scaler.fit(np.concatenate([features.select(self.names)[rows] for features, rows, _ in records]))
        training = [
            (tensors(features, rows, self.scaler, self.names), torch.from_numpy(labels.astype(np.float32)))
            for features, rows, labels in records if len(rows)
        ]
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.007, weight_decay=0.001)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for i in rng.permutation(len(training)):
                data, labels = training[i]
                for rows in np.array_split(rng.permutation(len(labels)), (len(labels) + 2047) // 2048):
                    optimizer.zero_grad()
                    representations = self.model.encode(data)
                    logits = self.model.decode(data, representations, rows)
                    loss = F.binary_cross_entropy_with_logits(logits, labels[rows])
                    loss.backward()
                    optimizer.step()
        return self

    @torch.inference_mode()
    def predict(self, features):
        rows = np.arange(len(features.pairs))
        data = tensors(features, rows, self.scaler, self.names)
        representations = self.model.encode(data)
        predictions = [
            self.model.decode(data, representations, slice(start, start + 8192)).numpy()
            for start in range(0, len(rows), 8192)
        ]
        return np.concatenate(predictions)

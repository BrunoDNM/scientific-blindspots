"""Classical link predictors, supervised tabular models and a Node2Vec baseline."""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


def direct_scores(features, seed):
    names = ("preferential_attachment", "common_neighbors", "adamic_adar",
             "resource_allocation", "semantic_cosine")
    scores = {name: features.select([name]).ravel() for name in names}
    scores["random"] = np.random.default_rng(seed).random(len(features.pairs))
    return {name: np.asarray(values) for name, values in scores.items()}


def supervised_models(seed):
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, random_state=seed)),
        "random_forest": RandomForestClassifier(
            random_state=seed, n_estimators=120, min_samples_leaf=4, max_features=0.8, n_jobs=1,
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            random_state=seed, max_iter=110, max_leaf_nodes=15, min_samples_leaf=14, early_stopping=False,
        ),
    }


def biased_walk_contexts(adjacency, seed, walks_per_node=8, length=12, window=3, p=1.0, q=2.0):
    """Generate directed skip-gram contexts using the Node2Vec transition rule."""
    graph = adjacency.tocsr()
    neighbors = [graph.indices[graph.indptr[i]:graph.indptr[i + 1]] for i in range(graph.shape[0])]
    neighbor_sets = [set(row) for row in neighbors]
    distributions = {}
    rng = np.random.default_rng(seed)
    for _ in range(walks_per_node):
        for start in rng.permutation(graph.shape[0]):
            if not len(neighbors[start]):
                continue
            walk = [start, rng.choice(neighbors[start])]
            while len(walk) < length:
                previous, current = walk[-2:]
                key = previous, current
                if key not in distributions:
                    weights = np.array([
                        1 / p if node == previous else 1 if node in neighbor_sets[previous] else 1 / q
                        for node in neighbors[current]
                    ])
                    distributions[key] = np.cumsum(weights / weights.sum())
                index = np.searchsorted(distributions[key], rng.random())
                walk.append(neighbors[current][min(index, len(neighbors[current]) - 1)])
            for center, node in enumerate(walk):
                for k in range(max(0, center - window), min(len(walk), center + window + 1)):
                    if k != center:
                        yield node, walk[k]


def node2vec(adjacency, seed, dimension=24):
    """Fit second-order walks with negative-sampling skip-gram on one cutoff."""
    torch.manual_seed(seed)
    n = adjacency.shape[0]
    contexts = np.array(list(biased_walk_contexts(adjacency, seed)), dtype=np.int64)
    if contexts.size == 0:
        return np.zeros((n, dimension), dtype=np.float32)
    centers, neighbors = torch.as_tensor(contexts).T
    degree = np.diff(adjacency.indptr)
    distribution = torch.tensor(degree**0.75, dtype=torch.float32)
    source = nn.Embedding(n, dimension)
    target = nn.Embedding(n, dimension)
    nn.init.normal_(source.weight, std=0.1)
    nn.init.zeros_(target.weight)
    optimizer = torch.optim.Adam([source.weight, target.weight], lr=0.015)
    for _ in range(4):
        for indices in torch.randperm(len(centers)).split(2048):
            vector = source(centers[indices])
            context = target(neighbors[indices])
            negative_ids = torch.multinomial(distribution, len(indices) * 5, replacement=True)
            negatives = target(negative_ids.reshape(len(indices), 5))
            loss = -(
                F.logsigmoid((vector * context).sum(-1))
                + F.logsigmoid(-torch.einsum("bd,bkd->bk", vector, negatives)).sum(-1)
            ).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    result = F.normalize(source.weight.detach(), dim=1).numpy()
    result[degree == 0] = 0
    return result


def embedding_pair_features(embeddings, pairs):
    """Use rotation-invariant features across independently fitted yearly spaces."""
    a, b = pairs.T
    return np.einsum("ij,ij->i", embeddings[a], embeddings[b])[:, None]

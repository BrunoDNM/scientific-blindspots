"""Ranking metrics and paired uncertainty on overlapping topic pairs."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    auc,
    precision_recall_curve,
    roc_auc_score,
)
from scipy.stats import rankdata


def rank_order(scores, left, right):
    # Lexical tie-break is fixed before outcomes are attached.
    return np.lexsort((right, left, -scores))


def ranking_metrics(labels, scores, order, budgets):
    labels = np.asarray(labels, dtype=np.int8)
    total = int(labels.sum())
    size = len(labels)
    result = {
        "candidates": size,
        "positives": total,
        "prevalence": total / size if size else None,
        "average_precision": float(average_precision_score(labels, scores)) if total else None,
    }
    if total:
        precision, recall, _ = precision_recall_curve(labels, scores)
        result["pr_auc"] = float(auc(recall, precision))
    else:
        result["pr_auc"] = None
    result["roc_auc"] = float(roc_auc_score(labels, scores)) if 0 < total < size else None
    result["reciprocal_rank"] = 1 / (np.flatnonzero(labels[order])[0] + 1) if total else None
    for budget in budgets:
        selected = min(budget, size)
        hits = int(labels[order[:selected]].sum())
        suffix = str(budget)
        result[f"precision_at_{suffix}"] = hits / selected if selected else None
        result[f"recall_at_{suffix}"] = hits / total if total else None
        result[f"lift_at_{suffix}"] = (hits / selected) / result["prevalence"] if total else None
    return result


def sample_negatives(labels, ratio, seed):
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    chosen = rng.choice(negatives, min(len(negatives), len(positives) * ratio), replace=False)
    return np.sort(np.r_[positives, chosen])


def aggregate_scores(runs):
    """Aggregate unordered score scales via mean fractional rank."""
    if len(runs) == 1:
        return np.asarray(runs[0])
    return np.mean([rankdata(values, method="average") / len(values) for values in runs], axis=0)


def bootstrap_comparisons(frame, scores, comparisons, budget, draws, seed):
    """Multiply endpoint exchangeable weights to preserve shared-node dependence.

    The same draws feed all methods. AP groups score ties, and precision uses the
    deterministic rank with a weighted inspection budget.
    """
    y = frame.label.to_numpy()
    a, b = frame[["a", "b"]].to_numpy().T
    nodes = int(max(a.max(), b.max())) + 1
    rng = np.random.default_rng(seed)
    ranked = {}
    for method in dict.fromkeys(name for pair in comparisons for name in pair):
        order = rank_order(scores[method], frame.left.to_numpy(), frame.right.to_numpy())
        sorted_scores = scores[method][order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
        ranked[method] = order, starts

    replicates = {pair: [] for pair in comparisons}
    for _ in range(draws):
        multiplicities = rng.multinomial(nodes, np.full(nodes, 1 / nodes))
        weights = multiplicities[a] * multiplicities[b]
        total = int(weights @ y)
        if not total:
            continue
        methods = {}
        for method, (order, starts) in ranked.items():
            sorted_weights = weights[order]
            weighted_labels = sorted_weights * y[order]
            grouped_weights = np.add.reduceat(sorted_weights, starts).cumsum()
            group_hits = np.add.reduceat(weighted_labels, starts)
            precision = np.divide(
                group_hits.cumsum(), grouped_weights, out=np.zeros(len(starts)), where=grouped_weights > 0
            )
            ap = float(precision @ group_hits / total)
            k = min(budget, int(sorted_weights.sum()))
            portion = np.minimum(np.maximum(k - (sorted_weights.cumsum() - sorted_weights), 0), sorted_weights)
            methods[method] = np.array([ap, float(portion @ y[order] / k)])
        for pair in comparisons:
            model, reference = pair
            replicates[pair].append([*methods[model], *methods[reference], *(methods[model] - methods[reference])])

    rows = []
    for (model, reference), values in replicates.items():
        if not values:
            continue
        bounds = np.quantile(values, [0.025, 0.975], axis=0)
        for i, (quantity, metric) in enumerate(
            (name, metric) for name in ("model", "reference", "difference")
            for metric in ("average_precision", f"precision_at_{budget}")
        ):
            rows.append({
                "model": model, "reference": reference, "quantity": quantity,
                "metric": metric, "low": bounds[0, i], "high": bounds[1, i], "draws": len(values),
            })
    return rows

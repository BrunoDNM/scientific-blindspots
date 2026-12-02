import numpy as np
import pandas as pd
import pytest

from scientific_blindspots.baselines.ranking import biased_walk_contexts, node2vec
from scientific_blindspots.evaluation.metrics import bootstrap_comparisons, rank_order, ranking_metrics, sample_negatives
from scientific_blindspots.graph.temporal import adjacency_matrix


def test_ranking_respects_ties_and_budget():
    labels = np.array([0, 1, 1])
    scores = np.array([0.8, 0.8, 0.2])
    order = rank_order(scores, np.array(["B", "A", "C"]), np.array(["D", "D", "D"]))
    result = ranking_metrics(labels, scores, order, [1, 50])
    assert list(order) == [1, 0, 2]
    assert result["average_precision"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert result["precision_at_1"] == 1
    assert result["recall_at_1"] == 0.5
    assert result["precision_at_50"] == pytest.approx(2 / 3)


def test_negative_control_is_reproducible_and_preserves_every_positive():
    labels = np.zeros(100)
    labels[[20, 30]] = 1
    first = sample_negatives(labels, 10, 32)
    assert len(first) == 22
    assert sum(labels[first]) == 2
    np.testing.assert_array_equal(first, sample_negatives(labels, 10, 32))


def test_paired_intervals_are_zero_for_identical_scores():
    frame = pd.DataFrame({
        "a": [0, 0, 1, 1], "b": [1, 2, 2, 3], "left": ["A", "A", "B", "B"],
        "right": ["B", "C", "C", "D"], "label": [0, 1, 0, 1],
    })
    scores = np.array([0.1, 0.5, 0.2, 0.8])
    intervals = bootstrap_comparisons(frame, {"x": scores, "y": scores}, [("x", "y")], 2, 60, 33)
    differences = [row for row in intervals if row["quantity"] == "difference"]
    assert len(differences) == 2
    assert all(row["low"] == row["high"] == 0 for row in differences)


def test_node2vec_walks_and_isolates():
    events = pd.DataFrame({"left": ["A", "B"], "right": ["B", "C"]})
    adjacency = adjacency_matrix(events, {"A": 0, "B": 1, "C": 2, "D": 3})
    walk_contexts = set(biased_walk_contexts(adjacency, seed=31, window=1))
    assert walk_contexts == {(0, 1), (1, 0), (1, 2), (2, 1)}
    vectors = node2vec(adjacency, 31, 3)
    assert vectors.shape == (4, 3)
    np.testing.assert_allclose(np.linalg.norm(vectors[:3], axis=1), 1)
    assert not vectors[3].any()

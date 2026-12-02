import numpy as np
import pandas as pd
import pytest

from scientific_blindspots.experiments.run import Benchmark
from scientific_blindspots.graph.features import bridge_strength, cutoff_features
from scientific_blindspots.graph.temporal import TemporalCorpus


@pytest.fixture
def corpus_tables():
    # AB is historical, AC emerges at the boundary, CD is a future cold-start pair.
    entries = [
        ("W1", 2017, ["A", "B"]),
        ("W2", 2018, ["A"]),
        ("W3", 2018, ["C"]),
        ("W4", 2019, ["B", "C"]),
        ("W5", 2020, ["A", "C"]),
        ("W6", 2021, ["C", "D"]),
    ]
    works, assignments = [], []
    for work, year, topics in entries:
        works.append(dict(work_id=work, year=year, title="experimental network model", abstract=""))
        for topic in topics:
            assignments.append(dict(
                work_id=work, topic_id=topic, topic=topic, field_id=topic,
                field=topic, subfield_id=topic, subfield=topic, score=0.4,
            ))
    return pd.DataFrame(works), pd.DataFrame(assignments)


def test_horizon_boundary_and_cold_start(corpus_tables):
    corpus = TemporalCorpus(*corpus_tables, score=0.1)
    snapshot = corpus.snapshot(2019, window=2, minimum_works=1)
    assert list(snapshot.pairs[["left", "right"]].itertuples(index=False, name=None)) == [("A", "C")]
    labeled = corpus.labels(snapshot, 1)
    assert labeled.first_year.tolist() == [2020]
    assert labeled.label.tolist() == [1]
    assert labeled.horizon_works.tolist() == [1]
    assert corpus.candidate_coverage(snapshot, 2, labeled)["coverage"] == 0.5
    earlier = corpus.snapshot(2018, window=2, minimum_works=1)
    rows = corpus.labels(earlier, 1).set_index(["left", "right"])
    assert rows.at[("A", "C"), "label"] == 0
    assert rows.at[("B", "C"), "label"] == 1


def test_adding_future_records_cannot_change_features(corpus_tables):
    works, assignments = corpus_tables
    historical = works.loc[works.year.le(2019)]
    poisoned_works = works.copy()
    poisoned_works.loc[poisoned_works.year.gt(2019), "abstract"] = "future science funding award tokens"
    poisoned_assignments = assignments.copy()
    poisoned_assignments.loc[poisoned_assignments.work_id.eq("W6"), "field"] = "future reclassification"
    first = TemporalCorpus(historical, assignments, 0.1).snapshot(2019, 2, 1)
    second = TemporalCorpus(poisoned_works, poisoned_assignments, 0.1).snapshot(2019, 2, 1)
    pd.testing.assert_frame_equal(first.pairs, second.pairs)
    pd.testing.assert_frame_equal(first.topics, second.topics)
    np.testing.assert_allclose(cutoff_features(first).values, cutoff_features(second).values)
    assert len(second.history) == 4
    assert second.adjacency.nnz == 4


def test_score_threshold_and_bridge_growth(corpus_tables):
    works, assignments = corpus_tables
    assignments.loc[assignments.work_id.eq("W6") & assignments.topic_id.eq("D"), "score"] = 0.04
    corpus = TemporalCorpus(works, assignments, 0.1)
    assert ("C", "D") not in corpus.first.index
    snapshot = corpus.snapshot(2019, 3, 1)
    i, j = snapshot.pairs[["a", "b"]].to_numpy().T
    assert bridge_strength(snapshot.recent, i, j)[0] > bridge_strength(snapshot.previous, i, j)[0]


def test_training_labels_mature_at_forecast_cutoff(corpus_tables):
    config = {"window": 2, "topic_minimum_works": 1, "train_first_cutoff": 2018, "negative_ratio": 2}
    benchmark = Benchmark(*corpus_tables, config, threshold=0.1)
    _, _, _, audit = benchmark.evaluate(2019, 1, [31], {"random"})
    assert audit["training_origins"] == [2018]
    assert audit["latest_training_label_year"] == 2019
    assert audit["latest_feature_publication_year"] == 2019
    with pytest.raises(ValueError, match="No mature positive"):
        benchmark.evaluate(2019, 2, [31], {"random"})

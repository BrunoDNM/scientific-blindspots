"""Build cumulative and time-window topic graphs from dated annotations."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class Snapshot:
    cutoff: int
    topics: pd.DataFrame
    history: pd.DataFrame
    history_assignments: pd.DataFrame
    adjacency: sparse.csr_matrix
    recent: sparse.csr_matrix
    previous: sparse.csr_matrix
    pairs: pd.DataFrame


class TemporalCorpus:
    def __init__(self, works, assignments, score):
        self.works = works
        accepted = assignments.loc[assignments.score.ge(score)].merge(
            works[["work_id", "year"]], on="work_id", validate="many_to_one"
        )
        self.assignments = accepted
        events = []
        for (_, year), group in accepted.groupby(["work_id", "year"], sort=False):
            events.extend((year, a, b) for a, b in combinations(sorted(group.topic_id), 2))
        self.events = pd.DataFrame(events, columns=["year", "left", "right"])
        self.first = self.events.groupby(["left", "right"])["year"].min()

    def snapshot(self, cutoff, window, minimum_works):
        history = self.works.loc[self.works.year.le(cutoff)]
        assignments = self.assignments.loc[self.assignments.year.le(cutoff)]
        counts = assignments.groupby("topic_id").size()
        mapping_columns = ["topic_id", "topic", "field_id", "field", "subfield_id", "subfield"]
        topic_map = assignments[mapping_columns].drop_duplicates()
        if topic_map.topic_id.duplicated().any():
            raise ValueError("Conflicting OpenAlex topic definitions in historical records")
        topics = (
            topic_map.set_index("topic_id")
            .join(counts.rename("works"))
            .loc[lambda frame: frame.works.ge(minimum_works)]
            .sort_index()
        )
        if len(topics) < 2:
            raise ValueError(f"Fewer than two eligible topics at cutoff {cutoff}")
        recent_counts = assignments.loc[assignments.year.gt(cutoff - window)].groupby("topic_id").size()
        prior_mask = assignments.year.between(cutoff - 2 * window + 1, cutoff - window)
        previous_counts = assignments.loc[prior_mask].groupby("topic_id").size()
        topics["recent_works"] = recent_counts.reindex(topics.index, fill_value=0)
        topics["previous_works"] = previous_counts.reindex(topics.index, fill_value=0)
        historical_edges = self.events.loc[self.events.year.le(cutoff)]
        eligible_edges = historical_edges.loc[
            historical_edges.left.isin(topics.index) & historical_edges.right.isin(topics.index)
        ]
        index = {topic_id: i for i, topic_id in enumerate(topics.index)}
        adjacency = adjacency_matrix(eligible_edges, index)
        recent = adjacency_matrix(eligible_edges.loc[eligible_edges.year.gt(cutoff - window)], index)
        previous = adjacency_matrix(
            eligible_edges.loc[eligible_edges.year.between(cutoff - 2 * window + 1, cutoff - window)],
            index,
        )
        a, b = np.triu_indices(len(topics), k=1)
        absent = np.asarray(adjacency[a, b]).ravel() == 0
        a, b = a[absent], b[absent]
        ids = topics.index.to_numpy()
        fields = topics.field_id.to_numpy()
        work_counts = topics.works.to_numpy()
        lower_quartile = topics.works.quantile(0.25)
        upper_quartile = topics.works.quantile(0.75)
        pairs = pd.DataFrame({
            "a": a,
            "b": b,
            "left": ids[a],
            "right": ids[b],
            "cross_field": fields[a] != fields[b],
            "underrepresented": np.minimum(work_counts[a], work_counts[b]) <= lower_quartile,
            "frequent": np.minimum(work_counts[a], work_counts[b]) >= upper_quartile,
        })
        return Snapshot(cutoff, topics, history, assignments, adjacency, recent, previous, pairs)

    def labels(self, snapshot, horizon):
        pairs = snapshot.pairs.copy()
        index = pd.MultiIndex.from_frame(pairs[["left", "right"]])
        events = self.first.reindex(index).to_numpy()
        if np.any(events <= snapshot.cutoff):
            raise AssertionError("Historical edge leaked into candidate universe")
        observed = (events > snapshot.cutoff) & (events <= snapshot.cutoff + horizon)
        pairs["label"] = observed.astype("int8")
        pairs["first_year"] = pd.array(np.where(observed, events, np.nan), dtype="Int64")
        future_events = self.events.loc[self.events.year.between(snapshot.cutoff + 1, snapshot.cutoff + horizon)]
        pair_counts = future_events.groupby(["left", "right"]).size().reindex(index, fill_value=0)
        pairs["horizon_works"] = pair_counts.to_numpy()
        return pairs

    def candidate_coverage(self, snapshot, horizon, labels):
        first = self.first[self.first.between(snapshot.cutoff + 1, snapshot.cutoff + horizon)]
        captured = int(labels.label.sum())
        return {
            "all_first_events": len(first),
            "eligible_first_events": captured,
            "coverage": captured / len(first) if len(first) else None,
        }


def adjacency_matrix(events, index):
    a = events.left.map(index).to_numpy(dtype=int)
    b = events.right.map(index).to_numpy(dtype=int)
    rows, cols = np.r_[a, b], np.r_[b, a]
    weights = np.ones(len(rows), dtype=np.float32)
    return sparse.coo_matrix((weights, (rows, cols)), shape=(len(index), len(index))).tocsr()

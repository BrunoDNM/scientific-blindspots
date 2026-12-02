"""Fit topic text representations separately at each publication cutoff."""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def semantic_features(snapshot, a, b):
    text = (snapshot.history.title + " " + snapshot.history.abstract).tolist()
    docs = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=12_000, sublinear_tf=True, dtype=np.float32
    ).fit_transform(text)
    documents = {work: i for i, work in enumerate(snapshot.history.work_id)}
    topics = {topic: i for i, topic in enumerate(snapshot.topics.index)}
    assignments = snapshot.history_assignments.loc[snapshot.history_assignments.topic_id.isin(topics)]
    aggregation = sparse.csr_matrix(
        (
            assignments.score.to_numpy(dtype=np.float32),
            (assignments.topic_id.map(topics), assignments.work_id.map(documents)),
        ),
        shape=(len(topics), len(documents)),
    )
    centroids = normalize(aggregation @ docs)
    result = np.empty(len(a), dtype=np.float32)
    for start in range(0, len(a), 4096):
        chunk = slice(start, start + 4096)
        result[chunk] = np.asarray(centroids[a[chunk]].multiply(centroids[b[chunk]]).sum(axis=1)).ravel()
    return result

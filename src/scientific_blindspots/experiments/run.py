"""Run chronological validation, held-out ranking, ablations and robustness checks."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scientific_blindspots.baselines.ranking import (
    direct_scores,
    embedding_pair_features,
    node2vec,
    supervised_models,
)
from scientific_blindspots.evaluation.metrics import (
    aggregate_scores,
    bootstrap_comparisons,
    rank_order,
    ranking_metrics,
    sample_negatives,
)
from scientific_blindspots.graph.features import cutoff_features
from scientific_blindspots.graph.temporal import TemporalCorpus
from scientific_blindspots.ingestion.openalex import write_json
from scientific_blindspots.models.tsdn import ABLATIONS, TSDN

BASELINES = {
    "random", "preferential_attachment", "common_neighbors", "adamic_adar",
    "resource_allocation", "node2vec", "semantic_cosine", "logistic",
    "random_forest", "gradient_boosting",
}


class Benchmark:
    def __init__(self, works, assignments, config, threshold):
        self.corpus = TemporalCorpus(works, assignments, threshold)
        self.config = config
        self.snapshots = {}
        self.features = {}
        self.embeddings = {}

    def at(self, cutoff):
        if cutoff not in self.snapshots:
            snapshot = self.corpus.snapshot(cutoff, self.config["window"], self.config["topic_minimum_works"])
            self.snapshots[cutoff] = snapshot
            self.features[cutoff] = cutoff_features(snapshot)
        return self.snapshots[cutoff], self.features[cutoff]

    def vectors(self, cutoff, seed):
        key = cutoff, seed
        features = self.at(cutoff)[1]
        if key not in self.embeddings:
            self.embeddings[key] = node2vec(features.weighted, seed)
        return embedding_pair_features(self.embeddings[key], features.pairs)

    def evaluate(self, cutoff, horizon, seeds, methods, target=None):
        target = self if target is None else target
        snapshot, target_features = target.at(cutoff)
        labels = target.corpus.labels(snapshot, horizon)
        training = []
        for origin in range(self.config["train_first_cutoff"], cutoff - horizon + 1):
            origin_snapshot, features = self.at(origin)
            outcome = self.corpus.labels(origin_snapshot, horizon).label.to_numpy()
            if outcome.any():
                training.append((origin, features, outcome))
        if not training:
            raise ValueError(f"No mature positive training labels before cutoff={cutoff}, horizon={horizon}.")

        seed_scores = []
        for seed in seeds:
            selected = []
            for origin, features, y in training:
                rows = sample_negatives(y, self.config["negative_ratio"], seed + origin)
                selected.append((origin, features, rows, y[rows]))
            scores = {name: values for name, values in direct_scores(target_features, seed).items() if name in methods}
            if "node2vec" in methods:
                x = np.concatenate([self.vectors(origin, seed)[rows] for origin, _, rows, _ in selected])
                y = np.concatenate([labels for _, _, _, labels in selected])
                classifier = LogisticRegression(max_iter=250, random_state=seed)
                scores["node2vec"] = classifier.fit(x, y).decision_function(target.vectors(cutoff, seed))
            tabular = {name: model for name, model in supervised_models(seed).items() if name in methods}
            if tabular:
                x = np.concatenate([features.values[rows] for _, features, rows, _ in selected])
                y = np.concatenate([labels for _, _, _, labels in selected])
                for name, model in tabular.items():
                    scores[name] = model.fit(x, y).predict_proba(target_features.values)[:, 1]
            for name, feature_names in ABLATIONS.items():
                if name in methods:
                    model = TSDN(feature_names, seed, self.config["epochs"])
                    records = [(features, rows, y) for _, features, rows, y in selected]
                    scores[name] = model.fit(records).predict(target_features)
            if any(not np.isfinite(values).all() for values in scores.values()):
                raise AssertionError("Encountered a non-finite prediction score")
            seed_scores.append((seed, scores))
        ensemble = {
            name: aggregate_scores([scores[name] for _, scores in seed_scores])
            for name in sorted(methods)
        }
        audit = {
            "cutoff": cutoff,
            "horizon": horizon,
            "training_origins": [origin for origin, _, _ in training],
            "latest_training_label_year": max(origin for origin, _, _ in training) + horizon,
            "latest_feature_publication_year": int(snapshot.history.year.max()),
            "latest_feature_assignment_year": int(snapshot.history_assignments.year.max()),
            "eligible_topics": len(snapshot.topics),
            "historical_edges": int(snapshot.adjacency.nnz // 2),
            **target.corpus.candidate_coverage(snapshot, horizon, labels),
        }
        if max(audit[key] for key in ("latest_training_label_year", "latest_feature_publication_year",
                                     "latest_feature_assignment_year")) > cutoff:
            raise AssertionError("Publication cutoff or training label maturity violated")
        return labels, ensemble, seed_scores, audit


def subsets(labels):
    return {
        "all": np.ones(len(labels), dtype=bool),
        "cross_field": labels.cross_field.to_numpy(),
        "within_field": ~labels.cross_field.to_numpy(),
        "underrepresented_cross_field": (labels.cross_field & labels.underrepresented).to_numpy(),
        "frequent_cross_field": (labels.cross_field & labels.frequent).to_numpy(),
    }


def metric_rows(labels, scores, seed, experiment, scenario, cutoff, horizon, config):
    rows = []
    y = labels.label.to_numpy()
    left, right = labels.left.to_numpy(), labels.right.to_numpy()
    for segment, mask in subsets(labels).items():
        full = np.flatnonzero(mask)
        sampled = sample_negatives(y[full], config["controlled_negative_ratio"], 943 + cutoff)
        schemes = {"full": full, "controlled": full[sampled]}
        for universe, indices in schemes.items():
            for name, values in scores.items():
                x = values[indices]
                order = rank_order(x, left[indices], right[indices])
                rows.append({
                    "experiment": experiment, "scenario": scenario, "cutoff": cutoff, "horizon": horizon,
                    "segment": segment, "universe": universe, "method": name, "seed": str(seed),
                    **ranking_metrics(y[indices], x, order, config["budgets"]),
                })
    return rows


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def corpus_tables(data, provenance):
    for file, expected in provenance["files"].items():
        if file_sha256(data / file) != expected:
            raise ValueError(f"Processed file checksum does not match provenance: {file}")
    with duckdb.connect() as db:
        works = db.read_parquet(str(data / "works.parquet")).order("year, work_id").df()
        assignments = db.read_parquet(str(data / "assignments.parquet")).order("work_id, topic_id").df()
    if len(works) != provenance["works"] or works.work_id.duplicated().any():
        raise ValueError("Processed works disagree with provenance")
    return works, assignments


def write_context(benchmark, cutoff, assignments, output):
    snapshot, _ = benchmark.at(cutoff)
    works = benchmark.corpus.works
    covered = works.assign(
        has_title=works.title.ne(""), has_abstract=works.abstract.ne(""),
        has_references=works.reference_count_recorded.gt(0),
        has_topics=works.work_id.isin(assignments.work_id),
        has_qualified_topic=works.work_id.isin(benchmark.corpus.assignments.work_id),
    )
    coverage = covered.groupby(["year", "source_id"], as_index=False).agg(
        works=("work_id", "size"), titles=("has_title", "sum"), abstracts=("has_abstract", "sum"),
        records_with_references=("has_references", "sum"), topics=("has_topics", "sum"),
        qualified_topics=("has_qualified_topic", "sum"),
    )
    coverage.to_csv(output / "coverage.csv", index=False)
    first_edges = benchmark.corpus.first.rename("first_year").reset_index()
    growth = first_edges.groupby("first_year").size().reindex(
        range(int(works.year.min()), int(works.year.max()) + 1), fill_value=0,
    ).rename("new_edges").to_frame()
    growth["cumulative_edges"] = growth.new_edges.cumsum()
    growth.to_csv(output / "growth.csv")
    snapshot.topics.to_csv(output / "topics.csv")
    index = snapshot.topics.index.to_numpy()
    matrix = snapshot.adjacency.tocoo()
    upper = matrix.row < matrix.col
    pd.DataFrame({
        "left": index[matrix.row[upper]], "right": index[matrix.col[upper]], "works": matrix.data[upper].astype(int)
    }).to_csv(output / "network_edges.csv", index=False)
    evidence = snapshot.history_assignments.loc[snapshot.history_assignments.topic_id.isin(snapshot.topics.index)]
    evidence = evidence.merge(snapshot.history[["work_id", "title", "date", "source_id"]], on="work_id")
    evidence.sort_values(["topic_id", "year", "score", "work_id"], ascending=[True, False, False, True], inplace=True)
    evidence.to_parquet(output / "historical_evidence.parquet", index=False, compression="zstd")


def run_experiment(config, data, output):
    output.mkdir(parents=True, exist_ok=True)
    config_experiment = config["experiment"]
    provenance = json.loads((data / "provenance.json").read_text())
    required_years = list(range(config["data"]["start_year"], config["data"]["end_year"] + 1))
    if (
        [row["year"] for row in provenance["strata"]] != required_years
        or provenance["panel"] != config["data"]["sources"]
    ):
        raise ValueError("Data coverage does not match the configured years and journal panel")
    works, assignments = corpus_tables(data, provenance)
    methods = BASELINES | set(ABLATIONS)
    seeds = config_experiment["seeds"]
    primary_horizon = config_experiment["primary_horizon"]
    primary_protocol = config["protocol"][str(primary_horizon)]
    primary_budget = config_experiment["primary_budget"]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    metric_table, audits = [], []

    def evaluate(benchmark, cutoff, horizon, experiment, scenario="journal_panel",
                 use_seeds=seeds, use_methods=methods, target=None):
        if cutoff + horizon > required_years[-1]:
            raise ValueError(f"Horizon {horizon} from {cutoff} is right-censored")
        print(f"{experiment} / {scenario} / cutoff {cutoff} / horizon {horizon}", flush=True)
        labels, scores, per_seed, audit = benchmark.evaluate(cutoff, horizon, use_seeds, use_methods, target)
        audits.append({"experiment": experiment, "scenario": scenario, **audit})
        for seed, predicted in [("ensemble", scores), *per_seed]:
            metric_table.extend(metric_rows(
                labels, predicted, seed, experiment, scenario, cutoff, horizon, config_experiment
            ))
        return labels, scores

    with threadpool_limits(limits=2):
        benchmark = Benchmark(works, assignments, config_experiment, config_experiment["topic_minimum_score"])
        for raw_horizon, protocol in config["protocol"].items():
            horizon = int(raw_horizon)
            if protocol["validation"] + horizon > protocol["test"]:
                raise ValueError("Validation outcomes are immature at the test cutoff")
            evaluate(benchmark, protocol["validation"], horizon, "validation")
            final_labels, final_scores = evaluate(benchmark, protocol["test"], horizon, "test")
            if horizon == primary_horizon:
                primary_labels, primary_scores = final_labels, final_scores

        validation = pd.DataFrame(metric_table)
        relevant = validation.loc[
            validation.experiment.eq("validation") & validation.segment.eq("cross_field")
            & validation.universe.eq("full") & validation.seed.eq("ensemble")
            & validation.horizon.eq(primary_horizon) & validation.method.isin(BASELINES)
        ].sort_values(["average_precision", "method"], ascending=[False, True])
        reference = str(relevant.iloc[0].method)
        comparisons = [("tsdn", reference), ("tsdn", "tsdn_no_bridge")]
        cross = primary_labels.cross_field.to_numpy()
        uncertainty = bootstrap_comparisons(
            primary_labels.loc[cross], {name: values[cross] for name, values in primary_scores.items()},
            comparisons, primary_budget, config_experiment["bootstrap_draws"], 847,
        )

        robust_methods = {"tsdn", "tsdn_no_bridge", reference, "logistic", "semantic_cosine", "random"}
        for cutoff in config_experiment["rolling_cutoffs"]:
            evaluate(benchmark, cutoff, primary_horizon, "rolling", use_methods=robust_methods)
        current_test = primary_protocol["test"]
        for threshold in config_experiment["sensitivity_scores"]:
            alternate = Benchmark(works, assignments, config_experiment, threshold)
            evaluate(alternate, current_test, primary_horizon, "sensitivity", f"score_{threshold:g}",
                     use_seeds=seeds[:1], use_methods=robust_methods)
            del alternate
        excluded = config_experiment["sensitivity_exclude_source"]
        without_source = Benchmark(
            works.loc[works.source_id.ne(excluded)], assignments, config_experiment,
            config_experiment["topic_minimum_score"],
        )
        evaluate(without_source, current_test, primary_horizon, "sensitivity", f"exclude_{excluded}",
                 use_seeds=seeds[:1], use_methods=robust_methods)
        training_panel, test_panel = config_experiment["panel_transfer"]
        source = Benchmark(
            works.loc[works.source_id.isin(training_panel)], assignments, config_experiment,
            config_experiment["topic_minimum_score"],
        )
        target = Benchmark(
            works.loc[works.source_id.isin(test_panel)], assignments, config_experiment,
            config_experiment["topic_minimum_score"],
        )
        evaluate(source, current_test, primary_horizon, "transfer", "life_science_to_network_panel",
                 use_seeds=seeds[:1], use_methods=robust_methods, target=target)

        scores = primary_labels.drop(columns=["a", "b"]).assign(**primary_scores)
        scores.to_parquet(output / "primary_predictions.parquet", index=False, compression="zstd")
        pd.DataFrame(metric_table).to_csv(output / "metrics.csv", index=False)
        pd.DataFrame(uncertainty).to_csv(output / "uncertainty.csv", index=False)
        write_context(benchmark, current_test, assignments, output)
        write_json(output / "run.json", {
            "benchmark": provenance["benchmark"],
            "data_manifest_sha256": file_sha256(data / "provenance.json"),
            "data_files": provenance["files"],
            "panel": provenance["panel"],
            "extraction_utc": [min(page["fetched_at_utc"] for page in provenance["pages"]),
                               max(page["fetched_at_utc"] for page in provenance["pages"])],
            "configuration": config,
            "primary_cutoff": current_test,
            "primary_horizon": primary_horizon,
            "primary_budget": primary_budget,
            "reference": reference,
            "methods": sorted(methods),
            "baselines": sorted(BASELINES),
            "audits": audits,
            "runtime": {"python": platform.python_version(), **{
                package: importlib.metadata.version(package)
                for package in ("duckdb", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "torch")
            }},
        })
    print(f"Completed experiments in {output}", flush=True)

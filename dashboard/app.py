"""Explore the Scientific Blindspots benchmark and its dated evidence."""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from scientific_blindspots.visualization.dashboard import growth_figure, method_figure, network_figure

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("BLINDSPOTS_RESULTS", ROOT / "results"))
METHODS = {
    "random": "Random ranking",
    "preferential_attachment": "Preferential attachment",
    "common_neighbors": "Common neighbors",
    "adamic_adar": "Adamic–Adar",
    "resource_allocation": "Resource allocation",
    "semantic_cosine": "Semantic cosine",
    "node2vec": "Node2Vec + logistic",
    "logistic": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "graph_only": "Graph",
    "semantic_only": "Semantic",
    "temporal_only": "Temporal",
    "graph_semantic": "Graph + semantic",
    "graph_temporal": "Graph + temporal",
    "semantic_temporal": "Semantic + temporal",
    "tsdn": "TSDN",
    "tsdn_no_bridge": "TSDN without bridge velocity",
}
SEGMENTS = {
    "cross_field": "Cross-field",
    "within_field": "Within-field",
    "all": "All pairs",
    "underrepresented_cross_field": "Cross-field, lower activity",
    "frequent_cross_field": "Cross-field, higher activity",
}


@st.cache_data
def read_table(name, version):
    path = OUT / name
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def table(name):
    return read_table(name, (OUT / name).stat().st_mtime_ns)


def chart(figure, key):
    st.plotly_chart(figure, width="stretch", theme=None, key=key, config={"displaylogo": False})


def predictions(run, topics, short):
    st.header("Explore ranked pairs")
    options = st.columns([1, 1, 1])
    method = options[0].selectbox("Ranking method", run["methods"], index=run["methods"].index("tsdn"),
                                  format_func=METHODS.get)
    segment = options[1].selectbox("Field scope", ["Cross-field", "Within-field", "All pairs"])
    observed = options[2].selectbox("Held-out outcome", ["Any outcome", "Observed", "Unobserved"])
    frame = table("primary_predictions.parquet")
    if segment != "All pairs":
        frame = frame.loc[frame.cross_field.eq(segment == "Cross-field")]
    frame = frame.sort_values([method, "left", "right"], ascending=[False, True, True]).copy()
    frame["Rank"] = range(1, len(frame) + 1)
    if observed != "Any outcome":
        frame = frame.loc[frame.label.eq(int(observed == "Observed"))]
    frame = frame.head(100).copy()
    if frame.empty:
        st.info("No pairs match these filters.")
        return
    frame["Topic A"] = frame.left.map(topics.topic)
    frame["Topic B"] = frame.right.map(topics.topic)
    frame["Ranking score"] = frame[method]
    frame["First seen"] = frame.first_year
    st.caption(f"{short}. Ranking scores are mean fractional ranks across seeds on the full candidate set.")
    st.dataframe(
        frame[["Rank", "Ranking score", "First seen", "Topic A", "Topic B"]],
        width="stretch", hide_index=True, column_config={
            "Ranking score": st.column_config.NumberColumn(format="%.4f"),
            "First seen": st.column_config.NumberColumn(format="%d", help="First observed year in the held-out horizon"),
        },
    )
    selected = st.selectbox(
        "Pair to inspect", frame.index,
        format_func=lambda i: f"{frame.at[i, 'Rank']}. {frame.at[i, 'Topic A']} × {frame.at[i, 'Topic B']}",
    )
    pair = frame.loc[selected]
    st.subheader("Evidence through " + str(run["primary_cutoff"]))
    status = (f"Observed in {int(pair.first_year)} on {int(pair.horizon_works)} qualifying horizon article(s)."
              if pair.label else "No qualifying co-occurrence was observed inside the panel during the horizon.")
    st.write(f"{status} Ranking score {pair[method]:.4f}.")
    evidence = table("historical_evidence.parquet")
    edges = table("network_edges.csv")

    def neighbors(topic):
        return set(edges.loc[edges.left.eq(topic), "right"]) | set(edges.loc[edges.right.eq(topic), "left"])

    shared = topics.reindex(sorted(neighbors(pair.left) & neighbors(pair.right))).nlargest(5, "works")
    if len(shared):
        st.write("Shared historical neighbors include " + ", ".join(shared.topic) + ".")
    for column, topic in zip(st.columns(2), [pair.left, pair.right], strict=True):
        with column:
            details = topics.loc[topic]
            st.markdown(f"**{details.topic}**")
            st.caption(f"{details.field} · {details.works:,} qualifying articles through the cutoff")
            for work in evidence.loc[evidence.topic_id.eq(topic)].head(5).itertuples():
                label = (work.title or work.work_id).replace("[", "(").replace("]", ")")
                st.markdown(f"- {work.date} [{label}](https://openalex.org/{work.work_id})")


def performance(run, metrics):
    st.header("Held-out performance")
    horizons = sorted(metrics.horizon.unique())
    horizon = st.selectbox("Prediction horizon", horizons, index=horizons.index(run["primary_horizon"]),
                           format_func=lambda h: f"{h} year{'s' if h != 1 else ''}")
    design, subset, measure = st.columns(3)
    universe = design.selectbox("Candidate evaluation", ["full", "controlled"],
                                format_func={"full": "Full candidate pool", "controlled": "Sampled comparison"}.get)
    segment = subset.selectbox("Topic segment", list(SEGMENTS), format_func=SEGMENTS.get)
    budget = run["primary_budget"]
    labels = {
        "average_precision": "Average precision",
        f"precision_at_{budget}": f"Precision@{budget}",
        f"recall_at_{budget}": f"Recall@{budget}",
        "pr_auc": "PR-AUC (trapezoidal)",
    }
    metric = measure.selectbox("Metric", list(labels), format_func=labels.get)
    shown = metrics.loc[
        metrics.experiment.eq("test") & metrics.horizon.eq(horizon)
        & metrics.segment.eq(segment) & metrics.universe.eq(universe)
    ].assign(Method=lambda frame: frame.method.map(METHODS))
    first = shown.iloc[0]
    st.caption(f"Cutoff {first.cutoff}. {first.positives:,} observed links among "
               f"{first.candidates:,} pairs ({first.prevalence:.2%}).")
    if universe == "controlled":
        st.caption("Sampled comparisons use at most 10 negatives per observed link.")
    st.subheader("Conventional baselines and TSDN")
    reference = METHODS[run["reference"]]
    chart(method_figure(shown.loc[shown.method.isin(run["baselines"] + ["tsdn"])], metric, reference),
          "model-comparison")
    st.subheader("Feature ablations")
    chart(method_figure(shown.loc[~shown.method.isin(run["baselines"])], metric, reference), "ablations")
    st.subheader("Rolling cutoffs for the three-year horizon")
    rolling = metrics.loc[
        metrics.experiment.isin(["rolling", "test"]) & metrics.horizon.eq(run["primary_horizon"])
        & metrics.segment.eq(segment) & metrics.universe.eq(universe)
        & metrics.method.isin({"tsdn", "tsdn_no_bridge", run["reference"], "random"})
    ].copy()
    rolling["Method"] = rolling.method.map(METHODS)
    st.line_chart(rolling, x="cutoff", y=metric, color="Method", x_label="Cutoff", y_label=labels[metric])
    with st.expander("Paired topic-bootstrap intervals"):
        uncertainty = table("uncertainty.csv").copy()
        uncertainty["model"] = uncertainty.model.map(METHODS)
        uncertainty["reference"] = uncertainty.reference.map(METHODS)
        st.caption(f"Three-year cross-field test, full candidate pool. {int(uncertainty.draws.min())} draws.")
        st.dataframe(uncertainty, hide_index=True, width="stretch")
    with st.expander("Threshold, venue and panel transfer sensitivity"):
        checks = metrics.loc[
            metrics.experiment.isin(["sensitivity", "transfer"]) & metrics.segment.eq(segment)
            & metrics.universe.eq(universe)
        ].copy()
        checks["Method"] = checks.method.map(METHODS)
        checks["Scenario"] = checks.scenario.map({
            "score_0.05": "Topic score ≥ 0.05",
            "score_0.2": "Topic score ≥ 0.20",
            "exclude_S86033158": "Exclude PLOS Computational Biology",
            "life_science_to_network_panel": "Life sciences to network and social science journals",
        }).fillna(checks.scenario)
        st.dataframe(checks[["Scenario", "Method", "candidates", "positives", metric]],
                     hide_index=True, width="stretch")


def coverage(run):
    st.header("Corpus coverage")
    yearly = table("coverage.csv")
    sources = {source["id"]: source["title"] for source in run["panel"]}
    totals = yearly.groupby("source_id")[["works", "titles", "abstracts", "topics", "records_with_references"]].sum()
    display = pd.DataFrame({
        "Journal": totals.index.map(sources),
        "Articles": totals.works,
        "Title coverage": totals.titles / totals.works,
        "Abstract coverage": totals.abstracts / totals.works,
        "Topic coverage": totals.topics / totals.works,
        "References recorded": totals.records_with_references / totals.works,
    }).sort_values("Articles", ascending=False)
    st.dataframe(display, width="stretch", hide_index=True, column_config={
        name: st.column_config.NumberColumn(format="percent") for name in display if name not in ("Journal", "Articles")
    })
    yearly["Journal"] = yearly.source_id.map(sources)
    st.line_chart(yearly, x="year", y="works", color="Journal", x_label="Publication year", y_label="Articles")
    st.subheader("Growth of first observed connections")
    chart(growth_figure(table("growth.csv")), "growth")
    st.caption("Cumulative distinct topic pairs across the full panel, including both field scopes.")
    with st.expander("Candidate eligibility and cutoff audit"):
        audit = pd.DataFrame(run["audits"])
        st.dataframe(audit.drop(columns="training_origins"), width="stretch", hide_index=True)


def main():
    st.set_page_config(page_title="Scientific Blindspots", layout="wide")
    css = (Path(__file__).with_name("style.css")).read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.title("Scientific Blindspots")
    if not (OUT / "run.json").is_file():
        st.info("The benchmark artifacts are missing. Run `blindspots ingest` and `blindspots run`.")
        st.stop()
    run = json.loads((OUT / "run.json").read_text())
    cutoff, horizon = run["primary_cutoff"], run["primary_horizon"]
    description = f"Historical cutoff {cutoff} · outcomes {cutoff + 1}–{cutoff + horizon}"
    st.caption("Retrospective OpenAlex benchmark  /  " + description)
    metrics = table("metrics.csv").loc[lambda frame: frame.seed.eq("ensemble")]
    primary = metrics.loc[
        metrics.experiment.eq("test") & metrics.horizon.eq(horizon)
        & metrics.segment.eq("cross_field") & metrics.universe.eq("full")
    ].set_index("method")
    totals = primary.loc["tsdn"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Eligible cross-field pairs", f"{totals.candidates:,}")
    col2.metric("Observed first links", f"{totals.positives:,}")
    col3.metric("TSDN average precision", f"{totals.average_precision:.2%}",
                help="Measured over all eligible cross-field pairs at the primary cutoff.")
    topics = table("topics.csv").set_index("topic_id")
    page = st.radio("Research views", ["Ranked pairs", "Topic network", "Performance", "Corpus"],
                    horizontal=True, label_visibility="collapsed")
    if page == "Ranked pairs":
        predictions(run, topics, description)
    elif page == "Topic network":
        st.header(f"Topic network through {cutoff}")
        focus = st.selectbox("Focus on a topic", [""] + topics.sort_values("topic").index.tolist(),
                             format_func=lambda key: topics.at[key, "topic"] if key else "44 most active topics")
        edges = table("network_edges.csv")
        chart(network_figure(topics, edges, focus), "network")
        st.caption("An edge indicates a qualifying co-occurrence. Focusing a topic shows its strongest links.")
    elif page == "Performance":
        performance(run, metrics)
    else:
        coverage(run)
    st.divider()
    st.caption("Topic assignments and publication records come from the current OpenAlex catalog. "
               "All displayed scores are retrospective rankings.")


main()

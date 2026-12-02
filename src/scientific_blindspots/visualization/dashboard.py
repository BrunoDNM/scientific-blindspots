"""Figures for the research dashboard."""

import networkx as nx
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

INK = "#24213A"
PAPER = "#F7F6FC"
GRID = "#DCD8EF"
ACCENT = "#5747AF"
PALETTE = ["#5747AF", "#007687", "#A33953", "#8B571B", "#496B34", "#78658A"]


def style(figure, height):
    figure.update_layout(
        template="plotly_white", paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        height=height, margin=dict(l=6, r=16, t=14, b=12),
        font=dict(color=INK, family="Work Sans, system-ui, sans-serif", size=13),
        hoverlabel=dict(bgcolor=PAPER, font_color=INK),
        legend=dict(title=None),
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return figure


def network_figure(topics, edges, focus=None):
    if focus:
        edges = edges.loc[edges.left.eq(focus) | edges.right.eq(focus)].nlargest(32, "works")
        selected = sorted({focus} | set(edges.left) | set(edges.right))
    else:
        selected = topics.nlargest(44, "works").index.tolist()
        edges = edges.loc[edges.left.isin(selected) & edges.right.isin(selected)]
    graph = nx.Graph()
    graph.add_nodes_from(selected)
    graph.add_weighted_edges_from(edges[["left", "right", "works"]].itertuples(index=False, name=None))
    positions = nx.spring_layout(graph, seed=31, weight=None, iterations=80)
    figure = go.Figure()
    x, y = [], []
    for a, b in graph.edges:
        x.extend([positions[a][0], positions[b][0], None])
        y.extend([positions[a][1], positions[b][1], None])
    figure.add_scatter(
        x=x, y=y, mode="lines", line=dict(width=1, color="#C3BCD9"), hoverinfo="skip", showlegend=False,
    )
    for i, (field, group) in enumerate(topics.loc[selected].groupby("field")):
        marker = dict(
            size=np.clip(9 + 2.7 * np.log1p(group.works.to_numpy()), 12, 30),
            color=PALETTE[i % len(PALETTE)], line=dict(color=PAPER, width=1.4),
        )
        figure.add_scatter(
            x=[positions[key][0] for key in group.index],
            y=[positions[key][1] for key in group.index],
            name=field,
            mode="markers",
            marker=marker,
            text=group.topic,
            customdata=group.works,
            hovertemplate="%{text}<br>%{customdata:,} historical articles<extra>%{fullData.name}</extra>",
        )
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    figure.update_layout(legend=dict(orientation="h", y=-0.02))
    return style(figure, 470)


def growth_figure(growth):
    figure = px.area(growth, x="first_year", y="cumulative_edges", color_discrete_sequence=[ACCENT],
                     labels={"first_year": "Publication year", "cumulative_edges": "Unique connections"})
    figure.update_traces(line_shape="hv", fillcolor="rgba(87, 71, 175, 0.13)")
    return style(figure, 295)


def method_figure(frame, metric, reference_label):
    ordered = frame.dropna(subset=[metric]).sort_values(metric)
    figure = go.Figure(go.Bar(
        x=ordered[metric], y=ordered["Method"], orientation="h",
        marker_color=[
            ACCENT if name == "TSDN" else "#007687" if name == reference_label else "#B5ADDA"
            for name in ordered["Method"]
        ],
        hovertemplate="%{y}<br>%{x:.4f}<extra></extra>",
    ))
    figure.update_xaxes(tickformat=".1%")
    return style(figure, max(260, 38 * len(ordered)))

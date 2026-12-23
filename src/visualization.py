"""Reusable Plotly figures for vision-model inspection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from data.generate_data import CLASSES

NAVY = "#080C16"
PANEL = "#101827"
CYAN = "#42DCE8"
WHITE = "#F2F6FA"
MUTED = "#9AAABC"
GRID = "#203044"
AMBER = "#F2B84B"
GREEN = "#65D6AD"


def _style(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=52, b=24),
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family="Consolas, 'Courier New', monospace", color=WHITE, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=MUTED),
        ),
        hoverlabel=dict(bgcolor=NAVY, font_color=WHITE),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def confusion_figure(
    matrix: pd.DataFrame,
    *,
    selected_true: str,
    selected_predicted: str,
    title: str,
) -> go.Figure:
    values = matrix.to_numpy()
    row_totals = np.maximum(values.sum(axis=1, keepdims=True), 1)
    percentages = values / row_totals
    text = [
        [f"{values[i, j]}<br>{percentages[i, j]:.0%}" for j in range(len(CLASSES))]
        for i in range(len(CLASSES))
    ]
    fig = go.Figure(
        go.Heatmap(
            z=percentages,
            x=CLASSES,
            y=CLASSES,
            customdata=values,
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#101827"], [0.5, "#1E8D98"], [1, "#42DCE8"]],
            zmin=0,
            zmax=1,
            colorbar=dict(title="Row recall", tickformat=".0%"),
            hovertemplate="True %{y}<br>Predicted %{x}<br>Count %{customdata}<br>Row share %{z:.1%}<extra></extra>",
        )
    )
    row = CLASSES.index(selected_true)
    column = CLASSES.index(selected_predicted) if selected_predicted in CLASSES else 0
    fig.add_shape(
        type="rect",
        x0=column - 0.5,
        x1=column + 0.5,
        y0=row - 0.5,
        y1=row + 0.5,
        line=dict(color=AMBER, width=3),
        fillcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(title="Predicted class", side="bottom")
    fig.update_yaxes(title="True class", autorange="reversed")
    fig.update_layout(title=title)
    return _style(fig, height=430)


def recall_figure(comparison: pd.DataFrame, selected_class: str) -> go.Figure:
    fig = go.Figure()
    for name, field, color, pattern in [
        ("Clean", "clean_recall", CYAN, ""),
        ("Occluded", "occluded_recall", AMBER, "/"),
    ]:
        widths = [3 if value == selected_class else 0.5 for value in comparison["class_name"]]
        fig.add_trace(
            go.Bar(
                x=comparison["class_name"],
                y=comparison[field],
                name=name,
                marker=dict(
                    color=color, pattern_shape=pattern, line=dict(color=WHITE, width=widths)
                ),
                text=comparison[field].map(lambda value: f"{value:.0%}"),
                textposition="outside",
                hovertemplate="%{x}<br>" + name + " recall %{y:.1%}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="group", title="Class recall · white outline marks selected true class"
    )
    fig.update_yaxes(title="Recall", tickformat=".0%", range=[0, 1.13])
    return _style(fig, height=430)


def feature_vector_figure(features: np.ndarray) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=np.arange(len(features)),
            y=features,
            marker_color=CYAN,
            hovertemplate="Feature %{x}<br>Magnitude %{y:.5f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Fixed feature index · 8×8 cells × 9 orientation bins")
    fig.update_yaxes(title="Normalized gradient weight")
    return _style(fig, height=320)

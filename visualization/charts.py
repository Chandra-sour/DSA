"""Charts for the results dashboard (Plotly)."""

from __future__ import annotations

from typing import List, Tuple

import plotly.graph_objects as go

from similarity.analysis import AnalysisResult
from similarity.similarity_calculator import SimilarityMetrics

_COLORS = ["#2563eb", "#16a34a", "#f59e0b"]
_BASE_LAYOUT = dict(
    template="plotly_white",
    height=340,
    margin=dict(l=30, r=20, t=55, b=30),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
)


def similarity_bar_chart(metrics: SimilarityMetrics) -> go.Figure:
    """Group the three independently computed percentages in one bar chart."""
    labels = ["Jaccard similarity", "Matching N-grams (B to A)", "Matching text (B)"]
    values = [
        metrics.jaccard_similarity,
        metrics.matching_ngram_percentage,
        metrics.matching_text_percentage,
    ]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            marker_color=_COLORS,
        )
    )
    figure.update_layout(
        title="Similarity metrics (shown separately, not combined)",
        yaxis=dict(title="Percentage", range=[0, 108]),
        xaxis=dict(title=""),
        showlegend=False,
        **_BASE_LAYOUT,
    )
    return figure


def similarity_donut_chart(metrics: SimilarityMetrics) -> go.Figure:
    """Donut chart of shared vs unshared N-grams (directional measure)."""
    matched = metrics.matching_ngram_percentage
    figure = go.Figure(
        go.Pie(
            labels=["Shared N-grams", "Unshared N-grams"],
            values=[matched, max(0.0, 100.0 - matched)],
            hole=0.58,
            marker_colors=["#2563eb", "#e5e7eb"],
            textinfo="label+percent",
            hoverinfo="label+value",
        )
    )
    figure.update_layout(title="N-gram overlap in Document B", showlegend=False, **_BASE_LAYOUT)
    return figure


def phrase_frequency_chart(result: AnalysisResult, top_n: int = 10) -> go.Figure:
    """Bar chart of the most frequently repeated matching phrases."""
    rows: List[Tuple[str, int, int]] = result.frequent_phrases[:top_n]
    phrases = [row[0] if len(row[0]) <= 42 else row[0][:39] + "..." for row in rows]
    counts = [row[1] for row in rows]
    figure = go.Figure(
        go.Bar(
            x=counts,
            y=phrases[::-1],
            orientation="h",
            text=counts[::-1],
            textposition="outside",
            marker_color="#7c3aed",
        )
    )
    figure.update_layout(
        title="Most frequently repeated phrases in Document B",
        xaxis=dict(title="Occurrences"),
        yaxis=dict(title=""),
        showlegend=False,
        height=max(280, 45 * max(1, len(rows)) + 90),
        **{key: value for key, value in _BASE_LAYOUT.items() if key != "height"},
    )
    return figure

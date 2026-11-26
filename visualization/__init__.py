"""Charts and HTML highlighting helpers for the dashboard."""

from .charts import (
    similarity_bar_chart,
    similarity_donut_chart,
    phrase_frequency_chart,
)
from .highlight import build_highlight_html, merge_highlight_spans

__all__ = [
    "similarity_bar_chart",
    "similarity_donut_chart",
    "phrase_frequency_chart",
    "build_highlight_html",
    "merge_highlight_spans",
]

"""Similarity metrics and the analysis pipeline that combines all algorithms."""

from .similarity_calculator import (
    SimilarityMetrics,
    DEFAULT_THRESHOLDS,
    jaccard_similarity,
    matching_ngram_percentage,
    matching_text_percentage,
    similarity_category,
)
from .analysis import (
    AnalysisResult,
    MatchRecord,
    analyze_documents,
    ngram_highlight_spans,
    phrase_highlight_spans,
)

__all__ = [
    "SimilarityMetrics",
    "DEFAULT_THRESHOLDS",
    "jaccard_similarity",
    "matching_ngram_percentage",
    "matching_text_percentage",
    "similarity_category",
    "MatchRecord",
    "AnalysisResult",
    "analyze_documents",
    "ngram_highlight_spans",
    "phrase_highlight_spans",
]

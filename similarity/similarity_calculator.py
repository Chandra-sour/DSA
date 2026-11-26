"""Similarity metrics used by the dashboard and the downloadable report."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple


@dataclass(frozen=True)
class SimilarityMetrics:
    """All metrics are kept separate; they are never merged into one score."""

    doc_a_word_count: int
    doc_b_word_count: int
    matching_phrase_count: int
    matching_ngram_count: int
    jaccard_similarity: float
    matching_ngram_percentage: float
    matching_text_percentage: float
    category: str
    effective_n: int

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


DEFAULT_THRESHOLDS: List[Tuple[float, str]] = [
    (15.0, "Low similarity"),
    (30.0, "Moderate similarity"),
    (60.0, "High similarity"),
    (100.0, "Very high similarity"),
]


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """|A ∩ B| / |A ∪ B| * 100, returned as a percentage in [0, 100]."""
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union) * 100.0


def matching_ngram_percentage(set_a: Set[str], set_b: Set[str]) -> float:
    """Directional B -> A: what share of B's N-grams also occurs in A?"""
    if not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_b) * 100.0


def matching_text_percentage(total_words: int, covered_token_indices: Iterable[int]) -> float:
    """Share of the suspected document's words covered by matched passages.

    ``covered_token_indices`` is a de-duplicated collection, so overlapping
    phrases cannot inflate the result above 100 percent.
    """
    if total_words <= 0:
        return 0.0
    covered = len(set(covered_token_indices))
    return min(100.0, covered / total_words * 100.0)


def similarity_category(
    percentage: float, thresholds: Sequence[Tuple[float, str]] = DEFAULT_THRESHOLDS
) -> str:
    """Map a percentage to an illustrative (non-verdict) similarity band."""
    for upper_bound, label in thresholds:
        if percentage <= upper_bound:
            return label
    return thresholds[-1][1] if thresholds else "Unknown"

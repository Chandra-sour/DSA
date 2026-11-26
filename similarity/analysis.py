"""End-to-end analysis pipeline connecting preprocessing and all three algorithms."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Sequence, Set, Tuple

from algorithms.kmp import kmp_search
from algorithms.ngram_matching import NgramComparison, compare_ngrams, merge_token_regions
from algorithms.rabin_karp import rabin_karp_search
from algorithms.utils import merge_spans
from preprocessing.text_cleaner import ProcessedText, process_text

from .similarity_calculator import (
    DEFAULT_THRESHOLDS,
    SimilarityMetrics,
    jaccard_similarity,
    matching_ngram_percentage,
    matching_text_percentage,
    similarity_category,
)

ALGORITHM_CHOICES = ("KMP", "Rabin-Karp", "N-gram only")
MAX_CANDIDATE_PHRASES = 120


@dataclass
class MatchRecord:
    """A matched phrase with its locations in the two original documents."""

    phrase: str
    spans_a: List[Tuple[int, int]] = field(default_factory=list)
    spans_b: List[Tuple[int, int]] = field(default_factory=list)
    token_ranges_a: List[Tuple[int, int]] = field(default_factory=list)
    token_ranges_b: List[Tuple[int, int]] = field(default_factory=list)
    found_by: str = ""

    @property
    def occurrences_a(self) -> int:
        return len(self.spans_a)

    @property
    def occurrences_b(self) -> int:
        return len(self.spans_b)

    @property
    def total_occurrences(self) -> int:
        return self.occurrences_a + self.occurrences_b


@dataclass
class AnalysisResult:
    """Everything the dashboard and report need after one comparison."""

    original_a: str
    original_b: str
    doc_a_name: str
    doc_b_name: str
    processed_a: ProcessedText
    processed_b: ProcessedText
    algorithm: str
    requested_n: int
    effective_n: int
    remove_stopwords_enabled: bool
    comparison: NgramComparison
    metrics: SimilarityMetrics
    matches: List[MatchRecord]
    common_ngrams: List[str]
    timestamp: str
    thresholds: List[Tuple[float, str]] = field(default_factory=lambda: list(DEFAULT_THRESHOLDS))

    @property
    def frequent_phrases(self) -> List[Tuple[str, int, int]]:
        """Phrases ordered by how often they repeat in the suspected document."""
        rows = [
            (record.phrase, record.occurrences_b, record.occurrences_a)
            for record in self.matches
            if record.occurrences_b > 1 or record.occurrences_a > 1
        ]
        return sorted(rows, key=lambda row: (-row[1], -row[2], row[0]))

    @property
    def location_rows(self) -> List[Tuple[str, str, str, str]]:
        """Flat table rows: phrase, algorithm, document, location."""
        rows = []
        for record in self.matches:
            for label, spans in (("Document A", record.spans_a), ("Document B", record.spans_b)):
                for number, (start, end) in enumerate(spans, start=1):
                    excerpt = self.original_b if label == "Document B" else self.original_a
                    preview = " ".join(excerpt[start:end].split())
                    if len(preview) > 90:
                        preview = preview[:87] + "..."
                    rows.append((record.phrase, record.found_by, label, f"{start}-{end}: {preview}"))
        return rows


def _candidate_phrases(
    comparison: NgramComparison, words_a: Sequence[str], words_b: Sequence[str]
) -> List[str]:
    """Build a bounded list of candidate phrases from shared N-gram regions."""
    candidates: Set[str] = set()
    region_data = []
    for words, positions_key in (
        (words_a, "positions_a"),
        (words_b, "positions_b"),
    ):
        positions = [
            position
            for match in comparison.matches.values()
            for position in getattr(match, positions_key)
        ]
        for start, end in merge_token_regions(positions, comparison.n):
            phrase = " ".join(words[start:end])
            if phrase:
                region_data.append(phrase)
                candidates.add(phrase)
    for gram in comparison.matches:
        candidates.add(gram)

    ordered = sorted(
        candidates,
        key=lambda phrase: (-len(phrase.split()), -len(phrase), phrase),
    )
    return ordered[:MAX_CANDIDATE_PHRASES]


def _word_aligned_spans(text: str, pattern: str, starts: Sequence[int]) -> List[Tuple[int, int]]:
    """Discard matches that cut through the middle of a word."""
    aligned = []
    for start in starts:
        end = start + len(pattern)
        if start > 0 and text[start - 1] != " ":
            continue
        if end < len(text) and text[end] != " ":
            continue
        aligned.append((start, end))
    return aligned


def _search_document(
    text: str, phrases: Sequence[str], algorithm: str
) -> Dict[str, List[Tuple[int, int]]]:
    """Locate every phrase using the algorithm selected by the user."""
    results: Dict[str, List[Tuple[int, int]]] = {}
    for phrase in phrases:
        if not phrase:
            continue
        if algorithm == "Rabin-Karp":
            starts = rabin_karp_search(text, phrase)
        elif algorithm == "KMP":
            starts = kmp_search(text, phrase)
        else:
            starts = []
        results[phrase] = _word_aligned_spans(text, phrase, starts)
    return results


def _ngram_only_spans(
    processed: ProcessedText, comparison: NgramComparison, side: str
) -> Dict[str, List[Tuple[int, int]]]:
    """N-gram only mode: convert shared N-gram token positions to char spans."""
    results: Dict[str, List[Tuple[int, int]]] = {}
    positions_key = "positions_a" if side == "a" else "positions_b"
    for gram, match in comparison.matches.items():
        positions = getattr(match, positions_key)
        spans = [
            processed.token_span_to_original(position, position + comparison.n)
            for position in positions
        ]
        if spans:
            results[gram] = merge_spans(spans)
    return results


def analyze_documents(
    original_a: str,
    original_b: str,
    doc_a_name: str = "Document A",
    doc_b_name: str = "Document B",
    n: int = 3,
    algorithm: str = "KMP",
    remove_stopwords_enabled: bool = False,
    normalize_formatting: bool = True,
    thresholds: Sequence[Tuple[float, str]] | None = None,
) -> AnalysisResult:
    """Compare two documents and return all metrics and match locations.

    Document B is treated as the suspected document for the directional
    matching-N-gram metric and for matching-text percentage.
    """
    processed_a = process_text(original_a, remove_stopwords_enabled, normalize_formatting)
    processed_b = process_text(original_b, remove_stopwords_enabled, normalize_formatting)

    words_a = processed_a.words
    words_b = processed_b.words
    if processed_a.is_empty or processed_b.is_empty:
        effective_n = max(1, n)
    else:
        effective_n = max(1, min(n, len(words_a), len(words_b)))

    comparison = compare_ngrams(words_a, words_b, effective_n)
    phrases = _candidate_phrases(comparison, words_a, words_b)

    if algorithm == "N-gram only":
        spans_a = _ngram_only_spans(processed_a, comparison, "a")
        spans_b = _ngram_only_spans(processed_b, comparison, "b")
    else:
        spans_a = _search_document(processed_a.cleaned_text, phrases, algorithm)
        spans_b = _search_document(processed_b.cleaned_text, phrases, algorithm)

    matches: List[MatchRecord] = []
    for phrase in phrases:
        if algorithm == "N-gram only":
            original_spans_a = merge_spans(spans_a.get(phrase, []))
            original_spans_b = merge_spans(spans_b.get(phrase, []))
        else:
            original_spans_a = merge_spans(
                [
                    processed_a.char_span_to_original(start, end)
                    for start, end in merge_spans(spans_a.get(phrase, []))
                ]
            )
            original_spans_b = merge_spans(
                [
                    processed_b.char_span_to_original(start, end)
                    for start, end in merge_spans(spans_b.get(phrase, []))
                ]
            )
        if not original_spans_a and not original_spans_b:
            continue
        token_ranges_a = [
            processed_a.original_span_to_token_span(start, end) for start, end in original_spans_a
        ]
        token_ranges_b = [
            processed_b.original_span_to_token_span(start, end) for start, end in original_spans_b
        ]
        matches.append(
            MatchRecord(
                phrase=phrase,
                spans_a=original_spans_a,
                spans_b=original_spans_b,
                token_ranges_a=token_ranges_a,
                token_ranges_b=token_ranges_b,
                found_by=algorithm,
            )
        )

    covered_b = {
        index
        for record in matches
        for start, end in record.token_ranges_b
        for index in range(start, end)
    }
    jaccard = jaccard_similarity(comparison.all_a, comparison.all_b)
    directional = matching_ngram_percentage(comparison.all_a, comparison.all_b)
    text_percent = matching_text_percentage(processed_b.word_count, covered_b)

    metrics = SimilarityMetrics(
        doc_a_word_count=processed_a.word_count,
        doc_b_word_count=processed_b.word_count,
        matching_phrase_count=len(matches),
        matching_ngram_count=comparison.common_count,
        jaccard_similarity=round(jaccard, 2),
        matching_ngram_percentage=round(directional, 2),
        matching_text_percentage=round(text_percent, 2),
        category=similarity_category(jaccard, thresholds or DEFAULT_THRESHOLDS),
        effective_n=effective_n,
    )

    return AnalysisResult(
        original_a=original_a,
        original_b=original_b,
        doc_a_name=doc_a_name,
        doc_b_name=doc_b_name,
        processed_a=processed_a,
        processed_b=processed_b,
        algorithm=algorithm,
        requested_n=n,
        effective_n=effective_n,
        remove_stopwords_enabled=remove_stopwords_enabled,
        comparison=comparison,
        metrics=metrics,
        matches=matches,
        common_ngrams=sorted(comparison.matches, key=lambda gram: (-len(gram), gram)),
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        thresholds=list(thresholds or DEFAULT_THRESHOLDS),
    )


def phrase_highlight_spans(result: AnalysisResult, side: str) -> List[Tuple[int, int]]:
    """Return merged character ranges of exact-phrase matches for one document."""
    key = "spans_a" if side == "a" else "spans_b"
    spans = [span for record in result.matches for span in getattr(record, key)]
    return merge_spans(spans)


def ngram_highlight_spans(result: AnalysisResult, side: str) -> List[Tuple[int, int]]:
    """Return merged character ranges of shared N-grams for one document."""
    grouped = _ngram_only_spans(
        result.processed_a if side == "a" else result.processed_b,
        result.comparison,
        side,
    )
    return merge_spans([span for spans in grouped.values() for span in spans])

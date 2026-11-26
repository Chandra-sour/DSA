"""Generate downloadable plain-text and CSV *Text Similarity Reports*."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from similarity.analysis import AnalysisResult
from similarity.similarity_calculator import SimilarityMetrics

REPORT_TITLE = "Text Similarity Report"
DISCLAIMER = (
    "Thresholds are illustrative indicators only. Text similarity does not "
    "prove plagiarism; review the highlighted passages manually."
)


@dataclass
class ReportData:
    """Data container used by both report formats."""

    doc_a_name: str
    doc_b_name: str
    timestamp: str
    algorithms: Sequence[str]
    ngram_size: int
    metrics: SimilarityMetrics
    frequent_phrases: Sequence[Tuple[str, int, int]]
    common_ngrams: Sequence[str]
    interpretation: str
    thresholds: Sequence[Tuple[float, str]] = ()
    title: str = REPORT_TITLE

    def to_text(self) -> str:
        lines = [
            "=" * 70,
            self.title,
            "Plagiarism Detection Using String Matching",
            "=" * 70,
            f"Document A        : {self.doc_a_name}",
            f"Document B        : {self.doc_b_name}",
            f"Date and time     : {self.timestamp}",
            f"Algorithms used   : {', '.join(self.algorithms)}",
            f"N-gram size       : {self.ngram_size}",
            "Thresholds        : "
            + ", ".join(f"{label} <= {upper:g}%" for upper, label in self.thresholds),
            "",
            "SIMILARITY METRICS",
            "-" * 70,
            f"Document A words              : {self.metrics.doc_a_word_count}",
            f"Document B words              : {self.metrics.doc_b_word_count}",
            f"Matching phrases              : {self.metrics.matching_phrase_count}",
            f"Matching N-grams              : {self.metrics.matching_ngram_count}",
            f"Jaccard similarity            : {self.metrics.jaccard_similarity:.2f}%",
            f"Matching N-grams (B to A)     : {self.metrics.matching_ngram_percentage:.2f}%",
            f"Matching text in Document B   : {self.metrics.matching_text_percentage:.2f}%",
            f"Similarity category           : {self.metrics.category}",
            "",
            "MOST FREQUENTLY REPEATED MATCHING PHRASES",
            "-" * 70,
        ]
        if self.frequent_phrases:
            for phrase, count_b, count_a in self.frequent_phrases[:20]:
                lines.append(f"- {phrase} (B: {count_b}, A: {count_a})")
        else:
            lines.append("No repeated matching phrases found.")

        lines.extend(["", "COMMON N-GRAMS (first 40)", "-" * 70])
        if self.common_ngrams:
            lines.extend(f"- {gram}" for gram in self.common_ngrams[:40])
        else:
            lines.append("No shared N-grams found.")

        lines.extend(
            [
                "",
                "FINAL INTERPRETATION",
                "-" * 70,
                self.interpretation,
                "",
                "NOTE: " + DISCLAIMER,
                "=" * 70,
            ]
        )
        return "\n".join(lines)

    def to_csv(self) -> str:
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["Text Similarity Report"])
        writer.writerow(["Plagiarism Detection Using String Matching"])
        writer.writerow([])
        writer.writerow(["Field", "Value"])
        writer.writerows(
            [
                ("Document A", self.doc_a_name),
                ("Document B", self.doc_b_name),
                ("Date and time", self.timestamp),
                ("Algorithms", ", ".join(self.algorithms)),
                ("N-gram size", self.ngram_size),
                (
                    "Thresholds",
                    "; ".join(f"{label} <= {upper:g}%" for upper, label in self.thresholds),
                ),
                ("Document A words", self.metrics.doc_a_word_count),
                ("Document B words", self.metrics.doc_b_word_count),
                ("Matching phrases", self.metrics.matching_phrase_count),
                ("Matching N-grams", self.metrics.matching_ngram_count),
                ("Jaccard similarity (%)", self.metrics.jaccard_similarity),
                ("Matching N-grams B to A (%)", self.metrics.matching_ngram_percentage),
                ("Matching text in B (%)", self.metrics.matching_text_percentage),
                ("Similarity category", self.metrics.category),
                ("Interpretation", self.interpretation),
                ("Note", DISCLAIMER),
            ]
        )
        writer.writerow([])
        writer.writerow(["Frequent matching phrases", "Occurrences in B", "Occurrences in A"])
        for phrase, count_b, count_a in self.frequent_phrases[:50]:
            writer.writerow([phrase, count_b, count_a])
        writer.writerow([])
        writer.writerow(["Common N-grams"])
        for gram in self.common_ngrams[:100]:
            writer.writerow([gram])
        return buffer.getvalue()


def build_report_data(result: AnalysisResult) -> ReportData:
    """Create report data from a completed analysis."""
    interpretation = (
        f"The Jaccard similarity of {result.metrics.jaccard_similarity:.2f}% places this "
        f"comparison in the '{result.metrics.category}' band. "
        f"{result.metrics.matching_ngram_count} N-grams and "
        f"{result.metrics.matching_phrase_count} phrases are shared between the documents. "
        "This is an indication of textual overlap, not a plagiarism verdict."
    )
    algorithms = ["N-gram matching", result.algorithm]
    return ReportData(
        doc_a_name=result.doc_a_name,
        doc_b_name=result.doc_b_name,
        timestamp=result.timestamp,
        algorithms=algorithms,
        ngram_size=result.effective_n,
        metrics=result.metrics,
        frequent_phrases=result.frequent_phrases,
        common_ngrams=result.common_ngrams,
        interpretation=interpretation,
        thresholds=result.thresholds,
    )


def generate_text_report(data: ReportData) -> str:
    return data.to_text()


def generate_csv_report(data: ReportData) -> str:
    return data.to_csv()

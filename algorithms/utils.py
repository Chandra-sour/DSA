"""Small helpers shared by the algorithm implementations."""

from __future__ import annotations

from typing import Iterable, List, Tuple

Span = Tuple[int, int]


def merge_spans(spans: Iterable[Span]) -> List[Span]:
    """Merge overlapping or touching half-open ``[start, end)`` intervals.

    Merging matters for highlighting and for counting matched words: a word
    that belongs to two overlapping phrases must only be counted once.
    """
    ordered = sorted((start, end) for start, end in spans if end > start)
    merged: List[Span] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged

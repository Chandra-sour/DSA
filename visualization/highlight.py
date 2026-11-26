"""Merge overlapping match ranges and build safe HTML for side-by-side highlighting."""

from __future__ import annotations

from html import escape
from typing import List, Tuple

Span = Tuple[int, int, str]
PRIORITY = {"phrase": 2, "ngram": 1}


def merge_highlight_spans(spans: List[Span]) -> List[Span]:
    """Resolve overlaps so each character gets exactly one highlight style.

    Exact phrase matches win over N-gram matches; equal-priority ranges that
    touch are merged into one continuous highlight. A sweep over span endpoints
    keeps this linearithmic even for documents with many matches.
    """
    events = sorted(
        (point, delta, kind)
        for start, end, kind in spans
        if end > start and kind in PRIORITY
        for point, delta in ((start, 1), (end, -1))
    )
    if not events:
        return []

    active = {kind: 0 for kind in PRIORITY}
    segments: List[Span] = []
    previous = 0
    index = 0

    while index < len(events):
        position = events[index][0]
        if position > previous:
            if active["phrase"]:
                kind = "phrase"
            elif active["ngram"]:
                kind = "ngram"
            else:
                kind = "plain"
            if segments and segments[-1][1] == previous and segments[-1][2] == kind:
                segments[-1] = (segments[-1][0], position, kind)
            else:
                segments.append((previous, position, kind))
            previous = position

        while index < len(events) and events[index][0] == position:
            _, delta, event_kind = events[index]
            active[event_kind] += delta
            index += 1

    return segments


def build_highlight_html(text: str, spans: List[Span]) -> str:
    """Return HTML that highlights matches while preserving the original text."""
    if not text:
        return '<div class="doc-text empty-note">No text available.</div>'

    parts = ['<div class="doc-text">']
    cursor = 0
    for start, end, kind in merge_highlight_spans(spans):
        if start > cursor:
            parts.append(escape(text[cursor:start]).replace("\n", "<br>"))
        chunk = escape(text[start:end]).replace("\n", "<br>")
        if kind == "phrase":
            parts.append(f'<mark class="match-phrase" title="Exact phrase match">{chunk}</mark>')
        elif kind == "ngram":
            parts.append(f'<mark class="match-ngram" title="Matching N-gram">{chunk}</mark>')
        else:
            parts.append(chunk)
        cursor = end
    if cursor < len(text):
        parts.append(escape(text[cursor:]).replace("\n", "<br>"))
    parts.append("</div>")
    return "".join(parts)

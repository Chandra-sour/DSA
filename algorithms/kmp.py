"""Knuth-Morris-Pratt (KMP) string matching, implemented from scratch.

Idea: build an ``lps`` table where ``lps[i]`` is the length of the longest
proper prefix of ``pattern[:i+1]`` that is also a suffix of ``pattern[:i+1]``.
When a mismatch happens we already know which characters match the beginning
of the pattern, so the text pointer never moves backwards.

Time:  O(n + m) for one pattern (n = text length, m = pattern length)
Space: O(m) for the lps table
"""

from __future__ import annotations

from typing import Iterable, List

from .utils import merge_spans


def build_lps(pattern: str) -> List[int]:
    """Construct the longest-proper-prefix-which-is-also-suffix table."""
    lps = [0] * len(pattern)
    length = 0
    index = 1

    while index < len(pattern):
        if pattern[index] == pattern[length]:
            length += 1
            lps[index] = length
            index += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[index] = 0
            index += 1
    return lps


def kmp_search(text: str, pattern: str) -> List[int]:
    """Return every starting index where ``pattern`` occurs in ``text``.

    Overlapping occurrences are reported, and an empty pattern returns [].
    """
    if not pattern or not text or len(pattern) > len(text):
        return []

    lps = build_lps(pattern)
    matches: List[int] = []
    i = 0
    j = 0

    while i < len(text):
        if text[i] == pattern[j]:
            i += 1
            j += 1
            if j == len(pattern):
                matches.append(i - j)
                j = lps[j - 1]
        elif j > 0:
            j = lps[j - 1]
        else:
            i += 1
    return matches


def kmp_find_phrases(text: str, phrases: Iterable[str]) -> List[tuple[int, int]]:
    """Search many candidate phrases and return merged, non-overlapping spans."""
    spans = []
    for phrase in phrases:
        if not phrase:
            continue
        for start in kmp_search(text, phrase):
            spans.append((start, start + len(phrase)))
    return merge_spans(spans)

"""Word-based N-gram matching.

An N-gram is a run of N consecutive words.  Sets of N-grams are compared
between the two documents; a shared N-gram is evidence of shared wording and
also gives us a candidate phrase for KMP / Rabin-Karp to locate precisely.

Building the sets is O((a + b) * n) and the set intersection is O(a + b)
on average, where a and b are the word counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set, Tuple


@dataclass
class NgramMatch:
    """One N-gram and the token positions where it occurs in both texts."""

    positions_a: List[int] = field(default_factory=list)
    positions_b: List[int] = field(default_factory=list)


@dataclass
class NgramComparison:
    """Result of comparing the N-gram sets of documents A and B."""

    n: int
    matches: Dict[str, NgramMatch] = field(default_factory=dict)
    count_a: int = 0
    count_b: int = 0

    @property
    def common_count(self) -> int:
        return len(self.matches)

    @property
    def all_a(self) -> Set[str]:
        return self._set_a

    @property
    def all_b(self) -> Set[str]:
        return self._set_b

    _set_a: Set[str] = field(default_factory=set, repr=False)
    _set_b: Set[str] = field(default_factory=set, repr=False)

    @property
    def union_count(self) -> int:
        return len(self._set_a | self._set_b)


def generate_ngrams(words: Sequence[str], n: int) -> List[Tuple[str, int]]:
    """Return ``(ngram, start_token_index)`` for every window of length ``n``."""
    if n < 1 or len(words) < n:
        return []
    return [
        (" ".join(words[index : index + n]), index)
        for index in range(len(words) - n + 1)
    ]


def merge_token_regions(positions: Iterable[int], n: int) -> List[Tuple[int, int]]:
    """Merge overlapping N-gram token positions into ``[start, end)`` regions."""
    ordered = sorted(set(positions))
    if not ordered:
        return []
    regions: List[List[int]] = [[ordered[0], ordered[0] + n]]
    for position in ordered[1:]:
        if position <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], position + n)
        else:
            regions.append([position, position + n])
    return [(start, end) for start, end in regions]


def compare_ngrams(words_a: Sequence[str], words_b: Sequence[str], n: int) -> NgramComparison:
    """Build both N-gram sets and collect every shared N-gram with positions."""
    a_occurrences = generate_ngrams(words_a, n)
    b_occurrences = generate_ngrams(words_b, n)

    set_a = {gram for gram, _ in a_occurrences}
    set_b = {gram for gram, _ in b_occurrences}
    comparison = NgramComparison(n=n, count_a=len(a_occurrences), count_b=len(b_occurrences))
    comparison._set_a = set_a
    comparison._set_b = set_b

    for gram, position in a_occurrences:
        if gram in set_b:
            comparison.matches.setdefault(gram, NgramMatch()).positions_a.append(position)
    for gram, position in b_occurrences:
        if gram in set_a:
            comparison.matches.setdefault(gram, NgramMatch()).positions_b.append(position)
    return comparison

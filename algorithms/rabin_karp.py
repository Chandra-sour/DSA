"""Rabin-Karp rolling hash string matching, implemented from scratch.

Idea: hash the pattern and every window of the text of the same length.  A
window is only inspected character by character when its hash equals the
pattern hash, which makes the average behaviour fast.  Hashes can collide,
so the direct string comparison is mandatory (never skipped).

Time:  O(n + m) average, O(n * m) worst case when many hashes collide
Space: O(1) besides the returned matches
"""

from __future__ import annotations

from typing import Iterable, List

from .utils import merge_spans

DEFAULT_BASE = 256
DEFAULT_MODULUS = 2**61 - 1


def polynomial_hash(value: str, base: int = DEFAULT_BASE, modulus: int = DEFAULT_MODULUS) -> int:
    """Hash a string as ``sum(ord(c) * base**i) % modulus``."""
    result = 0
    for char in value:
        result = (result * base + ord(char)) % modulus
    return result


def rabin_karp_search(
    text: str,
    pattern: str,
    base: int = DEFAULT_BASE,
    modulus: int = DEFAULT_MODULUS,
) -> List[int]:
    """Return every starting index where ``pattern`` occurs in ``text``.

    The rolling hash removes the outgoing character and adds the incoming one
    in O(1); every hash hit is verified against the real substring so hash
    collisions can never produce a false positive.
    """
    if not pattern or not text or len(pattern) > len(text):
        return []

    pattern_length = len(pattern)
    text_length = len(text)
    pattern_hash = polynomial_hash(pattern, base, modulus)
    current_hash = polynomial_hash(text[:pattern_length], base, modulus)
    highest_power = pow(base, pattern_length - 1, modulus)

    matches: List[int] = []
    for start in range(text_length - pattern_length + 1):
        if current_hash == pattern_hash and text[start : start + pattern_length] == pattern:
            matches.append(start)
        if start + pattern_length < text_length:
            outgoing = ord(text[start])
            incoming = ord(text[start + pattern_length])
            current_hash = (
                (current_hash - outgoing * highest_power) * base + incoming
            ) % modulus
    return matches


def rabin_karp_find_phrases(
    text: str,
    phrases: Iterable[str],
    base: int = DEFAULT_BASE,
    modulus: int = DEFAULT_MODULUS,
) -> List[tuple[int, int]]:
    """Search many candidate phrases and return merged, non-overlapping spans."""
    spans = []
    for phrase in phrases:
        if not phrase:
            continue
        for start in rabin_karp_search(text, phrase, base, modulus):
            spans.append((start, start + len(phrase)))
    return merge_spans(spans)

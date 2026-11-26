"""Manually implemented string matching algorithms used by the project."""

from .kmp import build_lps, kmp_search
from .rabin_karp import polynomial_hash, rabin_karp_search
from .ngram_matching import (
    generate_ngrams,
    compare_ngrams,
    merge_token_regions,
    NgramComparison,
    NgramMatch,
)
from .utils import merge_spans

__all__ = [
    "build_lps",
    "kmp_search",
    "polynomial_hash",
    "rabin_karp_search",
    "generate_ngrams",
    "compare_ngrams",
    "merge_token_regions",
    "NgramComparison",
    "NgramMatch",
    "merge_spans",
]

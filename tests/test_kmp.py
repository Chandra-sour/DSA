import pytest

from algorithms.kmp import build_lps, kmp_find_phrases, kmp_search


def test_lps_array():
    assert build_lps("ababaca") == [0, 0, 1, 2, 3, 0, 1]
    assert build_lps("aaaa") == [0, 1, 2, 3]
    assert build_lps("") == []


def test_kmp_basic_search():
    assert kmp_search("ababcabcabababd", "ababd") == [10]
    assert kmp_search("hello world", "world") == [6]
    assert kmp_search("hello world", "missing") == []


def test_kmp_reports_overlapping_matches():
    assert kmp_search("aaaaaa", "aaa") == [0, 1, 2, 3]


def test_kmp_empty_and_long_pattern():
    assert kmp_search("abc", "") == []
    assert kmp_search("abc", "abcdef") == []
    assert kmp_search("", "a") == []


def test_kmp_find_phrases_merges_overlaps():
    spans = kmp_find_phrases("data science is fun", ["data science", "science is"])
    assert spans == [(0, 15)]

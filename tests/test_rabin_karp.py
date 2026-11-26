from algorithms.rabin_karp import polynomial_hash, rabin_karp_search


def test_polynomial_hash_is_stable():
    assert polynomial_hash("abc") == polynomial_hash("abc")
    assert polynomial_hash("abc") != polynomial_hash("abd")


def test_rabin_karp_basic_search():
    assert rabin_karp_search("ababcabcabababd", "ababd") == [10]
    assert rabin_karp_search("hello world", "world") == [6]
    assert rabin_karp_search("hello world", "missing") == []


def test_rabin_karp_reports_overlapping_matches():
    assert rabin_karp_search("aaaaaa", "aaa") == [0, 1, 2, 3]


def test_rabin_karp_handles_hash_collisions():
    assert polynomial_hash("ab", 256, 1) == polynomial_hash("zz", 256, 1)
    assert rabin_karp_search("abzzab", "ab", 256, 1) == [0, 4]


def test_rabin_karp_empty_and_long_pattern():
    assert rabin_karp_search("abc", "") == []
    assert rabin_karp_search("abc", "abcdef") == []
    assert rabin_karp_search("", "a") == []

from algorithms.ngram_matching import (
    compare_ngrams,
    generate_ngrams,
    merge_token_regions,
)


def test_generate_ngrams_keeps_positions():
    assert generate_ngrams("Data science is an interesting field".split(), 3) == [
        ("Data science is", 0),
        ("science is an", 1),
        ("is an interesting", 2),
        ("an interesting field", 3),
    ]


def test_generate_ngrams_handles_short_text_and_invalid_n():
    assert generate_ngrams(["one", "two"], 3) == []
    assert generate_ngrams(["one", "two"], 0) == []
    assert generate_ngrams([], 1) == []


def test_compare_ngrams_finds_common_grams_and_positions():
    comparison = compare_ngrams(["a", "b", "c", "d"], ["x", "a", "b", "c", "y"], 2)
    assert comparison.count_a == 3
    assert comparison.count_b == 4
    assert comparison.common_count == 2
    assert comparison.matches["a b"].positions_a == [0]
    assert comparison.matches["b c"].positions_b == [2]
    assert comparison.union_count == 5


def test_compare_ngrams_with_no_overlap():
    comparison = compare_ngrams(["alpha", "beta"], ["gamma", "delta"], 2)
    assert comparison.common_count == 0
    assert comparison.union_count == 2


def test_merge_token_regions_merges_adjacent_and_overlapping_positions():
    assert merge_token_regions([0, 1, 5, 6], 3) == [(0, 4), (5, 9)]
    assert merge_token_regions([], 3) == []

import pytest

from similarity.similarity_calculator import (
    DEFAULT_THRESHOLDS,
    jaccard_similarity,
    matching_ngram_percentage,
    matching_text_percentage,
    similarity_category,
)


def test_jaccard_similarity_identical_different_and_empty():
    assert jaccard_similarity({"a b", "b c"}, {"a b", "b c"}) == 100.0
    assert jaccard_similarity({"a b"}, {"c d"}) == 0.0
    assert jaccard_similarity(set(), set()) == 0.0
    assert jaccard_similarity({"a b", "b c"}, {"a b", "c d"}) == pytest.approx(33.33, abs=0.01)


def test_matching_ngram_percentage_is_directional():
    set_a = {"a b", "b c", "c d"}
    set_b = {"a b", "x y"}
    assert matching_ngram_percentage(set_a, set_b) == 50.0
    assert matching_ngram_percentage(set_b, set_a) == pytest.approx(33.33, abs=0.01)
    assert matching_ngram_percentage(set_a, set()) == 0.0


def test_matching_text_percentage_deduplicates_overlaps():
    assert matching_text_percentage(10, [0, 1, 2, 2, 3]) == 40.0
    assert matching_text_percentage(0, []) == 0.0
    assert matching_text_percentage(4, [0, 1, 2, 3, 4, 5]) == 100.0


def test_similarity_categories_and_custom_thresholds():
    assert similarity_category(0) == "Low similarity"
    assert similarity_category(15) == "Low similarity"
    assert similarity_category(16) == "Moderate similarity"
    assert similarity_category(30) == "Moderate similarity"
    assert similarity_category(31) == "High similarity"
    assert similarity_category(60) == "High similarity"
    assert similarity_category(61) == "Very high similarity"
    assert similarity_category(100) == "Very high similarity"
    custom = [(10.0, "Low"), (20.0, "Moderate"), (50.0, "High")]
    assert similarity_category(55, custom) == "High"
    assert similarity_category(10, custom) == "Low"
    assert DEFAULT_THRESHOLDS[-1][1] == "Very high similarity"

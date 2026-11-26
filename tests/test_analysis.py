from similarity.analysis import analyze_documents


def test_identical_documents():
    text = "Alpha beta gamma delta epsilon zeta eta theta"
    result = analyze_documents(text, text, n=3, algorithm="KMP")
    assert result.metrics.jaccard_similarity == 100.0
    assert result.metrics.matching_ngram_percentage == 100.0
    assert result.metrics.matching_text_percentage == 100.0
    assert result.matches


def test_completely_different_documents():
    result = analyze_documents(
        "alpha beta gamma", "delta epsilon zeta", n=2, algorithm="KMP"
    )
    assert result.metrics.jaccard_similarity == 0.0
    assert result.metrics.matching_ngram_percentage == 0.0
    assert result.metrics.matching_text_percentage == 0.0
    assert not result.matches


def test_partially_copied_text():
    result = analyze_documents(
        "Alpha beta gamma delta unique one two",
        "Alpha beta gamma delta unique three four",
        n=3,
        algorithm="KMP",
    )
    assert 0 < result.metrics.jaccard_similarity < 100
    assert result.metrics.matching_ngram_count > 0
    assert any(record.spans_a and record.spans_b for record in result.matches)


def test_different_capitalization():
    base = "Data structures are useful for algorithms"
    normal = analyze_documents(base, base, n=3)
    uppercase = analyze_documents(base, base.upper(), n=3)
    assert uppercase.metrics.jaccard_similarity == 100.0
    assert (
        uppercase.metrics.matching_ngram_percentage
        == normal.metrics.matching_ngram_percentage
    )
    assert uppercase.metrics.matching_text_percentage == 100.0


def test_extra_spaces():
    plain = "alpha beta gamma delta epsilon"
    spaced = "  alpha\tbeta   gamma\n  delta   epsilon  "
    result = analyze_documents(plain, spaced, n=3)
    assert result.metrics.jaccard_similarity == 100.0
    assert result.metrics.matching_text_percentage == 100.0


def test_punctuation_differences():
    result = analyze_documents(
        "Rabin-Karp algorithm uses a rolling hash.",
        "Rabin Karp Algorithm uses a rolling hash!",
        n=2,
    )
    assert result.metrics.jaccard_similarity == 100.0
    assert result.metrics.matching_ngram_percentage == 100.0


def test_empty_documents_do_not_crash():
    result = analyze_documents("", "alpha beta gamma", n=3)
    assert result.metrics.doc_a_word_count == 0
    assert result.metrics.doc_b_word_count == 3
    assert result.metrics.jaccard_similarity == 0.0
    assert not result.matches
    both_empty = analyze_documents("", "", n=3)
    assert both_empty.metrics.matching_text_percentage == 0.0


def test_very_short_documents_clamp_ngram_size():
    result = analyze_documents("alpha beta", "alpha beta", n=5)
    assert result.effective_n == 2
    assert result.metrics.jaccard_similarity == 100.0


def test_repeated_matching_phrases():
    result = analyze_documents(
        "alpha beta gamma delta first alpha beta gamma epsilon",
        "alpha beta gamma delta second alpha beta gamma epsilon",
        n=3,
        algorithm="KMP",
    )
    repeated = next(record for record in result.matches if record.phrase == "alpha beta gamma")
    assert len(repeated.spans_b) == 2
    assert len(repeated.spans_a) == 2
    assert result.frequent_phrases


def test_matching_phrase_at_different_positions():
    result = analyze_documents(
        "alpha beta gamma unique alpha",
        "prefix other alpha beta gamma final",
        n=3,
        algorithm="Rabin-Karp",
    )
    moved = next(record for record in result.matches if record.phrase == "alpha beta gamma")
    assert moved.spans_a and moved.spans_b
    assert moved.spans_a[0][0] != moved.spans_b[0][0]
    assert moved.found_by == "Rabin-Karp"


def test_custom_thresholds_are_used():
    thresholds = [(50.0, "Low"), (80.0, "Moderate"), (90.0, "High")]
    result = analyze_documents("alpha beta", "alpha beta", n=2, thresholds=thresholds)
    assert result.metrics.category == "High"
    assert result.thresholds == thresholds

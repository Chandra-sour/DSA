from visualization.highlight import build_highlight_html, merge_highlight_spans


def test_merge_highlight_spans_keeps_unmatched_regions():
    spans = [
        (0, 5, "ngram"),
        (3, 8, "phrase"),
        (12, 16, "ngram"),
    ]
    assert merge_highlight_spans(spans) == [
        (0, 3, "ngram"),
        (3, 8, "phrase"),
        (8, 12, "plain"),
        (12, 16, "ngram"),
    ]


def test_merge_highlight_spans_merges_adjacent_same_kind():
    assert merge_highlight_spans([(0, 3, "phrase"), (3, 6, "phrase")]) == [(0, 6, "phrase")]


def test_build_highlight_html_preserves_original_text_and_escapes_html():
    html = build_highlight_html(
        "<b>hello</b> world",
        [(13, 18, "phrase")],
    )
    assert "&lt;b&gt;hello&lt;/b&gt;" in html
    assert '<mark class="match-phrase" title="Exact phrase match">world</mark>' in html
    assert "hello" in html


def test_empty_text_message():
    assert "No text available." in build_highlight_html("", [])

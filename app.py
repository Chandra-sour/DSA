"""Streamlit dashboard for Plagiarism Detection Using String Matching."""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path
from typing import Tuple

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from document_processing import read_document
from reports import build_report_data, generate_csv_report, generate_text_report
from similarity import (
    DEFAULT_THRESHOLDS,
    analyze_documents,
    ngram_highlight_spans,
    phrase_highlight_spans,
)
from preprocessing import process_text
from visualization import (
    build_highlight_html,
    phrase_frequency_chart,
    similarity_bar_chart,
    similarity_donut_chart,
)

PAGES = [
    "Home",
    "Document Comparison",
    "Results Dashboard",
    "Algorithm Information",
    "About Project",
]

CSS = """
<style>
    .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}
    .hero {
        background: linear-gradient(135deg, #eff6ff 0%, #ffffff 55%, #f0fdf4 100%);
        border: 1px solid #dbeafe;
        border-radius: 18px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
    }
    .hero h1 {color: #1e3a8a; margin-bottom: 0.4rem; font-size: 2.35rem;}
    .hero p {color: #475569; font-size: 1.05rem; margin-bottom: 0;}
    .section-title {color: #1e3a8a; margin-top: 1.6rem; margin-bottom: 0.7rem;}
    .metric-grid {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.8rem; margin: 0.8rem 0 1.4rem 0;}
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .metric-card.green {border-left-color: #16a34a;}
    .metric-card.amber {border-left-color: #f59e0b;}
    .metric-card.purple {border-left-color: #7c3aed;}
    .metric-label {color: #64748b; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;}
    .metric-value {color: #0f172a; font-size: 1.6rem; font-weight: 750; margin-top: 0.2rem;}
    .metric-sub {color: #64748b; font-size: 0.75rem; margin-top: 0.15rem;}
    .doc-panel {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem;
        height: 100%;
    }
    .doc-text {
        white-space: pre-wrap;
        word-wrap: break-word;
        line-height: 1.65;
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 0.92rem;
        color: #1f2937;
        max-height: 460px;
        overflow-y: auto;
        padding: 0.6rem;
        background: #f8fafc;
        border-radius: 8px;
    }
    .match-phrase {background-color: #fde68a; color: #78350f; border-radius: 3px; padding: 1px 2px; font-weight: 600;}
    .match-ngram {background-color: #bfdbfe; color: #1e3a8a; border-radius: 3px; padding: 1px 2px;}
    .legend {display: flex; flex-wrap: wrap; gap: 0.7rem; margin: 0.5rem 0 0.9rem 0; font-size: 0.86rem;}
    .legend-item {display: inline-flex; align-items: center; gap: 0.35rem;}
    .chip {display: inline-block; width: 14px; height: 14px; border-radius: 4px; border: 1px solid rgba(0,0,0,0.12);}
    .chip.phrase {background: #fde68a;}
    .chip.ngram {background: #bfdbfe;}
    .chip.plain {background: #f1f5f9;}
    .note {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        color: #78350f;
        margin: 0.8rem 0;
    }
    .info-note {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        color: #1e3a8a;
        margin: 0.8rem 0;
    }
    .step {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
        height: 100%;
    }
    .step-number {color: #2563eb; font-weight: 800; font-size: 1.2rem;}
    .step-title {color: #0f172a; font-weight: 700; margin: 0.2rem 0 0.35rem 0;}
    .step-body {color: #475569; font-size: 0.9rem; margin: 0;}
    @media (max-width: 900px) {
        .metric-grid {grid-template-columns: repeat(2, minmax(0, 1fr));}
    }
</style>
"""


def _init_state() -> None:
    defaults = {
        "page": "Home",
        "a_text": "",
        "b_text": "",
        "a_name": "Direct text input",
        "b_name": "Direct text input",
        "a_loaded": "",
        "b_loaded": "",
        "result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _metric_card(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (
        f'<div class="metric-card {tone}">'
        f'<div class="metric-label">{escape(label)}</div>'
        f'<div class="metric-value">{escape(value)}</div>'
        f'<div class="metric-sub">{escape(sub)}</div>'
        "</div>"
    )


def _render_sidebar() -> Tuple[str, int, bool, bool, list]:
    st.sidebar.markdown("## Plagiarism Detection")
    st.sidebar.caption("String matching mini project")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigation", PAGES, index=PAGES.index(st.session_state.page)
    )
    st.session_state.page = page
    st.sidebar.markdown("### Comparison settings")
    algorithm = st.sidebar.selectbox(
        "Phrase search algorithm",
        ["KMP", "Rabin-Karp", "N-gram only"],
        key="algorithm",
        help="N-gram matching is always used to find candidate phrases.",
    )
    ngram_size = st.sidebar.selectbox("N-gram size", [2, 3, 4, 5], index=1, key="ngram_size")
    remove_stopwords = st.sidebar.checkbox(
        "Remove stopwords",
        value=False,
        key="remove_stopwords",
        help="Removes common words such as 'the' and 'is' before matching.",
    )
    normalize_formatting = st.sidebar.checkbox(
        "Normalize formatting",
        value=True,
        key="normalize_formatting",
        help="Folds case, accents, quotes and dashes into comparable forms.",
    )
    st.sidebar.markdown("### Illustrative thresholds")
    low = float(st.sidebar.number_input("Low up to (%)", 0.0, 100.0, 15.0, key="threshold_low"))
    moderate = float(
        st.sidebar.number_input("Moderate up to (%)", 0.0, 100.0, 30.0, key="threshold_moderate")
    )
    high = float(st.sidebar.number_input("High up to (%)", 0.0, 100.0, 60.0, key="threshold_high"))
    very_high = float(
        st.sidebar.number_input(
            "Very high up to (%)", 0.0, 100.0, 100.0, key="threshold_very_high"
        )
    )
    moderate = max(moderate, low)
    high = max(high, moderate)
    very_high = max(very_high, high)
    thresholds = [
        (low, "Low similarity"),
        (moderate, "Moderate similarity"),
        (high, "High similarity"),
        (very_high, "Very high similarity"),
    ]
    st.sidebar.caption("Bands are indicators, not a plagiarism verdict.")
    st.sidebar.markdown("---")
    st.sidebar.caption("Runs locally. No external APIs or AI services.")
    return algorithm, ngram_size, remove_stopwords, normalize_formatting, thresholds


def _home_page() -> None:
    st.markdown(
        '<div class="hero"><h1>Plagiarism Detection Using String Matching</h1>'
        "<p>Compare two documents locally with transparent, manual implementations of "
        "Knuth-Morris-Pratt, Rabin-Karp and word-based N-gram matching.</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown("### How the system works")
    steps = [
        ("1", "Provide documents", "Paste text or upload a .txt, .pdf or .docx file."),
        ("2", "Preprocess safely", "Normalize case and punctuation while keeping the original text for highlighting."),
        ("3", "Find shared N-grams", "Compare word sequences to locate suspicious regions and compute set-based similarity."),
        ("4", "Locate exact phrases", "Use KMP or Rabin-Karp to find precise character positions of candidate phrases."),
        ("5", "Review and export", "Inspect side-by-side highlights and download a Text Similarity Report."),
    ]
    columns = st.columns(len(steps))
    for column, (number, title, body) in zip(columns, steps):
        with column:
            st.markdown(
                f'<div class="step"><div class="step-number">{number}</div>'
                f'<div class="step-title">{title}</div>'
                f'<div class="step-body">{body}</div></div>',
                unsafe_allow_html=True,
            )

    info_col, format_col = st.columns(2)
    with info_col:
        st.markdown("### What you can detect")
        st.markdown(
            """
            - Copied sentences and repeated paragraphs
            - Phrases moved to different positions
            - Similar wording with capitalization or punctuation changes
            - Directional overlap in the suspected document (Document B)
            """
        )
        st.markdown("### Important note")
        st.markdown(
            '<div class="note">Similarity percentages show textual overlap only. '
            "They do not prove plagiarism and must be reviewed by a human.</div>",
            unsafe_allow_html=True,
        )
    with format_col:
        st.markdown("### Supported inputs")
        st.markdown(
            """
            | Input | Details |
            |---|---|
            | Direct text | Type or paste any plain text |
            | `.txt` | UTF-8, UTF-8 BOM, cp1252 or Latin-1 |
            | `.pdf` | Text-based PDFs (scanned PDFs need OCR) |
            | `.docx` | Paragraphs and table text |
            """
        )
        st.markdown("### Algorithms demonstrated")
        st.code("KMP -> LPS table -> O(n + m)\nRabin-Karp -> rolling hash -> O(n + m) average\nN-gram sets -> intersection / union", language="text")

    if st.button("Start comparison", type="primary"):
        st.session_state.page = "Document Comparison"
        st.rerun()


def _document_input(label: str, prefix: str, sample_name: str) -> Tuple[str, str]:
    text_key = f"{prefix}_text"
    name_key = f"{prefix}_name"
    loaded_key = f"{prefix}_loaded"
    st.subheader(label)

    uploaded = st.file_uploader(
        f"Upload {label} (.txt, .pdf, .docx)",
        type=["txt", "pdf", "docx"],
        key=f"{prefix}_upload",
    )
    if uploaded is not None and uploaded.name != st.session_state[loaded_key]:
        text, error = read_document(uploaded, uploaded.name)
        if error:
            st.error(error)
        else:
            st.session_state[text_key] = text
            st.session_state[name_key] = uploaded.name
            st.session_state[loaded_key] = uploaded.name

    button_col, sample_col = st.columns([1, 1])
    current_upload = st.session_state.get(f"{prefix}_upload")
    current_upload_name = getattr(current_upload, "name", "")
    if button_col.button(f"Load sample {prefix.upper()}", key=f"{prefix}_sample"):
        sample_path = ROOT / "sample_documents" / sample_name
        text, error = read_document(sample_path, sample_path.name)
        if error:
            st.error(error)
        else:
            st.session_state[text_key] = text
            st.session_state[name_key] = sample_path.name
            st.session_state[loaded_key] = current_upload_name
        st.rerun()
    if sample_col.button("Clear text", key=f"{prefix}_clear"):
        st.session_state[text_key] = ""
        st.session_state[name_key] = "Direct text input"
        st.session_state[loaded_key] = current_upload_name
        st.rerun()

    text = st.text_area(
        f"{label} text",
        key=text_key,
        height=280,
        placeholder="Paste the document text here...",
    )
    name = st.session_state[name_key]
    words = process_text(text).word_count
    st.caption(f"Source: {name} | Words: {words} | Characters: {len(text)}")
    with st.expander(f"View extracted text — {name}"):
        st.text(text if text.strip() else "No text available.")
    return text, name


def _comparison_page(settings: tuple) -> None:
    algorithm, ngram_size, remove_stopwords, normalize_formatting, thresholds = settings
    st.title("Document Comparison")
    st.markdown(
        '<div class="info-note">Document A is the reference document. '
        "Document B is treated as the suspected document for directional metrics.</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        text_a, name_a = _document_input("Document A (reference)", "a", "document_a.txt")
    with right:
        text_b, name_b = _document_input("Document B (suspected)", "b", "document_b.txt")

    st.markdown("### Selected options")
    option_col1, option_col2, option_col3, option_col4 = st.columns(4)
    option_col1.metric("Search algorithm", algorithm)
    option_col2.metric("N-gram size", f"{ngram_size}-gram")
    option_col3.metric("Stopwords removed", "Yes" if remove_stopwords else "No")
    option_col4.metric("Formatting normalized", "Yes" if normalize_formatting else "No")
    st.caption(
        "Thresholds: "
        + ", ".join(f"{label} <= {upper:g}%" for upper, label in thresholds)
        + ". These are illustrative indicators only."
    )

    if st.button("Compare Documents", type="primary"):
        if not text_a.strip() or not text_b.strip():
            st.warning("Both documents need non-empty text before comparison.")
        else:
            with st.spinner("Preprocessing text, comparing N-grams and locating phrases..."):
                try:
                    result = analyze_documents(
                        original_a=text_a,
                        original_b=text_b,
                        doc_a_name=name_a,
                        doc_b_name=name_b,
                        n=ngram_size,
                        algorithm=algorithm,
                        remove_stopwords_enabled=remove_stopwords,
                        normalize_formatting=normalize_formatting,
                        thresholds=thresholds,
                    )
                except Exception as error:
                    st.error(f"Comparison failed: {error}")
                    st.stop()
            st.session_state.result = result
            st.success("Comparison complete. Opening the results dashboard...")
            st.session_state.page = "Results Dashboard"
            st.rerun()


def _highlight_block(result, side: str, text: str) -> str:
    phrase_spans = [
        (start, end, "phrase") for start, end in phrase_highlight_spans(result, side)
    ]
    ngram_spans = [
        (start, end, "ngram") for start, end in ngram_highlight_spans(result, side)
    ]
    return build_highlight_html(text, phrase_spans + ngram_spans)


def _results_page() -> None:
    st.title("Results Dashboard")
    result = st.session_state.get("result")
    if result is None:
        st.info("No comparison has been run yet.")
        if st.button("Go to Document Comparison"):
            st.session_state.page = "Document Comparison"
            st.rerun()
        return

    metrics = result.metrics
    st.caption(f"{result.doc_a_name}  vs  {result.doc_b_name} | Compared: {result.timestamp}")
    if result.requested_n != result.effective_n:
        st.warning(
            f"Requested {result.requested_n}-gram was reduced to {result.effective_n}-gram "
            "because at least one document is shorter."
        )

    cards = [
        _metric_card("Jaccard similarity", f"{metrics.jaccard_similarity:.2f}%", "shared N-grams / union"),
        _metric_card("Matching N-grams (B to A)", f"{metrics.matching_ngram_percentage:.2f}%", "directional measure", "green"),
        _metric_card("Matching text in B", f"{metrics.matching_text_percentage:.2f}%", "de-duplicated word coverage", "amber"),
        _metric_card("Similarity band", metrics.category, "illustrative indicator", "purple"),
    ]
    st.markdown(f'<div class="metric-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    detail_cards = [
        _metric_card("Document A words", str(metrics.doc_a_word_count), result.doc_a_name),
        _metric_card("Document B words", str(metrics.doc_b_word_count), result.doc_b_name),
        _metric_card("Matching phrases", str(metrics.matching_phrase_count), "candidate phrases located"),
        _metric_card("Matching N-grams", str(metrics.matching_ngram_count), f"using {result.effective_n}-gram sets"),
    ]
    st.markdown(f'<div class="metric-grid">{"".join(detail_cards)}</div>', unsafe_allow_html=True)

    chart_col, donut_col = st.columns([3, 2])
    with chart_col:
        figure: go.Figure = similarity_bar_chart(metrics)
        st.plotly_chart(figure, width="stretch")
    with donut_col:
        donut: go.Figure = similarity_donut_chart(metrics)
        st.plotly_chart(donut, width="stretch")

    st.markdown('<div class="note">The three percentages use different definitions and are '
                "shown separately. They are not averaged into one score. The directional "
                "measure can differ from Jaccard similarity because it only considers "
                "Document B's N-grams.</div>", unsafe_allow_html=True)

    if result.frequent_phrases:
        st.plotly_chart(phrase_frequency_chart(result), width="stretch")
    else:
        st.info("No phrase repeats more than once in Document B.")

    st.markdown("### Matching phrases")
    if result.matches:
        phrase_rows = [
            {
                "Matching phrase": record.phrase[:180],
                "Found by": record.found_by,
                "Occurrences in A": record.occurrences_a,
                "Occurrences in B": record.occurrences_b,
                "First A position": f"{record.spans_a[0][0]}-{record.spans_a[0][1]}" if record.spans_a else "-",
                "First B position": f"{record.spans_b[0][0]}-{record.spans_b[0][1]}" if record.spans_b else "-",
            }
            for record in result.matches[:200]
        ]
        st.dataframe(phrase_rows, width="stretch", hide_index=True)
        if len(result.matches) > 200:
            st.caption(f"Showing 200 of {len(result.matches)} matching phrases for readability.")
    else:
        st.info("No matching phrases were found.")

    with st.expander("Common N-grams and positions"):
        gram_rows = []
        for gram, match in list(result.comparison.matches.items())[:150]:
            gram_rows.append(
                {
                    "N-gram": gram,
                    "A occurrences": len(match.positions_a),
                    "B occurrences": len(match.positions_b),
                    "First A token": match.positions_a[0] if match.positions_a else "-",
                    "First B token": match.positions_b[0] if match.positions_b else "-",
                }
            )
        if gram_rows:
            st.dataframe(gram_rows, width="stretch", hide_index=True)
        else:
            st.info("No shared N-grams found.")

    with st.expander("Matching locations in both documents"):
        location_rows = result.location_rows[:300]
        if location_rows:
            st.dataframe(
                [
                    {
                        "Phrase": phrase[:120],
                        "Algorithm": algorithm,
                        "Document": document,
                        "Character range and excerpt": location,
                    }
                    for phrase, algorithm, document, location in location_rows
                ],
                width="stretch",
                hide_index=True,
            )
            if len(result.location_rows) > 300:
                st.caption("Showing the first 300 locations.")
        else:
            st.info("No matching locations found.")

    st.markdown("### Side-by-side highlighted comparison")
    st.markdown(
        '<div class="legend">'
        '<span class="legend-item"><span class="chip phrase"></span>Exact phrase match</span>'
        '<span class="legend-item"><span class="chip ngram"></span>Matching N-gram</span>'
        '<span class="legend-item"><span class="chip plain"></span>Unmatched text</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    doc_col_a, doc_col_b = st.columns(2)
    with doc_col_a:
        st.markdown(f"#### Document A — {escape(result.doc_a_name)}", unsafe_allow_html=True)
        st.markdown(
            f'<div class="doc-panel">{_highlight_block(result, "a", result.original_a)}</div>',
            unsafe_allow_html=True,
        )
    with doc_col_b:
        st.markdown(f"#### Document B — {escape(result.doc_b_name)}", unsafe_allow_html=True)
        st.markdown(
            f'<div class="doc-panel">{_highlight_block(result, "b", result.original_b)}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Download Text Similarity Report")
    report_data = build_report_data(result)
    text_report = generate_text_report(report_data)
    csv_report = generate_csv_report(report_data)
    download_col, csv_col = st.columns(2)
    with download_col:
        st.download_button(
            "Download .txt report",
            data=text_report.encode("utf-8-sig"),
            file_name="text_similarity_report.txt",
            mime="text/plain",
            width="stretch",
        )
    with csv_col:
        st.download_button(
            "Download .csv report",
            data=csv_report.encode("utf-8-sig"),
            file_name="text_similarity_report.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown(
        '<div class="note">Interpretation: these figures measure textual overlap. '
        "They are not a plagiarism verdict and should be checked manually.</div>",
        unsafe_allow_html=True,
    )


def _algorithm_page() -> None:
    st.title("Algorithm Information")
    st.caption("All matching logic is implemented manually with standard Python only.")

    kmp_tab, rk_tab, ngram_tab, similarity_tab, complexity_tab = st.tabs(
        ["KMP", "Rabin-Karp", "N-gram matching", "Jaccard & metrics", "Complexity"]
    )

    with kmp_tab:
        st.markdown("## Knuth-Morris-Pratt (KMP)")
        st.markdown(
            """
            KMP first builds an **LPS array**: for each prefix of the pattern it stores the
            length of the longest proper prefix that is also a suffix. On a mismatch, the
            pattern slides using LPS information instead of comparing the text from the
            beginning again. The text pointer never moves backwards.

            **Example:** pattern `ababaca` has LPS `[0, 0, 1, 2, 3, 0, 1]`.
            Searching `ababcabcabababd` for `ababd` finds a match at index `10`.
            """
        )
        st.code(
            """build_lps(pattern):
    lps = [0] * len(pattern); length = 0; i = 1
    while i < len(pattern):
        if pattern[i] == pattern[length]:
            length += 1; lps[i] = length; i += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[i] = 0; i += 1
    return lps

kmp_search(text, pattern):
    lps = build_lps(pattern); i = 0; j = 0
    while i < len(text):
        if text[i] == pattern[j]: i += 1; j += 1
        elif j > 0: j = lps[j - 1]
        else: i += 1
        if j == len(pattern):
            report(i - j); j = lps[j - 1]""",
            language="text",
        )
        st.markdown("Time: **O(n + m)** per pattern. Space: **O(m)** for the LPS table.")

    with rk_tab:
        st.markdown("## Rabin-Karp")
        st.markdown(
            """
            Rabin-Karp hashes the pattern and each same-length window of the text using a
            polynomial rolling hash. When one character leaves the window and another
            enters, the hash is updated in constant time. A hash match is only a
            *candidate*: the substring is verified character by character, so collisions
            never create false positives.

            **Example:** `hash("ab")` with modulus `1` collides with every other string,
            but verification still returns only the real match positions.
            """
        )
        st.code(
            """pattern_hash = hash(pattern)
window_hash = hash(text[0:m])
for start in range(0, n - m + 1):
    if window_hash == pattern_hash and text[start:start+m] == pattern:
        report(start)
    window_hash = roll(window_hash, outgoing, incoming)""",
            language="text",
        )
        st.markdown(
            "Time: **O(n + m)** average, **O(n × m)** if many collisions require verification. "
            "Space: **O(1)** besides results."
        )

    with ngram_tab:
        st.markdown("## Word-based N-gram matching")
        st.markdown(
            """
            An N-gram is a sequence of N consecutive words. For a 3-gram, the sentence
            `Data science is an interesting field` produces:

            - `Data science is`
            - `science is an`
            - `is an interesting`
            - `an interesting field`

            Shared N-grams are found with Python sets, which gives average **O(1)** lookup.
            Their token positions are merged into regions that become candidate phrases for
            KMP or Rabin-Karp.
            """
        )
        st.code(
            """set_a = {all n-grams of document A}
set_b = {all n-grams of document B}
common = set_a & set_b
for gram in common:
    record positions in A and B""",
            language="text",
        )
        st.markdown("Time: **O((a + b) × n)** to buildgrams, **O(a + b)** average for set intersection.")

    with similarity_tab:
        st.markdown("## Similarity measures")
        st.markdown(
            """
            **Jaccard similarity** = `|A ∩ B| / |A ∪ B| × 100`. It is symmetric and uses
            unique N-gram sets.

            **Matching N-gram percentage** = `|A ∩ B| / |B| × 100`. This is directional:
            it answers "what share of Document B's N-grams also appears in A?" It can be
            very different from Jaccard when documents have different lengths.

            **Matching text percentage** = de-duplicated words in Document B covered by
            identified matching passages / total words in B × 100. Overlapping phrases are
            merged first, so a word is never counted twice.
            """
        )
        st.latex(r"J(A,B) = \frac{|A \cap B|}{|A \cup B|} \times 100")
        st.latex(r"M(B \to A) = \frac{|A \cap B|}{|B|} \times 100")
        st.markdown(
            """
            Categories used by default: 0-15% low, 16-30% moderate, 31-60% high and
            61-100% very high. Boundaries are configurable in the sidebar and are
            illustrative only.
            """
        )

    with complexity_tab:
        st.markdown("## Complexity summary")
        st.markdown(
            """
            | Step | Time | Space |
            |---|---:|---:|
            | Preprocessing | O(L) | O(L) |
            | LPS construction | O(m) | O(m) |
            | KMP search (one phrase) | O(n + m) | O(m) |
            | Rabin-Karp search (one phrase) | O(n + m) average | O(1) |
            | N-gram generation | O((a + b) × k) | O(a + b) |
            | Set intersection | O(a + b) average | O(a + b) |
            | Highlight interval sweep | O(r log r) | O(r) |

            `L` = characters, `n` = text length, `m` = pattern length, `a`/`b` = word counts,
            `k` = chosen N-gram size, `r` = number of highlight ranges.
            """
        )
        st.markdown("The app limits the number of candidate phrases searched so large documents stay responsive.")


def _about_page() -> None:
    st.title("About Project")
    about_tab, scope_tab, limits_tab = st.tabs(["Project", "Scope", "Limitations & future work"])

    with about_tab:
        st.markdown("## Project objectives")
        st.markdown(
            """
            1. Demonstrate classical string matching algorithms in a real application.
            2. Compare two documents without external plagiarism services or AI models.
            3. Preserve original text while reporting precise match locations.
            4. Present several similarity measures separately and explain each one.
            5. Provide a downloadable, clearly worded Text Similarity Report.
            """
        )
        st.markdown("## Problem statement")
        st.markdown(
            """
            Teachers and students often need a quick way to spot shared wording between
            documents. Commercial detectors are opaque, paid or cloud-based. This project
            offers a transparent local alternative that shows exactly which phrases were
            found and how each percentage was calculated.
            """
        )
        st.markdown("## Proposed system")
        st.markdown(
            """
            The system reads text from four input types, preprocesses a comparable copy,
            builds N-gram sets, runs KMP or Rabin-Karp on candidate phrases, merges
            overlapping ranges, and renders results with charts and highlighted documents.
            """
        )
        st.markdown("## System requirements")
        st.markdown(
            """
            - Windows 10/11 with Python 3.9 or newer
            - 4 GB RAM recommended
            - Modern browser for the Streamlit interface
            - No internet connection required after installing dependencies
            """
        )

    with scope_tab:
        st.markdown("## Scope")
        st.markdown(
            """
            - Documents up to several thousand words
            - `.txt`, text-based `.pdf` and `.docx` inputs
            - 2-gram through 5-gram comparison
            - Optional stopword removal and formatting normalization
            - Exact-phrase and N-gram highlighting in both documents
            - `.txt` and `.csv` Text Similarity Reports
            """
        )
        st.markdown("## Methodology")
        st.markdown(
            """
            1. Read and preserve the original text.
            2. Build a same-length normalized mask to keep character offsets.
            3. Tokenize and optionally remove stopwords.
            4. Compare unique N-gram sets and collect positions of shared grams.
            5. Merge adjacent N-gram positions into candidate phrases.
            6. Search candidate phrases with the selected algorithm.
            7. Merge overlapping character ranges and compute metrics.
            8. Display charts, tables, highlights and reports.
            """
        )
        st.markdown("## Result interpretation")
        st.markdown(
            '<div class="note">A high percentage means the texts share wording. It does not '
            "establish authorship, intent or plagiarism. Common technical vocabulary and "
            "quotations can raise similarity legitimately.</div>",
            unsafe_allow_html=True,
        )

    with limits_tab:
        st.markdown("## Limitations")
        st.markdown(
            """
            - Scanned PDFs need OCR before text can be extracted.
            - Paraphrasing that changes most words is not detected well.
            - Very short documents can produce unstable percentages.
            - Stopword removal changes the phrase text shown in tables.
            - Candidate phrase count is bounded to keep the app responsive.
            - Thresholds are illustrative and domain-dependent.
            """
        )
        st.markdown("## Future enhancements")
        st.markdown(
            """
            - OCR support for image-based PDFs
            - Synonym-aware phrase grouping (as a separate, clearly labelled layer)
            - Batch folder comparison and source ranking
            - Export to PDF with annotated pages
            - Configurable stopword lists and phrase length limits
            - Unit-test expansion with large stress documents
            """
        )
        st.markdown("## Conclusion")
        st.markdown(
            """
            This project shows that data structures and algorithms such as LPS tables,
            rolling hashes and hash sets can support a useful text similarity tool without
            relying on paid services or black-box models.
            """
        )


def main() -> None:
    st.set_page_config(
        page_title="Plagiarism Detection Using String Matching",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    _init_state()
    settings = _render_sidebar()

    page = st.session_state.page
    if page == "Home":
        _home_page()
    elif page == "Document Comparison":
        _comparison_page(settings)
    elif page == "Results Dashboard":
        _results_page()
    elif page == "Algorithm Information":
        _algorithm_page()
    elif page == "About Project":
        _about_page()


if __name__ == "__main__":
    main()

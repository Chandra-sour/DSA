# Plagiarism Detection Using String Matching

A complete local Streamlit mini project that compares two documents using manually implemented string matching algorithms: Knuth-Morris-Pratt (KMP), Rabin-Karp and word-based N-gram matching. The project is intended for a university-level Data Structures and Algorithms demonstration. It does not use paid APIs, external plagiarism services, cloud AI or machine learning models.

---

## 1. Abstract

Academic text similarity detection can be introduced with classical string matching and set operations. This application accepts direct text, `.txt`, `.pdf` and `.docx` documents, preprocesses a comparable copy while preserving the original text, finds shared word N-grams, searches candidate phrases with KMP or Rabin-Karp, merges overlapping matches and reports similarity through separate, explained metrics. Results include side-by-side highlighted documents, charts, matching phrase tables, match locations and a downloadable **Text Similarity Report**. Similarity bands are configurable illustrative indicators and are never presented as a plagiarism verdict.

---

## 2. Introduction

Copying text between assignments, notes and reports is a common academic problem. Automated tools can help a teacher identify passages worth reviewing, but most commercial tools hide their method. This project makes the process transparent: every percentage comes from a clearly defined operation on N-gram sets or matched word positions.

The frontend is built with Streamlit, charts with Plotly, and document extraction with `pypdf` and `python-docx`. All matching algorithms are implemented from scratch in Python.

---

## 3. Problem Statement

Teachers and students need a fast way to compare two documents without uploading sensitive text to an external service. A useful local tool should:

- accept several common document formats;
- tolerate capitalization, whitespace and punctuation differences;
- locate matching phrases precisely in both documents;
- avoid double counting overlapping phrases;
- display multiple similarity measures separately;
- produce a readable report without claiming a confirmed verdict.

---

## 4. Objectives

1. Implement KMP, Rabin-Karp and N-gram matching without ready-made plagiarism libraries.
2. Build a user-friendly Streamlit dashboard with five clear sections.
3. Preserve original documents for accurate highlighting.
4. Compute Jaccard similarity, directional matching N-gram percentage and matching text percentage.
5. Merge overlapping ranges so repeated matches do not inflate coverage.
6. Provide sample documents, unit tests and downloadable reports.
7. Explain the algorithms, complexity and limitations for academic presentation.

---

## 5. Existing System

Traditional manual review is slow and inconsistent. Simple word-count comparison ignores word order and repeated phrases. Ready-made online detectors require internet access, may be paid, and usually do not expose which algorithm produced a result. They also raise privacy concerns because documents leave the local machine.

---

## 6. Proposed System

The proposed system performs all processing locally:

1. Read direct text or an uploaded `.txt`, `.pdf` or `.docx` file.
2. Build a normalized copy of each document with the same character length as the original.
3. Tokenize words, optionally remove English stopwords and optionally fold formatting differences.
4. Generate word N-grams of size 2, 3, 4 or 5 and compare their sets.
5. Use shared N-grams to build candidate phrases.
6. Locate each candidate phrase with KMP or Rabin-Karp; N-gram only mode is also available.
7. Merge overlapping character ranges and map them back to the original text.
8. Calculate metrics, draw charts, render highlights and generate a Text Similarity Report.

---

## 7. System Requirements

### Hardware

- Windows 10 or 11
- 1 GHz or faster processor
- 4 GB RAM recommended
- Any modern web browser

### Software

- Python 3.9 or newer
- pip
- Internet access only for the initial dependency installation
- Dependencies listed in `requirements.txt`

---

## 8. Project Structure

```text
plagiarism-detection/
├── app.py
├── requirements.txt
├── README.md
├── pytest.ini
├── run_project.bat
├── .gitignore
├── algorithms/
│   ├── __init__.py
│   ├── kmp.py
│   ├── rabin_karp.py
│   ├── ngram_matching.py
│   └── utils.py
├── preprocessing/
│   ├── __init__.py
│   └── text_cleaner.py
├── similarity/
│   ├── __init__.py
│   ├── similarity_calculator.py
│   └── analysis.py
├── document_processing/
│   ├── __init__.py
│   └── file_reader.py
├── visualization/
│   ├── __init__.py
│   ├── charts.py
│   └── highlight.py
├── reports/
│   ├── __init__.py
│   └── report_generator.py
├── tests/
│   ├── test_kmp.py
│   ├── test_rabin_karp.py
│   ├── test_ngram.py
│   ├── test_similarity.py
│   ├── test_preprocessing.py
│   ├── test_analysis.py
│   ├── test_visualization.py
│   └── test_reports_and_reader.py
└── sample_documents/
    ├── document_a.txt
    └── document_b.txt
```

---

## 9. Installation and Execution on Windows

Open Command Prompt or PowerShell in the project folder.

### Option A: Direct installation

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

If `streamlit` is not recognized, use:

```bash
python -m streamlit run app.py
```

### Option B: Isolated virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

### Option C: Launcher script

Double-click `run_project.bat`, or run:

```bash
run_project.bat
```

The browser opens at `http://localhost:8501`. Stop the server with `Ctrl+C` in the terminal.

### Running tests

```bash
python -m pytest -q
```

All tests should pass. The suite covers identical, different, partial, capitalized, extra-space, punctuation-different, empty, very short, repeated and position-shifted documents.

---

## 10. Methodology

### 10.1 Input stage

`document_processing/file_reader.py` reads `.txt`, `.pdf` and `.docx` files from Streamlit upload objects or local paths. Unsupported file types and unreadable files return user-friendly errors instead of crashing the app.

### 10.2 Preprocessing stage

`preprocessing/text_cleaner.py` creates a masked string the same length as the original:

- letters are lower-cased;
- accents, smart quotes and dash variants are folded when normalization is enabled;
- punctuation becomes whitespace;
- whitespace runs collapse to single spaces during tokenization;
- English stopwords are removed only when the user enables that option;

Each token stores its start and end offsets in the original document, allowing highlights to appear over untouched text.

### 10.3 Matching stage

Shared N-grams identify candidate regions. KMP or Rabin-Karp then searches those candidate phrases in both normalized documents. Character spans are mapped back to original offsets, and overlapping spans are merged.

### 10.4 Reporting stage

The dashboard displays metric cards, a bar chart, a doughnut chart, phrase tables, location tables and highlighted documents. Reports are generated in `.txt` and `.csv` formats with the title **Text Similarity Report**.

---

## 11. Algorithm Explanations

### 11.1 Knuth-Morris-Pratt (KMP)

KMP builds an LPS array where `lps[i]` is the length of the longest proper prefix of `pattern[:i+1]` that is also a suffix of that prefix. When a mismatch occurs, the pattern shifts using LPS information and the text pointer never moves backward.

**Example**

- Pattern: `ababaca`
- LPS: `[0, 0, 1, 2, 3, 0, 1]`
- Searching `ababcabcabababd` for `ababd` returns `[10]`.

**Pseudocode**

```text
build_lps(pattern):
    lps = [0] * len(pattern)
    length = 0
    i = 1
    while i < len(pattern):
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1
    return lps

kmp_search(text, pattern):
    lps = build_lps(pattern)
    i = 0
    j = 0
    while i < len(text):
        if text[i] == pattern[j]:
            i += 1
            j += 1
        elif j > 0:
            j = lps[j - 1]
        else:
            i += 1
        if j == len(pattern):
            report(i - j)
            j = lps[j - 1]
```

### 11.2 Rabin-Karp

Rabin-Karp computes a polynomial rolling hash for the pattern and for each text window of the same length. A hash hit is verified character by character, so collisions never produce false positives.

**Pseudocode**

```text
pattern_hash = polynomial_hash(pattern)
window_hash = polynomial_hash(text[0:m])
for start in range(0, n - m + 1):
    if window_hash == pattern_hash and text[start:start+m] == pattern:
        report(start)
    window_hash = roll_hash(window_hash, outgoing_char, incoming_char)
```

The test suite deliberately uses modulus `1` so every hash collides; correct verification still returns only real matches.

### 11.3 Word-based N-gram matching

An N-gram is N consecutive words. For `Data science is an interesting field`, the 3-grams are:

```text
Data science is
science is an
is an interesting
an interesting field
```

Python sets store the N-grams of both documents. The intersection gives shared phrases and their token positions. Adjacent or overlapping positions merge into longer candidate phrases.

### 11.4 Similarity measures

| Measure | Formula | Meaning |
|---|---|---|
| Jaccard similarity | `|A ∩ B| / |A ∪ B| × 100` | Symmetric overlap of unique N-gram sets |
| Matching N-gram percentage | `|A ∩ B| / |B| × 100` | Directional: share of Document B's N-grams found in A |
| Matching text percentage | unique covered words in B / total words in B × 100 | Portion of the suspected document inside matched passages |

Overlapping matched phrases are merged before counting covered words, so the third measure cannot be inflated by duplicate spans. The measures are displayed separately and are never combined into a single unexplained score.

---

## 12. System Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit Dashboard]
    UI --> FR[File Reader / Direct Text]
    FR --> P[Preprocessing]
    P --> NG[N-gram Generator]
    NG --> CMP[Set Comparison]
    CMP --> CAND[Candidate Phrases]
    CAND --> SEARCH{KMP or Rabin-Karp}
    SEARCH --> MERGE[Merge & Map Spans]
    MERGE --> MET[Similarity Metrics]
    MET --> VIZ[Charts & Highlights]
    MET --> REP[Text Similarity Report]
    VIZ --> UI
    REP --> UI
```

---

## 13. Flowchart

```mermaid
flowchart TD
    A[Start] --> B[Choose Home or Document Comparison]
    B --> C[Provide Document A and Document B]
    C --> D{Text or file upload?}
    D -->|Text| E[Use pasted text]
    D -->|File| F[Read txt, pdf or docx]
    E --> G[Preprocess comparable copy]
    F --> G
    G --> H[Generate word N-grams]
    H --> I[Find shared N-grams]
    I --> J[Build candidate phrases]
    J --> K{Algorithm selected}
    K -->|KMP| L[LPS search]
    K -->|Rabin-Karp| M[Rolling hash search]
    K -->|N-gram only| N[Use N-gram positions]
    L --> O[Merge overlapping ranges]
    M --> O
    N --> O
    O --> P[Calculate separate metrics]
    P --> Q[Show charts, tables and highlights]
    Q --> R[Download Text Similarity Report]
    R --> S[End]
```

---

## 14. Data Flow Diagram

```mermaid
flowchart TD
    ExternalUser[User] --> Input[Document Input]
    Input --> Reader[File Reader]
    Reader --> Raw[(Original Text)]
    Raw --> Cleaner[Text Cleaner]
    Cleaner --> Tokens[(Tokens + Positions)]
    Tokens --> Ngrams[N-gram Module]
    Ngrams --> Shared[(Shared N-grams)]
    Shared --> Search[KMP / Rabin-Karp]
    Search --> Spans[(Matched Character Spans)]
    Spans --> Metrics[Similarity Calculator]
    Spans --> Highlight[HTML Highlighter]
    Metrics --> Charts[Plotly Charts]
    Metrics --> Report[Report Generator]
    Charts --> Dashboard[Streamlit Dashboard]
    Highlight --> Dashboard
    Report --> Dashboard
```

---

## 15. Time and Space Complexity

Let `L` be characters, `n` the text length, `m` the pattern length, `a` and `b` the word counts of documents A and B, `k` the N-gram size and `r` the number of highlight ranges.

| Operation | Time | Space |
|---|---:|---:|
| Preprocessing | O(L) | O(L) |
| LPS construction | O(m) | O(m) |
| KMP search for one phrase | O(n + m) | O(m) |
| Rabin-Karp search for one phrase | O(n + m) average, O(n × m) worst case | O(1) |
| N-gram generation | O((a + b) × k) | O(a + b) |
| Set intersection | O(a + b) average | O(a + b) |
| Highlight interval sweep | O(r log r) | O(r) |

The number of candidate phrases is bounded so documents with several thousand words remain responsive.

---

## 16. Results and Screenshots Instructions

1. Run `streamlit run app.py`.
2. Open the Home page and click **Start comparison**.
3. Click **Load sample A** and **Load sample B**, then click **Compare Documents**.
4. On the Results Dashboard, capture screenshots of:
   - metric cards and bar/doughnut charts;
   - the repeated-phrase chart;
   - the matching phrase and location tables;
   - side-by-side highlighted documents;
   - the download buttons.
5. Download the `.txt` and `.csv` reports and attach a short extract in the project file.
6. Try changing N-gram size from 2 to 5 and observe how Jaccard similarity changes.
7. Enable stopword removal and compare the difference.
8. Change the sidebar thresholds and verify that the similarity band label changes.

---

## 17. Testing

The test suite includes the required cases:

1. Two identical documents
2. Two completely different documents
3. Partially copied text
4. Different capitalization
5. Extra spaces
6. Punctuation differences
7. Empty documents
8. Very short documents
9. Repeated matching phrases
10. Matching phrases at different positions

Run:

```bash
python -m pytest -q
```

Expected output ends with a line such as `43 passed`.

---

## 18. Limitations

- Scanned or image-only PDFs require OCR before comparison.
- Heavy paraphrasing with different vocabulary is not detected reliably.
- Very short documents may produce unstable percentages.
- The candidate phrase list is bounded for performance.
- Stopword removal changes the wording displayed in phrase tables.
- Similarity thresholds are illustrative and depend on subject and context.
- Common quotations and technical terminology can produce high legitimate similarity.

---

## 19. Future Scope

- Add OCR support for scanned PDFs.
- Compare one reference against many suspected documents in batch mode.
- Add configurable stopword and phrase-length profiles.
- Export annotated comparisons to PDF.
- Add source ranking for multiple files in a folder.
- Add synonym grouping as a clearly separate, optional layer.
- Expand stress tests with very long documents.

---

## 20. Conclusion

The project demonstrates that practical text similarity detection can be built with standard Python and classical algorithms. KMP and Rabin-Karp provide precise phrase locations, N-gram sets provide fast candidate discovery, and interval merging prevents double counting. Separate metrics and readable reports make the result transparent and suitable for academic review. Similarity is presented as evidence for human inspection, never as an automatic plagiarism verdict.

---

## 21. References

1. Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest and Clifford Stein. *Introduction to Algorithms*. MIT Press.
2. Donald E. Knuth, James H. Morris Jr. and Vaughan R. Pratt. *Fast Pattern Matching in Strings*. SIAM Journal on Computing, 1977.
3. Richard M. Karp and Michael O. Rabin. *Efficient Randomized Pattern-Matching Algorithms*. IBM Journal of Research and Development, 1987.
4. Paul Jaccard. *Étude comparative de la distribution florale*. Bulletin de la Société Vaudoise des Sciences Naturelles, 1901.
5. Streamlit documentation. https://docs.streamlit.io
6. Plotly Python graphing documentation. https://plotly.com/python
7. pypdf documentation. https://pypdf.readthedocs.io
8. python-docx documentation. https://python-docx.readthedocs.io
9. Python documentation. https://docs.python.org/3

---

## 22. Viva Preparation Points

- **Why N-grams first?** They quickly reduce the search space to phrases that actually occur in both documents.
- **Why verify Rabin-Karp hash hits?** Different strings can produce the same hash; direct comparison prevents false positives.
- **Why is KMP linear?** The LPS table lets the pattern slide without rechecking matched characters.
- **Why show three percentages?** They answer different questions and should not be averaged into one unexplained score.
- **Why map spans back to original text?** Highlighting normalized text would hide capitalization and punctuation differences and reduce readability.
- **Why merge overlaps?** A word inside two matching phrases must contribute only once to matching text percentage.
- **Is the result a verdict?** No. It is a Text Similarity Report that supports manual review.

from preprocessing.text_cleaner import process_text, remove_stopwords, tokenize


def test_lowercase_punctuation_and_whitespace_handling():
    original = "  Data   Science!!  Data\tScience.  "
    processed = process_text(original)
    assert original.startswith("  Data")
    assert processed.words == ["data", "science", "data", "science"]
    assert processed.cleaned_text == "data science data science"
    assert processed.word_count == 4


def test_stopword_removal_is_optional():
    text = "The data is in the table"
    assert process_text(text).words == ["the", "data", "is", "in", "the", "table"]
    assert process_text(text, remove_stopwords_enabled=True).words == ["data", "table"]
    assert remove_stopwords(["the", "data", "is"]) == ["data"]


def test_formatting_normalization_folds_cases_and_dashes():
    assert process_text("Rabin-Karp and RABIN KARP").words == [
        "rabin",
        "karp",
        "and",
        "rabin",
        "karp",
    ]
    assert process_text("Don't stop", normalize_formatting=True).words == ["dont", "stop"]


def test_token_offsets_point_into_the_original_text():
    original = "Hello,   World!"
    processed = process_text(original)
    assert [token.text for token in processed.tokens] == ["hello", "world"]
    assert original[processed.tokens[0].start : processed.tokens[0].end] == "Hello"
    assert original[processed.tokens[1].start : processed.tokens[1].end] == "World"


def test_empty_text_and_helper_functions():
    assert process_text("").is_empty
    assert tokenize("One, two!") == ["one", "two"]

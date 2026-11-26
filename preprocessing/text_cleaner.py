"""Text preprocessing for the plagiarism detector.

The original document is never modified.  ``process_text`` builds a *masked*
version of the input that has exactly the same length as the original: every
letter is lower-cased, accents are folded to plain ASCII letters and every
character that is not a letter, digit, apostrophe or hyphen is replaced by a
space.  Because the mask has the same length as the input, every token keeps
the character offsets of the original text.  Those offsets are later used to
highlight matches inside the untouched original document.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import List, Tuple

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because
    been before being below between both but by can could did do does doing
    down during each few for from further had has have having he her here
    hers herself him himself his how i if in into is it its itself just me
    more most my myself no nor not now of off on once only or other ought our
    ours ourselves out over own same she should so some such than that the
    their theirs them themselves then there these they this those through to
    too under until up very was we were what when where which while who whom
    why will with you your yours yourself yourselves
    """.split()
)

_PUNCTUATION_NORMALIZERS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": " ",
    "\u2014": " ",
    "\u2015": " ",
    "\u2212": " ",
    "-": " ",
    "\u00a0": " ",
    "\u200b": " ",
    "\ufeff": " ",
}

_ACCENT_MAP = {}
for _code in range(0x00C0, 0x0180):
    _char = chr(_code)
    _decomposed = unicodedata.normalize("NFKD", _char)
    if (
        len(_decomposed) == 2
        and unicodedata.combining(_decomposed[1])
        and _decomposed[0].isascii()
        and _decomposed[0].isalpha()
    ):
        _ACCENT_MAP[_char] = _decomposed[0].lower()
for _char, _base in {
    "à": "a", "á": "a", "â": "a", "ã": "a", "ä": "a", "å": "a",
    "ç": "c", "è": "e", "é": "e", "ê": "e", "ë": "e",
    "ì": "i", "í": "i", "î": "i", "ï": "i",
    "ñ": "n", "ò": "o", "ó": "o", "ô": "o", "õ": "o", "ö": "o",
    "ù": "u", "ú": "u", "û": "u", "ü": "u",
    "ý": "y", "ÿ": "y",
}.items():
    _ACCENT_MAP[_char] = _base

_TOKEN_PATTERN = re.compile(r"\S+")


@dataclass(frozen=True)
class Token:
    """One cleaned word plus its position in the *original* document."""

    text: str
    start: int
    end: int


@dataclass
class ProcessedText:
    """Result of preprocessing: a comparable string and positional tokens."""

    cleaned_text: str = ""
    tokens: List[Token] = field(default_factory=list)
    _offsets: List[int] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.rebuild_offsets()

    def rebuild_offsets(self) -> None:
        """Precompute the start index of every token inside ``cleaned_text``."""
        offsets = []
        cursor = 0
        for token in self.tokens:
            offsets.append(cursor)
            cursor += len(token.text) + 1
        self._offsets = offsets

    @property
    def words(self) -> List[str]:
        return [token.text for token in self.tokens]

    @property
    def word_count(self) -> int:
        return len(self.tokens)

    @property
    def is_empty(self) -> bool:
        return self.word_count == 0

    def char_span_to_token_span(self, start: int, end: int) -> Tuple[int, int]:
        """Map a [start, end) range in ``cleaned_text`` to token indices."""
        if not self._offsets or end <= start:
            return (0, 0)
        first = max(0, bisect_right(self._offsets, start) - 1)
        last = bisect_right(self._offsets, end - 1) - 1
        if last < first:
            last = first
        return (first, min(last + 1, len(self.tokens)))

    def token_span_to_original(self, start: int, end: int) -> Tuple[int, int]:
        """Map token indices to character offsets in the original document."""
        if not self.tokens or end <= start:
            return (0, 0)
        start = max(0, min(start, len(self.tokens) - 1))
        end = max(start + 1, min(end, len(self.tokens)))
        return (self.tokens[start].start, self.tokens[end - 1].end)

    def char_span_to_original(self, start: int, end: int) -> Tuple[int, int]:
        first, last = self.char_span_to_token_span(start, end)
        return self.token_span_to_original(first, last)

    def original_span_to_token_span(self, start: int, end: int) -> Tuple[int, int]:
        """Map character offsets in the original text back to token indices."""
        if not self.tokens or end <= start:
            return (0, 0)
        starts = [token.start for token in self.tokens]
        first = max(0, bisect_right(starts, start) - 1)
        last = bisect_right(starts, end - 1) - 1
        if last < first:
            last = first
        return (first, min(last + 1, len(self.tokens)))


def to_lowercase(text: str) -> str:
    """Step 1 of preprocessing: lower-case conversion."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Step 2 of preprocessing: punctuation becomes whitespace."""
    return re.sub(r"[^\w\s]", " ", text)


def normalize_whitespace(text: str) -> str:
    """Step 3 of preprocessing: collapse every whitespace run to one space."""
    return " ".join(text.split())


def tokenize(text: str) -> List[str]:
    """Step 4 of preprocessing: split text into word tokens."""
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def remove_stopwords(words: List[str]) -> List[str]:
    """Step 5 of preprocessing: drop common words (optional)."""
    return [word for word in words if word not in STOPWORDS]


def clean_word(raw_word: str) -> str:
    """Normalise one token: fold apostrophes/hyphens, e.g. "don't" -> "dont"."""
    return raw_word.replace("'", "").replace("-", "").strip()


def build_mask(text: str, normalize_formatting: bool = True) -> str:
    """Build a same-length, lower-case, punctuation-free mask of ``text``."""
    masked_chars = []
    for char in text:
        if normalize_formatting:
            char = _PUNCTUATION_NORMALIZERS.get(char, char)
            char = _ACCENT_MAP.get(char, char)
        lowered = char.lower()
        if lowered.isascii() and (lowered.isalnum() or lowered in "'-"):
            masked_chars.append(lowered)
        else:
            masked_chars.append(" ")
    return "".join(masked_chars)


def process_text(
    text: str,
    remove_stopwords_enabled: bool = False,
    normalize_formatting: bool = True,
) -> ProcessedText:
    """Full preprocessing pipeline.

    Args:
        text: Original document text (left untouched).
        remove_stopwords_enabled: Whether common English words are dropped.
        normalize_formatting: Whether quotes, dashes and accents are folded.

    Returns:
        A :class:`ProcessedText` holding the comparable string and the
        positional word tokens needed for highlighting.
    """
    if not text:
        return ProcessedText()

    masked = build_mask(text, normalize_formatting)
    tokens: List[Token] = []
    for match in _TOKEN_PATTERN.finditer(masked):
        word = clean_word(match.group())
        if not word:
            continue
        if remove_stopwords_enabled and word in STOPWORDS:
            continue
        tokens.append(Token(word, match.start(), match.end()))

    cleaned_text = " ".join(token.text for token in tokens)
    return ProcessedText(cleaned_text=cleaned_text, tokens=tokens)


def preprocess_for_matching(
    text: str,
    remove_stopwords_enabled: bool = False,
    normalize_formatting: bool = True,
) -> ProcessedText:
    """Alias used by the analysis pipeline (kept explicit for readability)."""
    return process_text(text, remove_stopwords_enabled, normalize_formatting)

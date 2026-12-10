"""Text model shared with the Rust core (`lmk-core`).

Python's `re` has no \\p{Script=...}; CONTINUA is approximated with the main
code-point blocks of the listed scripts (Han, Hiragana, Katakana, Thai, Lao,
Khmer, Myanmar, Tibetan).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

APOSTROPHES = "'’"

_CONTINUA_RANGES: tuple[tuple[int, int], ...] = (
    # Han
    (0x2E80, 0x2EFF), (0x2F00, 0x2FDF), (0x3005, 0x3005), (0x3007, 0x3007),
    (0x3021, 0x3029), (0x3038, 0x303B), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF), (0x20000, 0x2A6DF), (0x2A700, 0x2EBEF), (0x2F800, 0x2FA1F),
    (0x30000, 0x3134F),
    # Hiragana
    (0x3041, 0x3096), (0x309D, 0x309F), (0x1B001, 0x1B11F),
    # Katakana
    (0x30A1, 0x30FA), (0x30FD, 0x30FF), (0x31F0, 0x31FF), (0x32D0, 0x32FE),
    (0x3300, 0x3357), (0xFF66, 0xFF6F), (0xFF71, 0xFF9D),
    # Thai
    (0x0E01, 0x0E3A), (0x0E40, 0x0E5B),
    # Lao
    (0x0E81, 0x0EDF),
    # Tibetan
    (0x0F00, 0x0FFF),
    # Myanmar
    (0x1000, 0x109F), (0xA9E0, 0xA9FE), (0xAA60, 0xAA7F),
    # Khmer
    (0x1780, 0x17FF), (0x19E0, 0x19FF),
)

_FOLD_EXTRA = {"ł": "l", "ø": "o", "đ": "d", "ı": "i", "ß": "s", "æ": "a", "œ": "o"}


def is_continua(c: str) -> bool:
    cp = ord(c)
    return any(lo <= cp <= hi for lo, hi in _CONTINUA_RANGES)


def is_word_char(c: str) -> bool:
    """WORD_CHAR: letters, marks, digits (\\p{N}), apostrophes, hyphen (word-internal)."""
    return c in APOSTROPHES or c == "-" or unicodedata.category(c)[0] in "LMN"


def is_word_body_char(c: str) -> bool:
    """A char that can belong to a `words`-mode word: WORD_CHAR and not CONTINUA."""
    return is_word_char(c) and not is_continua(c)


def fold(c: str) -> str:
    """Standard character fold: lower-case, NFD, drop combining marks, extra mappings."""
    out = []
    for ch in c.lower():
        ch = _FOLD_EXTRA.get(ch, ch)
        for d in unicodedata.normalize("NFD", ch):
            if not unicodedata.combining(d):
                out.append(d)
    return "".join(out)


def split_current_word(text: str) -> tuple[str, str]:
    """Split text before the caret into (context, current_word)."""
    i = len(text)
    while i > 0 and is_word_body_char(text[i - 1]):
        i -= 1
    # strip leading apostrophes / hyphens off the run (they become context)
    while i < len(text) and (text[i] in APOSTROPHES or text[i] == "-"):
        i += 1
    return text[:i], text[i:]


@dataclass(frozen=True)
class WordSpan:
    start: int
    end: int
    text: str


def segment_words(text: str) -> list[WordSpan]:
    """All words of `text`: maximal runs of non-CONTINUA WORD_CHARs, leading
    apostrophes stripped. Each span's context is text[:start]."""
    spans: list[WordSpan] = []
    i, n = 0, len(text)
    while i < n:
        if not is_word_body_char(text[i]):
            i += 1
            continue
        j = i
        while j < n and is_word_body_char(text[j]):
            j += 1
        s = i
        while s < j and (text[s] in APOSTROPHES or text[s] == "-"):
            s += 1
        e = j
        while e > s and text[e - 1] == "-":  # a hyphen only joins word parts
            e -= 1
        if s < e:
            spans.append(WordSpan(s, e, text[s:e]))
        i = j
    return spans


def last_non_ws(text: str) -> str | None:
    for c in reversed(text):
        if not c.isspace():
            return c
    return None


def is_chunks_context(context: str, taps: list) -> bool:
    """Server mode rule: chunks iff taps empty and last non-ws char of context is CONTINUA."""
    c = last_non_ws(context)
    return not taps and c is not None and is_continua(c)

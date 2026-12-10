import unicodedata

import pytest

from lmk_eval.corpus import ALL_LANGS, CHUNK_LANGS, WORD_LANGS, load_corpus
from lmk_eval.text import fold, is_chunks_context, segment_words, split_current_word


def words(s: str) -> list[str]:
    return [w.text for w in segment_words(s)]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I'm running late, can't you?", ["I'm", "running", "late", "can't", "you"]),
        ("'tis fine", ["tis", "fine"]),
        ("rock 'n' roll", ["rock", "n'", "roll"]),
        ("l'homme d'affaires", ["l'homme", "d'affaires"]),
        ("Est-ce que tu viens ?", ["Est-ce", "que", "tu", "viens"]),  # hyphen is word-internal
        ("¿Me guardas un sitio?", ["Me", "guardas", "un", "sitio"]),
        ("meet at 3pm, ok", ["meet", "at", "3pm", "ok"]),
        ("dzień, Źle łóżku", ["dzień", "Źle", "łóżku"]),
        ("we’re here", ["we’re", "here"]),
        ("我今天 hello", ["hello"]),
        ("abc我def", ["abc", "def"]),
        ("  ...  ", []),
    ],
)
def test_segment_words(text, expected):
    assert words(text) == expected


def test_segment_spans_give_context():
    s = "Hello, world!"
    spans = segment_words(s)
    assert [(s[: w.start], w.text) for w in spans] == [("", "Hello"), ("Hello, ", "world")]


def test_combining_marks_are_word_chars():
    s = unicodedata.normalize("NFD", "café au lait")
    assert words(s)[0] == s[:5]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hello wor", ("Hello ", "wor")),
        ("Hello ", ("Hello ", "")),
        ("", ("", "")),
        ("say 'hi", ("say '", "hi")),
        ("can't", ("", "can't")),
        ("我想wo", ("我想", "wo")),
        ("我想", ("我想", "")),
    ],
)
def test_split_current_word(text, expected):
    assert split_current_word(text) == expected


def test_chunks_context():
    assert is_chunks_context("我今天 ", [])
    assert is_chunks_context("我今天", [])
    assert not is_chunks_context("我今天", [{"keys": [["a", 0.0]], "src": "exact"}])
    assert not is_chunks_context("hello ", [])
    assert not is_chunks_context("我今天，", [])  # full-width comma is not CONTINUA
    assert not is_chunks_context("", [])
    assert is_chunks_context("สวัสดี", [])  # Thai


@pytest.mark.parametrize(
    "c,f",
    [("é", "e"), ("É", "e"), ("ł", "l"), ("ß", "s"), ("ș", "s"), ("Ț", "t"), ("œ", "o"), ("æ", "a"),
     ("ø", "o"), ("đ", "d"), ("ı", "i"), ("ń", "n"), ("ż", "z"), ("a", "a"), ("1", "1"), (",", ",")],
)
def test_fold(c, f):
    assert fold(c) == f


def test_corpora_load():
    for lang in ALL_LANGS:
        sents = load_corpus(lang)
        assert len(sents) >= (10 if lang in CHUNK_LANGS else 25), lang
        for s in sents:
            assert s == unicodedata.normalize("NFC", s)
    for lang in WORD_LANGS:
        assert sum(len(segment_words(s)) for s in load_corpus(lang)) > 150


def test_corpus_diacritics():
    ro = "".join(load_corpus("ro"))
    for c in "șțăâîȘȚĂÂÎ"[:5]:
        assert c in ro, c
    assert "ş" not in ro and "ţ" not in ro  # comma-below, not cedilla
    pl = "".join(load_corpus("pl")).lower()
    for c in "łżśćęąńóź":
        assert c in pl, c
    zh = load_corpus("zh")
    assert all(not segment_words(s) for s in zh)  # pure CONTINUA text + punctuation

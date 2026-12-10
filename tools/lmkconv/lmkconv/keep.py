"""Kept-token tables for the trimmed output head (``lex50k+run1`` recipe for the Qwen3 vocabulary).

kept(selection) = always | OR over the selected languages of lang(code):

* ``always``: single-byte tokens, tokens that are not valid UTF-8 on their own (partial
  characters), tokens without a letter (digits, punctuation, whitespace, symbols, emoji) and
  ``<|endoftext|>``: any string stays spellable;
* ``lang(code)``: tokens of the canonical tokenizations of the lexicon's top-50k words
  (``shared/lexicon``, as " w", "w", " W", "W"), plus every token seen in the language's
  running text (Tatoeba train split); zh (no lexicon) uses running text only.

Written as bitmaps: ``keep/<name>.bin``, ``ceil(vocab/8)`` bytes, bit ``i`` (LSB first) = id
``i`` kept. Together with the typed literal's tokens, this recipe matches full-vocabulary
accuracy across evaluation and typo benchmarks while trimming the output head.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import regex
from tokenizers import Tokenizer

from .calib import CALIB_LANGS, REPO, TATOEBA, read_lines
from .tokbin import byte_decoder

LETTER = regex.compile(r"\p{L}")
VALID = 151644
LEX_TOP = 50_000


def _encode(tk: Tokenizer, texts: list[str]) -> list[list[int]]:
    return [e.ids for e in tk.encode_batch(texts, add_special_tokens=False)]


def token_bytes(tokenizer_json: Path) -> dict[int, bytes]:
    tj = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    dec = byte_decoder()
    return {int(i): bytes(dec[c] for c in s) for s, i in tj["model"]["vocab"].items()}


def always(vocab: int, tb: dict[int, bytes], eos: int) -> np.ndarray:
    keep = np.zeros(vocab, bool)
    for i, b in tb.items():
        if len(b) == 1:
            keep[i] = True
            continue
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            keep[i] = True
            continue
        if not LETTER.search(s):
            keep[i] = True
    keep[eos] = True
    return keep


def lang_set(vocab: int, tk: Tokenizer, code: str, tatoeba: Path) -> np.ndarray:
    keep = np.zeros(vocab, bool)
    lex = REPO / "shared" / "lexicon" / f"{code}.tsv.gz"
    if lex.is_file():
        with gzip.open(lex, "rt", encoding="utf-8") as f:
            rows = [ln.rstrip("\n").split("\t") for ln in f]
        rows = [(r[0], int(r[1])) for r in rows if len(r) >= 2 and r[1].isdigit()]
        rows.sort(key=lambda r: -r[1])
        variants = []
        for w, _ in rows[:LEX_TOP]:
            cap = w[:1].upper() + w[1:]
            variants += [" " + w, w]
            if cap != w:
                variants += [" " + cap, cap]
        for ids in _encode(tk, variants):
            keep[ids] = True
    train = tatoeba / f"{code}.train.txt"
    if train.is_file():
        for ids in _encode(tk, read_lines(train)):
            keep[ids] = True
    keep[VALID:] = False
    return keep


def build(tokenizer_json: Path, out: Path, vocab: int, eos: int, tatoeba: Path = TATOEBA) -> dict[str, dict]:
    tk = Tokenizer.from_file(str(tokenizer_json))
    tk.encode_special_tokens = True
    tb = token_bytes(tokenizer_json)
    out.mkdir(parents=True, exist_ok=True)
    sets = {"always": always(vocab, tb, eos)}
    for code in CALIB_LANGS:
        sets[code] = lang_set(vocab, tk, code, tatoeba)
    info = {}
    for name, keep in sets.items():
        (out / f"{name}.bin").write_bytes(np.packbits(keep, bitorder="little").tobytes())
        info[name] = {"path": f"keep/{name}.bin", "ids": int(keep.sum())}
    for combo in (["en"], ["en", "ro"], ["en", "fr", "de", "es"], [c for c in CALIB_LANGS if c != "zh"]):
        k = sets["always"].copy()
        for c in combo:
            k |= sets[c]
        info["selection:" + ("+".join(combo) if len(combo) < 5 else "all22")] = {"ids": int(k.sum())}
    return info

"""Corpus loading: one sentence per line, '#' comment lines and blank lines ignored."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from . import CORPUS_DIR

WORD_LANGS = ["en", "fr", "de", "es", "it", "pt", "ro", "pl", "nl"]
CHUNK_LANGS = ["zh"]
MIXED_LANGS = ["en_ro"]
ALL_LANGS = WORD_LANGS + CHUNK_LANGS


def load_corpus(lang: str, corpus_dir: Path | None = None) -> list[str]:
    path = (corpus_dir or CORPUS_DIR) / f"{lang}.txt"
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = unicodedata.normalize("NFC", line.strip())
        if line and not line.startswith("#"):
            out.append(line)
    return out

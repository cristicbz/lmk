"""Text data: native prompt headers, calibration documents (GPTQ) and held-out documents (BPB).

* Headers come from ``shared/languages.json`` (``prompt`` + "\\n").
* Calibration: Tatoeba *train* splits (``build/tatoeba/<code>.train.txt``):
  ``long``: ``docs_per_lang`` documents of ``doc_tokens`` (512) tokens per language (header +
  newline-joined sentences, taken from the end of the split); ``short``: keyboard-like
  contexts, header + a few space-joined sentences cut at 64 tokens (from the start of the
  split, disjoint from ``long``); ``mix`` (default) = long:4 + short:32.
* Held-out: ``eval/corpus/<code>.txt`` (9 languages + zh) and optionally the Tatoeba *test*
  splits; sentences joined by newlines.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TATOEBA = Path(os.environ.get("LMK_TATOEBA_DIR", str(REPO / "build" / "tatoeba")))
CALIB_LANGS = [
    "en", "fr", "de", "es", "it", "pt", "ro", "pl", "nl", "sv", "da", "no", "fi", "cs", "sk", "hu",
    "tr", "hr", "sl", "et", "lt", "ca", "zh",
]  # fmt: skip
EVAL_LANGS = ["en", "fr", "de", "es", "it", "pt", "ro", "pl", "nl", "zh"]


def headers() -> dict[str, str]:
    d = json.loads((REPO / "shared" / "languages.json").read_text())
    out = {lang["code"]: lang["prompt"] + "\n" for lang in d["languages"] if lang.get("prompt")}
    out.setdefault("zh", "中文文本：\n")
    return out


def read_lines(path: Path) -> list[str]:
    return [
        s for s in (ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()) if s and not s.startswith("#")
    ]


def calibration_docs(encode, docs_per_lang: int = 4, doc_tokens: int = 512, tatoeba: Path = TATOEBA) -> list[list[int]]:
    hdr = headers()
    out: list[list[int]] = []
    for code in CALIB_LANGS:
        path = tatoeba / f"{code}.train.txt"
        if not path.is_file():
            continue
        header = encode(hdr.get(code, "English text:\n"))
        sents = read_lines(path)[::-1]
        pos = 0
        for _ in range(docs_per_lang):
            ids = list(header)
            while pos < len(sents) and len(ids) < doc_tokens:
                ids += encode(sents[pos] + "\n")
                pos += 1
            if len(ids) >= doc_tokens:
                out.append(ids[:doc_tokens])
    return out


def calibration_short(
    encode, docs_per_lang: int = 32, doc_tokens: int = 64, tatoeba: Path = TATOEBA
) -> list[list[int]]:
    hdr = headers()
    out: list[list[int]] = []
    for code in CALIB_LANGS:
        path = tatoeba / f"{code}.train.txt"
        if not path.is_file():
            continue
        header = encode(hdr.get(code, "English text:\n"))
        sents = read_lines(path)
        pos = 0
        for _ in range(docs_per_lang):
            text = ""
            while pos < len(sents) and len(header) + len(encode(text)) < doc_tokens:
                text = (text + " " + sents[pos]) if text else sents[pos]
                pos += 1
            ids = header + encode(text)
            if len(ids) >= doc_tokens:
                out.append(ids[:doc_tokens])
    return out


def calibration(encode, kind: str = "mix", docs_per_lang: int = 4, tatoeba: Path = TATOEBA) -> list[list[int]]:
    """``long`` (``docs_per_lang`` x 512 tokens per language), ``short`` (32 x 64) or ``mix``
    (both): token lists, equal length within each kind."""
    if kind == "long":
        return calibration_docs(encode, docs_per_lang, tatoeba=tatoeba)
    if kind == "short":
        return calibration_short(encode, tatoeba=tatoeba)
    if kind == "mix":
        return calibration_docs(encode, docs_per_lang, tatoeba=tatoeba) + calibration_short(encode, tatoeba=tatoeba)
    raise ValueError(f"unknown calibration {kind!r}")


@dataclass
class Doc:
    lang: str
    source: str
    header: list[int]
    ids: list[int]
    nbytes: int


def eval_docs(
    encode, langs=EVAL_LANGS, tatoeba_test: int = 0, doc_tokens: int = 768, tatoeba: Path = TATOEBA
) -> list[Doc]:
    hdr = headers()
    docs: list[Doc] = []
    for lang in langs:
        header = encode(hdr.get(lang, "English text:\n"))
        sources = [("eval", read_lines(REPO / "eval" / "corpus" / f"{lang}.txt"))]
        if tatoeba_test and (tatoeba / f"{lang}.test.txt").is_file():
            sources.append(("tatoeba", read_lines(tatoeba / f"{lang}.test.txt")[:tatoeba_test]))
        for source, sents in sources:
            chunk: list[str] = []
            n = 0
            for s in [*sents, None]:
                ntok = len(encode(s)) + 1 if s is not None else 0
                if chunk and (s is None or n + ntok > doc_tokens):
                    text = "\n".join(chunk)
                    docs.append(Doc(lang, source, header, encode(text), len(text.encode())))
                    chunk, n = [], 0
                if s is not None:
                    chunk.append(s)
                    n += ntok
    return docs

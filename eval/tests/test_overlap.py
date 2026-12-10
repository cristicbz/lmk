"""Tests for the zero-overlap checker (eval/scripts/check_overlap.py) and corpus invariants."""

from __future__ import annotations

import importlib.util
import sys
import unicodedata
from pathlib import Path

from lmk_eval import CORPUS_DIR
from lmk_eval.corpus import MIXED_LANGS, load_corpus

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "check_overlap.py"
_SPEC = importlib.util.spec_from_file_location("check_overlap", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
co = importlib.util.module_from_spec(_SPEC)
sys.modules["check_overlap"] = co
_SPEC.loader.exec_module(co)


def _slow_norm(text: str) -> str:
    out: list[str] = []
    for ch in unicodedata.normalize("NFKD", text):
        if unicodedata.category(ch) == "Mn":
            continue
        cl = ch.lower()
        out.append(cl if cl.isalnum() else " ")
    return " ".join("".join(out).split())


def test_fast_norm_matches_reference():
    samples = [
        "",
        "Hello, world! 123",
        "I'm running late — can't make it?",
        "Café, crème brûlée, naïve, œuvre!",
        "Și țăranii mănâncă mămăligă în România (ş/ţ legacy).",
        unicodedata.normalize("NFD", "Mulțumesc pentru cina de aseară!"),
        "Straße, Größe, Übung, Ärger, Öl.",
        "¿Cuándo llega el niño? ¡Mañana!",
        "Não te esqueças de regar as plantas, coração!",
        "Emoji test 🚀 and CJK 中文 test.",
    ]
    for s in samples:
        assert co.norm_text(s) == _slow_norm(s), s


def test_overlap_detector_synthetic_tiers(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "en.txt").write_text(
        "# comment\n"
        "Exact sentence match appears verbatim in training data.\n"
        "Normalized match differs ONLY in case, accents, and punctuation!\n"
        "This unique sentence contains a shared six word sliding window inside.\n"
        "Completely original fresh everyday message about baking sourdough bread.\n",
        encoding="utf-8",
    )

    leipzig = tmp_path / "leipzig.txt"
    leipzig.write_text(
        "1\tExact sentence match appears verbatim in training data.\n"
        "2\tUnrelated news headline about municipal budgets.\n",
        encoding="utf-8",
    )
    tatoeba = tmp_path / "tatoeba.tsv"
    tatoeba.write_text(
        "42\teng\tnormalized match differs only in case accents and punctuation\n"
        "43\teng\tAnother totally unrelated sentence.\n",
        encoding="utf-8",
    )
    opensub = tmp_path / "os.txt"
    opensub.write_text(
        "We noticed a shared six word sliding window yesterday evening.\n",
        encoding="utf-8",
    )

    rep = co.check_overlap(corpus_dir, ["en"], [leipzig, tatoeba, opensub], workers=1)
    assert not rep.clean
    assert len(rep.internal_duplicates) == 0
    assert len(rep.exact_hits) == 1
    assert rep.exact_hits[0].eval_refs[0][:2] == ("en", 2)
    # Exact sentence also matches normalized tier, plus line 3 matches normalized tier
    norm_lines = {ref[1] for h in rep.normalized_hits for ref in h.eval_refs}
    assert {2, 3}.issubset(norm_lines)
    # Line 4 matches via 6-word shingle ("a shared six word sliding window")
    shingle_lines = {ref[1] for h in rep.shingle_hits for ref in h.eval_refs}
    assert 4 in shingle_lines
    assert 5 not in shingle_lines


def test_overlap_detector_clean_pass_and_internal_dups(tmp_path: Path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "en.txt").write_text(
        "Fresh sentence one about cycling along the river canal.\n"
        "Fresh sentence two about roasting sweet potatoes tonight.\n",
        encoding="utf-8",
    )
    train = tmp_path / "train.txt"
    train.write_text("1\tCompletely disjoint training line about astronomy.\n", encoding="utf-8")

    clean_rep = co.check_overlap(corpus_dir, ["en"], [train], workers=1)
    assert clean_rep.clean
    assert clean_rep.train_files_scanned == 1
    assert clean_rep.train_lines_scanned == 1

    # Add a normalized internal duplicate across files
    (corpus_dir / "ro.txt").write_text(
        "fresh sentence one about cycling along the river canal\n",
        encoding="utf-8",
    )
    dup_rep = co.check_overlap(corpus_dir, ["en", "ro"], [train], workers=1)
    assert not dup_rep.clean
    assert len(dup_rep.internal_duplicates) == 1
    assert dup_rep.internal_duplicates[0].tier == "normalized"


def test_real_eval_corpus_invariants():
    expanded_langs = ["en", "es", "fr", "de", "pt", "it", "ro"]
    for lang in expanded_langs:
        sents = load_corpus(lang)
        assert len(sents) >= 125, f"{lang} has only {len(sents)} sentences"
        for s in sents:
            assert s == unicodedata.normalize("NFC", s)

    assert "en_ro" in MIXED_LANGS
    en_ro = load_corpus("en_ro")
    assert len(en_ro) >= 80, f"en_ro has only {len(en_ro)} sentences"
    for s in en_ro:
        assert s == unicodedata.normalize("NFC", s)
        assert "ş" not in s and "ţ" not in s and "Ş" not in s and "Ţ" not in s

    ro_text = "".join(load_corpus("ro"))
    assert "ş" not in ro_text and "ţ" not in ro_text and "Ş" not in ro_text and "Ţ" not in ro_text

    entries, _ = co.load_eval_entries(CORPUS_DIR, expanded_langs + ["en_ro"])
    dups = co.find_internal_duplicates(entries)
    assert dups == [], f"internal duplicates found: {dups}"

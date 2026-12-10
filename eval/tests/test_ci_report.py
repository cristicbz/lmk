"""Tests for Wilson 95% CIs, sample sizes `n`, and markdown reporting."""

from __future__ import annotations

import pytest

from lmk_eval.metrics import summarize_cases, wilson_ci
from lmk_eval.report import summary_markdown
from lmk_eval.spacing import spacing_markdown, summarize_spacing


def test_wilson_ci_properties():
    assert wilson_ci(0, 0) is None
    assert wilson_ci(0, -1) is None

    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3)
    assert hi == pytest.approx(0.5962, abs=1e-3)

    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0 and 0.03 < hi0 < 0.04

    lo1, hi1 = wilson_ci(100, 100)
    assert hi1 == 1.0 and 0.96 < lo1 < 0.97

    # Larger sample size yields a strictly narrower interval at the same proportion
    lo_s, hi_s = wilson_ci(8, 10)
    lo_l, hi_l = wilson_ci(800, 1000)
    assert (hi_l - lo_l) < (hi_s - lo_s)


def test_summarize_cases_emits_wilson_cis_and_markdown():
    cases = [
        {"metric": "next_word", "lang": "en", "top1": True, "top3": True, "error": None},
        {"metric": "next_word", "lang": "en", "top1": False, "top3": True, "error": None},
        {"metric": "completion", "lang": "en", "word": "hello", "keystrokes": 3, "ksr": 0.5,
         "outcome": "picked", "correct": True, "error": None},
        {"metric": "completion", "lang": "en", "word": "world", "keystrokes": 6, "ksr": 0.0,
         "outcome": "literal", "correct": False, "error": None},
        {"metric": "noisy", "lang": "en", "noise": "sloppy", "word": "hello",
         "literal_ok": False, "final_ok": True, "rescued": True, "broken": False,
         "autocorrect": "hello", "texts": ["hello", "help", "held"], "error": None},
        {"metric": "noisy", "lang": "en", "noise": "sloppy", "word": "world",
         "literal_ok": True, "final_ok": True, "rescued": False, "broken": False,
         "autocorrect": None, "texts": ["world", "words", "work"], "error": None},
    ]
    s = summarize_cases(cases, ["sloppy"])
    assert s["next_word"]["top1_ci95"] == wilson_ci(1, 2)
    assert s["next_word"]["top3_ci95"] == wilson_ci(2, 2)
    assert s["completion"]["final_acc_ci95"] == wilson_ci(1, 2)
    assert s["completion"]["picked_ci95"] == wilson_ci(1, 2)
    assert s["completion"]["space_acc_ci95"] == wilson_ci(0, 1)
    nz = s["noisy_sloppy"]
    assert nz["literal_acc_ci95"] == wilson_ci(1, 2)
    assert nz["final_acc_ci95"] == wilson_ci(2, 2)
    assert nz["rescued_ci95"] == wilson_ci(1, 2)
    assert nz["broken_ci95"] == wilson_ci(0, 2)
    assert nz["top3_acc_ci95"] == wilson_ci(2, 2)

    md = summary_markdown({"overall": s, "langs": {"en": s}}, ["sloppy"])
    assert "±" in md
    assert "| en |" in md
    assert "| ALL |" in md


def test_spacing_summary_and_markdown_include_cis():
    cases = [
        {
            "metric": "spacing",
            "lang": "en",
            "gen": "iso",
            "noise": "sloppy",
            "words": ["one", "two", "three", "four"],
            "affected": {"1": ["split"], "2": ["split"]},
            "modes": {
                "current": {"ok": [True, False, False, True], "merges": 0, "splits": 0, "merge_reqs": 0},
                "oracle": {"ok": [True, True, True, True], "merges": 0, "splits": 0, "merge_reqs": 0},
            },
        }
    ]
    sp = summarize_spacing(cases, ["sloppy"])
    entry = sp["iso/sloppy"]
    assert entry["n_words"] == 4 and entry["words"] == 4
    assert entry["affected_ci95"] == wilson_ci(2, 4)
    assert entry["current"]["acc_ci95"] == wilson_ci(2, 4)
    assert entry["oracle"]["acc_ci95"] == wilson_ci(4, 4)

    md = spacing_markdown({"en": sp})
    assert "±" in md
    assert "| en | iso/sloppy | 4 |" in md


def test_spacing_markdown_aligns_without_current_mode():
    cases = [
        {
            "metric": "spacing", "lang": "en", "gen": "iso", "noise": "sloppy",
            "words": ["one", "two"], "affected": {},
            "modes": {"oracle": {"ok": [True, True], "merges": 0, "splits": 0, "merge_reqs": 0},
                      "fix": {"ok": [True, False], "merges": 1, "splits": 0, "merge_reqs": 1}},
        }
    ]
    lines = spacing_markdown({"en": summarize_spacing(cases, ["sloppy"])}).splitlines()
    assert len({line.count("|") for line in lines}) == 1
    assert "errors on affected words" not in lines[0]

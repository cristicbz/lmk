"""Unit tests for swipe (glide) synthesis, geometric decoding, LM rescoring, and eval metrics."""

from __future__ import annotations

import math

import pytest

from lmk_eval.client import Client, RankResult
from lmk_eval.glide import (
    CAREFUL,
    DEFAULT_GLIDE,
    SLOPPY,
    GlideIndex,
    Rng,
    decode_glide,
    hash_seed,
    layout_glide_keys,
    load_glide_indexes,
    location_cost,
    prepare_gesture,
    rescore,
    sim_glide,
    synth_gesture,
    word_keys,
)
from lmk_eval.metrics import EvalConfig, summarize_cases
from lmk_eval.report import summary_markdown
from lmk_eval.taps import ROW_HEIGHT, load_layout


def _scalar_location_cost(g, keys, p) -> float:
    """Direct scalar loop translation of glide `location_cost` for numerical parity."""
    n = len(g.pts_x)
    px, py = g.pts_x, g.pts_y
    m = len(keys)
    hs = 1.0 / (2.0 * p.sigma_hit * p.sigma_hit)
    start = ((px[0] - g.kx[keys[0]]) ** 2 + (py[0] - g.ky[keys[0]]) ** 2) / (2.0 * p.sigma_start * p.sigma_start)
    end = ((px[-1] - g.kx[keys[-1]]) ** 2 + (py[-1] - g.ky[keys[-1]]) ** 2) / (2.0 * p.sigma_end * p.sigma_end)
    step = g.length / max(1, n - 1)
    ss = step / (2.0 * p.sigma_seg * p.sigma_seg)

    def seg_d2(x, y, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = ((x - ax) * dx + (y - ay) * dy) / l2 if l2 > 0 else 0.0
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        ex, ey = ax + t * dx - x, ay + t * dy - y
        return ex * ex + ey * ey

    prev = [math.inf] * n
    prev[0] = start
    for i in range(1, m):
        ax, ay = float(g.kx[keys[i - 1]]), float(g.ky[keys[i - 1]])
        bx, by = float(g.kx[keys[i]]), float(g.ky[keys[i]])
        last = i == m - 1
        cur = [math.inf] * n
        s_acc = 0.0
        best = math.inf
        for j in range(n):
            c = seg_d2(float(px[j]), float(py[j]), ax, ay, bx, by) * ss
            via = s_acc + best
            stay = prev[j]
            reach = via if via < stay else stay
            if last:
                cur[j] = reach + end if j == n - 1 else math.inf
            else:
                cur[j] = reach + ((float(px[j]) - bx) ** 2 + (float(py[j]) - by) ** 2) * hs
            s_acc += c
            cand = prev[j] - s_acc
            if cand < best:
                best = cand
        prev = cur
    return prev[-1]


@pytest.fixture(scope="module")
def layout():
    return load_layout()


@pytest.fixture(scope="module")
def gkeys(layout):
    return layout_glide_keys(layout)


def test_word_keys_folding_and_collapsing():
    assert word_keys("hello") == (7, 4, 11, 14)
    assert word_keys("don't") == (3, 14, 13, 19)
    assert word_keys("café") == (2, 0, 5, 4)
    assert word_keys("într-o") == (8, 13, 19, 17, 14)
    assert word_keys("3pm") is None
    assert word_keys("a") == (0,)


def test_synth_gesture_determinism(gkeys):
    p1 = synth_gesture("keyboard", gkeys, ROW_HEIGHT, SLOPPY, Rng(hash_seed("seed:keyboard:sloppy")))
    p2 = synth_gesture("keyboard", gkeys, ROW_HEIGHT, SLOPPY, Rng(hash_seed("seed:keyboard:sloppy")))
    p3 = synth_gesture("keyboard", gkeys, ROW_HEIGHT, SLOPPY, Rng(hash_seed("seed:keyboard:other")))
    assert p1 is not None and p2 is not None and p3 is not None
    assert p1 == p2
    assert p1 != p3
    assert synth_gesture("a", gkeys, ROW_HEIGHT, CAREFUL, Rng(1)) is None


def test_vectorized_location_cost_matches_scalar_reference(gkeys):
    pts = synth_gesture("morning", gkeys, ROW_HEIGHT, SLOPPY, Rng(hash_seed("ref:morning")))
    assert pts is not None
    g = prepare_gesture(pts, gkeys, ROW_HEIGHT, DEFAULT_GLIDE.n)
    for word in ["morning", "moving", "meaning", "meeting"]:
        ks = word_keys(word)
        assert ks is not None
        vec = location_cost(g, ks, DEFAULT_GLIDE)
        ref = _scalar_location_cost(g, ks, DEFAULT_GLIDE)
        assert vec == pytest.approx(ref, abs=1e-11)


def test_geometric_decoding_recovers_clean_words(gkeys):
    tsv = "\n".join([
        "morning\t5000",
        "coffee\t4500",
        "meeting\t4000",
        "keyboard\t3500",
        "weather\t3000",
        "tomorrow\t2500",
        "pancakes\t1500",
    ])
    idx = GlideIndex.from_tsv("en", tsv)
    for w in ["morning", "coffee", "keyboard", "tomorrow", "don't"]:
        pts = synth_gesture(w, gkeys, ROW_HEIGHT, CAREFUL, Rng(hash_seed(f"clean:{w}")))
        assert pts is not None
        dec = decode_glide(pts, gkeys, ROW_HEIGHT, [idx], upper="none", params=DEFAULT_GLIDE)
        assert dec.candidates
        assert dec.candidates[0].text == w


def test_lm_rescoring_rescues_ambiguous_word(gkeys):
    # "home" and "hone" differ only by adjacent keys m/n; make "home" higher unigram frequency
    # so geometry+unigram prefers "home", then mock LM strongly favors "hone".
    tsv = "home\t50000\nhone\t500\nhope\t1000\n"
    idx = GlideIndex.from_tsv("en", tsv)
    pts = synth_gesture("home", gkeys, ROW_HEIGHT, SLOPPY, Rng(hash_seed("ambig:home")))
    assert pts is not None
    dec = decode_glide(pts, gkeys, ROW_HEIGHT, [idx], upper="none", params=DEFAULT_GLIDE)
    assert dec.candidates[0].text == "home"
    assert any(c.text == "hone" for c in dec.rank)

    # Give "hone" a strong LM score and "home" a poor LM score
    lm_scores = [-1.0 if c.text == "hone" else -15.0 for c in dec.rank]
    rescored = rescore(dec, lm_scores, params=DEFAULT_GLIDE)
    assert rescored[0].text == "hone"


class _OracleRankClient:
    """Mock client answering /api/rank by giving high LM score to the gold target word."""

    def __init__(self, target_by_ctx: dict[str, str]):
        self.target_by_ctx = target_by_ctx
        self.calls: list[dict] = []

    def rank(self, context: str, words: list[str], tag: str = "", lang: str | None = None) -> RankResult:
        self.calls.append({"context": context, "words": list(words), "tag": tag, "lang": lang})
        gold = self.target_by_ctx.get(context)
        scores = [-0.5 if w == gold else -12.0 for w in words]
        return RankResult(
            {"context": context, "words": words},
            {"type": "rank", "language": lang or "en", "scores": scores, "timing": {"total_ms": 1.0}},
            1.2,
        )


def test_sim_glide_rescoring_summary_and_markdown(layout):
    from lmk_eval.corpus import load_corpus
    from lmk_eval.text import segment_words

    sent = load_corpus("en")[0]
    targets = {sent[: sp.start]: sp.text for sp in segment_words(sent)}
    mock_client = _OracleRankClient(targets)
    cfg = EvalConfig(langs=["en"], metrics=["glide"], limit=1, seed=0, glide_styles=["sloppy"])

    cases = sim_glide(mock_client, cfg, "en", layout)
    assert len(cases) >= 5
    assert len(mock_client.calls) == len(cases)
    assert all(c["tag"] == "en:glide" for c in mock_client.calls)

    s = summarize_cases(cases, cfg.noises, cfg.glide_styles)
    assert "glide_sloppy" in s
    gl = s["glide_sloppy"]
    assert gl["n"] == len(cases)
    assert gl["lm_top1"] >= gl["geo_top1"]
    assert gl["geo_top1_ci95"] is not None and len(gl["geo_top1_ci95"]) == 2
    assert gl["lm_top1_ci95"] is not None and len(gl["lm_top1_ci95"]) == 2
    assert gl["lm_top3_ci95"] is not None and len(gl["lm_top3_ci95"]) == 2

    md = summary_markdown({"overall": s, "langs": {"en": s}}, cfg.noises, cfg.glide_styles)
    assert "### Glide (swipe" in md
    assert "±" in md
    assert "| en | sloppy |" in md


def test_mixed_en_ro_client_and_lexicon_union():
    c = Client(languages="own")
    assert c.languages_for("en_ro") == ["en", "ro"]
    assert c.languages_for("fr") == ["fr"]
    c.close()

    c2 = Client(languages="own+en")
    assert c2.languages_for("en_ro") == ["en", "ro"]
    assert c2.languages_for("ro") == ["ro", "en"]
    c2.close()

    indexes = load_glide_indexes("en_ro")
    assert [i.lang for i in indexes] == ["en", "ro"]
    assert all(i.size > 10000 for i in indexes)

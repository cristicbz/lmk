"""Typing simulations and metric aggregation.

Every simulation goes through POST /api/predict only. Cases are recorded raw
(request essentials + full response) so runs can be re-analysed later.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .client import Client, PredictResult
from .corpus import CHUNK_LANGS, load_corpus
from .taps import NOISE_PRESETS, Layout, TypingModel, literal_of, rng_for
from .text import is_chunks_context, is_continua, segment_words

METRICS = ["next_word", "completion", "noisy", "chunks"]
# metrics run only when asked for (`--metrics spacing,glide`)
EXTRA_METRICS = ["spacing", "glide"]


@dataclass
class EvalConfig:
    langs: list[str]
    metrics: list[str]
    noises: list[str] = field(default_factory=lambda: ["sloppy", "normal"])
    completion_noise: str = "normal"
    limit: int | None = None
    seed: int = 0
    p_longpress: float = 0.5
    n: int = 3
    # each sentence's context starts with the `doc_context` sentences before it in the corpus
    # (wrapping around, at most all the others): long-text typing, e.g. for context-cap checks
    doc_context: int = 0
    # noisy metric: send every prefix of the word's taps first, one request per keystroke, like
    # the IME client (the on-device engine's lazy rows accumulate); decision is the last reply
    keystrokes: bool = False
    # noisy metric: the IME autocorrect policy: a target that merely completes the literal is
    # not applied automatically on space
    client_ac: bool = False
    # noisy metric: send `explain` with the word's last request (autocorrect decision
    # breakdown): 0 = off, 1 = the decision's candidates, D > 1 = also the exact LM of the
    # best D candidates (offline re-decisions via `lmk_eval.acreplay`)
    explain: int = 0
    # spacing metric: press generators, pipelines, the v2 touch model's knobs (TouchV2),
    # and the thumbs generator's knobs (ThumbSim)
    spacing_gens: list[str] = field(default_factory=lambda: ["iso"])
    spacing_modes: list[str] = field(default_factory=lambda: ["current", "oracle"])
    touch_v2: dict = field(default_factory=dict)
    thumb_sim: dict = field(default_factory=dict)
    # glide (swipe) metric: gesture styles (`careful`, `sloppy`)
    glide_styles: list[str] = field(default_factory=lambda: ["sloppy"])


def _resp(res: PredictResult) -> dict:
    return {"response": res.response, "rtt_ms": round(res.rtt_ms, 2), "error": res.error}


def _progress(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _sentences(lang: str, cfg: EvalConfig) -> list[str]:
    sents = load_corpus(lang)
    return sents[: cfg.limit] if cfg.limit else sents


def iter_words(lang: str, cfg: EvalConfig):
    """Yield (sent_idx, word_idx, sentence, span) for every evaluable word."""
    for si, sent in enumerate(_sentences(lang, cfg)):
        for wi, span in enumerate(segment_words(sent)):
            if is_chunks_context(sent[: span.start], []):
                continue
            yield si, wi, sent, span


def doc_prefix(lang: str, cfg: EvalConfig, si: int) -> str:
    """The text before sentence `si` in document mode (`doc_context` > 0): the previous corpus
    sentences of the language joined by spaces, ending with a space; "" otherwise."""
    if cfg.doc_context <= 0:
        return ""
    sents = load_corpus(lang)
    k = min(cfg.doc_context, len(sents) - 1)
    return "".join(sents[(si - j) % len(sents)] + " " for j in range(k, 0, -1))


def word_taps(layout: Layout, cfg: EvalConfig, lang: str, si: int, wi: int, word: str, noise: str):
    model = TypingModel(layout, sigma_true=NOISE_PRESETS[noise], p_longpress=cfg.p_longpress)
    rng = rng_for(cfg.seed, lang, si, wi, word, noise)
    return model.type_word(word, rng)


# ---------------------------------------------------------------- simulations


def sim_next_word(client: Client, cfg: EvalConfig, lang: str, layout: Layout) -> list[dict]:
    cases = []
    for si, wi, sent, span in iter_words(lang, cfg):
        context = doc_prefix(lang, cfg, si) + sent[: span.start]
        res = client.predict(context, [], cfg.n, tag=f"{lang}:next_word", lang=lang)
        texts = res.texts
        cases.append({
            "metric": "next_word", "lang": lang, "sent": si, "word_idx": wi,
            "word": span.text, "context": context,
            "top1": bool(texts[:1] == [span.text]), "top3": span.text in texts[:3],
            "texts": texts, **_resp(res),
        })
    return cases


def sim_completion(client: Client, cfg: EvalConfig, lang: str, layout: Layout) -> list[dict]:
    """Type letter by letter; after each tap pick the target if it is suggested;
    when the word is fully typed (and not picked) press space."""
    cases = []
    for si, wi, sent, span in iter_words(lang, cfg):
        word, context = span.text, doc_prefix(lang, cfg, si) + sent[: span.start]
        taps, hows = word_taps(layout, cfg, lang, si, wi, word, cfg.completion_noise)
        steps, case = [], {
            "metric": "completion", "lang": lang, "sent": si, "word_idx": wi, "word": word,
            "context": context, "noise": cfg.completion_noise, "taps": taps, "hows": hows,
            "error": None,
        }
        L = len(word)
        for k in range(1, L + 1):
            res = client.predict(context, taps[:k], cfg.n, tag=f"{lang}:completion", lang=lang)
            steps.append({"k": k, "texts": res.texts, **_resp(res)})
            if not res.ok:
                case["error"] = res.error
                break
            if word in res.texts:
                case.update(outcome="picked", taps_used=k, keystrokes=k + 1, final=word)
                break
            if k == L:
                lit = res.literal if res.literal is not None else literal_of(taps)
                ac = res.autocorrect
                case.update(
                    outcome="autocorrect" if ac is not None else "literal",
                    taps_used=k, keystrokes=k + 1, final=ac if ac is not None else lit,
                    literal=lit,
                )
        if case["error"] is None:
            case["correct"] = case["final"] == word
            case["ksr"] = 1.0 - case["keystrokes"] / (L + 1)
        case["steps"] = steps
        cases.append(case)
    return cases


def is_completion_of(target: str, literal: str) -> bool:
    """True when `target` only extends `literal` (thank -> Thanks)."""
    return len(target) > len(literal) and target.lower().startswith(literal.lower())


def client_target(ac: str | None, literal: str) -> str | None:
    """Client autocorrect policy on space (a pure completion of the literal is not applied
    unless it adds an apostrophe or hyphen)."""
    if not ac or not literal:
        return None
    if is_completion_of(ac, literal) and not any(c in "'’-" for c in ac[len(literal):]):
        return None
    return ac


def sim_noisy(client: Client, cfg: EvalConfig, lang: str, layout: Layout) -> list[dict]:
    """Type the full word with noise, then space: final = autocorrect or literal. With
    `cfg.keystrokes` every prefix of the taps is sent first (one request per keystroke)."""
    cases = []
    extra = {"explain": cfg.explain if cfg.explain > 1 else True} if cfg.explain else None
    for noise in cfg.noises:
        for si, wi, sent, span in iter_words(lang, cfg):
            word, context = span.text, doc_prefix(lang, cfg, si) + sent[: span.start]
            taps, hows = word_taps(layout, cfg, lang, si, wi, word, noise)
            if cfg.keystrokes:
                for k in range(1, len(taps)):
                    client.predict(context, taps[:k], cfg.n, tag=f"{lang}:noisy_key", lang=lang)
            res = client.predict(context, taps, cfg.n, tag=f"{lang}:noisy", lang=lang, extra=extra)
            case = {
                "metric": "noisy", "lang": lang, "noise": noise, "sent": si, "word_idx": wi,
                "word": word, "context": context, "taps": taps, "hows": hows,
                "languages": client.languages_for(lang),
                "texts": res.texts, **_resp(res),
            }
            if res.ok:
                lit = res.literal if res.literal is not None else literal_of(taps)
                ac = res.autocorrect
                if cfg.client_ac:
                    case["autocorrect_raw"] = ac
                    ac = client_target(ac, lit)
                final = ac if ac is not None else lit
                case.update(
                    literal=lit, local_literal=literal_of(taps), autocorrect=ac, final=final,
                    literal_ok=lit == word, final_ok=final == word,
                    rescued=lit != word and final == word, broken=lit == word and final != word,
                )
            cases.append(case)
    return cases


def sim_chunks(client: Client, cfg: EvalConfig, lang: str, layout: Layout) -> list[dict]:
    """Next-chunk prediction inside CONTINUA text: a hit is a suggestion
    (lead + text) that is a non-empty prefix of the remaining text."""
    cases = []
    for si, sent in enumerate(_sentences(lang, cfg)):
        for i in range(1, len(sent)):
            if not (is_continua(sent[i - 1]) and is_continua(sent[i])):
                continue
            context, rest = sent[:i], sent[i:]
            res = client.predict(context, [], cfg.n, tag=f"{lang}:chunks", lang=lang)
            outs = [s.get("lead", "") + s.get("text", "") for s in res.suggestions]
            hits = [o for o in outs[:3] if o and rest.startswith(o)]
            cases.append({
                "metric": "chunks", "lang": lang, "sent": si, "pos": i, "context": context,
                "rest": rest, "outs": outs,
                "top1": bool(outs[:1]) and bool(outs[0]) and rest.startswith(outs[0]),
                "top3": bool(hits), "hit_chars": max((len(h) for h in hits), default=0),
                "mode_ok": res.mode == "chunks", **_resp(res),
            })
    return cases


def _sim_spacing(client: Client, cfg: EvalConfig, lang: str, layout: Layout) -> list[dict]:
    from .spacing import sim_spacing

    return sim_spacing(client, cfg, lang, layout)


def _sim_glide(client: Client, cfg: EvalConfig, lang: str, layout: Layout) -> list[dict]:
    from .glide import sim_glide

    return sim_glide(client, cfg, lang, layout)


SIMS: dict[str, Callable] = {
    "next_word": sim_next_word, "completion": sim_completion, "noisy": sim_noisy,
    "chunks": sim_chunks, "spacing": _sim_spacing, "glide": _sim_glide,
}


def applicable(metric: str, lang: str) -> bool:
    if metric == "chunks":
        return lang in CHUNK_LANGS
    return lang not in CHUNK_LANGS


def run_eval(client: Client, cfg: EvalConfig, layout: Layout) -> list[dict]:
    cases: list[dict] = []
    for lang in cfg.langs:
        for metric in cfg.metrics:
            if not applicable(metric, lang):
                continue
            n0 = len(client.log)
            got = SIMS[metric](client, cfg, lang, layout)
            errs = sum(1 for c in got if c.get("error"))
            _progress(f"  {lang:>3} {metric:<10} {len(got):4d} cases {len(client.log) - n0:5d} requests"
                      + (f"  ({errs} errors)" if errs else ""))
            cases.extend(got)
    return cases


# ---------------------------------------------------------------- aggregation


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """Two-sided Wilson score confidence interval [lo, hi] rounded to 4 decimals (None if n == 0)."""
    if n <= 0:
        return None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _rate(xs: list[bool]) -> float | None:
    return round(float(np.mean(xs)), 4) if xs else None


def _ci(xs: list[bool]) -> list[float] | None:
    return wilson_ci(sum(1 for x in xs if x), len(xs))


def _pct(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 2) if xs else None


def latency_summary(log: list[dict]) -> dict:
    ok = [r for r in log if not r["error"]]
    rtt = [r["rtt_ms"] for r in ok]
    srv = [r["total_ms"] for r in ok if isinstance(r["total_ms"], (int, float))]
    hits = [bool(r["cache_hit"]) for r in ok if r["cache_hit"] is not None]
    return {
        "requests": len(log), "errors": len(log) - len(ok),
        "rtt_p50": _pct(rtt, 50), "rtt_p95": _pct(rtt, 95), "rtt_max": round(max(rtt), 2) if rtt else None,
        "srv_p50": _pct(srv, 50), "srv_p95": _pct(srv, 95), "srv_max": round(max(srv), 2) if srv else None,
        "cache_hit": _rate(hits),
    }


def summarize_cases(cases: list[dict], noises: list[str], glide_styles: list[str] | None = None) -> dict:
    out: dict = {}
    nw = [c for c in cases if c["metric"] == "next_word" and not c.get("error")]
    if nw:
        top1s = [c["top1"] for c in nw]
        top3s = [c["top3"] for c in nw]
        out["next_word"] = {
            "n": len(nw),
            "top1": _rate(top1s),
            "top1_ci95": _ci(top1s),
            "top3": _rate(top3s),
            "top3_ci95": _ci(top3s),
        }
    cp = [c for c in cases if c["metric"] == "completion" and not c.get("error")]
    if cp:
        used = sum(c["keystrokes"] for c in cp)
        full = sum(len(c["word"]) + 1 for c in cp)
        finals = [c["correct"] for c in cp]
        pickeds = [c["outcome"] == "picked" for c in cp]
        space_ok = [c["correct"] for c in cp if c["outcome"] != "picked"]
        out["completion"] = {
            "n": len(cp),
            "ksr": round(1.0 - used / full, 4),
            "ksr_mean": _rate([c["ksr"] for c in cp]),
            "final_acc": _rate(finals),
            "final_acc_ci95": _ci(finals),
            "picked": _rate(pickeds),
            "picked_ci95": _ci(pickeds),
            "space_autocorrect": _rate([c["outcome"] == "autocorrect" for c in cp]),
            "space_literal": _rate([c["outcome"] == "literal" for c in cp]),
            "space_acc": _rate(space_ok),
            "space_acc_ci95": _ci(space_ok),
        }
    for noise in noises:
        nz = [c for c in cases if c["metric"] == "noisy" and c["noise"] == noise and not c.get("error")]
        if nz:
            lits = [c["literal_ok"] for c in nz]
            fins = [c["final_ok"] for c in nz]
            rescs = [c["rescued"] for c in nz]
            brks = [c["broken"] for c in nz]
            t3s = [c["word"] in c["texts"][:3] for c in nz]
            out[f"noisy_{noise}"] = {
                "n": len(nz),
                "literal_acc": _rate(lits),
                "literal_acc_ci95": _ci(lits),
                "final_acc": _rate(fins),
                "final_acc_ci95": _ci(fins),
                "rescued": _rate(rescs),
                "rescued_ci95": _ci(rescs),
                "broken": _rate(brks),
                "broken_ci95": _ci(brks),
                "rescued_n": sum(rescs),
                "broken_n": sum(brks),
                "autocorrect_rate": _rate([c["autocorrect"] is not None for c in nz]),
                "top3_acc": _rate(t3s),
                "top3_acc_ci95": _ci(t3s),
            }
    seen_glide = sorted({c["style"] for c in cases if c["metric"] == "glide"})
    styles = list(glide_styles) if glide_styles is not None else []
    for st in seen_glide:
        if st not in styles:
            styles.append(st)
    for style in styles:
        gl = [c for c in cases if c["metric"] == "glide" and c["style"] == style and not c.get("error")]
        if gl:
            g1 = [c["geo_top1"] for c in gl]
            g3 = [c["geo_top3"] for c in gl]
            l1 = [c["lm_top1"] for c in gl]
            l3 = [c["lm_top3"] for c in gl]
            resc = [c["lm_rescued"] for c in gl]
            brk = [c["lm_broken"] for c in gl]
            out[f"glide_{style}"] = {
                "n": len(gl),
                "geo_top1": _rate(g1),
                "geo_top1_ci95": _ci(g1),
                "geo_top3": _rate(g3),
                "geo_top3_ci95": _ci(g3),
                "lm_top1": _rate(l1),
                "lm_top1_ci95": _ci(l1),
                "lm_top3": _rate(l3),
                "lm_top3_ci95": _ci(l3),
                "lm_rescued": _rate(resc),
                "lm_rescued_ci95": _ci(resc),
                "lm_rescued_n": sum(resc),
                "lm_broken": _rate(brk),
                "lm_broken_ci95": _ci(brk),
                "lm_broken_n": sum(brk),
            }
    ch = [c for c in cases if c["metric"] == "chunks" and not c.get("error")]
    if ch:
        c1 = [c["top1"] for c in ch]
        c3 = [c["top3"] for c in ch]
        out["chunks"] = {
            "n": len(ch),
            "top1": _rate(c1),
            "top1_ci95": _ci(c1),
            "top3": _rate(c3),
            "top3_ci95": _ci(c3),
            "mean_hit_chars": round(float(np.mean([c["hit_chars"] for c in ch])), 3),
            "mode_ok": _rate([c["mode_ok"] for c in ch]),
        }
    sp = [c for c in cases if c["metric"] == "spacing"]
    if sp:
        from .spacing import summarize_spacing

        out["spacing"] = summarize_spacing(sp, noises)
    errs = [c for c in cases if c.get("error")]
    if errs:
        out["errors"] = {"n": len(errs), "first": errs[0]["error"]}
    return out


def summarize(cases: list[dict], log: list[dict], cfg: EvalConfig) -> dict:
    per_lang = {}
    for lang in cfg.langs:
        lc = [c for c in cases if c["lang"] == lang]
        s = summarize_cases(lc, cfg.noises, cfg.glide_styles)
        s["latency"] = latency_summary([r for r in log if r["tag"].startswith(f"{lang}:")])
        per_lang[lang] = s
    overall = summarize_cases(cases, cfg.noises, cfg.glide_styles)
    overall["latency"] = latency_summary(log)
    return {"overall": overall, "langs": per_lang}

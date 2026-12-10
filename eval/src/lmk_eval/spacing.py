"""Space-bar typing errors: whole sentences typed press by press, spaces included.

Two press GENERATORS (how the simulated typist's finger lands; never the decoder's model):
* `iso`: the eval's classic model: a letter press is the key centre + an isotropic Gaussian (the
  noise preset's sigma; the same draws as the `noisy` metric, so a word without space errors gets
  the same taps); a space press is aimed at a point of the bar, x uniform within `aim_x` key
  widths of its centre, `aim_y` rows below its centre, + the same Gaussian;
* `thumbs`: two-thumb typing (`ThumbSim`): each key is pressed by the thumb of its half; the
  touch lands short of the key along the thumb's reach (`undershoot`) and below its centre (`dy`),
  scattered more along the reach than across it (a rotated, correlated covariance); a space is
  pressed by the other thumb than the last letter's with `p_alternate`, aimed at that thumb's
  spot on the bar (right of centre for the right thumb), low.
Both: with probability `p_omit` a space is not pressed; separators other than a single space
(punctuation) are typed exactly. A press on the bar or below it (no keys there) hits the bar.

PIPELINES (the keyboard; one predict per typed word, context = the text produced so far):
* `current`: today's keyboard: what the press hits decides (bar = space), isotropic letter taps;
* `oracle`: a perfect fix: every press is read as what it was aimed at;
* `v2`: the bivariate touch model (`TouchV2`): `insert` "hit" (the hit key decides) or "argmax"
  (the posterior over keys + space decides: the hard variant), no engine changes;
* `fix`: `v2` + the engine's MERGE / SPLIT: letter taps carry `space` = log P(space | press), a
  request after a space press with P(letters) >= `merge_min` carries `merge`, and a reply's
  `merge` / a split autocorrect ("this is") is applied as the client would.

Word accuracy: the true words matched by the longest common subsequence with the produced words.
A word is "space-affected" when one of its letter presses hit the bar (merge), or the space after
or before it hit a letter key (split: both words) or was omitted (omit: both words).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .client import Client, PredictResult
from .taps import (
    NOISE_PRESETS,
    Layout,
    Tap,
    TouchV2,
    TypingModel,
    client_tap,
    literal_of,
    on_space_bar,
    posterior_tap,
    rng_for,
    touch_posterior,
)
from .text import fold, segment_words

P_OMIT = {"careful": 0.005, "normal": 0.01, "sloppy": 0.02}
MODES = ["current", "oracle", "v2", "fix"]


@dataclass
class SpaceNoise:
    """The `iso` generator's space presses, and both generators' omission rates."""

    aim_x: float = 1.0
    aim_y: float = 0.15
    p_omit: dict = field(default_factory=lambda: dict(P_OMIT))


@dataclass
class ThumbSim:
    """The `thumbs` generator (key-width units; rows as fractions of a row)."""

    undershoot: float = 0.06
    dy: float = 0.1
    par: float = 1.25
    perp: float = 0.8
    base_l: tuple[float, float] = (-1.5, 5.0)  # thumb pivots (x, rows), below the keyboard's corners
    base_r: tuple[float, float] = (11.5, 5.0)
    space_l: float = 1.3  # left thumb's spot: key widths right of the bar's left end
    space_r: float = 1.6  # right thumb's spot: key widths left of the bar's right end
    space_jitter: float = 0.4
    space_dy: float = 0.1
    p_alternate: float = 0.7


@dataclass
class Press:
    """One press of a sentence (point in key-width units, or None for an exact char)."""

    tap: Tap | None  # the exact tap of a non-spatial char (None: spatial)
    point: np.ndarray | None
    aimed: str  # "letter" | "space"
    upper: bool = False
    char: str = ""  # the (folded) key aimed at, for spatial letters


@dataclass
class Sentence:
    words: list[str]
    presses: list[list[Press]]
    # per gap after word i: ("space", Press | None = omitted) or ("sep", text)
    gaps: list[tuple[str, object]]
    lead: str
    tail: str


def _thumb_noise(ts: ThumbSim, rng: np.random.Generator, sigma: float, at: np.ndarray, left: bool,
                 rh: float) -> tuple[np.ndarray, np.ndarray]:
    """(the reach vector from the thumb's pivot to `at`, a scatter more along it than across)."""
    base = np.array(ts.base_l if left else ts.base_r) * np.array([1.0, rh])
    reach = at - base
    u = reach / np.linalg.norm(reach)
    v = np.array([-u[1], u[0]])
    return reach, u * rng.normal(0.0, sigma * ts.par) + v * rng.normal(0.0, sigma * ts.perp)


def _thumb_press(ts: ThumbSim, rng: np.random.Generator, sigma: float, key: np.ndarray, left: bool,
                 rh: float) -> np.ndarray:
    reach, e = _thumb_noise(ts, rng, sigma, key, left, rh)
    return key + np.array([0.0, ts.dy * rh]) - ts.undershoot * reach + e


def build_sentence(layout: Layout, sent: str, noise: str, seed: int, lang: str, si: int,
                   p_longpress: float, sn: SpaceNoise, gen: str = "iso", ts: ThumbSim | None = None) -> Sentence:
    ts = ts or ThumbSim()
    spans = segment_words(sent)
    sigma = NOISE_PRESETS[noise]
    model = TypingModel(layout, sigma_true=sigma, p_longpress=p_longpress)
    bar = layout.space_bar
    assert bar is not None
    rh = bar.y1 - bar.y0
    words, presses, gaps = [], [], []
    last_left = True
    for wi, span in enumerate(spans):
        rng = rng_for(seed, lang, si, wi, span.text, noise)
        taps, hows, points = model.type_word_points(span.text, rng)
        rt = rng_for(seed, lang, si, wi, span.text, noise, "thumbs")
        ps = []
        for ch, t, how, pt in zip(span.text, taps, hows, points):
            upper = ch != ch.lower()
            if pt is None:
                ps.append(Press(t, None, "letter", upper))
                continue
            key = t["keys"][0][0].lower() if how == "spatial" else None
            if gen == "thumbs":
                # the key aimed at: the char itself (spatial) or its base letter (folded)
                k = ch.lower() if how == "spatial" else fold(ch)
                kc = layout.letters.centres[layout.letters.index(k)]
                left = kc[0] < 5.0 or (kc[0] == 5.0 and rt.random() < 0.5)
                pt = _thumb_press(ts, rt, sigma, kc, left, rh)
                last_left = left
                key = k
            ps.append(Press(None, pt, "letter", upper, key or ""))
        words.append(span.text)
        presses.append(ps)
        if wi + 1 < len(spans):
            sep = sent[span.end: spans[wi + 1].start]
            if sep == " ":
                rs = rng_for(seed, lang, si, wi, "space", noise)
                if rs.random() < sn.p_omit.get(noise, 0.0):
                    gaps.append(("space", None))
                    continue
                if gen == "thumbs":
                    left = (not last_left) if rs.random() < ts.p_alternate else last_left
                    x = (bar.x0 + ts.space_l if left else bar.x1 - ts.space_r)
                    x += rs.uniform(-ts.space_jitter, ts.space_jitter)
                    aim = np.array([x, bar.cy + ts.space_dy * rh])
                    pt = aim + _thumb_noise(ts, rs, sigma, aim, left, rh)[1]
                    last_left = left
                else:
                    aim = np.array([bar.cx + rs.uniform(-sn.aim_x, sn.aim_x), bar.cy + sn.aim_y * rh])
                    pt = aim + rs.normal(0.0, sigma, size=2)
                gaps.append(("space", Press(None, pt, "space")))
            else:
                gaps.append(("sep", sep))
    lead = sent[: spans[0].start] if spans else sent
    tail = sent[spans[-1].end:] if spans else ""
    return Sentence(words, presses, gaps, lead, tail)


def affected(s: Sentence, layout: Layout) -> dict[int, set[str]]:
    """Space-error kinds per true word (what the press HIT, as on today's keyboard)."""
    out: dict[int, set[str]] = {}
    for wi, ps in enumerate(s.presses):
        if any(p.point is not None and on_space_bar(layout, p.point) for p in ps):
            out.setdefault(wi, set()).add("merge")
    for wi, (kind, x) in enumerate(s.gaps):
        if kind != "space":
            continue
        k = "omit" if x is None else (None if on_space_bar(layout, x.point) else "split")
        if k:
            out.setdefault(wi, set()).add(k)
            out.setdefault(wi + 1, set()).add(k)
    return out


@dataclass
class Typed:
    """A typed word: its taps, the space press that ended it (None: a separator / omitted / the
    sentence end), the separator text after it (None: a space)."""

    taps: list[Tap]
    end: Press | None
    sep: str | None


def _is_space(p: Press, mode: str, tm: TouchV2, layout: Layout) -> bool:
    """What the keyboard inserts for a spatial press: a space (True) or a letter."""
    if mode in ("v2", "fix") and tm.insert == "argmax":
        ll, ls = touch_posterior(layout, p.point, tm)
        return ls > float(ll.max())
    return on_space_bar(layout, p.point)


def segment(s: Sentence, mode: str, tm: TouchV2, layout: Layout) -> list[Typed]:
    """The typed words the keyboard sees for `mode`."""
    out: list[Typed] = []
    cur: list[Tap] = []

    def letter(p: Press) -> Tap:
        if mode in ("v2", "fix"):
            t, ls = posterior_tap(layout, p.point, tm, upper=p.upper)
            if mode == "fix" and ls >= math.log(0.01):
                t["space"] = ls
            return t
        return client_tap(layout.letters, p.point, upper=p.upper)

    def handle(p: Press) -> None:
        nonlocal cur
        if p.point is None:
            cur.append(p.tap)
            return
        space = (p.aimed == "space") if mode == "oracle" else _is_space(p, mode, tm, layout)
        if space:
            out.append(Typed(cur, p, None))
            cur = []
        else:
            cur.append(letter(p))

    for wi, ps in enumerate(s.presses):
        for p in ps:
            handle(p)
        if wi < len(s.gaps):
            kind, x = s.gaps[wi]
            if kind == "sep":
                out.append(Typed(cur, None, x))
                cur = []
            elif x is None:
                if mode == "oracle":
                    out.append(Typed(cur, None, None))
                    cur = []
            else:
                handle(x)
    out.append(Typed(cur, None, s.tail))
    return out


def lcs_matched(true: list[str], got: list[str]) -> list[bool]:
    n, m = len(true), len(got)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if true[i] == got[j] else max(dp[i + 1][j], dp[i][j + 1])
    out = [False] * n
    i = j = 0
    while i < n and j < m:
        if true[i] == got[j]:
            out[i] = True
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


class Cache:
    """Requests memoised by (context, taps, merge): pipelines share the identical ones."""

    def __init__(self, client: Client, lang: str, n: int):
        self.client, self.lang, self.n = client, lang, n
        self.memo: dict[str, PredictResult] = {}

    def predict(self, context: str, taps: list[Tap], merge: dict | None) -> PredictResult:
        key = json.dumps([context, taps, merge], ensure_ascii=False, sort_keys=True)
        if key not in self.memo:
            self.memo[key] = self.client.predict(context, taps, self.n, tag=f"{self.lang}:spacing",
                                                 lang=self.lang, extra={"merge": merge} if merge else None)
        return self.memo[key]


def run_pipeline(cache: Cache, typed: list[Typed], prefix: str, lead: str, mode: str,
                 layout: Layout, tm: TouchV2) -> tuple[str, dict]:
    """Types `typed` like the client; returns (the produced text, counters)."""
    text = prefix + lead
    stats = {"merges": 0, "splits": 0, "errors": 0, "merge_reqs": 0}
    pending: dict | None = None  # the merge info after an ambiguous space press
    for t in typed:
        if t.taps:
            ctx0 = text
            res = cache.predict(text, t.taps, pending)
            merged = False
            if pending is not None:
                stats["merge_reqs"] += 1
            if not res.ok:
                stats["errors"] += 1
                text += literal_of(t.taps)
            else:
                mg = (res.response or {}).get("merge") if pending is not None else None
                if mg:
                    text = pending["context"] + mg["text"]
                    stats["merges"] += 1
                    merged = True
                else:
                    ac = res.autocorrect
                    final = ac if ac is not None else (res.literal or literal_of(t.taps))
                    stats["splits"] += " " in final
                    text += final
            pending = None
            if t.sep is None:
                text += " "
                if mode == "fix" and t.end is not None and not merged:
                    press, ls = posterior_tap(layout, t.end.point, tm)
                    if 1.0 - math.exp(ls) >= tm.merge_min:
                        pending = {"context": ctx0, "taps": t.taps, "press": {**press, "space": ls}}
            else:
                text += t.sep
        else:
            pending = None
            if t.sep is None:
                if not text.endswith(" "):
                    text += " "
            else:
                text += t.sep
    return text, stats


def sim_spacing(client: Client, cfg, lang: str, layout: Layout) -> list[dict]:
    from .metrics import _sentences, doc_prefix

    tm = TouchV2(**cfg.touch_v2)
    sn = SpaceNoise()
    ts = ThumbSim(**cfg.thumb_sim)
    cache = Cache(client, lang, cfg.n)
    cases = []
    for gen in cfg.spacing_gens:
        for noise in cfg.noises:
            for si, sent in enumerate(_sentences(lang, cfg)):
                s = build_sentence(layout, sent, noise, cfg.seed, lang, si, cfg.p_longpress, sn, gen, ts)
                if not s.words:
                    continue
                aff = affected(s, layout)
                prefix = doc_prefix(lang, cfg, si)
                case = {"metric": "spacing", "lang": lang, "gen": gen, "noise": noise, "sent": si,
                        "words": s.words, "affected": {str(k): sorted(v) for k, v in aff.items()}, "modes": {}}
                for mode in cfg.spacing_modes:
                    typed = segment(s, mode, tm, layout)
                    text, stats = run_pipeline(cache, typed, prefix, s.lead, mode, layout, tm)
                    got = [w.text for w in segment_words(text[len(prefix):])]
                    case["modes"][mode] = {"text": text[len(prefix):], "ok": lcs_matched(s.words, got), **stats}
                cases.append(case)
    return cases


def summarize_spacing(cases: list[dict], noises: list[str]) -> dict:
    from .metrics import wilson_ci

    out: dict = {}
    gens = sorted({c.get("gen", "iso") for c in cases})
    for gen in gens:
        for noise in noises:
            cs = [c for c in cases if c["metric"] == "spacing" and c["noise"] == noise and c.get("gen", "iso") == gen]
            if not cs:
                continue
            n = sum(len(c["words"]) for c in cs)
            aff = [set(map(int, c["affected"])) for c in cs]
            n_aff = sum(map(len, aff))
            kinds = {k: sum(1 for c in cs for v in c["affected"].values() if k in v) for k in ("merge", "split", "omit")}
            s = {
                "words": n,
                "n_words": n,
                "affected": round(n_aff / n, 4),
                "affected_ci95": wilson_ci(n_aff, n),
                **{f"aff_{k}": round(v / n, 4) for k, v in kinds.items()},
            }
            for mode in cs[0]["modes"]:
                oks = [c["modes"][mode]["ok"] for c in cs]
                err = sum(o.count(False) for o in oks)
                err_aff = sum(1 for o, a in zip(oks, aff) for i, x in enumerate(o) if not x and i in a)
                s[mode] = {
                    "acc": round(1 - err / n, 4),
                    "acc_ci95": wilson_ci(n - err, n),
                    "errors": err,
                    "errors_affected": err_aff,
                    **{k: sum(c["modes"][mode].get(k, 0) for c in cs) for k in ("merges", "splits", "merge_reqs")},
                }
            out[f"{gen}/{noise}"] = s
    return out


def _fmt_pct_ci(val: float, ci: list[float] | None) -> str:
    if ci is not None and len(ci) == 2:
        hw = 100.0 * (ci[1] - ci[0]) / 2.0
        return f"{100 * val:.1f} ± {hw:.1f}"
    return f"{100 * val:.1f}"


def spacing_markdown(per_lang: dict[str, dict]) -> str:
    rows = []
    modes: list[str] = []
    for lang, s in per_lang.items():
        for gn, x in s.items():
            modes = [m for m in MODES if m in x]
            n_words = x.get("n_words", x["words"])
            r = [lang, gn, str(n_words), _fmt_pct_ci(x["affected"], x.get("affected_ci95")),
                 f"{100 * x['aff_merge']:.1f}/{100 * x['aff_split']:.1f}/{100 * x['aff_omit']:.1f}"]
            for m in modes:
                r.append(_fmt_pct_ci(x[m]["acc"], x[m].get("acc_ci95")))
            cur = x.get("current")
            if cur:
                share = cur["errors_affected"] / cur["errors"] if cur["errors"] else 0.0
                r.append(f"{100 * share:.0f}% ({cur['errors_affected']}/{cur['errors']})")
                r.append(f"{cur['errors'] - x['oracle']['errors']:+d}" if "oracle" in x else "–")
            if "fix" in x:
                f = x["fix"]
                r.append(f"{f['merges']}/{f['splits']} ({f['merge_reqs']} merge reqs)")
            rows.append(r)
    head = ["lang", "gen/noise", "n", "affected %", "merge/split/omit %"] + [f"{m} acc" for m in modes]
    if "current" in modes:
        head += ["errors on affected words (current)", "oracle recovers (errors)"]
    if "fix" in modes:
        head.append("fix merges/splits")
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)

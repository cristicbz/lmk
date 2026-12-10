"""Glide (swipe) gesture synthesis, geometric decoding, and LM-rescored evaluation.

Matches `core/crates/lmk-ime/src/glide.rs` (`GlideIndex`, `decode_glide`), with
NumPy-vectorized DP scoring for fast evaluation.
"""

from __future__ import annotations

import gzip
import heapq
import math
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from . import REPO_DIR
from .client import Client
from .taps import ROW_HEIGHT, Layout
from .text import fold

UpperMode = Literal["none", "first", "all"]

GLIDE_LETTERS = "abcdefghijklmnopqrstuvwxyz"
LETTER_INDEX: dict[str, int] = {c: i for i, c in enumerate(GLIDE_LETTERS)}
SKIPPED_CHARS = {"'", "’", "-"}
UNSCORED_LM = -50.0
GLIDE_MAX_WORDS = 40_000
ELISION_SHARE = 0.15

DEFAULT_LEXICON_DIR = REPO_DIR / "shared" / "lexicon"


# -------------------------------------------------------------------------- gesture synthesis


@dataclass(frozen=True)
class GestureStyle:
    name: str
    start_sigma: float
    key_sigma: float
    end_sigma: float
    corner: float
    overshoot: float
    jitter: float
    speed: float
    slowdown: float
    hz: float


CAREFUL = GestureStyle(
    name="careful",
    start_sigma=0.15,
    key_sigma=0.15,
    end_sigma=0.2,
    corner=0.15,
    overshoot=0.05,
    jitter=0.02,
    speed=14.0,
    slowdown=0.3,
    hz=120.0,
)

SLOPPY = GestureStyle(
    name="sloppy",
    start_sigma=0.3,
    key_sigma=0.3,
    end_sigma=0.35,
    corner=0.32,
    overshoot=0.2,
    jitter=0.05,
    speed=24.0,
    slowdown=0.5,
    hz=60.0,
)

STYLES: dict[str, GestureStyle] = {"careful": CAREFUL, "sloppy": SLOPPY}


def _imul32(a: int, b: int) -> int:
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF


class Rng:
    """Small seeded PRNG (mulberry32)."""

    def __init__(self, seed: int) -> None:
        self._s = seed & 0xFFFFFFFF

    def next(self) -> float:
        self._s = (self._s + 0x6D2B79F5) & 0xFFFFFFFF
        t = self._s
        t = _imul32(t ^ (t >> 15), t | 1)
        t = (t ^ ((t + _imul32(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def gauss(self) -> float:
        u = max(1e-12, self.next())
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * self.next())


def hash_seed(s: str) -> int:
    """32-bit FNV-1a hash."""
    h = 0x811C9DC5
    for ch in s:
        h ^= ord(ch)
        h = _imul32(h, 0x01000193)
    return h & 0xFFFFFFFF


@dataclass(frozen=True)
class GlidePoint:
    x: float
    y: float
    t: float


@dataclass(frozen=True)
class GlideKey:
    ch: str
    cx: float
    cy: float


@dataclass(frozen=True)
class GlideParams:
    n: int = 48
    start_radius: float = 1.1
    end_radius: float = 1.3
    tunnel: float = 1.7
    sigma_start: float = 0.4
    sigma_end: float = 0.5
    sigma_hit: float = 0.6
    sigma_seg: float = 0.35
    w_shape: float = 4.0
    w_prior: float = 0.6
    w_lm: float = 0.75
    w_prior_lm: float = 0.2
    w_accent: float = 0.5
    cap_penalty: float = 1.5
    keep: int = 32
    cap_variants: int = 12


DEFAULT_GLIDE = GlideParams()


def word_keys(word: str) -> tuple[int, ...] | None:
    """Folded letter-key sequence (0..25), apostrophes/hyphens skipped, repeats collapsed."""
    out: list[int] = []
    for ch in word:
        if ch in SKIPPED_CHARS:
            continue
        f = fold(ch)
        k = LETTER_INDEX.get(f)
        if k is None:
            if len(f) == 2 and f[0] in LETTER_INDEX and f[1] in LETTER_INDEX:
                for c in f:
                    kc = LETTER_INDEX[c]
                    if not out or out[-1] != kc:
                        out.append(kc)
                continue
            return None
        if not out or out[-1] != k:
            out.append(k)
    return tuple(out)


def layout_glide_keys(layout: Layout, row_height: float = ROW_HEIGHT) -> list[GlideKey]:
    """Extract letter keys from a `Layout` in (key widths, rows) units matching `lmk-ime`."""
    out: list[GlideKey] = []
    layer = layout.letters
    for i, ch in enumerate(layer.chars):
        lc = ch.lower()
        if len(lc) == 1 and lc in LETTER_INDEX:
            out.append(GlideKey(lc, float(layer.centres[i, 0]), float(layer.centres[i, 1]) / row_height))
    return out


def synth_gesture(
    word: str,
    keys: list[GlideKey],
    aspect: float,
    style: GestureStyle,
    rng: Rng,
) -> list[GlidePoint] | None:
    """Synthetic swipe gesture."""
    seq = word_keys(word)
    if not seq or len(seq) < 2:
        return None
    centre = {k.ch: (k.cx, k.cy * aspect) for k in keys}
    via: list[tuple[float, float]] = []
    n_seq = len(seq)
    for i, ki in enumerate(seq):
        c = centre.get(chr(97 + ki))
        if c is None:
            return None
        s = style.start_sigma if i == 0 else (style.end_sigma if i == n_seq - 1 else style.key_sigma)
        via.append((c[0] + s * rng.gauss(), c[1] + s * rng.gauss()))

    # overshoot along last segment
    a, b = via[-2], via[-1]
    seg_len = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
    over = abs(rng.gauss()) * style.overshoot
    tail = (b[0] + ((b[0] - a[0]) / seg_len) * over, b[1] + ((b[1] - a[1]) / seg_len) * over)

    # dense polyline with rounded corners
    dense: list[tuple[float, float]] = [via[0]]
    r = style.corner
    for i in range(1, len(via) - 1):
        p0, p1, p2 = via[i - 1], via[i], via[i + 1]
        ax = p1[0] + (p0[0] - p1[0]) * r
        ay = p1[1] + (p0[1] - p1[1]) * r
        bx = p1[0] + (p2[0] - p1[0]) * r
        by = p1[1] + (p2[1] - p1[1]) * r
        for k in range(13):
            t = k / 12.0
            u = 1.0 - t
            dense.append((u * u * ax + 2.0 * u * t * p1[0] + t * t * bx,
                          u * u * ay + 2.0 * u * t * p1[1] + t * t * by))
    dense.append(b)
    if over > 1e-6:
        dense.append(tail)

    cum = [0.0]
    for i in range(1, len(dense)):
        cum.append(cum[-1] + math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]))
    total = cum[-1]

    via_s: list[float] = []
    for vx, vy in via:
        best_s = 0.0
        best_d = math.inf
        for i, (dx, dy) in enumerate(dense):
            dd = math.hypot(dx - vx, dy - vy)
            if dd < best_d:
                best_d = dd
                best_s = cum[i]
        via_s.append(best_s)

    def speed_at(s_val: float) -> float:
        d = min(abs(s_val - v) for v in via_s)
        f = min(1.0, d / 0.8)
        smooth = f * f * (3.0 - 2.0 * f)
        return style.speed * (style.slowdown + (1.0 - style.slowdown) * smooth)

    def point_at(s_val: float) -> tuple[float, float]:
        idx = 1
        n_cum = len(cum)
        while idx < n_cum - 1 and cum[idx] < s_val:
            idx += 1
        seg = cum[idx] - cum[idx - 1]
        f = min(1.0, max(0.0, (s_val - cum[idx - 1]) / seg)) if seg > 0.0 else 0.0
        p, q = dense[idx - 1], dense[idx]
        return p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])

    dt = 1.0 / style.hz
    out: list[GlidePoint] = []
    s = 0.0
    t = 0.0
    while True:
        x, y = point_at(s)
        jx = style.jitter * rng.gauss() if out else 0.0
        jy = style.jitter * rng.gauss() if out else 0.0
        out.append(GlidePoint(x + jx, (y + jy) / aspect, t * 1000.0))
        if s >= total:
            break
        for _ in range(4):
            s += (speed_at(s) * dt) / 4.0
        if s > total:
            s = total
        t += dt
    return out


# ---------------------------------------------------------------------------- lexicon index


CONTRACTIONS: dict[str, list[tuple[str, float]]] = {
    "en": [
        ("I'm", 4e-3), ("don't", 4e-3), ("it's", 3e-3), ("I'll", 1.5e-3), ("can't", 1.5e-3), ("that's", 1.5e-3),
        ("you're", 1.2e-3), ("didn't", 1e-3), ("I've", 8e-4), ("won't", 6e-4), ("let's", 6e-4), ("doesn't", 5e-4),
        ("isn't", 5e-4), ("we're", 5e-4), ("they're", 4e-4), ("I'd", 4e-4), ("you'll", 3e-4), ("there's", 4e-4),
        ("wasn't", 3e-4), ("he's", 4e-4), ("she's", 3e-4), ("what's", 4e-4), ("haven't", 2e-4), ("couldn't", 2e-4),
        ("wouldn't", 2e-4), ("shouldn't", 8e-5), ("aren't", 1.5e-4), ("we'll", 1.5e-4), ("you've", 1.5e-4),
        ("we've", 1e-4), ("they'll", 6e-5), ("he'll", 6e-5), ("she'll", 4e-5), ("it'll", 6e-5), ("weren't", 5e-5),
        ("hasn't", 5e-5), ("hadn't", 4e-5), ("who's", 8e-5), ("where's", 8e-5), ("how's", 3e-5), ("here's", 1e-4),
        ("you'd", 8e-5), ("he'd", 5e-5), ("she'd", 3e-5), ("we'd", 4e-5), ("they'd", 3e-5), ("ain't", 5e-5),
        ("y'all", 1e-5), ("o'clock", 3e-5), ("that'll", 2e-5), ("there'll", 5e-6), ("mustn't", 1e-5),
        ("needn't", 5e-6), ("could've", 2e-5), ("would've", 2e-5), ("should've", 2e-5), ("ma'am", 3e-5),
    ],
    "nl": [("'s", 1e-4), ("z'n", 1e-4), ("d'r", 3e-5)],
    "pt": [("d'água", 5e-6)],
}

ELISIONS: dict[str, dict[str, int]] = {
    "fr": {
        "l'": 4000, "d'": 4000, "j'": 1200, "m'": 1200, "n'": 1200, "s'": 1200, "t'": 800,
        "c'": 150, "qu'": 300, "jusqu'": 40, "lorsqu'": 40, "puisqu'": 40,
    },
    "it": {
        "l'": 4000, "d'": 1500, "un'": 1500, "c'": 150, "dell'": 1000, "all'": 1000, "nell'": 800,
        "sull'": 500, "dall'": 500, "quest'": 300, "quell'": 300, "com'": 100, "dov'": 100,
    },
    "ca": {"l'": 3000, "d'": 2000, "m'": 600, "n'": 600, "s'": 600, "t'": 400},
}

_ELISION_VOWELS = frozenset("aeiouhyàâäéèêëîïôöùûüœæ")


@dataclass
class GlideWord:
    text: str
    logf: float
    lang: str


@dataclass
class _Template:
    keys: tuple[int, ...]
    inner_keys: tuple[int, ...]
    words: list[GlideWord]
    best: float


def parse_tsv(tsv: str, max_words: int = GLIDE_MAX_WORDS) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    total = 0.0
    for line in tsv.splitlines():
        tab = line.find("\t")
        if tab <= 0:
            continue
        try:
            count = float(line[tab + 1 :])
        except ValueError:
            continue
        if count > 0.0:
            total += count
            if len(rows) < max_words:
                w = line[:tab]
                if not w.isascii():
                    w = unicodedata.normalize("NFC", w)
                rows.append((w, count))
    if total <= 0.0:
        return []
    log_total = math.log(total)
    return [(w, math.log(c) - log_total) for w, c in rows]


class GlideIndex:
    """One language's glide lexicon index bucketed by (first_key, last_key)."""

    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.buckets: list[list[_Template]] = [[] for _ in range(26 * 26)]
        self._by_keys: dict[tuple[int, ...], _Template] = {}
        self.size = 0

    @classmethod
    def from_tsv(cls, lang: str, tsv: str, max_words: int = GLIDE_MAX_WORDS) -> GlideIndex:
        idx = cls(lang)
        idx.add_all(parse_tsv(tsv, max_words))
        return idx

    @classmethod
    def from_tsv_gz(cls, lang: str, path: Path, max_words: int = GLIDE_MAX_WORDS) -> GlideIndex:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return cls.from_tsv(lang, f.read(), max_words=max_words)

    def add_all(self, words: list[tuple[str, float]]) -> None:
        for w, lf in words:
            self.add(w, lf)
        for w, f in CONTRACTIONS.get(self.lang, []):
            self.add(w, math.log(f))
        elisions = list(ELISIONS.get(self.lang, {}).items())
        if elisions:
            most = max(n for _, n in elisions)
            share = math.log(ELISION_SHARE)
            n = 0
            for w, lf in words:
                if n >= most:
                    break
                if not w or w[0] not in _ELISION_VOWELS:
                    continue
                for pref, upto in elisions:
                    if n < upto:
                        self.add(pref + w, lf + share)
                n += 1

    def add(self, text: str, logf: float) -> None:
        keys = word_keys(text)
        if not keys or len(keys) < 2:
            return
        t = self._by_keys.get(keys)
        if t is None:
            t = _Template(keys=keys, inner_keys=keys[1:-1], words=[], best=-math.inf)
            self._by_keys[keys] = t
            self.buckets[keys[0] * 26 + keys[-1]].append(t)
        for existing in t.words:
            if existing.text == text:
                if logf > existing.logf:
                    existing.logf = logf
                break
        else:
            t.words.append(GlideWord(text=text, logf=logf, lang=self.lang))
            self.size += 1
        if logf > t.best:
            t.best = logf

    @property
    def templates(self) -> int:
        return len(self._by_keys)


_INDEX_CACHE: dict[tuple[str, str], GlideIndex] = {}


def load_glide_index(lang: str, lexicon_dir: Path | None = None) -> GlideIndex:
    base = (lexicon_dir or DEFAULT_LEXICON_DIR).resolve()
    key = (lang, str(base))
    if key not in _INDEX_CACHE:
        path = base / f"{lang}.tsv.gz"
        _INDEX_CACHE[key] = GlideIndex.from_tsv_gz(lang, path)
    return _INDEX_CACHE[key]


def load_glide_indexes(lang: str, lexicon_dir: Path | None = None) -> list[GlideIndex]:
    """Load lexicon index(es) for `lang` (compound codes like `en_ro` load the union)."""
    parts = [p for p in lang.split("_") if p] if "_" in lang else [lang]
    return [load_glide_index(p, lexicon_dir) for p in parts]


# --------------------------------------------------------------------------- geometry & DP


def resample(xs: np.ndarray, ys: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    m = len(xs)
    if m == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    if m == 1:
        return np.full(n, xs[0], dtype=np.float64), np.full(n, ys[0], dtype=np.float64)
    seg = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.empty(m, dtype=np.float64)
    cum[0] = 0.0
    np.cumsum(seg, out=cum[1:])
    total = float(cum[-1])
    if total <= 1e-9:
        return np.full(n, xs[0], dtype=np.float64), np.full(n, ys[0], dtype=np.float64)
    s = np.linspace(0.0, total, n)
    ox = np.interp(s, cum, xs)
    oy = np.interp(s, cum, ys)
    return ox, oy


def _normalise(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cx = float(xs.mean())
    cy = float(ys.mean())
    scale = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 1e-6)
    return (xs - cx) / scale, (ys - cy) / scale


def _seg_dist2_vec(
    px: np.ndarray, py: np.ndarray, ax: float, ay: float, bx: float, by: float
) -> np.ndarray:
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 > 0.0:
        t = ((px - ax) * dx + (py - ay) * dy) / l2
        np.clip(t, 0.0, 1.0, out=t)
        ex = ax + t * dx - px
        ey = ay + t * dy - py
    else:
        ex = ax - px
        ey = ay - py
    return ex * ex + ey * ey


@dataclass
class Gesture:
    pts_x: np.ndarray
    pts_y: np.ndarray
    shape_x: np.ndarray
    shape_y: np.ndarray
    length: float
    kx: np.ndarray  # (26,)
    ky: np.ndarray  # (26,)
    dmin: np.ndarray  # (26,)
    _hit_cache: dict[float, np.ndarray]
    _seg_cache: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray]]


def prepare_gesture(points: list[GlidePoint], keys: list[GlideKey], aspect: float, n: int) -> Gesture:
    xs_list: list[float] = []
    ys_list: list[float] = []
    for p in points:
        y = p.y * aspect
        if xs_list and xs_list[-1] == p.x and ys_list[-1] == y:
            continue
        xs_list.append(p.x)
        ys_list.append(y)
    pts_x, pts_y = resample(np.asarray(xs_list, dtype=np.float64), np.asarray(ys_list, dtype=np.float64), n)
    shape_x, shape_y = _normalise(pts_x, pts_y)
    length = float(np.hypot(np.diff(pts_x), np.diff(pts_y)).sum())

    kx = np.full(26, np.nan, dtype=np.float64)
    ky = np.full(26, np.nan, dtype=np.float64)
    for k in keys:
        idx = LETTER_INDEX.get(k.ch)
        if idx is not None:
            kx[idx] = k.cx
            ky[idx] = k.cy * aspect

    dmin = np.full(26, np.inf, dtype=np.float64)
    # Vectorized key-to-segment distance across all (n-1) gesture segments
    ax = pts_x[:-1]
    ay = pts_y[:-1]
    dx = np.diff(pts_x)
    dy = np.diff(pts_y)
    l2 = dx * dx + dy * dy
    l2_safe = np.where(l2 > 0.0, l2, 1.0)
    for k in range(26):
        xk = kx[k]
        if math.isnan(xk):
            continue
        yk = ky[k]
        d0 = (pts_x[0] - xk) ** 2 + (pts_y[0] - yk) ** 2
        if n > 1:
            t = np.where(l2 > 0.0, ((xk - ax) * dx + (yk - ay) * dy) / l2_safe, 0.0)
            np.clip(t, 0.0, 1.0, out=t)
            ex = ax + t * dx - xk
            ey = ay + t * dy - yk
            best = min(d0, float((ex * ex + ey * ey).min()))
        else:
            best = d0
        dmin[k] = math.sqrt(best)

    return Gesture(
        pts_x=pts_x,
        pts_y=pts_y,
        shape_x=shape_x,
        shape_y=shape_y,
        length=length,
        kx=kx,
        ky=ky,
        dmin=dmin,
        _hit_cache={},
        _seg_cache={},
    )


def _start_cost(g: Gesture, k: int, p: GlideParams) -> float:
    return ((g.pts_x[0] - g.kx[k]) ** 2 + (g.pts_y[0] - g.ky[k]) ** 2) / (2.0 * p.sigma_start * p.sigma_start)


def _end_cost(g: Gesture, k: int, p: GlideParams) -> float:
    return ((g.pts_x[-1] - g.kx[k]) ** 2 + (g.pts_y[-1] - g.ky[k]) ** 2) / (2.0 * p.sigma_end * p.sigma_end)


def location_cost(g: Gesture, keys: tuple[int, ...] | list[int], p: GlideParams, limit: float = math.inf) -> float:
    """Monotone alignment DP matching `lmk-ime/src/glide.rs` using NumPy ufuncs."""
    n = len(g.pts_x)
    m = len(keys)
    hs = 1.0 / (2.0 * p.sigma_hit * p.sigma_hit)
    hit_table = g._hit_cache.get(hs)
    if hit_table is None:
        hit_table = ((g.pts_x[None, :] - g.kx[:, None]) ** 2 + (g.pts_y[None, :] - g.ky[:, None]) ** 2) * hs
        g._hit_cache[hs] = hit_table

    step = g.length / max(1, n - 1)
    ss = step / (2.0 * p.sigma_seg * p.sigma_seg)

    prev = np.full(n, np.inf, dtype=np.float64)
    prev[0] = _start_cost(g, keys[0], p)
    end = _end_cost(g, keys[-1], p)
    best_before = np.empty(n, dtype=np.float64)
    best_before[0] = np.inf
    seg_cache = g._seg_cache

    for i in range(1, m):
        ka = keys[i - 1]
        kb = keys[i]
        ckey = (ka, kb, ss)
        cached = seg_cache.get(ckey)
        if cached is None:
            c = _seg_dist2_vec(g.pts_x, g.pts_y, float(g.kx[ka]), float(g.ky[ka]), float(g.kx[kb]), float(g.ky[kb])) * ss
            pref = np.cumsum(c)
            pref_prev = np.empty(n, dtype=np.float64)
            pref_prev[0] = 0.0
            pref_prev[1:] = pref[:-1]
            cached = (pref, pref_prev)
            seg_cache[ckey] = cached
        pref, pref_prev = cached

        cand = prev - pref
        np.minimum.accumulate(cand[:-1], out=best_before[1:])
        via = pref_prev + best_before
        reach = np.minimum(via, prev)

        if i == m - 1:
            ans = float(reach[-1]) + end
            return ans if ans <= limit else math.inf

        prev = reach + hit_table[kb]
        if float(prev.min()) > limit:
            return math.inf

    return float(prev[-1])


def shape_cost(g: Gesture, keys: tuple[int, ...] | list[int]) -> float:
    idx = np.asarray(keys, dtype=np.intp)
    tx, ty = _normalise(*resample(g.kx[idx], g.ky[idx], len(g.pts_x)))
    return float(np.hypot(tx - g.shape_x, ty - g.shape_y).mean())


# --------------------------------------------------------------------------- decoding & rescoring


@dataclass
class GlideCandidate:
    text: str
    base: str
    lang: str
    geo: float
    logf: float
    cap: bool
    accent_gap: float
    lm: float | None
    score: float


@dataclass
class GlideDecoding:
    candidates: list[GlideCandidate]
    rank: list[GlideCandidate]
    timing_ms: float
    templates_seen: int
    templates_scored: int


def _accent_key(w: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")


def final_score(c: GlideCandidate, lm: float | None, p: GlideParams = DEFAULT_GLIDE) -> float:
    if lm is None:
        return c.geo + p.w_prior * c.logf - (50.0 if c.cap else 0.0)
    return c.geo + p.w_lm * lm + p.w_prior_lm * c.logf + p.w_accent * c.accent_gap - (p.cap_penalty if c.cap else 0.0)


def _upper_first(w: str) -> str:
    if not w:
        return w
    first = w[0]
    up = "ß" if first == "ß" else first.upper()
    return up + w[1:]


def apply_case(w: str, mode: UpperMode) -> str:
    if mode == "all":
        return w.upper()
    if mode == "first":
        return _upper_first(w)
    return w


def _keys_near(g: Gesture, x: float, y: float, radius: float) -> list[int]:
    out: list[tuple[float, int]] = []
    best_k = -1
    best_d = math.inf
    for k in range(26):
        xk = float(g.kx[k])
        if math.isnan(xk):
            continue
        d = math.hypot(xk - x, float(g.ky[k]) - y)
        if d <= radius:
            out.append((d, k))
        if d < best_d:
            best_d = d
            best_k = k
    if not out and best_k >= 0:
        out.append((best_d, best_k))
    out.sort(key=lambda item: item[0])
    return [k for _, k in out]


def decode_glide(
    points: list[GlidePoint],
    keys: list[GlideKey],
    aspect: float,
    indexes: list[GlideIndex],
    upper: UpperMode = "none",
    params: GlideParams = DEFAULT_GLIDE,
) -> GlideDecoding:
    """Geometric decoding over `indexes`, matching `lmk-ime/src/glide.rs`."""
    t0 = time.perf_counter()
    g = prepare_gesture(points, keys, aspect, params.n)
    starts = _keys_near(g, float(g.pts_x[0]), float(g.pts_y[0]), params.start_radius)
    ends = _keys_near(g, float(g.pts_x[-1]), float(g.pts_y[-1]), params.end_radius)
    pool = max(params.keep * 4, 64)
    hs = 1.0 / (2.0 * params.sigma_hit * params.sigma_hit)
    tunnel = params.tunnel
    w_prior = params.w_prior
    dmin = g.dmin.tolist()

    # Min-heap of (bound_key, tie_id, template, loc)
    heap: list[tuple[float, int, _Template, float]] = []
    tie = 0
    seen = 0
    scored = 0

    for idx in indexes:
        buckets = idx.buckets
        for s in starts:
            sc = _start_cost(g, s, params)
            base_idx = s * 26
            for e in ends:
                bucket = buckets[base_idx + e]
                seen += len(bucket)
                if not bucket:
                    continue
                se = sc + _end_cost(g, e, params)
                for t in bucket:
                    lb = se
                    ok = True
                    for ik in t.inner_keys:
                        d = dmin[ik]
                        if d > tunnel:
                            ok = False
                            break
                        lb += d * d * hs
                    if not ok:
                        continue
                    limit = (w_prior * t.best - heap[0][0]) if len(heap) >= pool else math.inf
                    if lb >= limit:
                        continue
                    scored += 1
                    loc = location_cost(g, t.keys, params, limit)
                    if not math.isfinite(loc):
                        continue
                    bkey = -loc + w_prior * t.best
                    if len(heap) < pool:
                        tie += 1
                        heapq.heappush(heap, (bkey, tie, t, loc))
                    elif bkey > heap[0][0]:
                        tie += 1
                        heapq.heapreplace(heap, (bkey, tie, t, loc))

    by_text: dict[str, GlideCandidate] = {}
    for _, _, t, loc in heap:
        geo = -loc - (params.w_shape * shape_cost(g, t.keys) if params.w_shape else 0.0)
        for w in t.words:
            text = apply_case(w.text, upper)
            score = geo + w_prior * w.logf
            prev = by_text.get(text)
            if prev is not None and prev.score >= score:
                continue
            by_text[text] = GlideCandidate(
                text=text,
                base=w.text,
                lang=w.lang,
                geo=geo,
                logf=w.logf,
                cap=False,
                accent_gap=0.0,
                lm=None,
                score=score,
            )

    candidates = sorted(by_text.values(), key=lambda c: -c.score)[: params.keep]
    rank = list(candidates)
    if upper == "none":
        cap_n = params.keep if any(i.lang == "de" for i in indexes) else params.cap_variants
        for c in candidates[:cap_n]:
            cap = _upper_first(c.text)
            if cap != c.text and cap not in by_text and len(rank) < 64:
                cap_cand = GlideCandidate(
                    text=cap,
                    base=c.base,
                    lang=c.lang,
                    geo=c.geo,
                    logf=c.logf,
                    cap=True,
                    accent_gap=0.0,
                    lm=None,
                    score=0.0,
                )
                cap_cand.score = final_score(cap_cand, None, params)
                rank.append(cap_cand)

    top_accent: dict[str, float] = {}
    for c in rank:
        ak = _accent_key(c.text)
        prev_top = top_accent.get(ak, -math.inf)
        if c.logf > prev_top:
            top_accent[ak] = c.logf
    for c in rank:
        c.accent_gap = c.logf - top_accent[_accent_key(c.text)]

    return GlideDecoding(
        candidates=candidates,
        rank=rank,
        timing_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        templates_seen=seen,
        templates_scored=scored,
    )


def rescore(
    decoding: GlideDecoding,
    lm_scores: list[float],
    params: GlideParams = DEFAULT_GLIDE,
) -> list[GlideCandidate]:
    """Combine geometric score with LM scores for `decoding.rank` (same order)."""
    out: list[GlideCandidate] = []
    for i, c in enumerate(decoding.rank):
        v = lm_scores[i] if i < len(lm_scores) else None
        ok = isinstance(v, (int, float)) and math.isfinite(v) and v > -1e8
        lm_val = float(v) if ok else None
        out.append(
            GlideCandidate(
                text=c.text,
                base=c.base,
                lang=c.lang,
                geo=c.geo,
                logf=c.logf,
                cap=c.cap,
                accent_gap=c.accent_gap,
                lm=lm_val,
                score=final_score(c, lm_val if lm_val is not None else UNSCORED_LM, params),
            )
        )
    out.sort(key=lambda c: -c.score)
    seen: set[str] = set()
    deduped: list[GlideCandidate] = []
    for c in out:
        if c.text not in seen:
            seen.add(c.text)
            deduped.append(c)
    return deduped


# --------------------------------------------------------------------------- eval simulation


def auto_cap_at(context: str) -> bool:
    """Matches `auto_cap_at` at the end of `context`."""
    i = len(context)
    saw_space = False
    while i > 0 and context[i - 1] in (" ", "\u00a0", "\t"):
        i -= 1
        saw_space = True
    if i == 0:
        return True
    ch = context[i - 1]
    if ch == "\n":
        return True
    return saw_space and ch in ".!?…"


def sim_glide(
    client: Client,
    cfg,
    lang: str,
    layout: Layout,
    *,
    lexicon_dir: Path | None = None,
    params: GlideParams = DEFAULT_GLIDE,
) -> list[dict]:
    """Simulate swipe typing for every swipable word (>= 2 letter keys) in `lang`."""
    from .metrics import doc_prefix, iter_words

    keys = layout_glide_keys(layout)
    aspect = ROW_HEIGHT
    indexes = load_glide_indexes(lang, lexicon_dir=lexicon_dir)
    cases: list[dict] = []

    for style_name in cfg.glide_styles:
        style = STYLES[style_name]
        for si, wi, sent, span in iter_words(lang, cfg):
            word = span.text
            ks = word_keys(word)
            if not ks or len(ks) < 2:
                continue
            context = doc_prefix(lang, cfg, si) + sent[: span.start]
            rng = Rng(hash_seed(f"{cfg.seed}:{lang}:{si}:{wi}:{word}:{style_name}"))
            pts = synth_gesture(word, keys, aspect, style, rng)
            if pts is None:
                continue
            upper: UpperMode = "first" if auto_cap_at(context) else "none"
            dec = decode_glide(pts, keys, aspect, indexes, upper=upper, params=params)
            geo_texts = [c.text for c in dec.candidates]
            rank_words = [c.text for c in dec.rank]
            geo_top1 = bool(geo_texts[:1] == [word])
            geo_top3 = word in geo_texts[:3]

            case: dict = {
                "metric": "glide",
                "lang": lang,
                "style": style_name,
                "sent": si,
                "word_idx": wi,
                "word": word,
                "context": context,
                "upper": upper,
                "geo_texts": geo_texts[:3],
                "geo_top1": geo_top1,
                "geo_top3": geo_top3,
                "decode_ms": dec.timing_ms,
                "rank_n": len(rank_words),
            }
            if not rank_words:
                case.update(
                    lm_texts=[],
                    lm_top1=False,
                    lm_top3=False,
                    lm_rescued=False,
                    lm_broken=False,
                    response=None,
                    rtt_ms=0.0,
                    error=None,
                )
            else:
                res = client.rank(context, rank_words, tag=f"{lang}:glide", lang=lang)
                case.update(response=res.response, rtt_ms=round(res.rtt_ms, 2), error=res.error)
                if res.ok:
                    rescored = rescore(dec, res.scores, params=params)
                    lm_texts = [c.text for c in rescored]
                    lm_top1 = bool(lm_texts[:1] == [word])
                    lm_top3 = word in lm_texts[:3]
                    case.update(
                        lm_texts=lm_texts[:3],
                        lm_top1=lm_top1,
                        lm_top3=lm_top3,
                        lm_rescued=(not geo_top1) and lm_top1,
                        lm_broken=geo_top1 and (not lm_top1),
                    )
            cases.append(case)
    return cases

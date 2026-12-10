"""Tap simulator reproducing the IME's tap model.

Geometry is in key-width units: every row sums to 10 units, key height is
ROW_HEIGHT (1.35) units (layout.json note). A noisy press point is the target
key centre plus an isotropic Gaussian (sigma_true key widths). The client then
converts the press into a Tap with an isotropic Gaussian per char key of the
current layer (sigma 0.42 key widths for touch, y sigma scaled by
keyHeight/keyWidth), keeps p >= 0.01 (at most 8), renormalises, natural logs.
"""

from __future__ import annotations

import json
import math
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import DEFAULT_LAYOUT
from .text import fold

ROW_HEIGHT = 1.35
CLIENT_SIGMA = {"touch": 0.42, "pen": 0.42, "mouse": 0.22}
# clean: every press at its key's centre (the literal is always right: any correction is false)
NOISE_PRESETS = {"clean": 0.0, "careful": 0.30, "normal": 0.40, "sloppy": 0.55}
MIN_P = 0.01
MAX_KEYS = 8

Tap = dict  # {"keys": [[char, logp], ...], "src": str}


@dataclass
class Layer:
    chars: list[str]
    centres: np.ndarray  # (n, 2) x, y in key-width units

    def index(self, ch: str) -> int:
        return self.chars.index(ch)


@dataclass(frozen=True)
class Rect:
    """A key rectangle in key-width units (y grows downwards)."""

    x0: float
    x1: float
    y0: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class Layout:
    layers: dict[str, Layer]
    longpress: dict[str, list[str]]
    physical_neighbors: dict[str, str] = field(default_factory=dict)
    # the letters layer's space bar (None: the layout has none)
    space_bar: Rect | None = None

    @property
    def letters(self) -> Layer:
        return self.layers["letters"]


def load_layout(path: str | Path | None = None, row_height: float = ROW_HEIGHT) -> Layout:
    data = json.loads(Path(path or DEFAULT_LAYOUT).read_text(encoding="utf-8"))
    layers: dict[str, Layer] = {}
    bar: Rect | None = None
    for name, rows in data["layers"].items():
        chars: list[str] = []
        centres: list[tuple[float, float]] = []
        for r, row in enumerate(rows):
            x = 0.0
            for key in row:
                w = float(key.get("w", key.get("gap", 1.0)))
                if "k" in key:
                    if key["k"] not in chars:  # first occurrence wins
                        chars.append(key["k"])
                        centres.append((x + w / 2.0, (r + 0.5) * row_height))
                elif key.get("action") == "space" and name == "letters":
                    bar = Rect(x, x + w, r * row_height, (r + 1) * row_height)
                x += w
        layers[name] = Layer(chars, np.array(centres, dtype=np.float64))
    return Layout(layers, data.get("longpress", {}), data.get("physicalNeighbors", {}), bar)


def exact_tap(ch: str) -> Tap:
    return {"keys": [[ch, 0.0]], "src": "exact"}


def client_tap(
    layer: Layer,
    point: np.ndarray,
    *,
    src: str = "touch",
    upper: bool = False,
    row_height: float = ROW_HEIGHT,
) -> Tap:
    """The Tap the client sends for a press at `point` (key-width units)."""
    sigma = CLIENT_SIGMA[src]
    sx, sy = sigma, sigma * row_height  # keyWidth == 1 unit
    d = layer.centres - point[None, :]
    ll = -0.5 * ((d[:, 0] / sx) ** 2 + (d[:, 1] / sy) ** 2)
    ll -= ll.max()
    p = np.exp(ll)
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    keep = [i for i in order if p[i] >= MIN_P][:MAX_KEYS]
    if not keep:  # cannot happen (max p >= 1/n_keys > 0.01 for small layers) but be safe
        keep = [int(order[0])]
    pk = p[keep] / p[keep].sum()
    keys = []
    for i, pi in zip(keep, pk):
        ch = layer.chars[i]
        if upper:
            ch = ch.upper()
        keys.append([ch, float(math.log(pi))])
    return {"keys": keys, "src": src}


def _default_space_components() -> list[dict]:
    # two thumbs: the left on the bar's left part, the right on its right part (presses on the
    # space key sit right of its centre: Azenkot & Zhai 2012), low on the bar
    return [
        {"x": -1.0, "y": 0.2, "sx": 0.7, "sy": 0.3, "rho": 0.0, "w": 0.4},
        {"x": 1.0, "y": 0.2, "sx": 0.7, "sy": 0.3, "rho": 0.0, "w": 0.6},
    ]


@dataclass
class TouchV2:
    """Touch model v2 (matching `lmk-ime/src/taps.rs`): ONE posterior over the char keys and
    the space bar. Units: x in key widths, y in rows (the keyboard frame).

    * a char key: a Gaussian at its centre + `offset` (dx, dy) with covariance (sx, sy, rho);
      rho is `-tilt` left of the keyboard's centre and `+tilt` right of it (a thumb reaching
      diagonally); `keys` overrides any of dx, dy, sx, sy, rho per char;
    * the space bar: a mixture of Gaussians (`space`: x / y relative to the bar's centre, sx,
      sy, rho, weight w), plus a log prior `space_prior` (relative to one key);
    * `insert`: "hit" = the key under the press decides letter vs space (the posterior only
      informs MERGE / SPLIT), "argmax" = the posterior's argmax (the hard variant: the border
      is where the model puts it, e.g. on the bar's top sliver);
    * `merge_min`: a space press whose letters' mass reaches it makes the next word's requests
      carry `merge`.
    """

    sx: float = CLIENT_SIGMA["touch"]
    sy: float = CLIENT_SIGMA["touch"]
    dx: float = 0.0
    dy: float = 0.0
    tilt: float = 0.0
    keys: dict = field(default_factory=dict)
    space: list = field(default_factory=_default_space_components)
    space_prior: float = 0.0
    insert: str = "hit"
    merge_min: float = 0.3


def _lognorm2(dx: np.ndarray, dy: np.ndarray, sx, sy, rho) -> np.ndarray:
    """log N((dx, dy); 0, [[sx^2, rho sx sy], [rho sx sy, sy^2]])."""
    one = 1.0 - rho * rho
    zx, zy = dx / sx, dy / sy
    q = (zx * zx - 2.0 * rho * zx * zy + zy * zy) / one
    return -0.5 * q - np.log(2.0 * math.pi * sx * sy * np.sqrt(one))


def touch_posterior(layout: Layout, point: np.ndarray, tm: TouchV2,
                    row_height: float = ROW_HEIGHT) -> tuple[np.ndarray, float]:
    """(log P(char | press) per char of the letters layer, log P(space | press))."""
    bar = layout.space_bar
    assert bar is not None, "layout has no space bar"
    layer = layout.letters
    x, y = float(point[0]), float(point[1]) / row_height
    cx, cy = layer.centres[:, 0], layer.centres[:, 1] / row_height
    n = len(layer.chars)
    p = {k: np.empty(n) for k in ("dx", "dy", "sx", "sy", "rho")}
    for i, ch in enumerate(layer.chars):
        o = tm.keys.get(ch, {})
        side = -1.0 if cx[i] < 5.0 else (1.0 if cx[i] > 5.0 else 0.0)
        p["dx"][i] = o.get("dx", tm.dx)
        p["dy"][i] = o.get("dy", tm.dy)
        p["sx"][i] = o.get("sx", tm.sx)
        p["sy"][i] = o.get("sy", tm.sy)
        p["rho"][i] = o.get("rho", side * tm.tilt)
    ll = _lognorm2(x - (cx + p["dx"]), y - (cy + p["dy"]), p["sx"], p["sy"], p["rho"])
    bx, by = bar.cx, bar.cy / row_height
    comps = [math.log(c["w"]) + float(_lognorm2(np.array(x - (bx + c["x"])), np.array(y - (by + c["y"])),
                                                 c["sx"], c["sy"], c.get("rho", 0.0)))
             for c in tm.space if c["w"] > 0]
    ls = float(np.logaddexp.reduce(comps)) + tm.space_prior
    z = float(np.logaddexp.reduce(np.append(ll, ls)))
    return ll - z, ls - z


def on_space_bar(layout: Layout, point: np.ndarray) -> bool:
    """A press the keyboard hands to the space key: on the bar or below it (no keys there)."""
    bar = layout.space_bar
    return bar is not None and bar.x0 <= point[0] < bar.x1 and point[1] >= bar.y0


def posterior_tap(layout: Layout, point: np.ndarray, tm: TouchV2, *, upper: bool = False,
                  row_height: float = ROW_HEIGHT) -> tuple[Tap, float]:
    """The letters' tap of a press (renormalised over the letters, p >= MIN_P, at most MAX_KEYS)
    and log P(space | press)."""
    ll, ls = touch_posterior(layout, point, tm, row_height)
    return _letters_tap(layout.letters, np.exp(ll - ll.max()), upper, "touch"), ls


def _letters_tap(layer: Layer, p: np.ndarray, upper: bool, src: str) -> Tap:
    order = np.argsort(-p, kind="stable")
    keep = [i for i in order if p[i] / p.sum() >= MIN_P][:MAX_KEYS] or [int(order[0])]
    pk = p[keep] / p[keep].sum()
    keys = []
    for i, pi in zip(keep, pk):
        ch = layer.chars[i]
        keys.append([ch.upper() if upper else ch, float(math.log(pi))])
    return {"keys": keys, "src": src}


def rng_for(seed: int, *parts: object) -> np.random.Generator:
    """Deterministic generator keyed on seed + arbitrary labels (order independent of run order)."""
    words = [seed & 0xFFFFFFFF] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(words))


@dataclass
class TypingModel:
    layout: Layout
    sigma_true: float = NOISE_PRESETS["normal"]
    p_longpress: float = 0.5
    src: str = "touch"
    row_height: float = ROW_HEIGHT
    last_point: np.ndarray | None = field(default=None, repr=False)

    def tap_char(self, ch: str, rng: np.random.Generator) -> tuple[Tap, dict]:
        """Simulate typing one char. Returns (tap, info) where info records how it was typed."""
        letters = self.layout.letters
        lower = ch.lower()
        upper = ch != lower and len(lower) == 1
        if lower in letters.chars:
            return self._spatial(lower, upper, rng), {"how": "spatial"}
        base = fold(ch)
        if len(base) == 1 and base in letters.chars and base != lower:
            # accented letter: long-press (exact) or tap the base letter spatially
            alts = self.layout.longpress.get(base, [])
            if lower in alts and rng.random() < self.p_longpress:
                return exact_tap(ch), {"how": "longpress"}
            if lower not in alts:
                # no way to type it on this layout except via an exact insertion
                return exact_tap(ch), {"how": "exact"}
            return self._spatial(base, upper, rng), {"how": "folded"}
        return exact_tap(ch), {"how": "exact"}

    def _spatial(self, key: str, upper: bool, rng: np.random.Generator) -> Tap:
        layer = self.layout.letters
        centre = layer.centres[layer.index(key)]
        point = centre + rng.normal(0.0, self.sigma_true, size=2)
        self.last_point = point
        return client_tap(layer, point, src=self.src, upper=upper, row_height=self.row_height)

    def type_word_points(self, word: str, rng: np.random.Generator) -> tuple[list[Tap], list[str], list]:
        """`type_word` (the same taps and draws) plus each spatial press's point (None: exact)."""
        taps, hows, points = [], [], []
        for ch in word:
            self.last_point = None
            t, info = self.tap_char(ch, rng)
            taps.append(t)
            hows.append(info["how"])
            points.append(self.last_point if info["how"] in ("spatial", "folded") else None)
        return taps, hows, points

    def type_word(self, word: str, rng: np.random.Generator) -> tuple[list[Tap], list[str]]:
        taps, hows = [], []
        for ch in word:
            t, info = self.tap_char(ch, rng)
            taps.append(t)
            hows.append(info["how"])
        return taps, hows


def literal_of(taps: list[Tap]) -> str:
    """The literal: argmax keys of the taps (keys are sorted desc)."""
    return "".join(max(t["keys"], key=lambda k: k[1])[0] for t in taps)

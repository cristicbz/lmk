"""Reference implementation of tap-alignment scoring (candidate word vs taps), used by
the mock server. Not used by the harness metrics themselves."""

from __future__ import annotations

import math

from .text import fold

NEG_INF = float("-inf")

DEFAULTS = {
    "case_penalty": -2.0,
    "accent_penalty": -1.5,
    "skip_char": -5.0,
    "extra_tap": -5.0,
    "transpose": -5.0,
}


def _lse(xs: list[float]) -> float:
    m = max(xs, default=NEG_INF)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(x - m) for x in xs))


def char_vs_tap(cand: str, tap: dict, p: dict) -> float:
    scores = []
    for key, logp in tap["keys"]:
        if key == cand:
            scores.append(logp)
        elif key.lower() == cand.lower() or key.upper() == cand.upper():
            scores.append(logp + p["case_penalty"])
        elif len(key) == 1 and fold(key) == key.lower() and fold(cand) == key.lower():
            # unaccented tap key, accented candidate folding onto it. The folding table
            # only covers a lower-case key; for a shifted key ("E" vs
            # "É") we also allow it, adding case_penalty when the cases differ.
            s = logp + p["accent_penalty"]
            if key.isupper() != cand.isupper():
                s += p["case_penalty"]
            scores.append(s)
    return _lse(scores)


def spatial_score(word: str, taps: list[dict], params: dict | None = None) -> float:
    p = {**DEFAULTS, **(params or {})}
    m, n = len(word), len(taps)
    if n == 0:
        return 0.0
    D = [[NEG_INF] * (n + 1) for _ in range(m + 1)]
    D[0][0] = 0.0
    match = [[char_vs_tap(word[i], taps[j], p) for j in range(n)] for i in range(m)]
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 and j == 0:
                continue
            best = NEG_INF
            if i > 0 and j > 0:
                best = max(best, D[i - 1][j - 1] + match[i - 1][j - 1])
            if i > 0:
                best = max(best, D[i - 1][j] + p["skip_char"])
            if j > 0:
                best = max(best, D[i][j - 1] + p["extra_tap"])
            if i > 1 and j > 1:
                best = max(best, D[i - 2][j - 2] + p["transpose"]
                           + match[i - 2][j - 1] + match[i - 1][j - 2])
            D[i][j] = best
    return max(D[i][n] for i in range(m + 1))

"""Minimal synchronous client for POST /api/predict, POST /api/rank and GET /api/health."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class PredictResult:
    request: dict
    response: dict | None
    rtt_ms: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.response is not None

    @property
    def suggestions(self) -> list[dict]:
        return (self.response or {}).get("suggestions") or []

    @property
    def texts(self) -> list[str]:
        return [s.get("text", "") for s in self.suggestions]

    @property
    def autocorrect(self) -> str | None:
        ac = (self.response or {}).get("autocorrect")
        return ac.get("text") if ac else None

    @property
    def literal(self) -> str | None:
        lit = (self.response or {}).get("literal")
        return lit.get("text") if lit else None

    @property
    def mode(self) -> str | None:
        return (self.response or {}).get("mode")

    @property
    def timing(self) -> dict:
        return (self.response or {}).get("timing") or {}


@dataclass
class RankResult:
    request: dict
    response: dict | None
    rtt_ms: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.response is not None

    @property
    def scores(self) -> list[float]:
        return (self.response or {}).get("scores") or []

    @property
    def language(self) -> str | None:
        return (self.response or {}).get("language")

    @property
    def timing(self) -> dict:
        return (self.response or {}).get("timing") or {}


class AbortRun(RuntimeError):
    """Raised when the first FAIL_FAST requests of a run all fail (bad params, server down...)."""


FAIL_FAST = 5


@dataclass
class Client:
    server: str = "http://localhost:8765"
    params: dict = field(default_factory=dict)
    timeout: float = 60.0
    debug: bool = False
    # which `languages` to send: "own" = the corpus language, "own+en",
    # "all" = omit the field (server detects among all), or an explicit comma list
    languages: str = "own"

    def languages_for(self, lang: str | None) -> list[str] | None:
        mode = self.languages
        if mode == "all" or lang is None:
            return None
        if mode == "own":
            if "_" in lang:
                return [p for p in lang.split("_") if p]
            return [lang]
        if mode == "own+en":
            parts = [p for p in lang.split("_") if p] if "_" in lang else [lang]
            return parts if "en" in parts else [*parts, "en"]
        return [c.strip() for c in mode.split(",") if c.strip()]

    def __post_init__(self) -> None:
        self.server = self.server.rstrip("/")
        self._http = httpx.Client(timeout=self.timeout)
        self.log: list[dict] = []  # latency samples for every request

    def close(self) -> None:
        self._http.close()

    def health(self) -> dict[str, Any]:
        r = self._http.get(f"{self.server}/api/health", timeout=5.0)
        r.raise_for_status()
        return r.json()

    def predict(
        self, context: str, taps: list, n: int = 3, tag: str = "", lang: str | None = None,
        extra: dict | None = None,
    ) -> PredictResult:
        body: dict[str, Any] = {"context": context, "taps": taps, "n": n, "debug": self.debug}
        if extra:
            body.update(extra)
        langs = self.languages_for(lang)
        if langs is not None:
            body["languages"] = langs
        if self.params:
            body["params"] = self.params
        t0 = time.perf_counter()
        try:
            r = self._http.post(f"{self.server}/api/predict", json=body)
            rtt = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                res = PredictResult(body, None, rtt, f"HTTP {r.status_code}: {r.text[:300]}")
            else:
                data = r.json()
                if isinstance(data, dict) and data.get("type") == "error":
                    res = PredictResult(body, None, rtt, f"error: {data.get('message')}")
                else:
                    res = PredictResult(body, data, rtt)
        except (httpx.HTTPError, ValueError) as e:
            rtt = (time.perf_counter() - t0) * 1000.0
            res = PredictResult(body, None, rtt, f"{type(e).__name__}: {e}")
        tm = res.timing
        self.log.append({
            "tag": tag,
            "rtt_ms": res.rtt_ms,
            "total_ms": tm.get("total_ms"),
            "cache_hit": tm.get("cache_hit"),
            "error": res.error,
        })
        if len(self.log) == FAIL_FAST and all(r["error"] for r in self.log):
            raise AbortRun(f"first {FAIL_FAST} requests failed; last error: {res.error}")
        return res

    def rank(
        self,
        context: str,
        words: list[str],
        tag: str = "",
        lang: str | None = None,
    ) -> RankResult:
        body: dict[str, Any] = {"context": context, "words": list(words)}
        langs = self.languages_for(lang)
        if langs is not None:
            body["languages"] = langs
        t0 = time.perf_counter()
        try:
            r = self._http.post(f"{self.server}/api/rank", json=body)
            rtt = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                res = RankResult(body, None, rtt, f"HTTP {r.status_code}: {r.text[:300]}")
            else:
                data = r.json()
                if isinstance(data, dict) and data.get("type") == "error":
                    res = RankResult(body, None, rtt, f"error: {data.get('message')}")
                else:
                    res = RankResult(body, data, rtt)
        except (httpx.HTTPError, ValueError) as e:
            rtt = (time.perf_counter() - t0) * 1000.0
            res = RankResult(body, None, rtt, f"{type(e).__name__}: {e}")
        tm = res.timing
        self.log.append({
            "tag": tag,
            "rtt_ms": res.rtt_ms,
            "total_ms": tm.get("total_ms"),
            "cache_hit": tm.get("cache_hit"),
            "error": res.error,
        })
        if len(self.log) == FAIL_FAST and all(r["error"] for r in self.log):
            raise AbortRun(f"first {FAIL_FAST} requests failed; last error: {res.error}")
        return res

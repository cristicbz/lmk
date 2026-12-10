"""Toy mock of the lmk prediction server (HTTP only).

    uv run python mock_server.py [--port 8767]

POST /api/predict and GET /api/health with a toy dictionary built from the
eval corpora (interpolated bigram/unigram counts) and the reference spatial
alignment scoring. Only meant to validate the eval harness end to end
without the model: its accuracy numbers are meaningless (it has seen the test
text).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lmk_eval.corpus import ALL_LANGS, load_corpus
from lmk_eval.scoring import DEFAULTS, spatial_score
from lmk_eval.taps import literal_of
from lmk_eval.text import is_chunks_context, is_continua, segment_words

KNOBS = set(DEFAULTS) | {"autocorrect_margin", "beams", "topk", "max_word_tokens"}
EXTRA_WORDS = (
    "the of and to a in is you that it he was for on are as with his they I at be this have from or one "
    "had by word but not what all were we when your can said there use an each which she do how their if "
    "will up other about out many then them these so some her would make like him into time has look two "
    "more write go see number no way could people my than first water been call who oil its now find long "
    "down day did get come made may part"
).split()


class ToyLM:
    def __init__(self) -> None:
        self.uni: Counter[str] = Counter()
        self.bi: dict[str, Counter[str]] = defaultdict(Counter)
        self.han = []
        for lang in ALL_LANGS:
            for sent in load_corpus(lang):
                if lang == "zh":
                    self.han.append(sent)
                    continue
                prev = "<s>"
                for span in segment_words(sent):
                    self.uni[span.text] += 1
                    self.bi[prev][span.text] += 1
                    prev = span.text.lower()
        for w in EXTRA_WORDS:
            self.uni[w] += 1
        self.total = sum(self.uni.values())
        self.vocab = list(self.uni)

    def lm(self, prev: str, word: str) -> float:
        b = self.bi.get(prev)
        pb = (b[word] / sum(b.values())) if b else 0.0
        pu = (self.uni.get(word, 0) + 0.01) / (self.total + 0.01 * 1e5)
        return math.log(0.6 * pb + 0.4 * pu)

    def chunks(self, context: str, n: int) -> list[str]:
        counts: Counter[str] = Counter()
        for k in (2, 1):
            key = context.rstrip()[-k:]
            for sent in self.han:
                start = sent.find(key)
                while start >= 0:
                    j = start + len(key)
                    ch = ""
                    while j < len(sent) and len(ch) < 2 and is_continua(sent[j]):
                        ch += sent[j]
                        j += 1
                    if ch:
                        counts[ch] += 3 if k == 2 else 1
                    start = sent.find(key, start + 1)
            if len(counts) >= n:
                break
        if not counts:
            counts.update({"的": 1, "我": 1, "了": 1})
        return [c for c, _ in counts.most_common(n)]


LM = ToyLM()
SEEN: set[str] = set()


def predict(body: dict) -> dict:
    t0 = time.perf_counter()
    context, taps = body.get("context"), body.get("taps") or []
    if not isinstance(context, str):
        raise ValueError("context must be a string")
    params = body.get("params") or {}
    unknown = set(params) - KNOBS
    if unknown:
        raise ValueError(f"unknown params: {sorted(unknown)}")
    n = int(body.get("n", 3))
    p = {**DEFAULTS, "autocorrect_margin": 2.5, **params}
    cache_hit = context in SEEN
    SEEN.add(context)

    if is_chunks_context(context, taps):
        sugg = [{"text": c, "lead": "", "trail": "", "total": -1.0, "lm": -1.0, "spatial": 0.0}
                for c in LM.chunks(context, n)]
        return {"mode": "chunks", "suggestions": sugg, "literal": None, "autocorrect": None,
                "timing": _timing(t0, cache_hit)}

    words = segment_words(context)
    prev = words[-1].text.lower() if words else "<s>"
    lead = " " if not taps and context and context[-1] in ".,;:!?…" else ""
    scored = []
    for w in LM.vocab:
        if taps and len(w) < len(taps) - 2:
            continue
        sp = spatial_score(w, taps, p)
        if sp == float("-inf"):
            continue
        lm = LM.lm(prev, w)
        scored.append({"text": w, "lead": lead, "trail": " ", "total": lm + sp, "lm": lm, "spatial": sp})
    scored.sort(key=lambda s: -s["total"])
    literal = autocorrect = None
    if taps:
        lit = literal_of(taps)
        lm = LM.lm(prev, lit) if lit in LM.uni else math.log(1e-6)
        sp = spatial_score(lit, taps, p)
        literal = {"text": lit, "total": lm + sp, "lm": lm, "spatial": sp}
        if scored and len(taps) >= 2:
            best = scored[0]
            margin = best["total"] - literal["total"]
            if (best["text"] != lit and best["text"].lower() != lit.lower()
                    and margin >= p["autocorrect_margin"]):
                autocorrect = {"text": best["text"], "margin": round(margin, 3)}
    out = {"mode": "words", "suggestions": scored[:n], "literal": literal, "autocorrect": autocorrect,
           "timing": _timing(t0, cache_hit)}
    if body.get("debug"):
        out["candidates"] = scored[:10]
    return out


def _timing(t0: float, cache_hit: bool) -> dict:
    ms = (time.perf_counter() - t0) * 1000.0
    return {"total_ms": round(ms, 2), "prefill_ms": 0.0, "search_ms": round(ms, 2), "steps": 0,
            "beams": 0, "cache_hit": cache_hit}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/health":
            self._send(200, {"ok": True, "model": "mock-toy-dictionary", "device": "cpu", "warm": True})
        else:
            self._send(404, {"type": "error", "message": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/predict":
            self._send(404, {"type": "error", "message": "not found"})
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self._send(200, predict(body))
        except (ValueError, TypeError, KeyError) as e:
            self._send(400, {"type": "error", "message": str(e)})

    def log_message(self, fmt: str, *args) -> None:  # quiet
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"mock lmk server on http://{a.host}:{a.port} ({len(LM.vocab)} words)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

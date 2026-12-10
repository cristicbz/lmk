"""Offline autocorrect sweeps and miss analysis (local engine, `lmk-eval --explain D`).

A noisy run with `--explain D` records, for every word's last request, what the engine's
autocorrect decision saw: the literal and the best D suggestions with exact LMs (via
`--explain`). The decision knobs (margins, lexicon gates, eligibility depth) do not
change the search, so other settings are re-decided offline with the engines' own rule code
(`core/crates/lmk-core/examples/ac_replay.rs`), in seconds instead of an engine run per arm.

    uv run python -m lmk_eval.acreplay runs/X-*.json --arms arms.json [--bin ...] [--shared ...]

arms.json: `[{"label": "...", "params": {...}}, ...]` (request-style overrides of the defaults;
the first arm should be the run's own params: its decisions are checked against the recorded
replies). Prints per arm and language: corrected-word accuracy per noise, false corrections of
correctly typed words (in-lexicon / context words vs words in no lexicon), and the miss
analysis of the first arm.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .metrics import client_target

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BIN = ROOT / "core" / "target" / "release" / "examples" / "ac_replay"
MAJOR = ["en", "es", "fr", "de", "pt", "it"]
SURPLUS_BINS = [(-0.5, 0.0), (-1.0, -0.5), (-2.0, -1.0), (-4.0, -2.0), (-8.0, -4.0), (-1e18, -8.0)]


def load_cases(paths: list[Path]) -> list[dict]:
    cases = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        for run in data["runs"]:
            for c in run["cases"]:
                if c["metric"] == "noisy" and c.get("response") and "explain" in c["response"]:
                    cases.append(c)
    return cases


def replay(cases: list[dict], arms: list[dict], binary: Path, shared: Path) -> list[dict]:
    lines = []
    for c in cases:
        lines.append(json.dumps({
            "context": c["context"], "taps": c["taps"], "languages": c.get("languages") or [c["lang"]],
            "n": 3, "explain": c["response"]["explain"], "word": c["word"],
        }, ensure_ascii=False))
    with tempfile.NamedTemporaryFile(
        mode="w",
        prefix="acreplay-arms-",
        suffix=".json",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        arms_path = Path(tmp.name)
        json.dump(arms, tmp)
    try:
        out = subprocess.run([str(binary), str(shared), str(arms_path)], input="\n".join(lines) + "\n",
                             capture_output=True, text=True, check=True).stdout
    finally:
        arms_path.unlink(missing_ok=True)
    res = [json.loads(x) for x in out.splitlines() if x.strip()]
    assert len(res) == len(cases), (len(res), len(cases))
    return res


def final_of(c: dict, ac: str | None, client: bool) -> str:
    lit = c["literal"]
    if client:
        ac = client_target(ac, lit)
    return ac if ac is not None else lit


def oov_word(r: dict) -> bool:
    """The target is no word of the gate languages' lexicons (< 0.1 ppm) nor of the context."""
    return r["word_ppm"] < 0.1 and not r["word_ctx"]


def arm_metrics(cases: list[dict], rep: list[dict], k: int, client: bool) -> dict:
    """Per (lang, noise): n, acc, broken (literal right -> final wrong; split into in-lexicon /
    context words vs words in no lexicon), rescued."""
    out: dict = defaultdict(lambda: Counter())
    for c, r in zip(cases, rep):
        final = final_of(c, r["ac"][k], client)
        for key in [(c["lang"], c["noise"]), ("MAJOR", c["noise"])] if c["lang"] in MAJOR else [(c["lang"], c["noise"])]:
            m = out[key]
            m["n"] += 1
            m["ok"] += final == c["word"]
            m["lit_ok"] += c["literal"] == c["word"]
            if c["literal"] == c["word"] and final != c["word"]:
                m["broken_oov" if oov_word(r) else "broken"] += 1
            if c["literal"] != c["word"] and final == c["word"]:
                m["rescued"] += 1
            if oov_word(r):
                m["oov_n"] += 1
                m["oov_kept"] += final == c["word"]
    return out


def classify_miss(c: dict, ac: str | None, client: bool) -> tuple[str, float | None]:
    """Why a mistyped word (literal != word) did not end up right: (category, surplus - required
    for a shown candidate that lost on margin)."""
    word, lit = c["word"], c["literal"]
    ex = c["response"]["explain"]
    if client and ac is not None and client_target(ac, lit) is None:
        return ("client: completion not applied" if ac == word else "client: completion (wrong)"), None
    if ac is not None and ac != word:
        return "another word won", None
    if ex.get("skip"):
        return f"no decision ({ex['skip']})", None
    texts = [x["text"] for x in ex["cands"]]
    if word not in texts:
        cands = [x["text"] for x in (c["response"].get("candidates") or [])]
        if word in cands:
            return f"not in top-{len(texts)} (candidate rank {cands.index(word) + 1})", None
        return f"not in top-{len(texts)} (nor in the top-10 candidates)", None
    i = texts.index(word)
    e = ex["cands"][i]
    if i >= 3:
        return f"not shown (rank {i + 1})", None
    if e["gate"]:
        if e["gate"] == "literal":
            return "case only (literal gate)", None
        return f"gate: {e['gate']}", None
    surplus = e["margin"] - e["need"]
    return f"margin deficit: {e['rule']}", surplus


def bin_of(x: float) -> str:
    for lo, hi in SURPLUS_BINS:
        if lo <= x < hi:
            return f"[{lo:g}, {hi:g})" if lo > -1e17 else f"< {hi:g}"
    return f"{x:.2f}"


def miss_report(cases: list[dict], rep: list[dict], k: int, client: bool, langs: list[str]) -> str:
    lines = []
    for noise in ["normal", "sloppy", "clean"]:
        cats: dict[str, Counter] = defaultdict(Counter)
        hist: dict[str, Counter] = defaultdict(Counter)
        false: dict[str, Counter] = defaultdict(Counter)
        tot = Counter()
        for c, r in zip(cases, rep):
            if c["noise"] != noise or c["lang"] not in langs:
                continue
            ac = r["ac"][k]
            final = final_of(c, ac, client)
            tot[c["lang"]] += 1
            if c["literal"] != c["word"] and final != c["word"]:
                cat, s = classify_miss(c, ac, client)
                cats[cat][c["lang"]] += 1
                if s is not None:
                    hist[bin_of(s)][c["lang"]] += 1
            if c["literal"] == c["word"] and final != c["word"]:
                kind = "OOV-intended" if oov_word(r) else "lexicon/context"
                false[f"{kind}: {r['rule'][k]}"][c["lang"]] += 1
        if not tot:
            continue
        head = "| " + " | ".join(["what"] + langs + ["all"]) + " |\n|" + "---|" * (len(langs) + 2)
        lines.append(f"\n#### {noise}: uncorrected or wrongly corrected typos (words per language: "
                     + ", ".join(f"{l} {tot[l]}" for l in langs) + ")\n\n" + head)
        for cat, cnt in sorted(cats.items(), key=lambda kv: -sum(kv[1].values())):
            lines.append("| " + " | ".join([cat] + [str(cnt[l]) for l in langs] + [str(sum(cnt.values()))]) + " |")
        if hist:
            lines.append(f"\nsurplus - required of the right word (shown, lost on margin), {noise}:\n\n" + head)
            for b, _ in sorted(((bin_of(lo + 1e-9 if lo > -1e17 else -9), lo) for lo, _ in SURPLUS_BINS),
                               key=lambda x: -x[1]):
                cnt = hist.get(b, Counter())
                lines.append("| " + " | ".join([b] + [str(cnt[l]) for l in langs] + [str(sum(cnt.values()))]) + " |")
        if false:
            lines.append(f"\nfalse corrections of correctly typed words, {noise} (winner's rule):\n\n" + head)
            for cat, cnt in sorted(false.items(), key=lambda kv: -sum(kv[1].values())):
                lines.append("| " + " | ".join([cat] + [str(cnt[l]) for l in langs] + [str(sum(cnt.values()))]) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="acreplay", description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--arms", required=True, help="arms JSON file or inline JSON list")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--shared", type=Path, default=ROOT / "shared")
    ap.add_argument("--raw", action="store_true", help="apply every correction (default: the client's policy, "
                                                       "a pure completion of the literal is not applied)")
    ap.add_argument("--langs", default="en,es,fr,de,pt,it,ro")
    ap.add_argument("--miss", action="store_true", help="miss analysis of the first arm")
    ap.add_argument("--json", type=Path, default=None, help="write the per-arm metrics here")
    args = ap.parse_args(argv)
    arms = json.loads(args.arms if args.arms.lstrip().startswith("[") else Path(args.arms).read_text())
    cases = load_cases(args.files)
    if not cases:
        print("no cases with explain", file=sys.stderr)
        return 2
    rep = replay(cases, arms, args.bin, args.shared)
    client = not args.raw
    langs = [x for x in args.langs.split(",") if x]
    # the first arm must reproduce the recorded decisions
    bad = [(c["lang"], c["word"], c["response"]["autocorrect"], r["ac"][0]) for c, r in zip(cases, rep)
           if ((c["response"]["autocorrect"] or {}).get("text")) != r["ac"][0]]
    print(f"{len(cases)} cases; arm 0 vs recorded decisions: {len(bad)} differ" + (f" (first: {bad[:5]})" if bad else ""))
    noises = [n for n in ["clean", "normal", "sloppy"] if any(c["noise"] == n for c in cases)]
    allm = []
    hdr = ["arm", "lang"] + [f"{n} acc" for n in noises if n != "clean"] + [f"{n} broken" for n in noises] \
        + ["clean OOV kept", "rescued normal/sloppy"]
    print("\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for k, arm in enumerate(arms):
        m = arm_metrics(cases, rep, k, client)
        allm.append({"label": arm["label"], "params": arm.get("params", {}),
                     "metrics": {f"{a}|{b}": dict(v) for (a, b), v in m.items()}})
        for lang in langs + ["MAJOR"]:
            row = [arm["label"], lang]
            for n in noises:
                if n == "clean":
                    continue
                v = m.get((lang, n))
                row.append(f"{100 * v['ok'] / v['n']:.1f}" if v and v["n"] else "–")
            for n in noises:
                v = m.get((lang, n))
                row.append(f"{v['broken']}+{v['broken_oov']}oov" if v else "–")
            v = m.get((lang, "clean"))
            row.append(f"{v['oov_kept']}/{v['oov_n']}" if v else "–")
            row.append("/".join(str(m[(lang, n)]["rescued"]) if (lang, n) in m else "–" for n in ["normal", "sloppy"]))
            print("| " + " | ".join(row) + " |")
    if args.json:
        args.json.write_text(json.dumps(allm, indent=1), encoding="utf-8")
    if args.miss:
        print(f"\n### Miss analysis: {arms[0]['label']}" + (" (client policy)" if client else " (raw)"))
        print(miss_report(cases, rep, 0, client, langs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

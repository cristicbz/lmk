"""Markdown reporting: run summary, sweep table, run comparison."""

from __future__ import annotations

import json
from pathlib import Path


def _p(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def _p_ci(x, ci=None) -> str:
    if x is None:
        return "–"
    if ci is not None and len(ci) == 2:
        hw = 100.0 * (ci[1] - ci[0]) / 2.0
        return f"{100 * x:.1f} ± {hw:.1f}"
    return f"{100 * x:.1f}"


def _ms(x) -> str:
    return "–" if x is None else f"{x:.0f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _scopes(summary: dict) -> list[tuple[str, dict]]:
    return list(summary["langs"].items()) + [("ALL", summary["overall"])]


def summary_markdown(summary: dict, noises: list[str], glide_styles: list[str] | None = None) -> str:
    out = []
    rows = []
    for name, s in _scopes(summary):
        nw, cp = s.get("next_word", {}), s.get("completion", {})
        if not nw and not cp:
            continue
        rows.append([
            name,
            _p_ci(nw.get("top1"), nw.get("top1_ci95")),
            _p_ci(nw.get("top3"), nw.get("top3_ci95")),
            _p(cp.get("ksr")),
            _p_ci(cp.get("final_acc"), cp.get("final_acc_ci95")),
            _p_ci(cp.get("picked"), cp.get("picked_ci95")),
            _p_ci(cp.get("space_acc"), cp.get("space_acc_ci95")),
            str(nw.get("n", cp.get("n", 0))),
        ])
    if rows:
        out.append("### Words (%; ± = 95% Wilson CI half-width; KSR = keystroke saving rate, completion typed with `normal` noise)\n")
        out.append(_table(["lang", "next top1", "next top3", "KSR", "compl acc", "picked",
                           "space acc", "n"], rows))
    rows = []
    for name, s in _scopes(summary):
        for noise in noises:
            nz = s.get(f"noisy_{noise}")
            if not nz:
                continue
            rows.append([
                name, noise,
                _p_ci(nz["literal_acc"], nz.get("literal_acc_ci95")),
                _p_ci(nz["final_acc"], nz.get("final_acc_ci95")),
                f"{_p_ci(nz['rescued'], nz.get('rescued_ci95'))} ({nz['rescued_n']})",
                f"{_p_ci(nz['broken'], nz.get('broken_ci95'))} ({nz['broken_n']})",
                _p(nz["autocorrect_rate"]),
                _p_ci(nz["top3_acc"], nz.get("top3_acc_ci95")),
                str(nz["n"]),
            ])
    if rows:
        out.append("\n### Noisy decoding (type whole word, then space; %, ± = 95% Wilson CI half-width)\n")
        out.append(_table(["lang", "noise", "literal", "final", "rescued (n)", "broken (n)",
                           "AC fired", "top3", "n"], rows))
    g_styles: list[str] = list(glide_styles) if glide_styles is not None else []
    for k in summary.get("overall", {}):
        if k.startswith("glide_"):
            st = k[len("glide_"):]
            if st not in g_styles:
                g_styles.append(st)
    rows = []
    for name, s in _scopes(summary):
        for style in g_styles:
            gl = s.get(f"glide_{style}")
            if not gl:
                continue
            rows.append([
                name, style,
                _p_ci(gl["geo_top1"], gl.get("geo_top1_ci95")),
                _p_ci(gl["geo_top3"], gl.get("geo_top3_ci95")),
                _p_ci(gl["lm_top1"], gl.get("lm_top1_ci95")),
                _p_ci(gl["lm_top3"], gl.get("lm_top3_ci95")),
                f"{_p(gl['lm_rescued'])} ({gl['lm_rescued_n']})",
                f"{_p(gl['lm_broken'])} ({gl['lm_broken_n']})",
                str(gl["n"]),
            ])
    if rows:
        out.append("\n### Glide (swipe; %, ± = 95% Wilson CI half-width)\n")
        out.append(_table(["lang", "style", "geo top1", "geo top3", "lm top1", "lm top3",
                           "rescued (n)", "broken (n)", "n"], rows))
    rows = []
    for name, s in _scopes(summary):
        ch = s.get("chunks")
        if ch and name != "ALL":
            rows.append([
                name,
                _p_ci(ch["top1"], ch.get("top1_ci95")),
                _p_ci(ch["top3"], ch.get("top3_ci95")),
                f"{ch['mean_hit_chars']:.2f}",
                _p(ch["mode_ok"]),
                str(ch["n"]),
            ])
    if rows:
        out.append("\n### Chunks (next-chunk hit = suggestion is a prefix of the remaining text; %)\n")
        out.append(_table(["lang", "top1", "top3", "mean hit chars", "mode=chunks", "n"], rows))
    rows = []
    for name, s in _scopes(summary):
        lt = s.get("latency", {})
        if not lt.get("requests"):
            continue
        rows.append([name, str(lt["requests"]), _ms(lt["rtt_p50"]), _ms(lt["rtt_p95"]), _ms(lt["rtt_max"]),
                     _ms(lt["srv_p50"]), _ms(lt["srv_p95"]), _ms(lt["srv_max"]), _p(lt["cache_hit"]),
                     str(lt["errors"])])
    if rows:
        out.append("\n### Latency (ms; rtt = client wall clock, srv = timing.total_ms)\n")
        out.append(_table(["lang", "requests", "rtt p50", "rtt p95", "rtt max", "srv p50", "srv p95",
                           "srv max", "cache hit %", "errors"], rows))
    err = summary["overall"].get("errors")
    if err:
        out.append(f"\n**{err['n']} failed cases**; first error: `{err['first']}`")
    return "\n".join(out)


def sweep_markdown(runs: list[dict], noises: list[str]) -> str:
    header = ["setting", "next top1", "KSR", "compl acc"]
    for n in noises:
        header += [f"{n} final", f"{n} broken", f"{n} rescued"]
    header += ["rtt p95", "srv p95", "errors"]
    rows = []
    for run in runs:
        s = run["summary"]["overall"]
        nw, cp, lt = s.get("next_word", {}), s.get("completion", {}), s.get("latency", {})
        row = [run["label"], _p(nw.get("top1")), _p(cp.get("ksr")), _p(cp.get("final_acc"))]
        for n in noises:
            nz = s.get(f"noisy_{n}", {})
            row += [_p(nz.get("final_acc")), _p(nz.get("broken")), _p(nz.get("rescued"))]
        row += [_ms(lt.get("rtt_p95")), _ms(lt.get("srv_p95")), str(lt.get("errors", 0))]
        rows.append(row)
    return "### Sweep (overall, %)\n\n" + _table(header, rows)


def _flatten(prefix: str, d, out: dict) -> None:
    if isinstance(d, dict):
        for k, v in d.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix] = float(d)


def _flat_run(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for run in data["runs"]:
        pre = "" if len(data["runs"]) == 1 else f"[{run['label']}]"
        s = run["summary"]
        _flatten(f"{pre}ALL", s["overall"], out)
        for lang, ls in s["langs"].items():
            _flatten(f"{pre}{lang}", ls, out)
    return out


def compare_markdown(a: Path, b: Path, show_all: bool = False) -> str:
    fa, fb = _flat_run(a), _flat_run(b)
    keys = [k for k in fa if k in fb] + [k for k in fb if k not in fa]
    rows = []
    for k in keys:
        if k.endswith(".n") or ".errors.first" in k:
            continue
        va, vb = fa.get(k), fb.get(k)
        d = None if va is None or vb is None else vb - va
        if not show_all and d is not None and abs(d) < 1e-9:
            continue
        fmt = (lambda v: "–" if v is None else f"{v:.4g}")
        rows.append([k, fmt(va), fmt(vb), "–" if d is None else f"{d:+.4g}"])
    head = f"### Compare\n\nA = `{a}`\nB = `{b}`\n\n"
    if not rows:
        return head + "(no differences)"
    return head + _table(["metric", "A", "B", "B − A"], rows)

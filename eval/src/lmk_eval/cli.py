"""`lmk-eval` command line."""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import sys
import time
from pathlib import Path

from . import RESULTS_DIR
from .client import AbortRun, Client
from .corpus import ALL_LANGS
from .metrics import EXTRA_METRICS, METRICS, EvalConfig, run_eval, summarize
from .report import compare_markdown, summary_markdown, sweep_markdown
from .taps import NOISE_PRESETS, load_layout


def _csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def parse_sweep(specs: list[str]) -> list[tuple[str, list]]:
    """['autocorrect_margin=1.5,2.5', 'beams=16,32'] -> [(knob, [values]), ...]"""
    axes = []
    for spec in specs:
        for part in spec.split(";"):
            if not part.strip():
                continue
            if "=" not in part:
                raise SystemExit(f"bad --sweep spec {part!r}; expected knob=v1,v2,...")
            k, vs = part.split("=", 1)
            axes.append((k.strip(), [_value(v) for v in _csv(vs)]))
    return axes


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lmk-eval",
        description="Typing-simulation eval for the lmk predictive keyboard (POST /api/predict).",
    )
    p.add_argument("--server", default="http://localhost:8765")
    p.add_argument("--langs", default=",".join(ALL_LANGS), help=f"comma list (default: {','.join(ALL_LANGS)})")
    p.add_argument("--metrics", default=",".join(METRICS),
                   help=f"comma list of {','.join(METRICS + EXTRA_METRICS)}")
    p.add_argument("--noise", default="sloppy,normal",
                   help=f"noise presets for the noisy metric ({','.join(NOISE_PRESETS)})")
    p.add_argument("--completion-noise", default="normal", help="noise preset used for completion/KSR")
    p.add_argument("--limit", type=int, default=None, help="sentences per language")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--doc-context", type=int, default=0,
                   help="prefix each sentence's context with the N previous corpus sentences (long-text typing)")
    p.add_argument("--p-longpress", type=float, default=0.5,
                   help="probability that an accented char is long-pressed (exact) instead of folded")
    p.add_argument("--keystrokes", action="store_true",
                   help="noisy metric: send every prefix of a word's taps first (one request per keystroke, "
                        "like the client), so a stateful engine's per-keystroke work accumulates")
    p.add_argument("--client-ac", action="store_true",
                   help="noisy metric: the client's policy (a correction that only completes the literal is not applied)")
    p.add_argument("--explain", type=int, default=0,
                   help="noisy metric: send explain with each word's last request (1: the decision's candidates; "
                        "D > 1: also the exact LM of the best D candidates, for --replay)")
    p.add_argument("--params", default=None, help="JSON object of server knob overrides sent with every request")
    p.add_argument("--sweep", action="append", default=[],
                   help="knob=v1,v2,... (repeatable; grid over all knobs)")
    p.add_argument("--layout", default=None, help="layout.json (default: ../shared/layout.json)")
    p.add_argument("--out", default=None, help="results JSON path (default: eval/results/<timestamp>.json)")
    p.add_argument("--timeout", type=float, default=60.0, help="per-request timeout (s)")
    p.add_argument("--debug", action="store_true", help="send debug=true (responses include candidates)")
    p.add_argument("--languages", default="own",
                   help="languages sent per request: own (corpus language), own+en, all (omit), or a comma list")
    p.add_argument("--spacing-modes", default="current,oracle",
                   help="spacing metric pipelines: current, oracle, v2, fix (comma list)")
    p.add_argument("--spacing-gens", default="iso", help="spacing metric press generators: iso, thumbs")
    p.add_argument("--touch-v2", default=None, help="JSON knobs of the v2 touch model (spacing.TouchV2)")
    p.add_argument("--thumb-sim", default=None, help="JSON knobs of the thumbs generator (spacing.ThumbSim)")
    p.add_argument("--glide-styles", default="sloppy",
                   help="gesture styles for the glide metric: careful, sloppy (comma list)")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), help="diff the summaries of two runs")
    p.add_argument("--all", action="store_true", help="with --compare: also show unchanged metrics")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.compare:
        print(compare_markdown(Path(args.compare[0]), Path(args.compare[1]), show_all=args.all))
        return 0

    langs, metrics, noises = _csv(args.langs), _csv(args.metrics), _csv(args.noise)
    glide_styles = _csv(args.glide_styles)
    for m in metrics:
        if m not in METRICS + EXTRA_METRICS:
            raise SystemExit(f"unknown metric {m!r}; choose from {METRICS + EXTRA_METRICS}")
    for n in noises + [args.completion_noise]:
        if n not in NOISE_PRESETS:
            raise SystemExit(f"unknown noise {n!r}; choose from {list(NOISE_PRESETS)}")
    for st in glide_styles:
        if st not in ("careful", "sloppy"):
            raise SystemExit(f"unknown glide style {st!r}; choose from ['careful', 'sloppy']")
    base_params = json.loads(args.params) if args.params else {}
    if not isinstance(base_params, dict):
        raise SystemExit("--params must be a JSON object")
    axes = parse_sweep(args.sweep)
    settings: list[tuple[str, dict]] = []
    if axes:
        for combo in itertools.product(*[vs for _, vs in axes]):
            extra = {k: v for (k, _), v in zip(axes, combo)}
            label = " ".join(f"{k}={v}" for k, v in extra.items())
            settings.append((label, {**base_params, **extra}))
    else:
        settings.append(("default" if not base_params else json.dumps(base_params), base_params))

    layout = load_layout(args.layout)
    cfg = EvalConfig(langs=langs, metrics=metrics, noises=noises, completion_noise=args.completion_noise,
                     limit=args.limit, seed=args.seed, p_longpress=args.p_longpress,
                     doc_context=args.doc_context, keystrokes=args.keystrokes, client_ac=args.client_ac,
                     explain=args.explain, spacing_modes=_csv(args.spacing_modes),
                     spacing_gens=_csv(args.spacing_gens),
                     touch_v2=json.loads(args.touch_v2) if args.touch_v2 else {},
                     thumb_sim=json.loads(args.thumb_sim) if args.thumb_sim else {},
                     glide_styles=glide_styles)

    probe = Client(args.server, timeout=args.timeout)
    try:
        health = probe.health()
    except Exception as e:  # noqa: BLE001
        print(f"server {args.server} not healthy: {e}", file=sys.stderr)
        return 2
    finally:
        probe.close()
    print(f"server {args.server}: {json.dumps(health)}", file=sys.stderr)

    started = dt.datetime.now()
    runs = []
    for label, params in settings:
        print(f"== {label}  params={json.dumps(params)}", file=sys.stderr)
        client = Client(args.server, params=params, timeout=args.timeout, debug=args.debug,
                        languages=args.languages)
        t0 = time.perf_counter()
        try:
            cases = run_eval(client, cfg, layout)
        except AbortRun as e:
            print(f"aborted: {e}", file=sys.stderr)
            return 3
        finally:
            client.close()
        summary = summarize(cases, client.log, cfg)
        wall = time.perf_counter() - t0
        print(f"   {len(client.log)} requests in {wall:.1f}s", file=sys.stderr)
        runs.append({"label": label, "params": params, "wall_s": round(wall, 2), "summary": summary,
                     "cases": [{**c, "params": params} for c in cases], "requests": client.log})

    out = Path(args.out) if args.out else RESULTS_DIR / f"{started:%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "started": started.isoformat(timespec="seconds"), "server": args.server, "health": health,
        "argv": sys.argv[1:] if argv is None else argv, "langs": langs, "metrics": metrics,
        "noises": noises, "completion_noise": args.completion_noise, "limit": args.limit,
        "seed": args.seed, "p_longpress": args.p_longpress, "base_params": base_params,
        "sweep": [[k, vs] for k, vs in axes], "languages": args.languages, "doc_context": args.doc_context,
        "keystrokes": args.keystrokes, "client_ac": args.client_ac, "explain": args.explain,
        "spacing_modes": cfg.spacing_modes, "spacing_gens": cfg.spacing_gens, "touch_v2": cfg.touch_v2,
        "thumb_sim": cfg.thumb_sim, "glide_styles": cfg.glide_styles,
    }
    out.write_text(json.dumps({"meta": meta, "runs": runs}, ensure_ascii=False, indent=1), encoding="utf-8")

    if len(runs) == 1:
        print(f"## lmk-eval {meta['started']}  server={args.server}  params={json.dumps(base_params)}"
              f"  limit={args.limit}  seed={args.seed}\n")
        print(summary_markdown(runs[0]["summary"], noises, glide_styles))
        sp = {k: v["spacing"] for k, v in runs[0]["summary"]["langs"].items() if "spacing" in v}
        if sp:
            from .spacing import spacing_markdown

            sp["ALL"] = runs[0]["summary"]["overall"]["spacing"]
            print("\n### Space-bar errors (spacing metric; acc = true words reproduced, %)\n")
            print(spacing_markdown(sp))
    else:
        print(f"## lmk-eval sweep {meta['started']}  server={args.server}  limit={args.limit}  seed={args.seed}\n")
        print(sweep_markdown(runs, noises))
    print(f"\nresults: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

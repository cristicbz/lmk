"""``lmkconv``: HF Qwen3-ASR-0.6B (text decoder) -> ``models/<id>/`` for the on-device runtime.

    uv run lmkconv convert [--model Qwen/Qwen3-ASR-0.6B-hf] [--out ../../../models/qwen3-asr-0.6b]
                           [--group 32] [--method gptq|rtn] [--head q8row|q4]
                           [--awq auto|off|<alpha>] [--calib mix|long|short] [--residual 3:3|""]

Writes ``model.lmq4`` (LMKM container of LMQ4 int4 matrices, int8 per-row tied embedding/head,
f32 norms; see ``container.py``), ``tokenizer.bin`` (``tokbin.py``) and ``manifest.json``
(sizes + sha256, config, quantisation recipe). GPTQ needs a CUDA GPU (~3.5 GB, ~1-2 min) and
the Tatoeba train splits (``--tatoeba``). Default recipe: AWQ scales (alpha searched per
input, folded into norms / v / up rows) + GPTQ int4 g32 with clip search, calibrated on the
``mix`` set (92 x 512-token documents + 736 x 64-token keyboard-like contexts); the first and
last 3 layers as residual int4 (``l{i}.<m>`` + ``l{i}.<m>.lo``, ~int8 precision; LMKM version 2).
``--awq off --calib long --residual ""`` reproduces the baseline uniform-int4 GPTQ recipe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import asr_ref, audio, container, keep, tokbin
from .calib import REPO, TATOEBA, calibration, headers
from .hf import DEFAULT_REPO, load_decoder, resolve
from .qmodel import QuantSpec, QWeight, parse_layers, quantize_model
from .quant import quantize_q4_rtn, quantize_q4x2, quantize_q8_rows
from .ref import to_torch

DEFAULT_TOKENIZER_BIN = Path(os.environ.get("LMK_TOKENIZER_BIN", str(REPO / "models/qwen3-asr-0.6b/tokenizer.bin")))

log = logging.getLogger("lmkconv")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def convert(args: argparse.Namespace) -> None:
    src = resolve(args.model)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg, w_np = load_decoder(src)
    log.info("loaded %s in %.1f s: %s", src, time.time() - t0, cfg)
    spec = QuantSpec(
        group=args.group,
        search=not args.no_search,
        gptq=args.method == "gptq",
        head=args.head,
        damp=args.damp,
        awq=args.awq,
        residual=parse_layers(args.residual, cfg.layers),
    )
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(src / "tokenizer.json"))

    def enc(s: str) -> list[int]:
        return tk.encode(s, add_special_tokens=False).ids

    calibrated = spec.gptq or spec.awq != "off"
    calib = calibration(enc, args.calib, args.calib_docs, tatoeba=args.tatoeba) if calibrated else None
    if calib:
        log.info("calibration (%s): %d docs, %d tokens", args.calib, len(calib), sum(map(len, calib)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = to_torch(w_np, "cpu")
    del w_np
    t1 = time.time()
    qw = quantize_model(cfg, w, spec, calib, device=device)
    log.info("quantised (%s) in %.1f s", spec.tag(), time.time() - t1)

    def npy(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy()

    wr = container.Writer()

    def add_body(name: str, parts: list[QWeight]) -> None:
        kinds = {p.kind for p in parts}
        if len(kinds) != 1:
            raise ValueError(f"{name}: mixed formats {kinds}")
        if kinds == {"q4x2"}:  # main matrix + residual part
            for j, suffix in ((0, ""), (1, ".lo")):
                q = np.concatenate([npy(p.q[j]) for p in parts])
                s = np.concatenate([npy(p.s[j]) for p in parts])
                wr.add_lmq4(name + suffix, q, s)
        else:
            wr.add_lmq4(name, np.concatenate([npy(p.q) for p in parts]), np.concatenate([npy(p.s) for p in parts]))

    e = qw["embed"]
    if e.kind == "q8row":
        wr.add_q8row("embed", npy(e.q), npy(e.s))
    else:
        wr.add_lmq4("embed", npy(e.q), npy(e.s))
    wr.add_f32("norm", npy(w["norm"]))

    def norm(name: str) -> np.ndarray:  # AWQ folds its scales into the RMSNorm weights
        return npy(qw[name].dequant() if name in qw else w[name])

    for i in range(cfg.layers):
        wr.add_f32(f"l{i}.attn_norm", norm(f"l{i}.attn_norm"))
        add_body(f"l{i}.qkv", [qw[f"l{i}.{m}"] for m in ("q", "k", "v")])
        wr.add_f32(f"l{i}.q_norm", npy(w[f"l{i}.q_norm"]))
        wr.add_f32(f"l{i}.k_norm", npy(w[f"l{i}.k_norm"]))
        add_body(f"l{i}.o", [qw[f"l{i}.o"]])
        wr.add_f32(f"l{i}.mlp_norm", norm(f"l{i}.mlp_norm"))
        add_body(f"l{i}.gate_up", [qw[f"l{i}.{m}"] for m in ("gate", "up")])
        add_body(f"l{i}.down", [qw[f"l{i}.down"]])
    revision = src.name if "snapshots" in str(src) else None
    quant = {
        "body": f"int4 symmetric, group {spec.group}, f16 scales" + (", clip search" if spec.search else ""),
        "method": "gptq" if spec.gptq else "rtn",
        "group": spec.group,
        "head": spec.head,
        "activations": f"int8 dynamic, one scale per (row, {spec.group}-column group)",
        "residual": {
            "layers": list(spec.residual),
            "format": "w = s1*q1 + s2*q2: l{i}.<m> + l{i}.<m>.lo, both int4 (round-to-nearest + clip search, "
            "the second quantising the first one's error)",
        }
        if spec.residual
        else None,
        "awq": None
        if spec.awq == "off"
        else {"alpha": spec.awq, "fold": "attn_norm (q/k/v), mlp_norm (gate/up), up rows (down), v rows (o)"},
        "gptq": {
            "damp": spec.damp,
        }
        if spec.gptq
        else None,
        "calibration": {
            "kind": args.calib,
            "docs": len(calib),
            "tokens": sum(map(len, calib)),
            "doc_tokens": sorted({len(d) for d in calib}),
            "source": "Tatoeba train splits",
        }
        if calib
        else None,
    }
    meta = {
        "format": "lmkm",
        "version": 1,
        "arch": "qwen3",
        "model_id": args.model_id,
        "config": cfg.to_json(),
        "quant": quant,
        "source": {"repo": args.model, "revision": revision},
    }
    model_path = out / "model.lmq4"
    wr.write(model_path, meta)
    tok_data, tok_info = tokbin.build(src / "tokenizer.json")
    (out / "tokenizer.bin").write_bytes(tok_data)
    keep_info = keep.build(src / "tokenizer.json", out / "keep", cfg.vocab_size, cfg.eos_token_id, args.tatoeba)
    files = {}
    for key, name in (("model", "model.lmq4"), ("tokenizer", "tokenizer.bin")):
        p = out / name
        files[key] = {"path": name, "bytes": p.stat().st_size, "sha256": sha256(p)}
    for name, e in keep_info.items():
        if "path" in e:
            p = out / e["path"]
            files[f"keep/{name}"] = {"path": e["path"], "bytes": p.stat().st_size, "sha256": sha256(p), "ids": e["ids"]}
    manifest = {
        "model_id": args.model_id,
        "format": "lmkm/1",
        "files": files,
        "config": cfg.to_json(),
        "quant": quant,
        "tokenizer": {k: v for k, v in tok_info.items() if k != "regex"},
        "keep": {
            "recipe": "lex50k+run1, bitmaps: bit i (LSB first) = id i; kept(selection) = always | OR(lang)",
            "sizes": {k: v["ids"] for k, v in keep_info.items()},
        },
        "prompt_headers": headers(),
        "source": meta["source"],
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    log.info(
        "wrote %s: model %.1f MB, tokenizer %.1f MB",
        out,
        files["model"]["bytes"] / 1e6,
        files["tokenizer"]["bytes"] / 1e6,
    )


def convert_tiny(args: argparse.Namespace) -> None:
    """Convert a tiny distilled student contract dir -> LMKM package with vocab_map."""
    src: Path = args.contract_dir
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    model_id: str = args.model_id or src.name
    t0 = time.time()
    cfg, w_np = load_decoder(src)
    vmap_in = json.loads((src / "vocab_map.json").read_text())
    qwen_ids = [int(x) for x in vmap_in["qwen_ids"]]
    other = int(vmap_in["other"])
    lang = vmap_in.get("lang")
    if len(qwen_ids) != cfg.vocab_size:
        raise ValueError(f"vocab_map.json has {len(qwen_ids)} entries, config vocab_size={cfg.vocab_size}")
    if not (0 <= other < cfg.vocab_size) or qwen_ids[other] != -1:
        raise ValueError(f"invalid other row {other} (qwen_ids[{other}]={qwen_ids[other]})")
    seen: set[int] = set()
    max_q = -1
    for r, q in enumerate(qwen_ids):
        if q < -1:
            raise ValueError(f"row {r}: invalid qwen id {q}")
        if q >= 0:
            if q in seen:
                raise ValueError(f"duplicate qwen id {q}")
            seen.add(q)
            if q > max_q:
                max_q = q
    qwen_vocab_size = int(vmap_in.get("qwen_vocab_size") or max(151936, max_q + 1))

    quant_mode: str = args.quant
    group: int = args.group
    search = not args.no_search
    if quant_mode == "q4res":
        res_spec = args.residual.strip()
        res_layers = tuple(range(cfg.layers)) if res_spec == "all" else parse_layers(res_spec, cfg.layers)
    else:
        res_layers = ()

    w = to_torch(w_np, "cpu")
    del w_np
    wr = container.Writer()

    def npy(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy()

    eq, es = quantize_q8_rows(w["embed"], f16_scales=False)
    wr.add_q8row("embed", npy(eq), npy(es))
    wr.add_f32("norm", npy(w["norm"]))

    def add_body_mat(name: str, mat: torch.Tensor, layer_idx: int) -> None:
        if quant_mode == "q8":
            q, s = quantize_q8_rows(mat, f16_scales=False)
            wr.add_q8row(name, npy(q), npy(s))
        elif quant_mode == "q4res" and layer_idx in res_layers:
            q, s = quantize_q4x2(mat, group, search)
            wr.add_lmq4(name, npy(q[0]), npy(s[0]))
            wr.add_lmq4(name + ".lo", npy(q[1]), npy(s[1]))
        else:
            q, s = quantize_q4_rtn(mat, group, search)
            wr.add_lmq4(name, npy(q), npy(s))

    for i in range(cfg.layers):
        wr.add_f32(f"l{i}.attn_norm", npy(w[f"l{i}.attn_norm"]))
        add_body_mat(f"l{i}.qkv", torch.cat([w[f"l{i}.q"], w[f"l{i}.k"], w[f"l{i}.v"]], dim=0), i)
        wr.add_f32(f"l{i}.q_norm", npy(w[f"l{i}.q_norm"]))
        wr.add_f32(f"l{i}.k_norm", npy(w[f"l{i}.k_norm"]))
        add_body_mat(f"l{i}.o", w[f"l{i}.o"], i)
        wr.add_f32(f"l{i}.mlp_norm", npy(w[f"l{i}.mlp_norm"]))
        add_body_mat(f"l{i}.gate_up", torch.cat([w[f"l{i}.gate"], w[f"l{i}.up"]], dim=0), i)
        add_body_mat(f"l{i}.down", w[f"l{i}.down"], i)

    version = 3 if quant_mode == "q8" else (2 if res_layers else 1)
    quant_meta: dict = {
        "mode": quant_mode,
        "head": "q8row",
        "body": (
            "int8 symmetric per output row, f32 scales"
            if quant_mode == "q8"
            else f"int4 symmetric, group {group}, f16 scales" + (", clip search" if search else "")
        ),
        "activations": (
            "int8 dynamic, one scale per row"
            if quant_mode == "q8"
            else f"int8 dynamic, one scale per (row, {group}-column group)"
        ),
    }
    if quant_mode != "q8":
        quant_meta["group"] = group
    if res_layers:
        quant_meta["residual"] = {"layers": list(res_layers)}

    meta = {
        "format": "lmkm",
        "version": version,
        "arch": "qwen3",
        "model_id": model_id,
        "config": cfg.to_json(),
        "quant": quant_meta,
        "source": {"contract_dir": str(src), "lang": lang},
    }
    model_path = out / "model.lmq4"
    wr.write(model_path, meta, version=version)

    tok_src: Path = args.tokenizer
    tok_dst = out / "tokenizer.bin"
    if tok_src.suffix == ".json":
        tok_data, _ = tokbin.build(tok_src)
        tok_dst.write_bytes(tok_data)
    else:
        if not tok_src.is_file():
            raise FileNotFoundError(f"tokenizer not found: {tok_src}")
        shutil.copyfile(tok_src, tok_dst)

    vmap_out = {
        "qwen_vocab_size": qwen_vocab_size,
        "other": other,
        "lang": lang,
        "qwen_ids": qwen_ids,
    }
    if "coverage" in vmap_in:
        vmap_out["coverage"] = vmap_in["coverage"]
    vmap_path = out / "vocab_map.json"
    vmap_path.write_text(json.dumps(vmap_out, separators=(",", ":"), ensure_ascii=False))

    files = {}
    for key, name in (("model", "model.lmq4"), ("tokenizer", "tokenizer.bin"), ("vocab_map", "vocab_map.json")):
        p = out / name
        files[key] = {"path": name, "bytes": p.stat().st_size, "sha256": sha256(p)}

    manifest: dict = {
        "model_id": model_id,
        "format": f"lmkm/{version}",
        "lang": lang,
        "files": files,
        "config": cfg.to_json(),
        "quant": quant_meta,
        "vocab_map": {
            "student_vocab": cfg.vocab_size,
            "mapped_tokens": len(seen),
            "other": other,
            "lang": lang,
            "qwen_vocab_size": qwen_vocab_size,
            **({"coverage": vmap_in["coverage"]} if "coverage" in vmap_in else {}),
        },
        "prompt_headers": headers(),
        "source": meta["source"],
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    train_path = src / "train.json"
    if train_path.is_file():
        manifest["train"] = json.loads(train_path.read_text())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    log.info(
        "wrote tiny package %s (%s, v%d) in %.2f s: model %.2f MB, tokenizer %.2f MB, vocab_map %.1f KB",
        out,
        quant_mode,
        version,
        time.time() - t0,
        files["model"]["bytes"] / 1e6,
        files["tokenizer"]["bytes"] / 1e6,
        files["vocab_map"]["bytes"] / 1e3,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(prog="lmkconv")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="HF snapshot -> models/<id>/")
    c.add_argument("--model", default=DEFAULT_REPO)
    c.add_argument("--model-id", default="qwen3-asr-0.6b")
    c.add_argument("--out", type=Path, default=REPO / "models" / "qwen3-asr-0.6b")
    c.add_argument("--group", type=int, default=32)
    c.add_argument("--method", choices=["gptq", "rtn"], default="gptq")
    c.add_argument("--head", choices=["q8row", "q4"], default="q8row")
    c.add_argument("--no-search", action="store_true")
    c.add_argument("--damp", type=float, default=0.01)
    c.add_argument("--calib-docs", type=int, default=4, help="512-token documents per language (long / mix)")
    c.add_argument("--calib", choices=["mix", "long", "short"], default="mix")
    c.add_argument("--awq", default="auto", help="AWQ scales: auto (alpha searched), off, or a fixed alpha")
    c.add_argument(
        "--residual", default="3:3", help='residual int4 layers: "F:L" (first F + last L), "0,1,27" or "" (none)'
    )
    c.add_argument("--tatoeba", type=Path, default=TATOEBA)
    k = sub.add_parser("keep", help="(re)build only the kept-token bitmaps + manifest entries")
    k.add_argument("--model", default=DEFAULT_REPO)
    k.add_argument("--out", type=Path, default=REPO / "models" / "qwen3-asr-0.6b")
    k.add_argument("--tatoeba", type=Path, default=TATOEBA)
    t = sub.add_parser("tiny", help="Tiny student contract dir -> models/<id>/ LMKM package")
    t.add_argument("contract_dir", type=Path, help="directory with config.json, model.safetensors, vocab_map.json")
    t.add_argument("--out", type=Path, required=True, help="output package directory")
    t.add_argument("--model-id", default=None, help="manifest model_id (default: contract_dir name)")
    t.add_argument("--quant", choices=["q8", "q4", "q4res"], default="q8", help="body weight quantisation (default: q8)")
    t.add_argument("--group", type=int, default=32, help="int4 group size (for q4/q4res)")
    t.add_argument("--residual", default="all", help='residual layers for q4res: "all", "F:L", or comma list')
    t.add_argument("--no-search", action="store_true", help="disable int4 clip search")
    t.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_BIN, help="tokenizer.bin or tokenizer.json")
    audio.add_parser(sub)
    asr_ref.add_parsers(sub)
    args = ap.parse_args()
    if args.cmd == "convert":
        convert(args)
    elif args.cmd == "tiny":
        convert_tiny(args)
    elif args.cmd == "audio":
        audio.convert_audio(args)
    elif args.cmd in asr_ref.COMMANDS:
        asr_ref.COMMANDS[args.cmd](args)
    elif args.cmd == "keep":
        src = resolve(args.model)
        info = keep.build(src / "tokenizer.json", args.out / "keep", 151936, 151643, args.tatoeba)
        man = json.loads((args.out / "manifest.json").read_text())
        for name, e in info.items():
            if "path" in e:
                p = args.out / e["path"]
                man["files"][f"keep/{name}"] = {
                    "path": e["path"],
                    "bytes": p.stat().st_size,
                    "sha256": sha256(p),
                    "ids": e["ids"],
                }
        man["keep"] = {
            "recipe": "lex50k+run1, bitmaps: bit i (LSB first) = id i; kept(selection) = always | OR(lang)",
            "sizes": {k: v["ids"] for k, v in info.items()},
        }
        (args.out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps(man["keep"]["sizes"]))


if __name__ == "__main__":
    main()

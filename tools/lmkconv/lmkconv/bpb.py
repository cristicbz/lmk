"""Bits per byte of quantised variants vs the bf16 decoder (fake-quant: dequantised weights +
the device's dynamic activation quantisation, float32 reference forward on the GPU).

    uv run python -m lmkconv.bpb --variants "bf16;rtn-g32;gptq-g32;gptq-g32-arow" --out results/bpb.json

Variant spec (``-``-separated): ``bf16`` | ``rtn`` | ``gptq``, ``g<group>``, ``nos`` (no clip
search), ``arow`` (per-row activation scales; default per weight group), ``aoff`` (float
activations), ``h4`` (int4 head; default int8 per row), ``hraw`` (float head input; default
int8 per row), ``h7`` (int7 head input), ``awq`` / ``awq<alpha>`` (AWQ scales; default off
here, on in ``convert``), ``cmix`` / ``clong`` / ``cshort`` (calibration set, default long),
``res<F>:<L>`` (residual int4 for the first F and last L layers; default none here).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .calib import EVAL_LANGS, calibration, eval_docs
from .hf import DEFAULT_REPO, load_decoder, resolve
from .qmodel import QuantSpec, dequantized, parse_layers, quantize_model
from .ref import NO_ACT_QUANT, ActQuant, Ref, to_torch

VALID = 151644  # ids < VALID are regular tokens + <|endoftext|>


def parse_variant(v: str) -> tuple[QuantSpec | None, ActQuant, str]:
    """(spec, activation quantisation, calibration kind)."""
    parts = v.split("-")
    if parts[0] == "bf16":
        return None, NO_ACT_QUANT, "long"
    spec = QuantSpec(gptq=parts[0] == "gptq", awq="off")
    calib = "long"
    aq = ActQuant(group=spec.group, head_group=0, head_bits=8)
    for p in parts[1:]:
        if p.startswith("g"):
            spec.group = int(p[1:])
            aq.group = spec.group
        elif p == "nos":
            spec.search = False
        elif p == "arow":
            aq.group = 0
        elif p == "aoff":
            aq.group = -1
        elif p == "h4":
            spec.head = "q4"
            aq.head_group = spec.group
        elif p == "hraw":
            aq.head_group = -1
        elif p == "h7":
            aq.head_bits = 7
        elif p.startswith("damp"):
            spec.damp = float(p[4:])
        elif p.startswith("awq"):
            spec.awq = p[3:] or "auto"
        elif p in ("cmix", "clong", "cshort"):
            calib = p[1:]
        elif p.startswith("res"):
            spec.residual = parse_layers(p[3:], 28)
        else:
            raise ValueError(f"unknown variant part {p!r}")
    return spec, aq, calib


KL_TOP = 256


@torch.no_grad()
def score(ref: Ref, docs, ref_top: list | None, ref_kl: list | None, chunk: int = 128):
    """BPB (+ top-1 agreement and approximate KL vs the reference: exact over the reference's
    top-256 tokens plus one bucket for the rest)."""
    tot_nll = 0.0
    tot_bytes = 0
    agree = n = 0
    kl = 0.0
    tops, kls = [], []
    per_lang: dict[str, list[float]] = {}
    for di, d in enumerate(docs):
        ids = torch.tensor([d.header + d.ids], device="cuda")
        hid = ref.hidden(ids)[0]
        h = len(d.header)
        tgt = ids[0, h:]
        nll = 0.0
        top_all, kl_ids, kl_lps = [], [], []
        for c0 in range(h - 1, ids.shape[1] - 1, chunk):
            c1 = min(c0 + chunk, ids.shape[1] - 1)
            logits = ref.logits(hid[c0:c1]).float()
            logits[:, VALID:] = -math.inf
            sl = torch.log_softmax(logits, -1)
            t = tgt[c0 - (h - 1) : c1 - (h - 1)]
            nll -= sl.gather(1, t[:, None]).double().sum().item()
            top_all.append(sl.argmax(-1).cpu())
            if ref_kl is None:
                v, i = sl.topk(KL_TOP, -1)
                kl_ids.append(i.cpu())
                kl_lps.append(v.cpu())
            else:
                ri, rv = (
                    ref_kl[di][0][c0 - (h - 1) : c1 - (h - 1)].cuda(),
                    ref_kl[di][1][c0 - (h - 1) : c1 - (h - 1)].cuda(),
                )
                p = rv.double().exp()
                q = sl.gather(1, ri).double()
                rest_p = (1 - p.sum(-1)).clamp(min=1e-12)
                rest_q = (1 - q.exp().sum(-1)).clamp(min=1e-12)
                kl += ((p * (rv.double() - q)).sum(-1) + rest_p * (rest_p.log() - rest_q.log())).sum().item()
        tot_nll += nll
        tot_bytes += d.nbytes
        pl = per_lang.setdefault(d.lang, [0.0, 0])
        pl[0] += nll
        pl[1] += d.nbytes
        top = torch.cat(top_all)
        tops.append(top)
        if ref_top is not None:
            agree += (top == ref_top[di]).sum().item()
            n += top.numel()
        else:
            kls.append((torch.cat(kl_ids), torch.cat(kl_lps)))
    res = {
        "bpb": tot_nll / math.log(2) / tot_bytes,
        "per_lang": {k: v[0] / math.log(2) / v[1] for k, v in per_lang.items()},
    }
    if ref_top is not None:
        res["top1_agree"] = agree / n
        res["kl_nats"] = kl / n
    return res, tops, kls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_REPO)
    ap.add_argument("--variants", default="bf16;rtn-g32;gptq-g32")
    ap.add_argument("--langs", default=",".join(EVAL_LANGS))
    ap.add_argument("--tatoeba-test", type=int, default=100, help="sentences of the Tatoeba test split per language")
    ap.add_argument("--calib-docs", type=int, default=4, help="GPTQ documents per language")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--export-docs", type=Path, help="write the tokenized docs as JSON (for the Rust bpb example) and exit"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    d = resolve(args.model)
    cfg, w_np = load_decoder(d)
    tk = Tokenizer.from_file(str(d / "tokenizer.json"))

    def enc(s: str) -> list[int]:
        return tk.encode(s, add_special_tokens=False).ids

    docs = eval_docs(enc, args.langs.split(","), args.tatoeba_test)
    logging.info("%d docs, %d tokens", len(docs), sum(len(x.ids) for x in docs))
    if args.export_docs:
        args.export_docs.write_text(json.dumps({"docs": [d.__dict__ for d in docs]}))
        return
    w_cpu = to_torch(w_np, "cpu")
    del w_np
    calibs: dict[str, list[list[int]]] = {}
    results = {}
    ref_top = ref_lp = None
    variants = args.variants.split(";")
    if variants[0] != "bf16":
        variants.insert(0, "bf16")
    for v in variants:
        t0 = time.time()
        spec, aq, ckind = parse_variant(v)
        if spec is None:
            wv = {k: v.cuda() for k, v in w_cpu.items()}
            wv["head"] = wv["embed"]
        else:
            calib = None
            if spec.gptq or spec.awq != "off":
                if ckind not in calibs:
                    calibs[ckind] = calibration(enc, ckind, args.calib_docs)
                    logging.info("calibration %s: %d docs", ckind, len(calibs[ckind]))
                calib = calibs[ckind]
            qw = quantize_model(cfg, w_cpu, spec, calib, device="cuda")
            wv = dequantized(w_cpu, qw, device="cuda")
            del qw
        res, tops, lps = score(Ref(cfg, wv, aq), docs, ref_top, ref_lp)
        if ref_top is None:
            ref_top, ref_lp = tops, lps
            base = res["bpb"]
        res["delta"] = res["bpb"] - base
        res["delta_pct"] = 100 * (res["bpb"] / base - 1)
        res["secs"] = time.time() - t0
        results[v] = res
        logging.info(
            "%-24s bpb %.4f  d %+.4f (%+.2f%%)  top1 %.3f  kl %.4f",
            v, res["bpb"], res["delta"], res["delta_pct"], res.get("top1_agree", 1.0), res.get("kl_nats", 0.0),
        )  # fmt: skip
        del wv
        torch.cuda.empty_cache()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

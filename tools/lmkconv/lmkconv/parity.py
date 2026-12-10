"""Reference log-probs of a converted model (``model.lmq4``) for the Rust parity test.

The float32 PyTorch reference (``ref.Ref``) runs the *dequantised* container weights with f16
K/V, (a) with float activations (``f32_*``: the Rust ``Mode::F32`` reference path, which must
match to float rounding) and (b) with the device's activation quantisation (int8 per (row,
32-group) at every body matmul input, int8 per row at the head input; the Rust device path,
which matches only up to the chaotic flips of activation rounding). Also writes the bf16-weight
reference (no quantisation) for the int4 quality numbers.

    uv run python -m lmkconv.parity [--model-dir ../../../models/qwen3-asr-0.6b]

Writes ``<model-dir>/parity.json``: per case the tokens, the top-200 ids/log-probs and the
log-probs of 200 fixed ids (quantised reference), plus the bf16 reference's top-200.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from . import container
from .calib import REPO, headers
from .hf import DEFAULT_REPO, Qwen3Config, load_decoder, resolve
from .ref import NO_ACT_QUANT, ActQuant, Ref, to_torch

VALID = 151644
TEXTS = [
    ("en", ""),
    ("en", "I'm running a bit late, can you save me a"),
    ("ro", "Mulțumesc pentru cina de aseară, a fost"),
    ("de", "Ich habe heute keine Zeit, aber morgen können wir"),
    ("fr", "Est-ce que tu veux déjeuner avec moi après la"),
    (
        "en",
        "The kids have a dentist appointment on Thursday afternoon. "
        "Thanks for dinner last night, it was really lovely. "
        "Do you want to grab lunch after the meeting? I'm running a bit late, can you save me a seat? We should "
        "definitely go to the beach this weekend if the weather is nice, and maybe we can invite your sister and",
    ),
    ("zh", "今天天气很好，我们一起去公园"),
    ("pl", "Dzień dobry, czy mogę prosić o"),
]


def load_container(model_dir: Path) -> tuple[Qwen3Config, dict[str, np.ndarray]]:
    meta, tensors = container.read(model_dir / "model.lmq4")
    cfg = Qwen3Config(**meta["config"])
    w: dict[str, np.ndarray] = {}
    for name, (e, blob) in sorted(tensors.items(), key=lambda kv: kv[0].endswith(".lo")):
        a = container.decode(e, blob)
        if name.endswith(".lo"):  # residual part: the matrix is the sum
            a = a + container.decode(*tensors[name[:-3]])
            name = name[:-3]
        if name.endswith(".qkv"):
            i = name.split(".")[0]
            q, k = cfg.q_dim, cfg.kv_dim
            w[f"{i}.q"], w[f"{i}.k"], w[f"{i}.v"] = a[:q], a[q : q + k], a[q + k :]
        elif name.endswith(".gate_up"):
            i = name.split(".")[0]
            w[f"{i}.gate"], w[f"{i}.up"] = a[: cfg.intermediate], a[cfg.intermediate :]
        else:
            w[name] = a
    return cfg, w


@torch.no_grad()
def logprobs(ref: Ref, ids: list[int]) -> torch.Tensor:
    x = torch.tensor([ids])
    lg = ref.forward(x)[0, -1].double()
    lg[VALID:] = -math.inf
    return torch.log_softmax(lg, -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=REPO / "models" / "qwen3-asr-0.6b")
    ap.add_argument("--model", default=DEFAULT_REPO)
    args = ap.parse_args()
    torch.set_num_threads(16)
    src = resolve(args.model)
    tk = Tokenizer.from_file(str(src / "tokenizer.json"))
    tk.encode_special_tokens = True
    hdr = headers()
    cfg, wq = load_container(args.model_dir)
    wqt = to_torch(wq, "cpu")
    refq = Ref(cfg, wqt, ActQuant(group=32, head_group=0, head_bits=8), kv_f16=True)
    reff = Ref(cfg, wqt, NO_ACT_QUANT, kv_f16=True)
    _, wb = load_decoder(src)
    refb = Ref(cfg, to_torch(wb, "cpu"), NO_ACT_QUANT)
    rng = np.random.default_rng(0)
    probe = sorted(rng.choice(VALID, 200, replace=False).tolist())
    cases = []
    for lang, text in TEXTS:
        ids = tk.encode(hdr[lang] + text, add_special_tokens=False).ids if text else tk.encode(hdr[lang]).ids
        lq = logprobs(refq, ids)
        lf = logprobs(reff, ids)
        lb = logprobs(refb, ids)
        tq = torch.topk(lq, 200)
        tf = torch.topk(lf, 200)
        tb = torch.topk(lb, 200)
        cases.append(
            {
                "f32_top_ids": tf.indices.tolist(),
                "f32_top_lp": tf.values.tolist(),
                "f32_probe_lp": lf[probe].tolist(),
                "lang": lang,
                "tokens": ids,
                "top_ids": tq.indices.tolist(),
                "top_lp": tq.values.tolist(),
                "probe_ids": probe,
                "probe_lp": lq[probe].tolist(),
                "bf16_top_ids": tb.indices.tolist(),
                "bf16_top_lp": tb.values.tolist(),
            }
        )
        print(
            lang,
            len(ids),
            "top1 q/bf16:",
            tq.indices[0].item(),
            tb.indices[0].item(),
            f"{tq.values[0].item():.3f} {tb.values[0].item():.3f}",
        )
    (args.model_dir / "parity.json").write_text(json.dumps({"cases": cases}))
    print("wrote", args.model_dir / "parity.json")


if __name__ == "__main__":
    main()

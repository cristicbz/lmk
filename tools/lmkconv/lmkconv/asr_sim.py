"""Simulated on-device audio encoder in PyTorch (GPU): FLEURS WER per quantisation recipe.

    uv run python -m lmkconv.asr_sim --refs DIR/refs.json --recipe q4 [--recipe conv=q4x2,fc=q4x2,...]

The encoder's matrices are replaced by exactly what ``lmkconv audio`` stores (int4 RTN + clip
search, optionally + the residual part), the activations of every matrix are fake-quantised to
int8 per (row, 32-column group) as the device does (convs as im2col with columns
``ci*9 + ky*3 + kx``), and the HF text decoder (f32) transcribes greedily with the language
forced. This isolates the encoder's quantisation from the decoder's (the Rust ``asr_eval``
example measures the whole device pipeline, much slower on x86). Recipe keys: ``conv``
(conv2/conv3/conv_out), ``qkv``, ``o``, ``fc`` (fc1/fc2), ``proj``; values ``q4``, ``q4x2``,
``f32``; ``acts=0`` turns the activation fake-quant off. ``first=N`` / ``last=N``: the first /
last N layers' matrices as q4x2. ``gptq=1``: the q4 matrices by GPTQ, calibrated on the clips of
``--calib-langs`` (Hessians of the unquantised model's inputs; their WER is then not held out).
``kept=1``: greedy decoding restricted to the keyboard's trimmed head of the clip's language
(``--keep-dir``: the package's ``keep/``) + the end tokens, as the device could do it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .asr_names import NAMES
from .asr_ref import read_wav, wer_cer
from .quant import dequant_q4, quant_acts, quantize_q4_gptq, quantize_q4_rtn, quantize_q4x2


def fq(w: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "f32":
        return w
    w2 = w.reshape(w.shape[0], -1).float()
    if kind == "q4x2":
        q, s = quantize_q4x2(w2, 32)
        d = dequant_q4(q[0], s[0]) + dequant_q4(q[1], s[1])
    else:
        q, s = quantize_q4_rtn(w2, 32)
        d = dequant_q4(q, s)
    return d.reshape(w.shape).to(w.dtype)


def parse_recipe(s: str) -> dict:
    r = {"conv": "q4", "qkv": "q4", "o": "q4", "fc": "q4", "proj": "q4", "acts": "1", "first": "0", "last": "0"}
    r["gptq"] = "0"
    r["kept"] = "0"
    for part in s.split(","):
        if not part:
            continue
        if "=" not in part:
            r.update({k: part for k in ("conv", "qkv", "o", "fc", "proj")})
            continue
        k, v = part.split("=", 1)
        r[k] = v
    return r


def encoder_modules(model) -> list:
    """The encoder's quantised matrices (conv2, conv3, conv_out, per layer q/k/v/o/fc1/fc2, the
    projector), as modules."""
    inner = model.model
    enc = inner.audio_tower
    mods = [enc.conv2d2, enc.conv2d3, enc.conv_out]
    for layer in enc.layers:
        a = layer.self_attn
        mods += [a.q_proj, a.k_proj, a.v_proj, a.out_proj, layer.fc1, layer.fc2]
    return mods + [inner.multi_modal_projector.linear_1, inner.multi_modal_projector.linear_2]


@torch.inference_mode()
def gptq_weights(model, feats: list, group: int = 32) -> dict:
    """GPTQ int4 (dequantised) for every encoder matrix, from Hessians ``E[x xᵀ]`` of its inputs
    on the unquantised model over the calibration features (convs: their im2col rows)."""
    mods = encoder_modules(model)
    hs: dict = {}
    hooks = []

    def hook(mod, inp, _out):
        x = inp[0]
        if isinstance(mod, torch.nn.Conv2d):
            x = F.unfold(x, 3, padding=1, stride=2).transpose(1, 2)
        x = x.reshape(-1, x.shape[-1]).float()
        h, n = hs.get(mod, (None, 0))
        xx = x.T @ x
        hs[mod] = (xx if h is None else h + xx, n + x.shape[0])

    for m in mods:
        hooks.append(m.register_forward_hook(hook))
    try:
        for x, m in feats:
            model.model.get_audio_features(x, m, return_dict=True)
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for mod in mods:
        h, n = hs[mod]
        w = mod.weight.data
        w2 = w.reshape(w.shape[0], -1).float()
        q, sc = quantize_q4_gptq(w2, h / n, group)
        out[mod] = dequant_q4(q, sc).reshape(w.shape).to(w.dtype)
    return out


class Patched:
    """Context: the model's encoder with quantised weights / fake-quantised activations
    (``gptq``: precomputed int4 weights used for the matrices the recipe keeps at q4)."""

    def __init__(self, model, recipe: dict, gptq: dict | None = None):
        self.model, self.recipe, self.gptq = model, recipe, gptq or {}
        self.saved: list = []

    def __enter__(self):
        inner = self.model.model
        enc = inner.audio_tower
        acts = self.recipe["acts"] != "0"
        n = len(enc.layers)
        first, last = int(self.recipe["first"]), int(self.recipe["last"])

        def lin(mod, kind):
            self.saved.append((mod, mod.weight.data.clone(), mod.forward))
            mod.weight.data = self.gptq[mod] if kind == "q4" and mod in self.gptq else fq(mod.weight.data, kind)
            if acts and kind != "f32":
                w, b = mod.weight, mod.bias

                def fwd(x, w=w, b=b):
                    return F.linear(quant_acts(x, 32).to(x.dtype), w, b)

                mod.forward = fwd

        def conv(mod, kind):
            self.saved.append((mod, mod.weight.data.clone(), mod.forward))
            mod.weight.data = self.gptq[mod] if kind == "q4" and mod in self.gptq else fq(mod.weight.data, kind)
            if acts and kind != "f32":
                w, b = mod.weight, mod.bias

                def fwd(x, w=w, b=b):
                    bsz, _, h, wd = x.shape
                    cols = F.unfold(x, 3, padding=1, stride=2)  # [B, C*9, L], rows ci*9+ky*3+kx
                    cols = quant_acts(cols.transpose(1, 2), 32).to(x.dtype)
                    y = cols @ w.reshape(w.shape[0], -1).T + b
                    return y.transpose(1, 2).reshape(bsz, w.shape[0], (h + 1) // 2, (wd + 1) // 2)

                mod.forward = fwd

        conv(enc.conv2d2, self.recipe["conv"])
        conv(enc.conv2d3, self.recipe["conv"])
        lin(enc.conv_out, self.recipe["conv"])
        for i, layer in enumerate(enc.layers):
            res = i < first or i >= n - last
            a = layer.self_attn
            for m in (a.q_proj, a.k_proj, a.v_proj):
                lin(m, "q4x2" if res and self.recipe["qkv"] == "q4" else self.recipe["qkv"])
            lin(a.out_proj, "q4x2" if res and self.recipe["o"] == "q4" else self.recipe["o"])
            for m in (layer.fc1, layer.fc2):
                lin(m, "q4x2" if res and self.recipe["fc"] == "q4" else self.recipe["fc"])
        for m in (inner.multi_modal_projector.linear_1, inner.multi_modal_projector.linear_2):
            lin(m, self.recipe["proj"])
        return self

    def __exit__(self, *exc):
        for mod, w, f in reversed(self.saved):
            mod.weight.data = w
            mod.forward = f


def main() -> None:
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    from .hf import DEFAULT_REPO, resolve

    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--recipe", action="append", default=[])
    ap.add_argument("--langs", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--calib-langs", default="", help="GPTQ calibration clips (recipes with gptq=1): these languages")
    ap.add_argument(
        "--keep-dir", type=Path, default=None, help="kept-token bitmaps (keep/*.bin) for recipes with kept=1"
    )
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src = resolve(DEFAULT_REPO)
    proc = AutoProcessor.from_pretrained(src)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(src, dtype=torch.float32).cuda().eval()
    clips = json.loads(args.refs.read_text())["clips"]
    if args.langs:
        clips = [c for c in clips if c["lang"] in args.langs.split(",")]
    langs = list(dict.fromkeys(c["lang"] for c in clips))
    inputs = []
    for c in clips:
        x = proc.apply_transcription_request([read_wav(Path(c["file"]))], language=[c["lang"]]).to("cuda")
        inputs.append(x)
    gptq = None
    if any(parse_recipe(r).get("gptq") == "1" for r in args.recipe):
        all_clips = json.loads(args.refs.read_text())["clips"]
        cal = [c for c in all_clips if c["lang"] in args.calib_langs.split(",")]
        if not cal:
            raise SystemExit("gptq=1 needs --calib-langs")
        feats = []
        for c in cal:
            f = proc.feature_extractor(
                [read_wav(Path(c["file"]))],
                sampling_rate=16000,
                padding=True,
                truncation=False,
                return_attention_mask=True,
                return_tensors="pt",
            )
            feats.append((f["input_features"].cuda(), f["attention_mask"].cuda()))
        gptq = gptq_weights(model, feats)
        print(f"GPTQ: {len(gptq)} matrices calibrated on {len(cal)} clips ({args.calib_langs})", flush=True)
    kept_masks: dict[str, torch.Tensor] = {}

    def kept_mask(lang: str) -> torch.Tensor:
        """The keyboard's trimmed head for `lang` (always + the language) + the end tokens."""
        if lang not in kept_masks:
            import numpy as np

            bits = np.zeros(0, dtype=np.uint8)
            for name in ("always", lang):
                b = np.frombuffer((args.keep_dir / f"{name}.bin").read_bytes(), dtype=np.uint8)
                bits = b if not len(bits) else bits | b
            ids = np.nonzero(np.unpackbits(bits, bitorder="little"))[0]
            m = torch.full((model.config.text_config.vocab_size,), float("-inf"), device="cuda")
            m[torch.from_numpy(ids[ids < m.shape[0]]).cuda()] = 0.0
            m[[151643, 151645]] = 0.0
            kept_masks[lang] = m
        return kept_masks[lang]

    results = {}
    for spec in args.recipe:
        recipe = parse_recipe(spec)
        hyps = []
        with Patched(model, recipe, gptq if recipe.get("gptq") == "1" else None), torch.inference_mode():
            for c, x in zip(clips, inputs, strict=True):
                extra = {}
                if recipe.get("kept") == "1":
                    from transformers import LogitsProcessorList

                    mask = kept_mask(c["lang"])
                    extra["logits_processor"] = LogitsProcessorList([lambda _ids, scores, mask=mask: scores + mask])
                g = model.generate(**x, max_new_tokens=256, do_sample=False, **extra)
                g = g[0, x["input_ids"].shape[1] :].tolist()
                raw = proc.tokenizer.decode(g, skip_special_tokens=False)
                for s in ("<|im_end|>", "<|endoftext|>"):
                    raw = raw.replace(s, "")
                hyps.append(proc.parse_output(f"language {NAMES[c['lang']]}<asr_text>" + raw)["transcription"])
        row = {}
        for lang in langs:
            idx = [i for i, c in enumerate(clips) if c["lang"] == lang]
            w, ce = wer_cer([clips[i]["ref"] for i in idx], [hyps[i] for i in idx])
            same = sum(hyps[i] == clips[i]["hyp"] for i in idx)
            row[lang] = {"wer": w, "cer": ce, "same": same, "n": len(idx)}
        results[spec] = row
        cells = " | ".join(f"{100 * row[lg]['wer']:.1f} ({row[lg]['same']}/{row[lg]['n']})" for lg in langs)
        mean = sum(row[lg]["wer"] for lg in langs) / len(langs)
        print(f"| {spec} | {cells} | {100 * mean:.1f} |", flush=True)
    if args.out:
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

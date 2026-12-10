"""Validate an exported build/td-models/<name>/ directory against the model handoff contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from .config import QWEN_EOS, Qwen3Config, get_lang_prompt, resolve_teacher_dir
from .model import load_student
from .vocab import build_qwen_to_student_lut


def verify_handoff(model_dir: Path) -> dict:
    errors: list[str] = []
    for req in ("config.json", "model.safetensors", "vocab_map.json", "train.json"):
        if not (model_dir / req).is_file():
            errors.append(f"Missing required file: {req}")
    if errors:
        raise RuntimeError("; ".join(errors))

    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    vmap = json.loads((model_dir / "vocab_map.json").read_text(encoding="utf-8"))
    train_meta = json.loads((model_dir / "train.json").read_text(encoding="utf-8"))

    # Check config.json contract
    if cfg_raw.get("model_type") != "qwen3":
        errors.append(f"model_type={cfg_raw.get('model_type')} != 'qwen3'")
    if cfg_raw.get("tie_word_embeddings") is not True:
        errors.append("tie_word_embeddings must be True")
    cfg = Qwen3Config.from_hf_dict(cfg_raw)
    cfg.validate_kernel_alignment()

    # Check vocab_map.json contract
    qids = vmap["qwen_ids"]
    other = vmap["other"]
    if len(qids) != cfg.vocab_size:
        errors.append(f"len(qwen_ids)={len(qids)} != vocab_size={cfg.vocab_size}")
    if other != cfg.vocab_size - 1:
        errors.append(f"other={other} != vocab_size - 1")
    if qids[other] != -1:
        errors.append(f"qwen_ids[other]={qids[other]} != -1")
    if qids[cfg.eos_token_id] != QWEN_EOS:
        errors.append(f"qwen_ids[eos_token_id]={qids[cfg.eos_token_id]} != {QWEN_EOS}")
    if len(set(qids[:-1])) != len(qids) - 1:
        errors.append("Duplicate Qwen IDs in vocab_map")

    # Check all prompt header tokens are inside vocab_map
    lang = vmap["lang"]
    tk = Tokenizer.from_file(str(resolve_teacher_dir() / "tokenizer.json"))
    prompt = get_lang_prompt(lang)
    prompt_ids = tk.encode(prompt, add_special_tokens=False).ids
    kept_set = set(qids[:-1])
    for pid in prompt_ids:
        if pid not in kept_set:
            errors.append(f"Prompt token {pid} missing from vocab_map")

    # Check safetensors keys, shapes, and finite values
    expected_keys = {"model.embed_tokens.weight", "model.norm.weight"}
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        expected_keys.update(
            {
                p + "input_layernorm.weight",
                p + "post_attention_layernorm.weight",
                p + "self_attn.q_proj.weight",
                p + "self_attn.k_proj.weight",
                p + "self_attn.v_proj.weight",
                p + "self_attn.o_proj.weight",
                p + "self_attn.q_norm.weight",
                p + "self_attn.k_norm.weight",
                p + "mlp.gate_proj.weight",
                p + "mlp.up_proj.weight",
                p + "mlp.down_proj.weight",
            }
        )
    dtypes = set()
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        got_keys = set(f.keys())
        if got_keys != expected_keys:
            errors.append(f"Tensor keys mismatch: missing={expected_keys - got_keys}, extra={got_keys - expected_keys}")
        for k in got_keys:
            t = f.get_tensor(k)
            dtypes.add(str(t.dtype))
            if not torch.isfinite(t).all():
                errors.append(f"Non-finite values in {k}")

    if errors:
        raise RuntimeError(f"Contract check failed for {model_dir}:\n  " + "\n  ".join(errors))

    # Forward sanity check on CPU
    model, _ = load_student(model_dir, device="cpu", dtype=torch.float32)
    lut = build_qwen_to_student_lut(vmap)
    sample_prompts = {
        "en": "I would like a cup of",
        "ro": "Mulțumesc foarte",
        "es": "Muchas gracias por",
        "fr": "Merci beaucoup pour",
        "de": "Vielen Dank für",
        "pt": "Muito obrigado por",
        "it": "Grazie mille per",
    }
    text = prompt + sample_prompts.get(lang, "")
    q_in = tk.encode(text, add_special_tokens=False).ids
    s_in = torch.tensor([[int(lut[t]) for t in q_in]], dtype=torch.long)
    with torch.no_grad():
        logits = model(s_in)[0, -1]
    top5 = logits.topk(5)
    preds = []
    for v, idx in zip(top5.values.tolist(), top5.indices.tolist(), strict=True):
        qid = qids[idx]
        tok_s = "<OTHER>" if qid < 0 else tk.decode([qid])
        preds.append((tok_s, round(v, 2)))

    return {
        "ok": True,
        "dir": str(model_dir),
        "lang": lang,
        "params": cfg.param_count(),
        "vocab_size": cfg.vocab_size,
        "dtypes": sorted(dtypes),
        "tokens_seen": train_meta.get("tokens_seen"),
        "sample_input": sample_prompts.get(lang, ""),
        "top5_preds": preds,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify exported tiny model against TR contract")
    ap.add_argument("model_dirs", nargs="+", type=Path)
    args = ap.parse_args()
    for d in args.model_dirs:
        info = verify_handoff(d)
        print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()

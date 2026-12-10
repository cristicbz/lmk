"""Dictation references and WER for on-device ASR.

    uv run lmkconv asr-ref --out DIR [--fleurs DIR] [--langs en,es,fr,de,ro,pl] [--n 20] [--dump 2]
    uv run lmkconv asr-wer --ref DIR/refs.json HYPS.json [HYPS2.json ...]

``asr-ref`` transcribes the first ``n`` distinct FLEURS test sentences per language with
transformers' Qwen3-ASR (f32 by default, greedy, language forced) and writes ``refs.json``:
per clip the language, wav path, reference text, the HF transcript and token ids, the prompt
ids and the number of audio tokens. For the first ``dump`` clips per language it also writes
the processor's log-mel features (``<id>.mel.f32``, [128, frames]) and the projected encoder
output (``<id>.enc.f32``, [n_audio, 1024]) as raw little-endian f32.

``asr-wer`` scores hypothesis files (JSON list of ``{"lang", "file", "text"}``, e.g. from the Rust
``asr_eval`` example) with the standard normaliser (NFKC, lower-case, punctuation -> space).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import time
import unicodedata
from pathlib import Path

import numpy as np

FLEURS = Path(os.environ.get("LMK_FLEURS_DIR", str(Path(__file__).resolve().parents[3] / "build" / "fleurs")))
CONFIGS = {
    "en": "en_us",
    "es": "es_419",
    "fr": "fr_fr",
    "de": "de_de",
    "pt": "pt_br",
    "it": "it_it",
    "ro": "ro_ro",
    "pl": "pl_pl",
}


def read_wav(path: Path) -> np.ndarray:
    """Mono float32 samples of a 16 kHz PCM16 / float32 WAV."""
    data = path.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a WAV file")
    pos, fmt = 12, None
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            tag, ch, rate, _, _, bits = struct.unpack_from("<HHIIHH", body)
            if tag == 0xFFFE:
                tag = struct.unpack_from("<H", body, 24)[0]
            fmt = (tag, ch, rate, bits)
        elif cid == b"data":
            assert fmt is not None
            tag, ch, rate, bits = fmt
            if rate != 16000:
                raise ValueError(f"{path}: {rate} Hz")
            if tag == 3 and bits == 32:
                x = np.frombuffer(body[: len(body) // 4 * 4], dtype="<f4")
            elif tag == 1 and bits == 16:
                x = np.frombuffer(body[: len(body) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
            else:
                raise ValueError(f"{path}: format {tag}/{bits}")
            n = len(x) // ch * ch
            return (x[:n].reshape(-1, ch).mean(axis=1) if ch > 1 else x[:n]).astype(np.float32)
        pos += 8 + size + (size & 1)
    raise ValueError(f"{path}: no data chunk")


def clips(fleurs: Path, lang: str, n: int) -> list[dict]:
    """The first ``n`` distinct sentences of ``test.tsv``."""
    d = fleurs / CONFIGS[lang]
    rows, seen = [], set()
    with (d / "test.tsv").open(encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r[0] in seen:
                continue
            seen.add(r[0])
            rows.append({"lang": lang, "file": str(d / "clips" / r[1]), "ref": r[2]})
            if len(rows) >= n:
                break
    return rows


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    return " ".join(s.split())


def edits(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    we = wn = ce = cn = 0
    for r, h in zip(refs, hyps, strict=True):
        r, h = norm(r), norm(h)
        we += edits(r.split(), h.split())
        wn += len(r.split())
        ce += edits(list(r.replace(" ", "")), list(h.replace(" ", "")))
        cn += len(r.replace(" ", ""))
    return we / max(wn, 1), ce / max(cn, 1)


def make_ref(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    from .hf import resolve

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    src = resolve(args.model)
    dtype = torch.float32 if args.dtype == "f32" else torch.bfloat16
    proc = AutoProcessor.from_pretrained(src)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(src, dtype=dtype).to(args.device).eval()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    langs = [x for x in args.langs.split(",") if x]
    res = []
    missing = []
    for lang in langs:
        if not (args.fleurs / CONFIGS[lang]).is_dir():
            missing.append(lang)
            continue
        for j, c in enumerate(clips(args.fleurs, lang, args.n)):
            audio = read_wav(Path(c["file"]))
            t0 = time.time()
            inputs = proc.apply_transcription_request([audio], language=[lang])
            feats = proc.feature_extractor(
                [audio],
                sampling_rate=16000,
                padding=True,
                truncation=False,
                return_attention_mask=True,
                return_tensors="pt",
            )
            assert torch.equal(feats["input_features"], inputs["input_features"]), "features differ"
            ids = inputs["input_ids"][0].tolist()
            n_audio = sum(1 for t in ids if t == model.config.audio_token_id)
            inputs = inputs.to(args.device, dtype)
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            new = gen[0, len(ids) :].tolist()
            raw = proc.tokenizer.decode(new, skip_special_tokens=False)
            for s in ("<|im_end|>", "<|endoftext|>"):
                raw = raw.replace(s, "")
            from .asr_names import NAMES

            text = proc.parse_output(f"language {NAMES[lang]}<asr_text>" + raw)["transcription"]
            cid = f"{lang}{j:02d}"
            rec = {
                **c,
                "id": cid,
                "seconds": len(audio) / 16000,
                "prompt_ids": ids,
                "n_audio": n_audio,
                "gen_ids": new,
                "hyp": text,
                "ms": round((time.time() - t0) * 1000),
            }
            if j < args.dump:
                mel = inputs["input_features"][0].float().cpu().numpy()
                (out / f"{cid}.mel.f32").write_bytes(np.ascontiguousarray(mel, dtype="<f4").tobytes())
                mask = inputs["input_features_mask"]
                with torch.inference_mode():
                    enc = model.model.get_audio_features(inputs["input_features"], mask, return_dict=True)
                e = enc.pooler_output.float().cpu().numpy()
                (out / f"{cid}.enc.f32").write_bytes(np.ascontiguousarray(e, dtype="<f4").tobytes())
                rec["mel_shape"] = list(mel.shape)
                rec["mel_frames"] = int(mask.sum())
                rec["enc_shape"] = list(e.shape)
            res.append(rec)
            print(f"{cid} {rec['ms']} ms {text[:80]}", flush=True)
    (out / "refs.json").write_text(
        json.dumps(
            {"model": str(src), "dtype": args.dtype, "device": args.device, "missing": missing, "clips": res},
            ensure_ascii=False,
            indent=0,
        )
        + "\n"
    )
    for lang in langs:
        rows = [r for r in res if r["lang"] == lang]
        if rows:
            w, c = wer_cer([r["ref"] for r in rows], [r["hyp"] for r in rows])
            print(f"{lang}: n={len(rows)} WER {100 * w:.1f} CER {100 * c:.1f}")
    if missing:
        print("missing languages (no FLEURS clips):", ",".join(missing))


def score(args: argparse.Namespace) -> None:
    ref = json.loads(args.ref.read_text())
    by_file = {r["file"]: r for r in ref["clips"]}
    langs = list(dict.fromkeys(r["lang"] for r in ref["clips"]))
    table: dict[str, dict] = {}
    cols = ["HF " + ref["dtype"]] + [p.stem for p in args.hyps]
    for lang in langs:
        rows = [r for r in ref["clips"] if r["lang"] == lang]
        w, c = wer_cer([r["ref"] for r in rows], [r["hyp"] for r in rows])
        table.setdefault(lang, {})[cols[0]] = (w, c, len(rows), len(rows))
    for p, col in zip(args.hyps, cols[1:], strict=True):
        hyps = json.loads(p.read_text())
        hyps = hyps["clips"] if isinstance(hyps, dict) else hyps
        for lang in langs:
            hs = [h for h in hyps if h["lang"] == lang and h["file"] in by_file]
            if not hs:
                continue
            refs = [by_file[h["file"]]["ref"] for h in hs]
            w, c = wer_cer(refs, [h["text"] for h in hs])
            same = sum(norm(h["text"]) == norm(by_file[h["file"]]["hyp"]) for h in hs)
            table[lang][col] = (w, c, len(hs), same)
    print("| lang | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for lang in langs:
        cells = []
        for col in cols:
            v = table[lang].get(col)
            cells.append("-" if v is None else f"{100 * v[0]:.1f} / {100 * v[1]:.1f} ({v[3]}/{v[2]} = HF)")
        print(f"| {lang} | " + " | ".join(cells) + " |")
    means = []
    for col in cols:
        ws = [table[lang][col][0] for lang in langs if col in table[lang]]
        means.append(f"{100 * sum(ws) / len(ws):.1f}" if ws else "-")
    print("| mean WER | " + " | ".join(means) + " |")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    from .hf import DEFAULT_REPO

    r = sub.add_parser("asr-ref", help="HF Qwen3-ASR transcripts + tensors of FLEURS clips (references)")
    r.add_argument("--model", default=DEFAULT_REPO)
    r.add_argument("--fleurs", type=Path, default=FLEURS)
    r.add_argument("--langs", default="en,es,fr,de,pt,it,ro,pl")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--dump", type=int, default=2)
    r.add_argument("--dtype", choices=["f32", "bf16"], default="f32")
    r.add_argument("--device", default="cuda")
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("asr-wer", help="WER/CER of hypothesis files against asr-ref's refs.json")
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("hyps", type=Path, nargs="*")


COMMANDS = {"asr-ref": make_ref, "asr-wer": score}

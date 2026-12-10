# lmk-tiny — online knowledge distillation of tiny per-language Qwen3 keyboard LMs

Distills `Qwen/Qwen3-ASR-0.6B-hf` (text decoder only, bf16) into tiny per-language Qwen3 decoders
(`~4M`, `~10M`, `~20M` params) operating over a per-language restricted subset `V` of Qwen's own
BPE vocabulary plus one `OTHER` row, so distillation is exact at the token level and `lmk-model`
can run the exported models directly with a vocab remap.

## Architecture & kernel alignment

All presets follow standard HF Qwen3 (`RMSNorm`, rotate-half `RoPE` $\theta=10^6$, GQA, `QK-norm`,
SwiGLU, tied `embed_tokens`/`lm_head`) with `hidden_size`, `intermediate_size`, and `head_dim`
multiples of 32 and `vocab_size` a multiple of 8 (`lmk-kernels` alignment):

| preset | d_model | layers | Q / KV heads | head_dim | FFN | body params | total @ V=12,288 | total @ V=16,384 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `4m` | 192 | 6 | 3 / 1 | 64 | 512 | 2.36M | 4.72M | 5.51M |
| `10m` | 256 | 8 | 4 / 2 | 64 | 768 | 6.30M | 9.44M | 10.49M |
| `20m` | 384 | 10 | 6 / 2 | 64 | 1024 | 15.74M | 20.46M | 22.03M |

## Commands

```sh
cd tools/train-tiny && uv sync
uv run pytest                                                    # unit + lmkconv parity tests
uv run tiny-prep --langs en,ro,es --threads 4                    # pre-tokenize build/ng-src -> build/data/
uv run tiny-vocab --langs en,ro,es --sizes 8192,12288,16384      # build vocab maps + coverage tables
uv run tiny-train --lang en --sizes 4m,10m,20m --vocab-size 16384 --tokens 300000000 --batch-size 64 --compile-teacher
uv run tiny-verify build/td-models/tiny-en-10m
uv run tiny-batch-eval --models tiny-en-4m,tiny-en-10m,tiny-en-20m --quant-models tiny-en-4m,tiny-en-10m,tiny-en-20m --update-train-json
uv run tiny-tables
```

## Contract handoff layout (`build/td-models/tiny-<lang>-<size>/`)

Written atomically (staged to `.tmp-<name>/` then renamed):
- `config.json`: top-level standard HF Qwen3 config (`eos_token_id` mapped to the student row of Qwen `151643`).
- `model.safetensors`: `f32` HF Qwen3 tensors (`model.*`, tied embeddings).
- `vocab_map.json`: `qwen_ids` (length `vocab_size`, `-1` at `other = vocab_size - 1`), `other`, `eos_student_id`, `lang`, `coverage`.
- `train.json`: data mix, sources/licences, hyperparams, loss curves, throughput/VRAM, held-out & simulated-quantisation metrics.

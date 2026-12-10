# `lmk` Core (Rust)

On-device Rust workspace powering the keyboard's prediction, autocorrect, glide typing, emoji search, and streaming Qwen3-ASR dictation engine, built natively for host tests and `aarch64-linux-android` via UniFFI (`../RUST.md` documents the workspace engineering and style rules).

## Workspace Crates

| Crate | Role | Details |
| --- | --- | --- |
| `lmk-num` | Zero-dependency numeric conversion traits (`LossyFrom`, `SaturatingFrom`) | [README](crates/lmk-num/README.md) |
| `lmk-kernels` | Quantized `LMQ4` / `Q8Rows` matmul (`aarch64` NEON + dotprod and portable scalar) and elementwise ops | [README](crates/lmk-kernels/README.md) |
| `lmk-core` | Pure keyboard logic: word segmentation, spatial tap DP, `<lang>.tsv.gz` lexicons, autocorrect gates, `Params` | [README](crates/lmk-core/README.md) |
| `lmk-model` | LMKM binary reader, byte-level BPE tokenizer, `VocabMap`, Qwen3 decoder + beam KV cache, Qwen3-ASR audio encoder | [README](crates/lmk-model/README.md) |
| `lmk-search` | Typed prediction, fused first-token search, beam search, glide rescoring, and emoji search over `LanguageModel` | [README](crates/lmk-search/README.md) |
| `lmk-ime` | Event-driven `ImeSession`, `lmk-engine` worker thread, Touch Model v2, dictation pipeline, and UniFFI bindings (`cdylib`) | [README](crates/lmk-ime/README.md) |

## Commands

Run from `core/`:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --lib -- -D warnings
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p lmk-search --features devtools --all-targets -- -D warnings
cargo clippy -p lmk-ime --features testing --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo nextest run --workspace
```

### Android Native Build & Benchmarks

```sh
../android/scripts/build-native.sh          # arm64-v8a release .so -> android/app/src/main/jniLibs/arm64-v8a/
cargo run --release -p lmk-ime --features testing --example ime_bench -- --tiny-root ../models
cargo run --release -p lmk-ime --features testing --example stdio_ime
```

### Prerequisites

- Rust 1.100.1+ (edition 2024) with target `aarch64-linux-android`
- `cargo-nextest` for workspace tests
- `cargo-ndk` + Android NDK (API 33+) when building `arm64-v8a` libraries for Android

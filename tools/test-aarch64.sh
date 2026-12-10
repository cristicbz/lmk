#!/usr/bin/env bash
# Runs the lmk-kernels tests for aarch64 (NEON + dotprod backend) under qemu user mode.
# Needs: `rustup target add aarch64-unknown-linux-musl`, zig (linker) and qemu-aarch64
# (QEMU=/path/to/qemu-aarch64; e.g. `apt-get download qemu-user && dpkg-deb -x ...`).
# `-cpu max` emulates FEAT_DotProd. Emulation checks correctness only, not speed.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR/core"
QEMU="${QEMU:-qemu-aarch64}"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER="$ROOT_DIR/tools/zig-cc-aarch64-musl.sh"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER="$QEMU -cpu max"
# zig links its own musl crt/libc/libunwind
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C link-self-contained=no"
cargo test -p lmk-kernels --target aarch64-unknown-linux-musl --target-dir target/aarch64 "$@"
# lmk-model: unit tests (incl. the NEON attention and lane exp against the scalar reference),
# tokenizer parity, the residual-matrix and step_multi tests (synthetic model) and (when
# models/qwen3-asr-0.6b exists) the beam decode == prefill and step_multi bit tests on the NEON kernels (slow
# under emulation: a few minutes)
LMK_MODEL_DIR="${LMK_MODEL_DIR:-$ROOT_DIR/models/qwen3-asr-0.6b}" \
  cargo test -p lmk-model --target aarch64-unknown-linux-musl --target-dir target/aarch64 \
  --lib --test tokenizer --test model --test synth_model "$@" -- --test-threads 1 decode_equals_prefill step_topk \
  match_hf pretokenizer json f16 phases residual loading_checks attention_matches lane_exp multi

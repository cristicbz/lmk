#!/usr/bin/env bash
# Linker shim for aarch64-unknown-linux-musl test binaries (no NDK / cross gcc needed).
# zig's lld front-end rejects the cortex-a53 erratum flag rustc passes for this target.
args=()
for a in "$@"; do
  case "$a" in
    *fix-cortex-a53-843419*) ;;
    *) args+=("$a") ;;
  esac
done
exec zig cc -target aarch64-linux-musl "${args[@]}"

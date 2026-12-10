#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANDROID_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ANDROID_DIR}/.." && pwd)"

export ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-${HOME}/Android/Sdk}}"
if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
  if [[ -d "${ANDROID_HOME}/ndk/28.2.13676358" ]]; then
    export ANDROID_NDK_HOME="${ANDROID_HOME}/ndk/28.2.13676358"
  else
    latest_ndk="$(ls -1 "${ANDROID_HOME}/ndk" 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${latest_ndk}" ]]; then
      export ANDROID_NDK_HOME="${ANDROID_HOME}/ndk/${latest_ndk}"
    fi
  fi
fi

if [[ -z "${ANDROID_NDK_HOME:-}" || ! -d "${ANDROID_NDK_HOME}" ]]; then
  echo "error: Android NDK not found; set ANDROID_NDK_HOME or install under ${ANDROID_HOME}/ndk" >&2
  exit 1
fi

JNI_OUT="${ANDROID_DIR}/app/src/main/jniLibs"
mkdir -p "${JNI_OUT}"

# Remap local contributor paths out of DWARF line tables and panic locations.
# rustc gives precedence to later --remap-path-prefix flags, so list general prefixes first.
CARGO_HOME_DIR="${CARGO_HOME:-${HOME}/.cargo}"
RUSTUP_HOME_DIR="${RUSTUP_HOME:-${HOME}/.rustup}"
SYSROOT_DIR="$(rustc --print sysroot)"
SEP=$'\x1f'
ENCODED_FLAGS=()
if [[ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]]; then
  ENCODED_FLAGS+=("${CARGO_ENCODED_RUSTFLAGS}")
elif [[ -n "${RUSTFLAGS:-}" ]]; then
  # Split whitespace-separated RUSTFLAGS into CARGO_ENCODED_RUSTFLAGS elements.
  read -r -a _rf <<< "${RUSTFLAGS}"
  ENCODED_FLAGS+=("${_rf[@]}")
fi
[[ -n "${HOME:-}" ]] && ENCODED_FLAGS+=("--remap-path-prefix=${HOME}=~")
[[ -n "${RUSTUP_HOME_DIR}" ]] && ENCODED_FLAGS+=("--remap-path-prefix=${RUSTUP_HOME_DIR}=/rustup")
[[ -n "${SYSROOT_DIR}" ]] && ENCODED_FLAGS+=("--remap-path-prefix=${SYSROOT_DIR}=/rustc")
[[ -n "${CARGO_HOME_DIR}" ]] && ENCODED_FLAGS+=("--remap-path-prefix=${CARGO_HOME_DIR}=/cargo")
ENCODED_FLAGS+=("--remap-path-prefix=${REPO_ROOT}=.")
CARGO_ENCODED_RUSTFLAGS="$(IFS="${SEP}"; echo "${ENCODED_FLAGS[*]}")"
export CARGO_ENCODED_RUSTFLAGS
unset RUSTFLAGS

echo "Building lmk-ime (arm64-v8a, API 33+) -> ${JNI_OUT}"
cd "${REPO_ROOT}/core"
cargo ndk \
  -t arm64-v8a \
  -P 33 \
  -o "${JNI_OUT}" \
  build --release -p lmk-ime

ls -lh "${JNI_OUT}/arm64-v8a/liblmk_ime.so"

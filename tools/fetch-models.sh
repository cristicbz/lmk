#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TAG="${LMK_MODELS_TAG:-models-v1}"
REPO="${LMK_MODELS_REPO:-cristicbz/lmk}"
CACHE_BASE="${LMK_MODELS_CACHE_DIR:-${XDG_CACHE_HOME:-${HOME}/.cache}/lmk/models}"
DEST="${REPO_ROOT}"
SCOPE="all"
FORCE=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [all|tiny|asr] [options]
  all | tiny | asr     Which model set to ensure in <dest>/models (default: all)
  --force              Re-download and re-extract even if models and cache exist
  --dest <repo_root>   Destination root containing models/ (default: ${REPO_ROOT})
  --cache-dir <dir>    Archive cache base directory (default: ${CACHE_BASE})
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    all|tiny|asr)
      SCOPE="$1"
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --dest)
      [[ $# -ge 2 ]] || { echo "Error: --dest requires a path" >&2; exit 1; }
      DEST="$2"
      shift 2
      ;;
    --cache-dir)
      [[ $# -ge 2 ]] || { echo "Error: --cache-dir requires a path" >&2; exit 1; }
      CACHE_BASE="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

CACHE_DIR="${CACHE_BASE}/${TAG}"
ACTIVE_TMP=""
cleanup() {
  if [[ -n "${ACTIVE_TMP}" && -d "${ACTIVE_TMP}" ]]; then
    rm -rf "${ACTIVE_TMP}"
  fi
}
trap cleanup EXIT

tiny_present() {
  [[ -f "${DEST}/models/test-audio/en_sample.wav" ]] || return 1
  local lang f
  for lang in de en es fr it pt ro; do
    for f in manifest.json model.lmq4 tokenizer.bin vocab_map.json; do
      [[ -f "${DEST}/models/tiny-${lang}-10m/${f}" ]] || return 1
    done
  done
}

asr_present() {
  local f
  for f in manifest.json model.lmq4 audio.lmq4 tokenizer.bin; do
    [[ -f "${DEST}/models/qwen3-asr-0.6b/${f}" ]] || return 1
  done
}

scope_present() {
  case "$1" in
    tiny) tiny_present ;;
    asr)  asr_present ;;
    *)    return 1 ;;
  esac
}

download_release_file() {
  local name="$1"
  local out_dir="$2"
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    gh release download "${TAG}" -R "${REPO}" -p "${name}" -D "${out_dir}" --clobber
  else
    curl -fL "https://github.com/${REPO}/releases/download/${TAG}/${name}" -o "${out_dir}/${name}"
  fi
}

ensure_sums() {
  if [[ "${FORCE}" -eq 0 && -f "${CACHE_DIR}/SHA256SUMS.txt" ]]; then
    return 0
  fi
  mkdir -p "${CACHE_DIR}"
  ACTIVE_TMP="$(mktemp -d "${CACHE_DIR}/.dl.XXXXXX")"
  echo "Fetching ${TAG} SHA256SUMS.txt..."
  download_release_file "SHA256SUMS.txt" "${ACTIVE_TMP}"
  mv -f "${ACTIVE_TMP}/SHA256SUMS.txt" "${CACHE_DIR}/SHA256SUMS.txt"
  rm -rf "${ACTIVE_TMP}"
  ACTIVE_TMP=""
}

verify_sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c -
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c -
  else
    echo "Error: neither sha256sum nor shasum found" >&2
    return 1
  fi
}

verify_cached_archive() {
  local asset="$1"
  local expected_line="$2"
  (cd "${CACHE_DIR}" && printf '%s\n' "${expected_line}" | verify_sha256_stdin >/dev/null 2>&1)
}

fetch_and_extract() {
  local asset="$1"
  local label="$2"
  if [[ "${FORCE}" -eq 0 ]] && scope_present "${label}"; then
    echo "models: ${label} already present in ${DEST}/models"
    return 0
  fi

  ensure_sums
  local expected_line
  expected_line="$(awk -v f="${asset}" '$2 == f { print }' "${CACHE_DIR}/SHA256SUMS.txt")"
  if [[ -z "${expected_line}" ]]; then
    echo "Error: SHA256SUMS.txt has no checksum entry for '${asset}'" >&2
    exit 1
  fi

  local need_download=0
  if [[ "${FORCE}" -eq 1 || ! -f "${CACHE_DIR}/${asset}" ]]; then
    need_download=1
  elif verify_cached_archive "${asset}" "${expected_line}"; then
    echo "Using cached ${CACHE_DIR}/${asset}"
  else
    echo "Cached ${CACHE_DIR}/${asset} failed SHA-256 verification; re-downloading."
    need_download=1
  fi

  if [[ "${need_download}" -eq 1 ]]; then
    mkdir -p "${CACHE_DIR}"
    ACTIVE_TMP="$(mktemp -d "${CACHE_DIR}/.dl.XXXXXX")"
    echo "Downloading ${asset} from ${REPO} (${TAG})..."
    download_release_file "${asset}" "${ACTIVE_TMP}"
    (cd "${ACTIVE_TMP}" && printf '%s\n' "${expected_line}" | verify_sha256_stdin)
    mv -f "${ACTIVE_TMP}/${asset}" "${CACHE_DIR}/${asset}"
    rm -rf "${ACTIVE_TMP}"
    ACTIVE_TMP=""
  fi

  mkdir -p "${DEST}"
  echo "Extracting ${asset} into ${DEST}..."
  zstd -dc "${CACHE_DIR}/${asset}" | tar -xf - -C "${DEST}"
}

case "${SCOPE}" in
  all)
    fetch_and_extract "tiny-models.tar.zst" "tiny"
    fetch_and_extract "qwen3-asr-0.6b.tar.zst" "asr"
    ;;
  tiny)
    fetch_and_extract "tiny-models.tar.zst" "tiny"
    ;;
  asr)
    fetch_and_extract "qwen3-asr-0.6b.tar.zst" "asr"
    ;;
esac

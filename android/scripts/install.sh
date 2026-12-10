#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANDROID_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ANDROID_DIR}/.." && pwd)"
FETCH_MODELS="${REPO_ROOT}/tools/fetch-models.sh"

if [[ -z "${JAVA_HOME:-}" && -d "${HOME}/.local/jdk/jdk-21" ]]; then
  export JAVA_HOME="${HOME}/.local/jdk/jdk-21"
fi
export ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-${HOME}/Android/Sdk}}"
ADB="${ADB:-${ANDROID_HOME}/platform-tools/adb}"
if [[ ! -x "${ADB}" ]]; then
  ADB="$(command -v adb || true)"
fi

PKG="dev.lmk.ime"
IME_ID="${PKG}/.service.LmkInputMethodService"
BUILD_APK=0
RELEASE=0
AUTO_FETCH=1
PUSH_TINY=0
PUSH_TINY_ROOT=""
PUSH_MODEL=0
PUSH_MODEL_DIR=""
MODEL_ID="qwen3-asr-0.6b"
APK_PATH=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]
  --build                   Build APK with ./gradlew before installing
  --release                 Use release APK instead of debug APK
  --apk <path>              Install a specific APK file
  --push-tiny [models_dir]  Push all tiny-<lang>-10m packages under [models_dir]
                            (default: repo models/), plus each language's lexicon and
                            emoji keywords from shared/, to app external storage
  --push-model [dir]        Push a single model directory (default: repo models/<model-id>/)
                            to app external storage (no root required on GrapheneOS / Pixel)
  --push-all                Push both all tiny-<lang>-10m packages and qwen3-asr-0.6b
  --model-id <id>           Model subdirectory name for --push-model (default: qwen3-asr-0.6b)
  --no-fetch                Do not auto-download missing repo models from GitHub Releases
  -h, --help                Show this help

By default, missing repo models needed for building (--build) or pushing
(--push-tiny / --push-model / --push-all) are fetched via tools/fetch-models.sh
with local archive caching under \${XDG_CACHE_HOME:-~/.cache}/lmk/models.
EOF
}

canon_path() {
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$1"
  else
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build) BUILD_APK=1; shift ;;
    --release) RELEASE=1; shift ;;
    --apk) APK_PATH="$2"; shift 2 ;;
    --push-tiny)
      PUSH_TINY=1
      if [[ $# -ge 2 && "$2" != -* ]]; then
        PUSH_TINY_ROOT="$2"
        shift 2
      else
        shift
      fi
      ;;
    --push-model)
      PUSH_MODEL=1
      if [[ $# -ge 2 && "$2" != -* ]]; then
        PUSH_MODEL_DIR="$2"
        shift 2
      else
        shift
      fi
      ;;
    --push-all)
      PUSH_TINY=1
      PUSH_MODEL=1
      shift
      ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --no-fetch) AUTO_FETCH=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ "${PUSH_TINY}" -eq 1 && -z "${PUSH_TINY_ROOT}" ]]; then
  PUSH_TINY_ROOT="${REPO_ROOT}/models"
fi
if [[ "${PUSH_MODEL}" -eq 1 && -z "${PUSH_MODEL_DIR}" ]]; then
  PUSH_MODEL_DIR="${REPO_ROOT}/models/${MODEL_ID}"
fi

if [[ -z "${ADB}" || ! -x "${ADB}" ]]; then
  echo "Error: adb not found. Set ANDROID_HOME or install platform-tools." >&2
  exit 1
fi

if [[ -z "${APK_PATH}" ]]; then
  if [[ "${RELEASE}" -eq 1 ]]; then
    APK_PATH="${ANDROID_DIR}/app/build/outputs/apk/release/app-release.apk"
  else
    APK_PATH="${ANDROID_DIR}/app/build/outputs/apk/debug/app-debug.apk"
  fi
fi

if [[ "${AUTO_FETCH}" -eq 1 ]]; then
  NEED_TINY=0
  NEED_ASR=0
  if [[ "${BUILD_APK}" -eq 1 || ! -f "${APK_PATH}" ]]; then
    NEED_TINY=1
  fi
  if [[ "${PUSH_TINY}" -eq 1 && "$(canon_path "${PUSH_TINY_ROOT}")" == "$(canon_path "${REPO_ROOT}/models")" ]]; then
    NEED_TINY=1
  fi
  if [[ "${PUSH_MODEL}" -eq 1 && "$(canon_path "${PUSH_MODEL_DIR}")" == "$(canon_path "${REPO_ROOT}/models/qwen3-asr-0.6b")" ]]; then
    NEED_ASR=1
  fi
  if [[ "${NEED_TINY}" -eq 1 && "${NEED_ASR}" -eq 1 ]]; then
    "${FETCH_MODELS}" all
  elif [[ "${NEED_TINY}" -eq 1 ]]; then
    "${FETCH_MODELS}" tiny
  elif [[ "${NEED_ASR}" -eq 1 ]]; then
    "${FETCH_MODELS}" asr
  fi
fi

if [[ "${BUILD_APK}" -eq 1 ]]; then
  "${SCRIPT_DIR}/build-native.sh"
  TASK="assembleDebug"
  [[ "${RELEASE}" -eq 1 ]] && TASK="assembleRelease"
  echo "Building ${TASK}..."
  (cd "${ANDROID_DIR}" && ./gradlew "${TASK}")
fi

if [[ ! -f "${APK_PATH}" ]]; then
  echo "APK not found at ${APK_PATH}. Building debug APK..."
  "${SCRIPT_DIR}/build-native.sh"
  (cd "${ANDROID_DIR}" && ./gradlew assembleDebug)
  APK_PATH="${ANDROID_DIR}/app/build/outputs/apk/debug/app-debug.apk"
fi

echo "Installing ${APK_PATH}..."
"${ADB}" install -r "${APK_PATH}"

echo "Enabling and selecting ${IME_ID}..."
# right after an install the system may not have registered the new IME yet: wait for it
for _ in $(seq 1 30); do
  "${ADB}" shell ime list -a -s | tr -d '\r' | grep -qx "${IME_ID}" && break
  sleep 1
done
"${ADB}" shell ime enable "${IME_ID}"
"${ADB}" shell ime set "${IME_ID}"

if [[ -n "${PUSH_TINY_ROOT}" ]]; then
  if [[ ! -d "${PUSH_TINY_ROOT}" ]]; then
    echo "Error: tiny models directory not found: ${PUSH_TINY_ROOT}" >&2
    exit 1
  fi
  found_any=0
  for tdir in "${PUSH_TINY_ROOT}"/tiny-*-10m; do
    if [[ -d "${tdir}" && -f "${tdir}/model.lmq4" ]]; then
      found_any=1
      tid="$(basename "${tdir}")"
      DEST="/sdcard/Android/data/${PKG}/files/models/${tid}"
      echo "Pushing tiny model ${tid} -> ${DEST}"
      "${ADB}" shell mkdir -p "${DEST}"
      for f in model.lmq4 tokenizer.bin vocab_map.json manifest.json; do
        if [[ -f "${tdir}/${f}" ]]; then
          "${ADB}" push "${tdir}/${f}" "${DEST}/${f}"
        fi
      done
      # the language's lexicon and emoji keywords: the app imports them from files/{lexicon,
      # emoji_keywords} (adb cannot write the app's internal storage on a release build)
      lang="${tid#tiny-}"; lang="${lang%%-*}"
      FILES="/sdcard/Android/data/${PKG}/files"
      LEX="${ANDROID_DIR}/../shared/lexicon/${lang}.tsv.gz"
      EMO="${ANDROID_DIR}/../shared/emoji/keywords/${lang}.json"
      if [[ -f "${LEX}" ]]; then
        "${ADB}" shell mkdir -p "${FILES}/lexicon"
        "${ADB}" push "${LEX}" "${FILES}/lexicon/${lang}.tsv.gz"
      fi
      if [[ -f "${EMO}" ]]; then
        "${ADB}" shell mkdir -p "${FILES}/emoji_keywords"
        "${ADB}" push "${EMO}" "${FILES}/emoji_keywords/${lang}.json"
      fi
    fi
  done
  if [[ "${found_any}" -eq 0 ]]; then
    echo "Warning: no tiny-*-10m packages found in ${PUSH_TINY_ROOT}" >&2
  fi
fi

if [[ -n "${PUSH_MODEL_DIR}" ]]; then
  if [[ ! -d "${PUSH_MODEL_DIR}" ]]; then
    echo "Error: model directory not found: ${PUSH_MODEL_DIR}" >&2
    exit 1
  fi
  DEST="/sdcard/Android/data/${PKG}/files/models/${MODEL_ID}"
  echo "Pushing model files from ${PUSH_MODEL_DIR} -> ${DEST}"
  "${ADB}" shell mkdir -p "${DEST}/keep"
  for f in manifest.json model.lmq4 tokenizer.bin vocab_map.json audio.lmq4; do
    if [[ -f "${PUSH_MODEL_DIR}/${f}" ]]; then
      echo "  pushing ${f}..."
      "${ADB}" push "${PUSH_MODEL_DIR}/${f}" "${DEST}/${f}"
    fi
  done
  if [[ -d "${PUSH_MODEL_DIR}/keep" ]]; then
    echo "  pushing keep/..."
    for kf in "${PUSH_MODEL_DIR}/keep/"*.bin; do
      if [[ -f "${kf}" ]]; then
        "${ADB}" push "${kf}" "${DEST}/keep/$(basename "${kf}")"
      fi
    done
  fi
  echo "Model pushed to ${DEST} (automatically detected by lmk IME)."
fi

if [[ -n "${PUSH_TINY_ROOT}" || -n "${PUSH_MODEL_DIR}" ]]; then
  # directories adb creates under Android/data/<pkg> belong to the shell user (mode drwxrws---),
  # so the app itself could not read them: open them up (the files adb pushes are rw for all)
  FILES="/sdcard/Android/data/${PKG}/files"
  "${ADB}" shell "for d in ${FILES}/models ${FILES}/lexicon ${FILES}/emoji_keywords; do [ -d \$d ] && chmod -R a+rwX \$d; done; true"
fi
echo "Done! Launch lmk Settings to verify status and test typing."

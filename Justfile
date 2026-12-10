set shell := ["bash", "-euo", "pipefail", "-c"]

_android_env := '''
if [[ -z "${JAVA_HOME:-}" && -d "${HOME}/.local/jdk/jdk-21" ]]; then
  export JAVA_HOME="${HOME}/.local/jdk/jdk-21"
fi
export ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-${HOME}/Android/Sdk}}"
if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
  if [[ -d "${ANDROID_HOME}/ndk/28.2.13676358" ]]; then
    export ANDROID_NDK_HOME="${ANDROID_HOME}/ndk/28.2.13676358"
  else
    latest_ndk="$(ls -1 "${ANDROID_HOME}/ndk" 2>/dev/null | sort -V | tail -n 1 || true)"
    [[ -n "${latest_ndk}" ]] && export ANDROID_NDK_HOME="${ANDROID_HOME}/ndk/${latest_ndk}"
  fi
fi
'''

# Show available recipes.
default:
    @just --list

# Enforce cross-repo source hygiene and documentation rules.
policy:
    python3 tools/check_source_policy.py

# Check Rust workspace formatting.
rust-fmt:
    cargo fmt --manifest-path core/Cargo.toml --all -- --check

# Run Rust clippy (-D warnings) and rustdoc across the workspace.
rust-lint:
    cargo clippy --manifest-path core/Cargo.toml --workspace --lib -- -D warnings
    cargo clippy --manifest-path core/Cargo.toml --workspace --all-targets -- -D warnings
    cargo clippy --manifest-path core/Cargo.toml -p lmk-search --features devtools --all-targets -- -D warnings
    cargo clippy --manifest-path core/Cargo.toml -p lmk-ime --features testing --all-targets -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --manifest-path core/Cargo.toml --workspace --no-deps

# Run Android aarch64 NDK clippy checks across core crates.
rust-ndk-lint:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_android_env}}
    cd core
    cargo ndk -t arm64-v8a -P 33 clippy -p lmk-kernels -p lmk-model -p lmk-search --all-targets -- -D warnings
    cargo ndk -t arm64-v8a -P 33 clippy -p lmk-ime -- -D warnings

# Run all Rust workspace tests via cargo-nextest.
rust-test:
    cargo nextest run --manifest-path core/Cargo.toml --workspace --show-progress none --status-level fail --final-status-level fail

# Cross-compile arm64-v8a release liblmk_ime.so into android jniLibs.
android-native:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_android_env}}
    ./android/scripts/build-native.sh

# Build host release liblmk_ime for Android JVM UniFFI/JNA unit tests.
android-host-native:
    cargo build --manifest-path core/Cargo.toml --release -p lmk-ime

# Run Android JVM unit tests (with UniFFI binding generation and host JNA bridge).
android-test: android-native android-host-native
    #!/usr/bin/env bash
    set -euo pipefail
    {{_android_env}}
    cd android && ./gradlew testDebugUnitTest --console=plain

# Run strict Android Lint checks (warningsAsErrors).
android-lint: android-native
    #!/usr/bin/env bash
    set -euo pipefail
    {{_android_env}}
    cd android && ./gradlew lintDebug --console=plain

# Assemble Android debug APK.
android-debug: android-native
    #!/usr/bin/env bash
    set -euo pipefail
    {{_android_env}}
    cd android && ./gradlew assembleDebug --console=plain

# Assemble R8-minified Android release APK.
android-release: android-native
    #!/usr/bin/env bash
    set -euo pipefail
    {{_android_env}}
    cd android && ./gradlew assembleRelease --console=plain

# Install APK (and optional models) on device via adb.
android-install *args:
    #!/usr/bin/env bash
    set -euo pipefail
    {{_android_env}}
    ./android/scripts/install.sh {{args}}

# Download quantized model archives from GitHub Releases into models/ (cached; args: [all|tiny|asr] [--force]).
fetch-models *args:
    ./tools/fetch-models.sh {{args}}

# Run eval harness Python unit tests.
eval-test:
    cd eval && uv run pytest

# Run Python tooling, model converter, and tiny distillation unit tests.
tools-test:
    python3 -m unittest discover -s tools -p 'test_*.py'
    cd tools/lmkconv && uv run pytest
    cd tools/train-tiny && uv run pytest

# Run fast pre-commit checks across policy, Rust, Android, eval, and tooling.
check: policy rust-fmt rust-lint rust-ndk-lint android-lint android-test eval-test tools-test

# Run all fast checks plus the full Rust nextest workspace suite.
check-all: check rust-test

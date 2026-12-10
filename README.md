# lmk — On-Device Neural Predictive Keyboard for Android

An offline, privacy-first predictive Android keyboard (IME) built in **Rust** + **Jetpack Compose (Material 3)** for Android 13+ / GrapheneOS (`arm64-v8a`), running quantized per-language student models and optional on-device **Qwen3-ASR-0.6B** voice dictation with zero telemetry and zero cloud backup.

```
┌────────────────── android/ (Kotlin + Compose) ───────────────────┐
│  LmkInputMethodService · InputConnectionApplier · AudioCapture   │
│  KeyboardView · SuggestionStrip · EmojiPanel · DictationBar      │
└─────────────────────────┬──────────────────────▲─────────────────┘
                          │  typed UniFFI FFI    │  ImeEvent stream
                          ▼  (dev.lmk.ime.core)  │
┌─────────────────────────┴──────────────────────┴─────────────────┐
│                     core/ (Rust workspace)                       │
│  lmk-ime     session state, Touch Model v2, worker & UniFFI API  │
│  lmk-search  fused first-token search, glide ranker, emoji search│
│  lmk-core    text segmentation, spatial tap DP, lexicon gates    │
│  lmk-model   LMKM/LMQ4 reader, BPE, Qwen3 decoder & ASR encoder  │
│  lmk-kernels aarch64 NEON + dotprod & portable scalar kernels    │
│  lmk-num     explicit lossy and saturating numeric traits        │
└─────────────────────────┬──────────────────────▲─────────────────┘
                          │                      │
                          ▼                      │
        shared/ (layout, languages, lexicons, emoji) + models/
```

## Capabilities

- **Multi-language neural prediction**: Per-language `tiny-<lang>-10m` distilled Qwen3 decoders with lexicon-backed language detection and hysteresis routing, plus support for the optional full `qwen3-asr-0.6b` package.
- **Spatial Touch Model v2 & Autocorrect**: Key-press bivariate Gaussian distributions, space-bar MERGE/SPLIT typo recovery, accent-preserving rules, single-tap restore on backspace, and three-slot suggestion strips.
- **Glide Typing**: On-device geometric path decoding over per-language glide lexicons (`< 1 ms`), refined asynchronously by LM candidate rescoring.
- **Emoji Grid & Search**: Sloppy-tap keyword search fused with LM context suggestions and per-emoji skin-tone memory.
- **On-Device Dictation**: 16 kHz / 48 kHz `AudioRecord` PCM capture resampled via Blackman-sinc DSP in Rust and decoded locally by the `Qwen3-ASR` audio encoder + decoder (`audio.lmq4`).
- **Privacy by Default**: Offline execution (`allowBackup="false"`, zero cloud/device-transfer rules, no analytics); password and sensitive fields bypass LM inference, KV caching, and autocorrect completely, `TYPE_TEXT_FLAG_NO_SUGGESTIONS` disables automatic corrections unless paired with `TYPE_TEXT_FLAG_AUTO_CORRECT`, and downloads only occur on explicit user action in Settings.

## Repository Layout

| Path | Description | Details |
| --- | --- | --- |
| `core/` | 6-crate Rust inference & IME engine workspace | [core/README.md](core/README.md) |
| `android/` | Kotlin + Jetpack Compose Material 3 IME application | [android/README.md](android/README.md) |
| `shared/` | Keyboard layout geometry (`layout.json`), language metadata, compressed `<lang>.tsv.gz` lexicons, and emoji assets | — |
| `eval/` | Python typing-simulation & glide harness against `stdio_ime` | [eval/README.md](eval/README.md) |
| `tools/` | Lexicon/emoji builders, model converter (`lmkconv`), tiny distillation (`train-tiny`), source policy checker | [tools/train-tiny/README.md](tools/train-tiny/README.md) |
| `RUST.md` | Rust workspace lints, numeric conversion, safety, and visibility conventions | [RUST.md](RUST.md) |
| `KOTLIN.md` | Kotlin & Jetpack Compose style, lifecycle, and Android Lint rules | [KOTLIN.md](KOTLIN.md) |
| `Justfile` | Top-level verification, cross-compilation, APK, and eval task runner | [Justfile](Justfile) |

## Prerequisites & Setup

### Dependencies

| Tool / Runtime | Version / Components | Used For |
| --- | --- | --- |
| Rust (`rustup`) | `1.100.1+` (edition `2024`), `rustfmt`, `clippy`, target `aarch64-linux-android` | Rust core, NDK `.so` build, host library |
| Cargo tools | `just`, `cargo-nextest`, `cargo-ndk` | Task runner, Rust test runner (`just rust-test`), Android `.so` cross-compile |
| JDK | OpenJDK `21` (`JAVA_HOME`) | Gradle (`9.9.3` wrapper, AGP `9.5.3`, Kotlin `2.5.0`) |
| Android SDK & NDK | `platform-tools`, `platforms;android-37.2`, `build-tools;37.0.0`, `ndk;28.2.13676358` | `adb`, Android compilation, `arm64-v8a` NDK build (API 33+) |
| CLI utilities | `zstd`, `gh` (optional; downloads fall back to anonymous `curl`) | `.tar.zst` model extraction, release downloads |
| Python + `uv` | Python `3.12` (`>=3.12,<3.13` for converter/distillation; `>=3.12` for eval) | `eval`, `tools/lmkconv`, `tools/train-tiny`, policy checks |

Host unit tests (`just android-test`) load a host build of `lmk_ime` via JNA (`core/target/release`). Developing Rust and Android on an Apple Silicon Mac (where `cargo build --release -p lmk-ime` builds a Mach-O `arm64` `.dylib`) or `x86_64` / `arm64` Linux host works out of the box alongside cross-compiling Android APKs.

### macOS Setup

1. Install Xcode Command Line Tools and Homebrew packages:

   ```sh
   xcode-select --install
   brew install zstd gh uv python@3.12 openjdk@21
   brew install --cask android-commandlinetools
   sudo ln -sfn "$(brew --prefix openjdk@21)/libexec/openjdk.jdk" /Library/Java/JavaVirtualMachines/openjdk-21.jdk
   ```

2. Add environment variables to `~/.zshrc` (then reload with `source ~/.zshrc`):

   ```sh
   export JAVA_HOME="$(/usr/libexec/java_home -v 21)"
   export ANDROID_HOME="$HOME/Library/Android/sdk"
   export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
   export PATH="$ANDROID_HOME/platform-tools:$HOME/.cargo/bin:$PATH"
   ```

3. Continue with [Rust, Android SDK & First-Time Bootstrap](#rust-android-sdk--first-time-bootstrap).

### Linux Setup

1. Install system dependencies and `uv` (Debian / Ubuntu example; adapt package names for other distros):

   ```sh
   sudo apt-get update
   sudo apt-get install -y build-essential curl git pkg-config unzip zstd openjdk-21-jdk python3 gh
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   > If your distro repositories do not ship `gh`, follow the install instructions at [cli.github.com](https://cli.github.com/).

2. Install the Android SDK command-line tools under `$HOME/Android/Sdk` (unless already installed via Android Studio) by downloading the Linux `commandlinetools-linux-*.zip` archive from [developer.android.com/studio](https://developer.android.com/studio#command-line-tools-only):

   ```sh
   mkdir -p "$HOME/Android/Sdk/cmdline-tools"
   unzip -q ~/Downloads/commandlinetools-linux-*.zip -d "$HOME/Android/Sdk/cmdline-tools"
   mv "$HOME/Android/Sdk/cmdline-tools/cmdline-tools" "$HOME/Android/Sdk/cmdline-tools/latest"
   ```

3. Add environment variables to `~/.bashrc` (or `~/.zshrc`) and reload:

   ```sh
   export JAVA_HOME="/usr/lib/jvm/java-21-openjdk-amd64"  # use *-arm64 on aarch64
   export ANDROID_HOME="$HOME/Android/Sdk"
   export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
   export PATH="$HOME/.local/bin:$ANDROID_HOME/cmdline-tools/latest/bin:$ANDROID_HOME/platform-tools:$HOME/.cargo/bin:$PATH"
   ```

4. Continue with [Rust, Android SDK & First-Time Bootstrap](#rust-android-sdk--first-time-bootstrap).

### Rust, Android SDK & First-Time Bootstrap

Run step by step on both macOS and Linux once `JAVA_HOME`, `ANDROID_HOME`, and `PATH` are active:

1. **Install `rustup`, Rust `1.100.1`, components, Android target, and Cargo tools**:

   ```sh
   # Install rustup (skip if already installed)
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.100.1 --profile minimal
   . "$HOME/.cargo/env"

   # Ensure Rust 1.100.1, components, Android target, and Cargo CLI tools are installed
   rustup toolchain install 1.100.1 --profile minimal
   rustup default 1.100.1
   rustup component add rustfmt clippy
   rustup target add aarch64-linux-android
   cargo install just cargo-nextest cargo-ndk --locked
   ```

2. **Install Android SDK packages and Python 3.12 (for `uv`)**:

   ```sh
   yes | sdkmanager --sdk_root="$ANDROID_HOME" --licenses
   sdkmanager --sdk_root="$ANDROID_HOME" "platform-tools" "platforms;android-37.2" "build-tools;37.0.0" "ndk;28.2.13676358"
   uv python install 3.12
   ```

3. **Clone, fetch models, and verify**:

   ```sh
   git clone https://github.com/cristicbz/lmk.git
   cd lmk
   just fetch-models
   just check
   ```

4. **Optional: install APK and push tiny & ASR models to a USB-debugging Android device**:

   ```sh
   just android-install --build --release --push-all
   ```

## Quickstart

Run from the repository root with [`just`](Justfile):

```sh
just fetch-models    # download quantized models from GitHub Releases into models/
just policy          # verify source hygiene rules
just rust-lint       # workspace fmt-check + clippy (-D warnings) + rustdoc
just rust-test       # full Rust test suite via cargo-nextest
just rust-ndk-lint   # aarch64-linux-android NDK clippy check
just android-native  # build release liblmk_ime.so -> android/app/src/main/jniLibs/arm64-v8a/
just android-test    # JVM unit tests (with UniFFI JNA bridge)
just android-lint    # strict Android Lint checks (warningsAsErrors)
just android-debug   # build debug APK
just eval-test       # eval Python unit tests
just tools-test      # policy, asset builder, lmkconv, and train-tiny tests
just check           # run policy, fmt, clippy, NDK lint, Android lint/tests, eval, and tooling tests
```

The Android native library is not committed: `just android-native` (or
`android/scripts/build-native.sh`) cross-compiles `liblmk_ime.so` into
`android/app/src/main/jniLibs/arm64-v8a/` (ignored by git, with local source paths
remapped via `--remap-path-prefix`); the Android test, lint, APK, and `--build` install
recipes build it automatically (and `just android-test` also builds the host `liblmk_ime`
for JNA). The offline tooling (`tools/build_*.py`, `tools/train-tiny`, `tools/lmkconv`,
`eval`) keeps downloaded corpora and intermediate artefacts under the repository's
gitignored `build/` directory; override with the tool's `--scratch` / environment flags
if you prefer another location.

## Models & downloads

Prebuilt quantized packages live in the
[`models-v1`](https://github.com/cristicbz/lmk/releases/tag/models-v1) GitHub release:

* `tiny-models.tar.zst` and `qwen3-asr-0.6b.tar.zst` — archives extracted into `models/`
  by `just fetch-models` (verified against `SHA256SUMS.txt`).
* Flat per-file assets (`tiny-en-10m__model.lmq4`, `lexicon__en.tsv.gz`,
  `emoji__keywords__en.json`, …) — downloaded directly by the Android app from its
  default **Package Base URL**
  `https://github.com/cristicbz/lmk/releases/download/models-v1` (nested package paths are
  joined with `__`; the URL stays configurable in Settings).

## License

The application and library source code (everything in this repository except the
assets listed below) is dual-licensed under the **Apache License 2.0** or the **MIT
license**, at your option: see [`LICENSE-APACHE`](LICENSE-APACHE) and
[`LICENSE-MIT`](LICENSE-MIT).

The quantized model packages in the `models-v1` release (including the `tiny-*-10m`
student weights and the `qwen3-asr-0.6b` package) are licensed under
**CC BY-SA 4.0**: see [`LICENSE-MODELS`](LICENSE-MODELS).

The word-frequency lexicons (`shared/lexicon/*.tsv.gz`) are **CC BY-SA 4.0**, the emoji
catalog and keyword files are **Unicode License v3**, and the training corpora have
their own upstream licenses; see [`CREDITS.md`](CREDITS.md) and [`NOTICE`](NOTICE) for
attribution. The app's Settings screen has a **Licenses & credits** dialog with the same
texts bundled into the APK.

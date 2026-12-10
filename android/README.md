# `lmk` Android IME (`dev.lmk.ime`)

Jetpack Compose Material 3 Android IME frontend (`minSdk = 33`, `compileSdk = 37.2`, `targetSdk = 37`, `arm64-v8a`, Kotlin 2.5.0, Compose BOM `2026.12.00`) bridged to the native Rust engine (`liblmk_ime.so`) via generated UniFFI bindings (`../KOTLIN.md` documents Kotlin/Compose style and lifecycle rules).

## Application Layout

| Package / Path | Role |
| --- | --- |
| `app/src/main/java/dev/lmk/ime/LmkApplication.kt` | Process-wide runtime holding `SettingsStore`, `AssetRepository`, `ModelDownloader`, and live status/diagnostics flows |
| `app/src/main/java/dev/lmk/ime/core/` | UniFFI session facade (`LmkSession`), `InputConnectionApplier`, `EditReconciler`, `DictationEditGate`, `AudioCapture`, `AssetRepository`, `ModelDownloader`, `SettingsStore` |
| `app/src/main/java/dev/lmk/ime/service/` | `LmkInputMethodService` lifecycle/InputConnection bridge and `HapticsHelper` |
| `app/src/main/java/dev/lmk/ime/ui/` | Compose keyboard root (`LmkKeyboardRoot`), gesture/key grid (`KeyboardView`, `KeyboardKeyCap`, `KeyboardOverlays`), `SuggestionStrip`, `DictationBar`, `EmojiPanel`, `LanguagePickerSheet`, `SettingsActivity` |
| `scripts/build-native.sh` | Cross-compiles `arm64-v8a` `liblmk_ime.so` via `cargo ndk` into `app/src/main/jniLibs/arm64-v8a/` |
| `scripts/install.sh` | Installs APK via `adb`, auto-fetches/caches missing models from GitHub Releases, and optionally pushes tiny or large packages |

## Prerequisites

- JDK 21 (`JAVA_HOME`)
- Android SDK (`ANDROID_HOME`) + Android NDK API 33+ (`ANDROID_NDK_HOME`)
- Native library built via `./scripts/build-native.sh` and host release library built in `../core` (`cargo build --release -p lmk-ime`) for JVM unit tests

## Commands

Run from `android/`:

```sh
./scripts/build-native.sh
./gradlew testDebugUnitTest
./gradlew lintDebug
./gradlew assembleDebug
./gradlew assembleRelease
./scripts/install.sh --build
```

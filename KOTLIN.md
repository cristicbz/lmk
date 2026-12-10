# Kotlin & Jetpack Compose Style & Engineering Conventions

Conventions for the Android IME application under `android/` (`dev.lmk.ime`).

## Null Safety & Error Handling

- Never use `!!` anywhere in main sources or unit tests; use `requireNotNull` / `checkNotNull` with diagnostic messages or safe calls (`?.`, `?:`).
- Never swallow `kotlinx.coroutines.CancellationException` inside `runCatching` in `suspend` functions or coroutine blocks: rethrow `CancellationException` before handling failure states.
- Validate untrusted identifiers and I/O paths before disk or network operations: check model IDs, language codes, contained child paths (`resolveContainedChild`), and HTTP URLs/redirects (`HttpUrlConnectionFetcher`).
- Keep zero JSON across the Rust <-> Kotlin UniFFI boundary (`LmkSession`); reserve `AppJson` (`kotlinx.serialization`) strictly for local DataStore preferences and bundled/downloaded JSON manifests.
- Write Kotlin 2.5.0+ idioms: prefer named data classes with explicit name-based destructuring (`(val a, val b)`) over anonymous `Triple`/`Pair`, and keep unused return value checks (`ReturnValueCheckerMode.Full`) clean with explicit `val _ = ...` discards where intentional.

## Jetpack Compose & UI Architecture

- Annotate UI state models and callback holders passed to composables with `@Immutable`.
- Place `modifier: Modifier = Modifier` as the first optional parameter on every reusable composable.
- Group related callbacks into compact `@Immutable` action holders (such as `KeyboardKeyCallbacks`, `KeyboardHaptics`, and `ImeRootCallbacks`) rather than declaring >15-parameter composables.
- Read viewport dimensions via `LocalWindowInfo.current.containerSize` instead of `LocalConfiguration.current.screenWidthDp` / `screenHeightDp`.
- Keep package layout flat (`core/`, `service/`, `ui/`) and keep source files focused (~300-600 lines max), splitting large screens or overlays into cohesive sibling files in the same package.

## IME & Lifecycle Hygiene (Android 13+ / GrapheneOS)

- Target modern Android cleanly: `minSdk = 33`, `compileSdk = 37.2`, `targetSdk = 37`, ABI `arm64-v8a`.
- Disable all cloud backup and device-to-device data transfer via `android:allowBackup="false"`, `@xml/data_extraction_rules`, and `@xml/backup_rules`.
- Keep `INTERNET` usage strictly user-triggered (model, lexicon, and emoji keyword downloads from Settings).
- Bypass prediction and context synchronization on sensitive/password fields (`InputConnectionApplier.isSensitiveField`).
- Serialize `AudioRecord` teardown/release (`AudioCapture`) before reopening the microphone stream.

## Documentation, Suppressions & Verification

- Write concise KDoc comments on public classes, interfaces, and top-level entrypoints; avoid stale spec section numbers or prototype labels.
- Allow `@Suppress` or `@SuppressLint` only when accompanied by a brief `//` comment on the line above explaining the Android SDK requirement.
- Enforce strict compiler and lint gates in `app/build.gradle.kts` (`kotlin.compilerOptions.allWarningsAsErrors = true` and `android.lint { abortOnError = true; warningsAsErrors = true }`).
- Keep `./gradlew testDebugUnitTest lintDebug assembleDebug assembleRelease` green before every commit.

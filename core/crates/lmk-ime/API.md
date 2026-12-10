# `lmk-ime` — Typed Rust ↔ Android UniFFI Session API Design

Transport: **Proc-macro UniFFI (`uniffi 0.33`), per-language tiny-model family default, multi-language hysteresis routing**  
Crate: `core/crates/lmk-ime` (`rlib` for Rust tests/benchmarks + `cdylib` `liblmk_ime.so` for host JNA tests & `arm64-v8a` Android)  
Generated Kotlin package: `dev.lmk.ime.core` (configured via `core/crates/lmk-ime/uniffi.toml`)  
Android consumer: `android/` (`InputMethodService` + Jetpack Compose Material 3 + JNA AAR, zero Google Play Services)

---

## 1. Design Principles & Division of Labour

1. **Rust owns all the maths and typing state.**  
   Touch probability distributions (Touch Model v2: bivariate Gaussians + space-bar mixture, mid-word punctuation rescue), text & cursor state machine (smart space, smart punctuation, double-space period, auto-capitalisation, English fixed capitals, autocorrect application, MERGE/SPLIT space-bar fixes, late in-place corrections, undo), suggestion strip composition (Gboard 3-slot rule A), glide gesture detection & decoding (SHARK2 + monotone location DP + LM `rank` rescoring), emoji search (local fallback + LM ranking + tap-preserving query editor + 2D skin-tone layouts), dictation audio resampling (Blackman-sinc to 16 kHz) + transcript formatting + on-device Qwen3-ASR streaming, and neural LM inference (`lmk-search` + `lmk-model` + `lmk-kernels`) all live in Rust.

2. **The JVM / Kotlin side is a thin, reactive platform shell.**  
   Kotlin handles Android `InputMethodService` lifecycle, `InputConnection` text reads/writes, Jetpack Compose rendering & pointer capture, haptics (`VibrationEffect`), `AudioRecord` raw PCM16 capture, model file downloads + SHA-256 verification, and DataStore settings persistence. It sends **typed facts** into Rust and applies **typed decisions** emitted by Rust.

3. **Input never blocks on inference.**  
   Every interactive method on `ImeSession` (`act`, `glideStart`/`glideMove`/`glideMoveBatch`/`glideEnd`, `pushAudioPcm`, UI queries) returns synchronously in microseconds (typing: `< 50 µs` Rust core; geometric glide decode: `< 0.5 ms` mean on 40k EN). Heavy work (LM `predict`, glide `rank`, LM `emoji`, ASR partials/finals, streaming `model.lmq4` / `audio.lmq4` loading, idle prewarm) runs on Rust-owned big+mid-pinned worker threads and pushes typed `ImeEvent` values to Kotlin.

4. **Model-agnostic at the API boundary.**  
   The API never names a specific model architecture (Qwen3, distilled student, or word n-gram). A model tier is selected via `ModelSource` (`LexiconOnly`, `PackageDir { path }` auto-detecting `vocab_map` from `manifest.json`, or `TinyFamily { lang_dirs, dictation_dir }` for per-language tiny students with optional lazy Qwen3-ASR dictation), staying forward-compatible with sibling model tracks.

5. **Safe on real Android editors (GrapheneOS / Pixel 7+, API 33–37).**  
   All offsets at the boundary are **UTF-16 code units** (matching `InputConnection`). Edits are relative surrounding replacements with an optional `expected_before` text guard for asynchronous late edits. Echo suppression ignores lagging `onUpdateSelection` callbacks triggered by the IME's own edits. Password and sensitive fields suppress LM inference, KV caching, and autocorrect completely, while `TYPE_TEXT_FLAG_NO_SUGGESTIONS` disables automatic corrections unless paired with `TYPE_TEXT_FLAG_AUTO_CORRECT`.

---

## 2. Why Proc-Macro UniFFI + Foreign Callback Interface (Not Async FFI)

### 2.1 Single source of truth (no UDL, no hand-synced JSON DTOs)
Every boundary type (`ImeSession`, `ImeListener`, `ImeError`, records, enums) is annotated directly in Rust with `#[derive(uniffi::Record)]`, `#[derive(uniffi::Enum)]`, `#[derive(uniffi::Error)]`, `#[derive(uniffi::Object)]`, and `#[uniffi::export]`. `uniffi-bindgen` inspects the compiled `liblmk_ime.so` metadata and generates immutable Kotlin data classes, sealed hierarchies, typed `ImeException` subclasses, and the `ImeSession` proxy directly in `dev.lmk.ime.core`.

Key benefits:
- **Zero schema drift** — Rust types *are* the Kotlin types (compile-time checked; no manual `Protocol.kt`, no `NativeBridge.kt`, no JSON serialization/deserialization on every keystroke, no golden JSON fixture).
- **Direct typed queries & errors** — `layout(layer)` returns `LayoutResponse` (or throws `ImeException.UnknownLayer`), `longpress(...)` returns `List<PopupEntry>` (with typed `PopupAction`), `emojiTones(...)` returns `List<EmojiToneCell>`, eliminating the untyped `ImeQuery` / `QueryResponse` union and `ActionOutcome.error: Option<String>`.
- **Zero-boxing hot paths** — `glideMove(x, y, tMs)` passes **three scalar primitives** across JNA with zero `RustBuffer` allocation (Rust derives the hit key from its own layout geometry); `glideMoveBatch(samples)` batches multi-point historical `MotionEvent` frames into a single call; `pushAudioPcm(pcmLe16, sampleRate)` takes a flat `ByteArray` (`Vec<u8>`) filled directly by `AudioRecord.read(ByteArray, ...)` with zero per-sample JVM boxing.

### 2.2 Callback interface (`ImeListener`) vs UniFFI `async` functions
We deliver asynchronous engine output via a single **foreign callback interface**:

```rust
#[uniffi::export(callback_interface)]
pub trait ImeListener: Send + Sync {
    fn on_event(&self, event: ImeEvent);
}
```

Why a callback interface is cleaner than UniFFI `async fn` here:
1. **1-to-many and unsolicited pushes**: A single operation emits multiple notifications over time that do not map to a single request-response `Future` — `load_model` streams progress ticks before `Ready`/`Failed`; `dictation_start` streams encoder-load progress, `Recording`, incremental partials, elapsed audio progress updates, and (on Stop or 60 s cap) `AsyncEdit(DictationInsert)` + `Dictation(Idle)`; typing `Space` can emit a background `AsyncEdit(LateAutocorrect | LateMerge)` up to 1,000 ms later while the user is already typing the next word; opening emoji emits instant local `EmojiResults(from_lm: false)` followed by `EmojiResults(from_lm: true)`.
2. **Zero async runtime in Rust**: UniFFI async exports require pulling `tokio` or a custom foreign future polling runtime across JNA, whereas `lmk-ime` already owns a single priority-scheduled, big+mid-core-pinned `lmk-engine` OS thread with lock-free 2-level atomic cancellation (`predict_ctx_gen`, `predict_any_gen`, `pinned_gen`, `rank_gen`, `emoji_gen`, `dictate_interrupt_id`).
3. **Zero-overhead Compose/Flow integration**: On Kotlin, `ImeListener.onEvent(event)` updates `MutableStateFlow` / `MutableSharedFlow.tryEmit` directly in nanoseconds without spawning per-event coroutines or risking re-entrant deadlocks (the callback must never acquire locks that call back into `ImeSession`).

---

## 3. Typed `ImeSession` Surface (`core/crates/lmk-ime`)

### 3.1 Typed Errors (`ImeError` → Kotlin `ImeException`)
```rust
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Error)]
pub enum ImeError {
    InvalidLayout { reason: String },
    InvalidLanguages { reason: String },
    InvalidEmojiCatalog { reason: String },
    UnknownLayer { layer: String },
    Engine { reason: String },
    InvalidAudio { reason: String },
}
```

### 3.2 Core Input Records & Enums
```rust
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EditorSnapshot {
    pub before_cursor: String,
    pub selected: String,
    pub after_cursor: String,
    pub sel_start_utf16: u32,
    pub sel_end_utf16: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EditorFlags {
    pub predictions_enabled: bool,
    pub autocorrect_enabled: bool,
    pub auto_cap: AutoCapMode, // None | Sentences | Words | Characters
    pub enter_is_action: bool,
    pub smart_space: bool,
}

#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct TouchInput {
    pub layer: String,
    pub x: f32,
    pub y: f32,
    pub src: TapSrc, // Touch | Pen | Mouse | Exact
    pub upper: bool,
    pub on_bar: bool,
    pub timestamp_ms: i64,
}

#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct LayoutMetrics {
    pub aspect: f32,
    pub layer: String,
    pub space_bar: Option<BarGeom>,
    pub char_centres: Option<Vec<CharCentre>>,
}

#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct GlideSample {
    pub x: f32,
    pub y: f32,
    pub t_ms: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct RuntimeConfig {
    pub touch_v2: Option<bool>,
    pub allow_ac_completions: Option<bool>,
    pub debug: Option<bool>,
    pub threads: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct DictationOptions {
    pub sample_rate: u32,
    pub partial_s: Option<f32>,
    pub final_prefix: Option<bool>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, uniffi::Enum)]
pub enum ModelSource {
    #[default]
    LexiconOnly,
    PackageDir { path: String },
    TinyFamily {
        lang_dirs: HashMap<String, String>,
        dictation_dir: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum ImeAction {
    Touch { input: TouchInput },
    ExactChar { ch: String, timestamp_ms: i64 },
    Space { timestamp_ms: i64 },
    Backspace,
    DeleteWordBack,
    Enter,
    CaretStep { delta_graphemes: i32 },
    PickSuggestion { slot: u8 },
    EmojiInsert { emoji: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum KeyAction {
    Shift,
    Backspace,
    Space,
    Enter,
    Layer,
    Emoji,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum PopupAction {
    Dictate,
}

#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum LayoutKeyRole {
    Char { ch: String, hint: Option<String>, has_alts: bool },
    Action { action: KeyAction, to: Option<String>, label: Option<String> },
    Gap,
}
```

### 3.3 Synchronous Output (`ActionOutcome`, `EditOp`, `StripState`)
```rust
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum EditOp {
    ReplaceSurrounding {
        delete_before_utf16: u32,
        delete_after_utf16: u32,
        insert: String,
        cursor_delta_utf16: i32,
        /// Present on asynchronous late edits: Kotlin verifies before applying inside beginBatchEdit().
        expected_before: Option<String>,
    },
    MoveCursor { delta_utf16: i32 },
    PerformEditorAction,
    SendKey { key: FallbackKey },
}

/// Statically typed 3-slot suggestion strip (left, center, right).
#[derive(Clone, Debug, Default, PartialEq, Eq, uniffi::Record)]
pub struct StripState {
    pub left: Option<StripSlot>,
    pub center: Option<StripSlot>,
    pub right: Option<StripSlot>,
    pub stale: bool,
    pub detected_language: Option<String>,
    pub mode: StripMode, // Words | Chunks
}

#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SequencedAsyncEdit {
    pub async_seq: u64,
    pub edits: Vec<EditOp>,
    pub reason: AsyncEditReason,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, uniffi::Record)]
pub struct ActionOutcome {
    pub edits: Vec<EditOp>,
    pub strip: StripState,
    pub auto_shift: bool,
    pub undo: Option<UndoInfo>,
    pub emoji_query: Option<EmojiQueryState>,
    pub haptic: Option<HapticCue>,
    pub foreground_us: u32,
    pub state_seq: u64,
    pub input_gen: u64,
    pub pending_async_edits: Vec<SequencedAsyncEdit>,
    pub emoji_mode: EmojiMode,
}
```

### 3.4 Asynchronous Events (`ImeEvent` → `ImeListener::on_event`)
```rust
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum ImeEvent {
    StripUpdated {
        state_seq: u64,
        input_gen: u64,
        strip: StripState,
        detected_language: Option<String>,
        space_label: Vec<SpaceLabelPart>,
        timing: Option<PredictTiming>,
    },
    AsyncEdit {
        async_seq: u64,
        state_seq: u64,
        input_gen: u64,
        edits: Vec<EditOp>,
        strip: StripState,
        auto_shift: bool,
        undo: Option<UndoInfo>,
        reason: AsyncEditReason, // LateAutocorrect | LateMerge | GlideLmReplace | DictationInsert
    },
    EmojiResults {
        query: String,
        for_message: bool,
        results: Vec<EmojiResultItem>,
        from_lm: bool,
        timing_ms: f64,
    },
    Dictation {
        phase: DictationPhase, // Idle | LoadingModel | Recording | Finishing | Error
        partial: String,
        elapsed_ms: u64,
        meter: f32,
        loading_progress: Option<f32>,
        error: Option<String>,
        timing: Option<DictationTiming>,
    },
    EngineStatus {
        state: EngineState, // Unloaded | Loading | Ready | Failed
        stage: Option<String>,
        loaded_bytes: u64,
        total_bytes: u64,
        model_id: Option<String>,
        loaded_models: Vec<String>,
        backend: Option<String>,
        threads: u32,
        kept_tokens: Option<u32>,
        dictation_available: bool,
        memory_bytes: u64,
        error: Option<String>,
    },
    LanguagesUpdated {
        selected: Vec<String>,
        detected: Option<String>,
        space_label: Vec<SpaceLabelPart>,
    },
}
```

### 3.5 `ImeSession` Object Methods
```rust
#[uniffi::export]
impl ImeSession {
    // Lifecycle
    #[uniffi::constructor]
    pub fn new(config: SessionConfig, listener: Box<dyn ImeListener>) -> Result<Arc<Self>, ImeError>;
    pub fn shutdown(&self);

    // Editor synchronization (UTF-16 offsets, echo-suppressed)
    pub fn start_input(&self, snapshot: &EditorSnapshot, flags: EditorFlags) -> ActionOutcome;
    pub fn sync_context(&self, snapshot: &EditorSnapshot) -> ActionOutcome;
    pub fn ack_async_edit(&self, async_seq: u64);
    pub fn finish_input(&self) -> ActionOutcome;

    // Synchronous typing & editing actions
    pub fn act(&self, action: ImeAction) -> Result<ActionOutcome, ImeError>;

    // Live swipe / glide hot path
    // `glide_move` takes 3 flat primitives (Rust derives the hit key internally — zero RustBuffer alloc).
    // `glide_move_batch` accepts batched historical MotionEvent samples in a single JNA call.
    pub fn glide_start(&self, start_key: String, x: f32, y: f32, t_ms: i64, aspect: f32) -> bool;
    pub fn glide_move(&self, x: f32, y: f32, t_ms: i64) -> bool;
    pub fn glide_move_batch(&self, samples: &[GlideSample]) -> bool;
    pub fn glide_end(&self, shift_mode: ShiftMode, shift_held: bool, aspect: f32) -> ActionOutcome;
    pub fn glide_cancel(&self);

    // Emoji panel
    pub fn set_emoji_mode(&self, mode: EmojiMode) -> ActionOutcome;
    pub fn emoji_clear_query(&self) -> ActionOutcome;
    pub fn emoji_set_tone(&self, base: &str, variant: &str);

    // Dictation & streaming audio PCM hot path
    // `pcm_le16` is raw little-endian 16-bit signed mono PCM (`ByteArray` in Kotlin, zero sample boxing).
    pub fn dictation_start(&self, options: DictationOptions);
    pub fn push_audio_pcm(&self, pcm_le16: Vec<u8>, sample_rate: u32) -> Result<f32, ImeError>;
    pub fn dictation_stop(&self);
    pub fn dictation_cancel(&self);

    // Layout metrics, languages, runtime config, model & asset lifecycle
    pub fn set_layout_metrics(&self, metrics: LayoutMetrics);
    pub fn set_languages(&self, languages: &[String]);
    pub fn set_config(&self, config: RuntimeConfig);
    pub fn load_model(&self, source: ModelSource);
    pub fn trim_memory(&self);
    pub fn set_asset_dirs(&self, lexicons_dir: Option<String>, emoji_keywords_dir: Option<String>);

    // Pure synchronous UI queries (exact concrete return types)
    pub fn layout(&self, layer: String) -> Result<LayoutResponse, ImeError>;
    pub fn longpress(&self, layer: &str, ch: &str, upper: bool) -> Vec<PopupEntry>;
    pub fn languages(&self) -> LanguagesResponse;
    pub fn emoji_catalog(&self, max_version: Option<f32>) -> EmojiCatalogResponse;
    pub fn emoji_tones(&self, emoji: &str) -> Vec<EmojiToneCell>;
    pub fn diagnostics(&self) -> DiagnosticsResponse;
}
```

---

## 4. Coordinate, Text & Editor Synchronization Contract

- **Layout coordinates**: `x` in key widths (`0.0 .. 10.0`), `y` in row heights (`0.0 .. rows`, centre `r + 0.5`), `aspect = rowHeightPx / keyWidthPx` (default `1.35`).
- **UTF-16 offsets & guarded async edits**: Every edit is relative (`delete_before_utf16`, `delete_after_utf16`, `insert`, `cursor_delta_utf16`). Asynchronous late edits (`LateAutocorrect`, `LateMerge`, `GlideLmReplace`) attach `expected_before` so Kotlin verifies the surrounding text inside `beginBatchEdit()` before applying.
- **Echo suppression**: `Editor` keeps a 16-entry ring buffer of recent `(sel_start_utf16, sel_end_utf16, before_tail_hash, after_head_hash, selected_hash)` states so lagging `onUpdateSelection` callbacks never discard tap history, undo state, or pending late corrections.
- **Privacy mode**: When `flags.predictions_enabled == false` (password / PIN fields, non-text classes), LM requests are never queued, KV caches are never touched, autocorrect is suppressed, and the suggestion strip stays empty. `TYPE_TEXT_FLAG_NO_SUGGESTIONS` alone does not turn predictions off (many apps set it on prose fields, e.g. Google Keep): it only disables automatic corrections (`autocorrect_enabled = false`), unless the field also sets `TYPE_TEXT_FLAG_AUTO_CORRECT`.

---

## 5. Threading, Big+Mid Affinity & Scheduling

1. **UI Thread (Android Main)**: Calls `act`, `glide*`, `start_input`/`sync_context`, and pure queries. Briefly locks `SessionState` (`< 50 µs` typing, `< 0.5 ms` glide decode); never blocks on I/O or LM inference.
2. **Audio Capture Thread (Kotlin `AudioRecord` loop)**: Calls `push_audio_pcm(ByteArray, sampleRate)` every ~50 ms; runs Blackman-sinc resampling to 16 kHz mono float, computes RMS meter `[0.0, 1.0]`, checks the 60 s cap, and pushes samples to the engine queue.
3. **Engine Worker Thread (`lmk-engine`, Rust `std::thread`)**:
   - Owns `LoadedEngine` (`Lexicon`, `Full`, or `Family` wrapping `Engine<TinyFamilyModel>`), `AsrBundle`, and KV caches; runs as team member 0 of `lmk_model::team::run` while global Rayon compute workers (`lmk-compute-*`) run in parallel.
   - Detects big + mid CPU cores from `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` (capped at 4 on `<= 8`-core SoCs) and pins both `lmk-engine` and Rayon pool threads via `sched_setaffinity` so Cortex-A55 little cores never stall spin-barriers.
   - Strict priority order: `Shutdown > Control > DictateOp (Start/Stop/Cancel) > Pinned Predict > Glide Rank > Latest Predict > Latest Emoji > DictateStep (due partial) > Idle prewarm`.
   - 2-level atomic cancellation for `predict` (`predict_ctx_gen` / `predict_any_gen`), 1,000 ms `Condvar::wait_timeout` late-correction deadline monitoring, and instant atomic `dictate_interrupt_id` / `dictate_cancel_id` interruption for ASR partials and encoder loading.

---

## 6. Multi-Language Routing, Hysteresis & Memory Lifecycle

When `selected = [L_0, L_1, ..., L_{k-1}]` has multiple languages (ordered by priority, primary = `L_0`):

### 6.1 Union Lexicons, Autocorrect Gates, Swipe & Emoji
- **Lexicons**: All selected languages' lexicons (`<code>.tsv.gz`) are loaded into every active `LoadedEngine` (and `GlideLexicons`), and every request carries the full ordered `selected` list. Search candidate sets and autocorrect frequency gates (`known_ppm`, `required_margin`) always evaluate over the **union** of selected lexicons, so a real word of any selected language (e.g. an English word typed inside a Romanian sentence, or vice versa) counts as known (`+known_margin`) and is never miscorrected into the other language.
- **Per-language rules**:
  - English fixed capitals (`i`, `i'm`, `i'll`, `i'd`, `i've`) apply **only** when the active routed language is `"en"`.
  - German noun capitalisation: mid-sentence capitalised words skip the English/Romance proper-name guard when the active language is `"de"` (`lmk-core::predict::margin_rule`).
  - Romanian diacritics: comma-below canonicalisation (`ş→ș`, `ţ→ț`) and long-press accent filtering union the non-ASCII letters of all selected languages.
  - Emoji keywords: all selected languages' keyword files (`emoji/keywords/<code>.json`) plus `"en"` fallback are loaded into **both** the foreground `EmojiIndex` (instant local search / for-message) and the worker `EmojiData` (LM-ranked search).
  - Dictation language hint: `dictation_start` passes the router's active/detected language (supported by Qwen3-ASR) rather than assuming English.

### 6.2 Model Routing & Hysteresis Rule (`LanguageRouter`)
For `ModelSource::TinyFamily`, each request (`predict`, `rank`, `emoji`, `dictate`) routes to one per-language tiny model slot while maintaining a sticky `active` language (reset to `L_0` on `start_input` with empty context, or whenever `active ∉ selected`):

1. **Single language** (`k <= 1`): always route to `L_0` (default `"en"`).
2. **Continua script override**: if `"zh" ∈ selected` and the last letter in the trailing 64 chars of `context` is `CONTINUA`, route to `"zh"`.
3. **Scoring window**:
   - Extract normalised words from the trailing 400 chars of `context`.
   - **Sentence-boundary reset**: if `context` contains a sentence boundary (`.`, `!`, `?`, `…`, or `\n`) and there are `>= 2` known words (or `>= 1` diagnostic word with `>= 4.6` nats log-likelihood advantage) after the last boundary, score **only the current sentence** so a previous sentence in language A never delays switching at the start of a new sentence in language B.
   - If the active window has `< 2` context words and the current word being typed has `>= 2` chars and is known in at least one selected lexicon, append it to the window.
   - Retain the last `DETECT_WORDS = 9` known words `w_0, ..., w_{m-1}` (known in at least one selected lexicon with counts loaded).
   - For each selected language `c` with a loaded lexicon, compute:
     `ell(w, c) = ln((count_c(w) + 0.2) / total_c)`
     `S(c) = 1[c == L_0] * 0.65 + sum_{i=0}^{m-1} 0.76^{m-1-i} * ell(w_i, c)`
4. **Hysteresis switch condition** (let `sticky` be the current `active` language if still in `selected`, else `L_0`; let `best = argmax_c S(c)`):
   - If the window has no known words: keep `sticky` (or `L_0` when `context` is empty).
   - If `best == sticky`: stay on `sticky`.
   - If `best != sticky`, switch `active = best` **if and only if** at least one holds:
     - **Cumulative evidence margin**: `S(best) - S(sticky) >= H` where `H = 2.5` nats (prevents oscillation on shared/ambiguous words like `"am"`, `"a"`, `"in"`, `"ok"`, `"la"`, `"no"` and keeps a single loanword inside an established sentence from flipping models); **OR**
     - **Two consecutive strongly-preferring words**: the last 2 known words in the current sentence both satisfy `ell(w, best) - ell(w, sticky) >= 2.3` nats (`>= 10x` frequency advantage in `best` over `sticky`), enabling fast mid-sentence intentional switches without thrashing on 1-word code-switches.
5. **Model fallback**: if `lang_dirs` has an installed tiny model for `active`, execute on `slots[active]`. Otherwise fall back to the first installed model in `selected` priority order (or the lexicon engine if none are installed), while still keeping all selected lexicons active.

### 6.3 Memory Lifecycle & Pre-warming
- **Strictly selected languages only**: deselecting a language in `set_languages` immediately drops its `LoadedSlot` from memory and emits an updated `EngineStatus` with reduced `memory_bytes` and `loaded_models`.
- **Shared tokenizer**: all `tiny-*-10m` packages share an identical Qwen3 `tokenizer.bin`; `WorkerState` caches parsed `Arc<lmk_model::Tokenizer>` by content hash so loading language 2 or 3 reuses the existing tokenizer in RAM.
- **Lazy load + idle pre-warm**: `load_model(TinyFamily)` loads `selected[0]` immediately to reach `Ready` quickly; if `selected.len() >= 2` and `selected[1]` has an installed tiny model, the worker pre-warms `selected[1]` during `NextWork::Idle` so the first switch to the second language has zero load stall. Any 3rd+ selected language loads lazily on first routed request.
- **Memory trim (`trim_memory`)**: called from Android `onTrimMemory`, drops any loaded dictation encoder/decoder (`AsrBundle`) AND unloads all non-primary tiny slots (retaining only `selected[0]`), reclaiming RAM immediately; a later switch lazily reloads the needed language.

---

## 7. Build, Codegen & Measured JNA Overhead

1. **Native build + Kotlin codegen**:
   - `android/scripts/build-native.sh` builds `liblmk_ime.so` for `arm64-v8a` (API 33+, 16 KB ELF page alignment, NDK r28c, `Backend::NeonDot` `sdot`) via `cargo-ndk`.
   - Gradle's `generateUniffiBindings` task runs the workspace-pinned `uniffi-bindgen` binary (`cargo run -p uniffi-bindgen`) against `src/main/jniLibs/arm64-v8a/liblmk_ime.so` with `core/crates/lmk-ime/uniffi.toml` (`[crates.lmk_ime.bindings.kotlin]`) to emit `dev/lmk/ime/core/lmk_ime.kt` (JNA Direct Mapping).
   - Host JVM unit tests (`UniFFISessionTest`, `JnaOverheadBenchTest`) load the host release `liblmk_ime.so` via JNA to exercise the entire typed contract and measure per-call FFI latency.
2. **Android dependencies & R8**:
   - Adds `net.java.dev.jna:jna:5.19.1@aar` (16 KB page-aligned `libjnidispatch.so`; `abiFilters += "arm64-v8a"` strips all non-arm64 JNA ABIs).
   - `proguard-rules.pro` keeps JNA (`com.sun.jna.**`, `Structure` fields & `@FieldOrder`, `Callback`) and generated UniFFI Direct-Mapping FFI/callback types (`UniffiLib`, `IntegrityCheckingUniffiLib`, `RustBuffer`, `ForeignBytes`, `UniffiRustCallStatus`, `UniffiVTableCallbackInterface*`, `ImeListener`) while keeping R8 minification and resource shrinking enabled for `app-release.apk`.
3. **Measured Host JNA Direct-Mapping Overhead (`x86_64` JVM → `liblmk_ime.so`)**:
   - `glideMove(x, y, tMs)` (3 scalars, zero `RustBuffer`): **0.40 µs p50** (0.52 µs mean)
   - `glideMoveBatch(16 samples)`: **8.94 µs p50** (**0.56 µs/sample**); for `< 16` historical points `KeyboardView` uses a zero-alloc `glideMove` loop.
   - `pushAudioPcm(1.6 KB, 50 ms @ 16 kHz)`: **9.20 µs p50** (`0.018%` of real time); `6.4 KB` (200 ms @ 16 kHz): **19.80 µs p50**; `19.2 KB` (200 ms @ 48 kHz): **36.42 µs p50**.
   - `act(ImeAction.Touch)` (full typed foreground round-trip + Touch v2 + Editor): **17.62 µs p50**.
   - `longpress("letters", "e", false)`: **8.56 µs p50**; `diagnostics()`: **5.16 µs p50**.

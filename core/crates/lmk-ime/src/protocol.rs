//! Typed UniFFI boundary types for the Rust <-> Android IME session (`API.md` Section 3).
//!
//! All FFI types use proc-macro UniFFI (`#[derive(uniffi::Record)]`, `#[derive(uniffi::Enum)]`,
//! `#[derive(uniffi::Error)]`) — zero UDL and zero JSON wire serialization across the boundary.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

/// Typed error surface exported across UniFFI (`ImeException` in Kotlin).
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Error)]
pub enum ImeError {
    /// Failed to parse or initialize keyboard layout JSON.
    InvalidLayout {
        /// Human-readable parse failure reason.
        reason: String,
    },
    /// Failed to parse or validate language catalog JSON.
    InvalidLanguages {
        /// Human-readable catalog failure reason.
        reason: String,
    },
    /// Failed to parse or validate emoji catalog JSON.
    InvalidEmojiCatalog {
        /// Human-readable catalog failure reason.
        reason: String,
    },
    /// Requested keyboard layer does not exist in the loaded layout.
    UnknownLayer {
        /// Requested layer identifier.
        layer: String,
    },
    /// Background engine worker initialization or runtime failure.
    Engine {
        /// Human-readable error message.
        reason: String,
    },
    /// Malformed PCM audio buffer passed to dictation.
    InvalidAudio {
        /// Validation failure description.
        reason: String,
    },
}

impl fmt::Display for ImeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout { reason } => write!(f, "invalid layout: {reason}"),
            Self::InvalidLanguages { reason } => write!(f, "invalid language catalog: {reason}"),
            Self::InvalidEmojiCatalog { reason } => write!(f, "invalid emoji catalog: {reason}"),
            Self::UnknownLayer { layer } => write!(f, "unknown layout layer: {layer}"),
            Self::Engine { reason } => write!(f, "engine worker error: {reason}"),
            Self::InvalidAudio { reason } => write!(f, "invalid audio buffer: {reason}"),
        }
    }
}

impl std::error::Error for ImeError {}

/// Source of a key press.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum TapSrc {
    /// Finger touch on software keyboard.
    Touch,
    /// Stylus/pen pointer on software keyboard.
    Pen,
    /// Mouse click on software keyboard.
    Mouse,
    /// Deterministic character insertion (long-press popup or exact test input).
    Exact,
}

impl TapSrc {
    /// True for on-screen pointer inputs that participate in autocorrect and mid-word rescue.
    #[inline]
    pub fn is_screen(self) -> bool {
        matches!(self, Self::Touch | Self::Pen | Self::Mouse)
    }

    /// Lowercase wire identifier for this tap source.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Touch => "touch",
            Self::Pen => "pen",
            Self::Mouse => "mouse",
            Self::Exact => "exact",
        }
    }

    /// Converts into `lmk_core::TapSrc`.
    pub fn to_core(self) -> lmk_core::TapSrc {
        match self {
            Self::Touch => lmk_core::TapSrc::Touch,
            Self::Pen => lmk_core::TapSrc::Pen,
            Self::Mouse => lmk_core::TapSrc::Mouse,
            Self::Exact => lmk_core::TapSrc::Exact,
        }
    }
}

/// Shift state passed when completing a glide gesture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum ShiftMode {
    /// Lowercase.
    #[default]
    Off,
    /// Single shifted character / title-cased glide.
    On,
    /// Caps lock / all-caps glide.
    Caps,
}

/// Auto-capitalisation mode derived from Android `InputType` flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum AutoCapMode {
    /// Never auto-capitalise.
    None,
    /// Capitalise at sentence boundaries.
    #[default]
    Sentences,
    /// Capitalise every word start.
    Words,
    /// Capitalise every character.
    Characters,
}

/// Emoji panel mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum EmojiMode {
    /// Standard keyboard layers active.
    #[default]
    Off,
    /// Browsing emoji grid and contextual recommendations.
    Grid,
    /// Typing into the emoji search query bar.
    Search,
}

/// Fallback hardware key emitted when relative surrounding deletion cannot proceed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum FallbackKey {
    /// Hardware DEL / Backspace key event.
    Backspace,
    /// Hardware Enter key event.
    Enter,
}

/// Space-bar rectangle in layout units (`x` in key widths, `y` in rows).
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct BarGeom {
    /// Left edge in key widths.
    pub x0: f32,
    /// Right edge in key widths.
    pub x1: f32,
    /// Top edge in rows.
    pub y0: f32,
    /// Bottom edge in rows.
    pub y1: f32,
}

/// Character key centre in layout units.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct CharCentre {
    /// Key character.
    pub ch: String,
    /// Horizontal centre in key widths.
    pub cx: f32,
    /// Vertical centre in rows.
    pub cy: f32,
}

/// One segment of the space-bar language label (`"EN · RO"`).
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SpaceLabelPart {
    /// Language code (or `"+"` for overflow count).
    pub code: String,
    /// Short display label (`"EN"`, `"RO"`, `"+2"`).
    pub text: String,
    /// True when highlighted as the currently routed active language.
    pub on: bool,
}

/// Model-agnostic engine source selected at session creation or hot-swapped via `load_model`.
#[derive(Clone, Debug, Default, PartialEq, Eq, uniffi::Enum)]
pub enum ModelSource {
    /// Fast lexicon/toy engine (no neural weights loaded yet).
    #[default]
    LexiconOnly,
    /// Single model package directory (`manifest.json`, weights, tokenizer, optional `vocab_map.json`,
    /// optional `keep/*.bin`, optional `audio.lmq4`).
    PackageDir {
        /// Filesystem directory containing the model package.
        path: String,
    },
    /// Per-language tiny-model family (`lang_code -> package_dir`, e.g. `{"en": ".../tiny-en-10m"}`),
    /// lazily loading only selected languages, with optional `dictation_dir` pointing to a full
    /// `qwen3-asr-0.6b` package (`model.lmq4` + `audio.lmq4`) loaded lazily for dictation.
    TinyFamily {
        /// Map of ISO language code to tiny model package directory.
        lang_dirs: HashMap<String, String>,
        /// Optional directory holding the full dictation model + audio encoder.
        dictation_dir: Option<String>,
    },
}

/// Initial session configuration passed to `ImeSession::new`.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct SessionConfig {
    /// Raw JSON contents of `shared/layout.json`.
    pub layout_json: String,
    /// Raw JSON contents of `shared/languages.json`.
    pub languages_json: String,
    /// Ordered selected language codes (primary first).
    pub languages: Vec<String>,
    /// Initial row height / key width aspect ratio.
    #[uniffi(default = 1.35)]
    pub aspect: f32,
    /// Optional raw JSON contents of `shared/emoji/catalog.json`.
    #[uniffi(default = None)]
    pub emoji_catalog_json: Option<String>,
    /// Optional filesystem directory containing `<lang>.tsv.gz` lexicons.
    #[uniffi(default = None)]
    pub lexicons_dir: Option<String>,
    /// Optional filesystem directory containing localized `<lang>.json` emoji keywords.
    #[uniffi(default = None)]
    pub emoji_keywords_dir: Option<String>,
    /// Persisted recent emoji list (most recent first).
    #[uniffi(default = [])]
    pub emoji_recents: Vec<String>,
    /// Persisted skin-tone preferences (`base -> variant`).
    pub emoji_tones: HashMap<String, String>,
    /// Initial language model source.
    pub model: ModelSource,
    /// Compute worker thread count (`0` = auto-detect big+mid cores).
    #[uniffi(default = 0)]
    pub threads: u32,
    /// Enables Touch Model v2 posterior scoring and space rescue.
    #[uniffi(default = true)]
    pub touch_v2: bool,
    /// Allows pure word completions to fire as space/punct autocorrect.
    #[uniffi(default = false)]
    pub allow_ac_completions: bool,
    /// Enables detailed timing and diagnostic metadata in events.
    #[uniffi(default = false)]
    pub debug: bool,
}

/// Surrounding text and UTF-16 selection snapshot read from Android `InputConnection`.
#[derive(Clone, Debug, Default, PartialEq, Eq, uniffi::Record)]
pub struct EditorSnapshot {
    /// Text window immediately before the selection start.
    pub before_cursor: String,
    /// Currently selected text (empty when caret is collapsed).
    #[uniffi(default = "")]
    pub selected: String,
    /// Text window immediately after the selection end.
    #[uniffi(default = "")]
    pub after_cursor: String,
    /// Document-absolute UTF-16 selection start offset.
    pub sel_start_utf16: u32,
    /// Document-absolute UTF-16 selection end offset.
    pub sel_end_utf16: u32,
}

/// Privacy and editor behaviour flags derived from Android `EditorInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EditorFlags {
    /// Enables LM/lexicon predictions and emoji recommendations (`false` for passwords/no-learning).
    #[uniffi(default = true)]
    pub predictions_enabled: bool,
    /// Enables automatic autocorrect on space/punctuation.
    #[uniffi(default = true)]
    pub autocorrect_enabled: bool,
    /// Auto-capitalisation rule derived from editor `InputType`.
    pub auto_cap: AutoCapMode,
    /// True when the Enter key triggers an IME editor action instead of a newline.
    #[uniffi(default = false)]
    pub enter_is_action: bool,
    /// Enables smart-space elision before punctuation and double-space periods.
    #[uniffi(default = true)]
    pub smart_space: bool,
}

impl Default for EditorFlags {
    fn default() -> Self {
        Self {
            predictions_enabled: true,
            autocorrect_enabled: true,
            auto_cap: AutoCapMode::Sentences,
            enter_is_action: false,
            smart_space: true,
        }
    }
}

/// Spatial touch event on a keyboard layer.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct TouchInput {
    /// Active layer name (`"letters"`, `"symbols"`, etc.).
    pub layer: String,
    /// Horizontal touch coordinate in key widths.
    pub x: f32,
    /// Vertical touch coordinate in keyboard rows.
    pub y: f32,
    /// Pointer hardware source.
    pub src: TapSrc,
    /// True when shifted uppercase output is active.
    #[uniffi(default = false)]
    pub upper: bool,
    /// True if hit-testing landed directly on the space bar.
    #[uniffi(default = false)]
    pub on_bar: bool,
    /// Event timestamp in milliseconds.
    #[uniffi(default = 0)]
    pub timestamp_ms: i64,
}

/// Measured keyboard geometry metrics pushed on layout / rotation changes.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct LayoutMetrics {
    /// Measured row height / key width ratio.
    pub aspect: f32,
    /// Target layer identifier (defaults to `"letters"`).
    #[uniffi(default = "letters")]
    pub layer: String,
    /// Measured space-bar rectangle override in layout units.
    #[uniffi(default = None)]
    pub space_bar: Option<BarGeom>,
    /// Measured key centres overriding layout JSON positions.
    #[uniffi(default = None)]
    pub char_centres: Option<Vec<CharCentre>>,
}

/// One live swipe trajectory sample for batched pointer updates (`glide_move_batch`).
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct GlideSample {
    /// Horizontal pointer coordinate in key widths.
    pub x: f32,
    /// Vertical pointer coordinate in rows.
    pub y: f32,
    /// Sample timestamp in milliseconds.
    pub t_ms: i64,
}

/// Partial runtime tuning update passed to `ImeSession::set_config`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, uniffi::Record)]
pub struct RuntimeConfig {
    /// Enables or disables Touch Model v2.
    #[uniffi(default = None)]
    pub touch_v2: Option<bool>,
    /// Updates completion autocorrect policy.
    #[uniffi(default = None)]
    pub allow_ac_completions: Option<bool>,
    /// Toggles verbose debug metadata.
    #[uniffi(default = None)]
    pub debug: Option<bool>,
    /// Overrides compute worker thread count (`0` = auto).
    #[uniffi(default = None)]
    pub threads: Option<u32>,
}

/// Options for starting a streaming dictation session.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct DictationOptions {
    /// Capture sample rate in Hz (resampled to 16 kHz internally).
    #[uniffi(default = 16000)]
    pub sample_rate: u32,
    /// Optional partial decode interval in seconds.
    #[uniffi(default = None)]
    pub partial_s: Option<f32>,
    /// Enables conditioning final decode on accumulated partial text.
    #[uniffi(default = None)]
    pub final_prefix: Option<bool>,
}

impl Default for DictationOptions {
    fn default() -> Self {
        Self { sample_rate: 16_000, partial_s: None, final_prefix: None }
    }
}

/// Synchronous typing or editing action dispatched via `ImeSession::act`.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum ImeAction {
    /// Spatial touch press on the software keyboard.
    Touch {
        /// Touch coordinates and layer metadata.
        input: TouchInput,
    },
    /// Deterministic character insertion (e.g. long-press popup or symbols).
    ExactChar {
        /// Character or string to insert.
        ch: String,
        /// Action timestamp in milliseconds.
        timestamp_ms: i64,
    },
    /// Space bar press at `timestamp_ms`.
    Space {
        /// Event timestamp in milliseconds.
        timestamp_ms: i64,
    },
    /// Backspace / undo key press.
    Backspace,
    /// Word-level backward delete (Ctrl+Backspace or swipe-delete).
    DeleteWordBack,
    /// Enter / IME action key press.
    Enter,
    /// Grapheme cursor movement from space-bar drag.
    CaretStep {
        /// Signed grapheme offset to step the cursor.
        delta_graphemes: i32,
    },
    /// Commits a suggestion strip slot (`0` = left, `1` = center, `2` = right).
    PickSuggestion {
        /// Zero-based strip slot index.
        slot: u8,
    },
    /// Inserts an emoji string and updates recent history.
    EmojiInsert {
        /// Emoji sequence to insert.
        emoji: String,
    },
}

/// Relative UTF-16 edit operation to apply atomically to Android `InputConnection`.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum EditOp {
    /// Deletes `delete_before_utf16` / `delete_after_utf16` around selection and inserts `insert`.
    ReplaceSurrounding {
        /// UTF-16 code units to delete before the selection start.
        delete_before_utf16: u32,
        /// UTF-16 code units to delete after the selection end.
        delete_after_utf16: u32,
        /// Replacement text to insert.
        insert: String,
        /// Relative cursor adjustment applied after inserting `insert`.
        cursor_delta_utf16: i32,
        /// Guard string that must match text before cursor for asynchronous replacements.
        expected_before: Option<String>,
    },
    /// Moves the editor cursor by `delta_utf16` code units.
    MoveCursor {
        /// Signed UTF-16 offset relative to the current cursor.
        delta_utf16: i32,
    },
    /// Triggers the target editor's default action (Send/Search/Next/Done).
    PerformEditorAction,
    /// Falls back to a hardware key event when surrounding text is unavailable.
    SendKey {
        /// Key event to dispatch.
        key: FallbackKey,
    },
}

/// Kind of slot in the 3-slot suggestion strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum StripSlotKind {
    /// Verbatim user-typed characters.
    Literal,
    /// Predicted or autocorrect word suggestion.
    Suggestion,
    /// Decoded swipe/glide candidate.
    Glide,
}

/// One displayed suggestion strip slot.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct StripSlot {
    /// Slot origin category.
    pub kind: StripSlotKind,
    /// Text rendered on the strip chip.
    pub display: String,
    /// Committed word text (excluding leading/trailing spaces).
    pub text: String,
    /// True when highlighted as the active autocorrect or top glide candidate.
    pub bold: bool,
}

/// Prediction mode of the strip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum StripMode {
    /// Space-delimited words (Latin and spaced scripts).
    #[default]
    Words,
    /// Unspaced characters/chunks (continua scripts such as Chinese).
    Chunks,
}

/// Statically typed 3-slot suggestion strip state (`left`, `center`, `right`).
#[derive(Clone, Debug, Default, PartialEq, Eq, uniffi::Record)]
pub struct StripState {
    /// Left suggestion slot.
    pub left: Option<StripSlot>,
    /// Center primary suggestion slot.
    pub center: Option<StripSlot>,
    /// Right suggestion slot.
    pub right: Option<StripSlot>,
    /// True when the strip belongs to an older context/language state and must not commit.
    pub stale: bool,
    /// Language code detected for the current suggestions, if known.
    pub detected_language: Option<String>,
    /// Word vs chunk display/commit mode.
    pub mode: StripMode,
}

impl StripState {
    /// Returns the slot at index `0` (left), `1` (center), or `2` (right).
    pub fn slot(&self, idx: usize) -> Option<&StripSlot> {
        match idx {
            0 => self.left.as_ref(),
            1 => self.center.as_ref(),
            2 => self.right.as_ref(),
            _ => None,
        }
    }

    /// Iterates over populated slots in `[left, center, right]` order.
    pub fn iter_slots(&self) -> impl Iterator<Item = &StripSlot> {
        [self.left.as_ref(), self.center.as_ref(), self.right.as_ref()].into_iter().flatten()
    }
}

/// Kind of active undoable action right before the cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum UndoKind {
    /// Immediate or late word autocorrect.
    Autocorrect,
    /// Space-splitting correction into two words.
    Split,
    /// Merging two adjacent words separated by a mis-tapped space.
    Merge,
    /// Last committed swipe/glide word.
    Glide,
    /// Last inserted dictation transcript.
    Dictation,
}

/// Undo metadata returned to UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Record)]
pub struct UndoInfo {
    /// Category of the action that Backspace would undo next.
    pub kind: UndoKind,
}

/// Active emoji search query editor state.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EmojiQueryState {
    /// Current query text.
    pub text: String,
    /// Caret position within `text` in UTF-16 code units.
    pub caret_utf16: u32,
}

/// Optional haptic cue emitted by core logic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum HapticCue {
    /// Light key tick.
    Tick,
    /// Autocorrect or swipe commit confirmation.
    Confirm,
    /// Undo of autocorrect, glide, or dictation.
    Undo,
}

/// Worker-committed async edit buffered until acknowledged by the host (`ack_async_edit`).
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct SequencedAsyncEdit {
    /// Monotonic async edit sequence number.
    pub async_seq: u64,
    /// Edit operations to apply in order.
    pub edits: Vec<EditOp>,
    /// Origin reason for telemetry/UI feedback.
    pub reason: AsyncEditReason,
}

/// Synchronous response returned from `ImeSession::act`, editor sync, emoji mode, and `glide_end`.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, uniffi::Record)]
pub struct ActionOutcome {
    /// Synchronous edit operations to apply to the host `InputConnection`.
    pub edits: Vec<EditOp>,
    /// Updated 3-slot suggestion strip.
    pub strip: StripState,
    /// Whether Shift should automatically engage for the next character.
    pub auto_shift: bool,
    /// Pending undo state at the cursor, if any.
    pub undo: Option<UndoInfo>,
    /// Active emoji search query state when `emoji_mode == EmojiMode::Search`.
    pub emoji_query: Option<EmojiQueryState>,
    /// Optional haptic feedback cue.
    pub haptic: Option<HapticCue>,
    /// Synchronous Rust handling latency in microseconds.
    pub foreground_us: u32,
    /// Monotonic session state sequence number.
    #[uniffi(default = 0)]
    pub state_seq: u64,
    /// Active input field generation identifier.
    #[uniffi(default = 0)]
    pub input_gen: u64,
    /// Unacknowledged async edits replayed for FIFO ordering recovery.
    #[uniffi(default = [])]
    pub pending_async_edits: Vec<SequencedAsyncEdit>,
    /// Current emoji panel mode.
    pub emoji_mode: EmojiMode,
}

/// Per-request LM prediction timing breakdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, uniffi::Record)]
pub struct PredictTiming {
    /// End-to-end worker prediction duration in milliseconds.
    pub total_ms: f64,
    /// Context prompt prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Autoregressive decode step duration in milliseconds.
    pub step_ms: f64,
    /// Beam/trie search duration in milliseconds.
    pub search_ms: f64,
    /// Number of LM vocabulary rows evaluated.
    pub rows: u32,
    /// Context token count processed.
    pub ctx_tokens: u32,
    /// True if KV snapshot cache satisfied the context prefix.
    pub cache_hit: bool,
}

/// Reason an asynchronous edit was emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum AsyncEditReason {
    /// Delayed autocorrect committed after LM finished.
    LateAutocorrect,
    /// Delayed two-word merge committed after LM finished.
    LateMerge,
    /// Glided word replaced in place after LM rescoring.
    GlideLmReplace,
    /// Completed dictation transcript inserted at cursor.
    DictationInsert,
}

/// One emoji search or "for this message" result item.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct EmojiResultItem {
    /// Display emoji (with remembered skin tone applied when applicable).
    pub emoji: String,
    /// Optional CLDR short name.
    pub name: Option<String>,
    /// Combined ranking score, if available.
    pub score: Option<f64>,
}

/// Dictation lifecycle phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum DictationPhase {
    /// No active dictation session.
    #[default]
    Idle,
    /// Lazy-loading audio encoder weights from disk.
    LoadingModel,
    /// Streaming microphone audio and partial decodes.
    Recording,
    /// Flushing audio tail and decoding final transcript.
    Finishing,
    /// Dictation failed (see `error` in `ImeEvent::Dictation`).
    Error,
}

/// Final dictation decode timing breakdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, uniffi::Record)]
pub struct DictationTiming {
    /// Captured audio duration in milliseconds.
    pub audio_ms: f64,
    /// Final ASR pass latency in milliseconds.
    pub final_ms: f64,
    /// Total elapsed wall time from start to final insert in milliseconds.
    pub total_ms: f64,
    /// Number of partial decode passes run while recording.
    pub partials: u32,
    /// Log-mel spectrogram computation time in milliseconds.
    pub mel_ms: f64,
    /// Frontend convolution duration in milliseconds.
    pub conv_ms: f64,
    /// Audio encoder transformer duration in milliseconds.
    pub encoder_ms: f64,
    /// Decoder prompt prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Autoregressive token decode duration in milliseconds.
    pub decode_ms: f64,
}

/// Engine load/readiness state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum EngineState {
    /// Initial state before any model load starts.
    #[default]
    Unloaded,
    /// Streaming model weights/assets from disk.
    Loading,
    /// Ready to serve prediction/rank/emoji requests.
    Ready,
    /// Last model load attempt failed.
    Failed,
}

/// Asynchronous event pushed from Rust worker threads to Kotlin `ImeListener.onEvent`.
#[derive(Clone, Debug, PartialEq, uniffi::Enum)]
pub enum ImeEvent {
    /// Updated suggestion strip pushed after async LM/lexicon prediction.
    StripUpdated {
        /// Monotonic state sequence number when emitted.
        state_seq: u64,
        /// Active input field generation.
        input_gen: u64,
        /// Updated 3-slot strip state.
        strip: StripState,
        /// Routed active language code, if detected.
        detected_language: Option<String>,
        /// Updated space-bar language indicator segments.
        space_label: Vec<SpaceLabelPart>,
        /// Optional worker prediction timings.
        timing: Option<PredictTiming>,
    },
    /// Asynchronous edit emitted by late autocorrect, merge, glide rescore, or dictation.
    AsyncEdit {
        /// Monotonic async edit sequence number for `ack_async_edit`.
        async_seq: u64,
        /// State sequence number when committed.
        state_seq: u64,
        /// Active input field generation.
        input_gen: u64,
        /// Relative UTF-16 edit operations to apply.
        edits: Vec<EditOp>,
        /// Updated strip state after applying edits.
        strip: StripState,
        /// Updated auto-shift flag after applying edits.
        auto_shift: bool,
        /// Active undo state after applying edits.
        undo: Option<UndoInfo>,
        /// Origin reason of this async edit.
        reason: AsyncEditReason,
    },
    /// Emoji search or contextual recommendation results.
    EmojiResults {
        /// Search query string (empty when `for_message == true`).
        query: String,
        /// True when results were computed from message context rather than search text.
        for_message: bool,
        /// Ranked emoji result items.
        results: Vec<EmojiResultItem>,
        /// True when results came from the neural LM rather than local catalog matching.
        from_lm: bool,
        /// End-to-end query latency in milliseconds.
        timing_ms: f64,
    },
    /// Dictation lifecycle, RMS meter, partial transcript, or final timing update.
    Dictation {
        /// Current dictation phase.
        phase: DictationPhase,
        /// Latest partial transcript text while recording/finishing.
        partial: String,
        /// Elapsed audio duration in milliseconds.
        elapsed_ms: u64,
        /// Normalized RMS level meter in `[0.0, 1.0]`.
        meter: f32,
        /// Optional encoder weight load progress in `[0.0, 1.0]`.
        loading_progress: Option<f32>,
        /// Error message when `phase == DictationPhase::Error`.
        error: Option<String>,
        /// Final stage timing breakdown when dictation completes.
        timing: Option<DictationTiming>,
    },
    /// Background model/asset loading status and memory telemetry snapshot.
    EngineStatus {
        /// Current engine lifecycle state.
        state: EngineState,
        /// Optional load stage label.
        stage: Option<String>,
        /// Bytes loaded so far.
        loaded_bytes: u64,
        /// Total bytes expected to load.
        total_bytes: u64,
        /// Active model identifier, if loaded.
        model_id: Option<String>,
        /// All currently resident tiny/single model identifiers.
        loaded_models: Vec<String>,
        /// Compute backend name (`"neon"` or `"scalar"`).
        backend: Option<String>,
        /// Active compute thread count.
        threads: u32,
        /// Restricted kept output-head token count, if active.
        kept_tokens: Option<u32>,
        /// True when dictation audio encoder assets are installed.
        dictation_available: bool,
        /// Estimated resident weight/cache memory in bytes.
        memory_bytes: u64,
        /// Error description when `state == EngineState::Failed`.
        error: Option<String>,
    },
    /// Language selection or automatic language detection changed.
    LanguagesUpdated {
        /// Active ordered language codes.
        selected: Vec<String>,
        /// Currently detected sticky language, if any.
        detected: Option<String>,
        /// Updated space-bar language segments.
        space_label: Vec<SpaceLabelPart>,
    },
}

/// Typed functional key action exposed across UniFFI and parsed from layout specs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, uniffi::Enum)]
#[serde(rename_all = "snake_case")]
pub enum KeyAction {
    /// Toggle Shift or Caps Lock.
    Shift,
    /// Delete backwards or undo a recent autocorrection.
    Backspace,
    /// Word separator / cursor-drag bar.
    Space,
    /// Return or IME editor action.
    Enter,
    /// Switch to another keyboard layer.
    Layer,
    /// Open or close the emoji picker.
    Emoji,
}

/// Structural role and payload of one placed key in [`LayoutKeyInfo`].
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum LayoutKeyRole {
    /// Character insertion key.
    Char {
        /// Character label displayed and typed by this key.
        ch: String,
        /// Optional top-right corner hint glyph.
        hint: Option<String>,
        /// True if additional long-press accents or actions exist beyond `hint`.
        has_alts: bool,
    },
    /// Functional action key.
    Action {
        /// Semantic action performed by this key.
        action: KeyAction,
        /// Target layer identifier for [`KeyAction::Layer`].
        to: Option<String>,
        /// Custom action display label overriding the default icon.
        label: Option<String>,
    },
    /// Non-interactive horizontal spacer gap.
    Gap,
}

/// One placed key in `LayoutResponse`.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct LayoutKeyInfo {
    /// Key role and role-specific metadata.
    pub role: LayoutKeyRole,
    /// Key width in standard key-width units.
    pub width: f32,
    /// Left edge in key-width units.
    pub x0: f32,
    /// Right edge in key-width units.
    pub x1: f32,
    /// Horizontal centre in key-width units.
    pub cx: f32,
    /// Vertical centre in row units.
    pub cy: f32,
}

/// Response to `ImeSession::layout`.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct LayoutResponse {
    /// Layer identifier.
    pub name: String,
    /// Rows of placed keys from top to bottom.
    pub rows: Vec<Vec<LayoutKeyInfo>>,
}

/// Semantic action triggered by a long-press popup entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, uniffi::Enum)]
#[serde(rename_all = "snake_case")]
pub enum PopupAction {
    /// Launch voice dictation.
    Dictate,
}

/// One cell in a long-press popup (`ImeSession::longpress`).
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct PopupEntry {
    /// Displayed glyph or action icon.
    pub text: String,
    /// Optional semantic popup action (`None` inserts `text`).
    pub action: Option<PopupAction>,
}

/// One language entry in `LanguagesResponse`.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct LanguageCatalogEntry {
    /// ISO language code (`"en"`, `"ro"`, etc.).
    pub code: String,
    /// English language name.
    pub name: String,
    /// Endonym in the target language.
    pub native: String,
    /// Short space-bar badge (`"EN"`, `"RO"`).
    pub short: String,
    /// True if a prediction/glide lexicon is supported for this language.
    pub has_lexicon: bool,
}

/// Response to `ImeSession::languages`.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct LanguagesResponse {
    /// Full catalog of supported languages.
    pub catalog: Vec<LanguageCatalogEntry>,
    /// Ordered active language selection (primary first).
    pub selected: Vec<String>,
    /// Currently detected active language, if any.
    pub detected: Option<String>,
    /// Formatted space-bar indicator segments.
    pub space_label: Vec<SpaceLabelPart>,
}

/// One emoji category in `EmojiCatalogResponse`.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EmojiCatalogGroup {
    /// Category slug (`"smileys"`, `"people"`, etc.).
    pub id: String,
    /// Localized/display category name.
    pub name: String,
    /// Representative emoji icon.
    pub icon: String,
}

/// One emoji item in `EmojiCatalogResponse`.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EmojiCatalogItem {
    /// Base tone-free emoji sequence.
    pub emoji: String,
    /// Preferred display sequence (incorporating remembered skin tone).
    pub display: String,
    /// Category identifier matching [`EmojiCatalogGroup::id`].
    pub group: String,
    /// CLDR short name.
    pub name: String,
    /// True when Fitzpatrick skin-tone variants are available.
    pub has_tones: bool,
}

/// Response to `ImeSession::emoji_catalog`.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EmojiCatalogResponse {
    /// Non-empty emoji categories in catalog order.
    pub groups: Vec<EmojiCatalogGroup>,
    /// Supported base emoji entries in catalog order.
    pub items: Vec<EmojiCatalogItem>,
    /// Recently inserted emoji (most recent first).
    pub recents: Vec<String>,
}

/// One skin-tone cell returned by `ImeSession::emoji_tones` (`row 0` = bottom, next to finger).
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct EmojiToneCell {
    /// Tone-modified or base emoji string.
    pub emoji: String,
    /// Zero-based popup column index.
    pub col: u8,
    /// Zero-based popup row index (`0` = bottom row).
    pub row: u8,
}

/// Response to `ImeSession::diagnostics`.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct DiagnosticsResponse {
    /// Active compute backend (`"neon"` or `"scalar"`).
    pub backend: String,
    /// Active compute thread count.
    pub threads: u32,
    /// Loaded active model identifier, if any.
    pub model_id: Option<String>,
    /// Loaded tiny/single model identifiers.
    pub loaded_models: Vec<String>,
    /// Languages with loaded prediction lexicons.
    pub loaded_lexicons: Vec<String>,
    /// Languages with loaded geometric glide lexicons.
    pub loaded_glide_lexicons: Vec<String>,
    /// True when the dictation audio encoder is resident in memory.
    pub dictation_loaded: bool,
    /// Estimated resident memory usage in bytes.
    pub memory_bytes: u64,
    /// Median worker prediction latency in milliseconds.
    pub predict_p50_ms: f64,
    /// 95th-percentile worker prediction latency in milliseconds.
    pub predict_p95_ms: f64,
    /// Median synchronous foreground action latency in microseconds.
    pub foreground_p50_us: u32,
    /// Total completed prediction requests in this session.
    pub predict_count: u64,
}

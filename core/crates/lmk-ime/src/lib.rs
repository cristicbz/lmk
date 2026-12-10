#![doc = include_str!("../README.md")]

uniffi::setup_scaffolding!();

pub(crate) mod client_text;
pub(crate) mod dictation_dsp;
pub(crate) mod editor;
pub(crate) mod emoji_client;
pub(crate) mod gesture;
pub(crate) mod glide;
pub(crate) mod lang_router;
pub(crate) mod layout;
pub mod protocol;
pub(crate) mod session;
pub(crate) mod strip;
pub(crate) mod taps;
pub(crate) mod worker;

/// Integration harness utilities and worker/geometry types for external tests and benchmarks.
pub mod harness {
    pub use crate::client_text::fixed_capital;
    #[cfg(feature = "testing")]
    pub use crate::dictation_dsp::float_to_i16;
    pub use crate::gesture::GlidePoint;
    pub use crate::glide::{
        DEFAULT_GLIDE, GLIDE_WORDS, GlideCandidate, GlideDecoding, GlideIndex, GlideKey, GlideParams, GlideTiming,
        UpperMode, decode_glide,
    };
    pub use crate::layout::{
        KeyGeom, KeyKind, KeySpec, LayerGeom, Layout, LongpressActionItem, LongpressItem, layer_geometry,
    };
    pub use crate::worker::{
        ControlOp, DictationFinalResult, EmojiJobResult, EmojiSubmission, EngineStatusSnapshot, EngineWorker,
        LoadedAssets, PredictJobResult, PredictSubmission, StateKey, WorkerInit, WorkerSink, detect_big_mid_cpus,
        detect_mobile_threads, resolve_and_init_threads,
    };
}

pub use protocol::{
    ActionOutcome, AsyncEditReason, AutoCapMode, BarGeom, CharCentre, DiagnosticsResponse, DictationOptions,
    DictationPhase, DictationTiming, EditOp, EditorFlags, EditorSnapshot, EmojiCatalogGroup, EmojiCatalogItem,
    EmojiCatalogResponse, EmojiMode, EmojiQueryState, EmojiResultItem, EmojiToneCell, EngineState, FallbackKey,
    GlideSample, HapticCue, ImeAction, ImeError, ImeEvent, KeyAction, LanguageCatalogEntry, LanguagesResponse,
    LayoutKeyInfo, LayoutKeyRole, LayoutMetrics, LayoutResponse, ModelSource, PopupAction, PopupEntry, PredictTiming,
    RuntimeConfig, SequencedAsyncEdit, SessionConfig, ShiftMode, SpaceLabelPart, StripMode, StripSlot, StripSlotKind,
    StripState, TapSrc, TouchInput, UndoInfo, UndoKind,
};
pub use session::{FnListener, ImeListener, ImeSession, LATE_AUTOCORRECT_MS};

//! Headless IME session orchestrating editing, prediction strip, glide, emoji, and dictation.

mod actions;
mod dictation;
mod emoji;
mod events;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use lmk_search::PredictReply;

use crate::editor::{Editor, PendingCorrection};
use crate::emoji_client::{EmojiCatalogData, EmojiIndex, QueryEditor, RECENTS_MAX, Recents, ToneMemory};
use crate::gesture::GlideTracker;
use crate::glide::{GLIDE_WORDS, GlideDecoding, GlideLexicons};
use crate::layout::{
    HINT_ROWS, LETTERS_LAYER, LanguageCatalog, LayerGeom, Layout, PopupContext, build_layout_response, layer_geometry,
    popup_entries, sanitize_selection, selected_letters, space_label_parts, symbol_hints,
};
use crate::protocol::{
    BarGeom, CharCentre, DiagnosticsResponse, EditorFlags, EmojiCatalogResponse, EmojiMode, EmojiToneCell, EngineState,
    ImeError, ImeEvent, LanguagesResponse, LayoutMetrics, LayoutResponse, ModelSource, PopupEntry, RuntimeConfig,
    SequencedAsyncEdit, SessionConfig, SpaceLabelPart,
};
use crate::strip::Slots;
use crate::taps::{Tap, TouchV2};
use crate::worker::{
    ControlOp, EngineStatusSnapshot, EngineWorker, StateKey, WorkerInit, WorkerSink, resolve_and_init_threads,
};

/// Maximum time a late autocorrect/merge decision stays pinned after space/punctuation.
pub const LATE_AUTOCORRECT_MS: u64 = 1000;

const LATENCY_RING_CAP: usize = 128;
pub(super) const MAX_UNACKED_ASYNC_EDITS: usize = 32;

/// Asynchronous event callback implemented by foreign Kotlin code or Rust test collectors.
#[uniffi::export(callback_interface)]
pub trait ImeListener: Send + Sync {
    /// Delivers a single asynchronous [`ImeEvent`] to the host listener.
    fn on_event(&self, event: ImeEvent);
}

impl<T: ImeListener + 'static> ImeListener for Arc<T> {
    fn on_event(&self, event: ImeEvent) {
        (**self).on_event(event);
    }
}

/// Rust adapter wrapping any `Fn(ImeEvent)` closure as an [`ImeListener`].
pub struct FnListener<F>(pub F);

impl<F> std::fmt::Debug for FnListener<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FnListener").finish_non_exhaustive()
    }
}

impl<F> ImeListener for FnListener<F>
where
    F: Fn(ImeEvent) + Send + Sync + 'static,
{
    fn on_event(&self, event: ImeEvent) {
        (self.0)(event);
    }
}

/// Top-level IME session owning foreground state and the background `lmk-engine` worker.
#[derive(uniffi::Object)]
pub struct ImeSession {
    inner: Arc<SessionInner>,
}

impl std::fmt::Debug for ImeSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImeSession").finish_non_exhaustive()
    }
}

impl Drop for ImeSession {
    fn drop(&mut self) {
        if let Some(worker) = self.inner.worker.get() {
            worker.shutdown();
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct MergeTracker {
    pub(super) context: String,
    pub(super) taps: Vec<Tap>,
    pub(super) press: Tap,
    pub(super) start: usize,
    pub(super) expect: String,
}

#[derive(Clone, Debug)]
pub(super) struct LateDecision {
    pub(super) mark: PendingCorrection,
    pub(super) key: StateKey,
    pub(super) seq: u64,
    pub(super) merge: Option<MergeTracker>,
}

#[derive(Clone, Debug)]
pub(super) struct PendingGlideRank {
    pub(super) seq: u64,
    pub(super) key: String,
    pub(super) decoding: GlideDecoding,
    pub(super) picked: bool,
}

pub(super) struct SessionInner {
    pub(super) state: Mutex<SessionState>,
    pub(super) listener: Arc<dyn ImeListener>,
    pub(super) worker: OnceLock<EngineWorker>,
}

pub(super) struct SessionState {
    pub(super) layout: Layout,
    pub(super) layers: HashMap<String, LayerGeom>,
    pub(super) hints: HashMap<String, String>,
    pub(super) catalog: LanguageCatalog,
    pub(super) languages: Vec<String>,
    pub(super) accent_letters: Option<HashSet<String>>,
    pub(super) detected: Option<String>,
    pub(super) space_label: Vec<SpaceLabelPart>,

    pub(super) aspect: f32,
    pub(super) space_bar_override: Option<BarGeom>,
    pub(super) char_centres_override: Option<Vec<CharCentre>>,

    pub(super) editor: Editor,
    pub(super) flags: EditorFlags,
    pub(super) touch_v2_enabled: bool,
    pub(super) touch_v2: TouchV2,
    pub(super) allow_ac_completions: bool,
    pub(super) debug: bool,

    pub(super) reply: Option<PredictReply>,
    pub(super) reply_key: Option<StateKey>,
    pub(super) reply_word: String,
    pub(super) reply_context: Option<String>,
    pub(super) reply_languages_gen: u64,
    pub(super) languages_gen: u64,
    pub(super) slots: Slots,
    pub(super) last_sent_key: Option<StateKey>,
    pub(super) last_predict_ctx: Option<String>,
    pub(super) last_predict_langs: Vec<String>,
    pub(super) inflight_predict_key: Option<StateKey>,
    pub(super) inflight_predict_gen: u64,
    pub(super) latest_predict_gen: u64,

    pub(super) input_gen: u64,
    pub(super) state_seq: u64,
    pub(super) next_async_seq: u64,
    pub(super) unacked_async_edits: VecDeque<SequencedAsyncEdit>,
    pub(super) last_action_ms: i64,

    pub(super) merge_info: Option<MergeTracker>,
    pub(super) late: Option<LateDecision>,

    pub(super) glide_tracker: Option<GlideTracker>,
    pub(super) glide_lexicons: GlideLexicons,
    pub(super) glide_rank: Option<PendingGlideRank>,
    pub(super) glide_seq: u64,
    pub(super) glided_word: Option<String>,
    pub(super) glide_alternatives: Vec<String>,

    pub(super) emoji_mode: EmojiMode,
    pub(super) emoji_query: QueryEditor,
    pub(super) emoji_recents: Recents,
    pub(super) emoji_tones: ToneMemory,
    pub(super) emoji_catalog_data: Option<EmojiCatalogData>,
    pub(super) emoji_index: Option<EmojiIndex>,
    pub(super) emoji_req_seq: u64,

    dictation: dictation::DictationSession,

    pub(super) engine_status: EngineStatusSnapshot,
    pub(super) predict_latencies_ms: VecDeque<f64>,
    pub(super) foreground_latencies_us: VecDeque<u32>,
    pub(super) predict_count: u64,
}

impl SessionState {
    pub(super) fn record_foreground_us(&mut self, us: u32) {
        if self.foreground_latencies_us.len() >= LATENCY_RING_CAP {
            self.foreground_latencies_us.pop_front();
        }
        self.foreground_latencies_us.push_back(us);
    }

    pub(super) fn record_predict_ms(&mut self, ms: f64) {
        if self.predict_latencies_ms.len() >= LATENCY_RING_CAP {
            self.predict_latencies_ms.pop_front();
        }
        self.predict_latencies_ms.push_back(ms);
        self.predict_count += 1;
    }
}

#[cfg(target_os = "android")]
fn init_android_logger() {
    static LOG_INIT: std::sync::Once = std::sync::Once::new();
    LOG_INIT.call_once(|| {
        android_logger::init_once(
            android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("lmk-ime"),
        );
    });
}

#[uniffi::export]
impl ImeSession {
    /// Creates a session and spawns the `lmk-engine` worker thread.
    #[uniffi::constructor]
    pub fn new(config: SessionConfig, listener: Box<dyn ImeListener>) -> Result<Arc<Self>, ImeError> {
        #[cfg(target_os = "android")]
        init_android_logger();

        let layout = Layout::from_json(&config.layout_json).map_err(|reason| ImeError::InvalidLayout { reason })?;
        let mut layers = HashMap::new();
        for name in layout.layers.keys() {
            let geom = layer_geometry(&layout, name).map_err(|reason| ImeError::InvalidLayout { reason })?;
            layers.insert(name.clone(), geom);
        }
        let hints = symbol_hints(&layout, LETTERS_LAYER, HINT_ROWS);
        let catalog = LanguageCatalog::from_json(&config.languages_json)
            .map_err(|reason| ImeError::InvalidLanguages { reason })?;
        let base_lexicons = lmk_core::Lexicons::from_meta_json(config.languages_json.as_bytes())
            .map_err(|reason| ImeError::InvalidLanguages { reason })?;
        let languages = sanitize_selection(&config.languages, &catalog.languages, &catalog.default);
        let accent_letters = selected_letters(&catalog.languages, &languages);
        let space_label = space_label_parts(&languages, &catalog.languages, None, 4);
        let threads = resolve_and_init_threads(config.threads);
        let emoji_catalog_data = config
            .emoji_catalog_json
            .as_deref()
            .map(EmojiCatalogData::from_json)
            .transpose()
            .map_err(|reason| ImeError::InvalidEmojiCatalog { reason: reason.to_string() })?;
        let emoji_order = emoji_catalog_data.as_ref().map_or_else(Vec::new, EmojiCatalogData::order);
        let emoji_index = emoji_catalog_data.as_ref().map(EmojiIndex::new);
        let backend_name = lmk_model::backend_name().to_string();

        let initial_status = EngineStatusSnapshot {
            state: EngineState::Unloaded,
            stage: None,
            loaded_bytes: 0,
            total_bytes: 0,
            model_id: None,
            has_neural_lm: false,
            loaded_models: Vec::new(),
            backend: backend_name,
            threads: u32::try_from(threads).unwrap_or(u32::MAX),
            kept_tokens: None,
            dictation_available: false,
            dictation_loaded: false,
            memory_bytes: 0,
            loaded_lexicons: Vec::new(),
            error: None,
        };

        let emoji_recents = Recents::from_items(config.emoji_recents, RECENTS_MAX);
        let emoji_tones = ToneMemory::from_map(config.emoji_tones);
        let glide_lexicons = GlideLexicons::new(config.lexicons_dir.clone().map(PathBuf::from), GLIDE_WORDS);

        let state = SessionState {
            layout,
            layers,
            hints,
            catalog,
            languages: languages.clone(),
            accent_letters,
            detected: None,
            space_label,
            aspect: if config.aspect > 0.0 { config.aspect } else { 1.35 },
            space_bar_override: None,
            char_centres_override: None,
            editor: Editor::default(),
            flags: EditorFlags::default(),
            touch_v2_enabled: config.touch_v2,
            touch_v2: TouchV2::default(),
            allow_ac_completions: config.allow_ac_completions,
            debug: config.debug,
            reply: None,
            reply_key: None,
            reply_word: String::new(),
            reply_context: None,
            reply_languages_gen: 0,
            languages_gen: 0,
            slots: [None, None, None],
            last_sent_key: None,
            last_predict_ctx: None,
            last_predict_langs: Vec::new(),
            inflight_predict_key: None,
            inflight_predict_gen: 0,
            latest_predict_gen: 0,
            input_gen: 0,
            state_seq: 0,
            next_async_seq: 0,
            unacked_async_edits: VecDeque::with_capacity(MAX_UNACKED_ASYNC_EDITS),
            last_action_ms: 0,
            merge_info: None,
            late: None,
            glide_tracker: None,
            glide_lexicons,
            glide_rank: None,
            glide_seq: 0,
            glided_word: None,
            glide_alternatives: Vec::new(),
            emoji_mode: EmojiMode::Off,
            emoji_query: QueryEditor::new(),
            emoji_recents,
            emoji_tones,
            emoji_catalog_data,
            emoji_index,
            emoji_req_seq: 0,
            dictation: dictation::DictationSession::default(),
            engine_status: initial_status,
            predict_latencies_ms: VecDeque::with_capacity(LATENCY_RING_CAP),
            foreground_latencies_us: VecDeque::with_capacity(LATENCY_RING_CAP),
            predict_count: 0,
        };

        let inner =
            Arc::new(SessionInner { state: Mutex::new(state), listener: Arc::from(listener), worker: OnceLock::new() });

        let worker_init = WorkerInit {
            base_lexicons,
            lexicon_codes: inner.state.lock().unwrap_or_else(PoisonError::into_inner).catalog.lexicon_codes(),
            initial_languages: languages,
            lexicons_dir: config.lexicons_dir.map(PathBuf::from),
            emoji_order,
            emoji_keywords_dir: config.emoji_keywords_dir.map(PathBuf::from),
            initial_model: config.model,
            threads,
        };

        let sink = Arc::new(events::SessionWorkerSink(Arc::downgrade(&inner)));
        let worker = EngineWorker::spawn(worker_init, sink).map_err(|reason| ImeError::Engine { reason })?;
        let _ = inner.worker.set(worker);

        Ok(Arc::new(Self { inner }))
    }

    /// Deterministically shuts down and joins the background `lmk-engine` worker thread.
    pub fn shutdown(&self) {
        if let Some(worker) = self.inner.worker.get() {
            worker.shutdown();
        }
    }

    /// Updates measured keyboard aspect ratio and optional key/space-bar geometry overrides.
    pub fn set_layout_metrics(&self, metrics: LayoutMetrics) {
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        if metrics.aspect > 0.0 {
            st.aspect = metrics.aspect;
        }
        if metrics.layer == LETTERS_LAYER {
            st.space_bar_override = metrics.space_bar;
            st.char_centres_override = metrics.char_centres;
        }
    }

    /// Updates ordered selected languages (primary first), reloading lexicons and glide indexes.
    pub fn set_languages(&self, languages: &[String]) {
        let ev_opt = {
            let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            let worker = self.worker();
            let next = sanitize_selection(languages, &st.catalog.languages, &st.languages);
            if next == st.languages {
                None
            } else {
                st.languages.clone_from(&next);
                st.languages_gen += 1;
                st.accent_letters = selected_letters(&st.catalog.languages, &st.languages);
                if st.detected.as_ref().is_some_and(|d| !st.languages.contains(d)) {
                    st.detected = None;
                }
                st.space_label = space_label_parts(&st.languages, &st.catalog.languages, st.detected.as_deref(), 4);
                worker.send_control(ControlOp::SetLanguages(next.clone()));
                st.last_sent_key = None;
                if st.flags.predictions_enabled {
                    st.schedule_predict(worker, true);
                }
                Some(ImeEvent::LanguagesUpdated {
                    selected: next,
                    detected: st.detected.clone(),
                    space_label: st.space_label.clone(),
                })
            }
        };
        if let Some(ev) = ev_opt {
            self.inner.listener.on_event(ev);
        }
    }

    /// Applies partial runtime tuning toggles (`touch_v2`, `allow_ac_completions`, `debug`, `threads`).
    pub fn set_config(&self, config: RuntimeConfig) {
        let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        let worker = self.worker();
        if let Some(v) = config.touch_v2 {
            st.touch_v2_enabled = v;
        }
        if let Some(v) = config.allow_ac_completions {
            st.allow_ac_completions = v;
        }
        if let Some(v) = config.debug {
            st.debug = v;
        }
        if let Some(t) = config.threads {
            worker.send_control(ControlOp::SetThreads(t));
        }
        st.recompute_strip();
    }

    /// Asynchronously loads or hot-swaps a model package on the engine worker thread.
    pub fn load_model(&self, source: ModelSource) {
        self.worker().send_control(ControlOp::LoadModel(source));
    }

    /// Drops resident dictation weights and any non-primary cached tiny models on `onTrimMemory`.
    pub fn trim_memory(&self) {
        self.worker().send_control(ControlOp::TrimMemory);
    }

    /// Updates lexicon and/or emoji keyword directories after downloads complete.
    pub fn set_asset_dirs(&self, lexicons_dir: Option<String>, emoji_keywords_dir: Option<String>) {
        if let Some(ref d) = lexicons_dir {
            let mut st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
            st.glide_lexicons.set_dir(Some(PathBuf::from(d)));
        }
        self.worker().send_control(ControlOp::SetAssetDirs { lexicons_dir, emoji_keywords_dir });
    }

    /// Returns placed geometry, corner hints, and accent dots for `layer`.
    pub fn layout(&self, layer: String) -> Result<LayoutResponse, ImeError> {
        let st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(geom) = st.layers.get(&layer) else {
            return Err(ImeError::UnknownLayer { layer });
        };
        let ctx = PopupContext { layout: &st.layout, hints: &st.hints, letters: st.accent_letters.as_ref() };
        Ok(build_layout_response(geom, &ctx))
    }

    /// Returns language-filtered long-press popup entries for key `ch` on `layer`.
    pub fn longpress(&self, layer: &str, ch: &str, upper: bool) -> Vec<PopupEntry> {
        let st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        let ctx = PopupContext { layout: &st.layout, hints: &st.hints, letters: st.accent_letters.as_ref() };
        popup_entries(&ctx, layer, ch, upper)
    }

    /// Returns the language catalog, active selection, detected language, and space-bar label.
    pub fn languages(&self) -> LanguagesResponse {
        let st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        LanguagesResponse {
            catalog: st.catalog.languages.iter().map(crate::layout::LanguageInfo::to_catalog_entry).collect(),
            selected: st.languages.clone(),
            detected: st.detected.clone(),
            space_label: st.space_label.clone(),
        }
    }

    /// Returns the emoji catalog (filtered to `max_version` if specified), tones, and recents.
    pub fn emoji_catalog(&self, max_version: Option<f32>) -> EmojiCatalogResponse {
        self.inner.state.lock().unwrap_or_else(PoisonError::into_inner).emoji_catalog_response(max_version)
    }

    /// Returns skin-tone popup cells for `emoji` (`row 0` = bottom, empty if no tones).
    pub fn emoji_tones(&self, emoji: &str) -> Vec<EmojiToneCell> {
        self.inner.state.lock().unwrap_or_else(PoisonError::into_inner).emoji_tones_for(emoji)
    }

    /// Returns live engine backend, thread count, memory, loaded lexicons, and latency stats.
    pub fn diagnostics(&self) -> DiagnosticsResponse {
        let st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        let (p50_ms, p95_ms) = percentiles_f64(&st.predict_latencies_ms);
        let fg_p50 = median_u32(&st.foreground_latencies_us);
        DiagnosticsResponse {
            backend: st.engine_status.backend.clone(),
            threads: st.engine_status.threads,
            model_id: st.engine_status.model_id.clone(),
            loaded_models: st.engine_status.loaded_models.clone(),
            loaded_lexicons: st.engine_status.loaded_lexicons.clone(),
            loaded_glide_lexicons: st.glide_lexicons.loaded_codes().into_iter().map(str::to_owned).collect(),
            dictation_loaded: st.engine_status.dictation_loaded,
            memory_bytes: st.engine_status.memory_bytes,
            predict_p50_ms: p50_ms,
            predict_p95_ms: p95_ms,
            foreground_p50_us: fg_p50,
            predict_count: st.predict_count,
        }
    }
}

impl ImeSession {
    pub(super) fn worker(&self) -> &EngineWorker {
        self.inner.worker.get().expect("worker initialized in ImeSession::new")
    }

    /// Snapshot of current shadow text and UTF-8 caret used by integration harnesses and tests.
    #[cfg(feature = "testing")]
    pub fn debug_editor_snapshot(&self) -> (String, usize) {
        let st = self.inner.state.lock().unwrap_or_else(PoisonError::into_inner);
        (st.editor.text().to_string(), st.editor.caret())
    }
}

fn percentiles_f64(ring: &VecDeque<f64>) -> (f64, f64) {
    if ring.is_empty() {
        return (0.0, 0.0);
    }
    let mut v: Vec<f64> = ring.iter().copied().collect();
    v.sort_by(f64::total_cmp);
    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    let p50 = v[v.len() / 2];
    let p95 = v[((v.len() - 1) * 95) / 100];
    (r2(p50), r2(p95))
}

fn median_u32(ring: &VecDeque<u32>) -> u32 {
    if ring.is_empty() {
        return 0;
    }
    let mut v: Vec<u32> = ring.iter().copied().collect();
    v.sort_unstable();
    let idx = (v.len() - 1).div_ceil(2);
    v[idx]
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::dictation::DictationState;
    use super::events::SessionWorkerSink;
    use super::*;
    use crate::dictation_dsp::{DICTATION_RATE, Resampler};
    use crate::protocol::{
        AsyncEditReason, DictationPhase, DictationTiming, EditorSnapshot, ImeAction, PredictTiming, TapSrc, TouchInput,
    };
    use crate::taps::exact_tap;
    use crate::worker::DictationFinalResult;
    use crate::worker::PredictJobResult;

    struct EventLog(Mutex<Vec<ImeEvent>>);

    impl EventLog {
        fn new() -> Arc<Self> {
            Arc::new(Self(Mutex::new(Vec::new())))
        }
        fn drain(&self) -> Vec<ImeEvent> {
            std::mem::take(&mut *self.0.lock().unwrap())
        }
    }

    impl ImeListener for EventLog {
        fn on_event(&self, event: ImeEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    fn shared_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared")
    }

    fn make_test_session(allow_ac_completions: bool, languages: Vec<String>) -> (Arc<ImeSession>, Arc<EventLog>) {
        let shared = shared_dir();
        let layout_json = std::fs::read_to_string(shared.join("layout.json")).expect("layout.json");
        let languages_json = std::fs::read_to_string(shared.join("languages.json")).expect("languages.json");
        let log = EventLog::new();
        let session = ImeSession::new(
            SessionConfig {
                layout_json,
                languages_json,
                languages,
                aspect: 1.35,
                emoji_catalog_json: None,
                lexicons_dir: None,
                emoji_keywords_dir: None,
                emoji_recents: vec![],
                emoji_tones: HashMap::new(),
                model: ModelSource::LexiconOnly,
                threads: 1,
                touch_v2: true,
                allow_ac_completions,
                debug: false,
            },
            Box::new(log.clone()),
        )
        .expect("create session");
        (session, log)
    }

    fn snap(before: &str) -> EditorSnapshot {
        let u16_len = u32::try_from(before.encode_utf16().count()).unwrap();
        EditorSnapshot {
            before_cursor: before.to_string(),
            selected: String::new(),
            after_cursor: String::new(),
            sel_start_utf16: u16_len,
            sel_end_utf16: u16_len,
        }
    }

    fn dummy_timing() -> DictationTiming {
        DictationTiming {
            audio_ms: 1000.0,
            partials: 0,
            final_ms: 10.0,
            total_ms: 10.0,
            mel_ms: 1.0,
            conv_ms: 1.0,
            encoder_ms: 1.0,
            prefill_ms: 1.0,
            decode_ms: 1.0,
        }
    }

    fn cand(text: &str) -> lmk_core::Candidate {
        lmk_core::Candidate { text: text.into(), lead: String::new(), lm: 0.0, spatial: 0.0, full: 0.0, end: 0.0 }
    }

    fn test_reply(
        language: &str,
        suggestions: Vec<lmk_core::Candidate>,
        merge: Option<(&str, f64)>,
    ) -> lmk_search::PredictReply {
        lmk_search::PredictReply {
            mode: lmk_core::text::Mode::Words,
            language: language.into(),
            suggestions,
            literal: None,
            autocorrect: None,
            merge: merge.map(|(t, m)| lmk_search::PredictMerge { text: t.into(), margin: m }),
            merge_evaluated: false,
            explain: None,
            candidates: None,
            timing: lmk_search::PredictTimingInfo {
                total_ms: 0.0,
                prefill_ms: 0.0,
                search_ms: 0.0,
                steps: 0,
                beams: 0,
                cache_hit: false,
                work: lmk_search::Work::default(),
                fused: None,
            },
        }
    }

    #[test]
    fn invalid_emoji_catalog_returns_typed_error() {
        let shared = shared_dir();
        let layout_json = std::fs::read_to_string(shared.join("layout.json")).expect("layout.json");
        let languages_json = std::fs::read_to_string(shared.join("languages.json")).expect("languages.json");
        let log = EventLog::new();
        let err = ImeSession::new(
            SessionConfig {
                layout_json,
                languages_json,
                languages: vec!["en".into()],
                aspect: 1.35,
                emoji_catalog_json: Some("{not valid json".into()),
                lexicons_dir: None,
                emoji_keywords_dir: None,
                emoji_recents: vec![],
                emoji_tones: HashMap::new(),
                model: ModelSource::LexiconOnly,
                threads: 1,
                touch_v2: true,
                allow_ac_completions: false,
                debug: false,
            },
            Box::new(log),
        )
        .unwrap_err();
        assert!(matches!(err, ImeError::InvalidEmojiCatalog { .. }), "got {err:?}");
    }

    #[test]
    fn c4_field_change_and_finish_input_cancel_dictation_wipe_text_and_drop_stale_callbacks() {
        let (session, log) = make_test_session(false, vec!["en".into()]);
        let out_a = session.start_input(&snap("secret field"), EditorFlags::default());
        let field_a_gen = out_a.input_gen;

        let dict_id = {
            let mut st = session.inner.state.lock().unwrap();
            st.engine_status.dictation_available = true;
            st.engine_status.dictation_loaded = true;
            st.dictation.state = DictationState::Recording {
                started: Instant::now(),
                resampler: Resampler::new(DICTATION_RATE, DICTATION_RATE),
                partial: String::new(),
                last_meter: 0.0,
                last_sec: 0,
                audio_samples: 0,
            };
            st.dictation.id = 7;
            st.dictation.id
        };
        let _ = log.drain();

        let pw_flags = EditorFlags { predictions_enabled: false, autocorrect_enabled: false, ..EditorFlags::default() };
        let out_b = session.start_input(&snap(""), pw_flags);
        assert!(out_b.input_gen > field_a_gen);
        let events = log.drain();
        assert!(
            events.iter().any(|e| matches!(e, ImeEvent::Dictation { phase: DictationPhase::Idle, .. })),
            "start_input must emit Dictation::Idle when cancelling active dictation: {events:?}"
        );
        let new_dict_id = session.inner.state.lock().unwrap().dictation.id;
        assert!(new_dict_id > dict_id);

        let sink = SessionWorkerSink(Arc::downgrade(&session.inner));
        sink.on_dictation_partial(dict_id, field_a_gen, "stale partial".into());
        sink.on_dictation_final(DictationFinalResult {
            id: dict_id,
            input_gen: field_a_gen,
            text: "leaked dictation".into(),
            language: Some("en".into()),
            timing: dummy_timing(),
        });
        sink.on_dictation_final(DictationFinalResult {
            id: new_dict_id,
            input_gen: field_a_gen,
            text: "leaked via matching id".into(),
            language: Some("en".into()),
            timing: dummy_timing(),
        });
        sink.on_dictation_error(dict_id, field_a_gen, "stale err".into());
        sink.on_predict_reply(PredictJobResult {
            any_gen: 99,
            input_gen: field_a_gen,
            languages_gen: 0,
            state_key: StateKey::default(),
            context: String::new(),
            word: String::new(),
            languages: vec!["en".into()],
            reply: test_reply("en", vec![cand("stale")], None),
            timing: None,
            elapsed_ms: 1.0,
        });
        assert!(log.drain().is_empty(), "stale field-A callbacks must emit zero events");
        assert_eq!(session.debug_editor_snapshot(), (String::new(), 0));

        let out_c = session.start_input(&snap("private password"), EditorFlags::default());
        assert_eq!(session.debug_editor_snapshot(), ("private password".into(), 16));
        {
            let mut st = session.inner.state.lock().unwrap();
            st.dictation.state =
                DictationState::Finishing { started: Instant::now(), partial: String::new(), audio_samples: 0 };
        }
        let _ = log.drain();
        let fin = session.finish_input();
        assert!(fin.input_gen > out_c.input_gen);
        assert_eq!(session.debug_editor_snapshot(), (String::new(), 0));
        let fin_events = log.drain();
        assert!(fin_events.iter().any(|e| matches!(e, ImeEvent::Dictation { phase: DictationPhase::Idle, .. })));
        session.shutdown();
    }

    #[test]
    fn c5_async_edits_sequenced_replayed_until_acked_and_cleared_on_boundary() {
        let (session, log) = make_test_session(false, vec!["en".into()]);
        let start = session.start_input(&snap("hello"), EditorFlags::default());
        let cur_gen = start.input_gen;
        let dict_id = {
            let mut st = session.inner.state.lock().unwrap();
            st.dictation.state =
                DictationState::Finishing { started: Instant::now(), partial: String::new(), audio_samples: 0 };
            st.dictation.id = 3;
            st.dictation.id
        };
        let _ = log.drain();

        let sink = SessionWorkerSink(Arc::downgrade(&session.inner));
        sink.on_dictation_final(DictationFinalResult {
            id: dict_id,
            input_gen: cur_gen,
            text: "world".into(),
            language: Some("en".into()),
            timing: dummy_timing(),
        });
        let events = log.drain();
        let (async_seq, async_state_seq, async_input_gen) = events
            .iter()
            .find_map(|e| match e {
                ImeEvent::AsyncEdit { async_seq, state_seq, input_gen, reason, .. } => {
                    assert_eq!(*reason, AsyncEditReason::DictationInsert);
                    Some((*async_seq, *state_seq, *input_gen))
                }
                _ => None,
            })
            .expect("expected AsyncEdit event");
        assert_eq!(async_seq, 1);
        assert_eq!(async_input_gen, cur_gen);
        assert!(async_state_seq > start.state_seq);

        let out1 = session.act(ImeAction::ExactChar { ch: "x".into(), timestamp_ms: 100 }).expect("exact char");
        assert!(out1.state_seq > async_state_seq);
        assert_eq!(out1.input_gen, cur_gen);
        assert_eq!(out1.pending_async_edits.len(), 1);
        assert_eq!(out1.pending_async_edits[0].async_seq, 1);
        assert_eq!(out1.pending_async_edits[0].reason, AsyncEditReason::DictationInsert);

        session.ack_async_edit(1);
        let out2 = session.act(ImeAction::ExactChar { ch: "y".into(), timestamp_ms: 150 }).expect("exact char");
        assert!(out2.pending_async_edits.is_empty());
        assert!(out2.state_seq > out1.state_seq);

        {
            let mut st = session.inner.state.lock().unwrap();
            for _ in 0..40 {
                let _ = st.commit_async_edit(Vec::new(), AsyncEditReason::LateAutocorrect);
            }
            assert_eq!(st.unacked_async_edits.len(), MAX_UNACKED_ASYNC_EDITS);
            assert_eq!(st.unacked_async_edits.back().unwrap().async_seq, 41);
            assert_eq!(st.unacked_async_edits.front().unwrap().async_seq, 10);
        }

        let synced = session.sync_context(&snap("external edit"));
        assert!(synced.pending_async_edits.is_empty());

        let cur_key = session.inner.state.lock().unwrap().state_key();
        let cur_seq = synced.state_seq;
        let _ = log.drain();
        let make_reply = || PredictJobResult {
            any_gen: u64::MAX,
            input_gen: cur_gen,
            languages_gen: 0,
            state_key: cur_key,
            context: "external ".into(),
            word: "edit".into(),
            languages: vec!["en".into()],
            reply: test_reply("en", vec![cand("edit")], None),
            timing: Some(PredictTiming {
                total_ms: 1.0,
                prefill_ms: 0.0,
                step_ms: 0.0,
                search_ms: 0.0,
                rows: 0,
                ctx_tokens: 0,
                cache_hit: false,
            }),
            elapsed_ms: 1.0,
        };
        sink.on_predict_reply(make_reply());
        sink.on_predict_reply(make_reply());
        let strip_seqs: Vec<(u64, u64)> = log
            .drain()
            .into_iter()
            .filter_map(|e| match e {
                ImeEvent::StripUpdated { state_seq, input_gen, .. } => Some((state_seq, input_gen)),
                _ => None,
            })
            .collect();
        assert_eq!(strip_seqs.len(), 2);
        assert_eq!(strip_seqs[0], (cur_seq + 1, cur_gen));
        assert_eq!(strip_seqs[1], (cur_seq + 2, cur_gen));
        session.shutdown();
    }

    #[test]
    fn m7_layout_metrics_ignores_non_letters_layer_overrides() {
        let (session, _log) = make_test_session(false, vec!["en".into()]);
        let letters_bar = BarGeom { x0: 0.2, x1: 0.8, y0: 0.75, y1: 1.0 };
        let letters_centres = vec![CharCentre { ch: "a".into(), cx: 0.1, cy: 0.5 }];
        session.set_layout_metrics(LayoutMetrics {
            aspect: 1.5,
            layer: "letters".into(),
            space_bar: Some(letters_bar),
            char_centres: Some(letters_centres.clone()),
        });

        let symbols_bar = BarGeom { x0: 0.1, x1: 0.9, y0: 0.8, y1: 1.0 };
        let symbols_centres = vec![CharCentre { ch: "1".into(), cx: 0.05, cy: 0.1 }];
        session.set_layout_metrics(LayoutMetrics {
            aspect: 1.8,
            layer: "symbols".into(),
            space_bar: Some(symbols_bar),
            char_centres: Some(symbols_centres),
        });

        let st = session.inner.state.lock().unwrap();
        assert_eq!(st.aspect, 1.8, "aspect updates across layers");
        assert_eq!(st.space_bar_override, Some(letters_bar), "symbols layer must not overwrite letters space bar");
        assert_eq!(
            st.char_centres_override.as_deref(),
            Some(letters_centres.as_slice()),
            "symbols layer must not overwrite letters char centres"
        );
        drop(st);
        session.shutdown();
    }

    #[test]
    fn m8_session_config_allow_ac_completions_respected() {
        let (s_true, _) = make_test_session(true, vec!["en".into()]);
        assert!(s_true.inner.state.lock().unwrap().allow_ac_completions);
        s_true.shutdown();

        let (s_false, _) = make_test_session(false, vec!["en".into()]);
        assert!(!s_false.inner.state.lock().unwrap().allow_ac_completions);
        s_false.shutdown();
    }

    #[test]
    fn m9_emoji_mode_returned_on_action_outcome_and_reset_on_finish_input() {
        let (session, _log) = make_test_session(false, vec!["en".into()]);
        let out_grid = session.set_emoji_mode(EmojiMode::Grid);
        assert_eq!(out_grid.emoji_mode, EmojiMode::Grid);
        let out_ins = session.act(ImeAction::EmojiInsert { emoji: "😀".into() }).unwrap();
        assert_eq!(out_ins.emoji_mode, EmojiMode::Grid);
        let out_bs = session.act(ImeAction::Backspace).unwrap();
        assert_eq!(out_bs.emoji_mode, EmojiMode::Grid);
        let out_search = session.set_emoji_mode(EmojiMode::Search);
        assert_eq!(out_search.emoji_mode, EmojiMode::Search);
        let _ = session.act(ImeAction::ExactChar { ch: "c".into(), timestamp_ms: 10 }).unwrap();
        assert_eq!(session.inner.state.lock().unwrap().emoji_query.text(), "c");
        let out_switch = session.start_input(&snap("new field"), EditorFlags::default());
        assert_eq!(out_switch.emoji_mode, EmojiMode::Off);
        assert!(out_switch.emoji_query.is_none());
        assert!(session.inner.state.lock().unwrap().emoji_query.text().is_empty());
        let _ = session.set_emoji_mode(EmojiMode::Search);
        let out_fin = session.finish_input();
        assert_eq!(out_fin.emoji_mode, EmojiMode::Off);
        session.shutdown();
    }

    #[test]
    fn b5_empty_start_input_resets_detected_language_gen_stales_strip_and_merge_uses_last_action_ms() {
        let (session, log) = make_test_session(false, vec!["en".into(), "ro".into()]);
        let start = session.start_input(&snap("buna "), EditorFlags::default());
        {
            let mut st = session.inner.state.lock().unwrap();
            st.detected = Some("ro".into());
        }
        let _ = log.drain();

        let out_empty = session.start_input(&snap(""), EditorFlags::default());
        assert_eq!(session.languages().detected, None);
        let evs = log.drain();
        assert!(
            evs.iter().any(|e| matches!(e, ImeEvent::LanguagesUpdated { detected: None, .. })),
            "expected LanguagesUpdated with detected: None, got {evs:?}"
        );

        let _ = session.act(ImeAction::ExactChar { ch: "a".into(), timestamp_ms: 1000 }).unwrap();
        let (old_key, old_gen) = {
            let mut st = session.inner.state.lock().unwrap();
            (st.state_key(), st.languages_gen)
        };
        let sink = SessionWorkerSink(Arc::downgrade(&session.inner));
        sink.on_predict_reply(PredictJobResult {
            any_gen: u64::MAX,
            input_gen: out_empty.input_gen,
            languages_gen: old_gen,
            state_key: old_key,
            context: String::new(),
            word: "a".into(),
            languages: vec!["en".into(), "ro".into()],
            reply: test_reply("en", vec![cand("apple")], None),
            timing: None,
            elapsed_ms: 1.0,
        });
        assert!(!session.inner.state.lock().unwrap().strip_stale());

        session.set_languages(&["ro".into()]);
        assert!(session.inner.state.lock().unwrap().strip_stale(), "set_languages must mark prior strip stale");
        let pick = session.act(ImeAction::PickSuggestion { slot: 1 }).unwrap();
        assert!(pick.edits.is_empty(), "picking stale suggestion after language change must be a no-op");
        let _ = log.drain();
        sink.on_predict_reply(PredictJobResult {
            any_gen: u64::MAX,
            input_gen: out_empty.input_gen,
            languages_gen: old_gen,
            state_key: old_key,
            context: String::new(),
            word: "a".into(),
            languages: vec!["en".into(), "ro".into()],
            reply: test_reply("en", vec![cand("stale")], None),
            timing: None,
            elapsed_ms: 1.0,
        });
        assert!(log.drain().is_empty(), "predict reply from stale languages_gen must be dropped");

        let _ = start;
        let out_m = session.start_input(&snap("to "), EditorFlags::default());
        let _ = session
            .act(ImeAction::Touch {
                input: TouchInput {
                    layer: "letters".into(),
                    x: 0.45,
                    y: 0.45,
                    src: TapSrc::Touch,
                    upper: false,
                    on_bar: false,
                    timestamp_ms: 42_000,
                },
            })
            .unwrap();
        let (merge_key, cur_word, cur_lgen) = {
            let mut st = session.inner.state.lock().unwrap();
            let k = st.state_key();
            let w = st.editor.current_word().to_string();
            st.merge_info = Some(MergeTracker {
                context: String::new(),
                taps: vec![exact_tap('t'), exact_tap('o')],
                press: exact_tap(' '),
                start: 0,
                expect: "to ".into(),
            });
            (k, w, st.languages_gen)
        };
        sink.on_predict_reply(PredictJobResult {
            any_gen: u64::MAX,
            input_gen: out_m.input_gen,
            languages_gen: cur_lgen,
            state_key: merge_key,
            context: "to ".into(),
            word: cur_word,
            languages: vec!["ro".into()],
            reply: test_reply("ro", vec![cand("together")], Some(("together", 5.0))),
            timing: None,
            elapsed_ms: 1.0,
        });
        let merged = session.act(ImeAction::PickSuggestion { slot: 1 }).unwrap();
        assert!(!merged.edits.is_empty());
        assert_eq!(session.debug_editor_snapshot().0, "together ");

        let _ = session.act(ImeAction::Space { timestamp_ms: 42_100 }).unwrap();
        assert_eq!(
            session.debug_editor_snapshot().0,
            "together. ",
            "bold merge pick must record last_action_ms so double-space period works"
        );
        session.shutdown();
    }
}

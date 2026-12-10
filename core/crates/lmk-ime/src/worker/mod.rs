//! Dedicated `lmk-engine` worker thread: model loading, scheduling, cancellation, and idle prewarm.

pub(crate) mod affinity;
mod dictation;
mod models;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use lmk_num::SaturatingFrom;
use lmk_search::{
    EmojiReply, EmojiRequest, EngineError, PredictReply, PredictRequest, PredictTimingInfo, RankReply, RankRequest,
    qwen3,
};

pub(crate) use self::dictation::DictateOp;
use self::dictation::DictateStartArgs;
use self::models::{LoadedEngine, WorkerState};
use crate::lang_router::LanguageRouter;
use crate::protocol::{EngineState, ModelSource, PredictTiming};

pub use self::affinity::{detect_big_mid_cpus, detect_mobile_threads, resolve_and_init_threads};
pub use self::dictation::DictationFinalResult;

/// Snapshot of engine status reported to `Session` / `ImeEvent::EngineStatus` / diagnostics.
#[derive(Clone, Debug)]
pub struct EngineStatusSnapshot {
    /// Current lifecycle state (`Unloaded`, `Loading`, `Ready`, `Failed`).
    pub state: EngineState,
    /// Current load stage label (`"model"`, `"tokenizer"`, etc.).
    pub stage: Option<String>,
    /// Bytes read so far during package streaming.
    pub loaded_bytes: u64,
    /// Total expected package bytes.
    pub total_bytes: u64,
    /// Active model identifier.
    pub model_id: Option<String>,
    /// True when a neural language model is loaded (not lexicon-only fallback).
    pub has_neural_lm: bool,
    /// Loaded model identifiers in active selection order.
    pub loaded_models: Vec<String>,
    /// Active compute backend name (`"neon"`, `"scalar"`).
    pub backend: String,
    /// Active compute thread count.
    pub threads: u32,
    /// Kept output-head vocabulary size, if restricted.
    pub kept_tokens: Option<u32>,
    /// True when dictation audio encoder assets are available on disk.
    pub dictation_available: bool,
    /// True when the dictation encoder is currently resident in memory.
    pub dictation_loaded: bool,
    /// Estimated resident model memory in bytes.
    pub memory_bytes: u64,
    /// Language codes with loaded prediction lexicons.
    pub loaded_lexicons: Vec<String>,
    /// Last load failure reason when [`Self::state`] is [`EngineState::Failed`].
    pub error: Option<String>,
}

/// Compact 128-bit digest identifying `(languages, before_caret, taps)` for prediction deduplication.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateKey(u64, u64);

impl StateKey {
    /// Returns a deterministic key for external evaluation requests identified by `id`.
    pub const fn from_eval_id(id: u64) -> Self {
        Self(id, 0)
    }

    pub(crate) fn compute<'a, I>(languages: &[String], before_caret: &str, taps: I) -> Self
    where
        I: IntoIterator<Item = &'a crate::taps::Tap>,
        I::IntoIter: ExactSizeIterator,
    {
        let taps_it = taps.into_iter();
        let (mut h1, mut h2) = (0xcbf2_9ce4_8422_2325_u64, 0x9e37_79b9_7f4a_7c15_u64);
        mix_len(&mut h1, &mut h2, languages.len());
        for lang in languages {
            mix_slice(&mut h1, &mut h2, lang.as_bytes());
            mix_bytes(&mut h1, &mut h2, &[0xff]);
        }
        mix_slice(&mut h1, &mut h2, before_caret.as_bytes());
        mix_bytes(&mut h1, &mut h2, &[0xfe]);
        mix_len(&mut h1, &mut h2, taps_it.len());
        let mut utf8 = [0u8; 4];
        for tap in taps_it {
            mix_slice(&mut h1, &mut h2, tap.src.as_str().as_bytes());
            match tap.space {
                Some(sp) => {
                    mix_bytes(&mut h1, &mut h2, &[1]);
                    mix_bytes(&mut h1, &mut h2, &i64::saturating_from((sp * 1000.0).round()).to_le_bytes());
                }
                None => mix_bytes(&mut h1, &mut h2, &[0]),
            }
            mix_len(&mut h1, &mut h2, tap.keys.len());
            for &(ch, lp) in &tap.keys {
                mix_slice(&mut h1, &mut h2, ch.encode_utf8(&mut utf8).as_bytes());
                mix_bytes(&mut h1, &mut h2, &i64::saturating_from((lp * 1000.0).round()).to_le_bytes());
            }
        }
        Self(h1, h2)
    }

    pub(crate) fn compute_hist(languages: &[String], before_caret: &str, hist: &[crate::editor::HistEntry]) -> Self {
        Self::compute(languages, before_caret, hist.iter().map(|e| &e.tap))
    }
}

/// Completed prediction result returned from the engine thread to the session.
#[derive(Clone, Debug)]
pub struct PredictJobResult {
    /// Monotonic prediction sequence identifier.
    pub any_gen: u64,
    /// Input field generation active when the request was issued.
    pub input_gen: u64,
    /// Selected-languages generation active when the request was issued.
    pub languages_gen: u64,
    /// Client session state key for deduplicating stale replies.
    pub state_key: StateKey,
    /// Context text before the active word.
    pub context: String,
    /// Literal word being edited when the request was issued.
    pub word: String,
    /// Selected languages carried by the request.
    pub languages: Vec<String>,
    /// Typed prediction reply from `lmk-search`.
    pub reply: PredictReply,
    /// Worker prediction timing metrics.
    pub timing: Option<PredictTiming>,
    /// End-to-end worker execution time in milliseconds.
    pub elapsed_ms: f64,
}

/// Completed emoji search result returned from the engine thread to the session.
#[derive(Clone, Debug)]
pub struct EmojiJobResult {
    /// Monotonic emoji request sequence identifier.
    pub seq: u64,
    /// Input field generation active when the request was issued.
    pub input_gen: u64,
    /// Client deduplication key.
    pub key: String,
    /// True when queried without a search string ("for this message").
    pub for_message: bool,
    /// Typed emoji search reply from `lmk-search`.
    pub reply: EmojiReply,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: f64,
}

/// Parameters for submitting a typed prediction job to [`EngineWorker::submit_predict`].
#[derive(Clone, Debug)]
pub struct PredictSubmission {
    /// Preserves `ctx_gen` when only taps within the same word changed.
    pub same_word: bool,
    /// Active input field generation.
    pub input_gen: u64,
    /// Active languages generation.
    pub languages_gen: u64,
    /// Client deduplication key.
    pub state_key: StateKey,
    /// Literal active word string (for language routing hysteresis).
    pub word: String,
    /// Typed prediction request.
    pub req: PredictRequest,
}

/// Parameters for submitting a typed emoji search job to [`EngineWorker::submit_emoji`].
#[derive(Clone, Debug)]
pub struct EmojiSubmission {
    /// Active input field generation.
    pub input_gen: u64,
    /// Client deduplication key.
    pub key: String,
    /// True when recommending from message context alone.
    pub for_message: bool,
    /// Typed emoji request.
    pub req: EmojiRequest,
}

/// Foreground-consumed glide lexicons and parsed emoji tables loaded off-thread.
#[derive(Clone, Debug, Default)]
pub struct LoadedAssets {
    /// Pre-built glide indexes ready to install in the session.
    pub glide_lexicons: Vec<Arc<crate::glide::GlideIndex>>,
    // Localized emoji keyword tables keyed by language code.
    pub(crate) emoji_keywords: Vec<(String, Arc<crate::emoji_client::ParsedEmojiKeywords>)>,
}

/// Callback sink implemented by `ImeSession` (held weakly by the worker thread).
pub trait WorkerSink: Send + Sync + 'static {
    /// Delivers a completed typed prediction reply.
    fn on_predict_reply(&self, res: PredictJobResult);
    /// Reports a non-cancellation prediction failure.
    fn on_predict_error(&self, _any_gen: u64, _error: String) {}
    /// Delivers a completed glide `rank` reply.
    fn on_rank_reply(&self, seq: u64, input_gen: u64, key: String, reply: RankReply);
    /// Reports a non-cancellation glide `rank` failure.
    fn on_rank_error(&self, _seq: u64, _input_gen: u64, _key: String, _error: String) {}
    /// Delivers a completed emoji search reply.
    fn on_emoji_reply(&self, res: EmojiJobResult);
    /// Reports a non-cancellation emoji search failure.
    fn on_emoji_error(&self, _seq: u64, _input_gen: u64, _key: String, _error: String) {}
    /// Publishes an updated engine status snapshot.
    fn on_engine_status(&self, status: EngineStatusSnapshot);
    /// Delivers background-loaded glide lexicons and localized emoji keyword tables.
    fn on_assets_loaded(&self, _assets: LoadedAssets) {}
    /// Notifies the session that a pinned late-autocorrect deadline elapsed.
    fn on_late_deadline_expired(&self, pinned_seq: u64);
    /// Reports progress while loading the dictation audio encoder.
    fn on_dictation_loading(&self, id: u64, input_gen: u64, progress: f32);
    /// Signals that dictation model loading finished and recording began.
    fn on_dictation_recording(&self, id: u64, input_gen: u64);
    /// Emits an updated partial transcript during streaming dictation.
    fn on_dictation_partial(&self, id: u64, input_gen: u64, partial: String);
    /// Delivers the finalized dictation transcript and timings.
    fn on_dictation_final(&self, res: DictationFinalResult);
    /// Reports a dictation failure or encoder load error.
    fn on_dictation_error(&self, id: u64, input_gen: u64, error: String);
}

/// Control and lifecycle operations prioritized ahead of inference jobs.
#[derive(Clone, Debug)]
pub enum ControlOp {
    /// Loads or swaps the active language model source.
    LoadModel(ModelSource),
    /// Updates selected languages and reloads/evicts lexicons and slots.
    SetLanguages(Vec<String>),
    /// Updates compute worker thread count.
    SetThreads(u32),
    /// Updates filesystem directories for lexicons and emoji keyword tables.
    SetAssetDirs {
        /// Optional lexicons directory path.
        lexicons_dir: Option<String>,
        /// Optional emoji keywords directory path.
        emoji_keywords_dir: Option<String>,
    },
    /// Evicts non-primary cached models and trims allocator arenas on low memory.
    TrimMemory,
    /// Resets multi-language routing hysteresis for a new field/sentence.
    ResetRouter,
}

/// Initial worker configuration passed to [`EngineWorker::spawn`].
#[derive(Clone, Debug)]
pub struct WorkerInit {
    /// Pre-parsed base lexicon catalog (without counts).
    pub base_lexicons: lmk_core::Lexicons,
    /// Supported lexicon language codes from catalog.
    pub lexicon_codes: Vec<String>,
    /// Initially selected ordered language codes.
    pub initial_languages: Vec<String>,
    /// Directory holding `<lang>.tsv.gz` files.
    pub lexicons_dir: Option<PathBuf>,
    /// NFC emoji presentation order extracted from `emoji/catalog.json`.
    pub emoji_order: Vec<String>,
    /// Optional directory holding localized `<lang>.json` emoji keywords.
    pub emoji_keywords_dir: Option<PathBuf>,
    /// Initial language model package or lexicon-only source.
    pub initial_model: ModelSource,
    /// Resolved initial compute thread count.
    pub threads: usize,
}

struct PredictJob {
    ctx_gen: u64,
    any_gen: u64,
    input_gen: u64,
    languages_gen: u64,
    state_key: StateKey,
    word: String,
    req: PredictRequest,
}

struct RankJob {
    seq: u64,
    input_gen: u64,
    key: String,
    req: RankRequest,
}

struct EmojiJob {
    seq: u64,
    input_gen: u64,
    key: String,
    for_message: bool,
    req: EmojiRequest,
}

#[derive(Default)]
struct SharedQueue {
    shutdown: bool,
    control: VecDeque<ControlOp>,
    dictate_ops: VecDeque<DictateOp>,
    dictate_audio_id: u64,
    dictate_audio: Vec<f32>,
    held_predict: Option<PredictJob>,
    latest_predict: Option<PredictJob>,
    latest_rank: Option<RankJob>,
    latest_emoji: Option<EmojiJob>,
    late_deadline: Option<(Instant, u64)>,
}

#[derive(Default)]
struct WorkerShared {
    queue: (Mutex<SharedQueue>, Condvar),
    predict_ctx_gen: AtomicU64,
    predict_any_gen: AtomicU64,
    pinned_gen: AtomicU64,
    rank_gen: AtomicU64,
    emoji_gen: AtomicU64,
    dictate_interrupt_id: AtomicU64,
    dictate_cancel_id: AtomicU64,
}

/// Background worker handle owning the `lmk-engine` thread and priority queues.
pub struct EngineWorker {
    shared: Arc<WorkerShared>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for EngineWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineWorker")
            .field("predict_any_gen", &self.shared.predict_any_gen.load(Ordering::Relaxed))
            .field("pinned_gen", &self.shared.pinned_gen.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl EngineWorker {
    /// Spawns the `lmk-engine` worker thread and returns its handle.
    pub fn spawn(init: WorkerInit, sink: Arc<dyn WorkerSink>) -> Result<Self, String> {
        let shared = Arc::new(WorkerShared::default());
        let s = Arc::clone(&shared);

        let handle = thread::Builder::new()
            .name("lmk-engine".to_string())
            .spawn(move || {
                let panic_sink = Arc::clone(&sink);
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_worker_loop(init, &s, sink);
                }));
                if let Err(payload) = res {
                    let msg = payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("unknown panic");
                    log::error!("lmk-engine worker thread panicked: {msg}");
                    panic_sink.on_engine_status(EngineStatusSnapshot {
                        state: EngineState::Failed,
                        stage: Some("worker".into()),
                        loaded_bytes: 0,
                        total_bytes: 0,
                        model_id: None,
                        has_neural_lm: false,
                        loaded_models: Vec::new(),
                        backend: lmk_model::backend_name().to_string(),
                        threads: 0,
                        kept_tokens: None,
                        dictation_available: false,
                        dictation_loaded: false,
                        memory_bytes: 0,
                        loaded_lexicons: Vec::new(),
                        error: Some(format!("worker thread panicked: {msg}")),
                    });
                }
            })
            .map_err(|e| format!("failed to spawn lmk-engine thread: {e}"))?;

        Ok(Self { shared, handle: Mutex::new(Some(handle)) })
    }

    /// Cancels all in-flight and queued prediction work.
    pub fn cancel_predictions(&self) {
        self.shared.pinned_gen.store(0, Ordering::Release);
        self.shared.predict_ctx_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.predict_any_gen.fetch_add(1, Ordering::AcqRel);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.held_predict = None;
        q.latest_predict = None;
        q.late_deadline = None;
        cv.notify_one();
    }

    /// Submits a typed prediction job (`same_word` keeps `ctx_gen` unchanged for level-1 cancellation).
    #[must_use]
    pub fn submit_predict(&self, sub: PredictSubmission) -> u64 {
        let ctx_gen = if sub.same_word {
            self.shared.predict_ctx_gen.load(Ordering::Acquire)
        } else {
            self.shared.predict_ctx_gen.fetch_add(1, Ordering::AcqRel) + 1
        };
        let any_gen = self.shared.predict_any_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let pinned = self.shared.pinned_gen.load(Ordering::Acquire);

        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(prev) = q.latest_predict.take()
            && pinned > 0
            && prev.any_gen == pinned
        {
            q.held_predict = Some(prev);
        }
        q.latest_predict = Some(PredictJob {
            ctx_gen,
            any_gen,
            input_gen: sub.input_gen,
            languages_gen: sub.languages_gen,
            state_key: sub.state_key,
            word: sub.word,
            req: sub.req,
        });
        cv.notify_one();
        any_gen
    }

    /// Pins `seq` as an active late-autocorrect decision with `deadline`.
    pub fn pin_predict(&self, seq: u64, deadline: Instant) {
        self.shared.pinned_gen.store(seq, Ordering::Release);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.late_deadline = Some((deadline, seq));
        cv.notify_one();
    }

    /// Unpins any active late-autocorrect decision.
    pub fn unpin_predict(&self) {
        self.shared.pinned_gen.store(0, Ordering::Release);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.held_predict = None;
        q.late_deadline = None;
        cv.notify_one();
    }

    /// Submits a typed glide `rank` request (latest-wins).
    #[must_use]
    pub fn submit_rank(&self, input_gen: u64, key: String, req: RankRequest) -> u64 {
        let seq = self.shared.rank_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.latest_rank = Some(RankJob { seq, input_gen, key, req });
        cv.notify_one();
        seq
    }

    /// Cancels any in-flight or queued glide `rank` request.
    pub fn cancel_rank(&self) {
        self.shared.rank_gen.fetch_add(1, Ordering::AcqRel);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.latest_rank = None;
        cv.notify_one();
    }

    /// Submits a typed `emoji` request (latest-wins).
    #[must_use]
    pub fn submit_emoji(&self, sub: EmojiSubmission) -> u64 {
        let seq = self.shared.emoji_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.latest_emoji =
            Some(EmojiJob { seq, input_gen: sub.input_gen, key: sub.key, for_message: sub.for_message, req: sub.req });
        cv.notify_one();
        seq
    }

    /// Cancels any in-flight or queued `emoji` request.
    pub fn cancel_emoji(&self) {
        self.shared.emoji_gen.fetch_add(1, Ordering::AcqRel);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.latest_emoji = None;
        cv.notify_one();
    }

    /// Enqueues a high-priority control operation.
    pub fn send_control(&self, op: ControlOp) {
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.control.push_back(op);
        cv.notify_one();
    }

    pub(crate) fn start_dictation(&self, op: DictateOp) {
        let DictateOp::Start { id, .. } = &op else { return };
        let id = *id;
        self.shared.dictate_interrupt_id.store(id, Ordering::Release);
        self.shared.dictate_cancel_id.store(id, Ordering::Release);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        q.dictate_audio.clear();
        q.dictate_audio_id = id;
        q.dictate_ops.push_back(op);
        cv.notify_one();
    }

    pub(crate) fn push_dictation_audio(&self, id: u64, samples: &[f32]) {
        if samples.is_empty() || self.shared.dictate_interrupt_id.load(Ordering::Acquire) != id {
            return;
        }
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if q.dictate_audio_id == id {
            q.dictate_audio.extend_from_slice(samples);
            cv.notify_one();
        }
    }

    pub(crate) fn stop_dictation(&self, id: u64, flush_tail: &[f32]) {
        let _ = self.shared.dictate_interrupt_id.compare_exchange(id, 0, Ordering::AcqRel, Ordering::Acquire);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if q.dictate_audio_id == id && !flush_tail.is_empty() {
            q.dictate_audio.extend_from_slice(flush_tail);
        }
        q.dictate_ops.push_back(DictateOp::Stop { id });
        cv.notify_one();
    }

    pub(crate) fn cancel_dictation(&self, id: u64) {
        let _ = self.shared.dictate_interrupt_id.compare_exchange(id, 0, Ordering::AcqRel, Ordering::Acquire);
        let _ = self.shared.dictate_cancel_id.compare_exchange(id, 0, Ordering::AcqRel, Ordering::Acquire);
        let (lock, cv) = &self.shared.queue;
        let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if q.dictate_audio_id == id {
            q.dictate_audio.clear();
        }
        q.dictate_ops.push_back(DictateOp::Cancel { id });
        cv.notify_one();
    }

    /// Signals shutdown and joins the `lmk-engine` worker thread cleanly.
    pub fn shutdown(&self) {
        self.shared.pinned_gen.store(0, Ordering::Release);
        self.shared.dictate_interrupt_id.store(0, Ordering::Release);
        self.shared.dictate_cancel_id.store(0, Ordering::Release);
        self.shared.predict_ctx_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.predict_any_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.rank_gen.fetch_add(1, Ordering::AcqRel);
        self.shared.emoji_gen.fetch_add(1, Ordering::AcqRel);
        {
            let (lock, cv) = &self.shared.queue;
            let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
            q.shutdown = true;
            q.dictate_ops.clear();
            q.dictate_audio.clear();
            q.held_predict = None;
            q.latest_predict = None;
            q.latest_rank = None;
            q.latest_emoji = None;
            q.late_deadline = None;
            cv.notify_all();
        }
        if let Some(h) = self.handle.lock().unwrap_or_else(PoisonError::into_inner).take() {
            let _ = h.join();
        }
    }
}

impl Drop for EngineWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn extract_predict_timing(info: &PredictTimingInfo, model_stats: qwen3::ModelStats, elapsed_ms: f64) -> PredictTiming {
    let total_ms = if info.total_ms > 0.0 { info.total_ms } else { elapsed_ms };
    let prefill_ms = if model_stats.prefill_ms > 0.0 { model_stats.prefill_ms } else { info.prefill_ms };
    let step_ms = model_stats.step_ms;
    let rows = model_stats.rows;
    let ctx_tokens = model_stats.ctx_tokens;
    let search_ms = if info.search_ms >= 0.0 { info.search_ms } else { (total_ms - prefill_ms - step_ms).max(0.0) };
    let r2 = |x: f64| (x * 100.0).round() / 100.0;
    PredictTiming {
        total_ms: r2(total_ms),
        prefill_ms: r2(prefill_ms),
        step_ms: r2(step_ms),
        search_ms: r2(search_ms),
        rows,
        ctx_tokens,
        cache_hit: info.cache_hit,
    }
}

fn mix_bytes(h1: &mut u64, h2: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h1 ^= u64::from(b);
        *h1 = h1.wrapping_mul(0x0100_0000_01b3);
        *h2 = h2.rotate_left(7) ^ u64::from(b).wrapping_mul(0xff51_afd7_ed55_8ccd);
    }
}

fn mix_len(h1: &mut u64, h2: &mut u64, n: usize) {
    mix_bytes(h1, h2, &u64::try_from(n).unwrap_or(u64::MAX).to_le_bytes());
}

fn mix_slice(h1: &mut u64, h2: &mut u64, slice: &[u8]) {
    mix_len(h1, h2, slice.len());
    mix_bytes(h1, h2, slice);
}

enum NextWork {
    Shutdown,
    Control(Box<ControlOp>),
    Dictate(Box<DictateOp>, Vec<f32>),
    Predict(Box<PredictJob>),
    Rank(Box<RankJob>),
    Emoji(Box<EmojiJob>),
    DictateStep(u64, Vec<f32>),
    Idle,
}

fn run_worker_loop(init: WorkerInit, shared: &WorkerShared, sink: Arc<dyn WorkerSink>) {
    let big_mid = affinity::detect_big_mid_cpus();
    if !big_mid.is_empty() {
        let pinned = affinity::pin_current_thread_to_cpus(&big_mid);
        log::info!("lmk-engine big+mid affinity cpus={big_mid:?} pinned={pinned}");
    }

    let initial_engine = LoadedEngine::from_lexicons(init.base_lexicons.clone());
    let router = LanguageRouter::new(init.initial_languages.first().map(String::as_str));

    let mut st = WorkerState {
        sink,
        engine: initial_engine,
        family: None,
        base_lexicons: init.base_lexicons,
        lexicon_codes: init.lexicon_codes,
        selected_languages: init.initial_languages,
        lexicons_dir: init.lexicons_dir.clone(),
        router,
        emoji_order: init.emoji_order,
        emoji_keywords_dir: init.emoji_keywords_dir,
        emoji_tables: Vec::new(),
        emoji_installed: false,
        loaded_emoji_langs: HashSet::new(),
        glide_lexicons: crate::glide::GlideLexicons::new(init.lexicons_dir, crate::glide::GLIDE_WORDS),
        delivered_glide_langs: HashSet::new(),
        parsed_emoji_keywords: HashMap::new(),
        delivered_emoji_langs: HashSet::new(),
        package_keep: None,
        tokenizer_cache: HashMap::new(),
        active_tokenizer: None,
        package_audio_path: None,
        asr: None,
        active_dictation: None,
        threads: init.threads,
        dictation_available: false,
        dictation_loaded: false,
        idle_has_more: false,
        backend_name: lmk_model::backend_name().to_string(),
    };

    let init_langs = st.selected_languages.clone();
    st.ensure_foreground_assets(&init_langs);
    st.load_model(init.initial_model);

    loop {
        let work = {
            let (lock, cv) = &shared.queue;
            let mut q = lock.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some((deadline, seq)) = q.late_deadline
                    && Instant::now() >= deadline
                {
                    q.late_deadline = None;
                    q.held_predict = None;
                    let _ = shared.pinned_gen.compare_exchange(seq, 0, Ordering::AcqRel, Ordering::Acquire);
                    drop(q);
                    st.sink.on_late_deadline_expired(seq);
                    q = lock.lock().unwrap_or_else(PoisonError::into_inner);
                    continue;
                }
                if q.shutdown {
                    break NextWork::Shutdown;
                }
                if let Some(op) = q.control.pop_front() {
                    break NextWork::Control(Box::new(op));
                }
                if let Some(op) = q.dictate_ops.pop_front() {
                    let trailing = match &op {
                        DictateOp::Stop { id } if q.dictate_audio_id == *id => std::mem::take(&mut q.dictate_audio),
                        _ => Vec::new(),
                    };
                    break NextWork::Dictate(Box::new(op), trailing);
                }
                if let Some(held) = q.held_predict.take() {
                    if shared.pinned_gen.load(Ordering::Acquire) == held.any_gen {
                        break NextWork::Predict(Box::new(held));
                    }
                    continue;
                }
                if q.latest_predict.as_ref().is_some_and(|p| shared.pinned_gen.load(Ordering::Acquire) == p.any_gen)
                    && let Some(pred) = q.latest_predict.take()
                {
                    break NextWork::Predict(Box::new(pred));
                }
                if let Some(rank) = q.latest_rank.take() {
                    break NextWork::Rank(Box::new(rank));
                }
                if let Some(pred) = q.latest_predict.take() {
                    break NextWork::Predict(Box::new(pred));
                }
                if let Some(emoji) = q.latest_emoji.take() {
                    break NextWork::Emoji(Box::new(emoji));
                }
                if st.has_active_dictation() {
                    let has_audio = !q.dictate_audio.is_empty();
                    if has_audio || st.dictation_partial_due() {
                        let id = q.dictate_audio_id;
                        let pcm = std::mem::take(&mut q.dictate_audio);
                        break NextWork::DictateStep(id, pcm);
                    }
                }
                if st.idle_has_more && !st.has_active_dictation() {
                    break NextWork::Idle;
                }
                if let Some((deadline, _)) = q.late_deadline {
                    let wait = deadline.saturating_duration_since(Instant::now());
                    if wait.is_zero() {
                        continue;
                    }
                    let (guard, _) = cv.wait_timeout(q, wait).unwrap_or_else(PoisonError::into_inner);
                    q = guard;
                } else {
                    q = cv.wait(q).unwrap_or_else(PoisonError::into_inner);
                }
            }
        };

        match work {
            NextWork::Shutdown => break,
            NextWork::Control(op) => handle_control_op(&mut st, *op),
            NextWork::Dictate(op, trailing) => match *op {
                DictateOp::Start { id, input_gen, context, languages, partial_s, final_prefix } => {
                    st.handle_dictate_start(
                        &DictateStartArgs {
                            id,
                            input_gen,
                            context: &context,
                            languages: &languages,
                            partial_s,
                            final_prefix,
                        },
                        &shared.dictate_cancel_id,
                    );
                }
                DictateOp::Stop { id } => {
                    st.push_dictation_samples(id, &trailing);
                    st.handle_dictate_stop(id);
                }
                DictateOp::Cancel { id } => {
                    if st.active_dictation.as_ref().is_some_and(|d| d.id == id) {
                        st.active_dictation = None;
                    }
                }
            },
            NextWork::DictateStep(id, pcm) => {
                st.push_dictation_samples(id, &pcm);
                st.step_dictation_partial(&shared.dictate_interrupt_id);
            }
            NextWork::Predict(mut job) => {
                let is_pinned_now = || shared.pinned_gen.load(Ordering::Acquire) == job.any_gen;
                if !is_pinned_now() && shared.predict_ctx_gen.load(Ordering::Acquire) > job.ctx_gen {
                    continue;
                }
                if !is_pinned_now() && shared.predict_any_gen.load(Ordering::Acquire) > job.any_gen {
                    continue;
                }
                if let Some(fam) = st.family.as_mut() {
                    fam.prewarm_suppressed = false;
                }
                st.ensure_lexicons(&job.req.languages);
                st.ensure_kept(&job.req.languages);

                let routed_lang = st.route_lang(&job.req.context, &job.word, &job.req.languages);
                if !routed_lang.is_empty() {
                    job.req.language = Some(routed_lang.clone());
                }

                st.resolve_family_slot(&routed_lang);
                let _ = qwen3::take_stats();

                let t0 = Instant::now();
                let cancel_l2 = || !is_pinned_now() && shared.predict_ctx_gen.load(Ordering::Acquire) > job.ctx_gen;
                let cancel_l1 = || !is_pinned_now() && shared.predict_any_gen.load(Ordering::Acquire) > job.any_gen;
                let res = st.engine.predict_with(&job.req, &cancel_l2, &cancel_l1);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
                let model_stats = qwen3::take_stats();

                match res {
                    Ok(reply) => {
                        st.idle_has_more = true;
                        let timing = extract_predict_timing(&reply.timing, model_stats, elapsed_ms);
                        st.sink.on_predict_reply(PredictJobResult {
                            any_gen: job.any_gen,
                            input_gen: job.input_gen,
                            languages_gen: job.languages_gen,
                            state_key: job.state_key,
                            context: job.req.context,
                            word: job.word,
                            languages: job.req.languages,
                            reply,
                            timing: Some(timing),
                            elapsed_ms,
                        });
                    }
                    Err(EngineError::Cancelled) => {}
                    Err(EngineError::Invalid(e)) => {
                        log::warn!("predict error: {e}");
                        st.sink.on_predict_error(job.any_gen, e);
                    }
                }
            }
            NextWork::Rank(mut job) => {
                if shared.rank_gen.load(Ordering::Acquire) > job.seq {
                    continue;
                }
                let top_word = job.req.words.first().map_or("", String::as_str);
                let langs = if job.req.languages.is_empty() {
                    st.selected_languages.clone()
                } else {
                    job.req.languages.clone()
                };
                st.ensure_lexicons(&langs);
                let routed_lang = st.peek_lang(&job.req.context, top_word, &langs);
                if !routed_lang.is_empty() {
                    job.req.language = Some(routed_lang.clone());
                }
                st.resolve_family_slot(&routed_lang);

                let cancel = || shared.rank_gen.load(Ordering::Acquire) > job.seq;
                let res = st.engine.rank(&job.req, &cancel);
                match res {
                    Ok(reply) => st.sink.on_rank_reply(job.seq, job.input_gen, job.key, reply),
                    Err(EngineError::Cancelled) => {}
                    Err(EngineError::Invalid(e)) => {
                        log::warn!("rank error: {e}");
                        st.sink.on_rank_error(job.seq, job.input_gen, job.key, e);
                    }
                }
            }
            NextWork::Emoji(job) => {
                if shared.emoji_gen.load(Ordering::Acquire) > job.seq {
                    continue;
                }
                st.ensure_lexicons(&job.req.languages);
                st.ensure_emoji_data(&job.req.languages);
                let routed_lang = st.peek_lang(&job.req.context, &job.req.query, &job.req.languages);
                st.resolve_family_slot(&routed_lang);

                let t0 = Instant::now();
                let cancel = || shared.emoji_gen.load(Ordering::Acquire) > job.seq;
                let res = st.engine.emoji(&job.req, &cancel);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
                match res {
                    Ok(reply) => st.sink.on_emoji_reply(EmojiJobResult {
                        seq: job.seq,
                        input_gen: job.input_gen,
                        key: job.key,
                        for_message: job.for_message,
                        reply,
                        elapsed_ms,
                    }),
                    Err(EngineError::Cancelled) => {}
                    Err(EngineError::Invalid(e)) => {
                        log::warn!("emoji error: {e}");
                        st.sink.on_emoji_error(job.seq, job.input_gen, job.key, e);
                    }
                }
            }
            NextWork::Idle => st.run_idle_step(),
        }
    }
}

fn handle_control_op(st: &mut WorkerState, op: ControlOp) {
    match op {
        ControlOp::LoadModel(src) => st.load_model(src),
        ControlOp::SetLanguages(langs) => st.handle_set_languages(&langs),
        ControlOp::SetThreads(n) => {
            st.threads = if n > 0 { n as usize } else { detect_mobile_threads() }.max(1);
            st.apply_threads_to_model();
            st.emit_ready();
        }
        ControlOp::SetAssetDirs { lexicons_dir, emoji_keywords_dir } => {
            if let Some(d) = lexicons_dir {
                let p = PathBuf::from(d);
                st.lexicons_dir = Some(p.clone());
                st.glide_lexicons.set_dir(Some(p));
            }
            if let Some(d) = emoji_keywords_dir {
                st.emoji_keywords_dir = Some(PathBuf::from(d));
            }
            let langs = st.selected_languages.clone();
            st.ensure_lexicons(&langs);
            st.ensure_emoji_data(&langs);
            st.ensure_foreground_assets(&langs);
            st.emit_ready();
        }
        ControlOp::TrimMemory => st.trim_memory(),
        ControlOp::ResetRouter => {
            let primary = st.selected_languages.first().map(String::as_str);
            st.router.reset(primary);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::affinity::pin_current_thread_to_cpus;
    use super::*;
    use lmk_num::LossyFrom;
    use std::fs;
    use std::io::Write;
    use std::path::Path;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("rv-lmk-ime-{tag}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct RecordingSink {
        ranks: Mutex<Vec<(u64, u64, String, RankReply)>>,
        predicts: Mutex<Vec<PredictJobResult>>,
        statuses: Mutex<Vec<EngineStatusSnapshot>>,
        dictation_errors: Mutex<Vec<(u64, u64, String)>>,
        cv: Condvar,
    }

    impl RecordingSink {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                ranks: Mutex::new(Vec::new()),
                predicts: Mutex::new(Vec::new()),
                statuses: Mutex::new(Vec::new()),
                dictation_errors: Mutex::new(Vec::new()),
                cv: Condvar::new(),
            })
        }
    }

    impl WorkerSink for RecordingSink {
        fn on_predict_reply(&self, res: PredictJobResult) {
            self.predicts.lock().unwrap().push(res);
            self.cv.notify_all();
        }
        fn on_rank_reply(&self, seq: u64, input_gen: u64, key: String, reply: RankReply) {
            self.ranks.lock().unwrap().push((seq, input_gen, key, reply));
            self.cv.notify_all();
        }
        fn on_emoji_reply(&self, _res: EmojiJobResult) {}
        fn on_engine_status(&self, status: EngineStatusSnapshot) {
            self.statuses.lock().unwrap().push(status);
            self.cv.notify_all();
        }
        fn on_late_deadline_expired(&self, _: u64) {}
        fn on_dictation_loading(&self, _: u64, _: u64, _: f32) {}
        fn on_dictation_recording(&self, _: u64, _: u64) {}
        fn on_dictation_partial(&self, _: u64, _: u64, _: String) {}
        fn on_dictation_final(&self, _: DictationFinalResult) {}
        fn on_dictation_error(&self, id: u64, input_gen: u64, error: String) {
            self.dictation_errors.lock().unwrap().push((id, input_gen, error));
            self.cv.notify_all();
        }
    }

    fn minimal_languages_json() -> Vec<u8> {
        br#"{
            "default": ["en"],
            "languages": [
                {"code": "en", "name": "English", "script": "Latin", "lexicon": true},
                {"code": "ro", "name": "Romanian", "script": "Latin", "lexicon": true}
            ]
        }"#
        .to_vec()
    }

    fn gz_tsv(body: &str) -> Vec<u8> {
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(body.as_bytes()).unwrap();
        enc.finish().unwrap()
    }

    fn minimal_tokenizer_bin_with_eos(eos: u32) -> Vec<u8> {
        let regex = lmk_model::tokenizer::QWEN2_REGEX.as_bytes();
        let norm = b"NFC";
        let mut out = Vec::new();
        out.extend_from_slice(b"LMKT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&256u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&eos.to_le_bytes());
        out.extend_from_slice(&u32::try_from(regex.len()).unwrap().to_le_bytes());
        out.extend_from_slice(regex);
        out.extend_from_slice(&u32::try_from(norm.len()).unwrap().to_le_bytes());
        out.extend_from_slice(norm);
        for b in 0u16..256 {
            out.extend_from_slice(&1u16.to_le_bytes());
            out.push(u8::try_from(b).unwrap());
        }
        out
    }

    fn minimal_tokenizer_bin() -> Vec<u8> {
        minimal_tokenizer_bin_with_eos(255)
    }

    fn next_f(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (f32::lossy_from(*state >> 40) / f32::lossy_from(1u64 << 24)) * 2.0 - 1.0
    }

    fn q8(state: &mut u64, n: usize, k: usize, scale: f32) -> Vec<u8> {
        let mut b = Vec::with_capacity(4 * n + n * k);
        for _ in 0..n {
            b.extend_from_slice(&(scale * (1.0 + 0.4 * next_f(state))).to_le_bytes());
        }
        for _ in 0..n * k {
            b.push(i8::saturating_from((next_f(state) * 127.0).round()).clamp(-127, 127).cast_unsigned());
        }
        b
    }

    fn write_tiny_remapped_pkg_with(
        dir: &Path,
        model_id: &str,
        lang: &str,
        seed: u64,
        qwen_vocab_size: usize,
        tok_bytes: &[u8],
    ) {
        fs::create_dir_all(dir).expect("mkdir pkg");
        let (vocab, hidden, layers, heads, kv_heads, head_dim, inter) = (32usize, 32, 1, 2, 1, 16, 32);
        let mut state = seed;
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        tensors.push(("embed".into(), "q8row", vec![vocab, hidden], q8(&mut state, vocab, hidden, 0.02)));
        let norm: Vec<f32> = (0..hidden).map(|_| 1.0 + 0.1 * next_f(&mut state)).collect();
        tensors.push(("norm".into(), "f32", vec![hidden], f32b(&norm)));
        let qkv_n = (heads + 2 * kv_heads) * head_dim;
        let q_dim = heads * head_dim;
        for i in 0..layers {
            for (name, n) in [("attn_norm", hidden), ("mlp_norm", hidden), ("q_norm", head_dim), ("k_norm", head_dim)] {
                let v: Vec<f32> = (0..n).map(|_| 1.0 + 0.1 * next_f(&mut state)).collect();
                tensors.push((format!("l{i}.{name}"), "f32", vec![n], f32b(&v)));
            }
            for (name, n, k, sc) in [
                ("qkv", qkv_n, hidden, 0.02),
                ("o", hidden, q_dim, 0.02),
                ("gate_up", 2 * inter, hidden, 0.02),
                ("down", hidden, inter, 0.02),
            ] {
                tensors.push((format!("l{i}.{name}"), "q8row", vec![n, k], q8(&mut state, n, k, sc)));
            }
        }
        let config = format!(
            "{{\"vocab_size\":{vocab},\"hidden\":{hidden},\"layers\":{layers},\"heads\":{heads},\
             \"kv_heads\":{kv_heads},\"head_dim\":{head_dim},\"intermediate\":{inter},\
             \"rms_eps\":1e-6,\"rope_theta\":1000000.0,\"eos_token_id\":30}}"
        );
        let align = |x: usize| x.div_ceil(64) * 64;
        let mut hlen = 0;
        let mut header;
        loop {
            let mut off = align(16 + hlen);
            let mut entries = Vec::new();
            for (name, dt, shape, data) in &tensors {
                let sh_s = shape.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
                entries.push(format!(
                    "{{\"name\":\"{name}\",\"dtype\":\"{dt}\",\"shape\":[{sh_s}],\"offset\":{off},\"nbytes\":{}}}",
                    data.len()
                ));
                off = align(off + data.len());
            }
            header = format!(
                "{{\"format\":\"lmkm\",\"model_id\":\"{model_id}\",\"config\":{config},\"tensors\":[{}]}}",
                entries.join(",")
            );
            if header.len() == hlen {
                break;
            }
            hlen = header.len();
        }
        let mut model_bytes = b"LMKM".to_vec();
        model_bytes.extend(3u32.to_le_bytes());
        model_bytes.extend((header.len() as u64).to_le_bytes());
        model_bytes.extend(header.as_bytes());
        for (_, _, _, data) in &tensors {
            model_bytes.resize(align(model_bytes.len()), 0);
            model_bytes.extend(data);
        }
        fs::write(dir.join("model.lmq4"), model_bytes).unwrap();
        fs::write(dir.join("tokenizer.bin"), tok_bytes).unwrap();
        let mut qwen_ids: Vec<i32> = (b'a'..=b'z').map(i32::from).collect();
        qwen_ids.push(i32::from(b' '));
        while qwen_ids.len() + 1 < vocab {
            qwen_ids.push(i32::try_from(qwen_ids.len() - 27).unwrap());
        }
        qwen_ids.truncate(vocab - 1);
        qwen_ids.push(-1);
        assert_eq!(qwen_ids.len(), vocab);
        let vm_json = serde_json::json!({
            "qwen_ids": qwen_ids,
            "other": vocab - 1,
            "qwen_vocab_size": qwen_vocab_size,
            "lang": lang,
        });
        fs::write(dir.join("vocab_map.json"), vm_json.to_string()).unwrap();
    }

    fn write_tiny_remapped_pkg(dir: &Path, model_id: &str, lang: &str, seed: u64) {
        write_tiny_remapped_pkg_with(dir, model_id, lang, seed, 256, &minimal_tokenizer_bin());
    }

    fn make_worker_state(
        langs_json: &[u8],
        selected: Vec<String>,
        lex_dir: Option<PathBuf>,
        sink: Arc<dyn WorkerSink>,
    ) -> WorkerState {
        let base_lexicons = lmk_core::Lexicons::from_meta_json(langs_json).unwrap();
        let engine = LoadedEngine::from_lexicons(base_lexicons.clone());
        let router = LanguageRouter::new(selected.first().map(String::as_str));
        WorkerState {
            sink,
            engine,
            family: None,
            base_lexicons,
            lexicon_codes: vec!["en".into(), "ro".into()],
            selected_languages: selected,
            lexicons_dir: lex_dir.clone(),
            router,
            emoji_order: Vec::new(),
            emoji_keywords_dir: None,
            emoji_tables: Vec::new(),
            emoji_installed: false,
            loaded_emoji_langs: HashSet::new(),
            glide_lexicons: crate::glide::GlideLexicons::new(lex_dir, crate::glide::GLIDE_WORDS),
            delivered_glide_langs: HashSet::new(),
            parsed_emoji_keywords: HashMap::new(),
            delivered_emoji_langs: HashSet::new(),
            package_keep: None,
            tokenizer_cache: HashMap::new(),
            active_tokenizer: None,
            package_audio_path: None,
            asr: None,
            active_dictation: None,
            threads: 1,
            dictation_available: false,
            dictation_loaded: false,
            idle_has_more: false,
            backend_name: "test".into(),
        }
    }

    #[test]
    fn cpu_affinity_helpers_are_safe() {
        let cpus = detect_big_mid_cpus();
        let threads = detect_mobile_threads();
        assert!(threads >= 1);
        assert!(!pin_current_thread_to_cpus(&[]));
        assert!(!pin_current_thread_to_cpus(&[usize::MAX]));
        if !cpus.is_empty() {
            assert_eq!(threads, cpus.len());
        }
    }

    #[test]
    fn c1_load_tiny_family_swaps_cache_when_active_language_evicted() {
        let tmp = TempDir::new("c1");
        let en_v1 = tmp.0.join("en-v1");
        let en_v2 = tmp.0.join("en-v2");
        let ro = tmp.0.join("ro");
        write_tiny_remapped_pkg(&en_v1, "tiny-en-v1", "en", 111);
        write_tiny_remapped_pkg(&en_v2, "tiny-en-v2", "en", 222);
        write_tiny_remapped_pkg(&ro, "tiny-ro", "ro", 333);

        let sink: Arc<dyn WorkerSink> = RecordingSink::new();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into(), "ro".into()], None, sink);

        let mut dirs1 = HashMap::new();
        dirs1.insert("en".into(), en_v1.to_string_lossy().into_owned());
        dirs1.insert("ro".into(), ro.to_string_lossy().into_owned());
        st.load_tiny_family(dirs1, None).unwrap();
        st.load_family_slot("ro", false).unwrap();
        let probe_ids = [u32::from(b'a'), u32::from(b'b'), u32::from(b'c')];

        let en_v1_lp: Vec<f32> = {
            let eng = st.engine.family_mut().unwrap();
            assert_eq!(eng.model.active_lang(), "en");
            let (snap, hit, _) = eng.cache.get(&mut eng.model, &probe_ids);
            assert!(!hit);
            lmk_search::LanguageModel::snapshot_logprobs(&eng.model, &snap).to_vec()
        };
        st.activate_family_lang("ro");
        let ro_lp: Vec<f32> = {
            let eng = st.engine.family_mut().unwrap();
            assert_eq!(eng.model.active_lang(), "ro");
            let (snap, hit, _) = eng.cache.get(&mut eng.model, &probe_ids);
            assert!(!hit);
            lmk_search::LanguageModel::snapshot_logprobs(&eng.model, &snap).to_vec()
        };
        assert_ne!(en_v1_lp, ro_lp, "distinct seeds must produce distinct logprobs");
        st.activate_family_lang("en");

        let mut dirs2 = HashMap::new();
        dirs2.insert("en".into(), en_v2.to_string_lossy().into_owned());
        dirs2.insert("ro".into(), ro.to_string_lossy().into_owned());
        st.load_tiny_family(dirs2, None).unwrap();

        let en_v2_lp: Vec<f32> = {
            let eng = st.engine.family_mut().unwrap();
            assert_eq!(eng.model.active_lang(), "en");
            let (snap, hit, _) = eng.cache.get(&mut eng.model, &probe_ids);
            assert!(!hit, "reloaded en_v2 must start with a fresh cache");
            lmk_search::LanguageModel::snapshot_logprobs(&eng.model, &snap).to_vec()
        };
        assert_ne!(en_v2_lp, en_v1_lp);

        st.activate_family_lang("ro");
        let ro_after_lp: Vec<f32> = {
            let eng = st.engine.family_mut().unwrap();
            assert_eq!(eng.model.active_lang(), "ro");
            let (snap, hit, _) = eng.cache.get(&mut eng.model, &probe_ids);
            assert!(hit, "retained ro cache should still hit");
            lmk_search::LanguageModel::snapshot_logprobs(&eng.model, &snap).to_vec()
        };
        assert_eq!(ro_after_lp, ro_lp, "ro cache must not be poisoned by evicted en_v1 snapshots");
    }

    #[test]
    fn b7_handle_set_languages_drops_removed_lexicon_and_resets_fused_forms() {
        let tmp = TempDir::new("b7");
        let en_dir = tmp.0.join("en");
        let ro_dir = tmp.0.join("ro");
        let lex_dir = tmp.0.join("lex");
        write_tiny_remapped_pkg(&en_dir, "tiny-en", "en", 7);
        write_tiny_remapped_pkg(&ro_dir, "tiny-ro", "ro", 9);
        fs::create_dir_all(&lex_dir).unwrap();
        fs::write(lex_dir.join("en.tsv.gz"), gz_tsv("apple\t1000\n")).unwrap();
        fs::write(lex_dir.join("ro.tsv.gz"), gz_tsv("pisica\t1000\n")).unwrap();

        let sink: Arc<dyn WorkerSink> = RecordingSink::new();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into(), "ro".into()], Some(lex_dir), sink);
        let mut dirs = HashMap::new();
        dirs.insert("en".into(), en_dir.to_string_lossy().into_owned());
        dirs.insert("ro".into(), ro_dir.to_string_lossy().into_owned());
        st.load_tiny_family(dirs, None).unwrap();

        let make_req = |langs: Vec<String>| PredictRequest {
            context: String::new(),
            taps: vec![
                lmk_core::Tap::new(vec![('p', -0.01)], lmk_core::TapSrc::Touch),
                lmk_core::Tap::new(vec![('i', -0.01)], lmk_core::TapSrc::Touch),
                lmk_core::Tap::new(vec![('s', -0.01)], lmk_core::TapSrc::Touch),
            ],
            n: 3,
            debug: false,
            params: lmk_core::Params::default(),
            languages: langs,
            language: None,
            search: None,
            fused_patch: None,
            explain: 0,
            tap_space: vec![None; 3],
            merge: None,
        };

        let r1 = st
            .engine
            .family_mut()
            .unwrap()
            .predict_with(&make_req(vec!["en".into(), "ro".into()]), &|| false, &|| false)
            .unwrap();
        let texts1: Vec<&str> = r1.suggestions.iter().map(|c| c.text.as_str()).collect();
        assert!(texts1.contains(&"pisica"), "expected pisica while ro is loaded, got {texts1:?}");

        st.handle_set_languages(&["en".into()]);
        let eng = st.engine.family_mut().unwrap();
        assert_eq!(eng.lexicons(), vec!["en".to_string()]);
        let r2 = eng.predict_with(&make_req(vec!["en".into()]), &|| false, &|| false).unwrap();
        let texts2: Vec<&str> = r2.suggestions.iter().map(|c| c.text.as_str()).collect();
        assert!(!texts2.contains(&"pisica"), "dropped ro lexicon leaked into fused results: {texts2:?}");
    }

    #[test]
    fn m2_worker_rank_routes_using_top_word_and_router_hysteresis() {
        let tmp = TempDir::new("m2");
        let lex_dir = tmp.0.join("lex");
        fs::create_dir_all(&lex_dir).unwrap();
        fs::write(lex_dir.join("en.tsv.gz"), gz_tsv("hello\t1000\nworld\t900\n")).unwrap();
        fs::write(lex_dir.join("ro.tsv.gz"), gz_tsv("buna\t1000\nziua\t900\npisica\t800\n")).unwrap();

        let sink = RecordingSink::new();
        let worker = EngineWorker::spawn(
            WorkerInit {
                base_lexicons: lmk_core::Lexicons::from_meta_json(&minimal_languages_json()).unwrap(),
                lexicon_codes: vec!["en".into(), "ro".into()],
                initial_languages: vec!["en".into(), "ro".into()],
                lexicons_dir: Some(lex_dir),
                emoji_order: Vec::new(),
                emoji_keywords_dir: None,
                initial_model: ModelSource::LexiconOnly,
                threads: 1,
            },
            sink.clone(),
        )
        .expect("spawn worker");

        {
            let mut g = sink.statuses.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !g.iter().any(|s| s.state == EngineState::Ready) {
                let rem = deadline.saturating_duration_since(Instant::now());
                assert!(!rem.is_zero(), "timed out waiting for worker Ready");
                g = sink.cv.wait_timeout(g, rem).unwrap().0;
            }
        }

        let _ = worker.submit_rank(
            1,
            "k1".into(),
            RankRequest {
                context: String::new(),
                words: vec!["pisica".into(), "hello".into()],
                languages: vec!["en".into(), "ro".into()],
                language: None,
            },
        );
        let reply = {
            let mut g = sink.ranks.lock().unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while g.is_empty() {
                let rem = deadline.saturating_duration_since(Instant::now());
                assert!(!rem.is_zero(), "timed out waiting for rank reply");
                g = sink.cv.wait_timeout(g, rem).unwrap().0;
            }
            g[0].3.clone()
        };
        assert_eq!(reply.language, "ro", "rank reply must reflect routed language from words[0]: {reply:?}");

        worker.shutdown();
    }

    #[test]
    fn trim_memory_swaps_cache_when_active_language_evicted() {
        let tmp = TempDir::new("trim-cache");
        let en = tmp.0.join("tiny-en");
        let ro = tmp.0.join("tiny-ro");
        write_tiny_remapped_pkg(&en, "tiny-en", "en", 101);
        write_tiny_remapped_pkg(&ro, "tiny-ro", "ro", 202);

        let sink = RecordingSink::new();
        let dyn_sink: Arc<dyn WorkerSink> = sink;
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into(), "ro".into()], None, dyn_sink);

        let mut dirs = HashMap::new();
        dirs.insert("en".into(), en.to_string_lossy().into_owned());
        dirs.insert("ro".into(), ro.to_string_lossy().into_owned());
        st.load_tiny_family(dirs, None).unwrap();
        st.load_family_slot("ro", false).unwrap();
        let probe_ids = [u32::from(b'a'), u32::from(b'b'), u32::from(b'c')];

        let en_lp: Vec<f32> = {
            let eng = st.engine.family_mut().unwrap();
            assert_eq!(eng.model.active_lang(), "en");
            let (snap, hit, _) = eng.cache.get(&mut eng.model, &probe_ids);
            assert!(!hit);
            lmk_search::LanguageModel::snapshot_logprobs(&eng.model, &snap).to_vec()
        };
        st.activate_family_lang("ro");
        let ro_lp: Vec<f32> = {
            let eng = st.engine.family_mut().unwrap();
            assert_eq!(eng.model.active_lang(), "ro");
            let (snap, hit, _) = eng.cache.get(&mut eng.model, &probe_ids);
            assert!(!hit);
            lmk_search::LanguageModel::snapshot_logprobs(&eng.model, &snap).to_vec()
        };
        assert_ne!(en_lp, ro_lp);

        st.trim_memory();
        {
            let eng = st.engine.family_mut().unwrap();
            assert_eq!(eng.model.active_lang(), "en");
            assert_eq!(eng.model_name, "tiny-en");
            let (snap, hit, _) = eng.cache.get(&mut eng.model, &probe_ids);
            assert!(hit, "primary en cache must be restored when active non-primary ro is evicted");
            let after_lp = lmk_search::LanguageModel::snapshot_logprobs(&eng.model, &snap).to_vec();
            assert_eq!(after_lp, en_lp, "en cache must not remain poisoned with ro snapshots");
        }

        // If primary selected language has no tiny slot, retain_tiny_langs drops the Family engine and falls back to lexicon.
        st.selected_languages = vec!["fr".into(), "en".into()];
        st.trim_memory();
        assert!(st.engine.family().is_none());
        let snap = st.snapshot(EngineState::Ready, None, 0, 0, None);
        assert_eq!(snap.model_id, None);
        assert!(!snap.has_neural_lm);
    }

    #[test]
    fn abort_active_dictation_emits_error_on_trim() {
        let sink = RecordingSink::new();
        let dyn_sink: Arc<dyn WorkerSink> = sink.clone();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into()], None, dyn_sink);

        let stream1 = lmk_model::asr::Stream::new(lmk_model::asr::StreamConfig::default(), Some("en")).unwrap();
        st.active_dictation = Some(super::dictation::ActiveDictation {
            id: 41,
            input_gen: 7,
            stream: stream1,
            started: Instant::now(),
            busy_ms: 0.0,
            last_partial: String::new(),
        });
        st.trim_memory();
        assert!(st.active_dictation.is_none());

        let errs = sink.dictation_errors.lock().unwrap();
        assert_eq!(errs.len(), 1);
        assert_eq!((errs[0].0, errs[0].1), (41, 7));
    }

    #[test]
    fn b2_drop_asr_decision_handles_borrowed_decoder_and_tiny_dir_changes() {
        let dir_a = Path::new("/tmp/dict-a");
        let dir_b = Path::new("/tmp/dict-b");
        assert!(models::should_drop_asr_on_tiny_load(false, None, Some(dir_a), true));
        assert!(!models::should_drop_asr_on_tiny_load(true, Some(dir_a), Some(dir_a), false));
        assert!(models::should_drop_asr_on_tiny_load(true, Some(dir_a), Some(dir_b), false));
        assert!(models::should_drop_asr_on_tiny_load(true, Some(dir_a), None, false));
        assert!(models::should_drop_asr_on_tiny_load(false, None, None, false));
    }

    #[test]
    fn b2_load_tiny_family_aborts_active_dictation_and_clears_loaded_flag() {
        let tmp = TempDir::new("b2-tiny");
        let en = tmp.0.join("tiny-en");
        write_tiny_remapped_pkg(&en, "tiny-en", "en", 77);

        let sink = RecordingSink::new();
        let dyn_sink: Arc<dyn WorkerSink> = sink.clone();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into()], None, dyn_sink);
        let stream = lmk_model::asr::Stream::new(lmk_model::asr::StreamConfig::default(), Some("en")).unwrap();
        st.active_dictation = Some(super::dictation::ActiveDictation {
            id: 91,
            input_gen: 3,
            stream,
            started: Instant::now(),
            busy_ms: 0.0,
            last_partial: String::new(),
        });
        st.dictation_loaded = true;

        let mut dirs = HashMap::new();
        dirs.insert("en".into(), en.to_string_lossy().into_owned());
        st.load_tiny_family(dirs, None).unwrap();

        assert!(st.active_dictation.is_none());
        assert!(!st.dictation_loaded);
        let errs = sink.dictation_errors.lock().unwrap();
        assert_eq!(errs.len(), 1);
        assert_eq!((errs[0].0, errs[0].1), (91, 3));
    }

    #[test]
    fn b3_insert_slot_rejects_mismatched_vocab_or_tokenizer() {
        let tmp = TempDir::new("slot-compat");
        let en = tmp.0.join("tiny-en");
        let ro_bad_vocab = tmp.0.join("tiny-ro-vocab");
        let ro_bad_tok = tmp.0.join("tiny-ro-tok");
        write_tiny_remapped_pkg(&en, "tiny-en", "en", 11);
        write_tiny_remapped_pkg_with(&ro_bad_vocab, "tiny-ro-badv", "ro", 22, 300, &minimal_tokenizer_bin());
        let alt_tok = minimal_tokenizer_bin_with_eos(254);
        write_tiny_remapped_pkg_with(&ro_bad_tok, "tiny-ro-badt", "ro", 33, 256, &alt_tok);

        let sink: Arc<dyn WorkerSink> = RecordingSink::new();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into(), "ro".into()], None, sink);
        let mut dirs = HashMap::new();
        dirs.insert("en".into(), en.to_string_lossy().into_owned());
        dirs.insert("ro".into(), ro_bad_vocab.to_string_lossy().into_owned());
        st.load_tiny_family(dirs, None).unwrap();

        let err_vocab = st.load_family_slot("ro", false).unwrap_err();
        assert!(err_vocab.contains("vocab size"), "unexpected vocab error: {err_vocab}");
        st.family.as_mut().unwrap().dirs.insert("ro".into(), ro_bad_tok);
        let err_tok = st.load_family_slot("ro", false).unwrap_err();
        assert!(err_tok.contains("different tokenizer"), "unexpected tokenizer error: {err_tok}");
        assert_eq!(st.engine.family().unwrap().model.active_lang(), "en");
        assert!(!st.engine.family().unwrap().model.contains("ro"));
    }

    #[test]
    fn b3_resolve_family_slot_skips_failed_lang_until_selection_changes() {
        let tmp = TempDir::new("failed-slot");
        let en = tmp.0.join("tiny-en");
        let ro = tmp.0.join("tiny-ro");
        write_tiny_remapped_pkg(&en, "tiny-en", "en", 44);
        fs::create_dir_all(&ro).unwrap();
        fs::write(ro.join("model.lmq4"), b"not-an-lmkm").unwrap();

        let sink: Arc<dyn WorkerSink> = RecordingSink::new();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into(), "ro".into()], None, sink);
        let mut dirs = HashMap::new();
        dirs.insert("en".into(), en.to_string_lossy().into_owned());
        dirs.insert("ro".into(), ro.to_string_lossy().into_owned());
        st.load_tiny_family(dirs, None).unwrap();

        st.resolve_family_slot("ro");
        assert!(st.family.as_ref().unwrap().failed_langs.contains("ro"));

        write_tiny_remapped_pkg(&ro, "tiny-ro", "ro", 55);
        st.resolve_family_slot("ro");
        assert!(!st.engine.family().unwrap().model.contains("ro"));

        st.handle_set_languages(&["en".into(), "ro".into()]);
        assert!(!st.family.as_ref().unwrap().failed_langs.contains("ro"));
        st.resolve_family_slot("ro");
        assert!(st.engine.family().unwrap().model.contains("ro"));
    }

    #[test]
    fn b3_ensure_kept_memoizes_failure_for_same_languages() {
        let tmp = TempDir::new("kept-memo");
        let dir = tmp.0.join("pkg");
        fs::create_dir_all(dir.join("keep")).unwrap();
        fs::write(dir.join("keep/always.bin"), [0b0000_0001u8]).unwrap();

        let sink: Arc<dyn WorkerSink> = RecordingSink::new();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into()], None, sink);
        st.package_keep = Some(models::PackageKeepState {
            dir: dir.clone(),
            files: [("keep/always".into(), "keep/always.bin".into()), ("keep/en".into(), "keep/en.bin".into())]
                .into_iter()
                .collect(),
            cache: HashMap::new(),
            kept_key: None,
            kept_tokens: None,
        });

        st.ensure_kept(&["en".into()]);
        assert_eq!(st.package_keep.as_ref().unwrap().kept_key.as_deref(), Some("en"));
        assert_eq!(st.package_keep.as_ref().unwrap().kept_tokens, None);

        fs::write(dir.join("keep/en.bin"), [0b0000_0010u8]).unwrap();
        st.idle_has_more = false;
        st.ensure_kept(&["en".into()]);
        assert_eq!(st.package_keep.as_ref().unwrap().kept_tokens, None);
        assert!(!st.idle_has_more);
    }

    #[test]
    fn s1_snapshot_derives_lexicon_status_when_family_load_fails() {
        let tmp = TempDir::new("s1-drift");
        let en = tmp.0.join("tiny-en");
        fs::create_dir_all(&en).unwrap();
        fs::write(en.join("model.lmq4"), b"corrupt").unwrap();

        let sink: Arc<dyn WorkerSink> = RecordingSink::new();
        let mut st = make_worker_state(&minimal_languages_json(), vec!["en".into()], None, sink);
        let mut dirs = HashMap::new();
        dirs.insert("en".into(), en.to_string_lossy().into_owned());
        assert!(st.load_tiny_family(dirs, None).is_err());

        let snap = st.snapshot(EngineState::Failed, Some("model".into()), 0, 0, Some("bad".into()));
        assert_eq!(snap.model_id, None);
        assert!(!snap.has_neural_lm);
        assert!(snap.loaded_models.is_empty());
    }

    #[test]
    fn resolve_contained_path_rejects_traversal_and_escapes() {
        let tmp = TempDir::new("contained");
        let pkg = tmp.0.join("pkg");
        let outside = tmp.0.join("secret.bin");
        fs::create_dir_all(pkg.join("keep")).unwrap();
        fs::write(&outside, b"nope").unwrap();

        for bad in ["", "/etc/passwd", "../etc/passwd", "sub/../../escape", "a\\b", ".", "bad\0path"] {
            assert!(models::resolve_contained_path(&pkg, bad).is_err(), "expected {bad:?} to be rejected");
        }
        assert_eq!(models::resolve_contained_path(&pkg, "model.lmq4").unwrap(), pkg.join("model.lmq4"));
        assert_eq!(models::resolve_contained_path(&pkg, "keep/en.bin").unwrap(), pkg.join("keep/en.bin"));

        #[cfg(unix)]
        {
            let link = pkg.join("escape.bin");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            assert!(models::resolve_contained_path(&pkg, "escape.bin").is_err());
        }
    }

    #[test]
    fn state_key_is_stable_and_distinguishes_inputs() {
        let exact = crate::taps::exact_tap('a');
        let touch = crate::taps::Tap { keys: vec![('a', 0.0)], src: crate::protocol::TapSrc::Touch, space: None };
        let en = vec!["en".to_string()];
        let ro = vec!["ro".to_string()];
        let k0 = StateKey::compute(&en, "he", std::slice::from_ref(&exact));
        assert_eq!(k0, StateKey::compute(&en, "he", std::slice::from_ref(&exact)));
        assert_ne!(k0, StateKey::compute(&en, "he", &[touch]));
        assert_ne!(k0, StateKey::compute(&ro, "he", std::slice::from_ref(&exact)));
        assert_ne!(k0, StateKey::compute(&en, "hi", &[exact]));
    }
}

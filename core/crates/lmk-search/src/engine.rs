//! The prediction engine: context preparation (language header, truncation, token healing),
//! the prefix snapshot cache, search (full beam search or on-device fused search), and typed
//! replies.

use std::collections::HashMap;
use std::time::Instant;

use lmk_core::align::{NEG_INF, Tap};
use lmk_core::predict::{AcGate, MarginRule, autocorrect_candidates, base_margin, explain_autocorrect, finish};
use lmk_core::text::{Mode, detect_mode, ro_hint, truncation_start};
use lmk_core::unicode::{is_letter, is_space};
use lmk_core::{Candidate, HeaderStyle, Lexicons, Params};
use unicode_normalization::UnicodeNormalization;

use crate::LanguageModel;
use crate::fused::{FusedKnobs, FusedKnobsPatch, FusedState, FusedTiming};
use crate::rows::{ModelDecoder, Work};
use crate::search::{Cancelled, SearchResult, WordSearch, WordSearchInput, chunk_search};
use crate::tables::Masks;
use crate::vocab::Vocab;

/// Maximum number of tap distributions accepted in a single predict request.
pub const MAX_TAPS: usize = 48;
/// Maximum input context characters kept before head truncation.
pub const MAX_CONTEXT_CHARS_IN: usize = 200_000;
/// Chunk size stepped off the front when truncating oversized input context.
pub const CONTEXT_IN_STEP: usize = 10_000;

/// Context limits and decoder settings (`Engine.__init__` defaults).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineConfig {
    /// Maximum context characters kept after snap truncation.
    pub max_context_chars: usize,
    /// Character step subtracted when context exceeds `max_context_chars`.
    pub context_step_chars: usize,
    /// Maximum encoded prompt tokens before dropping leading tokens.
    pub max_context_tokens: usize,
    /// Token step dropped when context exceeds `max_context_tokens`.
    pub context_step_tokens: usize,
    /// Maximum prefix snapshots retained in the LRU cache.
    pub cache_entries: usize,
    /// Tokens a decode may generate after the prefix.
    pub max_gen: usize,
    /// Tokens per [`Engine::prewarm`] call (0: no prewarming).
    pub prewarm_tokens: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_context_chars: 6000,
            context_step_chars: 1000,
            max_context_tokens: 1800,
            context_step_tokens: 256,
            cache_entries: 16,
            max_gen: 24,
            prewarm_tokens: 0,
        }
    }
}

/// Per-request words-mode search override.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchKind {
    /// Full vocabulary beam search from the context snapshot on every keystroke.
    #[default]
    Full,
    /// Fused lexicon + tap trie first-token search.
    Fused,
}

/// Which search backend is active on [`Engine`] in words mode.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum SearchMode {
    /// Full beam search from the context snapshot on every keystroke.
    #[default]
    Full,
    /// Fused first-token search configured with [`FusedKnobs`].
    Fused(Box<FusedKnobs>),
}

impl SearchMode {
    /// Mode identifier string (`"full"` or `"fused"`).
    pub fn name(&self) -> &'static str {
        match self {
            SearchMode::Full => "full",
            SearchMode::Fused(_) => "fused",
        }
    }
}

/// Errors of `handle`: bad input (reported to the client) or a superseded request.
#[derive(Clone, Debug, PartialEq)]
pub enum EngineError {
    /// Client request validation or state error message.
    Invalid(String),
    /// Request was superseded or cancelled before finishing.
    Cancelled,
}

impl From<Cancelled> for EngineError {
    fn from(_: Cancelled) -> Self {
        EngineError::Cancelled
    }
}

impl From<String> for EngineError {
    fn from(s: String) -> Self {
        EngineError::Invalid(s)
    }
}

/// A validated predict message.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictRequest {
    /// Preceding editor text before the cursor.
    pub context: String,
    /// Tap distributions for the current word being typed.
    pub taps: Vec<Tap>,
    /// Maximum number of suggestions to return (`1..=20`).
    pub n: usize,
    /// Include extra search candidates in the reply for debugging.
    pub debug: bool,
    /// Tunable search and scoring parameters.
    pub params: Params,
    /// Selected languages, primary first (empty = all).
    pub languages: Vec<String>,
    /// Local-engine extension: explicit routed language override (e.g. from a multi-language
    /// hysteresis router). When `Some`, controls the prompt header, `language` reply field, and
    /// language-specific autocorrect rules while `languages` continues to supply the full union
    /// of selected lexicons.
    pub language: Option<String>,
    /// Search backend override for this request (`None` uses the engine's configured mode).
    pub search: Option<SearchKind>,
    /// Optional per-request fused search knob overrides applied atop the engine's knobs.
    pub fused_patch: Option<FusedKnobsPatch>,
    /// Local-engine extension (`explain`): 0 = off; >= 1 = the reply explains its autocorrect
    /// decision (`explain`: the literal and every candidate's margin, required margin, rule,
    /// gate); D > 1 also rescores the best D suggestions exactly (the eval's offline
    /// re-decisions). Normal replies are unchanged.
    pub explain: usize,
    /// Per tap: `log P(space | press)` of a letter press near the space bar (tap field `space`;
    /// None: not given). The tap's keys are the letters' distribution given a letter.
    pub tap_space: Vec<Option<f64>>,
    /// The previous word ended with an ambiguous space press (request field `merge`).
    pub merge: Option<MergeInfo>,
}

/// Model work counters and timing breakdown for [`PredictReply`].
#[derive(Clone, Debug, PartialEq)]
pub struct PredictTimingInfo {
    /// Total prediction call duration in milliseconds.
    pub total_ms: f64,
    /// Context prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Search duration in milliseconds (excluding prefill).
    pub search_ms: f64,
    /// Decoder steps executed.
    pub steps: usize,
    /// Beam width configured for this request.
    pub beams: usize,
    /// True if the context prefix snapshot was served from cache.
    pub cache_hit: bool,
    /// Low-level model row/step/token work counters.
    pub work: Work,
    /// Optional fused search timing breakdown.
    pub fused: Option<FusedTiming>,
}

/// Typed autocorrect or split recommendation returned by [`Engine::predict`].
#[derive(Clone, Debug, PartialEq)]
pub struct PredictAutocorrect {
    /// Replacement text for the active word or split pair.
    pub text: String,
    /// Log-probability margin over the typed literal.
    pub margin: f64,
    /// True when autocorrect splits one word into two.
    pub split: bool,
}

/// Typed space-bar merge recommendation returned by [`Engine::predict`].
#[derive(Clone, Debug, PartialEq)]
pub struct PredictMerge {
    /// Joined replacement word spanning the previous word, space, and current word.
    pub text: String,
    /// Log-probability margin over leaving them separate.
    pub margin: f64,
}

/// Literal candidate summary inside [`PredictExplain`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExplainLiteral {
    /// Literal typed string (`Tap::argmax` concatenation).
    pub text: String,
    /// LM log-probability assigned to the literal.
    pub lm: f64,
    /// Full tap alignment score for the literal.
    pub full: f64,
    /// Prefix tap alignment score for the literal.
    pub spatial: f64,
    /// True when the LM score came from exact model evaluation rather than an estimate.
    pub exact: bool,
}

/// Per-candidate autocorrect evaluation entry inside [`PredictExplain`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExplainCand {
    /// Candidate word text.
    pub text: String,
    /// Leading whitespace string prepended before `text`.
    pub lead: String,
    /// Candidate LM log-probability.
    pub lm: f64,
    /// Candidate full tap alignment score.
    pub full: f64,
    /// Candidate prefix tap alignment score.
    pub spatial: f64,
    /// Word-boundary log-probability after the candidate.
    pub end: f64,
    /// True when the candidate was rescored with exact model probabilities.
    pub exact: bool,
    /// True when this candidate appears in the prediction strip.
    pub shown: bool,
    /// Autocorrect margin of this candidate over the literal.
    pub margin: f64,
    /// Required margin under the winning rule, if applicable.
    pub need: Option<f64>,
    /// Lexicon rule name determining `need`.
    pub rule: Option<MarginRule>,
    /// Exclusion gate name if disqualified (`None` means eligible).
    pub gate: Option<AcGate>,
}

/// Split or merge choice trace inside [`PredictExplain`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExplainChoice {
    /// Replacement text chosen by the space-bar fix.
    pub text: String,
    /// Log-probability margin over the unfixed reading.
    pub margin: f64,
}

/// Autocorrect decision explanation produced when `PredictRequest::explain > 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictExplain {
    /// Reason autocorrect evaluation was skipped (`"mode"`, `"taps"`, `"literal"`, `"empty"`), if any.
    pub skip: Option<&'static str>,
    /// Context-dependent base autocorrect margin before lexicon rules.
    pub base: f64,
    /// Scored typed literal summary (`None` when the search produced no literal).
    pub literal: Option<ExplainLiteral>,
    /// Candidate evaluations in decision order.
    pub cands: Vec<ExplainCand>,
    /// Space-bar split evaluation outcome when computed.
    pub split: Option<ExplainChoice>,
    /// True when `split` space-bar fix ran for this explain payload.
    pub split_evaluated: bool,
    /// Space-bar merge evaluation outcome when evaluated.
    pub merge: Option<ExplainChoice>,
    /// True when `merge` was evaluated for this explain payload.
    pub merge_evaluated: bool,
}

/// Typed prediction response returned by [`Engine::predict`].
#[derive(Clone, Debug, PartialEq)]
pub struct PredictReply {
    /// Active text mode (`Words` or `Chunks`).
    pub mode: Mode,
    /// Selected or routed language code for the active word.
    pub language: String,
    /// Top ranked strip candidates.
    pub suggestions: Vec<Candidate>,
    /// Scored typed literal candidate, if available.
    pub literal: Option<Candidate>,
    /// Single-word autocorrect or split recommendation, if triggered.
    pub autocorrect: Option<PredictAutocorrect>,
    /// Space-bar merge recommendation, if triggered.
    pub merge: Option<PredictMerge>,
    /// Whether merge evaluation ran on this request (controls `"merge"` presence in wire JSON).
    pub merge_evaluated: bool,
    /// Optional autocorrect decision trace when `PredictRequest::explain > 0`.
    pub explain: Option<PredictExplain>,
    /// Extended top candidates when `PredictRequest::debug` is true.
    pub candidates: Option<Vec<Candidate>>,
    /// Timing and work accounting.
    pub timing: PredictTimingInfo,
}

/// Request field `merge` for ambiguous space presses: the word before the current one ended with a space
/// press that may have been a letter aimed at the row above the bar.
#[derive(Clone, Debug, PartialEq)]
pub struct MergeInfo {
    /// The context of the previous word (the request's context is `context + word + " "`).
    pub context: String,
    /// The previous word's taps.
    pub taps: Vec<Tap>,
    /// The space press: its letters (given a letter) and `log P(space | press)`.
    pub press: Tap,
    /// Log-probability of the space key versus tapping a letter.
    pub press_space: f64,
}

pub(crate) fn cap_context_chars(raw: &str) -> String {
    let len = raw.chars().count();
    if len <= MAX_CONTEXT_CHARS_IN {
        return raw.to_owned();
    }
    let over = len - MAX_CONTEXT_CHARS_IN;
    let skip = (over / CONTEXT_IN_STEP + 1) * CONTEXT_IN_STEP;
    raw.chars().skip(skip).collect()
}

/// LRU of prefix snapshots; misses extend the longest cached prefix.
#[derive(Debug)]
pub struct SnapshotCache<S> {
    /// Maximum prefix entries retained in the LRU cache.
    pub max_entries: usize,
    entries: Vec<(Vec<u32>, S)>,
    /// Number of cache lookups satisfied without prefill.
    pub hits: usize,
    /// Number of cache lookups requiring prefix extension.
    pub misses: usize,
}

impl<S: Clone> SnapshotCache<S> {
    /// Creates an empty prefix snapshot cache bounded by `max_entries`.
    pub fn new(max_entries: usize) -> Self {
        Self { max_entries, entries: Vec::new(), hits: 0, misses: 0 }
    }

    /// `(snapshot, cache hit, tokens prefilled)`.
    pub fn get<M: LanguageModel<Snapshot = S>>(&mut self, model: &mut M, ids: &[u32]) -> (S, bool, usize) {
        if let Some(i) = self.entries.iter().position(|(k, _)| k == ids) {
            let e = self.entries.remove(i);
            let s = e.1.clone();
            self.entries.push(e);
            self.hits += 1;
            return (s, true, 0);
        }
        self.misses += 1;
        let mut base: Option<usize> = None;
        for (i, (k, _)) in self.entries.iter().enumerate() {
            if k.len() < ids.len() && base.is_none_or(|b| k.len() > self.entries[b].0.len()) && ids.starts_with(k) {
                base = Some(i);
            }
        }
        let start = base.map_or(0, |b| self.entries[b].0.len());
        let snap = model.prefill(&ids[start..], base.map(|b| &self.entries[b].1));
        self.entries.push((ids.to_vec(), snap.clone()));
        while self.entries.len() > self.max_entries.max(1) {
            self.entries.remove(0);
        }
        (snap, false, ids.len() - start)
    }

    /// Evicts every cached prefix snapshot.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Drops the entry for exactly `ids` (if cached).
    pub fn remove(&mut self, ids: &[u32]) {
        self.entries.retain(|(k, _)| k != ids);
    }

    /// Number of cached prefixes.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no prefix snapshots are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The longest cached proper prefix of `ids`: `(length, snapshot)` (the LRU order is kept).
    pub fn longest_proper(&self, ids: &[u32]) -> Option<(usize, S)> {
        self.entries
            .iter()
            .filter(|(k, _)| k.len() < ids.len() && ids.starts_with(k))
            .max_by_key(|(k, _)| k.len())
            .map(|(k, s)| (k.len(), s.clone()))
    }

    /// Length of the longest cached prefix of `ids` (`ids` itself included).
    pub fn cached_prefix(&self, ids: &[u32]) -> usize {
        self.entries.iter().filter(|(k, _)| ids.starts_with(k)).map(|(k, _)| k.len()).max().unwrap_or(0)
    }
}

/// Where the kept context will start once the text passes the next truncation cut
/// ([`truncation_start`] of a longer text), if the known `chars` already decide it (the snap to
/// the next word start lies inside them); `None` when the cut is more than one step away.
pub fn next_cut_start(chars: &[char], max_chars: usize, step: usize, snap_window: usize) -> Option<usize> {
    let len = chars.len();
    let step = step.max(1);
    // the next cut and the text length at which it takes effect
    let cut = if len <= max_chars { step } else { ((len - max_chars) / step + 2) * step };
    let at = max_chars + cut - step + 1;
    if at > len + step || cut >= len {
        return None;
    }
    let limit = cut + snap_window;
    let mut i = cut;
    while i < limit && i < len && !is_space(chars[i]) {
        i += 1;
    }
    if i == limit {
        return Some(cut); // no word boundary in the window: the cut stays where it is
    }
    if i >= len {
        return None; // the window runs past the known text
    }
    while i < len && is_space(chars[i]) {
        i += 1;
    }
    (i < len).then_some(i)
}

/// The engine over a model `M`.
pub struct Engine<M: LanguageModel> {
    /// Loaded language model backend.
    pub model: M,
    /// Token vocabulary and byte tables.
    pub vocab: Vocab,
    /// Loaded language lexicons and detection tables.
    pub lex: Lexicons,
    /// Default request prediction parameters.
    pub params: Params,
    /// Context window and decoder configuration limits.
    pub cfg: EngineConfig,
    pub(crate) masks: Masks,
    /// LRU prefix snapshot cache across requests.
    pub cache: SnapshotCache<M::Snapshot>,
    header_ids: HashMap<(String, HeaderStyle), Vec<u32>>,
    /// Active word search backend (`Full` or `Fused`).
    pub mode: SearchMode,
    pub(crate) fused: FusedState<M::Snapshot>,
    pub(crate) emoji: Option<crate::emoji::EmojiService>,
    /// LM work of the last request.
    pub last_work: Work,
    /// Model name reported by diagnostics.
    pub model_name: String,
    // The last predict's context (NFC), language and header style: what [`Engine::prewarm`]
    // works ahead of.
    last_context: Option<(String, String, HeaderStyle)>,
    // The cache entry the last [`Engine::prewarm`] slice made: the next slice extends it and
    // replaces it, so prewarming holds one cache entry, not one per slice (which would evict
    // the contexts in use).
    prewarm_entry: Option<Vec<u32>>,
    /// Called after a lexicon is added (e.g. a toy LM built from the lexicons).
    pub lexicon_hook: Option<LexiconHook<M>>,
}

/// See [`Engine::lexicon_hook`].
pub type LexiconHook<M> = Box<dyn FnMut(&mut M, &Lexicons)>;

impl<M: LanguageModel> std::fmt::Debug for Engine<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine").field("vocab", &self.vocab).field("mode", &self.mode).finish_non_exhaustive()
    }
}

// What an autocorrect decision saw (the reply's `explain`): the literal and the candidates
// that may autocorrect (or, with `explain` D > 1, the best D suggestions), and which of them
// carry an exact (rescored) LM.
#[derive(Clone, Debug)]
pub(crate) struct AcInputs {
    pub(crate) literal: Candidate,
    pub(crate) cands: Vec<Candidate>,
    pub(crate) exact: Vec<bool>,
    pub(crate) lit_exact: bool,
}

// Autocorrect override computed by a specialized search (replacing `finish`'s decision).
#[derive(Clone, Debug)]
pub(crate) enum AcOverride {
    UseCore,
    Force(Option<lmk_core::predict::Autocorrect>),
}

// Output of `Engine::search_words` / the internal search: the result plus its LM work.
pub(crate) struct Searched {
    pub(crate) res: SearchResult,
    pub(crate) work: Work,
    pub(crate) hit: bool,
    pub(crate) prefill_ms: f64,
    pub(crate) fused: Option<FusedTiming>,
    // The search's own autocorrect decision (the fused search's exact +S), replacing the
    // one `finish` makes from the candidates.
    pub(crate) autocorrect: AcOverride,
    // What that decision saw (for `explain`).
    pub(crate) ac_inputs: Option<AcInputs>,
}

impl<M: LanguageModel> Engine<M> {
    /// Creates an engine over `model`, `vocab`, and `lex` with default config and full search mode.
    pub fn new(model: M, vocab: Vocab, lex: Lexicons) -> Self {
        Self::with_config(model, vocab, lex, EngineConfig::default(), SearchMode::Full)
    }

    /// Creates an engine over `model`, `vocab`, and `lex` with explicit config and search mode.
    pub fn with_config(model: M, vocab: Vocab, lex: Lexicons, cfg: EngineConfig, mode: SearchMode) -> Self {
        assert!(vocab.n_model <= model.vocab_size(), "vocab {} > model {}", vocab.n_model, model.vocab_size());
        let masks = Masks::new(&vocab, None);
        let cache = SnapshotCache::new(cfg.cache_entries);
        Self {
            model,
            masks,
            vocab,
            lex,
            params: Params::default(),
            cfg,
            cache,
            header_ids: HashMap::new(),
            mode,
            fused: FusedState::default(),
            emoji: None,
            last_work: Work::default(),
            model_name: "model".into(),
            last_context: None,
            prewarm_entry: None,
            lexicon_hook: None,
        }
    }

    /// Loads a gzip-compressed lexicon table for `code` and invalidates lexicon-dependent caches.
    pub fn add_lexicon(&mut self, code: &str, tsv_gz: &[u8]) -> Result<(), String> {
        self.lex.add_tsv_gz(code, tsv_gz)?;
        self.on_lexicon_added(code);
        Ok(())
    }

    /// Lists language codes that currently have loaded lexicon frequency tables.
    pub fn lexicons(&self) -> Vec<String> {
        self.lex.languages.iter().filter(|l| self.lex.counts(&l.code).is_some()).map(|l| l.code.clone()).collect()
    }

    /// Performs one bounded slice of idle prewarming (fused path-index build or prefix snapshot).
    pub fn idle(&mut self) -> bool {
        self.fused_prewarm() || self.prewarm()
    }

    /// After a lexicon was added: caches that depend on it are dropped; the hook runs.
    pub fn on_lexicon_added(&mut self, _code: &str) {
        if let Some(h) = self.lexicon_hook.as_mut() {
            h(&mut self.model, &self.lex);
            self.cache.clear();
        }
        self.fused.reset();
    }

    /// Removes `code` from `self.lex` and immediately invalidates all lexicon-dependent caches.
    pub fn remove_lexicon(&mut self, code: &str) -> bool {
        let removed = self.lex.remove(code);
        if removed {
            if let Some(h) = self.lexicon_hook.as_mut() {
                h(&mut self.model, &self.lex);
                self.cache.clear();
            }
            self.fused.reset();
        }
        removed
    }

    /// Forgets every word state of the fused search, keeping the per-selection data
    /// (forms, tries, token paths).
    pub fn forget_words(&mut self) {
        self.fused.forget_words();
    }

    /// Restricts the model's output (and the search's masks) to `kept` token ids.
    pub fn set_kept(&mut self, kept: Option<&[u32]>) {
        self.model.set_kept(kept);
        self.masks = Masks::new(&self.vocab, kept);
        self.cache.clear();
        self.fused.reset();
    }

    /// Supported language codes.
    pub fn supported(&self) -> Vec<String> {
        self.lex.languages.iter().map(|l| l.code.clone()).collect()
    }

    /// `(prefix ids fed to the model, healing remainder R)` (`Engine.prepare_context`).
    pub fn prepare_context(&mut self, context: &str, language: &str, header_style: HeaderStyle) -> (Vec<u32>, Vec<u8>) {
        let key = (language.to_owned(), header_style);
        if !self.header_ids.contains_key(&key) {
            let text = self.lex.header(language, header_style);
            let ids = if text.is_empty() { Vec::new() } else { self.vocab.encode(&text) };
            self.header_ids.insert(key.clone(), ids);
        }
        let header = self.header_ids[&key].clone();
        let start = truncation_start(context, self.cfg.max_context_chars, self.cfg.context_step_chars, 200);
        let text: String = context.chars().skip(start).collect();
        let mut ids = if text.is_empty() { Vec::new() } else { self.vocab.encode(&text) };
        if ids.len() > self.cfg.max_context_tokens {
            let over = ids.len() - self.cfg.max_context_tokens;
            let drop = (over / self.cfg.context_step_tokens + 1) * self.cfg.context_step_tokens;
            ids.drain(..drop.min(ids.len()));
        }
        if header.is_empty() {
            // no header: [EOS, EOS] behaves like a document start
            let eos2 = vec![self.vocab.eos, self.vocab.eos];
            let Some(&last) = ids.last() else { return (eos2, Vec::new()) };
            let head = if ids.len() > 1 { ids[..ids.len() - 1].to_vec() } else { eos2 };
            return (head, self.vocab.tok(last).to_vec());
        }
        let Some(&last) = ids.last() else { return (header, Vec::new()) };
        let mut prefix = header;
        prefix.extend_from_slice(&ids[..ids.len() - 1]);
        (prefix, self.vocab.tok(last).to_vec())
    }

    /// Idle-time work (the host calls it while no request waits): when the text is within one
    /// truncation step of the next context cut, prefills (at most `cfg.prewarm_tokens` per call)
    /// the prefix the context will have after that cut, into the snapshot cache. Without it the
    /// first word after a cut re-prefills the whole kept window at once (~1,000 chars: over a
    /// second on a desktop, several on a phone); with it that word finds the prefix cached and
    /// only its newest tokens are left. Returns whether it did any work (call again until false).
    pub fn prewarm(&mut self) -> bool {
        let budget = self.cfg.prewarm_tokens;
        let Some((context, language, header_style)) = self.last_context.clone() else { return false };
        if budget == 0 {
            return false;
        }
        let chars: Vec<char> = context.chars().collect();
        let Some(start) = next_cut_start(&chars, self.cfg.max_context_chars, self.cfg.context_step_chars, 200) else {
            return false;
        };
        let text: String = chars[start..].iter().collect();
        let mut ids = self.vocab.encode(&text);
        // the last two tokens may merge with the text still to come: leave them out
        ids.truncate(ids.len().saturating_sub(2));
        if ids.is_empty() || ids.len() > self.cfg.max_context_tokens {
            return false;
        }
        let key = (language.clone(), header_style);
        if !self.header_ids.contains_key(&key) {
            let h = self.lex.header(&language, header_style);
            let hid = if h.is_empty() { Vec::new() } else { self.vocab.encode(&h) };
            self.header_ids.insert(key.clone(), hid);
        }
        let header = &self.header_ids[&key];
        if header.is_empty() {
            return false; // header-less contexts start with [EOS, EOS] + the text: not prewarmed
        }
        let mut target = header.clone();
        target.extend_from_slice(&ids);
        let have = self.cache.cached_prefix(&target);
        if have >= target.len() {
            return false;
        }
        let end = (have.max(header.len()) + budget).min(target.len());
        self.cache.get(&mut self.model, &target[..end]);
        if let Some(prev) = self.prewarm_entry.take()
            && prev.len() < end
            && target[..end].starts_with(&prev)
        {
            self.cache.remove(&prev);
        }
        self.prewarm_entry = Some(target[..end].to_vec());
        true
    }

    // Prefix snapshot from the cache (prefilling what is missing).
    pub(crate) fn snapshot(&mut self, prefix: &[u32]) -> (M::Snapshot, bool, usize) {
        self.cache.get(&mut self.model, prefix)
    }

    // The full search (server semantics) for a prepared context.
    pub(crate) fn search_full(
        &mut self,
        prefix: &[u32],
        rem: &[u8],
        mode: Mode,
        lead_allowed: bool,
        req: &PredictRequest,
        context: &str,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Searched, Cancelled> {
        let t1 = Instant::now();
        let (snap, hit, prefilled) = self.snapshot(prefix);
        let prefill_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let mut dec = ModelDecoder::new(&mut self.model, &snap, self.cfg.max_gen);
        let res = if mode == Mode::Chunks {
            chunk_search(&self.vocab, &mut self.masks, rem, &req.params, cancel, &mut dec)?
        } else {
            let mut ws = WordSearch::new(
                &self.vocab,
                &mut self.masks,
                WordSearchInput {
                    rem,
                    lead_allowed,
                    taps: &req.taps,
                    params: &req.params,
                    n: req.n,
                    ro_hint: ro_hint(context),
                    has_context: context.chars().any(is_letter),
                },
                cancel,
            );
            ws.run(&mut dec)?
        };
        let mut work = dec.work;
        work.prefill_tokens += prefilled;
        Ok(Searched { res, work, hit, prefill_ms, fused: None, autocorrect: AcOverride::UseCore, ac_inputs: None })
    }

    /// Runs prediction and returns the structured [`PredictReply`]. `cancel()` (polled once
    /// per search step) stops it when superseded by a newer request.
    pub fn predict(&mut self, req: &PredictRequest, cancel: &dyn Fn() -> bool) -> Result<PredictReply, EngineError> {
        self.predict_with(req, cancel, &|| false)
    }

    /// [`Engine::predict`] with two levels of latest-wins supersession:
    /// `cancel()` = a newer request for another word (or other options): stop everything;
    /// `superseded()` = a newer request for the same word (only the taps differ): stop the work
    /// only this request needs (its keystroke search and space decision) while finishing shared
    /// word-start work.
    pub fn predict_with(
        &mut self,
        req: &PredictRequest,
        cancel: &dyn Fn() -> bool,
        superseded: &dyn Fn() -> bool,
    ) -> Result<PredictReply, EngineError> {
        if req.taps.len() > MAX_TAPS {
            return Err(EngineError::Invalid(format!("at most {MAX_TAPS} taps")));
        }
        if !(1..=20).contains(&req.n) {
            return Err(EngineError::Invalid("n must be an integer in [1, 20]".into()));
        }
        let t0 = Instant::now();
        let context: String = cap_context_chars(&req.context).nfc().collect();
        let languages = self.lex.resolve(&req.languages)?;
        let literal: String = req.taps.iter().map(Tap::argmax).collect();
        let language = req
            .language
            .as_deref()
            .filter(|l| languages.iter().any(|x| x == l))
            .map_or_else(|| self.lex.detect(&context, &languages, &literal), str::to_owned);
        self.last_context = Some((context.clone(), language.clone(), req.params.header_style));
        let mode = detect_mode(&context, !req.taps.is_empty());
        if cancel() {
            return Err(EngineError::Cancelled);
        }
        let any = || cancel() || superseded();
        let lead_allowed = req.taps.is_empty() && context.chars().next_back().is_some_and(|c| !is_space(c));
        let kind = req.search.unwrap_or(match self.mode {
            SearchMode::Full => SearchKind::Full,
            SearchMode::Fused(_) => SearchKind::Fused,
        });
        let t_search0 = Instant::now();
        let mut fused_kn: Option<FusedKnobs> = None;
        let s = if kind == SearchKind::Fused && mode == Mode::Words {
            let base = match &self.mode {
                SearchMode::Fused(k) => (**k).clone(),
                SearchMode::Full => FusedKnobs::default(),
            };
            let knobs = match &req.fused_patch {
                Some(patch) => base.apply_patch(patch)?,
                None => base,
            };
            let s = self.search_fused(&context, &language, req, &knobs, cancel, superseded)?;
            fused_kn = Some(knobs);
            s
        } else {
            // (the full search starts over for every request: nothing to finish for a newer one)
            let (prefix, rem) = self.prepare_context(&context, &language, req.params.header_style);
            self.search_full(&prefix, &rem, mode, lead_allowed, req, &context, &any)?
        };
        let search_elapsed_ms = t_search0.elapsed().as_secs_f64() * 1000.0;
        let p = &req.params;
        let mut pred = finish(
            &context,
            &req.taps,
            req.n,
            p,
            &req.languages,
            &self.lex,
            &s.res.candidates,
            s.res.literal.as_ref(),
        )?;
        if let AcOverride::Force(ac) = &s.autocorrect {
            pred.autocorrect.clone_from(ac);
        } else if pred.language != language
            && let Some(lit) = pred.literal.as_ref()
            && lit.lm > NEG_INF
            && !pred.shown.is_empty()
            && req.taps.len() >= 2
        {
            let gate: Vec<String> = if req.languages.is_empty() { vec![language.clone()] } else { languages.clone() };
            let eligible = autocorrect_candidates(
                &context,
                mode,
                lit,
                &s.res.candidates,
                req.n,
                &languages,
                p,
                &self.lex,
                &pred.shown,
            );
            pred.autocorrect =
                lmk_core::predict::autocorrect(&context, &req.taps, p, lit, &eligible, &gate, &language, &self.lex);
        }
        pred.language.clone_from(&language);
        // Space-bar typo recovery (MERGE / SPLIT), knob-gated.
        let fix = match &fused_kn {
            Some(kn) if (kn.merge && req.merge.is_some()) || kn.split => {
                Some(self.space_fix(&context, &language, req, kn, &mut pred, cancel, superseded)?)
            }
            _ => None,
        };
        let split = fix.as_ref().is_some_and(|f| f.split.is_some());
        let explain =
            (req.explain > 0).then(|| self.build_explain(&context, req, mode, &language, &pred, &s, fix.as_ref()));
        let merge_evaluated = fix.is_some() && req.merge.is_some();
        let merge = fix
            .as_ref()
            .filter(|_| req.merge.is_some())
            .and_then(|f| f.merge.as_ref().map(|a| PredictMerge { text: a.text.clone(), margin: a.margin }));
        let candidates = req.debug.then(|| s.res.candidates.iter().take(10).cloned().collect());
        let autocorrect = pred.autocorrect.map(|a| PredictAutocorrect { text: a.text, margin: a.margin, split });
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut work = s.work;
        if let Some(f) = &fix {
            work.rows += f.work.rows + f.joined.rows;
            work.steps += f.work.steps + f.joined.steps;
            work.prefill_tokens += f.joined.prefill_tokens;
        }
        self.last_work = work;
        let mut fused = s.fused;
        if let (Some(f), Some(ft)) = (&fix, &mut fused) {
            ft.spacefix = Some(f.timing());
        }
        Ok(PredictReply {
            mode,
            language: pred.language,
            suggestions: pred.shown,
            literal: pred.literal,
            autocorrect,
            merge,
            merge_evaluated,
            explain,
            candidates,
            timing: PredictTimingInfo {
                total_ms,
                prefill_ms: s.prefill_ms,
                search_ms: search_elapsed_ms - s.prefill_ms,
                steps: s.res.steps,
                beams: p.beams,
                cache_hit: s.hit,
                work,
                fused,
            },
        })
    }

    fn build_explain(
        &self,
        context: &str,
        req: &PredictRequest,
        mode: Mode,
        language: &str,
        pred: &lmk_core::predict::Prediction,
        s: &Searched,
        fix: Option<&crate::fused::SpaceFix>,
    ) -> PredictExplain {
        let p = &req.params;
        let skip = if mode != Mode::Words {
            Some("mode")
        } else if req.taps.len() < 2 {
            Some("taps")
        } else if pred.literal.as_ref().is_none_or(|l| l.lm == NEG_INF) {
            Some("literal")
        } else if pred.shown.is_empty() {
            Some("empty")
        } else {
            None
        };
        let choice = |a: &Option<lmk_core::predict::Autocorrect>| {
            a.as_ref().map(|a| ExplainChoice { text: a.text.clone(), margin: a.margin })
        };
        let split_evaluated = fix.is_some();
        let merge_evaluated = fix.is_some() && req.merge.is_some();
        let split = fix.and_then(|f| choice(&f.split));
        let merge = fix.filter(|_| req.merge.is_some()).and_then(|f| choice(&f.merge));
        let Some(lit0) = pred.literal.as_ref() else {
            return PredictExplain {
                skip,
                base: 0.0,
                literal: None,
                cands: Vec::new(),
                split,
                split_evaluated,
                merge,
                merge_evaluated,
            };
        };
        let languages = self.lex.resolve(&req.languages).unwrap_or_default();
        let (lit, cands, exact, lit_exact) = if let Some(x) = &s.ac_inputs {
            (x.literal.clone(), x.cands.clone(), x.exact.clone(), x.lit_exact)
        } else {
            let c = autocorrect_candidates(
                context,
                mode,
                lit0,
                &s.res.candidates,
                req.n,
                &languages,
                p,
                &self.lex,
                &pred.shown,
            );
            let n = c.len();
            (lit0.clone(), c, vec![false; n], false)
        };
        let gate: Vec<String> = if req.languages.is_empty() { vec![language.to_owned()] } else { languages };
        let ex = explain_autocorrect(context, &req.taps, p, &lit, &cands, &gate, language, &self.lex);
        let shown: Vec<&str> = pred.shown.iter().map(|c| c.text.as_str()).collect();
        let cands = ex
            .into_iter()
            .zip(exact)
            .map(|(e, is_exact)| ExplainCand {
                text: e.cand.text.clone(),
                lead: e.cand.lead,
                lm: e.cand.lm,
                full: e.cand.full,
                spatial: e.cand.spatial,
                end: e.cand.end,
                exact: is_exact,
                shown: shown.contains(&e.cand.text.as_str()),
                margin: e.margin,
                need: e.need,
                rule: e.rule,
                gate: e.gate,
            })
            .collect();
        PredictExplain {
            skip,
            base: base_margin(context, p),
            literal: Some(ExplainLiteral {
                text: lit.text,
                lm: lit.lm,
                full: lit.full,
                spatial: lit.spatial,
                exact: lit_exact,
            }),
            cands,
            split,
            split_evaluated,
            merge,
            merge_evaluated,
        }
    }
}

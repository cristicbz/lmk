//! The fused first-token search (`V4 m=8 +S`): no beam search. Every lexicon form of the selected
//! languages is a candidate, scored by
//!
//! ```text
//! LM(w) = Σ exact log-probs along w's canonical token path while rows exist
//!         + log P(boundary | w)                       when its last node has a row, else
//!         + τ·log f(w) − log Σ_{w' under F} f(w')^τ   (the unigram split at the frontier F)
//! total(w) = LM(w) + spatial(w)                       (the tap DP over a char trie)
//! ```
//!
//! * **Word start** (a new context before the caret or a new detected language): the context
//!   prefill gives the root row; up to 64 single-token words not in the lexicon are generated
//!   from its top tokens; ONE call of `m` rows computes the `m` likeliest first tokens' rows.
//! * **Keystroke**: one DP column over the char trie (per tap, kept: backspace pops), the best
//!   forms by total (48 per lead) rescored exactly with the `Aligner`, then at most `k` lazy
//!   rows: the frontier nodes of the 4 best candidates and the literal. Rows persist for the
//!   word: they depend on the context only.
//! * **Literal**: a form's LM, or (not a form) its exact part + `oov_a + oov_b × tokens left`.
//! * **Space decision (+S)**: when a shown suggestion passes autocorrect's gates, the literal
//!   and every such suggestion get their exact LM (teacher-forced, one call for all) before
//!   the engine's autocorrect rule decides.
//!
//! Model calls go through [`LanguageModel::step_multi`] (rows on different snapshots in one
//! call): a node's row is a prefill-style row on the deepest *parked* ancestor snapshot (the
//! context, or a node computed earlier), parked; children of the context or of one parked node
//! continue it without keeping their KV (the boundary call); the +S chains are teacher-forced
//! rows. A keystroke's lazy rows are one call, its +S rescoring another.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::time::Instant;

use half::f16;
use lmk_core::align::{Aligner, NEG_INF, Tap, logaddexp};
use lmk_core::predict::{
    Autocorrect, autocorrect, autocorrect_candidates, base_margin, keeps_deliberate_accents, required_margin,
    shown_suggestions,
};
use lmk_core::text::{Mode, context_word, detect_mode, plausible_correction, truncation_start};
use lmk_core::unicode::{is_letter, is_space, lower};
use lmk_core::{Candidate, HeaderStyle, Lexicons, Params};
use lmk_num::LossyFrom;
use serde::Deserialize;

use crate::engine::{AcInputs, AcOverride, Engine, EngineError, PredictRequest, Searched};
use crate::lexcands::{FastAlign, Forms, IndexWork, PathIndex, PathIndexes, SideLex, TrieDp};
use crate::rows::{Row, Work};
use crate::search::SearchResult;
use crate::util::Lru;
use crate::vocab::Vocab;
use crate::{LanguageModel, MultiRow};

/// Knobs of the fused search (PORT's evaluated settings by default). Per request:
/// `params: {"fused_<name>": value}`.
#[derive(Clone, Debug, PartialEq)]
pub struct FusedKnobs {
    /// Rows of the word-boundary call (the likeliest first tokens).
    pub m: usize,
    /// Lazy rows per keystroke.
    pub k: usize,
    /// Per-language `k` (`fused_k_<code>`), e.g. more rows for heavily inflected languages.
    pub k_lang: Vec<(String, usize)>,
    /// Candidates (distinct texts, by total) whose frontier nodes may get a keystroke's rows.
    pub top: usize,
    /// Single-token words generated from the root row's top tokens.
    pub generate: usize,
    /// Generate words at a text start too (default off: on an empty text the root row is the
    /// header's, and its likeliest tokens are English or digits whatever the language).
    pub gen_text_start: bool,
    /// Frequency of a non-lexicon word (generated, or the literal under the floor model).
    pub floor_ppm: f64,
    /// Exponent of the unigram split.
    pub tau: f64,
    /// The literal model beyond the exact rows: per-word base log-probability (`oov_a + oov_b` per token).
    pub oov_a: f64,
    /// Per-token penalty added to the literal beyond the exact rows.
    pub oov_b: f64,
    /// Exact rescoring of the literal and the autocorrect-eligible suggestions (+S).
    pub space: bool,
    /// Forms per lead rescored exactly per request.
    pub shortlist: usize,
    /// Parked node snapshots per word (KV of computed nodes, reused as prefill bases; each holds
    /// a small KV arena, ~1.5 MB).
    pub park: usize,
    /// The side lexicon's prior (0: off): every word of the text before the caret that is no
    /// form of the selection is a candidate with frequency `ctx_ppm` x its occurrences (ppm,
    /// like the lexicon forms: it joins the unigram split of its token classes).
    pub ctx_ppm: f64,
    /// A language prior for the first word's next-word suggestions (a text without letters, no
    /// taps): the forms are ranked by `P_LM(w) * f(w)^start_prior`, normalised over the forms
    /// (the unigram split already has `f(w)` once). Keystrokes are unchanged (with the prior they
    /// lost 1.1 points of first-word KSR on the harness). After the language header alone the model's first-token
    /// row is English-leaning (Qwen3-ASR: "The" 4.6% after the Romanian header), and the
    /// OpenSubtitles lexicons hold English words ("the": 140 ppm in Romanian), so without it the
    /// first-word strip was [The, This, Please] for Romanian. 0.6: the smallest weight that
    /// clears every leak (0.45 leaves "The" second for Romanian; 0.8 loses Italian's "La").
    pub start_prior: f64,
    /// Skip trie subtrees that cannot hold a shortlisted form (`TrieDp::shortlist`: exact, the
    /// same shortlist as the dense DP); off: the dense DP over every trie node (A/B).
    pub prune: bool,
    /// Forms a word start may tokenize when a token-path index it needs is missing (a word
    /// after a punctuation mark not seen before): the rest is tokenized in idle slices and the
    /// word is served meanwhile from the most frequent forms tokenized so far (a partial index;
    /// the word switches to the complete index once idle work finishes it). `usize::MAX`: build
    /// it at once (exact from the first request; tests, parity).
    pub build_sync: usize,
    /// The literal's LM stays finite: a token of its path that the trimmed head cannot produce
    /// (not kept: -inf) ends the exact part, the fitted model (`oov_a`, `oov_b`) prices it and
    /// the rest, and an exact +S rescoring that is -inf falls back to that estimate. Off
    /// (`fused_lit_finite: 0`, the old behaviour): such a literal was -inf, which skipped the
    /// decision once a row along it was computed (grwb stayed grwb in front of a strip with
    /// grab), or made any shown suggestion win by an infinite margin.
    pub lit_finite: bool,
    /// MERGE (space-bar lane): with a request's `merge` (the previous word ended with an
    /// ambiguous space press), score the joined word (previous taps + the press as a letter + the
    /// taps) against the two-word reading; reply `merge` when it wins by `merge_margin` nats.
    pub merge: bool,
    /// Log-probability margin required for MERGE to replace the two-word reading.
    pub merge_margin: f64,
    /// SPLIT space recovery: at a literal in no selected lexicon, score two-word splits at taps
    /// with `space` >= ln `split_min` (the tap was the space) and between any two taps (an omitted
    /// space, log prior `split_omit`); the best split is the autocorrect when it beats the
    /// one-word decision by `split_margin` nats. `split_k` words per part, `split_rescore`
    /// two-word texts rescored exactly (one call).
    pub split: bool,
    /// Log-probability margin required for SPLIT to win over the one-word reading.
    pub split_margin: f64,
    /// Log-probability prior penalty for an omitted space split between adjacent taps.
    pub split_omit: f64,
    /// Minimum linear space-key probability on a tap to consider replacing that tap with space.
    pub split_min: f64,
    /// Number of candidate words retrieved per left/right split part.
    pub split_k: usize,
    /// Maximum two-word split hypotheses rescored with exact LM probabilities (one model call).
    pub split_rescore: usize,
    /// Exact MERGE rescoring prefilter slack (nats) relative to the two-word score + margin.
    pub merge_slack: f64,
    /// Exact SPLIT rescoring prefilter slack (nats) relative to the one-word score + margin.
    pub split_slack: f64,
    /// Unigram log-probability bonus added to the right word when prefiltering SPLIT hypotheses.
    pub split_bonus: f64,
    /// Maximum lexicon words per language proposed by the search (most frequent entries): the rest
    /// of a lexicon only informs the autocorrect gates. `fused_search_words` (0: all). Part of the
    /// selection's cache key and the word states' session key.
    pub search_words: usize,
}

impl Default for FusedKnobs {
    fn default() -> Self {
        Self {
            m: 8,
            k: 2,
            k_lang: Vec::new(),
            top: 4,
            generate: 64,
            gen_text_start: false,
            floor_ppm: 0.05,
            tau: 1.0,
            oov_a: -3.773,
            oov_b: -8.865,
            space: true,
            shortlist: 48,
            park: 8,
            ctx_ppm: 10.0,
            build_sync: usize::MAX,
            start_prior: 0.6,
            prune: true,
            lit_finite: true,
            merge: false,
            merge_margin: 1.0,
            split: false,
            split_margin: 2.0,
            split_omit: -4.6,
            split_min: 0.02,
            split_k: 2,
            split_rescore: 3,
            merge_slack: 3.0,
            split_slack: 3.0,
            split_bonus: 4.0,
            search_words: crate::lexcands::SEARCH_WORDS,
        }
    }
}

/// Validated partial override of [`FusedKnobs`].
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FusedKnobsPatch {
    /// Override for [`FusedKnobs::m`].
    pub m: Option<usize>,
    /// Override for [`FusedKnobs::k`].
    pub k: Option<usize>,
    /// Per-language `k` overrides (`fused_k_<code>`).
    #[serde(skip)]
    pub k_lang: Vec<(String, usize)>,
    /// Override for [`FusedKnobs::top`].
    pub top: Option<usize>,
    /// Override for [`FusedKnobs::generate`] (wire key `"gen"`).
    #[serde(rename = "gen")]
    pub generate: Option<usize>,
    /// Override for [`FusedKnobs::gen_text_start`].
    pub gen_text_start: Option<bool>,
    /// Override for [`FusedKnobs::floor_ppm`].
    pub floor_ppm: Option<f64>,
    /// Override for [`FusedKnobs::tau`].
    pub tau: Option<f64>,
    /// Override for [`FusedKnobs::oov_a`].
    pub oov_a: Option<f64>,
    /// Override for [`FusedKnobs::oov_b`].
    pub oov_b: Option<f64>,
    /// Override for [`FusedKnobs::space`].
    pub space: Option<bool>,
    /// Override for [`FusedKnobs::shortlist`].
    pub shortlist: Option<usize>,
    /// Override for [`FusedKnobs::park`].
    pub park: Option<usize>,
    /// Override for [`FusedKnobs::ctx_ppm`].
    pub ctx_ppm: Option<f64>,
    /// Override for [`FusedKnobs::build_sync`] (`Some(0)` sets `usize::MAX`).
    pub build_sync: Option<usize>,
    /// Override for [`FusedKnobs::start_prior`].
    pub start_prior: Option<f64>,
    /// Override for [`FusedKnobs::prune`].
    pub prune: Option<bool>,
    /// Override for [`FusedKnobs::lit_finite`].
    pub lit_finite: Option<bool>,
    /// Override for [`FusedKnobs::merge`].
    pub merge: Option<bool>,
    /// Override for [`FusedKnobs::merge_margin`].
    pub merge_margin: Option<f64>,
    /// Override for [`FusedKnobs::split`].
    pub split: Option<bool>,
    /// Override for [`FusedKnobs::split_margin`].
    pub split_margin: Option<f64>,
    /// Override for [`FusedKnobs::split_omit`].
    pub split_omit: Option<f64>,
    /// Override for [`FusedKnobs::split_min`].
    pub split_min: Option<f64>,
    /// Override for [`FusedKnobs::split_k`].
    pub split_k: Option<usize>,
    /// Override for [`FusedKnobs::split_rescore`].
    pub split_rescore: Option<usize>,
    /// Override for [`FusedKnobs::merge_slack`].
    pub merge_slack: Option<f64>,
    /// Override for [`FusedKnobs::split_slack`].
    pub split_slack: Option<f64>,
    /// Override for [`FusedKnobs::split_bonus`].
    pub split_bonus: Option<f64>,
    /// Override for [`FusedKnobs::search_words`] (`Some(0)` sets `usize::MAX`).
    pub search_words: Option<usize>,
}

/// Model row/call work for a single fused search phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedCallsTiming {
    /// Model rows evaluated in this phase.
    pub rows: usize,
    /// Model calls executed in this phase.
    pub calls: usize,
}

/// Token-path index build summary for a fused search request.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FusedIndexTiming {
    /// Lexicon forms tokenized during this call.
    pub forms: usize,
    /// Time spent building token paths (ms).
    pub ms: f64,
    /// Derived lead/remainder indexes constructed during this call.
    pub derived: usize,
    /// True when the active index is still partial and finishing in idle time.
    pub partial: bool,
    /// True when an existing partial word state upgraded to the complete index.
    pub upgraded: bool,
}

/// Pruned character-trie DP scan counts for a keystroke.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedScanTiming {
    /// Trie nodes visited by the pruned scan.
    pub visited: usize,
    /// DP cell transitions computed.
    pub cells: usize,
    /// Subtrees cut before descent.
    pub cut_pre: usize,
    /// Subtrees cut after prefix scoring.
    pub cut: usize,
}

/// Sub-phase wall-clock durations (ms) recorded by [`FusedTiming`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FusedMsTiming {
    /// Language selection & trie build time (ms).
    pub sel: f64,
    /// Word-start setup & boundary prefill time (ms).
    pub start: f64,
    /// Tap DP update time (ms).
    pub dp: f64,
    /// Shortlist scoring & ranking time (ms).
    pub rank: f64,
    /// Lazy frontier row model evaluation time (ms).
    pub rows: f64,
    /// Total keystroke phase time (ms).
    pub key: f64,
    /// Space-time (+S) exact rescoring time (ms).
    pub space: f64,
}

/// Timing and work accounting for space-bar merge and split evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpaceFixTiming {
    /// Margin of the winning merge candidate, if any.
    pub merge: Option<f64>,
    /// Margin of the winning split candidate, if any.
    pub split: Option<f64>,
    /// Total model rows evaluated across split/merge and joined searches.
    pub rows: usize,
    /// Model rows evaluated during merge exact rescoring.
    pub rows_merge: usize,
    /// Model rows evaluated during split exact rescoring.
    pub rows_split: usize,
    /// Model rows evaluated during the joined-word fused search.
    pub rows_joined: usize,
    /// Total model calls across split/merge and joined searches.
    pub calls: usize,
    /// Two-word split hypotheses generated before prefiltering.
    pub tried: usize,
    /// Split hypotheses rescored with exact model probabilities.
    pub rescored: usize,
    /// Time spent in merge evaluation (ms).
    pub merge_ms: f64,
    /// Time spent in split evaluation (ms).
    pub split_ms: f64,
}

/// Timing, call counters, and state sizes reported for a fused search request.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FusedTiming {
    /// True if this request initialized a new word state.
    pub word_start: bool,
    /// Model work for word-start prefill and boundary calls.
    pub start: FusedCallsTiming,
    /// Model work for lazy keystroke frontier rows.
    pub key: FusedCallsTiming,
    /// Model work for exact space-time rescoring.
    pub space: FusedCallsTiming,
    /// Lazy row budget `k` for the detected language.
    pub k: usize,
    /// Number of lazy frontier nodes picked on this keystroke.
    pub picked: usize,
    /// Number of candidates rescored at space (+S).
    pub rescored: usize,
    /// Cached frontier nodes held by this word state.
    pub nodes: usize,
    /// Visible nodes scored in the word state.
    pub visible: usize,
    /// Parked node KV snapshots retained by this word state.
    pub parked: usize,
    /// Total vocabulary forms in the active language selection.
    pub forms: usize,
    /// Nodes in the selection character trie.
    pub trie: usize,
    /// Single-token extra candidates generated from the root row.
    pub extras: usize,
    /// Path-index build stats for the request.
    pub index: FusedIndexTiming,
    /// Side-lexicon context words indexed for this word state.
    pub side: usize,
    /// Tap DP columns computed on this request.
    pub cols: usize,
    /// Pruned trie DP scan counts.
    pub scan: FusedScanTiming,
    /// True if the literal fell outside the lexicon and used the OOV floor model.
    pub lit_oov: bool,
    /// Per-stage wall timings (ms).
    pub ms: FusedMsTiming,
    /// Optional space-bar merge/split breakdown.
    pub spacefix: Option<SpaceFixTiming>,
}

impl FusedKnobs {
    /// Returns a copy with all present fields from `patch` validated and applied.
    pub fn apply_patch(&self, patch: &FusedKnobsPatch) -> Result<FusedKnobs, String> {
        let mut out = self.clone();
        let bounded = |name: &str, val: usize, max: usize| -> Result<usize, String> {
            if val > max {
                return Err(format!("fused knob fused_{name} must be an integer in [0, {max}]"));
            }
            Ok(val)
        };
        let finite = |name: &str, val: f64| -> Result<f64, String> {
            if !val.is_finite() {
                return Err(format!("fused knob fused_{name} must be finite"));
            }
            Ok(val)
        };
        if let Some(v) = patch.m {
            out.m = bounded("m", v, 32)?;
        }
        if let Some(v) = patch.k {
            out.k = bounded("k", v, 8)?;
        }
        for (code, v) in &patch.k_lang {
            if code.is_empty() {
                return Err("fused knob fused_k_ language code must be non-empty".into());
            }
            let k = bounded(&format!("k_{code}"), *v, 8)?;
            out.k_lang.retain(|e| e.0 != *code);
            out.k_lang.push((code.clone(), k));
        }
        if let Some(v) = patch.top {
            out.top = bounded("top", v, 16)?.max(1);
        }
        if let Some(v) = patch.generate {
            out.generate = bounded("gen", v, 256)?;
        }
        if let Some(v) = patch.gen_text_start {
            out.gen_text_start = v;
        }
        if let Some(v) = patch.floor_ppm {
            out.floor_ppm = finite("floor_ppm", v)?;
            if out.floor_ppm <= 0.0 {
                return Err("fused knob fused_floor_ppm must be > 0".into());
            }
        }
        if let Some(v) = patch.tau {
            out.tau = finite("tau", v)?;
            if out.tau <= 0.0 || out.tau > 4.0 {
                return Err("fused knob fused_tau must be in (0, 4]".into());
            }
        }
        if let Some(v) = patch.oov_a {
            out.oov_a = finite("oov_a", v)?;
        }
        if let Some(v) = patch.oov_b {
            out.oov_b = finite("oov_b", v)?;
        }
        if let Some(v) = patch.space {
            out.space = v;
        }
        if let Some(v) = patch.shortlist {
            out.shortlist = bounded("shortlist", v, 1024)?.max(1);
        }
        if let Some(v) = patch.park {
            out.park = bounded("park", v, 1024)?;
        }
        if let Some(v) = patch.ctx_ppm {
            out.ctx_ppm = finite("ctx_ppm", v)?;
            if out.ctx_ppm < 0.0 {
                return Err("fused knob fused_ctx_ppm must be >= 0".into());
            }
        }
        if let Some(v) = patch.start_prior {
            out.start_prior = finite("start_prior", v)?;
            if out.start_prior < 0.0 {
                return Err("fused knob fused_start_prior must be >= 0".into());
            }
        }
        if let Some(v) = patch.prune {
            out.prune = v;
        }
        if let Some(v) = patch.lit_finite {
            out.lit_finite = v;
        }
        if let Some(v) = patch.build_sync {
            out.build_sync = if v == 0 { usize::MAX } else { v };
        }
        if let Some(v) = patch.merge {
            out.merge = v;
        }
        if let Some(v) = patch.merge_margin {
            out.merge_margin = finite("merge_margin", v)?;
        }
        if let Some(v) = patch.split {
            out.split = v;
        }
        if let Some(v) = patch.split_margin {
            out.split_margin = finite("split_margin", v)?;
        }
        if let Some(v) = patch.split_omit {
            out.split_omit = finite("split_omit", v)?;
            if out.split_omit > 0.0 {
                return Err("fused knob fused_split_omit must be <= 0".into());
            }
        }
        if let Some(v) = patch.split_min {
            out.split_min = finite("split_min", v)?;
            if out.split_min <= 0.0 || out.split_min > 1.0 {
                return Err("fused knob fused_split_min must be in (0, 1]".into());
            }
        }
        if let Some(v) = patch.split_k {
            out.split_k = bounded("split_k", v, 8)?.max(1);
        }
        if let Some(v) = patch.split_rescore {
            out.split_rescore = bounded("split_rescore", v, 16)?;
        }
        if let Some(v) = patch.merge_slack {
            out.merge_slack = finite("merge_slack", v)?;
        }
        if let Some(v) = patch.split_slack {
            out.split_slack = finite("split_slack", v)?;
        }
        if let Some(v) = patch.split_bonus {
            out.split_bonus = finite("split_bonus", v)?;
        }
        if let Some(v) = patch.search_words {
            out.search_words = if v == 0 { usize::MAX } else { bounded("search_words", v, 10_000_000)? };
        }
        Ok(out)
    }

    /// Lazy rows per keystroke for the detected language.
    pub fn k_for(&self, language: &str) -> usize {
        self.k_lang.iter().find(|e| e.0 == language).map_or(self.k, |e| e.1)
    }

    pub(crate) fn session_key(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}",
            self.m,
            self.generate,
            self.gen_text_start,
            self.floor_ppm,
            self.tau,
            self.ctx_ppm,
            self.start_prior,
            self.search_words
        )
    }
}

// A computed node's row: next-token log-probs and the boundary mass. Values are read rounded
// to f16 (as the Python study keeps its rows); the row is stored as computed (f32: a copy, no
// per-token conversion of the 152k entries).
#[derive(Debug)]
struct NodeRow {
    lp: Box<[f32]>,
    bnd: f32,
    // Log-probability of the `OTHER` bucket for vocabulary-remapped tiny models (`-inf` for
    // full-vocab models).
    other_logp: f32,
}

impl NodeRow {
    fn of(row: &[f32], other_logp: f32, boundary: &[u32], dense: &[f32]) -> Self {
        let bnd = crate::prof!("f.row_bnd", Row(row).boundary_with(boundary, Some(dense)));
        Self { lp: crate::prof!("f.row_copy", row.into()), bnd, other_logp }
    }

    fn at(&self, tok: u32) -> f64 {
        self.lp.get(tok as usize).map_or(NEG_INF, |&v| f16::from_f32(v).to_f64())
    }
}

// A generated single-token word.
#[derive(Clone, Debug)]
struct Extra {
    form: String,
    tok: u32,
    lead: usize,
}

// A word of the text before the caret that is no form of the selection (the side lexicon).
#[derive(Clone, Debug)]
struct Side {
    form: String,
    path: Vec<u32>,
    lead: usize,
    // `tau * log(ctx_ppm * count)`.
    log_f: f64,
}

// Side-word mass (Σ f^tau, ppm) under every node on a side word's path: it joins the group
// sums of the unigram split.
type SideMass = HashMap<Vec<u32>, f64>;

// `logaddexp(g, log(mass under node))`.
fn with_side(g: f64, side: &SideMass, node: &[u32]) -> f64 {
    match side.get(node) {
        Some(&m) if m > 0.0 => logaddexp(g, m.ln()),
        _ => g,
    }
}

// Per-form LM state of one lead (`_lm_vector`, kept up to date per new row).
#[derive(Debug)]
struct LmVec {
    // Σ exact log-probs along the path so far (incl. the boundary once complete).
    exact: Vec<f64>,
    // Exact tokens (= the frontier node's depth).
    depth: Vec<u8>,
    complete: Vec<bool>,
    // log P(boundary) of a complete form (0 otherwise).
    end: Vec<f64>,
    lm: Vec<f64>,
}

// Model work of one phase of a request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Calls {
    pub(crate) rows: usize,
    pub(crate) steps: usize,
    pub(crate) prefill: usize,
}

impl Calls {
    fn add(&mut self, o: Calls) {
        self.rows += o.rows;
        self.steps += o.steps;
        self.prefill += o.prefill;
    }

    fn timing(&self) -> FusedCallsTiming {
        FusedCallsTiming { rows: self.rows, calls: self.steps }
    }
}

type TPath = Vec<u32>;
type TapKey = Vec<(Vec<(char, u64)>, u8)>;

fn tap_key(taps: &[Tap]) -> TapKey {
    taps.iter().map(|t| (t.keys.iter().map(|&(c, lp)| (c, lp.to_bits())).collect(), t.src as u8)).collect()
}

// The +S decision of a state (memoised: it may cost rows).
#[derive(Clone, Debug)]
struct SpaceMemo {
    n: usize,
    // The request's `explain` (D > 1: the best D suggestions were rescored too).
    explain: usize,
    autocorrect: Option<Autocorrect>,
    literal: Option<Candidate>,
    // What the decision saw (for `explain`).
    inputs: Option<AcInputs>,
    work: Calls,
    rescored: usize,
}

// One word's state: the context snapshot and root row, the computed rows, the LM vectors.
struct Word<S> {
    key: String,
    r: Vec<u8>,
    leads: Vec<String>,
    ctx: S,
    root: Vec<f32>,
    // Log-probability of the `OTHER` bucket for vocabulary-remapped tiny models (`NEG_INF` for
    // full-vocab models, where this path is a complete no-op).
    other_logp: f64,
    // Per lead: log-sum-exp of `tau * log_ppm` over all lexicon + side forms on the lead
    // (normaliser for unmapped-first-token forms priced from the `OTHER` bucket).
    other_glog: Vec<f64>,
    pidx: Vec<Rc<PathIndex>>,
    // A lead's index is partial (its build goes on in idle; see `FusedKnobs::build_sync`).
    partial: bool,
    extras: Vec<Extra>,
    // The first word's language prior (`start_prior` at a text start, else 0).
    prior: f64,
    side: Vec<Side>,
    // Per lead.
    side_mass: Vec<SideMass>,
    rows: HashMap<TPath, NodeRow>,
    // Nodes whose rows count for the LM vectors (boundary + lazy rows; +S rows join when a
    // keystroke picks them).
    visible: HashSet<TPath>,
    // Node snapshots (KV of the node's path) and the depth where their KV arena starts.
    parked: Lru<TPath, (S, usize)>,
    // A proper prefix of the context (the base of node prefills) and the context tokens after it.
    base: S,
    tail: Vec<u32>,
    lmv: Vec<LmVec>,
    // Per char-trie node: an upper bound on the lead-0 LM of the forms in its subtree (exact
    // after `init_lm`, raised by `reveal`).
    maxlm: Vec<f64>,
    // The last lead-0 shortlist (form indices): seeds the next keystroke's pruning bound.
    seeds: Vec<u32>,
    // `pidx[lead].prefix_log_sum(node)` per lead, memoised (two binary searches over the
    // sorted paths each: the generated and side words' splits ask for the same nodes on every
    // keystroke).
    glog: std::cell::RefCell<Vec<HashMap<Vec<u32>, f64>>>,
    boundary_done: bool,
    start: Calls,
    lazy_done: HashSet<TapKey>,
    space: HashMap<TapKey, SpaceMemo>,
}

// The forms of a selection and their token-path indexes.
struct SelLex {
    langs: Vec<String>,
    // Words per language (`FusedKnobs::search_words`).
    n: usize,
    forms: Rc<Forms>,
    paths: PathIndexes,
}

// The unigram LM over a selection's forms and its char-trie subtree maxima.
type Unigram = Rc<(Vec<f64>, Vec<f64>)>;

// Engine-side state of the fused search.
pub(crate) struct FusedState<S> {
    sel: Option<SelLex>,
    // The side lexicon of the text being typed (updated at word starts).
    pub(crate) side: SideLex,
    dp: TrieDp,
    // The MERGE search's tap DP (joined taps) and the SPLIT parts' tap DPs (left, right).
    dp2: TrieDp,
    dp3: TrieDp,
    dp4: TrieDp,
    // Unigram LM (`log_ppm`) and its trie-subtree maxima per selection (SPLIT's part search).
    uni: Option<(std::rc::Weak<Forms>, Unigram)>,
    words: Vec<Word<S>>,
    pub(crate) max_words: usize,
    // Bumped when the lexicons change.
    pub(crate) lex_gen: u64,
    sel_gen: u64,
}

impl<S> Default for FusedState<S> {
    fn default() -> Self {
        Self {
            sel: None,
            side: SideLex::default(),
            dp: TrieDp::default(),
            dp2: TrieDp::default(),
            dp3: TrieDp::default(),
            dp4: TrieDp::default(),
            uni: None,
            words: Vec::new(),
            max_words: 2,
            lex_gen: 0,
            sel_gen: u64::MAX,
        }
    }
}

impl<S> std::fmt::Debug for FusedState<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedState").field("words", &self.words.len()).finish_non_exhaustive()
    }
}

impl<S> FusedState<S> {
    // Drops everything that depends on the model output or the lexicons.
    pub(crate) fn reset(&mut self) {
        self.sel = None;
        self.uni = None;
        for dp in [&mut self.dp, &mut self.dp2, &mut self.dp3, &mut self.dp4] {
            *dp = TrieDp::default();
        }
        self.words.clear();
        self.lex_gen = self.lex_gen.wrapping_add(1);
    }

    // Drops the word states only.
    pub(crate) fn forget_words(&mut self) {
        self.words.clear();
    }

    fn word(&mut self, key: &str) -> Option<&mut Word<S>> {
        let i = self.words.iter().position(|w| w.key == key)?;
        let w = self.words.remove(i);
        self.words.push(w);
        self.words.last_mut()
    }
}

// The forms of `langs` (the `n` most frequent words of each lexicon), rebuilt when the lexicons,
// the selection or `n` change; the bool says whether they were.
fn selection(
    st: &mut Option<SelLex>,
    generation: &mut u64,
    lex_gen: u64,
    lex: &Lexicons,
    vocab: &Vocab,
    langs: &[String],
    n: usize,
) -> (Rc<Forms>, bool) {
    let rebuild = *generation != lex_gen || st.as_ref().is_none_or(|s| s.langs != langs || s.n != n);
    if rebuild {
        let forms = Rc::new(Forms::build_n(lex, langs, n));
        let paths = PathIndexes::new(forms.clone(), vocab);
        *st = Some(SelLex { langs: langs.to_vec(), n, forms, paths });
        *generation = lex_gen;
    }
    (st.as_ref().expect("selection initialized above").forms.clone(), rebuild)
}

// Model work through the trait, see the module docs.
struct Rows<'a, M: LanguageModel> {
    model: &'a mut M,
    boundary: &'a [u32],
    dense: &'a [f32],
    park: usize,
}

// Appended positions a node prefill may add to a KV arena it extends (lmk-model's
// `BRANCH_SLACK`: a prefill on a snapshot whose arena another prefill already extended gets a
// new arena with this many free positions; one that fills its arena gets a 256-position one).
const ARENA_ROOM: usize = 8;
// Deepest node parked.
const PARK_DEPTH: usize = 6;

impl<M: LanguageModel> Rows<'_, M> {
    // Where node `n`'s KV comes from: the deepest parked ancestor `a` whose arena can take
    // `n`'s tokens (`n.len() - root <= ARENA_ROOM`), else the word's base (a proper prefix of
    // the context, so a node prefill never extends the context's own KV arena: the next
    // word's context keeps appending to it, one contiguous run) with the context tail first.
    // `n` is prefilled up to `path` (its descendant, or itself). Returns `(a, snapshot,
    // tokens to prefill, arena root of the result)`.
    fn base(w: &mut Word<M::Snapshot>, n: &[u32], path: &[u32]) -> (usize, M::Snapshot, Vec<u32>, usize) {
        for a in (1..n.len()).rev() {
            if let Some((s, root)) = w.parked.get(&n[..a].to_vec())
                && path.len() - root <= ARENA_ROOM
            {
                return (a, s, path[a..].to_vec(), root);
            }
        }
        let mut toks = w.tail.clone();
        toks.extend_from_slice(path);
        (0, w.base.clone(), toks, path.len())
    }

    fn park(limit: usize, w: &mut Word<M::Snapshot>, n: &[u32], snap: M::Snapshot, root: usize) {
        if limit > 0 && n.len() <= PARK_DEPTH {
            w.parked.put(n.to_vec(), (snap, root));
        }
    }

    // Computes the rows of `nodes` (each node's parent has a row; none is in `w.rows`), all in
    // one [`LanguageModel::step_multi`]. Children of the context (depth 1) or of one parked
    // node continue that snapshot without keeping their KV (like the rows of a decode step);
    // any other node is prefilled from [`Rows::base`], parked.
    fn compute(
        &mut self,
        w: &mut Word<M::Snapshot>,
        nodes: &[TPath],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Calls, EngineError> {
        let mut work = Calls::default();
        let mut groups: Vec<(TPath, Vec<TPath>)> = Vec::new();
        let mut singles: Vec<TPath> = Vec::new();
        for n in nodes {
            let parent = n[..n.len() - 1].to_vec();
            if let Some(g) = groups.iter_mut().find(|g| g.0 == parent) {
                g.1.push(n.clone());
            } else {
                groups.push((parent, vec![n.clone()]));
            }
        }
        // (base, tokens, node, arena root of a parked node; None: the KV is not kept)
        let mut todo = Vec::new();
        for (parent, group) in groups {
            let snap = if parent.is_empty() { Some(w.ctx.clone()) } else { w.parked.get(&parent).map(|p| p.0) };
            match snap {
                Some(s) if group.len() > 1 || parent.is_empty() => {
                    todo.extend(group.into_iter().map(|n| (s.clone(), vec![n[n.len() - 1]], n, None)));
                }
                _ => singles.extend(group),
            }
        }
        for n in singles {
            let (_, base, toks, root) = Self::base(w, &n, &n);
            todo.push((base, toks, n, Some(root)));
        }
        if todo.is_empty() {
            return Ok(work);
        }
        if cancel() {
            return Err(EngineError::Cancelled);
        }
        let v = self.model.vocab_size();
        let rows: Vec<MultiRow<'_, M::Snapshot>> = todo
            .iter()
            .map(|(b, t, _, root)| MultiRow { base: b, tokens: t, keep: root.is_some(), score: false })
            .collect();
        let out = self.model.step_multi(&rows);
        for (i, ((_, toks, n, root), snap)) in todo.iter().zip(out.snaps).enumerate() {
            let other_lp = out.other_logps.get(i).copied().unwrap_or(f32::NEG_INFINITY);
            w.rows
                .insert(n.clone(), NodeRow::of(&out.logprobs[i * v..(i + 1) * v], other_lp, self.boundary, self.dense));
            if let (Some(root), Some(snap)) = (root, snap) {
                Self::park(self.park, w, n, snap, *root);
            }
            work.rows += toks.len();
        }
        work.steps += 1;
        Ok(work)
    }

    // Ensures `node` has a computed [`NodeRow`] in `w.rows` (one `step_multi` row if absent).
    fn ensure_node(
        &mut self,
        w: &mut Word<M::Snapshot>,
        node: &[u32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Calls, EngineError> {
        if node.is_empty() || w.rows.contains_key(node) {
            return Ok(Calls::default());
        }
        if cancel() {
            return Err(EngineError::Cancelled);
        }
        let (_, base, toks, root) = Self::base(w, node, node);
        let v = self.model.vocab_size();
        let rows = [MultiRow { base: &base, tokens: &toks, keep: true, score: false }];
        let out = self.model.step_multi(&rows);
        let other_lp = out.other_logps.first().copied().unwrap_or(f32::NEG_INFINITY);
        w.rows.insert(node.to_vec(), NodeRow::of(&out.logprobs[..v], other_lp, self.boundary, self.dense));
        if let Some(snap) = out.snaps.into_iter().next().flatten() {
            Self::park(self.park, w, node, snap, root);
        }
        Ok(Calls { rows: toks.len(), steps: 1, prefill: 0 })
    }

    // Scores one word's token segment `seg` starting at `start_node` (`&[]` = root) on a
    // vocabulary-remapped tiny model (`w.other_logp.is_finite()`): mapped tokens take their exact
    // model log-probs, and the first unmapped token takes `OTHER` bucket mass split by the word's
    // unigram share (consistent with `init_lm` and `reveal`).
    fn price_segment_other(
        &mut self,
        w: &mut Word<M::Snapshot>,
        forms: &Forms,
        lex: &Lexicons,
        languages: &[String],
        kn: &FusedKnobs,
        start_node: &[u32],
        seg: &[u32],
        word: &str,
        with_boundary: bool,
        cancel: &dyn Fn() -> bool,
    ) -> Result<(f64, Calls), EngineError> {
        let mut work = Calls::default();
        if seg.is_empty() {
            return Ok((NEG_INF, work));
        }
        if !start_node.is_empty() {
            work.add(self.ensure_node(w, start_node, cancel)?);
        }
        let mut cur = start_node.to_vec();
        let mut lm = 0.0f64;
        for (k, &tok) in seg.iter().enumerate() {
            let (step_lp, step_other) = if cur.is_empty() {
                (w.root.get(tok as usize).copied().map_or(NEG_INF, f64::from), w.other_logp)
            } else {
                work.add(self.ensure_node(w, &cur, cancel)?);
                let row = &w.rows[&cur];
                (row.at(tok), f64::from(row.other_logp))
            };
            if step_lp.is_finite() {
                lm += step_lp;
                cur.push(tok);
                continue;
            }
            if !step_other.is_finite() {
                return Ok((NEG_INF, work));
            }
            let g_base = if cur.is_empty() {
                w.other_glog.first().copied().unwrap_or(NEG_INF)
            } else if start_node.is_empty() {
                w.other_group_log_at(0, &cur, &w.rows[&cur], forms, kn)
            } else {
                w.other_glog.first().copied().unwrap_or(NEG_INF)
            };
            let form_lp = forms
                .index
                .get(word)
                .or_else(|| forms.index.get(&lmk_core::lexicon::norm_word(word)))
                .map(|&fi| kn.tau * forms.log_ppm[fi as usize])
                .or_else(|| {
                    let ppm = lex.ppm(word, languages);
                    (ppm > 0.0).then(|| kn.tau * ppm.ln())
                });
            let tail = match form_lp {
                Some(lp) => {
                    let g = logaddexp(g_base, lp);
                    step_other + (lp - g)
                }
                None => step_other + kn.oov_a + kn.oov_b * f64::lossy_from(seg.len() - k),
            };
            return Ok((lm + tail, work));
        }
        if with_boundary {
            work.add(self.ensure_node(w, &cur, cancel)?);
            lm += f64::from(w.rows[&cur].bnd);
        }
        Ok((lm, work))
    }

    // Fallback rescoring for a 1- or 2-word `text` whose `exact` pass returned `-inf` on a
    // vocabulary-remapped tiny model (`w.other_logp.is_finite()`).
    fn price_phrase_other(
        &mut self,
        w: &mut Word<M::Snapshot>,
        forms: &Forms,
        lex: &Lexicons,
        vocab: &Vocab,
        languages: &[String],
        kn: &FusedKnobs,
        r: &str,
        text: &str,
        path: &[u32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<(f64, Calls), EngineError> {
        if !w.other_logp.is_finite() {
            return Ok((NEG_INF, Calls::default()));
        }
        if let Some((w1, w2)) = text.split_once(' ') {
            let p1 = vocab.encode(&format!("{r}{w1}"));
            if p1.is_empty() {
                return Ok((NEG_INF, Calls::default()));
            }
            let p2 = if path.starts_with(&p1) && path.len() > p1.len() {
                path[p1.len()..].to_vec()
            } else {
                vocab.encode(&format!(" {w2}"))
            };
            let (lm1, mut work) =
                self.price_segment_other(w, forms, lex, languages, kn, &[], &p1, w1, false, cancel)?;
            if !lm1.is_finite() {
                return Ok((NEG_INF, work));
            }
            let (lm2, w2_work) = self.price_segment_other(w, forms, lex, languages, kn, &p1, &p2, w2, true, cancel)?;
            work.add(w2_work);
            Ok((lm1 + lm2, work))
        } else {
            self.price_segment_other(w, forms, lex, languages, kn, &[], path, text, true, cancel)
        }
    }

    // Exact `log P(path + boundary)` of each path (`_exact_lm`): rows along the path, the
    // missing ones teacher-forced from [`Rows::base`] of the first missing node, every path in
    // one [`LanguageModel::step_multi`]; each path's last node's row is kept (and parked).
    fn exact(
        &mut self,
        w: &mut Word<M::Snapshot>,
        paths: &[TPath],
        cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<f64>, Calls), EngineError> {
        let mut work = Calls::default();
        // (path, depth of the base, base, tokens, arena root)
        let mut todo = Vec::new();
        for (pi, path) in paths.iter().enumerate() {
            if w.other_logp.is_finite() && path.first().is_some_and(|&t0| !w.root[t0 as usize].is_finite()) {
                // First token is unmapped in the student vocabulary: exact LM is guaranteed -inf
                // and space_exact falls back to the OTHER-bucket estimate, so skip the pass.
                continue;
            }
            if let Some(fm) = (1..=path.len()).find(|&d| !w.rows.contains_key(&path[..d])) {
                let (a, base, toks, root) = Self::base(w, &path[..fm], path);
                todo.push((pi, a, base, toks, root));
            }
        }
        let mut forced: Vec<HashMap<usize, f64>> = vec![HashMap::new(); paths.len()];
        if !todo.is_empty() {
            if cancel() {
                return Err(EngineError::Cancelled);
            }
            let v = self.model.vocab_size();
            let rows: Vec<MultiRow<'_, M::Snapshot>> =
                todo.iter().map(|(_, _, b, t, _)| MultiRow { base: b, tokens: t, keep: true, score: true }).collect();
            let out = self.model.step_multi(&rows);
            for (i, ((pi, a, _, toks, root), snap)) in todo.iter().zip(out.snaps).enumerate() {
                let path = &paths[*pi];
                // (the first `pre` tokens re-run the context tail when the base is the word's base)
                let pre = toks.len() - (path.len() - a);
                for (k, &x) in out.scores[i].iter().enumerate().skip(pre + 1) {
                    // log P(path[d] | path[..d]): the row of node path[..d]
                    forced[*pi].insert(a + k - pre, f16::from_f32(x).to_f64());
                }
                if !w.rows.contains_key(path) {
                    let other_lp = out.other_logps.get(i).copied().unwrap_or(f32::NEG_INFINITY);
                    w.rows.insert(
                        path.clone(),
                        NodeRow::of(&out.logprobs[i * v..(i + 1) * v], other_lp, self.boundary, self.dense),
                    );
                }
                if let Some(snap) = snap {
                    Self::park(self.park, w, path, snap, *root);
                }
                work.rows += toks.len();
            }
            work.steps += 1;
        }
        let lms = paths
            .iter()
            .zip(&forced)
            .map(|(path, forced)| {
                let Some(&t0) = path.first() else { return NEG_INF };
                let l = path.len();
                let mut lm = f64::from(w.root[t0 as usize]);
                for d in 1..=l {
                    let node = &path[..d];
                    if d == l {
                        lm += w.rows.get(node).map_or(NEG_INF, |r| f64::from(r.bnd));
                    } else {
                        lm += match w.rows.get(node) {
                            Some(r) => r.at(path[d]),
                            None => forced.get(&d).copied().unwrap_or(NEG_INF),
                        };
                    }
                }
                lm
            })
            .collect();
        Ok((lms, work))
    }
}

// Group logs at the frontier of every form of `p` (depth `D` = exact tokens, `D = 1` with the
// root only): `G_D(w) = log Σ_{w' sharing w's first D tokens} f^τ`, for the sorted range
// `[lo, hi)` grouped by token `d` (0-based).
fn group_logs(p: &PathIndex, side: &SideMass, lo: usize, hi: usize, d: usize, mut f: impl FnMut(u32, f64, bool)) {
    let mut i = lo;
    while i < hi {
        let fi = p.order[i] as usize;
        let path = p.path(fi);
        if path.len() <= d {
            f(u32::try_from(fi).expect("form index fits in u32"), NEG_INF, false); // ends at the node: complete
            i += 1;
            continue;
        }
        let t = path[d];
        let mut j = i + 1;
        while j < hi {
            let pj = p.path(p.order[j] as usize);
            if pj.len() <= d || pj[d] != t {
                break;
            }
            j += 1;
        }
        let mut g = p.log_sum(i, j);
        if !side.is_empty() {
            g = with_side(g, side, &path[..=d]);
        }
        for &id in &p.order[i..j] {
            f(id, g, true);
        }
        i = j;
    }
}

impl<S> Word<S> {
    fn lf(kn: &FusedKnobs) -> f64 {
        kn.tau * kn.floor_ppm.ln()
    }

    // `pidx[li].prefix_log_sum(node)`, memoised.
    fn group_log(&self, li: usize, node: &[u32]) -> f64 {
        let mut memo = self.glog.borrow_mut();
        if memo.len() < self.pidx.len() {
            memo.resize_with(self.pidx.len(), HashMap::new);
        }
        if let Some(&g) = memo[li].get(node) {
            return g;
        }
        let g = self.pidx[li].prefix_log_sum(node);
        memo[li].insert(node.to_vec(), g);
        g
    }

    // The LM vectors from the root row alone (`_lm_vector` with no rows).
    fn init_lm(&mut self, forms: &Forms, kn: &FusedKnobs) {
        let lf = Self::lf(kn);
        self.lmv.clear();
        self.other_glog.clear();
        let has_other = self.other_logp.is_finite();
        for (li, p) in self.pidx.iter().enumerate() {
            let n = forms.len();
            let mut v = LmVec {
                exact: vec![NEG_INF; n],
                depth: vec![1; n],
                complete: vec![false; n],
                end: vec![0.0; n],
                lm: vec![NEG_INF; n],
            };
            let xt: HashSet<u32> = self.extras.iter().filter(|e| e.lead == li).map(|e| e.tok).collect();
            let root = &self.root;
            let mut g_other = NEG_INF;
            let mut unmapped: Vec<usize> = Vec::new();
            group_logs(p, &self.side_mass[li], 0, p.order.len(), 0, |fi, g, _| {
                let fi = fi as usize;
                let t = p.path(fi)[0];
                let r = f64::from(root[t as usize]);
                if has_other && !r.is_finite() {
                    g_other = logaddexp(g_other, kn.tau * forms.log_ppm[fi]);
                    unmapped.push(fi);
                } else {
                    v.exact[fi] = r;
                    let g = if xt.contains(&t) { logaddexp(g, lf) } else { g };
                    v.lm[fi] = v.exact[fi] + (kn.tau * forms.log_ppm[fi] - g);
                }
            });
            if has_other {
                for x in &self.side {
                    if x.lead == li && x.path.first().is_some_and(|&t| !root[t as usize].is_finite()) {
                        g_other = logaddexp(g_other, x.log_f);
                    }
                }
                // At the root, `self.other_logp` is already `ln P(first token in OTHER)`, so
                // Bayes' rule requires normalising unmapped root forms over `g_other` (the
                // unmapped subset) — normalising over `g_all_root` would double-count `P(OTHER)`
                // and penalise valid unmapped words by `-ln(g_other / g_all_root)` (~-2.5 nats on
                // English tiny-10m). Interior continuations (`reveal` / `other_group_log_at`)
                // use `g_all` under `node` because `row.other_logp` is mostly next-word mass.
                if g_other.is_finite() {
                    for fi in unmapped {
                        v.exact[fi] = self.other_logp;
                        v.complete[fi] = true;
                        v.lm[fi] = self.other_logp + (kn.tau * forms.log_ppm[fi] - g_other);
                    }
                }
            }
            self.other_glog.push(g_other);
            self.lmv.push(v);
        }
        // the subtree maxima of the lead-0 LM over the char trie (pruning bound)
        let trie = &forms.trie;
        let mut mx = vec![NEG_INF; trie.len()];
        if let Some(v) = self.lmv.first() {
            for (f, &node) in trie.form_node.iter().enumerate() {
                mx[node as usize] = v.lm[f];
            }
        }
        for x in (1..trie.len()).rev() {
            let p = trie.parent[x] as usize;
            if mx[x] > mx[p] {
                mx[p] = mx[x];
            }
        }
        self.maxlm = mx;
    }

    // Normaliser for unmapped continuations under `node` on lead `li`: log-sum-exp of
    // `tau * log_ppm` (plus side words) over ALL forms (mapped + unmapped) under `node`,
    // clamped below by `g_other` for defensive monotonicity so a rare unmapped continuation
    // gets only its true unigram share under `node` rather than ~100% of `row.other_logp`.
    fn other_group_log_at(&self, li: usize, node: &[u32], row: &NodeRow, forms: &Forms, kn: &FusedKnobs) -> f64 {
        let d = node.len();
        let mut g_other = NEG_INF;
        if let Some(p) = self.pidx.get(li) {
            let (lo, hi) = p.range(node);
            for &fi in &p.order[lo..hi] {
                let fi = fi as usize;
                let path = p.path(fi);
                if path.len() > d && !row.at(path[d]).is_finite() {
                    g_other = logaddexp(g_other, kn.tau * forms.log_ppm[fi]);
                }
            }
        }
        for x in &self.side {
            if x.lead == li && x.path.len() > d && x.path.starts_with(node) && !row.at(x.path[d]).is_finite() {
                g_other = logaddexp(g_other, x.log_f);
            }
        }
        let g_all = with_side(self.group_log(li, node), &self.side_mass[li], node);
        g_all.max(g_other)
    }

    // Makes `node`'s row count for the LM vectors (`add_rows`): every form under it moves its
    // frontier one token deeper or completes.
    fn reveal(&mut self, node: &TPath, forms: &Forms, kn: &FusedKnobs) {
        if !self.visible.insert(node.clone()) {
            return;
        }
        let Some(row) = self.rows.get(node) else { return };
        let d = node.len();
        let row_other = f64::from(row.other_logp);
        let has_row_other = row_other.is_finite();
        let has_other = self.other_logp.is_finite() || has_row_other;
        let trie = &forms.trie;
        for (li, p) in self.pidx.iter().enumerate() {
            let (lo, hi) = p.range(node);
            let v = &mut self.lmv[li];
            let maxlm = &mut self.maxlm;
            // (an LM that rises raises the subtree bounds on its path; one that falls leaves
            // them: still upper bounds)
            let mut raise = |fi: usize, lm: f64| {
                if li == 0 {
                    let mut x = trie.form_node[fi] as usize;
                    loop {
                        if maxlm[x] >= lm {
                            break;
                        }
                        maxlm[x] = lm;
                        if x == 0 {
                            break;
                        }
                        x = trie.parent[x] as usize;
                    }
                }
            };
            let mut g_other = NEG_INF;
            let mut unmapped: Vec<usize> = Vec::new();
            group_logs(p, &self.side_mass[li], lo, hi, d, |fi, g, deeper| {
                let fi = fi as usize;
                if v.complete[fi] || v.depth[fi] as usize != d {
                    return; // (another path through a row computed out of order)
                }
                if deeper {
                    let step = row.at(p.path(fi)[d]);
                    if has_other && !step.is_finite() {
                        if has_row_other {
                            g_other = logaddexp(g_other, kn.tau * forms.log_ppm[fi]);
                            unmapped.push(fi);
                        } else {
                            v.complete[fi] = true;
                        }
                        return;
                    }
                    v.exact[fi] += step;
                    v.depth[fi] += 1;
                    v.lm[fi] = v.exact[fi] + (kn.tau * forms.log_ppm[fi] - g);
                } else {
                    v.exact[fi] += f64::from(row.bnd);
                    v.complete[fi] = true;
                    v.end[fi] = f64::from(row.bnd);
                    v.lm[fi] = v.exact[fi];
                }
                raise(fi, v.lm[fi]);
            });
            if has_row_other && !unmapped.is_empty() {
                for x in &self.side {
                    if x.lead == li && x.path.len() > d && x.path.starts_with(node) && !row.at(x.path[d]).is_finite() {
                        g_other = logaddexp(g_other, x.log_f);
                    }
                }
                // Normalise against ALL forms (mapped + unmapped) + side words under `node`
                // so a single rare unmapped continuation (e.g. "theodore" under "the") does not
                // absorb ~100% of `row.other_logp` and beat the frequent mapped word "the".
                let g_all = with_side(p.log_sum(lo, hi), &self.side_mass[li], node).max(g_other);
                if g_all.is_finite() {
                    for fi in unmapped {
                        v.exact[fi] += row_other;
                        v.complete[fi] = true;
                        v.lm[fi] = v.exact[fi] + (kn.tau * forms.log_ppm[fi] - g_all);
                        raise(fi, v.lm[fi]);
                    }
                } else {
                    for fi in unmapped {
                        v.complete[fi] = true;
                    }
                }
            }
        }
    }

    // `_lm_path`: `(lm, end, frontier node)` of an arbitrary path of lead `li` (a generated
    // word, or the literal with `oov`).
    fn lm_path(
        &self,
        li: usize,
        path: &[u32],
        kn: &FusedKnobs,
        extra_first: &[u32],
        oov: bool,
    ) -> (f64, f64, Option<TPath>) {
        let Some(&t0) = path.first() else { return (NEG_INF, 0.0, None) };
        let mut exact = f64::from(self.root[t0 as usize]);
        // the literal: a token the trimmed head cannot produce (not kept, -inf) ends the exact
        // part; the fitted model prices it and the rest (`lit_finite`)
        let stop = oov && kn.lit_finite;
        if stop && exact == NEG_INF {
            return (kn.oov_a + kn.oov_b * f64::lossy_from(path.len()), 0.0, None);
        }
        let mut d = 1;
        while d < path.len() && self.visible.contains(&path[..d]) {
            let x = self.rows[&path[..d]].at(path[d]);
            if stop && x == NEG_INF {
                break;
            }
            exact += x;
            d += 1;
        }
        if d == path.len() && self.visible.contains(path) {
            let bnd = f64::from(self.rows[path].bnd);
            return (exact + bnd, bnd, None);
        }
        let node = path[..d].to_vec();
        if oov {
            return (exact + kn.oov_a + kn.oov_b * f64::lossy_from(path.len() - d), 0.0, Some(node));
        }
        let lf = Self::lf(kn);
        let mut g = self.group_log(li, &node);
        if d == 1 && extra_first.contains(&path[0]) {
            g = logaddexp(g, lf);
        }
        g = logaddexp(g, lf);
        g = with_side(g, &self.side_mass[li], &node);
        (exact + lf - g, 0.0, Some(node))
    }

    // `(lm, end, frontier node)` of a side word: exact along the rows, then its share
    // `f / Σ f` of the frontier node's group (lexicon forms + generated words + side words).
    fn lm_side(&self, x: &Side, kn: &FusedKnobs) -> (f64, f64, Option<TPath>) {
        let path = &x.path;
        let Some(&t0) = path.first() else { return (NEG_INF, 0.0, None) };
        let mut exact = f64::from(self.root[t0 as usize]);
        if self.other_logp.is_finite() && !exact.is_finite() {
            let g = self.other_glog.get(x.lead).copied().unwrap_or(NEG_INF);
            if g.is_finite() {
                return (self.other_logp + x.log_f - g, 0.0, None);
            }
        }
        let mut d = 1;
        let mut hit_unmapped = false;
        let mut row_other_hit = NEG_INF;
        while d < path.len() && self.visible.contains(&path[..d]) {
            let row = &self.rows[&path[..d]];
            let step = row.at(path[d]);
            if (self.other_logp.is_finite() || row.other_logp.is_finite()) && !step.is_finite() {
                hit_unmapped = true;
                row_other_hit = f64::from(row.other_logp);
                break;
            }
            exact += step;
            d += 1;
        }
        if !hit_unmapped && d == path.len() && self.visible.contains(path.as_slice()) {
            let bnd = f64::from(self.rows[path.as_slice()].bnd);
            return (exact + bnd, bnd, None);
        }
        let node = path[..d].to_vec();
        let mut g = self.group_log(x.lead, &node);
        if d == 1 && self.extras.iter().any(|e| e.lead == x.lead && e.tok == path[0]) {
            g = logaddexp(g, Self::lf(kn));
        }
        g = with_side(g, &self.side_mass[x.lead], &node);
        if hit_unmapped {
            if row_other_hit.is_finite() {
                exact += row_other_hit;
            }
            g = g.max(x.log_f);
        }
        (exact + x.log_f - g, 0.0, (!hit_unmapped).then_some(node))
    }

    fn frontier(&self, li: usize, fi: usize) -> Option<TPath> {
        let v = &self.lmv[li];
        if v.complete[fi] {
            return None;
        }
        let path = self.pidx[li].path(fi);
        Some(path[..(v.depth[fi] as usize).min(path.len())].to_vec())
    }
}

// Top `k` form indices by `total = lm + bf[node]` (value desc, index asc).
fn shortlist(lm: &[f64], bf: Option<(&[f32], &[u32])>, k: usize) -> Vec<usize> {
    let by =
        |a: &(f64, u32), b: &(f64, u32)| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1));
    let mut buf: Vec<(f64, u32)> = Vec::with_capacity(4 * k + 1);
    let mut thr = NEG_INF;
    let mut push = |tot: f64, i: usize, buf: &mut Vec<(f64, u32)>| {
        // (ties at the threshold stay: the final order breaks them by index)
        if tot == NEG_INF || tot < thr {
            return;
        }
        buf.push((tot, u32::try_from(i).expect("shortlist index fits in u32")));
        if buf.len() >= 4 * k.max(1) {
            buf.sort_unstable_by(by);
            buf.truncate(k);
            thr = buf.last().map_or(NEG_INF, |x| x.0);
        }
    };
    match bf {
        Some((b, nodes)) => {
            for (i, (&l, &node)) in lm.iter().zip(nodes).enumerate() {
                if l != NEG_INF {
                    push(l + f64::from(b[node as usize]), i, &mut buf);
                }
            }
        }
        None => {
            for (i, &l) in lm.iter().enumerate() {
                push(l, i, &mut buf);
            }
        }
    }
    buf.sort_unstable_by(by);
    buf.truncate(k);
    buf.into_iter().map(|x| x.1 as usize).collect()
}

// What one scoring pass yields.
struct Scored {
    // Candidates sorted by total (stable).
    cands: Vec<Candidate>,
    literal: Option<Candidate>,
    // Frontier nodes of the best candidates (rank order), then the literal's.
    nodes: Vec<TPath>,
    lit_oov: bool,
    // The lead-0 shortlist (form indices).
    short: Vec<u32>,
}

fn score<S>(
    w: &Word<S>,
    forms: &Forms,
    vocab: &Vocab,
    taps: &[Tap],
    mut dp: Option<&mut TrieDp>,
    params: &Params,
    kn: &FusedKnobs,
    leads: &[usize],
    k_short: usize,
) -> Scored {
    crate::prof_tick!(pt);
    // lead 0 with taps: the pruned trie DP's shortlist; else (no taps) by LM alone
    let mut short0: Vec<u32> = Vec::new();
    let mut shorts: Vec<(usize, Vec<usize>)> = Vec::new();
    let literal: Option<String> = (!taps.is_empty()).then(|| taps.iter().map(Tap::argmax).collect());
    // (total, candidate, frontier node), keyed by (text, lead) in insertion order
    let mut entries: Vec<(f64, Candidate, Option<TPath>)> = Vec::new();
    // (keyed by borrowed texts: no String per lookup)
    let mut keys: HashMap<(&str, usize), usize> = HashMap::new();
    // the first word's language prior, for the next-word suggestions only (no taps): P_LM(w)
    // f(w)^prior, normalised over the forms
    let prior: Option<Vec<Vec<f64>>> = (taps.is_empty() && w.prior != 0.0).then(|| {
        w.lmv
            .iter()
            .map(|v| {
                let mut lm: Vec<f64> = v.lm.iter().zip(&forms.log_ppm).map(|(&l, &f)| l + w.prior * f).collect();
                let z = lmk_core::align::logsumexp(lm.iter().copied());
                for x in &mut lm {
                    *x -= z;
                }
                lm
            })
            .collect()
    });
    let lm_of = |li: usize| -> &[f64] { prior.as_ref().map_or(&w.lmv[li].lm, |p| &p[li]) };
    for &li in leads {
        let sl = match dp.as_deref_mut() {
            Some(dp) if li == 0 => {
                let sl =
                    crate::prof!("f.scan", dp.shortlist(&forms.trie, lm_of(0), &w.maxlm, &w.seeds, k_short, kn.prune));
                short0 = sl.iter().map(|&f| u32::try_from(f).expect("form index fits in u32")).collect();
                sl
            }
            _ => {
                let sl = shortlist(lm_of(li), None, k_short);
                if li == 0 {
                    short0 = sl.iter().map(|&f| u32::try_from(f).expect("form index fits in u32")).collect();
                }
                sl
            }
        };
        shorts.push((li, sl));
    }
    let mut al = match dp.as_deref() {
        Some(dp) => Align::Fast(FastAlign::new(dp, &forms.trie)),
        None => Align::Exact(Aligner::new(taps, params.penalties()).expect("validated penalties")),
    };
    let base_entry = |al: &mut Align<'_>, li: usize, fi: usize| -> Option<(f64, Candidate, Option<TPath>)> {
        let v = &w.lmv[li];
        let lm = lm_of(li)[fi];
        if lm == NEG_INF {
            return None;
        }
        let form = &forms.forms[fi];
        let (spatial, full) = al.spatial_full(form);
        let c = Candidate { text: form.clone(), lead: w.leads[li].clone(), lm, spatial, full, end: v.end[fi] };
        Some((c.total(), c, w.frontier(li, fi)))
    };
    for (li, sl) in shorts {
        for fi in sl {
            if let Some(e) = base_entry(&mut al, li, fi) {
                keys.insert((forms.forms[fi].as_str(), li), entries.len());
                entries.push(e);
            }
        }
    }
    crate::prof_tick!("f.0short_align", pt);
    let extra_first: Vec<u32> = w.extras.iter().map(|e| e.tok).collect();
    for x in &w.extras {
        if !leads.contains(&x.lead) || keys.contains_key(&(x.form.as_str(), x.lead)) {
            continue;
        }
        // (`_extras`' `extra_first - {tok}`: the path's own first token is never in it)
        let (lm, end, node) = w.lm_path(x.lead, &[x.tok], kn, &[], false);
        let (spatial, full) = al.spatial_full(&x.form);
        let c = Candidate { text: x.form.clone(), lead: w.leads[x.lead].clone(), lm, spatial, full, end };
        keys.insert((x.form.as_str(), x.lead), entries.len());
        entries.push((c.total(), c, node));
    }
    for x in &w.side {
        if !leads.contains(&x.lead) || keys.contains_key(&(x.form.as_str(), x.lead)) {
            continue;
        }
        let (lm, end, node) = w.lm_side(x, kn);
        let (spatial, full) = al.spatial_full(&x.form);
        let c = Candidate { text: x.form.clone(), lead: w.leads[x.lead].clone(), lm, spatial, full, end };
        keys.insert((x.form.as_str(), x.lead), entries.len());
        entries.push((c.total(), c, node));
    }
    crate::prof_tick!("f.1extras_side", pt);
    let mut lit_c = None;
    let mut lit_node = None;
    let mut lit_oov = false;
    if let Some(lit) = &literal {
        let hit = if let Some(&i) = keys.get(&(lit.as_str(), 0)) {
            entries[i].clone()
        } else {
            let got = forms.index.get(lit).and_then(|&fi| base_entry(&mut al, 0, fi as usize));
            let e = if let Some(e) = got {
                e
            } else {
                let text = format!("{}{}", String::from_utf8_lossy(&w.r), lit);
                let path = vocab.encode(&text);
                // Partial path index on a remapped tiny model: if `lit` is a known lexicon
                // form not yet tokenized into the partial index and its first token is
                // unmapped, give it its OTHER-bucket score rather than the OOV typo floor.
                let partial_other =
                    if w.other_logp.is_finite() && path.first().is_some_and(|&t0| !w.root[t0 as usize].is_finite()) {
                        forms.index.get(lit).map(|&fi| {
                            let lp = kn.tau * forms.log_ppm[fi as usize];
                            let g = logaddexp(w.other_glog.first().copied().unwrap_or(NEG_INF), lp);
                            w.other_logp + (lp - g)
                        })
                    } else {
                        None
                    };
                let (lm, end, node) = if let Some(lm) = partial_other {
                    (lm, 0.0, None)
                } else {
                    lit_oov = true;
                    w.lm_path(0, &path, kn, &extra_first, true)
                };
                let (spatial, full) = al.spatial_full(lit);
                let c = Candidate { text: lit.clone(), lead: String::new(), lm, spatial, full, end };
                (c.total(), c, node)
            };
            keys.insert((lit.as_str(), 0), entries.len());
            entries.push(e.clone());
            e
        };
        lit_c = Some(Candidate {
            text: lit.clone(),
            lead: String::new(),
            lm: hit.1.lm,
            spatial: hit.1.spatial,
            full: hit.1.full,
            end: 0.0,
        });
        lit_node = hit.2;
    }
    crate::prof_tick!("f.2literal", pt);
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by(|&a, &b| entries[b].0.partial_cmp(&entries[a].0).unwrap_or(std::cmp::Ordering::Equal));
    let mut nodes: Vec<TPath> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for &i in &order {
        let (_, c, node) = &entries[i];
        if seen.contains(c.text.as_str()) {
            continue;
        }
        seen.insert(&c.text);
        if seen.len() > kn.top {
            break;
        }
        if let Some(n) = node
            && !nodes.contains(n)
        {
            nodes.push(n.clone());
        }
    }
    if let Some(n) = lit_node
        && !nodes.contains(&n)
    {
        nodes.push(n);
    }
    let cands = order.iter().map(|&i| entries[i].1.clone()).collect();
    crate::prof_tick!("f.3order", pt);
    Scored { cands, literal: lit_c, nodes, lit_oov, short: short0 }
}

// The exact alignment scores: [`FastAlign`] over the DP's tap tables, or the `Aligner` (no
// taps: the DP may hold another request's).
enum Align<'a> {
    Fast(FastAlign<'a>),
    Exact(Aligner),
}

impl Align<'_> {
    fn spatial_full(&mut self, w: &str) -> (f64, f64) {
        match self {
            Align::Fast(a) => a.spatial_full(w),
            Align::Exact(a) => (a.spatial(w), a.full(w)),
        }
    }
}

impl<M: LanguageModel> Engine<M> {
    /// The fused search's side lexicon (the word counts of the text being typed).
    pub fn side_lexicon(&self) -> &crate::lexcands::SideLex {
        &self.fused.side
    }

    // The word state for `key` (prefill, generated words, LM vectors; the boundary call is
    // [`Engine::fused_boundary`]). Returns whether it was created.
    fn fused_word(
        &mut self,
        key: &str,
        context: &str,
        language: &str,
        req: &PredictRequest,
        forms: &Rc<Forms>,
        kn: &FusedKnobs,
        start: &mut Calls,
        iw: &mut IndexWork,
        cancel: &dyn Fn() -> bool,
    ) -> Result<bool, EngineError> {
        if self.fused.word(key).is_some() {
            return Ok(false);
        }
        let (prefix, r) = self.prepare_context(context, language, req.params.header_style);
        // node prefills start from a proper prefix of the context (`Rows::base`): make sure one
        // ends near it (a new context, e.g. the text start or a paste: prefill all but its last
        // token first, then the last token extends that entry's KV arena)
        let n = prefix.len();
        let near =
            |c: &crate::engine::SnapshotCache<M::Snapshot>| c.longest_proper(&prefix).is_some_and(|b| b.0 + 8 >= n);
        if n >= 2 && self.cache.cached_prefix(&prefix) < n && !near(&self.cache) {
            let (_, _, p1) = self.snapshot(&prefix[..n - 1]);
            start.prefill += p1;
            start.steps += usize::from(p1 > 0);
        }
        let (ctx, _, prefilled) = self.snapshot(&prefix);
        start.prefill += prefilled;
        start.steps += usize::from(prefilled > 0);
        let (base, tail) = match self.cache.longest_proper(&prefix) {
            Some((len, s)) if len + 8 >= n => (s, prefix[len..].to_vec()),
            // (no proper prefix near the context: node prefills extend the context's arena)
            _ => (ctx.clone(), Vec::new()),
        };
        let root = self.model.snapshot_logprobs(&ctx).to_vec();
        let other_logp = f64::from(self.model.snapshot_other_logp(&ctx));
        let lead_ok = context.chars().next_back().is_some_and(|c| !is_space(c));
        let leads: Vec<String> = if lead_ok { vec![String::new(), " ".into()] } else { vec![String::new()] };
        // the token-path indexes of `R + lead` (shared per glued text, derived; a missing one is
        // built within `build_sync` forms, the rest in idle)
        let mut budget = kn.build_sync;
        let mut pidx: Vec<Rc<PathIndex>> = Vec::with_capacity(leads.len());
        for ld in &leads {
            let mut pre = r.clone();
            pre.extend_from_slice(ld.as_bytes());
            let sel = self.fused.sel.as_mut().expect("selection initialized before fused_word");
            match sel.paths.index(&self.vocab, &pre, kn.tau, &mut budget, cancel, iw) {
                Some(p) => pidx.push(p),
                None => return Err(EngineError::Cancelled),
            }
        }
        let partial = pidx.iter().any(|p| !p.complete);
        // the side lexicon: words of the text before the caret (after the device cap) that are no
        // form of the selection, scanned incrementally (only the text typed since the last word)
        let mut side: Vec<Side> = Vec::new();
        let mut side_mass: Vec<SideMass> = vec![SideMass::new(); leads.len()];
        if kn.ctx_ppm > 0.0 {
            let start = truncation_start(context, self.cfg.max_context_chars, self.cfg.context_step_chars, 200);
            let text: String = context.chars().skip(start).collect();
            self.fused.side.update(&text);
            let rtext = String::from_utf8_lossy(&r).into_owned();
            for (word, count) in self.fused.side.words() {
                if word.chars().count() < 2 || forms.index.contains_key(word) || !crate::lexcands::valid_form(word) {
                    continue;
                }
                let log_f = kn.tau * (kn.ctx_ppm * f64::from(count)).ln();
                for (li, ld) in leads.iter().enumerate() {
                    let path = self.vocab.encode(&format!("{rtext}{ld}{word}"));
                    if path.is_empty() || path.len() > crate::lexcands::MAX_PATH_TOKENS {
                        continue;
                    }
                    let f = (kn.ctx_ppm * f64::from(count)).powf(kn.tau);
                    for d in 0..=path.len() {
                        *side_mass[li].entry(path[..d].to_vec()).or_insert(0.0) += f;
                    }
                    side.push(Side { form: word.to_owned(), path, lead: li, log_f });
                }
            }
        }
        let n_gen = if context.is_empty() && !kn.gen_text_start { 0 } else { kn.generate };
        let side_forms: HashSet<&str> = side.iter().map(|x| x.form.as_str()).collect();
        let extras = gen_words(&self.vocab, &root, &r, &leads, forms, &side_forms, n_gen);
        let mut w = Word {
            key: key.to_owned(),
            r,
            leads,
            ctx,
            root,
            other_logp,
            other_glog: Vec::new(),
            pidx,
            partial,
            extras,
            prior: if context.chars().any(is_letter) { 0.0 } else { kn.start_prior },
            side,
            side_mass,
            rows: HashMap::new(),
            visible: HashSet::new(),
            parked: Lru::new(kn.park.max(1)),
            base,
            tail,
            lmv: Vec::new(),
            maxlm: Vec::new(),
            seeds: Vec::new(),
            glog: std::cell::RefCell::new(Vec::new()),
            boundary_done: false,
            start: Calls::default(),
            lazy_done: HashSet::new(),
            space: HashMap::new(),
        };
        w.init_lm(forms, kn);
        self.fused.words.push(w);
        while self.fused.words.len() > self.fused.max_words.max(1) {
            self.fused.words.remove(0);
        }
        Ok(true)
    }

    // A word served from a partial index switches to the complete one once idle work finished
    // it: the LM vectors are rebuilt with every row the word computed (rows depend on the
    // context only) and the boundary call is redone (its missing rows: the first tokens of the
    // forms the partial index lacked). True: it switched.
    fn fused_upgrade(&mut self, key: &str, forms: &Forms, kn: &FusedKnobs, iw: &mut IndexWork) -> bool {
        let fs = &mut self.fused;
        let Some(i) = fs.words.iter().position(|w| w.key == key && w.partial) else { return false };
        let Some(sel) = fs.sel.as_mut() else { return false };
        let w = &fs.words[i];
        let mut pidx = Vec::with_capacity(w.leads.len());
        for ld in &w.leads {
            let mut pre = w.r.clone();
            pre.extend_from_slice(ld.as_bytes());
            match sel.paths.ready(&self.vocab, &pre, kn.tau, iw) {
                Some(p) => pidx.push(p),
                None => return false,
            }
        }
        let w = &mut fs.words[i];
        w.pidx = pidx;
        w.partial = false;
        w.glog.borrow_mut().clear();
        w.init_lm(forms, kn);
        let mut nodes: Vec<TPath> = w.visible.drain().collect();
        nodes.sort_by_key(Vec::len);
        for n in &nodes {
            w.reveal(n, forms, kn);
        }
        w.boundary_done = false;
        w.seeds.clear();
        w.space.clear();
        iw.upgraded = true;
        true
    }

    // The word-boundary call: rows of the `m` likeliest first tokens (one call).
    fn fused_boundary(
        &mut self,
        key: &str,
        forms: &Forms,
        kn: &FusedKnobs,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Calls, EngineError> {
        let w = self.fused.word(key).expect("fused_word inserted or matched word entry");
        if w.boundary_done {
            return Ok(Calls::default());
        }
        let mut first = vec![false; w.root.len()];
        for p in &w.pidx {
            for &fi in &p.order {
                first[p.path(fi as usize)[0] as usize] = true;
            }
        }
        for e in &w.extras {
            first[e.tok as usize] = true;
        }
        for x in &w.side {
            first[x.path[0] as usize] = true;
        }
        let mut top = crate::util::TopK::new(kn.m);
        for (t, _) in first.iter().enumerate().filter(|x| *x.1) {
            top.push(u32::try_from(t).expect("vocab size fits in u32"), w.root[t]);
        }
        let nodes: Vec<TPath> = top.into_sorted().into_iter().map(|(t, _)| vec![t]).collect();
        let masks = (self.masks.boundary.clone(), self.masks.boundary_dense.clone());
        let mut rc = Rows { model: &mut self.model, boundary: &masks.0, dense: &masks.1, park: kn.park };
        let todo: Vec<TPath> = nodes.iter().filter(|n| !w.rows.contains_key(*n)).cloned().collect();
        let work = if todo.is_empty() { Calls::default() } else { rc.compute(w, &todo, cancel)? };
        for n in &nodes {
            w.reveal(n, forms, kn);
        }
        w.boundary_done = true;
        w.start.add(work);
        Ok(work)
    }

    // Words-mode prediction with the fused first-token search. The word start (prefill and
    // boundary call) yields to `cancel` only (another word); the keystroke's rows and the
    // space rescoring yield to `superseded` too (a newer keystroke of the same word).
    pub(crate) fn search_fused(
        &mut self,
        context: &str,
        language: &str,
        req: &PredictRequest,
        kn: &FusedKnobs,
        cancel: &dyn Fn() -> bool,
        superseded: &dyn Fn() -> bool,
    ) -> Result<Searched, EngineError> {
        let any = || cancel() || superseded();
        let t0 = Instant::now();
        let ms_since = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
        let languages = self.lex.resolve(&req.languages)?;
        let lex_gen = self.fused.lex_gen;
        let forms = {
            let st = &mut self.fused;
            let (forms, rebuilt) =
                selection(&mut st.sel, &mut st.sel_gen, lex_gen, &self.lex, &self.vocab, &languages, kn.search_words);
            if rebuilt {
                // (the tap DPs' columns belong to the old trie, even when it had as many nodes)
                for dp in [&mut st.dp, &mut st.dp2, &mut st.dp3, &mut st.dp4] {
                    *dp = TrieDp::default();
                }
            }
            forms
        };
        let sel_ms = ms_since(t0);
        let t_start0 = Instant::now();
        let key = word_key(context, language, &languages, req.params.header_style, kn);
        let mut start = Calls::default();
        let mut iw = IndexWork::default();
        let created = self.fused_word(&key, context, language, req, &forms, kn, &mut start, &mut iw, cancel)?;
        if !created {
            self.fused_upgrade(&key, &forms, kn, &mut iw);
        }
        start.add(self.fused_boundary(&key, &forms, kn, cancel)?);
        let start_ms = ms_since(t_start0);
        let t_dp0 = Instant::now();
        let taps = &req.taps;
        // the tap DP (CPU): one column per new tap
        let cols = if taps.is_empty() {
            0
        } else {
            crate::prof!("f.dp_update", self.fused.dp.update(&forms.trie, taps, req.params.penalties()))
        };
        let dp_ms = ms_since(t_dp0);
        let t_key0 = Instant::now();
        let leads: Vec<usize> = {
            let w = self.fused.word(&key).expect("fused_word inserted or matched word entry");
            if taps.is_empty() { (0..w.leads.len()).collect() } else { vec![0] }
        };
        let k = kn.k_for(language);
        let tk = tap_key(taps);
        let mut keystroke = Calls::default();
        let mut picked = 0;
        let fs = &mut self.fused;
        let has_taps = !taps.is_empty();
        let dp = &mut fs.dp;
        let w = fs.words.last_mut().expect("fused_word pushed or verified words non-empty");
        let rank_ms = std::cell::Cell::new(0.0);
        let scan = std::cell::Cell::new(crate::lexcands::ScanStats::default());
        let mut timed_score = |w: &mut Word<M::Snapshot>, k_short: usize| {
            let t = Instant::now();
            let sc =
                score(w, &forms, &self.vocab, taps, has_taps.then_some(&mut *dp), &req.params, kn, &leads, k_short);
            // (the next keystroke's pruning starts from this shortlist's totals)
            if k_short == kn.shortlist {
                w.seeds.clone_from(&sc.short);
            }
            if has_taps {
                let (a, b) = (scan.get(), dp.stats);
                scan.set(crate::lexcands::ScanStats {
                    visited: a.visited + b.visited,
                    cells: a.cells + b.cells,
                    cut_pre: a.cut_pre + b.cut_pre,
                    cut: a.cut + b.cut,
                });
            }
            rank_ms.set(rank_ms.get() + ms_since(t));
            sc
        };
        // with lazy rows to pick, the first ranking only needs the best `top` candidates (their
        // frontier nodes; the k-best is a prefix of the shortlist: the same nodes), then the
        // whole shortlist with the new rows
        let lazy = !taps.is_empty() && k > 0 && !w.lazy_done.contains(&tk);
        let mut sc = timed_score(w, if lazy { kn.top.min(kn.shortlist) } else { kn.shortlist });
        let mut rows_ms = 0.0;
        if lazy {
            let new: Vec<TPath> = sc.nodes.iter().filter(|n| !w.visible.contains(*n)).take(k).cloned().collect();
            let todo: Vec<TPath> = new.iter().filter(|n| !w.rows.contains_key(*n)).cloned().collect();
            if !todo.is_empty() {
                let masks = (self.masks.boundary.clone(), self.masks.boundary_dense.clone());
                let mut rc = Rows { model: &mut self.model, boundary: &masks.0, dense: &masks.1, park: kn.park };
                let t = Instant::now();
                keystroke = rc.compute(w, &todo, &any)?;
                rows_ms = ms_since(t);
            }
            picked = new.len();
            let t = Instant::now();
            for n in &new {
                crate::prof!("f.reveal", w.reveal(n, &forms, kn));
            }
            rank_ms.set(rank_ms.get() + ms_since(t));
            w.lazy_done.insert(tk.clone());
            sc = timed_score(w, kn.shortlist);
        }
        let key_ms = ms_since(t_key0);
        let t_space0 = Instant::now();
        // +S: the exact decision at space for this state
        let mut ac = AcOverride::UseCore;
        let mut ac_inputs: Option<AcInputs> = None;
        let mut space = Calls::default();
        let mut rescored = 0;
        if kn.space && taps.len() >= 2 && sc.literal.as_ref().is_some_and(|l| l.lm > NEG_INF) {
            let memo =
                w.space.get(&tk).filter(|m| m.n == req.n && (req.explain <= 1 || m.explain >= req.explain)).cloned();
            let fresh = memo.is_none();
            let m = if let Some(m) = memo {
                m
            } else {
                let masks = (self.masks.boundary.clone(), self.masks.boundary_dense.clone());
                let mut rc = Rows { model: &mut self.model, boundary: &masks.0, dense: &masks.1, park: kn.park };
                let m =
                    space_exact(&mut rc, w, &self.lex, &self.vocab, context, req, &languages, language, &sc, kn, &any)?;
                w.space.insert(tk.clone(), m.clone());
                m
            };
            if fresh {
                space = m.work;
                rescored = m.rescored;
            }
            if m.literal.is_some() {
                ac = AcOverride::Force(m.autocorrect.clone());
                ac_inputs.clone_from(&m.inputs);
            }
        }
        let space_ms = ms_since(t_space0);
        let w = self.fused.words.last().expect("fused words non-empty after word search");
        let mut work = Work::default();
        for c in [start, keystroke, space] {
            work.steps += c.steps;
            work.rows += c.rows;
        }
        work.prefill_tokens = start.prefill;
        let scan_stats = scan.get();
        let fused_timing = FusedTiming {
            word_start: created,
            start: start.timing(),
            key: keystroke.timing(),
            space: space.timing(),
            k,
            picked,
            rescored,
            nodes: w.rows.len(),
            visible: w.visible.len(),
            parked: w.parked.len(),
            forms: forms.len(),
            trie: forms.trie.len(),
            extras: w.extras.len(),
            index: FusedIndexTiming {
                forms: iw.forms,
                ms: iw.ms,
                derived: iw.derived,
                partial: w.partial,
                upgraded: iw.upgraded,
            },
            side: w.side.len(),
            cols,
            scan: FusedScanTiming {
                visited: scan_stats.visited,
                cells: scan_stats.cells,
                cut_pre: scan_stats.cut_pre,
                cut: scan_stats.cut,
            },
            lit_oov: sc.lit_oov,
            ms: FusedMsTiming {
                sel: sel_ms,
                start: start_ms,
                dp: dp_ms,
                rank: rank_ms.get(),
                rows: rows_ms,
                key: key_ms,
                space: space_ms,
            },
            spacefix: None,
        };
        let res = SearchResult { candidates: sc.cands, literal: sc.literal, steps: 0 };
        Ok(Searched {
            res,
            work,
            hit: !created,
            prefill_ms: 0.0,
            fused: Some(fused_timing),
            autocorrect: ac,
            ac_inputs,
        })
    }
}

// The fused word state's key.
fn word_key(context: &str, language: &str, languages: &[String], header_style: HeaderStyle, kn: &FusedKnobs) -> String {
    format!("{context:?}|{language}|{languages:?}|{}|{}", header_style.code(), kn.session_key())
}

// `_extras`: up to `gen` words spelled by one of the root's 2,048 best tokens (after
// `R + lead`) that are not forms.
fn gen_words(
    vocab: &Vocab,
    root: &[f32],
    r: &[u8],
    leads: &[String],
    forms: &Forms,
    side: &HashSet<&str>,
    n_gen: usize,
) -> Vec<Extra> {
    let mut out = Vec::new();
    if n_gen == 0 {
        return out;
    }
    let mut top = crate::util::TopK::new(2048);
    for (i, &v) in root.iter().enumerate() {
        top.push(u32::try_from(i).expect("vocab size fits in u32"), v);
    }
    let mut seen: HashSet<String> = HashSet::new();
    for (t, _) in top.into_sorted() {
        let tb = vocab.tok(t);
        for (li, ld) in leads.iter().enumerate() {
            let mut pre = r.to_vec();
            pre.extend_from_slice(ld.as_bytes());
            if !tb.starts_with(&pre) || tb.len() == pre.len() {
                continue;
            }
            let Ok(form) = std::str::from_utf8(&tb[pre.len()..]) else { continue };
            if form.starts_with(['\'', '’'])
                || !crate::lexcands::valid_form(form)
                || forms.index.contains_key(form)
                || side.contains(form)
                || seen.contains(form)
            {
                continue;
            }
            seen.insert(form.to_owned());
            out.push(Extra { form: form.to_owned(), tok: t, lead: li });
        }
        if out.len() >= n_gen {
            break;
        }
    }
    out
}

// `_space_exact` + the autocorrect rule: the literal and every candidate that may autocorrect
// (the shown suggestions, or the best `autocorrect_depth`) and passes autocorrect's gates get
// their exact LM, then the engine's rule decides. `explain` D > 1 rescores the best D
// suggestions too (all of them, gated or not: the eval re-decides offline).
fn space_exact<M: LanguageModel>(
    rc: &mut Rows<'_, M>,
    w: &mut Word<M::Snapshot>,
    lex: &Lexicons,
    vocab: &Vocab,
    context: &str,
    req: &PredictRequest,
    languages: &[String],
    language: &str,
    sc: &Scored,
    kn: &FusedKnobs,
    cancel: &dyn Fn() -> bool,
) -> Result<SpaceMemo, EngineError> {
    let p = &req.params;
    let lit = sc.literal.clone().expect("space_exact called only when literal candidate exists");
    let mode = detect_mode(context, true);
    let shown = shown_suggestions(context, mode, Some(&lit.text), &sc.cands, req.n, languages, p, lex);
    let mut memo = SpaceMemo {
        n: req.n,
        explain: req.explain,
        autocorrect: None,
        literal: Some(lit.clone()),
        inputs: None,
        work: Calls::default(),
        rescored: 0,
    };
    if shown.is_empty() || mode != Mode::Words {
        return Ok(memo);
    }
    let cands = autocorrect_candidates(context, mode, &lit, &sc.cands, req.n, languages, p, lex, &shown);
    let base = base_margin(context, p);
    let gate: Vec<String> = if req.languages.is_empty() { vec![language.to_owned()] } else { languages.to_vec() };
    let lit_lower = lower(&lit.text);
    let elig: Vec<usize> = (0..cands.len())
        .filter(|&i| {
            let c = &cands[i];
            c.text != lit.text
                && lower(&c.text) != lit_lower
                && plausible_correction(&lit.text, &c.text)
                && keeps_deliberate_accents(&req.taps, &c.text)
                && required_margin(base, context, &lit, c, &gate, language, p, lex).is_some()
        })
        .collect();
    if elig.is_empty() && req.explain <= 1 {
        memo.autocorrect = autocorrect(context, &req.taps, p, &lit, &cands, &gate, language, lex);
        let n = cands.len();
        memo.inputs = Some(AcInputs { literal: lit, cands, exact: vec![false; n], lit_exact: false });
        return Ok(memo);
    }
    // (explain D > 1: the best D suggestions, of which `cands` is a prefix)
    let xs = if req.explain > cands.len() {
        shown_suggestions(context, mode, Some(&lit.text), &sc.cands, req.explain, languages, p, lex)
    } else {
        cands.clone()
    };
    let resc: Vec<usize> =
        if req.explain > 1 { (0..xs.len()).filter(|&i| lower(&xs[i].text) != lit_lower).collect() } else { elig };
    // the literal and the candidates to rescore (distinct (lead, text)), in one call
    let r = String::from_utf8_lossy(&w.r).into_owned();
    let mut keys: Vec<(String, String)> = Vec::new();
    for c in std::iter::once(&lit).chain(resc.iter().map(|&i| &xs[i])) {
        let k = (c.lead.clone(), c.text.clone());
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    let paths: Vec<TPath> = keys.iter().map(|(lead, text)| vocab.encode(&format!("{r}{lead}{text}"))).collect();
    let (lms, work) = rc.exact(w, &paths, cancel)?;
    memo.work.add(work);
    memo.rescored += keys.len();
    let cache: HashMap<(String, String), f64> = keys.into_iter().zip(lms).collect();
    let exact = |c: &Candidate| Candidate { lm: cache[&(c.lead.clone(), c.text.clone())], ..c.clone() };
    let mut lit2 = exact(&lit);
    let mut lit_exact = true;
    if kn.lit_finite && lit2.lm == NEG_INF {
        // a token the trimmed head cannot produce: the search's estimate (finite)
        lit2.lm = lit.lm;
        lit_exact = false;
    }
    let mut xs2 = xs.clone();
    let mut is_exact = vec![false; xs.len()];
    for &i in &resc {
        let c = exact(&xs[i]);
        if w.other_logp.is_finite() && c.lm == NEG_INF && xs[i].lm.is_finite() {
            // Remapped student with an unmapped token on this candidate's path: preserve its
            // finite OTHER-bucket / parent unigram-split estimate.
            xs2[i] = xs[i].clone();
            is_exact[i] = false;
        } else {
            xs2[i] = c;
            is_exact[i] = true;
        }
    }
    memo.autocorrect = autocorrect(context, &req.taps, p, &lit2, &xs2[..cands.len()], &gate, language, lex);
    memo.literal = Some(lit2.clone());
    memo.inputs = Some(AcInputs { literal: lit2, cands: xs2, exact: is_exact, lit_exact });
    Ok(memo)
}

impl<M: LanguageModel> Engine<M> {
    /// Idle work of the fused search (after its first request, which fixes the selection): one
    /// slice (`IDLE_SLICE_FORMS` forms) of a token-path index build: a build a word start left
    /// unfinished first, else the next PREWARM_KEYS one. True: it did some work (call again).
    pub fn fused_prewarm(&mut self) -> bool {
        let crate::SearchMode::Fused(kn) = &self.mode else { return false };
        let tau = kn.tau;
        let Some(sel) = self.fused.sel.as_mut() else { return false };
        sel.paths.idle(&self.vocab, tau)
    }

    /// Token-path index state (tests, diagnostics): (complete shared indexes, builds in
    /// progress, forms tokenized in total, shared indexes built).
    pub fn fused_index_state(&self) -> (usize, usize, usize, usize) {
        self.fused.sel.as_ref().map_or((0, 0, 0, 0), |s| {
            let (a, b) = s.paths.state();
            (a, b, s.paths.tokenized, s.paths.built)
        })
    }
}

// Outcomes and timing of space-bar typo recovery (MERGE / SPLIT) for `timing.fused.spacefix`.
#[derive(Clone, Debug, Default)]
pub(crate) struct SpaceFix {
    /// The joined word that replaces the previous word, the space and the current word.
    pub merge: Option<Autocorrect>,
    /// The two-word split that replaces the current word (the reply's autocorrect).
    pub split: Option<Autocorrect>,
    pub work: Calls,
    /// The joined search's own model work (its word start / keystroke rows / +S).
    pub joined: Work,
    pub merge_ms: f64,
    pub split_ms: f64,
    /// Split hypotheses scored (two-word texts rescored exactly).
    pub split_tried: usize,
    pub split_rescored: usize,
    /// Rows of the exact rescoring per fix.
    pub merge_rows: usize,
    pub split_rows: usize,
}

impl SpaceFix {
    pub(crate) fn timing(&self) -> SpaceFixTiming {
        SpaceFixTiming {
            merge: self.merge.as_ref().map(|a| a.margin),
            split: self.split.as_ref().map(|a| a.margin),
            rows: self.work.rows + self.joined.rows,
            rows_merge: self.merge_rows,
            rows_split: self.split_rows,
            rows_joined: self.joined.rows,
            calls: self.work.steps + self.joined.steps,
            tried: self.split_tried,
            rescored: self.split_rescored,
            merge_ms: self.merge_ms,
            split_ms: self.split_ms,
        }
    }
}

// A total below this is no score (a token outside the kept head, a -1e9 sentinel).
const UNSCORED: f64 = -1e8;
// SPLIT: cuts whose right words are searched, and the log-ppm guessed for a right part whose
// literal is no word (the cut ranking).
const SPLIT_CUTS: usize = 3;
const SPLIT_RIGHT_GUESS: f64 = -2.0;
// SPLIT is not tried on longer words (its part searches grow with the square of the taps).
const SPLIT_MAX_TAPS: usize = 16;

// A split of the taps into two words: the left taps end at `l`, the right ones start at `r`
// (`r = l + 1`: tap `l` was the space; `r = l`: an omitted space), `cost` = the space's log-prob.
struct Cut {
    l: usize,
    r: usize,
    cost: f64,
}

impl<M: LanguageModel> Engine<M> {
    // Evaluate MERGE and SPLIT space-bar fixes for a fused words-mode request (knob-gated; see
    // [`FusedKnobs::merge`] / [`FusedKnobs::split`]). `pred` is the request's prediction: its
    // autocorrect is the one-word decision both compare against; a winning split replaces it.
    pub(crate) fn space_fix(
        &mut self,
        context: &str,
        language: &str,
        req: &PredictRequest,
        kn: &FusedKnobs,
        pred: &mut lmk_core::predict::Prediction,
        cancel: &dyn Fn() -> bool,
        superseded: &dyn Fn() -> bool,
    ) -> Result<SpaceFix, EngineError> {
        let mut fx = SpaceFix::default();
        let any = || cancel() || superseded();
        let languages = self.lex.resolve(&req.languages)?;
        let one: Option<String> =
            pred.autocorrect.as_ref().map(|a| a.text.clone()).or_else(|| pred.literal.as_ref().map(|l| l.text.clone()));
        let Some(one) = one else { return Ok(fx) };
        if kn.split && (3..=SPLIT_MAX_TAPS).contains(&req.taps.len()) {
            let lit: String = req.taps.iter().map(Tap::argmax).collect();
            let ll = lower(&lit);
            // (a shown suggestion still completes the literal: the word is likely unfinished)
            let open = pred
                .shown
                .iter()
                .any(|c| c.text.chars().count() > lit.chars().count() && lower(&c.text).starts_with(&ll));
            // a literal the search proposes (one of the selection's forms: the most frequent
            // `search_words` of each lexicon) is not split; the tail of the lexicons holds glued
            // pairs (thisis, ithink from subtitle lists) as well as rare real words, so a literal
            // there needs + `known_margin`. A word of the text counts as known, like autocorrect's
            // `context_word` rule.
            let form = self.fused.sel.as_ref().is_some_and(|s| {
                s.forms.index.contains_key(lit.as_str())
                    || s.forms.index.contains_key(&lmk_core::lexicon::norm_word(&lit))
            });
            let listed = self.lex.ppm(&lit, &languages) >= req.params.known_ppm;
            let margin = kn.split_margin + if listed { req.params.known_margin } else { 0.0 };
            if !open && !form && !context_word(context, &lit) {
                let t = Instant::now();
                // the one-word reading's search estimate (lm, full alignment): the prefilter's bar,
                // and its LM when the exact one is -inf (`lit_finite`)
                let est = pred
                    .shown
                    .iter()
                    .chain(pred.literal.iter())
                    .find(|c| c.text == one)
                    .map_or((NEG_INF, NEG_INF), |c| (c.lm, c.full));
                fx.split =
                    self.fused_split(context, language, &languages, req, kn, margin, &one, est, &mut fx, &any)?;
                fx.split_ms = t.elapsed().as_secs_f64() * 1000.0;
                if let Some(s) = &fx.split {
                    pred.autocorrect = Some(s.clone());
                }
            }
        }
        if kn.merge && req.merge.is_some() && !req.taps.is_empty() {
            let one = pred.autocorrect.as_ref().map_or(one, |a| a.text.clone());
            let approx =
                pred.shown.iter().chain(pred.literal.iter()).find(|c| c.text == one).map_or(NEG_INF, |c| c.lm + c.full);
            let t = Instant::now();
            fx.merge = self.fused_merge(context, &languages, req, kn, &one, approx, &mut fx, cancel, superseded)?;
            fx.merge_ms = t.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(fx)
    }

    // MERGE: the joined word (previous taps + the space press as a letter + the taps, searched
    // on the previous word's context, whose fused word state exists already, without rows)
    // against the two-word reading (the previous word as committed, the space press as a space
    // and `one`, the current word's decision, `one_approx` its search total). When the estimates
    // leave the merge within `merge_slack` of winning, both readings are rescored exactly (one
    // call, two paths on the previous context) with the full alignment of their taps.
    fn fused_merge(
        &mut self,
        context: &str,
        languages: &[String],
        req: &PredictRequest,
        kn: &FusedKnobs,
        one: &str,
        one_approx: f64,
        fx: &mut SpaceFix,
        cancel: &dyn Fn() -> bool,
        superseded: &dyn Fn() -> bool,
    ) -> Result<Option<Autocorrect>, EngineError> {
        let any = || cancel() || superseded();
        let m = req.merge.as_ref().expect("fused_merge called only when req.merge is Some");
        let Some(prev) = context.strip_prefix(m.context.as_str()).and_then(|r| r.strip_suffix(' ')) else {
            return Ok(None);
        };
        if prev.is_empty() || !prev.chars().all(lmk_core::unicode::is_word_char) || one.contains(' ') {
            return Ok(None);
        }
        // the press as a letter: its letters' log-probs given a letter + log P(letter)
        let p_letter = (-m.press_space.exp()).ln_1p();
        if !p_letter.is_finite() {
            return Ok(None);
        }
        let press = Tap::new(m.press.keys.iter().map(|&(c, lp)| (c, lp + p_letter)).collect(), m.press.src);
        let mut joined = m.taps.clone();
        joined.push(press);
        joined.extend(req.taps.iter().cloned());
        let prev_lit: String = m.taps.iter().map(Tap::argmax).collect();
        let lang0 = req
            .language
            .as_deref()
            .filter(|l| languages.iter().any(|x| x == l))
            .map_or_else(|| self.lex.detect(&m.context, languages, &prev_lit), str::to_owned);
        let req2 = PredictRequest {
            context: m.context.clone(),
            taps: joined.clone(),
            tap_space: Vec::new(),
            merge: None,
            explain: 0,
            ..req.clone()
        };
        // the joined search costs no rows (no lazy rows, no +S: the LM estimates of the rows the
        // previous word computed) and has its own tap DP (the current word's columns stay)
        let kn2 = FusedKnobs { k: 0, k_lang: Vec::new(), space: false, ..kn.clone() };
        std::mem::swap(&mut self.fused.dp, &mut self.fused.dp2);
        let r = self.search_fused(&m.context, &lang0, &req2, &kn2, cancel, superseded);
        std::mem::swap(&mut self.fused.dp, &mut self.fused.dp2);
        let s2 = r?;
        fx.joined = s2.work;
        let p = &req.params;
        let pen = p.penalties();
        let full = |taps: &[Tap], w: &str| Aligner::new(taps, pen).map_or(NEG_INF, |mut a| a.full(w));
        // the joined word: the best whole-word reading (LM estimate + full alignment) among the
        // joined search's candidates that are known words of a plausible length
        let jlit: String = joined.iter().map(Tap::argmax).collect();
        let mut best: Option<(f64, String)> = None;
        for c in s2.res.candidates.iter().take(kn.shortlist) {
            if !c.lead.is_empty() || c.text.chars().count() < 2 || !plausible_correction(&jlit, &c.text) {
                continue;
            }
            let t = c.lm + c.full;
            if best.as_ref().is_none_or(|b| t > b.0) && self.lex.ppm(&c.text, languages) >= p.known_ppm {
                best = Some((t, c.text.clone()));
            }
        }
        let Some((j_approx, jt)) = best else { return Ok(None) };
        // prefilter: the two-word reading from the same kind of estimates (the previous word's LM
        // from its context's LM vector, the current word's search total)
        let key0 = word_key(&m.context, &lang0, languages, p.header_style, kn);
        let prev_lm = {
            let sel = self.fused.sel.as_ref().map(|s| s.forms.clone());
            let w0 = self.fused.word(&key0);
            match (sel, w0) {
                (Some(forms), Some(w0)) => {
                    forms.index.get(prev).and_then(|&fi| w0.lmv.first().map(|v| v.lm[fi as usize])).unwrap_or(NEG_INF)
                }
                _ => NEG_INF,
            }
        };
        let two_approx = prev_lm + full(&m.taps, prev) + m.press_space + one_approx;
        if two_approx > UNSCORED && j_approx - two_approx < kn.merge_margin - kn.merge_slack {
            return Ok(None);
        }
        let two = format!("{prev} {one}");
        let key0 = word_key(&m.context, &lang0, languages, p.header_style, kn);
        let masks = (self.masks.boundary.clone(), self.masks.boundary_dense.clone());
        let Some(forms) = self.fused.sel.as_ref().map(|s| s.forms.clone()) else { return Ok(None) };
        let Some(w0) = self.fused.word(&key0) else { return Ok(None) };
        let r0 = String::from_utf8_lossy(&w0.r).into_owned();
        let paths = vec![self.vocab.encode(&format!("{r0}{jt}")), self.vocab.encode(&format!("{r0}{two}"))];
        let mut rc = Rows { model: &mut self.model, boundary: &masks.0, dense: &masks.1, park: kn.park };
        let (mut lms, work) = rc.exact(w0, &paths, &any)?;
        fx.work.add(work);
        fx.merge_rows += work.rows;
        if w0.other_logp.is_finite() {
            for (idx, text) in [(0, jt.as_str()), (1, two.as_str())] {
                if lms[idx] <= UNSCORED {
                    let (lm, w_other) = rc.price_phrase_other(
                        w0,
                        &forms,
                        &self.lex,
                        &self.vocab,
                        languages,
                        kn,
                        &r0,
                        text,
                        &paths[idx],
                        &any,
                    )?;
                    lms[idx] = lm;
                    fx.work.add(w_other);
                    fx.merge_rows += w_other.rows;
                }
            }
        }
        let joined_total = lms[0] + full(&joined, &jt);
        let two_total = lms[1] + full(&m.taps, prev) + m.press_space + full(&req.taps, one);
        if joined_total.is_nan() || two_total.is_nan() || joined_total <= UNSCORED || two_total <= UNSCORED {
            return Ok(None);
        }
        let margin = joined_total - two_total;
        Ok((margin >= kn.merge_margin && jt != two).then_some(Autocorrect { text: jt, margin }))
    }

    // The unigram LM over the selection's forms (log ppm) and its subtree maxima (cached).
    fn unigram(&mut self, forms: &Rc<Forms>) -> Unigram {
        // (a Weak, not the address: a new selection's forms may be allocated where the old ones were)
        if let Some((k, u)) = &self.fused.uni
            && std::ptr::eq(k.as_ptr(), Rc::as_ptr(forms))
            && k.strong_count() > 0
        {
            return u.clone();
        }
        let lm = forms.log_ppm.clone();
        let trie = &forms.trie;
        let mut mx = vec![NEG_INF; trie.len()];
        for (f, &node) in trie.form_node.iter().enumerate() {
            mx[node as usize] = lm[f];
        }
        for x in (1..trie.len()).rev() {
            let p = trie.parent[x] as usize;
            if mx[x] > mx[p] {
                mx[p] = mx[x];
            }
        }
        let u = Rc::new((lm, mx));
        self.fused.uni = Some((Rc::downgrade(forms), u.clone()));
        u
    }

    // The `split_k` best whole words for `taps` by unigram LM + full alignment: `(form, full)`.
    fn part_words(
        &mut self,
        forms: &Rc<Forms>,
        taps: &[Tap],
        pen: lmk_core::align::Penalties,
        k: usize,
        right: bool,
    ) -> Vec<(String, f64, f64)> {
        let uni = self.unigram(forms);
        // (left parts are prefixes of the taps: their DP grows a column at a time)
        let dp = if right { &mut self.fused.dp4 } else { &mut self.fused.dp3 };
        dp.update(&forms.trie, taps, pen);
        let sl = dp.shortlist(&forms.trie, &uni.0, &uni.1, &[], 4 * k, true);
        let mut fa = FastAlign::new(dp, &forms.trie);
        let mut out: Vec<(String, f64, f64)> = sl
            .into_iter()
            .map(|fi| {
                let w = &forms.forms[fi];
                let full = fa.spatial_full(w).1;
                (w.clone(), full, uni.0[fi] + full)
            })
            .filter(|x| x.1 > NEG_INF)
            .collect();
        out.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        out.truncate(k);
        out
    }

    // SPLIT: two-word readings of the taps (a tap that was the space, or an omitted space)
    // against `one`, the one-word decision, rescored exactly in one call on the word's context.
    fn fused_split(
        &mut self,
        context: &str,
        language: &str,
        languages: &[String],
        req: &PredictRequest,
        kn: &FusedKnobs,
        margin: f64,
        one: &str,
        one_est: (f64, f64),
        fx: &mut SpaceFix,
        any: &dyn Fn() -> bool,
    ) -> Result<Option<Autocorrect>, EngineError> {
        let one_approx = one_est.0 + one_est.1;
        let taps = &req.taps;
        let n = taps.len();
        let p = &req.params;
        let pen = p.penalties();
        let Some(forms) = self.fused.sel.as_ref().map(|s| s.forms.clone()) else { return Ok(None) };
        let space_of = |i: usize| req.tap_space.get(i).copied().flatten();
        // a tap that carries P(space) keeps only P(letter) in the one-word reading
        let not_space: f64 = (0..n).filter_map(space_of).map(|lp| (-lp.exp()).ln_1p()).sum();
        let mut cuts: Vec<Cut> = Vec::new();
        for i in 1..n.saturating_sub(1) {
            if let Some(lp) = space_of(i)
                && lp >= kn.split_min.ln()
            {
                cuts.push(Cut { l: i, r: i + 1, cost: lp - (-lp.exp()).ln_1p() });
            }
        }
        for i in 1..n {
            cuts.push(Cut { l: i, r: i, cost: kn.split_omit });
        }
        // the left word keeps the case of the literal's first letter (no "In to" for "inte")
        let upper0 = taps[0].argmax().is_uppercase();
        // (text, spatial of both parts + the space's cost, bound with unigram LMs)
        let mut hyps: Vec<(String, f64, f64)> = Vec::new();
        let mut left_memo: HashMap<usize, Vec<(String, f64, f64)>> = HashMap::new();
        // every cut's left words (prefixes: one DP column each), then the right words of the
        // SPLIT_CUTS most promising cuts only (left words + the right literal as a word or not)
        let mut ranked: Vec<(f64, usize)> = Vec::new();
        for (ci, c) in cuts.iter().enumerate() {
            if any() {
                return Err(EngineError::Cancelled);
            }
            if let std::collections::hash_map::Entry::Vacant(e) = left_memo.entry(c.l) {
                e.insert(self.part_words(&forms, &taps[..c.l], pen, kn.split_k, false));
            }
            let Some(best) = left_memo[&c.l].first().map(|x| x.2) else { continue };
            let rlit: String = taps[c.r..].iter().map(Tap::argmax).collect();
            let rb = forms.index.get(&rlit).map_or(SPLIT_RIGHT_GUESS, |&fi| forms.log_ppm[fi as usize]);
            ranked.push((best + rb + c.cost, ci));
        }
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(SPLIT_CUTS);
        for &(_, ci) in &ranked {
            if any() {
                return Err(EngineError::Cancelled);
            }
            let c = &cuts[ci];
            let left = left_memo[&c.l].clone();
            let right = self.part_words(&forms, &taps[c.r..], pen, kn.split_k, true);
            for (lw, lf, lb) in &left {
                if lw.chars().next().is_some_and(char::is_uppercase) != upper0 {
                    continue;
                }
                for (rw, rf, rb) in &right {
                    let text = format!("{lw} {rw}");
                    let sp = lf + rf + c.cost;
                    let b = lb + rb + c.cost;
                    match hyps.iter_mut().find(|h| h.0 == text) {
                        Some(h) if h.1 >= sp => {}
                        Some(h) => *h = (text, sp, b),
                        None => hyps.push((text, sp, b)),
                    }
                }
            }
        }
        fx.split_tried = hyps.len();
        let key = word_key(context, language, languages, p.header_style, kn);
        // prefilter: the left word's LM from the word's LM vector (its fused estimate after the
        // context), the right word's unigram log-prob + `split_bonus` (an in-context word is
        // usually likelier than its unigram), against the one-word reading's search total
        let Some(w) = self.fused.word(&key) else { return Ok(None) };
        let lmv0 = w.lmv.first().map(|v| &v.lm);
        for h in &mut hyps {
            let (lw, rw) = h.0.split_once(' ').expect("split hypothesis contains a space separator");
            let ll = forms.index.get(lw).and_then(|&fi| lmv0.map(|v| v[fi as usize])).unwrap_or(NEG_INF);
            let rl = forms.index.get(rw).map_or(NEG_INF, |&fi| forms.log_ppm[fi as usize] - 1e6f64.ln());
            h.2 = ll + rl + kn.split_bonus + h.1 + not_space;
        }
        let bar = one_approx + not_space + margin - kn.split_slack;
        hyps.retain(|h| h.2 >= bar);
        hyps.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        hyps.truncate(kn.split_rescore);
        if hyps.is_empty() {
            return Ok(None);
        }
        let masks = (self.masks.boundary.clone(), self.masks.boundary_dense.clone());
        let Some(w) = self.fused.word(&key) else { return Ok(None) };
        let r = String::from_utf8_lossy(&w.r).into_owned();
        let mut paths = vec![self.vocab.encode(&format!("{r}{one}"))];
        paths.extend(hyps.iter().map(|h| self.vocab.encode(&format!("{r}{}", h.0))));
        let mut rc = Rows { model: &mut self.model, boundary: &masks.0, dense: &masks.1, park: kn.park };
        let (mut lms, work) = rc.exact(w, &paths, any)?;
        fx.work.add(work);
        fx.split_rows += work.rows;
        fx.split_rescored = hyps.len();
        if w.other_logp.is_finite() {
            if lms[0] <= UNSCORED && (!kn.lit_finite || !one_est.0.is_finite()) {
                let (lm, w_other) =
                    rc.price_phrase_other(w, &forms, &self.lex, &self.vocab, languages, kn, &r, one, &paths[0], any)?;
                lms[0] = lm;
                fx.work.add(w_other);
                fx.split_rows += w_other.rows;
            }
            for (i, h) in hyps.iter().enumerate() {
                if lms[i + 1] <= UNSCORED {
                    let (lm, w_other) = rc.price_phrase_other(
                        w,
                        &forms,
                        &self.lex,
                        &self.vocab,
                        languages,
                        kn,
                        &r,
                        &h.0,
                        &paths[i + 1],
                        any,
                    )?;
                    lms[i + 1] = lm;
                    fx.work.add(w_other);
                    fx.split_rows += w_other.rows;
                }
            }
        }
        // (a one-word reading with a token the trimmed head cannot produce: the search's finite
        // estimate, as the +S decision uses it, `lit_finite`)
        let one_lm = if lms[0] <= UNSCORED && kn.lit_finite { one_est.0 } else { lms[0] };
        let one_total = one_lm + Aligner::new(taps, pen).map_or(NEG_INF, |mut a| a.full(one)) + not_space;
        if one_total.is_nan() || one_total <= UNSCORED {
            return Ok(None); // (the one-word reading has no score: nothing to compare against)
        }
        let best = hyps
            .iter()
            .zip(&lms[1..])
            .filter(|(_, lm)| **lm > UNSCORED)
            .map(|(h, lm)| (h.0.clone(), lm + h.1 + not_space - one_total))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        Ok(best.and_then(|(text, m)| (m >= margin).then_some(Autocorrect { text, margin: m })))
    }
}

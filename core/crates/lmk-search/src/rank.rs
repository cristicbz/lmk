//! `rank`: LM scores for externally proposed words (glide typing):
//!
//! `scores[i] = log P(R + words[i] | prefix) + log P(boundary | prefix, R + words[i])` with the
//! same context handling as `predict` (language header, token healing: R is the text of the
//! context's last token). The client sends the context including the space it will insert, so
//! there is no lead. Language detection counts `words[0]` as the word being typed. Each word is
//! spelled by the canonical tokenization of R + word; all spellings are scored together over one
//! token trie, exactly (nothing pruned); spellings deeper than the decoder's limit get -1e9.

use std::collections::HashMap;
use std::time::Instant;

use lmk_core::align::{NEG_INF, logaddexp};
use lmk_core::text::utf8_split;
use lmk_num::LossyFrom;
use unicode_normalization::UnicodeNormalization;

use crate::LanguageModel;
use crate::engine::{Engine, EngineError};
use crate::rows::{ModelDecoder, Work};
use crate::trie::{EndMode, TokenTrie, score_trie};
use crate::vocab::Vocab;

/// Maximum candidate words accepted by a single glide-ranking request.
pub const MAX_RANK_WORDS: usize = 64;

/// Timing and search accounting for [`RankReply`].
#[derive(Clone, Debug, PartialEq)]
pub struct RankTimingInfo {
    /// Total call duration in milliseconds.
    pub total_ms: f64,
    /// Context prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Token trie scoring duration in milliseconds.
    pub score_ms: f64,
    /// Decoder steps executed.
    pub steps: usize,
    /// Number of batched forward passes executed.
    pub passes: usize,
    /// Total node count of the scored token trie.
    pub nodes: usize,
    /// True if the context prefix snapshot hit the cache.
    pub cache_hit: bool,
    /// Low-level model work counters.
    pub work: Work,
}

/// Typed glide candidate scoring reply returned by [`Engine::rank`].
#[derive(Clone, Debug, PartialEq)]
pub struct RankReply {
    /// Detected or routed language code.
    pub language: String,
    /// Joint LM and boundary log-probabilities matching `RankRequest::words`.
    pub scores: Vec<f64>,
    /// Timing and trie work breakdown.
    pub timing: RankTimingInfo,
}

/// A validated rank message.
#[derive(Clone, Debug, PartialEq)]
pub struct RankRequest {
    /// Context preceding the word being typed (typically ending in whitespace).
    pub context: String,
    /// Candidate word strings to rank together.
    pub words: Vec<String>,
    /// BCP-47/ISO language codes active for the session.
    pub languages: Vec<String>,
    /// Local-engine extension: explicit routed language override (from a multi-language hysteresis
    /// router). When `Some` and present in `languages`, pins the prompt header and reply language
    /// instead of falling back to stateless `lex.detect`.
    pub language: Option<String>,
}

/// Token path of R + `word` (`rank.spell`): the canonical tokenization of R's text + word when
/// it starts with R's bytes, else R's token followed by the word's tokens; empty when neither
/// spells R + word.
pub fn spelling(vocab: &Vocab, rem: &[u8], word: &str) -> Vec<u32> {
    let mut want = rem.to_vec();
    want.extend_from_slice(word.as_bytes());
    let split = if rem.is_empty() { Some((String::new(), Vec::new())) } else { utf8_split(rem) };
    if let Some((text, pending)) = split
        && pending.is_empty()
    {
        let ids = vocab.encode(&format!("{text}{word}"));
        if vocab.decode_bytes(&ids) == want {
            return ids;
        }
    }
    let mut path: Vec<u32> = if rem.is_empty() { Vec::new() } else { vocab.id_of(rem).into_iter().collect() };
    path.extend(vocab.encode(word));
    if vocab.decode_bytes(&path) == want { path } else { Vec::new() }
}

// Unigram probability fallback for a word that fell into a vocabulary-remapped model's `OTHER`
// bucket: the highest frequency across `languages` (lexicon count / total, explicit contractions,
// or elision/hyphen suffix scaled by `ELISION_SHARE`), floored at `0.05e-6` (`floor_ppm = 0.05`).
fn other_unigram_prob(lex: &lmk_core::Lexicons, word: &str, languages: &[String]) -> f64 {
    const FLOOR_PROB: f64 = 0.05e-6;
    let norm = lmk_core::lexicon::norm_word(word);
    let mut best = 0.0_f64;
    for lang in languages {
        let mut matched_contraction = false;
        if let Some(&(_, list)) = crate::lexcands::CONTRACTIONS.iter().find(|&&(code, _)| code == lang) {
            for &(cw, cf) in list {
                if lmk_core::lexicon::norm_word(cw) == norm {
                    best = best.max(cf);
                    matched_contraction = true;
                }
            }
        }
        if let (Some(counts), Some(total)) = (lex.counts(lang), lex.total(lang))
            && total > 0.0
        {
            if let Some(&c) = counts.get(&norm) {
                best = best.max(f64::lossy_from(c) / total);
            }
            if !matched_contraction && let Some((_, suffix)) = norm.split_once(['\'', '-']) {
                let suffix_count = (!suffix.is_empty()).then(|| counts.get(suffix).copied()).flatten().or_else(|| {
                    norm.rsplit_once(['\'', '-'])
                        .filter(|(_, s)| !s.is_empty() && *s != suffix)
                        .and_then(|(_, s)| counts.get(s).copied())
                });
                if let Some(c) = suffix_count {
                    best = best.max(f64::lossy_from(c) / total * crate::lexcands::ELISION_SHARE);
                }
            }
        }
    }
    best.max(FLOOR_PROB)
}

impl<M: LanguageModel> Engine<M> {
    /// Jointly scores a batch of glide-typing candidate words under `req`.
    pub fn rank(&mut self, req: &RankRequest, cancel: &dyn Fn() -> bool) -> Result<RankReply, EngineError> {
        if req.words.is_empty() || req.words.len() > MAX_RANK_WORDS {
            return Err(EngineError::Invalid(format!("words must have 1 to {MAX_RANK_WORDS} entries")));
        }
        let t0 = Instant::now();
        let context: String = req.context.nfc().collect();
        let languages = self.lex.resolve(&req.languages)?;
        let first = req.words.first().map_or("", String::as_str);
        let language = req
            .language
            .as_deref()
            .filter(|l| languages.iter().any(|x| x == l))
            .map_or_else(|| self.lex.detect(&context, &languages, first), str::to_owned);
        let (prefix, rem) = self.prepare_context(&context, &language, self.params.header_style);
        if cancel() {
            return Err(EngineError::Cancelled);
        }
        let t1 = Instant::now();
        let (snap, hit, prefilled) = self.snapshot(&prefix);
        let prefill_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = Instant::now();
        let mut uniq: HashMap<&str, usize> = HashMap::new();
        let mut trie = TokenTrie::new();
        let mut owner = Vec::new();
        let mut trie_words: Vec<(&str, usize)> = Vec::new();
        for w in &req.words {
            if uniq.contains_key(w.as_str()) {
                continue;
            }
            let u = uniq.len();
            uniq.insert(w, u);
            let path = spelling(&self.vocab, &rem, w);
            if !path.is_empty() && path.len() <= self.cfg.max_gen {
                trie.add(&path);
                owner.push(u);
                trie_words.push((w.as_str(), u));
            }
        }
        let mut merged = vec![NEG_INF; uniq.len()];
        let (mut steps, mut passes) = (0, 0);
        if owner.is_empty() {
            self.last_work = crate::rows::Work { prefill_tokens: prefilled, ..Default::default() };
        } else {
            let boundary = self.masks.boundary.clone();
            let bonus = vec![0.0; owner.len()];
            let mut dec = ModelDecoder::new(&mut self.model, &snap, self.cfg.max_gen);
            // n above the candidate count and an infinite margin: nothing is pruned
            let sc = score_trie(
                &mut dec,
                &trie,
                &owner,
                &bonus,
                uniq.len() + 1,
                &EndMode::Boundary(boundary),
                cancel,
                1 << 20,
                f64::INFINITY,
            );
            let mut work = dec.work;
            work.prefill_tokens += prefilled;
            self.last_work = work;
            for (item, &u) in owner.iter().enumerate() {
                if !sc.exact[item].is_nan() {
                    merged[u] = logaddexp(merged[u], sc.exact[item]);
                }
            }
            (steps, passes) = (sc.steps, sc.passes);
        }
        if cancel() {
            return Err(EngineError::Cancelled);
        }
        // Vocabulary-remapped tiny models fold unmapped tokens into an `OTHER` bucket; split its
        // mass by the candidate's lexicon unigram probability instead of returning `-1e9`.
        // Full-vocab models report `other_lp == -inf`, keeping exact parity.
        let other_lp = f64::from(self.model.snapshot_other_logp(&snap));
        if other_lp.is_finite() {
            for &(word, u) in &trie_words {
                if !merged[u].is_finite() {
                    let p = other_unigram_prob(&self.lex, word, &languages);
                    merged[u] = other_lp + p.ln();
                }
            }
        }
        let score_ms = t2.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let work = self.last_work;
        let scores = req.words.iter().map(|x| merged[uniq[x.as_str()]]).collect();
        Ok(RankReply {
            language,
            scores,
            timing: RankTimingInfo {
                total_ms,
                prefill_ms,
                score_ms,
                steps,
                passes,
                nodes: trie.n_nodes(),
                cache_hit: hit,
                work,
            },
        })
    }
}

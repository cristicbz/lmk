//! Vocabulary remapping for tiny per-language distilled students.
//!
//! A student decoder operates over a compact vocabulary of `V_student` rows: the top tokens for
//! one language (plus prompt specials / EOS) and one `OTHER` row (where `qwen_ids[other] == -1`).
//! [`RemappedModel`] wraps a [`Qwen3Model`] with a [`VocabMap`] and presents the full Qwen
//! vocabulary (`outer_vocab`, typically 151,936) to `lmk-search`:
//!
//! * **Input side:** each Qwen token id maps to its student row (`qwen_to_student[q]`), or to
//!   `other` when unmapped.
//! * **Output side:** the inner student always runs its full `V_student` head (so `OTHER` stays
//!   in the softmax denominator and probabilities stay calibrated to the distilled teacher), then
//!   each mapped row `r` (`qwen_ids[r] >= 0`) is scattered into Qwen-id space (`row[q] =
//!   student_lp[r]`). Unmapped Qwen ids stay `-inf` (handled by `lmk-search`'s `fused_lit_finite`).
//! * **Teacher-forced scoring (`score` / `step_multi` with `score: true`):** an unmapped target
//!   token always scores `-inf` (never `log P(OTHER)`), matching `snapshot_logprobs()[target]`.

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, OnceLock};

use lmk_kernels::Backend;
use serde::Deserialize;

use crate::container::ContainerError;
use crate::forward::Mode;
use crate::lm_api::{LanguageModel, Multi, MultiRow};
use crate::model::{Qwen3Model, Snapshot};

/// Default outer Qwen3 vocabulary size when `vocab_map.json` omits `qwen_vocab_size`.
pub const DEFAULT_QWEN_VOCAB: usize = 151_936;
// Sanity cap on outer vocabulary size to prevent OOM on corrupt headers.
const MAX_OUTER_VOCAB: usize = 16_777_216;

/// Errors parsing or validating a [`VocabMap`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VocabMapError {
    /// Failed to parse binary or JSON vocab-map bytes.
    Parse(String),
    /// Violated vocab bounds, uniqueness, or shape invariants.
    Invalid(String),
}

impl fmt::Display for VocabMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(s) | Self::Invalid(s) => write!(f, "vocab_map: {s}"),
        }
    }
}

impl std::error::Error for VocabMapError {}

impl From<ContainerError> for VocabMapError {
    fn from(e: ContainerError) -> Self {
        Self::Parse(e.to_string())
    }
}

/// Bidirectional mapping between student rows (`0..student_vocab`) and Qwen token ids
/// (`0..outer_vocab`), with an explicit `OTHER` row for unmapped tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabMap {
    outer_vocab: usize,
    student_vocab: usize,
    other: u32,
    lang: Option<String>,
    qwen_ids: Vec<i32>,
    // `(student_row, qwen_id)` for every mapped student row (`qwen_ids[r] >= 0`).
    mapped_pairs: Vec<(u32, u32)>,
    // Length `outer_vocab`: student row for each Qwen id, or `other` if unmapped.
    qwen_to_student: Vec<u32>,
}

#[derive(Deserialize)]
struct RawVocabMap {
    other: usize,
    #[serde(default)]
    qwen_vocab_size: Option<usize>,
    #[serde(default)]
    lang: Option<String>,
    qwen_ids: Vec<i32>,
}

impl VocabMap {
    /// Builds and validates a mapping from `qwen_ids` (`student_row -> Qwen id`, `-1` for `OTHER`
    /// or unused padding rows) and `other` (row index of `OTHER`).
    pub fn from_qwen_ids(
        qwen_ids: Vec<i32>,
        other: usize,
        outer_vocab: Option<usize>,
        lang: Option<String>,
    ) -> Result<Self, VocabMapError> {
        let student_vocab = qwen_ids.len();
        if student_vocab == 0 {
            return Err(VocabMapError::Invalid("qwen_ids must be non-empty".into()));
        }
        if student_vocab > u32::MAX as usize {
            return Err(VocabMapError::Invalid(format!("student vocab {student_vocab} exceeds u32::MAX")));
        }
        if other >= student_vocab {
            return Err(VocabMapError::Invalid(format!("other row {other} >= student vocab {student_vocab}")));
        }
        if qwen_ids[other] >= 0 {
            return Err(VocabMapError::Invalid(format!("other row {other} must map to -1, got {}", qwen_ids[other])));
        }
        let mut max_q: usize = 0;
        for (r, &q) in qwen_ids.iter().enumerate() {
            if q < -1 {
                return Err(VocabMapError::Invalid(format!("row {r}: invalid qwen id {q}")));
            }
            if q >= 0 {
                let qu = usize::try_from(q)
                    .ok()
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| VocabMapError::Invalid(format!("row {r}: qwen id {q} overflow")))?;
                max_q = max_q.max(qu);
            }
        }
        let outer = outer_vocab.unwrap_or(DEFAULT_QWEN_VOCAB).max(max_q);
        if outer == 0 || outer > MAX_OUTER_VOCAB {
            return Err(VocabMapError::Invalid(format!("outer vocab {outer} out of 1..={MAX_OUTER_VOCAB}")));
        }
        let other_u32 = u32::try_from(other).map_err(|_| VocabMapError::Invalid("other overflows u32".into()))?;
        let mut qwen_to_student = vec![other_u32; outer];
        let mut mapped_pairs = Vec::with_capacity(student_vocab);
        for (r, &q) in qwen_ids.iter().enumerate() {
            if q >= 0 {
                let qu = usize::try_from(q).expect("checked non-negative");
                if qu >= outer {
                    return Err(VocabMapError::Invalid(format!("row {r}: qwen id {q} >= outer_vocab {outer}")));
                }
                if qwen_to_student[qu] != other_u32 {
                    return Err(VocabMapError::Invalid(format!("duplicate qwen id {q}")));
                }
                let ru = u32::try_from(r).map_err(|_| VocabMapError::Invalid("student row overflows u32".into()))?;
                let q_u32 = u32::try_from(q).expect("checked non-negative");
                qwen_to_student[qu] = ru;
                mapped_pairs.push((ru, q_u32));
            }
        }
        Ok(Self { outer_vocab: outer, student_vocab, other: other_u32, lang, qwen_ids, mapped_pairs, qwen_to_student })
    }

    /// Parses `vocab_map.json` (`{"qwen_ids": [...], "other": N}`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VocabMapError> {
        let raw: RawVocabMap = serde_json::from_slice(bytes).map_err(|e| VocabMapError::Parse(e.to_string()))?;
        if matches!(raw.qwen_vocab_size, Some(0)) {
            return Err(VocabMapError::Invalid("qwen_vocab_size must be > 0".into()));
        }
        Self::from_qwen_ids(raw.qwen_ids, raw.other, raw.qwen_vocab_size, raw.lang)
    }

    /// Total size of the outer Qwen vocabulary space.
    pub fn outer_vocab(&self) -> usize {
        self.outer_vocab
    }

    /// Number of rows in the compact student vocabulary (including `OTHER`).
    pub fn student_vocab(&self) -> usize {
        self.student_vocab
    }

    /// Student row index reserved for the `OTHER` catch-all bucket.
    pub fn other(&self) -> u32 {
        self.other
    }

    /// Optional target language tag stored in JSON maps.
    pub fn lang(&self) -> Option<&str> {
        self.lang.as_deref()
    }

    /// Per-student-row mapped outer Qwen token id (`-1` for `OTHER` or unmapped rows).
    pub fn qwen_ids(&self) -> &[i32] {
        &self.qwen_ids
    }

    /// Number of student rows explicitly mapped to an outer Qwen token id.
    pub fn mapped_count(&self) -> usize {
        self.mapped_pairs.len()
    }

    /// Maps a Qwen token id to its student row (`other` if unmapped or out of range).
    #[inline]
    pub fn to_student(&self, qwen_id: u32) -> u32 {
        self.qwen_to_student.get(qwen_id as usize).copied().unwrap_or(self.other)
    }

    /// Whether `qwen_id` has its own student row (false if mapped to `OTHER` or out of range).
    #[inline]
    pub fn is_mapped(&self, qwen_id: u32) -> bool {
        self.qwen_to_student.get(qwen_id as usize).is_some_and(|&r| r != self.other)
    }

    /// Student row of `qwen_id` if explicitly mapped (`None` for unmapped / `OTHER`).
    #[inline]
    pub fn mapped_student(&self, qwen_id: u32) -> Option<u32> {
        self.qwen_to_student.get(qwen_id as usize).copied().filter(|&r| r != self.other)
    }
}

/// Immutable snapshot of a [`RemappedModel`]: wraps the student snapshot and lazily caches the
/// scattered Qwen-space log-prob row on first access.
#[derive(Clone, Debug)]
pub struct RemappedSnapshot {
    inner: Snapshot,
    logprobs: Arc<OnceLock<(Vec<f32>, u64)>>,
}

impl RemappedSnapshot {
    fn new(inner: Snapshot, lp: Option<(Vec<f32>, u64)>) -> Self {
        let cell = OnceLock::new();
        if let Some(v) = lp {
            let _ = cell.set(v);
        }
        Self { inner, logprobs: Arc::new(cell) }
    }

    /// Token count stored in this snapshot's KV chain.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the snapshot holds zero tokens.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Number of distinct immutable KV segments in the snapshot chain.
    pub fn segments(&self) -> usize {
        self.inner.segments()
    }

    /// KV storage bytes across all segments.
    pub fn kv_bytes(&self) -> usize {
        self.inner.kv_bytes()
    }

    /// Underlying student snapshot.
    pub fn inner(&self) -> &Snapshot {
        &self.inner
    }
}

/// A tiny student [`Qwen3Model`] exposed in Qwen's full vocabulary space via [`VocabMap`].
#[derive(Debug)]
pub struct RemappedModel {
    inner: Qwen3Model,
    map: VocabMap,
    // Optional mask on outer Qwen ids (when `set_kept(Some(ids))` is called); `inner` always
    // keeps its full `V_student` head so `OTHER` remains in the softmax denominator.
    kept_mask: Option<Vec<bool>>,
    kept_gen: u64,
    // `(student_row, qwen_id)` pairs written during scatter (`map.mapped_pairs`, filtered by `kept_mask`).
    active_pairs: Vec<(u32, u32)>,
    // Reusable scattered output buffer for `step` / `step_multi` (unmapped ids stay `-inf`).
    out: Vec<f32>,
}

impl RemappedModel {
    /// Wraps `inner` with `map`, checking `map.student_vocab() == inner.config().vocab_size`.
    pub fn new(mut inner: Qwen3Model, map: VocabMap) -> Result<Self, VocabMapError> {
        let v = inner.config().vocab_size;
        if map.student_vocab() != v {
            return Err(VocabMapError::Invalid(format!(
                "vocab_map has {} rows, model vocab_size is {v}",
                map.student_vocab()
            )));
        }
        // Always run the student's full head (including OTHER) so softmax stays calibrated.
        inner.set_kept(None);
        let active_pairs = map.mapped_pairs.clone();
        Ok(Self { inner, map, kept_mask: None, kept_gen: 0, active_pairs, out: Vec::new() })
    }

    /// Underlying student [`Qwen3Model`].
    pub fn inner(&self) -> &Qwen3Model {
        &self.inner
    }

    /// Mutable access to the underlying student [`Qwen3Model`].
    pub fn inner_mut(&mut self) -> &mut Qwen3Model {
        &mut self.inner
    }

    /// Vocabulary mapping used by this wrapper.
    pub fn map(&self) -> &VocabMap {
        &self.map
    }

    /// Selects the matmul kernel backend on the inner model.
    pub fn set_backend(&mut self, be: Backend) {
        self.inner.set_backend(be);
    }

    /// Selects the arithmetic mode on the inner model.
    pub fn set_mode(&mut self, mode: Mode) {
        self.inner.set_mode(mode);
    }

    /// Sets the worker-team thread count on the inner model.
    pub fn set_threads(&mut self, n: usize) {
        self.inner.set_threads(n);
    }

    /// Total resident memory consumed by the inner model plus remapping tables.
    pub fn resident_bytes(&self) -> usize {
        self.inner.resident_bytes()
            + 4 * self.out.len()
            + 4 * self.map.qwen_to_student.len()
            + 4 * self.map.qwen_ids.len()
            + 8 * self.active_pairs.len()
    }

    // Whether `qwen_id` is both mapped in the student and passes the active `kept_mask`.
    #[inline]
    fn is_output_active(&self, qwen_id: u32) -> bool {
        self.map.is_mapped(qwen_id)
            && self.kept_mask.as_ref().is_none_or(|mask| mask.get(qwen_id as usize).copied().unwrap_or(false))
    }

    fn scatter_new(&self, student_lp: &[f32]) -> Vec<f32> {
        let mut row = vec![f32::NEG_INFINITY; self.map.outer_vocab];
        for &(sr, q) in &self.active_pairs {
            row[q as usize] = student_lp[sr as usize];
        }
        row
    }

    fn map_slice(&self, tokens: &[u32]) -> Vec<u32> {
        tokens.iter().map(|&t| self.map.to_student(t)).collect()
    }

    /// Recomputes a snapshot's scattered log-probs under the current kept filter.
    pub fn relogit(&mut self, s: &RemappedSnapshot) -> RemappedSnapshot {
        let inner = self.inner.relogit(&s.inner);
        let lp = self.scatter_new(self.inner.snapshot_logprobs(&inner));
        RemappedSnapshot::new(inner, Some((lp, self.kept_gen)))
    }

    /// Whether a snapshot's scattered log-probs were computed under the current kept filter.
    pub fn is_current(&self, s: &RemappedSnapshot) -> bool {
        s.logprobs.get().is_none_or(|(_, g)| *g == self.kept_gen)
    }

    /// Top-`k` `(qwen_id, log_prob)` per decode row, excluding `OTHER` (which remains in the
    /// softmax denominator) and any ids masked out by `set_kept`.
    pub fn step_topk(&mut self, parents: &[usize], tokens: &[u32], k: usize) -> Vec<Vec<(u32, f32)>> {
        let mapped = self.map_slice(tokens);
        if self.kept_mask.is_none() {
            // At most unmapped rows (typically just OTHER = 1 row) can appear in top-k.
            let unmapped = self.map.student_vocab - self.map.mapped_pairs.len();
            let ask = (k + unmapped).min(self.map.student_vocab);
            let raw = self.inner.step_topk(parents, &mapped, ask);
            return raw
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .filter_map(|(sr, lp)| {
                            let q = self.map.qwen_ids[sr as usize];
                            u32::try_from(q).ok().map(|qu| (qu, lp))
                        })
                        .take(k)
                        .collect()
                })
                .collect();
        }
        let nrows = tokens.len();
        let ov = self.map.outer_vocab;
        let rows = self.step(parents, tokens);
        (0..nrows).map(|i| lmk_kernels::ops::topk(&rows[i * ov..(i + 1) * ov], k)).collect()
    }
}

impl LanguageModel for RemappedModel {
    type Snapshot = RemappedSnapshot;

    fn vocab_size(&self) -> usize {
        self.map.outer_vocab
    }

    fn prefill(&mut self, tokens: &[u32], base: Option<&RemappedSnapshot>) -> RemappedSnapshot {
        let mapped = self.map_slice(tokens);
        let inner = self.inner.prefill(&mapped, base.map(|b| &b.inner));
        let lp = self.scatter_new(self.inner.snapshot_logprobs(&inner));
        RemappedSnapshot::new(inner, Some((lp, self.kept_gen)))
    }

    fn prefill_kv(&mut self, tokens: &[u32], base: Option<&RemappedSnapshot>) -> RemappedSnapshot {
        let mapped = self.map_slice(tokens);
        let inner = self.inner.prefill_kv(&mapped, base.map(|b| &b.inner));
        RemappedSnapshot::new(inner, None)
    }

    fn snapshot_logprobs<'a>(&'a self, s: &'a RemappedSnapshot) -> &'a [f32] {
        &s.logprobs.get_or_init(|| (self.scatter_new(self.inner.snapshot_logprobs(&s.inner)), self.kept_gen)).0
    }

    fn snapshot_other_logp(&self, s: &RemappedSnapshot) -> f32 {
        self.inner.snapshot_logprobs(&s.inner)[self.map.other() as usize]
    }

    fn begin(&mut self, s: &RemappedSnapshot) {
        self.inner.begin(&s.inner);
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        let mapped = self.map_slice(tokens);
        let sv = self.map.student_vocab;
        let nrows = tokens.len();
        let ov = self.map.outer_vocab;
        if self.out.len() < nrows * ov {
            self.out.resize(nrows * ov, f32::NEG_INFINITY);
        }
        let student_rows = self.inner.step(parents, &mapped);
        scatter_rows(&self.active_pairs, sv, ov, &mut self.out, nrows, student_rows);
        &self.out[..nrows * ov]
    }

    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    fn set_kept(&mut self, kept: Option<&[u32]>) {
        match kept {
            None => {
                if self.kept_mask.is_none() {
                    return;
                }
                self.kept_mask = None;
                self.active_pairs = self.map.mapped_pairs.clone();
            }
            Some(ids) => {
                let mut mask = vec![false; self.map.outer_vocab];
                for &id in ids {
                    if let Some(slot) = mask.get_mut(id as usize) {
                        *slot = true;
                    }
                }
                if self.kept_mask.as_deref() == Some(mask.as_slice()) {
                    return;
                }
                self.active_pairs = self.map.mapped_pairs.iter().copied().filter(|&(_, q)| mask[q as usize]).collect();
                self.kept_mask = Some(mask);
            }
        }
        self.kept_gen += 1;
        self.out.fill(f32::NEG_INFINITY);
    }

    fn score(&mut self, tokens: &[u32], base: Option<&RemappedSnapshot>) -> (RemappedSnapshot, Vec<f32>) {
        let mapped = self.map_slice(tokens);
        let (inner_snap, mut lp) = self.inner.score(&mapped, base.map(|b| &b.inner));
        for (i, &t) in tokens.iter().enumerate() {
            if (i > 0 || base.is_some()) && !self.is_output_active(t) {
                lp[i] = f32::NEG_INFINITY;
            }
        }
        let outer_lp = self.scatter_new(self.inner.snapshot_logprobs(&inner_snap));
        (RemappedSnapshot::new(inner_snap, Some((outer_lp, self.kept_gen))), lp)
    }

    fn score_calls(&self, n: usize) -> usize {
        self.inner.score_calls(n)
    }

    fn step_multi<'a>(&'a mut self, rows: &[MultiRow<'_, RemappedSnapshot>]) -> Multi<'a, RemappedSnapshot> {
        let mapped_toks: Vec<Vec<u32>> = rows.iter().map(|r| self.map_slice(r.tokens)).collect();
        let inner_rows: Vec<MultiRow<'_, Snapshot>> = rows
            .iter()
            .zip(&mapped_toks)
            .map(|(r, mt)| MultiRow { base: &r.base.inner, tokens: mt, keep: r.keep, score: r.score })
            .collect();
        let out = self.inner.step_multi(&inner_rows);
        let student_lp = out.logprobs.into_owned();
        let mut scores = out.scores;
        let snaps = out.snaps.into_iter().map(|o| o.map(|s| RemappedSnapshot::new(s, None))).collect();
        for (r, sc) in rows.iter().zip(&mut scores) {
            if r.score {
                for (j, &t) in r.tokens.iter().enumerate().skip(1) {
                    if !self.is_output_active(t) {
                        sc[j] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        let sv = self.map.student_vocab;
        let other_row = self.map.other() as usize;
        let other_logps: Vec<f32> = (0..rows.len()).map(|i| student_lp[i * sv + other_row]).collect();
        scatter_rows(&self.active_pairs, sv, self.map.outer_vocab, &mut self.out, rows.len(), &student_lp);
        let n = rows.len() * self.map.outer_vocab;
        Multi { logprobs: Cow::Borrowed(&self.out[..n]), other_logps, snaps, scores }
    }
}

fn scatter_rows(
    active_pairs: &[(u32, u32)],
    sv: usize,
    ov: usize,
    out: &mut Vec<f32>,
    nrows: usize,
    student_rows: &[f32],
) {
    if out.len() < nrows * ov {
        out.resize(nrows * ov, f32::NEG_INFINITY);
    }
    // Only active pairs are written; inactive indices stay -inf across calls.
    for r in 0..nrows {
        let src = &student_rows[r * sv..(r + 1) * sv];
        let dst = &mut out[r * ov..(r + 1) * ov];
        for &(sr, q) in active_pairs {
            dst[q as usize] = src[sr as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_map_json_roundtrip() {
        let json = br#"{"qwen_ids":[10,500,-1,151643],"other":2,"lang":"en","qwen_vocab_size":151936}"#;
        let m = VocabMap::from_bytes(json).unwrap();
        assert_eq!(m.outer_vocab(), 151_936);
        assert_eq!(m.student_vocab(), 4);
        assert_eq!(m.other(), 2);
        assert_eq!(m.lang(), Some("en"));
        assert_eq!(m.mapped_count(), 3);
        assert_eq!(m.to_student(10), 0);
        assert_eq!(m.to_student(500), 1);
        assert_eq!(m.to_student(151_643), 3);
        assert_eq!(m.to_student(42), 2);
        assert!(!m.is_mapped(42));
        assert!(m.is_mapped(10));
    }

    #[test]
    fn vocab_map_rejects_bad_inputs() {
        assert!(VocabMap::from_bytes(br#"{"qwen_ids":[1,2],"other":0}"#).is_err());
        assert!(VocabMap::from_bytes(br#"{"qwen_ids":[1,1,-1],"other":2}"#).is_err());
        assert!(VocabMap::from_bytes(br#"{"qwen_ids":[1,-1],"other":5}"#).is_err());
    }
}

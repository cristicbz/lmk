//! Core [`LanguageModel`] trait and batched multi-row snapshot evaluation types shared between
//! `lmk-model` implementations and `lmk-search` decoders.

use std::borrow::Cow;

/// One row of [`LanguageModel::step_multi`]: `tokens` (at least one) run after `base`.
#[derive(Debug)]
pub struct MultiRow<'a, S> {
    /// Prefix snapshot this row starts from.
    pub base: &'a S,
    /// Tokens evaluated sequentially after `base`.
    pub tokens: &'a [u32],
    /// Keep the row's KV: [`Multi::snaps`] gets the snapshot after `tokens`, as
    /// `prefill(tokens, Some(base))` makes it (it may extend `base`'s KV storage; its log-probs
    /// may be computed on the first `snapshot_logprobs`, as a `prefill_kv` snapshot's). Without
    /// it the row's KV is scratch and `base`'s KV storage is left as it was.
    pub keep: bool,
    /// Also the teacher-forced log-probs of `tokens` ([`Multi::scores`], as `score`).
    pub score: bool,
}

impl<S> Clone for MultiRow<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for MultiRow<'_, S> {}

/// What [`LanguageModel::step_multi`] returns.
#[derive(Debug)]
pub struct Multi<'a, S> {
    /// `rows x vocab_size` (row-major): row `i` = the next-token log-probs after row `i`'s
    /// last token.
    pub logprobs: Cow<'a, [f32]>,
    /// Per row: log-probability of the `OTHER` bucket for vocabulary-remapped tiny models
    /// (`-inf` for full-vocab models).
    pub other_logps: Vec<f32>,
    /// Per row: the snapshot after its tokens (`keep` rows), else `None`.
    pub snaps: Vec<Option<S>>,
    /// Per row: `lp[j] = log P(tokens[j] | base + tokens[..j])` for `j >= 1`, `lp[0]` = NaN
    /// (`score` rows); empty for the others.
    pub scores: Vec<Vec<f32>>,
}

/// Next-token log-probabilities over the FULL vocab id space (trimmed / invalid ids = -inf).
pub trait LanguageModel {
    /// Immutable prefix KV cache snapshot returned by `prefill` and `score`.
    type Snapshot: Clone;
    /// Vocabulary size returned in every log-probability vector.
    fn vocab_size(&self) -> usize;
    /// Run `tokens` after `base` (or from scratch); the snapshot holds the KV/state and the
    /// next-token logprobs after the last token. Snapshots are immutable and cheap to clone.
    fn prefill(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> Self::Snapshot;
    /// [`LanguageModel::prefill`] for a snapshot used mainly as a KV base (an intermediate
    /// prewarm slice): the model may defer the next-token log-probs until `snapshot_logprobs`
    /// asks for them (the same values either way). Default: `prefill`.
    fn prefill_kv(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> Self::Snapshot {
        self.prefill(tokens, base)
    }
    /// Returns the next-token log-probabilities stored for `s`.
    fn snapshot_logprobs<'a>(&'a self, s: &'a Self::Snapshot) -> &'a [f32];
    /// Log-probability of the `OTHER` bucket for vocabulary-remapped tiny models (`-inf` for
    /// full-vocab models, whose output distribution has no `OTHER` row).
    fn snapshot_other_logp(&self, _s: &Self::Snapshot) -> f32 {
        f32::NEG_INFINITY
    }
    /// Start a batched decode from `s`: rows = 1 (the snapshot itself), no generated tokens.
    fn begin(&mut self, s: &Self::Snapshot);
    /// Advance: new row i continues parent row `parents[i]` (from the previous step / begin) with
    /// `tokens[i]`. Returns rows x vocab_size logprobs (row-major). Rows may fork (same parent
    /// several times). At most `capacity()` rows.
    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32];
    /// Maximum active batch rows supported during batched decode (`step`).
    fn capacity(&self) -> usize;
    /// Restrict the output distribution to `kept` token ids (sorted; None = full vocab): the
    /// trimmed head computes and normalises only these rows.
    fn set_kept(&mut self, kept: Option<&[u32]>);

    /// Teacher-forced decoding: the snapshot after `tokens` on `base`, and `lp[i] = log
    /// P(tokens[i] | base + tokens[..i])` for `i >= 1` (`lp[0]` from `base`'s row; NaN without
    /// a base). Default: one `prefill` per token; a model that scores every position in one
    /// pass overrides it (and [`LanguageModel::score_calls`]).
    fn score(&mut self, tokens: &[u32], base: Option<&Self::Snapshot>) -> (Self::Snapshot, Vec<f32>) {
        let mut lp = vec![f32::NAN; tokens.len()];
        let mut cur = base.cloned();
        for (i, &t) in tokens.iter().enumerate() {
            if let Some(b) = &cur {
                lp[i] = self.snapshot_logprobs(b)[t as usize];
            }
            cur = Some(self.prefill(&[t], cur.as_ref()));
        }
        let snap = cur.unwrap_or_else(|| self.prefill(&[], base));
        (snap, lp)
    }

    /// Model calls a [`LanguageModel::score`] of `n` tokens takes.
    fn score_calls(&self, n: usize) -> usize {
        n
    }

    /// One batched call over rows that continue DIFFERENT snapshots (other branches, other
    /// depths): row `i` runs `rows[i].tokens` after `rows[i].base`, prefill-style (each token
    /// a row of the forward pass at its own position, causal within its row; shared prefix
    /// KV is read once for all rows). The log-probs are bit-identical to running each row
    /// alone (`prefill` / `score`). Default: one `prefill` (or `score`) per row.
    fn step_multi<'a>(&'a mut self, rows: &[MultiRow<'_, Self::Snapshot>]) -> Multi<'a, Self::Snapshot> {
        let mut lp = Vec::with_capacity(rows.len() * self.vocab_size());
        let mut other_logps = Vec::with_capacity(rows.len());
        let (mut snaps, mut scores) = (Vec::with_capacity(rows.len()), Vec::with_capacity(rows.len()));
        for r in rows {
            assert!(!r.tokens.is_empty(), "step_multi: a row without tokens");
            let (snap, mut sc) = if r.score {
                self.score(r.tokens, Some(r.base))
            } else {
                (self.prefill(r.tokens, Some(r.base)), Vec::new())
            };
            if let Some(x) = sc.first_mut() {
                *x = f32::NAN;
            }
            lp.extend_from_slice(self.snapshot_logprobs(&snap));
            other_logps.push(self.snapshot_other_logp(&snap));
            snaps.push(r.keep.then_some(snap));
            scores.push(sc);
        }
        Multi { logprobs: Cow::Owned(lp), other_logps, snaps, scores }
    }
}

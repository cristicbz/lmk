//! Batched one-token steps from a loaded prefix, returning dense rows of next-token
//! log-probabilities.

use crate::LanguageModel;
use crate::util::{TopK, logsumexp_f32};

/// One row of next-token log-probabilities.
#[derive(Clone, Copy, Debug)]
pub struct Row<'a>(pub &'a [f32]);

impl Row<'_> {
    /// log-prob of `tok`.
    pub fn at(&self, tok: u32) -> f32 {
        self.0[tok as usize]
    }

    /// logsumexp over the word-boundary tokens (sorted ids), as `torch.logsumexp` of the
    /// masked row (computed in f64, rounded to f32).
    pub fn boundary(&self, boundary_ids: &[u32]) -> f32 {
        logsumexp_f32(boundary_ids.iter().map(|&i| self.0[i as usize]))
    }

    /// [`Row::boundary`]; with a dense 0/1 `mask` of the same ids, large dense rows take the
    /// vectorised path ([`crate::util::masked_lse`]).
    pub fn boundary_with(&self, boundary_ids: &[u32], mask: Option<&[f32]>) -> f32 {
        match mask {
            Some(m) if self.0.len() >= 4096 => crate::util::masked_lse(self.0, m),
            _ => self.boundary(boundary_ids),
        }
    }

    /// Top-`k` of the row restricted to `allowed` (sorted ids), by value desc then id asc
    /// (`torch.topk` of the masked row with a stable tie order); `-inf` entries are dropped.
    pub fn topk(&self, allowed: &[u32], k: usize) -> Vec<(u32, f32)> {
        let mut t = TopK::new(k);
        self.scan(allowed, |i, v| t.push(i, v));
        t.into_sorted()
    }

    /// Calls `f(id, logp)` for every allowed id with a finite log-prob, in id order.
    pub fn scan(&self, allowed: &[u32], mut f: impl FnMut(u32, f32)) {
        for &i in allowed {
            let v = self.0[i as usize];
            if v != f32::NEG_INFINITY {
                f(i, v);
            }
        }
    }
}

/// The rows of one decoder step: contiguous row-major slice `[nrows][vocab]` directly from the
/// model.
#[derive(Debug)]
pub struct Rows<'a> {
    data: &'a [f32],
    vocab: usize,
}

impl<'a> Rows<'a> {
    /// Returns the view for batch row `i`.
    pub fn get(&self, i: usize) -> Row<'a> {
        Row(&self.data[i * self.vocab..(i + 1) * self.vocab])
    }
}

/// LM work of a request: decoder steps (sequential forward calls), rows (row-steps) and
/// prefilled tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    /// Sequential decode steps executed.
    pub steps: usize,
    /// Total active row evaluations across all steps.
    pub rows: usize,
    /// Tokens evaluated during prefix prefill.
    pub prefill_tokens: usize,
}

impl Work {
    /// Accumulates counters from another work record.
    pub fn add(&mut self, o: Work) {
        self.steps += o.steps;
        self.rows += o.rows;
        self.prefill_tokens += o.prefill_tokens;
    }
}

/// Model-backed batched one-token decoder from a loaded prefix snapshot.
pub struct ModelDecoder<'m, M: LanguageModel> {
    /// Backing language model handle.
    pub model: &'m mut M,
    /// Prefix KV snapshot used for `begin`.
    pub snap: &'m M::Snapshot,
    /// Maximum decode tokens per word.
    pub max_gen: usize,
    /// Accumulated model evaluation statistics.
    pub work: Work,
}

impl<M: LanguageModel> std::fmt::Debug for ModelDecoder<'_, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelDecoder").field("work", &self.work).finish_non_exhaustive()
    }
}

impl<'m, M: LanguageModel> ModelDecoder<'m, M> {
    /// Wraps `model` and `snap` for a decoding pass bounded by `max_gen`.
    pub fn new(model: &'m mut M, snap: &'m M::Snapshot, max_gen: usize) -> Self {
        Self { model, snap, max_gen, work: Work::default() }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.model.capacity()
    }

    pub(crate) fn begin(&mut self) -> Rows<'_> {
        self.model.begin(self.snap);
        let vocab = self.model.vocab_size();
        Rows { data: self.model.snapshot_logprobs(self.snap), vocab }
    }

    pub(crate) fn step(&mut self, parents: &[usize], tokens: &[u32]) -> Rows<'_> {
        self.work.steps += 1;
        self.work.rows += tokens.len();
        let vocab = self.model.vocab_size();
        Rows { data: self.model.step(parents, tokens), vocab }
    }
}

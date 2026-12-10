//! [`Qwen3Model`]: the decoder behind the shared [`LanguageModel`] trait.
//!
//! * `prefill(tokens, base)` runs the tokens in blocks of up to [`PREFILL_BLOCK`] rows and
//!   returns a [`Snapshot`]: an immutable KV segment chained onto `base` (no copy of the base)
//!   plus the next-token log-probs after the last token (under the kept set active at the
//!   time; [`Qwen3Model::relogit`] recomputes them for another kept set from the stored final
//!   hidden state). `prefill_kv` skips the head: the snapshot computes its log-probs on the
//!   first `snapshot_logprobs` (bit-identical to `prefill`'s; for prewarm slices that are
//!   mostly KV bases).
//! * `begin(s)` / `step(parents, tokens)`: beam decoding over the snapshot. Each step's KV
//!   lives in a per-step block; rows reference their parents (fork = O(1), nothing copied).
//! * `step_multi(rows)`: one forward over rows that continue different snapshots (each row a
//!   token path after its own base, prefill-style): the KV every row's chain shares is one
//!   key run for all rows, the rest of each chain and its own tokens are per-row keys; rows
//!   that keep their KV get arena space like a prefill, the others a scratch block.
//! * `set_kept(ids)`: the trimmed head is a packed copy of the kept rows of the int8 tied
//!   embedding (a strided copy, ~tens of ms for 60k rows); log-softmax normalises over the
//!   kept ids only and every other id is `-inf`. `None` = all regular tokens + `<|endoftext|>`.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use lmk_kernels::{Backend, PackedQ8};

use crate::container::{ContainerError, read_tensors};
pub use crate::forward::Mode;
use crate::forward::{self, Head, KeyRun, Plan, Rope, Scratch};
use crate::kv::{KvArena, KvBlock, KvRef};
use crate::lm_api::{LanguageModel, Multi, MultiRow};
use crate::team;
use crate::weights::{Config, Loader, RawConfig, Weights};

/// Rows per prefill block (weights are streamed once per block).
pub const PREFILL_BLOCK: usize = 64;
/// Default maximum rows per decode step.
pub const DEFAULT_CAPACITY: usize = 32;
/// First id that is not a regular token or `<|endoftext|>` (Qwen2/3 vocabularies).
pub const QWEN_VALID: u32 = 151_644;

/// Free positions a new KV arena gets beyond the prefill that creates it (the next words of
/// the text are appended there: 14.7 MB for Qwen3-0.6B, touched only as it fills; a full arena
/// continues in a new one, which costs a key run per attention, not a copy).
pub const ARENA_SLACK: usize = 128;
/// The slack of an arena started by a branch (a prefill on a snapshot whose arena another
/// prefill already extended: another word after a backspace, the pool's parked paths): most
/// branches never grow, and one that does gets [`ARENA_SLACK`] when it fills this one.
pub const BRANCH_SLACK: usize = 8;

// One immutable run of a prefix chain: positions `start..start + len` of a KV arena. A prefill
// on a snapshot appends to its last run when that run ends at its arena's claimed end (the
// usual case: the text grows a word at a time), so a chain has one run per arena, not one per
// prefill. Runs hold only KV and tokens: the ancestors of a chain cost their KV and nothing
// else (their log-prob rows are not kept alive).
#[derive(Debug)]
struct Segment {
    parent: Option<Arc<Segment>>,
    arena: Arc<KvArena>,
    // arena position of the run's first token
    start: usize,
    len: usize,
    // absolute position of the run's first token
    pos0: usize,
    // the run's tokens
    tokens: Vec<u32>,
}

impl Segment {
    fn empty() -> Self {
        Self { parent: None, arena: Arc::new(KvArena::new(0, 0, 0, 0)), start: 0, len: 0, pos0: 0, tokens: Vec::new() }
    }
}

#[derive(Debug)]
struct SnapInner {
    // The chain's last segment (an empty one for the empty snapshot).
    tip: Arc<Segment>,
    // Next-token log-probs and the kept-set generation they were computed under (set at
    // creation, or on the first `snapshot_logprobs` of a [`LanguageModel::prefill_kv`]
    // snapshot).
    logprobs: OnceLock<(Vec<f32>, u64)>,
    hidden: Vec<f32>,
}

impl SnapInner {
    fn new(tip: Arc<Segment>, hidden: Vec<f32>, logprobs: Option<(Vec<f32>, u64)>) -> Self {
        let lp = OnceLock::new();
        if let Some(v) = logprobs {
            let _ = lp.set(v);
        }
        Self { tip, logprobs: lp, hidden }
    }
}

/// An immutable prefix state (KV chain + next-token log-probs). Cloning is an `Arc` clone.
#[derive(Clone, Debug)]
pub struct Snapshot(Arc<SnapInner>);

impl Snapshot {
    /// Tokens in the whole chain.
    pub fn len(&self) -> usize {
        self.0.tip.pos0 + self.0.tip.len
    }

    /// Whether the snapshot chain holds zero tokens.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Next-token log-probs after the last token (`vocab_size`), if computed (a
    /// [`LanguageModel::prefill_kv`] snapshot computes them on the first
    /// [`LanguageModel::snapshot_logprobs`]).
    pub fn logprobs(&self) -> Option<&[f32]> {
        self.0.logprobs.get().map(|(v, _)| v.as_slice())
    }

    /// The final-normed hidden state of the last token.
    pub fn hidden(&self) -> &[f32] {
        &self.0.hidden
    }

    /// All tokens of the chain, oldest first.
    pub fn tokens(&self) -> Vec<u32> {
        self.chain().iter().flat_map(|s| s.tokens.iter().copied()).collect()
    }

    /// KV bytes of the chain's last run.
    pub fn segment_bytes(&self) -> usize {
        self.0.tip.len * self.0.tip.arena.pos_bytes()
    }

    /// KV bytes of the whole chain.
    pub fn kv_bytes(&self) -> usize {
        self.chain().iter().map(|s| s.len * s.arena.pos_bytes()).sum()
    }

    /// KV bytes reserved by the arenas the chain spans (their whole capacity: untouched slack
    /// costs address space, not resident memory).
    pub fn kv_reserved_bytes(&self) -> usize {
        self.chain().iter().map(|s| s.arena.cap * s.arena.pos_bytes()).sum()
    }

    /// Contiguous KV runs in the chain (one per arena it spans).
    pub fn segments(&self) -> usize {
        self.chain().len()
    }

    // The non-empty runs, oldest first.
    fn chain(&self) -> Vec<&Segment> {
        let mut v = Vec::new();
        let mut s = Some(&*self.0.tip);
        while let Some(x) = s {
            if x.len > 0 {
                v.push(x);
            }
            s = x.parent.as_deref();
        }
        v.reverse();
        v
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefillHead {
    Logprobs,
    Skip,
    Argmax,
}

#[derive(Debug, Default)]
struct Session {
    base: Option<Snapshot>,
    // KV of each decode step (len = rows of that step); reused across sessions
    steps: Vec<KvBlock>,
    nsteps: usize,
    // per step: per row the (step, row) keys it sees after the chain (incl. itself)
    anc: Vec<Vec<Vec<(u32, u32)>>>,
    rows: usize,
}

/// Qwen3 decoder (int4 body, int8 tied head) with a beam KV cache.
#[derive(Debug)]
pub struct Qwen3Model {
    w: Weights,
    be: Backend,
    mode: Mode,
    threads: usize,
    cap: usize,
    scratch: Scratch,
    rope: Rope,
    plan: Plan,
    kept: Option<Vec<u32>>,
    kept_head: Option<PackedQ8>,
    kept_gen: u64,
    // the next unused head generation; the kept set's generation while the full head is on
    gen_next: u64,
    gen_saved: u64,
    valid: u32,
    // the head covers the whole vocabulary (dictation: `<|im_end|>`, `<asr_text>`, ...),
    // whatever the kept set
    full_head: bool,
    out: Vec<f32>,
    out_rows: usize,
    skip_scatter: bool,
    session: Session,
    // KV of the `step_multi` rows that do not keep it (reused)
    multi_kv: KvBlock,
    // final-normed hidden states of a `step_multi` pass's head rows (reused)
    multi_hidden: Vec<f32>,
}

impl Qwen3Model {
    /// Parses an LMKM decoder container from memory.
    pub fn from_bytes(bytes: &[u8], capacity: usize) -> Result<Self, ContainerError> {
        Self::from_reader(std::io::Cursor::new(bytes), capacity, &mut |_| true)
    }

    /// Pull-streams an LMKM decoder container from `reader`, invoking `on_progress` with cumulative
    /// bytes read (`false` cancels with [`ContainerError::Cancelled`]).
    pub fn from_reader<R: std::io::Read>(
        reader: R,
        capacity: usize,
        on_progress: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Self, ContainerError> {
        let loader = read_tensors(
            reader,
            on_progress,
            |model_id, cfg: RawConfig, entries| Loader::from_header(model_id, cfg, entries),
            |loader, entry, bytes| loader.add(&entry.name, bytes),
        )?;
        Ok(Self::new(loader.finish()?, capacity))
    }

    #[cfg(feature = "testing")]
    /// Overrides internal phase-fusion thresholds on this model instance for parity testing.
    pub fn set_tuning(&mut self, tune: forward::Tuning) {
        self.plan.tune = tune;
    }

    /// Constructs a [`Qwen3Model`] from loaded weights and maximum batch decode `capacity`.
    pub fn new(w: Weights, capacity: usize) -> Self {
        let cap = capacity.max(1);
        let scratch = Scratch::new(&w, cap.max(PREFILL_BLOCK));
        let rope = Rope::new(w.cfg.head_dim, w.cfg.rope_theta);
        let valid = QWEN_VALID.min(lmk_num::SaturatingFrom::saturating_from(w.cfg.vocab_size));
        let mut m = Self {
            w,
            be: Backend::best(),
            mode: Mode::Quant,
            threads: usize::MAX,
            cap,
            scratch,
            rope,
            plan: Plan::default(),
            kept: None,
            kept_head: None,
            kept_gen: 0,
            gen_next: 1,
            gen_saved: 0,
            valid,
            full_head: false,
            out: Vec::new(),
            out_rows: 0,
            skip_scatter: false,
            session: Session::default(),
            multi_kv: KvBlock::default(),
            multi_hidden: Vec::new(),
        };
        m.rope.ensure(4096);
        m
    }

    /// Loaded model configuration.
    pub fn config(&self) -> &Config {
        &self.w.cfg
    }

    /// Loaded model weights.
    pub fn weights(&self) -> &Weights {
        &self.w
    }

    /// Active matmul kernel backend.
    pub fn backend(&self) -> Backend {
        self.be
    }

    /// Selects the matmul backend (must be available).
    pub fn set_backend(&mut self, be: Backend) {
        assert!(be.is_available(), "backend {} not available", be.name());
        self.be = be;
    }

    /// Selects the arithmetic ([`Mode::F32`]: float reference path for parity tests).
    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    /// Limits the worker team (default: the whole rayon pool).
    pub fn set_threads(&mut self, n: usize) {
        self.threads = n.max(1);
    }

    /// Effective worker thread count for forward passes.
    pub fn threads(&self) -> usize {
        self.threads.min(team::max_threads())
    }

    /// Bytes of the resident weights, the trimmed head copy and the work buffers.
    pub fn resident_bytes(&self) -> usize {
        self.w.bytes()
            + self.kept_head.as_ref().map_or(0, PackedQ8::bytes)
            + self.scratch.bytes()
            + 4 * self.out.len()
            + self.session.steps.iter().map(KvBlock::bytes).sum::<usize>()
            + self.multi_kv.bytes()
            + 4 * self.multi_hidden.len()
    }

    /// The current kept ids (`None` = all valid ids).
    pub fn kept(&self) -> Option<&[u32]> {
        self.kept.as_deref()
    }

    /// Dictation: the head covers the whole vocabulary (special tokens such as `<|im_end|>`
    /// included) regardless of the kept set, until turned off. Snapshots made under the other
    /// setting are no longer current (like a kept-set change).
    pub fn set_full_head(&mut self, on: bool) {
        if on != self.full_head {
            self.full_head = on;
            // (a fresh generation for the full head; the kept set's comes back with it off, so
            // the keyboard's snapshots stay current across a dictation)
            if on {
                self.gen_saved = self.kept_gen;
                self.kept_gen = self.gen_next;
                self.gen_next += 1;
            } else {
                self.kept_gen = self.gen_saved;
            }
            self.out.fill(f32::NEG_INFINITY);
        }
    }

    /// Whether full-vocabulary logits are active instead of the trimmed kept set.
    pub fn full_head(&self) -> bool {
        self.full_head
    }

    /// [`LanguageModel::prefill`] where the rows `at..at + embeds.len() / hidden` take the
    /// given input embeddings instead of their tokens' (dictation: the audio encoder's output
    /// at the `<|audio_pad|>` placeholders). The tokens are kept as the chain's tokens.
    pub fn prefill_embeds(&mut self, tokens: &[u32], at: usize, embeds: &[f32], base: Option<&Snapshot>) -> Snapshot {
        let d = self.w.cfg.hidden;
        assert_eq!(embeds.len() % d, 0, "embeddings must be whole rows");
        assert!(at + embeds.len() / d <= tokens.len(), "embeddings beyond the tokens");
        self.do_prefill_with(tokens, base, PrefillHead::Logprobs, Some((at, embeds))).0
    }

    /// Like [`Qwen3Model::prefill_embeds`], skipping the output head (like
    /// [`LanguageModel::prefill_kv`]): no LM-head GEMV and no vocab-sized log-prob allocation.
    /// The returned [`Snapshot`] computes its log-probs lazily if [`LanguageModel::snapshot_logprobs`]
    /// is ever called on it.
    pub fn prefill_embeds_kv(
        &mut self,
        tokens: &[u32],
        at: usize,
        embeds: &[f32],
        base: Option<&Snapshot>,
    ) -> Snapshot {
        let d = self.w.cfg.hidden;
        assert_eq!(embeds.len() % d, 0, "embeddings must be whole rows");
        assert!(at + embeds.len() / d <= tokens.len(), "embeddings beyond the tokens");
        self.do_prefill_with(tokens, base, PrefillHead::Skip, Some((at, embeds))).0
    }

    /// Greedy prefill: runs the head GEMV and returns `(snapshot, argmax_token_id)` directly from
    /// raw logits, skipping softmax `exp`, log-normaliser, scatter, and any vocab-sized log-prob
    /// allocation. The returned [`Snapshot`] has `lp: None` (computes log-probs lazily if asked).
    pub fn prefill_argmax(&mut self, tokens: &[u32], base: Option<&Snapshot>) -> (Snapshot, u32) {
        self.do_prefill_with(tokens, base, PrefillHead::Argmax, None)
    }

    /// Like [`Qwen3Model::prefill_embeds`], returning `(snapshot, argmax_token_id)` directly from
    /// raw logits (skipping softmax, scatter, and any vocab-sized log-prob allocation; returned
    /// [`Snapshot`] has `lp: None`).
    pub fn prefill_embeds_argmax(
        &mut self,
        tokens: &[u32],
        at: usize,
        embeds: &[f32],
        base: Option<&Snapshot>,
    ) -> (Snapshot, u32) {
        let d = self.w.cfg.hidden;
        assert_eq!(embeds.len() % d, 0, "embeddings must be whole rows");
        assert!(at + embeds.len() / d <= tokens.len(), "embeddings beyond the tokens");
        self.do_prefill_with(tokens, base, PrefillHead::Argmax, Some((at, embeds)))
    }

    fn head(&self) -> Head<'_> {
        head_of(self.kept.as_deref(), self.kept_head.as_ref(), &self.w.embed, self.valid, self.full_head)
    }

    /// The snapshot with its log-probs recomputed under the current kept set (from its
    /// final-normed hidden state; bit-identical to a prefill under that set).
    pub fn relogit(&mut self, s: &Snapshot) -> Snapshot {
        let lp = self.head_logprobs(s.hidden());
        let i = &s.0;
        Snapshot(Arc::new(SnapInner::new(i.tip.clone(), i.hidden.clone(), Some((lp, self.kept_gen)))))
    }

    // The log-probs of a final-normed hidden state under the current kept set (bit-identical
    // to the head of a forward pass).
    fn head_logprobs(&self, hidden: &[f32]) -> Vec<f32> {
        let mut lp = vec![f32::NEG_INFINITY; self.w.cfg.vocab_size];
        forward::head_logprobs(self.mode, self.be, self.threads, &self.head(), hidden, &mut lp);
        lp
    }

    /// Whether a snapshot's log-probs were computed under the current kept set (a
    /// [`LanguageModel::prefill_kv`] snapshot that has not computed them yet will compute them
    /// under the current one).
    pub fn is_current(&self, s: &Snapshot) -> bool {
        s.0.logprobs.get().is_none_or(|(_, g)| *g == self.kept_gen)
    }

    fn chain_runs(&mut self, base: Option<&Snapshot>) {
        if let Some(b) = base {
            for s in b.chain() {
                let bi = to_u32(self.plan.blocks.len());
                self.plan.blocks.push(s.arena.kv_ref());
                self.plan.shared.push(KeyRun { block: bi, start: to_u32(s.start), count: to_u32(s.len) });
            }
        }
    }

    // Where a prefill of `tokens` on `base` writes its KV: appended to the base's last run when
    // that run ends at its arena's claimed end (the text grew), else into a fresh arena.
    // Returns the arena, the first arena position to write and the snapshot's last run.
    fn place(&self, base: Option<&Snapshot>, tokens: &[u32]) -> (Arc<KvArena>, usize, Segment) {
        let c = &self.w.cfg;
        let n = tokens.len();
        let mut slack = ARENA_SLACK;
        if let Some(b) = base {
            let tip = &b.0.tip;
            if tip.len > 0 && tip.arena.claim(tip.start + tip.len, n) {
                let mut toks = tip.tokens.clone();
                toks.extend_from_slice(tokens);
                let run = Segment {
                    parent: tip.parent.clone(),
                    arena: tip.arena.clone(),
                    start: tip.start,
                    len: tip.len + n,
                    pos0: tip.pos0,
                    tokens: toks,
                };
                return (tip.arena.clone(), tip.start + tip.len, run);
            }
            if tip.len > 0 && tip.arena.claimed() != tip.start + tip.len {
                slack = BRANCH_SLACK;
            }
        }
        let arena = Arc::new(KvArena::new(c.layers, c.kv_heads, c.head_dim, n + slack));
        assert!(arena.claim(0, n), "fresh arena");
        let parent = base.and_then(|b| if b.0.tip.len > 0 { Some(b.0.tip.clone()) } else { b.0.tip.parent.clone() });
        let run = Segment {
            parent,
            arena: arena.clone(),
            start: 0,
            len: n,
            pos0: base.map_or(0, Snapshot::len),
            tokens: tokens.to_vec(),
        };
        (arena, 0, run)
    }

    // `with_head = false`: the last block stops after the final norm (the snapshot computes
    // its log-probs when first asked).
    fn do_prefill(&mut self, tokens: &[u32], base: Option<&Snapshot>, with_head: bool) -> Snapshot {
        let mode = if with_head { PrefillHead::Logprobs } else { PrefillHead::Skip };
        self.do_prefill_with(tokens, base, mode, None).0
    }

    // `inject`: `(first row, embeddings)` replacing the token embeddings of those rows.
    fn do_prefill_with(
        &mut self,
        tokens: &[u32],
        base: Option<&Snapshot>,
        head_mode: PrefillHead,
        inject: Option<(usize, &[f32])>,
    ) -> (Snapshot, u32) {
        let cfg = self.w.cfg.clone();
        let pos0 = base.map_or(0, Snapshot::len);
        if tokens.is_empty() {
            if let Some(b) = base {
                let best = if head_mode == PrefillHead::Argmax {
                    let lp = self.snapshot_logprobs(b);
                    best_id(lp)
                } else {
                    0
                };
                return (b.clone(), best);
            }
            let lp =
                (head_mode != PrefillHead::Argmax).then(|| (vec![f32::NEG_INFINITY; cfg.vocab_size], self.kept_gen));
            return (Snapshot(Arc::new(SnapInner::new(Arc::new(Segment::empty()), vec![0.0; cfg.hidden], lp))), 0);
        }
        for &t in tokens {
            assert!((t as usize) < cfg.vocab_size, "token {t} out of range");
        }
        self.rope.ensure(pos0 + tokens.len() + 1);
        let (arena, at, run) = self.place(base, tokens);
        let mut logprobs =
            if head_mode == PrefillHead::Logprobs { vec![f32::NEG_INFINITY; cfg.vocab_size] } else { Vec::new() };
        let mut hidden = vec![0f32; cfg.hidden];
        let nblocks = tokens.len().div_ceil(PREFILL_BLOCK);
        for b in 0..nblocks {
            let t0 = b * PREFILL_BLOCK;
            let t1 = (t0 + PREFILL_BLOCK).min(tokens.len());
            let m = t1 - t0;
            self.plan.clear();
            self.plan.m = m;
            self.chain_runs(base);
            let sb = to_u32(self.plan.blocks.len());
            // (the claimed positions at.. of the arena are this prefill's own)
            self.plan.blocks.push(arena.kv_ref());
            if t0 > 0 {
                self.plan.shared.push(KeyRun { block: sb, start: to_u32(at), count: to_u32(t0) });
            }
            for r in 0..m {
                self.plan.pos.push(pos0 + t0 + r);
                self.plan.dst.push((sb, to_u32(at + t0 + r)));
                self.plan.extra.push(KeyRun { block: sb, start: to_u32(at + t0), count: to_u32(r + 1) });
                self.plan.extra_idx.push(self.plan.extra.len());
            }
            let last = b + 1 == nblocks;
            if last {
                self.plan.head_rows.push(m - 1);
                self.plan.skip_head = head_mode == PrefillHead::Skip;
                self.plan.argmax_only = head_mode == PrefillHead::Argmax;
            }
            self.scratch.embed(&self.w, &tokens[t0..t1]);
            if let Some((at, e)) = inject {
                let d = cfg.hidden;
                for r in 0..m {
                    let t = t0 + r;
                    if t >= at && (t - at) * d < e.len() {
                        self.scratch.set_embedding(r, &e[(t - at) * d..(t - at + 1) * d]);
                    }
                }
            }
            let head =
                head_of(self.kept.as_deref(), self.kept_head.as_ref(), &self.w.embed, self.valid, self.full_head);
            forward::run(
                &self.w,
                self.mode,
                self.be,
                self.threads,
                &mut self.scratch,
                &self.rope,
                &self.plan,
                &head,
                &mut logprobs,
                cfg.vocab_size,
                if last { Some(&mut hidden) } else { None },
            );
        }
        let argmax = if head_mode == PrefillHead::Argmax { self.scratch.head_argmax(0) } else { 0 };
        let lp = (head_mode == PrefillHead::Logprobs).then_some((logprobs, self.kept_gen));
        (Snapshot(Arc::new(SnapInner::new(Arc::new(run), hidden, lp))), argmax)
    }

    /// Teacher-forced scoring (`rank`, bits-per-byte): runs `tokens` after `base` exactly like
    /// [`LanguageModel::prefill`] and also returns `lp[i] = log P(tokens[i] | base +
    /// tokens[..i])` under the current kept set (`lp[0]` comes from the base's log-probs; NaN
    /// without a base). The head runs for every position, so this costs a head matmul per
    /// token on top of the prefill.
    pub fn score(&mut self, tokens: &[u32], base: Option<&Snapshot>) -> (Snapshot, Vec<f32>) {
        let cfg = self.w.cfg.clone();
        let mut lp = vec![f32::NAN; tokens.len()];
        if let (Some(b), Some(&t0)) = (base, tokens.first()) {
            lp[0] = self.snapshot_logprobs(b)[t0 as usize];
        }
        if tokens.is_empty() {
            return (self.do_prefill(tokens, base, true), lp);
        }
        for &t in tokens {
            assert!((t as usize) < cfg.vocab_size, "token {t} out of range");
        }
        let pos0 = base.map_or(0, Snapshot::len);
        self.rope.ensure(pos0 + tokens.len() + 1);
        let (arena, at, run) = self.place(base, tokens);
        let mut hidden = vec![0f32; PREFILL_BLOCK * cfg.hidden];
        let nblocks = tokens.len().div_ceil(PREFILL_BLOCK);
        let mut last_hidden = vec![0f32; cfg.hidden];
        for b in 0..nblocks {
            let t0 = b * PREFILL_BLOCK;
            let t1 = (t0 + PREFILL_BLOCK).min(tokens.len());
            let m = t1 - t0;
            self.plan.clear();
            self.plan.m = m;
            self.chain_runs(base);
            let sb = to_u32(self.plan.blocks.len());
            self.plan.blocks.push(arena.kv_ref());
            if t0 > 0 {
                self.plan.shared.push(KeyRun { block: sb, start: to_u32(at), count: to_u32(t0) });
            }
            for r in 0..m {
                self.plan.pos.push(pos0 + t0 + r);
                self.plan.dst.push((sb, to_u32(at + t0 + r)));
                self.plan.extra.push(KeyRun { block: sb, start: to_u32(at + t0), count: to_u32(r + 1) });
                self.plan.extra_idx.push(self.plan.extra.len());
                self.plan.head_rows.push(r);
                // the last token has no target: score a dummy id, its row is recomputed below
                self.plan.targets.push(tokens.get(t0 + r + 1).copied().unwrap_or(0));
            }
            self.scratch.embed(&self.w, &tokens[t0..t1]);
            let head =
                head_of(self.kept.as_deref(), self.kept_head.as_ref(), &self.w.embed, self.valid, self.full_head);
            let mut out = vec![0f32; m];
            forward::run(
                &self.w,
                self.mode,
                self.be,
                self.threads,
                &mut self.scratch,
                &self.rope,
                &self.plan,
                &head,
                &mut out,
                1,
                Some(&mut hidden[..m * cfg.hidden]),
            );
            for r in 0..m {
                if t0 + r + 1 < tokens.len() {
                    lp[t0 + r + 1] = out[r];
                }
            }
            if b + 1 == nblocks {
                last_hidden.copy_from_slice(&hidden[(m - 1) * cfg.hidden..m * cfg.hidden]);
            }
        }
        let logprobs = self.head_logprobs(&last_hidden);
        let snap = Snapshot(Arc::new(SnapInner::new(Arc::new(run), last_hidden, Some((logprobs, self.kept_gen)))));
        (snap, lp)
    }

    /// A decode step that returns only the top-`k` `(id, log-prob)` of each row (sorted, best
    /// first), skipping the full-vocabulary rows (the fused top-k option of the head; the
    /// trait's [`LanguageModel::step`] output buffer is left stale for this step).
    pub fn step_topk(&mut self, parents: &[usize], tokens: &[u32], k: usize) -> Vec<Vec<(u32, f32)>> {
        self.skip_scatter = true;
        self.do_step(parents, tokens);
        self.skip_scatter = false;
        let head = head_of(self.kept.as_deref(), self.kept_head.as_ref(), &self.w.embed, self.valid, self.full_head);
        let n = head.n;
        (0..tokens.len())
            .map(|i| {
                let (row, lse) = self.scratch.head_logits(i, n);
                lmk_kernels::ops::topk(row, k)
                    .into_iter()
                    .map(|(c, v)| (head.ids.map_or(c, |ids| ids[c as usize]), v - lse))
                    .collect()
            })
            .collect()
    }

    fn do_step(&mut self, parents: &[usize], tokens: &[u32]) {
        let cfg = self.w.cfg.clone();
        let r = tokens.len();
        assert_eq!(parents.len(), r, "parents and tokens differ in length");
        assert!(r >= 1 && r <= self.cap, "rows {r} out of 1..={}", self.cap);
        let base = self.session.base.clone().expect("step() before begin()");
        let t = self.session.nsteps;
        for (&p, &tok) in parents.iter().zip(tokens) {
            assert!(p < self.session.rows, "parent {p} >= previous rows {}", self.session.rows);
            assert!((tok as usize) < cfg.vocab_size, "token {tok} out of range");
        }
        // ancestry
        if self.session.anc.len() <= t {
            self.session.anc.push(Vec::new());
        }
        let mut anc_t = std::mem::take(&mut self.session.anc[t]);
        anc_t.resize_with(r, Vec::new);
        for (i, &p) in parents.iter().enumerate() {
            let a = &mut anc_t[i];
            a.clear();
            if t > 0 {
                a.extend_from_slice(&self.session.anc[t - 1][p]);
            }
            a.push((to_u32(t), to_u32(i)));
        }
        self.session.anc[t] = anc_t;
        if self.session.steps.len() <= t {
            self.session.steps.push(KvBlock::default());
        }
        self.session.steps[t].reset(cfg.layers, cfg.kv_heads, cfg.head_dim, r);
        let pos = base.len() + t;
        self.rope.ensure(pos + 1);
        // plan: chain blocks, then step blocks 0..=t
        self.plan.clear();
        self.plan.m = r;
        self.chain_runs(Some(&base));
        let step0 = to_u32(self.plan.blocks.len());
        for s in 0..t {
            self.plan.blocks.push(KvRef::of(&self.session.steps[s]));
        }
        self.plan.blocks.push(KvRef::of_mut(&mut self.session.steps[t]));
        for i in 0..r {
            self.plan.pos.push(pos);
            self.plan.dst.push((step0 + to_u32(t), to_u32(i)));
            for &(s, row) in &self.session.anc[t][i] {
                self.plan.extra.push(KeyRun { block: step0 + s, start: row, count: 1 });
            }
            self.plan.extra_idx.push(self.plan.extra.len());
            self.plan.head_rows.push(i);
        }
        self.plan.skip_scatter = self.skip_scatter;
        self.scratch.embed(&self.w, tokens);
        let head = head_of(self.kept.as_deref(), self.kept_head.as_ref(), &self.w.embed, self.valid, self.full_head);
        let vocab = cfg.vocab_size;
        // (the output rows grow on demand: most steps use far fewer rows than the capacity;
        // ids the kept head does not write stay -inf)
        if !self.skip_scatter && self.out.len() < r * vocab {
            self.out.resize(r * vocab, f32::NEG_INFINITY);
        }
        forward::run(
            &self.w,
            self.mode,
            self.be,
            self.threads,
            &mut self.scratch,
            &self.rope,
            &self.plan,
            &head,
            &mut self.out,
            vocab,
            None,
        );
        self.session.nsteps = t + 1;
        self.session.rows = r;
        self.out_rows = r;
    }

    // [`LanguageModel::step_multi`]: writes row `i`'s log-probs to output row `i`; returns the
    // kept rows' snapshots and the score rows' log-probs. Every token is a forward row with the
    // keys a prefill of its row would give it, in the same order (the chain's, then its row's
    // own), so the arithmetic per row is a prefill's: bit-identical results.
    fn do_multi(&mut self, rows: &[MultiRow<'_, Snapshot>]) -> (Vec<Option<Snapshot>>, Vec<Vec<f32>>) {
        let cfg = self.w.cfg.clone();
        let (vocab, d) = (cfg.vocab_size, cfg.hidden);
        for r in rows {
            assert!(!r.tokens.is_empty(), "step_multi: a row without tokens");
            for &t in r.tokens {
                assert!((t as usize) < vocab, "token {t} out of range");
            }
        }
        let nrows = rows.len();
        // (output rows grow on demand, as for decode steps; ids the kept head does not write
        // stay -inf)
        if self.out.len() < nrows * vocab {
            self.out.resize(nrows * vocab, f32::NEG_INFINITY);
        }
        // where each row writes its KV: a row that keeps it claims arena positions exactly as a
        // prefill on its base would (in row order: two rows on one base get what two prefills
        // get); the others write a scratch block and leave their bases' arenas alone
        let scratch_len: usize = rows.iter().filter(|r| !r.keep).map(|r| r.tokens.len()).sum();
        self.multi_kv.reset(cfg.layers, cfg.kv_heads, cfg.head_dim, scratch_len);
        let mut dest: Vec<(Option<Arc<KvArena>>, usize)> = Vec::with_capacity(nrows);
        let mut runs: Vec<Option<Segment>> = Vec::with_capacity(nrows);
        let mut off = 0;
        for r in rows {
            if r.keep {
                let (arena, at, run) = self.place(Some(r.base), r.tokens);
                dest.push((Some(arena), at));
                runs.push(Some(run));
            } else {
                dest.push((None, off));
                runs.push(None);
                off += r.tokens.len();
            }
        }
        let chains: Vec<Vec<&Segment>> = rows.iter().map(|r| r.base.chain()).collect();
        let max_pos = rows.iter().map(|r| r.base.len() + r.tokens.len()).max().unwrap_or(0);
        self.rope.ensure(max_pos + 1);
        let mut scores: Vec<Vec<f32>> =
            rows.iter().map(|r| if r.score { vec![f32::NAN; r.tokens.len()] } else { Vec::new() }).collect();
        let mut hidden: Vec<Vec<f32>> = vec![Vec::new(); nrows];
        // passes of up to `m_cap` forward rows; a row may span passes (its later tokens attend
        // to the KV its earlier ones wrote, as in a prefill's blocks)
        let cap = self.scratch.m_cap;
        let (mut ri, mut j) = (0, 0);
        let mut items: Vec<(usize, usize, usize)> = Vec::new();
        let mut toks: Vec<u32> = Vec::new();
        // (row, token) of each head row of a pass
        let mut heads: Vec<(usize, usize)> = Vec::new();
        let mut arenas: Vec<(*const KvArena, u32)> = Vec::new();
        let mut rest: Vec<KeyRun> = Vec::new();
        while ri < nrows {
            items.clear();
            let mut m = 0;
            while ri < nrows && m < cap {
                let n = rows[ri].tokens.len();
                let take = (n - j).min(cap - m);
                items.push((ri, j, j + take));
                m += take;
                j += take;
                if j == n {
                    ri += 1;
                    j = 0;
                }
            }
            self.plan.clear();
            self.plan.m = m;
            arenas.clear();
            // the keys every row of the pass sees first (one run for all rows): the longest
            // common prefix of their chains
            let pass: Vec<&[&Segment]> = items.iter().map(|&(r, _, _)| chains[r].as_slice()).collect();
            let (full, part) = common_prefix(&pass);
            for (k, s) in pass[0].iter().take(full + usize::from(part > 0)).enumerate() {
                let b = block_of(&mut self.plan, &mut arenas, &s.arena);
                let count = if k == full { part } else { s.len };
                self.plan.shared.push(KeyRun { block: b, start: to_u32(s.start), count: to_u32(count) });
            }
            let scratch_block = to_u32(self.plan.blocks.len());
            if scratch_len > 0 {
                self.plan.blocks.push(KvRef::of_mut(&mut self.multi_kv));
            }
            toks.clear();
            heads.clear();
            for &(r, j0, j1) in &items {
                let row = &rows[r];
                let (db, at) = match &dest[r] {
                    (Some(a), at) => (block_of(&mut self.plan, &mut arenas, a), *at),
                    (None, at) => (scratch_block, *at),
                };
                // the rest of the base's chain, then the row's own tokens up to this one
                rest.clear();
                for (k, s) in chains[r].iter().enumerate().skip(full) {
                    let skip = if k == full { part } else { 0 };
                    if s.len > skip {
                        let b = block_of(&mut self.plan, &mut arenas, &s.arena);
                        rest.push(KeyRun { block: b, start: to_u32(s.start + skip), count: to_u32(s.len - skip) });
                    }
                }
                for jj in j0..j1 {
                    let fr = self.plan.pos.len();
                    self.plan.pos.push(row.base.len() + jj);
                    self.plan.dst.push((db, to_u32(at + jj)));
                    self.plan.extra.extend_from_slice(&rest);
                    self.plan.extra.push(KeyRun { block: db, start: to_u32(at), count: to_u32(jj + 1) });
                    self.plan.extra_idx.push(self.plan.extra.len());
                    toks.push(row.tokens[jj]);
                    let last = jj + 1 == row.tokens.len();
                    if row.score || last {
                        if last {
                            self.plan.scatter.push((to_u32(heads.len()), to_u32(r)));
                        }
                        self.plan.head_rows.push(fr);
                        heads.push((r, jj));
                    }
                }
            }
            // (a pass without a row's last token writes no full rows)
            self.plan.skip_scatter = self.plan.scatter.is_empty();
            let mh = heads.len();
            if self.multi_hidden.len() < mh * d {
                self.multi_hidden.resize(mh * d, 0.0);
            }
            self.scratch.embed(&self.w, &toks);
            let head =
                head_of(self.kept.as_deref(), self.kept_head.as_ref(), &self.w.embed, self.valid, self.full_head);
            forward::run(
                &self.w,
                self.mode,
                self.be,
                self.threads,
                &mut self.scratch,
                &self.rope,
                &self.plan,
                &head,
                &mut self.out,
                vocab,
                Some(&mut self.multi_hidden[..mh * d]),
            );
            for (h, &(r, jj)) in heads.iter().enumerate() {
                let row = &rows[r];
                if row.score && jj + 1 < row.tokens.len() {
                    // (the target-mode arithmetic of `forward::run`: logit - normaliser)
                    let t = row.tokens[jj + 1];
                    let col = match head.ids {
                        None => ((t as usize) < head.n).then_some(t as usize),
                        Some(ids) => ids.binary_search(&t).ok(),
                    };
                    let (lg, lse) = self.scratch.head_logits(h, head.n);
                    scores[r][jj + 1] = col.map_or(f32::NEG_INFINITY, |c| lg[c] - lse);
                }
                if row.keep && jj + 1 == row.tokens.len() {
                    hidden[r] = self.multi_hidden[h * d..(h + 1) * d].to_vec();
                }
            }
        }
        // (the kept rows' log-probs are computed when first asked, like a `prefill_kv`
        // snapshot's: callers read them from the output rows)
        let snaps = runs
            .into_iter()
            .zip(hidden)
            .map(|(run, h)| run.map(|run| Snapshot(Arc::new(SnapInner::new(Arc::new(run), h, None)))))
            .collect();
        (snaps, scores)
    }

    fn do_set_kept(&mut self, kept: Option<&[u32]>) {
        let new: Option<Vec<u32>> = kept.map(|k| {
            let mut v: Vec<u32> = k.iter().copied().filter(|&i| (i as usize) < self.w.cfg.vocab_size).collect();
            v.sort_unstable();
            v.dedup();
            v
        });
        if new == self.kept && (new.is_some() == self.kept_head.is_some()) {
            return;
        }
        self.kept_head = match &new {
            Some(ids) if !ids.is_empty() => Some(self.w.embed.select_rows(ids)),
            _ => None,
        };
        self.kept = new.filter(|v| !v.is_empty());
        if self.full_head {
            self.gen_saved = self.gen_next;
        } else {
            self.kept_gen = self.gen_next;
        }
        self.gen_next += 1;
        self.out.fill(f32::NEG_INFINITY);
    }
}

// The KV runs all `chains` start with: their first `full` runs are the same, and so are the
// first `part` positions of run `full` (same arena and start, different lengths; 0: none).
fn common_prefix(chains: &[&[&Segment]]) -> (usize, usize) {
    let Some((first, others)) = chains.split_first() else { return (0, 0) };
    for (k, s0) in first.iter().enumerate() {
        let mut len = s0.len;
        for c in others {
            let Some(s) = c.get(k) else { return (k, 0) };
            if !Arc::ptr_eq(&s.arena, &s0.arena) || s.start != s0.start {
                return (k, 0);
            }
            len = len.min(s.len);
        }
        if others.iter().any(|c| c[k].len != s0.len) {
            return (k, len);
        }
    }
    (first.len(), 0)
}

#[inline]
fn to_u32(v: usize) -> u32 {
    u32::try_from(v).expect("index fits in u32")
}

fn best_id(lp: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in lp.iter().enumerate() {
        if v > lp[best] {
            best = i;
        }
    }
    to_u32(best)
}

// The plan's block of `arena` (added on first use).
fn block_of(plan: &mut Plan, arenas: &mut Vec<(*const KvArena, u32)>, arena: &Arc<KvArena>) -> u32 {
    let p = Arc::as_ptr(arena);
    if let Some(&(_, b)) = arenas.iter().find(|e| e.0 == p) {
        return b;
    }
    let b = to_u32(plan.blocks.len());
    plan.blocks.push(arena.kv_ref());
    arenas.push((p, b));
    b
}

// The head: the kept rows' copy, or the first `valid` rows of the tied table; with `full`
// (dictation, [`Qwen3Model::set_full_head`]) the whole table, whatever the kept set.
fn head_of<'a>(
    kept: Option<&'a [u32]>,
    kept_head: Option<&'a PackedQ8>,
    embed: &'a PackedQ8,
    valid: u32,
    full: bool,
) -> Head<'a> {
    match (kept, kept_head) {
        _ if full => Head { w: embed, n: embed.n(), ids: None },
        (Some(ids), Some(hw)) => Head { w: hw, n: ids.len(), ids: Some(ids) },
        _ => Head { w: embed, n: valid as usize, ids: None },
    }
}

impl LanguageModel for Qwen3Model {
    type Snapshot = Snapshot;

    fn vocab_size(&self) -> usize {
        self.w.cfg.vocab_size
    }

    fn prefill(&mut self, tokens: &[u32], base: Option<&Snapshot>) -> Snapshot {
        self.do_prefill(tokens, base, true)
    }

    // Skips the head (one int8 matmul over the kept vocabulary, ~10% of a 1-token prefill):
    // the snapshot computes its log-probs on the first [`LanguageModel::snapshot_logprobs`]
    // (under the kept set current then; bit-identical to [`LanguageModel::prefill`]'s).
    fn prefill_kv(&mut self, tokens: &[u32], base: Option<&Snapshot>) -> Snapshot {
        self.do_prefill(tokens, base, false)
    }

    fn snapshot_logprobs<'a>(&'a self, s: &'a Snapshot) -> &'a [f32] {
        &s.0.logprobs.get_or_init(|| (self.head_logprobs(&s.0.hidden), self.kept_gen)).0
    }

    fn begin(&mut self, s: &Snapshot) {
        self.session.base = Some(s.clone());
        self.session.nsteps = 0;
        self.session.rows = 1;
        self.out_rows = 0;
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        self.do_step(parents, tokens);
        &self.out[..self.out_rows * self.w.cfg.vocab_size]
    }

    fn capacity(&self) -> usize {
        self.cap
    }

    fn set_kept(&mut self, kept: Option<&[u32]>) {
        self.do_set_kept(kept);
    }

    // [`Qwen3Model::score`]: one pass over every position.
    fn score(&mut self, tokens: &[u32], base: Option<&Snapshot>) -> (Snapshot, Vec<f32>) {
        Qwen3Model::score(self, tokens, base)
    }

    fn score_calls(&self, n: usize) -> usize {
        usize::from(n > 0)
    }

    // One forward pass (more only past `max(capacity, PREFILL_BLOCK)` tokens in all); the
    // output rows are the step buffer's (valid until the next call). Kept rows' snapshots
    // compute their log-probs when first asked (like [`LanguageModel::prefill_kv`]'s).
    fn step_multi<'a>(&'a mut self, rows: &[MultiRow<'_, Snapshot>]) -> Multi<'a, Snapshot> {
        let (snaps, scores) = self.do_multi(rows);
        let n = rows.len() * self.w.cfg.vocab_size;
        Multi {
            logprobs: Cow::Borrowed(&self.out[..n]),
            other_logps: vec![f32::NEG_INFINITY; rows.len()],
            snaps,
            scores,
        }
    }
}

/// FNV-1a 64 digest of log-probability bits for cross-architecture parity verification across
/// x86_64 and aarch64 backends.
pub fn logprobs_digest(lp: &[f32]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for v in lp {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
    }
    h
}

/// Union of kept-token bitmaps (`keep/<name>.bin`: bit `i`, LSB first, = id `i`) as sorted ids
/// below `vocab`.
pub fn kept_ids(bitmaps: &[&[u8]], vocab: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for id in 0..vocab {
        let (byte, bit) = (id / 8, id % 8);
        if bitmaps.iter().any(|b| b.get(byte).is_some_and(|&x| x >> bit & 1 == 1)) {
            out.push(to_u32(id));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(parent: Option<&Snapshot>, tokens: &[u32], vocab: usize) -> Snapshot {
        let pos0 = parent.map_or(0, Snapshot::len);
        let arena = Arc::new(KvArena::new(2, 1, 8, tokens.len()));
        assert!(arena.claim(0, tokens.len()));
        Snapshot(Arc::new(SnapInner {
            tip: Arc::new(Segment {
                parent: parent.map(|p| p.0.tip.clone()),
                arena,
                start: 0,
                len: tokens.len(),
                pos0,
                tokens: tokens.to_vec(),
            }),
            logprobs: OnceLock::from((vec![0.0; vocab], 0)),
            hidden: vec![0.0; 4],
        }))
    }

    /// A chain keeps its ancestors' KV segments but not their log-prob rows (one 600 KB row
    /// per word typed would otherwise stay alive for the whole text).
    #[test]
    fn ancestors_hold_only_kv() {
        let a = snap(None, &[1, 2], 1000);
        let b = snap(Some(&a), &[3], 1000);
        let c = snap(Some(&b), &[4, 5], 1000);
        let (wa, wb) = (Arc::downgrade(&a.0), Arc::downgrade(&b.0));
        let seg_a = Arc::downgrade(&a.0.tip);
        drop((a, b));
        assert!(wa.upgrade().is_none() && wb.upgrade().is_none(), "ancestor snapshots (log-probs) freed");
        assert!(seg_a.upgrade().is_some(), "their KV segments live on in the chain");
        assert_eq!((c.len(), c.segments(), c.tokens()), (5, 3, vec![1, 2, 3, 4, 5]));
        assert_eq!(c.kv_bytes(), 5 * 2 * 2 * 8 * 2);
        drop(c);
        assert!(seg_a.upgrade().is_none());
    }
}

//! One batched forward pass of `m` rows (prefill block or beam decode step) through all
//! layers, run by a worker team (`team::run`) as a fixed sequence of phases separated by
//! barriers:
//!
//! ```text
//! per layer:  norm+quant (rows) | qkv matmul + q/k norm + RoPE + KV write (heads)
//!             | attention + quant (kv heads x row chunks) | o matmul + residual (32-col chunks)
//!             | norm+quant (rows) | gate_up matmul + SwiGLU + quant (group blocks)
//!             | down matmul + residual (32-col chunks)
//! head:       norm+quant (rows) | int8 head over kept rows + partial softmax | scatter log-probs
//! ```
//!
//! Activations are quantised per (row, group) where they are produced, so no phase needs a
//! whole-row reduction except the RMSNorms. A matrix with a residual part (`W_hi + W_lo`, see
//! `weights.rs`) runs both int4 matmuls over the same activations and panels and adds the
//! second result elementwise (fixed order: `y = hi + lo`, before any residual-stream add). All buffers are pre-sized; the step loop does not
//! allocate (attention scratch grows per thread only when the context grows).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use lmk_kernels::ops;
use lmk_kernels::{ActsView, Backend, PackedQ8, QuantActs, matmul_panels, matmul_q8_panels, quantize_group};
use lmk_num::{LossyFrom, SaturatingFrom};

use crate::kv::{KvRef, f16_bits};
use crate::team;
use crate::weights::{BodyMatrix, Weights, q8_gu_block};

// Panels (8 output columns each) per task of the hidden-sized matmuls (o, down).
const COL_PANELS: usize = 4;
// Panels per task of the head.
const HEAD_PANELS: usize = 32;
/// Phase-fusion thresholds (rows per pass) controlling parallel vs fused execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Maximum batch rows for which RMSNorm fuses onto the finishing thread.
    pub norm_fuse_rows: usize,
    /// Maximum batch rows for which attention fuses into the QKV task phase.
    pub attn_fuse_rows: usize,
    /// Target attention row-chunk tasks per worker thread when attention runs separately.
    pub attn_split: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self { norm_fuse_rows: 2, attn_fuse_rows: 0, attn_split: 2 }
    }
}

// Raw shared pointer (tasks write disjoint regions; phases are separated by barriers).
#[derive(Clone, Copy, Debug)]
pub(crate) struct P<T>(pub *mut T);
// SAFETY: see the type docs.
unsafe impl<T> Send for P<T> {}
// SAFETY: see the type docs.
unsafe impl<T> Sync for P<T> {}
impl<T> P<T> {
    #[inline]
    pub(crate) fn at(self, i: usize) -> *mut T {
        self.0.wrapping_add(i)
    }
    #[inline]
    pub(crate) unsafe fn slice<'a>(self, start: usize, len: usize) -> &'a mut [T] {
        // SAFETY: the caller owns the region for the duration of the borrow.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

// A run of `count` consecutive key positions of one KV block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KeyRun {
    pub block: u32,
    pub start: u32,
    pub count: u32,
}

// Where each row writes its K/V and which keys it attends to.
#[derive(Debug, Default)]
pub(crate) struct Plan {
    pub m: usize,
    /// absolute position per row
    pub pos: Vec<usize>,
    /// KV blocks referenced (index = `KeyRun::block`)
    pub blocks: Vec<KvRef>,
    /// (block, position) each row writes
    pub dst: Vec<(u32, u32)>,
    /// keys every row sees, in position order
    pub shared: Vec<KeyRun>,
    /// keys of row r after the shared ones: `extra[extra_idx[r]..extra_idx[r+1]]`
    pub extra: Vec<KeyRun>,
    pub extra_idx: Vec<usize>,
    /// rows that need log-probs (the head), in output order
    pub head_rows: Vec<usize>,
    /// if non-empty: one target id per head row; the pass then writes only
    /// `out[i] = log P(targets[i])` (`-inf` if not kept) instead of full rows
    pub targets: Vec<u32>,
    /// leave the full rows unwritten (the caller reads [`Scratch::head_logits`] instead)
    pub skip_scatter: bool,
    /// if non-empty: the full rows written, as (head row, output row) pairs (the other head
    /// rows only leave their logits and normaliser in the scratch); empty: head row `i` to
    /// output row `i`, every head row
    pub scatter: Vec<(u32, u32)>,
    /// stop after the final norm (only `hidden_out` is written; see [`head_logprobs`])
    pub skip_head: bool,
    /// run the head GEMV and compute raw-logit argmax per head row only (skips softmax `exp`,
    /// log-normaliser, scatter, and vocab-sized output buffer; results in [`Scratch::head_argmax`])
    pub argmax_only: bool,
    pub tune: Tuning,
}

impl Plan {
    pub(crate) fn clear(&mut self) {
        self.m = 0;
        self.pos.clear();
        self.blocks.clear();
        self.dst.clear();
        self.shared.clear();
        self.extra.clear();
        self.extra_idx.clear();
        self.extra_idx.push(0);
        self.head_rows.clear();
        self.targets.clear();
        self.skip_scatter = false;
        self.scatter.clear();
        self.skip_head = false;
        self.argmax_only = false;
    }

    fn shared_len(&self) -> usize {
        self.shared.iter().map(|r| r.count as usize).sum()
    }

    pub(crate) fn row_len(&self, r: usize) -> usize {
        self.extra[self.extra_idx[r]..self.extra_idx[r + 1]].iter().map(|k| k.count as usize).sum()
    }
}

// The output head: packed rows and their vocabulary ids.
#[derive(Debug)]
pub(crate) struct Head<'a> {
    pub w: &'a PackedQ8,
    /// rows of `w` to use (`<= w.n()`)
    pub n: usize,
    /// vocabulary id of head row i (`None`: identity)
    pub ids: Option<&'a [u32]>,
}

// Per-thread attention scratch.
#[derive(Debug, Default)]
struct ThreadScratch {
    attn: crate::attn::AttnScratch,
    xbuf: Vec<f32>,
}

// Per-thread scratch slots (slot `i` is only touched by team thread `i`).
#[derive(Debug, Default)]
pub(crate) struct ThreadSlots(Vec<UnsafeCell<ThreadScratch>>);

// SAFETY: see the type docs.
unsafe impl Sync for ThreadSlots {}

impl ThreadSlots {
    fn ensure(&mut self, n: usize) {
        while self.0.len() < n {
            self.0.push(UnsafeCell::new(ThreadScratch::default()));
        }
    }

    // # Safety
    // Only team thread `id` may call this with `id`, and not re-entrantly.
    unsafe fn get(&self, id: usize) -> *mut ThreadScratch {
        self.0[id].get()
    }
}

// Reusable buffers for up to `m_cap` rows.
#[derive(Debug)]
pub(crate) struct Scratch {
    pub m_cap: usize,
    h: Vec<f32>,
    qkv: Vec<f32>,
    gu: Vec<f32>,
    tmp: Vec<f32>,
    // output of the residual (`.lo`) matmuls (empty if the model has none)
    lo: Vec<f32>,
    // float attention / SwiGLU outputs for per-row int8 body layers (empty if the model has none)
    att_f: Vec<f32>,
    mlp_f: Vec<f32>,
    a_hidden: QuantActs,
    a_att: QuantActs,
    a_mlp: QuantActs,
    a_hidden_q8: QuantActs,
    a_att_q8: QuantActs,
    a_mlp_q8: QuantActs,
    a_head: QuantActs,
    // float copies of the matmul inputs ([`Mode::F32`] only)
    f_hidden: Vec<f32>,
    f_att: Vec<f32>,
    f_mlp: Vec<f32>,
    f_hidden_q8: Vec<f32>,
    f_att_q8: Vec<f32>,
    f_mlp_q8: Vec<f32>,
    f_head: Vec<f32>,
    logits: Vec<f32>,
    head_cols: usize,
    head_rows: usize,
    part: Vec<(f32, f32)>,
    lse: Vec<f32>,
    argmax_part: Vec<(f32, usize)>,
    argmax_out: Vec<u32>,
    done: Vec<AtomicUsize>,
    // per layer: finished attention / gate_up tasks (fused per-row quantisation for q8 body)
    att_done: Vec<AtomicUsize>,
    mlp_done: Vec<AtomicUsize>,
    // per (layer, KV head): finished q/k/v head tasks (fused attention)
    gdone: Vec<AtomicUsize>,
    // finished head tasks (the last one computes the log-normalisers)
    hdone: AtomicUsize,
    threads: ThreadSlots,
}

impl Scratch {
    pub(crate) fn new(w: &Weights, m_cap: usize) -> Self {
        let c = &w.cfg;
        let has_q8 = w.has_q8_body();
        let has_q4 = w.has_q4_body();
        let mut s = Self {
            m_cap,
            h: vec![0.0; m_cap * c.hidden],
            qkv: vec![0.0; m_cap * c.qkv_dim()],
            gu: vec![0.0; m_cap * 2 * c.intermediate],
            tmp: vec![0.0; m_cap * c.hidden],
            lo: if w.has_residual() {
                vec![0.0; m_cap * c.qkv_dim().max(2 * c.intermediate).max(c.hidden)]
            } else {
                Vec::new()
            },
            att_f: if has_q8 { vec![0.0; m_cap * c.q_dim()] } else { Vec::new() },
            mlp_f: if has_q8 { vec![0.0; m_cap * c.intermediate] } else { Vec::new() },
            a_hidden: QuantActs::new(),
            a_att: QuantActs::new(),
            a_mlp: QuantActs::new(),
            a_hidden_q8: QuantActs::new(),
            a_att_q8: QuantActs::new(),
            a_mlp_q8: QuantActs::new(),
            a_head: QuantActs::new(),
            f_hidden: Vec::new(),
            f_att: Vec::new(),
            f_mlp: Vec::new(),
            f_hidden_q8: Vec::new(),
            f_att_q8: Vec::new(),
            f_mlp_q8: Vec::new(),
            f_head: Vec::new(),
            logits: Vec::new(),
            head_cols: 0,
            head_rows: 0,
            part: Vec::new(),
            argmax_part: Vec::new(),
            argmax_out: Vec::new(),
            done: (0..2 * w.layers.len()).map(|_| AtomicUsize::new(0)).collect(),
            att_done: if has_q8 { (0..w.layers.len()).map(|_| AtomicUsize::new(0)).collect() } else { Vec::new() },
            mlp_done: if has_q8 { (0..w.layers.len()).map(|_| AtomicUsize::new(0)).collect() } else { Vec::new() },
            gdone: (0..w.layers.len() * c.kv_heads).map(|_| AtomicUsize::new(0)).collect(),
            hdone: AtomicUsize::new(0),
            lse: vec![0.0; m_cap],
            threads: ThreadSlots::default(),
        };
        if has_q4 {
            s.a_hidden.prepare(m_cap, c.hidden, w.group);
            s.a_att.prepare(m_cap, c.q_dim(), w.group);
            s.a_mlp.prepare(m_cap, c.intermediate, w.group);
        }
        if has_q8 {
            s.a_hidden_q8.prepare(m_cap, c.hidden, c.hidden);
            s.a_att_q8.prepare(m_cap, c.q_dim(), c.q_dim());
            s.a_mlp_q8.prepare(m_cap, c.intermediate, c.intermediate);
        }
        s.a_head.prepare(m_cap, c.hidden, c.hidden);
        s
    }

    // Bytes held (activations + per-thread attention scratch).
    pub(crate) fn bytes(&self) -> usize {
        4 * (self.h.len()
            + self.qkv.len()
            + self.gu.len()
            + self.tmp.len()
            + self.lo.len()
            + self.att_f.len()
            + self.mlp_f.len()
            + self.logits.len())
    }

    // Head logits (kept-column order) and log-normaliser of head row `i` of the last pass.
    pub(crate) fn head_logits(&self, i: usize, n: usize) -> (&[f32], f32) {
        assert!(i < self.head_rows);
        (&self.logits[i * self.head_cols..i * self.head_cols + n], self.lse[i])
    }

    // Raw-logit argmax vocabulary id of head row `i` from the last [`Plan::argmax_only`] pass.
    pub(crate) fn head_argmax(&self, i: usize) -> u32 {
        assert!(i < self.head_rows);
        self.argmax_out[i]
    }

    // Replaces row `r`'s input embedding (after [`Scratch::embed`]).
    pub(crate) fn set_embedding(&mut self, r: usize, e: &[f32]) {
        let d = e.len();
        self.h[r * d..(r + 1) * d].copy_from_slice(e);
    }

    // The input embeddings of `tokens` into rows `0..m`.
    pub(crate) fn embed(&mut self, w: &Weights, tokens: &[u32]) {
        let d = w.cfg.hidden;
        for (r, &t) in tokens.iter().enumerate() {
            w.embed.dequantize_row(t as usize, &mut self.h[r * d..(r + 1) * d]);
        }
    }
}

/// Arithmetic of the matmuls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// int8 activations x int4 / int8 weights (the device path).
    Quant,
    /// Reference: float32 activations x the dequantised weights (f64 accumulation); slow.
    F32,
}

// Activation buffers as raw pointers (filled by tasks, read by the next phase's matmul).
#[derive(Clone, Copy, Debug)]
struct ActsMut {
    view: ActsView,
    q: P<i8>,
    scale: P<f32>,
    corr: P<i32>,
    // float copy `[m][k]` (only in [`Mode::F32`])
    f: Option<P<f32>>,
}

impl ActsMut {
    fn new(a: &mut QuantActs, m: usize, f: Option<&mut Vec<f32>>) -> Self {
        let (q, scale, corr) = a.raw_mut();
        let mut view = a.view();
        view.m = m;
        let f = f.map(|v| {
            v.resize(m * view.k, 0.0);
            P(v.as_mut_ptr())
        });
        Self { view, q: P(q), scale: P(scale), corr: P(corr), f }
    }

    // Quantises `x` into group `g` of row `r`.
    #[inline]
    unsafe fn put_group(&self, r: usize, g: usize, x: &[f32]) {
        let (k, group) = (self.view.k, self.view.group);
        let o = r * k + g * group;
        if let Some(f) = self.f {
            // SAFETY: the caller owns group (r, g).
            unsafe { f.slice(o, group).copy_from_slice(x) };
        }
        // SAFETY: the caller owns group (r, g).
        unsafe {
            let (s, c) = quantize_group(x, self.q.slice(o, group));
            let gi = r * (k / group) + g;
            *self.scale.at(gi) = s;
            *self.corr.at(gi) = c;
        }
    }

    // Quantises a whole row (`x.len() == k`).
    #[inline]
    unsafe fn put_row(&self, r: usize, x: &[f32]) {
        let group = self.view.group;
        for (g, xg) in x.chunks_exact(group).enumerate() {
            // SAFETY: forwarded.
            unsafe { self.put_group(r, g, xg) };
        }
    }
}

// int4 matmul over a panel range in the selected mode.
//
// # Safety
// As [`matmul_panels`].
#[inline]
unsafe fn mm4(
    mode: Mode,
    be: Backend,
    a: &ActsMut,
    w: &lmk_kernels::PackedQ4,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    ldo: usize,
) {
    match (mode, a.f) {
        (Mode::F32, Some(f)) => {
            let k = a.view.k;
            let mut row = vec![0f32; k];
            for n in panels.start * 8..(panels.end * 8).min(w.n()) {
                w.dequantize_row(n, &mut row);
                for m in 0..a.view.m {
                    // SAFETY: activation row m is complete; output (m, n) is task-owned.
                    unsafe {
                        let x = std::slice::from_raw_parts(f.at(m * k), k);
                        *out.add(m * ldo + n) = f32::saturating_from(
                            x.iter().zip(&row).map(|(&p, &q)| f64::from(p) * f64::from(q)).sum::<f64>(),
                        );
                    }
                }
            }
        }
        // SAFETY: forwarded.
        _ => unsafe { matmul_panels(be, &a.view, w, panels, out, ldo) },
    }
}

// `out = x·W_hiᵀ (+ x·W_loᵀ)` over a panel range: the residual part (if any) is computed into
// `lo_buf` (same layout as `out`) and added elementwise to the task's columns.
//
// # Safety
// As [`matmul_panels`]; `lo_buf` must have room for `out`'s layout when `lo` is `Some`.
#[inline]
unsafe fn mm4r(
    mode: Mode,
    be: Backend,
    a: &ActsMut,
    w: &lmk_kernels::PackedQ4,
    lo: Option<&lmk_kernels::PackedQ4>,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    lo_buf: *mut f32,
    ldo: usize,
) {
    // SAFETY: forwarded.
    unsafe { mm4(mode, be, a, w, panels.clone(), out, ldo) };
    if let Some(lo) = lo {
        // SAFETY: forwarded; lo_buf has out's layout.
        unsafe { mm4(mode, be, a, lo, panels.clone(), lo_buf, ldo) };
        for r in 0..a.view.m {
            for n in panels.start * 8..(panels.end * 8).min(w.n()) {
                // SAFETY: task-owned columns of row r in both buffers.
                unsafe { *out.add(r * ldo + n) += *lo_buf.add(r * ldo + n) };
            }
        }
    }
}

// int8 matmul over a panel range in the selected mode.
//
// # Safety
// As [`matmul_q8_panels`].
#[inline]
unsafe fn mm8(
    mode: Mode,
    be: Backend,
    a: &ActsMut,
    w: &PackedQ8,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    ldo: usize,
) {
    match (mode, a.f) {
        (Mode::F32, Some(f)) => {
            let k = a.view.k;
            let mut row = vec![0f32; k];
            for n in panels.start * 8..(panels.end * 8).min(w.n()) {
                w.dequantize_row(n, &mut row);
                for m in 0..a.view.m {
                    // SAFETY: as in mm4.
                    unsafe {
                        let x = std::slice::from_raw_parts(f.at(m * k), k);
                        *out.add(m * ldo + n) = f32::saturating_from(
                            x.iter().zip(&row).map(|(&p, &q)| f64::from(p) * f64::from(q)).sum::<f64>(),
                        );
                    }
                }
            }
        }
        // SAFETY: forwarded.
        _ => unsafe { matmul_q8_panels(be, &a.view, w, panels, out, ldo) },
    }
}

// Body matrix matmul over a panel range (int4 with optional residual, or per-row int8).
//
// # Safety
// As [`mm4r`] and [`mm8`].
#[inline]
unsafe fn mm_body(
    mode: Mode,
    be: Backend,
    a_q4: &ActsMut,
    a_q8: &ActsMut,
    w: &BodyMatrix,
    lo: Option<&lmk_kernels::PackedQ4>,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    lo_buf: *mut f32,
    ldo: usize,
) {
    match w {
        // SAFETY: forwarded.
        BodyMatrix::Q4(m) => unsafe { mm4r(mode, be, a_q4, m, lo, panels, out, lo_buf, ldo) },
        // SAFETY: forwarded.
        BodyMatrix::Q8(m) => unsafe { mm8(mode, be, a_q8, m, panels, out, ldo) },
    }
}

// A head task's softmax partial over its logits: `(max, Σ exp(v - max))`.
#[inline]
fn head_partial(row: &[f32]) -> (f32, f32) {
    let mx = ops::max(row);
    let se = if mx == f32::NEG_INFINITY { 0.0 } else { crate::attn::exp_sum(row, mx) };
    (mx, se)
}

// The log-normaliser from the `tasks` partials `part(t)` (in task order).
#[inline]
fn head_lse(tasks: usize, part: impl Fn(usize) -> (f32, f32)) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for t in 0..tasks {
        mx = mx.max(part(t).0);
    }
    let mut se = 0f32;
    for t in 0..tasks {
        let (pm, ps) = part(t);
        if ps > 0.0 {
            se += ps * ops::exp(pm - mx);
        }
    }
    mx + se.ln()
}

// The log-probs of one final-normed hidden state under `head` into `out` (only kept ids are
// written), bit-identical to a head row of [`run`]: the same activation quantisation, panel
// kernels, per-task partials and normaliser. For snapshots whose head was skipped
// ([`Plan::skip_head`]) and for re-heading a snapshot under another kept set.
pub(crate) fn head_logprobs(mode: Mode, be: Backend, threads: usize, head: &Head, hidden: &[f32], out: &mut [f32]) {
    let d = hidden.len();
    let mut qa = QuantActs::new();
    qa.prepare(1, d, d);
    let mut f = Vec::new();
    let acts = ActsMut::new(&mut qa, 1, (mode == Mode::F32).then_some(&mut f));
    // SAFETY: row 0 of a 1-row buffer, written before any read.
    unsafe { acts.put_row(0, hidden) };
    let head_panels = head.n.div_ceil(lmk_kernels::NR);
    let tasks = head_panels.div_ceil(HEAD_PANELS);
    let ncols = head_panels * lmk_kernels::NR;
    let mut logits = vec![0f32; ncols];
    let mut part = vec![(0f32, 0f32); tasks];
    let (lp, pp) = (P(logits.as_mut_ptr()), P(part.as_mut_ptr()));
    team::run(threads, |ctx| {
        ctx.phase("head", tasks, |t| {
            let p0 = t * HEAD_PANELS;
            let p1 = (p0 + HEAD_PANELS).min(head_panels);
            let (c0, c1) = (p0 * 8, (p1 * 8).min(head.n));
            // SAFETY: the activations are complete; the task owns columns p0*8..p1*8 and its
            // partial.
            unsafe {
                mm8(mode, be, &acts, head.w, p0..p1, lp.0, ncols);
                *pp.at(t) = head_partial(lp.slice(c0, c1 - c0));
            }
        });
    });
    let l = head_lse(tasks, |t| part[t]);
    let l_row = &logits[..head.n];
    match head.ids {
        None => out[..head.n].iter_mut().zip(l_row).for_each(|(o, &v)| *o = v - l),
        Some(ids) => ids.iter().zip(l_row).for_each(|(&id, &v)| out[id as usize] = v - l),
    }
}

fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    ops::rmsnorm(x, w, eps, 0.0, out);
}

// Rotate-half RoPE of one head vector at the given cos/sin row (`head_dim / 2` entries).
#[inline]
fn apply_rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    let (a, b) = x.split_at_mut(half);
    for i in 0..half {
        let (x0, x1) = (a[i], b[i]);
        a[i] = x0 * cos[i] - x1 * sin[i];
        b[i] = x1 * cos[i] + x0 * sin[i];
    }
}

// RoPE tables `[pos][head_dim / 2]` (computed in f64).
#[derive(Debug, Default)]
pub(crate) struct Rope {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    half: usize,
    theta: f64,
}

impl Rope {
    pub(crate) fn new(head_dim: usize, theta: f64) -> Self {
        Self { cos: Vec::new(), sin: Vec::new(), half: head_dim / 2, theta }
    }

    pub(crate) fn ensure(&mut self, positions: usize) {
        let have = self.cos.len() / self.half.max(1);
        if positions <= have {
            return;
        }
        let n = positions.next_power_of_two().max(1024);
        let d = f64::lossy_from(2 * self.half);
        for p in have..n {
            for i in 0..self.half {
                let inv = 1.0 / self.theta.powf(f64::lossy_from(2 * i) / d);
                let a = f64::lossy_from(p) * inv;
                self.cos.push(f32::saturating_from(a.cos()));
                self.sin.push(f32::saturating_from(a.sin()));
            }
        }
    }

    fn row(&self, pos: usize) -> (&[f32], &[f32]) {
        let o = pos * self.half;
        (&self.cos[o..o + self.half], &self.sin[o..o + self.half])
    }
}

// Runs the plan: `s.h[0..m]` holds the input embeddings; afterwards `out[i * out_stride + id]`
// holds the log-prob of token `id` for `plan.head_rows[i]` (only kept ids are written) and
// `hidden_out` (if given) the final-normed hidden state of each head row.
pub(crate) fn run(
    w: &Weights,
    mode: Mode,
    be: Backend,
    threads: usize,
    s: &mut Scratch,
    rope: &Rope,
    plan: &Plan,
    head: &Head,
    out: &mut [f32],
    out_stride: usize,
    hidden_out: Option<&mut [f32]>,
) {
    let c = &w.cfg;
    let m = plan.m;
    assert!(m >= 1 && m <= s.m_cap, "rows {m} out of 1..={}", s.m_cap);
    let (d, hd, nh, nkv) = (c.hidden, c.head_dim, c.heads, c.kv_heads);
    let gqa = nh / nkv;
    let group = w.group;
    let q_dim = c.q_dim();
    let qkv_dim = c.qkv_dim();
    let inter = c.intermediate;
    let mh = plan.head_rows.len();
    let target_mode = !plan.targets.is_empty();
    if target_mode {
        assert_eq!(plan.targets.len(), mh);
        assert!(out.len() >= mh);
    } else if !plan.skip_scatter && !plan.skip_head && !plan.argmax_only {
        let rows_out = if plan.scatter.is_empty() {
            mh
        } else {
            assert!(plan.scatter.iter().all(|&(i, _)| (i as usize) < mh), "scatter of a row without a head");
            plan.scatter.iter().map(|&(_, o)| o as usize + 1).max().unwrap_or(0)
        };
        assert!(out.len() >= rows_out * out_stride);
    }
    // head scratch
    let head_panels = head.n.div_ceil(lmk_kernels::NR);
    let head_tasks = head_panels.div_ceil(HEAD_PANELS);
    let ncols = head_panels * lmk_kernels::NR;
    s.head_cols = ncols;
    s.head_rows = mh;
    if !plan.skip_head && mh > 0 {
        if s.logits.len() < mh * ncols {
            s.logits.resize(mh * ncols, 0.0);
        }
        if plan.argmax_only {
            if s.argmax_part.len() < head_tasks * mh {
                s.argmax_part.resize(head_tasks * mh, (f32::NEG_INFINITY, 0));
            }
            if s.argmax_out.len() < mh {
                s.argmax_out.resize(mh, 0);
            }
        } else if s.part.len() < head_tasks * mh {
            s.part.resize(head_tasks * mh, (0.0, 0.0));
        }
    }
    let f32m = mode == Mode::F32;
    let a_hidden = ActsMut::new(&mut s.a_hidden, m, (f32m && w.has_q4_body()).then_some(&mut s.f_hidden));
    let a_att = ActsMut::new(&mut s.a_att, m, (f32m && w.has_q4_body()).then_some(&mut s.f_att));
    let a_mlp = ActsMut::new(&mut s.a_mlp, m, (f32m && w.has_q4_body()).then_some(&mut s.f_mlp));
    let a_hidden_q8 = ActsMut::new(&mut s.a_hidden_q8, m, (f32m && w.has_q8_body()).then_some(&mut s.f_hidden_q8));
    let a_att_q8 = ActsMut::new(&mut s.a_att_q8, m, (f32m && w.has_q8_body()).then_some(&mut s.f_att_q8));
    let a_mlp_q8 = ActsMut::new(&mut s.a_mlp_q8, m, (f32m && w.has_q8_body()).then_some(&mut s.f_mlp_q8));
    let a_head = ActsMut::new(&mut s.a_head, mh, f32m.then_some(&mut s.f_head));
    let h = P(s.h.as_mut_ptr());
    let qkv = P(s.qkv.as_mut_ptr());
    let gu = P(s.gu.as_mut_ptr());
    let tmp = P(s.tmp.as_mut_ptr());
    let lo = P(s.lo.as_mut_ptr());
    let att_f = P(s.att_f.as_mut_ptr());
    let mlp_f = P(s.mlp_f.as_mut_ptr());
    let logits = P(s.logits.as_mut_ptr());
    let part = P(s.part.as_mut_ptr());
    let lse = P(s.lse.as_mut_ptr());
    let argmax_part = P(s.argmax_part.as_mut_ptr());
    let argmax_out = P(s.argmax_out.as_mut_ptr());
    let outp = P(out.as_mut_ptr());
    let hid = hidden_out.map(|x| P(x.as_mut_ptr()));
    s.threads.ensure(team::max_threads().max(1));
    let thread_scratch = &s.threads;
    let shared_len = plan.shared_len();
    let max_keys = shared_len + (0..m).map(|r| plan.row_len(r)).max().unwrap_or(0);
    let scale = 1.0 / f32::lossy_from(hd).sqrt();
    // attention tasks: kv heads x row chunks
    let nthreads = team::max_threads().min(threads.max(1));
    let tune = plan.tune;
    let row_chunks = (tune.attn_split.max(1) * nthreads).div_ceil(nkv).clamp(1, m);
    let rows_per = m.div_ceil(row_chunks);
    let row_chunks = m.div_ceil(rows_per);
    let col_tasks = d.div_ceil(COL_PANELS * lmk_kernels::NR);

    // RMSNorm of residual row `r` into activation row `dst` (+ the hidden output for the head)
    let norm_row = |id: usize, r: usize, dst: usize, nw: &[f32], acts: ActsMut, keep_hidden: bool| {
        // SAFETY: thread-private scratch; row r of h is complete (barrier or last-finisher).
        let ts = unsafe { &mut *thread_scratch.get(id) };
        ts.xbuf.resize(d, 0.0);
        // SAFETY: row `r` of `h` is complete (barrier or last-finisher) and within `[0..m * d]`.
        let x = unsafe { h.slice(r * d, d) };
        rmsnorm_into(x, nw, c.rms_eps, &mut ts.xbuf);
        if keep_hidden && let Some(hp) = hid {
            // SAFETY: row dst of the hidden output belongs to this task.
            unsafe { hp.slice(dst * d, d).copy_from_slice(&ts.xbuf) };
        }
        // SAFETY: row dst of the activations belongs to this task.
        unsafe { acts.put_row(dst, &ts.xbuf) };
    };
    let hidden_acts = |q8: bool| if q8 { a_hidden_q8 } else { a_hidden };
    // the norm that follows layer `li`'s residual stream (next attention input, or the head)
    let next_norm = |id: usize, li: usize| {
        if li + 1 < w.layers.len() {
            let acts = hidden_acts(w.layers[li + 1].qkv.is_q8());
            for r in 0..m {
                norm_row(id, r, r, &w.layers[li + 1].attn_norm, acts, false);
            }
        } else {
            for (i, &r) in plan.head_rows.iter().enumerate() {
                norm_row(id, r, i, &w.norm, a_head, true);
            }
        }
    };
    // up to norm_fuse_rows rows the thread finishing the last residual task normalises the rows
    // (saves a barrier per norm); more rows normalise in a parallel phase
    let fuse = m <= tune.norm_fuse_rows;
    let fuse_attn = m <= tune.attn_fuse_rows;
    for c in s.done.iter().chain(&s.att_done).chain(&s.mlp_done).chain(&s.gdone).chain(std::iter::once(&s.hdone)) {
        c.store(0, Ordering::Relaxed);
    }
    let done = &s.done;
    let att_done = &s.att_done;
    let mlp_done = &s.mlp_done;
    let gdone = &s.gdone;
    let hdone = &s.hdone;
    let last = |c: &AtomicUsize, tasks: usize| c.fetch_add(1, Ordering::AcqRel) + 1 == tasks;
    // qkv task u -> (its KV head, its head index in the q|k|v layout)
    let per_group = gqa + 2;
    let head_task = |u: usize| -> (usize, usize) {
        let (kvh, j) = (u / per_group, u % per_group);
        let t = match j.cmp(&gqa) {
            std::cmp::Ordering::Less => kvh * gqa + j,
            std::cmp::Ordering::Equal => nh + kvh,
            std::cmp::Ordering::Greater => nh + nkv + kvh,
        };
        (kvh, t)
    };
    // attention of KV head `kvh` for rows `rows` of layer `li`, quantised into the o
    // projection's input (or written as f32 into `att_f` when `o` uses per-row int8 weights)
    let attention = |id: usize, li: usize, kvh: usize, rows: std::ops::Range<usize>, o_q8: bool| {
        let r0 = rows.start;
        // SAFETY: thread-private scratch.
        let ts = unsafe { &mut *thread_scratch.get(id) };
        crate::attn::attend(plan, li, kvh, rows.clone(), gqa, hd, qkv_dim, scale, max_keys, qkv, &mut ts.attn);
        if o_q8 {
            for r in rows {
                for g in 0..gqa {
                    let qh = kvh * gqa + g;
                    let o = &ts.attn.out[((r - r0) * gqa + g) * hd..][..hd];
                    // SAFETY: columns of head qh in row r belong to this call.
                    unsafe { att_f.slice(r * q_dim + qh * hd, hd).copy_from_slice(o) };
                }
            }
        } else {
            for r in rows {
                for g in 0..gqa {
                    let qh = kvh * gqa + g;
                    let o = &ts.attn.out[((r - r0) * gqa + g) * hd..][..hd];
                    for (gi, og) in o.chunks_exact(group).enumerate() {
                        // SAFETY: groups of head qh in row r belong to this call.
                        unsafe { a_att.put_group(r, qh * hd / group + gi, og) };
                    }
                }
            }
        }
    };

    let t_run = if crate::profile::enabled() { crate::profile::now() } else { 0.0 };
    let first_acts = hidden_acts(w.layers[0].qkv.is_q8());
    team::run(threads, |ctx| {
        ctx.phase("norm", m, |r| norm_row(ctx.id, r, r, &w.layers[0].attn_norm, first_acts, false));
        for (li, l) in w.layers.iter().enumerate() {
            let o_q8 = l.o.is_q8();
            let gu_q8 = l.gate_up.is_q8();
            let down_q8 = l.down.is_q8();
            // ---- qkv + q/k norm + RoPE + KV write; one task per head, grouped by KV head (its
            // q heads, then k, then v). With m <= attn_fuse_rows the task that completes a
            // group runs that KV head's attention (no barrier in between)
            ctx.phase(if fuse_attn { "qkv+attention" } else { "qkv" }, nh + 2 * nkv, |u| {
                let (kvh, t) = head_task(u);
                let panels = hd / lmk_kernels::NR;
                // SAFETY: a_hidden / a_hidden_q8 complete; this task owns columns [t*hd, (t+1)*hd).
                unsafe {
                    mm_body(
                        mode,
                        be,
                        &a_hidden,
                        &a_hidden_q8,
                        &l.qkv,
                        l.qkv_lo.as_ref(),
                        t * panels..(t + 1) * panels,
                        qkv.0,
                        lo.at(0),
                        qkv_dim,
                    );
                };
                for r in 0..m {
                    // SAFETY: task-owned columns of row r.
                    let v = unsafe { qkv.slice(r * qkv_dim + t * hd, hd) };
                    let (cos, sin) = rope.row(plan.pos[r]);
                    if t < nh {
                        let mut tmpv = [0f32; 256];
                        let tv = &mut tmpv[..hd];
                        rmsnorm_into(v, &l.q_norm, c.rms_eps, tv);
                        v.copy_from_slice(tv);
                        apply_rope(v, cos, sin);
                    } else {
                        let (kv, head) = if t < nh + nkv { (0, t - nh) } else { (1, t - nh - nkv) };
                        if kv == 0 {
                            let mut tmpv = [0f32; 256];
                            let tv = &mut tmpv[..hd];
                            rmsnorm_into(v, &l.k_norm, c.rms_eps, tv);
                            v.copy_from_slice(tv);
                            apply_rope(v, cos, sin);
                        }
                        let (b, p) = plan.dst[r];
                        let dst = plan.blocks[b as usize].at(li, kv, head, p as usize);
                        for (i, &x) in v.iter().enumerate() {
                            // SAFETY: (block, pos) is this row's own KV slot.
                            unsafe { *dst.add(i) = f16_bits(x) };
                        }
                    }
                }
                // (AcqRel: the group's q/k/v writes are visible to the task that completes it)
                if fuse_attn && last(&gdone[li * nkv + kvh], per_group) {
                    attention(ctx.id, li, kvh, 0..m, o_q8);
                    if o_q8 && fuse && last(&att_done[li], nkv) {
                        for r in 0..m {
                            // SAFETY: all KV heads finished writing att_f for row r.
                            unsafe { a_att_q8.put_row(r, att_f.slice(r * q_dim, q_dim)) };
                        }
                    }
                }
            });
            // ---- attention: kv head x row chunk (prefill blocks)
            if !fuse_attn {
                let att_tasks = nkv * row_chunks;
                ctx.phase("attention", att_tasks, |t| {
                    let (kvh, rc) = (t / row_chunks, t % row_chunks);
                    let r0 = rc * rows_per;
                    attention(ctx.id, li, kvh, r0..(r0 + rows_per).min(m), o_q8);
                    if o_q8 && fuse && last(&att_done[li], att_tasks) {
                        for r in 0..m {
                            // SAFETY: all attention tasks finished writing att_f.
                            unsafe { a_att_q8.put_row(r, att_f.slice(r * q_dim, q_dim)) };
                        }
                    }
                });
            }
            if o_q8 && !fuse {
                ctx.phase("quant_att", m, |r| {
                    // SAFETY: att_f is complete after the attention barrier.
                    unsafe { a_att_q8.put_row(r, att_f.slice(r * q_dim, q_dim)) };
                });
            }
            // ---- o projection + residual
            let mlp_in_acts = hidden_acts(gu_q8);
            ctx.phase("o", col_tasks, |t| {
                let p0 = t * COL_PANELS;
                let p1 = (p0 + COL_PANELS).min(l.o.panels());
                // SAFETY: a_att / a_att_q8 complete; columns [8 p0, 8 p1) belong to this task.
                unsafe { mm_body(mode, be, &a_att, &a_att_q8, &l.o, l.o_lo.as_ref(), p0..p1, tmp.0, lo.at(0), d) };
                for r in 0..m {
                    for cix in p0 * 8..(p1 * 8).min(d) {
                        // SAFETY: as above.
                        unsafe { *h.at(r * d + cix) += *tmp.at(r * d + cix) };
                    }
                }
                if fuse && last(&done[2 * li], col_tasks) {
                    for r in 0..m {
                        norm_row(ctx.id, r, r, &l.mlp_norm, mlp_in_acts, false);
                    }
                }
            });
            // ---- MLP
            if !fuse {
                ctx.phase("norm", m, |r| norm_row(ctx.id, r, r, &l.mlp_norm, mlp_in_acts, false));
            }
            let gu_blk = if gu_q8 { q8_gu_block(inter) } else { group };
            let gu_blocks = inter / gu_blk;
            let stage_mlp = gu_q8 || down_q8;
            ctx.phase("gate_up", gu_blocks, |b| {
                let panels = 2 * gu_blk / lmk_kernels::NR;
                let ldo = 2 * inter;
                // SAFETY: a_hidden / a_hidden_q8 complete; packed rows [2 b B, 2 (b+1) B) belong to this task.
                unsafe {
                    mm_body(
                        mode,
                        be,
                        &a_hidden,
                        &a_hidden_q8,
                        &l.gate_up,
                        l.gate_up_lo.as_ref(),
                        b * panels..(b + 1) * panels,
                        gu.0,
                        lo.at(0),
                        ldo,
                    );
                };
                if stage_mlp {
                    for r in 0..m {
                        // SAFETY: task-owned columns.
                        let g = unsafe { gu.slice(r * ldo + 2 * b * gu_blk, 2 * gu_blk) };
                        let (gate, up) = g.split_at(gu_blk);
                        // SAFETY: task-owned slice of mlp_f.
                        let dst = unsafe { mlp_f.slice(r * inter + b * gu_blk, gu_blk) };
                        ops::swiglu(gate, up, dst);
                    }
                    if fuse && last(&mlp_done[li], gu_blocks) {
                        let dst_acts = if down_q8 { a_mlp_q8 } else { a_mlp };
                        for r in 0..m {
                            // SAFETY: all gate_up tasks finished writing mlp_f.
                            unsafe { dst_acts.put_row(r, mlp_f.slice(r * inter, inter)) };
                        }
                    }
                } else {
                    let mut hbuf = [0f32; 256];
                    let hb = &mut hbuf[..group];
                    for r in 0..m {
                        // SAFETY: task-owned columns.
                        let g = unsafe { gu.slice(r * ldo + 2 * b * group, 2 * group) };
                        let (gate, up) = g.split_at(group);
                        ops::swiglu(gate, up, hb);
                        // SAFETY: group b of row r belongs to this task.
                        unsafe { a_mlp.put_group(r, b, hb) };
                    }
                }
            });
            if stage_mlp && !fuse {
                let dst_acts = if down_q8 { a_mlp_q8 } else { a_mlp };
                ctx.phase("quant_mlp", m, |r| {
                    // SAFETY: mlp_f is complete after the gate_up barrier.
                    unsafe { dst_acts.put_row(r, mlp_f.slice(r * inter, inter)) };
                });
            }
            ctx.phase("down", col_tasks, |t| {
                let p0 = t * COL_PANELS;
                let p1 = (p0 + COL_PANELS).min(l.down.panels());
                // SAFETY: a_mlp / a_mlp_q8 complete; task-owned columns.
                unsafe {
                    mm_body(mode, be, &a_mlp, &a_mlp_q8, &l.down, l.down_lo.as_ref(), p0..p1, tmp.0, lo.at(0), d);
                };
                for r in 0..m {
                    for cix in p0 * 8..(p1 * 8).min(d) {
                        // SAFETY: as above.
                        unsafe { *h.at(r * d + cix) += *tmp.at(r * d + cix) };
                    }
                }
                if fuse && last(&done[2 * li + 1], col_tasks) {
                    next_norm(ctx.id, li);
                }
            });
            if !fuse {
                if li + 1 < w.layers.len() {
                    let nw = &w.layers[li + 1].attn_norm;
                    let next_acts = hidden_acts(w.layers[li + 1].qkv.is_q8());
                    ctx.phase("norm", m, |r| norm_row(ctx.id, r, r, nw, next_acts, false));
                } else {
                    ctx.phase("norm", mh, |i| norm_row(ctx.id, plan.head_rows[i], i, &w.norm, a_head, true));
                }
            }
        }
        if mh == 0 || plan.skip_head {
            return;
        }
        // ---- head matmul + partial softmax per task
        // log-normaliser of head row i from the partials (+ the target's log-prob in target mode)
        let lse_row = |i: usize| {
            // SAFETY: partials complete.
            let l = head_lse(head_tasks, |t| unsafe { *part.at(t * mh + i) });
            // SAFETY: own entry.
            unsafe { *lse.at(i) = l };
            if target_mode {
                let t = plan.targets[i];
                let col = match head.ids {
                    None => ((t as usize) < head.n).then_some(t as usize),
                    Some(ids) => ids.binary_search(&t).ok(),
                };
                // SAFETY: logits complete; output entry i is this call's.
                unsafe { *outp.at(i) = col.map_or(f32::NEG_INFINITY, |c| *logits.at(i * ncols + c) - l) };
            }
        };
        // ---- head matmul + partial softmax (or raw-logit argmax) per task; the task that
        // finishes last reduces across tasks (a few hundred partials per row: no separate phase)
        ctx.phase("head", head_tasks, |t| {
            let p0 = t * HEAD_PANELS;
            let p1 = (p0 + HEAD_PANELS).min(head_panels);
            // SAFETY: a_head complete; task-owned columns.
            unsafe { mm8(mode, be, &a_head, head.w, p0..p1, logits.0, ncols) };
            let (c0, c1) = (p0 * 8, (p1 * 8).min(head.n));
            if plan.argmax_only {
                for i in 0..mh {
                    // SAFETY: task-owned columns.
                    let row = unsafe { logits.slice(i * ncols + c0, c1 - c0) };
                    let mut best_val = f32::NEG_INFINITY;
                    let mut best_col = c0;
                    for (off, &v) in row.iter().enumerate() {
                        if v > best_val {
                            best_val = v;
                            best_col = c0 + off;
                        }
                    }
                    // SAFETY: task-owned argmax partial.
                    unsafe { *argmax_part.at(t * mh + i) = (best_val, best_col) };
                }
                // (AcqRel: every partial is visible to the last task)
                if last(hdone, head_tasks) {
                    for i in 0..mh {
                        let mut best_val = f32::NEG_INFINITY;
                        let mut best_col = 0usize;
                        for task in 0..head_tasks {
                            // SAFETY: all tasks finished writing their argmax partials.
                            let (val, col) = unsafe { *argmax_part.at(task * mh + i) };
                            if val > best_val {
                                best_val = val;
                                best_col = col;
                            }
                        }
                        let col_u32 = u32::try_from(best_col).expect("vocab index fits in u32");
                        let tok = head.ids.map_or(col_u32, |ids| ids[best_col]);
                        // SAFETY: last task owns argmax_out.
                        unsafe { *argmax_out.at(i) = tok };
                    }
                }
            } else {
                for i in 0..mh {
                    // SAFETY: task-owned columns.
                    let row = unsafe { logits.slice(i * ncols + c0, c1 - c0) };
                    // SAFETY: task-owned partial.
                    unsafe { *part.at(t * mh + i) = head_partial(row) };
                }
                // (AcqRel: every partial and logit is visible to the last task)
                if last(hdone, head_tasks) {
                    (0..mh).for_each(lse_row);
                }
            }
        });
        if target_mode || plan.skip_scatter || plan.argmax_only {
            return;
        }
        // ---- scatter log-probs (head row i -> output row o)
        let nscatter = if plan.scatter.is_empty() { mh } else { plan.scatter.len() };
        ctx.phase("scatter", head_tasks, |t| {
            let (c0, c1) = (t * HEAD_PANELS * 8, ((t + 1) * HEAD_PANELS * 8).min(head.n));
            for k in 0..nscatter {
                let (i, o) = plan.scatter.get(k).map_or((k, k), |&(i, o)| (i as usize, o as usize));
                // SAFETY: lse complete for row `i`; `logits` holds `mh * ncols` floats written by head phase.
                let l = unsafe { *lse.at(i) };
                // SAFETY: task owns disjoint columns `[c0, c1)` of logits row `i`.
                let src: &[f32] = unsafe { logits.slice(i * ncols + c0, c1 - c0) };
                match head.ids {
                    None => {
                        // SAFETY: task t owns disjoint columns [c0, c1) of output row o.
                        let dst = unsafe { outp.slice(o * out_stride + c0, c1 - c0) };
                        for (d, &v) in dst.iter_mut().zip(src) {
                            *d = v - l;
                        }
                    }
                    Some(ids) => {
                        for (&id, &v) in ids[c0..c1].iter().zip(src.iter()) {
                            // SAFETY: task t owns disjoint kept token ids[c0..c1] within output row o.
                            unsafe { *outp.at(o * out_stride + id as usize) = v - l };
                        }
                    }
                }
            }
        });
    });
    if crate::profile::enabled() {
        let name = if target_mode {
            "total (score)"
        } else if !plan.scatter.is_empty() {
            "total (multi)"
        } else if mh == m {
            "total (decode)"
        } else {
            "total (prefill)"
        };
        crate::profile::add(name, crate::profile::now() - t_run);
    }
}

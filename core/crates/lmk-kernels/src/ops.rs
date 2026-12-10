//! Small f32 ops around the matmuls: RMSNorm, SiLU / SwiGLU gating, softmax / log-softmax and
//! a fused top-k over logits. Written as plain loops over fixed-width lanes so LLVM
//! vectorises them on every target (NEON, SSE2/AVX2) without per-backend code.
//! Results are accurate to a few ulp; they are *not* required to be bit-identical across
//! targets (no downstream decision depends on the last bit of a norm).

use lmk_num::LossyFrom;

const LANES: usize = 8;

// Sum of squares using 8 independent partial accumulators matching `lanes` SIMD lane ordering.
fn sum_squares(x: &[f32]) -> f32 {
    crate::lanes::sum_squares(x)
}

/// RMSNorm: `out[i] = x[i] / sqrt(mean(x²) + eps) * (w_offset + w[i])`.
///
/// `w_offset = 0` is the standard form (Qwen3); Qwen3.5 stores zero-centred weights and uses
/// `w_offset = 1`.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, w_offset: f32, out: &mut [f32]) {
    assert_eq!(x.len(), w.len());
    assert_eq!(x.len(), out.len());
    let r = 1.0 / (sum_squares(x) / f32::lossy_from(x.len()) + eps).sqrt();
    crate::lanes::scale_mul(x, w, r, w_offset, out);
}

/// [`rmsnorm`] in place over `rows` rows of `x.len() / rows` values.
pub fn rmsnorm_rows(x: &mut [f32], w: &[f32], eps: f32, w_offset: f32) {
    let d = w.len();
    assert_eq!(x.len() % d, 0);
    for row in x.chunks_exact_mut(d) {
        let r = 1.0 / (sum_squares(row) / f32::lossy_from(d) + eps).sqrt();
        for (v, &g) in row.iter_mut().zip(w) {
            *v = *v * r * (w_offset + g);
        }
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "fx is an exact integer in [-126, 128], so h+127 and n-h+127 are positive u8 exponents"
)]
#[inline(always)]
fn pow2_split(fx: f32) -> (f32, f32) {
    let n = fx as i32;
    let h = n / 2;
    let p1 = f32::from_bits(((h + 127) as u32) << 23);
    let p2 = f32::from_bits(((n - h + 127) as u32) << 23);
    (p1, p2)
}

/// Fast `e^x` for f32 (Cephes-style: `2^n · p(r)` with `|r| <= ln2/2`), ≤ 2 ulp in the normal
/// range; returns 0 below `-87.3` (where the result would be subnormal) and saturates at
/// `88.7`. Branch-free so loops over it vectorise.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const C1: f32 = 0.693_359_4;
    const C2: f32 = -2.121_944_4e-4;
    const ROUND: f32 = 12_582_912.0; // 1.5 · 2^23: adding it rounds to an integer
    let xc = x.clamp(-87.3, 88.7);
    let fx = (xc * LOG2E + ROUND) - ROUND;
    let r = xc - fx * C1 - fx * C2;
    let mut y = 1.987_569_1e-4_f32;
    y = y * r + 1.398_199_9e-3;
    y = y * r + 8.333_452e-3;
    y = y * r + 4.166_579_6e-2;
    y = y * r + 1.666_666_5e-1;
    y = y * r + 0.5;
    y = y * r * r + r + 1.0;
    // 2^n via the exponent bits; n in [-126, 128]: split to stay finite at n = 128
    let (p1, p2) = pow2_split(fx);
    let v = y * p1 * p2;
    if x < -87.3 { 0.0 } else { v }
}

/// `x / (1 + e^-x)`.
#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// In-place SiLU.
pub fn silu_inplace(x: &mut [f32]) {
    for v in x {
        *v = silu(*v);
    }
}

/// SwiGLU gating: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = silu(g) * u;
    }
}

/// Maximum over non-NaN values (`-inf` for an empty / all-NaN slice).
pub fn max(x: &[f32]) -> f32 {
    let mut acc = [f32::NEG_INFINITY; LANES];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a = if v > *a { v } else { *a };
        }
    }
    let mut m = f32::NEG_INFINITY;
    for &v in acc.iter().chain(tail) {
        if v > m {
            m = v;
        }
    }
    m
}

// Σ e^(x - shift), 8 partial sums. NaN inputs contribute NaN.
fn sum_exp(x: &[f32], shift: f32) -> f32 {
    let mut acc = [0f32; LANES];
    let (chunks, tail) = x.as_chunks::<LANES>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += exp(v - shift);
        }
    }
    let mut s: f32 = acc.iter().sum();
    for &v in tail {
        s += exp(v - shift);
    }
    s
}

/// `log Σ e^x` (`-inf` for an empty slice or all `-inf`).
pub fn logsumexp(x: &[f32]) -> f32 {
    let m = max(x);
    if !m.is_finite() {
        return m;
    }
    m + sum_exp(x, m).ln()
}

/// In-place log-softmax; returns the log-normaliser.
pub fn log_softmax_inplace(x: &mut [f32]) -> f32 {
    let lse = logsumexp(x);
    if !lse.is_finite() {
        return lse;
    }
    for v in x.iter_mut() {
        *v -= lse;
    }
    lse
}

/// In-place softmax.
pub fn softmax_inplace(x: &mut [f32]) {
    let m = max(x);
    if m == f32::NEG_INFINITY {
        return;
    }
    let mut s = 0f32;
    for v in x.iter_mut() {
        *v = exp(*v - m);
        s += *v;
    }
    let inv = 1.0 / s;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

// Orders (value desc, index asc).
#[inline]
fn better(a: (f32, u32), b: (f32, u32)) -> std::cmp::Ordering {
    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
}

/// Top-`k` `(index, value)` pairs, sorted by value descending, ties by lower index. NaN values
/// are skipped. One pass: candidates above the running k-th best are buffered (up to 2k) and
/// compacted with a selection, so typical cost is one compare per element.
pub fn topk(x: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut buf: Vec<(f32, u32)> = Vec::with_capacity(2 * k.max(1));
    topk_scan(x, k, &mut buf);
    buf.into_iter().map(|(v, i)| (i, v)).collect()
}

fn topk_scan(x: &[f32], k: usize, buf: &mut Vec<(f32, u32)>) {
    buf.clear();
    if k == 0 {
        return;
    }
    let mut thr = f32::NEG_INFINITY;
    let mut full = false; // thr is meaningful once the first compaction happened
    for (i, &v) in x.iter().enumerate() {
        // later elements lose ties against kept ones (higher index), so strictly greater
        if v > thr || (!full && !v.is_nan()) {
            let idx = u32::try_from(i).expect("slice length fits in u32");
            buf.push((v, idx));
            if buf.len() == 2 * k {
                buf.select_nth_unstable_by(k - 1, |&a, &b| better(a, b));
                buf.truncate(k);
                thr = buf.iter().fold(f32::INFINITY, |m, e| m.min(e.0));
                full = true;
            }
        }
    }
    buf.sort_unstable_by(|&a, &b| better(a, b));
    buf.truncate(k);
}

/// Fused top-k + log-softmax over one logits row: returns the top-`k` `(index, log_prob)` and
/// the log-normaliser (`log_prob = logit - lse`). Two passes over the row (max + top-k, then
/// Σ exp), no full-size temporary.
pub fn topk_log_softmax(x: &[f32], k: usize) -> (Vec<(u32, f32)>, f32) {
    let top = topk(x, k);
    let lse = logsumexp(x);
    if !lse.is_finite() {
        return (top, lse);
    }
    (top.into_iter().map(|(i, v)| (i, v - lse)).collect(), lse)
}

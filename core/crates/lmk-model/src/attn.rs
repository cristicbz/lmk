//! Attention of one KV head over f16 keys and values, in explicit 4-lane f32 SIMD (aarch64
//! NEON; a scalar fallback elsewhere), with the same arithmetic as the scalar formulation
//! (`attend_ref` in the tests), so results are bit-identical on every target:
//!
//! * `score = dot(q, k) · scale`, the dot accumulated in 8 lanes (`acc[l] += q[l]·k[l]` over
//!   chunks of 8 dims; two `f32x4`) and reduced as `((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))`;
//! * softmax with a fixed (sequential) sum;
//! * `out[d] = Σ_keys p·v[d]` in key order (shared keys in position order, then the row's own).
//!
//! Layout of the work:
//! * **Q·K**: few queries (a 1-2 row step: 2-4 queries per KV head) read each key row straight
//!   from the f16 KV block, converted in registers once per block of up to [`QK_BLOCK`]
//!   queries; many queries ([`QK_STAGE_QUERIES`]+) read a staged f32 copy converted once per
//!   key. The queries' accumulators stay in registers.
//! * **P·V** (shared keys): chunks of [`KEY_CHUNK`] keys (their rows stay in L1 across the
//!   dim blocks of long contexts); per chunk, 16-dim blocks of the value rows times blocks of
//!   [`PV_BLOCK`] queries with their 16-dim accumulators in registers (round-tripping through
//!   the output between chunks: same order). Few queries convert the values in registers,
//!   many ([`PV_STAGE_QUERIES`]+) read the chunk staged as f32 once.
//! * The few per-row keys (the beam suffix) use the same dot and a row-wide axpy.
//!
//! f16 → f32: sign-extend each 16-bit value to 32 bits, shift left 13, mask to sign +
//! exponent + mantissa, multiply by 2^112 (exact for normals and subnormals; `kv::f16_to_f32`).

use crate::forward::{P, Plan};
use lmk_kernels::ops;

// Queries per Q·K block (accumulators in registers: 2 per query).
pub(crate) const QK_BLOCK: usize = 4;
// Queries per P·V block (accumulators in registers: 4 per query, 16 dims).
pub(crate) const PV_BLOCK: usize = 2;
// Keys per P·V chunk (their value rows stay in L1 across the 16-dim blocks).
pub(crate) const KEY_CHUNK: usize = 64;

// Four f32 lanes with the operations the attention needs.
pub(crate) trait F4: Copy {
    fn zero() -> Self;
    fn splat(x: f32) -> Self;
    // # Safety
    // 4 readable f32 at `p` (any alignment).
    unsafe fn load(p: *const f32) -> Self;
    // # Safety
    // 4 writable f32 at `p` (any alignment).
    unsafe fn store(self, p: *mut f32);
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    // 8 f16 values (bits) at `p` → (values 0..4, values 4..8) as f32.
    //
    // # Safety
    // 8 readable u16 at `p` (any alignment).
    unsafe fn load_f16x8(p: *const u16) -> (Self, Self);
    // The 8-lane dot reduction: `s = lo + hi`, then `(s0 + s1) + (s2 + s3)`.
    fn reduce(lo: Self, hi: Self) -> f32;
    // [`ops::exp`] of each lane, bit for bit.
    fn exp(self) -> Self;
    fn to_array(self) -> [f32; 4];
}

// Portable lanes (the reference arithmetic, one lane at a time; on aarch64 only tests use it).
#[cfg(any(test, not(target_arch = "aarch64")))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scalar([f32; 4]);

#[cfg(any(test, not(target_arch = "aarch64")))]
impl F4 for Scalar {
    #[inline(always)]
    fn zero() -> Self {
        Scalar([0.0; 4])
    }
    #[inline(always)]
    fn splat(x: f32) -> Self {
        Scalar([x; 4])
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        // SAFETY: forwarded.
        Scalar(unsafe { p.cast::<[f32; 4]>().read_unaligned() })
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        // SAFETY: forwarded.
        unsafe { p.cast::<[f32; 4]>().write_unaligned(self.0) }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Scalar(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Scalar(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Scalar(std::array::from_fn(|i| self.0[i] * o.0[i]))
    }
    #[inline(always)]
    unsafe fn load_f16x8(p: *const u16) -> (Self, Self) {
        // SAFETY: forwarded.
        let h = unsafe { p.cast::<[u16; 8]>().read_unaligned() };
        let f = |i: usize| crate::kv::f16_to_f32(h[i]);
        (Scalar([f(0), f(1), f(2), f(3)]), Scalar([f(4), f(5), f(6), f(7)]))
    }
    #[inline(always)]
    fn reduce(lo: Self, hi: Self) -> f32 {
        let s = lo.add(hi).0;
        (s[0] + s[1]) + (s[2] + s[3])
    }
    #[inline(always)]
    fn exp(self) -> Self {
        Scalar(self.0.map(ops::exp))
    }
    #[inline(always)]
    fn to_array(self) -> [f32; 4] {
        self.0
    }
}

// Constants shared by ops::exp and its NEON vector equivalent.
#[cfg(target_arch = "aarch64")]
mod expc {
    pub(super) const LOG2E: f32 = std::f32::consts::LOG2_E;
    pub(super) const C1: f32 = 0.693_359_4;
    pub(super) const C2: f32 = -2.121_944_4e-4;
    pub(super) const ROUND: f32 = 12_582_912.0;
    pub(super) const P: [f32; 6] = [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5];
    pub(super) const LO: f32 = -87.3;
    pub(super) const HI: f32 = 88.7;
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        float32x4_t, vaddq_f32, vaddq_s32, vandq_s32, vbslq_f32, vcgtq_f32, vcltq_f32, vcvtq_s32_f32, vdupq_n_f32,
        vdupq_n_s32, vget_low_s16, vgetq_lane_f32, vld1q_f32, vld1q_s16, vmovl_high_s16, vmovl_s16, vmulq_f32,
        vreinterpretq_f32_s32, vreinterpretq_s32_u32, vreinterpretq_u32_s32, vshlq_n_s32, vshrq_n_s32, vshrq_n_u32,
        vst1q_f32, vsubq_f32, vsubq_s32,
    };

    use super::F4;
    use super::expc::{C1, C2, HI, LO, LOG2E, P, ROUND};

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct N(float32x4_t);

    impl F4 for N {
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: NEON is baseline on aarch64.
            N(unsafe { vdupq_n_f32(0.0) })
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            // SAFETY: as above.
            N(unsafe { vdupq_n_f32(x) })
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: forwarded.
            N(unsafe { vld1q_f32(p) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: forwarded.
            unsafe { vst1q_f32(p, self.0) }
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            // SAFETY: as above (IEEE add, no fusion).
            N(unsafe { vaddq_f32(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            // SAFETY: as above.
            N(unsafe { vsubq_f32(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            // SAFETY: as above.
            N(unsafe { vmulq_f32(self.0, o.0) })
        }
        #[inline(always)]
        unsafe fn load_f16x8(p: *const u16) -> (Self, Self) {
            // SAFETY: forwarded; NEON baseline.
            unsafe {
                let h = vld1q_s16(p.cast::<i16>());
                let m = vdupq_n_s32(0x8FFF_E000u32.cast_signed());
                let s = vdupq_n_f32(f32::from_bits(0x7780_0000));
                let lo = vandq_s32(vshlq_n_s32::<13>(vmovl_s16(vget_low_s16(h))), m);
                let hi = vandq_s32(vshlq_n_s32::<13>(vmovl_high_s16(h)), m);
                (N(vmulq_f32(vreinterpretq_f32_s32(lo), s)), N(vmulq_f32(vreinterpretq_f32_s32(hi), s)))
            }
        }
        #[inline(always)]
        fn reduce(lo: Self, hi: Self) -> f32 {
            // SAFETY: as above.
            unsafe {
                let s = vaddq_f32(lo.0, hi.0);
                (vgetq_lane_f32::<0>(s) + vgetq_lane_f32::<1>(s)) + (vgetq_lane_f32::<2>(s) + vgetq_lane_f32::<3>(s))
            }
        }
        #[inline(always)]
        fn exp(self) -> Self {
            // SAFETY: NEON baseline.
            unsafe {
                let x = self.0;
                // clamp as f32::clamp: x < lo ? lo : x, then y > hi ? hi : y (NaN passes)
                let lo = vdupq_n_f32(LO);
                let hi = vdupq_n_f32(HI);
                let xa = vbslq_f32(vcltq_f32(x, lo), lo, x);
                let xc = vbslq_f32(vcgtq_f32(xa, hi), hi, xa);
                let round = vdupq_n_f32(ROUND);
                let fx = vsubq_f32(vaddq_f32(vmulq_f32(xc, vdupq_n_f32(LOG2E)), round), round);
                let r = vsubq_f32(vsubq_f32(xc, vmulq_f32(fx, vdupq_n_f32(C1))), vmulq_f32(fx, vdupq_n_f32(C2)));
                let mut y = vdupq_n_f32(P[0]);
                for &c in &P[1..] {
                    y = vaddq_f32(vmulq_f32(y, r), vdupq_n_f32(c));
                }
                y = vaddq_f32(vaddq_f32(vmulq_f32(vmulq_f32(y, r), r), r), vdupq_n_f32(1.0));
                let n = vcvtq_s32_f32(fx);
                let h =
                    vshrq_n_s32::<1>(vaddq_s32(n, vreinterpretq_s32_u32(vshrq_n_u32::<31>(vreinterpretq_u32_s32(n)))));
                let bias = vdupq_n_s32(127);
                let p1 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(h, bias)));
                let p2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vsubq_s32(n, h), bias)));
                let v = vmulq_f32(vmulq_f32(y, p1), p2);
                N(vbslq_f32(vcltq_f32(x, lo), vdupq_n_f32(0.0), v))
            }
        }
        #[inline(always)]
        fn to_array(self) -> [f32; 4] {
            let mut a = [0f32; 4];
            // SAFETY: 4 writable f32.
            unsafe { vst1q_f32(a.as_mut_ptr(), self.0) };
            a
        }
    }
}

// The lanes of this target.
#[cfg(target_arch = "aarch64")]
pub(crate) type Best = neon::N;
// The lanes of this target.
#[cfg(not(target_arch = "aarch64"))]
pub(crate) type Best = Scalar;

// Where a key's or value's row comes from: the f16 KV block (converted on the fly) or a
// staged f32 copy (converted once for many queries).
trait Row<F: F4>: Copy {
    // Values `c..c + 8` of the row.
    //
    // # Safety
    // `c + 8 <= hd` of a valid row.
    unsafe fn get8(self, c: usize) -> (F, F);
}

#[derive(Clone, Copy)]
struct F16Row(*const u16);

impl<F: F4> Row<F> for F16Row {
    #[inline(always)]
    unsafe fn get8(self, c: usize) -> (F, F) {
        // SAFETY: forwarded.
        unsafe { F::load_f16x8(self.0.add(c)) }
    }
}

#[derive(Clone, Copy)]
struct F32Row(*const f32);

impl<F: F4> Row<F> for F32Row {
    #[inline(always)]
    unsafe fn get8(self, c: usize) -> (F, F) {
        // SAFETY: forwarded.
        unsafe { (F::load(self.0.add(c)), F::load(self.0.add(c + 4))) }
    }
}

// `B` dot products of 8-lane accumulation against one key row.
//
// # Safety
// `q[b]` and `k` hold `hd` values; `hd` is a multiple of 8.
#[inline(always)]
unsafe fn qk<F: F4, R: Row<F>, const B: usize>(q: &[*const f32; B], k: R, hd: usize) -> [f32; B] {
    let mut lo = [F::zero(); B];
    let mut hi = [F::zero(); B];
    let mut c = 0;
    while c < hd {
        // SAFETY: c + 8 <= hd.
        unsafe {
            let (kl, kh) = k.get8(c);
            for b in 0..B {
                lo[b] = lo[b].add(F::load(q[b].add(c)).mul(kl));
                hi[b] = hi[b].add(F::load(q[b].add(c + 4)).mul(kh));
            }
        }
        c += 8;
    }
    std::array::from_fn(|b| F::reduce(lo[b], hi[b]))
}

// Scores of the queries `qs` (indices into `q`) against key row `k`, written at column `col`
// of their score rows, in blocks of up to [`QK_BLOCK`].
//
// # Safety
// As [`qk`]; `scores` has room for every query's row of `max_keys`.
#[inline(always)]
unsafe fn score_queries<F: F4, R: Row<F>>(
    q: &[*const f32],
    qs: std::ops::Range<usize>,
    k: R,
    hd: usize,
    scale: f32,
    scores: *mut f32,
    max_keys: usize,
    col: usize,
) {
    let mut i = qs.start;
    while i < qs.end {
        let n = (qs.end - i).min(QK_BLOCK);
        // SAFETY: forwarded; query indices i..i+n exist.
        unsafe {
            let put = |s: &[f32]| {
                for (b, &v) in s.iter().enumerate() {
                    *scores.add((i + b) * max_keys + col) = v * scale;
                }
            };
            match n {
                4 => put(&qk::<F, R, 4>(&[q[i], q[i + 1], q[i + 2], q[i + 3]], k, hd)),
                3 => put(&qk::<F, R, 3>(&[q[i], q[i + 1], q[i + 2]], k, hd)),
                2 => put(&qk::<F, R, 2>(&[q[i], q[i + 1]], k, hd)),
                _ => put(&qk::<F, R, 1>(&[q[i]], k, hd)),
            }
        }
        i += n;
    }
}

// Converts `hd` f16 values at `src` to f32 at `dst`.
//
// # Safety
// `hd` readable u16 at `src`, `hd` writable f32 at `dst`; `hd` is a multiple of 8.
#[inline(always)]
unsafe fn stage<F: F4>(src: *const u16, dst: *mut f32, hd: usize) {
    let mut c = 0;
    while c < hd {
        // SAFETY: c + 8 <= hd.
        unsafe {
            let (a, b) = F::load_f16x8(src.add(c));
            a.store(dst.add(c));
            b.store(dst.add(c + 4));
        }
        c += 8;
    }
}

// P·V of the keys `keys` (value rows; key `j` of the slice is column `col0 + j` of the
// score rows) for the queries `p[b]` / `o[b]`: 16-dim blocks, the queries' accumulators in
// registers. `first`: the outputs start at 0 (else they hold the earlier keys' partial sums).
//
// # Safety
// Rows of `hd` values; `p[b]` holds `col0 + keys.len()` scores; `o[b]` has `hd` writable
// outputs; `hd` is a multiple of 16.
#[inline(always)]
unsafe fn pv<F: F4, R: Row<F>, const B: usize>(
    keys: &[R],
    col0: usize,
    p: [*const f32; B],
    o: [*mut f32; B],
    hd: usize,
    first: bool,
) {
    let mut db = 0;
    while db < hd {
        // SAFETY: db + 16 <= hd; the keys' scores exist.
        unsafe {
            let mut acc = [[F::zero(); 4]; B];
            if !first {
                for b in 0..B {
                    for (i, a) in acc[b].iter_mut().enumerate() {
                        *a = F::load(o[b].add(db + 4 * i));
                    }
                }
            }
            for (j, &v) in keys.iter().enumerate() {
                let (v0, v1) = v.get8(db);
                let (v2, v3) = v.get8(db + 8);
                for b in 0..B {
                    let ps = F::splat(*p[b].add(col0 + j));
                    acc[b][0] = acc[b][0].add(ps.mul(v0));
                    acc[b][1] = acc[b][1].add(ps.mul(v1));
                    acc[b][2] = acc[b][2].add(ps.mul(v2));
                    acc[b][3] = acc[b][3].add(ps.mul(v3));
                }
            }
            for b in 0..B {
                for (i, a) in acc[b].iter().enumerate() {
                    a.store(o[b].add(db + 4 * i));
                }
            }
        }
        db += 16;
    }
}

// [`pv`] for all queries `0..nq` (blocks of [`PV_BLOCK`]).
//
// # Safety
// As [`pv`] for every query.
#[inline(always)]
unsafe fn pv_all<F: F4, R: Row<F>>(
    keys: &[R],
    col0: usize,
    nq: usize,
    scores: *const f32,
    max_keys: usize,
    out: *mut f32,
    hd: usize,
    first: bool,
) {
    let mut q = 0;
    while q < nq {
        let n = (nq - q).min(PV_BLOCK);
        // SAFETY: forwarded.
        unsafe {
            let p = |b: usize| scores.add((q + b) * max_keys);
            let o = |b: usize| out.add((q + b) * hd);
            match n {
                2 => pv::<F, R, 2>(keys, col0, [p(0), p(1)], [o(0), o(1)], hd, first),
                _ => pv::<F, R, 1>(keys, col0, [p(0)], [o(0)], hd, first),
            }
        }
        q += n;
    }
}

// `o += p · v` over `hd` values (one per-row key).
//
// # Safety
// `o` and `v` point to `hd` values; `hd` is a multiple of 8.
#[inline(always)]
unsafe fn axpy_f16<F: F4>(o: *mut f32, p: f32, v: *const u16, hd: usize) {
    let ps = F::splat(p);
    let mut c = 0;
    while c < hd {
        // SAFETY: c + 8 <= hd.
        unsafe {
            let (vl, vh) = F::load_f16x8(v.add(c));
            F::load(o.add(c)).add(ps.mul(vl)).store(o.add(c));
            F::load(o.add(c + 4)).add(ps.mul(vh)).store(o.add(c + 4));
        }
        c += 8;
    }
}

// `x[i] = exp(x[i] - max) / Σ exp(x[j] - max)`: the max as a fold, the exps in lanes, the
// sum sequential (index order), then a multiply by its reciprocal.
#[inline(always)]
fn softmax<F: F4>(x: &mut [f32]) {
    let mx = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    exp_shifted::<F>(x, mx);
    let mut sum = 0f32;
    for &v in x.iter() {
        sum += v;
    }
    let inv = 1.0 / sum;
    let (chunks, tail) = x.as_chunks_mut::<4>();
    let vi = F::splat(inv);
    for c in chunks {
        // SAFETY: 4 values.
        unsafe { F::load(c.as_ptr()).mul(vi).store(c.as_mut_ptr()) };
    }
    for v in tail {
        *v *= inv;
    }
}

// `x[i] = ops::exp(x[i] - shift)` in lanes (bit for bit).
#[inline(always)]
pub(crate) fn exp_shifted<F: F4>(x: &mut [f32], shift: f32) {
    let sh = F::splat(shift);
    let (chunks, tail) = x.as_chunks_mut::<4>();
    for c in chunks {
        // SAFETY: 4 values.
        unsafe { F::load(c.as_ptr()).sub(sh).exp().store(c.as_mut_ptr()) };
    }
    for v in tail {
        *v = ops::exp(*v - shift);
    }
}

// `Σ_i ops::exp(x[i] - shift)`, the exps in lanes, the sum sequential in index order from
// -0 like `Iterator::sum` (bit for bit `x.iter().map(|&v| ops::exp(v - shift)).sum()`).
pub(crate) fn exp_sum(x: &[f32], shift: f32) -> f32 {
    exp_sum_with::<Best>(x, shift)
}

#[inline(always)]
fn exp_sum_with<F: F4>(x: &[f32], shift: f32) -> f32 {
    let sh = F::splat(shift);
    let (chunks, tail) = x.as_chunks::<4>();
    let mut sum = -0.0f32;
    for c in chunks {
        // SAFETY: 4 values.
        let e = unsafe { F::load(c.as_ptr()) }.sub(sh).exp().to_array();
        sum += e[0];
        sum += e[1];
        sum += e[2];
        sum += e[3];
    }
    for &v in tail {
        sum += ops::exp(v - shift);
    }
    sum
}

// Per-thread buffers of [`attend`].
#[derive(Debug, Default)]
pub(crate) struct AttnScratch {
    pub scores: Vec<f32>,
    /// `[query][head_dim]` outputs, query = (row - rows.start) · gqa + g
    pub out: Vec<f32>,
    qptr: Vec<*const f32>,
    keys: Vec<*const u16>,
    vals: Vec<*const u16>,
    // staged f32 rows of a key chunk (many queries)
    stage: Vec<f32>,
    rows16: Vec<F16Row>,
    rows32: Vec<F32Row>,
}

impl std::fmt::Debug for F16Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "F16Row")
    }
}

impl std::fmt::Debug for F32Row {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "F32Row")
    }
}

// SAFETY: the pointer vectors are only scratch (refilled by every call of the owning thread).
unsafe impl Send for AttnScratch {}

// Queries per call from which Q·K reads staged f32 key rows (converted once per key) instead
// of converting each key once per block of [`QK_BLOCK`] queries.
pub(crate) const QK_STAGE_QUERIES: usize = 8;
// Queries per call from which P·V reads staged f32 value rows.
pub(crate) const PV_STAGE_QUERIES: usize = 4;

// Attention of rows `rows` for KV head `kvh` (its `gqa` query heads) of layer `li`, with the
// lanes of this target. Output in `s.out[(row - r0) * gqa + g][head_dim]`.
pub(crate) fn attend(
    plan: &Plan,
    li: usize,
    kvh: usize,
    rows: std::ops::Range<usize>,
    gqa: usize,
    hd: usize,
    qkv_dim: usize,
    scale: f32,
    max_keys: usize,
    qkv: P<f32>,
    s: &mut AttnScratch,
) {
    attend_with::<Best>(plan, li, kvh, rows, gqa, hd, qkv_dim, scale, max_keys, qkv, s);
}

// [`attend`] with the lanes `F`.
pub(crate) fn attend_with<F: F4>(
    plan: &Plan,
    li: usize,
    kvh: usize,
    rows: std::ops::Range<usize>,
    gqa: usize,
    hd: usize,
    qkv_dim: usize,
    scale: f32,
    max_keys: usize,
    qkv: P<f32>,
    s: &mut AttnScratch,
) {
    assert!(hd.is_multiple_of(16), "head_dim {hd} must be a multiple of 16");
    let nr = rows.len();
    let nq = nr * gqa;
    let r0 = rows.start;
    s.scores.resize(nq * max_keys, 0.0);
    s.out.clear();
    s.out.resize(nq * hd, 0.0);
    s.qptr.clear();
    for r in rows.clone() {
        for g in 0..gqa {
            // q columns of row r are complete (previous barrier) and only read here
            s.qptr.push(qkv.at(r * qkv_dim + (kvh * gqa + g) * hd).cast_const());
        }
    }
    // the shared keys and values, in position order
    s.keys.clear();
    s.vals.clear();
    for run in &plan.shared {
        let b = &plan.blocks[run.block as usize];
        for j in 0..run.count as usize {
            // positions start + j of the block were written before this phase
            s.keys.push(b.at(li, 0, kvh, run.start as usize + j).cast_const());
            s.vals.push(b.at(li, 1, kvh, run.start as usize + j).cast_const());
        }
    }
    let shared_len = s.keys.len();
    let scores = s.scores.as_mut_ptr();
    let extra = |r: usize| &plan.extra[plan.extra_idx[r]..plan.extra_idx[r + 1]];
    let stage_qk = nq >= QK_STAGE_QUERIES;
    let stage_pv = nq >= PV_STAGE_QUERIES;
    if stage_qk || stage_pv {
        s.stage.resize(KEY_CHUNK * hd, 0.0);
    }
    let st = s.stage.as_mut_ptr();
    // 1. scores: shared keys (converted once per key or per block of queries), then the
    // per-row keys
    for (col, &k) in s.keys.iter().enumerate() {
        // SAFETY: key rows of hd values; score rows of max_keys >= shared_len; the stage holds
        // KEY_CHUNK >= 1 rows.
        unsafe {
            if stage_qk {
                stage::<F>(k, st, hd);
                score_queries::<F, F32Row>(&s.qptr, 0..nq, F32Row(st), hd, scale, scores, max_keys, col);
            } else {
                score_queries::<F, F16Row>(&s.qptr, 0..nq, F16Row(k), hd, scale, scores, max_keys, col);
            }
        }
    }
    let mut lens = [0usize; 64];
    for r in rows.clone() {
        let mut c = shared_len;
        for run in extra(r) {
            let b = &plan.blocks[run.block as usize];
            for j in 0..run.count as usize {
                let k = F16Row(b.at(li, 0, kvh, run.start as usize + j).cast_const());
                let q0 = (r - r0) * gqa;
                // SAFETY: as above; c < max_keys.
                unsafe { score_queries::<F, F16Row>(&s.qptr, q0..q0 + gqa, k, hd, scale, scores, max_keys, c) };
                c += 1;
            }
        }
        lens[(r - r0).min(63)] = c;
    }
    // 2. softmax (exp in lanes, sequential sum: fixed order)
    for r in rows.clone() {
        let n = if nr <= 64 { lens[r - r0] } else { shared_len + plan.row_len(r) };
        for g in 0..gqa {
            let qi = (r - r0) * gqa + g;
            softmax::<F>(&mut s.scores[qi * max_keys..qi * max_keys + n]);
        }
    }
    // 3. values: shared keys in chunks of KEY_CHUNK (all queries per chunk), then the per-row
    // keys (per output element the keys stay in position order)
    let out = s.out.as_mut_ptr();
    let mut k0 = 0;
    while k0 < shared_len {
        let k1 = (k0 + KEY_CHUNK).min(shared_len);
        // SAFETY: value rows of hd values; the stage holds KEY_CHUNK rows; scores of the
        // chunk's columns exist for every query.
        unsafe {
            if stage_pv {
                s.rows32.clear();
                for (i, &v) in s.vals[k0..k1].iter().enumerate() {
                    stage::<F>(v, st.add(i * hd), hd);
                    s.rows32.push(F32Row(st.add(i * hd)));
                }
                pv_all::<F, F32Row>(&s.rows32, k0, nq, scores, max_keys, out, hd, k0 == 0);
            } else {
                s.rows16.clear();
                s.rows16.extend(s.vals[k0..k1].iter().map(|&v| F16Row(v)));
                pv_all::<F, F16Row>(&s.rows16, k0, nq, scores, max_keys, out, hd, k0 == 0);
            }
        }
        k0 = k1;
    }
    for r in rows.clone() {
        let mut c = shared_len;
        for run in extra(r) {
            let b = &plan.blocks[run.block as usize];
            for j in 0..run.count as usize {
                let v = b.at(li, 1, kvh, run.start as usize + j).cast_const();
                for g in 0..gqa {
                    let qi = (r - r0) * gqa + g;
                    // SAFETY: score (qi, c) exists; output row qi has hd values.
                    unsafe { axpy_f16::<F>(out.add(qi * hd), *scores.add(qi * max_keys + c), v, hd) };
                }
                c += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use lmk_num::LossyFrom;

    use super::*;
    use crate::forward::KeyRun;
    use crate::kv::{KvBlock, KvRef, f16_bits, f16_row, f16_to_f32};

    /// The scalar formulation this module must reproduce bit for bit (the attention before
    /// the SIMD rewrite).
    fn attend_ref(
        plan: &Plan,
        li: usize,
        kvh: usize,
        rows: std::ops::Range<usize>,
        gqa: usize,
        hd: usize,
        qkv_dim: usize,
        scale: f32,
        max_keys: usize,
        qkv: &[f32],
    ) -> Vec<f32> {
        const DB: usize = 16;
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            let mut acc = [0f32; 8];
            for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
                for l in 0..8 {
                    acc[l] += ca[l] * cb[l];
                }
            }
            ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
        }
        let nr = rows.len();
        let nq = nr * gqa;
        let r0 = rows.start;
        let mut kbuf = vec![0f32; hd];
        let mut scores = vec![0f32; nq * max_keys];
        let mut out = vec![0f32; nq * hd];
        let qptr = |r: usize, g: usize| &qkv[r * qkv_dim + (kvh * gqa + g) * hd..][..hd];
        let key = |run: &KeyRun, j: usize, kv: usize| -> &[u16] {
            let b = &plan.blocks[run.block as usize];
            // SAFETY: test blocks hold the positions.
            unsafe { std::slice::from_raw_parts(b.at(li, kv, kvh, run.start as usize + j), hd) }
        };
        let shared_len: usize = plan.shared.iter().map(|r| r.count as usize).sum();
        let mut col = 0;
        for run in &plan.shared {
            for j in 0..run.count as usize {
                f16_row(key(run, j, 0), &mut kbuf);
                for r in rows.clone() {
                    for g in 0..gqa {
                        scores[((r - r0) * gqa + g) * max_keys + col] = dot(qptr(r, g), &kbuf) * scale;
                    }
                }
                col += 1;
            }
        }
        let mut lens = vec![0usize; nr];
        for r in rows.clone() {
            let mut c = shared_len;
            for run in &plan.extra[plan.extra_idx[r]..plan.extra_idx[r + 1]] {
                for j in 0..run.count as usize {
                    f16_row(key(run, j, 0), &mut kbuf);
                    for g in 0..gqa {
                        scores[((r - r0) * gqa + g) * max_keys + c] = dot(qptr(r, g), &kbuf) * scale;
                    }
                    c += 1;
                }
            }
            lens[r - r0] = c;
        }
        for r in rows.clone() {
            for g in 0..gqa {
                let qi = (r - r0) * gqa + g;
                let sc = &mut scores[qi * max_keys..qi * max_keys + lens[r - r0]];
                let mx = sc.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let mut sum = 0f32;
                for v in sc.iter_mut() {
                    *v = ops::exp(*v - mx);
                    sum += *v;
                }
                let inv = 1.0 / sum;
                for v in sc.iter_mut() {
                    *v *= inv;
                }
            }
        }
        for db in (0..hd).step_by(DB) {
            let mut col = 0;
            for run in &plan.shared {
                for j in 0..run.count as usize {
                    let src = &key(run, j, 1)[db..db + DB];
                    let v: Vec<f32> = src.iter().map(|&x| f16_to_f32(x)).collect();
                    for qi in 0..nq {
                        let p = scores[qi * max_keys + col];
                        for (ov, &vv) in out[qi * hd + db..qi * hd + db + DB].iter_mut().zip(&v) {
                            *ov += p * vv;
                        }
                    }
                    col += 1;
                }
            }
        }
        for r in rows.clone() {
            let mut c = shared_len;
            for run in &plan.extra[plan.extra_idx[r]..plan.extra_idx[r + 1]] {
                for j in 0..run.count as usize {
                    f16_row(key(run, j, 1), &mut kbuf);
                    for g in 0..gqa {
                        let qi = (r - r0) * gqa + g;
                        let p = scores[qi * max_keys + c];
                        for (yv, &xv) in out[qi * hd..(qi + 1) * hd].iter_mut().zip(&kbuf) {
                            *yv += p * xv;
                        }
                    }
                    c += 1;
                }
            }
        }
        out
    }

    /// The lane exp equals `ops::exp` bit for bit (random values over the whole clamp range
    /// and beyond, the clamp and cut-off edges, integers, halves).
    #[test]
    fn lane_exp_is_ops_exp() {
        let mut rng = Rng(12345);
        let tiny = f32::MIN_POSITIVE;
        let mut xs: Vec<f32> = vec![
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 88.7, 88.69, 88.71, 100.0, -87.3, -87.29, -87.31, -100.0, -1e30, 1e30,
            tiny, -tiny, 1e-40, -1e-40,
        ];
        for i in -200..200 {
            xs.push(f32::lossy_from(i) * 0.5);
        }
        for _ in 0..200_000 {
            xs.push(rng.f(95.0));
        }
        for _ in 0..20_000 {
            xs.push(rng.f(2.0));
        }
        while !xs.len().is_multiple_of(4) {
            xs.push(0.25);
        }
        let check = |got: &[f32]| {
            for (x, g) in xs.iter().zip(got) {
                assert_eq!(g.to_bits(), ops::exp(*x).to_bits(), "exp({x:e})");
            }
        };
        let mut a = xs.clone();
        exp_shifted::<Best>(&mut a, 0.0);
        check(&a);
        let mut b = xs.clone();
        exp_shifted::<Scalar>(&mut b, 0.0);
        check(&b);
        // the head's sums, with every tail length
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 255, 256, 1001] {
            let x = &xs[3..3 + n];
            for shift in [0.0f32, 3.5, -2.0] {
                let want: f32 = x.iter().map(|&v| ops::exp(v - shift)).sum();
                assert_eq!(exp_sum(x, shift).to_bits(), want.to_bits(), "n {n} shift {shift}");
            }
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self, amp: f32) -> f32 {
            let mant = u32::try_from(self.next() >> 40).expect("24 bits");
            (f32::lossy_from(mant) / 16_777_216.0 * 2.0 - 1.0) * amp
        }
        fn below(&mut self, n: usize) -> usize {
            usize::try_from(self.next() % u64::try_from(n).unwrap()).unwrap()
        }
    }

    /// Random KV blocks, shared runs (several blocks, partial ranges) and per-row suffixes,
    /// queries with large and tiny values (f16 subnormals in K/V): the SIMD lanes of this
    /// target and the portable lanes give the scalar formulation's bits.
    #[test]
    fn attention_matches_the_scalar_formulation_bitwise() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (layers, kv_heads, hd) = (2usize, 3usize, 128usize);
        for case in 0..60 {
            let gqa = 1 + case % 4;
            let nblocks = 1 + rng.below(4);
            let mut blocks: Vec<KvBlock> = (0..nblocks)
                .map(|_| {
                    let len = 1 + rng.below(if case % 7 == 0 { 300 } else { 40 });
                    let mut b = KvBlock::new(layers, kv_heads, hd, len);
                    let amp = if case % 5 == 0 { 1e-6 } else { 3.0 };
                    for l in 0..layers {
                        for kv in 0..2 {
                            for h in 0..kv_heads {
                                for p in 0..len {
                                    let r = KvRef::of_mut(&mut b);
                                    for d in 0..hd {
                                        // SAFETY: inside the block.
                                        unsafe { *r.at(l, kv, h, p).add(d) = f16_bits(rng.f(amp)) };
                                    }
                                }
                            }
                        }
                    }
                    b
                })
                .collect();
            let mut plan = Plan::default();
            plan.clear();
            for b in &mut blocks {
                plan.blocks.push(KvRef::of_mut(b));
            }
            let nr = 1 + rng.below(if case % 3 == 0 { 9 } else { 3 });
            for _ in 0..rng.below(4) {
                let bi = rng.below(nblocks);
                let len = blocks[bi].len;
                let start = rng.below(len);
                let count = 1 + rng.below(len - start);
                plan.shared.push(KeyRun {
                    block: u32::try_from(bi).unwrap(),
                    start: u32::try_from(start).unwrap(),
                    count: u32::try_from(count).unwrap(),
                });
            }
            for _ in 0..nr {
                for _ in 0..rng.below(4) {
                    let bi = rng.below(nblocks);
                    let len = blocks[bi].len;
                    let start = rng.below(len);
                    plan.extra.push(KeyRun {
                        block: u32::try_from(bi).unwrap(),
                        start: u32::try_from(start).unwrap(),
                        count: 1,
                    });
                }
                if plan.extra.len() == *plan.extra_idx.last().unwrap() && plan.shared.is_empty() {
                    plan.extra.push(KeyRun { block: 0, start: 0, count: 1 }); // at least one key
                }
                plan.extra_idx.push(plan.extra.len());
            }
            plan.m = nr;
            let heads = kv_heads * gqa;
            let qkv_dim = (heads + 2 * kv_heads) * hd;
            let qamp = if case % 4 == 0 { 40.0 } else { 1.0 };
            let qkv: Vec<f32> = (0..nr * qkv_dim).map(|_| rng.f(qamp)).collect();
            let max_keys = plan.shared.iter().map(|r| r.count as usize).sum::<usize>()
                + (0..nr).map(|r| plan.row_len(r)).max().unwrap_or(0);
            let scale = 1.0 / f32::lossy_from(hd).sqrt();
            let li = rng.below(layers);
            let kvh = rng.below(kv_heads);
            let want = attend_ref(&plan, li, kvh, 0..nr, gqa, hd, qkv_dim, scale, max_keys, &qkv);
            let qp = P(qkv.as_ptr().cast_mut());
            let mut s = AttnScratch::default();
            attend(&plan, li, kvh, 0..nr, gqa, hd, qkv_dim, scale, max_keys, qp, &mut s);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&s.out), bits(&want), "case {case} (lanes of this target)");
            attend_with::<Scalar>(&plan, li, kvh, 0..nr, gqa, hd, qkv_dim, scale, max_keys, qp, &mut s);
            assert_eq!(bits(&s.out), bits(&want), "case {case} (portable lanes)");
            // a row range that does not start at 0
            if nr > 1 {
                let want = attend_ref(&plan, li, kvh, 1..nr, gqa, hd, qkv_dim, scale, max_keys, &qkv);
                attend(&plan, li, kvh, 1..nr, gqa, hd, qkv_dim, scale, max_keys, qp, &mut s);
                assert_eq!(bits(&s.out), bits(&want), "case {case} rows 1..");
            }
        }
    }

    /// Timing (not a check): `cargo test --release -p lmk-model --lib attn_speed -- --ignored
    /// --nocapture` (also as wasm32-wasip1 in Node). One layer's attention (8 KV heads, gqa 2)
    /// over a context of n keys in one run, per decode row 2 suffix keys; ms per 28 layers.
    #[test]
    #[ignore = "timing benchmark"]
    fn attn_speed() {
        let mut rng = Rng(7);
        let (kv_heads, gqa, hd) = (8usize, 2usize, 128usize);
        for &n in &[64usize, 330, 1024] {
            for &nr in &[1usize, 8] {
                let mut ctx = KvBlock::new(1, kv_heads, hd, n);
                let mut suf = KvBlock::new(1, kv_heads, hd, 2 * nr);
                for b in [&mut ctx, &mut suf] {
                    let len = b.len;
                    let r = KvRef::of_mut(b);
                    for kv in 0..2 {
                        for h in 0..kv_heads {
                            for p in 0..len {
                                for d in 0..hd {
                                    // SAFETY: inside the block.
                                    unsafe { *r.at(0, kv, h, p).add(d) = f16_bits(rng.f(2.0)) };
                                }
                            }
                        }
                    }
                }
                let mut plan = Plan::default();
                plan.clear();
                plan.blocks.push(KvRef::of_mut(&mut ctx));
                plan.blocks.push(KvRef::of_mut(&mut suf));
                plan.shared.push(KeyRun { block: 0, start: 0, count: u32::try_from(n).unwrap() });
                for r in 0..nr {
                    plan.extra.push(KeyRun { block: 1, start: u32::try_from(2 * r).unwrap(), count: 2 });
                    plan.extra_idx.push(plan.extra.len());
                }
                plan.m = nr;
                let qkv_dim = (kv_heads * gqa + 2 * kv_heads) * hd;
                let qkv: Vec<f32> = (0..nr * qkv_dim).map(|_| rng.f(1.0)).collect();
                let qp = P(qkv.as_ptr().cast_mut());
                let max_keys = n + 2;
                let scale = 1.0 / f32::lossy_from(hd).sqrt();
                let mut s = AttnScratch::default();
                let time = |f: &mut dyn FnMut()| {
                    let mut best = f64::INFINITY;
                    for _ in 0..7 {
                        let t = std::time::Instant::now();
                        for _ in 0..4 {
                            f();
                        }
                        best = best.min(t.elapsed().as_secs_f64() / 4.0);
                    }
                    best * 28.0 * 1e3 // ms per 28 layers
                };
                let new = time(&mut || {
                    for kvh in 0..kv_heads {
                        attend(&plan, 0, kvh, 0..nr, gqa, hd, qkv_dim, scale, max_keys, qp, &mut s);
                    }
                });
                let old = time(&mut || {
                    for kvh in 0..kv_heads {
                        std::hint::black_box(attend_ref(&plan, 0, kvh, 0..nr, gqa, hd, qkv_dim, scale, max_keys, &qkv));
                    }
                });
                println!("ctx {n:5} M={nr}: new {new:7.2} ms/step, old {old:7.2} ms/step (28 layers, 1 thread)");
            }
        }
    }
}

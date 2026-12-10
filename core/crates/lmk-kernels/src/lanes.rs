//! Explicit 4-lane versions of the RMSNorm and activation-quantisation loops (aarch64 NEON),
//! bit-identical to the scalar formulations they replace (`*_scalar`, kept as the reference
//! and used on other targets):
//!
//! * `sum_squares`: 8 partial sums (`acc[l] += v·v` over chunks of 8), added in lane order
//!   from -0, then the tail;
//! * `scale_mul`: `out[i] = (x[i]·r)·(w_offset + w[i])`;
//! * `absmax`: `max |x[i]|` from 0 (NaN ignored, like `f32::max`);
//! * `quant_round`: `q[i] = round_ties_even(x[i]·inv)` clamped to ±127 (NaN → 0), returns `Σ q`.
//!
//! LLVM vectorises some of the scalar loops on its own (after LTO, and not on every target);
//! these make the vector code explicit (one load per 4 values, no scalar tails inside a
//! group).

use lmk_num::SaturatingFrom;

// Σ x² (8 partial sums, see the module docs).
#[inline]
pub(crate) fn sum_squares(x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    return unsafe { neon::sum_squares(x) };
    #[cfg(not(target_arch = "aarch64"))]
    sum_squares_scalar(x)
}

// `out[i] = (x[i] · r) · (w_offset + w[i])`.
#[inline]
pub(crate) fn scale_mul(x: &[f32], w: &[f32], r: f32, w_offset: f32, out: &mut [f32]) {
    assert!(x.len() == w.len() && x.len() == out.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON; equal lengths checked.
    return unsafe { neon::scale_mul(x, w, r, w_offset, out) };
    #[cfg(not(target_arch = "aarch64"))]
    scale_mul_scalar(x, w, r, w_offset, out);
}

// `max |x[i]|` (0 for an empty slice; NaN ignored).
#[inline]
pub(crate) fn absmax(x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON.
    return unsafe { neon::absmax(x) };
    #[cfg(not(target_arch = "aarch64"))]
    absmax_scalar(x)
}

// Rounds `x[i] · inv` into `q`, returns `Σ q`.
#[inline]
pub(crate) fn quant_round(x: &[f32], inv: f32, q: &mut [i8]) -> i32 {
    assert_eq!(x.len(), q.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON; lengths checked.
    return unsafe { neon::quant_round(x, inv, q) };
    #[cfg(not(target_arch = "aarch64"))]
    quant_round_scalar(x, inv, q)
}

// The scalar reference of [`sum_squares`].
#[cfg(any(test, not(target_arch = "aarch64")))]
fn sum_squares_scalar(x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (chunks, tail) = x.as_chunks::<8>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += v * v;
        }
    }
    let mut s: f32 = acc.iter().sum();
    for &v in tail {
        s += v * v;
    }
    s
}

// The scalar reference of [`scale_mul`].
#[cfg(any(test, not(target_arch = "aarch64")))]
fn scale_mul_scalar(x: &[f32], w: &[f32], r: f32, w_offset: f32, out: &mut [f32]) {
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * (w_offset + g);
    }
}

// The scalar reference of [`absmax`].
#[cfg(any(test, not(target_arch = "aarch64")))]
fn absmax_scalar(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |a, &v| a.max(v.abs()))
}

#[inline(always)]
fn round1(v: f32, inv: f32) -> i8 {
    i8::saturating_from((v * inv).round_ties_even().clamp(-127.0, 127.0))
}

// The scalar reference of [`quant_round`].
#[cfg(any(test, not(target_arch = "aarch64")))]
fn quant_round_scalar(x: &[f32], inv: f32, q: &mut [i8]) -> i32 {
    let mut sum = 0i32;
    for (d, &v) in q.iter_mut().zip(x) {
        let r = round1(v, inv);
        *d = r;
        sum += i32::from(r);
    }
    sum
}

// The 8 partial sums in lane order from -0 (`Iterator::sum`), then the tail.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn finish_squares(acc: [f32; 8], tail: &[f32]) -> f32 {
    let mut s = -0.0f32;
    for a in acc {
        s += a;
    }
    for &v in tail {
        s += v * v;
    }
    s
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::{
        float32x4_t, int32x4_t, vabsq_f32, vaddq_f32, vaddq_s32, vaddvq_s32, vcombine_s8, vcombine_s16, vcvtq_s32_f32,
        vdupq_n_f32, vdupq_n_s32, vgetq_lane_f32, vld1q_f32, vmaxnmq_f32, vmaxq_f32, vminq_f32, vmulq_f32, vqmovn_s16,
        vqmovn_s32, vrndnq_f32, vst1q_f32, vst1q_s8,
    };

    use super::{finish_squares, round1};

    #[inline]
    pub(super) unsafe fn sum_squares(x: &[f32]) -> f32 {
        let (chunks, tail) = x.as_chunks::<8>();
        // SAFETY: NEON baseline; 8 values per chunk.
        unsafe {
            let mut lo = vdupq_n_f32(0.0);
            let mut hi = vdupq_n_f32(0.0);
            for c in chunks {
                let a = vld1q_f32(c.as_ptr());
                let b = vld1q_f32(c.as_ptr().add(4));
                lo = vaddq_f32(lo, vmulq_f32(a, a));
                hi = vaddq_f32(hi, vmulq_f32(b, b));
            }
            let mut acc = [0f32; 8];
            vst1q_f32(acc.as_mut_ptr(), lo);
            vst1q_f32(acc.as_mut_ptr().add(4), hi);
            finish_squares(acc, tail)
        }
    }

    #[inline]
    pub(super) unsafe fn scale_mul(x: &[f32], w: &[f32], r: f32, w_offset: f32, out: &mut [f32]) {
        let n4 = x.len() / 4 * 4;
        // SAFETY: NEON baseline; i + 4 <= len of all three.
        unsafe {
            let (vr, vo) = (vdupq_n_f32(r), vdupq_n_f32(w_offset));
            let mut i = 0;
            while i < n4 {
                let v = vld1q_f32(x.as_ptr().add(i));
                let g = vld1q_f32(w.as_ptr().add(i));
                vst1q_f32(out.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(v, vr), vaddq_f32(vo, g)));
                i += 4;
            }
        }
        for j in n4..x.len() {
            out[j] = x[j] * r * (w_offset + w[j]);
        }
    }

    #[inline]
    pub(super) unsafe fn absmax(x: &[f32]) -> f32 {
        let (chunks, tail) = x.as_chunks::<4>();
        // SAFETY: NEON baseline; 4 values per chunk. maxNum ignores a NaN operand.
        let mut a = unsafe {
            let mut m = vdupq_n_f32(0.0);
            for c in chunks {
                m = vmaxnmq_f32(m, vabsq_f32(vld1q_f32(c.as_ptr())));
            }
            vgetq_lane_f32::<0>(m).max(vgetq_lane_f32::<1>(m)).max(vgetq_lane_f32::<2>(m)).max(vgetq_lane_f32::<3>(m))
        };
        for &v in tail {
            a = a.max(v.abs());
        }
        a
    }

    #[inline(always)]
    unsafe fn round4(v: float32x4_t, inv: float32x4_t) -> int32x4_t {
        // SAFETY: NEON baseline. Round ties to even, clamp (NaN stays NaN), truncate (NaN → 0).
        unsafe {
            let n = vrndnq_f32(vmulq_f32(v, inv));
            let c = vminq_f32(vmaxq_f32(n, vdupq_n_f32(-127.0)), vdupq_n_f32(127.0));
            vcvtq_s32_f32(c)
        }
    }

    #[inline]
    pub(super) unsafe fn quant_round(x: &[f32], inv: f32, q: &mut [i8]) -> i32 {
        let n16 = x.len() / 16 * 16;
        // SAFETY: NEON baseline; i + 16 <= len of x and q.
        let mut s = unsafe {
            let vi = vdupq_n_f32(inv);
            let mut sum = vdupq_n_s32(0);
            let mut i = 0;
            while i < n16 {
                let p = x.as_ptr().add(i);
                let a = round4(vld1q_f32(p), vi);
                let b = round4(vld1q_f32(p.add(4)), vi);
                let c = round4(vld1q_f32(p.add(8)), vi);
                let d = round4(vld1q_f32(p.add(12)), vi);
                sum = vaddq_s32(sum, vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d)));
                let ab = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
                let cd = vcombine_s16(vqmovn_s32(c), vqmovn_s32(d));
                vst1q_s8(q.as_mut_ptr().add(i), vcombine_s8(vqmovn_s16(ab), vqmovn_s16(cd)));
                i += 16;
            }
            vaddvq_s32(sum)
        };
        for j in n16..x.len() {
            let r = round1(x[j], inv);
            q[j] = r;
            s += i32::from(r);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use lmk_num::LossyFrom;

    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self, amp: f32) -> f32 {
            let mant = u32::try_from(self.next() >> 40).expect("top 24 bits fit in u32");
            (f32::lossy_from(mant) / 16_777_216.0 * 2.0 - 1.0) * amp
        }
    }

    /// Every lane function equals its scalar reference bit for bit: random rows of every
    /// length 0..70 and 1024, values from tiny to large, exact .5 ties after scaling, zeros of
    /// both signs, NaN.
    #[test]
    fn lanes_equal_the_scalar_references() {
        let mut rng = Rng(0xDEAD_BEEF);
        let mut lens: Vec<usize> = (0..70).collect();
        lens.extend([128, 1024, 3072]);
        for (case, &n) in lens.iter().cycle().take(600).enumerate() {
            let amp = [1e-30f32, 1e-3, 1.0, 50.0, 3e4][case % 5];
            let mut x: Vec<f32> = (0..n).map(|_| rng.f(amp)).collect();
            if case % 7 == 0 && n > 3 {
                x[1] = -0.0;
                x[2] = 0.0;
                x[n - 1] = 127.5; // a tie at inv = 1
            }
            if case % 11 == 0 && n > 5 {
                x[4] = f32::NAN;
            }
            let w: Vec<f32> = (0..n).map(|_| rng.f(2.0)).collect();
            // Canonicalize any NaN payload before bit comparison across SIMD and scalar backends.
            let key = |f: f32| if f.is_nan() { u32::MAX } else { f.to_bits() };
            let bits = |v: &[f32]| v.iter().map(|&f| key(f)).collect::<Vec<_>>();
            assert_eq!(key(sum_squares(&x)), key(sum_squares_scalar(&x)), "sum_squares n {n}");
            assert_eq!(absmax(&x).to_bits(), absmax_scalar(&x).to_bits(), "absmax n {n}");
            for off in [0.0f32, 1.0] {
                let r = 0.37f32;
                let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
                scale_mul(&x, &w, r, off, &mut a);
                scale_mul_scalar(&x, &w, r, off, &mut b);
                assert_eq!(bits(&a), bits(&b), "scale_mul n {n}");
            }
            let am = absmax_scalar(&x);
            for inv in [if am > 0.0 { 127.0 / am } else { 0.0 }, 1.0, 0.5] {
                let (mut qa, mut qb) = (vec![0i8; n], vec![0i8; n]);
                let sa = quant_round(&x, inv, &mut qa);
                let sb = quant_round_scalar(&x, inv, &mut qb);
                assert_eq!((sa, &qa), (sb, &qb), "quant_round n {n} inv {inv}");
            }
        }
    }
}

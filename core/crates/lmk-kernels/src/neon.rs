//! aarch64 NEON + dotprod (`sdot`, FEAT_DotProd: Cortex-A55/A76 and later, so every Pixel
//! since the 4) panel kernels. No i8mm (`smmla`) path: Pixel 7-class cores (X1/A78) lack it.
//!
//! int4: packed 4x4 layout matching the scalar reference. One 16-byte activation load covers two
//! load covers two 8-column chunks; `vdotq_laneq_s32::<L>` broadcasts its 4-byte lane `L`
//! (lanes 0/1: low/high nibbles of the first chunk, lanes 2/3: the second chunk), so each
//! 32-bit accumulator lane is one weight row. int8: the stored bytes `u = q + 128` are flipped
//! back to signed `q` (`eor 0x80`) and fed to `sdot` directly. f32 epilogue is `vmulq` then
//! `vaddq` (no FMA), the same operation order as the scalar reference, so results are
//! bit-identical.

use core::arch::aarch64::{
    float32x4_t, vaddq_f32, vandq_u8, vcvtq_f32_s32, vdotq_laneq_s32, vdupq_n_f32, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8,
    veorq_u8, vld1q_f32, vld1q_s8, vld1q_u8, vmulq_f32, vreinterpretq_s8_u8, vshrq_n_u8, vst1q_f32,
};

use crate::acts::ActsView;
use crate::packed::{NR, PanelGeom, cast_f32_aligned};

// True when the CPU has the dot-product extension.
pub(crate) fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

// int4 panel; see [`crate::backend::PanelKernel`] for the safety contract. Additionally
// requires the `dotprod` CPU feature ([`available`]).
pub(crate) unsafe fn panel(
    panel: *const u8,
    scales: *const f32,
    geom: &PanelGeom,
    acts: &ActsView,
    m0: usize,
    mr: usize,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
) {
    // SAFETY: forwarded contract; dotprod checked by the backend selection.
    unsafe {
        match mr {
            1 => kern::<1>(panel, scales, geom, acts, m0, out, ldo, nvalid),
            2 => kern::<2>(panel, scales, geom, acts, m0, out, ldo, nvalid),
            3 => kern::<3>(panel, scales, geom, acts, m0, out, ldo, nvalid),
            _ => kern::<4>(panel, scales, geom, acts, m0, out, ldo, nvalid),
        }
    }
}

#[inline(always)]
unsafe fn store(out: *mut f32, ldo: usize, i: usize, lo: float32x4_t, hi: float32x4_t, nvalid: usize) {
    // SAFETY: the caller guarantees `nvalid` writable f32 at row `i`.
    unsafe {
        let dst = out.add(i * ldo);
        if nvalid == NR {
            vst1q_f32(dst, lo);
            vst1q_f32(dst.add(4), hi);
        } else {
            let mut tmp = [0f32; NR];
            vst1q_f32(tmp.as_mut_ptr(), lo);
            vst1q_f32(tmp.as_mut_ptr().add(4), hi);
            core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, nvalid);
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn kern<const MR: usize>(
    panel: *const u8,
    scales: *const f32,
    geom: &PanelGeom,
    acts: &ActsView,
    m0: usize,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
) {
    let (k, group, groups) = (geom.k, geom.group, geom.groups());
    let x8 = acts.q;
    let mask = vdupq_n_u8(0x0F);
    let mut facc = [[vdupq_n_f32(0.0); 2]; MR];
    let mut p = panel;
    // SAFETY: loads stay inside the panel and activation rows m0..m0+MR; stores inside the
    // caller-provided output rows.
    unsafe {
        for g in 0..groups {
            let s0 = vld1q_f32(scales.add(g * NR));
            let s1 = vld1q_f32(scales.add(g * NR + 4));
            let mut acc = [[vdupq_n_s32(0); 2]; MR];
            for (i, a) in acc.iter_mut().enumerate() {
                let cv = vdupq_n_s32(*acts.corr.add((m0 + i) * groups + g));
                *a = [cv, cv];
            }
            // group is a multiple of 16: chunk pairs
            for c2 in 0..group / 16 {
                let mut x = [vdupq_n_s8(0); MR];
                for (i, xv) in x.iter_mut().enumerate() {
                    *xv = vld1q_s8(x8.add((m0 + i) * k + g * group + 16 * c2));
                }
                let w0 = vld1q_u8(p);
                let w1 = vld1q_u8(p.add(16));
                let w2 = vld1q_u8(p.add(32));
                let w3 = vld1q_u8(p.add(48));
                p = p.add(8 * NR);
                let l0 = vreinterpretq_s8_u8(vandq_u8(w0, mask));
                let h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(w0));
                let l1 = vreinterpretq_s8_u8(vandq_u8(w1, mask));
                let h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(w1));
                let l2 = vreinterpretq_s8_u8(vandq_u8(w2, mask));
                let h2 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(w2));
                let l3 = vreinterpretq_s8_u8(vandq_u8(w3, mask));
                let h3 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(w3));
                for (a, &xv) in acc.iter_mut().zip(&x) {
                    a[0] = vdotq_laneq_s32::<0>(a[0], l0, xv);
                    a[1] = vdotq_laneq_s32::<0>(a[1], l1, xv);
                    a[0] = vdotq_laneq_s32::<1>(a[0], h0, xv);
                    a[1] = vdotq_laneq_s32::<1>(a[1], h1, xv);
                    a[0] = vdotq_laneq_s32::<2>(a[0], l2, xv);
                    a[1] = vdotq_laneq_s32::<2>(a[1], l3, xv);
                    a[0] = vdotq_laneq_s32::<3>(a[0], h2, xv);
                    a[1] = vdotq_laneq_s32::<3>(a[1], h3, xv);
                }
            }
            for (i, (a, f)) in acc.iter().zip(facc.iter_mut()).enumerate() {
                let xs = vdupq_n_f32(*acts.scale.add((m0 + i) * groups + g));
                f[0] = vaddq_f32(f[0], vmulq_f32(vmulq_f32(vcvtq_f32_s32(a[0]), s0), xs));
                f[1] = vaddq_f32(f[1], vmulq_f32(vmulq_f32(vcvtq_f32_s32(a[1]), s1), xs));
            }
        }
        for (i, f) in facc.iter().enumerate() {
            store(out, ldo, i, f[0], f[1], nvalid);
        }
    }
}

// int8 panel; see [`crate::backend::PanelKernel`] (`acts.group == k`). Requires dotprod.
pub(crate) unsafe fn panel_q8(
    panel: *const u8,
    k: usize,
    acts: &ActsView,
    m0: usize,
    mr: usize,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
) {
    // SAFETY: forwarded contract.
    unsafe {
        let mut i = 0;
        while i < mr {
            if mr - i >= 4 {
                kern_q8::<4>(panel, k, acts, m0 + i, out.add(i * ldo), ldo, nvalid);
                i += 4;
            } else if mr - i >= 2 {
                kern_q8::<2>(panel, k, acts, m0 + i, out.add(i * ldo), ldo, nvalid);
                i += 2;
            } else {
                kern_q8::<1>(panel, k, acts, m0 + i, out.add(i * ldo), ldo, nvalid);
                i += 1;
            }
        }
    }
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn kern_q8<const MR: usize>(
    panel: *const u8,
    k: usize,
    acts: &ActsView,
    m0: usize,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
) {
    let flip = vdupq_n_u8(0x80);
    // SAFETY: loads stay inside the panel (32 + 8k bytes; k multiple of 16) and activation
    // rows m0..m0+MR.
    unsafe {
        let mut p = panel.add(4 * NR);
        let mut acc = [[vdupq_n_s32(0); 2]; MR];
        for c4 in 0..k / 16 {
            let mut x = [vdupq_n_s8(0); MR];
            for (i, xv) in x.iter_mut().enumerate() {
                *xv = vld1q_s8(acts.q.add((m0 + i) * k + 16 * c4));
            }
            // Stream weight vectors in 2-register pairs per 4-byte lane so live NEON registers
            // stay at 2*MR (acc) + MR (x) + 2 (w0,w1) + 1 (flip) = 15/32 for MR=4 (zero spills).
            let w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p), flip));
            let w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p.add(16)), flip));
            for (a, &xv) in acc.iter_mut().zip(&x) {
                a[0] = vdotq_laneq_s32::<0>(a[0], w0, xv);
                a[1] = vdotq_laneq_s32::<0>(a[1], w1, xv);
            }
            let w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p.add(32)), flip));
            let w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p.add(48)), flip));
            for (a, &xv) in acc.iter_mut().zip(&x) {
                a[0] = vdotq_laneq_s32::<1>(a[0], w0, xv);
                a[1] = vdotq_laneq_s32::<1>(a[1], w1, xv);
            }
            let w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p.add(64)), flip));
            let w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p.add(80)), flip));
            for (a, &xv) in acc.iter_mut().zip(&x) {
                a[0] = vdotq_laneq_s32::<2>(a[0], w0, xv);
                a[1] = vdotq_laneq_s32::<2>(a[1], w1, xv);
            }
            let w0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p.add(96)), flip));
            let w1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(p.add(112)), flip));
            for (a, &xv) in acc.iter_mut().zip(&x) {
                a[0] = vdotq_laneq_s32::<3>(a[0], w0, xv);
                a[1] = vdotq_laneq_s32::<3>(a[1], w1, xv);
            }
            p = p.add(16 * NR);
        }
        // Defer scale loads until the epilogue so they don't occupy registers in the inner loop.
        let s0 = vld1q_f32(cast_f32_aligned(panel));
        let s1 = vld1q_f32(cast_f32_aligned(panel.add(16)));
        for (i, a) in acc.iter().enumerate() {
            let xs = vdupq_n_f32(*acts.scale.add(m0 + i));
            let y0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(a[0]), s0), xs);
            let y1 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(a[1]), s1), xs);
            store(out, ldo, i, y0, y1, nvalid);
        }
    }
}

//! Portable panel kernels (plain Rust on the packed layouts). The fallback on targets without
//! a SIMD backend (x86 native: regression/benchmark baseline only) and an executable
//! specification of the packed layouts + offset corrections that the SIMD kernels implement.

use lmk_num::LossyFrom;

use crate::acts::ActsView;
use crate::packed::{NR, PanelGeom};

// int4 panel; see [`crate::backend::PanelKernel`] for the safety contract.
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
    // SAFETY: the caller guarantees the weight block and the scales, and that the activation
    // rows m0..m0+mr exist.
    let (p, sc) = unsafe {
        (
            std::slice::from_raw_parts(panel, geom.panel_stride - geom.weights_off),
            std::slice::from_raw_parts(scales, geom.groups() * NR),
        )
    };
    let (k, group, groups) = (geom.k, geom.group, geom.groups());
    let gs = 4 * group; // weight bytes per group (8 rows x group/2)
    for i in 0..mr {
        let m = m0 + i;
        // SAFETY: as above.
        let (x, corr, xs) = unsafe {
            (
                std::slice::from_raw_parts(acts.q.add(m * k), k),
                std::slice::from_raw_parts(acts.corr.add(m * groups), groups),
                std::slice::from_raw_parts(acts.scale.add(m * groups), groups),
            )
        };
        let mut facc = [0f32; NR];
        for g in 0..groups {
            let blk = &p[g * gs..(g + 1) * gs];
            let mut isum = [corr[g]; NR];
            for c in 0..group / 8 {
                let xg = &x[g * group + 8 * c..][..8];
                let chunk = &blk[4 * NR * c..][..4 * NR];
                for (slot, acc) in isum.iter_mut().enumerate() {
                    let w = &chunk[4 * slot..4 * slot + 4];
                    let mut s = 0i32;
                    for j in 0..4 {
                        s += i32::from(w[j] & 0x0F) * i32::from(xg[j]) + i32::from(w[j] >> 4) * i32::from(xg[4 + j]);
                    }
                    *acc += s;
                }
            }
            for (slot, f) in facc.iter_mut().enumerate() {
                *f += (f32::lossy_from(isum[slot]) * sc[g * NR + slot]) * xs[g];
            }
        }
        for (slot, &f) in facc.iter().enumerate().take(nvalid) {
            // SAFETY: the caller guarantees `nvalid` writable f32 per output row.
            unsafe { *out.add(i * ldo + slot) = f };
        }
    }
}

// int8 panel (`acts.group == k`); see [`crate::backend::PanelKernel`].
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
    // SAFETY: the caller guarantees the panel (32 + 8k bytes) and activation rows exist.
    let p = unsafe { std::slice::from_raw_parts(panel, 4 * NR + NR * k) };
    for i in 0..mr {
        let m = m0 + i;
        let (x, corr, xs) = {
            // SAFETY: caller guarantees `acts` holds `>= m + 1` rows of length `k`, plus valid `corr`/`scale`.
            unsafe { (std::slice::from_raw_parts(acts.q.add(m * k), k), *acts.corr.add(m), *acts.scale.add(m)) }
        };
        let mut isum = [16 * corr; NR];
        for c in 0..k / 4 {
            let chunk = &p[4 * NR + 4 * NR * c..][..4 * NR];
            for (slot, acc) in isum.iter_mut().enumerate() {
                for j in 0..4 {
                    *acc += i32::from(chunk[4 * slot + j]) * i32::from(x[4 * c + j]);
                }
            }
        }
        for (slot, &s) in isum.iter().enumerate().take(nvalid) {
            let ws = f32::from_le_bytes(p[4 * slot..4 * slot + 4].try_into().expect("slice has exact 4-byte width"));
            // SAFETY: `nvalid` writable f32 per output row.
            unsafe { *out.add(i * ldo + slot) = (f32::lossy_from(s) * ws) * xs };
        }
    }
}

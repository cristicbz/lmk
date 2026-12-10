//! Scalar reference on the canonical layout. Defines the exact arithmetic every backend must
//! reproduce bit for bit:
//!
//! ```text
//! acc = 0.0f32
//! for g in groups:  isum = Σ_{c in g} i32(x_q[m][c]) * i32(q[n][c])      (exact)
//!                   acc  = acc + (f32(isum) * w_scale[n][g]) * x_scale[m][g]   (mul, mul, add; no FMA)
//! y[m][n] = acc
//! ```
//!
//! `isum` is exact in i32 and in f32 (|isum| <= 128·8·group < 2^24), so any backend that
//! computes the integer group sums exactly and then performs the same two f32 operations per
//! group in the same order produces identical bits.

use lmk_num::{LossyFrom, SaturatingFrom};

use crate::acts::QuantActs;
use crate::q4::Q4Matrix;

/// `y[m][n]` for one (activation row, weight row) pair.
pub fn dot_ref(acts: &QuantActs, m: usize, w: &Q4Matrix, row: usize) -> f32 {
    assert_eq!(acts.k(), w.k());
    assert_eq!(acts.group(), w.group());
    let k = w.k();
    let group = w.group();
    let x = &acts.q()[m * k..(m + 1) * k];
    let xs = &acts.scales()[m * acts.groups()..(m + 1) * acts.groups()];
    let mut acc = 0.0f32;
    for (g, &xsg) in xs.iter().enumerate().take(w.groups()) {
        let mut isum = 0i32;
        for (c, &xv) in x.iter().enumerate().skip(g * group).take(group) {
            isum += i32::from(xv) * i32::from(w.q(row, c));
        }
        acc += (f32::lossy_from(isum) * w.scale(row, g)) * xsg;
    }
    acc
}

/// int8 per-row weights: `y = (f32(Σ x_q · q) · s_w) · s_x` (`acts.group == k`).
pub fn dot_q8_ref(acts: &QuantActs, m: usize, w: &crate::q8::Q8Rows, row: usize) -> f32 {
    assert_eq!(acts.k(), w.k());
    assert_eq!(acts.group(), w.k(), "int8 weights need one activation group per row");
    let k = w.k();
    let x = &acts.q()[m * k..(m + 1) * k];
    let isum: i32 = x.iter().zip(w.row(row)).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum();
    (f32::lossy_from(isum) * w.scale(row)) * acts.scales()[m]
}

/// `out[m * ldo + n] = y[m][n]` for all rows of `acts` and `w`.
pub fn matmul_ref(acts: &QuantActs, w: &Q4Matrix, out: &mut [f32], ldo: usize) {
    check_out(acts.m(), w.n(), out.len(), ldo);
    for m in 0..acts.m() {
        for n in 0..w.n() {
            out[m * ldo + n] = dot_ref(acts, m, w, n);
        }
    }
}

/// `out[m * ldo + i] = y[m][rows[i]]`.
pub fn matmul_gather_ref(acts: &QuantActs, w: &Q4Matrix, rows: &[u32], out: &mut [f32], ldo: usize) {
    check_out(acts.m(), rows.len(), out.len(), ldo);
    for m in 0..acts.m() {
        for (i, &r) in rows.iter().enumerate() {
            out[m * ldo + i] = dot_ref(acts, m, w, r as usize);
        }
    }
}

/// f32 matmul of the *dequantised* weights with f32 activations (accuracy baseline, not an
/// exactness reference): `out[m * ldo + n] = Σ_c x[m][c] · s·q[n][c]`, f64 accumulation.
pub fn matmul_dequant_f32(x: &[f32], m: usize, w: &Q4Matrix, out: &mut [f32], ldo: usize) {
    let k = w.k();
    check_out(m, w.n(), out.len(), ldo);
    let mut row = vec![0f32; k];
    for n in 0..w.n() {
        w.dequantize_row(n, &mut row);
        for r in 0..m {
            let xr = &x[r * k..(r + 1) * k];
            out[r * ldo + n] =
                f32::saturating_from(xr.iter().zip(&row).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>());
        }
    }
}

pub(crate) fn check_out(m: usize, n: usize, len: usize, ldo: usize) {
    assert!(ldo >= n, "ldo {ldo} < n {n}");
    if m > 0 {
        assert!(len >= (m - 1) * ldo + n, "out too short: {len} < {}", (m - 1) * ldo + n);
    }
}

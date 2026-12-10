//! Canonical format, packing and activation quantisation.

use lmk_kernels::{PackedQ4, Q4Error, Q4Matrix, Q8Rows, QuantActs, ScaleDtype, Scales};
use lmk_num::LossyFrom;
use proptest::prelude::*;
use proptest::test_runner::Config;

fn cfg() -> Config {
    Config { cases: 128, failure_persistence: None, ..Config::default() }
}

fn matrix(n: usize, k: usize, group: usize, seed: u64, f16: bool) -> Q4Matrix {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(s >> 33).expect("31 bits fit in u32")
    };
    let q: Vec<i8> = (0..n * k).map(|_| i8::try_from(next() % 16).expect("nibble fits in i8") - 8).collect();
    let g = n * (k / group);
    let scales = if f16 {
        Scales::F16((0..g).map(|_| half::f16::from_f32(f32::lossy_from(next()) * 1e-12)).collect())
    } else {
        Scales::F32((0..g).map(|_| f32::lossy_from(next()) * 1e-12 - 2e-3).collect())
    };
    Q4Matrix::from_q(n, k, group, &q, scales).unwrap()
}

proptest! {
    #![proptest_config(cfg())]

    #[test]
    fn bytes_roundtrip(n in 1usize..20, gk in 1usize..4, group in prop_oneof![Just(16usize), Just(32), Just(64), Just(128)],
                       seed in any::<u64>(), f16 in any::<bool>()) {
        let w = matrix(n, group * gk, group, seed, f16);
        let mut bytes = w.to_bytes();
        prop_assert_eq!(bytes.len(), w.encoded_len());
        bytes.extend_from_slice(b"trailing");
        let (back, used) = Q4Matrix::from_bytes(&bytes).unwrap();
        prop_assert_eq!(used, w.encoded_len());
        prop_assert_eq!(&back, &w);
        // truncation anywhere is an error, never a panic
        let cut = usize::try_from(seed % (w.encoded_len() as u64)).expect("modulo bounded by encoded_len");
        prop_assert!(Q4Matrix::from_bytes(&bytes[..cut]).is_err());
    }

    #[test]
    fn packed_accessors_match(n in 1usize..30, gk in 1usize..4, group in prop_oneof![Just(16usize), Just(32), Just(64), Just(128)],
                              seed in any::<u64>(), f16 in any::<bool>()) {
        let k = group * gk;
        let w = matrix(n, k, group, seed, f16);
        let p = PackedQ4::pack(&w);
        prop_assert_eq!(p.panels(), n.div_ceil(8));
        let sb = if f16 { 16 } else { 32 };
        prop_assert_eq!(p.bytes(), p.panels() * (k / group) * (sb + 4 * group));
        let (mut a, mut b) = (vec![0f32; k], vec![0f32; k]);
        for r in 0..n {
            for c in 0..k {
                prop_assert_eq!(p.q(r, c), w.q(r, c));
            }
            for g in 0..k / group {
                prop_assert_eq!(p.scale(r, g).to_bits(), w.scale(r, g).to_bits());
            }
            w.dequantize_row(r, &mut a);
            p.dequantize_row(r, &mut b);
            prop_assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        // trimmed / reordered rows
        let rows: Vec<u32> = (0..u32::try_from(n).unwrap()).rev().step_by(2).collect();
        let t = PackedQ4::pack_rows(&w, &rows);
        for (i, &r) in rows.iter().enumerate() {
            for c in 0..k {
                prop_assert_eq!(t.q(i, c), w.q(r as usize, c));
            }
        }
    }

    #[test]
    fn from_lmq4_matches_pack(n in 1usize..30, gk in 1usize..4, group in prop_oneof![Just(16usize), Just(32), Just(64)],
                              seed in any::<u64>(), f16 in any::<bool>(), perm in any::<bool>()) {
        let k = group * gk;
        let w = matrix(n, k, group, seed, f16);
        let nu = u32::try_from(n).unwrap();
        let rows: Vec<u32> = if perm { (0..nu).rev().chain([0]).collect() } else { (0..nu).collect() };
        let bytes = w.to_bytes();
        let (a, used) = PackedQ4::from_lmq4(&bytes, Some(&rows)).unwrap();
        prop_assert_eq!(used, bytes.len());
        let b = PackedQ4::pack_rows(&w, &rows);
        prop_assert_eq!(a.n(), b.n());
        for p in 0..a.panels() {
            prop_assert_eq!(a.panel(p), b.panel(p));
        }
    }

    #[test]
    fn act_quant_properties(m in 1usize..5, gk in 1usize..4, seed in any::<u64>(), mag in 1e-6f32..1e4) {
        let (k, group) = (32 * gk, 32);
        let mut s = seed;
        let x: Vec<f32> = (0..m * k).map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let mant = u32::try_from(s >> 40).expect("24 bits fit in u32");
            (f32::lossy_from(mant) / 16_777_216.0 - 0.5) * mag
        }).collect();
        let a = QuantActs::from_f32(&x, m, k, group);
        let groups = k / group;
        for r in 0..m {
            for g in 0..groups {
                let gx = &x[r * k + g * group..r * k + (g + 1) * group];
                let amax = gx.iter().fold(0f32, |a, v| a.max(v.abs()));
                let sc = a.scales()[r * groups + g];
                prop_assert!((sc - amax / 127.0).abs() <= sc * 1e-6);
                for (c, &xv) in gx.iter().enumerate() {
                    let i = r * k + g * group + c;
                    let q = a.q()[i];
                    prop_assert!((-127..=127).contains(&q));
                    prop_assert!((f32::from(q) * sc - xv).abs() <= sc * 0.5001 + 1e-30);
                }
            }
            for g in 0..k / group {
                let sum: i32 = a.q()[r * k + g * group..r * k + (g + 1) * group].iter().map(|&v| i32::from(v)).sum();
                prop_assert_eq!(a.corr()[r * (k / group) + g], -8 * sum);
            }
        }
    }
}

#[test]
fn rejects_bad_input() {
    assert!(matches!(Q4Matrix::from_q(2, 30, 15, &[0; 60], Scales::F32(vec![0.0; 4])), Err(Q4Error::BadShape(_))));
    assert!(matches!(Q4Matrix::from_q(2, 48, 32, &[0; 96], Scales::F32(vec![0.0; 2])), Err(Q4Error::BadShape(_))));
    assert!(matches!(Q4Matrix::from_q(1, 32, 32, &[8; 32], Scales::F32(vec![0.0])), Err(Q4Error::BadShape(_))));
    assert!(matches!(Q4Matrix::from_q(1, 32, 32, &[0; 32], Scales::F32(vec![0.0; 2])), Err(Q4Error::BadShape(_))));
    let good = Q4Matrix::from_q(1, 32, 32, &[0; 32], Scales::F32(vec![1.0])).unwrap();
    let mut b = good.to_bytes();
    b[0] = b'X';
    assert_eq!(Q4Matrix::from_bytes(&b).unwrap_err(), Q4Error::BadMagic);
    let mut b = good.to_bytes();
    b[4] = 9;
    assert_eq!(Q4Matrix::from_bytes(&b).unwrap_err(), Q4Error::BadVersion(9));
    let mut b = good.to_bytes();
    b[20] = 7;
    assert_eq!(Q4Matrix::from_bytes(&b).unwrap_err(), Q4Error::BadDtype(7));
}

#[test]
fn quantize_is_symmetric_rtn() {
    let (n, k, group) = (2, 64, 32);
    let w: Vec<f32> = (0..n * k).map(|i| (f32::lossy_from(i * 37 % 101) - 50.0) / 7.0).collect();
    for dtype in [ScaleDtype::F16, ScaleDtype::F32] {
        let q = Q4Matrix::quantize(&w, n, k, group, dtype).unwrap();
        let mut row = vec![0f32; k];
        for r in 0..n {
            q.dequantize_row(r, &mut row);
            for g in 0..k / group {
                let s = q.scale(r, g);
                let amax = w[r * k + g * group..r * k + (g + 1) * group].iter().fold(0f32, |a, v| a.max(v.abs()));
                assert!((s - amax / 7.0).abs() <= amax / 7.0 * 1e-3);
                for c in g * group..(g + 1) * group {
                    assert!((row[c] - w[r * k + c]).abs() <= s * 0.5 + 1e-6, "r{r} c{c}");
                }
            }
        }
    }
    // all-zero group: scale 0, q 0
    let z = Q4Matrix::quantize(&[0.0; 32], 1, 32, 32, ScaleDtype::F32).unwrap();
    assert_eq!(z.scale(0, 0), 0.0);
    assert!((0..32).all(|c| z.q(0, c) == 0));
}

#[test]
fn parser_overflow_and_zero_dim_guards() {
    // Q8Rows::from_bytes rejects zero dims and overflowing byte counts without panicking.
    assert!(Q8Rows::from_bytes(0, 0, &[]).is_none());
    assert!(Q8Rows::from_bytes(0, 16, &[]).is_none());
    assert!(Q8Rows::from_bytes(1, 0, &[0; 4]).is_none());
    assert!(Q8Rows::from_bytes(usize::MAX, 16, &[]).is_none());
    assert!(Q8Rows::from_bytes(usize::MAX / 2, 32, &[]).is_none());

    // Q4Matrix / PackedQ4 reject zero or huge overflowing header dims without panicking.
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"LMQ4");
    for w in [1u32, u32::MAX, !15u32, 16u32, 1u32, 0u32, 0u32] {
        hdr.extend_from_slice(&w.to_le_bytes());
    }
    assert!(Q4Matrix::from_bytes(&hdr).is_err());
    assert!(PackedQ4::from_lmq4(&hdr, None).is_err());

    let mut zero_hdr = Vec::new();
    zero_hdr.extend_from_slice(b"LMQ4");
    for w in [1u32, 0u32, 16u32, 16u32, 0u32, 0u32, 0u32] {
        zero_hdr.extend_from_slice(&w.to_le_bytes());
    }
    assert!(matches!(Q4Matrix::from_bytes(&zero_hdr), Err(Q4Error::BadShape(_))));
    assert!(matches!(PackedQ4::from_lmq4(&zero_hdr, None), Err(Q4Error::BadShape(_))));
}

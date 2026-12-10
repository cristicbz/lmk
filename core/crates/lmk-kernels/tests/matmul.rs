//! Every available backend must be bit-identical to the scalar reference.
//!
//! Run natively (`cargo test`) and aarch64 (`tools/test-aarch64.sh`, qemu `-cpu max`).

use lmk_kernels::reference::{dot_q8_ref, matmul_dequant_f32, matmul_gather_ref, matmul_ref};
use lmk_kernels::{
    Backend, PackedQ4, PackedQ8, Q4Matrix, Q8Rows, QuantActs, ScaleDtype, Scales, matmul, matmul_gather, matmul_q8,
};
use lmk_num::LossyFrom;
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

fn backends() -> Vec<Backend> {
    let b = Backend::available();
    eprintln!("backends under test: {:?}", b.iter().map(|b| b.name()).collect::<Vec<_>>());
    b
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_same(got: &[f32], want: &[f32], what: &str) {
    if bits(got) != bits(want) {
        let i = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
        panic!("{what}: first mismatch at {i}: got {} want {}", got[i], want[i]);
    }
}

/// Small deterministic generator (tests must also run inside wasm without OS entropy).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn f32(&mut self) -> f32 {
        let mant = u32::try_from(self.next() >> 40).expect("24 bits fit in u32");
        f32::lossy_from(mant) / 16_777_216.0
    }
}

#[derive(Clone, Debug)]
struct Case {
    m: usize,
    n: usize,
    k: usize,
    group: usize,
    f16: bool,
    seed: u64,
    /// 0: uniform, 1: extremes only, 2: mostly zero
    dist: u8,
    ldo_pad: usize,
}

fn gen_case(c: &Case) -> (QuantActs, Q4Matrix) {
    let mut r = Rng(c.seed);
    let rand_i8 = |r: &mut Rng| u8::try_from(r.below(256)).expect("byte").cast_signed();
    let rand_q4 = |r: &mut Rng| i8::try_from(r.below(16)).expect("nibble") - 8;
    let wq: Vec<i8> = (0..c.n * c.k)
        .map(|_| match c.dist {
            0 => rand_q4(&mut r),
            1 => [-8i8, 7, -7, 0][usize::try_from(r.below(4)).unwrap()],
            _ => {
                if r.below(8) == 0 {
                    rand_q4(&mut r)
                } else {
                    0
                }
            }
        })
        .collect();
    let groups = c.k / c.group;
    let scale = |r: &mut Rng| -> f32 {
        match r.below(10) {
            0 => 0.0,
            1 => -r.f32() * 0.01,
            2 => r.f32() * 1e3,
            3 => r.f32() * 1e-6,
            _ => r.f32() * 0.02,
        }
    };
    let scales = if c.f16 {
        Scales::F16((0..c.n * groups).map(|_| half::f16::from_f32(scale(&mut r))).collect())
    } else {
        Scales::F32((0..c.n * groups).map(|_| scale(&mut r)).collect())
    };
    let w = Q4Matrix::from_q(c.n, c.k, c.group, &wq, scales).unwrap();
    let xq: Vec<i8> = (0..c.m * c.k)
        .map(|_| match c.dist {
            0 => rand_i8(&mut r),
            1 => [-128i8, 127, -127, 0, 1, -1][usize::try_from(r.below(6)).unwrap()],
            _ => {
                if r.below(8) == 0 {
                    rand_i8(&mut r)
                } else {
                    0
                }
            }
        })
        .collect();
    let xs: Vec<f32> = (0..c.m * groups).map(|_| if r.below(16) == 0 { 0.0 } else { r.f32() * 0.1 }).collect();
    (QuantActs::from_q(&xq, &xs, c.m, c.k, c.group), w)
}

fn case_strategy() -> impl Strategy<Value = Case> {
    (
        prop_oneof![Just(1usize), Just(4), Just(16), Just(32), 1usize..=33],
        prop_oneof![1usize..=20, 21usize..=70, Just(8), Just(64)],
        prop_oneof![Just(16usize), Just(32), Just(64), Just(128), Just(256)],
        1usize..=4,
        any::<bool>(),
        any::<u64>(),
        0u8..3,
        prop_oneof![Just(0usize), 1usize..5],
    )
        .prop_map(|(m, n, group, gk, f16, seed, dist, ldo_pad)| Case {
            m,
            n,
            k: group * gk,
            group,
            f16,
            seed,
            dist,
            ldo_pad,
        })
}

fn config(cases: u32) -> Config {
    Config { cases, failure_persistence: None, ..Config::default() }
}

fn check_dense(c: &Case, be: &[Backend]) {
    let (acts, w) = gen_case(c);
    let packed = PackedQ4::pack(&w);
    let ldo = c.n + c.ldo_pad;
    let len = (c.m - 1) * ldo + c.n;
    let mut want = vec![f32::NAN; len];
    matmul_ref(&acts, &w, &mut want, ldo);
    for &b in be {
        let mut got = vec![f32::NAN; len];
        matmul(b, &acts, &packed, &mut got, ldo);
        // padding columns stay untouched
        for r in 0..c.m.saturating_sub(1) {
            for j in c.n..ldo {
                assert!(got[r * ldo + j].is_nan(), "{}: wrote padding column", b.name());
            }
            for j in c.n..ldo {
                got[r * ldo + j] = want[r * ldo + j];
            }
        }
        assert_same(&got, &want, &format!("{} dense {c:?}", b.name()));
        {
            let mut got = vec![f32::NAN; len];
            lmk_kernels::matmul_par(b, &acts, &packed, &mut got, ldo);
            for r in 0..c.m.saturating_sub(1) {
                for j in c.n..ldo {
                    got[r * ldo + j] = want[r * ldo + j];
                }
            }
            assert_same(&got, &want, &format!("{} dense par {c:?}", b.name()));
        }
    }
}

fn check_gather(c: &Case, nrows: usize, be: &[Backend]) {
    let (acts, w) = gen_case(c);
    let packed = PackedQ4::pack(&w);
    let mut r = Rng(c.seed ^ 0x5555);
    let rows: Vec<u32> = (0..nrows).map(|_| u32::try_from(r.below(c.n as u64)).unwrap()).collect();
    let ldo = nrows;
    let mut want = vec![0f32; c.m * ldo];
    matmul_gather_ref(&acts, &w, &rows, &mut want, ldo);
    for &b in be {
        let mut got = vec![f32::NAN; c.m * ldo];
        matmul_gather(b, &acts, &packed, &rows, &mut got, ldo);
        assert_same(&got, &want, &format!("{} gather {c:?} rows {rows:?}", b.name()));
        {
            let mut got = vec![f32::NAN; c.m * ldo];
            lmk_kernels::matmul_gather_par(b, &acts, &packed, &rows, &mut got, ldo);
            assert_same(&got, &want, &format!("{} gather par {c:?}", b.name()));
        }
        // trimmed head packed at load time == gathered rows
        let trimmed = PackedQ4::pack_rows(&w, &rows);
        let mut got = vec![f32::NAN; c.m * ldo];
        matmul(b, &acts, &trimmed, &mut got, ldo);
        assert_same(&got, &want, &format!("{} pack_rows {c:?}", b.name()));
    }
}

#[test]
fn dense_matches_reference() {
    let be = backends();
    let mut runner = TestRunner::new(config(300));
    runner
        .run(&case_strategy(), |c| {
            check_dense(&c, &be);
            Ok(())
        })
        .unwrap();
}

#[test]
fn gather_matches_reference() {
    let be = backends();
    let mut runner = TestRunner::new(config(200));
    runner
        .run(&(case_strategy(), 1usize..40), |(c, nrows)| {
            check_gather(&c, nrows, &be);
            Ok(())
        })
        .unwrap();
}

/// Every (weight value, activation value) product, through every backend: row `r` of W is
/// the constant `r - 8`, activation row `v` the constant `v - 128`.
#[test]
fn all_value_pairs_exact() {
    let be = backends();
    for group in [16, 32, 64, 128] {
        let (n, m, k) = (16, 256, group * 2);
        let wq: Vec<i8> = (0..n).flat_map(|r| std::iter::repeat_n(i8::try_from(r).unwrap() - 8, k)).collect();
        let w = Q4Matrix::from_q(n, k, group, &wq, Scales::F32(vec![1.0; n * 2])).unwrap();
        let xq: Vec<i8> = (0..m)
            .flat_map(|v| std::iter::repeat_n(i8::try_from(i32::try_from(v).unwrap() - 128).unwrap(), k))
            .collect();
        let acts = QuantActs::from_q(&xq, &vec![1.0; 2 * m], m, k, group);
        let mut want = vec![0f32; m * n];
        matmul_ref(&acts, &w, &mut want, n);
        for v in 0..m {
            for r in 0..n {
                let prod =
                    i32::try_from(k).unwrap() * (i32::try_from(v).unwrap() - 128) * (i32::try_from(r).unwrap() - 8);
                assert_eq!(want[v * n + r], f32::lossy_from(prod));
            }
        }
        let packed = PackedQ4::pack(&w);
        for &b in &be {
            let mut got = vec![0f32; m * n];
            matmul(b, &acts, &packed, &mut got, n);
            assert_same(&got, &want, &format!("{} group {group}", b.name()));
        }
    }
}

/// Largest supported group with every product at its extreme: the i32 group sums and the
/// i16 pair sums of the wasm paths must not overflow or saturate.
#[test]
fn extreme_group_sums() {
    let be = backends();
    let (n, k, group) = (9, 8192, 8192);
    for (wv, xv) in [(-8i8, -128i8), (-8, 127), (7, -128), (7, 127)] {
        let w = Q4Matrix::from_q(n, k, group, &vec![wv; n * k], Scales::F32(vec![1.0; n])).unwrap();
        let acts = QuantActs::from_q(&vec![xv; 2 * k], &[1.0, 0.5], 2, k, group);
        let packed = PackedQ4::pack(&w);
        let mut want = vec![0f32; 2 * n];
        matmul_ref(&acts, &w, &mut want, n);
        assert_eq!(want[0], f32::lossy_from(i64::try_from(k).unwrap() * i64::from(wv) * i64::from(xv)));
        for &b in &be {
            let mut got = vec![0f32; 2 * n];
            matmul(b, &acts, &packed, &mut got, n);
            assert_same(&got, &want, b.name());
        }
    }
}

/// Model-sized shapes (one pass each): Qwen3.5-0.8B projections at M = 1 and 5.
#[test]
fn model_shapes() {
    let be = backends();
    for &(n, k) in &[(1024usize, 3584usize), (8224, 1024), (2051, 1024)] {
        for m in [1, 5] {
            let c = Case { m, n, k, group: 64, f16: true, seed: (n * 31 + m) as u64, dist: 0, ldo_pad: 0 };
            check_dense(&c, &be);
        }
    }
}

#[test]
fn quantised_matmul_tracks_f32() {
    // int4 x int8 vs. the f32 product of the same dequantised weights: error bounded by the
    // activation rounding (scale/2 per element)
    let (m, n, k, group) = (3, 40, 256, 64);
    let mut r = Rng(7);
    let wf: Vec<f32> = (0..n * k).map(|_| r.f32() - 0.5).collect();
    let x: Vec<f32> = (0..m * k).map(|_| (r.f32() - 0.5) * 4.0).collect();
    let w = Q4Matrix::quantize(&wf, n, k, group, ScaleDtype::F16).unwrap();
    let acts = QuantActs::from_f32(&x, m, k, group);
    let mut exact = vec![0f32; m * n];
    matmul_dequant_f32(&x, m, &w, &mut exact, n);
    let mut got = vec![0f32; m * n];
    matmul(Backend::best(), &acts, &PackedQ4::pack(&w), &mut got, n);
    let mut row = vec![0f32; k];
    for j in 0..n {
        w.dequantize_row(j, &mut row);
        let wsum: f32 = row.iter().map(|v| v.abs()).sum();
        for i in 0..m {
            let smax = acts.scales()[i * (k / group)..(i + 1) * (k / group)].iter().fold(0f32, |a, &b| a.max(b));
            let bound = smax * 0.5 * wsum * 1.001 + 1e-5;
            let err = (got[i * n + j] - exact[i * n + j]).abs();
            assert!(err <= bound, "({i},{j}) err {err} > {bound}");
        }
    }
}

// ------------------------------------------------------------------------------- int8 rows

fn gen_q8(m: usize, n: usize, k: usize, seed: u64, dist: u8) -> (QuantActs, Q8Rows) {
    let mut r = Rng(seed);
    let rand_i8 = |r: &mut Rng| u8::try_from(r.below(256)).expect("byte").cast_signed();
    let wq: Vec<i8> = (0..n * k)
        .map(|_| match dist {
            0 => rand_i8(&mut r),
            1 => [-128i8, 127, -127, 0, 1, -1][usize::try_from(r.below(6)).unwrap()],
            _ => {
                if r.below(8) == 0 {
                    rand_i8(&mut r)
                } else {
                    0
                }
            }
        })
        .collect();
    let ws: Vec<f32> = (0..n).map(|_| if r.below(10) == 0 { -r.f32() } else { r.f32() * 0.05 }).collect();
    let xq: Vec<i8> = (0..m * k)
        .map(|_| match dist {
            1 => [-128i8, 127, -127, 0][usize::try_from(r.below(4)).unwrap()],
            _ => rand_i8(&mut r),
        })
        .collect();
    let xs: Vec<f32> = (0..m).map(|_| r.f32() * 0.1).collect();
    (QuantActs::from_q(&xq, &xs, m, k, k), Q8Rows::new(n, k, wq, ws))
}

fn check_q8(m: usize, n: usize, k: usize, seed: u64, dist: u8, be: &[Backend]) {
    let (acts, w) = gen_q8(m, n, k, seed, dist);
    let mut want = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            want[i * n + j] = dot_q8_ref(&acts, i, &w, j);
        }
    }
    let packed = PackedQ8::pack(&w);
    for j in 0..n {
        assert_eq!(packed.scale(j).to_bits(), w.scale(j).to_bits());
        for c in (0..k).step_by(7) {
            assert_eq!(packed.q(j, c), w.row(j)[c]);
        }
    }
    let mut r = Rng(seed ^ 0x4D);
    let rows: Vec<u32> = (0..(n / 2).max(1)).map(|_| u32::try_from(r.below(n as u64)).unwrap()).collect();
    let sel = packed.select_rows(&rows);
    let direct = PackedQ8::pack_rows(&w, &rows);
    for &b in be {
        let mut got = vec![f32::NAN; m * n];
        matmul_q8(b, &acts, &packed, &mut got, n);
        assert_same(&got, &want, &format!("{} q8 m={m} n={n} k={k} dist={dist}", b.name()));
        {
            let mut got = vec![f32::NAN; m * n];
            lmk_kernels::matmul_q8_par(b, &acts, &packed, &mut got, n);
            assert_same(&got, &want, &format!("{} q8 par", b.name()));
        }
        let nr = rows.len();
        let mut got = vec![f32::NAN; m * nr];
        let mut got2 = vec![f32::NAN; m * nr];
        matmul_q8(b, &acts, &sel, &mut got, nr);
        matmul_q8(b, &acts, &direct, &mut got2, nr);
        for i in 0..m {
            for (t, &rr) in rows.iter().enumerate() {
                assert_eq!(got[i * nr + t].to_bits(), want[i * n + rr as usize].to_bits(), "{} select_rows", b.name());
                assert_eq!(got2[i * nr + t].to_bits(), want[i * n + rr as usize].to_bits(), "{} pack_rows", b.name());
            }
        }
    }
    let mut row = vec![0f32; k];
    let mut row2 = vec![0f32; k];
    for j in 0..n {
        w.dequantize_row(j, &mut row);
        packed.dequantize_row(j, &mut row2);
        assert_eq!(bits(&row), bits(&row2));
    }
}

#[test]
fn q8_matches_reference() {
    let be = backends();
    let mut runner = TestRunner::new(config(150));
    runner
        .run(
            &(prop_oneof![Just(1usize), Just(4), Just(16), 1usize..=19], 1usize..=40, 1usize..=8, any::<u64>(), 0u8..3),
            |(m, n, kk, seed, dist)| {
                check_q8(m, n, 16 * kk, seed, dist, &be);
                Ok(())
            },
        )
        .unwrap();
}

/// Every int8 x int8 extreme, long rows: no overflow / saturation in any backend.
#[test]
fn q8_extremes() {
    let be = backends();
    let k = 4096;
    for (wv, xv) in [(-128i8, -128i8), (-128, 127), (127, -128), (127, 127), (-127, -128)] {
        let w = Q8Rows::new(3, k, vec![wv; 3 * k], vec![1.0; 3]);
        let acts = QuantActs::from_q(&vec![xv; 2 * k], &[1.0, 0.5], 2, k, k);
        let want = f32::lossy_from(i64::try_from(k).unwrap() * i64::from(wv) * i64::from(xv));
        assert_eq!(dot_q8_ref(&acts, 0, &w, 0), want);
        let packed = PackedQ8::pack(&w);
        for &b in &be {
            let mut got = vec![0f32; 2 * 3];
            matmul_q8(b, &acts, &packed, &mut got, 3);
            assert_eq!(got[0], want, "{}", b.name());
            assert_eq!(got[3], want * 0.5, "{}", b.name());
        }
    }
}

#[test]
fn q8_model_head_shape() {
    check_q8(5, 1000, 1024, 99, 0, &backends());
}

/// Explicit `matmul_q8` coverage for every M in 1..=9 (exercising NEON MR=4/2/1 blocking
/// and every remainder split across all available backends).
#[test]
fn q8_all_m_1_to_9() {
    let be = backends();
    for m in 1..=9 {
        for &(n, k) in &[(1usize, 16usize), (7, 32), (8, 64), (9, 48), (17, 64)] {
            check_q8(m, n, k, (m * 97 + n * 13 + k) as u64, u8::try_from(m % 3).unwrap(), &be);
        }
    }
}

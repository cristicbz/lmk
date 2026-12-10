//! f32 ops against f64 references.

use lmk_kernels::ops;
use lmk_num::LossyFrom;
use proptest::prelude::*;
use proptest::test_runner::Config;

fn cfg() -> Config {
    Config { cases: 200, failure_persistence: None, ..Config::default() }
}

fn lse64(x: &[f32]) -> f64 {
    let m = x.iter().fold(f64::NEG_INFINITY, |a, &v| a.max(f64::from(v)));
    if m == f64::NEG_INFINITY {
        return m;
    }
    m + x.iter().map(|&v| (f64::from(v) - m).exp()).sum::<f64>().ln()
}

#[test]
fn exp_accuracy() {
    let mut worst = 0f64;
    let mut x = -87.0f32;
    while x < 88.5 {
        let want = f64::from(x).exp();
        let got = f64::from(ops::exp(x));
        let rel = ((got - want) / want).abs();
        worst = worst.max(rel);
        x += 0.000_731;
    }
    assert!(worst < 3e-7, "worst rel err {worst}");
    assert_eq!(ops::exp(-200.0), 0.0);
    assert_eq!(ops::exp(f32::NEG_INFINITY), 0.0);
    assert!(ops::exp(88.7).is_finite());
    assert_eq!(ops::exp(0.0), 1.0);
}

proptest! {
    #![proptest_config(cfg())]

    #[test]
    fn rmsnorm_matches(x in prop::collection::vec(-50f32..50.0, 1..300), off in prop_oneof![Just(0f32), Just(1f32)]) {
        let w: Vec<f32> = (0..x.len()).map(|i| f32::lossy_from(i % 7) * 0.1 - 0.3).collect();
        let mut out = vec![0f32; x.len()];
        ops::rmsnorm(&x, &w, 1e-6, off, &mut out);
        let ms = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / f64::lossy_from(x.len());
        let r = 1.0 / (ms + 1e-6).sqrt();
        for i in 0..x.len() {
            let want = f64::from(x[i]) * r * (f64::from(off) + f64::from(w[i]));
            prop_assert!((f64::from(out[i]) - want).abs() <= 1e-5 * (1.0 + want.abs()), "{i}: {} vs {want}", out[i]);
        }
        let mut rows = [x.clone(), x.clone()].concat();
        ops::rmsnorm_rows(&mut rows, &w, 1e-6, off);
        prop_assert_eq!(&rows[..x.len()], &out[..]);
        prop_assert_eq!(&rows[x.len()..], &out[..]);
    }

    #[test]
    fn silu_swiglu(g in prop::collection::vec(-40f32..40.0, 1..100)) {
        let up: Vec<f32> = g.iter().map(|v| v * 0.5 - 1.0).collect();
        let mut out = vec![0f32; g.len()];
        ops::swiglu(&g, &up, &mut out);
        for i in 0..g.len() {
            let x = f64::from(g[i]);
            let want = x / (1.0 + (-x).exp()) * f64::from(up[i]);
            prop_assert!((f64::from(out[i]) - want).abs() <= 1e-5 * (1.0 + want.abs()));
        }
    }

    #[test]
    fn log_softmax_matches(x in prop::collection::vec(prop_oneof![9 => -30f32..30.0, 1 => Just(f32::NEG_INFINITY)], 1..2000)) {
        prop_assume!(x.iter().any(|v| v.is_finite()));
        let want = lse64(&x);
        let got = ops::logsumexp(&x);
        prop_assert!((f64::from(got) - want).abs() <= 2e-6 * (1.0 + want.abs()), "{got} vs {want}");
        let mut ls = x.clone();
        ops::log_softmax_inplace(&mut ls);
        let mut sm = x.clone();
        ops::softmax_inplace(&mut sm);
        let total: f64 = sm.iter().map(|&v| f64::from(v)).sum();
        prop_assert!((total - 1.0).abs() < 1e-5);
        for i in 0..x.len() {
            if x[i].is_finite() {
                prop_assert!((f64::from(ls[i]) - (f64::from(x[i]) - want)).abs() < 1e-5);
            } else {
                prop_assert_eq!(ls[i], f32::NEG_INFINITY);
                prop_assert_eq!(sm[i], 0.0);
            }
        }
    }

    #[test]
    fn topk_matches_sort(x in prop::collection::vec(prop_oneof![8 => (-20i32..20).prop_map(|v| f32::lossy_from(v) * 0.5),
                                                                 1 => Just(f32::NEG_INFINITY), 1 => Just(f32::NAN)], 0..500),
                         k in 0usize..60) {
        let mut want: Vec<(u32, f32)> = x
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .map(|(i, &v)| (u32::try_from(i).unwrap(), v))
            .collect();
        want.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        want.truncate(k);
        let got = ops::topk(&x, k);
        prop_assert_eq!(&got, &want);
        if x.iter().any(|v| v.is_finite()) && !x.iter().any(|v| v.is_nan()) {
            let (tl, lse) = ops::topk_log_softmax(&x, k);
            prop_assert!((f64::from(lse) - lse64(&x)).abs() < 1e-5);
            for (a, b) in tl.iter().zip(&want) {
                prop_assert_eq!(a.0, b.0);
                prop_assert_eq!(a.1, b.1 - lse);
            }
        }
    }
}

#[test]
fn topk_large_vocab() {
    // vocab-sized row, k = 1024 (edit pool) and 32
    let n = 248_320;
    let x: Vec<f32> =
        (0..n).map(|i| f32::lossy_from((u64::try_from(i).unwrap() * 2_654_435_761) % 1_000_003) * 1e-3).collect();
    for k in [32, 1024] {
        let mut want: Vec<(u32, f32)> = x.iter().enumerate().map(|(i, &v)| (u32::try_from(i).unwrap(), v)).collect();
        want.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
        want.truncate(k);
        assert_eq!(ops::topk(&x, k), want);
    }
}

#[test]
fn log_softmax_all_neg_inf_has_no_nan() {
    let mut xs = vec![f32::NEG_INFINITY; 17];
    assert_eq!(ops::logsumexp(&xs), f32::NEG_INFINITY);
    let lse = ops::log_softmax_inplace(&mut xs);
    assert_eq!(lse, f32::NEG_INFINITY);
    assert!(xs.iter().all(|&v| v == f32::NEG_INFINITY && !v.is_nan()), "got {xs:?}");

    let (top, top_lse) = ops::topk_log_softmax(&xs, 4);
    assert_eq!(top_lse, f32::NEG_INFINITY);
    assert_eq!(top.len(), 4);
    assert!(top.iter().all(|&(_, v)| v == f32::NEG_INFINITY && !v.is_nan()), "got {top:?}");

    let mut empty: Vec<f32> = Vec::new();
    assert_eq!(ops::logsumexp(&empty), f32::NEG_INFINITY);
    assert_eq!(ops::log_softmax_inplace(&mut empty), f32::NEG_INFINITY);
}

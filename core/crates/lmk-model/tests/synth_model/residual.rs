//! Residual int4 matrices (`l{i}.<m>.lo`, `W = W_hi + W_lo`) on a tiny synthetic model (no
//! model download needed):
//!
//! * `W_lo` = `W_hi` gives bit-for-bit the same log-probs as one matrix with doubled scales
//!   (`(isum·2s)·x = 2·(isum·s·x)` exactly, and `y + y = 2y`), on every available backend;
//! * an all-zero residual changes nothing, bit for bit;
//! * beam decoding == prefill bitwise with residual layers;
//! * loading: version 2 accepted, residual shapes checked, resident bytes include the parts.

use crate::synth::{Lo, container};
use lmk_kernels::Backend;
use lmk_model::{LanguageModel, Qwen3Model};

const TOKENS: [u32; 7] = [3, 17, 99, 42, 5, 150, 8];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Prefill log-probs + two decode steps (2 forked rows), per available backend.
fn run(lo: Lo) -> Vec<Vec<u32>> {
    let mut m = Qwen3Model::from_bytes(&container(lo, 2), 4).expect("valid synthetic model");
    let mut out = Vec::new();
    for be in Backend::available() {
        m.set_backend(be);
        let s = m.prefill(&TOKENS, None);
        out.push(bits(m.snapshot_logprobs(&s)));
        m.begin(&s);
        out.push(bits(m.step(&[0, 0], &[11, 12])));
        out.push(bits(m.step(&[1, 0], &[13, 14])));
    }
    out
}

#[test]
fn residual_copy_equals_doubled_scales() {
    let a = run(Lo::Copy);
    let b = run(Lo::Doubled);
    assert_eq!(a, b);
    assert_ne!(a, run(Lo::None), "the residual must change the result");
}

#[test]
fn zero_residual_is_a_no_op() {
    assert_eq!(run(Lo::Zero), run(Lo::None));
}

#[test]
fn backends_agree_with_residuals() {
    let r = run(Lo::Copy);
    let per = 3;
    for be in r.chunks(per).skip(1) {
        assert_eq!(be, &r[..per]);
    }
}

#[test]
fn decode_equals_prefill_with_residuals() {
    let mut m = Qwen3Model::from_bytes(&container(Lo::Copy, 2), 4).unwrap();
    let base = m.prefill(&TOKENS[..4], None);
    m.begin(&base);
    let mut rows = Vec::new();
    for (step, &t) in TOKENS[4..].iter().enumerate() {
        let lp = m.step(&[0], &[t]).to_vec();
        rows.push((step, lp));
    }
    for (step, lp) in rows {
        let full = m.prefill(&TOKENS[..5 + step], None);
        assert_eq!(bits(&lp), bits(m.snapshot_logprobs(&full)), "step {step}");
    }
}

#[test]
fn loading_checks() {
    assert!(Qwen3Model::from_bytes(&container(Lo::Copy, 1), 4).is_ok(), "v1 reader rules are unchanged");
    assert!(Qwen3Model::from_bytes(&container(Lo::None, 4), 4).is_err(), "unknown versions are refused");
    let with = Qwen3Model::from_bytes(&container(Lo::Copy, 2), 4).unwrap();
    let without = Qwen3Model::from_bytes(&container(Lo::None, 2), 4).unwrap();
    assert!(with.weights().has_residual() && !without.weights().has_residual());
    let l1 = &with.weights().layers[1];
    let extra = with.weights().bytes() - without.weights().bytes();
    assert_eq!(extra, l1.qkv.bytes() + l1.o.bytes() + l1.gate_up.bytes() + l1.down.bytes());
}

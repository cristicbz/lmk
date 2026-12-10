//! A tiny synthetic Qwen3 model (random int4 weights, no model download needed) for the
//! integration tests: `residual.rs` (residual int4 matrices) and `multi.rs` (`step_multi`).

use half::f16;
use lmk_kernels::{Q4Matrix, Scales};
use lmk_num::{LossyFrom, SaturatingFrom};

pub(crate) const VOCAB: usize = 160;
pub(crate) const HIDDEN: usize = 64;
pub(crate) const LAYERS: usize = 3;
pub(crate) const HEADS: usize = 4;
pub(crate) const KV_HEADS: usize = 2;
pub(crate) const HEAD_DIM: usize = 32;
pub(crate) const INTER: usize = 96;
pub(crate) const GROUP: usize = 32;

/// Deterministic pseudo-random numbers in [-1, 1).
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn from_seed(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let mant = u32::try_from(self.0 >> 40).expect("24 bits");
        (f32::lossy_from(mant) / 16_777_216.0) * 2.0 - 1.0
    }
}

/// A random int4 matrix (q in [-8, 7], f16 scales around `scale`).
fn q4(rng: &mut Rng, n: usize, k: usize, scale: f32) -> (Vec<i8>, Vec<f16>) {
    let q = (0..n * k).map(|_| i8::saturating_from((rng.next() * 8.0).floor()).clamp(-8, 7)).collect();
    let s = (0..n * k / GROUP).map(|_| f16::from_f32(scale * (1.0 + 0.5 * rng.next()))).collect();
    (q, s)
}

fn lmq4(n: usize, k: usize, q: &[i8], s: &[f16]) -> Vec<u8> {
    Q4Matrix::from_q(n, k, GROUP, q, Scales::F16(s.to_vec())).unwrap().to_bytes()
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Lo {
    /// no residual tensors
    None,
    /// residual = the main matrix (q, s) of layer 1
    Copy,
    /// main matrix with doubled scales, no residual (equals `Copy`)
    Doubled,
    /// residual of zeros (q = 0) on layer 1
    Zero,
}

/// LMKM bytes of the synthetic model.
pub(crate) fn container(lo: Lo, version: u32) -> Vec<u8> {
    let mut rng = Rng(7);
    let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    // embed: q8row (f32 scales, int8 rows)
    let mut e = Vec::new();
    let scales: Vec<f32> = (0..VOCAB).map(|_| 0.02 * (1.0 + 0.5 * rng.next())).collect();
    e.extend(f32b(&scales));
    e.extend((0..VOCAB * HIDDEN).map(|_| i8::saturating_from(rng.next() * 127.0).cast_unsigned()));
    tensors.push(("embed".into(), "q8row", vec![VOCAB, HIDDEN], e));
    let ones = |n: usize, rng: &mut Rng| (0..n).map(|_| 1.0 + 0.2 * rng.next()).collect::<Vec<f32>>();
    let norm = ones(HIDDEN, &mut rng);
    tensors.push(("norm".into(), "f32", vec![HIDDEN], f32b(&norm)));
    let qkv_n = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
    for i in 0..LAYERS {
        for (name, n) in [("attn_norm", HIDDEN), ("mlp_norm", HIDDEN), ("q_norm", HEAD_DIM), ("k_norm", HEAD_DIM)] {
            let v = ones(n, &mut rng);
            tensors.push((format!("l{i}.{name}"), "f32", vec![n], f32b(&v)));
        }
        for (name, n, k, sc) in [
            ("qkv", qkv_n, HIDDEN, 0.03),
            ("o", HIDDEN, HEADS * HEAD_DIM, 0.02),
            ("gate_up", 2 * INTER, HIDDEN, 0.03),
            ("down", HIDDEN, INTER, 0.02),
        ] {
            let (q, s) = q4(&mut rng, n, k, sc);
            let residual_layer = i == 1;
            let main_s = if residual_layer && lo == Lo::Doubled {
                s.iter().map(|x| f16::from_f32(2.0 * x.to_f32())).collect()
            } else {
                s.clone()
            };
            tensors.push((format!("l{i}.{name}"), "lmq4", vec![n, k], lmq4(n, k, &q, &main_s)));
            if residual_layer {
                match lo {
                    Lo::Copy => tensors.push((format!("l{i}.{name}.lo"), "lmq4", vec![n, k], lmq4(n, k, &q, &s))),
                    Lo::Zero => {
                        let z = vec![0i8; n * k];
                        tensors.push((format!("l{i}.{name}.lo"), "lmq4", vec![n, k], lmq4(n, k, &z, &s)));
                    }
                    _ => {}
                }
            }
        }
    }
    // header with 64-byte aligned offsets (fixed point on the header length)
    let config = format!(
        "{{\"vocab_size\":{VOCAB},\"hidden\":{HIDDEN},\"layers\":{LAYERS},\"heads\":{HEADS},\"kv_heads\":{KV_HEADS},\
         \"head_dim\":{HEAD_DIM},\"intermediate\":{INTER},\"rms_eps\":1e-6,\"rope_theta\":1000000.0,\"eos_token_id\":0}}"
    );
    let align = |x: usize| x.div_ceil(64) * 64;
    let mut hlen = 0;
    let mut header;
    loop {
        let mut off = align(16 + hlen);
        let mut entries = Vec::new();
        for (name, dt, shape, data) in &tensors {
            let sh = shape.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
            entries.push(format!(
                "{{\"name\":\"{name}\",\"dtype\":\"{dt}\",\"shape\":[{sh}],\"offset\":{off},\"nbytes\":{}}}",
                data.len()
            ));
            off = align(off + data.len());
        }
        header = format!("{{\"format\":\"lmkm\",\"config\":{config},\"tensors\":[{}]}}", entries.join(","));
        if header.len() == hlen {
            break;
        }
        hlen = header.len();
    }
    let mut out = b"LMKM".to_vec();
    out.extend(version.to_le_bytes());
    out.extend((header.len() as u64).to_le_bytes());
    out.extend(header.as_bytes());
    for (_, _, _, data) in &tensors {
        out.resize(align(out.len()), 0);
        out.extend(data);
    }
    out
}

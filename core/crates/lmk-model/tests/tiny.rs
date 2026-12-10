//! Tests for arbitrary small Qwen3 shapes, per-row int8 (`q8row`) body matrices (LMKM v3),
//! and vocabulary remapping (`VocabMap` / `RemappedModel` with `OTHER`).
//!
//! Runs natively (portable) and on `wasm32-wasip1` in Node/V8 (`simd128` + `relaxed-simd`).

use half::f16;
use lmk_kernels::{Backend, Q4Matrix, Scales};
use lmk_model::forward::Mode;
use lmk_model::testing::Tuning;
use lmk_model::{LanguageModel, MultiRow, Qwen3Model, RemappedModel, VocabMap};
use lmk_num::{LossyFrom, SaturatingFrom};

#[derive(Clone, Copy)]
struct Shape {
    vocab: usize,
    hidden: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BodyKind {
    Q4(usize),
    Q8,
    Mixed(usize), // even layers Q8, odd layers Q4
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let mant = u32::try_from(self.0 >> 40).expect("24 bits");
        (f32::lossy_from(mant) / 16_777_216.0) * 2.0 - 1.0
    }
}

fn q8_bytes(rng: &mut Rng, n: usize, k: usize, scale: f32) -> Vec<u8> {
    let mut b = Vec::with_capacity(4 * n + n * k);
    for _ in 0..n {
        let s = scale * (1.0 + 0.4 * rng.next());
        b.extend_from_slice(&s.to_le_bytes());
    }
    for _ in 0..n * k {
        let q = i8::saturating_from((rng.next() * 127.0).round()).clamp(-127, 127);
        b.push(q.cast_unsigned());
    }
    b
}

fn q4_bytes(rng: &mut Rng, n: usize, k: usize, group: usize, scale: f32) -> Vec<u8> {
    let q: Vec<i8> = (0..n * k).map(|_| i8::saturating_from((rng.next() * 8.0).floor()).clamp(-8, 7)).collect();
    let s: Vec<f16> = (0..n * k / group).map(|_| f16::from_f32(scale * (1.0 + 0.4 * rng.next()))).collect();
    Q4Matrix::from_q(n, k, group, &q, Scales::F16(s)).unwrap().to_bytes()
}

fn build_container(sh: Shape, kind: BodyKind, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    tensors.push(("embed".into(), "q8row", vec![sh.vocab, sh.hidden], q8_bytes(&mut rng, sh.vocab, sh.hidden, 0.002)));
    let ones = |n: usize, rng: &mut Rng| (0..n).map(|_| 1.0 + 0.15 * rng.next()).collect::<Vec<f32>>();
    let norm = ones(sh.hidden, &mut rng);
    tensors.push(("norm".into(), "f32", vec![sh.hidden], f32b(&norm)));
    let qkv_n = (sh.heads + 2 * sh.kv_heads) * sh.head_dim;
    let q_dim = sh.heads * sh.head_dim;
    for i in 0..sh.layers {
        for (name, n) in
            [("attn_norm", sh.hidden), ("mlp_norm", sh.hidden), ("q_norm", sh.head_dim), ("k_norm", sh.head_dim)]
        {
            let v = ones(n, &mut rng);
            tensors.push((format!("l{i}.{name}"), "f32", vec![n], f32b(&v)));
        }
        let use_q8 = match kind {
            BodyKind::Q4(_) => false,
            BodyKind::Q8 => true,
            BodyKind::Mixed(_) => i % 2 == 0,
        };
        let group = match kind {
            BodyKind::Q4(g) | BodyKind::Mixed(g) => g,
            BodyKind::Q8 => 0,
        };
        for (name, n, k, sc) in [
            ("qkv", qkv_n, sh.hidden, 0.025),
            ("o", sh.hidden, q_dim, 0.02),
            ("gate_up", 2 * sh.inter, sh.hidden, 0.025),
            ("down", sh.hidden, sh.inter, 0.02),
        ] {
            if use_q8 {
                tensors.push((format!("l{i}.{name}"), "q8row", vec![n, k], q8_bytes(&mut rng, n, k, sc / 16.0)));
            } else {
                tensors.push((format!("l{i}.{name}"), "lmq4", vec![n, k], q4_bytes(&mut rng, n, k, group, sc)));
            }
        }
    }
    let version: u32 = match kind {
        BodyKind::Q4(_) => 1,
        BodyKind::Q8 | BodyKind::Mixed(_) => 3,
    };
    let config = format!(
        "{{\"vocab_size\":{},\"hidden\":{},\"layers\":{},\"heads\":{},\"kv_heads\":{},\
         \"head_dim\":{},\"intermediate\":{},\"rms_eps\":1e-6,\"rope_theta\":1000000.0,\"eos_token_id\":{}}}",
        sh.vocab,
        sh.hidden,
        sh.layers,
        sh.heads,
        sh.kv_heads,
        sh.head_dim,
        sh.inter,
        sh.vocab - 2,
    );
    let align = |x: usize| x.div_ceil(64) * 64;
    let mut hlen = 0;
    let mut header;
    loop {
        let mut off = align(16 + hlen);
        let mut entries = Vec::new();
        for (name, dt, shape, data) in &tensors {
            let sh_s = shape.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
            entries.push(format!(
                "{{\"name\":\"{name}\",\"dtype\":\"{dt}\",\"shape\":[{sh_s}],\"offset\":{off},\"nbytes\":{}}}",
                data.len()
            ));
            off = align(off + data.len());
        }
        header = format!(
            "{{\"format\":\"lmkm\",\"model_id\":\"tiny-test\",\"config\":{config},\"tensors\":[{}]}}",
            entries.join(",")
        );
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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn assert_model_invariants(bytes: &[u8], toks: &[u32]) {
    let mut m = Qwen3Model::from_bytes(bytes, 8).expect("valid tiny model");
    assert_eq!(m.weights().model_id.as_deref(), Some("tiny-test"));

    // 1. All available backends agree bit-for-bit on prefill + multi-row decode + step_multi
    let mut per_be: Vec<Vec<Vec<u32>>> = Vec::new();
    for be in Backend::available() {
        m.set_backend(be);
        let s = m.prefill(toks, None);
        let lp_pre = bits(m.snapshot_logprobs(&s));
        // prefill_kv matches prefill bit-for-bit
        let skv = m.prefill_kv(toks, None);
        assert_eq!(bits(m.snapshot_logprobs(&skv)), lp_pre, "prefill_kv != prefill on {}", be.name());
        // decode step == prefill bit-for-bit (both m=1 fused and m=4 unfused)
        let base = m.prefill(&toks[..3], None);
        m.begin(&base);
        let mut dec = Vec::new();
        for &t in &toks[3..] {
            dec.push(bits(m.step(&[0], &[t])));
        }
        for (i, drow) in dec.iter().enumerate() {
            let full = m.prefill(&toks[..4 + i], None);
            assert_eq!(drow, &bits(m.snapshot_logprobs(&full)), "decode step {i} != prefill on {}", be.name());
        }
        // 4-row decode step (exercises !fuse path when m > norm_fuse_rows=2)
        m.begin(&s);
        let step4 = bits(m.step(&[0, 0, 0, 0], &[1, 2, 3, 4]));
        // verify row 2 of 4-row step matches 1-row prefill
        let mut p2 = toks.to_vec();
        p2.push(3);
        let full2 = m.prefill(&p2, None);
        let v = m.vocab_size();
        assert_eq!(&step4[2 * v..3 * v], &bits(m.snapshot_logprobs(&full2))[..], "4-row decode != prefill");
        // step_multi == prefills bit-for-bit
        let b1 = m.prefill(&toks[..2], None);
        let b2 = m.prefill(&[toks[2]], Some(&b1));
        let r0 = [toks[3], toks[4]];
        let r1 = [toks[5]];
        let r2 = [1u32, 2u32, 3u32];
        let want0 = m.score(&r0, Some(&b1));
        let want1 = m.prefill(&r1, Some(&b2));
        let want2 = m.score(&r2, Some(&b2));
        let w0_lp = bits(m.snapshot_logprobs(&want0.0));
        let w1_lp = bits(m.snapshot_logprobs(&want1));
        let w2_lp = bits(m.snapshot_logprobs(&want2.0));
        let multi = m.step_multi(&[
            MultiRow { base: &b1, tokens: &r0, keep: true, score: true },
            MultiRow { base: &b2, tokens: &r1, keep: true, score: false },
            MultiRow { base: &b2, tokens: &r2, keep: false, score: true },
        ]);
        let m_lp = bits(&multi.logprobs);
        let m_sc0 = bits(&multi.scores[0][1..]);
        let m_sc2 = bits(&multi.scores[2][1..]);
        let m_snaps = multi.snaps;
        assert_eq!(&m_lp[0..v], &w0_lp[..]);
        assert_eq!(&m_lp[v..2 * v], &w1_lp[..]);
        assert_eq!(&m_lp[2 * v..3 * v], &w2_lp[..]);
        assert_eq!(m_sc0, bits(&want0.1[1..]));
        assert_eq!(m_sc2, bits(&want2.1[1..]));
        assert_eq!(bits(m.snapshot_logprobs(m_snaps[0].as_ref().unwrap())), w0_lp);
        assert_eq!(bits(m.snapshot_logprobs(m_snaps[1].as_ref().unwrap())), w1_lp);
        assert!(m_snaps[2].is_none());

        per_be.push(vec![lp_pre, step4]);
    }
    for other in per_be.iter().skip(1) {
        assert_eq!(other, &per_be[0], "backends must match bit-for-bit");
    }

    // 2. Mode::F32 produces finite normalized log-probs close to Mode::Quant
    m.set_mode(Mode::F32);
    let sf = m.prefill(toks, None);
    let lpf = m.snapshot_logprobs(&sf).to_vec();
    let sum_f: f32 = lpf.iter().map(|&x| x.exp()).sum();
    assert!((sum_f - 1.0).abs() < 1e-3, "F32 logprobs sum {sum_f}");
    m.set_mode(Mode::Quant);
    let sq = m.prefill(toks, None);
    let lpq = m.snapshot_logprobs(&sq);
    let max_diff = lpf.iter().zip(lpq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(max_diff < 0.25, "Quant vs F32 max diff too large: {max_diff}");
}

#[test]
fn arbitrary_small_qwen3_shapes_q8_and_q4() {
    // Target ~10M student shape (smaller layers/vocab for speed) + extreme GQA / head_dim combos
    let shapes = [
        // d=256, H=4, kv=2 (gqa=2), hd=64, ff=768 (target 10M shape)
        Shape { vocab: 128, hidden: 256, layers: 2, heads: 4, kv_heads: 2, head_dim: 64, inter: 768 },
        // d=192, H=6, kv=1 (gqa=6), hd=32, ff=512
        Shape { vocab: 96, hidden: 192, layers: 2, heads: 6, kv_heads: 1, head_dim: 32, inter: 512 },
        // d=512, H=8, kv=1 (gqa=8), hd=64, ff=1024
        Shape { vocab: 64, hidden: 512, layers: 1, heads: 8, kv_heads: 1, head_dim: 64, inter: 1024 },
        // d=256, H=2, kv=2 (gqa=1, MHA), hd=128, ff=528 (not a multiple of 32, tests 16-block q8 gate_up!)
        Shape { vocab: 80, hidden: 256, layers: 2, heads: 2, kv_heads: 2, head_dim: 128, inter: 528 },
    ];
    let toks = [3u32, 17, 42, 5, 61, 8];
    for (idx, sh) in shapes.iter().enumerate() {
        let q8 = build_container(*sh, BodyKind::Q8, 100 + idx as u64);
        assert_model_invariants(&q8, &toks);
        if sh.inter % 32 == 0 && sh.head_dim % 32 == 0 && sh.hidden % 32 == 0 {
            let q4 = build_container(*sh, BodyKind::Q4(32), 200 + idx as u64);
            assert_model_invariants(&q4, &toks);
            if sh.layers >= 2 {
                let mix = build_container(*sh, BodyKind::Mixed(32), 300 + idx as u64);
                assert_model_invariants(&mix, &toks);
            }
        }
    }
}

#[test]
fn q8_body_fused_attn_and_unfused_norm_agree_bitwise() {
    let sh = Shape { vocab: 128, hidden: 256, layers: 2, heads: 4, kv_heads: 2, head_dim: 64, inter: 512 };
    let bytes = build_container(sh, BodyKind::Q8, 42);
    let toks = [2u32, 9, 31, 44, 7];
    let run_with = |t: Tuning| -> (Vec<u32>, Vec<u32>) {
        let mut m = Qwen3Model::from_bytes(&bytes, 8).unwrap();
        m.set_tuning(t);
        let s = m.prefill(&toks, None);
        let p = bits(m.snapshot_logprobs(&s));
        m.begin(&s);
        let d = bits(m.step(&[0, 0], &[11, 12]));
        (p, d)
    };
    let a = run_with(Tuning { norm_fuse_rows: 2, attn_fuse_rows: 0, attn_split: 2 });
    let b = run_with(Tuning { norm_fuse_rows: 0, attn_fuse_rows: 0, attn_split: 2 });
    let c = run_with(Tuning { norm_fuse_rows: 8, attn_fuse_rows: 8, attn_split: 2 });
    assert_eq!(a, b, "fused vs unfused norms/quant must be bit-identical");
    assert_eq!(a, c, "fused vs unfused attention must be bit-identical");
}

#[test]
fn remapped_model_other_calibration_and_all_trait_ops() {
    let sh = Shape { vocab: 64, hidden: 128, layers: 2, heads: 4, kv_heads: 2, head_dim: 32, inter: 256 };
    let bytes = build_container(sh, BodyKind::Q8, 777);
    let inner = Qwen3Model::from_bytes(&bytes, 8).unwrap();
    // Map student rows 0..63 -> distinct Qwen ids across [0..1000), row 63 -> OTHER (-1)
    let mut qwen_ids = Vec::with_capacity(sh.vocab);
    for r in 0..sh.vocab - 1 {
        qwen_ids.push(i32::try_from(r).unwrap() * 13 + 5);
    }
    qwen_ids.push(-1); // OTHER at row 63
    let other_row = sh.vocab - 1;
    let outer_vocab = 1000usize;
    let vmap = VocabMap::from_qwen_ids(qwen_ids.clone(), other_row, Some(outer_vocab), Some("en".into())).unwrap();

    // Direct inner reference
    let mut raw = Qwen3Model::from_bytes(&bytes, 8).unwrap();
    let mut remapped = RemappedModel::new(inner, vmap.clone()).unwrap();
    assert_eq!(remapped.vocab_size(), outer_vocab);

    // Input includes both mapped Qwen ids (5->0, 18->1, 31->2) and UNMAPPED Qwen ids (999->OTHER, 0->OTHER)
    let q_toks = [5u32, 999, 18, 0, 31];
    let s_toks: Vec<u32> = q_toks.iter().map(|&t| vmap.to_student(t)).collect();
    let other_u32 = u32::try_from(other_row).unwrap();
    assert_eq!(s_toks, vec![0, other_u32, 1, other_u32, 2]);

    let rs = remapped.prefill(&q_toks, None);
    let is = raw.prefill(&s_toks, None);
    let rlp = remapped.snapshot_logprobs(&rs).to_vec();
    let ilp = raw.snapshot_logprobs(&is).to_vec();
    assert_eq!(rlp.len(), outer_vocab);

    // Every mapped Qwen id equals its student row's log-prob bit-for-bit; unmapped are -inf
    let mut mapped_prob_sum = 0.0f64;
    for (q, &lp) in rlp.iter().enumerate() {
        if let Some(sr) = vmap.mapped_student(u32::try_from(q).unwrap()) {
            assert_eq!(lp.to_bits(), ilp[sr as usize].to_bits(), "mapped q={q} sr={sr}");
            mapped_prob_sum += f64::from(lp).exp();
        } else {
            assert_eq!(lp, f32::NEG_INFINITY, "unmapped q={q} must be -inf");
        }
    }
    // OTHER stayed in softmax denominator: mapped_prob_sum + P(OTHER) == 1.0
    let other_prob = f64::from(ilp[other_row]).exp();
    assert!(other_prob > 1e-4 && other_prob < 0.5, "OTHER prob unexpected: {other_prob}");
    assert!((mapped_prob_sum + other_prob - 1.0).abs() < 1e-4, "sum={mapped_prob_sum}, other={other_prob}");
    assert!(mapped_prob_sum < 1.0 - 0.5 * other_prob, "OTHER mass must reduce mapped mass below 1");

    // prefill_kv == prefill bitwise
    let rkv = remapped.prefill_kv(&q_toks, None);
    assert_eq!(bits(remapped.snapshot_logprobs(&rkv)), bits(&rlp));

    // decode step == prefill bitwise (including stepping with an unmapped token!)
    let base = remapped.prefill(&q_toks[..2], None);
    remapped.begin(&base);
    let st1 = remapped.step(&[0, 0], &[18, 777]).to_vec(); // 18 mapped, 777 unmapped -> OTHER
    let full_a = remapped.prefill(&[5, 999, 18], None);
    let full_b = remapped.prefill(&[5, 999, 777], None);
    assert_eq!(bits(&st1[..outer_vocab]), bits(remapped.snapshot_logprobs(&full_a)));
    assert_eq!(bits(&st1[outer_vocab..]), bits(remapped.snapshot_logprobs(&full_b)));

    // score(): mapped targets match snapshot_logprobs bitwise; unmapped targets MUST score -inf (NOT log P(OTHER)!)
    let score_toks = [18u32, 777, 31, 888];
    let (sc_snap, sc_lp) = remapped.score(&score_toks, Some(&base));
    assert_eq!(sc_lp.len(), 4);
    assert_eq!(sc_lp[0].to_bits(), remapped.snapshot_logprobs(&base)[18].to_bits());
    assert_eq!(sc_lp[1], f32::NEG_INFINITY, "unmapped target token in score() must be -inf, not P(OTHER)");
    let p_after_777 = remapped.prefill(&[18, 777], Some(&base));
    assert_eq!(sc_lp[2].to_bits(), remapped.snapshot_logprobs(&p_after_777)[31].to_bits());
    assert_eq!(sc_lp[3], f32::NEG_INFINITY, "unmapped target token in score() must be -inf");
    let full_sc = remapped.prefill(&score_toks, Some(&base));
    let full_sc_bits = bits(remapped.snapshot_logprobs(&full_sc));
    assert_eq!(bits(remapped.snapshot_logprobs(&sc_snap)), full_sc_bits);

    // step_multi(): scores unmapped targets as -inf, matches prefills bitwise, reports exact OTHER log-probs
    let multi = remapped.step_multi(&[
        MultiRow { base: &base, tokens: &score_toks, keep: true, score: true },
        MultiRow { base: &full_a, tokens: &[777], keep: false, score: false },
    ]);
    let multi_lp = bits(&multi.logprobs);
    let multi_other = multi.other_logps.clone();
    let multi_sc0 = multi.scores[0].clone();
    let multi_snap0 = multi.snaps[0].clone().unwrap();
    assert_eq!(&multi_lp[..outer_vocab], &full_sc_bits[..]);
    assert_eq!(multi_sc0[1], f32::NEG_INFINITY);
    assert_eq!(multi_sc0[2].to_bits(), sc_lp[2].to_bits());
    assert_eq!(multi_sc0[3], f32::NEG_INFINITY);
    let full_a_777 = remapped.prefill(&[777], Some(&full_a));
    assert_eq!(&multi_lp[outer_vocab..], &bits(remapped.snapshot_logprobs(&full_a_777))[..]);
    assert_eq!(bits(remapped.snapshot_logprobs(&multi_snap0)), full_sc_bits);
    assert_eq!(multi_other[0].to_bits(), remapped.snapshot_other_logp(&full_sc).to_bits());
    assert_eq!(multi_other[1].to_bits(), remapped.snapshot_other_logp(&full_a_777).to_bits());

    // step_topk: never returns OTHER, matches top-k of full scattered row
    remapped.begin(&base);
    let topk = remapped.step_topk(&[0], &[18], 5);
    assert_eq!(topk[0].len(), 5);
    let want_top = lmk_kernels::ops::topk(remapped.snapshot_logprobs(&full_a), 5);
    assert_eq!(topk[0], want_top);

    // set_kept(Some(&[5, 18, 999])): masks scatter while keeping OTHER in softmax denominator!
    remapped.set_kept(Some(&[5, 18, 999]));
    let kept_snap = remapped.relogit(&rs);
    let klp = remapped.snapshot_logprobs(&kept_snap);
    // Log-probs of kept mapped ids 5 and 18 are UNCHANGED (still normalized over full student vocab incl OTHER)
    assert_eq!(klp[5].to_bits(), ilp[0].to_bits());
    assert_eq!(klp[18].to_bits(), ilp[1].to_bits());
    assert_eq!(klp[31], f32::NEG_INFINITY, "unkept mapped id becomes -inf");
    assert_eq!(klp[999], f32::NEG_INFINITY, "unmapped id stays -inf even if in kept");
    remapped.set_kept(None);
    let restored = remapped.relogit(&rs);
    assert_eq!(bits(remapped.snapshot_logprobs(&restored)), bits(&rlp));
}

#[test]
fn step_topk_with_kept_and_full_head_matches_step() {
    let sh = Shape { vocab: 32, hidden: 32, layers: 2, heads: 2, kv_heads: 1, head_dim: 16, inter: 64 };
    let bytes = build_container(sh, BodyKind::Q4(16), 99);
    let mut m = Qwen3Model::from_bytes(&bytes, 8).unwrap();
    // Install a small kept subset, then override to full head (as dictation does).
    m.set_kept(Some(&[1, 5, 9]));
    m.set_full_head(true);

    let base = m.prefill(&[2, 4], None);
    m.begin(&base);
    let got = m.step_topk(&[0, 0], &[3, 6], 10);

    m.begin(&base);
    let full_rows = m.step(&[0, 0], &[3, 6]).to_vec();
    for (row_idx, top) in got.iter().enumerate() {
        let row = &full_rows[row_idx * sh.vocab..(row_idx + 1) * sh.vocab];
        let want = lmk_kernels::ops::topk(row, 10);
        assert_eq!(top.len(), want.len());
        for (&(gid, glp), &(wid, wlp)) in top.iter().zip(&want) {
            assert_eq!(gid, wid, "row {row_idx}: token id mismatch");
            assert_eq!(glp.to_bits(), wlp.to_bits(), "row {row_idx} id {gid}: score mismatch");
        }
    }
}

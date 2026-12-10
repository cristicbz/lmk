//! Forward-pass tests on the real converted model (`models/qwen3-asr-0.6b/`, or
//! `LMK_MODEL_DIR`; skipped with a message when missing):
//!
//! * parity with the float32 PyTorch reference on the same dequantised weights and the same
//!   activation quantisation (`parity.json`, written by `python -m lmkconv.parity`);
//! * beam decoding == prefill of the same tokens, bit for bit (KV chain, forks, step reuse);
//! * the trimmed head == the full head renormalised over the kept ids.

use std::path::PathBuf;
use std::sync::OnceLock;

use lmk_model::{LanguageModel, Qwen3Model};
use lmk_num::{LossyFrom, SaturatingFrom};
use serde_json::Value;

fn model_dir() -> PathBuf {
    std::env::var_os("LMK_MODEL_DIR")
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/qwen3-asr-0.6b"), PathBuf::from)
}

fn model_bytes() -> Option<&'static [u8]> {
    static B: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    B.get_or_init(|| std::fs::read(model_dir().join("model.lmq4")).ok()).as_deref()
}

fn load(cap: usize) -> Option<Qwen3Model> {
    let Some(b) = model_bytes() else {
        eprintln!("SKIPPED: {} missing (run `uv run lmkconv convert` in tools/lmkconv)", model_dir().display());
        return None;
    };
    Some(Qwen3Model::from_bytes(b, cap).expect("valid model"))
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| u32::try_from(x.as_u64().unwrap()).unwrap()).collect()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| f32::saturating_from(x.as_f64().unwrap())).collect()
}

struct Cmp {
    maxd: f32,
    top1: bool,
    kl: f64,
}

/// Compares log-probs against reference top ids/log-probs (+ probe ids): max |diff|, top-1
/// agreement, KL(ref || ours) over the reference top ids plus one bucket for the rest.
fn compare(lp: &[f32], tid: &[u32], tlp: &[f32], probes: &[(u32, f32)]) -> Cmp {
    let mut maxd = 0f32;
    for (&i, &want) in tid.iter().zip(tlp) {
        maxd = maxd.max((lp[i as usize] - want).abs());
    }
    for &(i, want) in probes {
        maxd = maxd.max((lp[i as usize] - want).abs());
    }
    let argmax = u32::try_from((0..lp.len()).max_by(|&a, &b| lp[a].total_cmp(&lp[b])).unwrap()).unwrap();
    let (mut kl, mut pin, mut qin) = (0f64, 0f64, 0f64);
    for (&i, &want) in tid.iter().zip(tlp) {
        let (p, q) = (f64::from(want), f64::from(lp[i as usize]));
        kl += p.exp() * (p - q);
        pin += p.exp();
        qin += q.exp();
    }
    let (pr, qr) = ((1.0 - pin).max(1e-12), (1.0 - qin).max(1e-12));
    kl += pr * (pr.ln() - qr.ln());
    Cmp { maxd, top1: argmax == tid[0], kl }
}

/// The float reference path (`Mode::F32`: dequantised weights, float activations, f16 KV) ==
/// PyTorch on the same weights, to float rounding; the device path (int8 activations) agrees
/// up to activation-rounding noise.
#[test]
fn parity_with_torch_reference() {
    let Some(mut m) = load(8) else { return };
    let Ok(text) = std::fs::read_to_string(model_dir().join("parity.json")) else {
        eprintln!("SKIPPED: parity.json missing (python -m lmkconv.parity)");
        return;
    };
    let fx: Value = serde_json::from_str(&text).unwrap();
    let cases = fx["cases"].as_array().unwrap();
    let (mut worst_f, mut worst_q, mut worst_kl) = (0f32, 0f32, 0f64);
    for c in cases {
        let toks = ids(&c["tokens"]);
        let pid = ids(&c["probe_ids"]);
        m.set_mode(lmk_model::model::Mode::F32);
        let s = m.prefill(&toks, None);
        let lp = m.snapshot_logprobs(&s).to_vec();
        let probes: Vec<(u32, f32)> = pid.iter().copied().zip(f32s(&c["f32_probe_lp"])).collect();
        let f = compare(&lp, &ids(&c["f32_top_ids"]), &f32s(&c["f32_top_lp"]), &probes);
        m.set_mode(lmk_model::model::Mode::Quant);
        let s = m.prefill(&toks, None);
        let lp = m.snapshot_logprobs(&s).to_vec();
        let probes: Vec<(u32, f32)> = pid.iter().copied().zip(f32s(&c["probe_lp"])).collect();
        let q = compare(&lp, &ids(&c["top_ids"]), &f32s(&c["top_lp"]), &probes);
        eprintln!(
            "{} ({} tokens): f32 path max|d| {:.1e} top-1 {} KL {:.1e} | int8-act path max|d| {:.2} top-1 {} KL {:.1e}",
            c["lang"],
            toks.len(),
            f.maxd,
            f.top1,
            f.kl,
            q.maxd,
            q.top1,
            q.kl
        );
        let lse: f64 = lp.iter().filter(|v| v.is_finite()).map(|&v| f64::from(v).exp()).sum();
        assert!((lse - 1.0).abs() < 1e-3, "probabilities sum to {lse}");
        assert!(f.top1, "f32 path top-1 differs");
        worst_f = worst_f.max(f.maxd);
        worst_q = worst_q.max(q.maxd);
        worst_kl = worst_kl.max(q.kl);
    }
    eprintln!("worst: f32 path {worst_f:.2e}, int8-act path {worst_q:.2} (KL {worst_kl:.1e})");
    assert!(worst_f < 2e-3, "f32 reference path mismatch {worst_f}");
    assert!(worst_kl < 0.03, "device path KL {worst_kl}");
}

/// Quantized device path compared against reference fp32 golden logits (`qwen3asr_golden.json`):
/// measures per-position quantization divergence across an incrementally extended snapshot.
#[test]
fn quantised_vs_fp32_golden() {
    let Some(mut m) = load(8) else { return };
    let g: Value = serde_json::from_str(
        &std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3asr_golden.json"))
            .unwrap(),
    )
    .unwrap();
    let (mut n, mut agree, mut kl_sum, mut worst_kl, mut d_sum) = (0usize, 0usize, 0f64, 0f64, 0f64);
    for c in g["cases"].as_array().unwrap() {
        let toks = ids(&c["ids"]);
        let mut snap = None;
        let mut done = 0usize;
        let (mut cn, mut ca, mut ckl) = (0, 0, 0f64);
        for rec in c["positions"].as_array().unwrap() {
            let p = usize::try_from(rec["pos"].as_u64().unwrap()).unwrap();
            let s = m.prefill(&toks[done..=p], snap.as_ref());
            done = p + 1;
            let lp = m.snapshot_logprobs(&s).to_vec();
            snap = Some(s);
            let r = &rec["fp32"];
            let lse_valid = f32::saturating_from(r["lse_valid"].as_f64().unwrap());
            // ids the model may emit (the golden top-20 can contain control tokens)
            let (tid, tlp): (Vec<u32>, Vec<f32>) = ids(&r["ids"])
                .into_iter()
                .zip(f32s(&r["logits"]))
                .filter(|&(i, _)| i < lmk_model::model::QWEN_VALID)
                .map(|(i, l)| (i, l - lse_valid))
                .unzip();
            let cm = compare(&lp, &tid, &tlp, &[]);
            let mean_d: f32 = tid.iter().zip(&tlp).map(|(&i, &w)| (lp[i as usize] - w).abs()).sum::<f32>()
                / f32::lossy_from(tid.len());
            cn += 1;
            ca += usize::from(cm.top1);
            ckl += cm.kl;
            d_sum += f64::from(mean_d);
            worst_kl = worst_kl.max(cm.kl);
        }
        eprintln!(
            "{:>18}: {cn} positions, top-1 agreement {ca}/{cn}, mean KL {:.3}",
            c["name"].as_str().unwrap(),
            ckl / f64::lossy_from(cn)
        );
        n += cn;
        agree += ca;
        kl_sum += ckl;
    }
    eprintln!(
        "all: {n} positions, top-1 agreement {:.1}%, mean KL {:.3} nats (worst {:.3}), mean |dlogprob| over golden top-20 {:.3}",
        100.0 * f64::lossy_from(agree) / f64::lossy_from(n),
        kl_sum / f64::lossy_from(n),
        worst_kl,
        d_sum / f64::lossy_from(n)
    );
    assert!(f64::lossy_from(agree) >= 0.7 * f64::lossy_from(n), "top-1 agreement too low");
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn decode_equals_prefill_bitwise() {
    let Some(mut m) = load(8) else { return };
    let base_toks: Vec<u32> = vec![22574, 1467, 510, 40, 2776, 4303, 264, 2699, 3309, 11, 646, 498, 3581, 752, 264];
    // a tree of continuations: step 0 forks row 0 into 3, step 1 forks/drops, step 2 continues
    let s0 = [1u32 + 2000, 5000, 7000];
    let base = m.prefill(&base_toks, None);
    m.begin(&base);
    let out0 = m.step(&[0, 0, 0], &s0).to_vec();
    let out1 = m.step(&[2, 0, 0, 1], &[11, 12, 13, 14]).to_vec();
    let out2 = m.step(&[3, 0], &[21, 22]).to_vec();
    let v = m.vocab_size();
    let paths: Vec<(Vec<u32>, &[f32])> = vec![
        (vec![s0[0]], &out0[0..v]),
        (vec![s0[1]], &out0[v..2 * v]),
        (vec![s0[2]], &out0[2 * v..3 * v]),
        (vec![s0[2], 11], &out1[0..v]),
        (vec![s0[0], 12], &out1[v..2 * v]),
        (vec![s0[0], 13], &out1[2 * v..3 * v]),
        (vec![s0[1], 14], &out1[3 * v..4 * v]),
        (vec![s0[1], 14, 21], &out2[0..v]),
        (vec![s0[2], 11, 22], &out2[v..2 * v]),
    ];
    for (suffix, got) in &paths {
        // one prefill of base + suffix from scratch, and one chained on the base snapshot
        let mut all = base_toks.clone();
        all.extend(suffix);
        let a = m.prefill(&all, None);
        assert_eq!(bits(m.snapshot_logprobs(&a)), bits(got), "path {suffix:?} vs prefill from scratch");
        let b = m.prefill(suffix, Some(&base));
        assert_eq!(bits(m.snapshot_logprobs(&b)), bits(got), "path {suffix:?} vs chained prefill");
    }
    // chained in two pieces, crossing a block boundary
    let long: Vec<u32> = (0..150).map(|i| 1000 + i * 37).collect();
    let one = m.prefill(&long, None);
    let p1 = m.prefill(&long[..70], None);
    let p2 = m.prefill(&long[70..], Some(&p1));
    assert_eq!(bits(m.snapshot_logprobs(&one)), bits(m.snapshot_logprobs(&p2)));
    assert_eq!(p2.len(), 150);
    assert_eq!(p2.tokens(), long);
}

/// `step_multi` over the fused search's row shapes (rows on the context, on its proper prefix
/// with the context tail first, on parked branches, teacher-forced rows) == a prefill from
/// scratch of each row's text, bit for bit, under the full and a trimmed head.
#[test]
fn multi_rows_match_prefills_on_the_real_model() {
    use lmk_model::MultiRow;
    let Some(mut m) = load(8) else { return };
    m.set_threads(4);
    let toks: Vec<u32> = vec![22574, 1467, 510, 40, 2776, 4303, 264, 2699, 3309, 11, 646, 498, 3581, 752, 264, 1661];
    let mut s = m.prefill(&toks[..6], None);
    for w in toks[6..14].chunks(2) {
        s = m.prefill(w, Some(&s));
    }
    let base = s;
    let ctx = m.prefill(&toks[14..], Some(&base));
    let tail = toks[14..].to_vec();
    let p = m.prefill(&[tail[0], tail[1], 3369], Some(&base));
    let kept: Vec<u32> = (0..151_644u32).filter(|i| i % 3 == 0 || *i < 500).collect();
    for kept in [None, Some(kept)] {
        m.set_kept(kept.as_deref());
        let t2 = [tail[0], tail[1], 1638, 9802];
        let specs: Vec<(&lmk_model::Snapshot, &[u32], bool, bool)> = vec![
            (&ctx, &[3369], false, false),
            (&ctx, &[1638], false, false),
            (&base, &t2, true, false),
            (&p, &[287], true, false),
            (&p, &[12644, 13], false, true),
            (&ctx, &[1638, 9802, 13], false, true),
        ];
        let rows: Vec<MultiRow<'_, lmk_model::Snapshot>> =
            specs.iter().map(|&(b, t, keep, score)| MultiRow { base: b, tokens: t, keep, score }).collect();
        let out = m.step_multi(&rows);
        let (lp, snaps, scores) = (out.logprobs.into_owned(), out.snaps, out.scores);
        let v = m.vocab_size();
        for (i, &(b, t, keep, score)) in specs.iter().enumerate() {
            let mut all = b.tokens();
            all.extend(t);
            let want = m.prefill(&all, None);
            assert_eq!(bits(&lp[i * v..(i + 1) * v]), bits(m.snapshot_logprobs(&want)), "row {i}");
            assert_eq!(snaps[i].as_ref().map(lmk_model::Snapshot::tokens), keep.then(|| all.clone()));
            if score {
                for j in 1..t.len() {
                    let c = m.prefill(&all[..b.len() + j], None);
                    assert_eq!(scores[i][j].to_bits(), m.snapshot_logprobs(&c)[t[j] as usize].to_bits(), "row {i}/{j}");
                }
            }
        }
    }
    // the rows on the context left its arena alone
    assert_eq!(m.prefill(&[13], Some(&ctx)).segments(), 1);
}

/// The keyboard's chains: one short prefill per word on top of the previous snapshot, the
/// intermediate snapshots dropped (only the KV of the chain survives).
#[test]
fn long_word_by_word_chain() {
    let Some(mut m) = load(4) else { return };
    let toks: Vec<u32> = (0..90).map(|i| 1000 + i * 53).collect();
    let mut snap = m.prefill(&toks[..5], None);
    let mut at = 5;
    let mut words = vec![snap.clone()];
    while at < toks.len() {
        let n = 1 + at % 3; // 1-3 tokens per word
        let end = (at + n).min(toks.len());
        snap = m.prefill(&toks[at..end], Some(&snap));
        words.push(snap.clone());
        at = end;
    }
    let c = m.config().clone();
    assert_eq!(snap.len(), toks.len());
    assert_eq!(snap.tokens(), toks);
    // every word was appended to the first prefill's arena: one contiguous run
    assert_eq!(snap.segments(), 1);
    // a branch from an older snapshot (backspace + another word) cannot append there (those
    // positions belong to the later words): it gets its own run, and nothing is overwritten
    let mid = &words[10];
    let branch = m.prefill(&[777, 778], Some(mid));
    assert_eq!(branch.segments(), 2);
    // a branch gets a small arena (most never grow); the chain's first arena has the full slack
    let per_pos = c.layers * 2 * c.kv_heads * c.head_dim * 2;
    let first = 5 + lmk_model::model::ARENA_SLACK;
    assert_eq!(branch.kv_reserved_bytes(), (first + 2 + lmk_model::model::BRANCH_SLACK) * per_pos);
    // it keeps growing word by word: when its small arena is full it moves to a full-size one
    let mut grow = branch.clone();
    for w in 0..12u32 {
        grow = m.prefill(&[900 + w], Some(&grow));
    }
    assert_eq!(grow.segments(), 3);
    let mut alt = mid.tokens();
    alt.extend([777, 778]);
    let fresh = m.prefill(&alt, None);
    assert_eq!(bits(m.snapshot_logprobs(&branch)), bits(m.snapshot_logprobs(&fresh)));
    drop(words);
    assert_eq!(snap.kv_bytes(), toks.len() * c.layers * 2 * c.kv_heads * c.head_dim * 2);
    let one = m.prefill(&toks, None);
    assert_eq!(bits(m.snapshot_logprobs(&one)), bits(m.snapshot_logprobs(&snap)));
    // decoding from the appended chain (after the branch was written) == from one prefill
    m.begin(&snap);
    let a = m.step(&[0, 0], &[11, 12]).to_vec();
    m.begin(&one);
    let b = m.step(&[0, 0], &[11, 12]).to_vec();
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn trimmed_head_renormalises() {
    let Some(mut m) = load(4) else { return };
    let toks = [22574u32, 1467, 510, 40, 2776, 4303];
    let full = m.prefill(&toks, None);
    let lpf = m.snapshot_logprobs(&full).to_vec();
    let kept: Vec<u32> = (0..151_644u32).filter(|i| i % 3 == 0 || *i < 500).collect();
    m.set_kept(Some(&kept));
    let t = m.prefill(&toks, None);
    let lpt = m.snapshot_logprobs(&t).to_vec();
    let lse_kept: f64 = kept.iter().map(|&i| f64::from(lpf[i as usize]).exp()).sum::<f64>().ln();
    let mut maxd = 0f64;
    for (i, &v) in lpt.iter().enumerate() {
        if kept.binary_search(&u32::try_from(i).unwrap()).is_ok() {
            maxd = maxd.max((f64::from(v) - (f64::from(lpf[i]) - lse_kept)).abs());
        } else {
            assert_eq!(v, f32::NEG_INFINITY, "id {i} not kept");
        }
    }
    assert!(maxd < 1e-4, "trimmed vs renormalised full: {maxd}");
    // decode under the trimmed head; relogit of the full snapshot matches the trimmed prefill
    let r = m.relogit(&full);
    let d = m
        .snapshot_logprobs(&r)
        .iter()
        .zip(&lpt)
        .filter(|(a, _)| a.is_finite())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(d < 1e-4, "relogit {d}");
    m.begin(&t);
    let o = m.step(&[0], &[264]).to_vec();
    assert!(o.iter().enumerate().all(|(i, v)| v.is_finite() == kept.binary_search(&u32::try_from(i).unwrap()).is_ok()));
    m.set_kept(None);
    let back = m.prefill(&toks, None);
    assert_eq!(bits(m.snapshot_logprobs(&back)), bits(&lpf));
}

/// `score` (teacher-forced log-probs at every position) == the prefill log-probs, bit for bit.
#[test]
fn score_matches_prefill() {
    let Some(mut m) = load(4) else { return };
    let toks: Vec<u32> = vec![22574, 1467, 510, 40, 1035, 1075, 264, 10525, 315, 15243, 13, 576];
    let base = m.prefill(&toks[..3], None);
    let (snap, lp) = m.score(&toks[3..], Some(&base));
    for i in 0..toks.len() - 3 {
        let ctx = m.prefill(&toks[3..3 + i], Some(&base));
        let want = m.snapshot_logprobs(&ctx)[toks[3 + i] as usize];
        assert_eq!(lp[i].to_bits(), want.to_bits(), "pos {i}: {} vs {want}", lp[i]);
    }
    let full = m.prefill(&toks[3..], Some(&base));
    assert_eq!(bits(m.snapshot_logprobs(&snap)), bits(m.snapshot_logprobs(&full)), "score snapshot vs prefill");
}

/// `prefill_kv` skips the head: the log-probs its snapshots compute on demand (also under a
/// kept set chosen after the prefill), `relogit`'s and `score`'s are a prefill's, bit for bit,
/// with any team size and in both arithmetic modes.
#[test]
fn deferred_head_is_bit_identical() {
    use lmk_model::model::Mode;
    let Some(mut m) = load(4) else { return };
    let toks: Vec<u32> = (0..70).map(|i| 1000 + i * 37).collect(); // 2 prefill blocks
    let kept: Vec<u32> = (0..151_644u32).filter(|i| i % 3 == 0 || *i < 500).collect();
    for threads in [1, 3, 8] {
        m.set_threads(threads);
        m.set_kept(None);
        let base = m.prefill(&toks[..5], None);
        let base_kv = m.prefill_kv(&toks[..5], None);
        assert!(base_kv.logprobs().is_none() && m.is_current(&base_kv));
        let full = m.prefill(&toks[5..], Some(&base));
        let kv = m.prefill_kv(&toks[5..], Some(&base_kv));
        assert_eq!(bits(m.snapshot_logprobs(&kv)), bits(m.snapshot_logprobs(&full)), "threads {threads}");
        assert_eq!(bits(m.snapshot_logprobs(&base_kv)), bits(m.snapshot_logprobs(&base)));
        assert!(kv.logprobs().is_some());
        let (scored, _) = m.score(&toks[5..], Some(&base_kv));
        assert_eq!(bits(m.snapshot_logprobs(&scored)), bits(m.snapshot_logprobs(&full)), "score");
        // decoding from a deferred snapshot == from a full one
        m.begin(&kv);
        let a = bits(m.step(&[0, 0], &[315, 264]));
        m.begin(&full);
        assert_eq!(a, bits(m.step(&[0, 0], &[315, 264])));
        // deferred past a kept-set change: computed under the set current when asked
        let late = m.prefill_kv(&toks, None);
        m.set_kept(Some(&kept));
        let trimmed = m.prefill(&toks, None);
        assert!(m.is_current(&late) && !m.is_current(&full));
        assert_eq!(bits(m.snapshot_logprobs(&late)), bits(m.snapshot_logprobs(&trimmed)));
        assert!(m.is_current(&late));
        let r = m.relogit(&full);
        assert_eq!(bits(m.snapshot_logprobs(&r)), bits(m.snapshot_logprobs(&trimmed)), "relogit");
    }
    m.set_kept(None);
    m.set_mode(Mode::F32);
    let a = m.prefill(&toks[..9], None);
    let b = m.prefill_kv(&toks[..9], None);
    assert_eq!(bits(m.snapshot_logprobs(&a)), bits(m.snapshot_logprobs(&b)), "f32 mode");
}

/// The fused top-k step agrees with the full rows of a normal step.
#[test]
fn step_topk_matches_full_rows() {
    let Some(mut m) = load(4) else { return };
    let base = m.prefill(&[22574, 1467, 510, 40, 1035, 1075, 264, 10525, 315], None);
    for kept in [None, Some((0..151_644u32).filter(|i| i % 2 == 0).collect::<Vec<_>>())] {
        m.set_kept(kept.as_deref());
        m.begin(&base);
        let full = m.step(&[0, 0], &[15243, 10799]).to_vec();
        m.begin(&base);
        let top = m.step_topk(&[0, 0], &[15243, 10799], 10);
        let v = m.vocab_size();
        for (r, t) in top.iter().enumerate() {
            let want = lmk_kernels::ops::topk(&full[r * v..(r + 1) * v], 10);
            assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), want.iter().map(|x| x.0).collect::<Vec<_>>());
            for (a, b) in t.iter().zip(&want) {
                assert_eq!(a.1.to_bits(), b.1.to_bits());
            }
        }
    }
}

/// Prints the digest of a fixed prefill (compare with the bench page's self-check line: the
/// same model file gives the same bits on x86, wasm and aarch64).
#[test]
fn digest_of_fixed_prefill() {
    let Some(mut m) = load(4) else { return };
    let s = m.prefill(&[22574, 1467, 510, 40, 1035, 1075, 264, 10525, 315], None);
    eprintln!(
        "digest {:016x} (backend {})",
        lmk_model::model::logprobs_digest(m.snapshot_logprobs(&s)),
        m.backend().name()
    );
}

/// The phase-fusion settings (norms on the last finisher or in their own phase, attention
/// fused into the qkv phase or split into row chunks) and the team's spin budget change who
/// computes what, never the arithmetic: every setting gives the same bits.
#[test]
fn fusion_settings_are_bit_identical() {
    use lmk_model::testing::{DEFAULT_SPIN, Tuning, set_spin};
    let Some(mut m) = load(32) else { return };
    let base_toks: Vec<u32> = (0..70).map(|i| 1000 + i * 41).collect(); // 2 prefill blocks
    let run = |m: &mut Qwen3Model| -> Vec<Vec<u32>> {
        let base = m.prefill(&base_toks, None);
        let mut out = vec![bits(m.snapshot_logprobs(&base))];
        m.begin(&base);
        let mut rows = 1;
        for &r in &[3usize, 9, 17, 2] {
            let parents: Vec<usize> = (0..r).map(|i| i % rows).collect();
            let toks: Vec<u32> = (0..u32::try_from(r).unwrap()).map(|i| 300 + i).collect();
            out.push(bits(m.step(&parents, &toks)));
            rows = r;
        }
        out
    };
    let default = Tuning::default();
    let want = run(&mut m);
    for t in [
        Tuning { norm_fuse_rows: 64, attn_fuse_rows: 64, attn_split: 1 },
        Tuning { norm_fuse_rows: 0, attn_fuse_rows: 0, attn_split: 4 },
        Tuning { norm_fuse_rows: 8, attn_fuse_rows: 16, attn_split: 2 },
    ] {
        m.set_tuning(t);
        set_spin(if t.attn_split == 4 { 0 } else { DEFAULT_SPIN });
        let got = run(&mut m);
        assert!(got == want, "tuning {t:?} changed the results");
    }
    m.set_tuning(default);
    set_spin(DEFAULT_SPIN);
}

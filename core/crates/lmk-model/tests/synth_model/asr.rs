//! Dictation pieces (`ASR.md`): the transcript post-processing and the encoder's length rules
//! against transformers' (values computed with its Python functions), and, with the model
//! package (`models/qwen3-asr-0.6b/` or `LMK_MODEL_DIR`; `audio.lmq4` there or `LMK_AUDIO`;
//! skipped with a message when missing): the prompt ids equal HF's, the streamed loader equals
//! the whole-file one, and the streaming encoder state gives the one-shot embeddings.

use crate::synth;

use std::path::PathBuf;

use half::f16;
use lmk_kernels::{Q4Matrix, Scales};
use lmk_model::asr::{
    Prompt, Stream, StreamConfig, fix_repetitions, language_code, language_name, parse_answer, partial_gap,
};
use lmk_model::encoder::{AudioEncoder, EncoderScratch, audio_tokens, post_cnn_len};
use lmk_model::mel::{BINS, CHUNK_FRAMES, N_FFT};
use lmk_model::{LanguageModel, Qwen3Model, Tokenizer};
use lmk_num::{LossyFrom, SaturatingFrom};

#[test]
fn repetition_fix_matches_transformers() {
    // transformers' `_detect_and_fix_repetitions` (threshold 20) on the same inputs
    let cases = [
        ("a".repeat(25) + "bc", "abc".to_string()),
        ("ab".repeat(25), "ab".into()),
        ("hello world".into(), "hello world".into()),
        (format!("xyz{}def", "abc".repeat(21)), "xyzabcdef".into()),
        ("ha".repeat(19) + "!", "ha".repeat(19) + "!"),
        ("x".repeat(20), "x".repeat(20)),
        ("x".repeat(21), "x".into()),
        (format!("Das ist {}gut", "ja ".repeat(30)), "Das ist ja gut".into()),
        (format!("{}end {}", "la ".repeat(22), "na".repeat(25)), "la end na".into()),
    ];
    for (input, want) in cases {
        assert_eq!(fix_repetitions(&input, 20), want, "{input:?}");
    }
}

#[test]
fn encoder_lengths_match_transformers() {
    // `_get_feat_extract_output_lengths` (n_window 50)
    for (frames, tokens) in
        [(50, 7), (99, 13), (100, 13), (101, 14), (150, 20), (199, 26), (200, 26), (588, 76), (1264, 164), (1300, 169)]
    {
        assert_eq!(audio_tokens(frames), tokens, "{frames} frames");
    }
    assert_eq!(post_cnn_len(0), 0);
    assert_eq!(post_cnn_len(CHUNK_FRAMES), 13);
}

#[test]
fn partial_schedule_caps_the_duty() {
    let cfg = StreamConfig::default(); // 0.6 s, then 1 s; at most 60% of real time
    assert_eq!(partial_gap(&cfg, true, 0.0), 9600);
    assert_eq!(partial_gap(&cfg, false, 400.0), 16000); // fast device: every 1 s
    assert_eq!(partial_gap(&cfg, false, 1500.0), 40000); // 1.5 s partials: every 2.5 s
    let off = StreamConfig { max_duty: 0.0, ..StreamConfig::default() };
    assert_eq!(partial_gap(&off, false, 1500.0), 16000);
}

#[test]
fn language_names() {
    assert_eq!(language_name("ro"), Some("Romanian"));
    assert_eq!(language_name("nb"), None);
    assert_eq!(language_code(" german "), Some("de"));
    assert_eq!(language_code("Klingon"), None);
}

fn package() -> Option<(PathBuf, PathBuf)> {
    let d = std::env::var_os("LMK_MODEL_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../models/qwen3-asr-0.6b"),
        PathBuf::from,
    );
    let a = std::env::var_os("LMK_AUDIO").map_or_else(|| d.join("audio.lmq4"), PathBuf::from);
    if d.join("tokenizer.bin").is_file() && a.is_file() {
        Some((d, a))
    } else {
        eprintln!("skipped: no package with an audio encoder at {} (LMK_MODEL_DIR, LMK_AUDIO)", d.display());
        None
    }
}

#[test]
fn prompt_ids_equal_hf() {
    let Some((dir, _)) = package() else { return };
    let tok = Tokenizer::from_bytes(&std::fs::read(dir.join("tokenizer.bin")).unwrap()).unwrap();
    let p = Prompt::new(&tok).unwrap();
    // apply_transcription_request(audio, language="en"), tokenized by HF (asr_ref's refs.json)
    assert_eq!(p.pre, [151_644, 8948, 198, 151_645, 198, 151_644, 872, 198, 151_669]);
    assert_eq!(p.post, [151_670, 151_645, 198, 151_644, 77_091, 198]);
    assert_eq!(p.language(&tok, Some("en")), [11528, 6364, 151_704]);
    assert_eq!(p.language(&tok, Some("nb")), Vec::<u32>::new());
    assert_eq!((p.audio_pad, p.asr_text, p.eos), (151_676, 151_704, [151_643, 151_645]));
    let (ids, at) = p.ids(3, &[]);
    assert_eq!(at, 9);
    assert_eq!(&ids[9..12], &[151_676; 3]);
    // an answer the model printed itself: "language German<asr_text>Hallo"
    let mut ans = Vec::new();
    tok.encode_into("language German", false, &mut ans);
    ans.push(p.asr_text);
    tok.encode_into("Hallo Welt", false, &mut ans);
    assert_eq!(parse_answer(&tok, &p, &ans, false), ("Hallo Welt".to_string(), Some("de".to_string())));
}

/// A deterministic test signal: a few tones with an envelope and a little noise (not speech;
/// the encoder only has to see the same samples both ways).
fn signal(n: usize) -> Vec<f32> {
    let mut s = 12345u32;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let t = f32::lossy_from(i) / 16000.0;
            let env = (t * 3.0).sin().abs();
            env * (0.3 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.1 * (2.0 * std::f32::consts::PI * 1330.0 * t).sin())
                + (f32::lossy_from(s >> 16) / 65536.0 - 0.5) * 0.01
        })
        .collect()
}

#[test]
fn streamed_loader_equals_whole_file() {
    struct ChunkReader<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl std::io::Read for ChunkReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let rem = self.bytes.len() - self.pos;
            if rem == 0 {
                return Ok(0);
            }
            let step =
                if self.pos < 4096 { 1 + self.pos % 13 } else { 1 + ((self.pos as u64 * 7919) % (3 << 20)) as usize };
            let n = buf.len().min(rem).min(step);
            buf[..n].copy_from_slice(&self.bytes[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }
    let Some((_, audio)) = package() else { return };
    let bytes = std::fs::read(&audio).unwrap();
    let whole = AudioEncoder::from_bytes(&bytes).unwrap();
    let streamed = AudioEncoder::from_reader(ChunkReader { bytes: &bytes, pos: 0 }, &mut |_| true).unwrap();
    assert_eq!(whole.bytes(), streamed.bytes());
    let x = signal(16000 * 2 + 1234);
    assert_eq!(whole.encode(&x), streamed.encode(&x), "streamed encoder differs");
    // truncated / foreign files fail
    assert!(AudioEncoder::from_bytes(&bytes[..bytes.len() / 2]).is_err());
    assert!(AudioEncoder::from_bytes(b"<!doctype html>").is_err());
}

#[test]
fn chunked_encoding_equals_one_shot() {
    // the streaming cache's building blocks: chunk-wise CNN + window-wise transformer == the
    // whole clip at once (11.3 s: one complete 8 s window and a partial one)
    let Some((_, audio)) = package() else { return };
    let enc = AudioEncoder::from_bytes(&std::fs::read(&audio).unwrap()).unwrap();
    let x = signal(16000 * 11 + 4800);
    let (mel, frames, padded) = enc.mel.features(&x);
    let one = enc.encode_features(&mel, padded, frames);
    let d = enc.cfg.d_model;
    let chunks = padded / CHUNK_FRAMES;
    let mut conv = Vec::new();
    for c in 0..chunks {
        conv.extend(enc.conv_chunks(&mel, padded, frames, c..c + 1));
    }
    let n = conv.len() / d;
    assert_eq!(n, audio_tokens(frames));
    let w = enc.windows(frames, n);
    assert_eq!(w, vec![(0, 104), (104, n - 104)]);
    let mut parts = Vec::new();
    for &(s, len) in &w {
        parts.extend(enc.transformer(conv[s * d..(s + len) * d].to_vec(), &[(0, len)]));
    }
    assert_eq!(parts, one, "window-wise encoding differs");
}

#[test]
fn stream_config_validation_rejects_bad_values_and_enforces_cap() {
    let bad_configs = [
        StreamConfig { partial_s: 0.0, ..Default::default() },
        StreamConfig { partial_s: -1.0, ..Default::default() },
        StreamConfig { partial_s: f32::NAN, ..Default::default() },
        StreamConfig { partial_s: f32::INFINITY, ..Default::default() },
        StreamConfig { first_partial_s: 0.0, ..Default::default() },
        StreamConfig { first_partial_s: f32::NAN, ..Default::default() },
        StreamConfig { max_s: 0.0, ..Default::default() },
        StreamConfig { max_s: -5.0, ..Default::default() },
        StreamConfig { max_s: f32::INFINITY, ..Default::default() },
        StreamConfig { max_duty: -0.5, ..Default::default() },
        StreamConfig { max_duty: f32::NAN, ..Default::default() },
    ];
    for cfg in bad_configs {
        assert!(Stream::new(cfg.clone(), Some("en")).is_err(), "should reject {cfg:?}");
    }
    // max_duty == 0.0 explicitly disables duty-cycle throttling (ASR.md) and must be accepted.
    assert!(Stream::new(StreamConfig { max_duty: 0.0, ..Default::default() }, Some("en")).is_ok());

    // Even if cfg is mutated after construction, partial_due() never returns true with 0 new audio.
    let mut s = Stream::new(StreamConfig { max_s: 1.0, ..Default::default() }, Some("en")).unwrap();
    s.cfg.partial_s = 0.0;
    s.cfg.first_partial_s = 0.0;
    assert!(!s.partial_due(), "partial_due must not fire on empty stream");

    // Enforces max_s cap cleanly (returns false once cap is reached).
    let half = vec![0.0f32; 8000];
    assert!(s.push(&half));
    assert!(!s.push(&half));
    assert_eq!(s.seconds(), 1.0);
}

#[test]
fn prompt_new_returns_err_when_special_tokens_missing() {
    // Minimal valid LMKT v1 tokenizer with only the 256 single-byte tokens (no <|audio_pad|>).
    let regex = lmk_model::tokenizer::QWEN2_REGEX.as_bytes();
    let mut buf = Vec::new();
    buf.extend_from_slice(b"LMKT");
    for w in [1u32, 256, 0, 0, 0, u32::try_from(regex.len()).unwrap()] {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    buf.extend_from_slice(regex);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(b"NFC");
    for b in 0u8..=255 {
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.push(b);
    }
    let tok = Tokenizer::from_bytes(&buf).expect("valid byte tokenizer");
    let err = Prompt::new(&tok).unwrap_err();
    assert!(err.contains("<|audio_pad|>"), "unexpected error: {err}");
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn ref_argmax(lp: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in lp.iter().enumerate() {
        if v > lp[best] {
            best = i;
        }
    }
    u32::try_from(best).unwrap()
}

/// `prefill_embeds_kv` skips the LM head (`logprobs() == None`) and produces bit-identical
/// continuation logprobs to `prefill_embeds` followed by a 1-token `prefill`.
#[test]
fn p1_prefill_embeds_kv_matches_prefill_embeds_bitwise() {
    let bytes = synth::container(synth::Lo::None, 3);
    let mut m1 = Qwen3Model::from_bytes(&bytes, 8).unwrap();
    let mut m2 = Qwen3Model::from_bytes(&bytes, 8).unwrap();
    m1.set_full_head(true);
    m2.set_full_head(true);

    let d = m1.config().hidden;
    let base_toks = [1u32, 5, 11];
    let base1 = m1.prefill_kv(&base_toks, None);
    let base2 = m2.prefill_kv(&base_toks, None);

    let win_toks = [42u32; 6];
    let embeds: Vec<f32> = (0..6 * d).map(|i| ((f32::lossy_from(i) * 0.17).sin()) * 0.4).collect();
    let s_full = m1.prefill_embeds(&win_toks, 1, &embeds[..4 * d], Some(&base1));
    let s_kv = m2.prefill_embeds_kv(&win_toks, 1, &embeds[..4 * d], Some(&base2));

    assert!(s_full.logprobs().is_some(), "prefill_embeds computes logprobs eagerly");
    assert!(s_kv.logprobs().is_none(), "prefill_embeds_kv must skip head and leave lp: None");

    // 1-token continuation produces bit-identical logprobs.
    let n1 = m1.prefill(&[19], Some(&s_full));
    let n2 = m2.prefill(&[19], Some(&s_kv));
    assert_eq!(bits(m1.snapshot_logprobs(&n1)), bits(m2.snapshot_logprobs(&n2)));

    // Even lazily calling snapshot_logprobs on s_kv itself matches s_full bit-for-bit.
    assert_eq!(bits(m1.snapshot_logprobs(&s_full)), bits(m2.snapshot_logprobs(&s_kv)));
}

/// `prefill_argmax` and `prefill_embeds_argmax` return exact same token IDs and KV
/// continuation as `prefill` / `prefill_embeds` + `snapshot_logprobs` + `argmax`, for both
/// `full_head = true` and a kept subset, across multiple decode steps.
#[test]
fn p2_prefill_argmax_matches_logprobs_argmax_full_and_kept() {
    let bytes = synth::container(synth::Lo::None, 3);
    let kept: Vec<u32> =
        (0..u32::try_from(synth::VOCAB).unwrap()).filter(|i| i % 3 == 1 || *i == 7 || *i == 120).collect();

    for (label, full_head, kept_opt) in [("full_head", true, None), ("kept_subset", false, Some(kept.as_slice()))] {
        let mut m_ref = Qwen3Model::from_bytes(&bytes, 8).unwrap();
        let mut m_fast = Qwen3Model::from_bytes(&bytes, 8).unwrap();
        m_ref.set_kept(kept_opt);
        m_fast.set_kept(kept_opt);
        m_ref.set_full_head(full_head);
        m_fast.set_full_head(full_head);

        let d = m_ref.config().hidden;
        let prompt = [2u32, 9, 15, 15, 15, 15, 22, 31];
        let embeds: Vec<f32> = (0..4 * d).map(|i| ((f32::lossy_from(i) * 0.23).cos()) * 0.5).collect();

        // Step 0: prefill_embeds vs prefill_embeds_argmax
        let mut s_ref = m_ref.prefill_embeds(&prompt, 2, &embeds, None);
        let (mut s_fast, mut tok_fast) = m_fast.prefill_embeds_argmax(&prompt, 2, &embeds, None);
        assert!(s_fast.logprobs().is_none(), "{label}: prefill_embeds_argmax must leave lp: None");

        let mut tok_ref = ref_argmax(m_ref.snapshot_logprobs(&s_ref));
        assert_eq!(tok_fast, tok_ref, "{label}: step 0 argmax mismatch");

        // Steps 1..=6: prefill(&[tok]) vs prefill_argmax(&[tok])
        for step in 1..=6 {
            s_ref = m_ref.prefill(&[tok_ref], Some(&s_ref));
            let (next_s, next_t) = m_fast.prefill_argmax(&[tok_fast], Some(&s_fast));
            assert!(next_s.logprobs().is_none(), "{label} step {step}: prefill_argmax must leave lp: None");
            s_fast = next_s;
            tok_fast = next_t;
            tok_ref = ref_argmax(m_ref.snapshot_logprobs(&s_ref));
            assert_eq!(tok_fast, tok_ref, "{label}: step {step} argmax mismatch");
        }

        // Verify KV continuation after argmax steps is bit-identical to full-logprobs path.
        let end_ref = m_ref.prefill(&[5], Some(&s_ref));
        let end_fast = m_fast.prefill(&[5], Some(&s_fast));
        assert_eq!(
            bits(m_ref.snapshot_logprobs(&end_ref)),
            bits(m_fast.snapshot_logprobs(&end_fast)),
            "{label}: KV continuation diverged after argmax steps"
        );
    }
}

/// Builds a compact synthetic `audio.lmq4` container (Q4 weights + one residual `.lo` layer)
/// so `EncoderScratch` reuse can be tested without external model downloads.
fn synthetic_audio_encoder() -> AudioEncoder {
    const D: usize = 64;
    const LAYERS: usize = 2;
    const HEADS: usize = 4;
    const FFN: usize = 128;
    const MELS: usize = 128;
    const CH: usize = 32;
    const OUT: usize = 64;
    const GROUP: usize = 32;

    let mut rng = synth::Rng::from_seed(42);
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let rand_f32 =
        |rng: &mut synth::Rng, n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.next() * scale).collect() };
    let rand_q4 = |rng: &mut synth::Rng, n: usize, k: usize, scale: f32| -> Vec<u8> {
        let q: Vec<i8> = (0..n * k).map(|_| i8::saturating_from((rng.next() * 8.0).floor()).clamp(-8, 7)).collect();
        let s: Vec<f16> = (0..n * k / GROUP).map(|_| f16::from_f32(scale * (1.0 + 0.3 * rng.next()))).collect();
        Q4Matrix::from_q(n, k, GROUP, &q, Scales::F16(s)).unwrap().to_bytes()
    };

    let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    // Hann-like window & non-negative mel filterbank
    let win: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * f32::lossy_from(i) / f32::lossy_from(N_FFT)).cos())
        .collect();
    tensors.push(("audio.window".into(), "f32", vec![N_FFT], f32b(&win)));
    let mel: Vec<f32> = (0..BINS * MELS).map(|i| (f32::lossy_from(i % 19) + 0.5) * 0.01).collect();
    tensors.push(("audio.mel".into(), "f32", vec![BINS, MELS], f32b(&mel)));
    tensors.push(("audio.pos".into(), "f32", vec![13, D], f32b(&rand_f32(&mut rng, 13 * D, 0.05))));
    tensors.push(("audio.conv1.w".into(), "f32", vec![CH, 9], f32b(&rand_f32(&mut rng, CH * 9, 0.1))));
    tensors.push(("audio.conv1.b".into(), "f32", vec![CH], f32b(&rand_f32(&mut rng, CH, 0.02))));
    tensors.push(("audio.conv2.w".into(), "lmq4", vec![CH, CH * 9], rand_q4(&mut rng, CH, CH * 9, 0.04)));
    tensors.push(("audio.conv2.b".into(), "f32", vec![CH], f32b(&rand_f32(&mut rng, CH, 0.02))));
    tensors.push(("audio.conv3.w".into(), "lmq4", vec![CH, CH * 9], rand_q4(&mut rng, CH, CH * 9, 0.04)));
    tensors.push(("audio.conv3.b".into(), "f32", vec![CH], f32b(&rand_f32(&mut rng, CH, 0.02))));
    tensors.push(("audio.conv_out.w".into(), "lmq4", vec![D, CH * 16], rand_q4(&mut rng, D, CH * 16, 0.03)));
    for i in 0..LAYERS {
        let ones = |rng: &mut synth::Rng, n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + 0.1 * rng.next()).collect() };
        tensors.push((format!("audio.l{i}.ln1.w"), "f32", vec![D], f32b(&ones(&mut rng, D))));
        tensors.push((format!("audio.l{i}.ln1.b"), "f32", vec![D], f32b(&rand_f32(&mut rng, D, 0.02))));
        tensors.push((format!("audio.l{i}.qkv.w"), "lmq4", vec![3 * D, D], rand_q4(&mut rng, 3 * D, D, 0.04)));
        if i == 0 {
            tensors.push((format!("audio.l{i}.qkv.w.lo"), "lmq4", vec![3 * D, D], rand_q4(&mut rng, 3 * D, D, 0.01)));
        }
        tensors.push((format!("audio.l{i}.qkv.b"), "f32", vec![3 * D], f32b(&rand_f32(&mut rng, 3 * D, 0.02))));
        tensors.push((format!("audio.l{i}.o.w"), "lmq4", vec![D, D], rand_q4(&mut rng, D, D, 0.04)));
        tensors.push((format!("audio.l{i}.o.b"), "f32", vec![D], f32b(&rand_f32(&mut rng, D, 0.02))));
        tensors.push((format!("audio.l{i}.ln2.w"), "f32", vec![D], f32b(&ones(&mut rng, D))));
        tensors.push((format!("audio.l{i}.ln2.b"), "f32", vec![D], f32b(&rand_f32(&mut rng, D, 0.02))));
        tensors.push((format!("audio.l{i}.fc1.w"), "lmq4", vec![FFN, D], rand_q4(&mut rng, FFN, D, 0.04)));
        tensors.push((format!("audio.l{i}.fc1.b"), "f32", vec![FFN], f32b(&rand_f32(&mut rng, FFN, 0.02))));
        tensors.push((format!("audio.l{i}.fc2.w"), "lmq4", vec![D, FFN], rand_q4(&mut rng, D, FFN, 0.04)));
        tensors.push((format!("audio.l{i}.fc2.b"), "f32", vec![D], f32b(&rand_f32(&mut rng, D, 0.02))));
    }
    tensors.push(("audio.ln_post.w".into(), "f32", vec![D], f32b(&vec![1.0; D])));
    tensors.push(("audio.ln_post.b".into(), "f32", vec![D], f32b(&vec![0.0; D])));
    tensors.push(("audio.proj1.w".into(), "lmq4", vec![D, D], rand_q4(&mut rng, D, D, 0.04)));
    tensors.push(("audio.proj1.b".into(), "f32", vec![D], f32b(&rand_f32(&mut rng, D, 0.02))));
    tensors.push(("audio.proj2.w".into(), "lmq4", vec![OUT, D], rand_q4(&mut rng, OUT, D, 0.04)));
    tensors.push(("audio.proj2.b".into(), "f32", vec![OUT], f32b(&rand_f32(&mut rng, OUT, 0.02))));

    let config = format!(
        "{{\"d_model\":{D},\"layers\":{LAYERS},\"heads\":{HEADS},\"ffn\":{FFN},\"mels\":{MELS},\
          \"conv_channels\":{CH},\"output_dim\":{OUT},\"n_window\":50,\"n_window_infer\":400,\
          \"positions\":13,\"audio_token_id\":1,\"min_samples\":400}}"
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
    let mut out = Vec::new();
    out.extend_from_slice(b"LMKM");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for (_, _, _, data) in &tensors {
        out.resize(align(out.len()), 0);
        out.extend_from_slice(data);
    }
    AudioEncoder::from_bytes(&out).expect("synthetic audio encoder")
}

/// `AudioEncoder` with a reused `EncoderScratch` across calls of different shapes
/// (growing across multiple chunks/windows, then shrinking again) matches fresh allocations.
#[test]
fn p3_encoder_scratch_reuse_matches_fresh_across_shapes() {
    let enc = synthetic_audio_encoder();
    let mut scratch = EncoderScratch::default();
    // Different shapes: short (<1 s), multi-chunk (2.4 s), multi-window (9.3 s), then short again (0.6 s).
    for samples in [11_200usize, 38_400, 148_800, 9_600] {
        let pcm = signal(samples);
        let fresh = enc.encode(&pcm);
        let reused = enc.encode_with_scratch(&pcm, &mut scratch);
        assert_eq!(fresh.len(), reused.len(), "output length mismatch for {samples} samples");
        let max_abs_diff = fresh.iter().zip(&reused).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 1e-6,
            "EncoderScratch reuse differed for {samples} samples: max_abs_diff={max_abs_diff}"
        );
    }
}

//! Dictation timing on one WAV file (also as wasm32-wasip1 in Node's V8, single thread):
//!
//! ```text
//! cargo run --release -p lmk-model --example asr_bench -- <model dir> <audio.lmq4> <clip.wav> [lang] [reps]
//! RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release -p lmk-model \
//!     --no-default-features --example asr_bench --target wasm32-wasip1
//! node tools/wasi-run.mjs target/wasm32-wasip1/release/examples/asr_bench.wasm <dir> <audio> <wav> en
//! ```
//!
//! A 6th argument `stream` (or `stream-prefix`) also feeds the clip as a stream (200 ms pushes,
//! partials when due as fast as they run, then the final) and prints each decode's cost.
//!
//! Prints the front end, the encoder's CNN and transformer parts, the decoder prefill (prompt
//! with the audio embeddings) and the greedy decode, each per second of audio (real-time
//! factor), and the transcript.

use std::time::Instant;

use lmk_model::asr::{self, Prompt};
use lmk_model::encoder::AudioEncoder;
use lmk_model::mel::CHUNK_FRAMES;
use lmk_model::{Qwen3Model, Tokenizer};
use lmk_num::{LossyFrom, SaturatingFrom};

fn clock() -> f64 {
    use std::sync::OnceLock;
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

fn read_wav(p: &str) -> Vec<f32> {
    let d = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    let mut pos = 12;
    let mut fmt = (0u16, 0u16, 0u16);
    while pos + 8 <= d.len() {
        let size = u32::from_le_bytes(d[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &d[pos + 8..(pos + 8 + size).min(d.len())];
        let u16_at = |o: usize| u16::from_le_bytes(body[o..o + 2].try_into().unwrap());
        if &d[pos..pos + 4] == b"fmt " {
            fmt = (u16_at(0), u16_at(2), u16_at(14));
        } else if &d[pos..pos + 4] == b"data" {
            let x: Vec<f32> = match (fmt.0, fmt.2) {
                (3, 32) => body.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
                (1, 16) => {
                    body.as_chunks::<2>().0.iter().map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0).collect()
                }
                f => panic!("{p}: format {f:?}"),
            };
            let ch = usize::from(fmt.1);
            return x.chunks_exact(ch).map(|c| c.iter().sum::<f32>() / f32::lossy_from(ch)).collect();
        }
        pos += 8 + size + (size & 1);
    }
    panic!("{p}: no data")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, audio, wav) = (&a[1], &a[2], &a[3]);
    let lang = a.get(4).map(String::as_str);
    let reps: usize = a.get(5).map_or(1, |x| x.parse().unwrap());
    let stream = a.get(6).map(String::as_str);
    let t = clock();
    let enc = AudioEncoder::from_bytes(&std::fs::read(audio).expect("audio container")).expect("encoder");
    let tok = Tokenizer::from_bytes(&std::fs::read(format!("{dir}/tokenizer.bin")).unwrap()).unwrap();
    let mut model = Qwen3Model::from_bytes(&std::fs::read(format!("{dir}/model.lmq4")).unwrap(), 32).unwrap();
    println!(
        "loaded in {:.0} ms: encoder {:.1} MB, decoder {:.1} MB, backend {}",
        clock() - t,
        f64::lossy_from(enc.bytes()) / 1e6,
        f64::lossy_from(model.resident_bytes()) / 1e6,
        model.backend().name()
    );
    let pcm = read_wav(wav);
    let secs = f64::lossy_from(pcm.len()) / 16000.0;
    let prompt = Prompt::new(&tok).unwrap();
    for rep in 0..reps {
        let t0 = clock();
        let (mel, frames, padded) = enc.mel.features(&pcm);
        let t1 = clock();
        let x = enc.conv_chunks(&mel, padded, frames, 0..padded / CHUNK_FRAMES);
        let t2 = clock();
        let n = x.len() / enc.cfg.d_model;
        let w = enc.windows(frames, n);
        let emb = enc.transformer(x, &w);
        let t3 = clock();
        let d = asr::transcribe(
            &mut model,
            &tok,
            &prompt,
            &emb,
            lang,
            &[],
            asr::max_new_tokens(f32::saturating_from(secs)),
        );
        let per = |ms: f64| ms / 1000.0 / secs;
        println!(
            "rep {rep}: {secs:.1} s audio, {n} audio tokens | mel {:.0} ms (RTF {:.4}) | CNN {:.0} ms ({:.3}) | \
             transformer {:.0} ms ({:.3}) | prefill {} tok {:.0} ms ({:.3}, {:.1} ms/tok) | decode {} tok {:.0} ms \
             ({:.1} ms/tok) | total RTF {:.3}",
            t1 - t0,
            per(t1 - t0),
            t2 - t1,
            per(t2 - t1),
            t3 - t2,
            per(t3 - t2),
            d.prompt_tokens,
            d.prefill_ms,
            per(d.prefill_ms),
            d.prefill_ms / f64::lossy_from(d.prompt_tokens),
            d.new_tokens,
            d.decode_ms,
            d.decode_ms / f64::lossy_from(d.new_tokens.max(1)),
            per(clock() - t0)
        );
        if rep == 0 {
            println!("{}", d.text);
        }
    }
    if let Some(mode) = stream {
        let cfg = asr::StreamConfig { final_prefix: mode == "stream-prefix", ..Default::default() };
        let mut s = asr::Stream::new(cfg, lang).unwrap();
        let mut busy = 0f64;
        for chunk in pcm.chunks(3200) {
            s.push(chunk);
            if s.partial_due() {
                let t0 = clock();
                let (p, t) = s.partial(&enc, &mut model, &tok, &prompt);
                let ms = clock() - t0;
                busy += ms;
                println!(
                    "partial at {:.1} s: {ms:.0} ms (mel {:.0} conv {:.0} enc {:.0} base {:.0} prefill {:.0} decode {:.0};                      {} prompt + {} prefix + {} new tok) {}",
                    s.seconds(),
                    t.mel_ms,
                    t.conv_ms,
                    t.encoder_ms,
                    t.base_ms,
                    t.prefill_ms,
                    t.decode_ms,
                    t.prompt_tokens,
                    t.prefix_tokens,
                    t.new_tokens,
                    p.text
                );
            }
        }
        let t0 = clock();
        let (f, t) = s.finish(&enc, &mut model, &tok, &prompt);
        let ms = clock() - t0;
        println!(
            "final: {ms:.0} ms (mel {:.0} conv {:.0} enc {:.0} base {:.0} prefill {:.0} decode {:.0}; {} prompt + {}              prefix + {} new tok); partials busy {busy:.0} ms for {secs:.1} s of audio\n{}",
            t.mel_ms,
            t.conv_ms,
            t.encoder_ms,
            t.base_ms,
            t.prefill_ms,
            t.decode_ms,
            t.prompt_tokens,
            t.prefix_tokens,
            t.new_tokens,
            f.text
        );
    }
}

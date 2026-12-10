//! Dictation parity and WER runs against `lmkconv asr-ref` references (`ASR.md`).
//!
//! ```text
//! cargo run --release -p lmk-model --example asr_eval -- \
//!     --model-dir ../models/qwen3-asr-0.6b --audio audio-q4.lmq4 --refs build/asr_ref \
//!     [--out hyps.json] [--threads 8] [--langs en,de] [--limit 20] [--parity] [--no-decode]
//! ```
//!
//! `--auto`: no language hint (the model names the language; `detected` in the output).
//!
//! `--stream`: each clip is also fed as a stream (200 ms pushes, partials when due, then the
//! final; `--final-prefix` reuses the last partial) and the final compared with the one-shot
//! decode (equal token ids expected without `--final-prefix`).
//!
//! `--parity`: for the clips with dumped tensors, the max |Δ| of the log-mel features and the
//! relative L2 error / cosine of the encoder output vs HF. Otherwise (and also with it, unless
//! `--no-decode`) every clip is transcribed with the language forced and the transcripts written
//! as JSON (`lmkconv asr-wer` scores them).

use std::path::PathBuf;
use std::time::Instant;

use lmk_model::asr::{self, Prompt};
use lmk_model::encoder::AudioEncoder;
use lmk_model::{Qwen3Model, Tokenizer};
use lmk_num::LossyFrom;

fn read_f32(p: &std::path::Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn read_wav(p: &str) -> Vec<f32> {
    let d = std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}"));
    assert!(&d[..4] == b"RIFF" && &d[8..12] == b"WAVE", "{p}: not a WAV");
    let mut pos = 12;
    let mut fmt = (0u16, 0u16, 0u32, 0u16);
    while pos + 8 <= d.len() {
        let id = &d[pos..pos + 4];
        let size = u32::from_le_bytes(d[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &d[pos + 8..(pos + 8 + size).min(d.len())];
        if id == b"fmt " {
            let u16_at = |o: usize| u16::from_le_bytes(body[o..o + 2].try_into().unwrap());
            let mut tag = u16_at(0);
            if tag == 0xFFFE {
                tag = u16_at(24);
            }
            fmt = (tag, u16_at(2), u32::from_le_bytes(body[4..8].try_into().unwrap()), u16_at(14));
        } else if id == b"data" {
            let (tag, ch, rate, bits) = fmt;
            assert_eq!(rate, 16000, "{p}: {rate} Hz");
            let x: Vec<f32> = match (tag, bits) {
                (3, 32) => body.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
                (1, 16) => {
                    body.as_chunks::<2>().0.iter().map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0).collect()
                }
                _ => panic!("{p}: format {tag}/{bits}"),
            };
            let ch = usize::from(ch);
            return x.chunks_exact(ch).map(|c| c.iter().sum::<f32>() / f32::lossy_from(ch)).collect();
        }
        pos += 8 + size + (size & 1);
    }
    panic!("{p}: no data")
}

fn main() {
    let mut model_dir = PathBuf::from("../models/qwen3-asr-0.6b");
    let mut audio_path = PathBuf::new();
    let mut refs = PathBuf::new();
    let mut out: Option<PathBuf> = None;
    let mut threads = 8usize;
    let mut langs: Option<Vec<String>> = None;
    let mut limit = usize::MAX;
    let (mut parity, mut decode, mut stream, mut final_prefix, mut auto) = (false, true, false, false, false);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut v = || args.next().expect("value");
        match a.as_str() {
            "--model-dir" => model_dir = v().into(),
            "--audio" => audio_path = v().into(),
            "--refs" => refs = v().into(),
            "--out" => out = Some(v().into()),
            "--threads" => threads = v().parse().unwrap(),
            "--langs" => langs = Some(v().split(',').map(str::to_string).collect()),
            "--limit" => limit = v().parse().unwrap(),
            "--parity" => parity = true,
            "--no-decode" => decode = false,
            "--stream" => stream = true,
            "--final-prefix" => final_prefix = true,
            "--auto" => auto = true,
            _ => panic!("unknown argument {a}"),
        }
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let t = Instant::now();
    let enc_bytes = std::fs::read(&audio_path).unwrap_or_else(|e| panic!("{}: {e}", audio_path.display()));
    let enc = AudioEncoder::from_bytes(&enc_bytes).expect("audio container");
    drop(enc_bytes);
    eprintln!(
        "encoder: {:.1} MB resident, loaded in {:.1} s",
        f64::lossy_from(enc.bytes()) / 1e6,
        t.elapsed().as_secs_f64()
    );
    let rj: serde_json::Value = serde_json::from_slice(&std::fs::read(refs.join("refs.json")).unwrap()).unwrap();
    let clips: Vec<&serde_json::Value> = rj["clips"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| langs.as_ref().is_none_or(|l| l.iter().any(|x| x == c["lang"].as_str().unwrap())))
        .collect();
    let mut per_lang: std::collections::HashMap<String, usize> = std::collections::HashMap::default();
    let clips: Vec<_> = clips
        .into_iter()
        .filter(|c| {
            let n = per_lang.entry(c["lang"].as_str().unwrap().to_string()).or_default();
            *n += 1;
            *n <= limit
        })
        .collect();

    if parity {
        println!(
            "| clip | mel frames | max abs mel diff | enc rows | enc rel L2 | enc min cosine | enc max abs diff |"
        );
        println!("|---|---|---|---|---|---|---|");
        for c in &clips {
            let id = c["id"].as_str().unwrap();
            let mel_p = refs.join(format!("{id}.mel.f32"));
            if !mel_p.exists() {
                continue;
            }
            let pcm = read_wav(c["file"].as_str().unwrap());
            let (mel, frames, padded) = enc.mel.features(&pcm);
            let hf_mel = read_f32(&mel_p);
            assert_eq!(hf_mel.len(), mel.len(), "{id}: mel shape");
            assert_eq!(frames as u64, c["mel_frames"].as_u64().unwrap(), "{id}: frames");
            let mel_diff = mel.iter().zip(&hf_mel).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            // the encoder on HF's own features (isolates the encoder from the front end)
            let e = enc.encode_features(&hf_mel, padded, frames);
            let hf = read_f32(&refs.join(format!("{id}.enc.f32")));
            assert_eq!(e.len(), hf.len(), "{id}: encoder rows");
            let d = 1024;
            let (mut num, mut den, mut min_cos, mut max_abs) = (0f64, 0f64, 1f64, 0f32);
            for (a, b) in e.chunks_exact(d).zip(hf.chunks_exact(d)) {
                let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
                for (&x, &y) in a.iter().zip(b) {
                    num += f64::from(x - y).powi(2);
                    den += f64::from(y).powi(2);
                    ab += f64::from(x) * f64::from(y);
                    aa += f64::from(x).powi(2);
                    bb += f64::from(y).powi(2);
                    max_abs = max_abs.max((x - y).abs());
                }
                min_cos = min_cos.min(ab / (aa.sqrt() * bb.sqrt()));
            }
            println!(
                "| {id} | {frames} | {mel_diff:.2e} | {} | {:.2e} | {min_cos:.6} | {max_abs:.2e} |",
                e.len() / d,
                (num / den).sqrt()
            );
        }
    }
    if !decode {
        return;
    }
    let tok = Tokenizer::from_bytes(&std::fs::read(model_dir.join("tokenizer.bin")).unwrap()).unwrap();
    let mut model = Qwen3Model::from_bytes(&std::fs::read(model_dir.join("model.lmq4")).unwrap(), 32).unwrap();
    model.set_threads(threads);
    let prompt = Prompt::new(&tok).unwrap();
    let mut res = Vec::new();
    let (mut tot_audio, mut tot_enc, mut tot_pre, mut tot_dec) = (0f64, 0f64, 0f64, 0f64);
    for c in &clips {
        let lang = c["lang"].as_str().unwrap();
        let pcm = read_wav(c["file"].as_str().unwrap());
        let secs = f32::lossy_from(pcm.len()) / 16000.0;
        let t0 = Instant::now();
        let emb = enc.encode(&pcm);
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        // the prompt must equal HF's
        let n_audio = emb.len() / 1024;
        let (ids, _) = prompt.ids(n_audio, &prompt.language(&tok, Some(lang)));
        let hf_ids: Vec<u32> =
            c["prompt_ids"].as_array().unwrap().iter().map(|v| u32::try_from(v.as_u64().unwrap()).unwrap()).collect();
        assert_eq!(ids, hf_ids, "{}: prompt differs from HF's", c["id"]);
        if auto {
            eprintln!("(auto language: no hint)");
        }
        let hint = if auto { None } else { Some(lang) };
        let d = asr::transcribe(&mut model, &tok, &prompt, &emb, hint, &[], asr::max_new_tokens(secs));
        let hf_gen: Vec<u32> =
            c["gen_ids"].as_array().unwrap().iter().map(|v| u32::try_from(v.as_u64().unwrap()).unwrap()).collect();
        let hf_gen: Vec<u32> = hf_gen.into_iter().filter(|t| !prompt.eos.contains(t)).collect();
        tot_audio += f64::from(secs);
        tot_enc += enc_ms;
        tot_pre += d.prefill_ms;
        tot_dec += d.decode_ms;
        eprintln!(
            "{} {:.1}s enc {:.0} ms prefill {:.0} ms ({} tok) decode {:.0} ms ({} tok) {} | {}",
            c["id"].as_str().unwrap(),
            secs,
            enc_ms,
            d.prefill_ms,
            d.prompt_tokens,
            d.decode_ms,
            d.new_tokens,
            if d.ids == hf_gen { "==HF" } else { "!=HF" },
            d.text
        );
        let mut rec = serde_json::json!({
            "lang": lang, "file": c["file"], "id": c["id"], "text": d.text, "ids": d.ids, "detected": d.language,
            "same_ids": d.ids == hf_gen, "seconds": secs, "enc_ms": enc_ms, "prefill_ms": d.prefill_ms,
            "decode_ms": d.decode_ms, "new_tokens": d.new_tokens, "prompt_tokens": d.prompt_tokens,
        });
        if stream {
            let cfg = asr::StreamConfig { final_prefix, ..Default::default() };
            let mut s = asr::Stream::new(cfg, Some(lang)).unwrap();
            let mut partials = Vec::new();
            let mut work = 0f64;
            for chunk in pcm.chunks(3200) {
                s.push(chunk);
                if s.partial_due() {
                    let t0 = Instant::now();
                    let (p, _) = s.partial(&enc, &mut model, &tok, &prompt);
                    work += t0.elapsed().as_secs_f64() * 1000.0;
                    partials.push(p.text);
                }
            }
            let t0 = Instant::now();
            let (f, ft) = s.finish(&enc, &mut model, &tok, &prompt);
            let final_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  stream: {} partials ({:.0} ms), final {:.0} ms (mel {:.0} conv {:.0} enc {:.0} base {:.0} prefill {:.0}                  decode {:.0}, {} prefix + {} new tok) {} | {}",
                partials.len(),
                work,
                final_ms,
                ft.mel_ms,
                ft.conv_ms,
                ft.encoder_ms,
                ft.base_ms,
                ft.prefill_ms,
                ft.decode_ms,
                ft.prefix_tokens,
                ft.new_tokens,
                if f.ids == d.ids { "==one-shot" } else { "!=one-shot" },
                f.text
            );
            rec["stream_text"] = f.text.clone().into();
            rec["stream_same"] = (f.ids == d.ids).into();
            rec["partials"] = partials.into();
            rec["stream_final_ms"] = final_ms.into();
            rec["stream_partial_ms"] = work.into();
        }
        res.push(rec);
    }
    eprintln!(
        "total: {:.1} s audio, encoder {:.1} s (RTF {:.3}), prefill {:.1} s (RTF {:.3}), decode {:.1} s (RTF {:.3}), {threads} threads",
        tot_audio,
        tot_enc / 1000.0,
        tot_enc / 1000.0 / tot_audio,
        tot_pre / 1000.0,
        tot_pre / 1000.0 / tot_audio,
        tot_dec / 1000.0,
        tot_dec / 1000.0 / tot_audio
    );
    if let Some(o) = out {
        std::fs::write(&o, serde_json::to_vec_pretty(&res).unwrap()).unwrap();
        eprintln!("wrote {}", o.display());
    }
}

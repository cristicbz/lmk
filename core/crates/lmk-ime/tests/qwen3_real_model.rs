//! Real-model Qwen3-ASR-0.6B integration test (auto-skipped if `qwen3-asr-0.6b` is absent under
//! `LMK_MODELS_DIR` or `models/`). Loads the package READ-ONLY via streaming `ModelSource::PackageDir`,
//! verifies kept tokens, fused search, noisy typing autocorrect, undo, glide LM rescoring, emoji LM,
//! and WAV dictation via the typed UniFFI `ImeSession` API.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use lmk_ime::harness::{Layout, float_to_i16, layer_geometry};
use lmk_ime::protocol::{
    ActionOutcome, AsyncEditReason, DictationOptions, DictationPhase, EditOp, EditorFlags, EditorSnapshot, EmojiMode,
    EngineState, ImeAction, ImeEvent, ModelSource, PredictTiming, SessionConfig, ShiftMode, TapSrc, TouchInput,
    UndoKind,
};
use lmk_ime::{ImeListener, ImeSession};
use lmk_num::{LossyFrom, SaturatingFrom};

fn models_root() -> PathBuf {
    std::env::var_os("LMK_MODELS_DIR")
        .map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models"), PathBuf::from)
}

fn default_model_dir() -> PathBuf {
    models_root().join("qwen3-asr-0.6b")
}

fn test_wav_path() -> PathBuf {
    std::env::var_os("LMK_TEST_WAV").map_or_else(|| models_root().join("test-audio/en_sample.wav"), PathBuf::from)
}

fn snap(before: &str) -> EditorSnapshot {
    let utf16 = u32::saturating_from(before.encode_utf16().count());
    EditorSnapshot {
        before_cursor: before.to_string(),
        selected: String::new(),
        after_cursor: String::new(),
        sel_start_utf16: utf16,
        sel_end_utf16: utf16,
    }
}

fn i16_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Reads a mono 16 kHz IEEE float32 or PCM int16 WAV file into `Vec<f32>`.
fn read_wav_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    assert!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut pos = 12usize;
    let mut fmt_tag = 1u16;
    let mut bits = 16u16;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &bytes[pos + 8..(pos + 8 + sz).min(bytes.len())];
        if id == b"fmt " && body.len() >= 16 {
            fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            return match (fmt_tag, bits) {
                (3, 32) => body.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
                (1, 16) => {
                    body.as_chunks::<2>().0.iter().map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0).collect()
                }
                other => panic!("unsupported wav format {other:?}"),
            };
        }
        pos += 8 + sz + (sz & 1);
    }
    panic!("wav missing data chunk");
}

fn shared_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared")
}

struct Collector {
    events: Mutex<Vec<ImeEvent>>,
    cv: Condvar,
}

impl Collector {
    fn new() -> Arc<Self> {
        Arc::new(Self { events: Mutex::new(Vec::new()), cv: Condvar::new() })
    }

    fn wait_until<F>(&self, timeout: Duration, mut f: F) -> Option<ImeEvent>
    where
        F: FnMut(&ImeEvent) -> bool,
    {
        let deadline = Instant::now() + timeout;
        let mut g = self.events.lock().unwrap();
        loop {
            if let Some(ev) = g.iter().rev().find(|e| f(e)) {
                return Some(ev.clone());
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            let (ng, _) = self.cv.wait_timeout(g, rem).unwrap();
            g = ng;
        }
    }

    fn count(&self) -> usize {
        self.events.lock().unwrap().len()
    }

    fn wait_after<F>(&self, from_idx: usize, timeout: Duration, mut f: F) -> Option<ImeEvent>
    where
        F: FnMut(&ImeEvent) -> bool,
    {
        let deadline = Instant::now() + timeout;
        let mut g = self.events.lock().unwrap();
        loop {
            if let Some(ev) = g.iter().skip(from_idx).find(|e| f(e)) {
                return Some(ev.clone());
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            let (ng, _) = self.cv.wait_timeout(g, rem).unwrap();
            g = ng;
        }
    }
}

impl ImeListener for Collector {
    fn on_event(&self, event: ImeEvent) {
        self.events.lock().unwrap().push(event);
        self.cv.notify_all();
    }
}

#[test]
fn qwen3_real_model_streaming_load_and_noisy_autocorrect() {
    let model_dir = default_model_dir();
    if !model_dir.join("model.lmq4").exists() {
        assert!(
            std::env::var_os("LMK_MODELS_DIR").is_none(),
            "LMK_MODELS_DIR is set, but {} is missing",
            model_dir.join("model.lmq4").display()
        );
        eprintln!("[skip] real model not present at {}", model_dir.display());
        return;
    }

    let layout_json = std::fs::read_to_string(shared_dir().join("layout.json")).unwrap();
    let languages_json = std::fs::read_to_string(shared_dir().join("languages.json")).unwrap();
    let emoji_catalog_json = std::fs::read_to_string(shared_dir().join("emoji/catalog.json")).ok();
    let layout = Layout::from_json(&layout_json).unwrap();
    let letters = layer_geometry(&layout, "letters").unwrap();
    let key_xy = |ch: &str| {
        let k = letters.chars.iter().find(|c| c.ch == ch).expect("char key");
        (k.cx, k.cy)
    };

    let collector = Collector::new();
    let t_load = Instant::now();
    let cfg = SessionConfig {
        layout_json,
        languages_json,
        languages: vec!["en".into()],
        aspect: 1.35,
        emoji_catalog_json,
        lexicons_dir: Some(shared_dir().join("lexicon").to_string_lossy().into_owned()),
        emoji_keywords_dir: Some(shared_dir().join("emoji/keywords").to_string_lossy().into_owned()),
        emoji_recents: vec![],
        emoji_tones: HashMap::new(),
        model: ModelSource::PackageDir { path: model_dir.to_string_lossy().into_owned() },
        threads: 4,
        touch_v2: true,
        allow_ac_completions: false,
        debug: false,
    };
    let session = ImeSession::new(cfg, Box::new(collector.clone())).expect("create real-model session");

    let ready_ev = collector
        .wait_until(Duration::from_secs(60), |e| {
            matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready | EngineState::Failed, .. })
        })
        .expect("timed out waiting for Qwen3 model load");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let ImeEvent::EngineStatus {
        state,
        model_id,
        backend,
        threads,
        kept_tokens,
        dictation_available,
        memory_bytes,
        error,
        ..
    } = ready_ev
    else {
        unreachable!()
    };
    assert_eq!(state, EngineState::Ready, "model load failed: {error:?}");
    assert_eq!(model_id.as_deref(), Some("qwen3-asr-0.6b"));
    assert_eq!(kept_tokens, Some(58_811));
    assert!(dictation_available);
    assert!(memory_bytes > 200_000_000, "unexpected resident memory_bytes={memory_bytes}");

    // Verify Loading progress events were emitted while streaming
    let loading_count = collector
        .events
        .lock()
        .unwrap()
        .iter()
        .filter(|e| matches!(e, ImeEvent::EngineStatus { state: EngineState::Loading, .. }))
        .count();
    assert!(loading_count >= 2, "expected multiple streaming Loading progress events, got {loading_count}");

    let mut timings: Vec<(String, PredictTiming)> = Vec::new();
    let tap_and_wait = |timings: &mut Vec<(String, PredictTiming)>,
                        label: &str,
                        x: f32,
                        y: f32,
                        t_ms: i64|
     -> (ActionOutcome, ImeEvent) {
        let idx = collector.count();
        let out = session
            .act(ImeAction::Touch {
                input: TouchInput {
                    layer: "letters".into(),
                    x,
                    y,
                    src: TapSrc::Touch,
                    upper: false,
                    on_bar: false,
                    timestamp_ms: t_ms,
                },
            })
            .expect("touch action");
        let ev = collector
            .wait_after(idx, Duration::from_secs(15), |e| matches!(e, ImeEvent::StripUpdated { .. }))
            .unwrap_or_else(|| panic!("timed out waiting for StripUpdated after {label}"));
        if let ImeEvent::StripUpdated { timing: Some(t), .. } = &ev {
            timings.push((label.to_string(), *t));
        }
        (out, ev)
    };

    // --- Scenario 1: "I would like a cup of tez " -> autocorrect to "tea "! ---
    let idx0 = collector.count();
    let _ = session.start_input(&snap("I would like a cup of "), EditorFlags::default());
    let init_ev = collector
        .wait_after(idx0, Duration::from_secs(15), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("initial next-word prediction");
    if let ImeEvent::StripUpdated { timing: Some(t), .. } = &init_ev {
        timings.push(("ctx1:init".into(), *t));
    }

    // Allow background engine idle slices to finish upgrading the `" "` token-path index
    std::thread::sleep(Duration::from_millis(600));

    let (tx, ty) = key_xy("t");
    let (ex, ey) = key_xy("e");
    let (ax, ay) = key_xy("a");
    let (zx, zy) = key_xy("z");
    let _ = tap_and_wait(&mut timings, "tez:t", tx, ty, 100);
    let _ = tap_and_wait(&mut timings, "tez:e", ex, ey, 200);
    let (z_out, z_ev) = tap_and_wait(&mut timings, "tez:z", ax * 0.42 + zx * 0.58, ay * 0.42 + zy * 0.58, 300);
    assert_eq!(session.debug_editor_snapshot().0, "I would like a cup of tez");
    assert!(z_out.foreground_us < 10_000, "foreground took {} us", z_out.foreground_us);
    if let ImeEvent::StripUpdated { strip, .. } = &z_ev {
        assert_eq!(
            strip.center.as_ref().map(|s| (s.text.as_str(), s.bold)),
            Some(("tea", true)),
            "expected bold 'tea' in center slot, got {strip:?}"
        );
    }
    let sp1 = session.act(ImeAction::Space { timestamp_ms: 400 }).unwrap();
    assert_eq!(session.debug_editor_snapshot().0, "I would like a cup of tea ");
    assert_eq!(sp1.undo.map(|u| u.kind), Some(UndoKind::Autocorrect));

    // --- Scenario 2: "Thank you so mich " -> autocorrect to "much "! ---
    let idx1 = collector.count();
    let _ = session.start_input(&snap("Thank you so "), EditorFlags::default());
    let _ = collector
        .wait_after(idx1, Duration::from_secs(15), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("ctx2 initial prediction");

    for (i, ch) in (0i64..).zip(["m", "i", "c", "h"]) {
        let (x, y) = key_xy(ch);
        let _ = tap_and_wait(&mut timings, &format!("mich:{ch}"), x, y, 1000 + i * 100);
    }
    assert_eq!(session.debug_editor_snapshot().0, "Thank you so mich");
    let sp2 = session.act(ImeAction::Space { timestamp_ms: 1500 }).unwrap();
    assert_eq!(session.debug_editor_snapshot().0, "Thank you so much ");
    assert_eq!(sp2.undo.map(|u| u.kind), Some(UndoKind::Autocorrect));

    // Backspace immediately restores "mich"
    let _ = session.act(ImeAction::Backspace).unwrap();
    assert_eq!(session.debug_editor_snapshot().0, "Thank you so mich");

    // --- Scenario 3: Glide + Qwen3 LM `rank` rescoring ---
    let idx_g = collector.count();
    let _ = session.start_input(&snap("Where do you "), EditorFlags::default());
    let _ = collector
        .wait_after(idx_g, Duration::from_secs(15), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("ctx3 initial prediction");

    let idx_rank = collector.count();
    let (lx, ly) = key_xy("l");
    let (ix, iy) = key_xy("i");
    let (ox, oy) = key_xy("o");
    let (vx, vy) = key_xy("v");
    let (ex2, ey2) = key_xy("e");
    let io_x = ix * 0.35 + ox * 0.65;
    let io_y = iy * 0.35 + oy * 0.65;
    let pts = [(lx, ly), (io_x, io_y), (vx, vy), (ex2, ey2)];
    assert!(session.glide_start("l".into(), lx, ly, 0, 1.35));
    let mut t_g = 0i64;
    for pair in pts.windows(2) {
        for step in 1i16..=5 {
            t_g += 15;
            let f = f32::from(step) / 5.0;
            let x = pair[0].0 + (pair[1].0 - pair[0].0) * f;
            let y = pair[0].1 + (pair[1].1 - pair[0].1) * f;
            session.glide_move(x, y, t_g);
        }
    }
    let glide_out = session.glide_end(ShiftMode::Off, false, 1.35);
    assert!(!glide_out.edits.is_empty());
    let initial_glided = session.debug_editor_snapshot().0;
    assert_eq!(initial_glided, "Where do you love ", "expected initial geo commit 'love'");

    let rank_ev = collector
        .wait_after(idx_rank, Duration::from_secs(15), |e| {
            matches!(e, ImeEvent::AsyncEdit { reason: AsyncEditReason::GlideLmReplace, .. })
        })
        .expect("expected Qwen3 LM GlideLmReplace replacing 'love' with 'live'");
    let ImeEvent::AsyncEdit { edits, reason, .. } = rank_ev else { unreachable!() };
    assert_eq!(reason, AsyncEditReason::GlideLmReplace);
    assert!(
        edits.iter().all(|op| matches!(op, EditOp::ReplaceSurrounding { expected_before: Some(_), .. })),
        "GlideLmReplace must emit guarded EditOp: {edits:?}"
    );
    assert_eq!(session.debug_editor_snapshot().0, "Where do you live ");

    // --- Scenario 4: Real Qwen3 LM emoji search (with sloppy taps) & "for this message" ---
    let _ = session.start_input(&snap("Happy birthday! Let's celebrate with cake "), EditorFlags::default());
    let idx_em_fm = collector.count();
    let _ = session.set_emoji_mode(EmojiMode::Grid);
    let em_fm_lm = collector
        .wait_after(idx_em_fm, Duration::from_secs(15), |e| {
            matches!(e, ImeEvent::EmojiResults { for_message: true, from_lm: true, .. })
        })
        .expect("expected Qwen3 LM for_message EmojiResults");
    let ImeEvent::EmojiResults { results: fm_lm_res, timing_ms: fm_ms, .. } = em_fm_lm else { unreachable!() };
    assert!(
        fm_lm_res.iter().take(12).any(|r| matches!(r.emoji.as_str(), "🎂" | "🎉" | "🥳" | "🎈" | "🍰")),
        "expected celebratory/cake emoji from Qwen3 LM for_message, got {:?}",
        fm_lm_res.iter().take(10).map(|r| &r.emoji).collect::<Vec<_>>()
    );

    // Emoji search with sloppy touch tap ("pizzs" where 's' is pulled toward 'a') -> 🍕!
    let _ = session.set_emoji_mode(EmojiMode::Search);
    let idx_em_q = collector.count();
    let (px, py) = key_xy("p");
    let (ix_e, iy_e) = key_xy("i");
    let (zx_e, zy_e) = key_xy("z");
    let (ax_e, ay_e) = key_xy("a");
    let (sx_e, sy_e) = key_xy("s");
    for (k_idx, (x, y)) in
        [(px, py), (ix_e, iy_e), (zx_e, zy_e), (zx_e, zy_e), (ax_e * 0.42 + sx_e * 0.58, ay_e * 0.42 + sy_e * 0.58)]
            .into_iter()
            .enumerate()
    {
        let _ = session
            .act(ImeAction::Touch {
                input: TouchInput {
                    layer: "letters".into(),
                    x,
                    y,
                    src: TapSrc::Touch,
                    upper: false,
                    on_bar: false,
                    timestamp_ms: 5000 + i64::try_from(k_idx).unwrap_or(0) * 20,
                },
            })
            .unwrap();
    }
    let em_q_lm = collector
        .wait_after(idx_em_q, Duration::from_secs(15), |e| {
            matches!(
                e,
                ImeEvent::EmojiResults { query, for_message: false, from_lm: true, .. } if query == "pizzs"
            )
        })
        .expect("expected Qwen3 LM emoji search results for sloppy 'pizzs'");
    let ImeEvent::EmojiResults { results: q_lm_res, timing_ms: q_ms, .. } = em_q_lm else { unreachable!() };
    assert!(
        q_lm_res.iter().take(5).any(|r| r.emoji == "🍕"),
        "expected 🍕 in top 5 for sloppy 'pizzs', got {:?}",
        q_lm_res.iter().take(5).map(|r| &r.emoji).collect::<Vec<_>>()
    );
    let _ = session.set_emoji_mode(EmojiMode::Off);
    eprintln!(
        "  emoji_lm: for_message={fm_ms:.1}ms (top={:?}), search('pizzs')={q_ms:.1}ms (top={:?})",
        fm_lm_res.first().map(|r| r.emoji.as_str()),
        q_lm_res.first().map(|r| r.emoji.as_str()),
    );

    // --- Scenario 5: WAV Dictation (48 kHz -> Blackman-sinc 16 kHz -> Qwen3-ASR) ---
    let clip_path = test_wav_path();
    if clip_path.exists() {
        let mem_before_audio = {
            let d = session.diagnostics();
            assert!(!d.dictation_loaded);
            d.memory_bytes
        };

        let mut wav_16k = read_wav_f32(&clip_path);
        let peak = wav_16k.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if peak > 1e-6 && peak < 0.2 {
            let gain = 0.4 / peak;
            for x in &mut wav_16k {
                *x = (*x * gain).clamp(-1.0, 1.0);
            }
        }
        let mut wav_48k = Vec::with_capacity(wav_16k.len() * 3);
        for w in wav_16k.windows(2) {
            wav_48k.push(w[0]);
            wav_48k.push(w[0] * (2.0 / 3.0) + w[1] * (1.0 / 3.0));
            wav_48k.push(w[0] * (1.0 / 3.0) + w[1] * (2.0 / 3.0));
        }
        if let Some(&last) = wav_16k.last() {
            wav_48k.extend_from_slice(&[last, last, last]);
        }
        let pcm_48k = float_to_i16(&wav_48k);

        let _ = session.start_input(&snap("News update: "), EditorFlags::default());
        let idx_dict = collector.count();
        let t_dict_load = Instant::now();
        session.dictation_start(DictationOptions {
            sample_rate: 48_000,
            partial_s: Some(2.0),
            final_prefix: Some(true),
        });
        let rec_ev = collector
            .wait_after(idx_dict, Duration::from_secs(60), |e| {
                matches!(e, ImeEvent::Dictation { phase: DictationPhase::Recording | DictationPhase::Error, .. })
            })
            .expect("timed out waiting for dictation Recording");
        let audio_load_ms = t_dict_load.elapsed().as_secs_f64() * 1e3;
        assert!(
            matches!(rec_ev, ImeEvent::Dictation { phase: DictationPhase::Recording, .. }),
            "expected Recording, got {rec_ev:?}"
        );

        let mem_with_audio = {
            let d = session.diagnostics();
            assert!(d.dictation_loaded, "dictation_loaded should be true after lazy load");
            d.memory_bytes
        };
        assert!(
            mem_with_audio > mem_before_audio + 150_000_000,
            "expected audio encoder to add >150 MB, before={mem_before_audio} after={mem_with_audio}"
        );

        // Stream 48 kHz PCM via exported LE16 byte API in 200 ms chunks (9600 samples = 19200 bytes)
        let mut max_meter = 0.0f32;
        for chunk in pcm_48k.chunks(9600) {
            let m = session.push_audio_pcm(i16_to_le_bytes(chunk), 48_000).unwrap();
            if m > max_meter {
                max_meter = m;
            }
        }
        assert!(max_meter > 0.3, "expected non-trivial audio meter, got {max_meter}");

        let idx_stop = collector.count();
        session.dictation_stop();
        let ins_ev = collector
            .wait_after(idx_stop, Duration::from_secs(60), |e| {
                matches!(e, ImeEvent::AsyncEdit { reason: AsyncEditReason::DictationInsert, .. })
            })
            .expect("expected AsyncEdit(DictationInsert)");
        let ImeEvent::AsyncEdit { undo, .. } = ins_ev else { unreachable!() };
        assert_eq!(undo.map(|u| u.kind), Some(UndoKind::Dictation));

        let idle_ev = collector
            .wait_after(idx_stop, Duration::from_secs(10), |e| {
                matches!(e, ImeEvent::Dictation { phase: DictationPhase::Idle, timing: Some(_), .. })
            })
            .expect("expected final Dictation(Idle) with timing");
        let ImeEvent::Dictation { timing: Some(dt), .. } = idle_ev else { unreachable!() };

        let text_after_dict = session.debug_editor_snapshot().0;
        eprintln!(
            "  dictation: audio_load={audio_load_ms:.1}ms audio={:.0}ms final={:.1}ms (mel={:.1} conv={:.1} enc={:.1} prefill={:.1} dec={:.1}) text={text_after_dict:?}",
            dt.audio_ms, dt.final_ms, dt.mel_ms, dt.conv_ms, dt.encoder_ms, dt.prefill_ms, dt.decode_ms
        );
        let lower = text_after_dict.to_lowercase();
        let ref_words = ["governor", "office", "nineteen", "injured", "police", "officers"];
        let hits = ref_words.iter().filter(|&&w| lower.contains(w)).count();
        assert!(hits >= 5, "expected >=5/6 key FLEURS words in transcript, got {hits}/6: {text_after_dict:?}");

        // Backspace immediately undoes the entire dictated transcript!
        let _ = session.act(ImeAction::Backspace).unwrap();
        assert_eq!(session.debug_editor_snapshot().0, "News update: ");

        // Verify typing prediction still works cleanly right after dictation
        let idx_post = collector.count();
        let (tx2, ty2) = key_xy("t");
        let _ = session
            .act(ImeAction::Touch {
                input: TouchInput {
                    layer: "letters".into(),
                    x: tx2,
                    y: ty2,
                    src: TapSrc::Touch,
                    upper: false,
                    on_bar: false,
                    timestamp_ms: 9000,
                },
            })
            .unwrap();
        let post_ev = collector
            .wait_after(idx_post, Duration::from_secs(15), |e| matches!(e, ImeEvent::StripUpdated { .. }))
            .expect("typing prediction after dictation must still work");
        assert!(matches!(post_ev, ImeEvent::StripUpdated { .. }));

        // trim_memory reclaims encoder RAM (>150 MB) while keeping dictation_available == true
        let idx_unload = collector.count();
        session.trim_memory();
        let unload_ev = collector
            .wait_after(idx_unload, Duration::from_secs(10), |e| {
                matches!(e, ImeEvent::EngineStatus { memory_bytes, .. } if *memory_bytes < mem_with_audio - 150_000_000)
            })
            .expect("expected EngineStatus showing audio encoder RAM reclaimed");
        if let ImeEvent::EngineStatus { dictation_available, memory_bytes, .. } = unload_ev {
            assert!(dictation_available, "audio.lmq4 is still on disk so dictation_available stays true");
            let reclaimed = mem_with_audio.saturating_sub(memory_bytes);
            eprintln!(
                "  audio_ram: before={:.1}MB with_audio={:.1}MB after_unload={:.1}MB reclaimed={:.1}MB",
                f64::lossy_from(mem_before_audio) / 1e6,
                f64::lossy_from(mem_with_audio) / 1e6,
                f64::lossy_from(memory_bytes) / 1e6,
                f64::lossy_from(reclaimed) / 1e6,
            );
            assert!(reclaimed > 150_000_000, "expected >150 MB reclaimed, got {reclaimed}");
        }
        let d_after = session.diagnostics();
        assert!(!d_after.dictation_loaded);
    } else {
        eprintln!("[skip] WAV clip not present at {}", clip_path.display());
    }

    // Report diagnostics and latency summary
    let diag = session.diagnostics();
    assert_eq!(diag.model_id.as_deref(), Some("qwen3-asr-0.6b"));

    let mut ks_ms: Vec<f64> =
        timings.iter().filter(|(lbl, _)| !lbl.ends_with(":init")).map(|(_, t)| t.total_ms).collect();
    ks_ms.sort_by(f64::total_cmp);
    let p50 = ks_ms[ks_ms.len() / 2];
    let p95 = ks_ms[((ks_ms.len() - 1) * 95) / 100];

    eprintln!(
        "\n=== Qwen3-ASR-0.6B Real-Model Report ===\n\
         backend={:?} threads={threads} kept_tokens={kept_tokens:?} mem={:.1} MB load={load_ms:.1} ms\n\
         keystroke latency (n={}): p50={p50:.1} ms, p95={p95:.1} ms (diag p50={:.1} ms, fg p50={} us)",
        backend,
        f64::lossy_from(memory_bytes) / 1e6,
        ks_ms.len(),
        diag.predict_p50_ms,
        diag.foreground_p50_us,
    );
    for (lbl, t) in &timings {
        eprintln!(
            "  {lbl:10} total={:6.1}ms prefill={:6.1}ms step={:6.1}ms search={:5.1}ms rows={:2} ctx={:2} cache={}",
            t.total_ms, t.prefill_ms, t.step_ms, t.search_ms, t.rows, t.ctx_tokens, t.cache_hit
        );
    }
}

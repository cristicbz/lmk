//! End-to-end `lmk-ime` benchmark binary (x86_64 host + `arm64-v8a` Android CLI).
//!
//! Usage:
//!   cargo run --release -p lmk-ime --example ime_bench -- [model_dir] [--shared <dir>] [--fleurs-wav <wav>] [--threads <n>]
//!   cargo run --release -p lmk-ime --example ime_bench -- --tiny-root <models_dir> [--threads <n>]
//!
//! Cross-compile for Pixel / GrapheneOS (run via `adb push` + `adb shell`):
//!   cargo ndk -t arm64-v8a -P 33 build --release -p lmk-ime --example ime_bench

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use lmk_ime::harness::{
    DEFAULT_GLIDE, GLIDE_WORDS, GlideIndex, GlideKey, GlidePoint, Layout, UpperMode, decode_glide, detect_big_mid_cpus,
    detect_mobile_threads, float_to_i16, layer_geometry,
};
use lmk_ime::protocol::{
    AsyncEditReason, DictationOptions, DictationPhase, EditorFlags, EditorSnapshot, EmojiMode, EngineState, ImeAction,
    ImeEvent, ModelSource, PredictTiming, SessionConfig, ShiftMode, TapSrc, TouchInput,
};
use lmk_ime::{ImeListener, ImeSession};
use lmk_num::{LossyFrom, SaturatingFrom};

fn default_models_dir() -> PathBuf {
    std::env::var_os("LMK_MODELS_DIR")
        .map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models"), PathBuf::from)
}

fn default_model_dir() -> PathBuf {
    default_models_dir().join("qwen3-asr-0.6b")
}

fn default_wav_path() -> PathBuf {
    std::env::var_os("LMK_TEST_WAV")
        .map_or_else(|| default_models_dir().join("test-audio/en_sample.wav"), PathBuf::from)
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

struct Collector {
    events: Mutex<Vec<ImeEvent>>,
    cv: Condvar,
}

impl Collector {
    fn new() -> Arc<Self> {
        Arc::new(Self { events: Mutex::new(Vec::new()), cv: Condvar::new() })
    }

    fn count(&self) -> usize {
        self.events.lock().unwrap().len()
    }

    fn wait_after<F>(&self, from_idx: usize, timeout: Duration, mut pred: F) -> Option<ImeEvent>
    where
        F: FnMut(&ImeEvent) -> bool,
    {
        let deadline = Instant::now() + timeout;
        let mut g = self.events.lock().unwrap();
        loop {
            if let Some(ev) = g.iter().skip(from_idx).find(|e| pred(e)) {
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

fn stats_f64(mut xs: Vec<f64>) -> (f64, f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    xs.sort_by(f64::total_cmp);
    let mean = xs.iter().sum::<f64>() / f64::lossy_from(xs.len());
    let p50 = xs[xs.len() / 2];
    let p95 = xs[((xs.len() - 1) * 95) / 100];
    (mean, p50, p95)
}

fn read_wav_f32(path: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut fmt_tag = 1u16;
    let mut bits = 16u16;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body = &bytes[pos + 8..(pos + 8 + sz).min(bytes.len())];
        if id == b"fmt " && body.len() >= 16 {
            fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            return match (fmt_tag, bits) {
                (3, 32) => Some(body.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()),
                (1, 16) => {
                    Some(body.as_chunks::<2>().0.iter().map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0).collect())
                }
                _ => None,
            };
        }
        pos += 8 + sz + (sz & 1);
    }
    None
}

fn read_proc_vmrss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn run_tiny_family_bench(tiny_root: &Path, shared_dir: &Path, threads: u32) {
    let layout_json = std::fs::read_to_string(shared_dir.join("layout.json")).expect("read layout.json");
    let languages_json = std::fs::read_to_string(shared_dir.join("languages.json")).expect("read languages.json");
    let emoji_catalog_json = std::fs::read_to_string(shared_dir.join("emoji/catalog.json")).ok();
    let layout = Layout::from_json(&layout_json).expect("parse layout");
    let letters = layer_geometry(&layout, "letters").expect("letters geometry");
    let key_xy = |ch: &str| {
        let k = letters.chars.iter().find(|c| c.ch == ch).expect("char key");
        (k.cx, k.cy)
    };

    let mut lang_dirs = HashMap::new();
    for lang in ["en", "ro", "fr", "de", "es", "it", "pt"] {
        let d = tiny_root.join(format!("tiny-{lang}-10m"));
        if d.join("model.lmq4").is_file() {
            lang_dirs.insert(lang.to_string(), d.to_string_lossy().into_owned());
        }
    }
    let qwen_dir = tiny_root.join("qwen3-asr-0.6b");
    let dictation_dir = qwen_dir.join("audio.lmq4").is_file().then(|| qwen_dir.to_string_lossy().into_owned());

    println!("=== lmk-ime TinyFamily Multi-Language Benchmark ===");
    println!(
        "arch={} os={} kernel_backend={} req_threads={} installed_tiny={:?}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        lmk_model::backend_name(),
        threads,
        lang_dirs.keys().collect::<Vec<_>>()
    );
    let rss_base = read_proc_vmrss_mb().unwrap_or(0.0);
    println!("[0. Baseline] VmRSS={rss_base:.1} MB");

    let collector = Collector::new();
    let t_load = Instant::now();
    let session = ImeSession::new(
        SessionConfig {
            layout_json,
            languages_json,
            languages: vec!["en".into()],
            aspect: 1.35,
            emoji_catalog_json,
            lexicons_dir: Some(shared_dir.join("lexicon").to_string_lossy().into_owned()),
            emoji_keywords_dir: Some(shared_dir.join("emoji/keywords").to_string_lossy().into_owned()),
            emoji_recents: vec![],
            emoji_tones: HashMap::new(),
            model: ModelSource::TinyFamily { lang_dirs, dictation_dir },
            threads,
            touch_v2: true,
            allow_ac_completions: false,
            debug: false,
        },
        Box::new(collector.clone()),
    )
    .expect("create TinyFamily ImeSession");

    let ready = collector
        .wait_after(0, Duration::from_secs(30), |e| {
            matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready | EngineState::Failed, .. })
        })
        .expect("tiny ready");
    let load_1_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let ImeEvent::EngineStatus { state, model_id, loaded_models, threads: used_t, memory_bytes: mem1, error, .. } =
        ready
    else {
        unreachable!()
    };
    assert_eq!(state, EngineState::Ready, "tiny load failed: {error:?}");

    // Warm 1-lang typing benchmark
    let idx_w = collector.count();
    let _ = session.start_input(&snap("I would like a cup of "), EditorFlags::default());
    let _ = collector.wait_after(idx_w, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    std::thread::sleep(Duration::from_millis(250));
    let rss_1 = read_proc_vmrss_mb().unwrap_or(0.0);
    println!(
        "[1. 1-Lang (en)] model={:?} loaded={:?} threads={} load={:.1} ms | resident={:.1} MB | VmRSS={:.1} MB (+{:.1} MB)",
        model_id,
        loaded_models,
        used_t,
        load_1_ms,
        f64::lossy_from(mem1) / 1e6,
        rss_1,
        rss_1 - rss_base
    );

    let mut ks_timings: Vec<PredictTiming> = Vec::new();
    let mut t_ms = 100i64;
    let mut type_word = |chars: &[(&str, Option<(&str, f32)>)]| {
        for &(ch, pull) in chars {
            let (mut x, mut y) = key_xy(ch);
            if let Some((toward, w)) = pull {
                let (tx, ty) = key_xy(toward);
                x = x * (1.0 - w) + tx * w;
                y = y * (1.0 - w) + ty * w;
            }
            let idx = collector.count();
            t_ms += 60;
            let _ = session.act(ImeAction::Touch {
                input: TouchInput {
                    layer: "letters".into(),
                    x,
                    y,
                    src: TapSrc::Touch,
                    upper: false,
                    on_bar: false,
                    timestamp_ms: t_ms,
                },
            });
            if let Some(ImeEvent::StripUpdated { timing: Some(t), .. }) =
                collector.wait_after(idx, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
            {
                ks_timings.push(t);
            }
        }
        let idx = collector.count();
        t_ms += 60;
        let _ = session.act(ImeAction::Space { timestamp_ms: t_ms });
        if let Some(ImeEvent::StripUpdated { timing: Some(t), .. }) =
            collector.wait_after(idx, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        {
            ks_timings.push(t);
        }
    };

    type_word(&[("t", None), ("e", None), ("z", Some(("a", 0.42)))]);
    let s1 = session.debug_editor_snapshot().0;
    let idx2 = collector.count();
    let _ = session.start_input(&snap("Thank you so "), EditorFlags::default());
    let _ = collector.wait_after(idx2, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    type_word(&[("m", None), ("i", None), ("c", None), ("h", None)]);
    type_word(&[("f", None), ("o", None), ("r", None)]);
    type_word(&[("h", None), ("e", None), ("l", None), ("p", None), ("i", None), ("n", None), ("g", None)]);
    type_word(&[("u", None), ("s", None)]);
    type_word(&[("t", None), ("o", None), ("d", None), ("a", None), ("y", None)]);
    let s2 = session.debug_editor_snapshot().0;
    let (lm_mean, lm_p50, lm_p95) = stats_f64(ks_timings.iter().map(|t| t.total_ms).collect());
    println!(
        "[2. Tiny Typing (en)] n={} mean={:.2} ms p50={:.2} ms p95={:.2} ms | s1={s1:?} | s2={s2:?}",
        ks_timings.len(),
        lm_mean,
        lm_p50,
        lm_p95
    );

    // 2 languages: en + ro (idle prewarm + mixed routing)
    let idx_2 = collector.count();
    let t_2 = Instant::now();
    session.set_languages(&["en".into(), "ro".into()]);
    let _ = collector.wait_after(
        idx_2,
        Duration::from_secs(15),
        |e| matches!(e, ImeEvent::EngineStatus { loaded_models, .. } if loaded_models.len() == 2),
    );
    let load_2_ms = t_2.elapsed().as_secs_f64() * 1e3;
    let idx_ro = collector.count();
    let _ = session.start_input(&snap("Salut, ne vedem mâine la "), EditorFlags::default());
    let ro_ev = collector.wait_after(idx_ro, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    let ro_ms = match ro_ev {
        Some(ImeEvent::StripUpdated { timing: Some(t), .. }) => t.total_ms,
        _ => 0.0,
    };
    let d2 = session.diagnostics();
    let rss_2 = read_proc_vmrss_mb().unwrap_or(0.0);
    println!(
        "[3. 2-Lang (en+ro)] active={:?} loaded={:?} prewarm={:.1} ms first_ro={:.2} ms | resident={:.1} MB | VmRSS={:.1} MB (+{:.1} MB)",
        d2.model_id,
        d2.loaded_models,
        load_2_ms,
        ro_ms,
        f64::lossy_from(d2.memory_bytes) / 1e6,
        rss_2,
        rss_2 - rss_base
    );

    // 3 languages: en + ro + fr (3rd loads lazily on first FR context)
    let idx_3 = collector.count();
    session.set_languages(&["en".into(), "ro".into(), "fr".into()]);
    let _ = collector.wait_after(idx_3, Duration::from_secs(10), |e| {
        matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready, .. })
    });
    let idx_fr = collector.count();
    let t_fr = Instant::now();
    let _ = session.start_input(&snap("Bonjour, merci beaucoup pour "), EditorFlags::default());
    let fr_ev = collector.wait_after(idx_fr, Duration::from_secs(15), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    let fr_wall_ms = t_fr.elapsed().as_secs_f64() * 1e3;
    let fr_lm_ms = match fr_ev {
        Some(ImeEvent::StripUpdated { timing: Some(t), .. }) => t.total_ms,
        _ => 0.0,
    };
    let d3 = session.diagnostics();
    let rss_3 = read_proc_vmrss_mb().unwrap_or(0.0);
    println!(
        "[4. 3-Lang (en+ro+fr)] active={:?} loaded={:?} lazy_fr_wall={:.1} ms lm={:.2} ms | resident={:.1} MB | VmRSS={:.1} MB (+{:.1} MB)",
        d3.model_id,
        d3.loaded_models,
        fr_wall_ms,
        fr_lm_ms,
        f64::lossy_from(d3.memory_bytes) / 1e6,
        rss_3,
        rss_3 - rss_base
    );

    // trim_memory()
    let idx_trim = collector.count();
    session.trim_memory();
    let _ = collector.wait_after(
        idx_trim,
        Duration::from_secs(10),
        |e| matches!(e, ImeEvent::EngineStatus { loaded_models, .. } if loaded_models.len() == 1),
    );
    let d_trim = session.diagnostics();
    let rss_trim = read_proc_vmrss_mb().unwrap_or(0.0);
    println!(
        "[5. After trim_memory()] loaded={:?} | resident={:.1} MB | VmRSS={:.1} MB",
        d_trim.loaded_models,
        f64::lossy_from(d_trim.memory_bytes) / 1e6,
        rss_trim
    );

    // Deselect back to 1 language ("en") -> drops ro/fr lexicons too.
    let idx_d1 = collector.count();
    session.set_languages(&["en".into()]);
    let _ = collector.wait_after(idx_d1, Duration::from_secs(10), |e| {
        matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready, .. })
    });
    let d_desel = session.diagnostics();
    let rss_desel = read_proc_vmrss_mb().unwrap_or(0.0);
    println!(
        "[6. After set_languages([en])] loaded={:?} lex={:?} | resident={:.1} MB | VmRSS={:.1} MB",
        d_desel.loaded_models,
        d_desel.loaded_lexicons,
        f64::lossy_from(d_desel.memory_bytes) / 1e6,
        rss_desel
    );

    session.shutdown();
}

fn main() {
    let mut model_dir = default_model_dir();
    let mut tiny_root: Option<PathBuf> = None;
    let mut shared_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared");
    let mut fleurs_wav = default_wav_path();
    let mut threads: u32 = 0;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--tiny-root" => {
                if let Some(v) = args.next() {
                    tiny_root = Some(PathBuf::from(v));
                }
            }
            "--shared" => {
                if let Some(v) = args.next() {
                    shared_dir = PathBuf::from(v);
                }
            }
            "--fleurs-wav" => {
                if let Some(v) = args.next() {
                    fleurs_wav = PathBuf::from(v);
                }
            }
            "--threads" => {
                if let Some(v) = args.next() {
                    threads = v.parse().unwrap_or(0);
                }
            }
            p if !p.starts_with("--") => {
                model_dir = PathBuf::from(p);
            }
            other => {
                eprintln!("unknown option: {other}");
                std::process::exit(2);
            }
        }
    }

    if let Some(root) = tiny_root {
        run_tiny_family_bench(&root, &shared_dir, threads);
        return;
    }

    let layout_json = std::fs::read_to_string(shared_dir.join("layout.json")).expect("read layout.json");
    let languages_json = std::fs::read_to_string(shared_dir.join("languages.json")).expect("read languages.json");
    let emoji_catalog_json = std::fs::read_to_string(shared_dir.join("emoji/catalog.json")).ok();
    let layout = Layout::from_json(&layout_json).expect("parse layout");
    let letters = layer_geometry(&layout, "letters").expect("letters geometry");
    let key_xy = |ch: &str| {
        let k = letters.chars.iter().find(|c| c.ch == ch).expect("char key");
        (k.cx, k.cy)
    };

    let model_source = if model_dir.join("model.lmq4").exists() {
        ModelSource::PackageDir { path: model_dir.to_string_lossy().into_owned() }
    } else {
        eprintln!("warning: model.lmq4 not found in {}, falling back to LexiconOnly", model_dir.display());
        ModelSource::LexiconOnly
    };

    println!("=== lmk-ime End-to-End Benchmark ===");
    println!(
        "arch={} os={} kernel_backend={} auto_threads={} big_mid_cpus={:?}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        lmk_model::backend_name(),
        detect_mobile_threads(),
        detect_big_mid_cpus()
    );

    let collector = Collector::new();
    let t_load = Instant::now();
    let session = ImeSession::new(
        SessionConfig {
            layout_json,
            languages_json,
            languages: vec!["en".into()],
            aspect: 1.35,
            emoji_catalog_json,
            lexicons_dir: Some(shared_dir.join("lexicon").to_string_lossy().into_owned()),
            emoji_keywords_dir: Some(shared_dir.join("emoji/keywords").to_string_lossy().into_owned()),
            emoji_recents: vec![],
            emoji_tones: HashMap::new(),
            model: model_source,
            threads,
            touch_v2: true,
            allow_ac_completions: false,
            debug: false,
        },
        Box::new(collector.clone()),
    )
    .expect("create ImeSession");

    let ready_ev = collector
        .wait_after(0, Duration::from_secs(120), |e| {
            matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready | EngineState::Failed, .. })
        })
        .expect("timed out waiting for engine Ready");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let ImeEvent::EngineStatus {
        state,
        model_id,
        backend,
        threads: used_threads,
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
    println!(
        "[1. Model] id={:?} backend={:?} threads={} kept_tokens={:?} mem={:.1} MB load={:.1} ms",
        model_id,
        backend,
        used_threads,
        kept_tokens,
        f64::lossy_from(memory_bytes) / 1e6,
        load_ms
    );

    // Warm up token-path index on first context
    let idx_w = collector.count();
    let _ = session.start_input(&snap("I would like a cup of "), EditorFlags::default());
    let init_ev = collector
        .wait_after(idx_w, Duration::from_secs(30), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("initial predict");
    let cold_init_ms = match init_ev {
        ImeEvent::StripUpdated { timing: Some(t), .. } => t.total_ms,
        _ => 0.0,
    };
    std::thread::sleep(Duration::from_millis(500));

    // 2. Typing & Autocorrect benchmark
    let mut fg_us: Vec<f64> = Vec::new();
    let mut ks_timings: Vec<PredictTiming> = Vec::new();
    let mut t_ms = 100i64;

    let mut run_word = |chars: &[(&str, Option<(&str, f32)>)]| {
        for &(ch, pull) in chars {
            let (mut x, mut y) = key_xy(ch);
            if let Some((toward, w)) = pull {
                let (tx, ty) = key_xy(toward);
                x = x * (1.0 - w) + tx * w;
                y = y * (1.0 - w) + ty * w;
            }
            let idx = collector.count();
            t_ms += 80;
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
            fg_us.push(f64::from(out.foreground_us));
            if let Some(ImeEvent::StripUpdated { timing: Some(t), .. }) =
                collector.wait_after(idx, Duration::from_secs(30), |e| matches!(e, ImeEvent::StripUpdated { .. }))
            {
                ks_timings.push(t);
            }
        }
        let idx = collector.count();
        t_ms += 80;
        let sp = session.act(ImeAction::Space { timestamp_ms: t_ms }).unwrap();
        fg_us.push(f64::from(sp.foreground_us));
        if let Some(ImeEvent::StripUpdated { timing: Some(t), .. }) =
            collector.wait_after(idx, Duration::from_secs(30), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        {
            ks_timings.push(t);
        }
    };

    run_word(&[("t", None), ("e", None), ("z", Some(("a", 0.42)))]);
    let s1 = session.debug_editor_snapshot().0;

    let idx2 = collector.count();
    let _ = session.start_input(&snap("Thank you so "), EditorFlags::default());
    let _ = collector.wait_after(idx2, Duration::from_secs(30), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    run_word(&[("m", None), ("i", None), ("c", None), ("h", None)]);
    run_word(&[("f", None), ("o", None), ("r", None)]);
    run_word(&[("h", None), ("e", None), ("l", None), ("p", None), ("i", None), ("n", None), ("g", None)]);
    run_word(&[("u", None), ("s", None)]);
    run_word(&[("t", None), ("o", None), ("d", None), ("a", None), ("y", None)]);
    let s2 = session.debug_editor_snapshot().0;

    let (fg_mean, fg_p50, fg_p95) = stats_f64(fg_us);
    let (lm_mean, lm_p50, lm_p95) = stats_f64(ks_timings.iter().map(|t| t.total_ms).collect());
    let cache_hits = ks_timings.iter().filter(|t| t.cache_hit).count();
    let avg_rows = if ks_timings.is_empty() {
        0.0
    } else {
        ks_timings.iter().map(|t| f64::from(t.rows)).sum::<f64>() / f64::lossy_from(ks_timings.len())
    };
    println!(
        "[2. Typing] n={} cold_init={:.1} ms | LM mean={:.1} ms p50={:.1} ms p95={:.1} ms cache={}/{} avg_rows={:.1} | fg mean={:.0} us p50={:.0} us p95={:.0} us",
        ks_timings.len(),
        cold_init_ms,
        lm_mean,
        lm_p50,
        lm_p95,
        cache_hits,
        ks_timings.len(),
        avg_rows,
        fg_mean,
        fg_p50,
        fg_p95
    );
    println!("   outputs: s1={s1:?} | s2={s2:?}");

    // 3. Glide geometric (40k EN, N=100) + end-to-end LM rank rescore
    let lex_bytes = std::fs::read(shared_dir.join("lexicon/en.tsv.gz")).expect("read en.tsv.gz");
    let glide_idx = GlideIndex::from_tsv_gz("en", &lex_bytes, GLIDE_WORDS).expect("build glide index");
    let glide_keys: Vec<GlideKey> = letters
        .chars
        .iter()
        .filter_map(|c| {
            let mut it = c.ch.chars();
            let ch = it.next()?;
            (it.next().is_none() && ch.is_ascii_lowercase()).then_some(GlideKey {
                ch,
                cx: f64::from(c.cx),
                cy: f64::from(c.cy),
            })
        })
        .collect();
    let sample_words = [
        "hello",
        "world",
        "people",
        "because",
        "through",
        "thought",
        "something",
        "different",
        "important",
        "together",
    ];
    let mut geo_ms = Vec::with_capacity(100);
    for i in 0..100 {
        let w = sample_words[i % sample_words.len()];
        let mut pts = Vec::new();
        let mut t = 0.0f64;
        let k_coords: Vec<(f64, f64)> =
            w.chars().filter_map(|ch| glide_keys.iter().find(|k| k.ch == ch).map(|k| (k.cx, k.cy))).collect();
        for pair in k_coords.windows(2) {
            for step in 0..5 {
                let f = f64::lossy_from(step) / 5.0;
                let jitter = f64::lossy_from((i * 31 + step * 17) % 11) * 0.015 - 0.075;
                pts.push(GlidePoint {
                    x: pair[0].0 + (pair[1].0 - pair[0].0) * f + jitter,
                    y: pair[0].1 + (pair[1].1 - pair[0].1) * f + jitter * 0.5,
                    t,
                });
                t += 15.0;
            }
        }
        if let Some(&(lx, ly)) = k_coords.last() {
            pts.push(GlidePoint { x: lx, y: ly, t });
        }
        if pts.len() >= 2 {
            let d = decode_glide(&pts, &glide_keys, 1.35, &[&glide_idx], UpperMode::None, &DEFAULT_GLIDE);
            geo_ms.push(d.timing.ms);
        }
    }
    let (g_mean, g_p50, g_p95) = stats_f64(geo_ms);

    let idx_g0 = collector.count();
    let _ = session.start_input(&snap("Where do you "), EditorFlags::default());
    let _ = collector.wait_after(idx_g0, Duration::from_secs(30), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    let (lx, ly) = key_xy("l");
    let (ix, iy) = key_xy("i");
    let (ox, oy) = key_xy("o");
    let (vx, vy) = key_xy("v");
    let (ex, ey) = key_xy("e");
    let pts = [(lx, ly), (ix * 0.35 + ox * 0.65, iy * 0.35 + oy * 0.65), (vx, vy), (ex, ey)];
    let idx_rank = collector.count();
    session.glide_start("l".into(), lx, ly, 0, 1.35);
    let mut tg = 0i64;
    for pair in pts.windows(2) {
        for step in 1i16..=5 {
            tg += 15;
            let f = f32::from(step) / 5.0;
            session.glide_move(pair[0].0 + (pair[1].0 - pair[0].0) * f, pair[0].1 + (pair[1].1 - pair[0].1) * f, tg);
        }
    }
    let t_rank = Instant::now();
    let _ = session.glide_end(ShiftMode::Off, false, 1.35);
    let before_rank = session.debug_editor_snapshot().0;
    let _ = collector.wait_after(idx_rank, Duration::from_secs(30), |e| {
        matches!(e, ImeEvent::AsyncEdit { reason: AsyncEditReason::GlideLmReplace, .. } | ImeEvent::StripUpdated { .. })
    });
    let rank_ms = t_rank.elapsed().as_secs_f64() * 1e3;
    let after_rank = session.debug_editor_snapshot().0;
    println!(
        "[3. Glide] 40k EN geo (N=100): mean={g_mean:.3} ms p50={g_p50:.3} ms p95={g_p95:.3} ms | LM rank={rank_ms:.1} ms ({before_rank:?} -> {after_rank:?})"
    );

    // 4. Emoji (local + LM for-message & sloppy search)
    let _ = session.start_input(&snap("Happy birthday! Let's celebrate with cake "), EditorFlags::default());
    let idx_e1 = collector.count();
    let _ = session.set_emoji_mode(EmojiMode::Grid);
    let fm_local = collector.wait_after(idx_e1, Duration::from_secs(2), |e| {
        matches!(e, ImeEvent::EmojiResults { for_message: true, from_lm: false, .. })
    });
    let fm_lm = if model_id.is_none() {
        None
    } else {
        collector.wait_after(idx_e1, Duration::from_secs(30), |e| {
            matches!(e, ImeEvent::EmojiResults { for_message: true, from_lm: true, .. })
        })
    };

    let _ = session.set_emoji_mode(EmojiMode::Search);
    let idx_e2 = collector.count();
    let (px, py) = key_xy("p");
    let (ix2, iy2) = key_xy("i");
    let (zx2, zy2) = key_xy("z");
    let (ax2, ay2) = key_xy("a");
    let (sx2, sy2) = key_xy("s");
    for (k_i, (x, y)) in
        (0i64..).zip([(px, py), (ix2, iy2), (zx2, zy2), (zx2, zy2), (ax2 * 0.42 + sx2 * 0.58, ay2 * 0.42 + sy2 * 0.58)])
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
                    timestamp_ms: 8000 + k_i * 20,
                },
            })
            .unwrap();
    }
    let q_lm = if model_id.is_none() {
        None
    } else {
        collector.wait_after(idx_e2, Duration::from_secs(30), |e| {
            matches!(e, ImeEvent::EmojiResults { query, for_message: false, from_lm: true, .. } if query == "pizzs")
        })
    };
    let _ = session.set_emoji_mode(EmojiMode::Off);
    let fmt_em = |ev: Option<ImeEvent>| match ev {
        Some(ImeEvent::EmojiResults { timing_ms, results, .. }) => {
            format!("{timing_ms:.1} ms (top={:?})", results.first().map(|r| r.emoji.as_str()))
        }
        _ => "n/a".to_string(),
    };
    println!(
        "[4. Emoji] for_message local={} | for_message LM={} | sloppy search('pizzs') LM={}",
        fmt_em(fm_local),
        fmt_em(fm_lm),
        fmt_em(q_lm)
    );

    // 5. Dictation (if audio.lmq4 and WAV available)
    if dictation_available && let Some(mut wav_16k) = read_wav_f32(&fleurs_wav) {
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
        let idx_d = collector.count();
        let t_aload = Instant::now();
        session.dictation_start(DictationOptions {
            sample_rate: 48_000,
            partial_s: Some(2.0),
            final_prefix: Some(true),
        });
        let _ = collector.wait_after(idx_d, Duration::from_secs(60), |e| {
            matches!(e, ImeEvent::Dictation { phase: DictationPhase::Recording | DictationPhase::Error, .. })
        });
        let audio_load_ms = t_aload.elapsed().as_secs_f64() * 1e3;
        let mem_with_audio = session.diagnostics().memory_bytes;
        for chunk in pcm_48k.chunks(9600) {
            let _ = session.push_audio_pcm_i16(chunk, 48_000);
        }
        let idx_stop = collector.count();
        session.dictation_stop();
        let idle_ev = collector.wait_after(idx_stop, Duration::from_secs(60), |e| {
            matches!(e, ImeEvent::Dictation { phase: DictationPhase::Idle, timing: Some(_), .. })
        });
        let text_out = session.debug_editor_snapshot().0;
        let idx_un = collector.count();
        session.trim_memory();
        let _ = collector.wait_after(
            idx_un,
            Duration::from_secs(10),
            |e| matches!(e, ImeEvent::EngineStatus { memory_bytes: m, .. } if *m < mem_with_audio),
        );
        let mem_after_unload = session.diagnostics().memory_bytes;
        if let Some(ImeEvent::Dictation { timing: Some(dt), .. }) = idle_ev {
            let rtf = if dt.audio_ms > 0.0 { dt.final_ms / dt.audio_ms } else { 0.0 };
            println!(
                "[5. Dictation] audio_load={:.1} ms | audio={:.0} ms final={:.1} ms RTF={:.2}x (mel={:.1} conv={:.1} enc={:.1} prefill={:.1} dec={:.1}) | peak_mem={:.1} MB reclaimed={:.1} MB",
                audio_load_ms,
                dt.audio_ms,
                dt.final_ms,
                rtf,
                dt.mel_ms,
                dt.conv_ms,
                dt.encoder_ms,
                dt.prefill_ms,
                dt.decode_ms,
                f64::lossy_from(mem_with_audio) / 1e6,
                f64::lossy_from(mem_with_audio.saturating_sub(mem_after_unload)) / 1e6,
            );
            println!("   transcript: {text_out:?}");
        }
    }
}

//! End-to-end Rust session tests for tiny distilled models (`tiny-<lang>-10m`) and
//! multi-language behaviour (`en` + `ro`, `de`, `fr`): routing, hysteresis, no cross-language
//! miscorrection, lazy loading, idle pre-warming, deselection unload, `trim_memory`, per-language
//! rules (DE capitalisation, RO diacritics, EN-only fixed capitals), multi-language emoji keywords,
//! multi-language glide lexicons, and lazy Qwen3-ASR dictation alongside `TinyFamily`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use lmk_ime::harness::{Layout, fixed_capital, float_to_i16, layer_geometry};
use lmk_ime::protocol::{
    AsyncEditReason, DictationOptions, DictationPhase, EditorFlags, EditorSnapshot, EmojiMode, EngineState, ImeAction,
    ImeEvent, ModelSource, SessionConfig, ShiftMode, TapSrc, TouchInput,
};
use lmk_ime::{ImeListener, ImeSession};
use lmk_num::SaturatingFrom;

fn models_root() -> PathBuf {
    std::env::var_os("LMK_MODELS_DIR")
        .map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models"), PathBuf::from)
}

fn test_wav_path() -> PathBuf {
    std::env::var_os("LMK_TEST_WAV").map_or_else(|| models_root().join("test-audio/en_sample.wav"), PathBuf::from)
}

fn shared_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../shared")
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

fn make_session(languages: Vec<String>, model: ModelSource) -> (Arc<ImeSession>, Arc<Collector>, Layout) {
    let shared = shared_dir();
    let layout_json = std::fs::read_to_string(shared.join("layout.json")).expect("layout.json");
    let languages_json = std::fs::read_to_string(shared.join("languages.json")).expect("languages.json");
    let emoji_catalog_json = std::fs::read_to_string(shared.join("emoji/catalog.json")).ok();
    let layout = Layout::from_json(&layout_json).expect("parse layout");
    let collector = Collector::new();
    let session = ImeSession::new(
        SessionConfig {
            layout_json,
            languages_json,
            languages,
            aspect: 1.35,
            emoji_catalog_json,
            lexicons_dir: Some(shared.join("lexicon").to_string_lossy().into_owned()),
            emoji_keywords_dir: Some(shared.join("emoji/keywords").to_string_lossy().into_owned()),
            emoji_recents: vec![],
            emoji_tones: HashMap::new(),
            model,
            threads: 0,
            touch_v2: true,
            allow_ac_completions: false,
            debug: false,
        },
        Box::new(collector.clone()),
    )
    .expect("create ImeSession");
    (session, collector, layout)
}

fn key_xy(layout: &Layout, ch: &str) -> (f32, f32) {
    let letters = layer_geometry(layout, "letters").expect("letters");
    let k = letters.chars.iter().find(|c| c.ch == ch).unwrap_or_else(|| panic!("missing key {ch}"));
    (k.cx, k.cy)
}

fn touch_word(session: &ImeSession, collector: &Collector, layout: &Layout, word: &str) -> ImeEvent {
    let mut last_ev = None;
    for (i, ch) in word.chars().enumerate() {
        let idx = collector.count();
        let lower = ch.to_lowercase().to_string();
        let upper = ch.is_uppercase();
        if let Some((x, y)) = layer_geometry(layout, "letters")
            .ok()
            .and_then(|g| g.chars.into_iter().find(|c| c.ch == lower))
            .map(|c| (c.cx, c.cy))
        {
            let _ = session
                .act(ImeAction::Touch {
                    input: TouchInput {
                        layer: "letters".into(),
                        x,
                        y,
                        src: TapSrc::Touch,
                        upper,
                        on_bar: false,
                        timestamp_ms: (i64::try_from(i).unwrap_or(0) + 1) * 50,
                    },
                })
                .expect("touch");
        } else {
            let _ = session
                .act(ImeAction::ExactChar {
                    ch: ch.to_string(),
                    timestamp_ms: (i64::try_from(i).unwrap_or(0) + 1) * 50,
                })
                .expect("exact");
        }
        last_ev = collector.wait_after(idx, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    }
    last_ev.expect("strip updated after typing word")
}

fn wait_ready(collector: &Collector, from: usize) -> ImeEvent {
    collector
        .wait_after(from, Duration::from_secs(30), |e| {
            matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready | EngineState::Failed, .. })
        })
        .expect("timed out waiting for EngineStatus::Ready")
}

fn require_or_skip_models(ok: bool, what: &str) -> bool {
    if ok {
        return true;
    }
    assert!(std::env::var_os("LMK_MODELS_DIR").is_none(), "LMK_MODELS_DIR is set, but {what} missing");
    eprintln!("skipping test: {what} not present");
    false
}

#[test]
fn tiny_en_package_dir_autocorrects_and_predicts() {
    let tiny_en = models_root().join("tiny-en-10m");
    if !require_or_skip_models(tiny_en.join("model.lmq4").is_file(), &tiny_en.display().to_string()) {
        return;
    }

    let (session, collector, layout) =
        make_session(vec!["en".into()], ModelSource::PackageDir { path: tiny_en.to_string_lossy().into_owned() });
    let ready = wait_ready(&collector, 0);
    match ready {
        ImeEvent::EngineStatus { state, model_id, loaded_models, memory_bytes, .. } => {
            assert_eq!(state, EngineState::Ready);
            assert_eq!(model_id.as_deref(), Some("tiny-en-10m"));
            assert_eq!(loaded_models, vec!["tiny-en-10m".to_string()]);
            assert!(memory_bytes > 5_000_000 && memory_bytes < 40_000_000, "unexpected tiny mem: {memory_bytes}");
        }
        other => panic!("unexpected event: {other:?}"),
    }

    // "I would like a cup of " + "tez" (with 'z' pulled toward 'a' like realistic thumb tap) -> autocorrects to "tea"
    let idx0 = collector.count();
    let _ = session.start_input(&snap("I would like a cup of "), EditorFlags::default());
    collector
        .wait_after(idx0, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("initial strip");
    // Allow idle slice to finish building the full PathIndex (beyond build_sync=2048).
    std::thread::sleep(Duration::from_millis(250));

    let (tx, ty) = key_xy(&layout, "t");
    let (ex, ey) = key_xy(&layout, "e");
    let (zx, zy) = key_xy(&layout, "z");
    let (ax, ay) = key_xy(&layout, "a");
    let mut last_ev = None;
    for (i, (x, y)) in [(tx, ty), (ex, ey), (zx * 0.58 + ax * 0.42, zy * 0.58 + ay * 0.42)].into_iter().enumerate() {
        let idx = collector.count();
        let _ = session
            .act(ImeAction::Touch {
                input: TouchInput {
                    layer: "letters".into(),
                    x,
                    y,
                    src: TapSrc::Touch,
                    upper: false,
                    on_bar: false,
                    timestamp_ms: (i64::try_from(i).unwrap_or(0) + 1) * 60,
                },
            })
            .expect("touch");
        last_ev = collector.wait_after(idx, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    }
    let ImeEvent::StripUpdated { strip, .. } = last_ev.expect("strip after tez") else { unreachable!() };
    assert!(
        strip.center.as_ref().is_some_and(|s| s.bold && s.text == "tea"),
        "expected bold autocorrect 'tea' in center slot, got {strip:?}"
    );
    let sp = session.act(ImeAction::Space { timestamp_ms: 500 }).expect("space");
    assert!(!sp.edits.is_empty());
    let (buf, _) = session.debug_editor_snapshot();
    assert_eq!(buf, "I would like a cup of tea ");

    // Also verify dead-center neighbor typo "Thank you so mich" -> "much"
    let idx1 = collector.count();
    let _ = session.start_input(&snap("Thank you so "), EditorFlags::default());
    collector
        .wait_after(idx1, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("strip2");
    let ev_mich = touch_word(&session, &collector, &layout, "mich");
    let ImeEvent::StripUpdated { strip: strip_mich, .. } = ev_mich else { unreachable!() };
    assert!(
        strip_mich.center.as_ref().is_some_and(|s| s.bold && s.text == "much"),
        "expected bold autocorrect 'much' for 'mich', got {strip_mich:?}"
    );
    let _ = session.act(ImeAction::Space { timestamp_ms: 900 }).expect("space");
    assert_eq!(session.debug_editor_snapshot().0, "Thank you so much ");

    session.shutdown();
}

#[test]
fn tiny_ro_diacritics_and_no_english_i_cap() {
    let tiny_ro = models_root().join("tiny-ro-10m");
    if !require_or_skip_models(tiny_ro.join("model.lmq4").is_file(), &tiny_ro.display().to_string()) {
        return;
    }

    let (session, collector, layout) =
        make_session(vec!["ro".into()], ModelSource::PackageDir { path: tiny_ro.to_string_lossy().into_owned() });
    let _ = wait_ready(&collector, 0);

    // Romanian diacritic restoration: "Mulțumesc" / "buna" -> "bună"
    let idx0 = collector.count();
    let _ = session.start_input(&snap("Salut, o zi "), EditorFlags::default());
    collector
        .wait_after(idx0, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("initial ro strip");

    let ev = touch_word(&session, &collector, &layout, "buna");
    let ImeEvent::StripUpdated { strip, detected_language, .. } = ev else { unreachable!() };
    assert_eq!(detected_language.as_deref(), Some("ro"));
    let has_buna_diacritic = strip.iter_slots().any(|s| s.text == "bună");
    assert!(has_buna_diacritic, "expected 'bună' in RO strip, got {strip:?}");

    // Single letter "i" in Romanian must NOT apply English fixed-capital "I".
    let idx1 = collector.count();
    let _ = session.start_input(&snap("Salut "), EditorFlags::default());
    collector
        .wait_after(idx1, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("ro strip");
    let _ = touch_word(&session, &collector, &layout, "i");
    let _ = session.act(ImeAction::Space { timestamp_ms: 400 }).expect("space");
    let (buf, _) = session.debug_editor_snapshot();
    assert_eq!(buf, "Salut i ", "Romanian must not force English I-capitalisation");
    assert_eq!(fixed_capital("i", Some("en")).as_deref(), Some("I"));
    assert_eq!(fixed_capital("i", Some("ro")), None);
    assert_eq!(fixed_capital("i", Some("de")), None);

    session.shutdown();
}

#[test]
fn tiny_family_en_ro_mixed_routing_hysteresis_and_memory_lifecycle() {
    let root = models_root();
    let en_dir = root.join("tiny-en-10m");
    let ro_dir = root.join("tiny-ro-10m");
    let fr_dir = root.join("tiny-fr-10m");
    if !require_or_skip_models(
        en_dir.join("model.lmq4").is_file() && ro_dir.join("model.lmq4").is_file(),
        "tiny-en-10m / tiny-ro-10m",
    ) {
        return;
    }

    let mut lang_dirs = HashMap::new();
    lang_dirs.insert("en".into(), en_dir.to_string_lossy().into_owned());
    lang_dirs.insert("ro".into(), ro_dir.to_string_lossy().into_owned());
    if fr_dir.join("model.lmq4").is_file() {
        lang_dirs.insert("fr".into(), fr_dir.to_string_lossy().into_owned());
    }

    let (session, collector, layout) =
        make_session(vec!["en".into(), "ro".into()], ModelSource::TinyFamily { lang_dirs, dictation_dir: None });

    // 1. Primary language ('en') loads immediately; unselected 'fr' is NEVER loaded.
    let ready = wait_ready(&collector, 0);
    let ImeEvent::EngineStatus { state, model_id, loaded_models, memory_bytes: mem1, .. } = ready else {
        panic!("expected EngineStatus");
    };
    assert_eq!(state, EngineState::Ready);
    assert_eq!(model_id.as_deref(), Some("tiny-en-10m"));
    assert_eq!(loaded_models, vec!["tiny-en-10m".to_string()]);
    assert!(mem1 > 5_000_000);

    // 2. Idle pre-warm loads the 2nd selected language ('ro') automatically, never 'fr'.
    let prewarmed = collector
        .wait_after(
            0,
            Duration::from_secs(10),
            |e| matches!(e, ImeEvent::EngineStatus { loaded_models, .. } if loaded_models.len() == 2),
        )
        .expect("expected 2nd selected language 'ro' to pre-warm in idle");
    let ImeEvent::EngineStatus { loaded_models: loaded2, memory_bytes: mem2, .. } = prewarmed else { unreachable!() };
    assert_eq!(loaded2, vec!["tiny-en-10m".to_string(), "tiny-ro-10m".to_string()]);
    assert!(mem2 > mem1, "2 loaded tiny models ({mem2}) should exceed 1 ({mem1})");

    // 3. English sentence routes to tiny-en-10m and highlights EN on space bar.
    let idx = collector.count();
    let _ = session.start_input(&snap("I want to eat "), EditorFlags::default());
    let ev = collector
        .wait_after(idx, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("en strip");
    let ImeEvent::StripUpdated { detected_language, space_label, .. } = ev else { unreachable!() };
    assert_eq!(detected_language.as_deref(), Some("en"));
    assert!(space_label.iter().any(|p| p.code == "en" && p.on));
    assert!(space_label.iter().any(|p| p.code == "ro" && !p.on));
    assert_eq!(session.diagnostics().model_id.as_deref(), Some("tiny-en-10m"));

    // 4. Single Romanian word inside English sentence ("sarmale"):
    //    - Hysteresis keeps routing on EN (no thrashing);
    //    - Union lexicon keeps "sarmale" known -> NOT miscorrected into an English word!
    let ev_sarmale = touch_word(&session, &collector, &layout, "sarmale");
    let ImeEvent::StripUpdated { strip, detected_language, .. } = ev_sarmale else { unreachable!() };
    assert_eq!(detected_language.as_deref(), Some("en"), "1 RO word in EN sentence should not thrash");
    assert!(
        !strip.center.as_ref().is_some_and(|s| s.bold && s.text != "sarmale"),
        "known RO word 'sarmale' must NOT be miscorrected in EN sentence: {strip:?}"
    );
    let _ = session.act(ImeAction::Space { timestamp_ms: 600 }).expect("space");
    assert_eq!(session.debug_editor_snapshot().0, "I want to eat sarmale ");

    // 5. Switch to Romanian sentence -> routes cleanly to tiny-ro-10m and highlights RO on space bar!
    let idx = collector.count();
    let _ = session.start_input(&snap("Salut, mergem mâine la "), EditorFlags::default());
    let ev_ro = collector
        .wait_after(idx, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("ro strip");
    let ImeEvent::StripUpdated { detected_language, space_label, .. } = ev_ro else { unreachable!() };
    assert_eq!(detected_language.as_deref(), Some("ro"));
    assert!(space_label.iter().any(|p| p.code == "ro" && p.on));
    assert!(space_label.iter().any(|p| p.code == "en" && !p.on));
    assert_eq!(session.diagnostics().model_id.as_deref(), Some("tiny-ro-10m"));

    // 6. Single English word ("meeting") inside Romanian sentence:
    //    - Hysteresis keeps routing on RO (no thrashing);
    //    - Union lexicon protects "meeting" from cross-language miscorrection!
    let ev_meeting = touch_word(&session, &collector, &layout, "meeting");
    let ImeEvent::StripUpdated { strip, detected_language, .. } = ev_meeting else { unreachable!() };
    assert_eq!(detected_language.as_deref(), Some("ro"), "1 EN word in RO sentence should not thrash");
    assert!(
        !strip.center.as_ref().is_some_and(|s| s.bold && s.text != "meeting"),
        "known EN word 'meeting' must NOT be miscorrected in RO sentence: {strip:?}"
    );
    let _ = session.act(ImeAction::Space { timestamp_ms: 900 }).expect("space");
    assert_eq!(session.debug_editor_snapshot().0, "Salut, mergem mâine la meeting ");

    // 7. New English sentence after period flips back cleanly to tiny-en-10m.
    let idx = collector.count();
    let _ = session.start_input(&snap("Ne vedem mâine dimineață. Can we reschedule the "), EditorFlags::default());
    let ev_back = collector
        .wait_after(idx, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("back to en strip");
    let ImeEvent::StripUpdated { detected_language, .. } = ev_back else { unreachable!() };
    assert_eq!(detected_language.as_deref(), Some("en"));
    assert_eq!(session.diagnostics().model_id.as_deref(), Some("tiny-en-10m"));

    // 8. `trim_memory()` drops non-primary 'ro' slot and lowers memory_bytes relative to active 2-model footprint.
    let mem_before_trim = session.diagnostics().memory_bytes;
    let idx_trim = collector.count();
    session.trim_memory();
    let trimmed = collector
        .wait_after(
            idx_trim,
            Duration::from_secs(5),
            |e| matches!(e, ImeEvent::EngineStatus { loaded_models, .. } if loaded_models.len() == 1),
        )
        .expect("trim_memory should drop non-primary tiny model");
    let ImeEvent::EngineStatus { loaded_models: after_trim, memory_bytes: mem_trim, .. } = trimmed else {
        unreachable!()
    };
    assert_eq!(after_trim, vec!["tiny-en-10m".to_string()]);
    assert!(
        mem_trim < mem_before_trim,
        "trimmed memory ({mem_trim}) must be < active 2-model memory ({mem_before_trim})"
    );

    // Subsequent Romanian sentence lazily reloads tiny-ro-10m cleanly.
    let idx_reload = collector.count();
    let _ = session.start_input(&snap("Mulțumesc mult pentru "), EditorFlags::default());
    let ev_re = collector
        .wait_after(idx_reload, Duration::from_secs(10), |e| matches!(e, ImeEvent::StripUpdated { .. }))
        .expect("lazy reload ro strip");
    let ImeEvent::StripUpdated { detected_language, .. } = ev_re else { unreachable!() };
    assert_eq!(detected_language.as_deref(), Some("ro"));
    let d_reloaded = session.diagnostics();
    assert_eq!(d_reloaded.model_id.as_deref(), Some("tiny-ro-10m"));
    assert_eq!(d_reloaded.loaded_models, vec!["tiny-en-10m".to_string(), "tiny-ro-10m".to_string()]);
    let mem_reloaded = d_reloaded.memory_bytes;
    assert!(mem_reloaded > mem_trim, "reloading tiny-ro-10m should increase memory");

    // 9. Deselecting 'ro' immediately unloads tiny-ro-10m and reduces memory_bytes.
    let idx_desel = collector.count();
    session.set_languages(&["en".into()]);
    let ev_desel = collector
        .wait_after(idx_desel, Duration::from_secs(5), |e| {
            matches!(e, ImeEvent::EngineStatus { loaded_models, .. } if loaded_models == &vec!["tiny-en-10m".to_string()])
        })
        .expect("deselecting ro must unload tiny-ro-10m");
    let ImeEvent::EngineStatus { memory_bytes: mem_desel, .. } = ev_desel else { unreachable!() };
    assert!(mem_desel < mem_reloaded, "deselected memory ({mem_desel}) must be < 2-model memory ({mem_reloaded})");

    session.shutdown();
}

#[test]
fn multilang_accents_emoji_keywords_glide_and_de_rules() {
    let (session, collector, layout) = make_session(vec!["en".into(), "ro".into()], ModelSource::LexiconOnly);
    let _ = wait_ready(&collector, 0);

    // 1. Romanian comma-below accents appear in longpress when RO selected, disappear when deselected.
    let s_alts = session.longpress("letters", "s", false);
    assert!(s_alts.iter().any(|p| p.text == "ș"), "expected RO comma-below ș: {s_alts:?}");
    let t_alts = session.longpress("letters", "t", false);
    assert!(t_alts.iter().any(|p| p.text == "ț"), "expected RO comma-below ț: {t_alts:?}");
    let a_alts = session.longpress("letters", "a", false);
    assert!(a_alts.iter().any(|p| p.text == "ă") && a_alts.iter().any(|p| p.text == "â"));

    // 2. Multi-language emoji keywords (Romanian "inima" -> heart emoji even in local search!).
    let _ = session.start_input(&snap(""), EditorFlags::default());
    let _ = session.set_emoji_mode(EmojiMode::Search);
    let idx_em = collector.count();
    for ch in "inima".chars() {
        let _ = session.act(ImeAction::ExactChar { ch: ch.to_string(), timestamp_ms: 100 }).expect("emoji query char");
    }
    let em_ev = collector
        .wait_after(
            idx_em,
            Duration::from_secs(5),
            |e| matches!(e, ImeEvent::EmojiResults { query, for_message: false, .. } if query == "inima"),
        )
        .expect("emoji results for Romanian 'inima'");
    let ImeEvent::EmojiResults { results, .. } = em_ev else { unreachable!() };
    assert!(
        results.iter().any(|r| r.emoji.contains('❤')
            || r.emoji == "🥰"
            || r.emoji == "😍"
            || r.emoji == "💓"
            || r.emoji == "💖"),
        "expected heart emoji for Romanian keyword 'inima', got {results:?}"
    );
    let _ = session.set_emoji_mode(EmojiMode::Off);

    // 3. Multi-language glide lexicons load BOTH en and ro and decode words in both languages.
    let diag = session.diagnostics();
    assert!(diag.loaded_glide_lexicons.contains(&"en".to_string()));
    assert!(diag.loaded_glide_lexicons.contains(&"ro".to_string()));

    let swipe = |word: &str| {
        let _ = session.start_input(&snap(""), EditorFlags::default());
        let chars: Vec<char> = word.chars().collect();
        let (x0, y0) = key_xy(&layout, &chars[0].to_string());
        assert!(session.glide_start(chars[0].to_string(), x0, y0, 0, 1.35));
        let mut t = 16i64;
        for w in chars.windows(2) {
            let (ax, ay) = key_xy(&layout, &w[0].to_string());
            let (bx, by) = key_xy(&layout, &w[1].to_string());
            for step in 1i16..=5 {
                let f = f32::from(step) / 5.0;
                session.glide_move(ax + (bx - ax) * f, ay + (by - ay) * f, t);
                t += 16;
            }
        }
        let _ = session.glide_end(ShiftMode::Off, false, 1.35);
        session.debug_editor_snapshot().0
    };
    let sw_en = swipe("hello");
    assert_eq!(sw_en.trim().to_lowercase(), "hello");
    let sw_ro = swipe("salut");
    assert_eq!(sw_ro.trim().to_lowercase(), "salut");

    // 4. Switching to German loads DE emoji keywords ("kaffee" -> ☕) and DE accents (ä, ö, ü, ß).
    let idx_de_lang = collector.count();
    session.set_languages(&["de".into()]);
    let _ = wait_ready(&collector, idx_de_lang);
    let s_de = session.longpress("letters", "s", false);
    assert!(s_de.iter().any(|p| p.text == "ß"), "expected German ß: {s_de:?}");
    assert!(!s_de.iter().any(|p| p.text == "ș"), "Romanian ș should be hidden when only DE selected");

    let _ = session.set_emoji_mode(EmojiMode::Search);
    let idx_de = collector.count();
    for ch in "kaffee".chars() {
        let _ = session.act(ImeAction::ExactChar { ch: ch.to_string(), timestamp_ms: 100 }).expect("de emoji char");
    }
    let de_em = collector
        .wait_after(
            idx_de,
            Duration::from_secs(5),
            |e| matches!(e, ImeEvent::EmojiResults { query, for_message: false, .. } if query == "kaffee"),
        )
        .expect("emoji results for German 'kaffee'");
    let ImeEvent::EmojiResults { results: de_results, .. } = de_em else { unreachable!() };
    assert!(de_results.iter().any(|r| r.emoji == "☕"), "expected ☕ for German keyword 'kaffee', got {de_results:?}");

    session.shutdown();
}

#[test]
fn tiny_family_lazy_dictation_loads_qwen3_and_trims_cleanly() {
    let root = models_root();
    let en_dir = root.join("tiny-en-10m");
    let qwen_dir = root.join("qwen3-asr-0.6b");
    let wav_path = test_wav_path();
    if !require_or_skip_models(
        en_dir.join("model.lmq4").is_file()
            && qwen_dir.join("audio.lmq4").is_file()
            && qwen_dir.join("model.lmq4").is_file()
            && wav_path.is_file(),
        "tiny-en-10m / qwen3-asr-0.6b / en_sample.wav",
    ) {
        return;
    }

    let mut lang_dirs = HashMap::new();
    lang_dirs.insert("en".into(), en_dir.to_string_lossy().into_owned());
    let (session, collector, _) = make_session(
        vec!["en".into()],
        ModelSource::TinyFamily { lang_dirs, dictation_dir: Some(qwen_dir.to_string_lossy().into_owned()) },
    );

    let ready = wait_ready(&collector, 0);
    let ImeEvent::EngineStatus { dictation_available, memory_bytes: base_mem, .. } = ready else {
        panic!("expected EngineStatus");
    };
    assert!(dictation_available, "dictation should be available when qwen3-asr-0.6b is configured");
    assert!(!session.diagnostics().dictation_loaded, "dictation must stay unloaded until started");
    assert!(base_mem < 40_000_000, "idle TinyFamily RAM should stay tiny: {base_mem}");

    // Parse FLEURS wav (handles both 32-bit IEEE float and 16-bit PCM WAV).
    let wav = std::fs::read(wav_path).expect("read fleurs wav");
    let mut pos = 12usize;
    let mut fmt_tag = 1u16;
    let mut bits = 16u16;
    let mut samples_f32: Vec<f32> = Vec::new();
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let sz = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &wav[pos + 8..(pos + 8 + sz).min(wav.len())];
        if id == b"fmt " && body.len() >= 16 {
            fmt_tag = u16::from_le_bytes([body[0], body[1]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            match (fmt_tag, bits) {
                (3, 32) => {
                    samples_f32 = body.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
                }
                (1, 16) => {
                    samples_f32 =
                        body.as_chunks::<2>().0.iter().map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0).collect();
                }
                other => panic!("unsupported wav format: {other:?}"),
            }
            break;
        }
        pos += 8 + sz + (sz & 1);
    }
    let peak = samples_f32.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    if peak > 1e-6 && peak < 0.2 {
        let gain = 0.4 / peak;
        for x in &mut samples_f32 {
            *x = (*x * gain).clamp(-1.0, 1.0);
        }
    }
    let pcm_i16 = float_to_i16(&samples_f32);
    let pcm: Vec<u8> = pcm_i16.iter().flat_map(|s| s.to_le_bytes()).collect();

    let _ = session.start_input(&snap(""), EditorFlags::default());
    let idx_d = collector.count();
    session.dictation_start(DictationOptions { sample_rate: 16_000, partial_s: Some(10.0), final_prefix: Some(true) });
    collector
        .wait_after(idx_d, Duration::from_secs(60), |e| {
            matches!(e, ImeEvent::Dictation { phase: DictationPhase::Recording, .. })
        })
        .expect("dictation recording");

    assert!(session.diagnostics().dictation_loaded);
    for chunk in pcm.chunks(6400) {
        session.push_audio_pcm(chunk.to_vec(), 16_000).expect("push pcm");
    }
    let idx_stop = collector.count();
    session.dictation_stop();
    let final_edit = collector
        .wait_after(idx_stop, Duration::from_secs(60), |e| {
            matches!(e, ImeEvent::AsyncEdit { reason: AsyncEditReason::DictationInsert, .. })
        })
        .expect("dictation insert");
    let ImeEvent::AsyncEdit { edits, .. } = final_edit else { unreachable!() };
    assert!(!edits.is_empty());
    let transcript = session.debug_editor_snapshot().0.to_lowercase();
    assert!(
        transcript.contains("governor") && transcript.contains("police"),
        "expected FLEURS transcript to mention governor & police, got: {transcript:?}"
    );

    // trim_memory() releases the lazy Qwen3-ASR encoder + decoder back to tiny-model footprint!
    let idx_trim = collector.count();
    session.trim_memory();
    let trimmed = collector
        .wait_after(
            idx_trim,
            Duration::from_secs(10),
            |e| matches!(e, ImeEvent::EngineStatus { memory_bytes, .. } if *memory_bytes < 40_000_000),
        )
        .expect("trim_memory must release lazy dictation Qwen3 weights");
    let ImeEvent::EngineStatus { memory_bytes: post_trim_mem, .. } = trimmed else { unreachable!() };
    assert!(post_trim_mem < 40_000_000, "post-trim memory should return to tiny footprint: {post_trim_mem}");
    assert!(!session.diagnostics().dictation_loaded);

    session.shutdown();
}

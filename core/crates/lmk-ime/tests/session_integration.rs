//! End-to-end typed `ImeSession` integration tests with `ModelSource::LexiconOnly`
//! and `shared/lexicon/en.tsv.gz`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use lmk_ime::harness::{Layout, layer_geometry};
use lmk_ime::protocol::{
    ActionOutcome, AsyncEditReason, AutoCapMode, DictationOptions, DictationPhase, EditOp, EditorFlags, EditorSnapshot,
    EmojiMode, EngineState, FallbackKey, GlideSample, ImeAction, ImeError, ImeEvent, ModelSource, SessionConfig,
    ShiftMode, StripSlotKind, TapSrc, TouchInput, UndoKind,
};
use lmk_ime::{ImeListener, ImeSession};
use lmk_num::SaturatingFrom;

fn shared_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared")
}

struct EventCollector {
    events: Mutex<Vec<ImeEvent>>,
    cv: Condvar,
}

impl EventCollector {
    fn new() -> Arc<Self> {
        Arc::new(Self { events: Mutex::new(Vec::new()), cv: Condvar::new() })
    }

    fn wait_for<F>(&self, timeout: Duration, mut pred: F) -> Option<ImeEvent>
    where
        F: FnMut(&ImeEvent) -> bool,
    {
        let deadline = Instant::now() + timeout;
        let mut guard = self.events.lock().unwrap();
        loop {
            if let Some(ev) = guard.iter().rev().find(|e| pred(e)) {
                return Some(ev.clone());
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            let (g, _) = self.cv.wait_timeout(guard, rem).unwrap();
            guard = g;
        }
    }

    fn clear(&self) {
        self.events.lock().unwrap().clear();
    }

    fn snapshot(&self) -> Vec<ImeEvent> {
        self.events.lock().unwrap().clone()
    }
}

impl ImeListener for EventCollector {
    fn on_event(&self, event: ImeEvent) {
        self.events.lock().unwrap().push(event);
        self.cv.notify_all();
    }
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

fn make_session() -> (Arc<ImeSession>, Arc<EventCollector>, Layout) {
    let layout_json = std::fs::read_to_string(shared_dir().join("layout.json")).unwrap();
    let languages_json = std::fs::read_to_string(shared_dir().join("languages.json")).unwrap();
    let emoji_catalog_json = std::fs::read_to_string(shared_dir().join("emoji/catalog.json")).ok();
    let layout = Layout::from_json(&layout_json).unwrap();
    let collector = EventCollector::new();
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
        model: ModelSource::LexiconOnly,
        threads: 2,
        touch_v2: true,
        allow_ac_completions: false,
        debug: false,
    };
    let session = ImeSession::new(cfg, Box::new(collector.clone())).expect("create session");
    let ready = collector
        .wait_for(Duration::from_secs(5), |e| matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready, .. }));
    assert!(ready.is_some(), "expected EngineStatus::Ready");
    (session, collector, layout)
}

fn tap_letter(session: &ImeSession, layout: &Layout, ch: &str, t_ms: i64) -> ActionOutcome {
    let g = layer_geometry(layout, "letters").unwrap();
    let k = g.chars.iter().find(|c| c.ch == ch).expect("char key");
    session
        .act(ImeAction::Touch {
            input: TouchInput {
                layer: "letters".into(),
                x: k.cx,
                y: k.cy,
                src: TapSrc::Touch,
                upper: false,
                on_bar: false,
                timestamp_ms: t_ms,
            },
        })
        .expect("touch action")
}

fn i16_to_le_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn typed_errors_for_invalid_inputs() {
    let valid_layout = std::fs::read_to_string(shared_dir().join("layout.json")).unwrap();
    let valid_langs = std::fs::read_to_string(shared_dir().join("languages.json")).unwrap();

    // InvalidLayout
    let bad_layout_cfg = SessionConfig {
        layout_json: "{not json".into(),
        languages_json: valid_langs.clone(),
        languages: vec!["en".into()],
        aspect: 1.35,
        emoji_catalog_json: None,
        lexicons_dir: None,
        emoji_keywords_dir: None,
        emoji_recents: vec![],
        emoji_tones: HashMap::new(),
        model: ModelSource::LexiconOnly,
        threads: 1,
        touch_v2: true,
        allow_ac_completions: false,
        debug: false,
    };
    let err = ImeSession::new(bad_layout_cfg, Box::new(EventCollector::new())).unwrap_err();
    assert!(matches!(err, ImeError::InvalidLayout { .. }), "got {err:?}");

    // InvalidLanguages
    let bad_langs_cfg = SessionConfig {
        layout_json: valid_layout,
        languages_json: "{not json".into(),
        languages: vec!["en".into()],
        aspect: 1.35,
        emoji_catalog_json: None,
        lexicons_dir: None,
        emoji_keywords_dir: None,
        emoji_recents: vec![],
        emoji_tones: HashMap::new(),
        model: ModelSource::LexiconOnly,
        threads: 1,
        touch_v2: true,
        allow_ac_completions: false,
        debug: false,
    };
    let err = ImeSession::new(bad_langs_cfg, Box::new(EventCollector::new())).unwrap_err();
    assert!(matches!(err, ImeError::InvalidLanguages { .. }), "got {err:?}");

    let (session, _collector, _layout) = make_session();

    // UnknownLayer on layout() query
    let err = session.layout("nonexistent".into()).unwrap_err();
    assert_eq!(err, ImeError::UnknownLayer { layer: "nonexistent".into() });

    // UnknownLayer on act(Touch)
    let err = session
        .act(ImeAction::Touch {
            input: TouchInput {
                layer: "bogus".into(),
                x: 0.5,
                y: 0.5,
                src: TapSrc::Touch,
                upper: false,
                on_bar: false,
                timestamp_ms: 0,
            },
        })
        .unwrap_err();
    assert_eq!(err, ImeError::UnknownLayer { layer: "bogus".into() });

    // InvalidAudio on odd-length PCM byte buffer
    let err = session.push_audio_pcm(vec![1, 2, 3], 16_000).unwrap_err();
    assert!(matches!(err, ImeError::InvalidAudio { .. }), "got {err:?}");
}

#[test]
fn typing_predictions_fixed_capital_and_undo() {
    let (session, collector, layout) = make_session();
    let out = session.start_input(&snap("Hello "), EditorFlags::default());
    assert!(!out.auto_shift);

    // Wait for initial next-word prediction
    let ev = collector.wait_for(Duration::from_secs(3), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    assert!(ev.is_some(), "expected initial StripUpdated");

    // Type "i" + space -> English fixed capital "I " (instant, no LM wait needed)
    collector.clear();
    let o1 = tap_letter(&session, &layout, "i", 100);
    assert_eq!(o1.edits.len(), 1);
    let o2 = session.act(ImeAction::Space { timestamp_ms: 200 }).unwrap();
    assert_eq!(
        o2.edits,
        vec![EditOp::ReplaceSurrounding {
            delete_before_utf16: 1,
            delete_after_utf16: 0,
            insert: "I ".into(),
            cursor_delta_utf16: 0,
            expected_before: None,
        }]
    );
    assert_eq!(o2.undo.map(|u| u.kind), Some(UndoKind::Autocorrect));
    assert_eq!(session.debug_editor_snapshot().0, "Hello I ");

    // Backspace immediately undoes "I " back to "i"
    let o3 = session.act(ImeAction::Backspace).unwrap();
    assert_eq!(
        o3.edits,
        vec![EditOp::ReplaceSurrounding {
            delete_before_utf16: 2,
            delete_after_utf16: 0,
            insert: "i".into(),
            cursor_delta_utf16: 0,
            expected_before: None,
        }]
    );
    assert_eq!(session.debug_editor_snapshot().0, "Hello i");
}

#[test]
fn typing_autocorrect_and_pick_suggestion_with_lexicon_engine() {
    let (session, collector, layout) = make_session();
    let _ = session.start_input(&snap(""), EditorFlags::default());
    collector.clear();

    // Type "th" and wait for StripUpdated with real English suggestions
    let _ = tap_letter(&session, &layout, "t", 10);
    let _ = tap_letter(&session, &layout, "h", 20);
    let strip_ev = collector.wait_for(Duration::from_secs(5), |e| match e {
        ImeEvent::StripUpdated { strip, .. } => strip.iter_slots().any(|s| s.text.starts_with("th")),
        _ => false,
    });
    let Some(ImeEvent::StripUpdated { strip, .. }) = strip_ev else {
        panic!("expected StripUpdated for 'th'");
    };
    assert_eq!(strip.detected_language.as_deref(), Some("en"));
    let center = strip.center.as_ref().expect("center suggestion");
    let chosen_word = center.text.clone();

    // Pick center suggestion -> replaces "th" with chosen_word + " "
    let pick = session.act(ImeAction::PickSuggestion { slot: 1 }).unwrap();
    assert_eq!(session.debug_editor_snapshot().0, format!("{chosen_word} "));
    assert_eq!(pick.edits.len(), 1);

    // Smart punctuation after picked suggestion moves auto-space after comma
    let comma = session.act(ImeAction::ExactChar { ch: ",".into(), timestamp_ms: 100 }).unwrap();
    assert_eq!(
        comma.edits,
        vec![EditOp::ReplaceSurrounding {
            delete_before_utf16: 1,
            delete_after_utf16: 0,
            insert: ", ".into(),
            cursor_delta_utf16: 0,
            expected_before: None,
        }]
    );
    assert_eq!(session.debug_editor_snapshot().0, format!("{chosen_word}, "));
}

#[test]
fn double_space_period_and_echo_suppression() {
    let (session, _collector, layout) = make_session();
    let _ = session.start_input(&snap("Nice"), EditorFlags::default());
    let s1 = session.act(ImeAction::Space { timestamp_ms: 1000 }).unwrap();
    assert_eq!(s1.edits.len(), 1);
    let s2 = session.act(ImeAction::Space { timestamp_ms: 1300 }).unwrap();
    assert_eq!(
        s2.edits,
        vec![EditOp::ReplaceSurrounding {
            delete_before_utf16: 1,
            delete_after_utf16: 0,
            insert: ". ".into(),
            cursor_delta_utf16: 0,
            expected_before: None,
        }]
    );
    assert!(s2.auto_shift);
    assert_eq!(session.debug_editor_snapshot().0, "Nice. ");

    // Echo suppression: type "a", "b" then receive lagging sync_context for "a"
    let _ = tap_letter(&session, &layout, "a", 2000);
    let _ = tap_letter(&session, &layout, "b", 2050);
    assert_eq!(session.debug_editor_snapshot().0, "Nice. ab");

    // Lagging echo (sel=7, before="Nice. a", after="") MUST be ignored!
    let _ = session.sync_context(&snap("Nice. a"));
    assert_eq!(session.debug_editor_snapshot().0, "Nice. ab");

    // External paste / mutation MUST hard-sync!
    let _ = session.sync_context(&snap("Replaced"));
    assert_eq!(session.debug_editor_snapshot().0, "Replaced");
}

#[test]
fn password_field_privacy_disables_predictions_and_autocorrect() {
    let (session, collector, layout) = make_session();
    let pw_flags = EditorFlags {
        predictions_enabled: false,
        autocorrect_enabled: false,
        auto_cap: AutoCapMode::None,
        enter_is_action: true,
        smart_space: false,
    };
    collector.clear();
    let out = session.start_input(&snap(""), pw_flags);
    assert!(!out.auto_shift);
    assert!(out.strip.left.is_none() && out.strip.center.is_none() && out.strip.right.is_none());

    // Type "i " -> MUST NOT capitalize to "I ", MUST NOT emit StripUpdated
    let _ = tap_letter(&session, &layout, "i", 10);
    let sp = session.act(ImeAction::Space { timestamp_ms: 20 }).unwrap();
    assert_eq!(session.debug_editor_snapshot().0, "i ");
    assert!(sp.strip.left.is_none() && sp.strip.center.is_none() && sp.strip.right.is_none());

    // Enter emits PerformEditorAction
    let ent = session.act(ImeAction::Enter).unwrap();
    assert_eq!(ent.edits, vec![EditOp::PerformEditorAction]);

    // Give worker a moment; zero StripUpdated events may be emitted in password mode!
    std::thread::sleep(Duration::from_millis(80));
    let strip_events: Vec<_> = collector
        .snapshot()
        .into_iter()
        .filter(|e| matches!(e, ImeEvent::StripUpdated { .. } | ImeEvent::AsyncEdit { .. }))
        .collect();
    assert!(strip_events.is_empty(), "password field leaked LM events: {strip_events:?}");
}

#[test]
fn late_autocorrect_emits_guarded_async_edit_and_fallback_backspace() {
    let (session, collector, layout) = make_session();
    let _ = session.start_input(&snap(""), EditorFlags::default());
    // Backspace at empty buffer emits fallback hardware key
    let bs_empty = session.act(ImeAction::Backspace).unwrap();
    assert_eq!(bs_empty.edits, vec![EditOp::SendKey { key: FallbackKey::Backspace }]);

    // Wait for initial word-start prediction at context="" so reply_context == Some("")
    let _ = collector.wait_for(Duration::from_secs(3), |e| matches!(e, ImeEvent::StripUpdated { .. }));
    collector.clear();

    // Rapidly type "teh" and immediately press space before final predict settles
    let _ = tap_letter(&session, &layout, "t", 100);
    let _ = tap_letter(&session, &layout, "e", 110);
    let _ = tap_letter(&session, &layout, "h", 120);
    let sp = session.act(ImeAction::Space { timestamp_ms: 130 }).unwrap();

    // Wait briefly for either AsyncEdit(LateAutocorrect) or settled StripUpdated
    let async_ev = collector.wait_for(Duration::from_secs(3), |e| {
        matches!(e, ImeEvent::AsyncEdit { reason: AsyncEditReason::LateAutocorrect, .. })
    });
    if let Some(ImeEvent::AsyncEdit { edits, reason, .. }) = async_ev {
        assert_eq!(reason, AsyncEditReason::LateAutocorrect);
        assert!(edits.iter().all(|op| matches!(op, EditOp::ReplaceSurrounding { expected_before: Some(_), .. })));
    } else {
        assert!(!sp.edits.is_empty());
    }
}

#[test]
fn queries_layout_longpress_languages_emoji_and_diagnostics() {
    let (session, collector, _layout) = make_session();

    // layout()
    let lay = session.layout("letters".into()).expect("letters layout");
    assert_eq!(lay.name, "letters");
    assert_eq!(lay.rows.len(), 4);
    let q_key = &lay.rows[0][0];
    assert_eq!(q_key.role, lmk_ime::LayoutKeyRole::Char { ch: "q".into(), hint: Some("1".into()), has_alts: false });

    // longpress() with English only -> 'e' only offers '3'
    let lp_en = session.longpress("letters", "e", false);
    assert_eq!(lp_en.len(), 1);
    assert_eq!(lp_en[0].text, "3");

    // Switch languages to ["en", "ro"] -> LanguagesUpdated event + Romanian accents appear!
    collector.clear();
    session.set_languages(&["en".into(), "ro".into()]);
    let lang_ev = collector.wait_for(Duration::from_secs(2), |e| matches!(e, ImeEvent::LanguagesUpdated { .. }));
    assert!(matches!(
        lang_ev,
        Some(ImeEvent::LanguagesUpdated { ref selected, .. }) if selected == &vec!["en".to_string(), "ro".to_string()]
    ));

    let lp_ro = session.longpress("letters", "s", true);
    let texts: Vec<&str> = lp_ro.iter().map(|e| e.text.as_str()).collect();
    assert_eq!(texts, vec!["#", "Ș"]);

    // languages()
    let langs = session.languages();
    assert_eq!(langs.selected, vec!["en", "ro"]);
    assert!(langs.catalog.len() >= 20);

    // Emoji insert + recents + tone + catalog/tones queries
    session.emoji_set_tone("👋", "👋🏽");
    let em_out = session.act(ImeAction::EmojiInsert { emoji: "🍕".into() }).unwrap();
    assert_eq!(em_out.edits.len(), 1);
    let ec = session.emoji_catalog(None);
    assert!(!ec.groups.is_empty());
    assert_eq!(ec.recents.first().map(String::as_str), Some("🍕"));
    let wave = ec.items.iter().find(|i| i.emoji == "👋").expect("waving hand");
    assert_eq!(wave.display, "👋🏽");

    let et = session.emoji_tones("👋");
    assert_eq!(et.len(), 6);

    // Emoji search mode state
    let search_out = session.set_emoji_mode(EmojiMode::Search);
    assert_eq!(search_out.emoji_query.as_ref().map(|q| q.text.as_str()), Some(""));
    let typed_q = session.act(ImeAction::ExactChar { ch: "p".into(), timestamp_ms: 1 }).unwrap();
    assert_eq!(typed_q.emoji_query.as_ref().map(|q| q.text.as_str()), Some("p"));
    let cleared_q = session.emoji_clear_query();
    assert_eq!(cleared_q.emoji_query.as_ref().map(|q| q.text.as_str()), Some(""));
    let _ = session.set_emoji_mode(EmojiMode::Off);

    // diagnostics()
    let diag = session.diagnostics();
    assert!(!diag.backend.is_empty());
    assert!(diag.threads >= 1);
    assert!(diag.loaded_lexicons.contains(&"en".to_string()));
    assert!(diag.loaded_glide_lexicons.contains(&"en".to_string()));
}

#[test]
fn lagging_reply_preserves_current_literal_slot() {
    let (session, collector, layout) = make_session();
    let _ = session.start_input(&snap(""), EditorFlags::default());
    collector.clear();
    // Type "hello" rapidly
    for (i, ch) in (0i64..).zip(["h", "e", "l", "l", "o"]) {
        let _ = tap_letter(&session, &layout, ch, 100 + i * 10);
    }
    // Wait for final StripUpdated
    let ev = collector.wait_for(Duration::from_secs(5), |e| match e {
        ImeEvent::StripUpdated { strip, .. } => strip.iter_slots().any(|s| s.text == "hello"),
        _ => false,
    });
    let Some(ImeEvent::StripUpdated { strip, .. }) = ev else {
        panic!("expected StripUpdated containing 'hello'");
    };
    for slot in strip.iter_slots() {
        if slot.kind == StripSlotKind::Literal {
            assert_eq!(slot.text, "hello");
        }
    }
}

fn glide_word(
    session: &ImeSession,
    layout: &Layout,
    letters: &[&str],
    shift: ShiftMode,
    batched: bool,
) -> ActionOutcome {
    let g = layer_geometry(layout, "letters").unwrap();
    let pos = |ch: &str| {
        let k = g.chars.iter().find(|c| c.ch == ch).expect("char key");
        (k.cx, k.cy)
    };
    let (x0, y0) = pos(letters[0]);
    assert!(session.glide_start(letters[0].into(), x0, y0, 0, 1.35));
    let mut crossed_any = false;
    let mut t = 0i64;
    let mut samples = Vec::new();
    for pair in letters.windows(2) {
        let (ax, ay) = pos(pair[0]);
        let (bx, by) = pos(pair[1]);
        for step in 1i16..=6 {
            t += 15;
            let f = f32::from(step) / 6.0;
            let x = ax + (bx - ax) * f;
            let y = ay + (by - ay) * f;
            if batched {
                samples.push(GlideSample { x, y, t_ms: t });
            } else if session.glide_move(x, y, t) {
                crossed_any = true;
            }
        }
    }
    if batched {
        crossed_any = session.glide_move_batch(&samples);
    }
    assert!(crossed_any, "glide trajectory should cross threshold");
    session.glide_end(shift, false, 1.35)
}

#[test]
fn glide_swipe_decode_strip_pick_auto_cap_batch_and_undo() {
    let (session, collector, layout) = make_session();
    let _ = session.start_input(&snap("Hi."), EditorFlags::default());
    collector.clear();

    // Glide "hello" via single-sample glide_move(x, y, t_ms) -> lead space + auto-cap "Hello "!
    let out = glide_word(&session, &layout, &["h", "e", "l", "o"], ShiftMode::Off, false);
    assert_eq!(session.debug_editor_snapshot().0, "Hi. Hello ");
    assert_eq!(out.undo.map(|u| u.kind), Some(UndoKind::Glide));
    assert_eq!(out.strip.center.as_ref().map(|s| (s.text.as_str(), s.kind)), Some(("Hello", StripSlotKind::Glide)));
    let alt_slot_idx = [0u8, 2u8]
        .into_iter()
        .find(|&i| out.strip.slot(usize::from(i)).is_some())
        .expect("expected glide alternative in strip");
    let alt_text = out.strip.slot(usize::from(alt_slot_idx)).unwrap().text.clone();

    let _ = collector
        .wait_for(Duration::from_secs(3), |e| matches!(e, ImeEvent::StripUpdated { .. } | ImeEvent::AsyncEdit { .. }));

    // Picking an alternative replaces the glided word in-place
    let pick_out = session.act(ImeAction::PickSuggestion { slot: alt_slot_idx }).unwrap();
    assert_eq!(session.debug_editor_snapshot().0, format!("Hi. {alt_text} "));
    assert_eq!(pick_out.undo.map(|u| u.kind), Some(UndoKind::Glide));

    // Backspace immediately removes the entire glided word + lead space!
    let bs_out = session.act(ImeAction::Backspace).unwrap();
    assert!(!bs_out.edits.is_empty());
    assert_eq!(session.debug_editor_snapshot().0, "Hi.");

    // Same gesture via batched glide_move_batch(samples) produces identical commit!
    let batch_out = glide_word(&session, &layout, &["h", "e", "l", "o"], ShiftMode::Off, true);
    assert_eq!(session.debug_editor_snapshot().0, "Hi. Hello ");
    assert_eq!(batch_out.undo.map(|u| u.kind), Some(UndoKind::Glide));
    let _ = session.act(ImeAction::Backspace).unwrap();
    assert_eq!(session.debug_editor_snapshot().0, "Hi.");

    // glide_cancel aborts without committing
    let g = layer_geometry(&layout, "letters").unwrap();
    let k_t = g.chars.iter().find(|c| c.ch == "t").unwrap();
    let k_e = g.chars.iter().find(|c| c.ch == "e").unwrap();
    assert!(session.glide_start("t".into(), k_t.cx, k_t.cy, 0, 1.35));
    assert!(session.glide_move(k_e.cx, k_e.cy, 30));
    session.glide_cancel();
    let cancel_end = session.glide_end(ShiftMode::Off, false, 1.35);
    assert!(cancel_end.edits.is_empty());
    assert_eq!(session.debug_editor_snapshot().0, "Hi.");
}

#[test]
fn emoji_search_for_message_tones_version_filter_and_query_editor() {
    let (session, collector, layout) = make_session();
    let _ = session.start_input(&snap("Let's grab some pizza "), EditorFlags::default());
    collector.clear();

    // Opening EmojiMode::Grid emits immediate local "for this message" including 🍕
    let _ = session.set_emoji_mode(EmojiMode::Grid);
    let fm_ev = collector
        .wait_for(Duration::from_secs(2), |e| {
            matches!(e, ImeEvent::EmojiResults { for_message: true, from_lm: false, .. })
        })
        .expect("expected immediate local for_message EmojiResults");
    let ImeEvent::EmojiResults { results: fm_res, .. } = fm_ev else { unreachable!() };
    assert!(
        fm_res.iter().take(5).any(|r| r.emoji == "🍕"),
        "expected 🍕 in top 5 for 'pizza' context, got {:?}",
        fm_res.iter().take(5).map(|r| &r.emoji).collect::<Vec<_>>()
    );

    // Remember a skin tone for 👋, verify it applies to search results AND catalog, and resets when base picked
    session.emoji_set_tone("👋", "👋🏽");
    collector.clear();
    let _ = session.set_emoji_mode(EmojiMode::Search);
    for (i, ch) in (0i64..).zip(["w", "a", "v", "i", "n", "g"]) {
        let _ = tap_letter(&session, &layout, ch, 10 + i * 10);
    }
    let wav_ev = collector
        .wait_for(
            Duration::from_secs(2),
            |e| matches!(e, ImeEvent::EmojiResults { query, for_message: false, .. } if query == "waving"),
        )
        .expect("expected search results for 'waving'");
    let ImeEvent::EmojiResults { results: wav_res, .. } = wav_ev else { unreachable!() };
    assert!(
        wav_res.iter().any(|r| r.emoji == "👋🏽"),
        "expected remembered tone 👋🏽 in search results, got {:?}",
        wav_res.iter().take(5).map(|r| &r.emoji).collect::<Vec<_>>()
    );

    // Reset tone preference back to base
    session.emoji_set_tone("👋", "👋");
    let cat_all = session.emoji_catalog(None);
    let wave = cat_all.items.iter().find(|i| i.emoji == "👋").unwrap();
    assert_eq!(wave.display, "👋");

    // Version filter drops newer emoji
    let cat_v13 = session.emoji_catalog(Some(13.0));
    assert!(cat_v13.items.len() < cat_all.items.len(), "max_version 13.0 should filter newer emoji");

    // Tone popup cells: 👋 = 6 cells (row 0), 🤝 = 26 cells (base at 0,0 + 5x5 rows 5..=1), 🍕 = 0 cells
    let t_wave = session.emoji_tones("👋");
    assert_eq!(t_wave.len(), 6);
    assert!(t_wave.iter().all(|c| c.row == 0));

    let t_shake = session.emoji_tones("🤝");
    assert_eq!(t_shake.len(), 26);
    assert_eq!((t_shake[0].col, t_shake[0].row), (0, 0));
    assert_eq!(t_shake[1].row, 5);
    assert_eq!(t_shake[25].row, 1);

    let t_pizza = session.emoji_tones("🍕");
    assert!(t_pizza.is_empty());

    // QueryEditor CaretStep, Backspace, DeleteWordBack, and Enter exiting search
    let stepped = session.act(ImeAction::CaretStep { delta_graphemes: -2 }).unwrap();
    assert_eq!(stepped.emoji_query.as_ref().map(|q| (q.text.as_str(), q.caret_utf16)), Some(("waving", 4)));
    let bs = session.act(ImeAction::Backspace).unwrap();
    assert_eq!(bs.emoji_query.as_ref().map(|q| (q.text.as_str(), q.caret_utf16)), Some(("wavng", 3)));
    let dw = session.act(ImeAction::DeleteWordBack).unwrap();
    assert_eq!(dw.emoji_query.as_ref().map(|q| (q.text.as_str(), q.caret_utf16)), Some(("ng", 0)));
    let enter = session.act(ImeAction::Enter).unwrap();
    assert!(enter.emoji_query.is_none(), "Enter in emoji search must return to Grid");
}

#[test]
fn dictation_unavailable_error_cancel_and_pcm_meter() {
    let (session, collector, _layout) = make_session();
    collector.clear();

    // LexiconOnly has no audio encoder -> dictation_start emits Error
    session.dictation_start(DictationOptions { sample_rate: 16_000, partial_s: None, final_prefix: None });
    let err_ev = collector
        .wait_for(Duration::from_secs(2), |e| {
            matches!(e, ImeEvent::Dictation { phase: DictationPhase::Error, error: Some(_), .. })
        })
        .expect("expected Dictation Error in LexiconOnly mode");
    assert!(matches!(err_ev, ImeEvent::Dictation { phase: DictationPhase::Error, .. }));

    // Cancel resets cleanly to Idle
    collector.clear();
    session.dictation_cancel();
    let idle_ev = collector
        .wait_for(Duration::from_secs(2), |e| matches!(e, ImeEvent::Dictation { phase: DictationPhase::Idle, .. }))
        .expect("expected Dictation Idle after cancel");
    assert!(matches!(idle_ev, ImeEvent::Dictation { phase: DictationPhase::Idle, .. }));

    // Meter calibration via exported push_audio_pcm (raw LE16 bytes)
    assert_eq!(session.push_audio_pcm(vec![], 16_000).unwrap(), 0.0);
    let silence = i16_to_le_bytes(&vec![0i16; 1600]);
    assert!(session.push_audio_pcm(silence, 16_000).unwrap() < 0.01);
    let loud_samples: Vec<i16> =
        (0i32..1600).map(|i| i16::saturating_from((f64::from(i) * 0.2).sin() * 12000.0)).collect();
    assert!(session.push_audio_pcm(i16_to_le_bytes(&loud_samples), 16_000).unwrap() > 0.7);
}

/// `set_languages` must return non-blockingly (< 10 ms even with real 40k-word
/// `shared/lexicon/*.tsv.gz` files on disk) while background loading delivers the new
/// language's glide lexicon and localized emoji keywords.
#[test]
fn p5_set_languages_nonblocking_and_loads_glide_and_emoji_in_background() {
    let (session, collector, layout) = make_session();
    assert!(session.diagnostics().loaded_glide_lexicons.contains(&"en".to_string()));
    assert!(!session.diagnostics().loaded_glide_lexicons.contains(&"de".to_string()));
    assert!(!session.diagnostics().loaded_glide_lexicons.contains(&"ro".to_string()));

    collector.clear();
    let t0 = Instant::now();
    session.set_languages(&["de".into(), "ro".into()]);
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(10),
        "set_languages must not block foreground on disk I/O (took {elapsed:?})"
    );

    // Wait for background worker to finish loading lexicons, glide indexes, and emoji keywords.
    let ready = collector
        .wait_for(Duration::from_secs(5), |e| matches!(e, ImeEvent::EngineStatus { state: EngineState::Ready, .. }));
    assert!(ready.is_some(), "expected EngineStatus::Ready after set_languages");

    let diag = session.diagnostics();
    assert!(
        diag.loaded_glide_lexicons.contains(&"de".to_string())
            && diag.loaded_glide_lexicons.contains(&"ro".to_string()),
        "background asset loading must install de & ro glide lexicons: {:?}",
        diag.loaded_glide_lexicons
    );

    // Verify glide decoding uses newly loaded Romanian lexicon ("salut").
    let _ = session.start_input(&snap(""), EditorFlags::default());
    let _ = glide_word(&session, &layout, &["s", "a", "l", "u", "t"], ShiftMode::Off, false);
    assert_eq!(session.debug_editor_snapshot().0.trim().to_lowercase(), "salut");

    // Verify localized German emoji keyword ("kaffee" -> ☕) was loaded off the foreground thread.
    collector.clear();
    let _ = session.set_emoji_mode(EmojiMode::Search);
    for (i, ch) in (0i64..).zip(["k", "a", "f", "f", "e", "e"]) {
        let _ = tap_letter(&session, &layout, ch, 10 + i * 10);
    }
    let de_ev = collector
        .wait_for(
            Duration::from_secs(3),
            |e| matches!(e, ImeEvent::EmojiResults { query, for_message: false, .. } if query == "kaffee"),
        )
        .expect("expected localized German emoji results for 'kaffee'");
    let ImeEvent::EmojiResults { results, .. } = de_ev else { unreachable!() };
    assert!(results.iter().any(|r| r.emoji == "☕"), "expected ☕ for German keyword 'kaffee', got {results:?}");
    session.shutdown();
}

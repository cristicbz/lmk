//! Idle-time prewarming of the next context cut (`Engine::prewarm`) on the byte-level toy LM.

use std::path::PathBuf;

use lmk_core::Lexicons;
use lmk_search::Engine;
use lmk_search::engine::next_cut_start;
use lmk_search::toy::{self, Table, ToyLm};
use lmk_search::wire::{parse_predict, predict_reply_to_json};
use serde_json::{Value, json};

fn engine(prewarm: usize) -> Engine<ToyLm> {
    let lex = Lexicons::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared"), false).unwrap();
    let v = toy::byte_vocab();
    let mut e = Engine::new(ToyLm::new(&v, Table::new()), v, lex);
    e.cfg.max_context_chars = 300;
    e.cfg.context_step_chars = 100;
    e.cfg.max_context_tokens = 10_000;
    e.cfg.prewarm_tokens = prewarm;
    e
}

fn prefilled(e: &mut Engine<ToyLm>, context: &str) -> u64 {
    let req = parse_predict(&json!({"context": context, "taps": [], "languages": ["en"]}), &e.params, None).unwrap();
    let r: Value = predict_reply_to_json(&e.predict(&req, &|| false).unwrap());
    r["timing"]["work"]["prefill_tokens"].as_u64().unwrap()
}

#[test]
fn next_cut_start_matches_truncation_start() {
    let text: Vec<char> = "we should meet again next week. ".repeat(12).chars().collect(); // 384 chars
    let raw = |len: usize| if len <= 300 { 0 } else { ((len - 300) / 100 + 1) * 100 };
    let mut checked = 0;
    for len in 150..text.len() {
        let known = &text[..len];
        let Some(s) = next_cut_start(known, 300, 100, 20) else { continue };
        let next = if len <= 300 { 100 } else { raw(len) + 100 };
        // the start once the text has grown to the next cut (this continuation of the text)
        for grown in len..text.len() {
            if raw(grown) == next {
                let t: String = text[..grown].iter().collect();
                assert_eq!(lmk_core::text::truncation_start(&t, 300, 100, 20), s, "known {len}, grown {grown}");
                checked += 1;
            }
        }
    }
    assert!(checked > 100, "{checked}");
    // far from the cut: nothing to do yet
    let short: Vec<char> = "a b ".repeat(10).chars().collect();
    assert_eq!(next_cut_start(&short, 300, 100, 20), None);
}

#[test]
fn prewarm_moves_the_cut_prefill_into_idle_time() {
    let s = "we should meet again next week. ";
    let before = s.repeat(8); // 256 chars: the first cut (at 301) is within one step
    let after = s.repeat(10); // 320 chars: past the cut
    // without prewarming the first context after the cut is prefilled from scratch
    let mut cold = engine(0);
    prefilled(&mut cold, &before);
    assert!(!cold.prewarm());
    let full = prefilled(&mut cold, &after);
    assert!(full >= 200, "{full}");
    // with it, idle calls prefill the post-cut prefix in slices; the context after the cut then
    // only prefills what was typed since
    let mut warm = engine(16);
    prefilled(&mut warm, &before);
    let entries = warm.cache.len();
    let mut calls = 0;
    while warm.prewarm() {
        calls += 1;
        assert!(calls < 100);
        // each slice replaces the previous one: prewarming never holds more than one entry, so
        // it cannot evict the snapshots of the text being typed
        assert_eq!(warm.cache.len(), entries + 1, "after {calls} slices");
    }
    assert!(calls >= 5, "{calls}");
    let rest = prefilled(&mut warm, &after);
    assert!(rest <= (after.len() - before.len()) as u64 + 4, "{rest}");
}

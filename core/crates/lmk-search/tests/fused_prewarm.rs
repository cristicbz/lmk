//! Token-path indexes of the fused search built in idle time (`Engine::fused_prewarm` via
//! `Engine::idle`), a slice of forms per call: the common glued texts (" ", "", ",", ".", "(",
//! "\"") once per selection, and a build a word start left unfinished (`build_sync`: the word
//! is served from a partial index of the most frequent forms meanwhile, then switches to the
//! complete one).

use std::path::PathBuf;

use lmk_core::Lexicons;
use lmk_search::toy::{self, Table, ToyLm};
use lmk_search::wire::{parse_predict, predict_reply_to_json};
use lmk_search::{Engine, FusedKnobs, SearchMode};
use serde_json::{Value, json};

fn shared() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../shared")
}

fn engine(mode: SearchMode) -> Engine<ToyLm> {
    let mut lex = Lexicons::load(&shared(), false).unwrap();
    for code in ["en", "fr"] {
        lex.add_tsv_gz(code, &std::fs::read(shared().join(format!("lexicon/{code}.tsv.gz"))).unwrap()).unwrap();
    }
    let v = toy::byte_vocab();
    let mut e = Engine::new(ToyLm::new(&v, Table::new()), v, lex);
    e.mode = mode;
    e
}

fn predict(e: &mut Engine<ToyLm>, context: &str, word: &str, langs: &[&str]) -> Value {
    let taps: Vec<Value> = word.chars().map(|c| json!({"keys": [[c.to_string(), 0.0]], "src": "exact"})).collect();
    let req =
        parse_predict(&json!({"context": context, "taps": taps, "languages": langs, "debug": true}), &e.params, None)
            .unwrap();
    predict_reply_to_json(&e.predict(&req, &|| false).unwrap())
}

#[test]
fn idle_builds_the_shared_path_indexes_a_slice_at_a_time() {
    let mut e = engine(SearchMode::Fused(Box::default()));
    // no selection before the first request: nothing to do
    assert!(!e.idle());
    predict(&mut e, "we ", "", &["en"]);
    let (n0, b0, forms, built0) = e.fused_index_state();
    assert_eq!((n0, b0, built0), (1, 0, 1), "\" \" came with the request");
    let mut calls = 0;
    while e.idle() {
        calls += 1;
        assert!(calls < 100_000);
    }
    // "", ",", ".", "(", "\"": one slice of 1,024 forms per call
    let (_, builds, tokenized, built) = e.fused_index_state();
    assert_eq!((builds, built - built0, tokenized), (0, 5, 6 * forms));
    assert_eq!(calls, 5 * forms.div_ceil(1024));
    // the next word start after "," finds it; the answer is the same as without prewarming
    let warm = predict(&mut e, "we,", "", &["en"]);
    let mut cold = engine(SearchMode::Fused(Box::default()));
    predict(&mut cold, "we ", "", &["en"]);
    let c = predict(&mut cold, "we,", "", &["en"]);
    assert_eq!(warm["suggestions"], c["suggestions"]);
    assert!(!e.idle());
    // another selection: built again for it
    predict(&mut e, "nous ", "", &["fr"]);
    assert!(e.idle());
}

#[test]
fn other_searches_do_not_prewarm_path_indexes() {
    let mut e = engine(SearchMode::Full);
    predict(&mut e, "we ", "", &["en"]);
    assert!(!e.idle());
}

/// A word start whose index is missing tokenizes at most `build_sync` forms and is served from
/// the partial index; idle work completes it and the word switches to the complete index.
#[test]
fn a_missing_index_is_served_partial_and_completed_in_idle() {
    let knobs = FusedKnobs { build_sync: 3000, ..FusedKnobs::default() };
    let mut e = engine(SearchMode::Fused(Box::new(knobs)));
    let mut exact = engine(SearchMode::Fused(Box::default()));
    let first = predict(&mut e, "we:", "", &["en"]);
    let ix = &first["timing"]["fused"]["index"];
    assert_eq!(ix["partial"], json!(true), "{ix}");
    assert_eq!(ix["forms"], json!(3000), "{ix}");
    assert!(!first["suggestions"].as_array().unwrap().is_empty(), "served from the most frequent forms");
    // typing goes on meanwhile: still partial, no more tokenizing in the request
    let k = predict(&mut e, "we:", "t", &["en"]);
    assert_eq!(k["timing"]["fused"]["index"]["forms"], json!(0));
    assert_eq!(k["timing"]["fused"]["index"]["partial"], json!(true));
    while e.idle() {}
    let after = predict(&mut e, "we:", "th", &["en"]);
    let ix = &after["timing"]["fused"]["index"];
    assert_eq!((&ix["partial"], &ix["upgraded"], &ix["forms"]), (&json!(false), &json!(true), &json!(0)), "{ix}");
    // a new word with the same glued text: the complete index, nothing to build
    let next = predict(&mut e, "they:", "", &["en"]);
    assert_eq!(
        (&next["timing"]["fused"]["index"]["forms"], &next["timing"]["fused"]["index"]["partial"]),
        (&json!(0), &json!(false))
    );
    let want = { predict(&mut exact, "they:", "", &["en"]) };
    assert_eq!(next["suggestions"], want["suggestions"]);
    assert_eq!(next["candidates"], want["candidates"]);
}

/// Builds of a word's own glued text (a context ending in a word, lead "": "we" + "ll") are
/// finished after the reusable ones in idle, and dropped first when too many are open.
#[test]
fn reusable_builds_go_first() {
    use lmk_search::lexcands::{Forms, IndexWork, PathIndexes};
    let mut lex = Lexicons::load(&shared(), false).unwrap();
    lex.add_tsv_gz("en", &std::fs::read(shared().join("lexicon/en.tsv.gz")).unwrap()).unwrap();
    let forms = std::rc::Rc::new(Forms::build(&lex, &["en".to_owned()]));
    let v = toy::byte_vocab();
    let mut ix = PathIndexes::new(forms, &v);
    let start = |ix: &mut PathIndexes, g: &str| {
        let (mut budget, mut work) = (10, IndexWork::default());
        let p = ix.index(&v, g.as_bytes(), 1.0, &mut budget, &|| false, &mut work);
        assert!(!p.unwrap().complete);
        assert_eq!((work.forms, work.partial), (10, 1));
    };
    let keys =
        |ix: &PathIndexes| ix.building().iter().map(|b| String::from_utf8_lossy(b.0).into_owned()).collect::<Vec<_>>();
    start(&mut ix, "we");
    start(&mut ix, ":");
    // idle advances ":" (the older "we" waits)
    assert!(ix.idle(&v, 1.0));
    assert_eq!(ix.building().iter().map(|b| b.1).collect::<Vec<_>>(), [10, 10 + 1024]);
    start(&mut ix, ";");
    start(&mut ix, "!");
    assert_eq!(keys(&ix), [":", ";", "!"], "\"we\" dropped first");
    start(&mut ix, "?");
    assert_eq!(keys(&ix), [";", "!", "?"], "then the oldest");
}

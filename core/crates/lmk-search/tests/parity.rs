//! Regression parity tests on the toy LM against golden JSON fixtures (`tests/fixtures/*.json`):
//! every request is replayed through the Rust engine and replies must match in structure, order,
//! and rounded log-probabilities within f32 summation rounding tolerance.

use std::path::PathBuf;
use std::sync::Arc;

use lmk_core::Lexicons;
use lmk_search::emoji::EmojiLangKeywords;
use lmk_search::toy::{self, Table, ToyLm};
use lmk_search::wire::{
    emoji_reply_to_json, parse_emoji, parse_predict, parse_rank, predict_reply_to_json, rank_reply_to_json,
};
use lmk_search::{Engine, EngineError};
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load(name: &str) -> Value {
    let path = root().join("tests/fixtures").join(format!("{name}.json"));
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Decodes a fixture transition table array into a `ToyLm` table.
pub fn table(v: &Value) -> Table {
    v.as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let listed = e[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (hex(x[0].as_str().unwrap()), x[1].as_f64().unwrap()))
                .collect();
            (hex(e[0].as_str().unwrap()), listed)
        })
        .collect()
}

fn lexicons() -> Lexicons {
    let mut lex = Lexicons::load(&root().join("../../../shared"), false).unwrap();
    lex.header_format = String::new(); // the toy LM is keyed on the raw context
    lex
}

/// Differences between two JSON values (numbers within `tol`).
pub fn diff(a: &Value, b: &Value, path: &str, tol: f64, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            if (x - y).abs() > tol {
                out.push(format!("{path}: rust {x} vs python {y}"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            let kx: Vec<&String> = x.keys().collect();
            let ky: Vec<&String> = y.keys().collect();
            if kx != ky {
                out.push(format!("{path}: keys rust {kx:?} vs python {ky:?}"));
                return;
            }
            for (k, v) in x {
                diff(v, &y[k], &format!("{path}.{k}"), tol, out);
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                out.push(format!("{path}: len rust {} vs python {}: {a} vs {b}", x.len(), y.len()));
                return;
            }
            for (i, (u, v)) in x.iter().zip(y).enumerate() {
                diff(u, v, &format!("{path}[{i}]"), tol, out);
            }
        }
        _ => {
            if a != b {
                out.push(format!("{path}: rust {a} vs python {b}"));
            }
        }
    }
}

fn strip(mut out: Value) -> Value {
    let timing = out.as_object_mut().unwrap().shift_remove("timing").unwrap();
    out.as_object_mut().unwrap().insert("steps".into(), timing["steps"].clone());
    out
}

/// Candidates with exactly equal totals in any order: the Python engine breaks such ties (the
/// uniform toy LM makes many) partly by object address (`id()` in `_offer_reserve`), which no
/// port can reproduce. Sorts each run of equal totals by text.
fn canonical_ties(mut v: Value) -> Value {
    for key in ["suggestions", "candidates"] {
        if let Some(Value::Array(a)) = v.get_mut(key) {
            a.sort_by(|x, y| {
                let (tx, ty) = (x["total"].as_f64().unwrap(), y["total"].as_f64().unwrap());
                ty.partial_cmp(&tx).unwrap().then_with(|| x["text"].as_str().cmp(&y["text"].as_str()))
            });
        }
    }
    v
}

#[test]
fn predict_matches_python() {
    let f = load("predict");
    let tab = table(&f["table"]);
    let vocab = toy::word_vocab;
    let mut uniform = Engine::new(ToyLm::new(&vocab(), tab.clone()), vocab(), lexicons());
    let mut jitter = Engine::new(ToyLm::new(&vocab(), tab).with_jitter(true), vocab(), lexicons());
    let mut full_lex = Lexicons::load(&root().join("../../../shared"), true).unwrap();
    full_lex.header_format = String::new();
    let btab = table(&f["byte_table"]);
    let mut bytes = Engine::new(ToyLm::new(&toy::byte_vocab(), btab).with_jitter(true), toy::byte_vocab(), full_lex);
    let supported = jitter.supported();
    let mut bad = Vec::new();
    let mut n = 0;
    let mut exact = 0;
    for (ci, case) in f["cases"].as_array().unwrap().iter().enumerate() {
        let eng = if case.get("bytes").is_some() {
            &mut bytes
        } else if case["jitter"].as_bool().unwrap() {
            &mut jitter
        } else {
            &mut uniform
        };
        let req = &case["request"];
        let want = &case["out"];
        let got = match parse_predict(req, &eng.params, Some(&supported)) {
            Ok(r) => match eng.predict(&r, &|| false) {
                Ok(v) => strip(predict_reply_to_json(&v)),
                Err(EngineError::Invalid(e)) => serde_json::json!({ "error": e }),
                Err(EngineError::Cancelled) => panic!("cancelled"),
            },
            Err(e) => serde_json::json!({ "error": e }),
        };
        let mut d = Vec::new();
        if case["jitter"].as_bool().unwrap() {
            diff(&got, want, "", 1.001e-3, &mut d);
        } else {
            diff(&canonical_ties(got.clone()), &canonical_ties(want.clone()), "", 1.001e-3, &mut d);
        }
        if !d.is_empty() {
            bad.push(format!("case {ci} {req}:\n  {}", d.join("\n  ")));
        }
        let mut d0 = Vec::new();
        diff(&got, want, "", 0.0, &mut d0);
        if d0.is_empty() {
            exact += 1;
        }
        n += 1;
    }
    eprintln!("{n} predict cases, {exact} bit-identical JSON, {} mismatches", bad.len());
    assert!(bad.is_empty(), "{} of {n} cases differ:\n{}", bad.len(), bad.join("\n"));
}

fn strip_emoji(mut out: Value) -> Value {
    let o = out.as_object_mut().unwrap();
    let timing = o.shift_remove("timing").unwrap();
    let steps: serde_json::Map<String, Value> = timing
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| k.ends_with("_steps"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    o.insert("steps".into(), Value::Object(steps));
    if let Some(Value::Object(d)) = o.get_mut("debug") {
        for k in ["lm", "assoc", "fallback"] {
            if let Some(Value::Object(i)) = d.get_mut(k) {
                i.retain(|x, _| ["steps", "passes", "nodes"].contains(&x.as_str()));
            }
        }
    }
    out
}

#[test]
fn emoji_matches_python() {
    use lmk_search::emoji::EmojiData;
    let f = load("emoji");
    let toy_emojis: Vec<String> =
        f["toy_emojis"].as_array().unwrap().iter().map(|e| e.as_str().unwrap().to_owned()).collect();
    let toy_tables: Vec<(String, Arc<EmojiLangKeywords>)> = f["toy_tables"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), Arc::new(serde_json::from_value::<EmojiLangKeywords>(v.clone()).unwrap())))
        .collect();
    let real = || EmojiData::load(&root().join("../../../shared/emoji")).unwrap();
    let mut engines: std::collections::HashMap<(String, bool, String), Engine<ToyLm>> =
        std::collections::HashMap::default();
    let mut bad = Vec::new();
    let (mut n, mut exact) = (0, 0);
    for (ci, case) in f["cases"].as_array().unwrap().iter().enumerate() {
        let tname = case["table"].as_str().unwrap().to_owned();
        let jit = case["jitter"].as_bool().unwrap();
        let dname = case["data"].as_str().unwrap().to_owned();
        let eng = engines.entry((tname.clone(), jit, dname.clone())).or_insert_with(|| {
            let tab = table(&f["tables"][&tname]);
            let v = toy::byte_vocab;
            let mut e = Engine::new(ToyLm::new(&v(), tab).with_jitter(jit), v(), lexicons());
            e.set_emoji_data(if dname == "toy" {
                EmojiData::with_order(toy_emojis.clone(), toy_tables.clone())
            } else {
                real()
            });
            e
        });
        let supported = eng.supported();
        let req = &case["request"];
        let want = &case["out"];
        let got = match parse_emoji(req, &lmk_search::emoji::EmojiParams::default(), Some(&supported)) {
            Ok(r) => match eng.emoji(&r, &|| false) {
                Ok(v) => strip_emoji(emoji_reply_to_json(&v)),
                Err(EngineError::Invalid(e)) => serde_json::json!({ "error": e }),
                Err(EngineError::Cancelled) => panic!("cancelled"),
            },
            Err(e) => serde_json::json!({ "error": e }),
        };
        let mut d = Vec::new();
        diff(&got, want, "", 1.001e-3, &mut d);
        if !d.is_empty() {
            bad.push(format!("case {ci} [{tname} jitter={jit} {dname}] {req}:\n  {}", d.join("\n  ")));
        }
        let mut d0 = Vec::new();
        diff(&got, want, "", 0.0, &mut d0);
        exact += usize::from(d0.is_empty());
        n += 1;
    }
    eprintln!("{n} emoji cases, {exact} bit-identical JSON, {} mismatches", bad.len());
    assert!(bad.is_empty(), "{} of {n} cases differ:\n{}", bad.len(), bad.join("\n"));
}

/// `rank` vs the server's `rank.py` (fixtures from `make_search_fixtures.py --rank-only`).
#[test]
fn rank_matches_python() {
    let f = load("rank");
    let p = load("predict");
    let tab = table(&p["table"]);
    let vocab = toy::word_vocab;
    let mut uniform = Engine::new(ToyLm::new(&vocab(), tab.clone()), vocab(), lexicons());
    let mut jitter = Engine::new(ToyLm::new(&vocab(), tab).with_jitter(true), vocab(), lexicons());
    let mut full_lex = Lexicons::load(&root().join("../../../shared"), true).unwrap();
    full_lex.header_format = String::new();
    let mut bytes = Engine::new(
        ToyLm::new(&toy::byte_vocab(), table(&p["byte_table"])).with_jitter(true),
        toy::byte_vocab(),
        full_lex,
    );
    let supported = jitter.supported();
    let (mut n, mut exact, mut bad) = (0, 0, Vec::new());
    for (ci, case) in f["cases"].as_array().unwrap().iter().enumerate() {
        let eng = match case["engine"].as_str().unwrap() {
            "uniform" => &mut uniform,
            "jitter" => &mut jitter,
            _ => &mut bytes,
        };
        let got = match parse_rank(&case["request"], Some(&supported)) {
            Ok(r) => {
                let v = rank_reply_to_json(&eng.rank(&r, &|| false).unwrap());
                serde_json::json!({"language": v["language"], "scores": v["scores"]})
            }
            Err(e) => serde_json::json!({ "error": e }),
        };
        let mut d = Vec::new();
        diff(&got, &case["out"], "", 1.001e-3, &mut d);
        if !d.is_empty() {
            bad.push(format!("case {ci} {}:\n  {}", case["request"], d.join("\n  ")));
        }
        let mut d0 = Vec::new();
        diff(&got, &case["out"], "", 0.0, &mut d0);
        exact += usize::from(d0.is_empty());
        n += 1;
    }
    eprintln!("{n} rank cases, {exact} bit-identical JSON, {} mismatches", bad.len());
    assert!(bad.is_empty(), "{} of {n} cases differ:\n{}", bad.len(), bad.join("\n"));
}

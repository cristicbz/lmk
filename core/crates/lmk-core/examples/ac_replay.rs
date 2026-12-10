//! Offline autocorrect re-decisions (`eval/src/lmk_eval/acreplay.py`): replays the decisions of
//! recorded engine replies (the local engine's `explain` with D > 1: the literal and the best D
//! suggestions with exact LMs) under other knob settings, with the same rule code as the engines
//! (`predict::autocorrect`).
//!
//!   cargo run --release -p lmk-core --example ac_replay -- <shared dir> <arms.json> < cases.jsonl > out.jsonl
//!
//! arms.json: `[{"label": "...", "params": {"autocorrect_margin": 0.5, ...}}, ...]` (overrides of
//! the defaults, as in a request's `params`). Each input line: `{"context", "taps" (tap probabilities),
//! taps), "languages", "n", "explain": {"skip", "literal": {text, lm, full, spatial}, "cands":
//! [{text, lead, lm, full, spatial, end}, ...]}, "word"?}`. Each output line: `{"ac": [decision
//! per arm: text or null], "rule": [the winner's (or else the best candidate's) rule per arm],
//! "word_ppm", "word_ctx", "lit_ppm", "lit_ctx"}` (the target's and the literal's lexicon
//! frequency in the gate languages and whether they are words of the context).

use std::io::{BufRead, Write};

use lmk_core::align::{NEG_INF, Tap};
use lmk_core::predict::{KeyLogp, autocorrect, base_margin, margin_rule, parse_tap};
use lmk_core::text::context_word;
use lmk_core::{Candidate, Lexicons, Params, ParamsPatch};
use serde_json::{Value, json};

fn num(v: &Value) -> f64 {
    match v.as_f64() {
        Some(x) if x <= -1e8 => NEG_INF,
        Some(x) => x,
        None => NEG_INF,
    }
}

fn cand(v: &Value) -> Candidate {
    Candidate {
        text: v["text"].as_str().unwrap_or_default().to_owned(),
        lead: v["lead"].as_str().unwrap_or_default().to_owned(),
        lm: num(&v["lm"]),
        spatial: num(&v["spatial"]),
        full: num(&v["full"]),
        end: v.get("end").map_or(0.0, num),
    }
}

fn taps(v: &Value) -> Vec<Tap> {
    v.as_array().map_or_default(|a| {
        a.iter()
            .enumerate()
            .map(|(i, t)| {
                let keys: Vec<(String, KeyLogp)> = t["keys"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|kv| (kv[0].as_str().unwrap().to_owned(), KeyLogp::Num(kv[1].as_f64().unwrap())))
                    .collect();
                parse_tap(i, &keys, t["src"].as_str().unwrap_or("touch")).unwrap()
            })
            .collect()
    })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let shared = std::path::Path::new(a.get(1).expect("shared dir"));
    let arms: Value = serde_json::from_slice(&std::fs::read(a.get(2).expect("arms.json")).unwrap()).unwrap();
    let lex = Lexicons::load(shared, true).unwrap();
    let params: Vec<Params> = arms
        .as_array()
        .unwrap()
        .iter()
        .map(|arm| {
            let patch: ParamsPatch = serde_json::from_value(arm["params"].clone()).unwrap();
            Params::default().apply_patch(&patch).unwrap()
        })
        .collect();
    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let c: Value = serde_json::from_str(&line).unwrap();
        let context = c["context"].as_str().unwrap_or_default();
        let ts = taps(&c["taps"]);
        let req: Vec<String> = c["languages"]
            .as_array()
            .map_or_default(|v| v.iter().filter_map(|x| x.as_str().map(str::to_owned)).collect());
        let languages = lex.resolve(&req).unwrap();
        let typed: String = ts.iter().map(Tap::argmax).collect();
        let language = lex.detect(context, &languages, &typed);
        let gate: Vec<String> = if req.is_empty() { vec![language.clone()] } else { languages.clone() };
        let n = usize::try_from(c["n"].as_u64().unwrap_or(3)).unwrap();
        let ex = &c["explain"];
        let lit = (!ex["literal"].is_null()).then(|| cand(&ex["literal"]));
        let cands: Vec<Candidate> = ex["cands"].as_array().map_or_default(|v| v.iter().map(cand).collect());
        let open = ex["skip"].is_null() && ts.len() >= 2 && lit.as_ref().is_some_and(|l| l.lm > NEG_INF);
        let mut acs = Vec::new();
        let mut rules = Vec::new();
        for p in &params {
            let (mut ac, mut rule) = (Value::Null, Value::Null);
            if let (true, Some(lit)) = (open, lit.as_ref()) {
                let depth = p.autocorrect_depth.max(n).min(cands.len());
                let elig = &cands[..depth];
                if let Some(x) = autocorrect(context, &ts, p, lit, elig, &gate, &language, &lex) {
                    let w = elig.iter().find(|e| e.text == x.text).unwrap();
                    let base = base_margin(context, p);
                    rule = json!(margin_rule(base, context, lit, w, &gate, &language, p, &lex).1.as_str());
                    ac = json!(x.text);
                }
            }
            acs.push(ac);
            rules.push(rule);
        }
        let word = c["word"].as_str().unwrap_or_default();
        let lit_text = lit.as_ref().map_or("", |l| l.text.as_str());
        let o = json!({
            "ac": acs, "rule": rules,
            "word_ppm": lex.ppm(word, &gate), "word_ctx": context_word(context, word),
            "lit_ppm": lex.ppm(lit_text, &gate), "lit_ctx": context_word(context, lit_text),
        });
        writeln!(out, "{o}").unwrap();
    }
}

//! Latency of the search part (excluding the model) with Qwen3's real 151,936-row vocabulary:
//! a stand-in LM returns precomputed Zipf-shaped log-prob rows (its time is measured and
//! subtracted), and sentences are "typed" keystroke by keystroke (clean or noisy taps), each
//! keystroke a predict request, in the full and the pool search.
//!
//!   cargo run --release -p lmk-search --example search_bench -- <tokenizer.json> [shared/] [fused]
//!   (`fused`: only the fused search, per language selection: the CPU per keystroke outside the
//!   model, split into the tap DP and the ranking, and the trie nodes the pruned DP visited;
//!   LMK_PRUNE=0: the dense DP; `--features prof`: the search's sections)

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Instant;

use lmk_core::Lexicons;
use lmk_num::{LossyFrom, SaturatingFrom};
use lmk_search::wire::{parse_predict, predict_reply_to_json};
use lmk_search::{Engine, FusedKnobs, LanguageModel, SearchMode, Vocab};
use serde_json::{Value, json};

/// Rows: one of 64 precomputed Zipf-like log-prob rows, picked by a hash of the token path.
struct BenchLm {
    v: usize,
    base: Vec<Vec<f32>>,
    rows: Vec<u64>,
    out: Vec<f32>,
    cap: usize,
    ns: Cell<u128>,
}

#[derive(Clone)]
struct Snap(Rc<(u64, Vec<f32>)>);

fn mix(h: u64, t: u32) -> u64 {
    (h ^ u64::from(t).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(29)
}

impl BenchLm {
    fn new(v: usize, regular: &[bool]) -> Self {
        let mut base = Vec::new();
        let mut seed: u64 = 1;
        let v_u64 = u64::try_from(v).unwrap();
        for _ in 0..64 {
            // a random permutation-ish rank per token, Zipf logits
            let mut logits: Vec<f32> = (0..v)
                .map(|i| {
                    seed = mix(seed, u32::try_from(i).unwrap());
                    let r = f32::lossy_from(seed % v_u64) + 1.0;
                    if regular[i] { -1.1 * r.ln() } else { f32::NEG_INFINITY }
                })
                .collect();
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f64 = logits.iter().map(|&x| f64::from(x - m).exp()).sum();
            let lse = m + f32::saturating_from(s.ln());
            for x in &mut logits {
                *x -= lse;
            }
            base.push(logits);
        }
        Self { v, base, rows: Vec::new(), out: Vec::new(), cap: 64, ns: Cell::new(0) }
    }
}

impl LanguageModel for BenchLm {
    type Snapshot = Snap;
    fn vocab_size(&self) -> usize {
        self.v
    }
    fn prefill(&mut self, tokens: &[u32], base: Option<&Snap>) -> Snap {
        let t0 = Instant::now();
        let mut h = base.map_or(7, |b| b.0.0);
        for &t in tokens {
            h = mix(h, t);
        }
        let snap = Snap(Rc::new((h, self.base[(h % 64) as usize].clone())));
        self.ns.set(self.ns.get() + t0.elapsed().as_nanos());
        snap
    }
    fn snapshot_logprobs<'a>(&'a self, s: &'a Snap) -> &'a [f32] {
        &s.0.1
    }
    fn begin(&mut self, s: &Snap) {
        self.rows = vec![s.0.0];
    }
    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        let t0 = Instant::now();
        self.rows = parents.iter().zip(tokens).map(|(&p, &t)| mix(self.rows[p], t)).collect();
        self.out.clear();
        for &h in &self.rows {
            self.out.extend_from_slice(&self.base[(h % 64) as usize]);
        }
        self.ns.set(self.ns.get() + t0.elapsed().as_nanos());
        &self.out
    }
    fn capacity(&self) -> usize {
        self.cap
    }
    fn set_kept(&mut self, _kept: Option<&[u32]>) {}
}

const SENTENCES: [&str; 4] = [
    "I would like a cup of coffee with my friends tomorrow morning",
    "The weather was really nice so we went for a long walk",
    "Please send me the documents before the meeting starts",
    "We should meet again next week to talk about the project",
];

fn neighbours(c: char) -> Vec<char> {
    const ROWS: [&str; 3] = ["qwertyuiop", "asdfghjkl", "zxcvbnm"];
    let lc = c.to_ascii_lowercase();
    for (r, row) in ROWS.iter().enumerate() {
        if let Some(i) = row.find(lc) {
            let mut out = Vec::new();
            for (rr, row2) in ROWS.iter().enumerate() {
                for (j, d) in row2.chars().enumerate() {
                    let dr = f32::lossy_from(i32::try_from(rr).unwrap() - i32::try_from(r).unwrap());
                    let dj = f32::lossy_from(i32::try_from(j).unwrap() - i32::try_from(i).unwrap());
                    if d != lc && rr.abs_diff(r) <= 1 && (dj + dr * 0.5).abs() <= 1.2 {
                        out.push(d);
                    }
                }
            }
            return out;
        }
    }
    Vec::new()
}

fn tap(c: char, noisy: bool) -> Value {
    if !noisy {
        return json!({"keys": [[c.to_string(), 0.0]], "src": "exact"});
    }
    let mut keys = vec![json!([c.to_string(), (0.7f64).ln()])];
    let nb = neighbours(c);
    for d in nb.iter().take(4) {
        keys.push(json!([d.to_string(), (0.3 / f64::lossy_from(nb.len().min(4))).ln()]));
    }
    json!({"keys": keys, "src": "touch"})
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[usize::saturating_from((f64::lossy_from(v.len() - 1) * p).round())]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tok_path = args.get(1).expect("usage: search_bench <tokenizer.json> [shared/]");
    let shared = args.get(2).map_or("shared", |s| s.as_str());
    let t0 = Instant::now();
    let json = std::fs::read(tok_path).expect("tokenizer.json");
    // greedy longest-match encoder over the vocabulary (timing only; not the canonical BPE)
    let tj: Value = serde_json::from_slice(&json).unwrap();
    let dec = lmk_search::vocab::byte_decoder();
    let mut ids: HashMap<Vec<u8>, u32> = HashMap::new();
    for (s, i) in tj["model"]["vocab"].as_object().unwrap() {
        ids.insert(s.chars().map(|c| dec[&c]).collect(), u32::try_from(i.as_u64().unwrap()).unwrap());
    }
    let ids = Rc::new(ids);
    let enc = {
        let ids = ids.clone();
        move |text: &str| {
            let b = text.as_bytes();
            let mut out = Vec::new();
            let mut i = 0;
            while i < b.len() {
                let mut n = (b.len() - i).min(16);
                while n > 1 && !ids.contains_key(&b[i..i + n]) {
                    n -= 1;
                }
                out.push(ids[&b[i..i + n]]);
                i += n;
            }
            out
        }
    };
    let vocab = Vocab::from_tokenizer_json(&json, 151_936, Box::new(enc)).unwrap();
    let t_vocab = t0.elapsed().as_secs_f64() * 1000.0;
    let lex = Lexicons::load(std::path::Path::new(shared), true).unwrap();
    let lm = BenchLm::new(vocab.n_model, &vocab.regular);
    let mut eng = Engine::new(lm, vocab, lex);
    println!(
        "vocab {} tokens (word {}, boundary {}), tables built in {t_vocab:.0} ms",
        eng.vocab.n_model,
        eng.vocab.word_ids.len(),
        eng.vocab.boundary_ids.len()
    );
    if args.get(3).map(String::as_str) == Some("fused") {
        fused(&mut eng);
        return;
    }
    for (name, mode) in [("full", SearchMode::Full), ("fused", SearchMode::Fused(Box::default()))] {
        for noisy in [false, true] {
            eng.mode = mode.clone();
            eng.cache.clear();
            let (mut search, mut rows, mut steps) = (Vec::new(), Vec::new(), Vec::new());
            let (mut ws_search, mut ws_rows) = (Vec::new(), Vec::new());
            for s in SENTENCES {
                let mut context = String::new();
                for word in s.split(' ') {
                    for k in 0..=word.chars().count() {
                        let taps: Vec<Value> = word.chars().take(k).map(|c| tap(c, noisy)).collect();
                        let body = json!({"context": context, "taps": taps, "languages": ["en"]});
                        let req = parse_predict(&body, &eng.params, None).unwrap();
                        eng.model.ns.set(0);
                        let t = Instant::now();
                        let r = predict_reply_to_json(&eng.predict(&req, &|| false).unwrap());
                        let total = t.elapsed().as_secs_f64() * 1000.0;
                        let model = f64::lossy_from(eng.model.ns.get()) / 1e6;
                        let w = &r["timing"]["work"];
                        if k == 0 {
                            ws_search.push(total - model);
                            ws_rows.push(w["rows"].as_f64().unwrap());
                        } else {
                            search.push(total - model);
                            rows.push(w["rows"].as_f64().unwrap());
                            steps.push(w["steps"].as_f64().unwrap());
                        }
                    }
                    context.push_str(word);
                    context.push(' ');
                }
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / f64::lossy_from(v.len());
            #[cfg(feature = "devtools")]
            for (k, (ns, n)) in lmk_search::util::prof::take() {
                println!("    {k:10} {:8.1} ms total, {n} calls", f64::lossy_from(ns) / 1e6);
            }
            println!(
                "{name:4} {:5}: keystroke search ms p50 {:6.1} p95 {:6.1} | LM rows/key mean {:5.1} steps {:4.1} | word start search ms p50 {:6.1} p95 {:6.1}, rows mean {:5.1}",
                if noisy { "noisy" } else { "clean" },
                pct(&mut search.clone(), 0.5),
                pct(&mut search.clone(), 0.95),
                mean(&rows),
                mean(&steps),
                pct(&mut ws_search.clone(), 0.5),
                pct(&mut ws_search.clone(), 0.95),
                mean(&ws_rows),
            );
        }
    }
}

/// The fused search per language selection: CPU per keystroke outside the model (tap DP column,
/// ranking incl. the LM-vector updates and the exact rescoring of the shortlist), the word start
/// outside the model, and the one-off selection build (forms + char trie) and token paths.
fn fused(eng: &mut Engine<BenchLm>) {
    for langs in [vec!["en"], vec!["de"], vec!["en", "ro"], vec!["fr", "en"]] {
        for noisy in [false, true] {
            // (LMK_PRUNE=0: the dense DP over every trie node, for A/B)
            let prune = std::env::var("LMK_PRUNE").map_or(true, |v| v != "0");
            eng.mode = SearchMode::Fused(Box::new(FusedKnobs { prune, ..FusedKnobs::default() }));
            eng.cache.clear();
            eng.forget_words();
            let (mut dp, mut rank, mut key, mut ws) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut rowsv, mut space, mut other) = (Vec::new(), Vec::new(), Vec::new());
            let (mut visited, mut cells, mut cuts) = (Vec::new(), Vec::new(), Vec::new());
            let (mut sel_ms, mut first_ms, mut forms, mut trie) = (0.0, 0.0, 0, 0);
            let mut first = true;
            for s in SENTENCES {
                let mut context = String::new();
                for word in s.split(' ') {
                    for k in 0..=word.chars().count() {
                        let taps: Vec<Value> = word.chars().take(k).map(|c| tap(c, noisy)).collect();
                        let body = json!({"context": context, "taps": taps, "languages": langs});
                        let req = parse_predict(&body, &eng.params, None).unwrap();
                        eng.model.ns.set(0);
                        let t = Instant::now();
                        let r = predict_reply_to_json(&eng.predict(&req, &|| false).unwrap());
                        let total = t.elapsed().as_secs_f64() * 1000.0;
                        let model = f64::lossy_from(eng.model.ns.get()) / 1e6;
                        let f = &r["timing"]["fused"];
                        let ms = |k: &str| f["ms"][k].as_f64().unwrap();
                        if first {
                            sel_ms = ms("sel");
                            first_ms = total - model - sel_ms;
                            forms = f["forms"].as_u64().unwrap();
                            trie = f["trie"].as_u64().unwrap();
                            first = false;
                            continue;
                        }
                        if k == 0 {
                            ws.push(total - model);
                        } else {
                            dp.push(ms("dp"));
                            rank.push(ms("rank"));
                            key.push(total - model);
                            rowsv.push(ms("rows"));
                            visited.push(f["scan"]["visited"].as_f64().unwrap());
                            cells.push(f["scan"]["cells"].as_f64().unwrap());
                            cuts.push(f["scan"]["cut_pre"].as_f64().unwrap() + f["scan"]["cut"].as_f64().unwrap());
                            space.push(ms("space"));
                            other.push(total - ms("sel") - ms("start") - ms("dp") - ms("key") - ms("space"));
                        }
                    }
                    context.push_str(word);
                    context.push(' ');
                }
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / f64::lossy_from(v.len());
            #[cfg(feature = "devtools")]
            for (k, (ns, n)) in lmk_search::util::prof::take() {
                println!(
                    "    {k:16} {:8.3} ms per keystroke ({n} calls)",
                    f64::lossy_from(ns) / 1e6 / f64::lossy_from(key.len())
                );
            }
            println!(
                "fused {:6} {:5}: forms {forms} trie {trie} | selection build {sel_ms:.0} ms, first word start (token paths) {first_ms:.0} ms | per keystroke (excl. model) mean {:.2} p95 {:.2} ms: DP {:.2}, rank {:.2} (rows incl. model {:.2}, space incl. model {:.2}, reply {:.2}) | nodes visited {:.0}, cells {:.0}, subtrees cut {:.0} per keystroke | word start (excl. model) p50 {:.2} p95 {:.2} ms",
                langs.join("+"),
                if noisy { "noisy" } else { "clean" },
                mean(&key),
                pct(&mut key.clone(), 0.95),
                mean(&dp),
                mean(&rank),
                mean(&rowsv),
                mean(&space),
                mean(&other),
                mean(&visited),
                mean(&cells),
                mean(&cuts),
                pct(&mut ws.clone(), 0.5),
                pct(&mut ws.clone(), 0.95),
            );
        }
    }
}

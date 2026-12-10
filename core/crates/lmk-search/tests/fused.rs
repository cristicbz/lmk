//! Fused first-token search (`fused.rs`) reference parity tests against `fixtures/fused.json`
//! on the toy LM: suggestions, literal, autocorrect, top candidates, and lazy row budgets must match.
//!
//! Deliberate differences, excluded here: (1) words generated from the root row at a text
//! start (the device default drops them; the parity engine turns them back on); (2) when the
//! detected language returns to one seen earlier in the word, the Python study restarts from
//! that language's boundary rows while the Rust word state keeps the rows it computed for it
//! (rows never go stale): such keystrokes are counted, not compared.

use std::path::PathBuf;

use lmk_core::Lexicons;
use lmk_search::toy::{self, Table, ToyLm};
use lmk_search::wire::{parse_predict, parse_rank, predict_reply_to_json, rank_reply_to_json};
use lmk_search::{Engine, FusedKnobs, LanguageModel, PredictRequest, RankRequest, SearchMode};
use serde_json::{Value, json};

fn pred_json<M: LanguageModel>(eng: &mut Engine<M>, req: &PredictRequest) -> Value {
    predict_reply_to_json(&eng.predict(req, &|| false).unwrap())
}

fn rank_json<M: LanguageModel>(eng: &mut Engine<M>, req: &RankRequest) -> Value {
    rank_reply_to_json(&eng.rank(req, &|| false).unwrap())
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join("tests/fixtures").join(format!("{name}.json"))).unwrap()).unwrap()
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn table(v: &Value) -> Table {
    v.as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let l = e[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (hex(x[0].as_str().unwrap()), x[1].as_f64().unwrap()))
                .collect();
            (hex(e[0].as_str().unwrap()), l)
        })
        .collect()
}

fn engine(f: &Value) -> Engine<ToyLm> {
    let mut lex = Lexicons::load(&root().join("../../../shared"), true).unwrap();
    lex.header_format = String::new();
    let mut eng =
        Engine::new(ToyLm::new(&toy::byte_vocab(), table(&f["byte_table"])).with_jitter(true), toy::byte_vocab(), lex);
    // (the fixture's side-lexicon prior and first-word prior)
    let knob = |k: &str, d: f64| f["knobs"][k].as_f64().unwrap_or(d);
    eng.mode = SearchMode::Fused(Box::new(FusedKnobs {
        gen_text_start: true,
        ctx_ppm: knob("abl_ctx_ppm", 0.0),
        start_prior: knob("abl_start_prior", 0.0),
        ..FusedKnobs::default()
    }));
    eng
}

const TOL: f64 = 0.01;

fn close(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() <= TOL,
        _ => a == b,
    }
}

/// Mismatches between two candidate lists (text, lead, scores).
fn cmp_list(what: &str, py: &Value, rs: &Value, out: &mut Vec<String>) {
    let (p, r) = (py.as_array().cloned().unwrap_or_default(), rs.as_array().cloned().unwrap_or_default());
    if p.len() != r.len() {
        out.push(format!("{what}: {} vs {} entries", p.len(), r.len()));
    }
    for (i, (a, b)) in p.iter().zip(&r).enumerate() {
        if a["text"] != b["text"] || a.get("lead") != b.get("lead") {
            out.push(format!("{what}[{i}]: {} vs {}", a["text"], b["text"]));
            continue;
        }
        for k in ["total", "lm", "spatial"] {
            if !close(&a[k], &b[k]) {
                out.push(format!("{what}[{i}] {} {k}: {} vs {}", a["text"], a[k], b[k]));
            }
        }
    }
}

fn compare(py: &Value, rs: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if py["language"] != rs["language"] {
        out.push(format!("language {} vs {}", py["language"], rs["language"]));
    }
    cmp_list("suggestions", &py["suggestions"], &rs["suggestions"], &mut out);
    cmp_list("candidates", &py["candidates"], &rs["candidates"], &mut out);
    let lit = |v: &Value| if v.is_null() { json!([]) } else { json!([v]) };
    cmp_list("literal", &lit(&py["literal"]), &lit(&rs["literal"]), &mut out);
    let (pa, ra) = (&py["autocorrect"], &rs["autocorrect"]);
    if pa["text"] != ra["text"] || !close(&pa["margin"], &ra["margin"]) {
        out.push(format!("autocorrect {pa} vs {ra}"));
    }
    // (a language switch adds the new language's boundary call to the keystroke's calls)
    let key = &py["work"]["key"];
    let calls: Vec<u64> =
        key["call_rows"].as_array().map_or(Vec::new(), |a| a.iter().filter_map(Value::as_u64).collect());
    let picked: u64 = if key["switch"] == json!(true) { calls.iter().skip(1).sum() } else { calls.iter().sum() };
    let got = rs["timing"]["fused"]["picked"].as_u64().unwrap_or(0);
    if py["work"].get("key").is_some() && picked != got {
        out.push(format!("lazy rows {picked} vs {got}"));
    }
    out
}

#[test]
fn fused_matches_the_python_study() {
    let f = load("fused");
    let mut eng = engine(&f);
    let (mut reqs, mut bad, mut sugg_bad, mut ac_bad, mut revisits, mut revisit_diff) = (0, 0, 0, 0, 0, 0);
    let mut report = Vec::new();
    // (grouped by language selection: the forms and token paths are built once per selection)
    let mut order: Vec<(usize, &Value)> = f["scenarios"].as_array().unwrap().iter().enumerate().collect();
    order.sort_by_key(|(_, sc)| {
        (sc["steps"][0]["request"]["languages"].to_string(), sc["steps"][0]["request"]["context"].to_string())
    });
    for (si, sc) in order {
        eng.forget_words();
        let mut langs: Vec<String> = Vec::new();
        let mut revisit = false;
        for st in sc["steps"].as_array().unwrap() {
            let req = parse_predict(&st["request"], &eng.params, None).unwrap();
            let rs = pred_json(&mut eng, &req);
            let py = &st["out"];
            let lang = py["language"].as_str().unwrap_or("").to_owned();
            if langs.last().is_some_and(|l| *l != lang) && langs.contains(&lang) {
                revisit = true;
            }
            langs.push(lang);
            let diffs = compare(py, &rs);
            if revisit {
                revisits += 1;
                revisit_diff += usize::from(!diffs.is_empty());
                continue;
            }
            reqs += 1;
            if !diffs.is_empty() {
                bad += 1;
                if diffs.iter().any(|d| d.starts_with("suggestions")) {
                    sugg_bad += 1;
                }
                if diffs.iter().any(|d| d.starts_with("autocorrect")) {
                    ac_bad += 1;
                }
                report.push(format!("[{si}] {} taps {}: {}", sc["word"], req.taps.len(), diffs.join("; ")));
            }
        }
    }
    for r in report.iter().take(40) {
        eprintln!("{r}");
    }
    eprintln!(
        "fused parity: {reqs} requests compared, {bad} differ ({sugg_bad} in suggestions, {ac_bad} in autocorrect); \
         {revisits} after a language revisit not compared ({revisit_diff} differ)"
    );
    assert!(reqs > 0);
    assert_eq!(bad, 0, "see the differences above");
}

fn ask(eng: &mut Engine<ToyLm>, context: &str, taps: &[Value], langs: &[&str], params: &Value) -> Value {
    let body = json!({"context": context, "taps": taps, "languages": langs, "params": params, "debug": true});
    let req = parse_predict(&body, &eng.params, None).unwrap();
    pred_json(eng, &req)
}

fn exact(word: &str) -> Vec<Value> {
    word.chars().map(|c| json!({"keys": [[c.to_string(), 0.0]], "src": "exact"})).collect()
}

/// A text start suggests lexicon words only (no words generated from the header's row), and
/// `fused_gen_text_start: 1` brings them back.
#[test]
fn text_start_suggests_lexicon_words_only() {
    let f = load("fused");
    let mut eng = engine(&f);
    eng.mode = SearchMode::Fused(Box::default());
    let lex = eng.lex.clone();
    for langs in [vec!["en"], vec!["ro"], vec!["de", "en"]] {
        eng.forget_words();
        let r = ask(&mut eng, "", &[], &langs, &json!({}));
        assert_eq!(r["timing"]["fused"]["extras"], json!(0), "{r}");
        for s in r["suggestions"].as_array().unwrap() {
            let t = s["text"].as_str().unwrap();
            assert!(lex.ppm(t, &langs) > 0.0, "{t} is in no selected lexicon: {r}");
        }
        eng.forget_words();
        let r = ask(&mut eng, "", &[], &langs, &json!({"fused_gen_text_start": 1}));
        assert!(r["timing"]["fused"]["extras"].as_u64().unwrap() > 0, "{r}");
    }
}

/// Work budgets: the word start is one call of at most `m` rows (after the context prefill),
/// a keystroke picks at most `k` (per language: `fused_k_<code>`) new nodes, and repeating a
/// request or going back (backspace) computes nothing new.
#[test]
fn work_stays_within_the_budgets() {
    let f = load("fused");
    let mut eng = engine(&f);
    eng.mode = SearchMode::Fused(Box::default());
    let ctx = "I would like a cup of ";
    let taps = exact("coffee");
    for (params, k) in
        [(json!({}), 2), (json!({"fused_k": 1}), 1), (json!({"fused_k_en": 3}), 3), (json!({"fused_k_fr": 3}), 2)]
    {
        eng.forget_words();
        let r = ask(&mut eng, ctx, &[], &["en"], &params);
        let fz = &r["timing"]["fused"];
        assert_eq!(fz["word_start"], json!(true));
        // (a context the snapshot cache does not know: two prefill calls, so that node prefills
        // can start from a proper prefix of it, then the boundary call)
        assert!(fz["start"]["rows"].as_u64().unwrap() <= 8 && fz["start"]["calls"].as_u64().unwrap() <= 3, "{fz}");
        for n in 1..=taps.len() {
            let r = ask(&mut eng, ctx, &taps[..n], &["en"], &params);
            let fz = &r["timing"]["fused"];
            assert_eq!(fz["k"], json!(k), "{fz}");
            assert!(fz["picked"].as_u64().unwrap() <= k, "{fz}");
            assert_eq!(fz["start"]["rows"], json!(0), "{fz}");
            // the same request again: nothing new
            let again = ask(&mut eng, ctx, &taps[..n], &["en"], &params);
            assert_eq!(
                again["timing"]["fused"]["picked"],
                json!(0),
                "{n} {params} {}\n{}",
                r["timing"],
                again["timing"]
            );
            assert_eq!(again["timing"]["work"]["rows"], json!(0));
            assert_eq!(again["suggestions"], r["suggestions"]);
        }
        // backspace: no model work, the columns are popped
        let r = ask(&mut eng, ctx, &taps[..3], &["en"], &params);
        assert_eq!(r["timing"]["work"]["rows"], json!(0), "{r}");
    }
}

/// A newer keystroke of the same word (`superseded`) stops the keystroke's rows and the space
/// rescoring but not the word start; another word (`cancel`) stops the word start too. The
/// work done before the stop is kept for the next request.
#[test]
fn cancel_levels() {
    let f = load("fused");
    let mut eng = engine(&f);
    eng.mode = SearchMode::Fused(Box::default());
    let ctx = "We should ";
    let taps = exact("meat");
    let body = |n: usize| json!({"context": ctx, "taps": taps[..n].to_vec(), "languages": ["en"]});
    let req = parse_predict(&body(0), &eng.params, None).unwrap();
    assert_eq!(eng.predict_with(&req, &|| true, &|| false), Err(lmk_search::EngineError::Cancelled));
    // superseded only: the word start completes, the keystroke is stopped
    let req = parse_predict(&body(2), &eng.params, None).unwrap();
    assert_eq!(eng.predict_with(&req, &|| false, &|| true), Err(lmk_search::EngineError::Cancelled));
    let r = pred_json(&mut eng, &req);
    assert_eq!(r["timing"]["fused"]["word_start"], json!(false), "the word start was kept: {r}");
    assert_eq!(r["timing"]["fused"]["start"]["rows"], json!(0), "{r}");
    // the same suggestions as an engine that was never interrupted
    let mut fresh = engine(&f);
    fresh.mode = SearchMode::Fused(Box::default());
    let want = pred_json(&mut fresh, &req);
    assert_eq!(r["suggestions"], want["suggestions"]);
    assert_eq!(r["autocorrect"], want["autocorrect"]);
}

/// The side lexicon: a word of the text that no selected lexicon has becomes a candidate (with
/// its count), it is scanned once per word start (appended text only), never per keystroke,
/// and an edit rescans the text.
#[test]
fn side_lexicon_is_incremental_and_suggests_text_words() {
    let f = load("fused");
    let mut eng = engine(&f);
    eng.mode = SearchMode::Fused(Box::default());
    let mut context = String::new();
    for (i, word) in "Ich habe die Zugtickets gekauft und die Zugtickets".split(' ').enumerate() {
        let taps = exact(word);
        for n in 0..=taps.len() {
            let r = ask(&mut eng, &context, &taps[..n], &["de"], &json!({}));
            if word == "Zugtickets" && i > 3 && n == 4 {
                let fz = &r["timing"]["fused"];
                assert_eq!(fz["side"], json!(1), "{fz}");
                let c: Vec<&str> = r["candidates"]
                    .as_array()
                    .map_or(Vec::new(), |a| a.iter().map(|c| c["text"].as_str().unwrap()).collect());
                let s: Vec<&str> =
                    r["suggestions"].as_array().unwrap().iter().map(|c| c["text"].as_str().unwrap()).collect();
                assert!(s.contains(&"Zugtickets") || c.contains(&"Zugtickets"), "{s:?} {c:?}");
            }
        }
        // one scan per word start (the first: the empty text), appended text only
        let side = eng.side_lexicon();
        assert_eq!((side.rebuilds, side.appends), (0, i + 1), "{word}");
        context.push_str(word);
        context.push(' ');
    }
    // an edit: the text is scanned again
    ask(&mut eng, "Ich habe die Tickets ", &[], &["de"], &json!({}));
    assert_eq!(eng.side_lexicon().rebuilds, 1);
    // off: no side words
    eng.forget_words();
    let r = ask(&mut eng, &context, &exact("Zug"), &["de"], &json!({"fused_ctx_ppm": 0}));
    assert_eq!(r["timing"]["fused"]["side"], json!(0));
}

/// The pruned trie DP (the default) answers exactly like the dense one (every node, every
/// column) on the fixture requests: suggestions, literal, autocorrect, the candidates and the
/// model work.
#[test]
fn pruning_changes_nothing() {
    let f = load("fused");
    let mut pruned = engine(&f);
    let mut dense = engine(&f);
    if let SearchMode::Fused(k) = &mut dense.mode {
        k.prune = false;
    }
    let (mut n, mut visited, mut all) = (0, 0u64, 0u64);
    // (every third scenario: the dense DP is slow, ~0.2 s per request)
    for sc in f["scenarios"].as_array().unwrap().iter().step_by(3) {
        pruned.forget_words();
        dense.forget_words();
        for st in sc["steps"].as_array().unwrap() {
            let req = parse_predict(&st["request"], &pruned.params, None).unwrap();
            let a = pred_json(&mut pruned, &req);
            let b = pred_json(&mut dense, &req);
            for key in ["suggestions", "literal", "autocorrect", "candidates", "language"] {
                assert_eq!(a[key], b[key], "{key}: {}", st["request"]);
            }
            assert_eq!(a["timing"]["work"], b["timing"]["work"], "{}", st["request"]);
            visited += a["timing"]["fused"]["scan"]["visited"].as_u64().unwrap_or(0);
            all += b["timing"]["fused"]["scan"]["visited"].as_u64().unwrap_or(0);
            n += 1;
        }
    }
    eprintln!("{n} requests identical; trie nodes visited: pruned {visited}, dense {all}");
    assert!(n > 100 && visited < all);
}

/// `explain` (request field): the reply explains its autocorrect decision (the literal and the
/// candidates with margins, required margins, rules and gates) without changing it; D > 1
/// rescores the best D suggestions exactly; the eligibility depth lets a candidate below the
/// strip correct (`autocorrect_depth`).
#[test]
fn explain_describes_the_decision_without_changing_it() {
    let f = load("fused");
    let mut eng = engine(&f);
    eng.mode = SearchMode::Fused(Box::default());
    let ctx = "We should ";
    for word in ["meat", "maet", "mest", "nice"] {
        for k in 2..=word.len() {
            let taps = exact(&word[..k]);
            let body =
                |explain: Value| json!({"context": ctx, "taps": taps, "languages": ["en"], "explain": explain, "n": 3});
            eng.forget_words();
            let req_plain = parse_predict(&body(json!(false)), &eng.params, None).unwrap();
            let plain = pred_json(&mut eng, &req_plain);
            assert!(plain.get("explain").is_none(), "{plain}");
            for x in [json!(true), json!(6)] {
                eng.forget_words();
                let req_ex = parse_predict(&body(x.clone()), &eng.params, None).unwrap();
                let r = pred_json(&mut eng, &req_ex);
                for key in ["suggestions", "literal", "autocorrect"] {
                    assert_eq!(r[key], plain[key], "{key} {x}: {r}");
                }
                let ex = &r["explain"];
                assert_eq!(ex["skip"], Value::Null, "{r}");
                assert_eq!(ex["literal"]["text"], plain["literal"]["text"]);
                let cands = ex["cands"].as_array().unwrap();
                assert!(!cands.is_empty() && cands.len() <= if x == json!(6) { 6 } else { 3 }, "{r}");
                // the decision: the eligible candidate with the largest surplus, if >= 0
                let best = cands
                    .iter()
                    .filter(|c| c["gate"].is_null())
                    .map(|c| (c["margin"].as_f64().unwrap() - c["need"].as_f64().unwrap(), c["text"].clone()))
                    .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let shown_best = cands
                    .iter()
                    .filter(|c| c["gate"].is_null() && c["shown"] == json!(true))
                    .map(|c| (c["margin"].as_f64().unwrap() - c["need"].as_f64().unwrap(), c["text"].clone()))
                    .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let want = shown_best.filter(|b| b.0 >= 0.0).map(|b| b.1);
                assert_eq!(r["autocorrect"]["text"].as_str().map(Value::from), want, "{r}");
                let _ = best;
                if x == json!(6) {
                    assert!(cands.iter().all(|c| c["exact"] == json!(true) || c["gate"] == json!("literal")), "{r}");
                }
            }
        }
    }
    // one tap: no decision, said so
    eng.forget_words();
    let body = json!({"context": ctx, "taps": exact("m"), "languages": ["en"], "explain": true});
    let req = parse_predict(&body, &eng.params, None).unwrap();
    let r = pred_json(&mut eng, &req);
    assert_eq!(r["explain"]["skip"], json!("taps"), "{r}");
    // bad values
    for bad in [json!(21), json!("yes"), json!(-1)] {
        let body = json!({"context": ctx, "taps": [], "explain": bad});
        assert!(parse_predict(&body, &eng.params, None).is_err());
    }
}

/// Wrapper around `ToyLm` that masks a set of token ids to `-inf` and optionally exposes an
/// `OTHER`-bucket log-probability (modeling a remapped tiny student vs a full-vocab model).
struct MaskedOtherLm {
    inner: ToyLm,
    masked: std::collections::HashSet<u32>,
    other_lp: f32,
    buf: Vec<f32>,
}

#[derive(Clone)]
struct MaskedSnap {
    inner: <ToyLm as lmk_search::LanguageModel>::Snapshot,
    lp: Vec<f32>,
}

impl MaskedOtherLm {
    fn mask_row(&self, src: &[f32]) -> Vec<f32> {
        let mut out = src.to_vec();
        for &id in &self.masked {
            if let Some(slot) = out.get_mut(id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        out
    }
}

impl lmk_search::LanguageModel for MaskedOtherLm {
    type Snapshot = MaskedSnap;

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn prefill(&mut self, tokens: &[u32], base: Option<&MaskedSnap>) -> MaskedSnap {
        let inner = self.inner.prefill(tokens, base.map(|b| &b.inner));
        let lp = self.mask_row(self.inner.snapshot_logprobs(&inner));
        MaskedSnap { inner, lp }
    }

    fn snapshot_logprobs<'a>(&'a self, s: &'a MaskedSnap) -> &'a [f32] {
        &s.lp
    }

    fn snapshot_other_logp(&self, _s: &MaskedSnap) -> f32 {
        self.other_lp
    }

    fn begin(&mut self, s: &MaskedSnap) {
        self.inner.begin(&s.inner);
    }

    fn step(&mut self, parents: &[usize], tokens: &[u32]) -> &[f32] {
        let v = self.inner.vocab_size();
        let rows = self.inner.step(parents, tokens).to_vec();
        self.buf = rows;
        for chunk in self.buf.chunks_exact_mut(v) {
            for &id in &self.masked {
                if let Some(slot) = chunk.get_mut(id as usize) {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
        &self.buf
    }

    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    fn set_kept(&mut self, kept: Option<&[u32]>) {
        self.inner.set_kept(kept);
    }
}

/// Bayes-exact OTHER-bucket unigram-split in `fused.rs`:
/// - full-vocab models (`other_logp == -inf`) are 100% unchanged;
/// - remapped models (`other_logp` finite) give unmapped-first-token lexicon words calibrated
///   finite LM scores (never `-inf` or OOV floor), preserve them across `space_exact`, and keep
///   mapped-prefix / unmapped-continuation forms finite across `reveal`.
#[test]
fn other_bucket_unigram_split_and_full_vocab_invariance() {
    let f = load("fused");
    let make_lex = || {
        let mut lex = Lexicons::load(&root().join("../../../shared"), true).unwrap();
        lex.header_format = String::new();
        lex
    };
    let vocab = toy::byte_vocab();

    // 1. Full-vocab invariance: wrapping with no masked ids and other_lp = -inf matches ToyLm identically.
    let base_lm = ToyLm::new(&vocab, table(&f["byte_table"])).with_jitter(true);
    let mut plain = Engine::new(base_lm, toy::byte_vocab(), make_lex());
    plain.mode = SearchMode::Fused(Box::default());
    let wrapped_full = MaskedOtherLm {
        inner: ToyLm::new(&vocab, table(&f["byte_table"])).with_jitter(true),
        masked: std::collections::HashSet::new(),
        other_lp: f32::NEG_INFINITY,
        buf: Vec::new(),
    };
    let mut eng_full = Engine::new(wrapped_full, toy::byte_vocab(), make_lex());
    eng_full.mode = SearchMode::Fused(Box::default());
    let req = parse_predict(
        &json!({"context": "We sailed into the ", "taps": exact("fjord"), "languages": ["en"], "explain": true}),
        &plain.params,
        None,
    )
    .unwrap();
    let r_plain = pred_json(&mut plain, &req);
    let r_full = pred_json(&mut eng_full, &req);
    for key in ["suggestions", "literal", "autocorrect", "explain"] {
        assert_eq!(r_plain[key], r_full[key], "full-vocab invariance broken on {key}");
    }

    // 2. Mask 'f'/'F' (unmapped first byte of "fjord"/"Fjord") and 'r' (unmapped continuation inside "charger" / "forest").
    // Masking both cases prevents uniform byte-level ToyLm from giving unmasked "Fjord" an
    // artificial 1/256 continuation on 'j' that outranks OTHER-bucket "fjord" via case-dedup.
    // With other_lp = -inf (no OTHER bucket), "fjord" falls back to OOV floor (lit_oov = true).
    let tok_f = vocab.encode("f")[0];
    let tok_cap_f = vocab.encode("F")[0];
    let tok_r = vocab.encode("r")[0];
    let masked: std::collections::HashSet<u32> = [tok_f, tok_cap_f, tok_r].into_iter().collect();

    let mut no_other = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, table(&f["byte_table"])).with_jitter(true),
            masked: masked.clone(),
            other_lp: f32::NEG_INFINITY,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        make_lex(),
    );
    no_other.mode = SearchMode::Fused(Box::default());
    let r_no_other = pred_json(&mut no_other, &req);
    assert_eq!(r_no_other["timing"]["fused"]["lit_oov"], json!(true), "{r_no_other}");

    // With finite other_lp = -2.0 (remapped tiny student):
    // - "fjord" gets a finite OTHER-bucket lexicon LM (lit_oov = false) instead of the OOV floor
    // - "fjord" is NOT broken by autocorrect
    // - "fjrd" rescues to "fjord" (unmapped-first-token candidate survives init_lm & space_exact!)
    let mut with_other = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, table(&f["byte_table"])).with_jitter(true),
            masked,
            other_lp: -2.0,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        make_lex(),
    );
    with_other.mode = SearchMode::Fused(Box::default());
    let r_fjord = pred_json(&mut with_other, &req);
    assert_eq!(r_fjord["timing"]["fused"]["lit_oov"], json!(false), "{r_fjord}");
    let fjord_lm = r_fjord["literal"]["lm"].as_f64().unwrap();
    let oov_lm = r_no_other["literal"]["lm"].as_f64().unwrap();
    assert!(
        fjord_lm.is_finite() && fjord_lm > oov_lm + 5.0,
        "expected OTHER-bucket LM ({fjord_lm}) >> OOV floor ({oov_lm})"
    );
    assert!(r_fjord["autocorrect"].is_null(), "fjord must not be broken: {r_fjord}");
    assert_eq!(r_fjord["explain"]["literal"]["exact"], json!(false), "{r_fjord}");

    // Typo of an unmapped-first-token lexicon word ("fjrod" -> "fjord") gets proposed and survives space_exact
    let req_typo = parse_predict(
        &json!({"context": "We sailed into the ", "taps": exact("fjrod"), "languages": ["en"], "explain": true}),
        &with_other.params,
        None,
    )
    .unwrap();
    let r_typo = pred_json(&mut with_other, &req_typo);
    let suggs: Vec<&str> =
        r_typo["suggestions"].as_array().unwrap().iter().filter_map(|s| s["text"].as_str()).collect();
    assert!(suggs.contains(&"fjord"), "expected 'fjord' in suggestions for 'fjrod', got {suggs:?}");
    let fjord_ex = r_typo["explain"]["cands"].as_array().unwrap().iter().find(|c| c["text"] == "fjord").unwrap();
    assert_eq!(fjord_ex["exact"], json!(false), "unmapped candidate keeps OTHER-bucket estimate: {fjord_ex}");
    assert!(fjord_ex["lm"].as_f64().unwrap().is_finite(), "{fjord_ex}");

    // Mapped-first-token word with an unmapped continuation token ('r' inside "charger"):
    // typing "chsrger" still finds "charger" with a finite parent-split LM across reveal + space_exact.
    let req_ch = parse_predict(
        &json!({"context": "I left my ", "taps": exact("chsrger"), "languages": ["en"], "explain": true}),
        &with_other.params,
        None,
    )
    .unwrap();
    let r_ch = pred_json(&mut with_other, &req_ch);
    let ch_suggs: Vec<&str> =
        r_ch["suggestions"].as_array().unwrap().iter().filter_map(|s| s["text"].as_str()).collect();
    assert!(ch_suggs.contains(&"charger"), "expected 'charger' in suggestions for 'chsrger', got {ch_suggs:?}");
}

fn tiny_two_lang_lex() -> Lexicons {
    use lmk_core::lexicon::Language;
    let langs = vec![
        Language {
            code: "en".into(),
            name: "English".into(),
            native: "English".into(),
            short: "EN".into(),
            has_lexicon: true,
            prompt: "English text:\n".into(),
        },
        Language {
            code: "ro".into(),
            name: "Romanian".into(),
            native: "Română".into(),
            short: "RO".into(),
            has_lexicon: true,
            prompt: "Text în română:\n".into(),
        },
    ];
    let mut lex = Lexicons::new(langs, vec!["en".into()]);
    lex.add("en", [("hello", 10_000), ("world", 9_000), ("into", 8_000), ("in", 7_000), ("to", 7_000), ("fox", 6_000)]);
    lex.add("ro", [("sarmale", 10_000), ("salut", 9_000), ("buna", 8_000)]);
    lex
}

#[test]
fn b7_remove_lexicon_drops_cached_forms_immediately() {
    let lex = tiny_two_lang_lex();
    let vocab = toy::byte_vocab();
    let lm = ToyLm::new(&vocab, std::collections::HashMap::default());
    let mut eng = Engine::new(lm, vocab, lex);
    eng.mode = SearchMode::Fused(Box::default());

    let req =
        parse_predict(&json!({"context": "", "taps": exact("sarmale"), "languages": ["en", "ro"]}), &eng.params, None)
            .unwrap();
    let r1 = pred_json(&mut eng, &req);
    let s1: Vec<&str> = r1["suggestions"].as_array().unwrap().iter().filter_map(|s| s["text"].as_str()).collect();
    assert!(s1.contains(&"sarmale"), "expected ro form before removal: {s1:?}");

    // Removing secondary lexicon "ro" must immediately drop stale cached forms.
    assert!(eng.remove_lexicon("ro"));
    assert!(!eng.remove_lexicon("ro"));

    let r2 = pred_json(&mut eng, &req);
    let s2: Vec<&str> = r2["suggestions"].as_array().unwrap().iter().filter_map(|s| s["text"].as_str()).collect();
    assert!(!s2.contains(&"sarmale"), "removed ro form must not reappear: {s2:?}");
}

#[test]
fn m2_rank_and_fused_merge_honor_explicit_language_override() {
    let lex = tiny_two_lang_lex();
    let vocab = toy::byte_vocab();
    let lm = ToyLm::new(&vocab, std::collections::HashMap::default());
    let mut eng = Engine::new(lm, vocab, lex);
    eng.mode = SearchMode::Fused(Box::default());

    // Stateless lex.detect on "hello world " + "fox" would pick "en", but explicit "language": "ro" must win.
    let rank_req = parse_rank(
        &json!({"context": "hello world ", "words": ["fox", "salut"], "languages": ["en", "ro"], "language": "ro"}),
        None,
    )
    .unwrap();
    assert_eq!(rank_req.language.as_deref(), Some("ro"));
    let r = rank_json(&mut eng, &rank_req);
    assert_eq!(r["language"], json!("ro"), "Engine::rank must honor req.language: {r}");

    // For fused_merge: prepare a previous word under explicit language "ro" on English context,
    // then run a merge request with explicit language "ro". If fused_merge ignored req.language
    // and called stateless lex.detect ("en"), it would miss the cached "ro" word state and fail
    // to produce a merge (or create a separate "en" word state).
    let kn = FusedKnobs { merge: true, merge_margin: -50.0, merge_slack: 50.0, ..Default::default() };
    eng.mode = SearchMode::Fused(Box::new(kn));
    // Prime the previous word state under language = "ro"
    let prev_req = parse_predict(
        &json!({"context": "hello ", "taps": exact("in"), "languages": ["en", "ro"], "language": "ro"}),
        &eng.params,
        None,
    )
    .unwrap();
    let _ = pred_json(&mut eng, &prev_req);
    // Now send merge request with explicit language = "ro"
    let merge_req = parse_predict(
        &json!({
            "context": "hello in ",
            "taps": exact("o"),
            "languages": ["en", "ro"],
            "language": "ro",
            "merge": {
                "context": "hello ",
                "taps": exact("in"),
                "press": {"keys": [["t", -0.1]], "src": "touch", "space": -0.5}
            }
        }),
        &eng.params,
        None,
    )
    .unwrap();
    let mr = pred_json(&mut eng, &merge_req);
    assert_eq!(mr["language"], json!("ro"), "{mr}");
    // Because key0 matched the cached "ro" word state, merge evaluated and produced "into" without a fresh word start.
    assert_eq!(mr["merge"]["text"], json!("into"), "fused_merge must honor req.language: {mr}");
}

#[test]
fn m6_other_bucket_in_reveal_fused_merge_and_fused_split() {
    use lmk_core::lexicon::Language;
    let langs = vec![Language {
        code: "en".into(),
        name: "English".into(),
        native: "English".into(),
        short: "EN".into(),
        has_lexicon: true,
        prompt: String::new(),
    }];
    let mut lex = Lexicons::new(langs, vec!["en".into()]);
    lex.header_format = String::new();
    lex.add("en", [("ca", 10_000), ("ch", 9_000), ("into", 15_000), ("in", 8_000), ("to", 8_000), ("fjord", 12_000)]);

    // 1. reveal() uses NodeRow.other_logp for unmapped continuations after a mapped prefix.
    // Mask 'h' so "ch" has mapped first byte 'c' and unmapped continuation byte 'h'.
    let vocab = toy::byte_vocab();
    let tok_h = vocab.encode("h")[0];
    let run_reveal = |other_lp: f32| -> f64 {
        let mut eng = Engine::new(
            MaskedOtherLm {
                inner: ToyLm::new(&vocab, std::collections::HashMap::default()),
                masked: [tok_h].into_iter().collect(),
                other_lp,
                buf: Vec::new(),
            },
            toy::byte_vocab(),
            lex.clone(),
        );
        let kn = FusedKnobs { m: 8, space: false, ..Default::default() };
        eng.mode = SearchMode::Fused(Box::new(kn));
        let req = parse_predict(&json!({"context": "", "taps": exact("ch"), "languages": ["en"]}), &eng.params, None)
            .unwrap();
        let r = pred_json(&mut eng, &req);
        r["literal"]["lm"].as_f64().unwrap()
    };
    let lm_high_other = run_reveal(-1.0);
    let lm_low_other = run_reveal(-9.0);
    assert!(
        (lm_high_other - lm_low_other - 8.0).abs() < 0.25,
        "reveal() must price unmapped continuations with NodeRow.other_logp: high={lm_high_other}, low={lm_low_other}"
    );

    // 2. fused_merge() prices unmapped tokens via OTHER bucket instead of dropping as -inf.
    let tok_t = vocab.encode("t")[0];
    let mut merge_eng = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, std::collections::HashMap::default()),
            masked: [tok_t].into_iter().collect(),
            other_lp: -1.5,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        lex.clone(),
    );
    let kn_m = FusedKnobs { merge: true, merge_margin: -50.0, merge_slack: 50.0, ..Default::default() };
    merge_eng.mode = SearchMode::Fused(Box::new(kn_m));
    let prev_req =
        parse_predict(&json!({"context": "", "taps": exact("in"), "languages": ["en"]}), &merge_eng.params, None)
            .unwrap();
    let _ = pred_json(&mut merge_eng, &prev_req);
    let m_req = parse_predict(
        &json!({
            "context": "in ",
            "taps": exact("o"),
            "languages": ["en"],
            "merge": {
                "context": "",
                "taps": exact("in"),
                "press": {"keys": [["t", -0.1]], "src": "touch", "space": -0.5}
            }
        }),
        &merge_eng.params,
        None,
    )
    .unwrap();
    let mr = pred_json(&mut merge_eng, &m_req);
    assert_eq!(mr["merge"]["text"], json!("into"), "fused_merge must rescue unmapped tokens via OTHER bucket: {mr}");

    // 3. fused_split() prices unmapped tokens in split hypotheses ("in fjord") via OTHER bucket instead of dropping as -inf.
    let tok_f = vocab.encode("f")[0];
    let mut split_eng = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, std::collections::HashMap::default()),
            masked: [tok_f].into_iter().collect(),
            other_lp: -1.5,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        lex,
    );
    let kn_s = FusedKnobs { split: true, split_margin: -50.0, split_slack: 50.0, ..Default::default() };
    split_eng.mode = SearchMode::Fused(Box::new(kn_s));
    let s_req =
        parse_predict(&json!({"context": "", "taps": exact("infjord"), "languages": ["en"]}), &split_eng.params, None)
            .unwrap();
    let sr = pred_json(&mut split_eng, &s_req);
    assert_eq!(
        sr["autocorrect"]["text"],
        json!("in fjord"),
        "fused_split must price unmapped split hypotheses via OTHER bucket: {sr}"
    );
}

#[test]
fn m18_other_bucket_does_not_inflate_rare_continuations_or_foreign_stopwords() {
    use lmk_core::lexicon::Language;

    // (a) Word::reveal: rare unmapped continuation under a frequent prefix ("the" vs "theodore")
    //     must NEVER outscore "the" via row.other_logp!
    let langs_en = vec![Language {
        code: "en".into(),
        name: "English".into(),
        native: "English".into(),
        short: "EN".into(),
        has_lexicon: true,
        prompt: String::new(),
    }];
    let mut lex_a = Lexicons::new(langs_en.clone(), vec!["en".into()]);
    lex_a.header_format = String::new();
    lex_a.add("en", [("the", 50_000), ("their", 5_000), ("theodore", 2), ("little", 2_000), ("little-known", 1)]);

    let vocab = toy::byte_vocab();
    // Construct a table where "t" -> "h" -> "e" is strong, "the" -> " " (boundary) is strong,
    // and mask 'o' (so "theodore" hits an unmapped continuation under "the") and '-' (so
    // "little-known" hits an unmapped continuation under "little").
    let mut tbl = toy::Table::new();
    tbl.insert(b"".to_vec(), vec![(b"t".to_vec(), 0.75), (b"l".to_vec(), 0.25)]);
    tbl.insert(b"t".to_vec(), vec![(b"h".to_vec(), 0.99)]);
    tbl.insert(b"th".to_vec(), vec![(b"e".to_vec(), 0.99)]);
    tbl.insert(b"the".to_vec(), vec![(b" ".to_vec(), 0.70), (b"i".to_vec(), 0.20)]);
    let tok_o = vocab.encode("o")[0];
    let tok_dash = vocab.encode("-")[0];
    let mut eng_a = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, tbl),
            masked: [tok_o, tok_dash].into_iter().collect(),
            // Large OTHER bucket mass (simulating ~135k unmapped tokens on a tiny model).
            other_lp: -0.4,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        lex_a,
    );
    eng_a.mode = SearchMode::Fused(Box::new(FusedKnobs { m: 8, ..Default::default() }));
    let req_nw =
        parse_predict(&json!({"context": "", "taps": [], "languages": ["en"], "explain": true}), &eng_a.params, None)
            .unwrap();
    let r_nw = pred_json(&mut eng_a, &req_nw);
    let nw_suggs: Vec<&str> =
        r_nw["suggestions"].as_array().unwrap().iter().filter_map(|s| s["text"].as_str()).collect();
    assert_eq!(nw_suggs.first().copied(), Some("the"), "expected 'the' to beat 'theodore', got {nw_suggs:?}: {r_nw}");
    assert!(
        !nw_suggs.iter().take(3).any(|&w| w == "theodore" || w == "little-known"),
        "rare unmapped continuations must not pollute top-3: {nw_suggs:?}"
    );
    // Also verify when typing "the", "the" strictly beats "theodore".
    let req_the =
        parse_predict(&json!({"context": "", "taps": exact("the"), "languages": ["en"]}), &eng_a.params, None).unwrap();
    let r_the = pred_json(&mut eng_a, &req_the);
    let the_suggs: Vec<&str> =
        r_the["suggestions"].as_array().unwrap().iter().filter_map(|s| s["text"].as_str()).collect();
    assert_eq!(the_suggs.first().copied(), Some("the"), "expected 'the' first when typing 'the', got {the_suggs:?}");

    // (b) Root Word::init_lm preserves Bayes-exact `g_other` normalisation: adding high-frequency
    //     mapped words must NOT double-penalise valid unmapped root words ("charger", "router")
    //     that share `self.other_logp`.
    let mut lex_b = Lexicons::new(langs_en, vec!["en".into()]);
    lex_b.header_format = String::new();
    lex_b.add(
        "en",
        [
            ("the", 500_000),
            ("to", 300_000),
            ("and", 280_000),
            ("for", 150_000),
            ("in", 220_000),
            ("charger", 600),
            ("charge", 4_000),
            ("router", 500),
            ("route", 3_000),
        ],
    );
    let mut tbl_b = toy::Table::new();
    tbl_b.insert(
        b"".to_vec(),
        vec![(b"t".to_vec(), 0.40), (b"a".to_vec(), 0.25), (b"i".to_vec(), 0.15), (b"f".to_vec(), 0.10)],
    );
    tbl_b.insert(b"t".to_vec(), vec![(b"h".to_vec(), 0.55), (b"o".to_vec(), 0.40)]);
    tbl_b.insert(b"th".to_vec(), vec![(b"e".to_vec(), 0.95)]);
    tbl_b.insert(b"the".to_vec(), vec![(b" ".to_vec(), 0.95)]);
    tbl_b.insert(b"to".to_vec(), vec![(b" ".to_vec(), 0.95)]);
    tbl_b.insert(b"a".to_vec(), vec![(b"n".to_vec(), 0.95)]);
    tbl_b.insert(b"an".to_vec(), vec![(b"d".to_vec(), 0.95)]);
    tbl_b.insert(b"and".to_vec(), vec![(b" ".to_vec(), 0.95)]);

    // Mask 'c' and 'r' so "charger"/"charge"/"router"/"route" are unmapped root words sharing
    // `other_lp = -2.3` (~10% unmapped mass). With Bayes-exact `g_other`, the sum of unmapped
    // root probabilities equals `exp(other_lp)` (~0.10) instead of being shrunk by `g_other/g_all`
    // (~100x too small!).
    let tok_c = vocab.encode("c")[0];
    let tok_r = vocab.encode("r")[0];
    let mut eng_b = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, tbl_b),
            masked: [tok_c, tok_r].into_iter().collect(),
            other_lp: -2.3,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        lex_b,
    );
    eng_b.mode = SearchMode::Fused(Box::new(FusedKnobs { m: 8, ..Default::default() }));
    let req_ch =
        parse_predict(&json!({"context": "", "taps": exact("charger"), "languages": ["en"]}), &eng_b.params, None)
            .unwrap();
    let r_ch = pred_json(&mut eng_b, &req_ch);
    let ch_top = &r_ch["suggestions"].as_array().unwrap()[0];
    assert_eq!(ch_top["text"].as_str(), Some("charger"));
    let ch_lm = ch_top["lm"].as_f64().unwrap();
    // Under Bayes-exact `g_other`, charger's share of `other_lp = -2.3` is roughly 600/(600+4000+500+3000)
    // => lm ≈ -4.9; under the buggy `g_all_root` normaliser it would drop below -9.5!
    assert!(
        ch_lm > -6.5,
        "Bayes-exact g_other must not double-penalise unmapped root words ('charger' lm={ch_lm}): {r_ch}"
    );
}

#[test]
fn m19_rank_other_bucket_fallback_and_full_vocab_invariance() {
    use lmk_core::lexicon::Language;
    use lmk_core::predict::round3;

    let langs = vec![
        Language {
            code: "en".into(),
            name: "English".into(),
            native: "English".into(),
            short: "EN".into(),
            has_lexicon: true,
            prompt: String::new(),
        },
        Language {
            code: "ro".into(),
            name: "Romanian".into(),
            native: "Română".into(),
            short: "RO".into(),
            has_lexicon: true,
            prompt: String::new(),
        },
        Language {
            code: "fr".into(),
            name: "French".into(),
            native: "Français".into(),
            short: "FR".into(),
            has_lexicon: true,
            prompt: String::new(),
        },
    ];
    let mut lex = Lexicons::new(langs, vec!["en".into()]);
    lex.header_format = String::new();
    lex.add("en", [("the", 50_000), ("running", 10_000), ("s", 10_000), ("charger", 500), ("rareword", 10)]);
    lex.add("ro", [("dacă", 20_000), ("mâine", 8_000)]);
    lex.add("fr", [("homme", 15_000), ("après-midi", 4_000)]);

    let en_total = 70_510.0_f64;
    let ro_total = 28_000.0_f64;
    let fr_total = 19_000.0_f64;

    let vocab = toy::byte_vocab();
    let mut tbl = toy::Table::new();
    tbl.insert(b"".to_vec(), vec![(b"t".to_vec(), 0.50), (b"c".to_vec(), 0.20)]);
    tbl.insert(b"t".to_vec(), vec![(b"h".to_vec(), 0.90)]);
    tbl.insert(b"th".to_vec(), vec![(b"e".to_vec(), 0.90)]);
    tbl.insert(b"the".to_vec(), vec![(b" ".to_vec(), 0.90)]);
    tbl.insert(b"c".to_vec(), vec![(b"h".to_vec(), 0.80)]);
    tbl.insert(b"ch".to_vec(), vec![(b"a".to_vec(), 0.80)]);

    // Mask 'r', 'R', 'd', 'D', 'w', 'W', 'l', 'z':
    // - "the" stays fully mapped
    // - "charger" has mapped prefix "cha" + unmapped continuation 'r'
    // - "Running", "dacă", "Don't", "Who’s", "l'homme", "l’après-midi", "rareword", "zzzz" hit unmapped tokens
    let masked: std::collections::HashSet<u32> =
        (*b"rRdDwWlz").into_iter().map(|b| vocab.encode(std::str::from_utf8(&[b]).unwrap())[0]).collect();

    let too_long = "zzzzzzzzzzzzzzzzzzzzzzzzz"; // 25 bytes > default max_gen (24)
    let words = vec!["the", "Running", "charger", "dacă", "Don't", "Who’s", "rareword", "zzzz", "charger", too_long];
    let req_en_ro = parse_rank(&json!({"context": "", "words": words, "languages": ["en", "ro"]}), None).unwrap();

    // (a) Full-vocab invariance (`other_lp == -inf`): unmapped/zero-prob words still return -1e9.
    let mut eng_full = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, tbl.clone()),
            masked: masked.clone(),
            other_lp: f32::NEG_INFINITY,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        lex.clone(),
    );
    let r_full = rank_json(&mut eng_full, &req_en_ro);
    let s_full: Vec<f64> = r_full["scores"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert!(s_full[0] > -10.0, "mapped word 'the' must keep finite score: {s_full:?}");
    for (i, &w) in words.iter().enumerate().skip(1) {
        assert_eq!(s_full[i], -1e9, "full-vocab invariance: unmapped '{w}' must remain -1e9, got {}", s_full[i]);
    }

    // (b) Remapped model (`other_lp == -2.0`): mapped words keep exact score_trie scores, unmapped
    //     words added to the trie get `other_lp + ln(p)`, and words exceeding max_gen stay -1e9.
    let other_lp = -2.0_f64;
    let mut eng_other = Engine::new(
        MaskedOtherLm {
            inner: ToyLm::new(&vocab, tbl.clone()),
            masked: masked.clone(),
            other_lp: -2.0_f32,
            buf: Vec::new(),
        },
        toy::byte_vocab(),
        lex.clone(),
    );
    let r_other = rank_json(&mut eng_other, &req_en_ro);
    let s_other: Vec<f64> = r_other["scores"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();

    // Mapped word keeps exact score_trie score
    assert_eq!(s_other[0], s_full[0], "mapped word 'the' must keep exact score_trie score");

    // Exact expected OTHER-bucket fallback values
    let exp_running = round3(other_lp + (10_000.0 / en_total).ln());
    let exp_charger = round3(other_lp + (500.0 / en_total).ln());
    let exp_daca = round3(other_lp + (20_000.0 / ro_total).ln());
    let exp_dont = round3(other_lp + 4e-3_f64.ln());
    let exp_whos = round3(other_lp + 8e-5_f64.ln());
    let exp_rare = round3(other_lp + (10.0 / en_total).ln());
    let exp_oov = round3(other_lp + 0.05e-6_f64.ln());

    assert_eq!(s_other[1], exp_running, "Running: {s_other:?}");
    assert_eq!(s_other[2], exp_charger, "charger: {s_other:?}");
    assert_eq!(s_other[3], exp_daca, "dacă: {s_other:?}");
    assert_eq!(s_other[4], exp_dont, "Don't: {s_other:?}");
    assert_eq!(s_other[5], exp_whos, "Who’s: {s_other:?}");
    assert_eq!(s_other[6], exp_rare, "rareword: {s_other:?}");
    assert_eq!(s_other[7], exp_oov, "zzzz (OOV): {s_other:?}");
    assert_eq!(s_other[8], exp_charger, "duplicate 'charger' must match: {s_other:?}");
    assert_eq!(s_other[9], -1e9, "word exceeding max_gen must stay -1e9: {s_other:?}");

    // Strict ordering: frequent > moderate > rare > OOV >> -1e9
    assert!(s_other[3] > s_other[1] && s_other[1] > s_other[2] && s_other[2] > s_other[6] && s_other[6] > s_other[7]);
    assert!(s_other[7] > -1e9);

    // Elision & hyphen suffix fallback on French
    let req_fr = parse_rank(
        &json!({"context": "", "words": ["l'homme", "l’après-midi", "zzzz"], "languages": ["en", "fr"]}),
        None,
    )
    .unwrap();
    let r_fr = rank_json(&mut eng_other, &req_fr);
    let s_fr: Vec<f64> = r_fr["scores"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert_eq!(s_fr[0], round3(other_lp + (15_000.0 / fr_total * 0.15).ln()), "l'homme: {s_fr:?}");
    assert_eq!(s_fr[1], round3(other_lp + (4_000.0 / fr_total * 0.15).ln()), "l’après-midi: {s_fr:?}");
    assert_eq!(s_fr[2], exp_oov, "OOV in en/fr: {s_fr:?}");
    assert!(s_fr[0] > s_fr[1] && s_fr[1] > s_fr[2]);
}

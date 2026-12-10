//! Behavioural tests on the toy LM: the server's `test_search.py` / `test_emoji.py` assertions
//! ported to Rust, plus `rank` and trie scoring against brute force.

use std::collections::HashMap;
use std::path::PathBuf;

use lmk_core::Lexicons;
use lmk_search::emoji::EmojiData;
use lmk_search::rank::spelling;
use lmk_search::rows::ModelDecoder;
use lmk_search::toy::{self, Table, ToyLm};
use lmk_search::trie::{EndMode, TokenTrie, score_trie};
use lmk_search::util::logsumexp_f32;
use lmk_search::wire::{
    emoji_reply_to_json, parse_emoji, parse_predict, parse_rank, predict_reply_to_json, rank_reply_to_json,
};
use lmk_search::{Engine, EngineError, LanguageModel};
use serde_json::{Value, json};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn lexicons() -> Lexicons {
    let mut lex = Lexicons::load(&root().join("../../../shared"), false).unwrap();
    lex.header_format = String::new();
    lex
}

type Rows<'a> = &'a [(&'a [u8], &'a [(&'a [u8], f64)])];

fn tab(entries: Rows<'_>) -> Table {
    entries.iter().map(|(k, v)| (k.to_vec(), v.iter().map(|(t, p)| (t.to_vec(), *p)).collect())).collect()
}

/// `test_search.TABLE`.
fn search_table() -> Table {
    let e = "é".as_bytes();
    let mut t = tab(&[
        (
            b"a cup of",
            &[(b" tea", 0.45), (b" te", 0.05), (b" coffee", 0.3), (b"tea", 0.15), (b" the", 0.048), (b" Tea", 0.001)],
        ),
        (b"a cup of tea", &[(b" ", 0.6), (b".", 0.299), (b"s", 0.1)]),
        (b"a cup of te", &[(b"a", 0.9), (b"z", 0.099)]),
        (b"a cup of tez", &[(b".", 0.999)]),
        (b"a cup of teas", &[(b" ", 0.999)]),
        (b"a cup of coffee", &[(b".", 0.999)]),
        (b"a cup of the", &[(b" ", 0.999)]),
        (b"Hello", &[(b",", 0.5), (b" world", 0.3), (b"!", 0.199)]),
        (b"Hello,", &[(b" world", 0.7), (b" I", 0.2), (b"  ", 0.099)]),
        (b"Hello, world", &[(b"!", 0.999)]),
        (b"Hello, I", &[(b" ", 0.999)]),
        (b"I", &[(b" caf", 0.6), (b" coffee", 0.399)]),
        (b"I caf", &[(&e[..1], 0.7), (b"e", 0.299)]),
        (b"I cafe", &[(b" ", 0.999)]),
    ]);
    let mut k = b"I caf".to_vec();
    k.push(e[0]);
    t.insert(k, vec![(e[1..].to_vec(), 0.999)]);
    t.insert("I café".as_bytes().to_vec(), vec![(b" ".to_vec(), 0.999)]);
    let s = |x: &str| x.as_bytes().to_vec();
    t.insert(s("我"), vec![(s("很"), 0.9)]);
    t.insert(s("我很"), vec![(s("好"), 0.5), (s("高兴"), 0.3), (s("高"), 0.1), (s("。"), 0.099)]);
    t.insert(s("我很高"), vec![(s("兴"), 0.9)]);
    t.insert(s("我很好"), vec![(s("。"), 0.999)]);
    t.insert(s("我很高兴"), vec![(s("。"), 0.999)]);
    t
}

fn engine(table: Table) -> Engine<ToyLm> {
    Engine::new(ToyLm::new(&toy::word_vocab(), table), toy::word_vocab(), lexicons())
}

fn exact(word: &str) -> Value {
    Value::Array(word.chars().map(|c| json!({"keys": [[c.to_string(), 0.0]], "src": "exact"})).collect())
}

fn predict(eng: &mut Engine<ToyLm>, body: &Value) -> Value {
    let req = parse_predict(body, &eng.params, None).unwrap();
    predict_reply_to_json(&eng.predict(&req, &|| false).unwrap())
}

/// log P(boundary | text) under the toy LM.
fn boundary(eng: &mut Engine<ToyLm>, text: &[u8]) -> f64 {
    let lp = eng.model.logprobs(text);
    f64::from(logsumexp_f32(eng.vocab.boundary_ids.iter().map(|&i| lp[i as usize])))
}

fn close(a: &Value, b: f64, tol: f64) -> bool {
    (a.as_f64().unwrap() - b).abs() <= tol
}

#[test]
fn tea_merges_tokenizations_and_heals() {
    let mut eng = engine(search_table());
    let r = predict(&mut eng, &json!({"context": "a cup of ", "taps": exact("te"), "debug": true}));
    assert_eq!(r["mode"], "words");
    let top = &r["suggestions"][0];
    assert_eq!((top["text"].as_str(), top["lead"].as_str(), top["trail"].as_str()), (Some("tea"), Some(""), Some(" ")));
    let want = (0.45f64 + 0.05 * 0.9).ln() + boundary(&mut eng, b"a cup of tea");
    assert!(close(&top["lm"], want, 2e-3), "{} vs {want}", top["lm"]);
    assert_eq!(top["spatial"], json!(0.0));
    assert_eq!(r["literal"]["text"], "te");
    assert_eq!(r["autocorrect"]["text"], "tea");
    let m = top["total"].as_f64().unwrap() - 5.0 - r["literal"]["total"].as_f64().unwrap();
    assert!(close(&r["autocorrect"]["margin"], m, 2e-3));
    assert!(r["candidates"].as_array().unwrap().len() >= 3);
    assert!(r["timing"]["steps"].as_u64().unwrap() >= 1);
    // LM work is reported
    assert!(r["timing"]["work"]["rows"].as_u64().unwrap() >= 1);
}

#[test]
fn literal_forced_decoding_and_guards() {
    let mut eng = engine(search_table());
    let r = predict(&mut eng, &json!({"context": "a cup of ", "taps": exact("tez")}));
    let want = (0.05f64 * 0.099).ln() + boundary(&mut eng, b"a cup of tez");
    assert_eq!(r["literal"]["text"], "tez");
    assert!(close(&r["literal"]["lm"], want, 2e-2));
    let r = predict(&mut eng, &json!({"context": "a cup of ", "taps": exact("c")}));
    assert_eq!(r["suggestions"][0]["text"], "coffee");
    assert!(r["autocorrect"].is_null(), "one tap never autocorrects");
    let r = predict(&mut eng, &json!({"context": "a cup of ", "taps": exact("Tea")}));
    assert_eq!(r["suggestions"][0]["text"], "tea");
    assert!(r["autocorrect"].is_null(), "case-only differences never autocorrect");
}

#[test]
fn leads_chunks_dedup_and_overrides() {
    let mut eng = engine(search_table());
    let r = predict(&mut eng, &json!({"context": "Hello,", "taps": []}));
    assert_eq!(
        (r["suggestions"][0]["lead"].as_str(), r["suggestions"][0]["text"].as_str()),
        (Some(" "), Some("world"))
    );
    let want = (0.5f64 * 0.7).ln() + boundary(&mut eng, b"Hello, world");
    assert!(close(&r["suggestions"][0]["lm"], want, 2e-3));
    let r = predict(&mut eng, &json!({"context": "Hello,", "taps": exact("wo")}));
    assert!(r["suggestions"].as_array().unwrap().iter().all(|s| s["lead"] == ""));
    let r = predict(&mut eng, &json!({"context": "我很", "taps": [], "n": 5}));
    assert_eq!(r["mode"], "chunks");
    let texts: Vec<&str> = r["suggestions"].as_array().unwrap().iter().map(|s| s["text"].as_str().unwrap()).collect();
    assert_eq!(texts[0], "好");
    assert!(texts.contains(&"高兴") && !texts.contains(&"。"));
    let r = predict(&mut eng, &json!({"context": "a cup of ", "taps": [], "n": 2}));
    assert_eq!(r["suggestions"].as_array().unwrap().len(), 2);
    let r = predict(&mut eng, &json!({"context": "a cup of ", "taps": exact("Tea"), "params": {"case_penalty": -0.5}}));
    let tea = r["suggestions"].as_array().unwrap().iter().find(|s| s["text"] == "tea").unwrap();
    assert!(close(&tea["spatial"], -0.5, 1e-9));
    // accent folding through a byte-split é
    let r = predict(&mut eng, &json!({"context": "I ", "taps": exact("cafe"), "debug": true}));
    let by: HashMap<&str, &Value> =
        r["candidates"].as_array().unwrap().iter().map(|c| (c["text"].as_str().unwrap(), c)).collect();
    assert!(by.contains_key("café") && by.contains_key("cafe"));
    assert!(close(&by["café"]["spatial"], -0.5, 1e-9));
    // the dotted capital I does not crash the doubled-letter rule
    let r = predict(&mut eng, &json!({"context": "", "taps": [{"keys": [["İ", 0.0]]}, {"keys": [["t", 0.0]]}]}));
    assert_eq!(r["mode"], "words");
}

#[test]
fn cancel_and_rejects() {
    let mut eng = engine(search_table());
    let req = parse_predict(&json!({"context": "a cup of ", "taps": exact("te")}), &eng.params, None).unwrap();
    assert_eq!(eng.predict(&req, &|| true), Err(EngineError::Cancelled));
    for body in [
        json!({"context": 3}),
        json!({"context": "", "taps": [{"keys": []}]}),
        json!({"context": "", "taps": [{"keys": [["ab", 0.0]]}]}),
        json!({"context": "", "taps": [{"keys": [["a", 0.0]], "src": "laser"}]}),
        json!({"context": "", "n": 0}),
        json!({"context": "", "n": 2.0}),
        json!({"context": "", "params": {"bogus": 1}}),
        json!({"context": "", "params": {"beams": 0}}),
        json!({"context": "", "params": {"case_penalty": 1.0}}),
        json!({"context": "", "params": {"topk": 1.5}}),
        json!({"context": "", "params": {"beams": true}}),
        json!({"context": "", "languages": ["xx"]}),
        json!({"context": "", "search": "fast"}),
    ] {
        assert!(parse_predict(&body, &eng.params, Some(&eng.supported())).is_err(), "{body}");
    }
    let ok = parse_predict(
        &json!({"context": "x", "taps": [{"keys": [["é", -0.1], ["e", -2.0]]}], "params": {"beams": 8, "autocorrect_margin": 3}}),
        &eng.params,
        None,
    )
    .unwrap();
    assert_eq!(ok.taps[0].keys[0].0, 'é');
    assert_eq!((ok.params.beams, ok.params.autocorrect_margin), (8, 3.0));
}

fn path_logp(lm: &mut ToyLm, vocab: &lmk_search::Vocab, prefix: &[u8], path: &[u32]) -> f64 {
    let mut text = prefix.to_vec();
    let mut total = 0.0;
    for &t in path {
        total += f64::from(lm.logprobs(&text)[t as usize]);
        text.extend_from_slice(vocab.tok(t));
    }
    total
}

#[test]
fn rank_matches_brute_force() {
    let mut eng = engine(search_table());
    let words = ["tea", "coffee", "the", "teas", "tez", "zzz", "tea"];
    let req = parse_rank(&json!({"context": "a cup of ", "words": words}), None).unwrap();
    let r = rank_reply_to_json(&eng.rank(&req, &|| false).unwrap());
    let scores = r["scores"].as_array().unwrap();
    assert_eq!(scores.len(), words.len());
    let vocab = toy::word_vocab();
    for (i, w) in words.iter().enumerate() {
        // R = " " (the healed last token): the spelling is the canonical tokenization of " " + w
        let path = spelling(&eng.vocab, b" ", w);
        assert!(!path.is_empty());
        let mut text = b"a cup of".to_vec();
        let lp = path_logp(&mut eng.model, &vocab, &text, &path);
        text.extend_from_slice(&vocab.decode_bytes(&path));
        let want = lp + boundary(&mut eng, &text);
        assert!(close(&scores[i], want, 1.5e-3), "{w}: {} vs {want}", scores[i]);
    }
    let s: Vec<f64> = scores.iter().map(|v| v.as_f64().unwrap()).collect();
    assert!(s[0] > s[1] && s[1] > s[2]);
    assert_eq!(s[0], s[6], "duplicates score alike");
    // test_rank.py: " world" is one token after "Hello, " (R = " "); " w"+"o"+"ld" spells wold
    let req = parse_rank(&json!({"context": "Hello, ", "words": ["world", "I", "wold"]}), None).unwrap();
    let r = rank_reply_to_json(&eng.rank(&req, &|| false).unwrap());
    assert!(close(&r["scores"][0], 0.7f64.ln() + boundary(&mut eng, b"Hello, world"), 2e-3), "{r}");
    assert!(close(&r["scores"][1], 0.2f64.ln() + boundary(&mut eng, b"Hello, I"), 2e-3), "{r}");
    let path = spelling(&eng.vocab, b" ", "wold");
    let toks: Vec<&[u8]> = path.iter().map(|&t| eng.vocab.tok(t)).collect();
    assert_eq!(toks, vec![&b" w"[..], b"o", b"ld"]);
    for bad in [
        json!({"words": []}),
        json!({"words": ["two words"]}),
        json!({"words": [3]}),
        json!({"words": ["x".repeat(49)]}),
        json!({"words": vec!["a"; 65]}),
        json!({"words": ["a"], "languages": ["xx"]}),
    ] {
        assert!(parse_rank(&bad, Some(&eng.supported())).is_err(), "{bad}");
    }
}

#[test]
fn score_trie_exact_and_admissible() {
    // test_emoji: byte-level toy vocabulary, several capacities (passes), pruning bounds
    let pizza = "🍕";
    let emojis = ["🍕", "🎂", "🎉", "❤️", "🐱", "🐈", "👨", "👨‍💻"];
    let table = tab(&[(b"Hi", &[(b" \xf0\x9f", 0.3), (b" \xe2\x9d\xa4", 0.2)])]);
    for cap in [40, 2, 1] {
        let vocab = toy::byte_vocab();
        let mut lm = ToyLm::new(&vocab, table.clone());
        lm.capacity = cap;
        let paths: Vec<Vec<u32>> = emojis.iter().map(|e| vocab.encode(&format!(" {e}"))).collect();
        let mut trie = TokenTrie::new();
        for p in &paths {
            trie.add(p);
        }
        let snap = lm.prefill(&vocab.encode("Hi"), None);
        let owner: Vec<usize> = (0..paths.len()).collect();
        let sc = {
            let mut dec = ModelDecoder::new(&mut lm, &snap, 24);
            score_trie(
                &mut dec,
                &trie,
                &owner,
                &vec![0.0; paths.len()],
                99,
                &EndMode::None,
                &|| false,
                48,
                f64::INFINITY,
            )
        };
        for (i, p) in paths.iter().enumerate() {
            let want = path_logp(&mut lm, &vocab, b"Hi", p);
            assert!((sc.exact[i] - want).abs() < 1e-4, "cap {cap} item {i}");
        }
        if cap == 1 {
            assert!(sc.passes > 1);
        }
    }
    let table = tab(&[
        (b"", &[(b" \xf0\x9f", 0.6), (b"\xe2\x9d\xa4\xef\xb8\x8f", 0.3)]),
        (b" \xf0\x9f", &[(b"\x8d\x95", 0.9)]),
    ]);
    let vocab = toy::byte_vocab();
    let mut lm = ToyLm::new(&vocab, table);
    let paths: Vec<Vec<u32>> = emojis.iter().map(|e| vocab.encode(&format!(" {e}"))).collect();
    let mut trie = TokenTrie::new();
    for p in &paths {
        trie.add(p);
    }
    let snap = lm.prefill(&[], None);
    let owner: Vec<usize> = (0..paths.len()).collect();
    let sc = {
        let mut dec = ModelDecoder::new(&mut lm, &snap, 24);
        score_trie(&mut dec, &trie, &owner, &vec![0.0; paths.len()], 1, &EndMode::None, &|| false, 48, f64::INFINITY)
    };
    let pruned: Vec<usize> = (0..paths.len()).filter(|&i| sc.exact[i].is_nan()).collect();
    assert!(!pruned.is_empty());
    assert!((sc.exact[0] - path_logp(&mut lm, &vocab, b"", &paths[0])).abs() < 1e-4, "{pizza} is exact");
    for i in pruned {
        assert!(sc.bound[i] >= path_logp(&mut lm, &vocab, b"", &paths[i]) - 1e-4);
    }
}

#[test]
fn emoji_service_basics() {
    let mut eng = Engine::new(ToyLm::new(&toy::byte_vocab(), Table::new()), toy::byte_vocab(), lexicons());
    eng.set_emoji_data(EmojiData::load(&root().join("../../../shared/emoji")).unwrap());
    let req = parse_emoji(
        &json!({"context": "", "query": "pizza", "n": 5}),
        &lmk_search::emoji::EmojiParams::default(),
        None,
    )
    .unwrap();
    let r = emoji_reply_to_json(&eng.emoji(&req, &|| false).unwrap());
    assert_eq!(r["results"][0]["e"], "🍕");
    let req =
        parse_emoji(&json!({"query": "pisica", "languages": ["ro"]}), &lmk_search::emoji::EmojiParams::default(), None)
            .unwrap();
    let r = emoji_reply_to_json(&eng.emoji(&req, &|| false).unwrap());
    assert!(r["results"].as_array().unwrap().iter().any(|x| x["e"] == "🐱"));
    for bad in [
        json!({"query": 3}),
        json!({"n": 0}),
        json!({"n": 1000}),
        json!({"query": "x".repeat(100)}),
        json!({"params": {"bogus": 1}}),
        json!({"params": {"end": 2}}),
    ] {
        assert!(parse_emoji(&bad, &lmk_search::emoji::EmojiParams::default(), None).is_err(), "{bad}");
    }
}

#[test]
fn lexicon_toy_engine() {
    let mut lex =
        Lexicons::from_meta_json(&std::fs::read(root().join("../../../shared/languages.json")).unwrap()).unwrap();
    lex.add_tsv_gz("en", &std::fs::read(root().join("../../../shared/lexicon/en.tsv.gz")).unwrap()).unwrap();
    let mut eng = lmk_search::lexicon_engine(lex);
    eng.set_emoji_data(EmojiData::load(&root().join("../../../shared/emoji")).unwrap());
    let taps: Vec<Value> = "helo".chars().map(|c| json!({"keys": [[c.to_string(), -0.1], ["x", -2.4]]})).collect();
    let pred_req =
        parse_predict(&json!({"context": "Well, ", "taps": taps, "languages": ["en"]}), &eng.params, None).unwrap();
    let r = predict_reply_to_json(&eng.predict(&pred_req, &|| false).unwrap());
    let texts: Vec<&str> = r["suggestions"].as_array().unwrap().iter().map(|s| s["text"].as_str().unwrap()).collect();
    assert!(texts.contains(&"hello"), "{texts:?}");
    assert_eq!(r["autocorrect"]["text"], "hello", "{r}");
    // next word after a space: real words from the lexicon
    let nw_req = parse_predict(&json!({"context": "I think ", "taps": []}), &eng.params, None).unwrap();
    let r = predict_reply_to_json(&eng.predict(&nw_req, &|| false).unwrap());
    assert_eq!(r["suggestions"].as_array().unwrap().len(), 3, "{r}");
    let emoji_req = parse_emoji(
        &json!({"context": "", "query": "pizza", "n": 4}),
        &lmk_search::emoji::EmojiParams::default(),
        None,
    )
    .unwrap();
    let r = emoji_reply_to_json(&eng.emoji(&emoji_req, &|| false).unwrap());
    assert_eq!(r["results"][0]["e"].as_str(), Some("🍕"), "{r}");
    let rank_req = parse_rank(&json!({"context": "I would like a ", "words": ["coffee", "cofee"]}), None).unwrap();
    let r = rank_reply_to_json(&eng.rank(&rank_req, &|| false).unwrap());
    assert!(r["scores"][0].as_f64().unwrap() > r["scores"][1].as_f64().unwrap(), "{r}");
    assert!(parse_predict(&json!({"n": 0}), &eng.params, None).is_err());
    let cancel_req =
        parse_predict(&json!({"context": "I ", "taps": [{"keys": [["a", 0.0]]}]}), &eng.params, None).unwrap();
    assert_eq!(eng.predict(&cancel_req, &|| true), Err(EngineError::Cancelled));
    assert_eq!(eng.model_name, "lexicon");
    assert_eq!(eng.lexicons(), vec!["en".to_owned()]);
}

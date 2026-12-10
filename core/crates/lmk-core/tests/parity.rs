//! Parity with the Python server (fixtures from `tools/make_fixtures.py`, run with the
//! server's venv). Exact for booleans/strings/ints. Floats: bit-identical on linux-gnu (same
//! glibc libm as CPython, same operation order, Neumaier `sum`); within 1e-6 (relative above
//! 1) elsewhere, e.g. wasm, whose libm differs in the last ulp.

use std::path::PathBuf;
use std::sync::OnceLock;

use lmk_core::align::{Aligner, Penalties, Tap, TapSrc, char_relation, logsumexp, tap_match};
use lmk_core::lexicon::{Lexicons, norm_word};
use lmk_core::predict::{Candidate, KeyLogp, finish, keeps_deliberate_accents, parse_tap, round3};
use lmk_core::text::{self, Mode};
use lmk_core::unicode;
use lmk_core::{HeaderStyle, Params, ParamsPatch, predict};
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load(name: &str) -> Value {
    let path = root().join("tests/fixtures").join(format!("{name}.json"));
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) if s == "nan" => f64::NAN,
        _ => v.as_f64().unwrap_or_else(|| panic!("not a number: {v}")),
    }
}

const EXACT: bool = cfg!(all(target_os = "linux", target_env = "gnu"));

fn close(a: f64, b: f64) -> bool {
    if a == b || (a.is_nan() && b.is_nan()) {
        return true; // (0.0 == -0.0: Python's max/min keep either zero)
    }
    !EXACT && (a - b).abs() <= 1e-6 * b.abs().max(1.0)
}

#[track_caller]
fn assert_close(a: f64, b: f64, what: &str) {
    assert!(close(a, b), "{what}: rust {a} vs python {b}");
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(num).collect()
}

fn s(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("not a string: {v}"))
}

fn ch(v: &Value) -> char {
    let st = s(v);
    let mut it = st.chars();
    let c = it.next().unwrap();
    assert!(it.next().is_none(), "not a single char: {st:?}");
    c
}

fn bytes(v: &Value) -> Vec<u8> {
    v.as_array().unwrap().iter().map(|b| u8::try_from(b.as_u64().unwrap()).unwrap()).collect()
}

fn tap(v: &Value) -> Tap {
    let keys = v["keys"].as_array().unwrap().iter().map(|kv| (ch(&kv[0]), num(&kv[1]))).collect();
    Tap::new(keys, TapSrc::parse(s(&v["src"])).unwrap())
}

fn penalties(v: &Value) -> Penalties {
    let mut p = Penalties::default();
    for (k, x) in v.as_object().unwrap() {
        let x = num(x);
        match k.as_str() {
            "case" => p.case = x,
            "accent" => p.accent = x,
            "skip_char" => p.skip_char = x,
            "extra_tap" => p.extra_tap = x,
            "transpose" => p.transpose = x,
            "double_letter" => p.double_letter = x,
            "vowel" => p.vowel = x,
            "first_edit" => p.first_edit = x,
            "apostrophe" => p.apostrophe = x,
            "tail_char" => p.tail_char = x,
            "future_tap" => p.future_tap = x,
            _ => panic!("unknown penalty {k}"),
        }
    }
    p
}

fn in_ranges(r: &[(u32, u32)], cp: u32) -> bool {
    let i = r.partition_point(|&(_, hi)| hi < cp);
    i < r.len() && r[i].0 <= cp
}

fn ranges(v: &Value) -> Vec<(u32, u32)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| (u32::try_from(p[0].as_u64().unwrap()).unwrap(), u32::try_from(p[1].as_u64().unwrap()).unwrap()))
        .collect()
}

/// Every code point assigned in the server's Unicode version.
#[test]
fn unicode_exhaustive() {
    type Pred = (&'static str, fn(char) -> bool);
    let u = load("unicode");
    let unassigned = ranges(&u["unassigned"]);
    let preds: [Pred; 5] = [
        ("word_char", unicode::is_word_char),
        ("continua", unicode::is_continua),
        ("isalpha", unicode::is_letter),
        ("isspace", unicode::is_space),
        ("isupper", unicode::is_upper),
    ];
    let tables: Vec<Vec<(u32, u32)>> = preds.iter().map(|(n, _)| ranges(&u[*n])).collect();
    let lower = u["lower"].as_object().unwrap();
    let fold = u["fold"].as_object().unwrap();
    let mut bad = Vec::new();
    let mut checked = 0;
    for cp in 0..0x11_0000u32 {
        let Some(c) = char::from_u32(cp) else { continue };
        if in_ranges(&unassigned, cp) {
            continue;
        }
        checked += 1;
        for ((name, f), t) in preds.iter().zip(&tables) {
            if f(c) != in_ranges(t, cp) {
                bad.push(format!("{name} U+{cp:04X}: rust {}", f(c)));
            }
        }
        let key = cp.to_string();
        let want_lower = lower.get(&key).map_or_else(|| c.to_string(), |v| s(v).to_owned());
        if unicode::lower_char(c) != want_lower {
            bad.push(format!("lower U+{cp:04X}: {:?} vs {want_lower:?}", unicode::lower_char(c)));
        }
        let want_fold = fold.get(&key).map_or_else(|| c.to_string(), |v| s(v).to_owned());
        if unicode::fold_char(c) != want_fold {
            bad.push(format!("fold U+{cp:04X}: {:?} vs {want_fold:?}", unicode::fold_char(c)));
        }
        if unicode::is_unaccented(c) != (want_fold == want_lower) {
            bad.push(format!("is_unaccented U+{cp:04X}"));
        }
    }
    assert!(checked > 280_000, "checked {checked}");
    assert!(
        bad.is_empty(),
        "{} mismatches (Unicode {}): {:?}",
        bad.len(),
        s(&u["unidata_version"]),
        &bad[..bad.len().min(30)]
    );
}

#[test]
fn text_functions() {
    let t = load("text");
    for c in t["detect_mode"].as_array().unwrap() {
        let want = if s(&c[2]) == "chunks" { Mode::Chunks } else { Mode::Words };
        assert_eq!(text::detect_mode(s(&c[0]), c[1].as_bool().unwrap()), want, "{c}");
    }
    for c in t["sentence_start"].as_array().unwrap() {
        assert_eq!(text::sentence_start(s(&c[0])), c[1].as_bool().unwrap(), "{c}");
    }
    for c in t["ro_hint"].as_array().unwrap() {
        assert_eq!(text::ro_hint(s(&c[0])), c[1].as_bool().unwrap(), "{c}");
    }
    for c in t["canonical_ro"].as_array().unwrap() {
        assert_eq!(text::canonical_ro(s(&c[0]), c[1].as_bool().unwrap()), s(&c[2]), "{c}");
    }
    for c in t["plausible"].as_array().unwrap() {
        assert_eq!(text::plausible_correction(s(&c[0]), s(&c[1])), c[2].as_bool().unwrap(), "{c}");
    }
    for c in t["fold_str"].as_array().unwrap() {
        assert_eq!(unicode::fold(s(&c[0])), s(&c[1]), "{c}");
    }
    for c in t["truncation_start"].as_array().unwrap() {
        let got = text::truncation_start(
            s(&c[0]),
            usize::try_from(c[1].as_u64().unwrap()).unwrap(),
            usize::try_from(c[2].as_u64().unwrap()).unwrap(),
            usize::try_from(c[3].as_u64().unwrap()).unwrap(),
        );
        assert_eq!(got as u64, c[4].as_u64().unwrap(), "{c}");
    }
    for c in t["utf8_split"].as_array().unwrap() {
        let got = text::utf8_split(&bytes(&c[0]));
        let want = (!c[1].is_null()).then(|| (s(&c[1][0]).to_owned(), bytes(&c[1][1])));
        assert_eq!(got, want, "{c}");
    }
    for c in t["strip_continuation"].as_array().unwrap() {
        assert_eq!(text::strip_continuation(&bytes(&c[0])), &bytes(&c[1])[..], "{c}");
    }
    for c in t["first_char"].as_array().unwrap() {
        let want = c[1].as_str().map(|x| x.chars().next().unwrap());
        assert_eq!(text::first_char(&bytes(&c[0])), want, "{c}");
    }
}

#[test]
fn alignment_dp() {
    let a = load("align");
    let mut entries = 0;
    for (ci, case) in a["cases"].as_array().unwrap().iter().enumerate() {
        let taps: Vec<Tap> = case["taps"].as_array().unwrap().iter().map(tap).collect();
        let pen = penalties(&case["pen"]);
        let mut al = Aligner::new(&taps, pen).unwrap();
        let cmp = |got: &[f64], want: &Value, what: &str| {
            let want = floats(want);
            assert_eq!(got.len(), want.len(), "case {ci} {what}");
            for (g, w) in got.iter().zip(&want) {
                assert_close(*g, *w, &format!("case {ci} {what}"));
            }
        };
        cmp(al.extra(), &case["extra"], "extra");
        cmp(al.suffix(), &case["suffix"], "suffix");
        cmp(al.suffix0(), &case["suffix0"], "suffix0");
        for (word, want) in case["entries"].as_object().unwrap() {
            let e = al.entry(word);
            let what = format!("case {ci} word {word:?}");
            cmp(&e.row, &want["row"], &format!("{what} row"));
            match (&e.prev, want["prev"].is_null()) {
                (None, true) => {}
                (Some(p), false) => cmp(p, &want["prev"], &format!("{what} prev")),
                _ => panic!("{what}: prev presence differs"),
            }
            assert_close(e.best_full, num(&want["best_full"]), &format!("{what} best_full"));
            assert_close(e.opt, num(&want["opt"]), &format!("{what} opt"));
            assert_close(e.bound, num(&want["bound"]), &format!("{what} bound"));
            assert_eq!(e.jstar as u64, want["jstar"].as_u64().unwrap(), "{what} jstar");
            if let Some(sp) = want.get("spatial") {
                assert_close(al.spatial(word), num(sp), &format!("{what} spatial"));
                assert_close(al.full(word), num(&want["full"]), &format!("{what} full"));
            }
            entries += 1;
        }
    }
    assert!(entries > 1000, "{entries}");
    for c in a["char_relation"].as_array().unwrap() {
        let got = char_relation(ch(&c[0]), ch(&c[1]), &penalties(&c[2]));
        match (got, c[3].is_null()) {
            (None, true) => {}
            (Some(g), false) => assert_close(g, num(&c[3]), &format!("relation {c}")),
            _ => panic!("relation {c}: rust {got:?}"),
        }
    }
    for c in a["tap_match"].as_array().unwrap() {
        let t = tap(&serde_json::json!({"keys": c[1], "src": "touch"}));
        assert_close(tap_match(ch(&c[0]), &t, &Penalties::default()), num(&c[2]), &format!("tap_match {c}"));
    }
    for c in a["logsumexp"].as_array().unwrap() {
        assert_close(logsumexp(floats(&c[0])), num(&c[1]), &format!("logsumexp {c}"));
    }
}

fn lexicons() -> &'static Lexicons {
    static LEX: OnceLock<Lexicons> = OnceLock::new();
    LEX.get_or_init(|| Lexicons::load(&root().join("../../../shared"), true).expect("shared/ lexicons"))
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|x| s(x).to_owned()).collect()
}

#[test]
fn lexicon_queries() {
    let l = load("lexicon");
    let lex = lexicons();
    let langs: Vec<Value> = lex
        .languages
        .iter()
        .map(|x| serde_json::json!([x.code, x.name, x.native, x.short, x.has_lexicon, x.prompt]))
        .collect();
    assert_eq!(Value::Array(langs), l["languages"]);
    assert_eq!(lex.default, strs(&l["default"]));
    for (code, total) in l["totals"].as_object().unwrap() {
        assert_eq!(lex.total(code), Some(num(total)), "{code} total");
        assert_eq!(lex.size(code) as u64, l["sizes"][code].as_u64().unwrap(), "{code} size");
    }
    for c in l["norm_word"].as_array().unwrap() {
        assert_eq!(norm_word(s(&c[0])), s(&c[1]), "{c}");
    }
    for c in l["ppm"].as_array().unwrap() {
        let (w, codes) = (s(&c[0]), strs(&c[1]));
        assert_close(lex.ppm(w, &codes), num(&c[2]), &format!("ppm {c}"));
        assert_eq!(lex.known(w, &codes, 1), c[3].as_bool().unwrap(), "known {c}");
        if let Some(first) = codes.first() {
            assert_eq!(lex.count(first, w), c[4].as_u64().unwrap(), "count {c}");
        }
        assert_eq!(lex.has_any(&codes), c[5].as_bool().unwrap(), "has_any {c}");
    }
    for c in l["resolve"].as_array().unwrap() {
        let got = lex.resolve(&strs(&c[0]));
        match (&got, c[1].is_null()) {
            (Ok(v), false) => assert_eq!(v, &strs(&c[1]), "{c}"),
            (Err(_), true) => {}
            _ => panic!("resolve {c}: rust {got:?}"),
        }
    }
    let mut n = 0;
    for c in l["detect"].as_array().unwrap() {
        assert_eq!(lex.detect(s(&c[0]), &strs(&c[1]), s(&c[2])), s(&c[3]), "detect {c}");
        n += 1;
    }
    assert!(n > 500);
    for c in l["header"].as_array().unwrap() {
        let style = HeaderStyle::try_from(u8::try_from(c[1].as_u64().unwrap()).unwrap()).unwrap();
        assert_eq!(lex.header(s(&c[0]), style), s(&c[2]), "header {c}");
    }
}

fn key_logp(v: &Value) -> KeyLogp {
    match v {
        Value::Number(_) | Value::String(_) => KeyLogp::Num(num(v)),
        _ => KeyLogp::NotNumber,
    }
}

fn parse_taps(msg: &Value) -> Vec<Tap> {
    msg["taps"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let keys: Vec<(String, KeyLogp)> =
                t["keys"].as_array().unwrap().iter().map(|kv| (s(&kv[0]).to_owned(), key_logp(&kv[1]))).collect();
            parse_tap(i, &keys, t.get("src").and_then(|v| v.as_str()).unwrap_or("touch")).unwrap()
        })
        .collect()
}

fn candidate(v: &Value) -> Candidate {
    Candidate {
        text: s(&v[0]).to_owned(),
        lead: s(&v[1]).to_owned(),
        lm: num(&v[2]),
        spatial: num(&v[3]),
        full: num(&v[4]),
        end: num(&v[5]),
    }
}

fn cand_json(c: &Candidate, trail: Option<&str>) -> Value {
    let mut m = serde_json::Map::new();
    m.insert("text".into(), c.text.clone().into());
    if let Some(t) = trail {
        m.insert("lead".into(), c.lead.clone().into());
        m.insert("trail".into(), t.into());
    }
    m.insert("total".into(), round3(c.total()).into());
    m.insert("lm".into(), round3(c.lm).into());
    m.insert("spatial".into(), round3(c.spatial).into());
    Value::Object(m)
}

#[test]
fn engine_decisions() {
    let e = load("engine");
    for c in e["parse_taps"].as_array().unwrap() {
        let keys: Vec<(String, KeyLogp)> =
            c[0].as_array().unwrap().iter().map(|kv| (s(&kv[0]).to_owned(), key_logp(&kv[1]))).collect();
        let got = parse_tap(0, &keys, "touch");
        match (&got, c[1].is_null()) {
            (Ok(t), false) => {
                let want = c[1].as_array().unwrap();
                assert_eq!(t.keys.len(), want.len(), "{c}");
                for ((gc, gl), w) in t.keys.iter().zip(want) {
                    assert_eq!(*gc, ch(&w[0]), "{c}");
                    assert_close(*gl, num(&w[1]), &format!("{c}"));
                }
            }
            (Err(msg), true) => assert_eq!(msg.replace('"', "'"), s(&c[2]), "{c}"),
            _ => panic!("parse {c}: rust {got:?}"),
        }
    }
    for c in e["keeps_deliberate_accents"].as_array().unwrap() {
        let taps: Vec<Tap> = c[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| {
                let a = t.as_array().unwrap();
                let src = TapSrc::parse(s(a.last().unwrap())).unwrap();
                Tap::new(a[..a.len() - 1].iter().map(|kv| (ch(&kv[0]), num(&kv[1]))).collect(), src)
            })
            .collect();
        assert_eq!(keeps_deliberate_accents(&taps, s(&c[1])), c[2].as_bool().unwrap(), "{c}");
    }
    let lex = lexicons();
    let mut ac = 0;
    for (si, sc) in e["predict"].as_array().unwrap().iter().enumerate() {
        let msg = &sc["msg"];
        let patch: ParamsPatch = serde_json::from_value(msg["params"].clone()).unwrap();
        let p = Params::default().apply_patch(&patch).unwrap();
        let taps = parse_taps(msg);
        let cands: Vec<Candidate> = sc["candidates"].as_array().unwrap().iter().map(candidate).collect();
        let literal = (!sc["literal"].is_null()).then(|| candidate(&sc["literal"]));
        // the Rust aligner reproduces the Python spatial / full scores of every candidate
        let mut al = Aligner::new(&taps, p.penalties()).unwrap();
        for c in &cands {
            assert_close(al.spatial(&c.text), c.spatial, &format!("scenario {si} spatial {}", c.text));
            assert_close(al.full(&c.text), c.full, &format!("scenario {si} full {}", c.text));
        }
        let got = finish(
            s(&msg["context"]),
            &taps,
            usize::try_from(msg["n"].as_u64().unwrap()).unwrap(),
            &p,
            &strs(&msg["languages"]),
            lex,
            &cands,
            literal.as_ref(),
        )
        .unwrap();
        let out = &sc["out"];
        let what = format!("scenario {si} {msg}");
        assert_eq!(got.mode.as_str(), s(&out["mode"]), "{what}");
        assert_eq!(got.language, s(&out["language"]), "{what}");
        let trail = if got.mode == Mode::Words { " " } else { "" };
        let sugg: Vec<Value> = got.shown.iter().map(|c| cand_json(c, Some(trail))).collect();
        assert_eq!(Value::Array(sugg), out["suggestions"], "{what}");
        let lit = got.literal.as_ref().map_or(Value::Null, |c| cand_json(c, None));
        assert_eq!(lit, out["literal"], "{what}");
        match (&got.autocorrect, out["autocorrect"].is_null()) {
            (None, true) => {}
            (Some(a), false) => {
                ac += 1;
                assert_eq!(a.text, s(&out["autocorrect"]["text"]), "{what}");
                assert_eq!(round3(a.margin), num(&out["autocorrect"]["margin"]), "{what}");
            }
            _ => panic!("{what}: autocorrect rust {:?} vs python {}", got.autocorrect, out["autocorrect"]),
        }
    }
    assert!(ac > 20, "only {ac} autocorrect scenarios");
}

#[test]
fn params_defaults() {
    let e = load("engine");
    let want = e["params_defaults"].as_object().unwrap();
    let p = Params::default();
    let dbg = format!("{p:?}");
    for (k, v) in want {
        let needle = if k == "header_style" {
            let style = HeaderStyle::try_from(u8::try_from(v.as_u64().unwrap()).unwrap()).unwrap();
            format!("header_style: {style:?}")
        } else {
            format!("{k}: {}", if v.is_i64() { v.to_string() } else { format!("{:?}", num(v)) })
        };
        assert!(dbg.contains(&needle), "{k} = {v} (rust: {dbg})");
    }
    assert_eq!(want.len(), dbg.matches(": ").count(), "field count");
    let _ = predict::AC_MARGIN_FLOOR;
}

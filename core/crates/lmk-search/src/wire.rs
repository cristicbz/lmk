//! JSON wire parsing and reply serialization for [`crate::Engine`].
//!
//! Typed callers in-process (such as `lmk-ime`) construct [`crate::PredictRequest`],
//! [`crate::RankRequest`], and [`crate::EmojiRequest`] directly without touching JSON; this module
//! isolates the CLI/fixture JSON schema.

use lmk_core::align::Tap;
use lmk_core::predict::{AcGate, KeyLogp, MarginRule, parse_tap};
use lmk_core::text::Mode;
use lmk_core::unicode::is_word_body;
use lmk_core::{Candidate, Params, ParamsPatch};
use lmk_num::SaturatingFrom;
use serde_json::{Map, Value, json};
use unicode_normalization::UnicodeNormalization;

use crate::emoji::{EmojiParams, EmojiParamsPatch, EmojiReply, EmojiRequest, MAX_N, MAX_QUERY_CHARS};
use crate::engine::{MAX_TAPS, MergeInfo, PredictExplain, PredictReply, PredictRequest, SearchKind, cap_context_chars};
use crate::fused::{FusedKnobs, FusedKnobsPatch, FusedTiming, SpaceFixTiming};
use crate::rank::{MAX_RANK_WORDS, RankReply, RankRequest};
use crate::search::MAX_WORD_CHARS;
use crate::util::{round2, round3};

fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{s}'"),
        other => other.to_string(),
    }
}

fn parse_one_tap(ti: usize, t: &Value) -> Result<(Tap, Option<f64>), String> {
    let t = t.as_object().ok_or_else(|| format!("tap {ti} must be an object"))?;
    let keys_in = match t.get("keys") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => return Err(format!("tap {ti}: keys must be a non-empty list")),
    };
    let mut keys: Vec<(String, KeyLogp)> = Vec::new();
    for kv in keys_in.iter().take(lmk_core::predict::MAX_KEYS) {
        match kv.as_array().map(Vec::as_slice) {
            Some([Value::String(c), Value::Number(n)]) => {
                keys.push((c.clone(), KeyLogp::Num(n.as_f64().unwrap_or(f64::NAN))));
            }
            _ => return Err(format!("tap {ti}: each key must be [char, logp]")),
        }
    }
    let src = match t.get("src") {
        None => "touch",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => "",
    };
    let space = match t.get("space") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(x) if x <= 0.0 => Some(x),
            _ => return Err(format!("tap {ti}: space must be a log-probability (<= 0)")),
        },
    };
    Ok((parse_tap(ti, &keys, src)?, space))
}

fn parse_taps(taps_in: &[Value], what: &str) -> Result<(Vec<Tap>, Vec<Option<f64>>), String> {
    if taps_in.len() > MAX_TAPS {
        return Err(format!("at most {MAX_TAPS} taps"));
    }
    let mut taps = Vec::with_capacity(taps_in.len());
    let mut spaces = Vec::with_capacity(taps_in.len());
    for (ti, t) in taps_in.iter().enumerate() {
        let (tap, sp) = parse_one_tap(ti, t).map_err(|e| if what.is_empty() { e } else { format!("{what}: {e}") })?;
        taps.push(tap);
        spaces.push(sp);
    }
    Ok((taps, spaces))
}

fn parse_fused_patch(raw: &[(String, &Value)]) -> Result<FusedKnobsPatch, String> {
    const BOOL_FIELDS: [&str; 6] = ["gen_text_start", "space", "prune", "lit_finite", "merge", "split"];
    const INT_FIELDS: [&str; 10] =
        ["m", "k", "top", "gen", "shortlist", "park", "build_sync", "split_k", "split_rescore", "search_words"];
    let mut map = Map::new();
    let mut k_lang: Vec<(String, usize)> = Vec::new();
    for (key, v) in raw {
        let name = key.strip_prefix("fused_").expect("filtered with fused_ prefix");
        let x = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| format!("fused knob {key} must be a number"))?;
        if let Some(code) = name.strip_prefix("k_")
            && !code.is_empty()
        {
            if x.fract() != 0.0 || !(0.0..=8.0).contains(&x) {
                return Err(format!("fused knob {key} must be an integer in [0, 8]"));
            }
            let k = usize::saturating_from(x);
            k_lang.retain(|e| e.0 != code);
            k_lang.push((code.to_owned(), k));
            continue;
        }
        if BOOL_FIELDS.contains(&name) {
            map.insert(name.into(), Value::Bool(x != 0.0));
        } else if INT_FIELDS.contains(&name) {
            if matches!(name, "build_sync" | "search_words") && x <= 0.0 {
                map.insert(name.into(), json!(0u64));
            } else if x.fract() != 0.0 || x < 0.0 {
                return Err(format!("fused knob {key} must be a non-negative integer"));
            } else {
                map.insert(name.into(), json!(u64::saturating_from(x)));
            }
        } else {
            map.insert(name.into(), (*v).clone());
        }
    }
    let mut patch: FusedKnobsPatch = serde_json::from_value(Value::Object(map)).map_err(|e| e.to_string())?;
    patch.k_lang = k_lang;
    let _ = FusedKnobs::default().apply_patch(&patch)?;
    Ok(patch)
}

fn parse_predict_params(v: Option<&Value>, defaults: &Params) -> Result<(Params, Option<FusedKnobsPatch>), String> {
    let obj = match v {
        None | Some(Value::Null) => return Ok((defaults.clone(), None)),
        Some(Value::Object(m)) if m.is_empty() => return Ok((defaults.clone(), None)),
        Some(Value::Object(m)) => m,
        Some(_) => return Err("params must be an object".into()),
    };
    let mut core_map = Map::new();
    let mut fused_raw = Vec::new();
    for (k, val) in obj {
        if k.starts_with("fused_") {
            fused_raw.push((k.clone(), val));
        } else {
            if !val.is_number() {
                return Err(format!("param {k} must be a number"));
            }
            core_map.insert(k.clone(), val.clone());
        }
    }
    let patch: ParamsPatch = serde_json::from_value(Value::Object(core_map)).map_err(|e| e.to_string())?;
    let params = defaults.apply_patch(&patch)?;
    let fused_patch = if fused_raw.is_empty() { None } else { Some(parse_fused_patch(&fused_raw)?) };
    Ok((params, fused_patch))
}

fn parse_context(o: &Map<String, Value>) -> Result<String, String> {
    match o.get("context") {
        None => Ok(String::new()),
        Some(Value::String(s)) => Ok(cap_context_chars(s)),
        Some(_) => Err("context must be a string".into()),
    }
}

fn parse_taps_field(o: &Map<String, Value>) -> Result<(Vec<Tap>, Vec<Option<f64>>), String> {
    let taps_in = match o.get("taps") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(a)) => a.as_slice(),
        Some(_) => return Err("taps must be a list".into()),
    };
    parse_taps(taps_in, "")
}

fn parse_debug(o: &Map<String, Value>) -> Result<bool, String> {
    match o.get("debug") {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err("debug must be a boolean".into()),
    }
}

fn parse_languages(o: &Map<String, Value>, supported: Option<&[String]>) -> Result<Vec<String>, String> {
    let langs_in = match o.get("languages") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(a)) if a.len() <= 64 => a.as_slice(),
        Some(_) => return Err("languages must be a list of language codes".into()),
    };
    let mut languages = Vec::new();
    for c in langs_in {
        let Some(c) = c.as_str().filter(|c| supported.is_none_or(|s| s.iter().any(|x| x == c))) else {
            return Err(format!("unknown language {}", py_repr(c)));
        };
        if !languages.iter().any(|l| l == c) {
            languages.push(c.to_owned());
        }
    }
    Ok(languages)
}

fn parse_language(o: &Map<String, Value>, supported: Option<&[String]>) -> Result<Option<String>, String> {
    match o.get("language") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if supported.is_none_or(|sup| sup.iter().any(|x| x == s)) => Ok(Some(s.clone())),
        Some(other) => Err(format!("unknown language {}", py_repr(other))),
    }
}

/// Validates and decodes a JSON `predict` request object.
pub fn parse_predict(obj: &Value, defaults: &Params, supported: Option<&[String]>) -> Result<PredictRequest, String> {
    let o = obj.as_object().ok_or("request must be a JSON object")?;
    let context = parse_context(o)?;
    let (taps, tap_space) = parse_taps_field(o)?;
    let n = match o.get("n") {
        None => 3,
        Some(v) => match v.as_i64() {
            Some(n) if v.is_i64() && (1..=20).contains(&n) => usize::try_from(n).expect("in 1..=20"),
            _ => return Err("n must be an integer in [1, 20]".into()),
        },
    };
    let debug = parse_debug(o)?;
    let (params, fused_patch) = parse_predict_params(o.get("params"), defaults)?;
    let languages = parse_languages(o, supported)?;
    let language = parse_language(o, supported)?;
    let explain = match o.get("explain") {
        None | Some(Value::Null | Value::Bool(false)) => 0,
        Some(Value::Bool(true)) => 1,
        Some(v) => match v.as_u64() {
            Some(d) if d <= 20 => usize::try_from(d).expect("d <= 20"),
            _ => return Err("explain must be a boolean or an integer in [0, 20]".into()),
        },
    };
    let search = match o.get("search") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s == "full" => Some(SearchKind::Full),
        Some(Value::String(s)) if s == "fused" => Some(SearchKind::Fused),
        Some(_) => return Err("search must be \"full\" or \"fused\"".into()),
    };
    let merge = match o.get("merge") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => {
            let context = match m.get("context") {
                Some(Value::String(s)) => s.nfc().collect(),
                _ => return Err("merge.context must be a string".into()),
            };
            let taps = match m.get("taps") {
                Some(Value::Array(a)) if !a.is_empty() => parse_taps(a, "merge.taps")?.0,
                _ => return Err("merge.taps must be a non-empty list".into()),
            };
            let (press, space) = match m.get("press") {
                Some(v) => parse_one_tap(0, v).map_err(|e| format!("merge.press: {e}"))?,
                None => return Err("merge.press must be a tap".into()),
            };
            let press_space = space.ok_or("merge.press needs space (log P(space | press))")?;
            Some(MergeInfo { context, taps, press, press_space })
        }
        Some(_) => return Err("merge must be an object".into()),
    };
    Ok(PredictRequest {
        context,
        taps,
        n,
        debug,
        params,
        languages,
        language,
        search,
        fused_patch,
        explain,
        tap_space,
        merge,
    })
}

/// Validates and decodes a JSON `rank` request object (`words` is 1..=64 single words).
pub fn parse_rank(obj: &Value, supported: Option<&[String]>) -> Result<RankRequest, String> {
    let o = obj.as_object().ok_or("request must be a JSON object")?;
    let words_in = match o.get("words") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => return Err("words must be a non-empty list of strings".into()),
    };
    if words_in.len() > MAX_RANK_WORDS {
        return Err(format!("at most {MAX_RANK_WORDS} words"));
    }
    let mut words = Vec::with_capacity(words_in.len());
    for (i, w) in words_in.iter().enumerate() {
        let w: String = w.as_str().ok_or_else(|| format!("word {i} must be a string"))?.nfc().collect();
        let n = w.chars().count();
        if n == 0 || n > MAX_WORD_CHARS {
            return Err(format!("word {i} must have 1 to {MAX_WORD_CHARS} chars"));
        }
        if !w.chars().all(is_word_body) {
            // Python repr quoting for golden fixture parity
            let q = if w.contains('\'') && !w.contains('"') { format!("\"{w}\"") } else { format!("'{w}'") };
            return Err(format!("word {i} ({q}) is not a single word"));
        }
        words.push(w);
    }
    let context = parse_context(o)?;
    let languages = parse_languages(o, supported)?;
    let language = parse_language(o, supported)?;
    Ok(RankRequest { context, words, languages, language })
}

fn parse_emoji_params(v: Option<&Value>, base: &EmojiParams) -> Result<EmojiParams, String> {
    const BOOL_FIELDS: [&str; 4] = ["end", "bare", "lm", "search"];
    const INT_FIELDS: [&str; 5] = ["fallback_below", "fallback_n", "template", "max_steps", "assoc_chars"];
    let obj = match v {
        None | Some(Value::Null) => return Ok(base.clone()),
        Some(Value::Object(m)) if m.is_empty() => return Ok(base.clone()),
        Some(Value::Object(m)) => m,
        Some(_) => return Err("params must be an object".into()),
    };
    let mut map = Map::new();
    for (k, val) in obj {
        let x = val.as_f64().filter(|x| x.is_finite()).ok_or_else(|| format!("param {k} must be a finite number"))?;
        if BOOL_FIELDS.contains(&k.as_str()) {
            if x.fract() != 0.0 || (x != 0.0 && x != 1.0) {
                return Err(format!("param {k} must be an integer in [0, 1]"));
            }
            map.insert(k.clone(), Value::Bool(x != 0.0));
        } else if INT_FIELDS.contains(&k.as_str()) {
            if x.fract() != 0.0 || x < 0.0 {
                return Err(format!("param {k} must be a non-negative integer"));
            }
            map.insert(k.clone(), json!(u64::saturating_from(x)));
        } else {
            map.insert(k.clone(), val.clone());
        }
    }
    let patch: EmojiParamsPatch = serde_json::from_value(Value::Object(map)).map_err(|e| e.to_string())?;
    base.apply_patch(&patch)
}

/// Validates and decodes a JSON `emoji` request object.
pub fn parse_emoji(obj: &Value, base: &EmojiParams, supported: Option<&[String]>) -> Result<EmojiRequest, String> {
    let o = obj.as_object().ok_or("request must be a JSON object")?;
    let query: String = match o.get("query") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.nfc().collect(),
        Some(_) => return Err("query must be a string".into()),
    };
    if query.chars().count() > MAX_QUERY_CHARS {
        return Err(format!("query is longer than {MAX_QUERY_CHARS} chars"));
    }
    let n = match o.get("n") {
        None => 48,
        Some(v) => match v.as_i64() {
            Some(n) if v.is_i64() && (1..=i64::try_from(MAX_N).expect("fits in i64")).contains(&n) => {
                usize::try_from(n).expect("in 1..=MAX_N")
            }
            _ => return Err(format!("n must be an integer in [1, {MAX_N}]")),
        },
    };
    let params = parse_emoji_params(o.get("params"), base)?;
    let context = parse_context(o)?;
    let (taps, _) = parse_taps_field(o)?;
    let languages = parse_languages(o, supported)?;
    let debug = parse_debug(o)?;
    Ok(EmojiRequest { context, query, taps, languages, n, debug, params })
}

/// Serializes a scored [`Candidate`] to its JSON object representation.
pub fn cand_json(c: &Candidate, trail: Option<&str>) -> Value {
    let mut m = Map::new();
    m.insert("text".into(), c.text.clone().into());
    if let Some(t) = trail {
        m.insert("lead".into(), c.lead.clone().into());
        m.insert("trail".into(), t.into());
    }
    m.insert("total".into(), json!(round3(c.total())));
    m.insert("lm".into(), json!(round3(c.lm)));
    m.insert("spatial".into(), json!(round3(c.spatial)));
    Value::Object(m)
}

fn explain_to_json(ex: &PredictExplain) -> Value {
    let choice_json = |c: &Option<crate::engine::ExplainChoice>| {
        c.as_ref().map_or(Value::Null, |a| json!({"text": a.text, "margin": round3(a.margin)}))
    };
    let Some(lit) = &ex.literal else {
        let mut out = json!({"skip": ex.skip, "literal": null, "cands": []});
        if ex.split_evaluated
            && let Some(o) = out.as_object_mut()
        {
            o.insert("split".into(), choice_json(&ex.split));
            if ex.merge_evaluated {
                o.insert("merge".into(), choice_json(&ex.merge));
            }
        }
        return out;
    };
    let fin = |x: f64| if x.is_finite() { json!(x) } else { json!(round3(x)) };
    let cands_json: Vec<Value> = ex
        .cands
        .iter()
        .map(|e| {
            json!({
                "text": e.text,
                "lead": e.lead,
                "lm": fin(e.lm),
                "full": fin(e.full),
                "spatial": fin(e.spatial),
                "end": fin(e.end),
                "exact": e.exact,
                "shown": e.shown,
                "margin": fin(e.margin),
                "need": e.need.map(fin),
                "rule": e.rule.map(MarginRule::as_str),
                "gate": e.gate.map(AcGate::as_str),
            })
        })
        .collect();
    let mut out = Map::new();
    out.insert("skip".into(), json!(ex.skip));
    out.insert("base".into(), json!(ex.base));
    out.insert(
        "literal".into(),
        json!({"text": lit.text, "lm": fin(lit.lm), "full": fin(lit.full), "spatial": fin(lit.spatial), "exact": lit.exact}),
    );
    out.insert("cands".into(), Value::Array(cands_json));
    if ex.split_evaluated {
        out.insert("split".into(), choice_json(&ex.split));
        if ex.merge_evaluated {
            out.insert("merge".into(), choice_json(&ex.merge));
        }
    }
    Value::Object(out)
}

fn spacefix_to_json(sf: &SpaceFixTiming) -> Value {
    json!({
        "merge": sf.merge.map(round2),
        "split": sf.split.map(round2),
        "rows": sf.rows,
        "rows_merge": sf.rows_merge,
        "rows_split": sf.rows_split,
        "rows_joined": sf.rows_joined,
        "calls": sf.calls,
        "tried": sf.tried,
        "rescored": sf.rescored,
        "ms": {"merge": round2(sf.merge_ms), "split": round2(sf.split_ms)},
    })
}

fn fused_timing_to_json(f: &FusedTiming) -> Value {
    let mut out = json!({
        "mode": "fused",
        "word_start": f.word_start,
        "start": {"rows": f.start.rows, "calls": f.start.calls},
        "key": {"rows": f.key.rows, "calls": f.key.calls},
        "space": {"rows": f.space.rows, "calls": f.space.calls},
        "k": f.k,
        "picked": f.picked,
        "rescored": f.rescored,
        "nodes": f.nodes,
        "visible": f.visible,
        "parked": f.parked,
        "forms": f.forms,
        "trie": f.trie,
        "extras": f.extras,
        "index": {
            "forms": f.index.forms,
            "ms": round2(f.index.ms),
            "derived": f.index.derived,
            "partial": f.index.partial,
            "upgraded": f.index.upgraded,
        },
        "side": f.side,
        "cols": f.cols,
        "scan": {
            "visited": f.scan.visited,
            "cells": f.scan.cells,
            "cut_pre": f.scan.cut_pre,
            "cut": f.scan.cut,
        },
        "lit_oov": f.lit_oov,
        "ms": {
            "sel": round2(f.ms.sel),
            "start": round2(f.ms.start),
            "dp": round2(f.ms.dp),
            "rank": round2(f.ms.rank),
            "rows": round2(f.ms.rows),
            "key": round2(f.ms.key),
            "space": round2(f.ms.space),
        },
    });
    if let (Some(sf), Some(obj)) = (&f.spacefix, out.as_object_mut()) {
        obj.insert("spacefix".into(), spacefix_to_json(sf));
    }
    out
}

/// Serializes a [`PredictReply`] into its JSON payload (without `type`/`id`).
pub fn predict_reply_to_json(reply: &PredictReply) -> Value {
    let trail = if reply.mode == Mode::Words { " " } else { "" };
    let mut out = Map::new();
    out.insert("mode".into(), reply.mode.as_str().into());
    out.insert("language".into(), reply.language.clone().into());
    out.insert(
        "suggestions".into(),
        reply.suggestions.iter().map(|c| cand_json(c, Some(trail))).collect::<Vec<_>>().into(),
    );
    out.insert("literal".into(), reply.literal.as_ref().map_or(Value::Null, |c| cand_json(c, None)));
    out.insert(
        "autocorrect".into(),
        reply.autocorrect.as_ref().map_or(Value::Null, |a| {
            if a.split {
                json!({"text": a.text, "margin": round3(a.margin), "split": true})
            } else {
                json!({"text": a.text, "margin": round3(a.margin)})
            }
        }),
    );
    if let Some(ex) = &reply.explain {
        out.insert("explain".into(), explain_to_json(ex));
    }
    if reply.merge_evaluated {
        out.insert(
            "merge".into(),
            reply.merge.as_ref().map_or(Value::Null, |a| json!({"text": a.text, "margin": round3(a.margin)})),
        );
    }
    if let Some(cands) = &reply.candidates {
        out.insert("candidates".into(), cands.iter().map(|c| cand_json(c, Some(trail))).collect::<Vec<_>>().into());
    }
    let mut timing = Map::new();
    timing.insert("total_ms".into(), json!(round2(reply.timing.total_ms)));
    timing.insert("prefill_ms".into(), json!(round2(reply.timing.prefill_ms)));
    timing.insert("search_ms".into(), json!(round2(reply.timing.search_ms)));
    timing.insert("steps".into(), json!(reply.timing.steps));
    timing.insert("beams".into(), json!(reply.timing.beams));
    timing.insert("cache_hit".into(), json!(reply.timing.cache_hit));
    timing.insert(
        "work".into(),
        json!({
            "rows": reply.timing.work.rows,
            "steps": reply.timing.work.steps,
            "prefill_tokens": reply.timing.work.prefill_tokens,
        }),
    );
    if let Some(fused) = &reply.timing.fused {
        timing.insert("fused".into(), fused_timing_to_json(fused));
    }
    out.insert("timing".into(), Value::Object(timing));
    Value::Object(out)
}

/// Serializes a [`RankReply`] into its JSON payload (without `type`/`id`).
pub fn rank_reply_to_json(reply: &RankReply) -> Value {
    let mut out = Map::new();
    out.insert("language".into(), reply.language.clone().into());
    out.insert("scores".into(), reply.scores.iter().map(|&s| json!(round3(s))).collect::<Vec<_>>().into());
    out.insert(
        "timing".into(),
        json!({
            "total_ms": round2(reply.timing.total_ms),
            "prefill_ms": round2(reply.timing.prefill_ms),
            "score_ms": round2(reply.timing.score_ms),
            "steps": reply.timing.steps,
            "passes": reply.timing.passes,
            "nodes": reply.timing.nodes,
            "cache_hit": reply.timing.cache_hit,
            "work": {
                "rows": reply.timing.work.rows,
                "steps": reply.timing.work.steps,
                "prefill_tokens": reply.timing.work.prefill_tokens,
            },
        }),
    );
    Value::Object(out)
}

fn round_opt(x: Option<f64>) -> Value {
    match x {
        None => Value::Null,
        Some(x) if x.is_nan() => Value::Null,
        Some(x) if x == lmk_core::align::NEG_INF => json!(-1e9),
        Some(x) => json!(round3(x)),
    }
}

fn emoji_params_to_json(p: &EmojiParams) -> Value {
    json!({
        "match_weight": p.match_weight,
        "prefix": p.prefix,
        "prefix_char": p.prefix_char,
        "keyword": p.keyword,
        "tap": p.tap,
        "tap_scale": p.tap_scale,
        "tap_threshold": p.tap_threshold,
        "fallback_below": p.fallback_below,
        "fallback_n": p.fallback_n,
        "template": p.template,
        "end": u8::from(p.end),
        "bare": u8::from(p.bare),
        "lm": u8::from(p.lm),
        "search": u8::from(p.search),
        "max_steps": p.max_steps,
        "margin": p.margin,
        "assoc": p.assoc,
        "assoc_chars": p.assoc_chars,
    })
}

/// Serializes an [`EmojiReply`] into its JSON payload (without `type`/`id`).
pub fn emoji_reply_to_json(reply: &EmojiReply) -> Value {
    let out_results: Vec<Value> = reply
        .results
        .iter()
        .map(|h| {
            let mut r = Map::new();
            r.insert("e".into(), h.emoji.clone().into());
            r.insert("name".into(), h.name.clone().into());
            r.insert("score".into(), round_opt(Some(h.score)));
            r.insert("lm".into(), round_opt(h.lm));
            r.insert("match".into(), round_opt(Some(h.quality)));
            if let Some(d) = &h.debug {
                r.insert(
                    "debug".into(),
                    json!({
                        "src": d.src,
                        "exact_lm": d.exact_lm,
                        "bound": round_opt(Some(d.bound)),
                        "assoc": round_opt(d.assoc),
                        "kinds": d.kinds,
                        "words": d.words,
                        "lang": d.lang,
                    }),
                );
            }
            Value::Object(r)
        })
        .collect();
    let mut out = Map::new();
    out.insert("query".into(), reply.query.clone().into());
    out.insert("results".into(), out_results.into());
    let mut timing = Map::new();
    timing.insert("total_ms".into(), json!(round2(reply.timing.total_ms)));
    timing.insert("search_ms".into(), json!(round2(reply.timing.search_ms)));
    for ph in &reply.timing.phases {
        timing.insert(format!("{}_ms", ph.phase), json!(round2(ph.ms)));
        timing.insert(format!("{}_steps", ph.phase), json!(ph.steps));
    }
    let wk = reply.timing.work;
    timing.insert("work".into(), json!({"rows": wk.rows, "steps": wk.steps, "prefill_tokens": wk.prefill_tokens}));
    out.insert("timing".into(), Value::Object(timing));
    if let Some(d) = &reply.debug {
        let mut dbg = Map::new();
        dbg.insert("language".into(), d.language.clone().into());
        dbg.insert("params".into(), emoji_params_to_json(&d.params));
        for ph in &reply.timing.phases {
            dbg.insert(
                ph.phase.into(),
                json!({
                    "prefill_ms": round2(ph.prefill_ms),
                    "score_ms": round2(ph.score_ms),
                    "steps": ph.steps,
                    "passes": ph.passes,
                    "nodes": ph.nodes,
                    "cache_hit": ph.cache_hit,
                    "rows": ph.rows,
                }),
            );
        }
        out.insert("debug".into(), Value::Object(dbg));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tap_space_and_merge() {
        let d = Params::default();
        let body = json!({
            "context": "I was thinking a ",
            "taps": [{"keys": [["o", 0.0]], "src": "touch"}, {"keys": [["u", -0.1], ["i", -2.4]], "space": -3.0}],
            "merge": {"context": "I was thinking ", "taps": [{"keys": [["a", 0.0]], "src": "touch"}],
                      "press": {"keys": [["b", -0.1], ["v", -2.4]], "src": "touch", "space": -1.5}},
        });
        let r = parse_predict(&body, &d, None).unwrap();
        assert_eq!(r.tap_space, vec![None, Some(-3.0)]);
        let m = r.merge.unwrap();
        assert_eq!(m.context, "I was thinking ");
        assert_eq!(m.taps.len(), 1);
        assert_eq!(m.press.keys[0].0, 'b');
        assert_eq!(m.press_space, -1.5);
        // no fields: as before
        let r = parse_predict(&json!({"context": "x", "taps": [{"keys": [["a", 0.0]]}]}), &d, None).unwrap();
        assert_eq!(r.tap_space, vec![None]);
        assert!(r.merge.is_none());
        // errors
        let bad = |v: Value| parse_predict(&v, &d, None).unwrap_err();
        assert!(bad(json!({"taps": [{"keys": [["a", 0.0]], "space": 0.5}]})).contains("space"));
        assert!(
            bad(json!({"merge": {"context": "", "taps": [], "press": {"keys": [["b", 0.0]], "space": -1}}}))
                .contains("merge.taps")
        );
        let no_space =
            json!({"merge": {"context": "", "taps": [{"keys": [["a", 0.0]]}], "press": {"keys": [["b", 0.0]]}}});
        assert!(bad(no_space).contains("merge.press"));
        assert!(bad(json!({"merge": 3})).contains("merge"));
    }

    #[test]
    fn spacebar_knobs() {
        let defaults = Params::default();
        let req = parse_predict(
            &json!({"params": {"fused_merge": 1.0, "fused_split": 1.0, "fused_split_margin": 3.0, "fused_split_k": 3.0}}),
            &defaults,
            None,
        )
        .unwrap();
        let k = FusedKnobs::default().apply_patch(&req.fused_patch.unwrap()).unwrap();
        assert!(k.merge && k.split);
        assert_eq!((k.split_margin, k.split_k), (3.0, 3));
        assert!(parse_predict(&json!({"params": {"fused_split_k": 99}}), &defaults, None).is_err());
        let d = FusedKnobs::default();
        assert_eq!(d.search_words, crate::lexcands::SEARCH_WORDS);
        let req_words = parse_predict(&json!({"params": {"fused_search_words": 100_000}}), &defaults, None).unwrap();
        let k = d.apply_patch(&req_words.fused_patch.unwrap()).unwrap();
        assert_eq!(k.search_words, 100_000);
        assert_ne!(k.session_key(), d.session_key());
        let req_all = parse_predict(&json!({"params": {"fused_search_words": 0}}), &defaults, None).unwrap();
        let all = d.apply_patch(&req_all.fused_patch.unwrap()).unwrap();
        assert_eq!(all.search_words, usize::MAX);
        assert!(parse_predict(&json!({"params": {"fused_search_words": 1.5}}), &defaults, None).is_err());
    }
}

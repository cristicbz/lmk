//! Standalone `lmk-ime` stdio evaluation harness driving the real `EngineWorker`
//! (with `LanguageRouter` + `TinyFamilyModel` / `Qwen3` + `fused` + `rank` + `emoji`)
//! synchronously over stdin/stdout, compatible with `tools/stdio_engine_http.py` and `lmk-eval`.
//!
//! Usage:
//!   cargo run --release -p lmk-ime --example stdio_ime -- \
//!       <tiny-family:<models_root> | qwen3:<model_dir> | <model_dir> | lexicon> <shared_dir> [threads]

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use lmk_ime::harness::{
    ControlOp, DictationFinalResult, EmojiJobResult, EmojiSubmission, EngineStatusSnapshot, EngineWorker,
    PredictJobResult, PredictSubmission, StateKey, WorkerInit, WorkerSink, resolve_and_init_threads,
};
use lmk_ime::protocol::{EngineState, ModelSource, PredictTiming};
use lmk_search::EmojiParams;
use lmk_search::wire::{
    emoji_reply_to_json, parse_emoji, parse_predict, parse_rank, predict_reply_to_json, rank_reply_to_json,
};
use serde_json::{Map, Value, json};

const READY_TIMEOUT: Duration = Duration::from_secs(120);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReplyKind {
    Predict,
    Rank,
    Emoji,
}

#[derive(Default)]
struct SinkState {
    ready: Option<Result<String, String>>,
    latest_reply: Option<(ReplyKind, u64, Value)>,
}

struct SyncSink {
    mu: Mutex<SinkState>,
    cv: Condvar,
}

impl SyncSink {
    fn new() -> Arc<Self> {
        Arc::new(Self { mu: Mutex::new(SinkState::default()), cv: Condvar::new() })
    }

    fn wait_ready(&self, timeout: Duration) -> Result<String, String> {
        let deadline = Instant::now() + timeout;
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(res) = g.ready.clone() {
                return res;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err("timed out waiting for EngineWorker readiness".to_string());
            }
            let (ng, _) = self.cv.wait_timeout(g, rem).unwrap_or_else(PoisonError::into_inner);
            g = ng;
        }
    }

    fn wait_reply(&self, kind: ReplyKind, seq: u64, timeout: Duration) -> Result<Value, String> {
        let deadline = Instant::now() + timeout;
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some((rk, rs, _)) = g.latest_reply.as_ref()
                && *rk == kind
                && *rs == seq
            {
                let (_, _, val) = g.latest_reply.take().expect("checked");
                return Ok(val);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(format!("timed out waiting for {kind:?} reply seq={seq}"));
            }
            let (ng, _) = self.cv.wait_timeout(g, rem).unwrap_or_else(PoisonError::into_inner);
            g = ng;
        }
    }
}

fn predict_reply_to_protocol(res: &PredictJobResult) -> Value {
    let mut out = predict_reply_to_json(&res.reply);
    if let Some(m) = out.as_object_mut() {
        m.insert("type".into(), json!("predictions"));
        if let Some(t) = res.timing {
            if let Some(timing) = m.get_mut("timing").and_then(Value::as_object_mut) {
                annotate_timing(timing, t);
            } else {
                let mut timing = Map::new();
                annotate_timing(&mut timing, t);
                m.insert("timing".into(), Value::Object(timing));
            }
        }
    }
    out
}

fn annotate_timing(timing: &mut Map<String, Value>, t: PredictTiming) {
    timing.insert("total_ms".into(), json!(t.total_ms));
    timing.insert("prefill_ms".into(), json!(t.prefill_ms));
    timing.insert("step_ms".into(), json!(t.step_ms));
    timing.insert("search_ms".into(), json!(t.search_ms));
    timing.insert("rows".into(), json!(t.rows));
    timing.insert("ctx_tokens".into(), json!(t.ctx_tokens));
    timing.insert("cache_hit".into(), json!(t.cache_hit));
}

impl WorkerSink for SyncSink {
    fn on_predict_reply(&self, res: PredictJobResult) {
        let val = predict_reply_to_protocol(&res);
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        g.latest_reply = Some((ReplyKind::Predict, res.any_gen, val));
        self.cv.notify_all();
    }

    fn on_predict_error(&self, any_gen: u64, error: String) {
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        g.latest_reply = Some((ReplyKind::Predict, any_gen, json!({"type": "error", "message": error})));
        self.cv.notify_all();
    }

    fn on_rank_reply(&self, seq: u64, _input_gen: u64, _key: String, reply: lmk_search::RankReply) {
        let mut val = rank_reply_to_json(&reply);
        if let Some(o) = val.as_object_mut() {
            o.insert("type".into(), json!("rank"));
        }
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        g.latest_reply = Some((ReplyKind::Rank, seq, val));
        self.cv.notify_all();
    }

    fn on_rank_error(&self, seq: u64, _input_gen: u64, _key: String, error: String) {
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        g.latest_reply = Some((ReplyKind::Rank, seq, json!({"type": "error", "message": error})));
        self.cv.notify_all();
    }

    fn on_emoji_reply(&self, res: EmojiJobResult) {
        let mut val = emoji_reply_to_json(&res.reply);
        if let Some(o) = val.as_object_mut() {
            o.insert("type".into(), json!("emoji"));
        }
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        g.latest_reply = Some((ReplyKind::Emoji, res.seq, val));
        self.cv.notify_all();
    }

    fn on_emoji_error(&self, seq: u64, _input_gen: u64, _key: String, error: String) {
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        g.latest_reply = Some((ReplyKind::Emoji, seq, json!({"type": "error", "message": error})));
        self.cv.notify_all();
    }

    fn on_engine_status(&self, status: EngineStatusSnapshot) {
        let mut g = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        if g.ready.is_none() {
            match status.state {
                EngineState::Ready => {
                    let id = status.model_id.unwrap_or_else(|| "lexicon".to_string());
                    g.ready = Some(Ok(id));
                    self.cv.notify_all();
                }
                EngineState::Failed => {
                    g.ready = Some(Err(status.error.unwrap_or_else(|| "engine failed to load".to_string())));
                    self.cv.notify_all();
                }
                EngineState::Unloaded | EngineState::Loading => {}
            }
        }
    }

    fn on_late_deadline_expired(&self, _pinned_seq: u64) {}
    fn on_dictation_loading(&self, _id: u64, _input_gen: u64, _progress: f32) {}
    fn on_dictation_recording(&self, _id: u64, _input_gen: u64) {}
    fn on_dictation_partial(&self, _id: u64, _input_gen: u64, _partial: String) {}
    fn on_dictation_final(&self, _res: DictationFinalResult) {}
    fn on_dictation_error(&self, _id: u64, _input_gen: u64, _error: String) {}
}

fn parse_model_source(spec: &str, catalog_codes: &[String]) -> Result<(ModelSource, Vec<String>), String> {
    if spec == "lexicon" || spec == "toy" {
        return Ok((ModelSource::LexiconOnly, Vec::new()));
    }
    if let Some(root) = spec.strip_prefix("tiny-family:") {
        let root_path = Path::new(root);
        let mut lang_dirs = HashMap::new();
        for code in catalog_codes {
            for candidate in [format!("tiny-{code}-10m"), format!("tiny-{code}")] {
                let d = root_path.join(&candidate);
                if d.join("model.lmq4").is_file() {
                    lang_dirs.insert(code.clone(), d.to_string_lossy().into_owned());
                    break;
                }
            }
        }
        if lang_dirs.is_empty() {
            return Err(format!("tiny-family:{root}: no tiny-<lang>-10m (or tiny-<lang>) packages with model.lmq4"));
        }
        let qwen_dir = root_path.join("qwen3-asr-0.6b");
        let dictation_dir = qwen_dir.join("audio.lmq4").is_file().then(|| qwen_dir.to_string_lossy().into_owned());
        let mut installed: Vec<String> = lang_dirs.keys().cloned().collect();
        installed.sort();
        if let Some(pos) = installed.iter().position(|c| c == "en") {
            let en = installed.remove(pos);
            installed.insert(0, en);
        }
        return Ok((ModelSource::TinyFamily { lang_dirs, dictation_dir }, installed));
    }
    let dir_str = spec.strip_prefix("qwen3:").unwrap_or(spec);
    let dir = Path::new(dir_str);
    if !dir.is_dir() || (!dir.join("manifest.json").is_file() && !dir.join("model.lmq4").is_file()) {
        return Err(format!("model directory {dir_str:?} missing manifest.json / model.lmq4"));
    }
    Ok((ModelSource::PackageDir { path: dir_str.to_string() }, Vec::new()))
}

fn taps_literal(msg: &Value) -> String {
    let mut w = String::new();
    if let Some(taps) = msg.get("taps").and_then(Value::as_array) {
        for tap in taps {
            if let Some(ch) = tap
                .get("keys")
                .and_then(Value::as_array)
                .and_then(|ks| ks.first())
                .and_then(Value::as_array)
                .and_then(|pair| pair.first())
                .and_then(Value::as_str)
            {
                w.push_str(ch);
            }
        }
    }
    w
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let spec = args.get(1).expect("usage: stdio_ime <model_spec> <shared_dir> [threads]");
    let shared = Path::new(args.get(2).expect("usage: stdio_ime <model_spec> <shared_dir> [threads]"));
    let req_threads: u32 = args.get(3).map_or(0, |x| x.parse().expect("threads must be u32"));

    let threads = resolve_and_init_threads(req_threads);
    let languages_json = std::fs::read(shared.join("languages.json")).expect("read languages.json");
    let base_lexicons = lmk_core::Lexicons::from_meta_json(&languages_json).expect("parse languages.json");
    let lexicon_codes: Vec<String> =
        base_lexicons.languages.iter().filter(|l| l.has_lexicon).map(|l| l.code.clone()).collect();
    let catalog_codes: Vec<String> = base_lexicons.languages.iter().map(|l| l.code.clone()).collect();
    let emoji_order = std::fs::read(shared.join("emoji/catalog.json"))
        .ok()
        .map_or_default(|bytes| lmk_search::emoji::parse_catalog_order(&bytes).expect("parse emoji catalog"));

    let (model_source, installed_tiny) = match parse_model_source(spec, &catalog_codes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("stdio_ime error: {e}");
            std::process::exit(1);
        }
    };

    let initial_languages =
        if installed_tiny.is_empty() { vec!["en".to_string()] } else { vec![installed_tiny[0].clone()] };
    let fallback_all_langs = if installed_tiny.is_empty() { lexicon_codes.clone() } else { installed_tiny.clone() };

    let sink = SyncSink::new();
    let init = WorkerInit {
        base_lexicons,
        lexicon_codes,
        initial_languages: initial_languages.clone(),
        lexicons_dir: Some(shared.join("lexicon")),
        emoji_order,
        emoji_keywords_dir: Some(shared.join("emoji/keywords")),
        initial_model: model_source,
        threads,
    };

    let worker = EngineWorker::spawn(init, sink.clone()).expect("spawn EngineWorker");
    let model_id = match sink.wait_ready(READY_TIMEOUT) {
        Ok(id) => id,
        Err(e) => {
            eprintln!("stdio_ime init failed: {e}");
            worker.shutdown();
            std::process::exit(1);
        }
    };

    let stdin = std::io::stdin();
    let mut out = std::io::BufWriter::new(std::io::stdout());
    writeln!(out, "{}", json!({"ready": true, "model": model_id})).unwrap();
    out.flush().unwrap();

    let mut current_langs = initial_languages;
    let mut prev_ctx: Option<String> = None;
    let mut prev_word = String::new();
    let mut input_gen = 1u64;
    let mut langs_gen = 1u64;
    let mut req_id = 0u64;

    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let mut msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                writeln!(out, "{}", json!({"type": "error", "message": format!("bad JSON: {e}")})).unwrap();
                out.flush().unwrap();
                continue;
            }
        };
        if !msg.is_object() {
            writeln!(out, "{}", json!({"type": "error", "message": "request must be a JSON object"})).unwrap();
            out.flush().unwrap();
            continue;
        }

        req_id += 1;
        let msg_type = msg.get("type").and_then(Value::as_str).unwrap_or("predict").to_owned();
        let req_langs: Vec<String> = msg
            .get("languages")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect::<Vec<_>>())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| fallback_all_langs.clone());

        if req_langs != current_langs {
            worker.send_control(ControlOp::SetLanguages(req_langs.clone()));
            current_langs.clone_from(&req_langs);
            langs_gen += 1;
            prev_ctx = None;
            prev_word.clear();
        }

        let reply: Value = match msg_type.as_str() {
            "predict" => {
                if let Some(obj) = msg.as_object_mut() {
                    obj.entry("languages").or_insert_with(|| json!(req_langs));
                }
                match parse_predict(&msg, &lmk_core::Params::default(), Some(&catalog_codes)) {
                    Ok(req) => {
                        let ctx = req.context.clone();
                        let word = taps_literal(&msg);
                        let extending = match prev_ctx.as_deref() {
                            None => true,
                            Some(pc) if !pc.is_empty() => ctx.starts_with(pc),
                            Some(_) => prev_word.is_empty() || word.starts_with(prev_word.as_str()),
                        };
                        if !extending {
                            worker.send_control(ControlOp::ResetRouter);
                            input_gen += 1;
                        }
                        let same_word = prev_ctx.as_deref() == Some(ctx.as_str()) && !word.is_empty();
                        prev_ctx = Some(ctx);
                        prev_word.clone_from(&word);

                        let seq = worker.submit_predict(PredictSubmission {
                            same_word,
                            input_gen,
                            languages_gen: langs_gen,
                            state_key: StateKey::from_eval_id(req_id),
                            word,
                            req,
                        });
                        match sink.wait_reply(ReplyKind::Predict, seq, REQUEST_TIMEOUT) {
                            Ok(v) => v,
                            Err(e) => json!({"type": "error", "message": e}),
                        }
                    }
                    Err(e) => json!({"type": "error", "message": e}),
                }
            }
            "rank" => {
                if let Some(obj) = msg.as_object_mut() {
                    obj.entry("languages").or_insert_with(|| json!(req_langs));
                }
                match parse_rank(&msg, Some(&catalog_codes)) {
                    Ok(req) => {
                        let ctx = req.context.clone();
                        let word = req.words.first().cloned().unwrap_or_default();
                        let extending = match prev_ctx.as_deref() {
                            None => true,
                            Some(pc) if !pc.is_empty() => ctx.starts_with(pc),
                            Some(_) => prev_word.is_empty() || word.starts_with(prev_word.as_str()),
                        };
                        if !extending {
                            worker.send_control(ControlOp::ResetRouter);
                            input_gen += 1;
                        }
                        prev_ctx = Some(ctx);
                        prev_word = word;

                        let seq = worker.submit_rank(input_gen, format!("rank:{req_id}"), req);
                        match sink.wait_reply(ReplyKind::Rank, seq, REQUEST_TIMEOUT) {
                            Ok(v) => v,
                            Err(e) => json!({"type": "error", "message": e}),
                        }
                    }
                    Err(e) => json!({"type": "error", "message": e}),
                }
            }
            "emoji" => {
                let for_message = msg.get("for_message").and_then(Value::as_bool).unwrap_or(false);
                if let Some(obj) = msg.as_object_mut() {
                    obj.entry("languages").or_insert_with(|| json!(req_langs));
                }
                match parse_emoji(&msg, &EmojiParams::default(), Some(&catalog_codes)) {
                    Ok(req) => {
                        let seq = worker.submit_emoji(EmojiSubmission {
                            input_gen,
                            key: format!("emoji:{req_id}"),
                            for_message,
                            req,
                        });
                        match sink.wait_reply(ReplyKind::Emoji, seq, REQUEST_TIMEOUT) {
                            Ok(v) => v,
                            Err(e) => json!({"type": "error", "message": e}),
                        }
                    }
                    Err(e) => json!({"type": "error", "message": e}),
                }
            }
            other => json!({"type": "error", "message": format!("unknown message type {other:?}")}),
        };

        writeln!(out, "{reply}").unwrap();
        out.flush().unwrap();
    }

    worker.shutdown();
}

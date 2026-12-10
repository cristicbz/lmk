//! Worker-thread audio encoder loading and streaming Qwen3-ASR dictation decoding.

use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use lmk_model::container::ContainerError;
use lmk_num::{LossyFrom, SaturatingFrom};
use lmk_search::qwen3;

use super::models::{LoadedEngine, WorkerState};
use crate::protocol::DictationTiming;

/// Completed final dictation result returned from the engine thread to the session.
#[derive(Clone, Debug)]
pub struct DictationFinalResult {
    /// Monotonic dictation request id.
    pub id: u64,
    /// Input field generation active when dictation started.
    pub input_gen: u64,
    /// Decoded final transcript text.
    pub text: String,
    /// Detected or hinted language code, if known.
    pub language: Option<String>,
    /// Stage-level audio and ASR timing metrics.
    pub timing: DictationTiming,
}

#[derive(Clone, Debug)]
pub(crate) enum DictateOp {
    Start {
        id: u64,
        input_gen: u64,
        context: String,
        languages: Vec<String>,
        partial_s: Option<f32>,
        final_prefix: Option<bool>,
    },
    Stop {
        id: u64,
    },
    Cancel {
        id: u64,
    },
}

pub(super) struct AsrBundle {
    pub(super) enc: lmk_model::encoder::AudioEncoder,
    pub(super) decoder: Option<lmk_model::Qwen3Model>,
    pub(super) tok: Arc<lmk_model::Tokenizer>,
    pub(super) prompt: lmk_model::asr::Prompt,
}

pub(super) struct ActiveDictation {
    pub(super) id: u64,
    pub(super) input_gen: u64,
    pub(super) stream: lmk_model::asr::Stream,
    pub(super) started: Instant,
    pub(super) busy_ms: f64,
    pub(super) last_partial: String,
}

pub(super) struct DictateStartArgs<'a> {
    pub(super) id: u64,
    pub(super) input_gen: u64,
    pub(super) context: &'a str,
    pub(super) languages: &'a [String],
    pub(super) partial_s: Option<f32>,
    pub(super) final_prefix: Option<bool>,
}

fn resolve_asr_decoder<'a>(
    decoder: &'a mut Option<lmk_model::Qwen3Model>,
    engine: &'a mut LoadedEngine,
) -> Option<&'a mut lmk_model::Qwen3Model> {
    decoder.as_mut().or_else(|| engine.full_qwen3_mut())
}

impl WorkerState {
    pub(super) fn load_audio_file(
        &mut self,
        path: &Path,
        progress_id: Option<(u64, u64)>,
        aborted: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        // When typing runs on TinyFamily or a remapped model, lazily load the Qwen3-ASR-0.6B decoder too.
        let need_lazy_decoder = !matches!(self.engine, LoadedEngine::Full(_));

        let (tok, lazy_decoder_path): (Arc<lmk_model::Tokenizer>, Option<PathBuf>) = if need_lazy_decoder {
            let dict_dir = self
                .family
                .as_ref()
                .and_then(|f| f.dictation_dir.clone())
                .or_else(|| path.parent().map(Path::to_path_buf))
                .ok_or_else(|| "Dictation requires Qwen3-ASR-0.6B + audio encoder (install in Settings)".to_string())?;
            let model_p = dict_dir.join("model.lmq4");
            let tok_p = dict_dir.join("tokenizer.bin");
            if !model_p.is_file() || !tok_p.is_file() {
                return Err("Dictation requires Qwen3-ASR-0.6B + audio encoder (install in Settings)".to_string());
            }
            let (t, _) = self.get_or_parse_tokenizer(&tok_p)?;
            (t, Some(model_p))
        } else {
            let t =
                self.active_tokenizer.clone().ok_or_else(|| "dictation requires a loaded Qwen3 model".to_string())?;
            (t, None)
        };

        let enc_total = fs::metadata(path).map_err(|e| format!("missing audio encoder {}: {e}", path.display()))?.len();
        let dec_total = lazy_decoder_path
            .as_ref()
            .map(|p| fs::metadata(p).map_err(|e| format!("missing dictation decoder {}: {e}", p.display())))
            .transpose()?
            .map_or(0, |m| m.len());
        let grand_total = enc_total + dec_total;

        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut last_reported: u64 = 0;
        if let Some((id, input_gen)) = progress_id {
            self.sink.on_dictation_loading(id, input_gen, 0.0);
        }
        let enc = match lmk_model::encoder::AudioEncoder::from_reader(BufReader::new(file), &mut |bytes| {
            let loaded = bytes as u64;
            if let Some((id, input_gen)) = progress_id
                && (loaded == enc_total || loaded.saturating_sub(last_reported) >= 8 * 1024 * 1024)
            {
                last_reported = loaded;
                self.sink.on_dictation_loading(id, input_gen, progress_frac(loaded, grand_total));
            }
            !aborted()
        }) {
            Ok(enc) => enc,
            Err(ContainerError::Cancelled) => return Ok(false),
            Err(e) => return Err(format!("audio.lmq4: {e}")),
        };
        if aborted() {
            return Ok(false);
        }

        let decoder = if let Some(dec_path) = lazy_decoder_path {
            let df = File::open(&dec_path).map_err(|e| format!("open {}: {e}", dec_path.display()))?;
            let mut dec = match lmk_model::Qwen3Model::from_reader(BufReader::new(df), qwen3::CAPACITY, &mut |bytes| {
                let loaded = enc_total + bytes as u64;
                if let Some((id, input_gen)) = progress_id
                    && (loaded == grand_total || loaded.saturating_sub(last_reported) >= 16 * 1024 * 1024)
                {
                    last_reported = loaded;
                    self.sink.on_dictation_loading(id, input_gen, progress_frac(loaded, grand_total));
                }
                !aborted()
            }) {
                Ok(dec) => dec,
                Err(ContainerError::Cancelled) => return Ok(false),
                Err(e) => return Err(e.to_string()),
            };
            if aborted() {
                return Ok(false);
            }
            dec.set_threads(self.threads);
            Some(dec)
        } else {
            None
        };

        let prompt = lmk_model::asr::Prompt::new(&tok)?;
        self.asr = Some(Box::new(AsrBundle { enc, decoder, tok, prompt }));
        self.package_audio_path = Some(path.to_path_buf());
        self.dictation_available = true;
        self.dictation_loaded = true;
        self.emit_ready();
        Ok(true)
    }

    pub(super) fn handle_dictate_start(&mut self, args: &DictateStartArgs<'_>, dictate_cancel_id: &AtomicU64) {
        let &DictateStartArgs { id, input_gen, context, languages, partial_s, final_prefix } = args;
        if dictate_cancel_id.load(Ordering::Acquire) != id {
            return;
        }
        if self.asr.is_none() {
            let Some(path) = self.package_audio_path.clone() else {
                self.sink.on_dictation_error(
                    id,
                    input_gen,
                    "Dictation requires Qwen3-ASR-0.6B + audio encoder (install in Settings)".to_string(),
                );
                return;
            };
            let aborted = || dictate_cancel_id.load(Ordering::Acquire) != id;
            match self.load_audio_file(&path, Some((id, input_gen)), &aborted) {
                Ok(true) => {}
                Ok(false) => return,
                Err(e) => {
                    self.sink.on_dictation_error(id, input_gen, e);
                    return;
                }
            }
        }
        if dictate_cancel_id.load(Ordering::Acquire) != id {
            return;
        }
        self.ensure_lexicons(languages);
        let cut = context.char_indices().rev().nth(1999).map_or(0, |(i, _)| i);
        let tail = &context[cut..];
        let detected = if languages.is_empty() {
            let lex = self.engine.lex();
            let codes: Vec<&str> = lex.languages.iter().map(|l| l.code.as_str()).collect();
            (!codes.is_empty()).then(|| lex.detect(tail, &codes, ""))
        } else {
            Some(self.peek_lang(tail, "", languages))
        };
        let hint = detected.filter(|c| lmk_model::asr::language_name(c).is_some());
        let mut cfg = lmk_model::asr::StreamConfig::default();
        if let Some(ps) = partial_s
            && ps.is_finite()
            && ps > 0.0
        {
            cfg.partial_s = ps;
        }
        if let Some(fp) = final_prefix {
            cfg.final_prefix = fp;
        }
        let stream = match lmk_model::asr::Stream::new(cfg, hint.as_deref()) {
            Ok(s) => s,
            Err(e) => {
                self.sink.on_dictation_error(id, input_gen, e);
                return;
            }
        };
        self.active_dictation = Some(ActiveDictation {
            id,
            input_gen,
            stream,
            started: Instant::now(),
            busy_ms: 0.0,
            last_partial: String::new(),
        });
        self.sink.on_dictation_recording(id, input_gen);
    }

    pub(super) fn push_dictation_samples(&mut self, id: u64, samples: &[f32]) {
        if let Some(d) = &mut self.active_dictation
            && d.id == id
            && !samples.is_empty()
        {
            d.stream.push(samples);
        }
    }

    pub(super) fn step_dictation_partial(&mut self, dictate_interrupt_id: &AtomicU64) {
        let Some(d) = self.active_dictation.as_mut() else {
            return;
        };
        let id = d.id;
        if !d.stream.partial_due() || dictate_interrupt_id.load(Ordering::Acquire) != id {
            return;
        }
        let Some(asr) = self.asr.as_deref_mut() else {
            return;
        };
        let AsrBundle { enc, decoder, tok, prompt } = asr;
        let Some(model) = resolve_asr_decoder(decoder, &mut self.engine) else {
            return;
        };
        let input_gen = d.input_gen;
        let t0 = Instant::now();
        let stop = || dictate_interrupt_id.load(Ordering::Acquire) != id;
        let res = d.stream.partial_or_stop(enc, model, tok, prompt, &stop);
        d.busy_ms += t0.elapsed().as_secs_f64() * 1e3;
        if let Some((decoded, _)) = res
            && decoded.text != d.last_partial
        {
            d.last_partial.clone_from(&decoded.text);
            self.sink.on_dictation_partial(id, input_gen, decoded.text);
        }
    }

    pub(super) fn handle_dictate_stop(&mut self, id: u64) {
        if self.active_dictation.as_ref().is_none_or(|d| d.id != id) {
            return;
        }
        let Some(mut active) = self.active_dictation.take() else {
            return;
        };
        let input_gen = active.input_gen;
        let Some(asr) = self.asr.as_deref_mut() else {
            self.sink.on_dictation_error(id, input_gen, "Dictation audio encoder unloaded".to_string());
            return;
        };
        let AsrBundle { enc, decoder, tok, prompt } = asr;
        let Some(model) = resolve_asr_decoder(decoder, &mut self.engine) else {
            self.sink.on_dictation_error(id, input_gen, "Dictation requires Qwen3 decoder".to_string());
            return;
        };
        let t0 = Instant::now();
        let (decoded, st) = active.stream.finish(enc, model, tok, prompt);
        let final_ms = t0.elapsed().as_secs_f64() * 1e3;
        let total_ms = active.started.elapsed().as_secs_f64() * 1e3;
        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        let partials = u32::try_from(active.stream.partials()).unwrap_or(u32::MAX);
        let timing = DictationTiming {
            audio_ms: (f64::from(active.stream.seconds()) * 1000.0).round(),
            final_ms: r2(final_ms),
            total_ms: r2(total_ms),
            partials,
            mel_ms: r2(st.mel_ms),
            conv_ms: r2(st.conv_ms),
            encoder_ms: r2(st.encoder_ms),
            prefill_ms: r2(st.prefill_ms),
            decode_ms: r2(st.decode_ms),
        };
        self.sink.on_dictation_final(DictationFinalResult {
            id,
            input_gen,
            text: decoded.text,
            language: decoded.language,
            timing,
        });
    }
}

fn progress_frac(loaded: u64, total: u64) -> f32 {
    if total > 0 {
        f32::saturating_from((f64::lossy_from(loaded) / f64::lossy_from(total)).clamp(0.0, 1.0))
    } else {
        1.0
    }
}

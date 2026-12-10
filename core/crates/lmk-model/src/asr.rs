//! Dictation on device: Qwen3-ASR's prompt and greedy decoding over the shared text decoder
//! (the keyboard's [`Qwen3Model`]) with the audio encoder's embeddings at the `<|audio_pad|>`
//! placeholders. See `ASR.md`.
//!
//! Prompt (transformers' `apply_transcription_request`, empty system prompt):
//! `<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>` + one `<|audio_pad|>`
//! per audio position + `<|audio_end|><|im_end|>\n<|im_start|>assistant\n` + (with a language
//! hint) `language <Name><asr_text>`. The answer ends at `<|im_end|>` or `<|endoftext|>`.

use std::sync::OnceLock;
use std::time::Instant;

use lmk_num::{LossyFrom, SaturatingFrom};

use crate::lm_api::LanguageModel;
use crate::model::{Qwen3Model, Snapshot};
use crate::tokenizer::Tokenizer;

/// ISO code → the name Qwen3-ASR was trained with in `language <Name><asr_text>` (its 30
/// languages; the server's `ASR_LANGUAGE_NAMES`).
pub const LANGUAGES: [(&str, &str); 30] = [
    ("ar", "Arabic"),
    ("yue", "Cantonese"),
    ("zh", "Chinese"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("nl", "Dutch"),
    ("en", "English"),
    ("fil", "Filipino"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("de", "German"),
    ("el", "Greek"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("mk", "Macedonian"),
    ("ms", "Malay"),
    ("fa", "Persian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("es", "Spanish"),
    ("sv", "Swedish"),
    ("th", "Thai"),
    ("tr", "Turkish"),
    ("vi", "Vietnamese"),
];

/// Returns the English language name for a supported ISO code.
pub fn language_name(code: &str) -> Option<&'static str> {
    LANGUAGES.iter().find(|(c, _)| *c == code).map(|(_, n)| *n)
}

/// Maps a language name (case-insensitive) back to its ISO code.
pub fn language_code(name: &str) -> Option<&'static str> {
    let n = name.trim();
    LANGUAGES.iter().find(|(_, x)| x.eq_ignore_ascii_case(n)).map(|(c, _)| *c)
}

/// Generation cap for `seconds` of audio (the server's `max_new_tokens`).
pub fn max_new_tokens(seconds: f32) -> usize {
    usize::saturating_from(24.0 + 12.0 * seconds)
}

/// Token ids of the prompt around the audio placeholders.
#[derive(Clone, Debug)]
pub struct Prompt {
    /// Placeholder `<|audio_pad|>` token id.
    pub audio_pad: u32,
    /// Tag `<asr_text>` token id separating language prefix from transcript.
    pub asr_text: u32,
    /// End-of-turn / EOS token ids (`<|endoftext|>`, `<|im_end|>`).
    pub eos: [u32; 2],
    /// up to and including `<|audio_start|>`
    pub pre: Vec<u32>,
    /// from `<|audio_end|>` to the assistant header (no language)
    pub post: Vec<u32>,
}

impl Prompt {
    /// Resolves special ASR prompt tokens from `tok`.
    pub fn new(tok: &Tokenizer) -> Result<Self, String> {
        let id = |s: &str| tok.token_id(s.as_bytes()).ok_or_else(|| format!("tokenizer has no {s}"));
        let enc = |s: &str| {
            let mut v = Vec::new();
            tok.encode_into(s, true, &mut v);
            v
        };
        Ok(Self {
            audio_pad: id("<|audio_pad|>")?,
            asr_text: id("<asr_text>")?,
            eos: [id("<|endoftext|>")?, id("<|im_end|>")?],
            pre: enc("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>"),
            post: enc("<|audio_end|><|im_end|>\n<|im_start|>assistant\n"),
        })
    }

    /// `language <Name><asr_text>` for a hint (ISO code) Qwen3-ASR knows, else nothing.
    pub fn language(&self, tok: &Tokenizer, code: Option<&str>) -> Vec<u32> {
        let Some(name) = code.and_then(language_name) else { return Vec::new() };
        let mut v = Vec::new();
        tok.encode_into(&format!("language {name}"), false, &mut v);
        v.push(self.asr_text);
        v
    }

    /// The full prompt for `n_audio` positions: (tokens, index of the first audio position).
    pub fn ids(&self, n_audio: usize, lang: &[u32]) -> (Vec<u32>, usize) {
        let mut v = self.pre.clone();
        let at = v.len();
        v.extend(std::iter::repeat_n(self.audio_pad, n_audio));
        v.extend_from_slice(&self.post);
        v.extend_from_slice(lang);
        (v, at)
    }
}

/// One greedy decode.
#[derive(Clone, Debug, Default)]
pub struct Decoded {
    /// the whole answer: the forced prefix + the generated tokens (no end token)
    pub ids: Vec<u32>,
    /// Decoded UTF-8 transcript text (with repetition cleanup applied).
    pub text: String,
    /// ISO code (the hint, or what the model printed in `language X<asr_text>`)
    pub language: Option<String>,
    /// Input prompt tokens including audio placeholder positions.
    pub prompt_tokens: usize,
    /// Generated tokens excluding EOS.
    pub new_tokens: usize,
    /// Prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Token-by-token decode duration in milliseconds.
    pub decode_ms: f64,
}

/// Greedy transcription of `audio` (`[n][hidden]` encoder output) with an optional language
/// hint and a forced answer prefix (`prefix`: answer tokens after the language header).
/// Runs on `model` with the full head on (restored afterwards); the KV is the model's own
/// arena chain, dropped with the returned snapshots.
pub fn transcribe(
    model: &mut Qwen3Model,
    tok: &Tokenizer,
    prompt: &Prompt,
    audio: &[f32],
    language: Option<&str>,
    prefix: &[u32],
    max_new: usize,
) -> Decoded {
    let d = model.config().hidden;
    let n_audio = audio.len() / d;
    let lang = prompt.language(tok, language);
    let (mut ids, at) = prompt.ids(n_audio, &lang);
    let prompt_tokens = ids.len();
    ids.extend_from_slice(prefix);
    let was_full = model.full_head();
    model.set_full_head(true);
    let t0 = now_ms();
    let (mut snap, mut next): (Snapshot, u32) = model.prefill_embeds_argmax(&ids, at, audio, None);
    let t1 = now_ms();
    let mut generated = Vec::new();
    loop {
        if prompt.eos.contains(&next) || generated.len() >= max_new {
            break;
        }
        generated.push(next);
        (snap, next) = model.prefill_argmax(&[next], Some(&snap));
    }
    let t2 = now_ms();
    model.set_full_head(was_full);
    let mut answer = prefix.to_vec();
    answer.extend_from_slice(&generated);
    let (text, detected) = parse_answer(tok, prompt, &answer, !lang.is_empty());
    Decoded {
        language: language.filter(|c| language_name(c).is_some()).map(str::to_string).or(detected),
        ids: answer,
        text,
        prompt_tokens,
        new_tokens: generated.len(),
        prefill_ms: t1 - t0,
        decode_ms: t2 - t1,
    }
}

/// The transcript of an answer: the text after `<asr_text>` (when the model printed the
/// language header itself, also the language it named), the repetition fix, trimmed.
pub fn parse_answer(tok: &Tokenizer, prompt: &Prompt, ids: &[u32], forced: bool) -> (String, Option<String>) {
    let (head, body) = if forced {
        (&[][..], ids)
    } else if let Some(i) = ids.iter().position(|&t| t == prompt.asr_text) {
        (&ids[..i], &ids[i + 1..])
    } else {
        (&[][..], ids)
    };
    let mut lang = None;
    if !head.is_empty() {
        let h = String::from_utf8_lossy(&tok.decode_bytes(head)).into_owned();
        if let Some(name) = h.trim().strip_prefix("language") {
            lang = language_code(name).map(str::to_string);
        }
    }
    let raw = String::from_utf8_lossy(&tok.decode_bytes(body)).into_owned();
    (fix_repetitions(raw.trim(), 20), lang)
}

/// transformers' `_detect_and_fix_repetitions` (Qwen3-ASR's `parse_output`): a single
/// character repeated more than `threshold` times becomes one, and a pattern of up to 20
/// characters repeated `threshold` or more times in a row becomes one copy.
pub fn fix_repetitions(text: &str, threshold: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let threshold = threshold.max(1);
    // (1) runs of one character
    let mut s: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let mut j = i;
        while j < chars.len() && chars[j] == chars[i] {
            j += 1;
        }
        if j - i > threshold {
            s.push(chars[i]);
        } else {
            s.extend_from_slice(&chars[i..j]);
        }
        i = j;
    }
    // (2) repeated patterns (the recursion on the rest after a collapsed run is the outer loop)
    let mut out: Vec<char> = Vec::with_capacity(s.len());
    let mut rest: &[char] = &s;
    'outer: loop {
        let n = rest.len();
        let mut i = 0;
        while n >= 2 * threshold && i <= n - 2 * threshold {
            for k in 1..=20usize {
                if i + k * threshold > n {
                    break;
                }
                let pat = &rest[i..i + k];
                if (1..threshold).all(|r| &rest[i + r * k..i + (r + 1) * k] == pat) {
                    let mut end = i + threshold * k;
                    while end + k <= n && &rest[end..end + k] == pat {
                        end += k;
                    }
                    out.extend_from_slice(pat);
                    rest = &rest[end..];
                    continue 'outer;
                }
            }
            out.push(rest[i]);
            i += 1;
        }
        out.extend_from_slice(&rest[i..]);
        break;
    }
    out.into_iter().collect()
}

// Monotonic milliseconds since first measurement.
fn now_ms() -> f64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

// ------------------------------------------------------------------------------- streaming

/// Streaming dictation configuration knobs.
#[derive(Clone, Debug)]
pub struct StreamConfig {
    /// decode again after this much new audio (seconds)
    pub partial_s: f32,
    /// the first partial once there is this much audio
    pub first_partial_s: f32,
    /// the first partials decode from scratch
    pub unfixed_chunks: usize,
    /// tokens of the previous answer that are decoded again
    pub unfixed_tokens: usize,
    /// the final reuses the last partial like a partial does (`true`) or decodes the whole
    /// answer (`false`, the server's default `final_mode = "full"`)
    pub final_prefix: bool,
    /// Maximum buffered audio duration in seconds.
    pub max_s: f32,
    /// at most this share of real time goes to partials: the next one waits for
    /// `last partial's duration / max_duty` of new audio when that is longer than `partial_s`
    /// (a slow device gets fewer partials instead of a worker that never rests)
    pub max_duty: f32,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            partial_s: 1.0,
            first_partial_s: 0.6,
            unfixed_chunks: 2,
            unfixed_tokens: 15,
            final_prefix: false,
            max_s: 60.0,
            max_duty: 0.6,
        }
    }
}

impl StreamConfig {
    /// Validates streaming knobs so `partial_due` / `push` cannot spin or overflow.
    pub fn validate(&self) -> Result<(), String> {
        if !self.partial_s.is_finite() || self.partial_s <= 0.0 {
            return Err(format!("invalid partial_s {}: must be finite and > 0", self.partial_s));
        }
        if !self.first_partial_s.is_finite() || self.first_partial_s <= 0.0 {
            return Err(format!("invalid first_partial_s {}: must be finite and > 0", self.first_partial_s));
        }
        if !self.max_s.is_finite() || self.max_s <= 0.0 || self.max_s > 3600.0 {
            return Err(format!("invalid max_s {}: must be finite and in (0, 3600]", self.max_s));
        }
        if !self.max_duty.is_finite() || self.max_duty < 0.0 {
            return Err(format!("invalid max_duty {}: must be finite and >= 0", self.max_duty));
        }
        Ok(())
    }
}

/// Timing of one decode of a stream (ms).
#[derive(Clone, Debug, Default)]
pub struct StreamTiming {
    /// Mel spectrogram computation duration (ms).
    pub mel_ms: f64,
    /// Audio CNN encoder duration (ms).
    pub conv_ms: f64,
    /// Audio transformer encoder duration (ms).
    pub encoder_ms: f64,
    /// prefill of the completed windows' audio positions (new ones only)
    pub base_ms: f64,
    /// Decoder prefill duration (ms).
    pub prefill_ms: f64,
    /// Decoder greedy generation duration (ms).
    pub decode_ms: f64,
    /// Prompt length in tokens.
    pub prompt_tokens: usize,
    /// Reused forced-prefix token count.
    pub prefix_tokens: usize,
    /// Newly sampled tokens in this pass.
    pub new_tokens: usize,
}

/// Samples of new audio before the next partial: the first after `first_partial_s`, then every
/// `partial_s`, or `last_ms / max_duty` when that is longer (16 kHz).
pub fn partial_gap(cfg: &StreamConfig, first: bool, last_ms: f64) -> usize {
    let raw_need = if first { cfg.first_partial_s } else { cfg.partial_s };
    let need = if raw_need.is_finite() && raw_need > 0.0 { f64::from(raw_need) } else { 1.0 };
    let duty = if cfg.max_duty.is_finite() && cfg.max_duty > 0.0 && !first && last_ms.is_finite() && last_ms > 0.0 {
        last_ms / 1000.0 / f64::from(cfg.max_duty)
    } else {
        0.0
    };
    usize::saturating_from((need.max(duty) * 16_000.0).round()).max(1)
}

/// One dictation: audio comes in with [`Stream::push`]; [`Stream::partial`] decodes the audio so
/// far when a partial is due, [`Stream::finish`] gives the final. All the work on the audio is
/// incremental and exact (the final equals a one-shot [`transcribe`] of the whole clip):
///
/// * log-mel frames are computed once their 400-sample window is complete (the last frames,
///   which see the reflect padding, are recomputed); the clip-wide floor (`max - 8`) is applied
///   at encode time;
/// * the CNN output of each complete 1 s chunk is kept, valid while the floor does not change
///   any of its frames;
/// * the encoder output of each complete 8 s attention window is kept (attention never crosses
///   a window, everything else is per position); only the current window is re-encoded;
/// * the decoder's KV of the prompt head and of the complete windows' audio positions is kept
///   (causal: later positions never change it); a decode prefills the current window's
///   positions, the prompt tail, the language header and the forced prefix on top of it.
#[derive(Debug)]
pub struct Stream {
    /// Active streaming configuration.
    pub cfg: StreamConfig,
    language: Option<String>,
    pcm: Vec<f32>,
    // un-floored log10 mel rows `[frame][mels]` of the final frames
    raw: Vec<f32>,
    raw_final: usize,
    // per complete chunk: (CNN output `[13][d]`, its frames' min raw value, the floor used)
    chunks: Vec<(Vec<f32>, f32, f32)>,
    // per complete window: encoder output `[104][out]` and the number of chunks it covers
    windows: Vec<Vec<f32>>,
    // decoder snapshot after the prompt head + the complete windows' audio positions, and the
    // number of windows it holds
    base: Option<(Snapshot, usize)>,
    ids: Vec<u32>,
    partials: usize,
    decoded_at: usize,
    // duration of the last partial (ms)
    last_partial_ms: f64,
    // reusable audio-encoder workspace shared across chunks, layers, and partial/final decodes
    scratch: crate::encoder::EncoderScratch,
    /// Set once [`Stream::finish`] has been called to halt further partials.
    pub stopped: bool,
}

impl Stream {
    /// Creates an incremental transcription stream with validated config and optional language hint.
    pub fn new(cfg: StreamConfig, language: Option<&str>) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            language: language.filter(|c| language_name(c).is_some()).map(str::to_string),
            pcm: Vec::new(),
            raw: Vec::new(),
            raw_final: 0,
            chunks: Vec::new(),
            windows: Vec::new(),
            base: None,
            ids: Vec::new(),
            partials: 0,
            decoded_at: 0,
            last_partial_ms: 0.0,
            scratch: crate::encoder::EncoderScratch::default(),
            stopped: false,
        })
    }

    /// Normalized ISO language hint, if recognised.
    pub fn language(&self) -> Option<&str> {
        self.language.as_deref()
    }

    /// Audio so far, seconds.
    pub fn seconds(&self) -> f32 {
        f32::lossy_from(self.pcm.len()) / 16_000.0
    }

    /// Number of completed partial decodes so far.
    pub fn partials(&self) -> usize {
        self.partials
    }

    /// 16 kHz mono samples; past `max_s` the rest is dropped (returns false: the cap is reached).
    pub fn push(&mut self, pcm: &[f32]) -> bool {
        let cap = if self.cfg.max_s.is_finite() && self.cfg.max_s > 0.0 {
            usize::saturating_from(f64::from(self.cfg.max_s) * 16_000.0)
        } else {
            0
        };
        let take = pcm.len().min(cap.saturating_sub(self.pcm.len()));
        self.pcm.extend_from_slice(&pcm[..take]);
        self.pcm.len() < cap
    }

    /// Whether a partial is due (enough new audio since the last decode).
    pub fn partial_due(&self) -> bool {
        let gap = self.partial_gap().max(1);
        !self.stopped && self.pcm.len() >= self.decoded_at.saturating_add(gap)
    }

    // New samples the next partial waits for: `first_partial_s`, then `partial_s`, stretched
    // so partials take at most `max_duty` of real time.
    fn partial_gap(&self) -> usize {
        partial_gap(&self.cfg, self.decoded_at == 0, self.last_partial_ms)
    }

    // The decoder embeddings of all the audio so far (completed windows from the cache).
    fn encode(&mut self, enc: &crate::encoder::AudioEncoder, t: &mut StreamTiming) -> (Vec<f32>, usize) {
        use crate::encoder::post_cnn_len;
        use crate::mel::{CHUNK_FRAMES, HOP, N_FFT};
        let mels = enc.cfg.mels;
        let d = enc.cfg.d_model;
        let t0 = now_ms();
        let frames = enc.mel.frames(self.pcm.len());
        // final frames: the whole window inside the real audio
        let fin = if self.pcm.len() >= N_FFT / 2 { ((self.pcm.len() - N_FFT / 2) / HOP).min(frames) } else { 0 };
        let fin = if self.pcm.len() < enc.cfg.min_samples { 0 } else { fin };
        if fin > self.raw_final {
            let mut rows = Vec::new();
            enc.mel.raw_frames(&self.pcm, self.raw_final, fin, &mut rows);
            self.raw.extend_from_slice(&rows);
            self.raw_final = fin;
        }
        let mut raw = self.raw[..self.raw_final.min(frames) * mels].to_vec();
        if frames > self.raw_final {
            enc.mel.raw_frames(&self.pcm, self.raw_final, frames, &mut raw);
        }
        let (mel, padded) = enc.mel.finish(&raw);
        let floor = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
        let t1 = now_ms();
        // CNN: complete chunks from the cache while the floor leaves their frames alone
        let full = frames / CHUNK_FRAMES;
        let nchunks = padded / CHUNK_FRAMES;
        for c in 0..full {
            let ok = self.chunks.get(c).is_some_and(|&(_, mn, fl)| fl == floor || (mn >= fl && mn >= floor));
            if !ok {
                // (a changed floor invalidates this chunk and every window over it)
                self.chunks.truncate(c);
                self.windows.truncate(c / 8);
                if let Some((_, w)) = &self.base
                    && *w > c / 8
                {
                    self.base = None;
                }
                let x = enc.conv_chunks_with_scratch(&mel, padded, frames, c..c + 1, &mut self.scratch);
                let mn = raw[c * CHUNK_FRAMES * mels..(c + 1) * CHUNK_FRAMES * mels]
                    .iter()
                    .copied()
                    .fold(f32::INFINITY, f32::min);
                self.chunks.push((x, mn, floor));
            }
        }
        let tail_conv = enc.conv_chunks_with_scratch(&mel, padded, frames, full..nchunks, &mut self.scratch);
        let t2 = now_ms();
        // transformer: complete windows from the cache, the rest now
        let per_win = 8;
        let n_tok = crate::encoder::audio_tokens(frames);
        let wins = enc.windows(frames, n_tok);
        let full_wins = if frames >= CHUNK_FRAMES { full / per_win } else { 0 };
        while self.windows.len() < full_wins {
            let w = self.windows.len();
            let x: Vec<f32> =
                self.chunks[w * per_win..(w + 1) * per_win].iter().flat_map(|c| c.0.iter().copied()).collect();
            let n = x.len() / d;
            self.windows.push(enc.transformer_with_scratch(x, &[(0, n)], &mut self.scratch));
        }
        let mut rest: Vec<f32> = self.chunks[full_wins * per_win..].iter().flat_map(|c| c.0.iter().copied()).collect();
        rest.extend_from_slice(&tail_conv);
        let n_rest = rest.len() / d;
        debug_assert_eq!(full_wins * per_win * post_cnn_len(CHUNK_FRAMES) + n_rest, n_tok);
        let rest_wins: Vec<(usize, usize)> = wins
            .iter()
            .filter(|&&(s, _)| s >= full_wins * per_win * post_cnn_len(CHUNK_FRAMES))
            .map(|&(s, l)| (s - full_wins * per_win * post_cnn_len(CHUNK_FRAMES), l))
            .collect();
        let tail =
            if n_rest > 0 { enc.transformer_with_scratch(rest, &rest_wins, &mut self.scratch) } else { Vec::new() };
        let t3 = now_ms();
        t.mel_ms += t1 - t0;
        t.conv_ms += t2 - t1;
        t.encoder_ms += t3 - t2;
        (tail, full_wins)
    }

    // One decode of all the audio so far: `prefix` forced after the language header. `cancel`
    // is polled between the phases and the generated tokens (`None`: stopped; the work on the
    // audio done so far stays cached).
    fn decode(
        &mut self,
        enc: &crate::encoder::AudioEncoder,
        model: &mut Qwen3Model,
        tok: &Tokenizer,
        prompt: &Prompt,
        prefix: &[u32],
        cancel: &dyn Fn() -> bool,
    ) -> Option<(Decoded, StreamTiming)> {
        let mut t = StreamTiming::default();
        let (tail, full_wins) = self.encode(enc, &mut t);
        if cancel() {
            return None;
        }
        let was_full = model.full_head();
        model.set_full_head(true);
        let hidden = model.config().hidden;
        // the decoder base: prompt head + complete windows
        let t0 = now_ms();
        let (mut base, mut have) = match self.base.take() {
            Some((s, w)) if w <= full_wins => (Some(s), w),
            _ => (None, 0),
        };
        if base.is_none() {
            base = Some(model.prefill_kv(&prompt.pre, None));
        }
        while have < full_wins {
            let e = &self.windows[have];
            let toks = vec![prompt.audio_pad; e.len() / hidden];
            base = Some(model.prefill_embeds_kv(&toks, 0, e, base.as_ref()));
            have += 1;
        }
        let base = base.expect("base");
        self.base = Some((base.clone(), have));
        let t1 = now_ms();
        if cancel() {
            model.set_full_head(was_full);
            return None;
        }
        let lang = prompt.language(tok, self.language.as_deref());
        let mut toks = vec![prompt.audio_pad; tail.len() / hidden];
        toks.extend_from_slice(&prompt.post);
        toks.extend_from_slice(&lang);
        let prompt_tokens = base.len() + toks.len();
        toks.extend_from_slice(prefix);
        let (mut snap, mut next) = model.prefill_embeds_argmax(&toks, 0, &tail, Some(&base));
        let t2 = now_ms();
        let secs = self.seconds();
        let budget = max_new_tokens(secs).saturating_sub(prefix.len()) + 8;
        let mut generated = Vec::new();
        loop {
            if cancel() {
                model.set_full_head(was_full);
                return None;
            }
            if prompt.eos.contains(&next) || generated.len() >= budget {
                break;
            }
            generated.push(next);
            (snap, next) = model.prefill_argmax(&[next], Some(&snap));
        }
        let t3 = now_ms();
        model.set_full_head(was_full);
        let mut answer = prefix.to_vec();
        answer.extend_from_slice(&generated);
        let (text, detected) = parse_answer(tok, prompt, &answer, !lang.is_empty());
        t.base_ms = t1 - t0;
        t.prefill_ms = t2 - t1;
        t.decode_ms = t3 - t2;
        t.prompt_tokens = prompt_tokens;
        t.prefix_tokens = prefix.len();
        t.new_tokens = generated.len();
        let d = Decoded {
            ids: answer,
            text,
            language: self.language.clone().or(detected),
            prompt_tokens,
            new_tokens: generated.len(),
            prefill_ms: t.prefill_ms,
            decode_ms: t.decode_ms,
        };
        Some((d, t))
    }

    // The forced start of the next decode (the server's `next_prefix`): none without a
    // language hint or for the first `unfixed_chunks` decodes; else the last answer minus its
    // last `unfixed_tokens` tokens, cut back to a whole character.
    fn next_prefix(&self, tok: &Tokenizer) -> Vec<u32> {
        if self.language.is_none() || self.partials < self.cfg.unfixed_chunks || self.ids.is_empty() {
            return Vec::new();
        }
        let mut end = self.ids.len().saturating_sub(self.cfg.unfixed_tokens);
        while end > 0 && std::str::from_utf8(&tok.decode_bytes(&self.ids[..end])).is_err() {
            end -= 1;
        }
        self.ids[..end].to_vec()
    }

    /// A partial transcript of the audio so far (call when [`Stream::partial_due`]).
    pub fn partial(
        &mut self,
        enc: &crate::encoder::AudioEncoder,
        model: &mut Qwen3Model,
        tok: &Tokenizer,
        prompt: &Prompt,
    ) -> (Decoded, StreamTiming) {
        self.partial_or_stop(enc, model, tok, prompt, &|| false).expect("not cancelled")
    }

    /// [`Stream::partial`] that gives up when `cancel()` turns true (polled between its phases
    /// and tokens: the user stopped, the final is wanted at once); `None` then, and the partial
    /// does not count.
    pub fn partial_or_stop(
        &mut self,
        enc: &crate::encoder::AudioEncoder,
        model: &mut Qwen3Model,
        tok: &Tokenizer,
        prompt: &Prompt,
        cancel: &dyn Fn() -> bool,
    ) -> Option<(Decoded, StreamTiming)> {
        let n = self.pcm.len();
        let prefix = self.next_prefix(tok);
        let t0 = now_ms();
        let (d, t) = self.decode(enc, model, tok, prompt, &prefix, cancel)?;
        self.last_partial_ms = now_ms() - t0;
        self.ids.clone_from(&d.ids);
        self.partials += 1;
        self.decoded_at = n;
        Some((d, t))
    }

    /// The final transcript (after stop): a full decode, or with `final_prefix` the last
    /// partial's answer reused like a partial does.
    pub fn finish(
        &mut self,
        enc: &crate::encoder::AudioEncoder,
        model: &mut Qwen3Model,
        tok: &Tokenizer,
        prompt: &Prompt,
    ) -> (Decoded, StreamTiming) {
        self.stopped = true;
        if self.pcm.len() < 1600 {
            return (Decoded { language: self.language.clone(), ..Decoded::default() }, StreamTiming::default());
        }
        let prefix = if self.cfg.final_prefix { self.next_prefix(tok) } else { Vec::new() };
        self.decode(enc, model, tok, prompt, &prefix, &|| false).expect("not cancelled")
    }
}

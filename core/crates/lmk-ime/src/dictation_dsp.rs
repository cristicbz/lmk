//! Dictation audio DSP and transcript insertion formatting.

use lmk_core::unicode::is_continua;
use lmk_num::{LossyFrom, SaturatingFrom};
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::client_text::{auto_cap_at, is_space as is_js_space, upper_char};

// Target sample rate for ASR dictation (16 kHz mono).
pub(crate) const DICTATION_RATE: u32 = 16_000;

// Maximum recording duration in milliseconds (60 s).
pub(crate) const MAX_DICTATION_MS: u64 = 60_000;

// Streaming band-limited resampler (Blackman-windowed sinc, cut off slightly below the output
// Nyquist frequency; weights renormalised per output sample so DC passes unchanged).
#[derive(Clone, Debug)]
pub(crate) struct Resampler {
    in_rate: u32,
    ratio: f64,
    half: usize,
    fc: f64,
    buf: Vec<f32>,
    len: usize,
    pos: f64,
    pass: bool,
}

impl Resampler {
    // Creates a streaming resampler from `in_rate` Hz to `out_rate` Hz.
    // Panics if either sample rate is 0.
    pub(crate) fn new(in_rate: u32, out_rate: u32) -> Self {
        assert!(in_rate > 0 && out_rate > 0, "sample rates must be > 0");
        let ratio = f64::from(in_rate) / f64::from(out_rate);
        let pass = (ratio - 1.0).abs() < 1e-9;
        let r = ratio.max(1.0);
        let fc = 0.45 / r;
        let half = usize::saturating_from((8.0 * r).ceil());
        let buf = vec![0.0_f32; 4096.max(4 * half)];
        Self { in_rate, ratio, half, fc, buf, len: half, pos: f64::lossy_from(half), pass }
    }

    // Input sample rate in Hz.
    pub(crate) fn in_rate(&self) -> u32 {
        self.in_rate
    }

    // Resets internal history and phase to the initial state.
    pub(crate) fn reset(&mut self) {
        self.buf.fill(0.0);
        self.len = self.half;
        self.pos = f64::lossy_from(self.half);
    }

    // Resamples a chunk of `f32` audio samples, maintaining phase and filter history across calls.
    pub(crate) fn process(&mut self, x: &[f32]) -> Vec<f32> {
        if self.pass {
            return x.to_vec();
        }
        if x.is_empty() {
            return Vec::new();
        }
        if self.len + x.len() > self.buf.len() {
            let new_len = (self.buf.len() * 2).max(self.len + x.len());
            self.buf.resize(new_len, 0.0);
        }
        self.buf[self.len..self.len + x.len()].copy_from_slice(x);
        self.len += x.len();

        let est = ((f64::lossy_from(self.len) - f64::lossy_from(self.half) - self.pos) / self.ratio).ceil();
        let cap = if est > 0.0 { usize::saturating_from(est) + 1 } else { 0 };
        let mut out = Vec::with_capacity(cap);
        let tw = 2.0 * std::f64::consts::PI * self.fc;
        let half_f = f64::lossy_from(self.half);

        while self.pos + half_f < f64::lossy_from(self.len) {
            let c = usize::saturating_from(self.pos.floor());
            let k_start = (c + 1).saturating_sub(self.half);
            let k_end = (c + self.half).min(self.len - 1);
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            for k in k_start..=k_end {
                let d = self.pos - f64::lossy_from(k);
                let u = d / half_f;
                if u <= -1.0 || u >= 1.0 {
                    continue;
                }
                let w = 0.42 + 0.5 * (std::f64::consts::PI * u).cos() + 0.08 * (2.0 * std::f64::consts::PI * u).cos();
                let sinc = if d == 0.0 { 1.0 } else { (tw * d).sin() / (tw * d) };
                let h = sinc * w;
                acc += f64::from(self.buf[k]) * h;
                wsum += h;
            }
            out.push(if wsum == 0.0 { 0.0 } else { f32::saturating_from(acc / wsum) });
            self.pos += self.ratio;
        }

        let drop = usize::saturating_from(self.pos.floor()).saturating_sub(self.half);
        if drop > 0 {
            self.buf.copy_within(drop..self.len, 0);
            self.len -= drop;
            self.pos -= f64::lossy_from(drop);
        }
        out
    }

    // Convenience wrapper for `i16` PCM input (e.g. Android `AudioRecord` `ShortArray`).
    pub(crate) fn process_i16(&mut self, pcm: &[i16]) -> Vec<f32> {
        let floats = i16_to_f32(pcm);
        if self.pass { floats } else { self.process(&floats) }
    }

    // Drains the remaining filter tail by feeding `half` zero samples, then resets the resampler.
    pub(crate) fn flush(&mut self) -> Vec<f32> {
        if self.pass {
            return Vec::new();
        }
        let zeros = vec![0.0_f32; self.half];
        let tail = self.process(&zeros);
        self.reset();
        tail
    }
}

/// Converts `f32` samples in `[-1.0, 1.0]` to clamped `i16` PCM (matching JS `floatToInt16`).
#[cfg(feature = "testing")]
pub fn float_to_i16(x: &[f32]) -> Vec<i16> {
    x.iter()
        .map(|&s| {
            let v = if s.is_nan() { 0.0 } else { f64::from(s).clamp(-1.0, 1.0) };
            let scaled = if v < 0.0 { v * 32768.0 } else { v * 32767.0 };
            i16::saturating_from((scaled + 0.5).floor())
        })
        .collect()
}

// Converts `i16` PCM samples to `f32` in `[-1.0, 1.0)`.
pub(crate) fn i16_to_f32(x: &[i16]) -> Vec<f32> {
    x.iter().map(|&v| f32::from(v) / 32768.0).collect()
}

// Root-mean-square amplitude of `i16` PCM samples normalized to `[-1.0, 1.0]` (`0.0` when empty).
pub(crate) fn rms_i16(x: &[i16]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = x
        .iter()
        .map(|&v| {
            let f = f64::from(v) / 32768.0;
            f * f
        })
        .sum();
    f32::saturating_from((sum_sq / f64::lossy_from(x.len())).sqrt())
}

// Meter position in `[0.0, 1.0]` for an RMS level (`-55 dBFS -> 0.0`, `-12 dBFS -> 1.0`).
pub(crate) fn level_to_meter(rms_level: f32) -> f32 {
    let clamped = f64::from(rms_level).max(1e-7);
    let db = 20.0 * clamped.log10();
    f32::saturating_from(((db + 55.0) / 43.0).clamp(0.0, 1.0))
}

// ---------------------------------------------------------------------------- insertion

// Formatted transcript ready for insertion between `before` and `after`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TranscriptInsert {
    // `" "` or `""`: the space before the transcript.
    pub(crate) lead: String,
    // Normalised, case-adjusted transcript text.
    pub(crate) text: String,
    // `" "` or `""`: the space after the transcript.
    pub(crate) trail: String,
    // A space already follows the caret: the caret moves past it instead (no double spaces).
    pub(crate) skip_space: bool,
    // Ends without sentence punctuation: a typed `,` may take the auto-inserted space's place.
    pub(crate) auto_space: bool,
}

#[inline]
fn is_opener(c: char) -> bool {
    is_js_space(c) || matches!(c, '(' | '[' | '{' | '"' | '“' | '„' | '‘' | '‚' | '«' | '¿' | '¡' | '/')
}

#[inline]
fn is_closer(c: char) -> bool {
    matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '…' | ')' | ']' | '}' | '"' | '”' | '’' | '»')
}

#[inline]
fn is_title_word(text: &str) -> bool {
    let mut chars = text.chars();
    let (Some(c0), Some(c1)) = (chars.next(), chars.next()) else {
        return false;
    };
    c0.general_category() == GeneralCategory::UppercaseLetter
        && c1.general_category() == GeneralCategory::LowercaseLetter
}

// Formats `raw` dictation transcript for insertion between `before` and `after` (text around the
// caret).
pub(crate) fn format_transcript(
    raw: &str,
    before: &str,
    after: &str,
    language: Option<&str>,
) -> Option<TranscriptInsert> {
    let mut text = String::with_capacity(raw.len());
    let mut in_space = false;
    for c in raw.nfc() {
        if is_js_space(c) {
            if !text.is_empty() {
                in_space = true;
            }
        } else {
            if in_space {
                text.push(' ');
                in_space = false;
            }
            text.push(c);
        }
    }
    if text.is_empty() {
        return None;
    }

    let first = text.chars().next()?;
    let last_before = before.chars().next_back();
    let continua = is_continua(first)
        && last_before.is_none_or(|c| {
            is_continua(c) || c.general_category_group() == GeneralCategoryGroup::Punctuation || is_js_space(c)
        });
    let lead =
        if before.is_empty() || last_before.is_some_and(is_opener) || is_closer(first) || continua { "" } else { " " };

    let mut head = String::with_capacity(before.len() + lead.len());
    head.push_str(before);
    head.push_str(lead);
    if auto_cap_at(&head, head.len()) {
        let mut out = String::with_capacity(text.len() + 2);
        out.push(upper_char(first));
        out.push_str(&text[first.len_utf8()..]);
        text = out;
    } else if language != Some("de") && is_title_word(&text) {
        let mut out: String = first.to_lowercase().collect();
        out.push_str(&text[first.len_utf8()..]);
        text = out;
    }

    let last = text.chars().next_back()?;
    let skip_space = after.starts_with(' ');
    let first_after = after.chars().next();
    let trail = if skip_space || first_after.is_some_and(|c| is_js_space(c) || is_closer(c)) || is_continua(last) {
        ""
    } else {
        " "
    };
    let auto_space = !matches!(last, '.' | '!' | '?' | '…' | '。' | '！' | '？');

    Some(TranscriptInsert { lead: lead.to_owned(), text, trail: trail.to_owned(), skip_space, auto_space })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHUNK_SAMPLES: usize = 3_200;

    fn rms(x: &[f32]) -> f32 {
        if x.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        f32::saturating_from((sum_sq / f64::lossy_from(x.len())).sqrt())
    }

    fn sine(rate: u32, freq: f64, seconds: f64, amp: f64) -> Vec<f32> {
        let n = usize::saturating_from((f64::from(rate) * seconds).round());
        (0..n)
            .map(|i| {
                f32::saturating_from(
                    amp * (2.0 * std::f64::consts::PI * freq * f64::lossy_from(i) / f64::from(rate)).sin(),
                )
            })
            .collect()
    }

    fn amplitude(x: &[f32], rate: u32, freq: f64) -> f64 {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &v) in x.iter().enumerate() {
            let ph = 2.0 * std::f64::consts::PI * freq * f64::lossy_from(i) / f64::from(rate);
            re += f64::from(v) * ph.cos();
            im += f64::from(v) * ph.sin();
        }
        2.0 * re.hypot(im) / f64::lossy_from(x.len())
    }

    fn run_resampler(rs: &mut Resampler, x: &[f32], chunk: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for part in x.chunks(chunk) {
            out.extend_from_slice(&rs.process(part));
        }
        out
    }

    #[test]
    fn dictation_resampler_48k_44k1_16k_and_dc() {
        assert_eq!(DICTATION_RATE, 16_000);
        assert_eq!(CHUNK_SAMPLES, 3_200);
        assert_eq!(MAX_DICTATION_MS, 60_000);

        let mut rs = Resampler::new(48_000, DICTATION_RATE);
        let y = run_resampler(&mut rs, &sine(48_000, 440.0, 1.0, 0.5), 128);
        assert!((y.len().cast_signed() - 16_000).abs() <= 30, "len={}", y.len());
        let body = &y[100..15_800];
        assert!((amplitude(body, DICTATION_RATE, 440.0) - 0.5).abs() < 0.005);

        let mut rs_hi = Resampler::new(48_000, DICTATION_RATE);
        let z = run_resampler(&mut rs_hi, &sine(48_000, 10_000.0, 1.0, 0.5), 128);
        let z_body = &z[100..15_800];
        assert!(amplitude(z_body, DICTATION_RATE, 6_000.0) < 0.01);
        let max_abs = z_body.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(max_abs < 0.02, "max_abs={max_abs}");

        let x44 = sine(44_100, 1000.0, 0.5, 0.5);
        let a = run_resampler(&mut Resampler::new(44_100, DICTATION_RATE), &x44, 128);
        let b = run_resampler(&mut Resampler::new(44_100, DICTATION_RATE), &x44, 1000);
        let c = Resampler::new(44_100, DICTATION_RATE).process(&x44);
        assert!((a.len().cast_signed() - 8_000).abs() <= 30, "len={}", a.len());
        assert_eq!(b.len(), a.len());
        assert_eq!(c.len(), a.len());
        for i in 0..a.len() {
            assert!((a[i] - b[i]).abs() < 1e-6);
            assert!((a[i] - c[i]).abs() < 1e-6);
        }
        assert!((amplitude(&a[100..7_800], DICTATION_RATE, 1000.0) - 0.5).abs() < 0.005);

        let dc = Resampler::new(48_000, DICTATION_RATE).process(&vec![0.25_f32; 4_800]);
        for &v in &dc[20..] {
            assert!((v - 0.25).abs() < 1e-5, "dc={v}");
        }
        let x16 = sine(DICTATION_RATE, 300.0, 0.1, 0.5);
        let mut pass = Resampler::new(DICTATION_RATE, DICTATION_RATE);
        assert_eq!(pass.process(&x16), x16);
        assert!(pass.flush().is_empty());

        let pcm_48k = float_to_i16(&sine(48_000, 440.0, 0.25, 0.5));
        let mut rs_i16 = Resampler::new(48_000, DICTATION_RATE);
        let mut out_i16 = rs_i16.process_i16(&pcm_48k);
        let tail = rs_i16.flush();
        assert!(!tail.is_empty());
        out_i16.extend_from_slice(&tail);
        assert!((out_i16.len().cast_signed() - 4_000).abs() <= 2);

        let x8 = sine(8_000, 440.0, 0.5, 0.5);
        let y16 = run_resampler(&mut Resampler::new(8_000, DICTATION_RATE), &x8, 128);
        assert!((y16.len().cast_signed() - 8_000).abs() <= 30);
        assert!((amplitude(&y16[100..7_800], DICTATION_RATE, 440.0) - 0.5).abs() < 0.005);
    }

    #[test]
    fn dictation_pcm_rms_and_meter() {
        assert_eq!(float_to_i16(&[0.0, 0.5, -1.0, 1.0, 2.0, -3.0]), vec![0, 16384, -32768, 32767, 32767, -32768]);
        let floats = i16_to_f32(&[0, 16384, -32768]);
        assert_eq!(floats, vec![0.0, 0.5, -1.0]);

        let s = sine(16_000, 440.0, 1.0, 0.5);
        let expected_rms = 0.5 / std::f32::consts::SQRT_2;
        assert!((rms(&s) - expected_rms).abs() < 0.005);
        assert!((rms_i16(&float_to_i16(&s)) - expected_rms).abs() < 0.005);
        assert_eq!(rms(&[]), 0.0);
        assert_eq!(rms_i16(&[]), 0.0);

        assert_eq!(level_to_meter(0.0), 0.0);
        assert_eq!(level_to_meter(1.0), 1.0);
        assert!(level_to_meter(0.01) > level_to_meter(0.003));
    }

    #[test]
    fn dictation_format_transcript_all_cases() {
        let ins = |raw: &str, before: &str, after: &str, lang: Option<&str>| -> Option<String> {
            let f = format_transcript(raw, before, after, lang)?;
            Some(format!("{before}{}{}{}|{after}", f.lead, f.text, f.trail))
        };

        assert_eq!(format_transcript("  ", "a", "", Some("en")), None);
        assert_eq!(format_transcript("\n\t ", "", "", Some("en")), None);

        assert_eq!(ins("hello there.", "", "", Some("en")).as_deref(), Some("Hello there. |"));
        assert_eq!(ins("hello", "Done. ", "", Some("en")).as_deref(), Some("Done. Hello |"));
        assert_eq!(ins("hello", "Done.", "", Some("en")).as_deref(), Some("Done. Hello |"));
        assert_eq!(ins("hello", "Line\n", "", Some("en")).as_deref(), Some("Line\nHello |"));
        assert_eq!(ins("  spaced \n out  ", "", "", Some("en")).as_deref(), Some("Spaced out |"));

        assert_eq!(
            ins("The weather is nice.", "I think", "", Some("en")).as_deref(),
            Some("I think the weather is nice. |")
        );
        assert_eq!(ins("The weather", "I think ", "", Some("en")).as_deref(), Some("I think the weather |"));
        assert_eq!(ins("I agree", "Yes,", "", Some("en")).as_deref(), Some("Yes, I agree |"));
        assert_eq!(ins("NASA said so", "and", "", Some("en")).as_deref(), Some("and NASA said so |"));
        assert_eq!(ins("Haus ist schön", "Das", "", Some("de")).as_deref(), Some("Das Haus ist schön |"));

        assert_eq!(ins("hello", "say (", "", Some("en")).as_deref(), Some("say (hello |"));
        assert_eq!(ins("hello", "a ", ", b", Some("en")).as_deref(), Some("a hello|, b"));
        assert_eq!(ins("hello", "a ", " b", Some("en")).as_deref(), Some("a hello| b"));
        assert_eq!(ins("hello", "a ", "\nb", Some("en")).as_deref(), Some("a hello|\nb"));

        assert_eq!(ins("我很好", "你好。", "", Some("zh")).as_deref(), Some("你好。我很好|"));
        assert_eq!(ins("我很好", "abc", "", Some("zh")).as_deref(), Some("abc 我很好|"));
        assert_eq!(ins(", world", "Hello", "", Some("en")).as_deref(), Some("Hello, world |"));
        assert!(!format_transcript("你好。", "", "", Some("zh")).unwrap().auto_space);

        assert!(format_transcript("hi there", "a ", "", Some("en")).unwrap().auto_space);
        assert!(!format_transcript("hi there.", "a ", "", Some("en")).unwrap().auto_space);
        assert!(format_transcript("hi", "a ", " b", Some("en")).unwrap().skip_space);

        assert_eq!(format_transcript("cafe\u{0301}", "", "", Some("fr")).unwrap().text, "Café");
        assert_eq!(format_transcript("ßa", "", "", Some("de")).unwrap().text, "ẞa");
    }
}

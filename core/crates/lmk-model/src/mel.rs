//! Log-mel front end of Qwen3-ASR (transformers' `Qwen3ASRFeatureExtractor`, Whisper-style):
//!
//! * 16 kHz mono, clips shorter than `min_samples` (0.5 s) zero-padded;
//! * STFT: 400-sample periodic Hann window, hop 160, `center = True` (200 samples of reflect
//!   padding on both sides), the last frame dropped: `len / 160` frames;
//! * power spectrum (201 bins) × the Slaney mel filters (201 × 128);
//! * `log10(max(mel, 1e-10))`, floored at `max - 8` over the *whole* clip, then `(x + 4) / 4`;
//! * frames padded with zeros to a multiple of 100 (the encoder's 1 s chunks).
//!
//! The window and the filters come from the encoder package (`audio.window`, `audio.mel`:
//! the processor's own f32 values). The DFT is direct (f32 twiddle table, 8 partial sums):
//! 201 × 400 complex MACs per frame, ~16 M per second of audio. [`MelFrontEnd::raw_frames`]
//! gives the un-floored log10 rows, which are causal (only the last two frames of a clip see
//! the reflect padding), so a stream computes each frame once and [`MelFrontEnd::finish`]
//! applies the clip-wide floor at encode time.

use lmk_num::{LossyFrom, SaturatingFrom};

/// STFT window length in samples (25 ms at 16 kHz).
pub const N_FFT: usize = 400;
/// STFT frame stride in samples (10 ms at 16 kHz).
pub const HOP: usize = 160;
/// Distinct FFT magnitude bins (`N_FFT / 2 + 1`).
pub const BINS: usize = N_FFT / 2 + 1;
/// Mel frames per encoder chunk (1 s).
pub const CHUNK_FRAMES: usize = 100;

/// Qwen3-ASR log-mel spectrogram extractor.
#[derive(Clone, Debug)]
pub struct MelFrontEnd {
    mels: usize,
    min_samples: usize,
    window: Vec<f32>,
    // `[BINS][mels]`
    filters: Vec<f32>,
    // `[BINS][N_FFT]` cos and sin of `2π k n / N_FFT`
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl MelFrontEnd {
    /// `window` `[400]`, `filters` `[201 × mels]` (row = frequency bin).
    pub fn new(window: Vec<f32>, filters: Vec<f32>, mels: usize, min_samples: usize) -> Self {
        assert_eq!(window.len(), N_FFT);
        assert_eq!(filters.len(), BINS * mels);
        let mut cos = vec![0f32; BINS * N_FFT];
        let mut sin = vec![0f32; BINS * N_FFT];
        for k in 0..BINS {
            for n in 0..N_FFT {
                // (k n mod N exact in integers: no phase drift)
                let a = 2.0 * std::f64::consts::PI * f64::lossy_from((k * n) % N_FFT) / f64::lossy_from(N_FFT);
                cos[k * N_FFT + n] = f32::saturating_from(a.cos());
                sin[k * N_FFT + n] = f32::saturating_from(a.sin());
            }
        }
        Self { mels, min_samples, window, filters, cos, sin }
    }

    /// Number of mel filterbank bins.
    pub fn mels(&self) -> usize {
        self.mels
    }

    /// STFT frames of `samples` samples (after the minimum-length padding).
    pub fn frames(&self, samples: usize) -> usize {
        samples.max(self.min_samples) / HOP
    }

    /// Un-floored `log10(max(mel, 1e-10))` of frames `from..to` of `pcm` (all of `pcm` is the
    /// clip so far: frames near its end use reflect padding), `[frame][mels]` row-major.
    pub fn raw_frames(&self, pcm: &[f32], from: usize, to: usize, out: &mut Vec<f32>) {
        let padded;
        let x: &[f32] = if pcm.len() < self.min_samples {
            padded = {
                let mut v = pcm.to_vec();
                v.resize(self.min_samples, 0.0);
                v
            };
            &padded
        } else {
            pcm
        };
        let len = x.len();
        assert!(len > N_FFT / 2, "clip too short for reflect padding");
        assert!(to <= len / HOP);
        let half = isize::try_from(N_FFT / 2).expect("half window fits in isize");
        let l = isize::try_from(len).expect("pcm length fits in isize");
        let sample = |j: isize| -> f32 {
            // reflect padding (torch.stft center=True, pad_mode="reflect")
            let i = if j < 0 {
                -j
            } else if j >= l {
                2 * (l - 1) - j
            } else {
                j
            };
            x[usize::try_from(i).expect("reflected index non-negative")]
        };
        let mut frame = [0f32; N_FFT];
        let mut power = [0f32; BINS];
        for f in from..to {
            let start = isize::try_from(f * HOP).expect("frame offset fits in isize") - half;
            for (n, v) in frame.iter_mut().enumerate() {
                *v = sample(start + isize::try_from(n).expect("window index fits in isize")) * self.window[n];
            }
            for (k, p) in power.iter_mut().enumerate() {
                let re = dot(&frame, &self.cos[k * N_FFT..(k + 1) * N_FFT]);
                let im = dot(&frame, &self.sin[k * N_FFT..(k + 1) * N_FFT]);
                *p = re * re + im * im;
            }
            for m in 0..self.mels {
                let mut acc = 0f32;
                for (k, &p) in power.iter().enumerate() {
                    acc += self.filters[k * self.mels + m] * p;
                }
                out.push(acc.max(1e-10).log10());
            }
        }
    }

    /// The processor's features from raw rows (`[frames][mels]`, all of the clip): the floor
    /// at `max - 8`, `(x + 4) / 4`, transposed to `[mels][padded]` with `padded` a multiple of
    /// [`CHUNK_FRAMES`] (zeros beyond `frames`). Returns `(features, padded)`.
    pub fn finish(&self, raw: &[f32]) -> (Vec<f32>, usize) {
        let m = self.mels;
        let frames = raw.len() / m;
        let padded = frames.div_ceil(CHUNK_FRAMES) * CHUNK_FRAMES;
        let mx = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let floor = mx - 8.0;
        let mut out = vec![0f32; m * padded];
        for f in 0..frames {
            for b in 0..m {
                out[b * padded + f] = (raw[f * m + b].max(floor) + 4.0) / 4.0;
            }
        }
        (out, padded)
    }

    /// Features of a whole clip: `(features [mels][padded], valid frames, padded)`.
    pub fn features(&self, pcm: &[f32]) -> (Vec<f32>, usize, usize) {
        let frames = self.frames(pcm.len());
        let mut raw = Vec::with_capacity(frames * self.mels);
        self.raw_frames(pcm, 0, frames, &mut raw);
        let (f, padded) = self.finish(&raw);
        (f, frames, padded)
    }
}

#[inline]
fn dot(a: &[f32; N_FFT], b: &[f32]) -> f32 {
    let b: &[f32; N_FFT] = b.try_into().expect("N_FFT");
    let mut acc = [0f32; 8];
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

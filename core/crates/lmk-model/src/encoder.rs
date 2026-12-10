//! Qwen3-ASR's audio encoder (transformers' `Qwen3ASREncoder` + the multi-modal projector) on
//! the int4 × int8 kernels. See `ASR.md` for the architecture and the package (`audio.lmq4`).
//!
//! Per 1 s chunk of 100 mel frames (independently): conv 3×3/2 (1 → 480, f32) → GELU →
//! conv 3×3/2 (480 → 480, im2col int4 matmul, k = 4320) → GELU → the same again → GELU →
//! `conv_out` (7680 → 896) + the chunk's sinusoidal positions (13 per chunk). The valid
//! positions of all chunks then go through 18 pre-LayerNorm transformer layers (14 heads × 64,
//! non-causal attention inside windows of 104 positions = 8 chunks, GELU FFN 3584), `ln_post`
//! and the projector (896 → 896, GELU, → 1024): one decoder input embedding per position.
//!
//! Matrices are int4 (optionally + a residual int4 part) with dynamic int8 activations (one
//! scale per row and 32-column group), or f32 (the reference container, for parity tests).
//! Biases, norms, attention and conv1 run in f32.

use std::collections::HashMap;

use lmk_kernels::{Backend, PackedQ4, QuantActs};
use lmk_num::{LossyFrom, SaturatingFrom};
use rayon::prelude::*;
use serde::Deserialize;

use crate::container::{ContainerError, DType, TensorEntry, read_tensors};
use crate::mel::{BINS, CHUNK_FRAMES, MelFrontEnd, N_FFT};

/// Encoder hyper-parameters (`config` of `audio.lmq4`).
#[derive(Clone, Debug, PartialEq)]
pub struct AudioConfig {
    /// Encoder transformer hidden width.
    pub d_model: usize,
    /// Number of transformer layers in the audio encoder.
    pub layers: usize,
    /// Number of attention heads per encoder layer.
    pub heads: usize,
    /// Feed-forward intermediate hidden size.
    pub ffn: usize,
    /// Number of log-mel frequency bins expected per frame.
    pub mels: usize,
    /// Channel width of the CNN frontend downsampling stem.
    pub conv_channels: usize,
    /// Projected decoder embedding dimension.
    pub output_dim: usize,
    /// Mel frames per convolutional frontend window.
    pub n_window: usize,
    /// Mel frames per bounded attention window (`8 * CHUNK_FRAMES`).
    pub n_window_infer: usize,
    /// Positional embedding table length per chunk.
    pub positions: usize,
    /// Placeholder `<|audio_pad|>` token id in decoder prompts.
    pub audio_token_id: u32,
    /// Minimum audio samples (short clips zero-padded to this length).
    pub min_samples: usize,
}

/// Reusable scratch buffers for [`AudioEncoder`] (`conv_chunks_with_scratch`,
/// `transformer_with_scratch`, `encode_features_with_scratch`, `encode_with_scratch`),
/// avoiding per-chunk and per-layer reallocations across chunks, layers, and streaming decodes.
#[derive(Debug, Default)]
pub struct EncoderScratch {
    acts: QuantActs,
    a1: Vec<f32>,
    cols: Vec<f32>,
    a2: Vec<f32>,
    a3: Vec<f32>,
    conv_x: Vec<f32>,
    conv_y: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    f: Vec<f32>,
    p: Vec<f32>,
    lo_buf: Vec<f32>,
}

// A weight matrix `[n][k]`.
#[derive(Debug)]
enum Mat {
    F32 { n: usize, k: usize, w: Vec<f32> },
    Q4 { hi: PackedQ4, lo: Option<PackedQ4> },
}

impl Mat {
    fn n(&self) -> usize {
        match self {
            Mat::F32 { n, .. } => *n,
            Mat::Q4 { hi, .. } => hi.n(),
        }
    }

    fn k(&self) -> usize {
        match self {
            Mat::F32 { k, .. } => *k,
            Mat::Q4 { hi, .. } => hi.k(),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Mat::F32 { w, .. } => 4 * w.len(),
            Mat::Q4 { hi, lo } => hi.bytes() + lo.as_ref().map_or(0, PackedQ4::bytes),
        }
    }

    // `y[m][n] = Σ_c x[m][c] · w[n][c] + bias[n]`, writing into the reused `y` buffer
    // (resized to `m * n`).
    fn apply_into(
        &self,
        be: Backend,
        acts: &mut QuantActs,
        lo_buf: &mut Vec<f32>,
        x: &[f32],
        m: usize,
        bias: Option<&[f32]>,
        y: &mut Vec<f32>,
    ) {
        let (n, k) = (self.n(), self.k());
        assert_eq!(x.len(), m * k);
        y.resize(m * n, 0.0);
        if m == 0 {
            return;
        }
        match self {
            Mat::F32 { w, .. } => matmul_f32(x, w, m, n, k, y),
            Mat::Q4 { hi, lo } => {
                quantize_rows(acts, x, m, k, hi.group());
                mm_q4(be, acts, hi, y, n);
                if let Some(lo) = lo {
                    lo_buf.resize(m * n, 0.0);
                    mm_q4(be, acts, lo, lo_buf, n);
                    let lo_slice = lo_buf.as_slice();
                    rows_mut(y, n, |i, row| {
                        for (a, b) in row.iter_mut().zip(&lo_slice[i * n..(i + 1) * n]) {
                            *a += b;
                        }
                    });
                }
            }
        }
        if let Some(b) = bias {
            rows_mut(y, n, |_, row| {
                for (v, &bb) in row.iter_mut().zip(b) {
                    *v += bb;
                }
            });
        }
    }
}

// `f(row index, row)` over the `d`-wide rows of `x`.
fn rows_mut(x: &mut [f32], d: usize, f: impl Fn(usize, &mut [f32]) + Sync + Send) {
    let per = (x.len() / d).div_ceil(rayon::current_num_threads().max(1) * 4).max(1);
    x.par_chunks_mut(d * per).enumerate().for_each(|(c, chunk)| {
        for (i, r) in chunk.chunks_exact_mut(d).enumerate() {
            f(c * per + i, r);
        }
    });
}

fn quantize_rows(acts: &mut QuantActs, x: &[f32], m: usize, k: usize, group: usize) {
    acts.prepare(m, k, group);
    let (q, sc, corr) = acts.raw_mut();
    let ptrs = Ptrs(q, sc, corr);
    let g = k / group;
    (0..m).into_par_iter().with_min_len(4).for_each(|r| {
        let p = &ptrs;
        for j in 0..g {
            let o = r * k + j * group;
            // SAFETY: row r's groups are written by this call only; the buffers hold m × k values
            // and m × g scales (prepared above).
            unsafe {
                let qg = std::slice::from_raw_parts_mut(p.0.add(o), group);
                let (s, c) = lmk_kernels::quantize_group(&x[o..o + group], qg);
                *p.1.add(r * g + j) = s;
                *p.2.add(r * g + j) = c;
            }
        }
    });
}

// Raw output pointers of [`QuantActs::raw_mut`], shared by tasks that write disjoint rows.
struct Ptrs(*mut i8, *mut f32, *mut i32);
// SAFETY: only used for disjoint rows (see `quantize_rows`).
unsafe impl Sync for Ptrs {}
// SAFETY: as above.
unsafe impl Send for Ptrs {}

// Raw f32 output pointer shared by attention tasks that write disjoint `(window, head)` slices.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
impl OutPtr {
    #[inline]
    fn get(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: only used for disjoint `(window, head)` slices (see `attention_into`).
unsafe impl Sync for OutPtr {}
// SAFETY: as above.
unsafe impl Send for OutPtr {}

fn mm_q4(be: Backend, acts: &QuantActs, w: &PackedQ4, out: &mut [f32], ldo: usize) {
    lmk_kernels::matmul_par(be, acts, w, out, ldo);
}

// f32 reference matmul (parity tests): rows of `w` in parallel.
fn matmul_f32(x: &[f32], w: &[f32], m: usize, n: usize, k: usize, y: &mut [f32]) {
    let mut cols = vec![0f32; n * m];
    cols.par_chunks_mut(m).enumerate().for_each(|(j, col)| {
        let wr = &w[j * k..(j + 1) * k];
        for (i, c) in col.iter_mut().enumerate() {
            *c = dot_f32(&x[i * k..(i + 1) * k], wr);
        }
    });
    for j in 0..n {
        for i in 0..m {
            y[i * n + j] = cols[j * m + i];
        }
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[derive(Debug)]
struct EncLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv: Mat,
    qkv_b: Vec<f32>,
    o: Mat,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: Mat,
    fc1_b: Vec<f32>,
    fc2: Mat,
    fc2_b: Vec<f32>,
}

/// The audio encoder's weights + its mel front end.
#[derive(Debug)]
pub struct AudioEncoder {
    /// Audio encoder hyper-parameters.
    pub cfg: AudioConfig,
    /// Matched log-mel feature extractor.
    pub mel: MelFrontEnd,
    pos: Vec<f32>,
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    conv2: Mat,
    conv2_b: Vec<f32>,
    conv3: Mat,
    conv3_b: Vec<f32>,
    conv_out: Mat,
    layers: Vec<EncLayer>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    proj1: Mat,
    proj1_b: Vec<f32>,
    proj2: Mat,
    proj2_b: Vec<f32>,
    be: Backend,
}

/// Post-CNN positions of a chunk with `frames` valid mel frames (three k=3, s=2, p=1 convs).
pub fn post_cnn_len(frames: usize) -> usize {
    let mut l = frames;
    for _ in 0..3 {
        l = if l > 0 { (l - 1) / 2 + 1 } else { 0 };
    }
    l
}

/// Audio tokens (decoder positions) for `frames` valid mel frames.
pub fn audio_tokens(frames: usize) -> usize {
    (frames / CHUNK_FRAMES) * post_cnn_len(CHUNK_FRAMES) + post_cnn_len(frames % CHUNK_FRAMES)
}

#[derive(Clone, Copy, Deserialize)]
struct RawAudioConfig {
    d_model: usize,
    layers: usize,
    heads: usize,
    ffn: usize,
    mels: usize,
    conv_channels: usize,
    output_dim: usize,
    n_window: usize,
    n_window_infer: usize,
    positions: usize,
    audio_token_id: u32,
    min_samples: usize,
}

impl AudioEncoder {
    /// Parses a whole `audio.lmq4` buffer in memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ContainerError> {
        Self::from_reader(std::io::Cursor::new(bytes), &mut |_| true)
    }

    /// Streams an `audio.lmq4` container from `reader`, invoking `on_progress` with cumulative
    /// bytes read (`false` cancels with [`ContainerError::Cancelled`]).
    pub fn from_reader<R: std::io::Read>(
        reader: R,
        on_progress: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Self, ContainerError> {
        let parts = read_tensors(
            reader,
            on_progress,
            |_id, raw_cfg: RawAudioConfig, entries| Ok(AudioParts::new(raw_cfg, entries.len())),
            AudioParts::add,
        )?;
        parts.finish()
    }

    fn from_parts(raw: RawAudioConfig, parts: &mut HashMap<String, Part>) -> Result<Self, ContainerError> {
        let cfg = AudioConfig {
            d_model: raw.d_model,
            layers: raw.layers,
            heads: raw.heads,
            ffn: raw.ffn,
            mels: raw.mels,
            conv_channels: raw.conv_channels,
            output_dim: raw.output_dim,
            n_window: raw.n_window,
            n_window_infer: raw.n_window_infer,
            positions: raw.positions,
            audio_token_id: raw.audio_token_id,
            min_samples: raw.min_samples,
        };
        if cfg.n_window.checked_mul(2) != Some(CHUNK_FRAMES)
            || cfg.mels != 128
            || cfg.heads == 0
            || cfg.d_model == 0
            || cfg.conv_channels == 0
            || cfg.output_dim == 0
            || cfg.ffn == 0
            || cfg.layers > 1024
            || cfg.layers > parts.len()
            || cfg.min_samples <= N_FFT / 2
            || !cfg.d_model.is_multiple_of(cfg.heads)
        {
            return Err(ContainerError::BadTensor(format!("unsupported audio config {cfg:?}")));
        }
        let parts = std::cell::RefCell::new(parts);
        let f = |n: &str| -> Result<Vec<f32>, ContainerError> {
            let name = format!("audio.{n}");
            match parts.borrow_mut().remove(&name) {
                Some(Part::F32(v, _)) => Ok(v),
                Some(Part::Q4(_)) => Err(ContainerError::BadTensor(format!("{name} is not f32"))),
                None => Err(ContainerError::Missing(format!("tensor {name}"))),
            }
        };
        let m = |n: &str| -> Result<Mat, ContainerError> {
            let name = format!("audio.{n}");
            let mut p = parts.borrow_mut();
            match p.remove(&name) {
                Some(Part::F32(w, shape)) if shape.len() == 2 && shape[0].checked_mul(shape[1]) == Some(w.len()) => {
                    Ok(Mat::F32 { n: shape[0], k: shape[1], w })
                }
                Some(Part::Q4(hi)) => {
                    let lo = match p.remove(&format!("{name}.lo")) {
                        Some(Part::Q4(lo)) if lo.n() == hi.n() && lo.k() == hi.k() => Some(lo),
                        None => None,
                        _ => return Err(ContainerError::BadTensor(format!("{name}.lo: not a matching int4 matrix"))),
                    };
                    Ok(Mat::Q4 { hi, lo })
                }
                Some(_) => Err(ContainerError::BadTensor(format!("{name}: not a matrix"))),
                None => Err(ContainerError::Missing(format!("tensor {name}"))),
            }
        };
        let window = f("window")?;
        let mel_filters = f("mel")?;
        if window.len() != N_FFT {
            return Err(ContainerError::BadTensor(format!("audio.window: length {}, expected {N_FFT}", window.len())));
        }
        let want_mel =
            BINS.checked_mul(cfg.mels).ok_or_else(|| ContainerError::BadTensor("mel filter overflow".into()))?;
        if mel_filters.len() != want_mel {
            return Err(ContainerError::BadTensor(format!(
                "audio.mel: length {}, expected {want_mel}",
                mel_filters.len()
            )));
        }
        let mel = MelFrontEnd::new(window, mel_filters, cfg.mels, cfg.min_samples);
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = |s: &str| format!("l{i}.{s}");
            layers.push(EncLayer {
                ln1_w: f(&p("ln1.w"))?,
                ln1_b: f(&p("ln1.b"))?,
                qkv: m(&p("qkv.w"))?,
                qkv_b: f(&p("qkv.b"))?,
                o: m(&p("o.w"))?,
                o_b: f(&p("o.b"))?,
                ln2_w: f(&p("ln2.w"))?,
                ln2_b: f(&p("ln2.b"))?,
                fc1: m(&p("fc1.w"))?,
                fc1_b: f(&p("fc1.b"))?,
                fc2: m(&p("fc2.w"))?,
                fc2_b: f(&p("fc2.b"))?,
            });
        }
        Ok(Self {
            mel,
            pos: f("pos")?,
            conv1_w: f("conv1.w")?,
            conv1_b: f("conv1.b")?,
            conv2: m("conv2.w")?,
            conv2_b: f("conv2.b")?,
            conv3: m("conv3.w")?,
            conv3_b: f("conv3.b")?,
            conv_out: m("conv_out.w")?,
            layers,
            ln_post_w: f("ln_post.w")?,
            ln_post_b: f("ln_post.b")?,
            proj1: m("proj1.w")?,
            proj1_b: f("proj1.b")?,
            proj2: m("proj2.w")?,
            proj2_b: f("proj2.b")?,
            be: Backend::best(),
            cfg,
        })
    }

    /// Selects the matmul kernel backend used for quantized encoder layers.
    pub fn set_backend(&mut self, be: Backend) {
        assert!(be.is_available());
        self.be = be;
    }

    /// Bytes of the resident weights.
    pub fn bytes(&self) -> usize {
        let v = |x: &Vec<f32>| 4 * x.len();
        let mut b = self.conv2.bytes() + self.conv3.bytes() + self.conv_out.bytes();
        b += self.proj1.bytes() + self.proj2.bytes();
        b += v(&self.pos) + v(&self.conv1_w);
        for l in &self.layers {
            b += l.qkv.bytes() + l.o.bytes() + l.fc1.bytes() + l.fc2.bytes();
            b += v(&l.ln1_w) * 6 + v(&l.qkv_b) + v(&l.fc1_b);
        }
        b
    }

    /// The CNN front of the chunks `chunks` of `mel` (`[mels][padded]`, `frames` valid):
    /// returns `[positions][d_model]` of the valid positions (with the chunk positions added).
    pub fn conv_chunks(&self, mel: &[f32], padded: usize, frames: usize, chunks: std::ops::Range<usize>) -> Vec<f32> {
        let mut scratch = EncoderScratch::default();
        self.conv_chunks_with_scratch(mel, padded, frames, chunks, &mut scratch)
    }

    /// [`AudioEncoder::conv_chunks`] reusing buffers inside `scratch` across chunks and calls.
    pub fn conv_chunks_with_scratch(
        &self,
        mel: &[f32],
        padded: usize,
        frames: usize,
        chunks: std::ops::Range<usize>,
        scratch: &mut EncoderScratch,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let ch = self.cfg.conv_channels;
        let mels = self.cfg.mels;
        let (h1, w1) = (mels.div_ceil(2), CHUNK_FRAMES.div_ceil(2)); // 64 × 50
        let (h2, w2) = (h1.div_ceil(2), w1.div_ceil(2)); // 32 × 25
        let (h3, w3) = (h2.div_ceil(2), w2.div_ceil(2)); // 16 × 13
        let mut out = Vec::new();
        for c in chunks {
            let valid = frames.saturating_sub(c * CHUNK_FRAMES).min(CHUNK_FRAMES);
            let keep = post_cnn_len(valid);
            if keep == 0 {
                continue;
            }
            // conv1 (1 input channel): [h1 * w1][ch]
            let mels_i = isize::try_from(mels).expect("mels fits in isize");
            let chunk_i = isize::try_from(CHUNK_FRAMES).expect("chunk frames fits in isize");
            let x0 = |y: isize, x: isize| -> f32 {
                if y < 0 || x < 0 || y >= mels_i || x >= chunk_i {
                    0.0
                } else {
                    let yi = usize::try_from(y).expect("checked non-negative");
                    let xi = usize::try_from(x).expect("checked non-negative");
                    mel[yi * padded + c * CHUNK_FRAMES + xi]
                }
            };
            scratch.a1.resize(h1 * w1 * ch, 0.0);
            rows_mut(&mut scratch.a1, ch, |pos, o| {
                let (y, x) = (pos / w1, pos % w1);
                {
                    let yi = isize::try_from(y).expect("y fits in isize");
                    let xi = isize::try_from(x).expect("x fits in isize");
                    let mut patch = [0f32; 9];
                    for ky in 0..3isize {
                        for kx in 0..3isize {
                            let idx = usize::try_from(ky * 3 + kx).expect("3x3 index");
                            patch[idx] = x0(2 * yi + ky - 1, 2 * xi + kx - 1);
                        }
                    }
                    for (co, v) in o.iter_mut().enumerate() {
                        let wr = &self.conv1_w[co * 9..co * 9 + 9];
                        let mut s = 0f32;
                        for t in 0..9 {
                            s += wr[t] * patch[t];
                        }
                        *v = gelu(s + self.conv1_b[co]);
                    }
                }
            });
            self.conv_im2col_into(
                &mut scratch.acts,
                &mut scratch.cols,
                &mut scratch.lo_buf,
                &scratch.a1,
                h1,
                w1,
                h2,
                w2,
                &self.conv2,
                &self.conv2_b,
                &mut scratch.a2,
            );
            self.conv_im2col_into(
                &mut scratch.acts,
                &mut scratch.cols,
                &mut scratch.lo_buf,
                &scratch.a2,
                h2,
                w2,
                h3,
                w3,
                &self.conv3,
                &self.conv3_b,
                &mut scratch.a3,
            );
            // conv_out input per time step t: [c * h3 + f]
            scratch.conv_x.resize(keep * ch * h3, 0.0);
            for t in 0..keep {
                for f in 0..h3 {
                    let src = &scratch.a3[(f * w3 + t) * ch..(f * w3 + t + 1) * ch];
                    for (cc, &v) in src.iter().enumerate() {
                        scratch.conv_x[t * ch * h3 + cc * h3 + f] = v;
                    }
                }
            }
            self.conv_out.apply_into(
                self.be,
                &mut scratch.acts,
                &mut scratch.lo_buf,
                &scratch.conv_x[..keep * ch * h3],
                keep,
                None,
                &mut scratch.conv_y,
            );
            for t in 0..keep {
                for (v, &p) in scratch.conv_y[t * d..(t + 1) * d].iter_mut().zip(&self.pos[t * d..(t + 1) * d]) {
                    *v += p;
                }
            }
            out.extend_from_slice(&scratch.conv_y[..keep * d]);
        }
        out
    }

    // One 3×3 stride-2 conv (padding 1) as an im2col matmul: input `[hi * wi][ch]`, output
    // `[ho * wo][ch]` after bias + GELU, writing into reused `cols` and `out` buffers.
    // Columns: `ci * 9 + ky * 3 + kx`.
    fn conv_im2col_into(
        &self,
        acts: &mut QuantActs,
        cols: &mut Vec<f32>,
        lo_buf: &mut Vec<f32>,
        a: &[f32],
        hi: usize,
        wi: usize,
        ho: usize,
        wo: usize,
        w: &Mat,
        b: &[f32],
        out: &mut Vec<f32>,
    ) {
        let ch = self.cfg.conv_channels;
        let k = ch * 9;
        cols.resize(ho * wo * k, 0.0);
        let hi_i = isize::try_from(hi).expect("hi fits in isize");
        let wi_i = isize::try_from(wi).expect("wi fits in isize");
        rows_mut(cols, k, |pos, row| {
            let (y, x) = (pos / wo, pos % wo);
            // Zero border rows before filling valid taps so reused `cols` never leaks stale padding.
            if y == 0 || x == 0 || 2 * y + 1 >= hi || 2 * x + 1 >= wi {
                row.fill(0.0);
            }
            let yi = isize::try_from(y).expect("y fits in isize");
            let xi = isize::try_from(x).expect("x fits in isize");
            for ky in 0..3isize {
                let iy = 2 * yi + ky - 1;
                if iy < 0 || iy >= hi_i {
                    continue;
                }
                let iyu = usize::try_from(iy).expect("checked non-negative");
                let kyu = usize::try_from(ky).expect("0..3");
                for kx in 0..3isize {
                    let ix = 2 * xi + kx - 1;
                    if ix < 0 || ix >= wi_i {
                        continue;
                    }
                    let ixu = usize::try_from(ix).expect("checked non-negative");
                    let kxu = usize::try_from(kx).expect("0..3");
                    let src = &a[(iyu * wi + ixu) * ch..(iyu * wi + ixu + 1) * ch];
                    for (ci, &v) in src.iter().enumerate() {
                        row[ci * 9 + kyu * 3 + kxu] = v;
                    }
                }
            }
        });
        w.apply_into(self.be, acts, lo_buf, cols, ho * wo, Some(b), out);
        gelu_inplace(out);
    }

    /// Attention windows (start, len) over `n` positions (`get_audio_cu_seqlens`): 8 chunks of
    /// 13 positions when the clip has a full chunk, else one window.
    pub fn windows(&self, frames: usize, n: usize) -> Vec<(usize, usize)> {
        let per_chunk = if frames >= CHUNK_FRAMES { post_cnn_len(CHUNK_FRAMES) } else { post_cnn_len(frames) };
        let win = (per_chunk * (self.cfg.n_window_infer / CHUNK_FRAMES)).max(1);
        (0..n).step_by(win).map(|s| (s, win.min(n - s))).collect()
    }

    /// The transformer layers, `ln_post` and the projector over `x` (`[n][d_model]`, the conv
    /// output of the whole clip): `[n][output_dim]` decoder embeddings.
    pub fn transformer(&self, x: Vec<f32>, windows: &[(usize, usize)]) -> Vec<f32> {
        let mut scratch = EncoderScratch::default();
        self.transformer_with_scratch(x, windows, &mut scratch)
    }

    /// [`AudioEncoder::transformer`] reusing buffers inside `scratch` across all layers and calls.
    pub fn transformer_with_scratch(
        &self,
        mut x: Vec<f32>,
        windows: &[(usize, usize)],
        scratch: &mut EncoderScratch,
    ) -> Vec<f32> {
        let d = self.cfg.d_model;
        let n = x.len() / d;
        scratch.h.resize(n * d, 0.0);
        for l in &self.layers {
            layer_norm(&x, &l.ln1_w, &l.ln1_b, &mut scratch.h);
            l.qkv.apply_into(
                self.be,
                &mut scratch.acts,
                &mut scratch.lo_buf,
                &scratch.h,
                n,
                Some(&l.qkv_b),
                &mut scratch.qkv,
            );
            self.attention_into(&scratch.qkv, n, windows, &mut scratch.att);
            l.o.apply_into(
                self.be,
                &mut scratch.acts,
                &mut scratch.lo_buf,
                &scratch.att,
                n,
                Some(&l.o_b),
                &mut scratch.o,
            );
            add_into(&mut x, &scratch.o, d);
            layer_norm(&x, &l.ln2_w, &l.ln2_b, &mut scratch.h);
            l.fc1.apply_into(
                self.be,
                &mut scratch.acts,
                &mut scratch.lo_buf,
                &scratch.h,
                n,
                Some(&l.fc1_b),
                &mut scratch.f,
            );
            gelu_inplace(&mut scratch.f);
            l.fc2.apply_into(
                self.be,
                &mut scratch.acts,
                &mut scratch.lo_buf,
                &scratch.f,
                n,
                Some(&l.fc2_b),
                &mut scratch.o,
            );
            add_into(&mut x, &scratch.o, d);
        }
        layer_norm(&x, &self.ln_post_w, &self.ln_post_b, &mut scratch.h);
        self.proj1.apply_into(
            self.be,
            &mut scratch.acts,
            &mut scratch.lo_buf,
            &scratch.h,
            n,
            Some(&self.proj1_b),
            &mut scratch.p,
        );
        gelu_inplace(&mut scratch.p);
        let mut out = Vec::new();
        self.proj2.apply_into(
            self.be,
            &mut scratch.acts,
            &mut scratch.lo_buf,
            &scratch.p,
            n,
            Some(&self.proj2_b),
            &mut out,
        );
        out
    }

    // Non-causal multi-head attention inside each window; `qkv` `[n][3 d]` (q, k, v).
    // Writes each `(window, head)` task directly into its disjoint columns of `out` (`[n][d]`).
    fn attention_into(&self, qkv: &[f32], n: usize, windows: &[(usize, usize)], out: &mut Vec<f32>) {
        let d = self.cfg.d_model;
        let heads = self.cfg.heads;
        let hd = d / heads;
        let scale = f32::lossy_from(hd).powf(-0.5);
        // Validate windows are in-bounds and pairwise disjoint before parallel raw-pointer writes.
        let mut covered = 0usize;
        for (i, &(s, len)) in windows.iter().enumerate() {
            assert!(s.checked_add(len).is_some_and(|e| e <= n), "attention window ({s}, {len}) exceeds n={n}");
            for &(s2, len2) in &windows[i + 1..] {
                assert!(s + len <= s2 || s2 + len2 <= s, "overlapping attention windows");
            }
            covered += len;
        }
        out.resize(n * d, 0.0);
        if covered < n {
            out.fill(0.0);
        }
        let out_ptr = OutPtr(out.as_mut_ptr());
        let tasks: Vec<(usize, usize, usize)> =
            windows.iter().flat_map(|&(s, len)| (0..heads).map(move |h| (s, len, h))).collect();
        let one = |&(s, len, h): &(usize, usize, usize)| {
            let mut stack_p = [0f32; 128];
            let mut heap_p = Vec::new();
            let p: &mut [f32] = if len <= stack_p.len() {
                &mut stack_p[..len]
            } else {
                heap_p.resize(len, 0.0);
                &mut heap_p
            };
            for i in 0..len {
                let q = &qkv[(s + i) * 3 * d + h * hd..(s + i) * 3 * d + (h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for (j, pj) in p.iter_mut().enumerate() {
                    let kk = &qkv[(s + j) * 3 * d + d + h * hd..(s + j) * 3 * d + d + (h + 1) * hd];
                    *pj = dot_f32(q, kk) * scale;
                    mx = mx.max(*pj);
                }
                let mut sum = 0f32;
                for pj in p.iter_mut() {
                    *pj = (*pj - mx).exp();
                    sum += *pj;
                }
                let inv = 1.0 / sum;
                // SAFETY: windows are verified pairwise disjoint and in-bounds (`s + len <= n`),
                // and heads partition each row's `d` columns into disjoint `hd`-wide slices.
                let oi = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add((s + i) * d + h * hd), hd) };
                oi.fill(0.0);
                for (j, &pj) in p.iter().enumerate() {
                    let vv = &qkv[(s + j) * 3 * d + 2 * d + h * hd..(s + j) * 3 * d + 2 * d + (h + 1) * hd];
                    let w = pj * inv;
                    for (a, &b) in oi.iter_mut().zip(vv) {
                        *a += w * b;
                    }
                }
            }
        };
        tasks.par_iter().for_each(one);
    }

    /// The whole encoder on features (`[mels][padded]`, `frames` valid): `[n][output_dim]`.
    pub fn encode_features(&self, mel: &[f32], padded: usize, frames: usize) -> Vec<f32> {
        let mut scratch = EncoderScratch::default();
        self.encode_features_with_scratch(mel, padded, frames, &mut scratch)
    }

    /// [`AudioEncoder::encode_features`] reusing `scratch`.
    pub fn encode_features_with_scratch(
        &self,
        mel: &[f32],
        padded: usize,
        frames: usize,
        scratch: &mut EncoderScratch,
    ) -> Vec<f32> {
        let chunks = padded / CHUNK_FRAMES;
        let x = self.conv_chunks_with_scratch(mel, padded, frames, 0..chunks, scratch);
        let n = x.len() / self.cfg.d_model;
        debug_assert_eq!(n, audio_tokens(frames));
        let w = self.windows(frames, n);
        self.transformer_with_scratch(x, &w, scratch)
    }

    /// 16 kHz mono PCM → decoder embeddings `[n][output_dim]`.
    pub fn encode(&self, pcm: &[f32]) -> Vec<f32> {
        let mut scratch = EncoderScratch::default();
        self.encode_with_scratch(pcm, &mut scratch)
    }

    /// [`AudioEncoder::encode`] reusing `scratch`.
    pub fn encode_with_scratch(&self, pcm: &[f32], scratch: &mut EncoderScratch) -> Vec<f32> {
        let (mel, frames, padded) = self.mel.features(pcm);
        self.encode_features_with_scratch(&mel, padded, frames, scratch)
    }
}

// One loaded tensor: f32 values (and the shape), or an int4 matrix packed for the kernels.
#[derive(Debug)]
enum Part {
    F32(Vec<f32>, Vec<usize>),
    Q4(PackedQ4),
}

struct AudioParts {
    cfg: RawAudioConfig,
    parts: HashMap<String, Part>,
}

impl AudioParts {
    fn new(cfg: RawAudioConfig, capacity: usize) -> Self {
        Self { cfg, parts: HashMap::with_capacity(capacity) }
    }

    fn add(&mut self, e: &TensorEntry, bytes: &[u8]) -> Result<(), ContainerError> {
        if bytes.len() != e.nbytes {
            return Err(ContainerError::BadTensor(format!("{}: {} bytes, expected {}", e.name, bytes.len(), e.nbytes)));
        }
        let part = match e.dtype {
            DType::F32 => {
                if !bytes.len().is_multiple_of(4) {
                    return Err(ContainerError::BadTensor(format!(
                        "{}: f32 byte length {} not multiple of 4",
                        e.name,
                        bytes.len()
                    )));
                }
                Part::F32(bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(), e.shape.clone())
            }
            DType::Lmq4 => Part::Q4(
                PackedQ4::from_lmq4(bytes, None)
                    .map(|(m, _)| m)
                    .map_err(|err| ContainerError::BadTensor(format!("{}: {err:?}", e.name)))?,
            ),
            DType::Q8Row => return Err(ContainerError::BadTensor(format!("{}: q8row not supported", e.name))),
        };
        self.parts.insert(e.name.clone(), part);
        Ok(())
    }

    fn finish(mut self) -> Result<AudioEncoder, ContainerError> {
        AudioEncoder::from_parts(self.cfg, &mut self.parts)
    }
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let d = w.len();
    rows_mut(out, d, |r, orow| {
        let xr = &x[r * d..(r + 1) * d];
        let df = f64::lossy_from(d);
        let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / df;
        let var = xr.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / df;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            orow[i] = f32::saturating_from((f64::from(xr[i]) - mean) * inv) * w[i] + b[i];
        }
    });
}

// `x += y` (rows in parallel).
fn add_into(x: &mut [f32], y: &[f32], d: usize) {
    rows_mut(x, d, |r, row| {
        for (a, b) in row.iter_mut().zip(&y[r * d..(r + 1) * d]) {
            *a += b;
        }
    });
}

/// Exact GELU `x/2 · (1 + erf(x/√2))`.
#[inline]
pub fn gelu(x: f32) -> f32 {
    let x64 = f64::from(x);
    f32::saturating_from(0.5 * x64 * (1.0 + erf(x64 * std::f64::consts::FRAC_1_SQRT_2)))
}

fn gelu_inplace(x: &mut [f32]) {
    let d = 1024.min(x.len()).max(1);
    let (head, tail) = x.split_at_mut(x.len() / d * d);
    rows_mut(head, d, |_, r| {
        for v in r.iter_mut() {
            *v = gelu(*v);
        }
    });
    for v in tail.iter_mut() {
        *v = gelu(*v);
    }
}

// erf via the complementary error function's rational approximation of Numerical Recipes
// (`erfcc`: fractional error < 1.2e-7 everywhere), in f64.
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 { 1.0 - r } else { r - 1.0 }
}

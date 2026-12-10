//! Model configuration and weights in the kernel layouts, loaded from an LMKM container.
//!
//! * body matrices: [`BodyMatrix`] — either [`PackedQ4`] (int4, group-wise) or [`PackedQ8`]
//!   (int8 per output row, LMKM version 3); `gate_up` is packed with gate and up rows
//!   interleaved per block (`[gate 0..B, up 0..B, gate B..2B, up B..2B, …]`, `B` = the weight
//!   group for Q4 or [`q8_gu_block`] for Q8) so a task that owns one `2B`-row block can apply
//!   SwiGLU immediately without waiting for the rest of the row;
//! * tied embedding / head: one [`PackedQ8`] (int8 per row), used both for the input lookup
//!   (`dequantize_row`) and the output head (all valid rows, or a trimmed copy of kept rows);
//! * optional **residual** int4 matrices (`l{i}.<m>.lo`, same shape and group as `l{i}.<m>`):
//!   the matrix is `W = W_hi + W_lo` (`s1·q1 + s2·q2`, the second term the int4 quantisation of
//!   the first one's error), i.e. int8-like precision for a few sensitive layers with the same
//!   int4 kernels: `y = x·W_hiᵀ + x·W_loᵀ`. Containers using them have LMKM version 2.

use lmk_kernels::{PackedQ4, PackedQ8, Q8Rows};
use lmk_num::SaturatingFrom;
use serde::Deserialize;

use crate::container::{ContainerError, DType, TensorEntry};

/// Decoder hyper-parameters (`config` of the container).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// Vocabulary size (`embed` rows).
    pub vocab_size: usize,
    /// Hidden residual stream dimension.
    pub hidden: usize,
    /// Number of transformer decoder layers.
    pub layers: usize,
    /// Number of query attention heads per layer.
    pub heads: usize,
    /// Number of key/value heads per layer (GQA).
    pub kv_heads: usize,
    /// Scalar dimension per attention head.
    pub head_dim: usize,
    /// MLP intermediate hidden dimension.
    pub intermediate: usize,
    /// Epsilon added inside RMSNorm.
    pub rms_eps: f32,
    /// RoPE base frequency parameter theta.
    pub rope_theta: f64,
    /// Default end-of-sequence token id.
    pub eos: u32,
}

impl Config {
    /// Query projection output width (`heads * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
    /// Key or value projection output width (`kv_heads * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Combined QKV projection output width.
    pub fn qkv_dim(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }
}

/// A body projection matrix: either group-wise int4 ([`PackedQ4`]) or per-row int8 ([`PackedQ8`]).
#[derive(Debug)]
pub enum BodyMatrix {
    /// Group-wise symmetric 4-bit packed matrix.
    Q4(PackedQ4),
    /// Per-row symmetric 8-bit packed matrix.
    Q8(PackedQ8),
}

impl BodyMatrix {
    /// Number of output rows.
    pub fn n(&self) -> usize {
        match self {
            Self::Q4(m) => m.n(),
            Self::Q8(m) => m.n(),
        }
    }

    /// Number of input reduction columns.
    pub fn k(&self) -> usize {
        match self {
            Self::Q4(m) => m.k(),
            Self::Q8(m) => m.k(),
        }
    }

    /// Number of packed 8-row panels.
    pub fn panels(&self) -> usize {
        match self {
            Self::Q4(m) => m.panels(),
            Self::Q8(m) => m.panels(),
        }
    }

    /// Resident packed storage size in bytes.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Q4(m) => m.bytes(),
            Self::Q8(m) => m.bytes(),
        }
    }

    /// Whether this matrix uses per-row int8 storage.
    pub fn is_q8(&self) -> bool {
        matches!(self, Self::Q8(_))
    }

    /// Whether this matrix uses group-wise int4 storage.
    pub fn is_q4(&self) -> bool {
        matches!(self, Self::Q4(_))
    }

    /// Returns the inner packed int4 matrix if this is [`BodyMatrix::Q4`].
    pub fn as_q4(&self) -> Option<&PackedQ4> {
        match self {
            Self::Q4(m) => Some(m),
            Self::Q8(_) => None,
        }
    }

    /// Returns the inner packed int8 matrix if this is [`BodyMatrix::Q8`].
    pub fn as_q8(&self) -> Option<&PackedQ8> {
        match self {
            Self::Q8(m) => Some(m),
            Self::Q4(_) => None,
        }
    }
}

/// Block size for interleaving gate and up rows of a `q8row` `gate_up` matrix (divides any
/// valid `intermediate`, which is a multiple of 16; `2 * block` is a multiple of `NR = 8`).
pub fn q8_gu_block(intermediate: usize) -> usize {
    if intermediate.is_multiple_of(32) { 32 } else { 16 }
}

/// One decoder layer.
#[derive(Debug)]
pub struct Layer {
    /// Pre-attention RMSNorm weights `[hidden]`.
    pub attn_norm: Vec<f32>,
    /// rows: q heads, k heads, v heads
    pub qkv: BodyMatrix,
    /// Per-head query RMSNorm weights `[head_dim]`.
    pub q_norm: Vec<f32>,
    /// Per-head key RMSNorm weights `[head_dim]`.
    pub k_norm: Vec<f32>,
    /// Attention output projection matrix.
    pub o: BodyMatrix,
    /// Pre-MLP RMSNorm weights `[hidden]`.
    pub mlp_norm: Vec<f32>,
    /// gate/up interleaved per block (see the module docs)
    pub gate_up: BodyMatrix,
    /// MLP down projection matrix.
    pub down: BodyMatrix,
    /// residual parts (`W = W_hi + W_lo`; see the module docs), same layouts as the above (Q4 only)
    pub qkv_lo: Option<PackedQ4>,
    /// Optional residual matrix for output projection `o`.
    pub o_lo: Option<PackedQ4>,
    /// Optional residual matrix for `gate_up`.
    pub gate_up_lo: Option<PackedQ4>,
    /// Optional residual matrix for `down`.
    pub down_lo: Option<PackedQ4>,
}

impl Layer {
    /// Packed bytes of the layer's matrices (incl. residual parts).
    pub fn bytes(&self) -> usize {
        let lo = [&self.qkv_lo, &self.o_lo, &self.gate_up_lo, &self.down_lo];
        self.qkv.bytes()
            + self.o.bytes()
            + self.gate_up.bytes()
            + self.down.bytes()
            + lo.iter().filter_map(|m| m.as_ref()).map(PackedQ4::bytes).sum::<usize>()
    }

    /// Whether any matrix has a residual part.
    pub fn has_residual(&self) -> bool {
        self.qkv_lo.is_some() || self.o_lo.is_some() || self.gate_up_lo.is_some() || self.down_lo.is_some()
    }

    /// Whether any body matrix uses per-row int8 weights.
    pub fn has_q8_body(&self) -> bool {
        self.qkv.is_q8() || self.o.is_q8() || self.gate_up.is_q8() || self.down.is_q8()
    }

    /// Whether any body matrix uses group-wise int4 weights.
    pub fn has_q4_body(&self) -> bool {
        self.qkv.is_q4() || self.o.is_q4() || self.gate_up.is_q4() || self.down.is_q4()
    }
}

/// All weights.
#[derive(Debug)]
pub struct Weights {
    /// Model configuration parsed from the container header.
    pub cfg: Config,
    /// Optional model identifier from the LMKM header (`model_id`).
    pub model_id: Option<String>,
    /// weight (and activation) group of the int4 body matrices (0 if all body matrices are q8row)
    pub group: usize,
    /// Transformer layers in order `0..cfg.layers`.
    pub layers: Vec<Layer>,
    /// Final pre-head RMSNorm weights `[hidden]`.
    pub norm: Vec<f32>,
    /// tied embedding / output head, all `vocab_size` rows
    pub embed: PackedQ8,
}

fn f32s(name: &str, b: &[u8]) -> Result<Vec<f32>, ContainerError> {
    if !b.len().is_multiple_of(4) {
        return Err(ContainerError::BadTensor(format!("{name}: size")));
    }
    Ok(b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

#[derive(Debug, Default)]
struct LayerParts {
    attn_norm: Option<Vec<f32>>,
    qkv: Option<BodyMatrix>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    o: Option<BodyMatrix>,
    mlp_norm: Option<Vec<f32>>,
    gate_up: Option<BodyMatrix>,
    down: Option<BodyMatrix>,
    qkv_lo: Option<PackedQ4>,
    o_lo: Option<PackedQ4>,
    gate_up_lo: Option<PackedQ4>,
    down_lo: Option<PackedQ4>,
}

#[derive(Clone, Copy, Deserialize)]
pub(crate) struct RawConfig {
    vocab_size: usize,
    hidden: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    rms_eps: f64,
    rope_theta: f64,
    eos_token_id: u32,
}

pub(crate) struct Loader {
    cfg: Config,
    model_id: Option<String>,
    entries: Vec<TensorEntry>,
    group: Option<usize>,
    embed: Option<PackedQ8>,
    norm: Option<Vec<f32>>,
    layers: Vec<LayerParts>,
}

impl Loader {
    pub(crate) fn from_header(
        model_id: Option<String>,
        raw: RawConfig,
        entries: &[TensorEntry],
    ) -> Result<Self, ContainerError> {
        let rms_eps = f32::saturating_from(raw.rms_eps);
        if !raw.rms_eps.is_finite() || raw.rms_eps < 0.0 || !rms_eps.is_finite() {
            return Err(ContainerError::BadTensor(format!("config.rms_eps: invalid {}", raw.rms_eps)));
        }
        if !raw.rope_theta.is_finite() || raw.rope_theta <= 0.0 {
            return Err(ContainerError::BadTensor(format!("config.rope_theta: invalid {}", raw.rope_theta)));
        }
        let cfg = Config {
            vocab_size: raw.vocab_size,
            hidden: raw.hidden,
            layers: raw.layers,
            heads: raw.heads,
            kv_heads: raw.kv_heads,
            head_dim: raw.head_dim,
            intermediate: raw.intermediate,
            rms_eps,
            rope_theta: raw.rope_theta,
            eos: raw.eos_token_id,
        };
        if cfg.layers == 0 || cfg.layers > 4096 {
            return Err(ContainerError::BadTensor(format!("config.layers {} out of 1..=4096", cfg.layers)));
        }
        let q_dim = cfg
            .heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| ContainerError::BadTensor("config q_dim overflow".into()))?;
        let kv_dim = cfg
            .kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| ContainerError::BadTensor("config kv_dim overflow".into()))?;
        if kv_dim.checked_mul(2).and_then(|v| v.checked_add(q_dim)).is_none()
            || cfg.intermediate.checked_mul(2).is_none()
        {
            return Err(ContainerError::BadTensor("config dimension overflow".into()));
        }
        let layers = (0..cfg.layers).map(|_| LayerParts::default()).collect();
        let mut entries = entries.to_vec();
        entries.sort_by_key(|e| e.offset);
        Ok(Self { cfg, model_id, entries, group: None, embed: None, norm: None, layers })
    }

    pub(crate) fn add(&mut self, name: &str, bytes: &[u8]) -> Result<(), ContainerError> {
        let e = self.entries.iter().find(|e| e.name == name).ok_or_else(|| ContainerError::Missing(name.into()))?;
        if bytes.len() != e.nbytes {
            return Err(ContainerError::BadTensor(format!("{name}: {} bytes, expected {}", bytes.len(), e.nbytes)));
        }
        let dtype = e.dtype;
        let cfg = &self.cfg;
        let want = |d: DType| {
            if dtype == d {
                Ok(())
            } else {
                Err(ContainerError::BadTensor(format!("{name}: dtype {dtype:?}, expected {d:?}")))
            }
        };
        let q4 = |rows: Option<&[u32]>| -> Result<PackedQ4, ContainerError> {
            want(DType::Lmq4)?;
            let (m, _) =
                PackedQ4::from_lmq4(bytes, rows).map_err(|err| ContainerError::BadTensor(format!("{name}: {err}")))?;
            Ok(m)
        };
        match name {
            "embed" => {
                want(DType::Q8Row)?;
                let rows = Q8Rows::from_bytes(cfg.vocab_size, cfg.hidden, bytes)
                    .ok_or_else(|| ContainerError::BadTensor("embed must be q8row [vocab, hidden]".into()))?;
                self.embed = Some(PackedQ8::pack(&rows));
            }
            "norm" => {
                want(DType::F32)?;
                self.norm = Some(f32s(name, bytes)?);
            }
            _ => {
                let Some((li, part)) = name.strip_prefix('l').and_then(|r| r.split_once('.')) else {
                    return Ok(());
                };
                let Ok(li) = li.parse::<usize>() else { return Ok(()) };
                if li >= self.layers.len() {
                    return Err(ContainerError::BadTensor(format!("{name}: layer out of range")));
                }
                match part {
                    "attn_norm" | "q_norm" | "k_norm" | "mlp_norm" => {
                        want(DType::F32)?;
                        let v = Some(f32s(name, bytes)?);
                        let l = &mut self.layers[li];
                        match part {
                            "attn_norm" => l.attn_norm = v,
                            "q_norm" => l.q_norm = v,
                            "k_norm" => l.k_norm = v,
                            _ => l.mlp_norm = v,
                        }
                    }
                    "qkv" | "o" | "down" => {
                        let m = match dtype {
                            DType::Lmq4 => {
                                let m = q4(None)?;
                                self.check_group(m.group())?;
                                BodyMatrix::Q4(m)
                            }
                            DType::Q8Row => {
                                let (n, k) = match part {
                                    "qkv" => (cfg.qkv_dim(), cfg.hidden),
                                    "o" => (cfg.hidden, cfg.q_dim()),
                                    _ => (cfg.hidden, cfg.intermediate),
                                };
                                let rows = Q8Rows::from_bytes(n, k, bytes).ok_or_else(|| {
                                    ContainerError::BadTensor(format!("{name}: must be q8row [{n}, {k}]"))
                                })?;
                                BodyMatrix::Q8(PackedQ8::pack(&rows))
                            }
                            DType::F32 => {
                                return Err(ContainerError::BadTensor(format!(
                                    "{name}: dtype {dtype:?}, expected Lmq4 or Q8Row"
                                )));
                            }
                        };
                        let l = &mut self.layers[li];
                        match part {
                            "qkv" => l.qkv = Some(m),
                            "o" => l.o = Some(m),
                            _ => l.down = Some(m),
                        }
                    }
                    "qkv.lo" | "o.lo" | "down.lo" => {
                        let m = q4(None)?;
                        self.check_group(m.group())?;
                        let l = &mut self.layers[li];
                        match part {
                            "qkv.lo" => l.qkv_lo = Some(m),
                            "o.lo" => l.o_lo = Some(m),
                            _ => l.down_lo = Some(m),
                        }
                    }
                    "gate_up" => {
                        let m = match dtype {
                            DType::Lmq4 => {
                                // Validate LMQ4 header dims before allocating `gate_up_order`.
                                let n_hdr = bytes
                                    .get(8..12)
                                    .and_then(|b| usize::try_from(u32::from_le_bytes(b.try_into().expect("4"))).ok())
                                    .unwrap_or(0);
                                let g = bytes
                                    .get(16..20)
                                    .and_then(|b| usize::try_from(u32::from_le_bytes(b.try_into().expect("4"))).ok())
                                    .unwrap_or(0);
                                let want_n = cfg.intermediate.checked_mul(2).ok_or_else(|| {
                                    ContainerError::BadTensor(format!("{name}: intermediate overflow"))
                                })?;
                                if cfg.intermediate == 0
                                    || g == 0
                                    || !cfg.intermediate.is_multiple_of(g)
                                    || n_hdr != want_n
                                {
                                    return Err(ContainerError::BadTensor(format!(
                                        "{name}: bad group {g} or rows {n_hdr} (expected {want_n})"
                                    )));
                                }
                                let m = q4(Some(&gate_up_order(cfg.intermediate, g)))?;
                                self.check_group(m.group())?;
                                BodyMatrix::Q4(m)
                            }
                            DType::Q8Row => {
                                if cfg.intermediate == 0 || !cfg.intermediate.is_multiple_of(16) {
                                    return Err(ContainerError::BadTensor(format!(
                                        "{name}: intermediate {} must be a positive multiple of 16",
                                        cfg.intermediate
                                    )));
                                }
                                let want_n = cfg.intermediate.checked_mul(2).ok_or_else(|| {
                                    ContainerError::BadTensor(format!("{name}: intermediate overflow"))
                                })?;
                                let rows = Q8Rows::from_bytes(want_n, cfg.hidden, bytes).ok_or_else(|| {
                                    ContainerError::BadTensor(format!(
                                        "{name}: must be q8row [{want_n}, {}]",
                                        cfg.hidden
                                    ))
                                })?;
                                let blk = q8_gu_block(cfg.intermediate);
                                BodyMatrix::Q8(PackedQ8::pack_rows(&rows, &gate_up_order(cfg.intermediate, blk)))
                            }
                            DType::F32 => {
                                return Err(ContainerError::BadTensor(format!(
                                    "{name}: dtype {dtype:?}, expected Lmq4 or Q8Row"
                                )));
                            }
                        };
                        self.layers[li].gate_up = Some(m);
                    }
                    "gate_up.lo" => {
                        let n_hdr = bytes
                            .get(8..12)
                            .and_then(|b| usize::try_from(u32::from_le_bytes(b.try_into().expect("4"))).ok())
                            .unwrap_or(0);
                        let g = bytes
                            .get(16..20)
                            .and_then(|b| usize::try_from(u32::from_le_bytes(b.try_into().expect("4"))).ok())
                            .unwrap_or(0);
                        let want_n = cfg
                            .intermediate
                            .checked_mul(2)
                            .ok_or_else(|| ContainerError::BadTensor(format!("{name}: intermediate overflow")))?;
                        if cfg.intermediate == 0 || g == 0 || !cfg.intermediate.is_multiple_of(g) || n_hdr != want_n {
                            return Err(ContainerError::BadTensor(format!(
                                "{name}: bad group {g} or rows {n_hdr} (expected {want_n})"
                            )));
                        }
                        let m = q4(Some(&gate_up_order(cfg.intermediate, g)))?;
                        self.check_group(m.group())?;
                        self.layers[li].gate_up_lo = Some(m);
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn check_group(&mut self, g: usize) -> Result<(), ContainerError> {
        match self.group {
            None => {
                self.group = Some(g);
                Ok(())
            }
            Some(x) if x == g => Ok(()),
            Some(x) => Err(ContainerError::BadTensor(format!("mixed groups {x} / {g}"))),
        }
    }

    pub(crate) fn finish(self) -> Result<Weights, ContainerError> {
        let cfg = self.cfg;
        let miss = |s: String| ContainerError::Missing(s);
        if cfg.layers == 0 || cfg.vocab_size == 0 || cfg.heads == 0 || cfg.kv_heads == 0 {
            return Err(ContainerError::BadTensor("config dimensions must be positive".into()));
        }
        if !cfg.heads.is_multiple_of(cfg.kv_heads) {
            return Err(ContainerError::BadTensor(format!(
                "heads {} must be a multiple of kv_heads {}",
                cfg.heads, cfg.kv_heads
            )));
        }
        if cfg.head_dim == 0 || cfg.head_dim > 256 || !cfg.head_dim.is_multiple_of(16) {
            return Err(ContainerError::BadTensor(format!(
                "head_dim {} must be a multiple of 16 in 16..=256",
                cfg.head_dim
            )));
        }
        if cfg.hidden == 0 || !cfg.hidden.is_multiple_of(16) {
            return Err(ContainerError::BadTensor(format!("hidden {} must be a positive multiple of 16", cfg.hidden)));
        }
        if cfg.intermediate == 0 || !cfg.intermediate.is_multiple_of(16) {
            return Err(ContainerError::BadTensor(format!(
                "intermediate {} must be a positive multiple of 16",
                cfg.intermediate
            )));
        }
        let mut layers = Vec::with_capacity(cfg.layers);
        for (i, p) in self.layers.into_iter().enumerate() {
            let m = |n: &str| miss(format!("l{i}.{n}"));
            let l = Layer {
                attn_norm: p.attn_norm.ok_or_else(|| m("attn_norm"))?,
                qkv: p.qkv.ok_or_else(|| m("qkv"))?,
                q_norm: p.q_norm.ok_or_else(|| m("q_norm"))?,
                k_norm: p.k_norm.ok_or_else(|| m("k_norm"))?,
                o: p.o.ok_or_else(|| m("o"))?,
                mlp_norm: p.mlp_norm.ok_or_else(|| m("mlp_norm"))?,
                gate_up: p.gate_up.ok_or_else(|| m("gate_up"))?,
                down: p.down.ok_or_else(|| m("down"))?,
                qkv_lo: p.qkv_lo,
                o_lo: p.o_lo,
                gate_up_lo: p.gate_up_lo,
                down_lo: p.down_lo,
            };
            let same = |lo: &Option<PackedQ4>, hi: &BodyMatrix| {
                lo.as_ref().is_none_or(|x| hi.is_q4() && x.n() == hi.n() && x.k() == hi.k())
            };
            if !(same(&l.qkv_lo, &l.qkv)
                && same(&l.o_lo, &l.o)
                && same(&l.gate_up_lo, &l.gate_up)
                && same(&l.down_lo, &l.down))
            {
                return Err(ContainerError::BadTensor(format!(
                    "layer {i}: residual shape or dtype differs from its matrix"
                )));
            }
            let ok = l.qkv.n() == cfg.qkv_dim()
                && l.qkv.k() == cfg.hidden
                && l.o.n() == cfg.hidden
                && l.o.k() == cfg.q_dim()
                && l.gate_up.n() == 2 * cfg.intermediate
                && l.gate_up.k() == cfg.hidden
                && l.down.n() == cfg.hidden
                && l.down.k() == cfg.intermediate
                && l.q_norm.len() == cfg.head_dim
                && l.k_norm.len() == cfg.head_dim
                && l.attn_norm.len() == cfg.hidden
                && l.mlp_norm.len() == cfg.hidden;
            if !ok {
                return Err(ContainerError::BadTensor(format!("layer {i}: unexpected shapes")));
            }
            layers.push(l);
        }
        let has_q4 = layers.iter().any(Layer::has_q4_body);
        let group = if has_q4 {
            let g = self.group.ok_or_else(|| miss("layers".into()))?;
            if g == 0
                || g > 256
                || !cfg.head_dim.is_multiple_of(g)
                || !cfg.intermediate.is_multiple_of(g)
                || !cfg.hidden.is_multiple_of(g)
                || !g.is_multiple_of(16)
            {
                return Err(ContainerError::BadTensor(format!(
                    "group {g} must be a multiple of 16 (<= 256) dividing hidden, head_dim and intermediate"
                )));
            }
            g
        } else {
            0
        };
        let norm = self.norm.ok_or_else(|| miss("norm".into()))?;
        let embed = self.embed.ok_or_else(|| miss("embed".into()))?;
        if norm.len() != cfg.hidden {
            return Err(ContainerError::BadTensor("norm size".into()));
        }
        Ok(Weights { cfg, model_id: self.model_id, group, layers, norm, embed })
    }
}

/// Row order of the packed gate_up matrix: `[gate 0..g, up 0..g, gate g..2g, up g..2g, …]`.
pub fn gate_up_order(intermediate: usize, group: usize) -> Vec<u32> {
    let mut rows = Vec::with_capacity(2 * intermediate);
    for b in 0..intermediate / group {
        rows.extend((b * group..(b + 1) * group).map(|r| u32::try_from(r).expect("gate row fits in u32")));
        rows.extend((b * group..(b + 1) * group).map(|r| u32::try_from(intermediate + r).expect("up row fits in u32")));
    }
    rows
}

impl Weights {
    /// Resident bytes of the packed weights.
    pub fn bytes(&self) -> usize {
        self.embed.bytes() + self.layers.iter().map(Layer::bytes).sum::<usize>()
    }

    /// Whether any layer has residual (`.lo`) matrices.
    pub fn has_residual(&self) -> bool {
        self.layers.iter().any(Layer::has_residual)
    }

    /// Whether any layer has per-row int8 body matrices.
    pub fn has_q8_body(&self) -> bool {
        self.layers.iter().any(Layer::has_q8_body)
    }

    /// Whether any layer has group-wise int4 body matrices.
    pub fn has_q4_body(&self) -> bool {
        self.layers.iter().any(Layer::has_q4_body)
    }
}

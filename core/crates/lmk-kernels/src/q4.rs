//! Canonical int4 weight matrix: the interchange / on-disk format every backend packs from.
//!
//! A matrix `W` has `n` output rows and `k` input columns (`y = x · Wᵀ`). Each row is split
//! into groups of `group` consecutive columns; every (row, group) has one scale `s` and the
//! weights are `w[r][c] = s[r][c / group] * q[r][c]` with `q` a signed 4-bit integer in
//! `[-8, 7]` (symmetric: there is no zero point).
//!
//! Byte encoding (little-endian), see `README.md` ("LMQ4"):
//!
//! | offset | size | field |
//! |---|---|---|
//! | 0 | 4 | magic `b"LMQ4"` |
//! | 4 | 4 | version (`1`) |
//! | 8 | 4 | `n` (rows) |
//! | 12 | 4 | `k` (columns) |
//! | 16 | 4 | `group` |
//! | 20 | 4 | scale dtype: `0` = f16, `1` = f32 |
//! | 24 | 8 | reserved, zero |
//! | 32 | `n·(k/group)·{2,4}` | scales, row-major `[n][k/group]` |
//! | … | `n·k/2` | weights, row-major; byte `i` of a row holds column `2i` in its low nibble and `2i+1` in its high nibble, each stored offset-binary `u = q + 8` (`0..=15`) |

use std::fmt;

use half::f16;
use lmk_num::SaturatingFrom;

/// File magic of the canonical encoding.
pub const MAGIC: [u8; 4] = *b"LMQ4";
/// Current encoding version.
pub const VERSION: u32 = 1;
/// Header size in bytes.
pub const HEADER_LEN: usize = 32;

/// Storage type of the per-group scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaleDtype {
    /// IEEE 754 binary16 scales (2 bytes per scale).
    F16,
    /// IEEE 754 binary32 scales (4 bytes per scale).
    F32,
}

impl ScaleDtype {
    fn code(self) -> u32 {
        match self {
            Self::F16 => 0,
            Self::F32 => 1,
        }
    }

    /// Bytes per scale.
    pub fn size(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Per-(row, group) scales, row-major `[n][k / group]`.
#[derive(Clone, Debug, PartialEq)]
pub enum Scales {
    /// f16 scales, convertible to f32 without precision loss.
    F16(Vec<f16>),
    /// f32 scales.
    F32(Vec<f32>),
}

impl Scales {
    /// Scale `i` as f32 (f16 converts exactly).
    #[inline]
    pub fn get(&self, i: usize) -> f32 {
        match self {
            Self::F16(v) => v[i].to_f32(),
            Self::F32(v) => v[i],
        }
    }

    /// Number of stored scales.
    pub fn len(&self) -> usize {
        match self {
            Self::F16(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    /// Whether there are zero scales.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element storage type.
    pub fn dtype(&self) -> ScaleDtype {
        match self {
            Self::F16(_) => ScaleDtype::F16,
            Self::F32(_) => ScaleDtype::F32,
        }
    }
}

/// Errors from building or decoding a [`Q4Matrix`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Q4Error {
    /// Missing or invalid `"LMQ4"` file magic.
    BadMagic,
    /// Unsupported format version.
    BadVersion(u32),
    /// Unknown scale dtype tag.
    BadDtype(u32),
    /// Invalid or overflowing matrix/group dimensions.
    BadShape(String),
    /// Input buffer shorter than the header or encoded tensor payload.
    Truncated {
        /// Bytes required.
        need: usize,
        /// Bytes available.
        have: usize,
    },
}

impl fmt::Display for Q4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not an LMQ4 matrix (bad magic)"),
            Self::BadVersion(v) => write!(f, "unsupported LMQ4 version {v}"),
            Self::BadDtype(d) => write!(f, "unknown scale dtype {d}"),
            Self::BadShape(s) => write!(f, "bad shape: {s}"),
            Self::Truncated { need, have } => write!(f, "truncated: need {need} bytes, have {have}"),
        }
    }
}

impl std::error::Error for Q4Error {}

/// Checks the shape constraints shared by every backend: `n, k > 0`, `group` a positive
/// multiple of 16 (the kernels walk groups in 16-column steps; 32/64/128 are the intended
/// sizes) and `k` a multiple of `group`.
pub fn check_shape(n: usize, k: usize, group: usize) -> Result<(), Q4Error> {
    if n == 0 || k == 0 {
        return Err(Q4Error::BadShape(format!("n={n} k={k} must be positive")));
    }
    if group == 0 || !group.is_multiple_of(16) {
        return Err(Q4Error::BadShape(format!("group {group} must be a positive multiple of 16")));
    }
    if !k.is_multiple_of(group) {
        return Err(Q4Error::BadShape(format!("k={k} is not a multiple of group {group}")));
    }
    // i32 group sums of |x·q| <= 128*8*group stay exact in f32 below 2^24
    if group > 8192 {
        return Err(Q4Error::BadShape(format!("group {group} too large (max 8192)")));
    }
    if n > u32::MAX as usize || k > u32::MAX as usize {
        return Err(Q4Error::BadShape("n and k must fit in u32".into()));
    }
    Ok(())
}

/// Canonical (unpacked) int4 matrix. See the module docs for the layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Q4Matrix {
    n: usize,
    k: usize,
    group: usize,
    // `n * k / 2` bytes, offset-binary nibbles (`q + 8`), even column in the low nibble.
    qs: Vec<u8>,
    scales: Scales,
}

impl Q4Matrix {
    /// Builds a matrix from already encoded parts (`qs`: offset-binary nibbles).
    pub fn from_parts(n: usize, k: usize, group: usize, qs: Vec<u8>, scales: Scales) -> Result<Self, Q4Error> {
        check_shape(n, k, group)?;
        let want_qs =
            n.checked_mul(k / 2).ok_or_else(|| Q4Error::BadShape(format!("n={n} k={k} byte size overflow")))?;
        if qs.len() != want_qs {
            return Err(Q4Error::BadShape(format!("qs has {} bytes, want {want_qs}", qs.len())));
        }
        let want_scales = n
            .checked_mul(k / group)
            .ok_or_else(|| Q4Error::BadShape(format!("n={n} k={k} group={group} scale count overflow")))?;
        if scales.len() != want_scales {
            return Err(Q4Error::BadShape(format!("{} scales, want {want_scales}", scales.len())));
        }
        Ok(Self { n, k, group, qs, scales })
    }

    /// Builds a matrix from signed values `q[r * k + c]` in `[-8, 7]`.
    pub fn from_q(n: usize, k: usize, group: usize, q: &[i8], scales: Scales) -> Result<Self, Q4Error> {
        check_shape(n, k, group)?;
        let nk = n.checked_mul(k).ok_or_else(|| Q4Error::BadShape(format!("n={n} k={k} overflow")))?;
        if q.len() != nk {
            return Err(Q4Error::BadShape(format!("q has {} values, want {nk}", q.len())));
        }
        if let Some(bad) = q.iter().find(|&&v| !(-8..=7).contains(&v)) {
            return Err(Q4Error::BadShape(format!("q value {bad} outside [-8, 7]")));
        }
        let qs = q
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[a, b]| (a + 8).cast_unsigned() | ((b + 8).cast_unsigned() << 4))
            .collect();
        Self::from_parts(n, k, group, qs, scales)
    }

    /// Symmetric round-to-nearest quantisation of row-major f32 weights `w[n][k]`:
    /// `s = absmax(group) / 7`, `q = clamp(round(w / s), -8, 7)` (the scale is rounded to the
    /// storage dtype first, so `q` uses the stored scale). A baseline only: better quantisers
    /// (GPTQ/AWQ-style) can emit this format directly.
    pub fn quantize(w: &[f32], n: usize, k: usize, group: usize, dtype: ScaleDtype) -> Result<Self, Q4Error> {
        check_shape(n, k, group)?;
        let nk = n.checked_mul(k).ok_or_else(|| Q4Error::BadShape(format!("n={n} k={k} overflow")))?;
        if w.len() != nk {
            return Err(Q4Error::BadShape(format!("w has {} values, want {nk}", w.len())));
        }
        let groups = k / group;
        let mut q = vec![0i8; n * k];
        let mut s16 = Vec::new();
        let mut s32 = Vec::new();
        for r in 0..n {
            for g in 0..groups {
                let src = &w[r * k + g * group..r * k + (g + 1) * group];
                let amax = src.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let s = amax / 7.0;
                let s = match dtype {
                    ScaleDtype::F16 => {
                        let h = f16::from_f32(s);
                        s16.push(h);
                        h.to_f32()
                    }
                    ScaleDtype::F32 => {
                        s32.push(s);
                        s
                    }
                };
                let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                for (c, &v) in src.iter().enumerate() {
                    q[r * k + g * group + c] = i8::saturating_from((v * inv).round_ties_even().clamp(-8.0, 7.0));
                }
            }
        }
        let scales = match dtype {
            ScaleDtype::F16 => Scales::F16(s16),
            ScaleDtype::F32 => Scales::F32(s32),
        };
        Self::from_q(n, k, group, &q, scales)
    }

    /// Output rows (`n`).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Input columns (`k`).
    pub fn k(&self) -> usize {
        self.k
    }

    /// Quantisation group size.
    pub fn group(&self) -> usize {
        self.group
    }

    /// Groups per row (`k / group`).
    pub fn groups(&self) -> usize {
        self.k / self.group
    }

    /// Packed offset-binary nibbles (`n * k / 2` bytes).
    pub fn qs(&self) -> &[u8] {
        &self.qs
    }

    /// Per-(row, group) scales.
    pub fn scales(&self) -> &Scales {
        &self.scales
    }

    /// Offset-binary nibble `q + 8` of (row, col).
    #[inline]
    pub fn u(&self, row: usize, col: usize) -> u8 {
        let b = self.qs[row * (self.k / 2) + col / 2];
        if col.is_multiple_of(2) { b & 0x0F } else { b >> 4 }
    }

    /// Signed weight value `q` of (row, col), in `[-8, 7]`.
    #[inline]
    pub fn q(&self, row: usize, col: usize) -> i8 {
        self.u(row, col).cast_signed() - 8
    }

    /// Scale of (row, group) as f32.
    #[inline]
    pub fn scale(&self, row: usize, g: usize) -> f32 {
        self.scales.get(row * self.groups() + g)
    }

    /// Dequantised row `row` into `out[..k]` (`s * q`, one f32 multiply each).
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        for (c, o) in out[..self.k].iter_mut().enumerate() {
            *o = self.scale(row, c / self.group) * f32::from(self.q(row, c));
        }
    }

    /// Size of the canonical encoding in bytes.
    pub fn encoded_len(&self) -> usize {
        HEADER_LEN + self.scales.len() * self.scales.dtype().size() + self.qs.len()
    }

    /// Appends the canonical encoding to `out`.
    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.reserve(self.encoded_len());
        out.extend_from_slice(&MAGIC);
        for v in [
            VERSION,
            u32::try_from(self.n).expect("checked in check_shape"),
            u32::try_from(self.k).expect("checked in check_shape"),
            u32::try_from(self.group).expect("checked in check_shape"),
            self.scales.dtype().code(),
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&[0u8; 8]);
        match &self.scales {
            Scales::F16(v) => v.iter().for_each(|s| out.extend_from_slice(&s.to_bits().to_le_bytes())),
            Scales::F32(v) => v.iter().for_each(|s| out.extend_from_slice(&s.to_le_bytes())),
        }
        out.extend_from_slice(&self.qs);
    }

    /// The canonical encoding.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write_to(&mut out);
        out
    }

    /// Decodes one matrix from the start of `bytes`; returns it and the bytes consumed.
    pub fn from_bytes(bytes: &[u8]) -> Result<(Self, usize), Q4Error> {
        let need = |n: usize| {
            if bytes.len() < n { Err(Q4Error::Truncated { need: n, have: bytes.len() }) } else { Ok(()) }
        };
        need(HEADER_LEN)?;
        if bytes[..4] != MAGIC {
            return Err(Q4Error::BadMagic);
        }
        let word =
            |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("slice has exact 4-byte width"));
        let version = word(1);
        let n = usize::try_from(word(2)).map_err(|_| Q4Error::BadShape("n overflow".into()))?;
        let k = usize::try_from(word(3)).map_err(|_| Q4Error::BadShape("k overflow".into()))?;
        let group = usize::try_from(word(4)).map_err(|_| Q4Error::BadShape("group overflow".into()))?;
        let dtype = word(5);
        if version != VERSION {
            return Err(Q4Error::BadVersion(version));
        }
        check_shape(n, k, group)?;
        let dtype = match dtype {
            0 => ScaleDtype::F16,
            1 => ScaleDtype::F32,
            d => return Err(Q4Error::BadDtype(d)),
        };
        let n_scales = n.checked_mul(k / group).ok_or_else(|| Q4Error::BadShape("scale count overflow".into()))?;
        let s_bytes =
            n_scales.checked_mul(dtype.size()).ok_or_else(|| Q4Error::BadShape("scale byte size overflow".into()))?;
        let s_end = HEADER_LEN.checked_add(s_bytes).ok_or_else(|| Q4Error::BadShape("scale offset overflow".into()))?;
        let q_bytes = n.checked_mul(k / 2).ok_or_else(|| Q4Error::BadShape("weight byte size overflow".into()))?;
        let end = s_end.checked_add(q_bytes).ok_or_else(|| Q4Error::BadShape("matrix byte size overflow".into()))?;
        need(end)?;
        let raw = &bytes[HEADER_LEN..s_end];
        let scales = match dtype {
            ScaleDtype::F16 => {
                Scales::F16(raw.as_chunks::<2>().0.iter().map(|&b| f16::from_bits(u16::from_le_bytes(b))).collect())
            }
            ScaleDtype::F32 => Scales::F32(raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()),
        };
        let m = Self::from_parts(n, k, group, bytes[s_end..end].to_vec(), scales)?;
        Ok((m, end))
    }
}

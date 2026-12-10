//! int8 per-row weights (the tied embedding / output head).
//!
//! * Canonical: [`Q8Rows`], `n × k` int8 `q in [-127, 127]` and one f32 scale per row
//!   (`w = s[row] · q`); the LMKM container stores it as f32 scales then the bytes.
//! * Kernel layout: [`PackedQ8`], panels of [`NR`] = 8 rows, each panel
//!   `[8 × f32 row scales][k/4 chunk lines of 32 bytes]`; chunk `c` covers columns
//!   `4c..4c+4`, row slot `s` owns bytes `4s..4s+4` (`u = q + 128`, offset binary). A 16-byte
//!   half-line is a tile of 4 rows × 4 columns, lane = row, as in the int4 layout.
//!
//! Arithmetic contract (all backends, bit-exact): with one activation group per row
//! (`acts.group == k`): `isum = Σ_c x_q · q` (exact i32), `y = (f32(isum) · s_w) · s_x`.

use lmk_num::SaturatingFrom;

use crate::packed::{AlignedBuf, NR};

/// Canonical int8 per-row matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8Rows {
    n: usize,
    k: usize,
    q: Vec<i8>,
    scale: Vec<f32>,
}

impl Q8Rows {
    /// Builds canonical int8 rows after validating dimensions (`k` multiple of 16).
    pub fn new(n: usize, k: usize, q: Vec<i8>, scale: Vec<f32>) -> Self {
        assert!(n > 0 && k > 0 && k.is_multiple_of(16), "k={k} must be a positive multiple of 16");
        assert_eq!(q.len(), n * k);
        assert_eq!(scale.len(), n);
        Self { n, k, q, scale }
    }

    /// Parses the container encoding: `n` f32 scales, then `n·k` int8.
    pub fn from_bytes(n: usize, k: usize, b: &[u8]) -> Option<Self> {
        if n == 0 || k == 0 || !k.is_multiple_of(16) {
            return None;
        }
        let scale_bytes = n.checked_mul(4)?;
        let q_bytes = n.checked_mul(k)?;
        let total = scale_bytes.checked_add(q_bytes)?;
        if b.len() != total {
            return None;
        }
        let scale = b[..scale_bytes].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        let q = b[scale_bytes..].iter().map(|&v| v.cast_signed()).collect();
        Some(Self { n, k, q, scale })
    }

    /// Round-to-nearest quantisation of a float matrix (`s = absmax / 127`).
    pub fn quantize(w: &[f32], n: usize, k: usize) -> Self {
        assert_eq!(w.len(), n * k);
        let mut q = vec![0i8; n * k];
        let mut scale = vec![0f32; n];
        for r in 0..n {
            let row = &w[r * k..(r + 1) * k];
            let amax = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            scale[r] = s;
            for (d, &v) in q[r * k..(r + 1) * k].iter_mut().zip(row) {
                *d = i8::saturating_from((v / s).round_ties_even().clamp(-127.0, 127.0));
            }
        }
        Self::new(n, k, q, scale)
    }

    /// Output rows (`n`).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Input columns (`k`).
    pub fn k(&self) -> usize {
        self.k
    }

    /// Quantised values of row `r`.
    pub fn row(&self, r: usize) -> &[i8] {
        &self.q[r * self.k..(r + 1) * self.k]
    }

    /// Scale of row `r`.
    pub fn scale(&self, r: usize) -> f32 {
        self.scale[r]
    }

    /// `out[c] = s · q`.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        let s = self.scale[r];
        for (o, &q) in out[..self.k].iter_mut().zip(self.row(r)) {
            *o = s * f32::from(q);
        }
    }
}

/// int8 weights in the kernel layout (see the module docs).
#[derive(Clone, Debug)]
pub struct PackedQ8 {
    n: usize,
    k: usize,
    data: AlignedBuf,
}

impl PackedQ8 {
    /// Bytes per panel.
    pub fn panel_stride(k: usize) -> usize {
        4 * NR + NR * k
    }

    /// Packs all rows of `src`.
    pub fn pack(src: &Q8Rows) -> Self {
        let n = u32::try_from(src.n()).expect("rows fit in u32");
        let rows: Vec<u32> = (0..n).collect();
        Self::pack_rows(src, &rows)
    }

    /// Packs the selected rows (output `i` = source row `rows[i]`).
    pub fn pack_rows(src: &Q8Rows, rows: &[u32]) -> Self {
        assert!(!rows.is_empty(), "no rows selected");
        let k = src.k();
        let stride = Self::panel_stride(k);
        let n = rows.len();
        let panels = n.div_ceil(NR);
        let mut data = AlignedBuf::zeroed(panels * stride);
        let bytes = data.as_bytes_mut();
        for (i, &r) in rows.iter().enumerate() {
            let (p, slot) = (i / NR, i % NR);
            let panel = &mut bytes[p * stride..(p + 1) * stride];
            panel[4 * slot..4 * slot + 4].copy_from_slice(&src.scale(r as usize).to_le_bytes());
            let row = src.row(r as usize);
            for c in 0..k / 4 {
                let o = 4 * NR + 4 * NR * c + 4 * slot;
                for j in 0..4 {
                    panel[o + j] = row[4 * c + j].cast_unsigned() ^ 0x80;
                }
            }
        }
        // padding slots: u = 128 (q = 0), scale 0
        for i in n..panels * NR {
            let (p, slot) = (i / NR, i % NR);
            let panel = &mut bytes[p * stride..(p + 1) * stride];
            for c in 0..k / 4 {
                let o = 4 * NR + 4 * NR * c + 4 * slot;
                panel[o..o + 4].fill(0x80);
            }
        }
        Self { n, k, data }
    }

    /// A new packed matrix of the selected rows of this one (output `i` = row `rows[i]`): a
    /// strided 4-byte copy per row (trimmed head from the full packed head, no canonical copy
    /// needed).
    #[must_use]
    pub fn select_rows(&self, rows: &[u32]) -> Self {
        assert!(!rows.is_empty(), "no rows selected");
        let k = self.k;
        let stride = Self::panel_stride(k);
        let lines = stride / (4 * NR);
        let n = rows.len();
        let panels = n.div_ceil(NR);
        let mut data = AlignedBuf::zeroed(panels * stride);
        {
            let dst = data.as_u32_slice_mut();
            let src = self.data.as_u32_slice();
            for (i, &r) in rows.iter().enumerate() {
                let r = r as usize;
                assert!(r < self.n, "row {r} out of range (n = {})", self.n);
                let (dp, ds) = (i / NR, i % NR);
                let (sp, ss) = (r / NR, r % NR);
                for t in 0..lines {
                    dst[(dp * lines + t) * NR + ds] = src[(sp * lines + t) * NR + ss];
                }
            }
        }
        let bytes = data.as_bytes_mut();
        for i in n..panels * NR {
            let (p, slot) = (i / NR, i % NR);
            let panel = &mut bytes[p * stride..(p + 1) * stride];
            for c in 0..k / 4 {
                let o = 4 * NR + 4 * NR * c + 4 * slot;
                panel[o..o + 4].fill(0x80);
            }
        }
        Self { n, k, data }
    }

    /// Output rows (`n`).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Input columns (`k`).
    pub fn k(&self) -> usize {
        self.k
    }

    /// Number of 8-row panels.
    pub fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }

    /// Packed size in bytes.
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// Raw pointer to panel `p`.
    pub fn panel_ptr(&self, p: usize) -> *const u8 {
        assert!(p < self.panels());
        // SAFETY: in bounds (p < panels).
        unsafe { self.data.as_ptr().add(p * Self::panel_stride(self.k)) }
    }

    /// Weight `q` of (row, col).
    pub fn q(&self, row: usize, col: usize) -> i8 {
        let stride = Self::panel_stride(self.k);
        let b = self.data.as_bytes()[(row / NR) * stride + 4 * NR + 4 * NR * (col / 4) + 4 * (row % NR) + col % 4];
        (b ^ 0x80).cast_signed()
    }

    /// Scale of row `row`.
    pub fn scale(&self, row: usize) -> f32 {
        let o = (row / NR) * Self::panel_stride(self.k) + 4 * (row % NR);
        let b = self.data.as_bytes();
        f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
    }

    /// `out[c] = s · q` (embedding lookup from the packed head).
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.n);
        let stride = Self::panel_stride(self.k);
        let panel = &self.data.as_bytes()[(row / NR) * stride..(row / NR + 1) * stride];
        let slot = row % NR;
        let s = self.scale(row);
        for c in 0..self.k / 4 {
            let o = 4 * NR + 4 * NR * c + 4 * slot;
            for j in 0..4 {
                out[4 * c + j] = s * f32::from((panel[o + j] ^ 0x80).cast_signed());
            }
        }
    }
}

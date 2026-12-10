//! Kernel layout: weights interleaved in panels of [`NR`] = 8 output rows.
//!
//! The SIMD backends keep *one output row per 32-bit lane*: a 16-byte vector holds 4 rows × 4
//! consecutive columns, so `dot(4×i8 weights, 4×i8 activations) → i32 lane` (aarch64 `sdot`)
//! accumulates each row's group sum in its own lane and no horizontal reduction is ever needed.
//! Two such vectors share one 16-byte load as low/high nibbles.
//!
//! Panel `p` covers rows `8p .. 8p+8` (rows past `n` are zero padding): a scale block, then a
//! weight block.
//!
//! ```text
//! scale block:  groups x 8 scales (group-major, row slot 0..8; padding rows 0), stored as
//!               f16 (2 bytes, exactly the file's values) or f32 (4 bytes)
//! weight block: groups x group/8 chunks of 32 bytes; chunk (g, c) covers columns
//!               k0 = g·group + 8c .. k0+8:
//!     byte 4s + j (row slot s in 0..8, j in 0..4):
//!        low nibble  = u[row][k0 + j]
//!        high nibble = u[row][k0 + 4 + j]          (u = q + 8, offset binary)
//! ```
//!
//! Each 16-byte half of a chunk is a *tile* of 4 rows. For a tile `v`, `v & 0x0F` is the
//! vector for columns `k0..k0+4` and `v >> 4` the one for `k0+4..k0+8`, each with lanes = rows.
//! A row's 4 bytes in a chunk are contiguous, which keeps single-row access (gathered rows)
//! cheap. The kernels read scales as f32: the drivers convert a panel's f16 scale block once
//! (exactly) into a small buffer shared by all activation-row blocks. f16 scales: 4.5
//! bits/weight at group 32 (f32: 5.0), 4.25 at 64.

use half::f16;

use crate::q4::{HEADER_LEN, MAGIC, Q4Error, Q4Matrix, ScaleDtype, VERSION, check_shape};

/// Output rows per panel.
pub const NR: usize = 8;

/// 16-byte aligned byte buffer.
#[derive(Clone, Debug, Default)]
pub struct AlignedBuf {
    words: Vec<u128>,
    len: usize,
}

impl AlignedBuf {
    /// `len` zero bytes.
    pub fn zeroed(len: usize) -> Self {
        Self { words: vec![0u128; len.div_ceil(16)], len }
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Byte slice view.
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: u128 storage reinterpreted as bytes; `len <= 16 * words.len()`.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.len) }
    }

    /// Mutable byte slice view.
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above; exclusive borrow.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u8>(), self.len) }
    }

    // View as `u32` words (`len / 4` words).
    pub(crate) fn as_u32_slice(&self) -> &[u32] {
        // SAFETY: u128 backing is 16-byte aligned (>= 4-byte u32 alignment).
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u32>(), self.len / 4) }
    }

    // Mutable view as `u32` words (`len / 4` words).
    pub(crate) fn as_u32_slice_mut(&mut self) -> &mut [u32] {
        // SAFETY: u128 backing is 16-byte aligned (>= 4-byte u32 alignment); exclusive borrow.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<u32>(), self.len / 4) }
    }

    /// Base byte pointer.
    pub fn as_ptr(&self) -> *const u8 {
        self.words.as_ptr().cast::<u8>()
    }
}

/// Byte geometry of a packed matrix (shared by [`PackedQ4`] and gather scratch panels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanelGeom {
    /// Reduction columns (`k`).
    pub k: usize,
    /// Columns per quantisation group.
    pub group: usize,
    /// 2 (f16) or 4 (f32)
    pub scale_bytes: usize,
    /// Bytes of the scale block (= offset of the weight block).
    pub weights_off: usize,
    /// Bytes per panel.
    pub panel_stride: usize,
}

impl PanelGeom {
    /// Builds panel geometry or panics on overflow/invalid dimensions.
    pub fn new(k: usize, group: usize, scale_dtype: ScaleDtype) -> Self {
        Self::checked_new(k, group, scale_dtype).expect("panel geometry overflow")
    }

    /// Checked constructor returning `None` on invalid dimensions or byte-size overflow.
    pub fn checked_new(k: usize, group: usize, scale_dtype: ScaleDtype) -> Option<Self> {
        if k == 0 || group == 0 || !k.is_multiple_of(group) || !k.is_multiple_of(2) {
            return None;
        }
        let scale_bytes = scale_dtype.size();
        let weights_off = (k / group).checked_mul(NR)?.checked_mul(scale_bytes)?;
        let q_bytes = (k / 2).checked_mul(NR)?;
        let panel_stride = weights_off.checked_add(q_bytes)?;
        Some(Self { k, group, scale_bytes, weights_off, panel_stride })
    }

    /// Groups per row (`k / group`).
    pub fn groups(&self) -> usize {
        self.k / self.group
    }

    /// Byte offset (within a panel) of row slot `slot`'s scale for group `g`.
    #[inline]
    pub fn scale_offset(&self, g: usize, slot: usize) -> usize {
        (g * NR + slot) * self.scale_bytes
    }

    /// Byte offset (within a panel) of row slot `slot`'s 4-byte word for chunk `c` of group `g`.
    #[inline]
    pub fn word_offset(&self, g: usize, c: usize, slot: usize) -> usize {
        self.weights_off + ((g * (self.group / 8) + c) * NR + slot) * 4
    }

    // Writes scale `s` (f16 layouts: `s` must be f16-representable).
    fn put_scale(&self, panel: &mut [u8], g: usize, slot: usize, s: f32) {
        let o = self.scale_offset(g, slot);
        if self.scale_bytes == 2 {
            panel[o..o + 2].copy_from_slice(&f16::from_f32(s).to_bits().to_le_bytes());
        } else {
            panel[o..o + 4].copy_from_slice(&s.to_le_bytes());
        }
    }

    fn get_scale(&self, panel: &[u8], g: usize, slot: usize) -> f32 {
        let o = self.scale_offset(g, slot);
        if self.scale_bytes == 2 {
            f16::from_bits(u16::from_le_bytes([panel[o], panel[o + 1]])).to_f32()
        } else {
            f32::from_le_bytes(panel[o..o + 4].try_into().expect("slice has exact 4-byte width"))
        }
    }
}

// Casts a packed panel scale pointer known to come from [`AlignedBuf`] to `*const f32`.
#[expect(clippy::cast_ptr_alignment, reason = "panel buffers come from AlignedBuf with 8-byte aligned panel_stride")]
#[inline]
pub(crate) fn cast_f32_aligned(panel: *const u8) -> *const f32 {
    debug_assert!(panel.cast::<f32>().is_aligned());
    panel.cast::<f32>()
}

// Converts a panel's scale block to f32 (`out[g * 8 + slot]`), exactly.
//
// # Safety
// `panel` points to a panel of `geom`; `out` has room for `groups * 8` values.
#[inline]
pub(crate) unsafe fn scales_f32(geom: &PanelGeom, panel: *const u8, out: *mut f32) {
    let n = geom.groups() * NR;
    // SAFETY: the scale block holds n entries of scale_bytes; `out` has room for n (the caller
    // may pass uninitialised memory: it is only written).
    unsafe {
        if geom.scale_bytes == 4 {
            std::ptr::copy_nonoverlapping(panel, out.cast::<u8>(), n * 4);
        } else {
            let h = std::slice::from_raw_parts(panel, n * 2);
            for (i, &c) in h.as_chunks::<2>().0.iter().enumerate() {
                out.add(i).write(f16_to_f32(u16::from_le_bytes(c)));
            }
        }
    }
}

/// Exact f16 → f32 for finite values, branch-free (vectorises): exponent rebias by a multiply.
/// The sign-extended `h << 13` keeps the sign in bits 28..31, so one mask leaves an f32 of
/// magnitude `|h|·2^-112` with the right sign (the same as `lmk_model::kv::f16_to_f32`).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let x = (i32::from(h.cast_signed()) << 13).cast_unsigned() & 0x8FFF_E000;
    f32::from_bits(x) * f32::from_bits(0x7780_0000) // 2^112
}

/// A weight matrix in the kernel layout (see the module docs).
#[derive(Clone, Debug)]
pub struct PackedQ4 {
    n: usize,
    geom: PanelGeom,
    data: AlignedBuf,
}

impl PackedQ4 {
    /// Packs a canonical matrix (f16 scales stay f16).
    pub fn pack(src: &Q4Matrix) -> Self {
        let n = u32::try_from(src.n()).expect("rows fit in u32");
        let rows: Vec<u32> = (0..n).collect();
        Self::pack_rows(src, &rows)
    }

    /// Packs the selected rows of `src`: output row `i` is source row `rows[i]` (a trimmed
    /// output head: the logits come out in `rows` order).
    pub fn pack_rows(src: &Q4Matrix, rows: &[u32]) -> Self {
        assert!(!rows.is_empty(), "no rows selected");
        let (k, group) = (src.k(), src.group());
        let geom = PanelGeom::new(k, group, src.scales().dtype());
        let n = rows.len();
        let panels = n.div_ceil(NR);
        let mut data = AlignedBuf::zeroed(panels * geom.panel_stride);
        let bytes = data.as_bytes_mut();
        for p in 0..panels {
            let panel = &mut bytes[p * geom.panel_stride..(p + 1) * geom.panel_stride];
            for slot in 0..NR {
                let i = p * NR + slot;
                let src_row = rows.get(i).map(|&r| r as usize);
                for g in 0..geom.groups() {
                    let s = src_row.map_or(0.0, |r| src.scale(r, g));
                    geom.put_scale(panel, g, slot, s);
                    for c in 0..group / 8 {
                        let k0 = g * group + 8 * c;
                        let wo = geom.word_offset(g, c, slot);
                        for j in 0..4 {
                            let (lo, hi) = match src_row {
                                Some(r) => (src.u(r, k0 + j), src.u(r, k0 + 4 + j)),
                                None => (8, 8),
                            };
                            panel[wo + j] = lo | (hi << 4);
                        }
                    }
                }
            }
        }
        Self { n, geom, data }
    }

    /// Packs straight from canonical LMQ4 bytes without an intermediate [`Q4Matrix`].
    /// `rows`: output row `i` = source row `rows[i]` (`None`: identity). Returns the matrix
    /// and the bytes consumed.
    pub fn from_lmq4(bytes: &[u8], rows: Option<&[u32]>) -> Result<(Self, usize), Q4Error> {
        if bytes.len() < HEADER_LEN {
            return Err(Q4Error::Truncated { need: HEADER_LEN, have: bytes.len() });
        }
        if bytes[..4] != MAGIC {
            return Err(Q4Error::BadMagic);
        }
        let word =
            |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("slice has exact 4-byte width"));
        let version = word(1);
        let n_src = usize::try_from(word(2)).map_err(|_| Q4Error::BadShape("n overflow".into()))?;
        let k = usize::try_from(word(3)).map_err(|_| Q4Error::BadShape("k overflow".into()))?;
        let group = usize::try_from(word(4)).map_err(|_| Q4Error::BadShape("group overflow".into()))?;
        let dtype = word(5);
        if version != VERSION {
            return Err(Q4Error::BadVersion(version));
        }
        check_shape(n_src, k, group)?;
        let scale_dtype = match dtype {
            0 => ScaleDtype::F16,
            1 => ScaleDtype::F32,
            d => return Err(Q4Error::BadDtype(d)),
        };
        let ssize = scale_dtype.size();
        let groups = k / group;
        let s_bytes = n_src
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(ssize))
            .ok_or_else(|| Q4Error::BadShape("scale byte size overflow".into()))?;
        let s_end = HEADER_LEN.checked_add(s_bytes).ok_or_else(|| Q4Error::BadShape("scale offset overflow".into()))?;
        let q_bytes = n_src.checked_mul(k / 2).ok_or_else(|| Q4Error::BadShape("weight byte size overflow".into()))?;
        let end = s_end.checked_add(q_bytes).ok_or_else(|| Q4Error::BadShape("matrix byte size overflow".into()))?;
        if bytes.len() < end {
            return Err(Q4Error::Truncated { need: end, have: bytes.len() });
        }
        let scales = &bytes[HEADER_LEN..s_end];
        let qs = &bytes[s_end..end];
        let n = rows.map_or(n_src, <[u32]>::len);
        if n == 0 {
            return Err(Q4Error::BadShape("no rows".into()));
        }
        if let Some(r) = rows
            && let Some(&bad) = r.iter().find(|&&x| !usize::try_from(x).is_ok_and(|u| u < n_src))
        {
            return Err(Q4Error::BadShape(format!("row {bad} >= {n_src}")));
        }
        let geom = PanelGeom::checked_new(k, group, scale_dtype)
            .ok_or_else(|| Q4Error::BadShape("panel geometry overflow".into()))?;
        let panels = n.div_ceil(NR);
        let packed_bytes = panels
            .checked_mul(geom.panel_stride)
            .ok_or_else(|| Q4Error::BadShape("packed byte size overflow".into()))?;
        let mut data = AlignedBuf::zeroed(packed_bytes);
        let out = data.as_bytes_mut();
        for i in 0..panels * NR {
            let (p, slot) = (i / NR, i % NR);
            let base = p * geom.panel_stride;
            let src = if i < n { Some(rows.map_or(i, |r| r[i] as usize)) } else { None };
            for g in 0..groups {
                let so = base + geom.scale_offset(g, slot);
                match src {
                    Some(r) => {
                        let o = (r * groups + g) * ssize;
                        out[so..so + ssize].copy_from_slice(&scales[o..o + ssize]);
                    }
                    None => out[so..so + ssize].fill(0),
                }
                for c in 0..group / 8 {
                    let wo = base + geom.word_offset(g, c, slot);
                    let w = match src {
                        // 8 columns = 4 canonical bytes (u0|u1<<4, u2|u3<<4, u4|u5<<4, u6|u7<<4)
                        Some(r) => {
                            let o = r * (k / 2) + g * (group / 2) + 4 * c;
                            let (b0, b1, b2, b3) = (qs[o], qs[o + 1], qs[o + 2], qs[o + 3]);
                            [
                                (b0 & 0x0F) | (b2 << 4),
                                (b0 >> 4) | (b2 & 0xF0),
                                (b1 & 0x0F) | (b3 << 4),
                                (b1 >> 4) | (b3 & 0xF0),
                            ]
                        }
                        None => [0x88; 4],
                    };
                    out[wo..wo + 4].copy_from_slice(&w);
                }
            }
        }
        Ok((Self { n, geom, data }, end))
    }

    /// Output rows (`n`).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Input columns (`k`).
    pub fn k(&self) -> usize {
        self.geom.k
    }

    /// Quantisation group size.
    pub fn group(&self) -> usize {
        self.geom.group
    }

    /// Packed panel byte geometry.
    pub fn geom(&self) -> PanelGeom {
        self.geom
    }

    /// Number of 8-row panels.
    pub fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }

    /// Packed size in bytes.
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    /// The bytes of panel `p`.
    pub fn panel(&self, p: usize) -> &[u8] {
        let s = self.geom.panel_stride;
        &self.data.as_bytes()[p * s..(p + 1) * s]
    }

    /// Unpacked signed weight of (row, col).
    pub fn q(&self, row: usize, col: usize) -> i8 {
        let (g, c, j) = (col / self.geom.group, (col % self.geom.group) / 8, col % 8);
        let b = self.panel(row / NR)[self.geom.word_offset(g, c, row % NR) + j % 4];
        let u = if j < 4 { b & 0x0F } else { b >> 4 };
        u.cast_signed() - 8
    }

    /// Scale of (row, group).
    pub fn scale(&self, row: usize, g: usize) -> f32 {
        self.geom.get_scale(self.panel(row / NR), g, row % NR)
    }

    /// Dequantised row: `out[c] = s * q`, identical to [`Q4Matrix::dequantize_row`] on the
    /// source matrix.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.n);
        let geom = self.geom;
        let panel = self.panel(row / NR);
        let slot = row % NR;
        let out = &mut out[..geom.k];
        for g in 0..geom.groups() {
            let s = geom.get_scale(panel, g, slot);
            for c in 0..geom.group / 8 {
                let wo = geom.word_offset(g, c, slot);
                let k0 = g * geom.group + 8 * c;
                for j in 0..4 {
                    let b = panel[wo + j];
                    out[k0 + j] = s * f32::from((b & 0x0F).cast_signed() - 8);
                    out[k0 + 4 + j] = s * f32::from((b >> 4).cast_signed() - 8);
                }
            }
        }
    }

    // Copies source rows into the row slots of a scratch panel (gathered matmul).
    // `rows.len() <= NR`; unused slots keep whatever the scratch held (their outputs are
    // discarded).
    pub(crate) fn gather_into(&self, rows: &[u32], scratch: &mut AlignedBuf) {
        let geom = self.geom;
        assert!(rows.len() <= NR && scratch.len() >= geom.panel_stride);
        let dst = scratch.as_bytes_mut();
        for (slot, &r) in rows.iter().enumerate() {
            let r = r as usize;
            assert!(r < self.n, "row {r} out of range (n = {})", self.n);
            let src = self.panel(r / NR);
            let ss = r % NR;
            let sb = geom.scale_bytes;
            for g in 0..geom.groups() {
                let (d, s) = (geom.scale_offset(g, slot), geom.scale_offset(g, ss));
                dst[d..d + sb].copy_from_slice(&src[s..s + sb]);
            }
            let lines = (geom.panel_stride - geom.weights_off) / (4 * NR);
            for t in 0..lines {
                let (d, s) = (geom.weights_off + (t * NR + slot) * 4, geom.weights_off + (t * NR + ss) * 4);
                dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
            }
        }
    }

    // Raw pointer to panel `p`.
    pub(crate) fn panel_ptr(&self, p: usize) -> *const u8 {
        debug_assert!(p < self.panels());
        // SAFETY: in bounds of the allocation (p < panels).
        unsafe { self.data.as_ptr().add(p * self.geom.panel_stride) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_to_f32_exact_for_every_finite_value() {
        for h in 0u16..=u16::MAX {
            if (h >> 10) & 0x1F == 0x1F {
                continue; // inf / NaN: never stored
            }
            assert_eq!(f16_to_f32(h).to_bits(), half::f16::from_bits(h).to_f32().to_bits(), "{h:#x}");
        }
    }
}

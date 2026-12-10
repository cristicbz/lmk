//! Dynamic int8 activation quantisation, one scale per (row, weight group).
//!
//! Row `m` of `x` is split into groups of `group` columns (the weight group size); group `g`
//! becomes `x[m][c] ≈ scale[m][g] * q[m][c]` with `scale = absmax / 127` and
//! `q = round_ties_even(x * (127 / absmax))` in `[-127, 127]`.
//!
//! Per (row, group), `corr = -8 · Σ_{c in group} q[m][c]`: the packed kernels multiply
//! activations by the offset-binary weight nibbles `u = q_w + 8`, and
//! `Σ x·q_w = Σ x·u + corr` exactly.

/// Quantises one group: writes `q`, returns `(scale, corr)`.
#[inline]
pub fn quantize_group(x: &[f32], q: &mut [i8]) -> (f32, i32) {
    let amax = crate::lanes::absmax(x);
    let (scale, inv) = if amax > 0.0 { (amax / 127.0, 127.0 / amax) } else { (0.0, 0.0) };
    let sum = crate::lanes::quant_round(x, inv, q);
    (scale, -8 * sum)
}

/// Raw view of quantised activations, as the kernels read them (`Copy`, no borrow): lets a
/// worker team fill the buffers in parallel (disjoint groups) and run the matmuls on them
/// after a barrier.
#[derive(Clone, Copy, Debug)]
pub struct ActsView {
    /// Number of activation rows.
    pub m: usize,
    /// Columns per row (reduction dimension).
    pub k: usize,
    /// Columns per quantisation group.
    pub group: usize,
    /// `[m][k]` int8
    pub q: *const i8,
    /// `[m][k / group]`
    pub scale: *const f32,
    /// `[m][k / group]`, `-8 · Σ q`
    pub corr: *const i32,
}

// SAFETY: a view is plain pointers into buffers that outlive every use; writers and readers
// are separated by barriers (the owner's responsibility).
unsafe impl Send for ActsView {}
// SAFETY: as above.
unsafe impl Sync for ActsView {}

impl ActsView {
    /// Groups per activation row.
    #[inline]
    pub fn groups(&self) -> usize {
        self.k / self.group
    }
}

/// Quantised activations for one matmul call (reusable buffers).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QuantActs {
    m: usize,
    k: usize,
    group: usize,
    q: Vec<i8>,
    scale: Vec<f32>,
    corr: Vec<i32>,
}

impl QuantActs {
    /// Empty buffers; fill with [`QuantActs::quantize`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Quantises `x` (row-major `[m][k]`, finite values) for weights with group size `group`.
    pub fn from_f32(x: &[f32], m: usize, k: usize, group: usize) -> Self {
        let mut a = Self::new();
        a.quantize(x, m, k, group);
        a
    }

    /// Re-quantises into the existing buffers.
    pub fn quantize(&mut self, x: &[f32], m: usize, k: usize, group: usize) {
        assert!(group > 0 && k.is_multiple_of(group), "k={k} must be a multiple of group={group}");
        assert_eq!(x.len(), m * k, "x must be [m][k]");
        self.prepare(m, k, group);
        for (gi, (xg, qg)) in x.chunks_exact(group).zip(self.q.chunks_exact_mut(group)).enumerate() {
            let (s, c) = quantize_group(xg, qg);
            self.scale[gi] = s;
            self.corr[gi] = c;
        }
    }

    /// Builds activations from explicit int8 values (full `[-128, 127]` range allowed) and
    /// per-(row, group) scales `[m][k / group]`. Used by tests to hit edge values.
    pub fn from_q(q: &[i8], scale: &[f32], m: usize, k: usize, group: usize) -> Self {
        assert!(group > 0 && k.is_multiple_of(group), "k={k} must be a multiple of group={group}");
        assert_eq!(q.len(), m * k);
        assert_eq!(scale.len(), m * (k / group), "one scale per (row, group)");
        let mut a = Self::new();
        a.reset(m, k, group);
        a.q.copy_from_slice(q);
        a.scale.copy_from_slice(scale);
        for (c, g) in a.corr.iter_mut().zip(q.chunks_exact(group)) {
            *c = -8 * g.iter().map(|&v| i32::from(v)).sum::<i32>();
        }
        a
    }

    /// Sizes all buffers for `m × k` (contents unspecified until written).
    pub fn prepare(&mut self, m: usize, k: usize, group: usize) {
        assert!(group > 0 && k.is_multiple_of(group), "k={k} must be a multiple of group={group}");
        self.m = m;
        self.k = k;
        self.group = group;
        self.q.resize(m * k, 0);
        self.scale.resize(m * (k / group), 0.0);
        self.corr.resize(m * (k / group), 0);
    }

    /// Sizes all buffers for `m × k` (contents unspecified until written).
    pub fn reset(&mut self, m: usize, k: usize, group: usize) {
        self.prepare(m, k, group);
    }

    /// Raw view for the kernels.
    pub fn view(&self) -> ActsView {
        ActsView {
            m: self.m,
            k: self.k,
            group: self.group,
            q: self.q.as_ptr(),
            scale: self.scale.as_ptr(),
            corr: self.corr.as_ptr(),
        }
    }

    /// Raw *mutable* pointers `(q, scale, corr)` for parallel fills (disjoint groups).
    pub fn raw_mut(&mut self) -> (*mut i8, *mut f32, *mut i32) {
        (self.q.as_mut_ptr(), self.scale.as_mut_ptr(), self.corr.as_mut_ptr())
    }

    /// Rows.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Columns (the matmul reduction dimension).
    pub fn k(&self) -> usize {
        self.k
    }

    /// Weight group size these activations were prepared for.
    pub fn group(&self) -> usize {
        self.group
    }

    /// Groups per row.
    pub fn groups(&self) -> usize {
        self.k / self.group
    }

    /// int8 values, row-major `[m][k]`.
    pub fn q(&self) -> &[i8] {
        &self.q
    }

    /// Per-(row, group) scales, `[m][k / group]`.
    pub fn scales(&self) -> &[f32] {
        &self.scale
    }

    /// Offset corrections `-8 · Σ q` per (row, group), row-major `[m][groups]`.
    pub fn corr(&self) -> &[i32] {
        &self.corr
    }
}

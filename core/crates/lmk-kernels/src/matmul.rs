//! Matmul drivers: `out[m][n] = Σ_c x[m][c] · w[n][c]` with int4 ([`PackedQ4`]) or int8
//! ([`PackedQ8`]) weights and int8 activations ([`QuantActs`] / [`ActsView`]), f32 output.
//! Loop order: weight panels outermost (each panel's bytes are streamed once from memory and
//! stay in L1 for all `m` blocks), activation rows in blocks of up to 4 inside. The parallel
//! variants split the panel range across the rayon pool; every task writes a disjoint set of
//! output columns. [`matmul_panels`] / [`matmul_q8_panels`] are the building blocks for
//! callers with their own threading (one panel range, raw activation view).

use crate::acts::{ActsView, QuantActs};
use crate::backend::{Backend, Kernels, MR_MAX, PanelKernel, dispatch};
use crate::packed::{AlignedBuf, NR, PackedQ4, PanelGeom, cast_f32_aligned, scales_f32};
use crate::q8::PackedQ8;
use crate::reference::check_out;

fn check(acts: &ActsView, w: &PackedQ4) {
    assert_eq!(acts.k, w.k(), "activation k {} != weight k {}", acts.k, w.k());
    assert_eq!(acts.group, w.group(), "activation group {} != weight group {}", acts.group, w.group());
}

fn check_q8(acts: &ActsView, w: &PackedQ8) {
    assert_eq!(acts.k, w.k(), "activation k {} != weight k {}", acts.k, w.k());
    assert_eq!(acts.group, w.k(), "int8 weights need one activation scale per row (group = k)");
}

// Output pointer shared by tasks that write disjoint columns.
#[derive(Clone, Copy, Debug)]
struct OutPtr(*mut f32);
impl OutPtr {
    // Method access, so closures capture the whole `Sync` wrapper, not the raw field.
    fn get(self) -> *mut f32 {
        self.0
    }
}
// SAFETY: tasks write disjoint output columns (see the drivers); the buffer outlives them.
unsafe impl Send for OutPtr {}
// SAFETY: as above.
unsafe impl Sync for OutPtr {}

// Runs `kern` over one panel for all activation rows.
//
// # Safety
// `panel` is a full packed panel for `geom`; `out` (column 0 of this panel's output) has
// `nvalid` writable columns in each of `acts.m` rows of stride `ldo`.
unsafe fn panel_all_rows(
    kern: PanelKernel,
    panel: *const u8,
    geom: &PanelGeom,
    acts: &ActsView,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
) {
    // SAFETY: forwarded.
    unsafe {
        panel_all_rows_with(
            |wp, sc, geom, acts, m0, mr, out, ldo, nvalid| kern(wp, sc, geom, acts, m0, mr, out, ldo, nvalid),
            panel,
            geom,
            acts,
            out,
            ldo,
            nvalid,
        );
    }
}

// [`panel_all_rows`] with the kernels `K` (direct calls).
//
// # Safety
// As [`panel_all_rows`].
#[inline(always)]
unsafe fn panel_all_rows_k<K: Kernels>(
    panel: *const u8,
    geom: &PanelGeom,
    acts: &ActsView,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
) {
    // SAFETY: forwarded.
    unsafe {
        panel_all_rows_with(
            |wp, sc, geom, acts, m0, mr, out, ldo, nvalid| K::panel(wp, sc, geom, acts, m0, mr, out, ldo, nvalid),
            panel,
            geom,
            acts,
            out,
            ldo,
            nvalid,
        );
    }
}

// The body of [`panel_all_rows`]: `kern` is called (unsafely, under this function's contract)
// once per block of up to [`MR_MAX`] activation rows.
//
// # Safety
// As [`panel_all_rows`]; `kern` must uphold [`PanelKernel`]'s contract.
#[inline(always)]
unsafe fn panel_all_rows_with(
    kern: impl Fn(*const u8, *const f32, &PanelGeom, &ActsView, usize, usize, *mut f32, usize, usize),
    panel: *const u8,
    geom: &PanelGeom,
    acts: &ActsView,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
) {
    // the kernels read f32 scales: f16 scale blocks are converted once per panel, for all
    // activation-row blocks
    // (uninitialised: zeroing 4 KB per panel cost ~10% of a 1-row matmul)
    const STACK: usize = 1024;
    let n = geom.groups() * NR;
    let mut buf = std::mem::MaybeUninit::<[f32; STACK]>::uninit();
    let mut heap: Vec<f32> = Vec::new();
    let sc: *const f32 = if geom.scale_bytes == 4 {
        cast_f32_aligned(panel)
    } else if n <= STACK {
        let b = buf.as_mut_ptr().cast::<f32>();
        // SAFETY: panel of geom; buf has room for n values, all written before the kernel
        // reads them.
        unsafe { scales_f32(geom, panel, b) };
        b
    } else {
        heap.reserve_exact(n);
        // SAFETY: as above; the capacity holds n values.
        unsafe { scales_f32(geom, panel, heap.as_mut_ptr()) };
        heap.as_ptr()
    };
    // SAFETY: the weight block follows the scale block.
    let wp = unsafe { panel.add(geom.weights_off) };
    let mut m0 = 0;
    while m0 < acts.m {
        let mr = MR_MAX.min(acts.m - m0);
        // SAFETY: forwarded; rows m0..m0+mr exist.
        unsafe { kern(wp, sc, geom, acts, m0, mr, out.add(m0 * ldo), ldo, nvalid) };
        m0 += mr;
    }
}

/// int4 matmul over a range of panels (output columns `8·panels.start .. min(8·panels.end, n)`)
/// for all activation rows: `out[m * ldo + n]` for those columns.
///
/// # Safety
/// `acts` points to live, fully written buffers matching `w` (k, group); `out` is valid for
/// writes of `acts.m` rows of stride `ldo` covering the range's columns; no other thread
/// writes those columns concurrently.
pub unsafe fn matmul_panels(
    be: Backend,
    acts: &ActsView,
    w: &PackedQ4,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    ldo: usize,
) {
    debug_assert!(acts.k == w.k() && acts.group == w.group());
    // SAFETY: forwarded.
    dispatch!(be, K => unsafe { panels_k::<K>(acts, w, panels, out, ldo) });
}

// [`matmul_panels`] with the kernels `K`.
//
// # Safety
// As [`matmul_panels`].
unsafe fn panels_k<K: Kernels>(
    acts: &ActsView,
    w: &PackedQ4,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    ldo: usize,
) {
    let geom = w.geom();
    for p in panels {
        let n0 = p * NR;
        let nvalid = NR.min(w.n() - n0);
        // SAFETY: panel p exists; its columns n0..n0+nvalid are inside the output rows.
        unsafe { panel_all_rows_k::<K>(w.panel_ptr(p), &geom, acts, out.add(n0), ldo, nvalid) };
    }
}

/// int8 matmul over a range of panels; same contract as [`matmul_panels`] with
/// `acts.group == acts.k == w.k()`.
///
/// # Safety
/// See [`matmul_panels`].
pub unsafe fn matmul_q8_panels(
    be: Backend,
    acts: &ActsView,
    w: &PackedQ8,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    ldo: usize,
) {
    debug_assert!(acts.k == w.k() && acts.group == w.k());
    // SAFETY: forwarded.
    dispatch!(be, K => unsafe { panels_q8_k::<K>(acts, w, panels, out, ldo) });
}

// [`matmul_q8_panels`] with the kernels `K`.
//
// # Safety
// As [`matmul_q8_panels`].
unsafe fn panels_q8_k<K: Kernels>(
    acts: &ActsView,
    w: &PackedQ8,
    panels: std::ops::Range<usize>,
    out: *mut f32,
    ldo: usize,
) {
    for p in panels {
        let n0 = p * NR;
        let nvalid = NR.min(w.n() - n0);
        let mut m0 = 0;
        while m0 < acts.m {
            let mr = MR_MAX.min(acts.m - m0);
            // SAFETY: panel p exists; rows m0..m0+mr and columns n0..n0+nvalid are in bounds.
            unsafe { K::panel_q8(w.panel_ptr(p), w.k(), acts, m0, mr, out.add(m0 * ldo + n0), ldo, nvalid) };
            m0 += mr;
        }
    }
}

/// `out[m * ldo + n] = y[m][n]` for (single thread).
pub fn matmul(be: Backend, acts: &QuantActs, w: &PackedQ4, out: &mut [f32], ldo: usize) {
    let v = acts.view();
    check(&v, w);
    check_out(acts.m(), w.n(), out.len(), ldo);
    if acts.m() == 0 {
        return;
    }
    // SAFETY: shapes checked above; exclusive output.
    unsafe { matmul_panels(be, &v, w, 0..w.panels(), out.as_mut_ptr(), ldo) };
}

/// int8 weights: `out[m * ldo + n] = y[m][n]` (single thread). `acts` must have one group per
/// row (`group == k`).
pub fn matmul_q8(be: Backend, acts: &QuantActs, w: &PackedQ8, out: &mut [f32], ldo: usize) {
    let v = acts.view();
    check_q8(&v, w);
    check_out(acts.m(), w.n(), out.len(), ldo);
    if acts.m() == 0 {
        return;
    }
    // SAFETY: shapes checked above; exclusive output.
    unsafe { matmul_q8_panels(be, &v, w, 0..w.panels(), out.as_mut_ptr(), ldo) };
}

// # Safety
// `out` is valid for `acts.m` rows of stride `ldo` covering columns `0..rows.len()`.
unsafe fn run_gather(
    kern: PanelKernel,
    acts: &ActsView,
    w: &PackedQ4,
    rows: &[u32],
    first: usize,
    out: OutPtr,
    ldo: usize,
    scratch: &mut AlignedBuf,
) {
    let geom = w.geom();
    for (b, block) in rows.chunks(NR).enumerate() {
        w.gather_into(block, scratch);
        let n0 = first + b * NR;
        // SAFETY: the scratch panel is complete for the gathered slots (other slots hold stale
        // but in-bounds data whose outputs are not stored: nvalid = block.len()).
        unsafe { panel_all_rows(kern, scratch.as_ptr(), &geom, acts, out.get().add(n0), ldo, block.len()) };
    }
}

/// Gathered rows: `out[m * ldo + i] = y[m][rows[i]]` (a trimmed output head computed from
/// the full matrix, e.g. tied embeddings). Rows are copied 8 at a time into a scratch panel.
pub fn matmul_gather(be: Backend, acts: &QuantActs, w: &PackedQ4, rows: &[u32], out: &mut [f32], ldo: usize) {
    let v = acts.view();
    check(&v, w);
    check_out(acts.m(), rows.len(), out.len(), ldo);
    if acts.m() == 0 || rows.is_empty() {
        return;
    }
    let kern = be.kernel();
    let mut scratch = AlignedBuf::zeroed(w.geom().panel_stride);
    // SAFETY: shapes checked above.
    unsafe { run_gather(kern, &v, w, rows, 0, OutPtr(out.as_mut_ptr()), ldo, &mut scratch) };
}

mod par {
    use rayon::prelude::*;

    use super::{
        AlignedBuf, Backend, NR, OutPtr, PackedQ4, PackedQ8, QuantActs, check, check_out, check_q8, matmul_panels,
        matmul_q8_panels, run_gather,
    };

    // Tasks per thread (load balancing vs. scheduling overhead).
    const TASKS_PER_THREAD: usize = 4;

    fn task_size(units: usize) -> usize {
        let threads = rayon::current_num_threads().max(1);
        units.div_ceil(threads * TASKS_PER_THREAD).max(1)
    }

    /// Multi-threaded [`super::matmul`] (rayon).
    pub fn matmul_par(be: Backend, acts: &QuantActs, w: &PackedQ4, out: &mut [f32], ldo: usize) {
        let v = acts.view();
        check(&v, w);
        check_out(acts.m(), w.n(), out.len(), ldo);
        if acts.m() == 0 {
            return;
        }
        let panels = w.panels();
        let per = task_size(panels);
        let out = OutPtr(out.as_mut_ptr());
        (0..panels.div_ceil(per)).into_par_iter().for_each(|t| {
            let range = t * per..panels.min((t + 1) * per);
            // SAFETY: shapes checked; tasks own disjoint panel (= column) ranges.
            unsafe { matmul_panels(be, &v, w, range, out.get(), ldo) };
        });
    }

    /// Multi-threaded [`super::matmul_q8`].
    pub fn matmul_q8_par(be: Backend, acts: &QuantActs, w: &PackedQ8, out: &mut [f32], ldo: usize) {
        let v = acts.view();
        check_q8(&v, w);
        check_out(acts.m(), w.n(), out.len(), ldo);
        if acts.m() == 0 {
            return;
        }
        let panels = w.panels();
        let per = task_size(panels);
        let out = OutPtr(out.as_mut_ptr());
        (0..panels.div_ceil(per)).into_par_iter().for_each(|t| {
            let range = t * per..panels.min((t + 1) * per);
            // SAFETY: shapes checked; tasks own disjoint panel (= column) ranges.
            unsafe { matmul_q8_panels(be, &v, w, range, out.get(), ldo) };
        });
    }

    /// Multi-threaded [`super::matmul_gather`].
    pub fn matmul_gather_par(be: Backend, acts: &QuantActs, w: &PackedQ4, rows: &[u32], out: &mut [f32], ldo: usize) {
        let v = acts.view();
        check(&v, w);
        check_out(acts.m(), rows.len(), out.len(), ldo);
        if acts.m() == 0 || rows.is_empty() {
            return;
        }
        let kern = be.kernel();
        let blocks = rows.len().div_ceil(NR);
        let per = task_size(blocks) * NR;
        let out = OutPtr(out.as_mut_ptr());
        let stride = w.geom().panel_stride;
        rows.par_chunks(per).enumerate().for_each_init(
            || AlignedBuf::zeroed(stride),
            |scratch, (t, chunk)| {
                // SAFETY: shapes checked; tasks own disjoint column ranges.
                unsafe { run_gather(kern, &v, w, chunk, t * per, out, ldo, scratch) };
            },
        );
    }
}

pub use par::{matmul_gather_par, matmul_par, matmul_q8_par};

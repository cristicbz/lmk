//! Backend selection.

use crate::acts::ActsView;
use crate::packed::PanelGeom;

// One packed int4 panel ([`crate::packed::NR`] weight rows) times `mr` activation rows.
//
// # Safety
// * `panel` points to the panel's *weight block* (`geom.panel_stride - geom.weights_off`
//   readable bytes) and `scales` to its `groups × 8` scales as f32 (group-major);
// * `acts` points to live buffers with `acts.k == geom.k`, `acts.group == geom.group`,
//   `1 <= mr <= 4`, `m0 + mr <= acts.m`;
// * for every `i < mr`, `out + i * ldo` points to `nvalid` (1..=8) writable f32.
pub(crate) type PanelKernel = unsafe fn(
    panel: *const u8,
    scales: *const f32,
    geom: &PanelGeom,
    acts: &ActsView,
    m0: usize,
    mr: usize,
    out: *mut f32,
    ldo: usize,
    nvalid: usize,
);

// One packed int8 panel ([`crate::q8::PackedQ8`]) times `mr` activation rows (the contract of
// [`Kernels::panel_q8`]); same contract with `acts.k == acts.group == k` (one activation scale
// per row) and a panel of `32 + 8k` bytes.
pub(crate) trait Kernels {
    // See [`PanelKernel`].
    unsafe fn panel(
        panel: *const u8,
        scales: *const f32,
        geom: &PanelGeom,
        acts: &ActsView,
        m0: usize,
        mr: usize,
        out: *mut f32,
        ldo: usize,
        nvalid: usize,
    );
    // Packed int8 panel kernel; same layout assumptions as [`PanelKernel`] with `acts.group == k`.
    unsafe fn panel_q8(
        panel: *const u8,
        k: usize,
        acts: &ActsView,
        m0: usize,
        mr: usize,
        out: *mut f32,
        ldo: usize,
        nvalid: usize,
    );
}

macro_rules! kernels {
    ($name:ident, $int4:path, $int8:path) => {
        pub(crate) struct $name;
        impl Kernels for $name {
            #[inline(always)]
            unsafe fn panel(
                panel: *const u8,
                scales: *const f32,
                geom: &PanelGeom,
                acts: &ActsView,
                m0: usize,
                mr: usize,
                out: *mut f32,
                ldo: usize,
                nvalid: usize,
            ) {
                // SAFETY: forwarded contract.
                unsafe { $int4(panel, scales, geom, acts, m0, mr, out, ldo, nvalid) }
            }
            #[inline(always)]
            unsafe fn panel_q8(
                panel: *const u8,
                k: usize,
                acts: &ActsView,
                m0: usize,
                mr: usize,
                out: *mut f32,
                ldo: usize,
                nvalid: usize,
            ) {
                // SAFETY: forwarded contract.
                unsafe { $int8(panel, k, acts, m0, mr, out, ldo, nvalid) }
            }
        }
    };
}

kernels!(PortableK, crate::portable::panel, crate::portable::panel_q8);
#[cfg(target_arch = "aarch64")]
kernels!(NeonK, crate::neon::panel, crate::neon::panel_q8);

// `dispatch!(be, K => expr)`: evaluates `expr` with the type `K` naming the [`Kernels`] of
// backend `be` (one match per driver call, not per panel). Panics if `be` is unavailable.
macro_rules! dispatch {
    ($be:expr, $k:ident => $e:expr) => {{
        let be: $crate::backend::Backend = $be;
        assert!(be.is_available(), "backend {} not available in this build", be.name());
        match be {
            $crate::backend::Backend::Portable => {
                type $k = $crate::backend::PortableK;
                $e
            }
            #[cfg(target_arch = "aarch64")]
            $crate::backend::Backend::NeonDot => {
                type $k = $crate::backend::NeonK;
                $e
            }
            #[cfg(not(target_arch = "aarch64"))]
            $crate::backend::Backend::NeonDot => unreachable!("checked by is_available"),
        }
    }};
}
pub(crate) use dispatch;

// Activation rows per kernel call (the drivers block `m` by this).
pub(crate) const MR_MAX: usize = 4;

/// A matmul implementation on the packed layout. All backends produce bit-identical results
/// (equal to [`crate::reference::matmul_ref`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Plain Rust (any target).
    Portable,
    /// aarch64 NEON `sdot` (runtime-detected FEAT_DotProd).
    NeonDot,
}

impl Backend {
    /// Every backend, in preference order (worst first).
    pub const ALL: [Backend; 2] = [Self::Portable, Self::NeonDot];

    /// Short backend identifier (`"portable"` or `"neon-dotprod"`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Portable => "portable",
            Self::NeonDot => "neon-dotprod",
        }
    }

    /// Whether this build/CPU can run the backend.
    pub fn is_available(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(target_arch = "aarch64")]
            Self::NeonDot => crate::neon::available(),
            #[cfg(not(target_arch = "aarch64"))]
            Self::NeonDot => false,
        }
    }

    /// Available backends, worst first.
    pub fn available() -> Vec<Backend> {
        Self::ALL.into_iter().filter(|b| b.is_available()).collect()
    }

    /// The fastest available backend.
    pub fn best() -> Backend {
        *Self::available().last().expect("portable is always available")
    }

    // The panel kernel. Panics if the backend is not available.
    pub(crate) fn kernel(self) -> PanelKernel {
        assert!(self.is_available(), "backend {} not available in this build", self.name());
        match self {
            Self::Portable => crate::portable::panel,
            #[cfg(target_arch = "aarch64")]
            Self::NeonDot => crate::neon::panel,
            #[cfg(not(target_arch = "aarch64"))]
            Self::NeonDot => unreachable!("checked by is_available"),
        }
    }
}

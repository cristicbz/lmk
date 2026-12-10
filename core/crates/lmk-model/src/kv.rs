//! KV cache storage (f16) for the prefix snapshots and the beam suffix.
//!
//! A [`KvBlock`] stores keys and values of `len` positions for every layer and KV head:
//! `[layer][k|v][kv_head][pos][head_dim]` f16, so for one (layer, head) the keys of all its
//! positions are contiguous (the attention streams them once for all query rows).
//!
//! * A prefix **snapshot** is a chain of immutable segments (one block per `prefill` call,
//!   sharing the base's segments through `Arc`): extending a context never copies its KV.
//! * The **decode suffix** keeps one block per step (`len` = rows of that step); a row of step
//!   `t` sees the shared chain plus its ancestors at steps `0..t` (parent pointers) and itself:
//!   forking a row is O(1).

use std::sync::atomic::{AtomicUsize, Ordering};

/// f32 → f16 bits (round to nearest even; saturates to ±inf, NaN stays NaN).
#[inline]
pub fn f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

/// f16 bits → f32 for finite values (branch-free, vectorisable: exponent rebias by a multiply,
/// exact for normals and subnormals; inf/NaN are never stored). The sign comes for free: the
/// sign-extended `h << 13` has the sign in bits 28..31 and exponent + mantissa in 13..27, so
/// one mask leaves an f32 whose magnitude is `|h|·2^-112` (a sign-extend, shift, and, multiply
/// per lane: ~half the ops of masking magnitude and sign apart).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let x = (i32::from(h.cast_signed()) << 13).cast_unsigned() & 0x8FFF_E000;
    f32::from_bits(x) * f32::from_bits(0x7780_0000) // 2^112
}

/// Converts a row of f16 bits to f32.
#[inline]
pub fn f16_row(src: &[u16], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f16_to_f32(s);
    }
}

/// KV of `len` positions for all layers (see the module docs).
#[derive(Clone, Debug, Default)]
pub struct KvBlock {
    /// Number of token positions stored in this block.
    pub len: usize,
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    data: Vec<u16>,
}

impl KvBlock {
    /// Allocates a zeroed KV block for `len` positions across all layers and KV heads.
    pub fn new(layers: usize, kv_heads: usize, head_dim: usize, len: usize) -> Self {
        Self { len, layers, kv_heads, head_dim, data: vec![0; layers * 2 * kv_heads * len * head_dim] }
    }

    /// Re-sizes for `len` positions (contents unspecified), keeping the allocation.
    pub fn reset(&mut self, layers: usize, kv_heads: usize, head_dim: usize, len: usize) {
        self.len = len;
        self.layers = layers;
        self.kv_heads = kv_heads;
        self.head_dim = head_dim;
        self.data.resize(layers * 2 * kv_heads * len * head_dim, 0);
    }

    /// Element offset of (layer, k=0/v=1, head, pos).
    #[inline]
    pub fn offset(&self, layer: usize, kv: usize, head: usize, pos: usize) -> usize {
        (((layer * 2 + kv) * self.kv_heads + head) * self.len + pos) * self.head_dim
    }

    /// Total size of the backing f16 storage in bytes.
    pub fn bytes(&self) -> usize {
        2 * self.data.len()
    }

    /// Raw read-only pointer to the backing f16 array.
    pub fn as_ptr(&self) -> *const u16 {
        self.data.as_ptr()
    }

    /// Raw mutable pointer to the backing f16 array.
    pub fn as_mut_ptr(&mut self) -> *mut u16 {
        self.data.as_mut_ptr()
    }

    /// Keys (or values) of (layer, head) for positions `0..len`.
    pub fn slice(&self, layer: usize, kv: usize, head: usize) -> &[u16] {
        let o = self.offset(layer, kv, head, 0);
        &self.data[o..o + self.len * self.head_dim]
    }
}

/// Append-only KV storage of prefix segments: `cap` positions per (layer, k|v, KV head), laid
/// out like a [`KvBlock`] of `cap` positions. A prefill claims the next free positions
/// ([`KvArena::claim`]) and writes its keys there, so a chain that grows a few tokens per word
/// stays in one contiguous run per (layer, head) instead of one small block per word: the
/// attention streams it like a single block (a chain of 2-token blocks made it ~2.5x slower at
/// 1024 tokens in V8). Positions below the claimed end are immutable; nothing is copied.
pub struct KvArena {
    ptr: std::ptr::NonNull<u16>,
    n: usize,
    /// Total position capacity of this arena.
    pub cap: usize,
    kv_heads: usize,
    head_dim: usize,
    pos_bytes: usize,
    claimed: std::sync::atomic::AtomicUsize,
}

// SAFETY: the buffer is owned (freed on drop); claimed positions are written once, by the
// claimer, before any reader can reference them; everything below the claimed end is read-only.
unsafe impl Send for KvArena {}
// SAFETY: as above.
unsafe impl Sync for KvArena {}

impl std::fmt::Debug for KvArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvArena").field("cap", &self.cap).field("claimed", &self.claimed()).finish_non_exhaustive()
    }
}

impl KvArena {
    /// Storage for `cap` positions, uninitialised (nothing reads a position before its claimer
    /// wrote it; untouched pages cost address space only, and no memset runs on reused memory).
    pub fn new(layers: usize, kv_heads: usize, head_dim: usize, cap: usize) -> Self {
        let n = layers * 2 * kv_heads * cap * head_dim;
        let ptr = Box::into_non_null(Box::<[u16]>::new_uninit_slice(n)).cast::<u16>();
        Self {
            ptr,
            n,
            cap,
            kv_heads,
            head_dim,
            pos_bytes: layers * 2 * kv_heads * head_dim * 2,
            claimed: AtomicUsize::new(0),
        }
    }

    /// Claims positions `at..at + n` for the caller to write: only when `at` is the current end
    /// of the claimed positions (the caller extends the newest run) and they fit.
    pub fn claim(&self, at: usize, n: usize) -> bool {
        at.checked_add(n).is_some_and(|end| {
            end <= self.cap && self.claimed.compare_exchange(at, end, Ordering::AcqRel, Ordering::Acquire).is_ok()
        })
    }

    /// Positions claimed so far.
    pub fn claimed(&self) -> usize {
        self.claimed.load(Ordering::Acquire)
    }

    /// Bytes of KV per position (all layers, K and V).
    pub fn pos_bytes(&self) -> usize {
        self.pos_bytes
    }

    /// Addressing of the whole arena (positions `0..cap`); writes only to claimed positions.
    pub fn kv_ref(&self) -> KvRef {
        KvRef { ptr: self.ptr.as_ptr(), len: self.cap, kv_heads: self.kv_heads, head_dim: self.head_dim }
    }
}

impl Drop for KvArena {
    fn drop(&mut self) {
        // SAFETY: `ptr`/`n` come from the boxed slice converted via `Box::into_non_null` in `new`, freed once here (as
        // MaybeUninit: no element is assumed initialised).
        unsafe {
            drop(Box::from_non_null(std::ptr::NonNull::slice_from_raw_parts(
                self.ptr.cast::<std::mem::MaybeUninit<u16>>(),
                self.n,
            )));
        };
    }
}

/// Addressing of a block shared with the worker team. Blocks a pass writes into must come
/// from [`KvRef::of_mut`]; [`KvRef::of`] is for read-only blocks.
#[derive(Clone, Copy, Debug)]
pub struct KvRef {
    /// Base f16 KV pointer.
    pub ptr: *mut u16,
    /// Total stride in positions along the time axis.
    pub len: usize,
    /// Number of key/value heads per layer.
    pub kv_heads: usize,
    /// Vector dimension of each head.
    pub head_dim: usize,
}

// SAFETY: blocks are immutable while referenced by a running forward pass, except for the
// positions the pass itself writes (disjoint, separated by barriers from their readers).
unsafe impl Send for KvRef {}
// SAFETY: as above.
unsafe impl Sync for KvRef {}

impl KvRef {
    /// Read-only reference (never written through).
    pub fn of(b: &KvBlock) -> Self {
        Self { ptr: b.as_ptr().cast_mut(), len: b.len, kv_heads: b.kv_heads, head_dim: b.head_dim }
    }

    /// Writable reference.
    pub fn of_mut(b: &mut KvBlock) -> Self {
        Self { ptr: b.as_mut_ptr(), len: b.len, kv_heads: b.kv_heads, head_dim: b.head_dim }
    }

    /// Pointer to (layer, kv, head, pos).
    #[inline]
    pub fn at(&self, layer: usize, kv: usize, head: usize, pos: usize) -> *mut u16 {
        self.ptr.wrapping_add((((layer * 2 + kv) * self.kv_heads + head) * self.len + pos) * self.head_dim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_exact() {
        for h in 0u16..=u16::MAX {
            let e = (h >> 10) & 0x1F;
            if e == 0x1F {
                continue; // inf / NaN: never stored
            }
            let want = half::f16::from_bits(h).to_f32();
            assert_eq!(f16_to_f32(h).to_bits(), want.to_bits(), "{h:#x}");
        }
        assert_eq!(f16_bits(1.0), 0x3C00);
    }

    #[test]
    fn arena_claims_only_at_the_end() {
        let a = KvArena::new(2, 1, 8, 10);
        assert!(a.claim(0, 4));
        assert!(!a.claim(0, 2), "positions 0..4 are taken: a second branch from 0 must not overwrite them");
        assert!(a.claim(4, 3));
        assert!(!a.claim(7, 4), "beyond the capacity");
        assert!(a.claim(7, 3));
        assert_eq!(a.claimed(), 10);
        assert_eq!(a.pos_bytes(), 2 * 2 * 8 * 2);
        let r = a.kv_ref();
        // the layout of a KvBlock of `cap` positions
        let b = KvBlock::new(2, 1, 8, 10);
        assert_eq!(r.at(1, 1, 0, 3) as usize - r.ptr as usize, 2 * b.offset(1, 1, 0, 3));
    }
}

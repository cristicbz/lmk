//! Small helpers with Python semantics: top-k selection with a stable tie order, CPython's
//! `heapq`, stable descending sorts, a tiny LRU, and JSON number rounding.

use std::cmp::Ordering;

pub use lmk_core::predict::round3;
use lmk_num::SaturatingFrom;

/// logsumexp over f32 values (computed in f64, rounded to f32); `-inf` when empty or all
/// `-inf`.
pub fn logsumexp_f32(xs: impl Iterator<Item = f32> + Clone) -> f32 {
    let m = xs.clone().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        return f32::NEG_INFINITY;
    }
    if m == f32::INFINITY {
        return f32::INFINITY;
    }
    let s: f64 = xs.map(|x| f64::from(x - m).exp()).sum();
    f32::saturating_from(f64::from(m) + s.ln())
}

/// `e^x` for f32, branch-free and integer-cast-free so that loops over it vectorise
/// (Cody-Waite range reduction, degree-6 polynomial: ~2 ulp on [-87, 88]; ~0 below).
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer in the low bits
    let x = x.clamp(-87.3, 88.0);
    let y = x * LOG2E + MAGIC;
    let kf = y - MAGIC;
    let k = y.to_bits().cast_signed().wrapping_sub(0x4B40_0000);
    let r = x - kf * LN2_HI - kf * LN2_LO;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_5 + r * (0.008_333_6 + r * 0.001_394_7)))));
    f32::from_bits(((k + 127) << 23).cast_unsigned()) * p
}

/// logsumexp of `row[i]` over the ids where `mask[i]` (a dense 0/1 mask): two branch-free
/// passes over the row (max, then Σ exp in f32 blocks of 256 accumulated in f64). Equivalent to
/// [`logsumexp_f32`] over the masked ids to ~1e-6 relative; `-inf` when nothing is finite.
pub fn masked_lse(row: &[f32], mask: &[f32]) -> f32 {
    let n = row.len().min(mask.len());
    let (rc, rr) = row[..n].as_chunks::<8>();
    let (mc, mr) = mask[..n].as_chunks::<8>();
    let mut mx = [f32::NEG_INFINITY; 8];
    for (r8, m8) in rc.iter().zip(mc) {
        for i in 0..8 {
            let v = if m8[i] > 0.0 { r8[i] } else { f32::NEG_INFINITY };
            mx[i] = if v > mx[i] { v } else { mx[i] };
        }
    }
    let mut m = mx.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for (&r, &k) in rr.iter().zip(mr) {
        if k > 0.0 && r > m {
            m = r;
        }
    }
    if m.is_infinite() {
        return m;
    }
    let mut total = 0.0f64;
    for (rb, mb) in rc.chunks(32).zip(mc.chunks(32)) {
        let mut acc = [0.0f32; 8];
        for (r8, m8) in rb.iter().zip(mb) {
            for i in 0..8 {
                acc[i] += m8[i] * fast_exp(r8[i] - m);
            }
        }
        total += acc.iter().map(|&a| f64::from(a)).sum::<f64>();
    }
    for (&r, &k) in rr.iter().zip(mr) {
        total += f64::from(k * fast_exp(r - m));
    }
    f32::saturating_from(f64::from(m) + total.ln())
}

/// Top-`k` `(id, value)` by value desc, then by push order (ids are pushed ascending, so ties
/// go to the lower id: `torch.topk` with a stable sort). `-inf` / NaN values are ignored.
#[derive(Debug)]
pub struct TopK {
    k: usize,
    buf: Vec<(f32, u32, u32)>, // (value, push seq, id)
    seq: u32,
    thr: f32,
    full: bool,
}

#[inline]
fn better(a: &(f32, u32, u32), b: &(f32, u32, u32)) -> Ordering {
    b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal).then(a.1.cmp(&b.1))
}

impl TopK {
    /// Creates a selector tracking the top `k` scored entries.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            buf: Vec::with_capacity(if k < 4096 { 2 * k } else { 0 }),
            seq: 0,
            thr: f32::NEG_INFINITY,
            full: false,
        }
    }

    /// Records `id` with score `v`, dropping `-inf` and `NaN` values.
    #[inline]
    pub fn push(&mut self, id: u32, v: f32) {
        if self.k == 0 || v.is_nan() || v == f32::NEG_INFINITY {
            return;
        }
        let s = self.seq;
        self.seq += 1;
        // once compacted, a later equal value loses against the kept ones
        if self.full && v <= self.thr {
            return;
        }
        self.buf.push((v, s, id));
        if self.buf.len() >= 2 * self.k {
            self.buf.select_nth_unstable_by(self.k - 1, better);
            self.buf.truncate(self.k);
            self.thr = self.buf.iter().fold(f32::INFINITY, |m, e| m.min(e.0));
            self.full = true;
        }
    }

    /// Best first.
    pub fn into_sorted(mut self) -> Vec<(u32, f32)> {
        self.buf.sort_unstable_by(better);
        self.buf.truncate(self.k);
        self.buf.into_iter().map(|(v, _, i)| (i, v)).collect()
    }
}

/// A min-heap entry compared like the Python tuple `(key, seq, item)`.
#[derive(Clone, Debug)]
pub struct HeapItem<T> {
    /// Priority key (smallest pops first).
    pub key: f64,
    /// Monotonic tie-breaking sequence number.
    pub seq: u64,
    /// Payload stored in the heap.
    pub item: T,
}

#[inline]
fn lt<T>(a: &HeapItem<T>, b: &HeapItem<T>) -> bool {
    a.key < b.key || (a.key == b.key && a.seq < b.seq)
}

fn siftdown<T>(heap: &mut [HeapItem<T>], start: usize, mut pos: usize) {
    while pos > start {
        let parent = (pos - 1) >> 1;
        if lt(&heap[pos], &heap[parent]) {
            heap.swap(pos, parent);
            pos = parent;
            continue;
        }
        break;
    }
}

fn siftup<T>(heap: &mut [HeapItem<T>], mut pos: usize) {
    let end = heap.len();
    let start = pos;
    let mut child = 2 * pos + 1;
    while child < end {
        let right = child + 1;
        if right < end && !lt(&heap[child], &heap[right]) {
            child = right;
        }
        heap.swap(pos, child);
        pos = child;
        child = 2 * pos + 1;
    }
    siftdown(heap, start, pos);
}

/// CPython `heapq.heappush` (same array layout, so ties sort identically afterwards).
pub fn heappush<T>(heap: &mut Vec<HeapItem<T>>, item: HeapItem<T>) {
    heap.push(item);
    let n = heap.len() - 1;
    siftdown(heap, 0, n);
}

/// CPython `heapq.heapreplace`: pops the smallest, pushes `item`.
pub fn heapreplace<T>(heap: &mut [HeapItem<T>], item: HeapItem<T>) -> HeapItem<T> {
    let out = std::mem::replace(&mut heap[0], item);
    siftup(heap, 0);
    out
}

/// Python `sorted(xs, key=k, reverse=True)` / `xs.sort(key=k, reverse=True)`: stable, equal
/// keys keep their order.
pub fn sort_desc_by<T>(xs: &mut [T], key: impl Fn(&T) -> f64) {
    xs.sort_by(|a, b| key(b).partial_cmp(&key(a)).unwrap_or(Ordering::Equal));
}

/// The `n`-th largest value (`heapq.nlargest(n, xs)[-1]`), or `None` when fewer.
pub fn nth_largest(xs: &[f64], n: usize) -> Option<f64> {
    if n == 0 || xs.len() < n {
        return None;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(Ordering::Equal));
    Some(v[n - 1])
}

/// A small LRU map (linear scan; capacities are tens of entries).
#[derive(Clone, Debug)]
pub struct Lru<K, V> {
    cap: usize,
    items: Vec<(K, V)>,
}

impl<K: PartialEq, V: Clone> Lru<K, V> {
    /// Creates an LRU cache holding at most `cap` entries.
    pub fn new(cap: usize) -> Self {
        Self { cap, items: Vec::new() }
    }

    /// Looks up `k`, promoting it to most-recently-used on hit.
    pub fn get(&mut self, k: &K) -> Option<V> {
        let i = self.items.iter().position(|(kk, _)| kk == k)?;
        let e = self.items.remove(i);
        let v = e.1.clone();
        self.items.push(e);
        Some(v)
    }

    /// Inserts or updates `k`, evicting the least-recently-used entry past `cap`.
    pub fn put(&mut self, k: K, v: V) {
        if let Some(i) = self.items.iter().position(|(kk, _)| *kk == k) {
            self.items.remove(i);
        }
        self.items.push((k, v));
        while self.items.len() > self.cap {
            self.items.remove(0);
        }
    }

    /// Removes all entries.
    pub fn clear(&mut self) {
        self.items.clear();
    }

    /// Returns whether `k` is currently cached without updating recency.
    pub fn contains(&self, k: &K) -> bool {
        self.items.iter().any(|(kk, _)| kk == k)
    }

    /// Number of cached entries.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// `round(x, 2)` for timings.
pub fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

/// Profiling counters (feature `devtools`): nanoseconds per named section.
#[cfg(feature = "devtools")]
pub mod prof {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    thread_local! {
        static T: RefCell<BTreeMap<&'static str, (u128, u64)>> = const { RefCell::new(BTreeMap::new()) };
    }
    /// Adds `ns` nanoseconds under profiling section `name`.
    pub fn add(name: &'static str, ns: u128) {
        T.with(|t| {
            let mut t = t.borrow_mut();
            let e = t.entry(name).or_insert((0, 0));
            e.0 += ns;
            e.1 += 1;
        });
    }
    /// Adds the time since `t` under `name` and resets `t`.
    pub fn tick(name: &'static str, t: &mut std::time::Instant) {
        let now = std::time::Instant::now();
        add(name, (now - *t).as_nanos());
        *t = now;
    }
    /// Drains and returns all accumulated `(section, total_ns, calls)` counters.
    pub fn take() -> BTreeMap<&'static str, (u128, u64)> {
        T.with(|t| std::mem::take(&mut *t.borrow_mut()))
    }
}

/// `prof_tick!(t)` starts a checkpoint timer, `prof_tick!(name, t)` adds the time since the last
/// checkpoint under `name` (feature `devtools`; nothing otherwise).
#[macro_export]
macro_rules! prof_tick {
    ($t:ident) => {
        #[cfg(feature = "devtools")]
        let mut $t = std::time::Instant::now();
    };
    ($name:expr, $t:ident) => {
        #[cfg(feature = "devtools")]
        $crate::util::prof::tick($name, &mut $t);
    };
}

/// Times `$e` under `$name` with the `devtools` feature; just `$e` otherwise.
#[macro_export]
macro_rules! prof {
    ($name:expr, $e:expr) => {{
        #[cfg(feature = "devtools")]
        let __t = std::time::Instant::now();
        let __r = $e;
        #[cfg(feature = "devtools")]
        $crate::util::prof::add($name, __t.elapsed().as_nanos());
        __r
    }};
}

#[cfg(test)]
mod tests {
    use lmk_num::LossyFrom;

    use super::*;

    #[test]
    fn fast_exp_accuracy() {
        let mut worst = 0.0f64;
        let mut x = -87.0f32;
        while x < 88.0 {
            let (a, b) = (f64::from(fast_exp(x)), f64::from(x).exp());
            worst = worst.max(((a - b) / b).abs());
            x += 0.0137;
        }
        assert!(worst < 5e-7, "{worst}");
        assert_eq!(fast_exp(f32::NEG_INFINITY), fast_exp(-87.3));
        assert!(fast_exp(f32::NEG_INFINITY) < 1e-37);
    }

    #[test]
    fn masked_lse_matches_exact() {
        let n = 10_007;
        let row: Vec<f32> = (0..n)
            .map(|i| -f32::lossy_from(i * 7919 % 1000) * 0.03 - if i % 13 == 0 { f32::INFINITY } else { 0.0 })
            .collect();
        let mask: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
        let ids: Vec<u32> = (0..u32::try_from(n).unwrap()).filter(|i| i % 3 == 0).collect();
        let exact = logsumexp_f32(ids.iter().map(|&i| row[i as usize]));
        let fast = masked_lse(&row, &mask);
        assert!((exact - fast).abs() < 2e-5, "{exact} vs {fast}");
        assert_eq!(masked_lse(&row, &vec![0.0; n]), f32::NEG_INFINITY);
    }
}

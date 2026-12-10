//! Optional per-phase timing of the forward pass on thread 0.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static T0: OnceLock<Instant> = OnceLock::new();
static TOTALS: Mutex<Vec<(&'static str, f64, u64)>> = Mutex::new(Vec::new());

/// Enables or disables forward-pass phase profiling.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

pub(crate) fn now() -> f64 {
    T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

pub(crate) fn add(name: &'static str, ms: f64) {
    let mut t = TOTALS.lock().unwrap_or_else(PoisonError::into_inner);
    match t.iter_mut().find(|e| e.0 == name) {
        Some(e) => {
            e.1 += ms;
            e.2 += 1;
        }
        None => t.push((name, ms, 1)),
    }
}

/// Accumulated `(phase, total ms, calls)` since the last call, resetting counters.
pub fn take() -> Vec<(&'static str, f64, u64)> {
    std::mem::take(&mut *TOTALS.lock().unwrap_or_else(PoisonError::into_inner))
}

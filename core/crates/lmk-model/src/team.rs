//! Worker team for forward passes: member 0 runs on the calling thread while rayon workers
//! join across spin barriers, claiming dynamic tasks through atomic counters.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

/// Default spin iterations a waiting member polls before parking on its condition variable.
pub const DEFAULT_SPIN: u32 = 1 << 16;

static SPIN: AtomicU32 = AtomicU32::new(DEFAULT_SPIN);
static TEAM: Mutex<()> = Mutex::new(());

#[cfg(feature = "testing")]
/// Overrides the barrier spin budget in tests.
pub fn set_spin(iters: u32) {
    SPIN.store(iters, Ordering::Relaxed);
}

#[derive(Debug)]
struct Barrier {
    n: usize,
    count: AtomicUsize,
    generation: AtomicU32,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    spin: u32,
}

impl Barrier {
    fn new(n: usize) -> Self {
        Self {
            n,
            count: AtomicUsize::new(0),
            generation: AtomicU32::new(0),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            spin: SPIN.load(Ordering::Relaxed),
        }
    }

    fn wait(&self) {
        if self.n <= 1 {
            return;
        }
        let g = self.generation.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Relaxed);
            self.generation.store(g.wrapping_add(1), Ordering::SeqCst);
            if self.sleepers.load(Ordering::SeqCst) > 0 {
                let _l = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
                self.cv.notify_all();
            }
            return;
        }
        let mut spins = 0u32;
        while self.generation.load(Ordering::Acquire) == g {
            if spins < self.spin {
                std::hint::spin_loop();
                spins += 1;
                continue;
            }
            let mut l = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            self.sleepers.fetch_add(1, Ordering::SeqCst);
            while self.generation.load(Ordering::SeqCst) == g {
                l = self.cv.wait_timeout(l, Duration::from_millis(1)).unwrap_or_else(PoisonError::into_inner).0;
            }
            self.sleepers.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Shared state of one team run.
#[derive(Debug)]
pub struct TeamState {
    barrier: Barrier,
    counters: [AtomicUsize; 2],
}

impl TeamState {
    fn new(n: usize) -> Self {
        Self { barrier: Barrier::new(n), counters: [AtomicUsize::new(0), AtomicUsize::new(0)] }
    }
}

/// One thread's view of the team.
#[derive(Debug)]
pub struct Ctx<'a> {
    /// Thread index in `0..n` (0 is the calling thread).
    pub id: usize,
    /// Participating worker count (`1..=max_threads`).
    pub n: usize,
    st: &'a TeamState,
    phase: std::cell::Cell<usize>,
}

impl<'a> Ctx<'a> {
    fn new(id: usize, n: usize, st: &'a TeamState) -> Self {
        Self { id, n, st, phase: std::cell::Cell::new(0) }
    }

    /// Ends the current phase and waits for every team member.
    pub fn sync(&self) {
        self.st.barrier.wait();
    }

    /// Executes `f(task)` dynamically across the team for `task in 0..tasks`, then synchronises.
    pub fn par_for(&self, tasks: usize, f: impl Fn(usize)) {
        let j = self.phase.get();
        self.phase.set(j + 1);
        if self.n == 1 {
            (0..tasks).for_each(f);
            return;
        }
        if self.id == 0 {
            self.st.counters[(j + 1) % 2].store(0, Ordering::Relaxed);
        }
        let c = &self.st.counters[j % 2];
        loop {
            let t = c.fetch_add(1, Ordering::Relaxed);
            if t >= tasks {
                break;
            }
            f(t);
        }
        self.sync();
    }

    /// Runs [`Ctx::par_for`] and records critical-path duration under `name` when profiling is enabled.
    pub fn phase(&self, name: &'static str, tasks: usize, f: impl Fn(usize)) {
        if crate::profile::enabled() && self.id == 0 {
            let t = crate::profile::now();
            self.par_for(tasks, f);
            crate::profile::add(name, crate::profile::now() - t);
        } else {
            self.par_for(tasks, f);
        }
    }

    /// Runs `f` on member 0 only, then waits for the team.
    pub fn single(&self, f: impl FnOnce()) {
        if self.id == 0 {
            f();
        }
        self.sync();
    }
}

fn team_size(threads: usize) -> usize {
    if rayon::current_thread_index().is_some() {
        return 1;
    }
    rayon::current_num_threads().min(threads.max(1))
}

/// Runs `f` across `min(threads, pool_size)` workers (inline when size is 1).
pub fn run<F: Fn(&Ctx) + Sync>(threads: usize, f: F) {
    let n = team_size(threads);
    if n > 1 {
        let _one = TEAM.lock().unwrap_or_else(PoisonError::into_inner);
        let st = TeamState::new(n);
        rayon::in_place_scope(|s| {
            for id in 1..n {
                let (st, f) = (&st, &f);
                s.spawn(move |_| f(&Ctx::new(id, n, st)));
            }
            f(&Ctx::new(0, n, &st));
        });
        return;
    }
    let st = TeamState::new(1);
    f(&Ctx::new(0, 1, &st));
}

/// Threads available to a team.
pub fn max_threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_see_previous_writes() {
        let n = 64usize;
        let data: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        for spin in [0, 1 << 14, DEFAULT_SPIN] {
            set_spin(spin);
            for d in &data {
                d.store(0, Ordering::Relaxed);
            }
            run(8, |ctx| {
                for round in 1..50 {
                    ctx.par_for(n, |t| {
                        let prev = data[(t + 1) % n].load(Ordering::Relaxed);
                        assert!(prev >= round - 1, "round {round}: saw {prev}");
                        data[t].store(round, Ordering::Relaxed);
                    });
                }
            });
            assert!(data.iter().all(|d| d.load(Ordering::Relaxed) == 49));
        }
        set_spin(DEFAULT_SPIN);
    }

    #[test]
    fn members_have_distinct_ids_and_the_caller_is_member_zero() {
        let seen: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
        let caller = std::thread::current().id();
        let zero_is_caller = AtomicUsize::new(0);
        run(4, |ctx| {
            seen[ctx.id].fetch_add(1, Ordering::Relaxed);
            if ctx.id == 0 && std::thread::current().id() == caller {
                zero_is_caller.store(1, Ordering::Relaxed);
            }
            ctx.sync();
        });
        let n = team_size(4);
        for (i, s) in seen.iter().enumerate() {
            assert_eq!(s.load(Ordering::Relaxed), usize::from(i < n), "member {i}");
        }
        assert_eq!(zero_is_caller.load(Ordering::Relaxed), 1);
    }
}

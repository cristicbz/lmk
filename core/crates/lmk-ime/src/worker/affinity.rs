//! Heterogeneous mobile SoC CPU affinity detection and Rayon pool initialization.

use std::fs;
use std::sync::Once;
use std::thread;

static RAYON_INIT: Once = Once::new();

/// Detects big and mid CPU IDs on heterogeneous SoCs via cpufreq sysfs.
///
/// Sorts descending by max clock and caps at 4 on `<= 8`-core SoCs (6 on larger SoCs)
/// so slow little cores never stall spin-barriers in `lmk_model::team::run`. Returns an
/// empty vector on uniform desktop CPUs or when sysfs frequencies are unavailable.
pub fn detect_big_mid_cpus() -> Vec<usize> {
    let mut freqs: Vec<(usize, u64)> = Vec::new();
    for i in 0..128 {
        let p = format!("/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq");
        let Ok(raw) = fs::read_to_string(&p) else {
            if i >= 8 && freqs.is_empty() {
                break;
            }
            continue;
        };
        if let Ok(khz) = raw.trim().parse::<u64>()
            && khz > 0
        {
            freqs.push((i, khz));
        }
    }
    if freqs.len() < 2 {
        return Vec::new();
    }
    let min_f = freqs.iter().map(|&(_, f)| f).min().unwrap_or(0);
    let max_f = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
    if max_f <= min_f {
        return Vec::new();
    }
    let mut big_mid: Vec<(usize, u64)> = freqs.iter().copied().filter(|&(_, f)| f > min_f).collect();
    // Highest-clocked big cores first, deterministic tie-break by CPU id.
    big_mid.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let cap = if freqs.len() <= 8 { 4 } else { 6 };
    big_mid.truncate(cap);
    big_mid.into_iter().map(|(cpu, _)| cpu).collect()
}

/// Detects the optimal worker thread count for mobile SoCs or falls back cleanly.
pub fn detect_mobile_threads() -> usize {
    let big_mid = detect_big_mid_cpus();
    if !big_mid.is_empty() {
        return big_mid.len();
    }
    thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get).clamp(1, 4)
}

/// Resolves requested threads (`0` = auto-detect) and configures the global Rayon pool once.
pub fn resolve_and_init_threads(requested: u32) -> usize {
    let big_mid = detect_big_mid_cpus();
    let auto_n = detect_mobile_threads();
    let n = if requested > 0 { requested as usize } else { auto_n }.max(1);
    RAYON_INIT.call_once(|| {
        let pin_cpus = big_mid.clone();
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n.max(auto_n).max(4))
            .thread_name(|i| format!("lmk-compute-{i}"))
            .start_handler(move |_| {
                let _ = pin_current_thread_to_cpus(&pin_cpus);
            })
            .build_global();
    });
    n
}

#[cfg(target_os = "android")]
fn cpu_set_limit() -> usize {
    libc::CPU_SETSIZE
}

#[cfg(target_os = "linux")]
fn cpu_set_limit() -> usize {
    usize::try_from(libc::CPU_SETSIZE).unwrap_or(0)
}

pub(crate) fn pin_current_thread_to_cpus(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: `cpu_set_t` is plain old data; `CPU_ZERO`/`CPU_SET` operate only within bounds
        // guarded by `cpu < cpu_set_limit()`, and `sched_setaffinity(0, ...)` targets the current thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            let mut added = 0usize;
            let limit = cpu_set_limit();
            for &cpu in cpus {
                if cpu < limit {
                    libc::CPU_SET(cpu, &mut set);
                    added += 1;
                }
            }
            if added == 0 {
                return false;
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set) == 0
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        false
    }
}

//! Host CPU topology for default thread counts.
//!
//! Prefill is compute-bound and gains from every logical CPU (SMT siblings
//! included). Decode streams weights and caches from memory, where two SMT
//! siblings of one core only contend, so its default is one thread per
//! physical core. On a Ryzen 9 7950X (16 cores, 32 threads) 32 prefill threads
//! are 22% faster than 16, while 32 decode threads are 60% slower than 16.

/// Keep glibc allocations of 4 MiB and up separately mapped, so freeing a
/// page's prefill buffers returns them to the OS instead of leaving them for
/// the next page to fault over. Fixing one threshold stops glibc adjusting
/// both, which would leave the trim threshold at 128 KiB and return small
/// per-thread buffers on every free, so both are set. Other platforms keep
/// their allocator policy.
pub fn return_large_frees_to_os() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        const M_TRIM_THRESHOLD: i32 = -1;
        const M_MMAP_THRESHOLD: i32 = -3;
        unsafe extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        // SAFETY: both are glibc parameters, and 4 MiB is valid for each.
        // This is a best-effort allocator policy hint: failure leaves
        // glibc's allocation semantics intact, so ignore its status.
        unsafe {
            mallopt(M_TRIM_THRESHOLD, 4 * 1024 * 1024);
            mallopt(M_MMAP_THRESHOLD, 4 * 1024 * 1024);
        }
    }
}

/// Logical CPUs available to this process (at least 1).
pub fn logical_cpus() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// The size of the compute pool for a `requested` thread count, given the
/// `logical` CPUs the process may use. A request above zero wins. Otherwise
/// the pool is what Rayon would build for itself: `RAYON_NUM_THREADS` when
/// it is a positive integer, else the deprecated `RAYON_RS_NUM_CPUS` under
/// the same rule (a zero `RAYON_NUM_THREADS` skips it), else `logical`. The
/// runner gives Rayon this number, and every check and plan row that needs
/// the pool's size reads it here, so they cannot disagree with the pool.
pub fn pool_threads(requested: usize, logical: usize) -> usize {
    pool_threads_in(requested, logical, |name| std::env::var(name).ok())
}

/// [`pool_threads`] with the environment read through `var`.
fn pool_threads_in(requested: usize, logical: usize, var: impl Fn(&str) -> Option<String>) -> usize {
    if requested > 0 {
        return requested;
    }
    let parsed = |name| var(name).and_then(|value| value.parse::<usize>().ok());
    match parsed("RAYON_NUM_THREADS") {
        Some(0) => logical,
        Some(threads) => threads,
        None => parsed("RAYON_RS_NUM_CPUS")
            .filter(|&threads| threads > 0)
            .unwrap_or(logical),
    }
}

/// Physical cores, or the logical CPU count when the topology is unknown.
pub fn physical_cores() -> usize {
    let logical = logical_cpus();
    detect().filter(|&n| n > 0).map_or(logical, |n| n.min(logical))
}

#[cfg(windows)]
/// Query per-core efficiency classes across all Windows processor groups.
fn windows_core_efficiency_classes() -> Option<Vec<u8>> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relationship: u32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    let mut length = 0u32;
    // SAFETY: a null buffer only queries the required length.
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut length) };
    if length == 0 {
        return None;
    }
    let mut buffer = vec![0u8; length as usize];
    // SAFETY: the buffer holds `length` bytes, as the call requires.
    if unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buffer.as_mut_ptr(), &mut length) } == 0 {
        return None;
    }
    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: u32 Relationship, u32 Size,
    // then PROCESSOR_RELATIONSHIP { u8 Flags, u8 EfficiencyClass, .. }; covers
    // every processor group (including hosts with more than 64 logical CPUs).
    let bytes = &buffer[..length as usize];
    let mut classes = Vec::new();
    let mut offset = 0;
    while offset + 10 <= bytes.len() {
        let relationship = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if size == 0 {
            return None;
        }
        if relationship == RELATION_PROCESSOR_CORE {
            classes.push(bytes[offset + 9]);
        }
        offset += size;
    }
    (!classes.is_empty()).then_some(classes)
}

#[cfg(windows)]
/// Detect physical core count on Windows.
fn detect() -> Option<usize> {
    windows_core_efficiency_classes().map(|classes| classes.len())
}

/// Whether a Linux sysfs `cpuN` directory represents an online logical CPU.
#[cfg(target_os = "linux")]
fn cpu_is_online(cpu_dir: &std::path::Path) -> bool {
    std::fs::read_to_string(cpu_dir.join("online")).map_or(true, |s| s.trim() != "0")
}

/// Logical CPU IDs available to the calling thread.
#[cfg(target_os = "linux")]
fn allowed_cpus() -> Option<Vec<usize>> {
    std::fs::read_to_string("/proc/thread-self/status")
        .ok()
        .and_then(|status| {
            status
                .lines()
                .find_map(|line| line.strip_prefix("Cpus_allowed_list:").map(parse_cpu_list))
        })
        .filter(|cpus| !cpus.is_empty())
        .or_else(|| {
            std::fs::read_to_string("/sys/devices/system/cpu/online")
                .ok()
                .map(|s| parse_cpu_list(&s))
        })
}

/// Count distinct physical cores among the selected online CPUs, capped by the thread budget.
#[cfg(target_os = "linux")]
fn count_linux_cores(root: &std::path::Path, cpus: &[usize], budget: usize) -> Option<usize> {
    let mut cores = std::collections::HashSet::new();
    for cpu in cpus {
        let dir = root.join(format!("cpu{cpu}"));
        if cpu_is_online(&dir) {
            let topology = dir.join("topology");
            let read = |file: &str| std::fs::read_to_string(topology.join(file)).ok();
            if let (Some(package), Some(core)) = (read("physical_package_id"), read("core_id")) {
                cores.insert((package.trim().to_owned(), core.trim().to_owned()));
            }
        }
    }
    (!cores.is_empty()).then(|| cores.len().min(budget))
}

#[cfg(target_os = "linux")]
/// Count the physical cores visible under the thread's affinity and quota.
fn detect() -> Option<usize> {
    count_linux_cores(
        std::path::Path::new("/sys/devices/system/cpu"),
        &allowed_cpus()?,
        logical_cpus(),
    )
}

#[cfg(target_os = "macos")]
/// Detect physical core count on macOS.
fn detect() -> Option<usize> {
    sysctl_i32(c"hw.physicalcpu")
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
/// Fallback physical core detector on unsupported OS targets.
fn detect() -> Option<usize> {
    None
}

/// Physical performance cores on a hybrid CPU (Intel P-cores, Apple
/// performance cores, and on Linux without Intel's core list, the cores
/// with at least half the largest `cpu_capacity`, which on Arm is every big
/// core of every tier): `None` when every core is alike, when the OS does
/// not say, or when the answer is not below the core count.
pub fn performance_cores() -> Option<usize> {
    detect_performance().filter(|&p| p > 0 && p < physical_cores())
}

#[cfg(windows)]
/// Detect performance cores on hybrid Windows CPUs.
fn detect_performance() -> Option<usize> {
    let classes = windows_core_efficiency_classes()?;
    let top = *classes.iter().max()?;
    if classes.iter().all(|&c| c == top) {
        return None;
    }
    Some(classes.iter().filter(|&&c| c == top).count())
}

#[cfg(target_os = "linux")]
/// Count performance cores in the calling thread affinity mask.
fn detect_performance() -> Option<usize> {
    let allowed = allowed_cpus()?;
    let root = std::path::Path::new("/sys/devices/system/cpu");
    // Intel hybrid CPUs list the P-cores under the core PMU; Arm DynamIQ
    // systems expose a capacity per CPU. Either way, count physical cores
    // among the performance CPUs that are online and allowed.
    let cpus: Vec<usize> = match std::fs::read_to_string("/sys/devices/cpu_core/cpus") {
        Ok(list) => parse_cpu_list(&list)
            .into_iter()
            .filter(|cpu| allowed.contains(cpu))
            .collect(),
        Err(_) => big_cpus(&cpu_capacities(root, &allowed))?,
    };
    count_linux_cores(root, &cpus, logical_cpus())
}

/// The `cpu_capacity` of each online CPU in `cpus` that reports one, under
/// the sysfs CPU directory `root`.
#[cfg(target_os = "linux")]
fn cpu_capacities(root: &std::path::Path, cpus: &[usize]) -> Vec<(usize, u64)> {
    let mut capacities = Vec::new();
    for &cpu in cpus {
        let dir = root.join(format!("cpu{cpu}"));
        if cpu_is_online(&dir)
            && let Ok(text) = std::fs::read_to_string(dir.join("cpu_capacity"))
            && let Ok(cap) = text.trim().parse::<u64>()
        {
            capacities.push((cpu, cap));
        }
    }
    capacities
}

/// The big CPUs among `(cpu, capacity)` pairs: those with at least half the
/// largest capacity, so every big-core tier counts (DynamIQ clusters with
/// different maximum frequencies, or a prime core beside middle cores) and
/// the little cores, below half, are left out. `None` when every capacity
/// is equal or none is known.
#[cfg(any(target_os = "linux", test))]
fn big_cpus(capacities: &[(usize, u64)]) -> Option<Vec<usize>> {
    let top = capacities.iter().map(|&(_, c)| c).max()?;
    if capacities.iter().all(|&(_, c)| c == top) {
        return None;
    }
    let half = top.div_ceil(2);
    Some(
        capacities
            .iter()
            .filter(|&&(_, c)| c >= half)
            .map(|&(cpu, _)| cpu)
            .collect(),
    )
}

/// CPUs in a sysfs list such as `0-7,16-23`.
#[cfg(target_os = "linux")]
fn parse_cpu_list(list: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in list.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    cpus.extend(a..=b);
                }
            }
            None => cpus.extend(part.parse::<usize>().ok()),
        }
    }
    cpus
}

#[cfg(target_os = "macos")]
/// Detect Apple Silicon performance cores (`perflevel0`).
fn detect_performance() -> Option<usize> {
    // Apple silicon reports its performance level 0 (P-cores) separately.
    (sysctl_i32(c"hw.nperflevels")? > 1)
        .then(|| sysctl_i32(c"hw.perflevel0.physicalcpu"))
        .flatten()
}

#[cfg(target_os = "macos")]
/// Read a positive 32-bit integer `sysctlbyname` entry on macOS.
fn sysctl_i32(name: &std::ffi::CStr) -> Option<usize> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            old_len: *mut usize,
            new: *mut std::ffi::c_void,
            new_len: usize,
        ) -> i32;
    }
    let mut value: i32 = 0;
    let mut size = std::mem::size_of::<i32>();
    // SAFETY: the name is NUL-terminated and `value` has `size` bytes.
    let status = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&mut value as *mut i32).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (status == 0 && value > 0).then_some(value as usize)
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
/// Fallback performance-core detector on unsupported OS targets.
fn detect_performance() -> Option<usize> {
    None
}

/// Total physical RAM installed on this host, in bytes, when the OS reports it.
pub fn total_memory_bytes() -> Option<u64> {
    memory_info().map(|(total, _)| total)
}

/// Currently available physical RAM on this host, in bytes, when the OS reports it.
pub fn available_memory_bytes() -> Option<u64> {
    memory_info().map(|(_, avail)| avail)
}

#[cfg(windows)]
/// Query total and available physical RAM on Windows via `GlobalMemoryStatusEx`.
fn memory_info() -> Option<(u64, u64)> {
    /// Win32 `MEMORYSTATUSEX` layout.
    #[repr(C)]
    struct MemoryStatusEx {
        /// Structure size in bytes.
        dw_length: u32,
        /// Approximate percentage of physical memory in use.
        dw_memory_load: u32,
        /// Total physical memory in bytes.
        ull_total_phys: u64,
        /// Available physical memory in bytes.
        ull_avail_phys: u64,
        /// Total page-file commit limit in bytes.
        ull_total_page_file: u64,
        /// Available page-file commit headroom in bytes.
        ull_avail_page_file: u64,
        /// Total user-mode virtual address space in bytes.
        ull_total_virtual: u64,
        /// Unreserved/uncommitted user-mode virtual address space in bytes.
        ull_avail_virtual: u64,
        /// Always zero.
        ull_avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status.dw_length` is initialized to the exact struct size.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    (ok != 0 && status.ull_total_phys > 0).then_some((status.ull_total_phys, status.ull_avail_phys))
}

/// Extract relative cgroup v2 (`0::<subpath>`) and cgroup v1 memory
/// (`N:memory:<subpath>`) subpaths from `/proc/self/cgroup` content.
#[cfg(any(target_os = "linux", test))]
fn parse_proc_self_cgroup(text: &str) -> (Option<String>, Option<String>) {
    let mut v2_subpath = None;
    let mut v1_mem_subpath = None;
    for line in text.lines() {
        let mut parts = line.trim().splitn(3, ':');
        let (Some(id), Some(controllers), Some(raw_path)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let subpath = raw_path.trim_start_matches('/').to_owned();
        if id == "0" && controllers.is_empty() {
            v2_subpath = Some(subpath);
        } else if controllers.split(',').any(|c| c == "memory") {
            v1_mem_subpath = Some(subpath);
        }
    }
    (v2_subpath, v1_mem_subpath)
}

#[cfg(target_os = "linux")]
/// Parse a positive integer cgroup limit/usage file, returning `None` for `"max"`.
fn read_cgroup_u64(path: &std::path::Path) -> Option<u64> {
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

#[cfg(target_os = "linux")]
/// Clamp both total and available bytes at every level of the cgroup hierarchy.
fn clamp_cgroup_memory(
    mut memory: (u64, u64),
    root: &std::path::Path,
    subpath: &str,
    max_name: &str,
    usage_name: &str,
) -> (u64, u64) {
    let leaf = std::path::Path::new(subpath);
    // Namespace-relative paths may start with "..". Only the mounted root
    // can be inspected in that case.
    let leaf = if leaf
        .components()
        .all(|part| matches!(part, std::path::Component::Normal(_)))
    {
        leaf
    } else {
        std::path::Path::new("")
    };
    for level in leaf.ancestors() {
        let dir = root.join(level);
        if let Some(limit) = read_cgroup_u64(&dir.join(max_name)) {
            let used = read_cgroup_u64(&dir.join(usage_name)).unwrap_or(0);
            memory.0 = memory.0.min(limit);
            memory.1 = memory.1.min(limit.saturating_sub(used));
        }
    }
    memory
}

#[cfg(target_os = "linux")]
/// Query total and available physical RAM on Linux, clamping to active cgroups.
fn memory_info() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb = None;
    let mut avail_kb = None;
    let mut free_kb = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else {
            continue;
        };
        match key {
            "MemTotal:" => total_kb = Some(val),
            "MemAvailable:" => avail_kb = Some(val),
            "MemFree:" => free_kb = Some(val),
            _ => {}
        }
    }
    let total = total_kb?.checked_mul(1024)?;
    let avail = avail_kb.or(free_kb)?.checked_mul(1024)?.min(total);
    let (v2, v1) = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .map_or((None, None), |s| parse_proc_self_cgroup(&s));
    let root = std::path::Path::new("/sys/fs/cgroup");
    let memory = clamp_cgroup_memory(
        (total, avail),
        root,
        v2.as_deref().unwrap_or(""),
        "memory.max",
        "memory.current",
    );
    Some(clamp_cgroup_memory(
        memory,
        &root.join("memory"),
        v1.as_deref().unwrap_or(""),
        "memory.limit_in_bytes",
        "memory.usage_in_bytes",
    ))
}

#[cfg(target_os = "macos")]
/// Query total and reclaimable RAM on macOS via `hw.memsize` and `host_statistics64`.
fn memory_info() -> Option<(u64, u64)> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            old: *mut std::ffi::c_void,
            old_len: *mut usize,
            new: *mut std::ffi::c_void,
            new_len: usize,
        ) -> i32;
        fn mach_host_self() -> u32;
        fn host_statistics64(host_priv: u32, flavor: i32, host_info_out: *mut u32, host_info_out_cnt: *mut u32) -> i32;
    }
    let mut total: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a 64-bit unsigned integer sysctl.
    let status = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut total as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 || total == 0 {
        return None;
    }
    static HOST_PORT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let page_size = sysctl_i32(c"vm.pagesize").unwrap_or(16384) as u64;
    // SAFETY: `mach_host_self` takes no arguments and returns the process's Mach host port.
    let host = *HOST_PORT.get_or_init(|| unsafe { mach_host_self() });
    // `HOST_VM_INFO64 = 4`, `HOST_VM_INFO64_COUNT = 38` (`vm_statistics64`):
    // word 0 is `free_count` and word 2 is `inactive_count`.
    let mut vm_info = [0_u32; 64];
    let mut count: u32 = 38;
    // SAFETY: `vm_info` has 64 `u32` words (>= `count = 38`), matching `HOST_VM_INFO64`.
    let vm_ok = unsafe { host_statistics64(host, 4, vm_info.as_mut_ptr(), &mut count) };
    if vm_ok == 0 && count >= 4 {
        let reclaimable_pages = u64::from(vm_info[0]) + u64::from(vm_info[2]);
        let avail = reclaimable_pages.saturating_mul(page_size).clamp(1, total);
        return Some((total, avail));
    }
    Some((total, total * 6 / 10))
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
/// Fallback memory detector on unsupported OS targets.
fn memory_info() -> Option<(u64, u64)> {
    None
}

/// Memory read bandwidth, GB/s per pass: `bytes` of memory (touched first)
/// summed by `threads` threads, `passes` times.
pub fn read_bandwidth_gb_s(bytes: usize, threads: usize, passes: usize) -> anyhow::Result<Vec<f64>> {
    use anyhow::Context as _;
    use rayon::prelude::*;
    let words = (bytes / 8).max(1);
    let mut data: Vec<u64> = Vec::new();
    data.try_reserve_exact(words)
        .context("allocate bandwidth probe buffer")?;
    data.extend(0..words as u64);
    let threads = threads.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .context("build bandwidth probe thread pool")?;
    let chunk = words.div_ceil(threads * 4).max(1024);
    Ok((0..passes)
        .map(|_| {
            let started = std::time::Instant::now();
            let total = pool.install(|| {
                data.par_chunks(chunk)
                    .map(|part| {
                        let mut acc = [0u64; 4];
                        for lanes in part.chunks_exact(4) {
                            for (a, v) in acc.iter_mut().zip(lanes) {
                                *a = a.wrapping_add(*v);
                            }
                        }
                        acc.iter().fold(0u64, |a, &b| a.wrapping_add(b))
                    })
                    .reduce(|| 0u64, u64::wrapping_add)
            });
            std::hint::black_box(total);
            (words * 8) as f64 / started.elapsed().as_secs_f64() / 1e9
        })
        .collect())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_pool_is_the_request_then_rayons_environment_then_the_logical_cpus() {
        let pool = |requested, env: &[(&str, &str)]| {
            super::pool_threads_in(requested, 16, |name| {
                env.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_owned())
            })
        };
        assert_eq!(pool(0, &[]), 16);
        assert_eq!(pool(3, &[]), 3);
        // An explicit count beats the environment, however the variable reads.
        assert_eq!(pool(2, &[("RAYON_NUM_THREADS", "1")]), 2);
        assert_eq!(pool(2, &[("RAYON_NUM_THREADS", "x")]), 2);
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", "1")]), 1);
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", "40")]), 40);
        // Zero and text are not a count: zero means the default (and skips the
        // deprecated variable), text falls through to it.
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", "0")]), 16);
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", "0"), ("RAYON_RS_NUM_CPUS", "3")]), 16);
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", "many")]), 16);
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", " 2")]), 16);
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", "many"), ("RAYON_RS_NUM_CPUS", "3")]), 3);
        assert_eq!(pool(0, &[("RAYON_RS_NUM_CPUS", "5")]), 5);
        assert_eq!(pool(0, &[("RAYON_RS_NUM_CPUS", "0")]), 16);
        assert_eq!(pool(0, &[("RAYON_NUM_THREADS", "2"), ("RAYON_RS_NUM_CPUS", "5")]), 2);
    }

    #[test]
    fn bandwidth_probe_returns_one_positive_figure_per_pass() {
        let passes = super::read_bandwidth_gb_s(8 << 20, 2, 3).unwrap();
        assert_eq!(passes.len(), 3);
        assert!(passes.iter().all(|&g| g.is_finite() && g > 0.0), "{passes:?}");
    }

    #[test]
    fn physical_cores_are_positive_and_at_most_logical() {
        let (physical, logical) = (super::physical_cores(), super::logical_cpus());
        assert!(physical >= 1 && physical <= logical, "{physical} of {logical}");
        if let Some(performance) = super::performance_cores() {
            assert!(
                performance >= 1 && performance < physical,
                "{performance} of {physical}"
            );
        }
    }

    #[test]
    fn memory_detection_reports_sane_bounds() {
        if let (Some(total), Some(avail)) = (super::total_memory_bytes(), super::available_memory_bytes()) {
            assert!(total >= 64 * 1024 * 1024, "total={total}");
            assert!(avail <= total, "avail={avail} total={total}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn tighter_ancestor_headroom_and_cpu_affinity() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("child")).unwrap();
        fs::write(root.join("memory.max"), "8192").unwrap();
        fs::write(root.join("memory.current"), "7936").unwrap();
        fs::write(root.join("child/memory.max"), "4096").unwrap();
        fs::write(root.join("child/memory.current"), "512").unwrap();
        assert_eq!(
            super::clamp_cgroup_memory((65536, 49152), root, "child", "memory.max", "memory.current"),
            (4096, 256)
        );
        for n in 0..8 {
            let dir = root.join(format!("cpu{n}/topology"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("physical_package_id"), "0").unwrap();
            fs::write(dir.join("core_id"), (n % 4).to_string()).unwrap();
        }
        assert_eq!(super::count_linux_cores(root, &[0, 1, 2, 3], 4), Some(4));
        assert_eq!(super::count_linux_cores(root, &[0, 1, 4, 5], 4), Some(2));
        assert_eq!(super::count_linux_cores(root, &[0, 1, 2, 3], 2), Some(2));
    }

    #[test]
    fn big_cpus_have_at_least_half_the_top_capacity() {
        let numbered = |caps: &[u64]| caps.iter().copied().enumerate().collect::<Vec<_>>();
        // CIX P1: four A720 clusters at different clocks, four A520s.
        let cix_p1 = [1024, 1024, 279, 279, 279, 279, 905, 905, 866, 866, 984, 984];
        assert_eq!(
            super::big_cpus(&numbered(&cix_p1)),
            Some(vec![0, 1, 6, 7, 8, 9, 10, 11])
        );
        // RK3588-like: four A55s, then four A76s.
        let rk3588 = [400, 400, 400, 400, 1024, 1024, 1024, 1024];
        assert_eq!(super::big_cpus(&numbered(&rk3588)), Some(vec![4, 5, 6, 7]));
        // Three tiers: four little, three middle, one prime core.
        let phone = [325, 325, 325, 325, 870, 870, 870, 1024];
        assert_eq!(super::big_cpus(&numbered(&phone)), Some(vec![4, 5, 6, 7]));
        // Alike cores, or no capacities: no performance cores.
        assert_eq!(super::big_cpus(&numbered(&[1024; 8])), None);
        assert_eq!(super::big_cpus(&[]), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn performance_cores_count_every_big_tier_of_the_allowed_cpus() {
        use std::fs;
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let cix_p1 = [1024, 1024, 279, 279, 279, 279, 905, 905, 866, 866, 984, 984];
        for (n, cap) in cix_p1.iter().enumerate() {
            let cpu = root.join(format!("cpu{n}"));
            fs::create_dir_all(cpu.join("topology")).unwrap();
            fs::write(cpu.join("cpu_capacity"), format!("{cap}\n")).unwrap();
            fs::write(cpu.join("topology/physical_package_id"), "0").unwrap();
            fs::write(cpu.join("topology/core_id"), n.to_string()).unwrap();
        }
        let all: Vec<usize> = (0..12).collect();
        let big = super::big_cpus(&super::cpu_capacities(root, &all)).unwrap();
        assert_eq!(super::count_linux_cores(root, &big, 12), Some(8));
        // Only the allowed CPUs count: confined to the A520s, every core is
        // alike.
        assert_eq!(super::big_cpus(&super::cpu_capacities(root, &[2, 3, 4, 5])), None);
        // Offline CPUs are left out, the fastest pair included.
        fs::write(root.join("cpu0/online"), "0\n").unwrap();
        fs::write(root.join("cpu1/online"), "0\n").unwrap();
        assert_eq!(
            super::big_cpus(&super::cpu_capacities(root, &all)),
            Some(vec![6, 7, 8, 9, 10, 11])
        );
    }

    #[test]
    fn parses_v1_and_v2_cgroup_membership() {
        let v2 = "0::/user.slice/user-1000.slice/session-2.scope\n";
        assert_eq!(
            super::parse_proc_self_cgroup(v2),
            (Some("user.slice/user-1000.slice/session-2.scope".to_owned()), None)
        );
        let v1 = "11:cpuset:/kubepods/burstable/pod123\n6:cpu,memory:/kubepods/burstable/pod123\n";
        assert_eq!(
            super::parse_proc_self_cgroup(v1),
            (None, Some("kubepods/burstable/pod123".to_owned()))
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cpu_lists_parse() {
        assert_eq!(super::parse_cpu_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert!(super::parse_cpu_list("").is_empty());
    }
}

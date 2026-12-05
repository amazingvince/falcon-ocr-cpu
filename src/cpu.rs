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

/// Scale online physical core count proportionally when cgroup CPU quota or
/// process affinity exposes fewer logical CPUs (`visible_logical`) than the
/// host's online logical CPUs (`online_logical`).
#[cfg(any(target_os = "linux", test))]
fn scale_physical_for_affinity(online_physical: usize, online_logical: usize, visible_logical: usize) -> usize {
    let visible = visible_logical.max(1);
    if online_physical == 0 || online_logical == 0 {
        return visible;
    }
    if visible >= online_logical {
        return online_physical.min(visible).max(1);
    }
    (visible * online_physical).div_ceil(online_logical).clamp(1, visible)
}

#[cfg(target_os = "linux")]
/// Detect physical core count on Linux, skipping offline CPUs and scaling
/// proportionally under container CPU affinity/cgroup limits.
fn detect() -> Option<usize> {
    let mut cores = std::collections::HashSet::new();
    let mut online_logical = 0_usize;
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("cpu") || !name[3..].chars().all(|c| c.is_ascii_digit()) || name.len() == 3 {
            continue;
        }
        let cpu_path = entry.path();
        if !cpu_is_online(&cpu_path) {
            continue;
        }
        online_logical += 1;
        let topology = cpu_path.join("topology");
        let read = |file: &str| std::fs::read_to_string(topology.join(file)).ok();
        if let (Some(package), Some(core)) = (read("physical_package_id"), read("core_id")) {
            cores.insert((package.trim().to_owned(), core.trim().to_owned()));
        }
    }
    (!cores.is_empty()).then(|| scale_physical_for_affinity(cores.len(), online_logical, logical_cpus()))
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

/// Physical performance cores on a hybrid CPU (Intel P-cores, Arm big
/// cores, Apple performance cores): `None` when every core is alike, when
/// the OS does not say, or when the answer is not below the core count.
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
/// Detect performance cores on hybrid Linux CPUs, skipping offline entries and
/// scaling proportionally under container affinity/cgroup limits.
fn detect_performance() -> Option<usize> {
    let online_list = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .map(|list| parse_cpu_list(&list));
    let online_logical = online_list.as_ref().map_or(0, Vec::len);
    // Intel hybrid CPUs list the P-cores under the core PMU; Arm DynamIQ
    // systems expose a capacity per CPU. Either way, count physical cores
    // among the fastest online CPUs.
    let cpus: Vec<usize> = match std::fs::read_to_string("/sys/devices/cpu_core/cpus") {
        Ok(list) => parse_cpu_list(&list)
            .into_iter()
            .filter(|&cpu| cpu_is_online(std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{cpu}"))))
            .collect(),
        Err(_) => {
            let candidates: Vec<usize> = online_list
                .or_else(|| {
                    std::fs::read_to_string("/sys/devices/system/cpu/present")
                        .ok()
                        .map(|list| parse_cpu_list(&list))
                })
                .unwrap_or_else(|| (0..logical_cpus() * 2).collect());
            let mut capacities = Vec::new();
            for cpu in candidates {
                let cpu_dir = format!("/sys/devices/system/cpu/cpu{cpu}");
                if !cpu_is_online(std::path::Path::new(&cpu_dir)) {
                    continue;
                }
                let path = format!("{cpu_dir}/cpu_capacity");
                if let Ok(text) = std::fs::read_to_string(path)
                    && let Ok(cap) = text.trim().parse::<u64>()
                {
                    capacities.push((cpu, cap));
                }
            }
            let top = capacities.iter().map(|&(_, c)| c).max()?;
            if capacities.iter().all(|&(_, c)| c == top) {
                return None;
            }
            capacities
                .iter()
                .filter(|&&(_, c)| c == top)
                .map(|&(cpu, _)| cpu)
                .collect()
        }
    };
    let mut cores = std::collections::HashSet::new();
    for cpu in cpus {
        let topology = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
        let read = |file: &str| std::fs::read_to_string(format!("{topology}/{file}")).ok();
        if let (Some(package), Some(core)) = (read("physical_package_id"), read("core_id")) {
            cores.insert((package.trim().to_owned(), core.trim().to_owned()));
        }
    }
    if cores.is_empty() {
        return None;
    }
    let visible = logical_cpus();
    let scaled = if online_logical > 0 && visible < online_logical {
        (cores.len() * visible).div_ceil(online_logical).max(1)
    } else {
        cores.len()
    };
    Some(scaled)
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

/// Clamp host `(total, avail)` bytes to an active container cgroup memory limit
/// when `cg_limit` is finite and strictly below `total`.
#[cfg(any(target_os = "linux", test))]
fn apply_cgroup_memory_limit(total: u64, avail: u64, cg_limit: Option<u64>, cg_usage: Option<u64>) -> (u64, u64) {
    let Some(limit) = cg_limit.filter(|&lim| lim > 0 && lim < total) else {
        return (total, avail);
    };
    let cg_avail = match cg_usage {
        Some(used) => limit.saturating_sub(used).max(1),
        None => avail.min(limit),
    };
    (limit, avail.min(cg_avail).min(limit))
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
/// Resolve the tightest active cgroup v2 or v1 memory `(limit, usage)` for this
/// process, checking `/proc/self/cgroup` leaf-to-root subpaths before root
/// `/sys/fs/cgroup/memory.max`.
fn detect_cgroup_memory() -> (Option<u64>, Option<u64>) {
    let (v2_sub, v1_sub) = std::fs::read_to_string("/proc/self/cgroup")
        .ok()
        .map_or((None, None), |text| parse_proc_self_cgroup(&text));
    let v2_root = std::path::Path::new("/sys/fs/cgroup");
    let mut best_v2: Option<(u64, Option<u64>)> = None;
    let mut inspect_v2 = |dir: &std::path::Path| {
        if let Some(lim) = read_cgroup_u64(&dir.join("memory.max"))
            && best_v2.is_none_or(|(prev, _)| lim < prev)
        {
            best_v2 = Some((lim, read_cgroup_u64(&dir.join("memory.current"))));
        }
    };
    if let Some(sub) = v2_sub.as_deref().filter(|s| !s.is_empty()) {
        let mut rel = std::path::Path::new(sub);
        loop {
            inspect_v2(&v2_root.join(rel));
            let Some(parent) = rel.parent() else { break };
            if parent.as_os_str().is_empty() {
                break;
            }
            rel = parent;
        }
    }
    inspect_v2(v2_root);
    if let Some((lim, usage)) = best_v2 {
        return (Some(lim), usage);
    }

    let v1_root = std::path::Path::new("/sys/fs/cgroup/memory");
    if let Some(sub) = v1_sub.as_deref().filter(|s| !s.is_empty()) {
        let dir = v1_root.join(sub);
        if let Some(lim) = read_cgroup_u64(&dir.join("memory.limit_in_bytes")) {
            return (Some(lim), read_cgroup_u64(&dir.join("memory.usage_in_bytes")));
        }
    }
    (
        read_cgroup_u64(&v1_root.join("memory.limit_in_bytes")),
        read_cgroup_u64(&v1_root.join("memory.usage_in_bytes")),
    )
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
    let (cg_limit, cg_usage) = detect_cgroup_memory();
    let (total, avail) = apply_cgroup_memory_limit(total, avail, cg_limit, cg_usage);
    (total > 0).then_some((total, avail))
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
            assert!(avail > 0 && avail <= total, "avail={avail} total={total}");
        }
        // Container cgroup clamp logic works across unlimited, active, and full limits.
        let gib = 1024 * 1024 * 1024;
        assert_eq!(
            super::apply_cgroup_memory_limit(64 * gib, 48 * gib, None, None),
            (64 * gib, 48 * gib)
        );
        assert_eq!(
            super::apply_cgroup_memory_limit(64 * gib, 48 * gib, Some(u64::MAX), Some(gib)),
            (64 * gib, 48 * gib)
        );
        assert_eq!(
            super::apply_cgroup_memory_limit(64 * gib, 48 * gib, Some(8 * gib), Some(3 * gib)),
            (8 * gib, 5 * gib)
        );
    }

    #[test]
    fn affinity_scaling_and_proc_self_cgroup_parsing_preserve_container_topology() {
        // 32C/64T 2-way SMT host with an 8-vCPU container keeps SMT (`4 < 8`).
        assert_eq!(super::scale_physical_for_affinity(32, 64, 8), 4);
        assert_eq!(super::scale_physical_for_affinity(32, 64, 1), 1);
        assert_eq!(super::scale_physical_for_affinity(32, 64, 64), 32);
        // Non-SMT host (`32 == 32`) keeps `physical == visible_logical` (`8 == 8`).
        assert_eq!(super::scale_physical_for_affinity(32, 32, 8), 8);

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

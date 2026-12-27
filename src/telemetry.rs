//! Process working-set counters for benchmark reports and phase diagnostics.
use serde::Serialize;

/// A process-memory sample serialized as platform-specific byte counters.
#[derive(Serialize)]
pub struct ProcessMemory {
    /// Platform report fields; unavailable counters retain their existing representation.
    #[serde(flatten)]
    report: serde_json::Value,
    /// Linux resident, peak, anonymous and file-backed memory in KiB.
    #[cfg(target_os = "linux")]
    #[serde(skip)]
    pub(crate) linux_kib: Option<[f64; 4]>,
}

/// Process working-set and commit counters (bytes) at the time of the call.
/// Peak values cover the whole process lifetime, including load/import.
pub fn process_memory() -> ProcessMemory {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok();
        let counters = ["VmRSS:", "VmHWM:", "RssAnon:", "RssFile:"].map(|key| {
            status
                .as_deref()?
                .lines()
                .find_map(|line| line.strip_prefix(key))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        });
        ProcessMemory {
            report: serde_json::json!({"resident_bytes":counters[0].map(|kb| kb * 1024),
                "peak_resident_bytes":counters[1].map(|kb| kb * 1024)}),
            linux_kib: status.map(|_| counters.map(|value| value.unwrap_or(0) as f64)),
        }
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            faults: u32,
            sizes: [usize; 8],
        }
        #[link(name = "psapi")]
        unsafe extern "system" {
            fn GetProcessMemoryInfo(process: *mut std::ffi::c_void, counters: *mut Counters, cb: u32) -> i32;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
        }
        let mut counters = Counters {
            cb: std::mem::size_of::<Counters>() as u32,
            faults: 0,
            sizes: [0; 8],
        };
        // SAFETY: ABI matches PROCESS_MEMORY_COUNTERS; the pseudo-handle is valid
        // and the writable struct has the advertised size.
        let ok = unsafe {
            GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut counters,
                std::mem::size_of::<Counters>() as u32,
            )
        };
        let report = if ok == 0 {
            serde_json::json!({"unavailable":true})
        } else {
            serde_json::json!({"resident_bytes":counters.sizes[1],"peak_resident_bytes":counters.sizes[0],
                "private_commit_bytes":counters.sizes[6],"peak_private_commit_bytes":counters.sizes[7]})
        };
        ProcessMemory { report }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        ProcessMemory {
            report: serde_json::json!({"unavailable":true}),
        }
    }
}

//! Operational counters and process memory for the `eval bench` reports.
use serde::Serialize;

/// Process working-set and commit counters (bytes) at the time of the call.
/// Peak values cover the whole process lifetime, including load/import.
pub(super) fn process_memory() -> serde_json::Value {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let bytes = |key: &str| {
            status
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .and_then(|s| s.split_whitespace().next()?.parse::<u64>().ok())
                .map(|kb| kb * 1024)
        };
        serde_json::json!({"resident_bytes":bytes("VmRSS:"),"peak_resident_bytes":bytes("VmHWM:")})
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
        if ok == 0 {
            serde_json::json!({"unavailable":true})
        } else {
            serde_json::json!({"resident_bytes":counters.sizes[1],"peak_resident_bytes":counters.sizes[0],
                "private_commit_bytes":counters.sizes[6],"peak_private_commit_bytes":counters.sizes[7]})
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        serde_json::json!({"unavailable":true})
    }
}

/// Operational counters, not OCR-quality assertions. No per-step heap growth.
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct Telemetry {
    /// Joint decode forwards.
    decode_forwards: usize,
    /// Request rows over all decode forwards.
    decoded_request_rows: usize,
    /// Bin i is the number of joint forwards with i active requests (up to the maximum supported batch size).
    active_rows_histogram: [usize; crate::BatchSize::MAX + 1],
    /// Time in the decode kernels.
    decode_kernel_ms: f64,
    /// Prefix caches sealed.
    prefix_seals: usize,
    /// Time spent sealing prefix caches.
    prefix_seal_ms: f64,
    /// Peak cache bytes just before each seal, summed.
    kv_bytes_before_seal_sum: usize,
    /// Cache bytes after each seal, summed.
    kv_bytes_after_seal_sum: usize,
    /// Most cache bytes seen at a decode step or a seal.
    kv_allocated_high_water: usize,
    /// Bytes released by retired caches, summed.
    retired_cache_bytes_sum: usize,
    /// Screened vocabulary-head selections.
    head_screen_steps: usize,
    /// Screened selections that fell back to the full head.
    head_screen_fallbacks: usize,
    /// Total exact dots evaluated inside the screen.
    head_candidates_sum: usize,
    /// Most exact dots evaluated inside the screen for one input.
    head_candidates_max: usize,
    /// Exact-dot buckets: 0-1, 2-4, 5-16, 17-64, 65-256, 257-1024, >1024.
    head_candidates_histogram: [usize; 7],
}
impl crate::trace::Trace for Telemetry {
    fn enabled(&self) -> bool {
        false
    }
    fn tensor(&mut self, _: &str, _: &[usize], _: &[f32]) -> anyhow::Result<()> {
        Ok(())
    }
    fn decode_step(&mut self, rows: usize, ms: f64, kv_bytes: usize) {
        self.decode_forwards += 1;
        self.decoded_request_rows += rows;
        if let Some(count) = self.active_rows_histogram.get_mut(rows) {
            *count += 1;
        }
        self.decode_kernel_ms += ms;
        self.kv_allocated_high_water = self.kv_allocated_high_water.max(kv_bytes);
    }
    fn prefix_sealed(&mut self, before: usize, after: usize, ms: f64) {
        self.prefix_seals += 1;
        self.prefix_seal_ms += ms;
        self.kv_bytes_before_seal_sum += before;
        self.kv_bytes_after_seal_sum += after;
        self.kv_allocated_high_water = self.kv_allocated_high_water.max(before).max(after);
    }
    fn cache_retired(&mut self, bytes: usize) {
        self.retired_cache_bytes_sum += bytes;
    }
    fn head_screen(&mut self, verified: usize, fallback: bool) {
        self.head_screen_steps += 1;
        self.head_screen_fallbacks += usize::from(fallback);
        self.head_candidates_sum += verified;
        self.head_candidates_max = self.head_candidates_max.max(verified);
        let bucket = match verified {
            0..=1 => 0,
            2..=4 => 1,
            5..=16 => 2,
            17..=64 => 3,
            65..=256 => 4,
            257..=1024 => 5,
            _ => 6,
        };
        self.head_candidates_histogram[bucket] += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn occupancy_counts_live_rows_not_configured_batch() {
        use crate::trace::Trace;
        let mut t = Telemetry::default();
        t.decode_step(2, 1.0, 20);
        t.decode_step(1, 2.0, 10);
        t.decode_step(12, 3.0, 120);
        assert_eq!(t.active_rows_histogram[12], 1);
        assert_eq!(t.decode_forwards, 3);
        assert_eq!(t.decoded_request_rows, 15);
        assert_eq!(t.active_rows_histogram[1..=2], [1, 1]);
    }
}

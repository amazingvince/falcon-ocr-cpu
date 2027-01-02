//! Host CPU topology, SIMD feature detection, and host-aware batch sizing.
use serde::{Deserialize, Serialize};

use super::Mode;
use crate::config::{BatchSize, RunnerConfig};

/// CPU instruction sets the kernels dispatch on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuFeatures {
    /// x86 AVX2 256-bit integer and floating-point SIMD.
    pub avx2: bool,
    /// x86 fused multiply-add (`FMA3`).
    pub fma: bool,
    /// x86 half-precision conversion (`F16C`).
    pub f16c: bool,
    /// x86 512-bit foundation SIMD (`AVX-512F`).
    pub avx512f: bool,
    /// x86 vector-length extensions (`AVX-512VL`).
    #[serde(default)]
    pub avx512vl: bool,
    /// x86 byte and word instructions (`AVX-512BW`).
    pub avx512bw: bool,
    /// x86 vector neural network instructions (`AVX-512VNNI`).
    #[serde(default)]
    pub avx512vnni: bool,
    /// x86 bfloat16 dot-product instructions (`AVX-512BF16`).
    pub avx512bf16: bool,
    /// aarch64 Advanced SIMD (`NEON`).
    pub neon: bool,
    /// aarch64 `SDOT`/`UDOT` integer dot-product instructions.
    pub dotprod: bool,
    /// aarch64 `SMMLA`/`UMMLA` 8-bit matrix-multiply instructions (`I8MM`).
    pub i8mm: bool,
    /// aarch64 `BFMMLA`/`BFDOT` bfloat16 instructions.
    pub bf16: bool,
}

impl CpuFeatures {
    /// Names of the features present, for reports.
    pub fn names(&self) -> Vec<&'static str> {
        let all = [
            ("avx2", self.avx2),
            ("fma", self.fma),
            ("f16c", self.f16c),
            ("avx512f", self.avx512f),
            ("avx512vl", self.avx512vl),
            ("avx512bw", self.avx512bw),
            ("avx512vnni", self.avx512vnni),
            ("avx512bf16", self.avx512bf16),
            ("neon", self.neon),
            ("dotprod", self.dotprod),
            ("i8mm", self.i8mm),
            ("bf16", self.bf16),
        ];
        all.into_iter().filter(|&(_, on)| on).map(|(name, _)| name).collect()
    }

    /// The running CPU's features.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::is_x86_feature_detected!("avx2"),
                fma: std::is_x86_feature_detected!("fma"),
                f16c: std::is_x86_feature_detected!("f16c"),
                avx512f: std::is_x86_feature_detected!("avx512f"),
                avx512vl: std::is_x86_feature_detected!("avx512vl"),
                avx512bw: std::is_x86_feature_detected!("avx512bw"),
                avx512vnni: std::is_x86_feature_detected!("avx512vnni"),
                avx512bf16: std::is_x86_feature_detected!("avx512bf16"),
                ..Self::default()
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: true,
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
                bf16: std::arch::is_aarch64_feature_detected!("bf16"),
                ..Self::default()
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self::default()
        }
    }
}

/// The host as the runner sees it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostInfo {
    /// Operating system name (`std::env::consts::OS`).
    pub os: String,
    /// Target architecture (`std::env::consts::ARCH`).
    pub arch: String,
    /// Visible logical CPUs available to this process.
    pub logical_cpus: usize,
    /// Physical CPU cores available to this process.
    pub physical_cores: usize,
    /// More logical CPUs than physical cores (SMT).
    pub smt: bool,
    /// Performance cores on a hybrid CPU (`None` when all cores are alike or
    /// the OS does not say).
    pub performance_cores: Option<usize>,
    /// Detected SIMD instruction-set flags.
    pub features: CpuFeatures,
}

impl HostInfo {
    /// The running host, detected once.
    pub fn detect() -> &'static HostInfo {
        static HOST: std::sync::OnceLock<HostInfo> = std::sync::OnceLock::new();
        HOST.get_or_init(|| {
            let logical_cpus = crate::cpu::logical_cpus();
            let physical_cores = crate::cpu::physical_cores();
            HostInfo {
                os: std::env::consts::OS.to_owned(),
                arch: std::env::consts::ARCH.to_owned(),
                logical_cpus,
                physical_cores,
                smt: logical_cpus > physical_cores,
                performance_cores: crate::cpu::performance_cores(),
                features: CpuFeatures::detect(),
            }
        })
    }
}

impl HostInfo {
    /// The threads of the runner's pool for a `requested` count (zero asks
    /// for the default), as [`crate::cpu::pool_threads`] resolves it for
    /// this host's logical CPUs.
    pub fn pool_threads(&self, requested: usize) -> usize {
        crate::cpu::pool_threads(requested, self.logical_cpus)
    }
}

/// The batch size of a run with `config` when it sizes its batch itself:
/// `--batch-size auto` (`requested`), or no `--batch-size` with `adaptive`
/// (`run --adaptive`); `None` keeps `config.batch_size` (a fixed size, or
/// the default). The size is [`recommend_batch_size`]'s for this host and
/// its available memory, `config`'s threads and speculation, `mode` (`None`
/// for a research profile, or before the weights are known) and the
/// `pages` of the run, when known: without them it is the size of a run of
/// at least `head_screen::MAX_ROWS` pages, which no page count caps. Every
/// command that sizes a batch, `doctor` and the escalation rereads
/// included, sizes it here.
pub fn auto_batch_size(
    config: &RunnerConfig,
    requested: Option<BatchSize>,
    adaptive: bool,
    mode: Option<Mode>,
    pages: Option<usize>,
) -> Option<usize> {
    let automatic = match requested {
        Some(BatchSize::Auto) => true,
        Some(BatchSize::Fixed(_)) => false,
        None => adaptive,
    };
    automatic.then(|| {
        recommend_batch_size(
            HostInfo::detect(),
            config.threads,
            mode,
            config.speculation.is_some(),
            crate::cpu::available_memory_bytes(),
            pages,
        )
    })
}

/// Choose a host-aware continuous-batch size (`1..=12`) for `--batch-size auto`
/// and `--adaptive` from CPU topology, SIMD width, active model mode,
/// speculation, available physical RAM, and optional input page count.
///
/// Small CPUs (<= 3 effective cores) or RAM-constrained hosts fall back to `1`
/// or `2` instead of thrashing L3 cache or swapping; mid-range 6-11 core hosts
/// use `2..=3`; workstation 12-23 core hosts use `4` for W4/Fast; and 24+ core
/// servers cap at `4` when speculating (preserving draft slots within the
/// 12-row joint tree ceiling) or `6` when speculation is disabled.
pub fn recommend_batch_size(
    host: &HostInfo,
    threads: usize,
    mode: Option<Mode>,
    speculating: bool,
    available_ram_bytes: Option<u64>,
    pages: Option<usize>,
) -> usize {
    let max_rows = crate::head_screen::MAX_ROWS;
    let eff_threads = host.pool_threads(threads);
    let eff_cores = host
        .performance_cores
        .unwrap_or(host.physical_cores)
        .min(eff_threads)
        .max(1);
    let fast_simd = host.features.avx512f || host.features.neon;
    let light_model = matches!(mode, Some(Mode::Unified | Mode::W4 | Mode::Fast));

    let by_cores: usize = match eff_cores {
        0..=3 => 1,
        4..=5 => {
            if light_model {
                2
            } else {
                1
            }
        }
        6..=7 => {
            if light_model && fast_simd {
                3
            } else {
                2
            }
        }
        8..=11 => {
            if light_model {
                3
            } else {
                2
            }
        }
        12..=23 => match mode {
            Some(Mode::Unified | Mode::W4 | Mode::Fast) => 4,
            Some(Mode::NearExact) => 3,
            _ => 2,
        },
        _ => match mode {
            // Joint draft-tree verification shares MAX_ROWS = 12 across active pages:
            // cap speculative runs at 4 so every page averages at least 2 draft slots,
            // while non-speculative runs (--speculate 0) can scale up to 6.
            Some(Mode::Unified | Mode::W4 | Mode::Fast) if speculating => 4,
            Some(Mode::Unified | Mode::W4 | Mode::Fast) => 6,
            Some(Mode::NearExact) => 4,
            _ => 3,
        },
    };

    // Approximate resident base + per-active-row KV/workspace bytes.
    const MIB: u64 = 1024 * 1024;
    let (base_bytes, per_row_bytes): (u64, u64) = match mode {
        Some(Mode::Unified) => (1100 * MIB, 180 * MIB),
        Some(Mode::W4) => (1100 * MIB, 160 * MIB),
        Some(Mode::Fast) => (1250 * MIB, 280 * MIB),
        Some(Mode::NearExact) => (1550 * MIB, 520 * MIB),
        Some(Mode::Exact) | None => (2200 * MIB, 960 * MIB),
    };
    let by_ram: usize = match available_ram_bytes {
        Some(avail) => {
            // Leave at least 20% headroom (minimum 512 MiB) so the OS never swaps.
            let headroom = (avail / 5).max(512 * MIB);
            let usable = avail.saturating_sub(headroom);
            if usable <= base_bytes + per_row_bytes {
                1
            } else {
                ((usable - base_bytes) / per_row_bytes).clamp(1, max_rows as u64) as usize
            }
        }
        None => max_rows,
    };

    let by_pages = pages.unwrap_or(max_rows).max(1);
    by_cores.min(by_ram).min(by_pages).clamp(1, max_rows)
}

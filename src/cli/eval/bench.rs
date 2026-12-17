//! `focr eval bench`: timed recognition of page images under a profile,
//! written as a telemetry report.
use std::{path::PathBuf, time::Instant};

use anyhow::{Context, Result};
use clap::Args;

use super::{
    super::{args::number_in, run::check_options, sink},
    Session, check_images, digest, telemetry, write_new,
};
use crate::{GenerationOptions, MaxDimension};

/// The flags of `eval bench`.
#[derive(Args)]
pub(crate) struct BenchArgs {
    /// Input page images to benchmark.
    #[arg(required = true)]
    images: Vec<PathBuf>,
    /// Maximum generated output tokens per page.
    #[arg(
        long,
        value_name = "N",
        value_parser = number_in(GenerationOptions::NEW_TOKENS),
        default_value_t = 4096
    )]
    max_new_tokens: usize,
    /// Resolution cap in pixels, or `auto` (the resolution router).
    #[arg(long, value_name = "PX|auto", default_value = "1536")]
    max_dimension: MaxDimension,
    /// Minimum shorter-side pixel bound.
    #[arg(
        long,
        value_name = "PX",
        value_parser = number_in(GenerationOptions::MIN_DIMENSIONS),
        default_value_t = 64
    )]
    min_dimension: u32,
    /// Untimed warm-up iterations over the images.
    #[arg(long, value_name = "N", default_value_t = 1)]
    warmup: usize,
    /// Timed sample iterations recorded in the report.
    #[arg(long, value_name = "N", value_parser = number_in(1_usize..), default_value_t = 3)]
    samples: usize,
    /// Where to write the JSON report, which must not exist yet: raw
    /// reports are never silently replaced.
    #[arg(long, value_name = "FILE")]
    report: PathBuf,
}

impl BenchArgs {
    /// The images it reads and the report it writes.
    pub(super) fn files(&self) -> Vec<PathBuf> {
        self.images.iter().chain([&self.report]).cloned().collect()
    }

    /// The generation options of every page.
    fn options(&self) -> GenerationOptions {
        let mut options = GenerationOptions {
            max_new_tokens: self.max_new_tokens,
            min_dimension: self.min_dimension,
            ..GenerationOptions::default()
        };
        self.max_dimension.apply(&mut options);
        options
    }

    /// Refuse what would fail after the model loads: a report that exists
    /// or cannot be made ([`sink::check_new_output`]), invalid options
    /// (--min-dimension above the cap, a usage error) or a missing image.
    pub(super) fn check(&self) -> Result<()> {
        sink::check_new_output("report", &self.report)?;
        check_options(&self.options())?;
        check_images(&self.images)
    }
}

/// The host facts a report records: OS, architecture, logical CPUs, the
/// CPU model and the instruction-set extensions the kernels use.
fn hardware() -> serde_json::Value {
    #[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_mut))]
    let mut hardware = serde_json::json!({"os":std::env::consts::OS,"arch":std::env::consts::ARCH,
        "logical_cpus_visible":std::thread::available_parallelism().map(|n|n.get()).unwrap_or(1),
        "processor_identifier":std::env::var("PROCESSOR_IDENTIFIER").ok(),
        "cpu_model_linux":std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s|s.lines().find(|l|l.starts_with("model name")).map(str::to_owned))});
    #[cfg(target_arch = "x86_64")]
    {
        hardware["avx2"] = std::is_x86_feature_detected!("avx2").into();
        hardware["fma"] = std::is_x86_feature_detected!("fma").into();
        hardware["avx512f"] = std::is_x86_feature_detected!("avx512f").into();
        hardware["avx512bf16"] = std::is_x86_feature_detected!("avx512bf16").into();
    }
    #[cfg(target_arch = "aarch64")]
    {
        hardware["neon"] = true.into();
        hardware["dotprod"] = std::arch::is_aarch64_feature_detected!("dotprod").into();
        hardware["i8mm"] = std::arch::is_aarch64_feature_detected!("i8mm").into();
    }
    hardware
}

/// `eval bench`: warm up, time `samples` passes over the images with
/// telemetry, write the report and print where it went.
pub(super) fn run(session: &Session<'_>, bench: &BenchArgs) -> Result<()> {
    let Session {
        model_args,
        config,
        model,
        runner,
        profile,
        load_ms,
        memory,
        ..
    } = session;
    let BenchArgs {
        images,
        warmup,
        samples,
        report,
        ..
    } = bench;
    let options = bench.options();
    let inputs = images
        .iter()
        .map(|p| Ok(serde_json::json!({"path":p,"sha256":digest(p)?})))
        .collect::<Result<Vec<_>>>()?;
    for _ in 0..*warmup {
        runner.recognize_files(images, &options)?;
    }
    let mut records = Vec::with_capacity(*samples);
    for index in 0..*samples {
        let mut telemetry = telemetry::Telemetry::default();
        let t = Instant::now();
        let outputs = runner.recognize_files_with_trace(images, &options, &mut telemetry)?;
        let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
        records.push(serde_json::json!({"index":index,"wall_ms":wall_ms,"outputs":outputs,"telemetry":telemetry}));
    }
    let report_value = serde_json::json!({"schema":"falcon-ocr-attempt3-report-v1","profile":profile,
        "model_file":model_args.model_file,"quality_qualified":false,"model_revision":crate::config::MODEL_REVISION,
        "weights_sha256":model.weights_sha256(),"binary_sha256":digest(&std::env::current_exe()?)?,
        "hardware":hardware(),"threads":config.threads,"backend":config.backend,"batch_size":config.batch_size,
        "head":config.head,"screened_head_bytes":model.screened_head_bytes(),
        "stop_repetition":config.repetition_stop,"decode_threads":config.decode_threads.to_string(),
        "decode_threads_chosen":runner.decode_threads_chosen(),
        "speculate":config.speculation.map_or(0, |s| s.max_draft),"speculate_min_match":config.speculation.map_or(2, |s| s.min_match),
        "schedule":"fixed cohorts; layer-major decode; opt-in completed-cache retirement; no refill",
        "options":options,"inputs":inputs,"warmup":warmup,"load_and_import_ms":load_ms,
        "memory_policy":memory,"process_memory":crate::telemetry::process_memory(),"samples":records,
        "timing_scope":"warm model, original encoded files to all returned text; load/import excluded; report serialization excluded",
        "limits":"KV counters are persistent-allocation snapshots, not OS RSS or transient conversion peaks. Source F32 mapping remains."});
    write_new(report, &report_value).with_context(|| format!("write {}", report.display()))?;
    sink::print(format_args!(
        "{}\n",
        serde_json::json!({"report":report,"profile":profile,"samples":samples})
    ))
}

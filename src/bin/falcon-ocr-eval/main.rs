//! Research entry point for profile, benchmark and agreement experiments.
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use falcon_ocr::{
    GenerationOptions, MaxDimension, Model, Runner, RunnerConfig,
    cli::{RunnerArgs, print_doctor},
    quant::Profile,
    trace::TensorTrace,
};
use telemetry::Telemetry;

mod telemetry;
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

/// Command-line interface for the unqualified research evaluation binary.
#[derive(Parser)]
#[command(about = "Falcon-OCR v1.5 integrated CPU experiment (UNQUALIFIED)")]
struct Cli {
    /// Model directory: the FP32 checkpoint, its tokenizer and the GPTQ
    /// overlay.
    #[arg(long, default_value = "artifacts/model", global = true)]
    model: PathBuf,
    /// Kernel-ready model file (`falcon-ocr pack`): its weights, with
    /// --profile's KV cache when one is given (it must name the file's weights).
    /// Tokenizers are read beside the file when present, otherwise from --model.
    #[arg(long, global = true)]
    model_file: Option<PathBuf>,
    /// Weights x KV profile [default: reference, or the --model-file's own].
    #[arg(long, value_enum, global = true)]
    profile: Option<Profile>,
    /// Custom W8G64 safetensors overlay, made by tools/convert_w8.py.
    #[arg(long, global = true)]
    w8_artifact: Option<PathBuf>,
    /// Body matrices kept in FP32 whatever the W8 overlay holds, by name
    /// (comma-separated; `*` matches any characters), e.g.
    /// `layers.3.feed_forward.w2.weight` or `layers.3.*`.
    #[arg(long, value_delimiter = ',', global = true)]
    keep_fp32: Vec<String>,
    /// Round every checkpoint tensor to BF16 precision first (production
    /// serves BF16); arithmetic stays FP32.
    #[arg(long, global = true)]
    weights_bf16: bool,
    /// The runner flags, over the reference configuration (16 threads, full
    /// head, exact exp, pool-sized decode team, no speculation).
    #[command(flatten)]
    runner: RunnerArgs,
    /// Subcommand to execute.
    #[command(subcommand)]
    command: Command,
}
/// Research evaluation subcommands.
#[derive(Subcommand)]
enum Command {
    /// Report the host, model files and resolved research profile.
    Doctor,
    /// The resolution router's choice for each image (no model): JSON lines
    /// with the route and, with --statistics, the 26 image statistics.
    Route {
        /// Input page images to route.
        #[arg(required = true)]
        images: Vec<PathBuf>,
        /// Include the 26 raw router image statistics in each JSON line.
        #[arg(long)]
        statistics: bool,
    },
    /// Time recognition on page images and write a telemetry report.
    Bench {
        /// Input page images to benchmark.
        #[arg(required = true)]
        images: Vec<PathBuf>,
        /// Maximum generated output tokens per page.
        #[arg(long, default_value_t = 4096)]
        max_new_tokens: usize,
        /// Resolution cap in pixels, or `auto` (the resolution router).
        #[arg(long, default_value = "1536")]
        max_dimension: MaxDimension,
        /// Minimum shorter-side pixel bound.
        #[arg(long, default_value_t = 64)]
        min_dimension: u32,
        /// Untimed warm-up iterations over `images`.
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        /// Timed sample iterations recorded in `report`.
        #[arg(long, default_value_t = 3)]
        samples: usize,
        /// Must not already exist; raw reports are never silently replaced.
        #[arg(long)]
        report: PathBuf,
    },
    /// Capture tensors from a GPU-exported fixture under this profile.
    Trace {
        /// Canonical `.safetensors` input fixture path.
        #[arg(long)]
        fixture: PathBuf,
        /// Output `.safetensors` trace path.
        #[arg(long)]
        output: PathBuf,
        /// Number of output decode steps to trace.
        #[arg(long, default_value_t = 4)]
        max_new_tokens: usize,
    },
    /// Free-running pages with the FP32 reference profile, accumulating the
    /// mean `XᵀX` of every body projection input (GPTQ calibration).
    CaptureGram {
        /// Calibration page images.
        #[arg(required = true)]
        images: Vec<PathBuf>,
        /// Maximum generated output tokens per calibration page.
        #[arg(long, default_value_t = 512)]
        max_new_tokens: usize,
        /// Maximum longer-side pixel bound.
        #[arg(long, default_value_t = 1536)]
        max_dimension: u32,
        /// Directory for `<tensor>.gram.npy`; must not already exist.
        #[arg(long)]
        output: PathBuf,
    },
    /// Teacher-force each page's reference tokens (from a `bench` report of
    /// the same pages) and count the steps where this profile's greedy choice
    /// differs: a per-step fidelity measure that one early divergence cannot
    /// inflate.
    Agree {
        /// Evaluation page images.
        #[arg(required = true)]
        images: Vec<PathBuf>,
        /// `bench` report whose outputs supply the forced tokens.
        #[arg(long)]
        reference: PathBuf,
        /// Forced steps per page (the reference output is truncated to this).
        #[arg(long, default_value_t = 1024)]
        max_steps: usize,
        /// Maximum longer-side pixel bound.
        #[arg(long, default_value_t = 1536)]
        max_dimension: u32,
        /// Minimum shorter-side pixel bound.
        #[arg(long, default_value_t = 64)]
        min_dimension: u32,
        /// Must not already exist.
        #[arg(long)]
        report: PathBuf,
        /// Write this run's top-K next-token log-probabilities per step
        /// (JSON), to score other profiles against (run it with FP32).
        #[arg(long)]
        dump_topk: Option<PathBuf>,
        /// Score KL(reference || this profile) per step against a
        /// `--dump-topk` file of the same pages and steps.
        #[arg(long)]
        reference_topk: Option<PathBuf>,
    },
}

/// Log-probabilities kept per step by `--dump-topk`.
const TOP_K: usize = 32;
/// One page's per-step top-K `(token id, log-probability)` lists.
type PageTopK = Vec<Vec<(u32, f32)>>;

/// `log softmax(logits)` in f64.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    let lse = max + sum.ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

/// KL(P || Q) with P given by its top-K `(id, log p)` and Q by full
/// log-probabilities; every other token is pooled into one tail bucket on
/// both sides (a lower bound on the full KL, identical for all candidates).
fn kl_topk(reference: &[(u32, f32)], log_q: &[f64]) -> f64 {
    let (mut kl, mut p_top, mut q_top) = (0.0, 0.0, 0.0);
    for &(id, log_p) in reference {
        let (log_p, log_q) = (log_p as f64, log_q[id as usize]);
        let p = log_p.exp();
        kl += p * (log_p - log_q);
        p_top += p;
        q_top += log_q.exp();
    }
    let (p_tail, q_tail) = ((1.0 - p_top).max(0.0), (1.0 - q_top).max(1e-300));
    if p_tail > 0.0 {
        kl += p_tail * (p_tail.ln() - q_tail.ln());
    }
    kl.max(0.0)
}

/// Accumulates `XᵀX` of every projection input over free-running pages (GPTQ
/// calibration). Single decode rows are buffered and multiplied in blocks.
struct GramCapture {
    /// Projection site names and input widths per layer.
    widths: [(&'static str, usize); 4],
    /// Per `(layer, site)` `f64` sum of `XᵀX`.
    sums: Vec<Vec<f64>>,
    /// Per `(layer, site)` accumulated row count.
    rows: Vec<usize>,
    /// Per `(layer, site)` buffered decode rows awaiting batched GEMM flush.
    pending: Vec<Vec<f32>>,
}
impl GramCapture {
    /// Pending decode-row count that triggers an `XᵀX` GEMM flush.
    const FLUSH_ROWS: usize = 256;
    /// Allocate zeroed `XᵀX` accumulators across `layers` transformer blocks.
    fn new(layers: usize, dim: usize, query_dim: usize, ffn_dim: usize) -> Self {
        let widths = [("qkv", dim), ("wo", query_dim), ("w13", dim), ("w2", ffn_dim)];
        let mut sums = Vec::new();
        for _ in 0..layers {
            for (_, w) in widths {
                sums.push(vec![0.0f64; w * w]);
            }
        }
        let n = sums.len();
        Self {
            widths,
            sums,
            rows: vec![0; n],
            pending: vec![Vec::new(); n],
        }
    }
    /// Flat `(slot_index, input_width)` for `(layer, site)`.
    fn slot(&self, layer: usize, site: &str) -> (usize, usize) {
        let s = self
            .widths
            .iter()
            .position(|(n, _)| *n == site)
            .expect("known projection site");
        (layer * 4 + s, self.widths[s].1)
    }
    /// Accumulate `XᵀX` over `x` (`[rows, width]`) into `slot`.
    fn accumulate(&mut self, slot: usize, width: usize, x: &[f32]) {
        let rows = x.len() / width;
        if rows == 0 {
            return;
        }
        // XᵀX = Xt · Xtᵀ with Xt = [width, rows], through the gemm-backed linear.
        let mut xt = vec![0.0f32; width * rows];
        for r in 0..rows {
            for c in 0..width {
                xt[c * rows + r] = x[r * width + c];
            }
        }
        let mut gram = vec![0.0f32; width * width];
        falcon_ocr::kernels::linear(&xt, width, rows, &xt, width, &mut gram);
        for (acc, g) in self.sums[slot].iter_mut().zip(&gram) {
            *acc += *g as f64;
        }
        self.rows[slot] += rows;
    }
    /// Flush all buffered single-row inputs into `sums`.
    fn flush(&mut self) {
        for slot in 0..self.pending.len() {
            let pending = std::mem::take(&mut self.pending[slot]);
            let width = self.widths[slot % 4].1;
            self.accumulate(slot, width, &pending);
        }
    }
    /// Mean `XᵀX / rows` per matrix as float32 `.npy` files.
    fn save(&mut self, dir: &Path) -> Result<Vec<(String, usize)>> {
        self.flush();
        std::fs::create_dir_all(dir)?;
        let names = ["attention.wqkv", "attention.wo", "feed_forward.w13", "feed_forward.w2"];
        let mut written = Vec::new();
        for slot in 0..self.sums.len() {
            let (layer, site) = (slot / 4, slot % 4);
            let width = self.widths[site].1;
            let name = format!("layers.{layer}.{}.weight", names[site]);
            let n = self.rows[slot].max(1) as f64;
            let mut bytes = Vec::with_capacity(128 + 4 * width * width);
            let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({width}, {width}), }}");
            let total = 10 + header.len() + 1;
            let padded = total.div_ceil(64) * 64;
            bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
            bytes.extend_from_slice(&((padded - 10) as u16).to_le_bytes());
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend(std::iter::repeat_n(b' ', padded - total));
            bytes.push(b'\n');
            for v in &self.sums[slot] {
                bytes.extend_from_slice(&((*v / n) as f32).to_le_bytes());
            }
            std::fs::write(dir.join(format!("{name}.gram.npy")), bytes)?;
            written.push((name, self.rows[slot]));
        }
        Ok(written)
    }
}
impl falcon_ocr::trace::Trace for GramCapture {
    fn enabled(&self) -> bool {
        false
    }
    fn captures_linear_inputs(&self) -> bool {
        true
    }
    fn linear_input(&mut self, layer: usize, site: &'static str, rows: usize, data: &[f32]) {
        let (slot, width) = self.slot(layer, site);
        let x = &data[..rows * width];
        if rows >= 64 {
            self.accumulate(slot, width, x);
        } else {
            self.pending[slot].extend_from_slice(x);
            if self.pending[slot].len() >= Self::FLUSH_ROWS * width {
                let pending = std::mem::take(&mut self.pending[slot]);
                self.accumulate(slot, width, &pending);
            }
        }
    }
    fn tensor(&mut self, _name: &str, _shape: &[usize], _data: &[f32]) -> Result<()> {
        Ok(())
    }
}

/// Collects the teacher-forced greedy choices of one page, and optionally
/// its top-K log-probabilities (dump) or KL against a reference (score).
#[derive(Default)]
struct Agreement {
    /// Teacher-forced steps evaluated on the current page.
    steps: usize,
    /// Steps `(step, forced, predicted)` where the greedy token differed.
    flips: Vec<(usize, u32, u32)>,
    /// Recorded top-K `(token_id, log_prob)` vectors when `--dump-topk` is set.
    dump: Option<Vec<Vec<(u32, f32)>>>,
    /// Reference top-K `(token_id, log_prob)` vectors when `--reference-topk` is set.
    reference: Option<Vec<Vec<(u32, f32)>>>,
    /// Per-step truncated `KL(reference || current)` values.
    kl: Vec<f64>,
}
impl falcon_ocr::trace::Trace for Agreement {
    fn enabled(&self) -> bool {
        false
    }
    fn scores_teacher(&self) -> bool {
        true
    }
    fn teacher_step(&mut self, step: usize, forced: u32, predicted: u32) {
        self.steps += 1;
        if forced != predicted {
            self.flips.push((step, forced, predicted));
        }
    }
    fn teacher_logits(&mut self, step: usize, logits: &[f32]) {
        if self.dump.is_none() && self.reference.is_none() {
            return;
        }
        let log_q = log_softmax(logits);
        if let Some(dump) = &mut self.dump {
            let mut order: Vec<u32> = (0..log_q.len() as u32).collect();
            order.select_nth_unstable_by(TOP_K, |&a, &b| log_q[b as usize].total_cmp(&log_q[a as usize]));
            let mut top: Vec<(u32, f32)> = order[..TOP_K].iter().map(|&i| (i, log_q[i as usize] as f32)).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            debug_assert_eq!(dump.len(), step);
            dump.push(top);
        }
        if let Some(reference) = &self.reference
            && let Some(top) = reference.get(step)
        {
            self.kl.push(kl_topk(top, &log_q));
        }
    }
    fn tensor(&mut self, _name: &str, _shape: &[usize], _data: &[f32]) -> Result<()> {
        Ok(())
    }
}

/// Page directory name of an input image path (the corpus page ID), read
/// with `/` or `\` separators, so a report written on Windows matches on any
/// host.
fn page_id(path: &Path) -> String {
    let path = path.to_string_lossy();
    let mut parts = path.rsplit(['/', '\\']);
    parts.next();
    parts.next().unwrap_or_default().to_owned()
}
/// Compute the hex-encoded SHA-256 digest of `path`.
fn digest(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
/// The profile a run uses: `requested` (default `reference`) or, with a
/// kernel-ready `model_file`, the file's weights with `requested`'s KV cache
/// (a requested profile must name the file's weights).
fn run_profile(model_file: Option<&Path>, requested: Option<Profile>) -> Result<Profile> {
    let Some(path) = model_file else {
        let profile = requested.unwrap_or(Profile::REFERENCE);
        ensure!(
            profile.weights != falcon_ocr::quant::Weights::Int4,
            "4-bit profile {} requires QAT weights: pass --model-file <packed-w4>",
            profile.label()
        );
        return Ok(profile);
    };
    let recorded = Model::packed_profile(path)?;
    let Some(profile) = requested else {
        return Ok(recorded);
    };
    ensure!(
        profile.weights == recorded.weights,
        "{} holds {} weights, not those of --profile {}",
        path.display(),
        recorded.label(),
        profile.label()
    );
    Ok(profile)
}
/// Serialize `value` as pretty JSON to a newly created file at `path`.
fn write_new(path: &Path, value: &serde_json::Value) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    Ok(())
}
/// Entry point for the `falcon-ocr-eval` research CLI binary.
fn main() -> Result<()> {
    falcon_ocr::cpu::return_large_frees_to_os();
    let args = Cli::parse();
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
    if let Command::Route { images, statistics } = &args.command {
        for path in images {
            let (source, decode_ms) = falcon_ocr::preprocess::decode_file(path)?;
            let capped = source.first_resize(64, falcon_ocr::router::CAP)?;
            let route = falcon_ocr::router::route(&capped);
            let mut line = serde_json::json!({"path":path,"decode_ms":decode_ms,"route":route});
            if *statistics {
                let statistics: falcon_ocr::router::Statistics = falcon_ocr::router::statistics(&capped);
                line["statistics"] = statistics.to_vec().into();
            }
            println!("{line}");
        }
        return Ok(());
    }
    let config = args.runner.apply(RunnerConfig::reference())?;
    ensure!(
        (1..=falcon_ocr::BatchSize::MAX).contains(&config.batch_size),
        "batch_size must be 1..={}",
        falcon_ocr::BatchSize::MAX
    );
    ensure!(config.threads > 0, "supply an explicit positive thread budget");
    // A kernel-ready file carries its own weights; the loader options of the
    // checkpoint would be ignored while the reports record them.
    ensure!(
        args.model_file.is_none() || (args.w8_artifact.is_none() && args.keep_fp32.is_empty() && !args.weights_bf16),
        "--w8-artifact, --keep-fp32 and --weights-bf16 apply to the checkpoint loader, not to --model-file"
    );
    if matches!(args.command, Command::Doctor) {
        let allow_rtn = run_profile(args.model_file.as_deref(), args.profile)
            .ok()
            .is_some_and(|p| p.weights == falcon_ocr::quant::Weights::Int8);
        // The same report as `falcon-ocr doctor`, for this profile (a model
        // file's weights with --profile's KV cache).
        return print_doctor(
            &falcon_ocr::auto::ModelRequest {
                model_dir: &args.model,
                model_file: args.model_file.as_deref(),
                profile: args.profile.or(args.model_file.is_none().then_some(Profile::REFERENCE)),
                w8_artifact: args.w8_artifact.as_deref(),
                allow_rtn,
                allow_research: true,
                kv_cache: args.profile.map(|p| p.kv),
                ..Default::default()
            },
            &config,
            false,
            false,
            false,
        );
    }
    let profile = run_profile(args.model_file.as_deref(), args.profile)?;
    let mut config = config;
    if args.runner.batch_size == Some(falcon_ocr::BatchSize::Auto) {
        config.batch_size = falcon_ocr::auto::recommend_batch_size(
            falcon_ocr::HostInfo::detect(),
            config.threads,
            falcon_ocr::Mode::of_profile(profile),
            config.speculation.is_some(),
            falcon_ocr::cpu::available_memory_bytes(),
            None,
        );
    }
    // Fail invalid output/options before model allocation and any recognition.
    match &args.command {
        Command::Bench {
            samples,
            report,
            max_new_tokens,
            max_dimension,
            min_dimension,
            images,
            ..
        } => {
            ensure!(*samples > 0, "samples must be positive");
            ensure!(!report.exists(), "report already exists");
            let mut options = GenerationOptions {
                max_new_tokens: *max_new_tokens,
                min_dimension: *min_dimension,
                ..GenerationOptions::default()
            };
            max_dimension.apply(&mut options);
            options.validate()?;
            for p in images {
                ensure!(p.is_file(), "missing image {}", p.display());
            }
        }
        Command::CaptureGram { images, output, .. } => {
            ensure!(!output.exists(), "output directory already exists");
            ensure!(
                profile == Profile::REFERENCE,
                "capture the Gram with the FP32 reference profile"
            );
            for p in images {
                ensure!(p.is_file(), "missing image {}", p.display());
            }
        }
        Command::Agree {
            images,
            reference,
            report,
            ..
        } => {
            ensure!(!report.exists(), "report already exists");
            ensure!(reference.is_file(), "missing reference report");
            for p in images {
                ensure!(p.is_file(), "missing image {}", p.display());
            }
        }
        Command::Trace { fixture, output, .. } => {
            ensure!(fixture.is_file(), "missing fixture");
            ensure!(
                !output.exists() && !output.with_extension("json").exists(),
                "trace or sidecar already exists"
            );
        }
        Command::Doctor | Command::Route { .. } => unreachable!(),
    }
    let started = Instant::now();
    let model = Arc::new(match &args.model_file {
        Some(path) => Model::load_packed(path, false)?.with_kv_cache(profile.kv),
        None => Model::load_profile_bf16(
            &args.model,
            profile,
            args.w8_artifact.as_deref(),
            &args.keep_fp32,
            args.weights_bf16,
        )?,
    });
    let load_ms = started.elapsed().as_secs_f64() * 1000.0;
    let memory = model.memory_report();
    let tokenizer_dir = model.source().tokenizer_dir(&args.model);
    let runner = Runner::new(model.clone(), &tokenizer_dir, config.clone())?;
    // Reports name the profile that runs (a model file's, with --profile's KV).
    let profile = model.profile();
    eprintln!(
        "profile={} load/import={:.1}ms; experimental quality is NOT qualified",
        profile.label(),
        load_ms
    );
    match args.command {
        Command::Bench {
            images,
            max_new_tokens,
            max_dimension,
            min_dimension,
            warmup,
            samples,
            report,
        } => {
            let mut options = GenerationOptions {
                max_new_tokens,
                min_dimension,
                ..GenerationOptions::default()
            };
            max_dimension.apply(&mut options);
            let inputs = images
                .iter()
                .map(|p| Ok(serde_json::json!({"path":p,"sha256":digest(p)?})))
                .collect::<Result<Vec<_>>>()?;
            for _ in 0..warmup {
                runner.recognize_files(&images, &options)?;
            }
            let mut records = Vec::with_capacity(samples);
            for index in 0..samples {
                let mut telemetry = Telemetry::default();
                let t = Instant::now();
                let outputs = runner.recognize_files_with_trace(&images, &options, &mut telemetry)?;
                let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
                records
                    .push(serde_json::json!({"index":index,"wall_ms":wall_ms,"outputs":outputs,"telemetry":telemetry}));
            }
            let report_value = serde_json::json!({"schema":"falcon-ocr-attempt3-report-v1","profile":profile,
                "model_file":args.model_file,"quality_qualified":false,"model_revision":falcon_ocr::config::MODEL_REVISION,
                "weights_sha256":model.weights_sha256(),"binary_sha256":digest(&std::env::current_exe()?)?,
                "hardware":hardware,"threads":config.threads,"backend":config.backend,"batch_size":config.batch_size,
                "head":config.head,"screened_head_bytes":model.screened_head_bytes(),
                "refinement_head_bytes":model.refinement_head_bytes(),
                "stop_repetition":config.repetition_stop,"decode_threads":config.decode_threads.to_string(),
                "decode_threads_chosen":runner.decode_threads_chosen(),
                "speculate":config.speculation.map_or(0, |s| s.max_draft),"speculate_min_match":config.speculation.map_or(2, |s| s.min_match),
                "schedule":"fixed cohorts; layer-major decode; opt-in completed-cache retirement; no refill",
                "options":options,"inputs":inputs,"warmup":warmup,"load_and_import_ms":load_ms,
                "memory_policy":memory,"process_memory":telemetry::process_memory(),"samples":records,
                "timing_scope":"warm model, original encoded files to all returned text; load/import excluded; report serialization excluded",
                "limits":"KV counters are persistent-allocation snapshots, not OS RSS or transient conversion peaks. Source F32 mapping remains."});
            write_new(&report, &report_value).with_context(|| format!("write {}", report.display()))?;
            println!(
                "{}",
                serde_json::json!({"report":report,"profile":profile,"samples":samples})
            );
        }
        Command::Trace {
            fixture,
            output,
            max_new_tokens,
        } => {
            let mut trace = TensorTrace::default();
            let result = runner.trace_reference(fixture, max_new_tokens, &mut trace)?;
            if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            trace.save(&output)?;
            write_new(
                &output.with_extension("json"),
                &serde_json::json!({"profile":profile,"model_file":args.model_file,"quality_qualified":false,
                    "output":result,"memory_policy":memory}),
            )?;
        }
        Command::CaptureGram {
            images,
            max_new_tokens,
            max_dimension,
            output,
        } => {
            let c = model.config();
            let mut capture = GramCapture::new(c.n_layers, c.dim, c.query_dim(), c.ffn_dim);
            let options = GenerationOptions {
                max_new_tokens,
                max_dimension,
                min_dimension: 64,
                ..GenerationOptions::default()
            };
            for image in &images {
                let t = Instant::now();
                let result = runner.recognize_file_with_trace(image, &options, &mut capture)?;
                eprintln!(
                    "{}: {} tokens in {:.1}s",
                    page_id(image),
                    result.output_tokens,
                    t.elapsed().as_secs_f64()
                );
            }
            let written = capture.save(&output)?;
            println!(
                "{}",
                serde_json::json!({"output":output,"pages":images.len(),"matrices":written.len(),
                    "rows_per_matrix":written.first().map(|w| w.1)})
            );
        }
        Command::Agree {
            images,
            reference,
            max_steps,
            max_dimension,
            min_dimension,
            report,
            dump_topk,
            reference_topk,
        } => {
            let reference_top: Option<std::collections::HashMap<String, PageTopK>> = match &reference_topk {
                Some(path) => {
                    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
                    Some(serde_json::from_value(value["pages"].clone())?)
                }
                None => None,
            };
            let mut dumped = serde_json::Map::new();
            let (mut kl_sum, mut kl_steps) = (0.0_f64, 0_usize);
            let reference_report: serde_json::Value = serde_json::from_slice(&std::fs::read(&reference)?)?;
            let mut forced = std::collections::HashMap::new();
            let inputs = reference_report["inputs"].as_array().context("reference inputs")?;
            let outputs = reference_report["samples"][0]["outputs"]
                .as_array()
                .context("reference outputs")?;
            for (input, output) in inputs.iter().zip(outputs) {
                let path = PathBuf::from(input["path"].as_str().context("reference path")?);
                let ids = output["token_ids"]
                    .as_array()
                    .context("reference token_ids")?
                    .iter()
                    .map(|v| v.as_u64().map(|x| x as u32).context("token id"))
                    .collect::<Result<Vec<u32>>>()?;
                forced.insert(page_id(&path), ids);
            }
            let started = Instant::now();
            let (mut total_steps, mut total_flips) = (0usize, 0usize);
            let mut pages = Vec::with_capacity(images.len());
            for image in &images {
                let id = page_id(image);
                let ids = forced
                    .get(&id)
                    .with_context(|| format!("page {id} missing from the reference report"))?;
                let teacher = &ids[..ids.len().min(max_steps)];
                let options = GenerationOptions {
                    max_new_tokens: teacher.len(),
                    max_dimension,
                    min_dimension,
                    ..GenerationOptions::default()
                };
                let mut agreement = Agreement {
                    dump: dump_topk.as_ref().map(|_| Vec::new()),
                    reference: match &reference_top {
                        Some(pages) => Some(
                            pages
                                .get(&id)
                                .with_context(|| format!("page {id} missing from the top-K reference"))?
                                .clone(),
                        ),
                        None => None,
                    },
                    ..Agreement::default()
                };
                let t = Instant::now();
                runner.score_teacher_file(image, teacher, &options, &mut agreement)?;
                if reference_top.is_some() {
                    ensure!(
                        agreement.kl.len() == agreement.steps,
                        "top-K reference for {id} has fewer steps than this run"
                    );
                }
                let page_kl: f64 = agreement.kl.iter().sum();
                kl_sum += page_kl;
                kl_steps += agreement.kl.len();
                if let Some(dump) = agreement.dump.take() {
                    dumped.insert(id.clone(), serde_json::to_value(dump)?);
                }
                let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
                total_steps += agreement.steps;
                total_flips += agreement.flips.len();
                eprintln!(
                    "{id}: {} flips / {} steps, mean KL {:.3e} in {:.1}s",
                    agreement.flips.len(),
                    agreement.steps,
                    page_kl / agreement.kl.len().max(1) as f64,
                    wall_ms / 1000.0
                );
                pages.push(serde_json::json!({"page":id,"path":image,"steps":agreement.steps,
                    "flips":agreement.flips.len(),
                    "kl_mean":(!agreement.kl.is_empty()).then(|| page_kl / agreement.kl.len() as f64),
                    "kl_max":agreement.kl.iter().copied().fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))),
                    "first_flip":agreement.flips.first().map(|f| f.0),
                    "flip_steps":agreement.flips.iter().map(|f| serde_json::json!([f.0,f.1,f.2])).collect::<Vec<_>>(),
                    "wall_ms":wall_ms}));
            }
            let per_thousand = 1000.0 * total_flips as f64 / total_steps.max(1) as f64;
            let kl_mean = (kl_steps > 0).then(|| kl_sum / kl_steps as f64);
            if let Some(path) = &dump_topk {
                write_new(
                    path,
                    &serde_json::json!({"k":TOP_K,"profile":profile,"model_file":args.model_file,
                    "max_steps":max_steps,"pages":dumped}),
                )
                .with_context(|| format!("write {}", path.display()))?;
            }
            let report_value = serde_json::json!({"schema":"falcon-ocr-attempt3-agree-v1","profile":profile,
                "model_file":args.model_file,"reference":reference,"w8_artifact":args.w8_artifact,"max_steps":max_steps,
                "exp_mode":format!("{:?}", config.exp),"tuning":config.tuning,
                "binary_sha256":digest(&std::env::current_exe()?)?,"threads":config.threads,"backend":config.backend,
                "steps":total_steps,"flips":total_flips,"flips_per_1000":per_thousand,
                "kl_mean":kl_mean,"reference_topk":reference_topk,"keep_fp32":args.keep_fp32,
                "weights_bf16":args.weights_bf16,
                "wall_ms":started.elapsed().as_secs_f64() * 1000.0,"pages":pages});
            write_new(&report, &report_value).with_context(|| format!("write {}", report.display()))?;
            println!(
                "{}",
                serde_json::json!({"report":report,"profile":profile,"steps":total_steps,
                    "flips":total_flips,"flips_per_1000":per_thousand,"kl_mean":kl_mean})
            );
        }
        Command::Doctor | Command::Route { .. } => unreachable!(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_ids_read_either_separator() {
        for path in [
            "artifacts/corpus/v3/4a756837/canonical-rgb.png",
            r"artifacts\corpus\v3\4a756837\canonical-rgb.png",
        ] {
            assert_eq!(page_id(Path::new(path)), "4a756837");
        }
        assert_eq!(page_id(Path::new("canonical-rgb.png")), "");
    }

    /// A kernel-ready file header naming `profile` (no tensor is read).
    fn packed_file(dir: &Path, profile: Profile) -> PathBuf {
        let path = dir.join(format!("{}.safetensors", profile.label()));
        let data = [0_u8; 4];
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &data).unwrap();
        let metadata = std::collections::HashMap::from([
            ("format".to_owned(), falcon_ocr::model::PACKED_FORMAT.to_owned()),
            ("profile".to_owned(), profile.label().to_owned()),
        ]);
        safetensors::serialize_to_file(vec![("t", view)], Some(metadata), &path).unwrap();
        path
    }

    #[test]
    fn a_model_file_runs_its_weights_with_the_requested_kv_cache() {
        let dir = tempfile::tempdir().unwrap();
        let fast = packed_file(dir.path(), Profile::W8_BODY_KV_Q8);
        assert_eq!(run_profile(None, None).unwrap(), Profile::REFERENCE);
        assert_eq!(run_profile(None, Some(Profile::KV_Q8)).unwrap(), Profile::KV_Q8);
        assert_eq!(run_profile(None, Some(Profile::KV_Q8R)).unwrap(), Profile::KV_Q8R);
        assert_eq!(run_profile(Some(&fast), None).unwrap(), Profile::W8_BODY_KV_Q8);
        assert_eq!(
            run_profile(Some(&fast), Some(Profile::W8_BODY_KV_Q16)).unwrap(),
            Profile::W8_BODY_KV_Q16
        );
        assert_eq!(
            run_profile(Some(&fast), Some(Profile::W8_BODY_KV_Q8R)).unwrap(),
            Profile::W8_BODY_KV_Q8R
        );
        let error = run_profile(Some(&fast), Some(Profile::W16_BODY_KV_Q8))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("w8-body-kv-q8 weights, not those of --profile w16-body-kv-q8"),
            "{error}"
        );
        let error = run_profile(Some(&fast), Some(Profile::W16_BODY_KV_Q8R))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("w8-body-kv-q8 weights, not those of --profile w16-body-kv-q8r"),
            "{error}"
        );
    }
}

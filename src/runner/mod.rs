//! Page recognition, decoding, and result reporting for a loaded model.
use crate::{
    config::{CacheLayout, GenerationOptions, HeadMode, RunnerConfig, WeightLayout},
    model::{Model, Next, Session, image_range, positions},
    preprocess::{
        BlankPatchPrune, Crop, PreparedImage, decode_file, first_resize_rgb, margin_crop_adaptive, prepare_file_timed,
        prepare_first_cropped_pruned, prepare_first_cropped_pruned_adaptive, prepare_resized_rgb_pruned,
    },
    router::{self, Route, RoutePolicy, RoutedAttempt},
    tokenizer::OcrTokenizer,
    trace::{NoTrace, PrefixedTrace, Trace},
};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::{path::Path, sync::Arc, time::Instant};

mod batch;
mod cohort;
/// Rereading fast-mode pages that looped in near-exact mode (`run --escalate`).
pub mod escalate;
mod generate;
mod pipeline;
mod speculate;
mod stream;

use generate::{DecodeLoop, Generation, Page};
pub use pipeline::{AdaptivePipeline, Pipeline};
pub use std::ops::ControlFlow;

/// Why a page stopped generating tokens.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Eos,
    Length,
    /// Stopped by the repetition stop (`RunnerConfig::repetition_stop`).
    Repetition,
    /// Stopped early at token 64 due to low routed `margin64` confidence.
    LowConfidence,
}
/// Per-page durations in milliseconds for preparation and inference.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Timings {
    /// File decode time; zero for an already decoded RGB buffer.
    pub image_decode_ms: f64,
    pub preprocessing_ms: f64,
    /// Image-projector linear call only; contained in prefill_ms. Excludes
    /// feature allocation and copying features/token embeddings into the prefix.
    /// None means the historical/backend result did not measure this stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_projection_ms: Option<f64>,
    /// Complete transformer prefill forward, including per-layer cache sealing
    /// and final vocabulary logits; contained in prefill_ms. Excludes embedding,
    /// setup and argmax.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transformer_prefill_ms: Option<f64>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// Wall time of a page run on its own, from the start of its
    /// preparation. A page of a fixed cohort (`recognize_files` and
    /// `recognize_batch` with a batch size above 1, traced runs) counts from
    /// the start of its cohort. A page of continuous batching
    /// (`recognize_files_streaming` with a batch size above 1, `run
    /// --batch-size N`) or of the page pipeline (`recognize_files_pipelined`)
    /// reports the sum of its own stages, `time_to_first_token_ms +
    /// decode_ms`, where a batched page's `decode_ms` runs from its first
    /// joint step until its result is taken after its last (pages that end
    /// in the same step are taken in turn, so a page also counts the
    /// safety-net reruns and escalations of those taken before it); the
    /// stages overlap other pages', so these totals add up to more than the
    /// run took.
    pub total_ms: f64,
    /// Time to the first token, counted as `total_ms` is: file decoding,
    /// preprocessing and prefill for a continuously batched or pipelined
    /// page (time waiting for a row or a pool is not counted).
    pub time_to_first_token_ms: f64,
}
/// Recognized text, tokens, execution provenance, and timings for one page.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OcrResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub finish_reason: FinishReason,
    pub width: usize,
    pub height: usize,
    pub input_tokens: usize,
    pub output_tokens: usize,
    /// `fp32` for the exact profiles, else the weight/cache profile label.
    pub precision: String,
    /// Instruction set of the decode kernels (`avx2`, `neon`, `scalar`).
    pub backend: String,
    /// The mode the page ran in (`null` for a research profile).
    #[serde(default)]
    pub mode: Option<crate::auto::Mode>,
    /// The decode team this page used: the fixed size, or the size the tuner
    /// chose (`null` while it was still measuring).
    #[serde(default)]
    pub decode_threads: Option<usize>,
    /// Everything `auto` decided for the runner (`Runner::resolved`).
    #[serde(default)]
    pub plan: Option<crate::auto::Resolved>,
    /// The decode-thread tuner's measurements, on the page during which it
    /// chose (`Runner::decode_tuning` has it afterwards).
    #[serde(default)]
    pub decode_tuning: Option<crate::tune::TuneReport>,
    /// Records written before compact caches existed were expanded.
    #[serde(default = "legacy_cache_layout")]
    pub cache_layout: CacheLayout,
    #[serde(default)]
    pub weight_layout: WeightLayout,
    /// Shared packed tensor payload on Model, separate from per-request KV.
    #[serde(default)]
    pub packed_weight_bytes: usize,
    #[serde(default)]
    pub weight_packing_ms: f64,
    pub teacher_forced: bool,
    /// `max_new_tokens` was lowered to fit the context
    /// (`GenerationOptions::fit_budget`).
    #[serde(default)]
    pub budget_clamped: bool,
    /// The resolution router's choice (`GenerationOptions::route`); `width`
    /// and `height` are those of the input that produced `text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<Route>,
    /// The margin crop the input was cut to after the first resize
    /// (`GenerationOptions::crop_margins`), in first-resize pixels; `width`
    /// and `height` stay those of the final model input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<Crop>,
    /// Blank 16x16 patches dropped when `GenerationOptions::prune_patches` was
    /// set (`0` when pruning left the page whole).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pruned_patches: Option<usize>,
    /// The fast-mode attempt that this near-exact rerun replaced
    /// (`falcon-ocr run --escalate`, `escalate::Escalation`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalated_from: Option<escalate::EscalatedAttempt>,
    /// Why this fast-mode page could not be reread in near-exact mode
    /// (`--escalate`); the result is the fast one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation_error: Option<String>,
    /// Count of low-margin (`L_top1 - L_top2 < 1.25`) digit tokens observed
    /// when full-page digit-margin probing was active (`Mode::W4` with
    /// `strict-digits > 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_margin_digits: Option<u32>,
    pub timings: Timings,
}

fn legacy_cache_layout() -> CacheLayout {
    CacheLayout::Expanded
}

pub use crate::config::DecodeThreads;

/// Runs OCR with a loaded model, tokenizer, and configured execution teams.
pub struct Runner {
    model: Arc<Model>,
    tokenizer: OcrTokenizer,
    pool: rayon::ThreadPool,
    config: RunnerConfig,
    /// What this runner will do, for reports (`Runner::resolved`).
    resolved: crate::auto::Resolved,
    head: HeadMode,
    /// Stop for degenerate repetition loops (`crate::repetition`).
    repetition_stop: bool,
    /// Spin-waiting workers for decode steps (prefill keeps using `pool`): one
    /// fixed team, or one team per candidate size with the tuner choosing
    /// between them (`DecodeThreads::Auto`).
    decode: Decode,
    /// Speculative decoding (`RunnerConfig::speculation`): at most this many
    /// drafted tokens per step and the minimum n-gram match; `None` is off.
    speculation: Option<(usize, usize)>,
    /// Drafts from earlier pages of the current `recognize_files` call
    /// (`RunnerConfig::document_drafts`).
    document: Option<std::sync::Mutex<crate::draft::DocumentHistory>>,
    /// The trained draft head, when the drafter uses one.
    draft_head: Option<Arc<crate::draft_head::DraftHead>>,
}

enum Decode {
    Fixed(crate::team::Team),
    Auto(Box<AutoThreads>),
}

struct AutoThreads {
    /// One team per size the tuner can hand out, sizes distinct.
    teams: Vec<crate::team::Team>,
    tuner: std::sync::Mutex<crate::tune::Tuner>,
}

impl AutoThreads {
    fn team(&self, size: usize) -> &crate::team::Team {
        let team = self.teams.iter().find(|team| team.size() == size);
        team.expect("a team for every size the tuner hands out")
    }
}

/// One spin team per candidate decode size for a `pool_threads`-thread prefill
/// pool on `host`, and the tuner that picks between them (`crate::tune`). Half
/// of the threads may be held in reserve for a page pipeline ([`Pipeline`],
/// `crate::tune::pipeline_reserve`), with a team of its own.
fn auto_threads(host: &crate::auto::HostInfo, pool_threads: usize, speculating: bool) -> std::io::Result<AutoThreads> {
    let (sizes, start) = crate::tune::auto_candidates(host, pool_threads, speculating);
    let reserve = crate::tune::pipeline_reserve(&sizes, pool_threads);
    let tuner = crate::tune::Tuner::new(sizes, start).with_reserve(reserve);
    let teams = tuner
        .team_sizes()
        .into_iter()
        .map(crate::team::Team::new)
        .collect::<std::io::Result<Vec<_>>>()?;
    Ok(AutoThreads {
        teams,
        tuner: std::sync::Mutex::new(tuner),
    })
}

/// The decode team for the coming step: the fixed team, or the candidate the
/// automatic tuner wants measured or has chosen.
struct DecodeTeam<'a> {
    runner: &'a Runner,
    /// The tuner's index of the candidate in use.
    index: usize,
    /// Its size; candidates are inserted below it ([`crate::tune::Tuner::limit`]).
    size: usize,
    /// Explicit team-size override used after the pipeline prefill queue drains
    /// to reclaim all remaining cores for tail decode steps.
    override_size: Option<usize>,
    entered: Option<crate::team::Entered<'a>>,
}
impl<'a> DecodeTeam<'a> {
    fn new(runner: &'a Runner) -> Self {
        let mut team = Self {
            runner,
            index: usize::MAX,
            size: 0,
            override_size: None,
            entered: None,
        };
        team.select();
        team
    }
    /// Enter a specific team `size` (such as [`crate::tune::Tuner::unconstrained_best`]).
    fn with_size(runner: &'a Runner, size: usize) -> Self {
        let mut team = Self {
            runner,
            index: usize::MAX,
            size: 0,
            override_size: Some(size),
            entered: None,
        };
        team.select();
        team
    }
    /// Enter the team for the next step (a no-op unless the tuner switches).
    fn select(&mut self) {
        let (index, team) = match (&self.runner.decode, self.override_size) {
            (Decode::Auto(auto), Some(size)) => (0, auto.team(size)),
            (Decode::Auto(auto), None) => {
                let tuner = auto.tuner.lock().unwrap();
                let index = tuner.current();
                (index, auto.team(tuner.size(index)))
            }
            (Decode::Fixed(team), _) => (0, team),
        };
        self.index = index;
        if team.size() != self.size {
            self.entered = None;
            self.entered = team.enter();
            self.size = team.size();
        }
    }
    fn is_entered(&self) -> bool {
        self.entered.is_some()
    }
    /// Report the step just run on the selected team, which decoded `rows`
    /// rows (one outside continuous batching).
    fn record(&self, ms: f64, rows: usize) {
        if let Decode::Auto(auto) = &self.runner.decode {
            auto.tuner.lock().unwrap().record(self.index, ms, rows);
        }
    }
    /// Report a draft-verification step (`rows` rows) on the selected team.
    fn record_verify(&self, ms: f64, rows: usize) {
        if let Decode::Auto(auto) = &self.runner.decode {
            auto.tuner.lock().unwrap().record_verify_step(self.index, ms, rows);
        }
    }
}

/// Opaque handle to a loaded draft head so a secondary [`Runner`] (such as
/// `--escalate`) can share its weights without reading or quantizing the file
/// again.
#[derive(Clone)]
pub struct SharedDraftHead(Arc<crate::draft_head::DraftHead>);

impl Runner {
    /// Build execution teams and load the tokenizer from `model_dir`.
    /// Head-based drafters also load the configured draft head. Rejects invalid
    /// configurations, incompatible profiles and failed resource setup.
    pub fn new(model: Arc<Model>, model_dir: impl AsRef<Path>, config: RunnerConfig) -> Result<Self> {
        Self::new_inner(model, model_dir.as_ref(), config, None)
    }

    /// Like [`Runner::new`], reusing an already-loaded [`SharedDraftHead`] when
    /// the configuration uses a head-based drafter.
    pub fn new_with_draft_head(
        model: Arc<Model>,
        model_dir: impl AsRef<Path>,
        config: RunnerConfig,
        draft_head: Option<SharedDraftHead>,
    ) -> Result<Self> {
        Self::new_inner(model, model_dir.as_ref(), config, draft_head.map(|h| h.0))
    }

    /// Handle to this runner's loaded draft head, if any.
    pub fn shared_draft_head(&self) -> Option<SharedDraftHead> {
        self.draft_head.as_ref().map(|h| SharedDraftHead(Arc::clone(h)))
    }

    fn new_inner(
        model: Arc<Model>,
        model_dir: &Path,
        mut config: RunnerConfig,
        shared_draft_head: Option<Arc<crate::draft_head::DraftHead>>,
    ) -> Result<Self> {
        config.tuning.apply_qat_overlay(model.qat_overlay)?;
        config.validate()?;
        config
            .tuning
            .check_kv_layers(model.profile().kv, model.config.n_layers)?;
        if model.profile() != crate::quant::Profile::REFERENCE {
            ensure!(
                config.cache_layout == CacheLayout::Compact,
                "quantized profiles require compact source caches"
            );
            ensure!(config.batch_size <= 8, "quantized profiles support 1..=8 active rows");
            ensure!(
                config.weight_layout == WeightLayout::Unpacked,
                "quantized profiles do not combine with phase-packed FP32 copies"
            );
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(config.threads).build()?;
        let tokenizer = OcrTokenizer::load(model_dir)?;
        if config.weight_layout == WeightLayout::PhasePacked {
            model.prepare_phase_packed();
        }
        let pool_threads = pool.current_num_threads();
        let host = crate::auto::HostInfo::detect();
        let resolved = crate::auto::Resolved::new(host, &config, &model.facts(), model_dir);
        let speculation = config
            .speculation
            .map(|s| (s.max_draft.min(crate::draft_head::MAX_TREE - 1), s.min_match.max(1)));
        let decode = match config.decode_threads {
            DecodeThreads::Auto => Decode::Auto(Box::new(auto_threads(host, pool_threads, speculation.is_some())?)),
            DecodeThreads::Fixed(threads) => {
                ensure!(
                    (1..=pool_threads).contains(&threads),
                    "decode threads must be between 1 and the runner's thread count"
                );
                Decode::Fixed(crate::team::Team::new(threads)?)
            }
            DecodeThreads::Pool => Decode::Fixed(crate::team::Team::new(pool_threads)?),
        };
        let head = config.head;
        let draft_head = match (&config.draft_head, config.drafter) {
            (Some(path), crate::config::Drafter::Head | crate::config::Drafter::Both) => {
                let head = match shared_draft_head {
                    Some(shared) => shared,
                    None => Arc::new(crate::draft_head::DraftHead::load(path)?),
                };
                head.check_model(&model.config)?;
                Some(head)
            }
            _ => None,
        };
        let mut runner = Self {
            model,
            tokenizer,
            pool,
            head: HeadMode::Full,
            repetition_stop: config.repetition_stop,
            decode,
            speculation,
            document: config.document_drafts.then(Default::default),
            draft_head,
            config,
            resolved,
        };
        runner.set_head_mode(head)?;
        crate::model::report_memory(runner.config.tuning.phases, "load");
        Ok(runner)
    }
    /// Whether generation stops on repetition loops (`RunnerConfig::repetition_stop`).
    pub fn repetition_stop(&self) -> bool {
        self.repetition_stop
    }
    /// Whether full-page digit-margin probing is active (`Mode::W4` with
    /// `Tuning::strict_digits > 0`).
    pub(super) fn probes_digits(&self) -> bool {
        self.resolved.mode == Some(crate::auto::Mode::W4) && self.config.tuning.strict_digits.is_some_and(|n| n > 0)
    }
    /// Saturation cap on low-margin digit probes when [`Self::probes_digits`]
    /// is active (`None` when disabled).
    pub(super) fn digit_probe_cap(&self) -> Option<u32> {
        self.probes_digits()
            .then(|| self.config.tuning.strict_digits.unwrap_or(0).saturating_add(4).max(16))
    }
    fn document_history(&self) -> Option<std::sync::MutexGuard<'_, crate::draft::DocumentHistory>> {
        self.document
            .as_ref()
            .map(|d| d.lock().unwrap_or_else(|e| e.into_inner()))
    }
    /// Record a completed page's final tokens (post-`safety_net`) for cross-page
    /// n-gram drafting when speculation is active and untraced.
    pub(super) fn record_document_page(&self, result: &OcrResult, trace: &dyn Trace) {
        if self.speculation.is_some()
            && !result.teacher_forced
            && !trace.enabled()
            && let Some(mut history) = self.document_history()
        {
            history.push_page(&result.token_ids);
        }
    }
    /// The automatically chosen decode thread count, once tuning finished.
    pub fn decode_threads_chosen(&self) -> Option<usize> {
        match &self.decode {
            Decode::Auto(auto) => auto.tuner.lock().unwrap().chosen(),
            Decode::Fixed(_) => None,
        }
    }
    /// What the automatic decode-thread tuner measured and chose, once it has.
    pub fn decode_tuning(&self) -> Option<crate::tune::TuneReport> {
        match &self.decode {
            Decode::Auto(auto) => auto.tuner.lock().unwrap().report().cloned(),
            Decode::Fixed(_) => None,
        }
    }
    /// The tuner's report, the first time after it chose (one page carries it).
    fn take_decode_tuning(&self) -> Option<crate::tune::TuneReport> {
        match &self.decode {
            Decode::Auto(auto) => auto.tuner.lock().unwrap().take_report(),
            Decode::Fixed(_) => None,
        }
    }
    /// The decode team in use: the fixed size, or the tuner's choice once made.
    fn decode_threads_used(&self) -> Option<usize> {
        match &self.decode {
            Decode::Fixed(team) => Some(team.size()),
            Decode::Auto(_) => self.decode_threads_chosen(),
        }
    }
    /// Fastest measured decode team size without any pipeline ceiling, once
    /// tuning has finished.
    fn unconstrained_decode_best(&self) -> Option<usize> {
        match &self.decode {
            Decode::Auto(auto) => auto.tuner.lock().unwrap().unconstrained_best(),
            Decode::Fixed(_) => None,
        }
    }
    /// `fp32` for the exact profiles, else the profile label
    /// (`OcrResult::precision`).
    pub fn precision(&self) -> String {
        let profile = self.model.profile();
        if profile.is_exact() { "fp32" } else { profile.label() }.to_owned()
    }
    /// Choose how greedy decoding evaluates the vocabulary head. `Screened`
    /// builds and verifies an INT8 copy of the FP32 head once per `Model`
    /// (about 53 MB) and selects exactly the same tokens as `Full`.
    pub fn set_head_mode(&mut self, mode: HeadMode) -> Result<()> {
        if mode == HeadMode::Screened {
            let model = &self.model;
            self.pool.install(|| model.prepare_screened_head())?;
        }
        self.head = mode;
        self.resolved.head = mode;
        Ok(())
    }
    /// The vocabulary-head mode currently used for greedy decoding.
    pub fn head_mode(&self) -> HeadMode {
        self.head
    }
    /// Execution settings are immutable because the owned thread pool and
    /// validated CPU feature selection are established when constructing Runner.
    pub fn config(&self) -> &RunnerConfig {
        &self.config
    }
    /// What this runner does on this host: mode, weights, kernels, threads.
    pub fn resolved(&self) -> &crate::auto::Resolved {
        &self.resolved
    }
    /// Recognize one PNG or JPEG, including file decode in its timings.
    /// Returns image, option-validation or inference failures to the caller.
    pub fn recognize_file(&self, path: impl AsRef<Path>, options: &GenerationOptions) -> Result<OcrResult> {
        self.recognize_file_with_trace(path, options, &mut NoTrace)
    }
    /// [`Self::recognize_file`] with tensor and phase callbacks to `trace`.
    /// A trace error aborts the page.
    pub fn recognize_file_with_trace(
        &self,
        path: impl AsRef<Path>,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        options.validate()?;
        let start = Instant::now();
        let (source, decode_ms) = decode_file(path.as_ref())?;
        let result = if options.route {
            let first_at = |max| source.first_resize(options.min_dimension, max);
            self.recognize_routed(&first_at, decode_ms, options, trace, start)?
        } else {
            let first = source.first_resize(options.min_dimension, options.max_dimension)?;
            // Free the decoded page before generation; only its first resize is needed.
            drop(source);
            self.recognize_first(first, decode_ms, options, trace, start)?
        };
        self.record_document_page(&result, trace);
        Ok(result)
    }
    /// Teacher-forced run over `teacher` (for example a reference run's
    /// token IDs): every step feeds the forced token, and a trace whose
    /// `scores_teacher` is true receives the greedy choice at each step.
    /// `options.max_new_tokens` must equal `teacher.len()`.
    pub fn score_teacher_file(
        &self,
        path: impl AsRef<Path>,
        teacher: &[u32],
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        options.validate()?;
        ensure!(
            !teacher.is_empty() && options.max_new_tokens == teacher.len(),
            "teacher scoring needs max_new_tokens equal to the teacher length"
        );
        ensure!(!options.route, "teacher scoring needs a fixed max_dimension");
        require_uncropped(options, "teacher scoring")?;
        let (prepared, _) = prepare_file_timed(path.as_ref(), options.min_dimension, options.max_dimension)?;
        validate_prepared_bounds(&prepared, options)?;
        let tokens = self.tokenizer.prompt(prepared.positions_hw.len())?;
        self.run_prepared_scoped(prepared, tokens, options, 0.0, trace, teacher)
    }
    /// Recognize a decoded RGB image, reporting zero file-decode time.
    /// Returns option-validation, preprocessing or inference failures.
    pub fn recognize(&self, image: &RgbImage, options: &GenerationOptions) -> Result<OcrResult> {
        self.recognize_with_trace(image, options, &mut NoTrace)
    }
    /// [`Self::recognize`] with tensor and phase callbacks sent to `trace`.
    /// A trace error aborts the page.
    pub fn recognize_with_trace(
        &self,
        image: &RgbImage,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        options.validate()?;
        let start = Instant::now();
        let result = if options.route {
            let first_at = |max| first_resize_rgb(image, options.min_dimension, max);
            self.recognize_routed(&first_at, 0., options, trace, start)?
        } else {
            let first = first_resize_rgb(image, options.min_dimension, options.max_dimension)?;
            self.recognize_first(first, 0., options, trace, start)?
        };
        self.record_document_page(&result, trace);
        Ok(result)
    }

    /// `--max-dimension auto` / `--max-dimension adaptive`: route the page from
    /// its first resize at the cap and run it at the chosen size (and adaptive
    /// pruning tier); the safety net reruns it at the cap (dense) if it loops
    /// or hits the length limit. `first_at(max)` is the first resize at `max`.
    fn recognize_routed(
        &self,
        first_at: &dyn Fn(u32) -> Result<RgbImage>,
        decode_ms: f64,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<OcrResult> {
        let (first, mut route, capped, pre_crop) = self.plan_route(first_at, options)?;
        let page_options = options.at_route(&route);
        let early_routed = uses_early_routed_stop(options, capped.is_some());
        let (routed, margin64) =
            self.recognize_first_with_crop(first, pre_crop, decode_ms, &page_options, early_routed, trace, start)?;
        route.margin64 = margin64;
        let mut result = self.safety_net(routed, &mut route, capped, options, trace)?;
        result.route = Some(route);
        Ok(result)
    }

    /// The router's choice for a page, the first resize at the chosen size,
    /// the capped page kept for the safety net (when routed below `CAP` or
    /// pruned), and an optional crop already applied before resize
    /// (`RoutePolicy::Adaptive` with `crop_margins`).
    fn plan_route(
        &self,
        first_at: &dyn Fn(u32) -> Result<RgbImage>,
        options: &GenerationOptions,
    ) -> Result<(RgbImage, Route, Option<RgbImage>, Option<Crop>)> {
        let capped = first_at(router::CAP)?;
        let pre_crop = (options.route_policy == RoutePolicy::Adaptive)
            .then(|| options.crop_margins.and_then(|pad| margin_crop_adaptive(&capped, pad)))
            .flatten();
        // A caller already on a pool routes there: the page reader of a
        // pipelined run on its own one-thread pool (`read_pages`), away from
        // the decode on the runner's pool. The route is the same on any pool.
        let mut route = match options.route_policy {
            RoutePolicy::Standard => match rayon::current_thread_index() {
                Some(_) => router::route(&capped),
                None => self.pool.install(|| router::route(&capped)),
            },
            RoutePolicy::Adaptive => {
                let mode = self.resolved.mode;
                let prune = options.prune_patches;
                match rayon::current_thread_index() {
                    Some(_) => router::route_adaptive_with_crop(&capped, mode, pre_crop, prune),
                    None => self
                        .pool
                        .install(|| router::route_adaptive_with_crop(&capped, mode, pre_crop, prune)),
                }
            }
        };
        if let Some(crop) = pre_crop {
            route.max_dimension = router::promote_tier_for_min_patch_side(route.max_dimension, crop.width, crop.height);
            // Crop margins at CAP first so white borders never consume the
            // target resolution's pixel budget, then cap the cropped content box.
            let cropped = image::imageops::crop_imm(&capped, crop.x, crop.y, crop.width, crop.height).to_image();
            let resized = if cropped.width().max(cropped.height()) > route.max_dimension {
                first_resize_rgb(&cropped, options.min_dimension, route.max_dimension)?
            } else {
                cropped
            };
            // Always keep `capped` when crop-first was applied so the safety
            // net can retry the uncropped full-resolution page on a loop.
            return Ok((resized, route, Some(capped), Some(crop)));
        }
        route.max_dimension =
            router::promote_tier_for_min_patch_side(route.max_dimension, capped.width(), capped.height());
        let keep_capped = route.max_dimension != router::CAP
            || route.prune_patches.is_some()
            || options.prune_patches.is_some()
            || (options.route_policy == RoutePolicy::Adaptive && route.multicol_tile);
        if route.max_dimension == router::CAP {
            let fallback = keep_capped.then(|| capped.clone());
            return Ok((capped, route, fallback, None));
        }
        Ok((first_at(route.max_dimension)?, route, Some(capped), None))
    }

    /// Rerun a routed or pruned page at the cap (dense) when it stopped by
    /// repetition, length, low confidence, broken adaptive table structure, or
    /// optical premature `Eos`; if a dense multi-column page still truncates or
    /// loops at `CAP`, fall back to sub-page gutter tiling.
    fn safety_net(
        &self,
        routed: OcrResult,
        route: &mut Route,
        capped: Option<RgbImage>,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        let should_rerun = needs_safety_net_rerun(
            route,
            options,
            routed.crop.is_some(),
            routed.finish_reason,
            &routed.text,
        );
        if !should_rerun {
            return match capped {
                Some(capped) => self.try_multicol_gutter_rescue(&capped, routed, route, options, trace),
                None => Ok(routed),
            };
        }
        let Some(capped) = capped else {
            return Ok(routed);
        };
        let gutter_capped =
            (options.route_policy == RoutePolicy::Adaptive && route.multicol_tile).then(|| capped.clone());
        route.safety_net = Some(RoutedAttempt {
            max_dimension: route.max_dimension,
            finish_reason: routed.finish_reason,
            output_tokens: routed.output_tokens,
            total_ms: routed.timings.total_ms,
        });
        let mut scoped = PrefixedTrace::new(trace, "rerun");
        let rerun_options = if options.route_policy == RoutePolicy::Adaptive {
            // Adaptive fallback always reads the unpruned, uncropped full CAP page.
            GenerationOptions {
                crop_margins: None,
                ..options.dense_cap()
            }
        } else {
            GenerationOptions {
                prune_patches: None,
                ..options.at(router::CAP)
            }
        };
        let mut rerun = self.recognize_first(capped, 0., &rerun_options, &mut scoped, Instant::now())?;
        rerun.timings.image_decode_ms = routed.timings.image_decode_ms;
        rerun.timings.total_ms += routed.timings.total_ms;
        match gutter_capped {
            Some(capped) => self.try_multicol_gutter_rescue(&capped, rerun, route, options, trace),
            None => Ok(rerun),
        }
    }

    /// When an adaptive run on a dense multi-column page (`route.multicol_tile`)
    /// still ends at `Repetition` or premature `Eos` (`has_premature_eos`) even
    /// after reaching `CAP`, split `capped` along clean interior gutters via
    /// [`crate::preprocess::plan_gutter_zones`] and recognize the sub-page tiles
    /// in reading order.
    pub(super) fn try_multicol_gutter_rescue(
        &self,
        capped: &RgbImage,
        mut base: OcrResult,
        route: &Route,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        if options.route_policy != RoutePolicy::Adaptive
            || trace.enabled()
            || !route.multicol_tile
            || !(base.finish_reason == FinishReason::Repetition
                || (base.finish_reason == FinishReason::Eos && has_premature_eos(route, &base.text)))
        {
            return Ok(base);
        }
        let split_cfg = crate::preprocess::GutterSplitConfig {
            max_line_height_px: 12.5,
            max_tiles: 4,
            pad_px: 16,
        };
        let zones = crate::preprocess::plan_gutter_zones(capped, route.line_height_px, &split_cfg);
        if zones.len() < 2 {
            return Ok(base);
        }
        let crops: Vec<Crop> = zones.iter().map(|z| z.crop).collect();
        let sub_images = crate::preprocess::crop_tiles(capped, &crops);
        let tile_opts = GenerationOptions {
            min_dimension: 16,
            crop_margins: None,
            prune_patches: Some(BlankPatchPrune::ScanSafe),
            ..options.dense_cap()
        };
        let mut texts = Vec::with_capacity(sub_images.len());
        let mut token_ids = Vec::new();
        let mut input_tokens = 0_usize;
        let mut output_tokens = 0_usize;
        let mut prefill_ms = 0.0_f64;
        let mut decode_ms = 0.0_f64;
        let mut tiles_total_ms = 0.0_f64;
        let mut any_loop = false;
        let mut low_digits_sum = 0_u32;
        let mut has_low_digits = false;
        for sub_img in sub_images {
            let tile_res = self.recognize_first(sub_img, 0.0, &tile_opts, &mut NoTrace, Instant::now())?;
            if tile_res.finish_reason == FinishReason::Repetition {
                any_loop = true;
            }
            let trimmed = tile_res.text.trim();
            if !trimmed.is_empty() {
                texts.push(trimmed.to_owned());
            }
            token_ids.extend_from_slice(&tile_res.token_ids);
            input_tokens += tile_res.input_tokens;
            output_tokens += tile_res.output_tokens;
            prefill_ms += tile_res.timings.prefill_ms;
            decode_ms += tile_res.timings.decode_ms;
            tiles_total_ms += tile_res.timings.total_ms;
            if let Some(d) = tile_res.low_margin_digits {
                has_low_digits = true;
                low_digits_sum = low_digits_sum.saturating_add(d);
            }
        }
        base.timings.total_ms += tiles_total_ms;
        let joined = texts.join("\n\n");
        let base_chars = count_non_ws_chars(&base.text);
        let joined_chars = count_non_ws_chars(&joined);
        let rescues_loop = base.finish_reason == FinishReason::Repetition && !any_loop && joined_chars > 0;
        let rescues_truncation = joined_chars * 100 > base_chars * 115;
        if !(rescues_loop || rescues_truncation) {
            return Ok(base);
        }
        base.text = joined;
        base.token_ids = token_ids;
        base.input_tokens = input_tokens;
        base.output_tokens = output_tokens;
        base.finish_reason = if any_loop {
            FinishReason::Repetition
        } else {
            FinishReason::Eos
        };
        base.low_margin_digits = has_low_digits.then_some(low_digits_sum);
        base.timings.prefill_ms += prefill_ms;
        base.timings.decode_ms += decode_ms;
        Ok(base)
    }

    /// Prepare (with the margin crop `options` asks for) and run a
    /// first-resized page, which is freed before generation; timings count
    /// from `start`, which `decode_ms` of file decoding preceded.
    fn recognize_first(
        &self,
        first: RgbImage,
        decode_ms: f64,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<OcrResult> {
        Ok(self
            .recognize_first_with_crop(first, None, decode_ms, options, false, trace, start)?
            .0)
    }

    /// [`Self::recognize_first`] with an optional pre-applied crop (`pre_crop`),
    /// avoiding double-cropping when crop-first adaptive routing already cut
    /// the margins at `router::CAP`.
    #[allow(clippy::too_many_arguments)]
    fn recognize_first_with_crop(
        &self,
        first: RgbImage,
        pre_crop: Option<Crop>,
        decode_ms: f64,
        options: &GenerationOptions,
        early_routed_stop: bool,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<(OcrResult, Option<f32>)> {
        let prepared = match pre_crop {
            Some(crop) => PreparedImage {
                crop: Some(crop),
                ..prepare_resized_rgb_pruned(&first, options.prune_patches)?
            },
            None => prepare_first_for_options(&first, options)?,
        };
        drop(first);
        validate_prepared_bounds(&prepared, options)?;
        let tokens = self.tokenizer.prompt(prepared.positions_hw.len())?;
        let prep_ms = start.elapsed().as_secs_f64() * 1000. - decode_ms;
        crate::model::report_memory(self.config.tuning.phases, "preprocess");
        let (mut result, margin64) =
            self.run_prepared_scoped_early(prepared, tokens, options, prep_ms, early_routed_stop, trace, &[])?;
        result.timings.image_decode_ms = decode_ms;
        result.timings.total_ms = start.elapsed().as_secs_f64() * 1000.;
        result.timings.time_to_first_token_ms += decode_ms;
        Ok((result, margin64))
    }

    fn run_prepared_scoped(
        &self,
        prepared: PreparedImage,
        tokens: Vec<u32>,
        options: &GenerationOptions,
        prep_ms: f64,
        trace: &mut dyn Trace,
        teacher_tokens: &[u32],
    ) -> Result<OcrResult> {
        Ok(self
            .run_prepared_scoped_early(prepared, tokens, options, prep_ms, false, trace, teacher_tokens)?
            .0)
    }

    /// Prefill and decode `prepared` on `self.pool` with an explicit
    /// `early_routed_stop` loop-window choice.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_prepared_scoped_early(
        &self,
        prepared: PreparedImage,
        tokens: Vec<u32>,
        options: &GenerationOptions,
        prep_ms: f64,
        early_routed_stop: bool,
        trace: &mut dyn Trace,
        teacher_tokens: &[u32],
    ) -> Result<(OcrResult, Option<f32>)> {
        self.pool.install(|| {
            let prefilled = self.prefill(
                prepared,
                tokens,
                options,
                prep_ms,
                early_routed_stop,
                trace,
                teacher_tokens,
                Decoder::Page,
            )?;
            self.decode_prefilled(prefilled, trace, teacher_tokens)
        })
    }

    /// The first half of `run_prepared`: the session, the forward pass over
    /// the prompt and image, the first token and the sealed cache, on the
    /// calling thread's pool. `decode_prefilled` is the second half; the
    /// page pipeline (`pipeline.rs`) runs the halves of consecutive pages on
    /// different pools, which changes no arithmetic (every prefill kernel
    /// computes each output independently of the pool's thread count).
    /// Continuous batching (`batch/rows.rs`) prefills its rows here too.
    #[allow(clippy::too_many_arguments)] // run_prepared's arguments and the decoder
    fn prefill(
        &self,
        mut prepared: PreparedImage,
        tokens: Vec<u32>,
        options: &GenerationOptions,
        prep_ms: f64,
        early_routed_stop: bool,
        trace: &mut dyn Trace,
        teacher_tokens: &[u32],
        decoder: Decoder,
    ) -> Result<Prefilled> {
        if trace.enabled() {
            require_uncropped(options, "a tensor trace")?;
        }
        let start = Instant::now();
        let c = &self.model.config;
        let budget = options.budget(tokens.len(), c.max_seq_len)?;
        let budget_clamped = budget != options.max_new_tokens;
        if budget_clamped {
            crate::note!(
                "max_new_tokens lowered to {budget}: {} input tokens leave no more room in the {}-token context",
                tokens.len(),
                c.max_seq_len
            );
        }
        let (image_start, image_end) = image_range(&tokens, c)?;
        let (mut pos_t, mut pos_hw) = positions(&tokens, &prepared.positions_hw, c)?;
        let simd = self.config.backend.simd();
        let mut session = Session::new(
            c,
            tokens.len() + budget,
            tokens.len(),
            image_start,
            image_end,
            simd,
            self.config.cache_layout,
            self.model.profile().kv != crate::quant::Kv::Compact && budget > 1,
            self.config.exp,
            self.config.tuning,
        )?;
        if let Some(head) = &self.draft_head
            && self.speculation.is_some()
            && (decoder == Decoder::Page || self.config.batch_size <= crate::head_screen::MAX_ROWS)
            && teacher_tokens.is_empty()
            && !trace.enabled()
        {
            session.capture_features(head.layers(), c.dim);
        }
        let mut hidden = Vec::new();
        let image_projection_ms = self.model.embed(&tokens, Some(&prepared.patches), simd, &mut hidden)?;
        if self.model.profile().memory_hygiene() {
            prepared.patches = Vec::new();
        }
        crate::model::report_memory(self.config.tuning.phases, "embed");
        let decode_rows = if decoder == Decoder::Page
            && self.speculation.is_some()
            && teacher_tokens.is_empty()
            && !trace.enabled()
        {
            crate::head_screen::MAX_ROWS
        } else {
            1
        };
        let screen = self.head == HeadMode::Screened && teacher_tokens.is_empty();
        if screen {
            session.reserve_screened_head(&self.model, decode_rows);
        }
        let probe_digits = self.probes_digits() && teacher_tokens.is_empty() && !trace.enabled();
        let probe_first = ((early_routed_stop && self.repetition_stop) || probe_digits)
            && teacher_tokens.is_empty()
            && !trace.enabled();
        let transformer_started = Instant::now();
        let next = self.model.forward_next(
            &mut hidden,
            &pos_t,
            &pos_hw,
            &mut session,
            trace,
            "prefill",
            screen,
            probe_first,
        )?;
        let transformer_prefill_ms = transformer_started.elapsed().as_secs_f64() * 1000.0;
        crate::model::report_memory(self.config.tuning.phases, "forward");
        let score = trace.scores_teacher();
        let (next_token, next_margin) = if let Some(&forced) = teacher_tokens.first() {
            if score {
                trace.teacher_step(0, forced, select(&next, 0, c.vocab_size)?);
                if let Next::Logits(logits) = &next {
                    trace.teacher_logits(0, &logits[..c.vocab_size]);
                }
            }
            (forced, None)
        } else {
            select_with_margin(&next, 0, c.vocab_size, probe_first)?
        };
        crate::model::report_memory(self.config.tuning.phases, "sealed");
        if decoder == Decoder::Row {
            // A row decodes with the joint step's workspace.
            session.release_workspace();
            hidden = Vec::new();
        }
        if self.model.profile().memory_hygiene() {
            if decoder == Decoder::Page {
                session.prepare_small_decode(c, decode_rows);
                hidden = Vec::with_capacity(decode_rows * c.dim);
            }
            prepared.positions_hw = Vec::new();
            (pos_t, pos_hw) = (Vec::new(), Vec::new());
        }
        crate::model::report_memory(self.config.tuning.phases, "released");
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.;
        Ok(Prefilled {
            session,
            hidden,
            next_token,
            next_margin,
            max_new_tokens: budget,
            budget_clamped,
            early_routed_stop,
            screen,
            simd,
            input_tokens: tokens.len(),
            retained: (prepared, pos_t, pos_hw),
            started: start,
            prep_ms,
            image_projection_ms,
            transformer_prefill_ms,
            prefill_ms,
        })
    }

    /// The second half of `run_prepared`: decode a prefilled page to its
    /// result, on the calling thread's pool and the decode team.
    fn decode_prefilled(
        &self,
        page: Prefilled,
        trace: &mut dyn Trace,
        teacher_tokens: &[u32],
    ) -> Result<(OcrResult, Option<f32>)> {
        let Prefilled {
            mut session,
            mut hidden,
            next_token,
            next_margin,
            early_routed_stop,
            screen,
            simd,
            ..
        } = page;
        let decode_start = Instant::now();
        let score = trace.scores_teacher();
        let stops = self.tokenizer.stop_ids();
        let stop_loops = self.repetition_stop && teacher_tokens.is_empty();
        let digit_cap = if teacher_tokens.is_empty() && !trace.enabled() {
            self.digit_probe_cap()
        } else {
            None
        };
        let mut generation = Generation::new(page.max_new_tokens, stop_loops);
        generation.set_early_routed_stop(early_routed_stop && stop_loops);
        generation.set_low_confidence_floor(self.config.tuning.routed_margin_floor.unwrap_or(0.0));
        generation.set_probe_digits_limit(digit_cap);
        let mut team = DecodeTeam::new(self);
        trace.decode_start();
        let speculate = self
            .speculation
            .filter(|_| teacher_tokens.is_empty() && !trace.enabled() && session.is_split());
        // Teacher forcing runs through its whole script; EOS never stops it.
        let eos: &[u32] = if teacher_tokens.is_empty() { &stops } else { &[] };
        let mut decode = DecodeLoop {
            session: &mut session,
            hidden: &mut hidden,
            generation: &mut generation,
            team: &mut team,
            trace: &mut *trace,
            stops: eos,
            screen,
            simd,
            next_token,
            next_margin,
        };
        match speculate {
            Some((max_draft, min_match)) => self.decode_speculative(&mut decode, max_draft, min_match)?,
            None => self.decode_plain(&mut decode, teacher_tokens, score)?,
        }
        trace.decode_end();
        crate::model::report_memory(self.config.tuning.phases, "decode");
        drop(team);
        crate::model::report_decode_phases(self.config.tuning.phases);
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.;
        let margin64 = generation.mean_margin64();
        let low_margin_digits = generation.recorded_low_margin_digits();
        let prepared = &page.retained.0;
        let result = self.finish_result(Page {
            tokens: generation.tokens,
            reason: generation.reason,
            width: prepared.width,
            height: prepared.height,
            crop: prepared.crop,
            pruned_patches: prepared.pruned_patches,
            input_tokens: page.input_tokens,
            teacher_forced: !teacher_tokens.is_empty(),
            budget_clamped: page.budget_clamped,
            low_margin_digits,
            timings: Timings {
                image_decode_ms: 0.,
                preprocessing_ms: page.prep_ms,
                image_projection_ms: Some(page.image_projection_ms),
                transformer_prefill_ms: Some(page.transformer_prefill_ms),
                prefill_ms: page.prefill_ms,
                decode_ms,
                total_ms: page.prep_ms + page.started.elapsed().as_secs_f64() * 1000.,
                time_to_first_token_ms: page.prep_ms + page.prefill_ms,
            },
        })?;
        Ok((result, margin64))
    }

    /// Runs exported canonical patches/tokens, bypassing image decode/resize so the
    /// reference comparison can isolate model execution from image preparation.
    pub fn trace_reference(
        &self,
        fixture_path: impl AsRef<Path>,
        max_new_tokens: usize,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        use safetensors::{Dtype, SafeTensors};
        let bytes = std::fs::read(fixture_path)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let tokens_tensor = tensors.tensor("tokens")?;
        let read_ids = |name: &str| -> Result<Vec<u32>> {
            let tensor = tensors.tensor(name)?;
            match tensor.dtype() {
                Dtype::I64 => tensor
                    .data()
                    .chunks_exact(8)
                    .map(|x| u32::try_from(i64::from_le_bytes(x.try_into().unwrap())).context("invalid token id"))
                    .collect(),
                Dtype::U32 => Ok(tensor
                    .data()
                    .chunks_exact(4)
                    .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                    .collect()),
                dtype => anyhow::bail!("unsupported {name} dtype {dtype:?}"),
            }
        };
        ensure!(tokens_tensor.shape().len() <= 2, "invalid token tensor");
        let tokens = read_ids("tokens")?;
        let patches = tensors.tensor("patches")?;
        ensure!(patches.dtype() == Dtype::F32, "expected F32 patches");
        let patches = patches
            .data()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect::<Vec<_>>();
        let positions_tensor = tensors.tensor("pos_hw")?;
        ensure!(positions_tensor.dtype() == Dtype::F32, "expected F32 positions");
        let all_positions = positions_tensor
            .data()
            .chunks_exact(8)
            .map(|x| {
                [
                    f32::from_le_bytes(x[..4].try_into().unwrap()),
                    f32::from_le_bytes(x[4..].try_into().unwrap()),
                ]
            })
            .collect::<Vec<_>>();
        ensure!(all_positions.len() == tokens.len(), "position/token count mismatch");
        let positions_hw = tokens
            .iter()
            .zip(all_positions)
            .filter_map(|(&token, pos)| (token == self.model.config.img_id).then_some(pos))
            .collect();
        let teacher_tokens = if tensors.names().contains(&"teacher_tokens") {
            read_ids("teacher_tokens")?
        } else {
            Vec::new()
        };
        ensure!(
            teacher_tokens.is_empty() || max_new_tokens <= teacher_tokens.len(),
            "same-prefix trace requested {max_new_tokens} outputs, but fixture has only {} teacher tokens",
            teacher_tokens.len()
        );
        let prepared = PreparedImage {
            width: 0,
            height: 0,
            patches,
            positions_hw,
            crop: None,
            pruned_patches: None,
        };
        let (computed_temporal, computed_spatial) = positions(&tokens, &prepared.positions_hw, &self.model.config)?;
        let reference_temporal = read_ids("pos_t")?;
        ensure!(
            computed_temporal.iter().map(|&x| x as u32).eq(reference_temporal),
            "temporal position parity failure"
        );
        let reference_spatial = tensors.tensor("pos_hw")?;
        ensure!(
            reference_spatial.shape() == [tokens.len(), 2],
            "expected [S,2] spatial coordinates"
        );
        for (actual, raw) in computed_spatial
            .iter()
            .flatten()
            .zip(reference_spatial.data().chunks_exact(4))
        {
            let expected = f32::from_le_bytes(raw.try_into().unwrap());
            ensure!(
                actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
                "canonical spatial position mismatch"
            );
        }
        let options = GenerationOptions {
            max_new_tokens,
            ..Default::default()
        };
        self.run_prepared_scoped(prepared, tokens, &options, 0., trace, &teacher_tokens)
    }
}

/// What a page is prefilled for (`Runner::prefill`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Decoder {
    /// Its own decode (`Runner::decode_prefilled`), drafting when the runner
    /// speculates.
    Page,
    /// A row of continuous batching: the joint step's workspace, no drafts.
    Row,
}

/// A page after `Runner::prefill`, ready for `Runner::decode_prefilled` (or
/// for its row).
struct Prefilled {
    session: Session,
    hidden: Vec<f32>,
    /// The first generated token (the model's choice, or the teacher's).
    next_token: u32,
    /// Optional `L_top1 - L_top2` margin of `next_token` when probing routed steps.
    next_margin: Option<f32>,
    /// The output budget after fitting it to the context.
    max_new_tokens: usize,
    budget_clamped: bool,
    /// Whether the 128-token early periodic repetition window is active.
    pub(super) early_routed_stop: bool,
    screen: bool,
    simd: crate::kernels::Simd,
    input_tokens: usize,
    /// The page's patches and positions: released already under the
    /// profile's memory hygiene; the reference profile keeps them until the
    /// page is done.
    retained: (PreparedImage, Vec<usize>, Vec<[f32; 2]>),
    /// When the prefill started (`Timings::total_ms` counts from here).
    started: Instant,
    prep_ms: f64,
    image_projection_ms: f64,
    transformer_prefill_ms: f64,
    prefill_ms: f64,
}

/// Shared predicate enabling the 128-token early periodic repetition stop
/// uniformly across single-page, pipelined, cohort, and batched execution.
pub(super) fn uses_early_routed_stop(options: &GenerationOptions, has_capped_fallback: bool) -> bool {
    options.route_policy == RoutePolicy::Adaptive && has_capped_fallback
}

/// Whether recognized output ends with an unclosed HTML or LaTeX table block
/// (`<table>`, `<tbody>`, `\begin{tabular}`, or `\begin{array}`).
pub(super) fn has_broken_structure(text: &str) -> bool {
    const PAIRS: [(&str, &str); 4] = [
        ("<table", "</table>"),
        ("<tbody", "</tbody>"),
        ("\\begin{tabular}", "\\end{tabular}"),
        ("\\begin{array}", "\\end{array}"),
    ];
    PAIRS
        .iter()
        .any(|&(open, close)| text.contains(open) && text.matches(open).count() > text.matches(close).count())
}

/// Prepare `first` with bezel-aware adaptive cropping whenever `options` runs
/// under [`RoutePolicy::Adaptive`] or [`BlankPatchPrune::ScanSafe`], falling
/// back to standard [`prepare_first_cropped_pruned`] otherwise.
pub(super) fn prepare_first_for_options(first: &RgbImage, options: &GenerationOptions) -> Result<PreparedImage> {
    if options.route_policy == RoutePolicy::Adaptive || options.prune_patches == Some(BlankPatchPrune::ScanSafe) {
        prepare_first_cropped_pruned_adaptive(first, options.crop_margins, options.prune_patches)
    } else {
        prepare_first_cropped_pruned(first, options.crop_margins, options.prune_patches)
    }
}

/// Count non-whitespace Unicode scalar values in `text`.
pub(super) fn count_non_ws_chars(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace()).count()
}

/// Whether `text` ended at `Eos` strictly below the optical lower bound
/// [`Route::expected_min_chars`] for a dense multi-line page.
pub(super) fn has_premature_eos(route: &Route, text: &str) -> bool {
    route
        .expected_min_chars
        .is_some_and(|min_c| count_non_ws_chars(text) < min_c)
}

/// Shared predicate deciding whether a routed, cropped, or pruned attempt
/// triggers a dense `router::CAP` safety-net rerun.
pub(super) fn needs_safety_net_rerun(
    route: &Route,
    options: &GenerationOptions,
    was_cropped: bool,
    reason: FinishReason,
    text: &str,
) -> bool {
    if matches!(
        reason,
        FinishReason::Repetition | FinishReason::Length | FinishReason::LowConfidence
    ) {
        return router::needs_rerun(route, reason)
            || options.prune_patches.is_some()
            || (options.route_policy == RoutePolicy::Adaptive && was_cropped);
    }
    options.route_policy == RoutePolicy::Adaptive
        && reason == FinishReason::Eos
        && (route.max_dimension < router::CAP
            || route.prune_patches.is_some()
            || options.prune_patches.is_some()
            || was_cropped)
        && (has_broken_structure(text) || has_premature_eos(route, text))
}

/// Runs compared with a reference of the whole page (tensor traces, teacher
/// scoring) refuse margin cropping and blank-patch pruning, which change the
/// model input.
fn require_uncropped(options: &GenerationOptions, run: &str) -> Result<()> {
    ensure!(
        options.crop_margins.is_none(),
        "{run} compares with the uncropped page; margin cropping (crop_margins, --crop-margins) changes the model input"
    );
    ensure!(
        options.prune_patches.is_none(),
        "{run} compares with the unpruned page; blank-patch pruning (prune_patches, --prune-patches) changes the model input"
    );
    Ok(())
}

fn validate_prepared_bounds(prepared: &PreparedImage, options: &GenerationOptions) -> Result<()> {
    ensure!(
        prepared.width <= options.max_dimension as usize && prepared.height <= options.max_dimension as usize,
        "minimum-area alignment conflicts with requested bounds: prepared {}x{} exceeds max_dimension={}; explicitly increase max_dimension",
        prepared.width,
        prepared.height,
        options.max_dimension
    );
    Ok(())
}

fn argmax(logits: &[f32]) -> Result<u32> {
    ensure!(!logits.is_empty(), "nonfinite or empty logits");
    let mut best = 0;
    let mut finite = logits[0].is_finite();
    // Match torch.argmax's first-index tie break. One pass also checks
    // finiteness; any nonfinite value rejects the step exactly as before.
    for i in 1..logits.len() {
        finite &= logits[i].is_finite();
        if logits[i] > logits[best] {
            best = i;
        }
    }
    ensure!(finite, "nonfinite or empty logits");
    Ok(best as u32)
}

/// Greedy token and exact `L_top1 - L_top2` margin over full FP32 `logits`.
fn argmax_and_margin(logits: &[f32]) -> Result<(u32, f32)> {
    ensure!(!logits.is_empty(), "nonfinite or empty logits");
    let mut best = 0_usize;
    let mut best_val = logits[0];
    let mut second_val = f32::NEG_INFINITY;
    let mut finite = best_val.is_finite();
    for (i, &val) in logits.iter().enumerate().skip(1) {
        finite &= val.is_finite();
        if val > best_val {
            second_val = best_val;
            best = i;
            best_val = val;
        } else if val > second_val {
            second_val = val;
        }
    }
    ensure!(finite, "nonfinite or empty logits");
    let margin = if logits.len() > 1 {
        (best_val - second_val).max(0.0)
    } else {
        0.0
    };
    Ok((best as u32, margin))
}

/// Greedy token for `row`: the screened head's exact choice, or the argmax of
/// that row's full FP32 logits.
fn select(next: &Next<'_>, row: usize, vocab: usize) -> Result<u32> {
    match next {
        Next::Tokens(tokens) | Next::ProbedTokens { tokens, .. } => Ok(tokens[row]),
        Next::Logits(logits) => argmax(&logits[row * vocab..(row + 1) * vocab]),
    }
}

/// Greedy token and optional `L_top1 - L_top2` margin for `row`.
fn select_with_margin(next: &Next<'_>, row: usize, vocab: usize, need_margin: bool) -> Result<(u32, Option<f32>)> {
    match next {
        Next::Tokens(tokens) => Ok((tokens[row], None)),
        Next::ProbedTokens { tokens, margins } => {
            let m = margins[row];
            Ok((tokens[row], (need_margin && m.is_finite()).then_some(m)))
        }
        Next::Logits(logits) => {
            let slice = &logits[row * vocab..(row + 1) * vocab];
            if need_margin {
                let (token, margin) = argmax_and_margin(slice)?;
                Ok((token, Some(margin)))
            } else {
                Ok((argmax(slice)?, None))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocess::prepare_rgb;
    #[test]
    fn argmax_handles_ties_and_rejects_nan() {
        assert_eq!(argmax(&[2., 3., 3.]).unwrap(), 1);
        assert!(argmax(&[f32::NAN]).is_err());
    }

    #[test]
    fn minimum_area_alignment_cannot_exceed_runtime_image_bound() {
        let options = GenerationOptions {
            min_dimension: 16,
            max_dimension: 32,
            max_new_tokens: 1,
            fit_budget: false,
            route: false,
            route_policy: RoutePolicy::Standard,
            crop_margins: None,
            prune_patches: None,
        };
        options.validate().unwrap();
        let prepared = prepare_rgb(&RgbImage::new(33, 49), 16, 32).unwrap();
        assert!(prepared.width > 32 || prepared.height > 32);
        let error = validate_prepared_bounds(&prepared, &options).unwrap_err().to_string();
        assert!(error.contains("minimum-area alignment conflicts"));
        assert!(error.contains("max_dimension=32"));
        assert!(
            validate_prepared_bounds(
                &prepared,
                &GenerationOptions {
                    max_dimension: 128,
                    ..options
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn results_report_a_crop_only_when_one_was_applied() {
        let record = serde_json::json!({
            "text": "", "token_ids": [11], "finish_reason": "eos", "width": 544, "height": 544,
            "input_tokens": 1173, "output_tokens": 1, "precision": "fp32", "backend": "avx2",
            "teacher_forced": false, "timings": {"image_decode_ms": 0.0, "preprocessing_ms": 0.0,
            "prefill_ms": 0.0, "decode_ms": 0.0, "total_ms": 0.0, "time_to_first_token_ms": 0.0}
        });
        // Records written before the field existed, and uncropped pages, carry no crop.
        let mut result: OcrResult = serde_json::from_value(record).unwrap();
        assert_eq!(result.crop, None);
        assert!(serde_json::to_value(&result).unwrap().get("crop").is_none());
        result.crop = Some(Crop {
            x: 126,
            y: 176,
            width: 548,
            height: 548,
            first_width: 800,
            first_height: 1000,
        });
        let value = serde_json::to_value(&result).unwrap();
        assert_eq!(
            value["crop"],
            serde_json::json!({"x": 126, "y": 176, "width": 548, "height": 548, "first_width": 800, "first_height": 1000})
        );
        assert_eq!(serde_json::from_value::<OcrResult>(value).unwrap().crop, result.crop);
    }

    #[test]
    fn traces_and_teacher_scoring_refuse_the_margin_crop() {
        require_uncropped(&GenerationOptions::default(), "a tensor trace").unwrap();
        let cropped = GenerationOptions {
            crop_margins: Some(24),
            ..GenerationOptions::default()
        };
        let error = require_uncropped(&cropped, "teacher scoring").unwrap_err().to_string();
        assert!(
            error.starts_with("teacher scoring compares with the uncropped page"),
            "{error}"
        );
        assert!(error.contains("--crop-margins"), "{error}");
        let pruned = GenerationOptions {
            prune_patches: Some(crate::preprocess::BlankPatchPrune::Safe),
            ..GenerationOptions::default()
        };
        let prune_err = require_uncropped(&pruned, "a tensor trace").unwrap_err().to_string();
        assert!(prune_err.contains("--prune-patches"), "{prune_err}");
    }

    #[test]
    fn has_broken_structure_detects_unclosed_html_and_latex_tables() {
        assert!(!has_broken_structure("plain text without tables"));
        assert!(!has_broken_structure(
            "<table><tbody><tr><td>1</td></tr></tbody></table>"
        ));
        assert!(!has_broken_structure(
            "<table><tr><td><table><tr><td>nested</td></tr></table></td></tr></table>"
        ));
        assert!(!has_broken_structure("\\begin{tabular}{ll}a & b\\end{tabular}"));
        assert!(!has_broken_structure("\\begin{array}{cc}1 & 2\\end{array}"));

        assert!(has_broken_structure("<table><tr><td>truncated"));
        assert!(has_broken_structure("<table class=\"t\"><tbody><tr><td>1"));
        assert!(has_broken_structure("<table><tbody><tr><td>1</td></tr></table>"));
        assert!(has_broken_structure(
            "<table><tr><td><table><tr><td>1</td></tr></table>"
        ));
        assert!(has_broken_structure("\\begin{tabular}{ll}a & b"));
        assert!(has_broken_structure("\\begin{array}{cc}1 & 2"));
    }

    #[test]
    fn needs_safety_net_rerun_checks_adaptive_structural_eos() {
        let make_route = |max_dimension: u32, prune_patches: Option<crate::preprocess::BlankPatchPrune>| Route {
            max_dimension,
            score_768: 0.0,
            score_1024: 0.0,
            line_height_px: 12.0,
            statistics_ms: 0.0,
            prune_patches,
            safety_net: None,
            margin64: None,
            expected_min_chars: None,
            multicol_tile: false,
        };
        let adaptive = GenerationOptions {
            route: true,
            route_policy: RoutePolicy::Adaptive,
            ..GenerationOptions::default()
        };
        let standard = GenerationOptions {
            route: true,
            route_policy: RoutePolicy::Standard,
            ..GenerationOptions::default()
        };

        let r1024_safe = make_route(1024, Some(crate::preprocess::BlankPatchPrune::Safe));
        let r1280_safe = make_route(1280, Some(crate::preprocess::BlankPatchPrune::Safe));
        let r1536_safe = make_route(router::CAP, Some(crate::preprocess::BlankPatchPrune::Safe));
        let r1536_dense = make_route(router::CAP, None);

        let broken = "<table><tbody><tr><td>cut off";
        let closed = "<table><tbody><tr><td>ok</td></tr></tbody></table>";

        // Adaptive + Eos + eligible fallback + broken table triggers rerun.
        assert!(needs_safety_net_rerun(
            &r1024_safe,
            &adaptive,
            false,
            FinishReason::Eos,
            broken
        ));
        assert!(needs_safety_net_rerun(
            &r1280_safe,
            &adaptive,
            false,
            FinishReason::Eos,
            "\\begin{tabular}{ll}a & b"
        ));
        assert!(needs_safety_net_rerun(
            &r1536_safe,
            &adaptive,
            false,
            FinishReason::Eos,
            "\\begin{array}{cc}1"
        ));
        assert!(needs_safety_net_rerun(
            &r1536_dense,
            &adaptive,
            true,
            FinishReason::Eos,
            broken
        ));

        // Closed tables or already dense uncropped CAP do not rerun on Eos.
        assert!(!needs_safety_net_rerun(
            &r1024_safe,
            &adaptive,
            false,
            FinishReason::Eos,
            closed
        ));
        assert!(!needs_safety_net_rerun(
            &r1536_dense,
            &adaptive,
            false,
            FinishReason::Eos,
            broken
        ));

        // Standard route policy must never trigger structural Eos reruns.
        assert!(!needs_safety_net_rerun(
            &r1024_safe,
            &standard,
            false,
            FinishReason::Eos,
            broken
        ));
        assert!(!needs_safety_net_rerun(
            &make_route(768, None),
            &standard,
            true,
            FinishReason::Eos,
            broken
        ));

        // Existing Repetition / Length / LowConfidence behavior stays unchanged.
        assert!(needs_safety_net_rerun(
            &r1024_safe,
            &standard,
            false,
            FinishReason::Repetition,
            closed
        ));
        assert!(needs_safety_net_rerun(
            &r1280_safe,
            &adaptive,
            false,
            FinishReason::LowConfidence,
            closed
        ));
        assert!(!needs_safety_net_rerun(
            &r1536_dense,
            &adaptive,
            false,
            FinishReason::Length,
            closed
        ));

        // Optical premature-EOS coverage guard triggers adaptive safety net when
        // non-whitespace character count falls below `expected_min_chars`.
        let mut dense_newspaper = r1280_safe;
        dense_newspaper.expected_min_chars = Some(4000);
        dense_newspaper.multicol_tile = true;
        assert!(needs_safety_net_rerun(
            &dense_newspaper,
            &adaptive,
            false,
            FinishReason::Eos,
            "Only column one read before early EOS."
        ));
        let full_cols = "a".repeat(4200);
        assert!(!needs_safety_net_rerun(
            &dense_newspaper,
            &adaptive,
            false,
            FinishReason::Eos,
            &full_cols
        ));
    }
}

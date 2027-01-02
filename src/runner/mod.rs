//! Page recognition, decoding, and result reporting for a loaded model.
use crate::{
    config::{GenerationOptions, HeadMode, RunnerConfig, WeightLayout},
    model::{Model, Next, Session, image_range, positions},
    preprocess::{Crop, PreparedImage, prepare_file_timed, prepare_resized_rgb_pruned},
    tokenizer::OcrTokenizer,
    trace::Trace,
};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use std::{path::Path, sync::Arc, time::Instant};

mod batch;
mod cohort;
/// Rereading fast-mode pages that looped in near-exact mode (`run --escalate`).
pub mod escalate;
mod generate;
mod pipeline;
mod progress;
mod result;
mod routed;
mod single;
mod speculate;
mod stream;
#[cfg(test)]
mod tests;
mod verification;

use generate::{DecodeLoop, Page};
pub use pipeline::{AdaptivePipeline, Pipeline};
pub use progress::Progress;
pub use result::{FinishReason, OcrResult, Timings};
pub(crate) use routed::count_non_ws_chars;
#[cfg(test)]
use routed::needs_safety_net_rerun;
use routed::{
    RoutedStop, has_broken_structure, needs_safety_net_rerun_with_unified, prepare_first_for_options,
    safety_net_rerun_options,
};
pub use std::ops::ControlFlow;

pub use crate::config::DecodeThreads;

/// Runs OCR with a loaded model, tokenizer, and configured execution teams.
pub struct Runner {
    /// Loaded immutable model weights.
    model: Arc<Model>,
    /// Prompt builder and token decoder.
    tokenizer: OcrTokenizer,
    /// Compute Rayon thread pool used for prefill and routing.
    pool: rayon::ThreadPool,
    /// Validated runner configuration.
    config: RunnerConfig,
    /// What this runner will do, for reports (`Runner::resolved`).
    resolved: crate::auto::Resolved,
    /// Active greedy head evaluation mode.
    head: HeadMode,
    /// Stop for degenerate repetition loops (`crate::repetition`).
    repetition_stop: bool,
    /// Spin-waiting workers for decode steps (prefill keeps using `pool`),
    /// with a fixed or automatically tuned participant count.
    decode: Decode,
    /// Speculative decoding (`RunnerConfig::speculation`): at most this many
    /// drafted tokens per step and the minimum n-gram match; `None` is off.
    speculation: Option<(usize, usize)>,
    /// Drafts from earlier pages of the current `recognize_files` call
    /// (`RunnerConfig::document_drafts`).
    document: Option<std::sync::Mutex<crate::draft::DocumentHistory>>,
    /// The trained draft head, when the drafter uses one.
    draft_head: Option<Arc<crate::draft_head::DraftHead>>,
    /// Bounded cross-page profile bank for the online speculation controller.
    spec_profiles: crate::spec_controller::ProfileBank,
    /// Where accepted tokens are reported (`Runner::set_progress`).
    progress: Option<Arc<Progress>>,
    /// Optional unified-pack learned `(ResRouterMLP + PatchRanker)` routing hook
    /// `(extras, tau, min_cap)` used by batched/pipelined page preparation.
    unified_routing: Option<(Arc<crate::model::UnifiedExtras>, f32, u32)>,
}

/// Decode worker-team ownership policy.
enum Decode {
    /// Single fixed-size spin team.
    Fixed(crate::team::Team),
    /// One spin pool sized for the largest candidate of [`crate::tune::Tuner`].
    Auto(Box<AutoThreads>),
}

/// Shared decode spin pool and active step-time [`crate::tune::Tuner`].
struct AutoThreads {
    /// Workers shared by every team size the tuner can hand out.
    team: crate::team::Team,
    /// Mutex-guarded online decode-thread tuner.
    tuner: std::sync::Mutex<crate::tune::Tuner>,
}

/// Build one decode spin pool for all auto-tuning candidates.
fn auto_threads(host: &crate::auto::HostInfo, pool_threads: usize, speculating: bool) -> std::io::Result<AutoThreads> {
    let (sizes, start) = crate::tune::auto_candidates(host, pool_threads, speculating);
    let reserve = crate::tune::pipeline_reserve(&sizes, pool_threads);
    let team = crate::team::Team::new(*sizes.last().expect("at least one decode team candidate"))?;
    let tuner = crate::tune::Tuner::new(sizes, start).with_reserve(reserve);
    Ok(AutoThreads {
        team,
        tuner: std::sync::Mutex::new(tuner),
    })
}

/// The decode team for the coming step: the fixed team, or the candidate the
/// automatic tuner wants measured or has chosen.
struct DecodeTeam<'a> {
    /// Owning runner holding the decode team.
    runner: &'a Runner,
    /// The tuner's index of the candidate in use.
    index: usize,
    /// Its size; candidates are inserted below it ([`crate::tune::Tuner::limit`]).
    size: usize,
    /// Explicit team-size override used after the pipeline prefill queue drains
    /// to reclaim all remaining cores for tail decode steps.
    override_size: Option<usize>,
    /// Active spin-team guard while entered.
    entered: Option<crate::team::Entered<'a>>,
}
impl<'a> DecodeTeam<'a> {
    /// Enter the fixed or tuner-selected spin team, or enter an explicit `override_size`.
    fn new(runner: &'a Runner, override_size: Option<usize>) -> Self {
        let mut team = Self {
            runner,
            index: usize::MAX,
            size: 0,
            override_size,
            entered: None,
        };
        team.select();
        team
    }
    /// Enter the team for the next step (a no-op unless the tuner switches).
    fn select(&mut self) {
        let (index, team, size) = match (&self.runner.decode, self.override_size) {
            (Decode::Auto(auto), Some(size)) => (0, &auto.team, size),
            (Decode::Auto(auto), None) => {
                let tuner = auto.tuner.lock().unwrap();
                let index = tuner.current();
                (index, &auto.team, tuner.size(index))
            }
            (Decode::Fixed(team), _) => (0, team, team.size()),
        };
        self.index = index;
        if size != self.size {
            self.entered = None;
            self.entered = team.enter(size);
            self.size = size;
        }
    }
    /// Whether this guard currently holds the spin team lock.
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

impl SharedDraftHead {
    /// Wrap an already-loaded [`crate::draft_head::DraftHead`] for sharing across runners.
    pub(crate) fn from_arc(head: Arc<crate::draft_head::DraftHead>) -> Self {
        Self(head)
    }
}

/// Prior-rung transcript borrowed to seed lossless speculative verification on
/// escalated or safety-net rereads.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct PriorTranscript<'a> {
    /// Prior attempt's generated token IDs.
    pub token_ids: &'a [u32],
    /// Trim trailing repeated cycles when the prior attempt hit
    /// [`FinishReason::Repetition`].
    pub trim_repetition: bool,
}

impl<'a> PriorTranscript<'a> {
    /// Borrow `result`'s tokens, trimming any repeated tail cycle when it ended
    /// on [`FinishReason::Repetition`].
    pub fn from_result(result: &'a OcrResult) -> Self {
        Self {
            token_ids: &result.token_ids,
            trim_repetition: result.finish_reason == FinishReason::Repetition,
        }
    }
}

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

    /// Validate `config` against `model`, construct Rayon and spin teams, and load the tokenizer.
    fn new_inner(
        model: Arc<Model>,
        model_dir: &Path,
        mut config: RunnerConfig,
        shared_draft_head: Option<Arc<crate::draft_head::DraftHead>>,
    ) -> Result<Self> {
        config.tuning.apply_qat_overlay(model.qat_overlay, model.profile().kv)?;
        config.validate()?;
        config.check_layouts(model.profile(), model.config.n_layers)?;
        if model.profile() != crate::quant::Profile::REFERENCE {
            ensure!(
                config.batch_size <= crate::head_screen::MAX_ROWS,
                "quantized profiles support 1..={} active rows",
                crate::head_screen::MAX_ROWS
            );
        }
        // The pool's size is resolved here, not left to Rayon, so that the
        // preflight and the plan, which read the same number, name this pool.
        let host = crate::auto::HostInfo::detect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(host.pool_threads(config.threads))
            .build()?;
        let tokenizer = OcrTokenizer::load(model_dir)?;
        if config.weight_layout == WeightLayout::PhasePacked {
            model.prepare_phase_packed();
        }
        let pool_threads = pool.current_num_threads();
        let resolved = crate::auto::Resolved::new(host, &config, &model.facts(), model_dir);
        let speculation = config
            .speculation
            .map(|s| (s.max_draft.min(crate::draft_head::MAX_TREE - 1), s.min_match.max(1)));
        let decode = match config.decode_threads {
            DecodeThreads::Auto => Decode::Auto(Box::new(auto_threads(host, pool_threads, speculation.is_some())?)),
            DecodeThreads::Fixed(threads) => {
                let counts = DecodeThreads::counts(pool_threads);
                ensure!(
                    counts.contains(&threads),
                    "decode threads must be {counts:?}, the runner's threads"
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
            spec_profiles: crate::spec_controller::ProfileBank::default(),
            config,
            resolved,
            progress: None,
            unified_routing: None,
        };
        runner.set_head_mode(head)?;
        crate::model::report_memory(runner.config.tuning.phases, "load");
        Ok(runner)
    }
    /// Whether generation stops on repetition loops (`RunnerConfig::repetition_stop`).
    pub fn repetition_stop(&self) -> bool {
        self.repetition_stop
    }
    /// Active shipped inference [`crate::auto::Mode`], or `None` for a research profile.
    pub(super) fn mode(&self) -> Option<crate::auto::Mode> {
        self.resolved.mode
    }
    /// Whether full-page digit-margin probing is active (`Mode::W4` with
    /// `Tuning::strict_digits > 0`).
    pub(super) fn probes_digits(&self) -> bool {
        self.mode() == Some(crate::auto::Mode::W4) && self.config.tuning.strict_digits.is_some_and(|n| n > 0)
    }
    /// Saturation cap on low-margin digit probes when [`Self::probes_digits`]
    /// is active (`None` when disabled).
    pub(super) fn digit_probe_cap(&self) -> Option<u32> {
        self.probes_digits()
            .then(|| self.config.tuning.strict_digits.unwrap_or(0).saturating_add(4).max(16))
    }
    /// Build a cursor-aligned transcript drafter for `prior` when speculation
    /// is enabled and every token ID falls within this model's vocabulary.
    pub(super) fn build_transcript_drafter(
        &self,
        prior: Option<PriorTranscript<'_>>,
    ) -> Option<crate::transcript_draft::TranscriptDrafter> {
        let prior = prior?;
        if self.speculation.is_none_or(|(max_draft, _)| max_draft == 0)
            || prior.token_ids.is_empty()
            || prior
                .token_ids
                .iter()
                .any(|&t| (t as usize) >= self.model.config.vocab_size)
        {
            return None;
        }
        let stops = self.tokenizer.stop_ids();
        let mut end = prior.token_ids.len();
        while end > 0 && stops.contains(&prior.token_ids[end - 1]) {
            end -= 1;
        }
        let drafter = crate::transcript_draft::TranscriptDrafter::new(&prior.token_ids[..end], prior.trim_repetition);
        (!drafter.is_empty()).then_some(drafter)
    }
    /// Acquire cross-page n-gram document history when `document_drafts` is enabled.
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
    /// Enable unified-pack learned `(ResRouterMLP + Pre-Block-0 PatchRanker)`
    /// routing for single-page, batched, and pipelined runs (`recognize*`).
    /// Pages stay uncropped (native 2D Golden-RoPE) and fall back to dense
    /// `1536` through `safety_net` on repetition, length, or broken-table stops.
    pub fn set_unified_routing(&mut self, extras: Arc<crate::model::UnifiedExtras>, tau: f32, min_cap: u32) {
        self.unified_routing = Some((extras, tau, min_cap));
    }
    /// Whether unified-pack learned `(ResRouterMLP + PatchRanker)` routing is active.
    pub fn has_unified_routing(&self) -> bool {
        self.unified_routing.is_some()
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
        Ok(self
            .run_attempt(prepared, tokens, options, 0.0, RoutedStop::Off, trace, teacher)?
            .0)
    }

    /// Recognize a file using a unified pack's learned `ResRouterMLP` + Pre-Block-0
    /// `PatchRanker` (variable patch dropping), with an automatic `(1536, dense)`
    /// safety-net fallback if a routed attempt stops by repetition or length.
    pub fn recognize_file_unified(
        &self,
        path: impl AsRef<Path>,
        extras: &crate::model::UnifiedExtras,
        tau: f32,
        crop_pad: Option<u32>,
        options: &GenerationOptions,
    ) -> Result<(OcrResult, u32, f32)> {
        let start = Instant::now();
        let (source, decode_ms) = crate::preprocess::decode_file(path.as_ref())?;
        let first_1536 = source.first_resize(options.min_dimension.min(64), 1536)?;
        let (prepared, cap, param) = extras.prepare_routed_page(&first_1536, tau, crop_pad, 768)?;
        let dropped = prepared.pruned_patches.unwrap_or(0);
        let attempt_opts = GenerationOptions {
            max_dimension: cap,
            route: false,
            crop_margins: None,
            prune_patches: None,
            ..options.clone()
        };
        validate_prepared_bounds(&prepared, &attempt_opts)?;
        let tokens = self.tokenizer.prompt(prepared.positions_hw.len())?;
        let prep_ms = start.elapsed().as_secs_f64() * 1000. - decode_ms;
        let (mut res, _) = self.run_attempt(
            prepared,
            tokens,
            &attempt_opts,
            prep_ms,
            RoutedStop::Off,
            &mut crate::trace::NoTrace,
            &[],
        )?;
        let reduced = cap < 1536 || dropped > 0 || res.crop.is_some();
        if reduced
            && (matches!(res.finish_reason, FinishReason::Repetition | FinishReason::Length)
                || (res.finish_reason == FinishReason::Eos && has_broken_structure(&res.text)))
        {
            let dense_opts = options.dense_cap();
            let dense_prep = crate::preprocess::prepare_first(&first_1536)?;
            validate_prepared_bounds(&dense_prep, &dense_opts)?;
            let dense_toks = self.tokenizer.prompt(dense_prep.positions_hw.len())?;
            let dense_prep_ms = start.elapsed().as_secs_f64() * 1000. - decode_ms;
            let transcript = self.build_transcript_drafter(Some(PriorTranscript::from_result(&res)));
            let (mut fallback, _) = self.run_attempt_with_prior(
                dense_prep,
                dense_toks,
                &dense_opts,
                dense_prep_ms,
                RoutedStop::Off,
                transcript,
                &mut crate::trace::NoTrace,
                &[],
            )?;
            fallback.timings.image_decode_ms = decode_ms;
            fallback.timings.total_ms = start.elapsed().as_secs_f64() * 1000.;
            fallback.timings.time_to_first_token_ms += decode_ms;
            return Ok((fallback, 1536, 0.0));
        }
        res.timings.image_decode_ms = decode_ms;
        res.timings.total_ms = start.elapsed().as_secs_f64() * 1000.;
        res.timings.time_to_first_token_ms += decode_ms;
        Ok((res, cap, param))
    }

    /// Prepare and recognize a first-resized page. `pre_crop` records a crop
    /// that adaptive routing already applied to avoid cropping it twice.
    #[allow(clippy::too_many_arguments)]
    fn recognize_first_with_crop(
        &self,
        first: RgbImage,
        pre_crop: Option<Crop>,
        decode_ms: f64,
        options: &GenerationOptions,
        early_routed_stop: RoutedStop,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<(OcrResult, Option<f32>)> {
        self.recognize_first_with_crop_and_prior(
            first,
            pre_crop,
            decode_ms,
            options,
            early_routed_stop,
            None,
            trace,
            start,
        )
    }

    /// [`Self::recognize_first_with_crop`] seeded with an optional prior-rung transcript drafter.
    #[allow(clippy::too_many_arguments)]
    fn recognize_first_with_crop_and_prior(
        &self,
        first: RgbImage,
        pre_crop: Option<Crop>,
        decode_ms: f64,
        options: &GenerationOptions,
        early_routed_stop: RoutedStop,
        transcript: Option<crate::transcript_draft::TranscriptDrafter>,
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
        let (mut result, margin64) = self.run_attempt_with_prior(
            prepared,
            tokens,
            options,
            prep_ms,
            early_routed_stop,
            transcript,
            trace,
            &[],
        )?;
        result.timings.image_decode_ms = decode_ms;
        result.timings.total_ms = start.elapsed().as_secs_f64() * 1000.;
        result.timings.time_to_first_token_ms += decode_ms;
        Ok((result, margin64))
    }

    /// Prefill and decode `prepared` on `self.pool` with an explicit
    /// `early_routed_stop` loop-window choice.
    #[allow(clippy::too_many_arguments)]
    fn run_attempt(
        &self,
        prepared: PreparedImage,
        tokens: Vec<u32>,
        options: &GenerationOptions,
        prep_ms: f64,
        early_routed_stop: RoutedStop,
        trace: &mut dyn Trace,
        teacher_tokens: &[u32],
    ) -> Result<(OcrResult, Option<f32>)> {
        self.run_attempt_with_prior(
            prepared,
            tokens,
            options,
            prep_ms,
            early_routed_stop,
            None,
            trace,
            teacher_tokens,
        )
    }

    /// [`Self::run_attempt`] seeded with an optional prior-rung transcript drafter.
    #[allow(clippy::too_many_arguments)]
    fn run_attempt_with_prior(
        &self,
        prepared: PreparedImage,
        tokens: Vec<u32>,
        options: &GenerationOptions,
        prep_ms: f64,
        early_routed_stop: RoutedStop,
        transcript: Option<crate::transcript_draft::TranscriptDrafter>,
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
            self.decode_prefilled(prefilled, trace, teacher_tokens, transcript, false)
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
        early_routed_stop: RoutedStop,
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
            crate::warning!(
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
        let probe_first = early_routed_stop != RoutedStop::Off || probe_digits;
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
        transcript: Option<crate::transcript_draft::TranscriptDrafter>,
        prefill_overlapping: bool,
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
        let mut generation = self.generation(page.max_new_tokens, stop_loops);
        generation.set_early_routed_stop(early_routed_stop);
        generation.set_low_confidence_floor(self.config.tuning.routed_margin_floor.unwrap_or(0.0));
        generation.set_probe_digits_limit(digit_cap);
        let speculate = self.speculation.filter(|&(max_draft, _)| {
            max_draft > 0 && teacher_tokens.is_empty() && !trace.enabled() && session.is_split()
        });
        if speculate.is_some() {
            crate::quant::kv::reserve_verify_parts();
        }
        let mut team = DecodeTeam::new(self, None);
        trace.decode_start();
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
            Some((max_draft, min_match)) => self.decode_speculative(
                &mut decode,
                max_draft,
                min_match,
                transcript,
                page.input_tokens,
                prefill_overlapping,
            )?,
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
        Ok(self
            .run_attempt(prepared, tokens, &options, 0., RoutedStop::Off, trace, &teacher_tokens)?
            .0)
    }
}

/// What a page is prefilled for (`Runner::prefill`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Decoder {
    /// Its own decode (`Runner::decode_prefilled`), drafting when the runner
    /// speculates.
    Page,
    /// A row of continuous batching: it decodes with the joint step's
    /// workspace, and the batch sets up its drafts (`batch/rows.rs`).
    Row,
}

/// A page after `Runner::prefill`, ready for `Runner::decode_prefilled` (or
/// for its row).
struct Prefilled {
    /// Active transformer KV session with sealed prefix.
    session: Session,
    /// Scratch hidden-state buffer reserved for decode.
    hidden: Vec<f32>,
    /// The first generated token (the model's choice, or the teacher's).
    next_token: u32,
    /// Optional `L_top1 - L_top2` margin of `next_token` when probing routed steps.
    next_margin: Option<f32>,
    /// The output budget after fitting it to the context.
    max_new_tokens: usize,
    /// True when `max_new_tokens` was clamped to fit `max_seq_len`.
    budget_clamped: bool,
    /// Confidence probing and early stops for the adaptive attempt.
    early_routed_stop: RoutedStop,
    /// True when decoding uses the exact INT8 screened vocabulary head.
    screen: bool,
    /// Resolved kernel SIMD dispatch policy.
    simd: crate::kernels::Simd,
    /// Prompt + image patch token count.
    input_tokens: usize,
    /// The page's patches and positions: released already under the
    /// profile's memory hygiene; the reference profile keeps them until the
    /// page is done.
    retained: (PreparedImage, Vec<usize>, Vec<[f32; 2]>),
    /// When the prefill started (`Timings::total_ms` counts from here).
    started: Instant,
    /// Preprocessing duration in milliseconds.
    prep_ms: f64,
    /// Image projector duration in milliseconds.
    image_projection_ms: f64,
    /// Transformer forward prefill duration in milliseconds.
    transformer_prefill_ms: f64,
    /// Total prefill duration in milliseconds.
    prefill_ms: f64,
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

/// Ensure `prepared` pixel dimensions do not exceed `options.max_dimension`.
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

/// Greedy argmax over `logits` with finiteness verification and first-index tie breaking.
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

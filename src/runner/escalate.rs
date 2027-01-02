//! Escalation (`falcon-ocr run --escalate`): a fast-mode page that the
//! repetition stop ended is read again by a near-exact model, whose result
//! replaces it with an `escalated_from` record of the fast attempt, as the
//! router's safety net records a routed attempt. This is remedy 1 of
//! `research/phase4-hillclimb/attempt3/RESULTS-V3.md` §7, with near-exact
//! in place of exact mode: fast mode's held-out failures on handwriting
//! were loops caused by the 8-bit weights, which the stop ends; rereading
//! only those pages gives them near-exact output (1 changed token in 24,262
//! against FP32) at near-exact cost.
//!
//! Only `FinishReason::Repetition` escalates for `Mode::Fast` (plus selective
//! `Mode::W4` low-margin digit and premature-EOS guards when configured). On
//! the 200 held-out pages, the loops that the 8-bit weights caused on pages
//! FP32 ends at EOS were ended by the stop (§6), and fast mode ran to the
//! length limit on 7 pages against FP32's 19 (§8), so rereading length stops
//! would pay near-exact cost for the most expensive pages with little to gain.
//! Near-exact pages never escalate to exact mode: near-exact produced FP32's
//! tokens on all 118 English gate pages and differs from FP32 at 1 of 24,262
//! anchor steps, so a near-exact loop is almost always an FP32 loop, and exact
//! mode would reread it at about twice the cost.
//!
//! Escalation only ever improves a finished page: when the near-exact model
//! cannot be loaded or the rerun fails, or when a rerun would degrade an `Eos`
//! attempt into `Repetition` or severe character loss, the page keeps the best
//! completed result.
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use super::{FinishReason, OcrResult, PriorTranscript, Runner};
use crate::{
    auto::{Mode, ModelRequest, WeightsPlan, model_files_dir, resolve_weights},
    config::GenerationOptions,
};

/// The primary attempt replaced by a reread (`OcrResult::escalated_from`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EscalatedAttempt {
    /// Mode that produced the replaced primary attempt.
    pub mode: Option<Mode>,
    /// Why the replaced primary attempt stopped.
    pub finish_reason: FinishReason,
    /// Output token count of the replaced primary attempt.
    pub output_tokens: usize,
    /// Wall-clock milliseconds spent on the replaced primary attempt.
    pub total_ms: f64,
    /// The fast attempt's weights, which the near-exact rerun's own
    /// `precision` and `plan` no longer name. `--resume` compares them, so a
    /// fast run with other weights warns on this page as on any other.
    /// Absent in records written before they were recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
    /// Source checkpoint SHA-256 of the replaced attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    /// Digest of the replaced attempt's packed tensor payload, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed_tensors_sha256: Option<String>,
    /// Quantization overlay SHA-256 of the replaced attempt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_sha256: Option<String>,
    /// The fast attempt's prefill kernels (its plan's `prefill`), which
    /// `--resume` compares too: the rerun's plan names near-exact's. Absent
    /// in records written before they were recorded, and for an attempt
    /// without a plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<crate::kernels::PrefillPlan>,
    /// Early confidence floor that applied to the primary attempt.
    #[serde(default)]
    pub routed_margin_floor: Option<f32>,
    /// Strict-digit reread threshold of the primary W4 attempt.
    #[serde(default)]
    pub strict_digits: Option<u32>,
    /// Whether Fast weights were available before a W4-to-NearExact reread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fast_available: Option<bool>,
}

/// Count non-whitespace characters across deduplicated lines and HTML table rows of `text`.
fn unique_non_ws_chars(text: &str) -> usize {
    let mut seen = std::collections::HashSet::new();
    text.split_inclusive("</tr>")
        .flat_map(str::lines)
        .map(str::trim)
        .filter(|segment| !segment.is_empty() && seen.insert(*segment))
        .map(super::count_non_ws_chars)
        .sum()
}

/// Whether `candidate` degrades an earlier [`FinishReason::Eos`] attempt by
/// hitting [`FinishReason::Repetition`] / [`FinishReason::LowConfidence`] or
/// losing `> 35%` of non-whitespace characters.
pub fn violates_eos_monotonicity(earlier: &OcrResult, candidate: &OcrResult) -> bool {
    if earlier.finish_reason != FinishReason::Eos {
        return false;
    }
    if matches!(
        candidate.finish_reason,
        FinishReason::Repetition | FinishReason::LowConfidence
    ) {
        return true;
    }
    let earlier_chars = super::count_non_ws_chars(&earlier.text);
    let candidate_chars = super::count_non_ws_chars(&candidate.text);
    earlier_chars > 0 && candidate_chars * 100 < earlier_chars * 65
}

/// Whether a `Mode::W4` page's Rung 1 (`Mode::Fast`) result still requires Rung 2
/// (`Mode::NearExact`): either `Fast` hit `Repetition`, or it stopped at `Eos`
/// with an unclosed HTML/LaTeX table or severe premature truncation relative to
/// the deduplicated `W4` attempt.
pub fn needs_rung2_after_fast(w4_attempt_text: &str, r1_res: &OcrResult) -> bool {
    if matches!(
        r1_res.finish_reason,
        FinishReason::Repetition | FinishReason::LowConfidence
    ) {
        return true;
    }
    if r1_res.finish_reason != FinishReason::Eos {
        return false;
    }
    if super::has_broken_structure(&r1_res.text) {
        return true;
    }
    let w4_unique_non_ws_chars = unique_non_ws_chars(w4_attempt_text);
    let r1_non_ws_chars = super::count_non_ws_chars(&r1_res.text);
    w4_unique_non_ws_chars >= 2000 && r1_non_ws_chars * 100 < w4_unique_non_ws_chars * 65
}

/// [`needs_rung2_after_fast`] extended with [`violates_eos_monotonicity`] and
/// the primary route's optical [`crate::router::Route::expected_min_chars`]
/// lower bound so Rung 1 (`Fast`) also promotes to Rung 2 (`NearExact`) if it
/// truncates below expected coverage or loses `> 35%` of an `Eos` primary.
pub fn needs_rung2_for_attempt(primary: &OcrResult, r1_res: &OcrResult) -> bool {
    if violates_eos_monotonicity(primary, r1_res) || needs_rung2_after_fast(&primary.text, r1_res) {
        return true;
    }
    r1_res.finish_reason == FinishReason::Eos
        && primary
            .route
            .as_ref()
            .and_then(|r| r.expected_min_chars)
            .is_some_and(|min_c| super::count_non_ws_chars(&r1_res.text) < min_c)
}

/// Resolve the final result after attempting Rung 2 (`NearExact`), enforcing
/// [`violates_eos_monotonicity`] against both `primary` and any intermediate
/// `fast_fallback` (`Mode::Fast`) attempt while accumulating total wall time.
pub fn resolve_rung2(
    mut primary: OcrResult,
    fast_fallback: Option<OcrResult>,
    near_outcome: std::result::Result<OcrResult, String>,
) -> OcrResult {
    let fast_ms = fast_fallback.as_ref().map_or(0.0, |r| r.timings.total_ms);
    match near_outcome {
        Ok(near_rerun) => {
            let near_ms = near_rerun.timings.total_ms;
            let fast_blocks_near = fast_fallback.as_ref().is_some_and(|fast| {
                if super::has_broken_structure(&fast.text) {
                    matches!(
                        near_rerun.finish_reason,
                        FinishReason::Repetition | FinishReason::LowConfidence
                    )
                } else {
                    violates_eos_monotonicity(fast, &near_rerun)
                }
            });
            let near_degrades = violates_eos_monotonicity(&primary, &near_rerun) || fast_blocks_near;
            if !near_degrades {
                let mut combined = escalated(primary, near_rerun);
                combined.timings.total_ms += fast_ms;
                return combined;
            }
            if let Some(fast_rerun) = fast_fallback
                && fast_rerun.finish_reason == FinishReason::Eos
                && !violates_eos_monotonicity(&primary, &fast_rerun)
            {
                let mut kept = escalated(primary, fast_rerun);
                kept.timings.total_ms += near_ms;
                return kept;
            }
            primary.timings.total_ms += fast_ms + near_ms;
            primary
        }
        Err(msg) => {
            if let Some(fast_rerun) = fast_fallback
                && !violates_eos_monotonicity(&primary, &fast_rerun)
            {
                let mut kept = escalated(primary, fast_rerun);
                kept.escalation_error = Some(msg);
                return kept;
            }
            primary.timings.total_ms += fast_ms;
            primary.escalation_error = Some(msg);
            primary
        }
    }
}

/// Whether `result` is reread in near-exact mode: a fast-mode or W4-mode page
/// that the repetition stop ended.
pub fn needs_escalation(result: &OcrResult) -> bool {
    matches!(result.mode, Some(Mode::Fast | Mode::W4)) && result.finish_reason == FinishReason::Repetition
}

/// Whether `result` is tabular or numeric-heavy output eligible for
/// selective `Mode::W4` digit-margin escalation.
fn is_tabular_output(result: &OcrResult) -> bool {
    if result.text.contains("<table") {
        return true;
    }
    if result.output_tokens < 96 {
        return false;
    }
    let text_digits = result.text.bytes().filter(u8::is_ascii_digit).count();
    let token_digits = result
        .token_ids
        .iter()
        .filter(|&&token| super::generate::is_digit_token(token))
        .count();
    text_digits.max(token_digits) >= 24
}

/// Whether `result` should be reread via escalation under `strict_digits`:
/// either it satisfies [`needs_escalation`] (repetition stop), or it is a
/// `Mode::W4` page ending at `FinishReason::Eos` with premature optical EOS
/// coverage, or tabular output whose probed `low_margin_digits` meets or
/// exceeds `strict_digits` (`> 0`), or (when `strict_digits >= 8`) with
/// low-margin (`< 7.0` early `margin64`) formula/table output whose
/// `low_margin_digits` meets or exceeds `strict_digits - 2`.
pub fn needs_escalation_with_tuning(result: &OcrResult, strict_digits: Option<u32>) -> bool {
    if needs_escalation(result) {
        return true;
    }
    if result.mode != Some(Mode::W4) || result.finish_reason != FinishReason::Eos {
        return false;
    }
    let route = result.route.as_ref();
    w4_eos_needs_escalation(
        &result.text,
        route.and_then(|r| r.expected_min_chars).map(|n| n as u64),
        route.and_then(|r| r.margin64),
        strict_digits,
        result.low_margin_digits,
        || is_tabular_output(result),
    )
}

/// Whether a W4 EOS page needs a reread for coverage or low-margin digits.
pub(crate) fn w4_eos_needs_escalation(
    text: &str,
    expected_min_chars: Option<u64>,
    margin64: Option<f32>,
    strict_digits: Option<u32>,
    low_margin_digits: Option<u32>,
    is_tabular: impl FnOnce() -> bool,
) -> bool {
    if expected_min_chars.is_some_and(|min_c| (super::count_non_ws_chars(text) as u64) < min_c) {
        return true;
    }
    let (Some(threshold), Some(digits)) = (strict_digits.filter(|&n| n > 0), low_margin_digits) else {
        return false;
    };
    let tabular = is_tabular();
    (tabular && digits >= threshold)
        || (threshold >= 8
            && digits >= threshold - 2
            && margin64.is_some_and(|m| m < 7.0)
            && (tabular || text.contains("$$") || text.contains("\\frac") || text.contains("\\sum")))
}

/// The options that reread `fast`'s page: `options` at the size `fast` was
/// read at (or full `router::CAP` for W4 / safety-net pages), aligning
/// `crop_margins` with `safety_net` under `RoutePolicy::Adaptive` (preserving
/// bezel-aware cropping when `safety_net` did not drop it, and clearing
/// `crop_margins: None` when `safety_net` or `gutter_rescued` already read
/// uncropped `CAP`), preserving explicit `options.crop_margins` when
/// `!Adaptive`, and always keeping `prune_patches: None` because stock
/// `Mode::Fast` and `Mode::NearExact` weights were trained on contiguous 2D
/// patch grids without interior holes.
pub fn rerun_options(options: &GenerationOptions, fast: &OcrResult) -> GenerationOptions {
    let used_full_fallback = fast
        .route
        .as_ref()
        .is_some_and(|r| r.safety_net.is_some() || r.gutter_rescued);
    if fast.mode == Some(Mode::W4) {
        if options.route_policy == crate::router::RoutePolicy::Adaptive {
            return GenerationOptions {
                max_dimension: crate::router::CAP,
                route: false,
                route_policy: crate::router::RoutePolicy::Adaptive,
                crop_margins: if used_full_fallback { None } else { options.crop_margins },
                prune_patches: None,
                ..options.clone()
            };
        }
        return GenerationOptions {
            crop_margins: options.crop_margins,
            prune_patches: None,
            ..options.dense_cap()
        };
    }
    let mut rerun = match &fast.route {
        Some(_) if used_full_fallback => GenerationOptions {
            crop_margins: if options.route_policy == crate::router::RoutePolicy::Adaptive {
                None
            } else {
                options.crop_margins
            },
            ..options.at(crate::router::CAP)
        },
        Some(route) => options.at(route.max_dimension),
        None => options.clone(),
    };
    rerun.prune_patches = None;
    rerun
}

/// `rerun` recording the fast attempt it replaced: its total time includes
/// the attempt's, and a routed page keeps its route (updating `gutter_rescued`
/// to reflect whether `rerun` itself came from gutter tiling).
pub fn escalated(fast: OcrResult, mut rerun: OcrResult) -> OcrResult {
    let rerun_gutter_rescued = rerun.route.as_ref().is_some_and(|r| r.gutter_rescued);
    rerun.escalated_from = Some(EscalatedAttempt {
        mode: fast.mode,
        finish_reason: fast.finish_reason,
        output_tokens: fast.output_tokens,
        total_ms: fast.timings.total_ms,
        precision: Some(fast.precision.clone()),
        weights_sha256: fast.plan.as_ref().and_then(|plan| plan.weights_sha256.clone()),
        packed_tensors_sha256: fast.plan.as_ref().and_then(|plan| plan.packed_tensors_sha256.clone()),
        overlay_sha256: fast.plan.as_ref().and_then(|plan| plan.overlay_sha256.clone()),
        prefill: fast.plan.as_ref().map(|plan| plan.prefill),
        routed_margin_floor: fast.plan.as_ref().and_then(|plan| plan.tuning.routed_margin_floor),
        strict_digits: fast
            .plan
            .as_ref()
            .filter(|plan| plan.mode == Some(Mode::W4))
            .and_then(|plan| plan.tuning.strict_digits),
        fast_available: None,
    });
    rerun.timings.total_ms += fast.timings.total_ms;
    rerun.route = fast.route.map(|mut r| {
        r.gutter_rescued = rerun_gutter_rescued;
        r
    });
    rerun
}

/// The weights of `mode` for `request`: the packed file beside
/// `--model-file` when there is one (the published files sit together), else
/// what `--mode <mode>` resolves to in the model directory, its packed file or
/// the checkpoint quantized at load. Reads no tensors.
///
/// Only the folder, the model file's neighbours and the unverified-weights
/// permission carry over: a reread has its own weights and cache, so the
/// primary's `--w8-artifact`, `--w4-artifact` and `--kv-cache` do not apply,
/// and its `--allow-rtn` cannot either: a fast reread follows only a w4 run,
/// which refuses `--allow-rtn` ([`crate::auto::request_mode`]), and the
/// near-exact reread has no overlay to replace. The load options
/// (`--verify-model-file`) travel with the plans to the loader.
fn mode_weights(request: &ModelRequest<'_>, mode: Mode) -> Result<WeightsPlan> {
    let beside = mode
        .packed_file_name()
        .map(|name| model_files_dir(request).join(name))
        .filter(|path| request.model_file.is_some() && path.is_file());
    resolve_weights(&ModelRequest {
        model_dir: request.model_dir,
        model_file: beside.as_deref(),
        mode: Some(mode),
        allow_unverified_weights: request.allow_unverified_weights,
        ..ModelRequest::default()
    })
}

/// The weights of the fast (Rung 1) escalation model for `request`:
/// `falcon-ocr-v1.5-int8-gptq-g64.safetensors` beside `--model-file` when
/// present, else `resolve_weights` with `Mode::Fast`. Reads no tensors.
pub fn fast_weights(request: &ModelRequest<'_>) -> Result<WeightsPlan> {
    mode_weights(request, Mode::Fast)
}

/// The weights of the near-exact escalation model for `request` (a fast
/// mode request): the near-exact packed file beside `--model-file` when there
/// is one (the published files sit together), else what `--mode near-exact`
/// resolves to in the model directory, its packed file or the checkpoint
/// quantized at load. Reads no tensors.
pub fn near_exact_weights(request: &ModelRequest<'_>) -> Result<WeightsPlan> {
    mode_weights(request, Mode::NearExact)
}

/// One lazily loaded escalation rung (`Fast` or `NearExact`) and its cached
/// load failure.
struct Rung<'a, R> {
    /// Loader invoked on first use.
    load: Box<dyn FnMut() -> Result<R> + 'a>,
    /// Loaded runner once initialized.
    runner: Option<R>,
    /// Why loading failed: later pages avoid retrying the failed load.
    failed: Option<String>,
    /// Rung name used in error contexts (`"fast"` or `"near-exact"`).
    label: &'static str,
}

impl<'a, R> Rung<'a, R> {
    /// Construct a lazily loaded rung with `label` and loader `load`.
    fn new(label: &'static str, load: impl FnMut() -> Result<R> + 'a) -> Self {
        Self {
            load: Box::new(load),
            runner: None,
            failed: None,
            label,
        }
    }

    /// Recognize `path` with this rung's runner, loading it at most once.
    fn run(
        &mut self,
        path: &Path,
        options: &GenerationOptions,
        prior: PriorTranscript<'_>,
        recognize: &mut dyn FnMut(&R, &Path, &GenerationOptions, PriorTranscript<'_>) -> Result<OcrResult>,
    ) -> Result<OcrResult> {
        if let Some(reason) = &self.failed {
            bail!("the {} model did not load: {reason}", self.label);
        }
        let runner = match self.runner.take() {
            Some(runner) => runner,
            None => (self.load)().map_err(|error| {
                self.failed = Some(format!("{error:#}"));
                error.context(format!("load the {} model", self.label))
            })?,
        };
        let rerun =
            recognize(&runner, path, options, prior).with_context(|| format!("reread the page in {} mode", self.label));
        self.runner = Some(runner);
        rerun
    }
}

/// Two-rung escalation state machine (`W4 -> Fast -> NearExact`, or
/// single-rung `NearExact`), generic over runner `R` for unit tests.
struct EscalationLadder<'a, R> {
    /// Optional Rung 1 (`Mode::Fast`) runner for W4 pages.
    fast: Option<Rung<'a, R>>,
    /// Final Rung 2 (`Mode::NearExact`) runner.
    near_exact: Rung<'a, R>,
    /// Optional low-margin digit count threshold (`--tune strict-digits=N`)
    /// that escalates `Mode::W4` tabular `Eos` pages to Rung 1 (`Mode::Fast`).
    strict_digits: Option<u32>,
}

impl<'a, R> EscalationLadder<'a, R> {
    /// Two-rung ladder (`Mode::Fast` first for `Mode::W4`, then `Mode::NearExact`).
    fn with_fast(load_fast: impl FnMut() -> Result<R> + 'a, load_near_exact: impl FnMut() -> Result<R> + 'a) -> Self {
        Self {
            fast: Some(Rung::new("fast", load_fast)),
            near_exact: Rung::new("near-exact", load_near_exact),
            strict_digits: None,
        }
    }

    /// Configure the `strict-digits` low-margin digit threshold for selective
    /// `Mode::W4` tabular `Eos` escalation.
    fn with_strict_digits(mut self, strict_digits: Option<u32>) -> Self {
        self.strict_digits = strict_digits;
        self
    }

    /// Run escalation on `primary` using `recognize` for each invoked rung.
    #[cfg(test)]
    fn escalate_with(
        &mut self,
        path: &Path,
        options: &GenerationOptions,
        primary: OcrResult,
        mut recognize: impl FnMut(&R, &Path, &GenerationOptions) -> Result<OcrResult>,
    ) -> OcrResult {
        self.escalate_with_prior(path, options, primary, |runner, page, opts, _| {
            recognize(runner, page, opts)
        })
    }

    /// Run escalation on `primary`, supplying the strongest prior attempt's
    /// transcript to each invoked rung for speculative verification.
    fn escalate_with_prior(
        &mut self,
        path: &Path,
        options: &GenerationOptions,
        primary: OcrResult,
        mut recognize: impl FnMut(&R, &Path, &GenerationOptions, PriorTranscript<'_>) -> Result<OcrResult>,
    ) -> OcrResult {
        if !needs_escalation_with_tuning(&primary, self.strict_digits) {
            return primary;
        }
        let rerun_opts = rerun_options(options, &primary);
        let mut fast_fallback = None;
        if primary.mode == Some(Mode::W4)
            && let Some(fast) = &mut self.fast
            && let Ok(fast_rerun) = fast.run(
                path,
                &rerun_opts,
                PriorTranscript::from_result(&primary),
                &mut recognize,
            )
        {
            if !needs_rung2_for_attempt(&primary, &fast_rerun) {
                return escalated(primary, fast_rerun);
            }
            fast_fallback = Some(fast_rerun);
        }
        let near_prior = PriorTranscript::from_result(fast_fallback.as_ref().unwrap_or(&primary));
        let near_outcome = self
            .near_exact
            .run(path, &rerun_opts, near_prior, &mut recognize)
            .map_err(|error| format!("{error:#}"));
        resolve_rung2(primary, fast_fallback, near_outcome)
    }
}

/// The escalation runner(s) of `--escalate`, loaded when the first page
/// needs them; pages are reread one at a time.
pub struct Escalation<'a> {
    /// Underlying single- or two-rung escalation state machine.
    ladder: EscalationLadder<'a, Runner>,
}

impl<'a> Escalation<'a> {
    /// `load` builds the near-exact runner (see [`near_exact_weights`]).
    pub fn new(load: impl FnMut() -> Result<Runner> + 'a) -> Self {
        Self {
            ladder: EscalationLadder {
                fast: None,
                near_exact: Rung::new("near-exact", load),
                strict_digits: None,
            },
        }
    }

    /// Build a two-rung escalation ladder for `Mode::W4` pages: tries
    /// `load_fast` (`Mode::Fast`) first, and only loads `load_near_exact`
    /// (`Mode::NearExact`) when `Fast` also hits `FinishReason::Repetition`,
    /// ends at `Eos` with an unclosed HTML/LaTeX table or severe premature
    /// truncation, or fails to load/run.
    pub fn with_fast_ladder(
        load_fast: impl FnMut() -> Result<Runner> + 'a,
        load_near_exact: impl FnMut() -> Result<Runner> + 'a,
    ) -> Self {
        Self {
            ladder: EscalationLadder::with_fast(load_fast, load_near_exact),
        }
    }

    /// Configure the `strict-digits` low-margin digit threshold for selective
    /// `Mode::W4` tabular `Eos` escalation.
    pub fn with_strict_digits(mut self, strict_digits: Option<u32>) -> Self {
        self.ladder = self.ladder.with_strict_digits(strict_digits);
        self
    }

    /// Whether `result` should be reread by this escalation ladder.
    pub fn needs_escalation(&self, result: &OcrResult) -> bool {
        needs_escalation_with_tuning(result, self.ladder.strict_digits)
    }

    /// `fast` unchanged when it does not need escalation; else the
    /// escalated rerun of its page at `path` recording it ([`escalated`]),
    /// or, when the model cannot be loaded or the rerun fails, `fast` with
    /// the reason in `escalation_error`.
    pub fn escalate(&mut self, path: &Path, options: &GenerationOptions, fast: OcrResult) -> OcrResult {
        let primary_route = fast.route.clone();
        self.ladder
            .escalate_with_prior(path, options, fast, |runner, page, opts, prior| {
                let res = runner.recognize_file_with_prior(page, opts, Some(prior))?;
                match &primary_route {
                    Some(route) if route.multicol_tile => Ok(runner.rescue_completed_reread(page, opts, route, res)),
                    _ => Ok(res),
                }
            })
    }
}

#[cfg(test)]
mod tests;

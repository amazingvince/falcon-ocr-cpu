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
//! Only `FinishReason::Repetition` escalates. On the 200 held-out pages, the
//! loops that the 8-bit weights caused on pages FP32 ends at EOS were ended
//! by the stop (§6), and fast mode ran to the length limit on 7 pages
//! against FP32's 19 (§8), so rereading length stops would pay near-exact
//! cost for the most expensive pages with little to gain. Near-exact pages
//! never escalate to exact mode: near-exact produced FP32's tokens on all
//! 118 English gate pages and differs from FP32 at 1 of 24,262 anchor steps,
//! so a near-exact loop is almost always an FP32 loop, and exact mode would
//! reread it at about twice the cost.
//!
//! Escalation only ever improves a finished page: when the near-exact model
//! cannot be loaded or the rerun fails, the page keeps its fast result with
//! the reason in `OcrResult::escalation_error`, and after a failed load the
//! run stops trying.
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use super::{FinishReason, OcrResult, Runner};
use crate::{
    auto::{Mode, ModelRequest, WeightsPlan, model_files_dir, resolve_weights},
    config::GenerationOptions,
};

/// The fast-mode attempt that an escalated page's near-exact rerun replaced
/// (`OcrResult::escalated_from`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EscalatedAttempt {
    pub mode: Option<Mode>,
    pub finish_reason: FinishReason,
    pub output_tokens: usize,
    pub total_ms: f64,
    /// The fast attempt's weights, which the near-exact rerun's own
    /// `precision` and `plan` no longer name. `--resume` compares them, so a
    /// fast run with other weights warns on this page as on any other.
    /// Absent in records written before they were recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_sha256: Option<String>,
    /// The fast attempt's prefill kernels (its plan's `prefill`), which
    /// `--resume` compares too: the rerun's plan names near-exact's. Absent
    /// in records written before they were recorded, and for an attempt
    /// without a plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<crate::kernels::PrefillPlan>,
}

/// Whether `text` contains an unclosed HTML `<table>` or `<tbody>` block.
fn has_unclosed_table(text: &str) -> bool {
    text.contains("<table")
        && (text.matches("<table").count() > text.matches("</table>").count()
            || text.matches("<tbody").count() > text.matches("</tbody>").count())
}

/// Count non-whitespace Unicode scalar values in `text`.
fn non_ws_chars(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace()).count()
}

/// Count non-whitespace characters across deduplicated lines and HTML table rows of `text`.
fn unique_non_ws_chars(text: &str) -> usize {
    let mut seen = std::collections::HashSet::new();
    text.split_inclusive("</tr>")
        .flat_map(str::lines)
        .map(str::trim)
        .filter(|segment| !segment.is_empty() && seen.insert(*segment))
        .map(non_ws_chars)
        .sum()
}

/// Whether a `Mode::W4` page's Rung 1 (`Mode::Fast`) result still requires Rung 2
/// (`Mode::NearExact`): either `Fast` hit `Repetition`, or it stopped at `Eos`
/// with an unclosed HTML table or severe premature truncation relative to the
/// deduplicated `W4` attempt.
pub fn needs_rung2_after_fast(w4_attempt_text: &str, r1_res: &OcrResult) -> bool {
    if r1_res.finish_reason == FinishReason::Repetition {
        return true;
    }
    if r1_res.finish_reason != FinishReason::Eos {
        return false;
    }
    if has_unclosed_table(&r1_res.text) {
        return true;
    }
    let w4_unique_non_ws_chars = unique_non_ws_chars(w4_attempt_text);
    let r1_non_ws_chars = non_ws_chars(&r1_res.text);
    w4_unique_non_ws_chars >= 2000 && r1_non_ws_chars * 100 < w4_unique_non_ws_chars * 65
}

/// [`needs_rung2_after_fast`] extended with the primary route's optical
/// [`crate::router::Route::expected_min_chars`] lower bound so Rung 1 (`Fast`)
/// also promotes to Rung 2 (`NearExact`) if it truncates below expected coverage.
pub fn needs_rung2_for_attempt(primary: &OcrResult, r1_res: &OcrResult) -> bool {
    if needs_rung2_after_fast(&primary.text, r1_res) {
        return true;
    }
    r1_res.finish_reason == FinishReason::Eos
        && primary
            .route
            .as_ref()
            .and_then(|r| r.expected_min_chars)
            .is_some_and(|min_c| non_ws_chars(&r1_res.text) < min_c)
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
/// `Mode::W4` page ending at `FinishReason::Eos` with tabular output whose
/// probed `low_margin_digits` meets or exceeds `strict_digits` (`> 0`), or
/// (when `strict_digits >= 8`) with low-margin (`< 7.0` early `margin64`)
/// formula/table output whose `low_margin_digits` meets or exceeds
/// `strict_digits - 2`.
pub fn needs_escalation_with_tuning(result: &OcrResult, strict_digits: Option<u32>) -> bool {
    if needs_escalation(result) {
        return true;
    }
    if result.mode != Some(Mode::W4) || result.finish_reason != FinishReason::Eos {
        return false;
    }
    if result
        .route
        .as_ref()
        .and_then(|r| r.expected_min_chars)
        .is_some_and(|min_c| non_ws_chars(&result.text) < min_c)
    {
        return true;
    }
    let Some(threshold) = strict_digits.filter(|&n| n > 0) else {
        return false;
    };
    let Some(digits) = result.low_margin_digits else {
        return false;
    };
    let tabular = is_tabular_output(result);
    if tabular && digits >= threshold {
        return true;
    }
    threshold >= 8
        && digits >= threshold.saturating_sub(2).max(1)
        && result.route.as_ref().and_then(|r| r.margin64).is_some_and(|m| m < 7.0)
        && (tabular || result.text.contains("$$") || result.text.contains("\\frac") || result.text.contains("\\sum"))
}

/// The options that reread `fast`'s page: `options` at the size `fast` was
/// read at (or full `router::CAP` for W4 / safety-net pages), preserving
/// outer `crop_margins` for adaptive `Mode::W4` escalations while keeping
/// `prune_patches: None` because stock `Mode::Fast` and `Mode::NearExact`
/// weights were trained on contiguous 2D patch grids without interior holes.
pub fn rerun_options(options: &GenerationOptions, fast: &OcrResult) -> GenerationOptions {
    if fast.mode == Some(Mode::W4) {
        if options.route_policy == crate::router::RoutePolicy::Adaptive {
            return GenerationOptions {
                crop_margins: options.crop_margins,
                prune_patches: None,
                ..options.dense_cap()
            };
        }
        return GenerationOptions {
            crop_margins: None,
            prune_patches: None,
            ..options.dense_cap()
        };
    }
    let mut rerun = match &fast.route {
        Some(route) if route.safety_net.is_some() => GenerationOptions {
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
/// the attempt's, and a routed page keeps its route.
pub fn escalated(fast: OcrResult, mut rerun: OcrResult) -> OcrResult {
    rerun.escalated_from = Some(EscalatedAttempt {
        mode: fast.mode,
        finish_reason: fast.finish_reason,
        output_tokens: fast.output_tokens,
        total_ms: fast.timings.total_ms,
        precision: Some(fast.precision.clone()),
        weights_sha256: fast.plan.as_ref().and_then(|plan| plan.weights_sha256.clone()),
        overlay_sha256: fast.plan.as_ref().and_then(|plan| plan.overlay_sha256.clone()),
        prefill: fast.plan.as_ref().map(|plan| plan.prefill),
    });
    rerun.timings.total_ms += fast.timings.total_ms;
    rerun.route = fast.route;
    rerun
}

/// The weights of `mode` for `request`: the packed file beside
/// `--model-file` when there is one (the published files sit together), else
/// what `--mode <mode>` resolves to in the model directory, its packed file or
/// the checkpoint quantized at load. Reads no tensors.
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
        recognize: &mut dyn FnMut(&R, &Path, &GenerationOptions) -> Result<OcrResult>,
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
            recognize(&runner, path, options).with_context(|| format!("reread the page in {} mode", self.label));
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
    /// Single-rung near-exact escalation ladder.
    fn single(load_near_exact: impl FnMut() -> Result<R> + 'a) -> Self {
        Self {
            fast: None,
            near_exact: Rung::new("near-exact", load_near_exact),
            strict_digits: None,
        }
    }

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
    fn escalate_with(
        &mut self,
        path: &Path,
        options: &GenerationOptions,
        mut primary: OcrResult,
        mut recognize: impl FnMut(&R, &Path, &GenerationOptions) -> Result<OcrResult>,
    ) -> OcrResult {
        if !needs_escalation_with_tuning(&primary, self.strict_digits) {
            return primary;
        }
        let rerun_opts = rerun_options(options, &primary);
        if primary.mode == Some(Mode::W4)
            && let Some(fast) = &mut self.fast
            && let Ok(fast_rerun) = fast.run(path, &rerun_opts, &mut recognize)
        {
            if !needs_rung2_for_attempt(&primary, &fast_rerun) {
                return escalated(primary, fast_rerun);
            }
            return match self.near_exact.run(path, &rerun_opts, &mut recognize) {
                Ok(near_rerun) => {
                    let fast_ms = fast_rerun.timings.total_ms;
                    let mut combined = escalated(primary, near_rerun);
                    combined.timings.total_ms += fast_ms;
                    combined
                }
                Err(error) => {
                    let mut kept = escalated(primary, fast_rerun);
                    kept.escalation_error = Some(format!("{error:#}"));
                    kept
                }
            };
        }
        match self.near_exact.run(path, &rerun_opts, &mut recognize) {
            Ok(rerun) => escalated(primary, rerun),
            Err(error) => {
                primary.escalation_error = Some(format!("{error:#}"));
                primary
            }
        }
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
            ladder: EscalationLadder::single(load),
        }
    }

    /// Build a two-rung escalation ladder for `Mode::W4` pages: tries
    /// `load_fast` (`Mode::Fast`) first, and only loads `load_near_exact`
    /// (`Mode::NearExact`) when `Fast` also hits `FinishReason::Repetition`,
    /// ends at `Eos` with an unclosed HTML table or severe premature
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
        self.ladder.escalate_with(path, options, fast, |runner, page, opts| {
            runner.recognize_file(page, opts)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::{Route, RoutedAttempt};

    /// A result as `mode` would report it, ending with `finish_reason`.
    fn result(mode: Option<Mode>, finish_reason: FinishReason, total_ms: f64) -> OcrResult {
        serde_json::from_value(serde_json::json!({
            "text": "x", "token_ids": [7, 7], "finish_reason": finish_reason, "width": 64, "height": 32,
            "input_tokens": 20, "output_tokens": 2, "precision": "w8-body-kv-q8", "backend": "avx2",
            "mode": mode, "teacher_forced": false,
            "timings": {"image_decode_ms": 1.0, "preprocessing_ms": 2.0, "prefill_ms": 3.0, "decode_ms": 4.0,
                        "total_ms": total_ms, "time_to_first_token_ms": 6.0}
        }))
        .unwrap()
    }

    fn route(max_dimension: u32, safety_net: bool) -> Route {
        Route {
            max_dimension,
            score_768: 0.5,
            score_1024: 0.5,
            line_height_px: 12.0,
            statistics_ms: 12.0,
            prune_patches: None,
            safety_net: safety_net.then_some(RoutedAttempt {
                max_dimension,
                finish_reason: FinishReason::Length,
                output_tokens: 9,
                total_ms: 5.0,
            }),
            margin64: None,
            expected_min_chars: None,
            multicol_tile: false,
        }
    }

    #[test]
    fn only_fast_or_w4_repetition_stops_escalate() {
        use FinishReason::*;
        for (mode, reason, expected) in [
            (Some(Mode::Fast), Repetition, true),
            (Some(Mode::W4), Repetition, true),
            (Some(Mode::Fast), Length, false),
            (Some(Mode::W4), Length, false),
            (Some(Mode::Fast), Eos, false),
            (Some(Mode::W4), Eos, false),
            (Some(Mode::NearExact), Repetition, false),
            (Some(Mode::Exact), Repetition, false),
            (None, Repetition, false),
        ] {
            assert_eq!(
                needs_escalation(&result(mode, reason, 1.0)),
                expected,
                "{mode:?} {reason:?}"
            );
        }
    }

    #[test]
    fn w4_escalation_always_rereads_full_dense_cap() {
        let options = GenerationOptions {
            route: true,
            crop_margins: Some(24),
            prune_patches: Some(crate::preprocess::BlankPatchPrune::Aggressive),
            ..GenerationOptions::default()
        };
        let mut w4 = result(Some(Mode::W4), FinishReason::Repetition, 1.0);
        w4.route = Some(route(1024, false));
        let rerun = rerun_options(&options, &w4);
        assert!(!rerun.route);
        assert_eq!(rerun.max_dimension, crate::router::CAP);
        assert_eq!(rerun.crop_margins, None);
        assert_eq!(rerun.prune_patches, None);
    }

    #[test]
    fn a_routed_page_is_reread_at_its_final_size_without_routing() {
        let options = GenerationOptions {
            route: true,
            ..GenerationOptions::default()
        };
        let mut fast = result(Some(Mode::Fast), FinishReason::Repetition, 1.0);
        assert_eq!(rerun_options(&options, &fast).route, options.route);
        fast.route = Some(route(768, false));
        let rerun = rerun_options(&options, &fast);
        assert!(!rerun.route && rerun.max_dimension == 768);
        // The safety net reran the page at the cap: that is the final size.
        fast.route = Some(route(768, true));
        let rerun = rerun_options(&options, &fast);
        assert!(!rerun.route && rerun.max_dimension == crate::router::CAP);
        // Under RoutePolicy::Adaptive, the safety net already dropped crop_margins,
        // so escalation preserves uncropped CAP rather than re-cropping.
        let adaptive_opts = GenerationOptions {
            route: true,
            route_policy: crate::router::RoutePolicy::Adaptive,
            crop_margins: Some(24),
            ..GenerationOptions::default()
        };
        let adaptive_rerun = rerun_options(&adaptive_opts, &fast);
        assert_eq!(adaptive_rerun.crop_margins, None);
        assert_eq!(adaptive_rerun.max_dimension, crate::router::CAP);
    }

    #[test]
    fn the_rerun_records_the_fast_attempt_and_keeps_the_route() {
        let mut fast = result(Some(Mode::Fast), FinishReason::Repetition, 100.0);
        fast.route = Some(route(1024, false));
        let rerun = result(Some(Mode::NearExact), FinishReason::Eos, 250.0);
        let merged = escalated(fast.clone(), rerun);
        assert_eq!(
            merged.escalated_from,
            Some(EscalatedAttempt {
                mode: Some(Mode::Fast),
                finish_reason: FinishReason::Repetition,
                output_tokens: 2,
                total_ms: 100.0,
                // The fast attempt's weights, which `--resume` compares; this
                // result carries no plan, so there is no overlay digest and
                // no prefill.
                precision: Some("w8-body-kv-q8".to_owned()),
                weights_sha256: None,
                overlay_sha256: None,
                prefill: None,
            })
        );
        assert_eq!(
            (merged.mode, merged.finish_reason),
            (Some(Mode::NearExact), FinishReason::Eos)
        );
        assert_eq!(merged.timings.total_ms, 350.0);
        assert_eq!(merged.route, fast.route);
        let json = serde_json::to_value(&merged).unwrap();
        assert_eq!(json["escalated_from"]["mode"], "fast");
        assert_eq!(json["escalated_from"]["finish_reason"], "repetition");
        // Pages that did not escalate carry no record.
        assert!(serde_json::to_value(&fast).unwrap().get("escalated_from").is_none());
    }

    #[test]
    fn a_failed_escalation_keeps_the_fast_result_and_loads_only_once() {
        let mut loads = 0;
        let mut escalation = Escalation::new(|| {
            loads += 1;
            bail!("no near-exact model here")
        });
        let options = GenerationOptions::default();
        let page = Path::new("page.png");
        let eos = result(Some(Mode::Fast), FinishReason::Eos, 1.0);
        let passed = escalation.escalate(page, &options, eos.clone());
        assert_eq!((&passed.token_ids, &passed.escalation_error), (&eos.token_ids, &None));
        let looping = result(Some(Mode::Fast), FinishReason::Repetition, 7.0);
        for attempt in [
            "load the near-exact model: no near-exact model here",
            "did not load: no near-exact model here",
        ] {
            let kept = escalation.escalate(page, &options, looping.clone());
            assert_eq!(kept.token_ids, looping.token_ids);
            assert_eq!(
                (kept.mode, kept.finish_reason),
                (Some(Mode::Fast), FinishReason::Repetition)
            );
            assert_eq!((kept.escalated_from, kept.timings.total_ms), (None, 7.0));
            let error = kept.escalation_error.unwrap();
            assert!(error.contains(attempt), "{error}");
        }
        drop(escalation);
        assert_eq!(loads, 1);
        // The record keeps the reason; results that did not escalate carry none.
        let mut kept = looping;
        kept.escalation_error = Some("the near-exact model did not load: gone".to_owned());
        assert_eq!(
            serde_json::to_value(&kept).unwrap()["escalation_error"],
            "the near-exact model did not load: gone"
        );
        assert!(serde_json::to_value(&eos).unwrap().get("escalation_error").is_none());
    }

    /// Build a `W4` repetition-stop result with a realistic `plan` and `route`.
    fn w4_loop_result(total_ms: f64) -> OcrResult {
        let mut r = result(Some(Mode::W4), FinishReason::Repetition, total_ms);
        r.precision = "w4-body-kv-q4r".to_owned();
        r.route = Some(route(1024, false));
        let facts = crate::auto::ModelFacts {
            source: crate::WeightsSource::Packed {
                path: "model/falcon-ocr-v1.5-int4-qat-g32.safetensors".into(),
            },
            profile: crate::quant::Profile::new(crate::quant::Weights::Int4, crate::quant::Kv::Q4Rot),
            config: serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap(),
            body_bits: Some(4),
            qat_overlay: None,
            weights_sha256: Some(crate::config::WEIGHTS_SHA256.to_owned()),
            overlay_sha256: Some("w4overlay123".to_owned()),
            unverified_weights: false,
            exception_bytes: 0,
            i16_misfit: false,
            output_bf16: false,
        };
        r.plan = Some(crate::auto::Resolved::new(
            crate::auto::HostInfo::detect(),
            &crate::config::RunnerConfig::default(),
            &facts,
            Path::new("model"),
        ));
        r
    }

    #[test]
    fn w4_escalation_resolved_by_fast_does_not_load_near_exact() {
        let fast_loads = std::cell::Cell::new(0usize);
        let near_loads = std::cell::Cell::new(0usize);
        let mut ladder = EscalationLadder::with_fast(
            || {
                fast_loads.set(fast_loads.get() + 1);
                Ok("fast-runner")
            },
            || {
                near_loads.set(near_loads.get() + 1);
                Ok("near-runner")
            },
        );
        let options = GenerationOptions {
            route: true,
            crop_margins: Some(24),
            prune_patches: Some(crate::preprocess::BlankPatchPrune::Safe),
            ..GenerationOptions::default()
        };
        let page = Path::new("page.png");
        let primary = w4_loop_result(120.0);
        let expected_prefill = primary.plan.as_ref().unwrap().prefill;
        let expected_route = primary.route.clone();

        let out = ladder.escalate_with(page, &options, primary, |runner, _path, opts| {
            assert_eq!(*runner, "fast-runner");
            assert!(!opts.route);
            assert_eq!(opts.max_dimension, crate::router::CAP);
            assert_eq!(opts.crop_margins, None);
            assert_eq!(opts.prune_patches, None);
            Ok(result(Some(Mode::Fast), FinishReason::Eos, 200.0))
        });

        assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
        assert_eq!((out.mode, out.finish_reason), (Some(Mode::Fast), FinishReason::Eos));
        assert_eq!(out.timings.total_ms, 320.0);
        assert_eq!(out.route, expected_route);
        assert_eq!(out.escalation_error, None);
        let from = out.escalated_from.expect("must record primary W4 attempt");
        assert_eq!(from.mode, Some(Mode::W4));
        assert_eq!(from.precision.as_deref(), Some("w4-body-kv-q4r"));
        assert_eq!(from.overlay_sha256.as_deref(), Some("w4overlay123"));
        assert_eq!(from.prefill, Some(expected_prefill));
        assert_eq!(from.total_ms, 120.0);

        // Second W4 repetition page reuses the already-loaded fast runner.
        let out2 = ladder.escalate_with(page, &options, w4_loop_result(80.0), |runner, _, _| {
            assert_eq!(*runner, "fast-runner");
            Ok(result(Some(Mode::Fast), FinishReason::Eos, 150.0))
        });
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
        assert_eq!(out2.timings.total_ms, 230.0);
    }

    #[test]
    fn w4_escalation_fast_repetition_escalates_to_near_exact_and_sums_timings() {
        let fast_loads = std::cell::Cell::new(0usize);
        let near_loads = std::cell::Cell::new(0usize);
        let mut ladder = EscalationLadder::with_fast(
            || {
                fast_loads.set(fast_loads.get() + 1);
                Ok("fast-runner")
            },
            || {
                near_loads.set(near_loads.get() + 1);
                Ok("near-runner")
            },
        );
        let options = GenerationOptions {
            route: true,
            ..GenerationOptions::default()
        };
        let page = Path::new("hard.png");
        let primary = w4_loop_result(100.0);
        let expected_prefill = primary.plan.as_ref().unwrap().prefill;
        let expected_route = primary.route.clone();

        let out = ladder.escalate_with(page, &options, primary, |runner, _path, opts| {
            assert_eq!(opts.max_dimension, crate::router::CAP);
            match *runner {
                "fast-runner" => Ok(result(Some(Mode::Fast), FinishReason::Repetition, 210.0)),
                "near-runner" => Ok(result(Some(Mode::NearExact), FinishReason::Eos, 400.0)),
                other => unreachable!("unexpected runner {other}"),
            }
        });

        assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
        assert_eq!(
            (out.mode, out.finish_reason),
            (Some(Mode::NearExact), FinishReason::Eos)
        );
        assert_eq!(out.timings.total_ms, 710.0);
        assert_eq!(out.route, expected_route);
        assert_eq!(out.escalation_error, None);
        let from = out.escalated_from.expect("must record original W4 attempt");
        assert_eq!(from.mode, Some(Mode::W4));
        assert_eq!(from.precision.as_deref(), Some("w4-body-kv-q4r"));
        assert_eq!(from.overlay_sha256.as_deref(), Some("w4overlay123"));
        assert_eq!(from.prefill, Some(expected_prefill));
        assert_eq!(from.total_ms, 100.0);

        // When Rung 2 fails to load after Fast hits Repetition, keep Fast's result with escalation_error.
        let mut ladder_near_fails = EscalationLadder::with_fast(
            || Ok("fast-runner"),
            || -> Result<&'static str> { bail!("near-exact missing") },
        );
        let kept = ladder_near_fails.escalate_with(page, &options, w4_loop_result(100.0), |runner, _, _| {
            assert_eq!(*runner, "fast-runner");
            Ok(result(Some(Mode::Fast), FinishReason::Repetition, 210.0))
        });
        assert_eq!(
            (kept.mode, kept.finish_reason),
            (Some(Mode::Fast), FinishReason::Repetition)
        );
        assert_eq!(kept.timings.total_ms, 310.0);
        assert_eq!(kept.escalated_from.as_ref().and_then(|f| f.mode), Some(Mode::W4));
        assert!(kept.escalation_error.as_deref().unwrap().contains("near-exact missing"));
    }

    #[test]
    fn w4_escalation_fast_load_failure_falls_through_to_near_exact() {
        let fast_loads = std::cell::Cell::new(0usize);
        let near_loads = std::cell::Cell::new(0usize);
        let mut ladder = EscalationLadder::with_fast(
            || -> Result<&'static str> {
                fast_loads.set(fast_loads.get() + 1);
                bail!("no fast model here")
            },
            || {
                near_loads.set(near_loads.get() + 1);
                Ok("near-runner")
            },
        );
        let options = GenerationOptions::default();
        let page = Path::new("fallback.png");

        for _ in 0..2 {
            let out = ladder.escalate_with(page, &options, w4_loop_result(90.0), |runner, _, _| {
                assert_eq!(*runner, "near-runner");
                Ok(result(Some(Mode::NearExact), FinishReason::Eos, 300.0))
            });
            assert_eq!(
                (out.mode, out.finish_reason),
                (Some(Mode::NearExact), FinishReason::Eos)
            );
            assert_eq!(out.timings.total_ms, 390.0);
            assert_eq!(out.escalation_error, None);
            assert_eq!(out.escalated_from.as_ref().and_then(|f| f.mode), Some(Mode::W4));
        }
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
    }

    #[test]
    fn fast_clean_eos_stays_at_rung1_without_loading_near_exact() {
        let fast_loads = std::cell::Cell::new(0usize);
        let near_loads = std::cell::Cell::new(0usize);
        let mut ladder = EscalationLadder::with_fast(
            || {
                fast_loads.set(fast_loads.get() + 1);
                Ok("fast-runner")
            },
            || {
                near_loads.set(near_loads.get() + 1);
                Ok("near-runner")
            },
        );
        let mut primary = w4_loop_result(110.0);
        primary.text = (0..100)
            .map(|i| format!("line-{i:03}: abcdefghijklmnopqrstuvwxyz"))
            .collect::<Vec<_>>()
            .join("\n");
        let options = GenerationOptions::default();
        let page = Path::new("clean_table.png");
        let out = ladder.escalate_with(page, &options, primary, |runner, _, _| {
            assert_eq!(*runner, "fast-runner");
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 200.0);
            r.output_tokens = 900;
            r.text = format!(
                "<table><tbody><tr><td>ok</td></tr></tbody></table>\n{}",
                (0..95)
                    .map(|i| format!("line-{i:03}: abcdefghijklmnopqrstuvwxyz"))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            Ok(r)
        });
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
        assert_eq!((out.mode, out.finish_reason), (Some(Mode::Fast), FinishReason::Eos));
    }

    #[test]
    fn fast_eos_with_unclosed_table_promotes_to_rung2() {
        let fast_loads = std::cell::Cell::new(0usize);
        let near_loads = std::cell::Cell::new(0usize);
        let mut ladder = EscalationLadder::with_fast(
            || {
                fast_loads.set(fast_loads.get() + 1);
                Ok("fast-runner")
            },
            || {
                near_loads.set(near_loads.get() + 1);
                Ok("near-runner")
            },
        );
        let options = GenerationOptions::default();
        let page = Path::new("unclosed_table.png");

        // Unclosed <table> promotes to Rung 2.
        let out_table = ladder.escalate_with(page, &options, w4_loop_result(100.0), |runner, _, _| match *runner {
            "fast-runner" => {
                let mut r = result(Some(Mode::Fast), FinishReason::Eos, 180.0);
                r.text = "<table><tbody><tr><td>cell</td></tr></tbody>".to_owned();
                Ok(r)
            }
            "near-runner" => Ok(result(Some(Mode::NearExact), FinishReason::Eos, 350.0)),
            other => unreachable!("unexpected runner {other}"),
        });
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
        assert_eq!(out_table.mode, Some(Mode::NearExact));
        assert_eq!(out_table.timings.total_ms, 630.0);

        // Closed <table> with unclosed <tbody> also promotes to Rung 2.
        let out_tbody = ladder.escalate_with(page, &options, w4_loop_result(100.0), |runner, _, _| match *runner {
            "fast-runner" => {
                let mut r = result(Some(Mode::Fast), FinishReason::Eos, 150.0);
                r.text = "<table><tbody><tr><td>cell</td></tr></table>".to_owned();
                Ok(r)
            }
            "near-runner" => Ok(result(Some(Mode::NearExact), FinishReason::Eos, 320.0)),
            other => unreachable!("unexpected runner {other}"),
        });
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
        assert_eq!(out_tbody.mode, Some(Mode::NearExact));
    }

    #[test]
    fn fast_severe_premature_eos_truncation_promotes_to_rung2() {
        let fast_loads = std::cell::Cell::new(0usize);
        let near_loads = std::cell::Cell::new(0usize);
        let mut ladder = EscalationLadder::with_fast(
            || {
                fast_loads.set(fast_loads.get() + 1);
                Ok("fast-runner")
            },
            || {
                near_loads.set(near_loads.get() + 1);
                Ok("near-runner")
            },
        );
        let mut primary = w4_loop_result(120.0);
        // 100 unique lines * 25 non-ws chars = 2500 unique chars, plus 150 repeated loop lines.
        let mut lines: Vec<String> = (0..100).map(|i| format!("row{i:03}abcdefghij0123456789")).collect();
        for _ in 0..150 {
            lines.push("loop_row_repeated_forever".to_owned());
        }
        primary.text = lines.join("\n");
        let options = GenerationOptions::default();
        let page = Path::new("truncated_giant.png");
        let out = ladder.escalate_with(page, &options, primary, |runner, _, _| match *runner {
            "fast-runner" => {
                let mut r = result(Some(Mode::Fast), FinishReason::Eos, 190.0);
                r.output_tokens = 128;
                // Only ~400 non-ws chars (< 60% of 2500 = 1500).
                r.text = (0..20)
                    .map(|i| format!("short{i:02}abcdefghijklm"))
                    .collect::<Vec<_>>()
                    .join("\n");
                Ok(r)
            }
            "near-runner" => Ok(result(Some(Mode::NearExact), FinishReason::Eos, 410.0)),
            other => unreachable!("unexpected runner {other}"),
        });
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 1));
        assert_eq!(out.mode, Some(Mode::NearExact));
        assert_eq!(out.timings.total_ms, 720.0);
    }

    #[test]
    fn strict_digits_escalates_w4_low_margin_table_to_rung1_fast_only() {
        let fast_loads = std::cell::Cell::new(0usize);
        let near_loads = std::cell::Cell::new(0usize);
        let mut ladder = EscalationLadder::with_fast(
            || {
                fast_loads.set(fast_loads.get() + 1);
                Ok("fast-runner")
            },
            || {
                near_loads.set(near_loads.get() + 1);
                Ok("near-runner")
            },
        )
        .with_strict_digits(Some(6));

        let options = GenerationOptions {
            route: true,
            ..GenerationOptions::default()
        };
        let page = Path::new("ledger.png");

        // W4 Eos HTML table with `low_margin_digits >= 6` escalates to Rung 1 `Fast`
        // and stays at Rung 1 without loading `NearExact`.
        let mut table_low_margin = w4_loop_result(95.0);
        table_low_margin.finish_reason = FinishReason::Eos;
        table_low_margin.text = "<table><tbody><tr><td>1,234.56</td></tr></tbody></table>".to_owned();
        table_low_margin.low_margin_digits = Some(6);
        assert!(!needs_escalation(&table_low_margin));
        assert!(needs_escalation_with_tuning(&table_low_margin, Some(6)));
        let expected_route = table_low_margin.route.clone();

        let out = ladder.escalate_with(page, &options, table_low_margin, |runner, _, opts| {
            assert_eq!(*runner, "fast-runner");
            assert_eq!(opts.max_dimension, crate::router::CAP);
            let mut r = result(Some(Mode::Fast), FinishReason::Eos, 180.0);
            r.text = "<table><tbody><tr><td>1,234.56</td></tr></tbody></table>".to_owned();
            Ok(r)
        });
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
        assert_eq!((out.mode, out.finish_reason), (Some(Mode::Fast), FinishReason::Eos));
        assert_eq!(out.timings.total_ms, 275.0);
        assert_eq!(out.route, expected_route);
        assert_eq!(out.escalated_from.as_ref().and_then(|f| f.mode), Some(Mode::W4));
        assert_eq!(
            out.escalated_from.as_ref().map(|f| f.finish_reason),
            Some(FinishReason::Eos)
        );

        // Numeric-heavy non-HTML page (`output_tokens >= 96 && digit_count >= 24`) also escalates.
        let mut dense_numeric = w4_loop_result(90.0);
        dense_numeric.finish_reason = FinishReason::Eos;
        dense_numeric.output_tokens = 96;
        dense_numeric.text = "20240101 20240202 20240303 20240404".to_owned();
        dense_numeric.low_margin_digits = Some(7);
        let out_numeric = ladder.escalate_with(page, &options, dense_numeric, |runner, _, _| {
            assert_eq!(*runner, "fast-runner");
            Ok(result(Some(Mode::Fast), FinishReason::Eos, 160.0))
        });
        assert_eq!((fast_loads.get(), near_loads.get()), (1, 0));
        assert_eq!(out_numeric.mode, Some(Mode::Fast));

        // Prose with low-margin digits and `< 24` digits does NOT escalate.
        let mut prose = w4_loop_result(80.0);
        prose.finish_reason = FinishReason::Eos;
        prose.output_tokens = 120;
        prose.text = "Chapter 12: plain narrative prose without tables.".to_owned();
        prose.low_margin_digits = Some(10);
        let out_prose = ladder.escalate_with(page, &options, prose.clone(), |_, _, _| {
            panic!("prose must not escalate");
        });
        assert_eq!(out_prose.mode, Some(Mode::W4));
        assert!(out_prose.escalated_from.is_none());

        // High-margin table (`low_margin_digits < 6` or `None`) does NOT escalate.
        let mut high_margin_table = w4_loop_result(85.0);
        high_margin_table.finish_reason = FinishReason::Eos;
        high_margin_table.text = "<table><tr><td>99.95</td></tr></table>".to_owned();
        high_margin_table.low_margin_digits = Some(5);
        let out_high = ladder.escalate_with(page, &options, high_margin_table, |_, _, _| {
            panic!("high-margin table must not escalate");
        });
        assert_eq!(out_high.mode, Some(Mode::W4));
        assert!(out_high.escalated_from.is_none());

        // Fast-mode `Eos` tables and `strict-digits=0` / `None` never escalate.
        let mut fast_table = result(Some(Mode::Fast), FinishReason::Eos, 100.0);
        fast_table.text = "<table><tr><td>123</td></tr></table>".to_owned();
        fast_table.low_margin_digits = Some(12);
        assert!(!needs_escalation_with_tuning(&fast_table, Some(6)));

        let mut w4_table = w4_loop_result(85.0);
        w4_table.finish_reason = FinishReason::Eos;
        w4_table.text = "<table><tr><td>123</td></tr></table>".to_owned();
        w4_table.low_margin_digits = Some(12);
        assert!(!needs_escalation_with_tuning(&w4_table, None));
        assert!(!needs_escalation_with_tuning(&w4_table, Some(0)));
    }

    #[test]
    fn w4_adaptive_escalation_preserves_crop_without_interior_pruning() {
        let adaptive_opts = GenerationOptions {
            route: true,
            route_policy: crate::router::RoutePolicy::Adaptive,
            crop_margins: Some(24),
            prune_patches: Some(crate::preprocess::BlankPatchPrune::Aggressive),
            ..GenerationOptions::default()
        };
        let w4 = w4_loop_result(100.0);
        let rerun = rerun_options(&adaptive_opts, &w4);
        assert!(!rerun.route);
        assert_eq!(rerun.max_dimension, crate::router::CAP);
        assert_eq!(rerun.crop_margins, Some(24));
        assert_eq!(rerun.prune_patches, None);
    }

    #[test]
    fn strict_digits_escalates_low_margin_formula_and_table_drift() {
        let mut formula = w4_loop_result(90.0);
        formula.finish_reason = FinishReason::Eos;
        formula.text = "$$\\frac{a}{b} = 1.23$$".to_owned();
        formula.low_margin_digits = Some(8);
        formula.route.as_mut().unwrap().margin64 = Some(6.56);
        assert!(needs_escalation_with_tuning(&formula, Some(10)));

        let mut low_margin_table = w4_loop_result(90.0);
        low_margin_table.finish_reason = FinishReason::Eos;
        low_margin_table.text = "<table><tr><td>42.5</td></tr></table>".to_owned();
        low_margin_table.low_margin_digits = Some(8);
        low_margin_table.route.as_mut().unwrap().margin64 = Some(3.73);
        assert!(needs_escalation_with_tuning(&low_margin_table, Some(10)));

        // Clean high-margin financial table (`m64 >= 7.0`) must NOT escalate when `lmd == 8 < 10`.
        let mut clean_table = low_margin_table.clone();
        clean_table.route.as_mut().unwrap().margin64 = Some(9.2);
        assert!(!needs_escalation_with_tuning(&clean_table, Some(10)));

        // Non-formula/non-table prose must NOT escalate even with low `m64`.
        let mut prose = formula.clone();
        prose.text = "Plain narrative text with 2024 date.".to_owned();
        assert!(!needs_escalation_with_tuning(&prose, Some(10)));

        // Optical premature EOS (`non_ws_chars < expected_min_chars`) escalates W4
        // and promotes Rung 1 `Fast` to Rung 2 `NearExact` if `Fast` also truncates.
        let mut truncated_newspaper = w4_loop_result(95.0);
        truncated_newspaper.finish_reason = FinishReason::Eos;
        truncated_newspaper.text = "Column 1 only".to_owned();
        truncated_newspaper.route.as_mut().unwrap().expected_min_chars = Some(5000);
        assert!(needs_escalation_with_tuning(&truncated_newspaper, Some(10)));
        let mut fast_still_short = result(Some(Mode::Fast), FinishReason::Eos, 120.0);
        fast_still_short.text = "Still only column 1".to_owned();
        assert!(needs_rung2_for_attempt(&truncated_newspaper, &fast_still_short));
        let mut fast_recovered = fast_still_short;
        fast_recovered.text = "x".repeat(5200);
        assert!(!needs_rung2_for_attempt(&truncated_newspaper, &fast_recovered));
    }
}

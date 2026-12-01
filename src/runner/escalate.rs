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
    pub overlay_sha256: Option<String>,
    /// The fast attempt's prefill kernels (its plan's `prefill`), which
    /// `--resume` compares too: the rerun's plan names near-exact's. Absent
    /// in records written before they were recorded, and for an attempt
    /// without a plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<crate::kernels::PrefillPlan>,
}

/// Whether `result` is reread in near-exact mode: a fast-mode or W4-mode page
/// that the repetition stop ended.
pub fn needs_escalation(result: &OcrResult) -> bool {
    matches!(result.mode, Some(Mode::Fast | Mode::W4)) && result.finish_reason == FinishReason::Repetition
}

/// The options that reread `fast`'s page: `options` at the size `fast` was
/// read at (or full dense `router::CAP` for W4 / safety-net pages), without
/// routing or interior blank-patch pruning.
pub fn rerun_options(options: &GenerationOptions, fast: &OcrResult) -> GenerationOptions {
    let mut rerun = if fast.mode == Some(Mode::W4) {
        GenerationOptions {
            crop_margins: None,
            ..options.dense_cap()
        }
    } else {
        match &fast.route {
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
        }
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
}

impl<'a, R> EscalationLadder<'a, R> {
    /// Single-rung near-exact escalation ladder.
    fn single(load_near_exact: impl FnMut() -> Result<R> + 'a) -> Self {
        Self {
            fast: None,
            near_exact: Rung::new("near-exact", load_near_exact),
        }
    }

    /// Two-rung ladder (`Mode::Fast` first for `Mode::W4`, then `Mode::NearExact`).
    fn with_fast(load_fast: impl FnMut() -> Result<R> + 'a, load_near_exact: impl FnMut() -> Result<R> + 'a) -> Self {
        Self {
            fast: Some(Rung::new("fast", load_fast)),
            near_exact: Rung::new("near-exact", load_near_exact),
        }
    }

    /// Run escalation on `primary` using `recognize` for each invoked rung.
    fn escalate_with(
        &mut self,
        path: &Path,
        options: &GenerationOptions,
        mut primary: OcrResult,
        mut recognize: impl FnMut(&R, &Path, &GenerationOptions) -> Result<OcrResult>,
    ) -> OcrResult {
        if !needs_escalation(&primary) {
            return primary;
        }
        let rerun_opts = rerun_options(options, &primary);
        if primary.mode == Some(Mode::W4)
            && let Some(fast) = &mut self.fast
            && let Ok(fast_rerun) = fast.run(path, &rerun_opts, &mut recognize)
        {
            if fast_rerun.finish_reason != FinishReason::Repetition {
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
    /// (`Mode::NearExact`) when `Fast` also hits `FinishReason::Repetition` or
    /// fails to load/run.
    pub fn with_fast_ladder(
        load_fast: impl FnMut() -> Result<Runner> + 'a,
        load_near_exact: impl FnMut() -> Result<Runner> + 'a,
    ) -> Self {
        Self {
            ladder: EscalationLadder::with_fast(load_fast, load_near_exact),
        }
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
            overlay_sha256: Some("w4overlay123".to_owned()),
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
}

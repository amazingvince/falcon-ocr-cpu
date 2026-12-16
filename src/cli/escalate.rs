//! `run --escalate`: deferred batched Pass 2 (`Mode::Fast`) and Pass 3
//! (`Mode::NearExact`) escalation.
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, anyhow};
use clap::ValueEnum;

use super::{
    product::apply_mode_defaults,
    run::slots::{PageSlot, print_tuning},
    ui,
};
use crate::{
    BatchSize, GenerationOptions, Mode, OcrResult, Pipeline, RoutePolicy, Runner, RunnerConfig,
    auto::{
        ModelFacts, ModelRequest, WeightsPlan, auto_batch_size, check_tokenizer, holds_fast_weights, load_model,
        with_default_draft_head,
    },
    preprocess::BlankPatchPrune,
    quant::{Kv, Profile},
    runner::{ControlFlow, SharedDraftHead, escalate},
};

/// The fast-mode and near-exact weights (`(fast, near_exact)`) that
/// `--escalate` rereads the pages of a run of `plan` with, before the
/// primary model loads: a run in another mode is refused
/// ([`check_escalates`]), the rereads are those of [`reread_plans`], and a
/// w4 run without fast-mode weights says in a note that its rereads go
/// straight to near-exact.
pub(crate) fn escalation_plans(
    plan: &WeightsPlan,
    request: &ModelRequest<'_>,
) -> Result<(Option<WeightsPlan>, WeightsPlan)> {
    check_escalates(plan, request)?;
    let (fast, near_exact) = reread_plans(plan, request)?;
    if plan.mode == Some(Mode::W4) && fast.is_none() {
        note!("note: no fast-mode weights found; --escalate will escalate w4 pages directly to near-exact");
    }
    Ok((fast, near_exact))
}

/// Refuse `--escalate` for a run of `plan` from `request` that is not in
/// fast or w4 mode, whatever the folder ([`escalation_refusal`]).
pub(crate) fn check_escalates(plan: &WeightsPlan, request: &ModelRequest<'_>) -> Result<()> {
    match escalation_refusal(plan.profile, request) {
        Some(refusal) => Err(anyhow!(refusal)),
        None => Ok(()),
    }
}

/// Why `--escalate` does not apply to a run of `profile` from `request`, or
/// `None` when it does: it rereads fast and w4 pages in near-exact mode, so
/// a run in another mode, or of a research profile (`--kv-cache` other
/// than the mode's own), which is compared with the near-exact model and not
/// replaced by it, is refused. The message names the weights as the
/// request does: `--mode`, the default near-exact, or a `--model-file`.
/// The product commands check it before the lookup, with the profile the
/// flags name, and once the weights resolve.
pub(crate) fn escalation_refusal(profile: Profile, request: &ModelRequest<'_>) -> Option<String> {
    let weights = |mode: Mode| match request.model_file {
        Some(_) => format!("a {mode} --model-file"),
        None if request.mode.is_none() && request.w4_artifact.is_none() => format!("--mode {mode} (the default)"),
        None => format!("--mode {mode}"),
    };
    let run = match (Mode::of_profile(profile), request.kv_cache) {
        (Some(Mode::Fast | Mode::W4), _) => return None,
        (Some(mode), _) => weights(mode),
        (None, Some(kv)) => format!(
            "{} with --kv-cache {}, which runs the research profile {profile}",
            weights(Mode::of_weights(profile.weights).unwrap_or(Mode::NearExact)),
            kv.to_possible_value()
                .map_or_else(String::new, |value| value.get_name().to_owned())
        ),
        (None, None) => format!("the research profile {profile}"),
    };
    Some(format!(
        "--escalate applies to --mode fast and --mode w4, whose pages it rereads in near-exact mode, not to {run}"
    ))
}

/// The rereads of a fast or w4 run of `plan` from the folder of `request`,
/// `(fast, near_exact)`: what a folder must hold to serve `--escalate`,
/// which the model lookup checks each candidate folder with and the run
/// prepares its rereads with. The near-exact weights must resolve and pass
/// [`check_reread`]; so must, for w4, the fast-mode weights when the folder
/// (or the `--model-file`'s) holds any, and a folder without them serves
/// with no fast reread. Reads headers only and prints nothing.
pub(crate) fn reread_plans(
    plan: &WeightsPlan,
    request: &ModelRequest<'_>,
) -> Result<(Option<WeightsPlan>, WeightsPlan)> {
    // Only the model files are shared: the escalation runners get their own
    // weights and cache (no --w8-artifact, no --kv-cache).
    let near_exact = escalate::near_exact_weights(request).context("--escalate needs a near-exact model")?;
    check_reread(&near_exact, request, "near-exact")?;
    let fast = if plan.mode == Some(Mode::W4) {
        match escalate::fast_weights(request) {
            Ok(fast_plan) => {
                check_reread(&fast_plan, request, "fast")?;
                Some(fast_plan)
            }
            // Fast-mode weights that are there but do not resolve.
            Err(error) if holds_fast_weights(request) => {
                return Err(error.context("--escalate fast model is invalid"));
            }
            Err(_) => None,
        }
    } else {
        None
    };
    Ok((fast, near_exact))
}

/// Check the `label` mode's reread weights `plan` from the folder of
/// `request`: their header reads, and the folder the reread takes its
/// tokenizer from holds both tokenizer files ([`check_tokenizer`]). A
/// missing tokenizer is named as the reread's, not left a
/// [`MissingTokenizer`](crate::auto::MissingTokenizer), which the lookup
/// takes for that of the run's own weights.
fn check_reread(plan: &WeightsPlan, request: &ModelRequest<'_>, label: &str) -> Result<()> {
    ModelFacts::from_plan(plan).with_context(|| format!("--escalate {label} model header is invalid"))?;
    check_tokenizer(&plan.source, request.model_dir)
        .map_err(|missing| anyhow!("--escalate needs the tokenizer of its {label} model: {missing}"))?;
    Ok(())
}

/// Grouping key `(max_dimension, crop_margins, prune_patches, route_policy)` for
/// batched escalation reruns.
type RerunKey = (u32, Option<u32>, Option<BlankPatchPrune>, RoutePolicy);

/// Pending Rung 2 (`NearExact`) item: `(slot_index, primary_result, optional_fast_result)`.
type Rung2Item = (usize, OcrResult, Option<OcrResult>);

/// Batched Rung 2 groups keyed by [`RerunKey`].
type Rung2Groups = BTreeMap<RerunKey, (GenerationOptions, Vec<Rung2Item>)>;

fn recognize_rereads(
    runner: &Runner,
    paths: &[&PathBuf],
    options: &GenerationOptions,
    pipeline: Option<&Pipeline>,
    on_page: impl FnMut(usize, Result<OcrResult>) -> ControlFlow<()>,
) -> Result<()> {
    match pipeline {
        Some(pipeline) => runner.recognize_files_pipelined(paths, options, pipeline, on_page),
        None => runner.recognize_files_streaming(paths, options, on_page),
    }
}

/// Two-phase deferred escalation plan (`--escalate`), which drops the primary
/// runner after Pass 1 and runs Rung 1 (`Fast`) and Rung 2 (`NearExact`) as
/// successive passes in RAM with isolated per-rung draft
/// heads and KV layer masks.
pub(crate) struct DeferredEscalation {
    /// Optional Rung 1 (`Mode::Fast`) weights plan when escalating from `Mode::W4`.
    pub(crate) fast: Option<WeightsPlan>,
    /// Final Rung 2 (`Mode::NearExact`) weights plan.
    pub(crate) near_exact: WeightsPlan,
    /// Primary Pass-1 mode (`Some(Mode::W4)` or `Some(Mode::Fast)`).
    pub(crate) primary_mode: Option<Mode>,
    /// Pre-mode-default [`RunnerConfig`] (before `with_default_draft_head`,
    /// `apply_mode_defaults`, and W4 QAT `kv_q8_layers`).
    pub(crate) base_config: RunnerConfig,
    /// Base `--model` directory for tokenizer fallback.
    pub(crate) model_dir: PathBuf,
    /// Directory searched for mode-specific published draft heads.
    pub(crate) model_files_dir: PathBuf,
    /// Whether `--verify-model-file` checks packed tensor digests on load.
    pub(crate) verify: bool,
    /// Stock FP32 draft head shared only across `Fast` and `NearExact` (never
    /// inherited from `Mode::W4`'s `DRAFT_HEAD_W4_FILE`).
    pub(crate) stock_draft_head: Option<SharedDraftHead>,
    /// Active W4 `strict_digits` threshold for Pass-1 escalation queuing.
    pub(crate) strict_digits: Option<u32>,
    /// True when the caller explicitly passed `--drafter` or `--draft-head`.
    pub(crate) explicit_drafter: bool,
    /// True when `--tune` explicitly included `kv-layers=...`.
    pub(crate) explicit_kv_layers: bool,
    /// True when `--draft-confidence` was omitted on the CLI.
    pub(crate) default_draft_confidence: bool,
}

impl DeferredEscalation {
    /// The batch size of a rung in `mode` over `pages` pages: `fixed`, the
    /// primary run's size when it did not size its batch itself; else, as
    /// the primary run did, the automatic size ([`auto_batch_size`]).
    pub(crate) fn batch_size(&self, fixed: Option<usize>, mode: Mode, pages: usize) -> usize {
        match fixed {
            Some(size) => size,
            None => auto_batch_size(&self.base_config, Some(BatchSize::Auto), false, Some(mode), Some(pages))
                .unwrap_or(self.base_config.batch_size),
        }
    }

    /// Build the isolated [`RunnerConfig`] for a specific escalation rung
    /// (`Mode::Fast` or `Mode::NearExact`), resolving that rung's own default
    /// draft head (`DRAFT_HEAD_FILE`), `draft_confidence`, and KV layer mask.
    pub(crate) fn rung_config(&self, weights: &WeightsPlan, batch_size: usize) -> RunnerConfig {
        let mut cfg = self.base_config.clone();
        cfg.batch_size = batch_size;
        if self.primary_mode == Some(Mode::W4)
            && !(self.explicit_kv_layers && matches!(weights.profile.kv, Kv::Q16 | Kv::Q4Rot))
        {
            cfg.tuning.kv_q8_layers = 0;
        }
        if weights.mode != Some(Mode::W4) {
            cfg.tuning.strict_digits = None;
        }
        cfg = with_default_draft_head(cfg, &self.model_files_dir, weights.mode, self.explicit_drafter);
        apply_mode_defaults(&mut cfg, weights.mode, self.default_draft_confidence);
        cfg
    }

    /// Load an escalation rung with the selected batch size and draft head.
    fn load_runner(
        &self,
        weights: &WeightsPlan,
        batch_size: usize,
        shared_head: Option<SharedDraftHead>,
    ) -> Result<Runner> {
        let started = Instant::now();
        let model = Arc::new(load_model(weights, self.verify)?);
        let config = self.rung_config(weights, batch_size);
        let runner = Runner::new_with_draft_head(
            model,
            weights.source.tokenizer_dir(&self.model_dir),
            config,
            shared_head,
        )?;
        detail!(
            "escalation: {} | loaded in {:.0} ms",
            runner.resolved(),
            started.elapsed().as_secs_f64() * 1000.
        );
        Ok(runner)
    }

    /// Execute batched Rung 1 (`Fast`) and Rung 2 (`NearExact`) over `pending`
    /// indices, writing resolved `PageSlot::Ready` entries back into `slots`.
    pub(crate) fn run_batched(
        &self,
        todo: &[(usize, &PathBuf)],
        options: &GenerationOptions,
        pipeline: Option<&Pipeline>,
        fixed_batch: Option<usize>,
        slots: &mut [Option<PageSlot>],
        pending: &[usize],
    ) {
        let mut need_r1 = Vec::new();
        let mut pending_r2: Vec<Rung2Item> = Vec::new();
        for &slot_idx in pending {
            let Some(PageSlot::NeedsEscalation(primary)) = slots[slot_idx].take() else {
                unreachable!("pending slot must hold NeedsEscalation");
            };
            if self.fast.is_some() && primary.mode == Some(Mode::W4) {
                need_r1.push((slot_idx, primary));
            } else {
                pending_r2.push((slot_idx, primary, None));
            }
        }

        let mut shared_stock_head = self.stock_draft_head.clone();

        if !need_r1.is_empty()
            && let Some(fast_plan) = &self.fast
        {
            let batch_size = self.batch_size(fixed_batch, Mode::Fast, need_r1.len());
            match self.load_runner(fast_plan, batch_size, shared_stock_head.clone()) {
                Ok(fast_runner) => {
                    if shared_stock_head.is_none() {
                        shared_stock_head = fast_runner.shared_draft_head();
                    }
                    let mut groups: BTreeMap<RerunKey, (GenerationOptions, Vec<(usize, OcrResult)>)> = BTreeMap::new();
                    for (slot_idx, primary) in need_r1 {
                        let opts = escalate::rerun_options(options, &primary);
                        let key = (
                            opts.max_dimension,
                            opts.crop_margins,
                            opts.prune_patches,
                            opts.route_policy,
                        );
                        groups
                            .entry(key)
                            .or_insert_with(|| (opts, Vec::new()))
                            .1
                            .push((slot_idx, primary));
                    }
                    for (_, (group_opts, items)) in groups {
                        let group_paths: Vec<&PathBuf> = items.iter().map(|&(idx, _)| todo[idx].1).collect();
                        let mut r1_results: Vec<Option<Result<OcrResult>>> = (0..items.len()).map(|_| None).collect();
                        let run_res = recognize_rereads(&fast_runner, &group_paths, &group_opts, pipeline, |i, res| {
                            if let Ok(r) = &res {
                                print_tuning(r);
                            }
                            r1_results[i] = Some(res);
                            ControlFlow::Continue(())
                        });
                        if let Err(error) = run_res {
                            warning!(
                                "escalation: the fast reread stopped ({error:#}); its unread pages go to near-exact"
                            );
                        }
                        for (res_opt, (slot_idx, primary)) in r1_results.into_iter().zip(items) {
                            let path = todo[slot_idx].1;
                            match res_opt {
                                Some(Ok(r1_res)) => {
                                    let r1_res = match &primary.route {
                                        Some(route) if route.multicol_tile => {
                                            fast_runner.rescue_completed_reread(path, &group_opts, route, r1_res)
                                        }
                                        _ => r1_res,
                                    };
                                    if escalate::needs_rung2_for_attempt(&primary, &r1_res) {
                                        pending_r2.push((slot_idx, primary, Some(r1_res)));
                                    } else {
                                        slots[slot_idx] = Some(PageSlot::Ready(escalate::escalated(primary, r1_res)));
                                    }
                                }
                                Some(Err(error)) => {
                                    warning!(
                                        "escalation: {}: the fast reread failed ({error:#}); rereading it in near-exact mode",
                                        ui::page_label(slot_idx + 1, todo.len(), path)
                                    );
                                    pending_r2.push((slot_idx, primary, None));
                                }
                                None => pending_r2.push((slot_idx, primary, None)),
                            }
                        }
                    }
                    drop(fast_runner);
                }
                Err(error) => {
                    warning!("escalation: could not load fast model ({error:#}); falling back to near-exact");
                    for (slot_idx, primary) in need_r1 {
                        pending_r2.push((slot_idx, primary, None));
                    }
                }
            }
        }

        if pending_r2.is_empty() {
            return;
        }
        let batch_size = self.batch_size(fixed_batch, Mode::NearExact, pending_r2.len());
        match self.load_runner(&self.near_exact, batch_size, shared_stock_head) {
            Ok(near_runner) => {
                let mut groups: Rung2Groups = BTreeMap::new();
                for (slot_idx, primary, fast_fallback) in pending_r2 {
                    let opts = escalate::rerun_options(options, &primary);
                    let key = (
                        opts.max_dimension,
                        opts.crop_margins,
                        opts.prune_patches,
                        opts.route_policy,
                    );
                    groups
                        .entry(key)
                        .or_insert_with(|| (opts, Vec::new()))
                        .1
                        .push((slot_idx, primary, fast_fallback));
                }
                for (_, (group_opts, items)) in groups {
                    let group_paths: Vec<&PathBuf> = items.iter().map(|&(idx, _, _)| todo[idx].1).collect();
                    let mut r2_results: Vec<Option<Result<OcrResult>>> = (0..items.len()).map(|_| None).collect();
                    let run_res = recognize_rereads(&near_runner, &group_paths, &group_opts, pipeline, |i, res| {
                        if let Ok(r) = &res {
                            print_tuning(r);
                        }
                        r2_results[i] = Some(res);
                        ControlFlow::Continue(())
                    });
                    let group_err = run_res.err().map(|e| format!("{e:#}"));
                    for (res_opt, (slot_idx, primary, fast_fallback)) in r2_results.into_iter().zip(items) {
                        let near_outcome = match res_opt {
                            Some(Ok(r2_res)) => match &primary.route {
                                Some(route) if route.multicol_tile => Ok(near_runner.rescue_completed_reread(
                                    todo[slot_idx].1,
                                    &group_opts,
                                    route,
                                    r2_res,
                                )),
                                _ => Ok(r2_res),
                            },
                            Some(Err(err)) => Err(format!("reread the page in near-exact mode: {err:#}")),
                            None => Err(group_err
                                .clone()
                                .unwrap_or_else(|| "reread the page in near-exact mode failed".to_owned())),
                        };
                        let mut result = escalate::resolve_rung2(primary, fast_fallback, near_outcome);
                        if result.mode == Some(Mode::NearExact)
                            && let Some(attempt) = &mut result.escalated_from
                            && attempt.mode == Some(Mode::W4)
                        {
                            attempt.fast_available = Some(self.fast.is_some());
                        }
                        slots[slot_idx] = Some(PageSlot::Ready(result));
                    }
                }
            }
            Err(error) => {
                let msg = format!("load the near-exact model: {error:#}");
                for (slot_idx, primary, fast_fallback) in pending_r2 {
                    slots[slot_idx] = Some(PageSlot::Ready(escalate::resolve_rung2(
                        primary,
                        fast_fallback,
                        Err(msg.clone()),
                    )));
                }
            }
        }
    }
}

/// Build the deferred two-rung escalation plan for `run --escalate`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn deferred_escalation(
    fast: Option<WeightsPlan>,
    near_exact: WeightsPlan,
    primary_mode: Option<Mode>,
    base_config: &RunnerConfig,
    model_dir: &Path,
    model_files_dir: &Path,
    verify: bool,
    primary_draft_head: Option<SharedDraftHead>,
    explicit_drafter: bool,
    explicit_kv_layers: bool,
    default_draft_confidence: bool,
) -> DeferredEscalation {
    // Only reuse the primary runner's loaded draft head when it is the stock
    // FP32 draft head (`Fast`), or an explicit user-supplied `--draft-head`:
    // never pass `Mode::W4`'s `DRAFT_HEAD_W4_FILE` to `Fast` or `NearExact`,
    // which a w4 run's `--drafter head` without `--draft-head` drafts from.
    let stock_draft_head = if primary_mode == Some(Mode::W4) && base_config.draft_head.is_none() {
        None
    } else {
        primary_draft_head
    };
    DeferredEscalation {
        fast,
        near_exact,
        primary_mode,
        base_config: base_config.clone(),
        model_dir: model_dir.to_path_buf(),
        model_files_dir: model_files_dir.to_path_buf(),
        verify,
        stock_draft_head,
        strict_digits: base_config.tuning.strict_digits,
        explicit_drafter,
        explicit_kv_layers,
        default_draft_confidence,
    }
}

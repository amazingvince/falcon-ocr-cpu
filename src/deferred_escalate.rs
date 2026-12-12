//! Deferred batched Pass 2 (`Mode::Fast`) and Pass 3 (`Mode::NearExact`) escalation.
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use falcon_ocr::{
    GenerationOptions, Mode, OcrResult, Pipeline, RoutePolicy, Runner, RunnerConfig,
    auto::{
        DEFAULT_OVERLAY, HostInfo, ModelFacts, ModelRequest, WeightsPlan, load_model, model_files_dir,
        recommend_batch_size, with_default_draft_head,
    },
    preprocess::BlankPatchPrune,
    quant::Kv,
    runner::{ControlFlow, PriorTranscript, SharedDraftHead, escalate},
};

use crate::cmd_run::{PageSlot, print_tuning};

/// Validate `--escalate` and locate its escalation weights (`(fast, near_exact)`)
/// before loading the primary model (validates headers and `tokenizer.json` up
/// front without reading weight tensors).
pub(crate) fn escalation_plans(
    plan: &WeightsPlan,
    request: &ModelRequest<'_>,
) -> Result<(Option<WeightsPlan>, WeightsPlan)> {
    match plan.mode {
        Some(Mode::Fast | Mode::W4) => {}
        Some(mode) => bail!(
            "--escalate rereads fast-mode or w4-mode pages in near-exact mode; this run is {} already",
            mode.label()
        ),
        // A research profile (`--kv-cache` other than the mode's own) is
        // compared with, not replaced by, the near-exact model.
        None => bail!(
            "--escalate rereads fast-mode or w4-mode pages in near-exact mode; this run is the research profile {}",
            plan.profile.label()
        ),
    }
    // Only the model files are shared: the escalation runners get their own
    // weights and cache (no --w8-artifact, no --kv-cache).
    let near_exact = escalate::near_exact_weights(request).context("--escalate needs a near-exact model")?;
    ModelFacts::from_plan(&near_exact).context("--escalate near-exact model header is invalid")?;
    let near_tok = near_exact
        .source
        .tokenizer_dir(request.model_dir)
        .join("tokenizer.json");
    ensure!(
        near_tok.is_file(),
        "--escalate needs tokenizer.json for the near-exact model (missing {})",
        near_tok.display()
    );

    let fast = if plan.mode == Some(Mode::W4) {
        let fast_packed = Mode::Fast.packed_file_name().unwrap_or_default();
        let beside_fast = request
            .model_file
            .map(|_| model_files_dir(request).join(fast_packed))
            .filter(|p| p.is_file());
        let dir_fast = request.model_dir.join(fast_packed);
        let has_fast_candidate = beside_fast.is_some()
            || dir_fast.is_file()
            || (request.model_dir.join("model.safetensors").is_file()
                && request.model_dir.join(DEFAULT_OVERLAY).is_file());
        match escalate::fast_weights(request) {
            Ok(fast_plan) => {
                ModelFacts::from_plan(&fast_plan).context("--escalate fast model header is invalid")?;
                let fast_tok = fast_plan.source.tokenizer_dir(request.model_dir).join("tokenizer.json");
                ensure!(
                    fast_tok.is_file(),
                    "--escalate needs tokenizer.json for the fast model (missing {})",
                    fast_tok.display()
                );
                Some(fast_plan)
            }
            Err(error) if has_fast_candidate => {
                return Err(error.context("--escalate fast model is invalid"));
            }
            Err(_) => {
                note!("note: no fast-mode weights found; --escalate will escalate w4 pages directly to near-exact");
                None
            }
        }
    } else {
        None
    };
    Ok((fast, near_exact))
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
    priors: &[PriorTranscript<'_>],
    pipeline: Option<&Pipeline>,
    on_page: impl FnMut(usize, Result<OcrResult>) -> ControlFlow<()>,
) -> Result<()> {
    match pipeline {
        Some(pipeline) => runner.recognize_files_pipelined_with_priors(paths, options, pipeline, priors, on_page),
        None => runner.recognize_files_streaming_with_priors(paths, options, priors, on_page),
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
    /// The requested fixed batch size, or an automatic size for this rung.
    pub(crate) fn batch_size(&self, fixed: Option<usize>, mode: Mode, pages: usize) -> usize {
        fixed.unwrap_or_else(|| {
            recommend_batch_size(
                HostInfo::detect(),
                self.base_config.threads,
                Some(mode),
                self.base_config.speculation.is_some(),
                falcon_ocr::cpu::available_memory_bytes(),
                Some(pages),
            )
        })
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
        crate::apply_mode_defaults(&mut cfg, weights.mode, self.default_draft_confidence);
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
        note!(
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
                        let group_priors: Vec<PriorTranscript<'_>> = items
                            .iter()
                            .map(|(_, primary)| PriorTranscript::from_result(primary))
                            .collect();
                        let mut r1_results: Vec<Option<Result<OcrResult>>> = (0..items.len()).map(|_| None).collect();
                        let run_res = recognize_rereads(
                            &fast_runner,
                            &group_paths,
                            &group_opts,
                            &group_priors,
                            pipeline,
                            |i, res| {
                                if let Ok(r) = &res {
                                    print_tuning(r);
                                }
                                r1_results[i] = Some(res);
                                ControlFlow::Continue(())
                            },
                        );
                        if let Err(error) = run_res {
                            note!(
                                "warning: escalation: the fast reread stopped ({error:#}); its unread pages go to near-exact"
                            );
                        }
                        for (res_opt, (slot_idx, primary)) in r1_results.into_iter().zip(items) {
                            let (page, path) = todo[slot_idx];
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
                                    note!(
                                        "warning: escalation: page {page} ({}): the fast reread failed ({error:#}); rereading it in near-exact mode",
                                        path.display()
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
                    note!("warning: escalation: could not load fast model ({error:#}); falling back to near-exact");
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
                    let group_priors: Vec<PriorTranscript<'_>> = items
                        .iter()
                        .map(|(_, primary, fast_fallback)| {
                            PriorTranscript::from_result(fast_fallback.as_ref().unwrap_or(primary))
                        })
                        .collect();
                    let mut r2_results: Vec<Option<Result<OcrResult>>> = (0..items.len()).map(|_| None).collect();
                    let run_res = recognize_rereads(
                        &near_runner,
                        &group_paths,
                        &group_opts,
                        &group_priors,
                        pipeline,
                        |i, res| {
                            if let Ok(r) = &res {
                                print_tuning(r);
                            }
                            r2_results[i] = Some(res);
                            ControlFlow::Continue(())
                        },
                    );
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
    // never pass `Mode::W4`'s `DRAFT_HEAD_W4_FILE` to `Fast` or `NearExact`.
    let stock_draft_head = if primary_mode == Some(Mode::W4) && !explicit_drafter {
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

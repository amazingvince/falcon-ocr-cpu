//! The product-mode batch experiment: one model load, continuous rows,
//! optional overlapped prefill, and the book library's ordered JSONL records.
use std::{cell::Cell, ops::ControlFlow, path::PathBuf, time::Instant};

use anyhow::{Context, Result, ensure};
use clap::Args;

use super::EvalOptions;
use crate::{
    GenerationOptions, MaxDimension, Mode, Pipeline, Runner, RunnerConfig, auto, book,
    cli::{
        args::{Cli, ProductCommand, number_in},
        product,
        run::{check_options, run_settings},
        run_args::RunArgs,
        ui,
    },
    preprocess::BlankPatchPrune,
    quant::Weights,
};

/// A batch research trial, with product-mode defaults and explicit model files.
#[derive(Args)]
pub(crate) struct BatchArgs {
    /// Image paths, one per line, relative to the working directory.
    #[arg(long, value_name = "FILE")]
    pub(crate) list: PathBuf,
    /// Append ordered page records to this JSONL file; never resume or skip pages.
    #[arg(long, value_name = "FILE")]
    pub(crate) records: PathBuf,
    /// Overlap the next page's prefill with continuous batch decode.
    #[arg(long)]
    pipeline: bool,
    /// Record failed pages and continue; the command still exits 1.
    #[arg(long)]
    keep_going: bool,
    /// Output token cap; omitted fits the page's available context.
    #[arg(long, value_parser = number_in(GenerationOptions::NEW_TOKENS))]
    max_new_tokens: Option<usize>,
    /// Minimum image side in pixels.
    #[arg(long, default_value_t = 64, value_parser = number_in(GenerationOptions::MIN_DIMENSIONS))]
    min_dimension: u32,
    /// Resolution cap, auto, or adaptive [default: auto in unified mode, 1536 otherwise].
    #[arg(long)]
    max_dimension: Option<MaxDimension>,
    /// Crop blank margins, keeping PAD pixels (24 when omitted).
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "24")]
    crop_margins: Option<u32>,
    /// Blank-background patch pruning policy.
    #[arg(long, value_enum)]
    prune_patches: Option<BlankPatchPrune>,
}

/// Run a batch without the product CLI's single-image or research-profile defaults.
pub(super) fn run(
    cli: &Cli,
    opts: &EvalOptions,
    args: &BatchArgs,
    settings: &crate::cli::config::Settings,
) -> Result<()> {
    let dir = cli
        .model
        .explicit_dir()
        .expect("the parser requires --model DIR for batch");
    let paths = crate::cli::streams::read_batch_list(&args.list)?;
    if let Some(error) = settings.error() {
        return Err(error);
    }
    ensure!(!paths.is_empty(), "the input list contains no images");
    let generation = RunArgs {
        image: None,
        clipboard: false,
        max_new_tokens: args.max_new_tokens,
        min_dimension: args.min_dimension,
        max_dimension: args.max_dimension,
        crop_margins: args.crop_margins,
        prune_patches: args.prune_patches,
    };
    let mut options = run_settings(&generation)?;
    check_options(&options)?;
    let recognition = ProductCommand::Run(generation);
    let request = product::model_request(cli, &recognition, cli.product.mode, dir);
    let plan = auto::resolve_runner_weights(&request)?;
    let mode = plan
        .mode
        .or_else(|| (plan.profile.weights == Weights::Int4).then_some(Mode::W4));
    let mut config = product::runner_config(cli, &recognition)?;
    config.document_drafts = opts.document_drafts.unwrap_or(RunnerConfig::default().document_drafts);
    if let Some(batch) = auto::auto_batch_size(&config, opts.batch_size, false, mode, Some(paths.len())) {
        config.batch_size = batch;
    } else if let Some(crate::config::BatchSize::Fixed(batch)) = opts.batch_size {
        config.batch_size = batch;
    }
    let explicit = cli.runner.drafter.is_some() || cli.runner.draft_head.is_some();
    let is_unified = matches!(&plan.source, crate::model::WeightsSource::Packed { path } if crate::Model::is_unified_pack(path).unwrap_or(false));
    if cli.model.unified_tau.is_some() {
        ensure!(
            is_unified,
            "--unified-tau applies only to unified QAT packs (--mode unified or --model-file <unified_pack.safetensors>)"
        );
        ensure!(
            matches!(args.max_dimension, None | Some(MaxDimension::Auto)),
            "--unified-tau cannot be combined with explicit --max-dimension (use --max-dimension auto or omit it)"
        );
    }
    if !is_unified {
        config = auto::with_default_draft_head(config, &auto::model_files_dir(&request), mode, explicit);
        product::apply_mode_defaults(&mut config, mode, cli.runner.draft_confidence.is_none());
    } else if let crate::model::WeightsSource::Packed { path } = &plan.source {
        let has_draft = crate::Model::unified_pack_has_draft_head(path).unwrap_or(false);
        product::apply_unified_config_defaults(&mut config, path, cli, has_draft);
    }
    crate::cli::preflight::check_runner_request(&config, Some(plan.profile))?;
    let mut read = plan.files(dir);
    read.extend(paths.iter().cloned());
    read.push(args.list.clone());
    read.extend(config.draft_head.clone());
    read.extend(settings.read_path().map(std::path::Path::to_owned));
    product::check_written("eval batch", &args.records, &read)?;
    let output = match std::fs::metadata(&args.records) {
        // A named pipe can wait for its reader. Report a failed model
        // load before waiting to open a streaming destination.
        Ok(meta) if !meta.is_file() && !meta.is_dir() => None,
        _ => Some(book::open_batch_records(&args.records)?),
    };
    product::warn_of_looser_weights(&plan);
    let load = Instant::now();
    let (model, unified_extras) = product::load_model_and_unified(&request, &plan)?;
    let shared_draft = if let Some(extras) = &unified_extras
        && let crate::model::WeightsSource::Packed { path } = &plan.source
        && config.draft_head.as_deref() == Some(path.as_path())
    {
        extras.shared_draft_head()
    } else {
        None
    };
    let mut runner = Runner::new_with_draft_head(model, plan.source.tokenizer_dir(dir), config, shared_draft)?;
    if let Some(extras) = unified_extras
        && let Some(tau) = product::unified_routing_tau(cli, &recognition)
    {
        runner.set_unified_routing(extras, tau, 768);
        if args.max_dimension.is_none() {
            MaxDimension::Auto.apply(&mut options);
        }
    }
    note!("{}", ui::banner(runner.resolved(), load.elapsed().as_secs_f64()));
    for line in ui::plan_lines(runner.resolved()) {
        detail!("{line}");
    }
    let mut output = match output {
        Some(file) => file,
        None => book::open_batch_records(&args.records)?,
    };
    let start = Instant::now();
    let mut summary = book::Summary::default();
    let mut write_error = None;
    let seen: Vec<_> = paths.iter().map(|_| Cell::new(None)).collect();
    let mut emit = |index: usize, outcome: Result<crate::OcrResult>| {
        seen[index].set(Some(outcome.is_ok()));
        let written = book::record_line(&paths[index], index, outcome.as_ref(), Some(&options))
            .and_then(|line| book::append(&mut output, &line));
        if let Err(error) = written {
            write_error = Some(error);
            return ControlFlow::Break(());
        }
        if outcome.is_ok() {
            summary.done += 1;
        }
        if outcome.is_err() && !args.keep_going {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let pipeline = args.pipeline.then(Pipeline::default);
    runner.recognize_files_saving_waiting(&paths, &options, pipeline.as_ref(), &mut emit, |index, result| {
        seen[index].set(Some(result.is_ok()));
    })?;
    summary.seconds = start.elapsed().as_secs_f64();
    summary.failed = seen.iter().filter(|seen| seen.get() == Some(false)).count();
    summary.unwritten = seen.iter().filter(|seen| seen.get() == Some(true)).count() - summary.done;
    note!("{summary}");
    // A stopped callback cannot distinguish unstarted pages from active
    // pages whose joint step failed before their results were delivered.
    let unreported = seen.iter().filter(|seen| seen.get().is_none()).count();
    if unreported != 0 {
        warning!("{unreported} pages have no reported result");
    }
    if let Some(error) = write_error {
        return Err(error).with_context(|| format!("writing records {}", args.records.display()));
    }
    ensure!(summary.failed == 0, "{} pages failed", summary.failed);
    Ok(())
}

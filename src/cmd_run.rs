//! `falcon-ocr run` option validation, streaming slot emission, and error flushing.
use std::{
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Result, bail, ensure};
use falcon_ocr::{
    AdaptivePipeline, GenerationOptions, MaxDimension, Mode, OcrResult, Pipeline, Runner, RunnerConfig,
    book::{self, Existing, Sink, Summary},
    runner::{ControlFlow, escalate::needs_escalation_with_tuning},
};

use crate::{Command, deferred_escalate::DeferredEscalation};

/// CLI `--prune-patches` value selector.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub(crate) enum PrunePatchesArg {
    /// Conservative 1-patch halo with stride-4 anchors.
    Safe,
    /// Aggressive blank pruning with no halo and stride-3 anchors.
    Aggressive,
    /// Border-connected blank pruning preserving document scan interiors.
    ScanSafe,
}

impl From<PrunePatchesArg> for falcon_ocr::preprocess::BlankPatchPrune {
    fn from(arg: PrunePatchesArg) -> Self {
        match arg {
            PrunePatchesArg::Safe => Self::Safe,
            PrunePatchesArg::Aggressive => Self::Aggressive,
            PrunePatchesArg::ScanSafe => Self::ScanSafe,
        }
    }
}

/// What a `run` command asks of every page and of the page pipeline: its
/// generation options (checked by `RunJob::new`) and `--pipeline`; `None`
/// for other commands.
pub(crate) type RunSettings = (GenerationOptions, Option<Pipeline>, Option<AdaptivePipeline>);

/// Resolve [`GenerationOptions`], [`Pipeline`], and [`AdaptivePipeline`] for `command`.
pub(crate) fn run_settings(command: &Command) -> Result<Option<RunSettings>> {
    let Command::Run {
        max_new_tokens,
        min_dimension,
        max_dimension,
        adaptive,
        crop_margins,
        no_crop_margins,
        prune_patches,
        pipeline,
        prefill_threads,
        ..
    } = command
    else {
        return Ok(None);
    };
    if *adaptive
        && let Some(dim) = max_dimension
        && *dim != MaxDimension::Adaptive
    {
        bail!("--adaptive already selects --max-dimension adaptive; drop --max-dimension {dim}");
    }
    let mut options = GenerationOptions {
        max_new_tokens: max_new_tokens.unwrap_or(8192),
        min_dimension: *min_dimension,
        // Without an explicit cap, long pages get what the context leaves.
        fit_budget: max_new_tokens.is_none(),
        crop_margins: *crop_margins,
        prune_patches: prune_patches.map(Into::into),
        ..GenerationOptions::default()
    };
    max_dimension.unwrap_or(MaxDimension::Fixed(1536)).apply(&mut options);
    if *adaptive {
        let adaptive_cfg = AdaptivePipeline {
            pipeline: Pipeline {
                prefill_threads: *prefill_threads,
            },
            crop_margins: if *no_crop_margins {
                None
            } else {
                crop_margins.or(Some(24))
            },
        };
        let options = adaptive_cfg.apply(&options);
        return Ok(Some((options, Some(adaptive_cfg.pipeline), Some(adaptive_cfg))));
    }
    let pipeline = pipeline.then_some(Pipeline {
        prefill_threads: *prefill_threads,
    });
    Ok(Some((options, pipeline, None)))
}

/// A `run` command checked before the model loads: its options and inputs.
pub(crate) struct RunJob {
    /// Ordered input image paths.
    pub(crate) inputs: Vec<PathBuf>,
    /// Number of inputs remaining after `--resume` skips completed records.
    pub(crate) todo_count: usize,
    /// Validated per-page generation options.
    pub(crate) options: GenerationOptions,
    /// Emit plain text instead of JSON lines on stdout.
    pub(crate) text: bool,
    /// `--output` ([`RunJob::open_output`]).
    pub(crate) output: Option<PathBuf>,
    /// Recovery records inspected before source image validation.
    held: Option<book::Held>,
    /// Skip inputs already completed in `--output`.
    pub(crate) resume: bool,
    /// Record per-page failures and continue recognizing subsequent pages.
    pub(crate) keep_going: bool,
    /// Overlapped prefill/decode pipeline configuration.
    pub(crate) pipeline: Option<Pipeline>,
    /// Unified adaptive routing + pipeline configuration.
    pub(crate) adaptive: Option<AdaptivePipeline>,
    /// Reread loop/low-margin/truncated pages on higher precision rungs.
    pub(crate) escalate: bool,
    /// Emit per-page stderr throughput lines.
    pub(crate) progress: bool,
}

impl RunJob {
    /// The job of `command` when it is `run`, after checking the flags and
    /// that every input it will read (under `--resume`, those without a
    /// successful record) is a readable PNG or JPEG file. Nothing is written.
    pub(crate) fn new(command: &Command, config: &RunnerConfig) -> Result<Option<Self>> {
        let (
            Some((options, pipeline, adaptive)),
            Command::Run {
                images,
                list,
                text,
                output,
                resume,
                keep_going,
                prefill_threads,
                escalate,
                progress,
                ..
            },
        ) = (run_settings(command)?, command)
        else {
            return Ok(None);
        };
        options.validate()?;
        config.validate()?;
        // The runner's pool: --threads, or every logical CPU.
        let threads = match config.threads {
            0 => falcon_ocr::cpu::logical_cpus(),
            threads => threads,
        };
        ensure!(
            prefill_threads.is_none() || pipeline.is_some(),
            "--prefill-threads requires --pipeline or --adaptive"
        );
        ensure!(
            prefill_threads.is_none_or(|prefill| (1..=threads).contains(&prefill)),
            "--prefill-threads must be 1..={threads}, the runner's threads"
        );
        ensure!(
            !*escalate || config.repetition_stop,
            "--escalate rereads the pages that the repetition stop ended; drop --stop-repetition=false"
        );
        if let Some(path) = output.as_deref() {
            ensure!(!path.is_dir(), "--output {} is a directory", path.display());
            // The file itself is created after the model loads; a missing
            // folder would only fail then.
            let folder = match path.parent() {
                Some(folder) if !folder.as_os_str().is_empty() => folder,
                _ => Path::new("."),
            };
            ensure!(
                folder.is_dir(),
                "--output {}: the folder {} does not exist",
                path.display(),
                folder.display()
            );
            ensure!(
                !*resume || book::is_file_or_missing(path),
                "--resume reads the records in --output, and {} is not a regular file",
                path.display()
            );
        }
        let mut inputs = images.clone();
        if let Some(list) = list {
            inputs.extend(book::read_list(list)?);
            ensure!(!inputs.is_empty(), "no input images: {} lists none", list.display());
        }
        // A record names its input by its path, as text: a path that is not
        // UTF-8 would lose bytes, and could then share a record with another
        // (which a resumed run would skip).
        if output.is_some()
            && let Some(path) = inputs.iter().find(|input| input.to_str().is_none())
        {
            bail!("{path:?} is not UTF-8, so a record in --output cannot name it; rename it");
        }
        if *resume {
            // Resumed runs match records by path.
            let mut seen = std::collections::HashSet::new();
            if let Some(twice) = inputs.iter().find(|input| !seen.insert(input.to_string_lossy())) {
                bail!(
                    "--resume matches records by input path, and {} is an input twice",
                    twice.display()
                );
            }
        }
        // The output is read (not yet created or repaired) before the model
        // loads, so a file that is not an output (an input image or list) is
        // refused first. A resumed run reads only the inputs that have no
        // successful record yet, so the others need not exist any more.
        let existing = match output.as_deref() {
            Some(path) => book::read_output(path)?,
            None => Default::default(),
        };
        if let Some(path) = output.as_deref().filter(|_| !*resume) {
            let again = inputs
                .iter()
                .map(|input| input.to_string_lossy())
                .filter(|input| existing.done.contains(input.as_ref()))
                .collect::<std::collections::HashSet<_>>()
                .len();
            if again > 0 {
                note!(
                    "warning: {} already holds records of {again} of these pages; without --resume they run again \
                     and get a second record",
                    path.display()
                );
            }
        }
        let done = if *resume { existing.done } else { Default::default() };
        let held = output
            .as_deref()
            .filter(|path| (*escalate || *resume) && book::is_file_or_missing(path))
            .map(book::Held::open);
        // The model's resolved plan determines which held records can be reused.
        let mut todo_count = 0_usize;
        for input in &inputs {
            if !done.contains(input.to_string_lossy().as_ref()) {
                if !(*resume && held.as_ref().is_some_and(|h| h.contains(input))) {
                    book::check_input(input)?;
                }
                todo_count += 1;
            }
        }
        Ok(Some(Self {
            inputs,
            todo_count,
            options,
            text: *text,
            output: output.clone(),
            held,
            resume: *resume,
            keep_going: *keep_going,
            pipeline,
            adaptive,
            escalate: *escalate,
            progress: *progress,
        }))
    }

    /// `--output`, open for appending, and what it already held; a record
    /// that a crash cut short is removed first. Opened once every other
    /// check has passed.
    fn open_output(&self, check: impl FnOnce(&Existing) -> Result<()>) -> Result<Option<(File, Existing)>> {
        let Some(path) = &self.output else {
            return Ok(None);
        };
        let (file, existing) = book::open_output_checked(path, check)?;
        if existing.cut > 0 {
            note!(
                "{}: removed a last record cut short ({} bytes)",
                path.display(),
                existing.cut
            );
        }
        Ok(Some((file, existing)))
    }
}

/// Slot state in `RunJob::run` for in-order emission and deferred Pass 2 / Pass 3
/// escalation.
pub(crate) enum PageSlot {
    /// Completed page ready to emit once all earlier pages have been emitted.
    Ready(OcrResult),
    /// Pass-1 page queued for deferred escalation.
    NeedsEscalation(OcrResult),
    /// Deferred page error under `--keep-going`.
    Error(anyhow::Error),
}

/// Write one completed or failed page to `sink`, update `summary`, and emit any
/// escalation warning or `--progress` line.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_result<W: std::io::Write>(
    sink: &mut Sink<W>,
    summary: &mut Summary,
    path: &Path,
    page: usize,
    total_pages: usize,
    started: Instant,
    progress: bool,
    result: Result<&OcrResult, &anyhow::Error>,
) -> Result<()> {
    match result {
        Ok(result) => {
            if let Some(error) = &result.escalation_error {
                let kept_label = result.mode.map_or("primary", Mode::label);
                note!(
                    "warning: page {page} ({}): kept the {kept_label}-mode result: {error}",
                    path.display()
                );
            }
            match sink.page(path, page, result) {
                Ok(()) => {
                    summary.done += 1;
                    if progress {
                        let elapsed = started.elapsed().as_secs_f64();
                        let rate = if elapsed > 0.0 {
                            summary.done as f64 * 3600.0 / elapsed
                        } else {
                            0.0
                        };
                        note!(
                            "page {}/{} ({}): {} tokens in {:.2} s ({:.1} pages/hour)",
                            summary.done + summary.failed,
                            total_pages,
                            path.display(),
                            result.output_tokens,
                            result.timings.total_ms / 1000.0,
                            rate
                        );
                    }
                    Ok(())
                }
                Err(error) => {
                    summary.failed += 1;
                    Err(error)
                }
            }
        }
        Err(error) => {
            summary.failed += 1;
            note!("page {page} ({}) failed: {error:#}", path.display());
            sink.error(path, page, error)
        }
    }
}

/// Flush contiguous leading [`PageSlot::Ready`] entries (and [`PageSlot::Error`]
/// entries when `flush_errors` is true) starting at `*next_emit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_leading_slots<W: std::io::Write>(
    slots: &mut [Option<PageSlot>],
    next_emit: &mut usize,
    todo: &[(usize, &PathBuf)],
    sink: &mut Sink<W>,
    summary: &mut Summary,
    started: Instant,
    progress: bool,
    flush_errors: bool,
) -> Result<()> {
    while let Some(slot) = slots.get_mut(*next_emit) {
        let res = match slot.as_ref() {
            Some(PageSlot::Ready(result)) => Ok(result),
            Some(PageSlot::Error(error)) if flush_errors => Err(error),
            _ => break,
        };
        let (page, path) = todo[*next_emit];
        emit_result(sink, summary, path, page, todo.len(), started, progress, res)?;
        *slot = None;
        *next_emit += 1;
    }
    Ok(())
}

/// Count completed Pass-1 pages (`Ready` or `NeedsEscalation`) still buffered
/// in `slots[next_emit..]` behind an unescalated earlier page when an error
/// stops the run before Pass 2.
pub(crate) fn count_buffered_pass1(slots: &[Option<PageSlot>], next_emit: usize) -> usize {
    slots.get(next_emit..).map_or(0, |tail| {
        tail.iter()
            .filter(|s| matches!(s, Some(PageSlot::Ready(_) | PageSlot::NeedsEscalation(_))))
            .count()
    })
}

/// Keep the escalation requests that can reach the output in input order.
pub(crate) fn keep_writable_escalations(slots: &[Option<PageSlot>], next_emit: usize, pending: &mut Vec<usize>) {
    let end = (next_emit..slots.len())
        .find(|&index| slots[index].is_none())
        .unwrap_or(slots.len());
    pending.retain(|&index| index < end);
}

/// Put the first attempts an earlier run held back (`held`, by input path)
/// into the `slots` of their pages, as that run left them: queued for
/// escalation again (`pending_esc`) where `needs_escalation` says so, else
/// ready to write. Returns how many pages were taken over, and how many of
/// them are queued.
pub(crate) fn take_over_held(
    held: &mut std::collections::HashMap<String, OcrResult>,
    todo: &[(usize, &PathBuf)],
    slots: &mut [Option<PageSlot>],
    pending_esc: &mut Vec<usize>,
    needs_escalation: impl Fn(&OcrResult) -> bool,
) -> (usize, usize) {
    let (mut resumed, mut queued) = (0, 0);
    for (index, (_, path)) in todo.iter().enumerate() {
        let Some(result) = held.remove(path.to_string_lossy().as_ref()) else {
            continue;
        };
        resumed += 1;
        slots[index] = Some(if needs_escalation(&result) {
            queued += 1;
            pending_esc.push(index);
            PageSlot::NeedsEscalation(result)
        } else {
            PageSlot::Ready(result)
        });
    }
    (resumed, queued)
}

impl RunJob {
    /// Recognize the inputs that still need it, writing each page as soon
    /// as it is done (or deferring escalation into batched Pass 2 / Pass 3 once
    /// Pass 1 finishes and drops the primary runner), then print the summary.
    /// Fails at the end when a page failed.
    pub(crate) fn run(self, runner: Runner, escalation: Option<DeferredEscalation>, auto_batch: bool) -> Result<()> {
        let resolved = runner.resolved();
        let mut this = book::this_run(
            resolved.mode,
            &runner.precision(),
            resolved.overlay_sha256.as_deref(),
            &self.options,
            book::Kernels::of(resolved),
            self.escalate,
        )
        .with_weights_sha256(resolved.weights_sha256.as_deref())
        .with_packed_tensors_sha256(resolved.packed_tensors_sha256.as_deref());
        if let Some(esc) = escalation.as_ref().filter(|_| resolved.mode == Some(Mode::W4)) {
            let near_mask = esc.rung_config(&esc.near_exact, 1).tuning.kv_q8_layers;
            this = this.with_w4_rereads(esc.fast.is_some(), near_mask);
        }
        let mut taken = book::Taken::default();
        let needs_escalation = |result: &OcrResult| {
            escalation
                .as_ref()
                .is_some_and(|esc| needs_escalation_with_tuning(result, esc.strict_digits))
        };
        let output = self.open_output(|existing| {
            if self.resume
                && let Some(held) = &self.held
            {
                let needed: std::collections::HashSet<&str> = self
                    .inputs
                    .iter()
                    .filter_map(|p| p.to_str())
                    .filter(|p| !existing.done.contains(*p))
                    .collect();
                taken = held.take(&this, |path| needed.contains(path));
                for path in needed {
                    if held.contains(Path::new(path)) && taken.results.get(path).is_none_or(&needs_escalation) {
                        book::check_input(Path::new(path))?;
                    }
                }
            }
            Ok(())
        })?;
        let (file, existing) = output.map_or((None, None), |(file, existing)| (Some(file), Some(existing)));
        let done = existing.as_ref().filter(|_| self.resume).map(|existing| &existing.done);

        if let Some(existing) = existing.as_ref().filter(|_| self.resume)
            && let Some(warning) = book::resume_warning(existing, &this)
        {
            note!("warning: {warning}");
        }
        if let Some(existing) = existing.as_ref().filter(|_| self.resume && self.escalate)
            && let Some(warning) = book::escalation_warning(existing)
        {
            note!("warning: {warning}");
        }
        // (input index, path) of every page that still needs a record.
        let todo: Vec<(usize, &PathBuf)> = self
            .inputs
            .iter()
            .enumerate()
            .filter(|(_, path)| done.is_none_or(|done| !done.contains(path.to_string_lossy().as_ref())))
            .collect();
        let mut summary = Summary {
            skipped: self.inputs.len() - todo.len(),
            ..Summary::default()
        };
        let mut sink = Sink::new(std::io::stdout().lock(), file, self.text, Some(self.options.clone()));
        let mut failure = None;
        let options = &self.options;
        let started = Instant::now();
        let mut slots: Vec<Option<PageSlot>> = (0..todo.len()).map(|_| None).collect();
        let mut next_emit = 0_usize;
        let mut pending_esc: Vec<usize> = Vec::new();
        // A page queued for escalation has no final record until the run's
        // end, and records are written in input order, so it and every page
        // that finishes behind it are saved beside the output as they finish
        // (`book::Held`). A resumed run takes them over instead of reading
        // their pages again, so a run that is killed loses none of them.
        let save_waiting = self.held.is_some();
        let held = std::cell::RefCell::new(self.held);
        if self.resume && save_waiting {
            let (resumed, queued) = take_over_held(
                &mut taken.results,
                &todo,
                &mut slots,
                &mut pending_esc,
                needs_escalation,
            );
            if resumed > 0 {
                note!(
                    "resume: took over {resumed} finished page(s) an earlier run held back ({queued} queued for escalation)"
                );
            }
            if taken.unused > 0 {
                note!(
                    "warning: {} held page(s) ran otherwise than this run or cannot be read; they run again",
                    taken.unused
                );
            }
        }
        // The pages still to read, as indices into `todo` (and `slots`).
        let remaining: Vec<usize> = (0..todo.len()).filter(|&index| slots[index].is_none()).collect();
        let paths: Vec<&PathBuf> = remaining.iter().map(|&index| todo[index].1).collect();
        // The output could not be written: nothing more is written to it.
        let mut write_failed = false;
        // An emitted error line does not settle a saved OCR result for that input.
        let mut error_records = std::collections::HashSet::new();
        summary.not_run = remaining.len();
        let run_result = {
            let on_page = |index: usize, result: Result<OcrResult>| {
                let Some(&index) = remaining.get(index) else {
                    return ControlFlow::Continue(());
                };
                summary.not_run -= 1;
                let (page, path) = todo[index];
                match result {
                    Ok(result) => {
                        print_tuning(&result);
                        if needs_escalation(&result) {
                            let mode_label = result.mode.map_or("primary", Mode::label);
                            if result.finish_reason == falcon_ocr::FinishReason::Repetition {
                                note!(
                                    "page {page} ({}): the repetition stop ended it in {mode_label} mode after {} tokens; queuing for escalation",
                                    path.display(),
                                    result.output_tokens
                                );
                            } else if let Some(digits) = result.low_margin_digits.filter(|&d| d > 0) {
                                note!(
                                    "page {page} ({}): {digits} low-margin digits in {mode_label} output after {} tokens; queuing for escalation",
                                    path.display(),
                                    result.output_tokens
                                );
                            } else {
                                note!(
                                    "page {page} ({}): premature EOS coverage in {mode_label} output after {} tokens; queuing for escalation",
                                    path.display(),
                                    result.output_tokens
                                );
                            }
                            if let Some(held) = held.borrow_mut().as_mut() {
                                held.hold(path, page, &result, Some(options));
                            }
                            if let Some(slot) = slots.get_mut(index) {
                                *slot = Some(PageSlot::NeedsEscalation(result));
                            }
                            pending_esc.push(index);
                            return ControlFlow::Continue(());
                        }
                        if let Some(slot) = slots.get_mut(index) {
                            *slot = Some(PageSlot::Ready(result));
                        }
                        if let Err(error) = flush_leading_slots(
                            &mut slots,
                            &mut next_emit,
                            &todo,
                            &mut sink,
                            &mut summary,
                            started,
                            self.progress,
                            self.keep_going,
                        ) {
                            write_failed = true;
                            failure = Some(error.context("write the output"));
                            return ControlFlow::Break(());
                        }
                        // Still behind a page queued for escalation: save it.
                        if let Some(held) = held.borrow_mut().as_mut()
                            && let Some(Some(PageSlot::Ready(result))) = slots.get(index)
                        {
                            held.hold(path, page, result, Some(options));
                        }
                        ControlFlow::Continue(())
                    }
                    Err(error) if self.keep_going => {
                        error_records.insert(index);
                        if let Some(slot) = slots.get_mut(index) {
                            *slot = Some(PageSlot::Error(error));
                        }
                        if let Err(write_err) = flush_leading_slots(
                            &mut slots,
                            &mut next_emit,
                            &todo,
                            &mut sink,
                            &mut summary,
                            started,
                            self.progress,
                            true,
                        ) {
                            write_failed = true;
                            failure = Some(write_err.context("write the output"));
                            return ControlFlow::Break(());
                        }
                        ControlFlow::Continue(())
                    }
                    Err(error) => {
                        write_failed |= flush_leading_slots(
                            &mut slots,
                            &mut next_emit,
                            &todo,
                            &mut sink,
                            &mut summary,
                            started,
                            self.progress,
                            false,
                        )
                        .is_err();
                        summary.failed += 1;
                        failure = Some(error.context(format!("recognize {}", path.display())));
                        ControlFlow::Break(())
                    }
                }
            };
            let on_waiting = |index: usize, result: &OcrResult| {
                if let Some(held) = held.borrow_mut().as_mut() {
                    let (page, path) = todo[remaining[index]];
                    held.hold(path, page, result, Some(options));
                }
            };
            match (&self.adaptive, &self.pipeline) {
                // Every page was taken over from the held file.
                _ if paths.is_empty() => Ok(()),
                // run_settings already applied the adaptive routing options.
                (_, pipeline) if save_waiting => {
                    runner.recognize_files_saving_waiting(&paths, options, pipeline.as_ref(), on_page, on_waiting)
                }
                (Some(adaptive), _) => runner.recognize_files_adaptive(&paths, options, adaptive, on_page),
                (None, Some(pipeline)) => runner.recognize_files_pipelined(&paths, options, pipeline, on_page),
                (None, None) => runner.recognize_files_streaming(&paths, options, on_page),
            }
        };
        // A run that stopped outside a page's callback still has its finished
        // pages buffered in `slots`: they are written below before it fails.
        if let Err(error) = run_result
            && failure.is_none()
        {
            failure = Some(error);
        }
        // Always flush any contiguous leading Ready pages before checking `failure`.
        if !write_failed
            && let Err(error) = flush_leading_slots(
                &mut slots,
                &mut next_emit,
                &todo,
                &mut sink,
                &mut summary,
                started,
                self.progress,
                false,
            )
        {
            write_failed = true;
            failure.get_or_insert(error.context("write the output"));
        }
        // A fail-fast error leaves a gap in the output. Reread queued pages
        // before that gap and keep later attempts for resume.
        keep_writable_escalations(&slots, next_emit, &mut pending_esc);
        if !write_failed
            && !pending_esc.is_empty()
            && let Some(esc) = escalation
        {
            if failure.is_some() {
                note!(
                    "note: the run failed; rereading the {} page(s) queued for escalation so the finished pages are written",
                    pending_esc.len()
                );
            }
            // Free primary model weights, sessions, and spin teams before loading Rung 1 / Rung 2.
            let fixed_batch = (!auto_batch).then_some(runner.config().batch_size);
            drop(runner);
            esc.run_batched(
                &todo,
                options,
                self.pipeline.as_ref(),
                fixed_batch,
                &mut slots,
                &pending_esc,
            );
        }
        if !write_failed
            && let Err(error) = flush_leading_slots(
                &mut slots,
                &mut next_emit,
                &todo,
                &mut sink,
                &mut summary,
                started,
                self.progress,
                true,
            )
        {
            write_failed = true;
            failure.get_or_insert(error.context("write the output"));
        }
        let buffered = count_buffered_pass1(&slots, next_emit);
        match held.into_inner() {
            // Every held page has its record: the held file has done its job.
            Some(held) if buffered == 0 && !write_failed => {
                let written = existing.as_ref().map(|existing| &existing.done);
                let inputs: std::collections::HashSet<&str> = todo[..next_emit]
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !error_records.contains(index))
                    .filter_map(|(_, (_, input))| input.to_str())
                    .collect();
                held.finish(|path| written.is_some_and(|written| written.contains(path)) || inputs.contains(path));
            }
            Some(held) if buffered > 0 && write_failed && held.saving() => note!(
                "note: {buffered} finished page(s) were not written; --resume reuses saved attempts and retries remaining pages"
            ),
            Some(held) if buffered > 0 && held.saving() => note!(
                "note: {buffered} finished page(s) are not in the output; {} keeps them for --resume",
                held.path().display()
            ),
            _ if buffered > 0 => note!("note: {buffered} finished page(s) were not written to the output"),
            _ => {}
        }
        summary.seconds = started.elapsed().as_secs_f64();
        note!("{summary}");
        if let Some(error) = failure {
            return Err(error);
        }
        ensure!(summary.failed == 0, "{} of {} pages failed", summary.failed, todo.len());
        Ok(())
    }
}

/// The decode-thread tuner's choice, on the page that carries it.
pub(crate) fn print_tuning(result: &OcrResult) {
    if let Some(tuning) = &result.decode_tuning {
        note!("{tuning}");
    }
}

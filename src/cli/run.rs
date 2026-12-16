//! `focr run`: option validation before the model loads, then the run
//! itself, which writes each page in input order as soon as it can
//! (`slots.rs`, into the sink).
use std::{
    collections::HashSet,
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use anyhow::{Result, bail, ensure};

use super::{
    args::{Format, Usage},
    escalate::DeferredEscalation,
    input::{self, Inputs, PipedPage},
    run_args::RunArgs,
    sink::{self, Out, Sink, StdoutClosed, Streams, Target},
    streams,
    ui::{self, Status, Stream, Tokens},
};
use crate::{
    AdaptivePipeline, GenerationOptions, MaxDimension, Mode, OcrResult, Pipeline, Runner, RunnerConfig,
    book::{self, Existing, Summary},
    runner::{ControlFlow, Progress, escalate::needs_escalation_with_tuning},
};

mod respelled;
/// The slots that keep a run's pages in input order until they are written.
pub(super) mod slots;

use slots::{PageSlot, Report, flush_leading_slots, keep_writable_escalations, print_tuning, take_over_held};

/// What a `run` command asks of every page and of the page pipeline: its
/// generation options (checked by `RunJob::new`), `--pipeline` and
/// `--adaptive`.
pub(crate) type RunSettings = (GenerationOptions, Option<Pipeline>, Option<AdaptivePipeline>);

/// Resolve [`GenerationOptions`], [`Pipeline`], and [`AdaptivePipeline`] for `run`.
pub(crate) fn run_settings(run: &RunArgs) -> Result<RunSettings> {
    let RunArgs {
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
    } = run;
    if *adaptive
        && let Some(dim) = max_dimension
        && *dim != MaxDimension::Adaptive
    {
        bail!(Usage(format!(
            "--adaptive already selects --max-dimension adaptive; drop --max-dimension {dim}"
        )));
    }
    let mut options = GenerationOptions {
        max_new_tokens: max_new_tokens.unwrap_or(8192),
        min_dimension: *min_dimension,
        // Without an explicit cap, long pages get what the context leaves.
        fit_budget: max_new_tokens.is_none(),
        crop_margins: *crop_margins,
        prune_patches: *prune_patches,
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
        return Ok((options, Some(adaptive_cfg.pipeline), Some(adaptive_cfg)));
    }
    let pipeline = pipeline.then_some(Pipeline {
        prefill_threads: *prefill_threads,
    });
    Ok((options, pipeline, None))
}

/// Refuse, before the model loads, options that no page can run with: a
/// size that does not fit ([`check_sizes`]) or what
/// [`GenerationOptions::validate`] refuses. Recognition and the `eval`
/// commands that run pages all ask it of theirs.
pub(crate) fn check_options(options: &GenerationOptions) -> Result<()> {
    check_sizes(options)?;
    options.validate()
}

/// Refuse, as a [`Usage`] error in the flags' words, a --min-dimension or
/// a --crop-margins padding that does not fit the smallest maximum
/// dimension a page of `options` runs at
/// ([`GenerationOptions::smallest_cap`]): the --max-dimension cap, or the
/// resolution router's smallest size. The flags' own ranges are their
/// parsers'.
pub(crate) fn check_sizes(options: &GenerationOptions) -> Result<()> {
    let smallest = options.smallest_cap();
    let cap = if options.route {
        format!("{smallest}, the smallest size the resolution router runs a page at")
    } else {
        format!("the --max-dimension cap {smallest}")
    };
    let min = options.min_dimension;
    ensure!(
        min <= smallest,
        Usage(format!("--min-dimension {min} must be at most {cap}"))
    );
    if let Some(pad) = options.crop_margins {
        ensure!(
            pad < smallest,
            Usage(format!(
                "--crop-margins={pad} must be below {cap}: a larger padding never crops a page that runs there"
            ))
        );
    }
    Ok(())
}

/// The warning of a resumed run none of whose `inputs` has one of the
/// successful records `done` of the records file `records`, when it has
/// some: as `--resume` compares paths as written, `./p.png` misses the
/// record of `p.png`, and every page runs again. It names a recorded path
/// (one with the first input's file name when there is one) and that input.
pub(crate) fn unmatched_resume<T>(records: &Path, done: &book::Pages<T>, inputs: &[PathBuf]) -> Option<String> {
    let first = inputs.first()?;
    if inputs
        .iter()
        .any(|input| done.contains(input.to_string_lossy().as_ref()))
    {
        return None;
    }
    let named = |path: &&String| Path::new(path.as_str()).file_name() == first.file_name();
    let recorded = done.iter().filter(named).min().or_else(|| done.iter().min())?;
    let held = match done.len() {
        1 => format!("whose one successful record names {recorded}"),
        count => format!("whose {count} successful records name other paths, such as {recorded}"),
    };
    Some(format!(
        "none of the inputs has a record in {}, {held} (this run reads {}); --resume compares paths as \
         written, so every page runs",
        records.display(),
        first.display()
    ))
}

/// A `run` command checked before the model loads: its options and inputs.
pub(crate) struct RunJob {
    /// Ordered input image paths.
    pub(crate) inputs: Vec<PathBuf>,
    /// The image read from stdin, decoded: then the only input.
    page: Option<PipedPage>,
    /// Number of inputs remaining after `--resume` skips completed records.
    pub(crate) todo_count: usize,
    /// Validated per-page generation options.
    pub(crate) options: GenerationOptions,
    /// What the display shows of each page.
    format: Format,
    /// Where the display is, checked.
    target: Target,
    /// `--records` ([`RunJob::open_records`]).
    pub(crate) records: Option<PathBuf>,
    /// What the `--records` file held when `new` read it, which
    /// [`RunJob::open_records`] opens it from without reading it again.
    existing: Existing,
    /// Recovery records inspected before source image validation.
    held: Option<book::Held>,
    /// Skip inputs already completed in `--records`.
    pub(crate) resume: bool,
    /// Record per-page failures and continue recognizing subsequent pages.
    pub(crate) keep_going: bool,
    /// Overlapped prefill/decode pipeline configuration (`--adaptive`'s
    /// too, whose routing `options` carries).
    pub(crate) pipeline: Option<Pipeline>,
    /// Unified adaptive routing + pipeline configuration.
    pub(crate) adaptive: Option<AdaptivePipeline>,
    /// Reread loop/low-margin/truncated pages on higher precision rungs.
    pub(crate) escalate: bool,
}

impl RunJob {
    /// The job of `run`, showing each page in `format`, after reading the
    /// inputs ([`input::collect`], which reads stdin for `-` and decodes an
    /// image there) and checking the flags, the display ([`Target::new`],
    /// which is not the held file either) and that every input file it
    /// will read (under `--resume`, those without a successful record) is
    /// a readable PNG or JPEG file. Inputs and flags that cannot go
    /// together are [`Usage`] errors. Nothing is written. The runner's
    /// configuration is checked before, with the other commands'
    /// ([`check_runner_request`](super::preflight::check_runner_request)).
    pub(crate) fn new(run: &RunArgs, config: &RunnerConfig, format: Format) -> Result<Self> {
        let (options, pipeline, adaptive) = run_settings(run)?;
        let RunArgs {
            records,
            resume,
            keep_going,
            escalate,
            ..
        } = run;
        check_options(&options)?;
        ensure!(
            !*escalate || config.repetition_stop,
            Usage(
                "--escalate rereads the pages that the repetition stop ended; drop --stop-repetition=false".to_owned()
            )
        );
        if let Some(path) = records.as_deref() {
            ensure!(!path.is_dir(), "--records {} is a directory", path.display());
            // The file itself is opened, and created, after the model loads;
            // a file that cannot exist there would only fail then. A link to
            // a missing file in a folder that exists passes: the open creates
            // the file (`book::open_output_checked`).
            sink::check_creatable("--records", path)?;
            // The held file's names, five and eight bytes longer
            // (`book::held_candidates`), are not checked: a run that holds
            // no page never needs them, and one that cannot create the held
            // file loses only the saving of its held pages, with a warning
            // (`book::Held::open`), and a later --resume reads those pages
            // again.
            ensure!(
                !*resume || book::is_file_or_missing(path),
                "--resume reads the --records file, and {} is not a regular file",
                path.display()
            );
        }
        let Inputs { paths: inputs, page } = input::collect(run)?;
        // The inputs complete the run's files: stderr and stdout as the
        // display are none of them, nor their page files, before the held
        // lines are written and anything is looked up.
        if page.is_none() {
            let pages = run.output_dir.as_deref().map(|dir| (dir, format));
            streams::know_inputs(&inputs, pages)?;
        }
        streams::complete(run.output.is_none() && run.output_dir.is_none())?;
        if let Some(origin) = page.as_ref().map(|page| page.origin) {
            ensure!(
                !*escalate,
                Usage(format!(
                    "--escalate rereads a page from its file, and the image on {origin} has none; save it to a file"
                ))
            );
            ensure!(
                !*resume,
                Usage(format!(
                    "--resume matches records by input path, and the image on {origin} has none; save it to a file"
                ))
            );
        }
        let target = Target::new(
            run,
            &inputs,
            page.as_ref().map(|page| page.origin),
            format,
            Streams::of_process(),
        )?;
        // A record names its input by its path, as text: a path that is not
        // UTF-8 would lose bytes, and could then share a record with another
        // (which a resumed run would skip).
        if records.is_some()
            && let Some(path) = inputs.iter().find(|input| input.to_str().is_none())
        {
            bail!(Usage(format!(
                "{path:?} is not UTF-8, so a record in --records cannot name it; rename it"
            )));
        }
        if *resume {
            // Records are matched to inputs by the path as written, not by
            // file: a record holds only that text, a skipped input need
            // not exist any more, and the identity of a recorded path is
            // read now, when it may name another file than the one that ran.
            let mut seen = HashSet::new();
            if let Some(twice) = inputs.iter().find(|input| !seen.insert(input.to_string_lossy())) {
                bail!(Usage(format!(
                    "--resume matches records by input path, and {} is an input twice",
                    twice.display()
                )));
            }
        }
        // The records file is read (not yet created or repaired) before the
        // model loads, so a file that holds no records (an input image or
        // list) is refused first. A resumed run reads only the inputs that
        // have no successful record yet, so the others need not exist any more.
        let existing = match records.as_deref() {
            Some(path) => book::read_output(path)?,
            None => Default::default(),
        };
        // Inputs recorded under another name are named; otherwise a run
        // whose inputs match no record says so.
        if *resume
            && let Some(path) = records.as_deref()
            && let Some(warning) = respelled::respelled_inputs(path, &existing.done, &inputs)
                .or_else(|| unmatched_resume(path, &existing.done, &inputs))
        {
            warning!("{warning}");
        }
        // With or without --resume: either way the run would replace the
        // file of a page the records say is done.
        if let Some(path) = records.as_deref() {
            let runs = |input: &Path| !(*resume && existing.done.contains(input.to_string_lossy().as_ref()));
            target.check_recorded(&inputs, runs, path, &existing.done, format)?;
        }
        // Said here, from the records read before the model loads, so that
        // a resumed run with a record of every input, which loads none,
        // says it too. It counts the inputs this run skips, not the records
        // of other pages.
        let unescalated = records
            .as_ref()
            .filter(|_| *resume && *escalate)
            .and_then(|_| book::escalation_warning(&existing.of_inputs(&inputs)));
        if let Some(path) = records.as_deref().filter(|_| !*resume) {
            let again = inputs
                .iter()
                .map(|input| input.to_string_lossy())
                .filter(|input| existing.done.contains(input.as_ref()))
                .collect::<std::collections::HashSet<_>>()
                .len();
            if again > 0 {
                warning!(
                    "{} already holds records of {again} of these pages; without --resume they run again \
                     and get a second record",
                    path.display()
                );
            }
        }
        // Every run with a regular records file saves the finished pages
        // that wait behind an unfinished earlier one (a batch, the page
        // pipeline, a page queued for escalation): a book's first run is
        // killed as easily as a resumed one. A run that holds nothing never
        // creates the file ([`book::Held::hold`] does). Only a resumed run
        // takes held first attempts over, and only of its inputs that lack
        // a successful record; of every other page the file keeps the path.
        let wanted: HashSet<&str> = inputs
            .iter()
            .filter(|_| *resume)
            .filter_map(|input| input.to_str())
            .filter(|input| !existing.done.contains(input))
            .collect();
        let held = records
            .as_deref()
            .filter(|path| book::is_file_or_missing(path))
            .map(|path| book::Held::open_keeping(path, |page| wanted.contains(page)));
        // The held file this run would save its pages in, the one
        // `Held::open` chose, is no display file.
        if let Some(held) = &held {
            target.check_loaded(&[held.path().to_owned()], "the file that keeps held pages for --resume")?;
            // Held results are matched to inputs by the path as written,
            // as records are; one held under another spelling is named.
            if *resume && let Some(warning) = respelled::respelled_held(held, &existing.done, &inputs) {
                warning!("{warning}");
            }
        }
        // An input with a held result under --resume is not checked here: a
        // usable held result is written without reading the page, so its
        // file need not exist any more, and whether the result is usable is
        // known only from the loaded runner's plan (`book::Run`). The run
        // checks such an input once the plan is known, where its held result
        // cannot be used (`RunJob::run`), so a missing one fails after the
        // model loads.
        let mut todo_count = 0_usize;
        for input in &inputs {
            if !(*resume && existing.done.contains(input.to_string_lossy().as_ref())) {
                // A page from stdin was decoded already, and is no file.
                if page.is_none() && !(*resume && held.as_ref().is_some_and(|h| h.contains(input))) {
                    book::check_input(input)?;
                }
                todo_count += 1;
            }
        }
        if let Some(warning) = unescalated {
            warning!("{warning}");
        }
        Ok(Self {
            inputs,
            page,
            todo_count,
            options,
            format,
            target,
            records: records.clone(),
            existing,
            held,
            resume: *resume,
            keep_going: *keep_going,
            pipeline,
            adaptive,
            escalate: *escalate,
        })
    }

    /// Whether the run reads no page: `--resume` found a successful record
    /// of every input. It then ends with its summary ([`RunJob::skip`]),
    /// and no model is looked up, downloaded or loaded.
    pub(crate) fn reads_nothing(&self) -> bool {
        self.todo_count == 0
    }

    /// End a run that reads no page ([`RunJob::reads_nothing`]): the
    /// summary, every page skipped. A held file whose pages all have their
    /// records has done its job and goes, as at the end of a run that reads
    /// pages ([`book::Held::finish`]).
    pub(crate) fn skip(self) {
        if let Some(held) = self.held {
            held.finish(|path| self.existing.done.contains(path));
        }
        note!(
            "{}",
            Summary {
                skipped: self.inputs.len(),
                ..Summary::default()
            }
        );
    }

    /// `--records`, open for appending; a record that a crash cut short is
    /// removed first. Opened once every other check has passed, from what
    /// [`RunJob::new`] read, which `check` validates.
    fn open_records(&self, check: impl FnOnce(&Existing) -> Result<()>) -> Result<Option<File>> {
        let Some(path) = &self.records else {
            return Ok(None);
        };
        let file = book::open_output_checked(path, &self.existing, check)?;
        if self.existing.cut > 0 {
            warning!(
                "{}: removed a last record cut short ({} bytes)",
                path.display(),
                self.existing.cut
            );
        }
        Ok(Some(file))
    }

    /// Refuse a display that would replace one of `loaded`, the files the
    /// run loads ([`Target::check_loaded`]), and a `--records` file that is
    /// one of them: a file with no record in it (an empty config file, an
    /// empty file at a draft head's name, a config file not created yet)
    /// passes as an empty records file, and a record appended to it would
    /// break it.
    pub(crate) fn check_loaded(&self, loaded: &[PathBuf]) -> Result<()> {
        let loaded = sink::protect(loaded, "a file the run loads");
        self.target.check_protected(&loaded)?;
        if let Some(records) = &self.records
            && let Some(other) = loaded.get(&sink::identity(records))
        {
            bail!(
                "--records {} is {other}, which records would be appended to",
                records.display()
            );
        }
        Ok(())
    }

    /// What the run reads and where its text goes, as the banner's second
    /// row says it: `scans/page-0001.png -> stdout`, `12 pages -> out/`,
    /// `<stdin> -> book.txt`. Paths are given in full.
    pub(crate) fn flow(&self) -> String {
        let inputs = match self.inputs.as_slice() {
            [input] => input.display().to_string(),
            inputs => format!("{} pages", ui::count(inputs.len() as u64)),
        };
        format!("{inputs} -> {}", self.target.name())
    }

    /// Whether `runner` can write each page's text to the terminal as it
    /// decodes: text on a terminal's stdout, from a run that never revises
    /// a page's text or interleaves pages, so the tokens as they come are
    /// the page's own. That rules out routing (its safety net reruns a
    /// page), escalation (`escalates`; another runner rereads pages) and a
    /// batch size above 1; `--pipeline` at batch size 1 only prefills the
    /// next page while one decodes.
    fn streams(&self, runner: &Runner, escalates: bool) -> bool {
        self.format == Format::Text
            && self.target.is_terminal()
            && !self.options.route
            && !escalates
            && runner.config().batch_size == 1
    }
}

impl RunJob {
    /// Recognize the inputs that still need it, writing each page as soon
    /// as it is done (or deferring escalation into batched Pass 2 / Pass 3 once
    /// Pass 1 finishes and drops the primary runner), then print the summary.
    /// `status` shows the run as it goes, and is cleared before the summary;
    /// on a terminal, the pages' text streams through it when the run
    /// allows ([`RunJob::streams`]). Fails at the end when a page failed.
    pub(crate) fn run(
        mut self,
        mut runner: Runner,
        escalation: Option<DeferredEscalation>,
        auto_batch: bool,
        mut status: Status,
    ) -> Result<()> {
        let streams = self.streams(&runner, escalation.is_some());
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
        // Out of the job, so that taking its first attempts can move them.
        let mut held_file = self.held.take();
        let file = self.open_records(|existing| {
            if self.resume
                && let Some(held) = held_file.as_mut()
            {
                let needed: std::collections::HashSet<&str> = self
                    .inputs
                    .iter()
                    .filter_map(|p| p.to_str())
                    .filter(|p| !existing.done.contains(p))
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
        let existing = file.as_ref().map(|_| &self.existing);
        let done = existing.as_ref().filter(|_| self.resume).map(|existing| &existing.done);

        // Of the inputs this run skips, not the records of other pages.
        if let Some(existing) = existing.as_ref().filter(|_| self.resume)
            && let Some(warning) = book::resume_warning(&existing.of_inputs(&self.inputs), &this)
        {
            warning!("{warning}");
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
        let save_waiting = held_file.is_some();
        let held = std::cell::RefCell::new(held_file);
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
                warning!(
                    "{} held page(s) ran otherwise than this run or cannot be read; they run again",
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
        // The pages, by slot, that finished while an earlier page still ran.
        let mut waited = vec![false; todo.len()];
        summary.not_run = remaining.len();
        // A page taken over from the held file is written without decoding,
        // and the text streamed is that of the page decoding.
        let streams = streams && remaining.len() == todo.len();
        let mut report = Report {
            single: self.inputs.len() == 1 && todo.len() == 1,
            streamed: streams,
            line: None,
            headers: Vec::new(),
        };
        // A run of several text pages on a terminal has a dim header on
        // stderr before each page's text: the stream writes it as the text
        // starts, and otherwise the report as the page is written.
        let headers: Vec<String> = match (self.format, self.target.is_terminal(), todo.len()) {
            (Format::Text, true, total) if total > 1 => (todo.iter().enumerate())
                .map(|(index, (_, path))| ui::page_header(index + 1, total, path))
                .collect(),
            _ => Vec::new(),
        };
        let progress = match streams {
            true => Some(Progress::streaming()),
            false => status.drawn().then(Progress::counting),
        };
        let progress = progress.map(Arc::new);
        if let Some(progress) = &progress {
            // Observing the accepted tokens never changes them.
            runner.set_progress(Some(Arc::clone(progress)));
            status.pages(Arc::clone(progress), remaining.len(), runner.config().batch_size == 1);
        }
        // The display opens after the records file, whose checks can still
        // refuse the run, and holds no lock on stdout between pages.
        let out = match progress.filter(|_| streams) {
            Some(progress) => {
                let tokens = Tokens::new(runner.tokenizer().clone());
                Out::Streamed(status.stream(Stream::new(progress, tokens, headers, todo.len())))
            }
            None => {
                report.headers = headers;
                self.target.open()?
            }
        };
        let mut sink = Sink::new(out, self.format, file, Some(self.options.clone()));
        let run_result = {
            let mut on_page = |index: usize, result: Result<OcrResult>| {
                let Some(&index) = remaining.get(index) else {
                    return ControlFlow::Continue(());
                };
                status.page_finished();
                summary.not_run -= 1;
                let (page, path) = todo[index];
                match result {
                    Ok(result) => {
                        print_tuning(&result);
                        if needs_escalation(&result) {
                            let mode_label = result.mode.map_or("primary", Mode::label);
                            let label = ui::page_label(index + 1, todo.len(), path);
                            if result.finish_reason == crate::FinishReason::Repetition {
                                note!(
                                    "{label}: the repetition stop ended it in {mode_label} mode after {} tokens; queuing for escalation",
                                    result.output_tokens
                                );
                            } else if let Some(digits) = result.low_margin_digits.filter(|&d| d > 0) {
                                note!(
                                    "{label}: {digits} low-margin digits in {mode_label} output after {} tokens; queuing for escalation",
                                    result.output_tokens
                                );
                            } else {
                                note!(
                                    "{label}: premature EOS coverage in {mode_label} output after {} tokens; queuing for escalation",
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
                            &mut report,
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
                            &mut report,
                            true,
                        ) {
                            write_failed = true;
                            failure = Some(write_err.context("write the output"));
                            return ControlFlow::Break(());
                        }
                        ControlFlow::Continue(())
                    }
                    Err(error) => {
                        let written = flush_leading_slots(
                            &mut slots,
                            &mut next_emit,
                            &todo,
                            &mut sink,
                            &mut summary,
                            &mut report,
                            false,
                        );
                        write_failed |= written.is_err();
                        summary.failed += 1;
                        failure = Some(match written {
                            // With stdout gone, nothing more is written, this
                            // failure included.
                            Err(closed) if StdoutClosed::caused(&closed) => closed,
                            _ => error.context(format!("recognize {}", path.display())),
                        });
                        ControlFlow::Break(())
                    }
                }
            };
            // A page that finishes behind an earlier one waits in the runner
            // until that one is handed over: it is saved in the held file,
            // and marked finished, so that a run that stops counts it.
            let on_waiting = |index: usize, result: &OcrResult| {
                waited[remaining[index]] = true;
                if let Some(held) = held.borrow_mut().as_mut() {
                    let (page, path) = todo[remaining[index]];
                    held.hold(path, page, result, Some(options));
                }
            };
            match (&self.pipeline, self.page) {
                // The one page, from stdin: the options carry the routing and
                // adaptive choices, and one page has nothing to overlap or
                // batch. Whether to go on after it does not arise.
                (_, Some(page)) => {
                    let _ = on_page(0, runner.recognize_source(page.source, page.decode_ms, options));
                    Ok(())
                }
                // Every page was taken over from the held file.
                _ if paths.is_empty() => Ok(()),
                // The streaming or pipelined run (run_settings already applied
                // the adaptive routing options and pipeline), which observes
                // the pages that wait.
                (pipeline, None) => {
                    runner.recognize_files_saving_waiting(&paths, options, pipeline.as_ref(), on_page, on_waiting)
                }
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
                &mut report,
                false,
            )
        {
            write_failed = true;
            failure.get_or_insert(error.context("write the output"));
        }
        // A closed stdout ends the run without another word: no escalation,
        // no notes, no summary.
        if let Some(closed) = failure.take_if(|error| StdoutClosed::caused(error)) {
            return Err(closed);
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
            status.spin(match pending_esc.len() {
                1 => "escalate · 1 page".to_owned(),
                pages => format!("escalate · {} pages", ui::count(pages as u64)),
            });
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
                &mut report,
                true,
            )
        {
            write_failed = true;
            failure.get_or_insert(error.context("write the output"));
        }
        if let Some(closed) = failure.take_if(|error| StdoutClosed::caused(error)) {
            return Err(closed);
        }
        // The run's last lines follow the status line, not above it.
        drop(status);
        // What the held file holds of each unwritten page, not whether it
        // can still be written: a page that was next to be written was never
        // held.
        let held = held.into_inner();
        let keeps = |slot: usize| held.as_ref().is_some_and(|held| held.keeps(todo[slot].0, todo[slot].1));
        let unwritten = slots::settle(&mut summary, &slots, next_emit, &waited, keeps);
        match held {
            // Every held page has its record: the held file has done its job,
            // but for the pages whose last record, this run's included, is a
            // failure, which a later --resume takes over from it.
            Some(held) if summary.unwritten == 0 && !write_failed => {
                let none = book::Pages::default();
                let before = existing.map_or(&none, |existing| &existing.done);
                let pages = slots::pages_after(before, &todo[..next_emit], &error_records);
                held.finish(|path| pages.contains(path));
            }
            held => {
                let held = held.as_ref().map(book::Held::path);
                if let Some(warning) = slots::unwritten_warning(unwritten.kept, unwritten.lost, held) {
                    warning!("{warning}");
                }
            }
        }
        summary.seconds = started.elapsed().as_secs_f64();
        // A run of one page ends with that page's line (none when it
        // failed: the error says so); a run of several with the summary.
        match report.line.take() {
            Some(line) => report.say(&line),
            None if report.single => {}
            None => note!("{summary}"),
        }
        if let Some(error) = failure {
            return Err(error);
        }
        ensure!(summary.failed == 0, "{} of {} pages failed", summary.failed, todo.len());
        Ok(())
    }
}

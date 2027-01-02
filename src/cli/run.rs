//! `focr run`: generation options and one decoded image, then its text or
//! JSON result on stdout.
use std::{io::IsTerminal, sync::Arc};

use anyhow::{Context, Result, ensure};

use super::{
    args::{Format, Usage},
    input::{self, Input},
    run_args::RunArgs,
    sink,
    ui::{self, Status, Stream},
};
use crate::{FinishReason, GenerationOptions, MaxDimension, Runner, runner::Progress};

/// Resolve the generation options of `run`.
pub(crate) fn run_settings(run: &RunArgs) -> Result<GenerationOptions> {
    let mut options = GenerationOptions {
        max_new_tokens: run.max_new_tokens.unwrap_or(8192),
        min_dimension: run.min_dimension,
        // Without an explicit cap, the page gets what the context leaves.
        fit_budget: run.max_new_tokens.is_none(),
        crop_margins: run.crop_margins,
        prune_patches: run.prune_patches,
        ..GenerationOptions::default()
    };
    run.max_dimension
        .unwrap_or(MaxDimension::Fixed(1536))
        .apply(&mut options);
    Ok(options)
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

/// A recognition command's image and options, checked before model loading.
pub(crate) struct RunJob {
    /// Its decoded image and input name.
    input: Input,
    /// The generation options.
    options: GenerationOptions,
    /// Text or the full JSON result on stdout.
    format: Format,
}

impl RunJob {
    /// Resolve the options and decode the input before model loading.
    pub(crate) fn new(run: &RunArgs, format: Format) -> Result<Self> {
        let options = run_settings(run)?;
        check_options(&options)?;
        let input = input::collect(run)?;
        Ok(Self { input, options, format })
    }

    /// The format, input and destination on the banner's second row.
    pub(crate) fn flow(&self) -> String {
        ui::row(
            self.format.name(),
            format_args!("{} → stdout", self.input.path.display()),
        )
    }

    /// Recognize the image and write its text or JSON result, then show
    /// the summary. Text streams to a terminal when routing cannot
    /// replace an earlier attempt's text.
    pub(crate) fn run(self, mut runner: Runner, mut status: Status) -> Result<()> {
        let mut options = self.options;
        if runner.has_unified_routing() && !options.route {
            MaxDimension::Auto.apply(&mut options);
        }
        let streaming = self.format == Format::Text
            && std::io::stdout().is_terminal()
            && !options.route
            && !runner.has_unified_routing();
        let progress = if streaming {
            Some(Progress::streaming())
        } else {
            status.drawn().then(Progress::counting)
        }
        .map(Arc::new);
        if let Some(progress) = &progress {
            runner.set_progress(Some(Arc::clone(progress)));
            status.page(Arc::clone(progress));
        }
        if let Some(progress) = progress.filter(|_| streaming) {
            status.stream(Stream::new(progress, runner.tokenizer().clone()));
        }
        let Input {
            path,
            source,
            decode_ms,
        } = self.input;
        let result = runner
            .recognize_source(source, decode_ms, &options)
            .with_context(|| format!("recognize {}", path.display()));
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                if streaming {
                    status.abort().map_err(sink::stdout_error)?;
                }
                return Err(error);
            }
        };
        if let Some(tuning) = &result.decode_tuning {
            detail!("{}", ui::row("", tuning));
        }
        if result.finish_reason == FinishReason::Repetition {
            warning!(
                "{}: the repetition stop ended the page after {} tokens; use --stop-repetition=false to \
                 read through repeated or templated content",
                path.display(),
                result.output_tokens
            );
        }
        if streaming {
            status.finish(&result.text).map_err(sink::stdout_error)?;
        }
        // A streamed page clears the spinner as it writes. Clear it
        // before printing a buffered page on the same terminal, too.
        drop(status);
        if !streaming {
            match self.format {
                Format::Text => sink::print(format_args!("{}\n", &result.text))?,
                Format::Json => sink::print(format_args!("{}\n", serde_json::to_string(&result)?))?,
            }
        }
        for line in ui::summary(&result) {
            note!("{line}");
        }
        Ok(())
    }
}

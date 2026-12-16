//! The checks of a runner configuration that need no model, in one place:
//! `run`, `trace`, `doctor` and the `eval` commands that run a model ask
//! [`check_runner_request`] before they look for one, so that a request
//! the runner will refuse is refused first, and a check added here holds
//! for all of them.
use anyhow::{Result, ensure};

use super::args::Usage;
use crate::{
    Pipeline, RunnerConfig,
    auto::HostInfo,
    config::{DecodeThreads, Drafter, ModelConfig},
    quant::Profile,
};

/// Refuse a `--draft-head` that is not a file when the run drafts from it
/// (`--drafter head` or `both`, which `--draft-head` alone selects). The
/// head of the published default, which no flag names, is looked for with
/// the model files, and the head of `--drafter ngram` is not read.
fn check_draft_head(config: &RunnerConfig) -> Result<()> {
    if let Some(path) = config.draft_head.as_deref()
        && matches!(config.drafter, Drafter::Head | Drafter::Both)
    {
        ensure!(path.exists(), "--draft-head {} does not exist", path.display());
        ensure!(path.is_file(), "--draft-head {} is not a file", path.display());
    }
    Ok(())
}

/// Refuse a runner configuration that `Runner::new` would refuse once the
/// model had loaded, as far as the flags decide it without the model:
///
/// - the cache and weight layouts and `--tune kv-layers` that the flags'
///   `profile` cannot take (`None` for a `--model-file`, whose recorded
///   profile is known once it is read);
/// - [`RunnerConfig::validate`], for a head drafter without `--draft-head`
///   as the drafter of the published head beside the model, which is looked
///   for with the model files;
/// - a `--draft-head` that is not a file;
/// - `prefill_threads` and a fixed `--decode-threads` team against the
///   pool the runner builds ([`HostInfo::pool_threads`]), which are
///   [`Usage`] errors.
///
/// The layouts come first: they depend on the flags alone, where `validate`
/// also refuses what the host cannot run, so a request gets one message on
/// every machine. The library's own checks in `Runner::new` stay as its
/// guard.
pub(crate) fn check_runner_request(
    config: &RunnerConfig,
    profile: Option<Profile>,
    prefill_threads: Option<usize>,
) -> Result<()> {
    if let Some(profile) = profile {
        config.check_layouts(profile, ModelConfig::LAYERS)?;
    }
    RunnerConfig {
        drafter: if config.draft_head.is_some() {
            config.drafter
        } else {
            Drafter::Ngram
        },
        ..config.clone()
    }
    .validate()?;
    check_draft_head(config)?;
    // The runner's pool, sized as the runner sizes it.
    let pool = HostInfo::detect().pool_threads(config.threads);
    let counts = Pipeline::prefill_thread_counts(pool);
    ensure!(
        prefill_threads.is_none_or(|prefill| counts.contains(&prefill)),
        Usage(format!("--prefill-threads must be {counts:?}, the runner's threads"))
    );
    if let DecodeThreads::Fixed(team) = config.decode_threads {
        let counts = DecodeThreads::counts(pool);
        ensure!(
            counts.contains(&team),
            Usage(format!(
                "--decode-threads must be {counts:?}, the size of the pool that --threads sets (RAYON_NUM_THREADS, \
                 else every logical CPU, by default)"
            ))
        );
    }
    Ok(())
}

/// What `doctor` makes of the `result` of [`check_runner_request`]: a
/// [`Usage`] error ends the command, as it ends a run, and any other
/// refusal is the reason there is no plan. A usage error is a mistake in the
/// command line, not a fact about the host or the model; every other refusal
/// says why no run could start here, which is what `doctor` reports.
pub(crate) fn doctor_refusal(result: Result<()>) -> Result<Option<anyhow::Error>> {
    match result {
        Err(error) if error.is::<Usage>() => Err(error),
        other => Ok(other.err()),
    }
}

/// Why `doctor` has no plan, besides a folder that serves no model.
#[derive(Default)]
pub(crate) struct Refusals {
    /// What [`check_runner_request`] refuses. A run refuses it before it
    /// looks for the model, so it is the reason whatever the folder holds.
    pub(crate) request: Option<anyhow::Error>,
    /// A folder that serves the weights but lacks the draft head that
    /// `--drafter head` drafts from.
    pub(crate) head: Option<anyhow::Error>,
}

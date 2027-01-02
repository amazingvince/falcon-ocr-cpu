//! Where the product commands read the model when `--model` is `auto`: the
//! first folder that can serve the command, as the loader decides it (the
//! weights and overlay [`resolve_weights`] finds, a checkpoint's
//! `config.json`, the tokenizer and any required draft heads). That is
//! ./artifacts/model, else the per-user cache folder when it holds the
//! mode's published files; with `--model-file`, whose file names the
//! weights, first the file's own folder for the tokenizer. Recognition
//! downloads what the cache folder lacks into it ([`Lookup::download`]);
//! `doctor` reports the lookup ([`Lookup::report`]); and a model no folder
//! serves is explained with what recognition does about it or the command
//! that fetches it ([`Lookup::resolve`]).
use std::{
    fmt,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow};
use serde::Serialize;

use super::{
    args::{ModelDir, ProductCommand},
    config::{Settings, Source},
    fetch::{self, Event, Published, REPO, REVISION},
    ui::Status,
};
use crate::{
    auto::{
        FolderFile, MissingModel, MissingTokenizer, Mode, ModelRequest, WeightsPlan, check_model_folder,
        check_tokenizer, checkpoint_serves, model_files_dir, request_mode, resolve_weights,
    },
    diag,
    model::Model,
    published,
    tokenizer::OcrTokenizer,
};

#[cfg(test)]
mod advice_tests;
mod notes;
#[cfg(test)]
mod tests;

use notes::Notes;

/// The folder the lookup tries first, relative to the working directory.
pub(crate) const LOCAL: &str = "artifacts/model";
/// The longest wait between two progress lines of a downloading file.
const NOTE_EVERY: Duration = Duration::from_secs(30);

/// How the lookup chose the model folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Found {
    /// `--model DIR` names it.
    Explicit,
    /// The folder of `--model-file`'s file holds the tokenizer files.
    #[serde(rename = "model_file")]
    ModelFile,
    /// ./artifacts/model serves the command.
    Local,
    /// The per-user cache folder serves the command.
    Cache,
    /// No folder serves the command.
    None,
}

/// What serves a request, besides `--model DIR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reads {
    /// The mode's published files, which recognition downloads: from
    /// ./artifacts/model, else the cache folder once it holds them all.
    Published,
    /// `--model-file`'s weights and a folder's tokenizer files: the file's
    /// own folder, ./artifacts/model, else the cache folder.
    ModelFile,
    /// The FP32 checkpoint (`pack`, `--w8-artifact`, `--w4-artifact`), which
    /// only ./artifacts/model can hold.
    Checkpoint,
}

/// What the command does with the model the lookup finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Command {
    /// Recognition, which downloads what the cache folder lacks.
    Recognize,
    /// `doctor`, which reports what recognition would do.
    Doctor,
    /// A command that never downloads, by name: `inspect`, `pack`, `trace`.
    Other(&'static str),
}

impl Command {
    /// Whether the command builds a runner, which reads the tokenizer
    /// files and draft heads beside the weights (`inspect` and `pack` read
    /// the weights alone).
    pub(crate) fn builds_runner(self) -> bool {
        !matches!(self, Self::Other("inspect" | "pack"))
    }
}

/// A folder the lookup passed over, and why.
#[derive(Debug, Serialize)]
pub(crate) struct Passed {
    /// The folder.
    #[serde(serialize_with = "crate::lossy::path")]
    pub(crate) dir: PathBuf,
    /// Why it cannot serve the command: the loader's error there.
    pub(crate) reason: String,
}

/// The folders the lookup can try.
pub(crate) struct Folders<'a> {
    /// `--model DIR` (or the config file's folder), used as it is. An
    /// explicit folder is the user's choice, so it is never replaced by
    /// another folder or by a download: a folder that cannot serve the
    /// command fails the run there, with the loader's error
    /// ([`Lookup::unloadable`] names the folder and the file that did not
    /// load).
    pub(crate) explicit: Option<&'a Path>,
    /// The folder of `--model-file`'s file.
    pub(crate) beside: Option<&'a Path>,
    /// ./artifacts/model.
    pub(crate) local: &'a Path,
    /// The per-user cache folder; `None` when the platform names none.
    pub(crate) cache: Option<&'a Path>,
}

/// Where a product command reads the model, how that folder was chosen,
/// and what the per-user cache folder holds of the mode's published files.
#[derive(Debug)]
pub(crate) struct Lookup {
    /// The folder the command reads: the one found, `--model`'s, or
    /// ./artifacts/model when no folder serves the command.
    pub(crate) dir: PathBuf,
    /// How `dir` was chosen.
    pub(crate) found: Found,
    /// The folders looked in, in order.
    pub(crate) looked_in: Vec<PathBuf>,
    /// The per-user cache folder; `None` when the platform names none.
    pub(crate) cache: Option<PathBuf>,
    /// ./artifacts/model, for messages.
    local: PathBuf,
    /// The mode `files` serve.
    mode: Mode,
    /// The mode's published files.
    files: Vec<&'static Published>,
    /// The `files` the cache folder lacks (every one without a cache
    /// folder).
    missing: Vec<&'static Published>,
    /// What serves the request.
    reads: Reads,
    /// Whether the request passes the checks that do not depend on the
    /// folder, so that a folder that fails it fails over its own files.
    valid: bool,
    /// The folders that exist but cannot serve the command, with why
    /// (only for a `valid` request, and not a folder that holds no model
    /// at all).
    passed: Vec<Passed>,
    /// The request error, or why the first folder probed did not serve it.
    failure: Option<ProbeError>,
    /// The selected folder's already resolved weights, or the named
    /// weights when no folder could supply their tokenizer.
    weights: Option<WeightsPlan>,
    /// What named the folder with [`Found::Explicit`], as the report says
    /// it: `--model`, or the config file's key.
    named_by: String,
    /// What rules out downloading, as the error says it: `--offline`, or
    /// the config file's key; `None` when downloading is allowed.
    offline: Option<String>,
    /// The command.
    command: Command,
    /// Whether this build downloads (Cargo feature `download`).
    downloader: bool,
    /// The folders that the FP32 checkpoint alone would make serve the
    /// request as given ([`checkpoint_serves`], and the draft heads the run
    /// requires beside the weights): the ones the advice may send to
    /// `fetch_reference.py`.
    checkpoint: Vec<PathBuf>,
}

/// The lookup over `folders`: `explicit` as it is; else the first of the
/// folders `reads` allows that `check` accepts (the cache folder for the
/// published files only once it holds every one of `files` at its
/// published size); else no folder, and the command reads `local`. A
/// folder that exists and fails `check` for another reason than holding no
/// model at all is passed over when `eligible` is true. An error in
/// `eligible` rules out probing any candidate.
fn find(
    folders: Folders<'_>,
    mode: Mode,
    files: Vec<&'static Published>,
    reads: Reads,
    eligible: Result<bool>,
    check: impl Fn(&Path) -> Probe,
) -> Lookup {
    let Folders {
        explicit,
        beside,
        local,
        cache,
    } = folders;
    let missing = cache.map_or_else(|| files.clone(), |cache| fetch::missing(cache, &files));
    let (valid, failure) = match eligible {
        Ok(valid) => (valid, None),
        Err(error) => (false, Some(ProbeError::Broken(error))),
    };
    let mut lookup = Lookup {
        dir: local.to_path_buf(),
        found: Found::None,
        looked_in: Vec::new(),
        cache: cache.map(Path::to_path_buf),
        local: local.to_path_buf(),
        mode,
        files,
        missing,
        reads,
        valid,
        passed: Vec::new(),
        failure,
        weights: None,
        named_by: "--model".to_owned(),
        offline: None,
        command: Command::Recognize,
        downloader: cfg!(feature = "download"),
        checkpoint: Vec::new(),
    };
    if let Some(dir) = explicit {
        lookup.dir = dir.to_path_buf();
        lookup.found = Found::Explicit;
        lookup.looked_in.push(dir.to_path_buf());
        return lookup;
    }
    // An invalid request cannot be fixed by another model folder.
    if lookup.failure.is_some() {
        return lookup;
    }
    let candidates = [
        (beside.filter(|_| reads == Reads::ModelFile), Found::ModelFile),
        (Some(local), Found::Local),
        (cache.filter(|_| reads != Reads::Checkpoint), Found::Cache),
    ];
    for (dir, found) in candidates {
        let Some(dir) = dir else { continue };
        lookup.looked_in.push(dir.to_path_buf());
        // Recognition completes a cache folder that lacks some of the
        // mode's files before it reads the model there.
        if found == Found::Cache && reads == Reads::Published && !lookup.missing.is_empty() {
            continue;
        }
        match check(dir) {
            Ok(plan) => {
                lookup.dir = dir.to_path_buf();
                lookup.found = found;
                lookup.weights = Some(plan);
                return lookup;
            }
            Err(error) => {
                let empty = match &error {
                    ProbeError::Model(missing) => missing.mode == Some(mode),
                    ProbeError::Tokenizer(missing) => {
                        reads == Reads::ModelFile && missing.files.len() == OcrTokenizer::FILES.len()
                    }
                    ProbeError::Broken(_) => false,
                };
                if valid && found != Found::ModelFile && dir.is_dir() && !empty {
                    lookup.passed.push(Passed {
                        dir: dir.to_path_buf(),
                        reason: error.message(),
                    });
                }
                lookup.failure.get_or_insert(error);
            }
        }
    }
    lookup
}

/// A check of what a folder holds, which fails over what it lacks.
pub(crate) type FolderCheck<'a> = &'a dyn Fn(&Path) -> Result<()>;

type Probe = std::result::Result<WeightsPlan, ProbeError>;

/// Why a folder cannot serve a request, before adding CLI fetch advice.
#[derive(Debug)]
enum ProbeError {
    Model(MissingModel),
    Tokenizer(MissingTokenizer),
    Broken(anyhow::Error),
}

impl ProbeError {
    fn weights(error: anyhow::Error) -> Self {
        match error.downcast::<MissingModel>() {
            Ok(missing) => Self::Model(missing),
            Err(error) => Self::Broken(error),
        }
    }

    fn message(&self) -> String {
        match self {
            Self::Model(error) => error.to_string(),
            Self::Tokenizer(error) => error.to_string(),
            Self::Broken(error) => format!("{error:#}"),
        }
    }
}

/// Check a folder's actual weights, tokenizer, and required draft heads.
fn serves(
    dir: &Path,
    request: &ModelRequest<'_>,
    file_plan: Option<&WeightsPlan>,
    runner: bool,
    heads: Option<FolderCheck<'_>>,
) -> Probe {
    let plan = match file_plan {
        Some(plan) => plan.clone(),
        None => resolve_weights(&ModelRequest {
            model_dir: dir,
            ..request.clone()
        })
        .map_err(ProbeError::weights)?,
    };
    if runner {
        check_tokenizer(&plan.source, dir).map_err(ProbeError::Tokenizer)?;
    }
    // `heads` checks that a required head is there, not that it opens: a
    // head the run drafts from by default, there but unreadable, leaves the
    // folder chosen and fails the load, naming the folder, the file and
    // `--model DIR` (`Lookup::unloadable`). Opening it here would need a
    // header reader that the head's loader does not have, and whether the
    // default head drafts at all is decided only after the lookup, from the
    // folder it chose (`with_default_draft_head`).
    if let Some(heads) = heads {
        heads(dir).map_err(ProbeError::Broken)?;
    }
    Ok(plan)
}

impl Lookup {
    /// The lookup of the product command `command`, whose model folder and
    /// offline setting are those of `settings` and whose weights `request`
    /// names (its folder is not used). A `refused` request (one that the runner refuses whatever the
    /// folder holds) is not `valid`: it passes no folder over and downloads
    /// nothing, and `doctor` reports no download for it. `check_heads`
    /// checks the draft heads required beside the weights. A folder from the
    /// config file is used as one from `--model`.
    pub(crate) fn of(
        settings: &Settings,
        request: &ModelRequest<'_>,
        file_plan: Option<Result<WeightsPlan>>,
        command: &ProductCommand,
        refused: bool,
        check_heads: Option<FolderCheck<'_>>,
    ) -> Self {
        // The file names the weights whatever the folder, and its weights
        // the mode whose files the lookup counts: --kv-cache changes the
        // profile that runs, not the files.
        let file_mode = file_plan
            .as_ref()
            .and_then(|plan| plan.as_ref().ok())
            .and_then(|plan| plan.mode.or_else(|| Mode::of_weights(plan.profile.weights)));
        let mode = file_mode
            .or(Mode::selected(request.mode, request.w4_artifact))
            .unwrap_or(Mode::Unified);
        let reads = if request.model_file.is_some() {
            Reads::ModelFile
        } else if request.w8_artifact.is_some() || request.w4_artifact.is_some() || request.from_checkpoint {
            Reads::Checkpoint
        } else {
            Reads::Published
        };
        let command = match command {
            ProductCommand::Run(_) => Command::Recognize,
            ProductCommand::Doctor(_) => Command::Doctor,
            ProductCommand::Inspect => Command::Other("inspect"),
            ProductCommand::Pack(_) => Command::Other("pack"),
            ProductCommand::Trace(_) => Command::Other("trace"),
        };
        // Only commands that build a runner need a tokenizer and draft
        // heads. Doctor reports what a run would need.
        let runner = command.builds_runner();
        // With --model-file the head stays beside the named weights. Trying
        // another tokenizer folder cannot supply it.
        let heads = check_heads.filter(|_| runner && reads != Reads::ModelFile);
        let (file_plan, eligible) = match file_plan.transpose() {
            Err(error) => (None, Err(error)),
            Ok(file_plan) => {
                let eligible = match reads {
                    Reads::Published => request_mode(request).map(|_| !refused),
                    Reads::ModelFile => Ok(!refused),
                    Reads::Checkpoint => Ok(false),
                };
                (file_plan, eligible)
            }
        };
        let check = |dir: &Path| serves(dir, request, file_plan.as_ref(), runner, heads);
        let cache = fetch::cache_dir();
        let beside = request.model_file.map(|_| model_files_dir(request));
        let explicit = match &settings.model.value {
            ModelDir::Dir(dir) => Some(dir.as_path()),
            ModelDir::Auto => None,
        };
        let folders = Folders {
            explicit,
            beside: beside.as_deref(),
            local: Path::new(LOCAL),
            cache: cache.as_deref(),
        };
        let checkpoint = if checkpoint_serves(mode, request.allow_rtn) {
            [folders.explicit, Some(folders.local), folders.cache]
                .into_iter()
                .flatten()
                .filter(|dir| heads.is_none_or(|heads| heads(dir).is_ok()))
                .map(Path::to_path_buf)
                .collect()
        } else {
            Vec::new()
        };
        // What the cache folder must hold to serve the command, and what the
        // advice names: recognition and `doctor` read every file of the mode
        // (a download completes them); `inspect` and `trace` only what they
        // read, which `--model DIR` serves the same way.
        let files = match command {
            Command::Other("inspect" | "trace") if heads.is_none() => fetch::files_read(mode, runner),
            _ => fetch::files_for(mode),
        };
        let offline = &settings.offline;
        let mut lookup = Self {
            checkpoint,
            named_by: settings.origin(&settings.model, "--model", "model"),
            offline: offline.value.then(|| match offline.source {
                Source::Config => format!(
                    "{} (--no-offline overrides it)",
                    settings.origin(offline, "--offline", "offline = true")
                ),
                Source::Default | Source::CommandLine => "--offline".to_owned(),
            }),
            command,
            ..find(folders, mode, files, reads, eligible, check)
        };
        if lookup.found == Found::Explicit {
            let dir = &lookup.dir;
            let result = check_model_folder(dir, Some(&lookup.named_by))
                .map_err(ProbeError::Broken)
                .and_then(|()| match lookup.failure.take() {
                    Some(error) => Err(error),
                    // As for the other candidates, required heads are
                    // checked separately for an explicit folder.
                    None => serves(dir, request, file_plan.as_ref(), runner, None),
                });
            match result {
                Ok(plan) => lookup.weights = Some(plan),
                Err(error) => lookup.failure = Some(error),
            }
        }
        if lookup.weights.is_none() {
            lookup.weights = file_plan;
        }
        lookup
    }

    /// Whether a run could download a missing file: this build downloads
    /// and the run is not offline.
    fn may_download(&self) -> bool {
        self.downloader && self.offline.is_none()
    }

    /// Whether recognition downloads the model: no folder serves it, the
    /// published files would (a valid request that names no weights), this
    /// build downloads, the platform names a cache folder that lacks some
    /// of them, and not offline. `doctor` reports what recognition would do.
    fn downloads(&self) -> bool {
        self.found == Found::None
            && self.reads == Reads::Published
            && self.valid
            && !matches!(self.command, Command::Other(_))
            && self.may_download()
            && self.cache.is_some()
            && !self.missing.is_empty()
    }

    /// Name each folder the lookup passed over, with why, in a warning that
    /// `-q` still shows, when the command reads the model from another one
    /// (found, or downloaded into): the folder was skipped. `doctor` reports
    /// them instead, and a command that no folder serves says why in its
    /// error.
    pub(crate) fn announce(&self) {
        if self.command == Command::Doctor || (self.found == Found::None && !self.downloads()) {
            return;
        }
        for passed in &self.passed {
            warning!("passed over {}: {}", passed.dir.display(), passed.reason);
        }
    }

    /// Recognition's step before its weights resolve: when the lookup
    /// [`downloads`](Lookup::downloads), take the cache folder's download
    /// lock, waiting with a warning while another process holds it; then
    /// download what the folder still lacks of the mode's files, if
    /// anything (a warning that `-q` still shows says so first, as a large
    /// download into a folder outside the working directory would
    /// otherwise look like a hang, and [`Notes`] follow, with a bytes bar
    /// on `status` where it is drawn); then read the model from the cache
    /// folder. The lock is released on the way out, error or not.
    pub(crate) fn download(&mut self, status: &Status) -> Result<()> {
        let Some(cache) = self.cache.clone().filter(|_| self.downloads()) else {
            return Ok(());
        };
        let mut source = fetch::check_source(&cache, &self.missing)?;
        let mut notes = Notes::new(NOTE_EVERY, status.drawn());
        let mut show = |event: &Event| {
            if let Some((level, line)) = notes.line(event, Instant::now()) {
                diag::emit(level, format_args!("{line}"));
            }
            notes.draw(event, status);
        };
        // A process that held the lock may have fetched some or all of
        // the files: what is missing is decided again under it.
        let lock = fetch::lock(&cache, &self.missing, &mut show)?;
        self.missing = fetch::missing(&cache, &self.files);
        if !self.missing.is_empty() {
            warning!(
                "{}; downloading {} from https://huggingface.co/{REPO} at revision {} into {}",
                self.lacking(),
                count(&self.missing),
                &REVISION[..12],
                cache.display()
            );
            fetch::fetch(&lock, &self.missing, &mut source, &mut show)?;
            self.missing.clear();
        }
        self.dir = cache;
        self.found = Found::Cache;
        Ok(())
    }

    /// The weights of `request`, whose folder is this lookup's. When no
    /// folder serves the command: why, and what to do about it ([`Lookup::
    /// unserved`]). With `--model DIR`: a folder that is a file is refused,
    /// and a missing model is explained ([`Lookup::explain`]).
    pub(crate) fn resolve(&self, request: &ModelRequest<'_>) -> Result<WeightsPlan> {
        if self.found == Found::None {
            return Err(self.unserved());
        }
        if self.found == Found::Explicit
            && let Some(failure) = &self.failure
        {
            return Err(self.explain(failure));
        }
        // A downloaded folder gets its first probe here. All other folders
        // have already been checked, so the plan that chose them is reused.
        match &self.weights {
            Some(plan) => Ok(plan.clone()),
            None => serves(&self.dir, request, None, self.command.builds_runner(), None)
                .map_err(|error| self.explain(&error)),
        }
    }

    /// The plan for named weights, even when the tokenizer is absent.
    pub(crate) fn named_weights(&self) -> Option<&WeightsPlan> {
        (self.reads == Reads::ModelFile)
            .then_some(self.weights.as_ref())
            .flatten()
    }

    /// Whether missing tokenizer files can be reported alongside a plan.
    pub(crate) fn warn_about_tokenizer(&self) -> bool {
        self.named_weights().is_some() && matches!(self.failure, Some(ProbeError::Tokenizer(_)))
    }

    /// `error`, from loading the model (its weights, its tokenizer, its
    /// draft head), with the folder this lookup chose and how to choose
    /// another when a file of that folder did not load ([`FolderFile`]):
    /// `--model DIR`, or for the cache folder, deleting the file so that it
    /// downloads again. With `--model DIR`, for a file of another folder (a
    /// `--model-file`, a `--draft-head`) or for an error that no file
    /// caused, `error` as it is: it names what failed.
    pub(crate) fn unloadable(&self, error: anyhow::Error) -> anyhow::Error {
        if error
            .downcast_ref::<FolderFile>()
            .is_none_or(|file| file.dir != self.dir)
        {
            return error;
        }
        let dir = self.dir.display();
        match self.found {
            Found::Local => anyhow!(
                "loading the model from {dir}, the folder the automatic lookup chose: {error:#}; pass --model DIR to \
                 read another folder"
            ),
            Found::Cache => anyhow!(
                "loading the model from {dir}, focr's download folder: {error:#}; pass --model DIR to read another \
                 folder, or {}",
                self.refetch()
            ),
            Found::Explicit | Found::ModelFile | Found::None => error,
        }
    }

    /// What to do about a file in the cache folder that has its published
    /// size but does not load: delete it so that recognition downloads it
    /// again, or, when it would not, fetch it again by hand. A
    /// `--model-file` run never downloads and reads only the tokenizer
    /// files from the cache folder, so its command fetches those.
    fn refetch(&self) -> String {
        match &self.cache {
            Some(cache) if self.reads == Reads::ModelFile => format!(
                "delete that file and fetch it again with: {}",
                published::tokenizer_command(cache, &OcrTokenizer::FILES)
            ),
            Some(cache) if !self.may_download() => format!(
                "delete that file and fetch it again with: {}",
                fetch::manual_command(cache, &self.files)
            ),
            _ => "delete that file so that recognition downloads it again".to_owned(),
        }
    }

    /// Describe what the request needs for a missing model or tokenizer.
    /// Keep the original error text for anything else.
    fn explain(&self, error: &ProbeError) -> anyhow::Error {
        let missing = match error {
            ProbeError::Tokenizer(missing) => return missing.advice(),
            ProbeError::Broken(error) => return anyhow!("{error:#}"),
            ProbeError::Model(missing) => missing,
        };
        if self.command == Command::Other("pack") {
            return anyhow!(
                "pack reads the FP32 checkpoint ({} and {}), which {} lacks: download it with {}",
                Model::CHECKPOINT,
                Model::CHECKPOINT_CONFIG,
                missing.dir.display(),
                published::fetch_reference_command(&missing.dir)
            );
        }
        if self.reads != Reads::Published {
            return anyhow!("{missing}");
        }
        // The published files the run reads that the folder lacks.
        let lacks = fetch::missing(&missing.dir, &self.files);
        anyhow!(missing.advice(
            if lacks.is_empty() { &self.files } else { &lacks },
            self.checkpoint.contains(&missing.dir)
        ))
    }

    /// Why no folder serves the command, and what to do about it. The
    /// published files: the cache folder's files that have their sizes but
    /// do not load; or what is missing and where, and what recognition
    /// does about it (download it, unless offline or a build without a
    /// downloader) or the command that fetches it, naming a folder passed
    /// over and why. `--model-file`: the folders that lack the tokenizer,
    /// and `--model DIR`. Otherwise the error of the first folder looked in.
    fn unserved(&self) -> anyhow::Error {
        let Some(failure) = &self.failure else {
            return anyhow!("no folder holds the model");
        };
        if !self.valid {
            return self.explain(failure);
        }
        if self.reads == Reads::ModelFile {
            return if matches!(failure, ProbeError::Tokenizer(_)) {
                self.no_tokenizer()
            } else {
                self.explain(failure)
            };
        }
        if self.reads == Reads::Checkpoint {
            return self.explain(failure);
        }
        let Some(cache) = &self.cache else {
            return self.explain(failure);
        };
        if self.missing.is_empty()
            && let Some(broken) = self.passed.iter().find(|passed| passed.dir == *cache)
        {
            let mut message = format!(
                "the download folder {} holds the {} {} files at their published sizes, but they do not load ({}); {}",
                cache.display(),
                self.files.len(),
                self.mode.label(),
                broken.reason,
                self.refetch()
            );
            self.append_passed(&mut message, Some(cache));
            return anyhow!(message);
        }
        let by_hand = fetch::manual_command(cache, &self.missing);
        let them = if self.missing.len() == 1 { "it" } else { "them" };
        // A folder passed over for a required head may serve a plain
        // `focr <image>`, so that example would skip the download.
        let mut message = match (self.command, &self.offline) {
            (Command::Other(name), _) => {
                let first_use = if self.may_download() && self.passed.is_empty() {
                    format!(
                        " (recognition, {}, downloads the model files on first use)",
                        self.recognition()
                    )
                } else {
                    String::new()
                };
                format!(
                    "{}, and {name} does not download{first_use}; fetch {them} with: {by_hand}",
                    self.lacking()
                )
            }
            _ if !self.downloader => format!(
                "{}, and this build of focr has no downloader (it was built without the `download` feature); fetch \
                 {them} with: {by_hand}",
                self.lacking()
            ),
            (_, Some(offline)) => format!(
                "{}, and {offline} rules out downloading {}; fetch {them} with: {by_hand}",
                self.lacking(),
                count(&self.missing)
            ),
            (_, None) => {
                let recognition = if self.passed.is_empty() {
                    format!("({})", self.recognition())
                } else {
                    "with these options".to_owned()
                };
                format!(
                    "{}: recognition {recognition} downloads {} from https://huggingface.co/{REPO} into {} on first \
                     use; or fetch {them} with: {by_hand}",
                    self.lacking(),
                    count(&self.missing),
                    cache.display()
                )
            }
        };
        self.append_passed(&mut message, None);
        anyhow!(message)
    }

    /// Keep the diagnosis of any other folder after the cache message.
    fn append_passed(&self, message: &mut String, except: Option<&Path>) {
        for passed in &self.passed {
            if except != Some(passed.dir.as_path()) {
                message.push_str(&format!("; passed over {}: {}", passed.dir.display(), passed.reason));
            }
        }
    }

    /// The recognition that downloads the mode's published files: `focr
    /// <image>`, or `focr --mode <mode> <image>`.
    fn recognition(&self) -> String {
        match self.mode {
            Mode::Unified => "focr <image>".to_owned(),
            mode => format!("focr --mode {mode} <image>"),
        }
    }

    /// No folder looked in, the first being `--model-file`'s own, holds the
    /// tokenizer files for that file.
    fn no_tokenizer(&self) -> anyhow::Error {
        let places: Vec<_> = self.looked_in.iter().map(|dir| dir.display().to_string()).collect();
        let beside = self
            .looked_in
            .first()
            .map_or_else(|| PathBuf::from("."), PathBuf::clone);
        anyhow!(
            "no folder holds the tokenizer files for the --model-file ({}): looked in {}; pass --model DIR naming a \
             folder that holds them, or fetch them beside the file with: {}",
            OcrTokenizer::FILES.join(" and "),
            places.join(", "),
            published::tokenizer_command(&beside, &OcrTokenizer::FILES)
        )
    }

    /// What no folder holds, as the start of a message: `no <mode> model in
    /// A or B` when the cache folder holds none of the mode's files, else
    /// `no <mode> model in A; B lacks M of the N <mode> files (names)`.
    fn lacking(&self) -> String {
        let label = self.mode.label();
        let local = self.local.display();
        match &self.cache {
            Some(cache) if self.missing.len() < self.files.len() => {
                let names: Vec<_> = self.missing.iter().map(|file| file.name).collect();
                format!(
                    "no {label} model in {local}; {} lacks {} of the {} {label} files ({})",
                    cache.display(),
                    self.missing.len(),
                    self.files.len(),
                    names.join(", ")
                )
            }
            Some(cache) => format!("no {label} model in {local} or {}", cache.display()),
            None => format!("no {label} model in {local}"),
        }
    }

    /// What `doctor` reports of the lookup.
    pub(crate) fn report(&self) -> Report {
        let cache = self.cache.as_ref().map(|dir| CacheReport {
            dir: dir.clone(),
            files: self
                .files
                .iter()
                .map(|file| CacheFile {
                    name: file.name,
                    bytes: file.size,
                    present: !self.missing.contains(file),
                })
                .collect(),
        });
        let download = self
            .cache
            .as_ref()
            .filter(|_| {
                self.found == Found::None && self.reads == Reads::Published && self.valid && !self.missing.is_empty()
            })
            .map(|cache| DownloadReport {
                automatic: self.downloads(),
                from: format!("https://huggingface.co/{REPO}"),
                revision: REVISION,
                into: cache.clone(),
                files: self.missing.iter().map(|file| file.name).collect(),
                bytes: self.missing.iter().map(|file| file.size).sum(),
                command: fetch::manual_command(cache, &self.missing),
            });
        Report {
            dir: (self.found != Found::None).then(|| self.dir.clone()),
            found: self.found,
            named_by: self.named_by.clone(),
            looked_in: self.looked_in.clone(),
            passed_over: self
                .passed
                .iter()
                .map(|passed| Passed {
                    dir: passed.dir.clone(),
                    reason: passed.reason.clone(),
                })
                .collect(),
            mode: self.mode,
            cache,
            download,
        }
    }
}

/// The lookup in the `doctor` report (field `model_lookup`).
#[derive(Debug, Serialize)]
pub(crate) struct Report {
    /// The folder the command reads; `None` when no folder serves it.
    #[serde(serialize_with = "crate::lossy::option")]
    dir: Option<PathBuf>,
    /// How it was found: `explicit` (`--model` or the config file),
    /// `model_file` (`--model-file`'s folder), `local` (./artifacts/model),
    /// `cache` or `none`.
    found: Found,
    /// With `explicit`, what named the folder, for the text rows.
    #[serde(skip)]
    named_by: String,
    /// The folders looked in, in order.
    #[serde(serialize_with = "crate::lossy::list")]
    looked_in: Vec<PathBuf>,
    /// The folders that exist but cannot serve the command, with why.
    passed_over: Vec<Passed>,
    /// The mode whose files the cache folder is checked for.
    mode: Mode,
    /// The per-user cache folder and the mode's published files in it;
    /// `None` when the platform names no cache folder.
    cache: Option<CacheReport>,
    /// When no folder serves the command and the published files would:
    /// what recognition downloads.
    download: Option<DownloadReport>,
}

/// The per-user cache folder in the `doctor` report.
#[derive(Debug, Serialize)]
struct CacheReport {
    /// The folder.
    #[serde(serialize_with = "crate::lossy::path")]
    dir: PathBuf,
    /// The mode's published files.
    files: Vec<CacheFile>,
}

/// One published file of the mode, in the cache folder or not.
#[derive(Debug, Serialize)]
struct CacheFile {
    /// File name.
    name: &'static str,
    /// Published size in bytes.
    bytes: u64,
    /// Whether the cache folder holds it at that size.
    present: bool,
}

/// What recognition downloads when no folder serves it.
#[derive(Debug, Serialize)]
struct DownloadReport {
    /// Whether recognition downloads them by itself (not when offline, nor
    /// in a build without a downloader).
    automatic: bool,
    /// The repository they come from.
    from: String,
    /// Its pinned revision.
    revision: &'static str,
    /// The cache folder they go to.
    #[serde(serialize_with = "crate::lossy::path")]
    into: PathBuf,
    /// The files the cache folder lacks.
    files: Vec<&'static str>,
    /// Their total size in bytes.
    bytes: u64,
    /// The command that fetches them by hand.
    command: String,
}

impl fmt::Display for Report {
    /// The text rows of `doctor --text`: the model folder and how it was
    /// found, each folder passed over and why, then the cache folder and
    /// each of the mode's files in it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let looked_in: Vec<_> = self.looked_in.iter().map(|dir| dir.display().to_string()).collect();
        let how = match self.found {
            Found::Explicit => self.named_by.clone(),
            Found::ModelFile => "the --model-file's folder".to_owned(),
            Found::None if looked_in.is_empty() => "no folders checked".to_owned(),
            _ => format!("looked in {}", looked_in.join(", then ")),
        };
        match &self.dir {
            Some(dir) => writeln!(f, "model: {} ({how})", dir.display())?,
            None => writeln!(f, "model: none ({how})")?,
        }
        for passed in &self.passed_over {
            writeln!(f, "model: passed over {}: {}", passed.dir.display(), passed.reason)?;
        }
        let Some(cache) = &self.cache else {
            return writeln!(f, "cache: none (this system names no per-user cache folder)");
        };
        let held = cache.files.iter().filter(|file| file.present).count();
        writeln!(
            f,
            "cache: {} ({held} of the {} {} files)",
            cache.dir.display(),
            cache.files.len(),
            self.mode.label()
        )?;
        for file in &cache.files {
            let state = if file.present { "" } else { "missing, " };
            writeln!(f, "cache: {:41} ({state}{})", file.name, amount(file.bytes))?;
        }
        Ok(())
    }
}

/// `bytes` in decimal units: whole kB below 1 MB, else whole MB.
fn amount(bytes: u64) -> String {
    if bytes < 1_000_000 {
        format!("{:.0} kB", bytes as f64 / 1e3)
    } else {
        format!("{:.0} MB", bytes as f64 / 1e6)
    }
}

/// `N files (size)` for `files`.
fn count(files: &[&Published]) -> String {
    let bytes = files.iter().map(|file| file.size).sum();
    let plural = if files.len() == 1 { "" } else { "s" };
    format!("{} file{plural} ({})", files.len(), amount(bytes))
}

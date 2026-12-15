//! Where the product commands read the model when `--model` is `auto`:
//! ./artifacts/model when the model resolves there for the requested mode,
//! else the per-user cache folder when it holds the mode's published files.
//! Recognition downloads what the cache folder lacks into it
//! ([`Lookup::download`]); `doctor` reports the lookup ([`Lookup::report`]);
//! and a missing model is explained with what recognition does about it or
//! the command that fetches it ([`Lookup::explain`]).
use std::{
    fmt,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow};
use serde::Serialize;

use super::{
    args::ModelDir,
    config::{Settings, Source},
    fetch::{self, ATTEMPTS, Event, Published, REPO, REVISION},
    ui::Status,
};
use crate::auto::{MissingModel, Mode, ModelRequest, resolve_weights};

#[cfg(test)]
mod tests;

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
    /// ./artifacts/model holds the model.
    Local,
    /// The per-user cache folder holds the mode's published files.
    Cache,
    /// Neither folder holds the model.
    None,
}

/// Where a product command reads the model, how that folder was chosen,
/// and what the per-user cache folder holds of the mode's published files.
#[derive(Debug)]
pub(crate) struct Lookup {
    /// The folder the command reads: the one found, `--model`'s, or
    /// ./artifacts/model when no folder holds the model.
    pub(crate) dir: PathBuf,
    /// How `dir` was chosen.
    pub(crate) found: Found,
    /// The folders looked in, in order.
    pub(crate) looked_in: Vec<PathBuf>,
    /// The per-user cache folder; `None` when the platform names none.
    pub(crate) cache: Option<PathBuf>,
    /// The mode `files` serve.
    mode: Mode,
    /// The mode's published files (and those `--escalate` adds).
    files: Vec<&'static Published>,
    /// The `files` the cache folder lacks (every one without a cache
    /// folder).
    missing: Vec<&'static Published>,
    /// Whether ./artifacts/model failed for want of a model
    /// ([`MissingModel`]), not over a flag or a file it holds, when no
    /// folder holds the model.
    absent: bool,
    /// What named the folder with [`Found::Explicit`], as the report says
    /// it: `--model`, or the config file's key.
    named_by: String,
    /// What rules out downloading, as the error says it: `--offline`, or
    /// the config file's key; `None` when downloading is allowed.
    offline: Option<String>,
    /// Whether the published files serve the request: no `--model-file`,
    /// `--w8-artifact` or `--w4-artifact` names the weights, and the command
    /// does not read the FP32 checkpoint (`pack`).
    published: bool,
    /// Whether [`Lookup::download`] downloaded files.
    pub(crate) downloaded: bool,
}

/// The lookup over the candidate folders: `explicit` (`--model DIR`) as it
/// is; else `local` when `resolve` succeeds there (the model resolves for
/// the requested mode, from a packed file or the checkpoint); else `cache`
/// when it holds every one of `files` at its published size and `resolve`
/// succeeds there too; else no folder, and the command reads `local`, whose
/// error says what is missing.
pub(crate) fn find(
    explicit: Option<&Path>,
    local: &Path,
    cache: Option<&Path>,
    mode: Mode,
    files: Vec<&'static Published>,
    resolve: impl Fn(&Path) -> Result<()>,
) -> Lookup {
    let missing = cache.map_or_else(|| files.clone(), |cache| fetch::missing(cache, &files));
    let mut looked_in = vec![explicit.unwrap_or(local).to_path_buf()];
    let (dir, found, absent) = match explicit {
        Some(dir) => (dir, Found::Explicit, false),
        None => match resolve(local) {
            Ok(()) => (local, Found::Local, false),
            Err(error) => {
                looked_in.extend(cache.map(Path::to_path_buf));
                match cache.filter(|cache| missing.is_empty() && resolve(cache).is_ok()) {
                    Some(cache) => (cache, Found::Cache, false),
                    None => (local, Found::None, error.is::<MissingModel>()),
                }
            }
        },
    };
    Lookup {
        dir: dir.to_path_buf(),
        found,
        looked_in,
        cache: cache.map(Path::to_path_buf),
        mode,
        files,
        missing,
        absent,
        named_by: "--model".to_owned(),
        offline: None,
        published: true,
        downloaded: false,
    }
}

impl Lookup {
    /// The lookup of a product command whose model folder and offline
    /// setting are those of `settings` and whose weights `request` names
    /// (its folder is not used); `escalate` adds the files `--escalate`
    /// reads. A folder from the config file is used as one from `--model`.
    pub(crate) fn of(settings: &Settings, request: &ModelRequest<'_>, escalate: bool) -> Self {
        let mode = request.mode.unwrap_or(Mode::NearExact);
        let cache = fetch::cache_dir();
        let resolve = |dir: &Path| {
            resolve_weights(&ModelRequest {
                model_dir: dir,
                ..request.clone()
            })
            .map(drop)
        };
        let explicit = match &settings.model.value {
            ModelDir::Dir(dir) => Some(dir.as_path()),
            ModelDir::Auto => None,
        };
        let offline = &settings.offline;
        Self {
            named_by: settings.origin(&settings.model, "--model", "model"),
            offline: offline.value.then(|| match offline.source {
                Source::Config => format!(
                    "{} (--no-offline overrides it)",
                    settings.origin(offline, "--offline", "offline = true")
                ),
                Source::Default | Source::CommandLine => "--offline".to_owned(),
            }),
            published: request.model_file.is_none()
                && request.w8_artifact.is_none()
                && request.w4_artifact.is_none()
                && !request.from_checkpoint,
            ..find(
                explicit,
                Path::new(LOCAL),
                cache.as_deref(),
                mode,
                fetch::files_for(mode, escalate),
                resolve,
            )
        }
    }

    /// Whether recognition downloads the model: no folder holds it because
    /// ./artifacts/model lacks it, the published files serve the request,
    /// the platform names a cache folder, and not offline.
    fn downloads(&self) -> bool {
        self.found == Found::None && self.absent && self.published && self.offline.is_none() && self.cache.is_some()
    }

    /// Recognition's step before its weights resolve: when the lookup
    /// [`downloads`](Lookup::downloads), download what the cache folder
    /// lacks of the mode's files (a line says so first, and [`Notes`]
    /// follow, with a bytes bar on `status` where it is drawn), then read
    /// the model from the cache folder.
    pub(crate) fn download(&mut self, status: &Status) -> Result<()> {
        let Some(cache) = self.cache.clone().filter(|_| self.downloads()) else {
            return Ok(());
        };
        if !self.missing.is_empty() {
            note!(
                "no {} model in {}; downloading {} from https://huggingface.co/{REPO} at revision {} into {}",
                self.mode.label(),
                self.places(),
                count(&self.missing),
                &REVISION[..12],
                cache.display()
            );
            let mut notes = Notes::new(NOTE_EVERY, status.drawn());
            fetch::fetch(&cache, &self.missing, &mut |event| {
                if let Some(line) = notes.line(event, Instant::now()) {
                    note!("{line}");
                }
                notes.draw(event, status);
            })?;
            self.missing.clear();
            self.downloaded = true;
        }
        self.dir = cache;
        self.found = Found::Cache;
        Ok(())
    }

    /// `error` with what to do about a missing model, when it is one
    /// ([`MissingModel`]) the published files would fix. With no folder
    /// found: what recognition downloads, and from where, or when offline
    /// that it does not and what made it so (`--offline` or the config
    /// file); either way the command that fetches the files by hand. With `--model DIR` or the config file's folder (or no
    /// cache folder): the command that fetches them into that folder. Any
    /// other error is unchanged.
    pub(crate) fn explain(&self, error: anyhow::Error) -> anyhow::Error {
        let Some(MissingModel { mode, dir }) = error.downcast_ref::<MissingModel>().filter(|_| self.published) else {
            return error;
        };
        let label = mode.map_or("checkpoint", Mode::label);
        let cache = self
            .cache
            .as_ref()
            .filter(|_| self.found == Found::None && !self.missing.is_empty());
        let Some(cache) = cache else {
            let lacks = fetch::missing(dir, &self.files);
            return anyhow!(
                "no {label} model in {}: download the packed files: {} (or pass --model-file); or download the \
                 FP32 checkpoint: python scripts/fetch_reference.py --output {}",
                dir.display(),
                fetch::manual_command(dir, if lacks.is_empty() { &self.files } else { &lacks }),
                dir.display()
            );
        };
        let by_hand = fetch::manual_command(cache, &self.missing);
        let them = if self.missing.len() == 1 { "it" } else { "them" };
        if let Some(offline) = &self.offline {
            anyhow!(
                "no {label} model in {}, and {offline} rules out downloading {}; fetch {them} with: {by_hand}",
                self.places(),
                count(&self.missing)
            )
        } else {
            let recognition = match self.mode {
                Mode::NearExact => "focr <image>".to_owned(),
                mode => format!("focr --mode {mode} <image>"),
            };
            anyhow!(
                "no {label} model in {}: recognition ({recognition}) downloads {} from https://huggingface.co/{REPO} \
                 into {} on first use; or fetch {them} with: {by_hand}",
                self.places(),
                count(&self.missing),
                cache.display()
            )
        }
    }

    /// The folders looked in, as a phrase: `A or B`.
    fn places(&self) -> String {
        let places: Vec<_> = self.looked_in.iter().map(|dir| dir.display().to_string()).collect();
        places.join(" or ")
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
            .filter(|_| self.found == Found::None && self.absent && self.published && !self.missing.is_empty())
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
            mode: self.mode,
            cache,
            download,
        }
    }
}

/// The lookup in the `doctor` report (field `model_lookup`).
#[derive(Debug, Serialize)]
pub(crate) struct Report {
    /// The folder the command reads; `None` when no folder holds the model.
    dir: Option<PathBuf>,
    /// How it was found: `explicit` (`--model` or the config file),
    /// `local` (./artifacts/model), `cache` or `none`.
    found: Found,
    /// With `explicit`, what named the folder, for the text rows.
    #[serde(skip)]
    named_by: String,
    /// The folders looked in, in order.
    looked_in: Vec<PathBuf>,
    /// The mode whose files the cache folder is checked for.
    mode: Mode,
    /// The per-user cache folder and the mode's published files in it;
    /// `None` when the platform names no cache folder.
    cache: Option<CacheReport>,
    /// When no folder holds the model and the published files would serve
    /// it: what recognition downloads.
    download: Option<DownloadReport>,
}

/// The per-user cache folder in the `doctor` report.
#[derive(Debug, Serialize)]
struct CacheReport {
    /// The folder.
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

/// What recognition downloads when no folder holds the model.
#[derive(Debug, Serialize)]
struct DownloadReport {
    /// Whether recognition downloads them by itself (not when offline).
    automatic: bool,
    /// The repository they come from.
    from: String,
    /// Its pinned revision.
    revision: &'static str,
    /// The cache folder they go to.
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
    /// found, then the cache folder and each of the mode's files in it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let looked_in: Vec<_> = self.looked_in.iter().map(|dir| dir.display().to_string()).collect();
        let how = match self.found {
            Found::Explicit => self.named_by.clone(),
            _ => format!("looked in {}", looked_in.join(", then ")),
        };
        match &self.dir {
            Some(dir) => writeln!(f, "model: {} ({how})", dir.display())?,
            None => writeln!(f, "model: none ({how})")?,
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

/// Shows a download's events: as the lines `focr` prints ([`Notes::line`])
/// and, on a terminal, as a bytes bar on the status line
/// ([`Notes::draw`]). Each event makes a line as it happens, except
/// `Received`: it moves the bar, or without one makes a progress line at
/// most every `every` while a file downloads. Every line is a note, which
/// -q hides, except the wait for another process's lock, a `warning:`.
pub(crate) struct Notes {
    /// The longest wait between two progress lines of a file.
    every: Duration,
    /// Whether a bar shows the progress, in place of the progress lines.
    bar: bool,
    /// The file downloading, as of its last progress line (or its start).
    file: Option<Mark>,
}

/// A downloading file as of its last progress line.
#[derive(Clone, Copy)]
struct Mark {
    /// The file.
    name: &'static str,
    /// Its size in bytes.
    total: u64,
    /// When the line was printed.
    at: Instant,
    /// Bytes on disk then.
    position: u64,
}

impl Notes {
    /// Notes with a progress line at most every `every`, or, with `bar` (a
    /// status line is drawn), a bytes bar instead.
    pub(crate) fn new(every: Duration, bar: bool) -> Self {
        Self { every, bar, file: None }
    }

    /// Drive `status`'s bytes bar from `event` when the notes have one: a
    /// bar per file from its start (at its resume point), moved as bytes
    /// arrive (back, when a source starts the file again), and the
    /// spinner's `load` again once the file is verified. The bar reads
    /// `download`: the line above it names the file, which would push the
    /// bar past 80 columns.
    pub(crate) fn draw(&self, event: &Event, status: &Status) {
        if !self.bar {
            return;
        }
        match *event {
            Event::Start {
                total, resumed_from, ..
            } => status.bytes("download", total, resumed_from),
            Event::Received { position, .. } => status.position(position),
            Event::Done { .. } => status.spin("load"),
            Event::Waiting { .. } | Event::Retry { .. } => {}
        }
    }

    /// The line `event` makes at `now`, if any.
    pub(crate) fn line(&mut self, event: &Event, now: Instant) -> Option<String> {
        match *event {
            // A warning, which -q still shows: the wait has no end of its
            // own, and would otherwise look like a hang.
            Event::Waiting { ref lock } => Some(format!(
                "warning: another focr is downloading into {}; waiting for it to finish (lock file {})",
                lock.parent().unwrap_or(lock).display(),
                lock.display()
            )),
            Event::Start {
                name,
                total,
                resumed_from,
            } => {
                self.file = Some(Mark {
                    name,
                    total,
                    at: now,
                    position: resumed_from,
                });
                Some(if resumed_from == 0 {
                    format!("downloading {name} ({})", amount(total))
                } else if resumed_from == total {
                    format!("verifying {name} ({}), downloaded before", amount(total))
                } else {
                    format!(
                        "downloading {name} ({}), resuming at {}",
                        amount(total),
                        amount(resumed_from)
                    )
                })
            }
            // The bar shows the bytes as they come.
            Event::Received { .. } if self.bar => None,
            Event::Received { name, position } => {
                let every = self.every;
                let mark = self.file.as_mut().filter(|mark| mark.name == name)?;
                if position < mark.position {
                    // The source sent the file from its first byte again:
                    // measure from here.
                    *mark = Mark {
                        at: now,
                        position,
                        ..*mark
                    };
                    return None;
                }
                let elapsed = now.saturating_duration_since(mark.at);
                if elapsed < every || elapsed.is_zero() {
                    return None;
                }
                let rate = (position - mark.position) as f64 / elapsed.as_secs_f64() / 1e6;
                mark.at = now;
                mark.position = position;
                Some(format!(
                    "{name}: {:.0} of {:.0} MB ({:.0}%), {rate:.1} MB/s",
                    position as f64 / 1e6,
                    mark.total as f64 / 1e6,
                    100.0 * position as f64 / mark.total.max(1) as f64
                ))
            }
            Event::Retry {
                name,
                ref reason,
                attempt,
                delay,
            } => Some(if delay.is_zero() {
                format!("{name}: {reason}; retrying now (attempt {attempt} of {ATTEMPTS})")
            } else {
                format!(
                    "{name}: {reason}; retrying in {} s (attempt {attempt} of {ATTEMPTS})",
                    delay.as_secs()
                )
            }),
            Event::Done { name } => {
                self.file = None;
                Some(format!("verified {name} against its pinned SHA-256"))
            }
        }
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

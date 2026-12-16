//! The published model files and their download: the pinned file table,
//! which files a mode reads and the command that fetches them by hand
//! (from `crate::published`, which the library's errors share), the
//! per-user cache folder, and verified, resumable downloads into it
//! (`store.rs`) from the Hugging Face Hub (`hub.rs`, Cargo feature
//! `download`). A file streams into `<name>.part` while it is hashed and
//! takes its own name only once its size and SHA-256 match the table.

use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Result, anyhow};

#[cfg(feature = "download")]
mod hub;
mod store;
#[cfg(test)]
mod tests;

pub(crate) use crate::published::{Published, REPO, REVISION, files_for, files_read, manual_command};
pub(crate) use store::Lock;

/// Attempts in a row that add no bytes to a file before its download gives
/// up. An attempt that adds bytes starts a new count.
pub(crate) const ATTEMPTS: usize = 5;

/// Where a download keeps the bytes received so far.
fn part_path(dir: &Path, file: &Published) -> PathBuf {
    dir.join(format!("{}.part", file.name))
}

/// Every name the downloader can use, including an unfinished download
/// and the lock, for stream checks in a folder that cannot be listed.
pub(crate) fn download_paths(dir: &Path) -> impl Iterator<Item = PathBuf> + '_ {
    crate::published::PUBLISHED
        .iter()
        .flat_map(|file| [dir.join(file.name), part_path(dir, file)])
        .chain([dir.join(store::LOCK_FILE)])
}

/// The per-user folder downloads go to,
/// `<user cache folder>/falcon-ocr/<first 12 hex digits of REVISION>`: for
/// example `~/.cache/falcon-ocr/8a9f909dd6f7` on Linux. `None` when the
/// platform names no cache folder for this user.
pub(crate) fn cache_dir() -> Option<PathBuf> {
    dirs::cache_dir().map(|base| cache_dir_in(&base))
}

/// The download folder inside the user cache folder `base`.
fn cache_dir_in(base: &Path) -> PathBuf {
    base.join("falcon-ocr").join(&REVISION[..12])
}

/// The `files` that `dir` lacks, in order: absent, not a regular file, or
/// of another size than the table's (a copy cut short). Digests are checked
/// when a file is downloaded, not here: a download streams into
/// `<name>.part` and takes its final name only once its size and SHA-256
/// match, so a file the download left under its name was verified then, and
/// presence and size keep this check cheap on every run. A file of the
/// right size that does not load is reported by `Lookup::unloadable` with
/// the way to fetch it again.
pub(crate) fn missing<'a>(dir: &Path, files: &[&'a Published]) -> Vec<&'a Published> {
    files
        .iter()
        .copied()
        .filter(|file| !fs::metadata(dir.join(file.name)).is_ok_and(|meta| meta.is_file() && meta.len() == file.size))
        .collect()
}

/// Where `file` downloads from:
/// `https://huggingface.co/<repo>/resolve/<revision>/<name>`.
pub(crate) fn url(file: &Published) -> String {
    format!("https://huggingface.co/{REPO}/resolve/{REVISION}/{}", file.name)
}

/// What a download is doing, for a progress display.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// Another process is downloading into the folder: this one waits for
    /// the lock on `lock`, then fetches only what is still missing.
    Waiting {
        /// The lock file.
        lock: PathBuf,
    },
    /// Bytes of a file start arriving (or, for a `.part` that was already
    /// complete, it is about to be verified).
    Start {
        /// The file.
        name: &'static str,
        /// Its size in bytes.
        total: u64,
        /// Bytes already on disk from an earlier attempt (`total` for a
        /// complete part).
        resumed_from: u64,
    },
    /// Bytes of a file are on disk. A source that ignores a resume request
    /// sends the file from its first byte again, so the position can fall.
    Received {
        /// The file.
        name: &'static str,
        /// Bytes on disk.
        position: u64,
    },
    /// An attempt at a file failed and another starts after `delay`: at
    /// once after an attempt that added bytes, else after 1, 2, 4 and 8 s.
    Retry {
        /// The file.
        name: &'static str,
        /// Why the attempt failed.
        reason: String,
        /// The number of the next attempt in the current run of attempts
        /// without progress, at most [`ATTEMPTS`].
        attempt: usize,
        /// The wait before it.
        delay: Duration,
    },
    /// A file matched its size and digest and has its own name.
    Done {
        /// The file.
        name: &'static str,
    },
}

/// Fail at once, before a download is announced, when the network source
/// cannot be set up: the proxy it would use is a SOCKS one, or this build
/// has no downloader. An error ends with the [`manual_command`] for what
/// `dir` lacks of `files`.
pub(crate) fn check_source(dir: &Path, files: &[&Published]) -> Result<()> {
    hub::Hub::new().map(drop).map_err(|error| by_hand(error, dir, files))
}

/// Create `dir` and take its download [`Lock`], which one process holds at
/// a time: while another holds it, report the wait ([`Event::Waiting`])
/// through `progress` and wait. What `dir` lacks of `files` is then for the
/// caller to decide again and [`fetch`] under the lock. An error ends with
/// the [`manual_command`] for what `dir` lacks of `files`.
pub(crate) fn lock(dir: &Path, files: &[&Published], progress: &mut dyn FnMut(&Event)) -> Result<Lock> {
    store::lock(dir, progress).map_err(|error| by_hand(error, dir, files))
}

/// Download into the folder that `lock` holds the `files` it lacks (see
/// [`missing`]) from [`REPO`] at [`REVISION`], reporting through
/// `progress`. An error ends with the [`manual_command`] for what is still
/// missing; a build without the `download` feature, whose lookup never
/// calls this, returns one at once, saying it has no downloader.
pub(crate) fn fetch(lock: &Lock, files: &[&Published], progress: &mut dyn FnMut(&Event)) -> Result<()> {
    let dir = lock.dir();
    if missing(dir, files).is_empty() {
        return Ok(());
    }
    hub::Hub::new()
        .and_then(|mut hub| store::fetch_all(lock, files, &mut hub, &mut std::thread::sleep, progress))
        .map_err(|error| by_hand(error, dir, files))
}

/// `error`, from fetching `files` into `dir`, ending with the
/// [`manual_command`] for what `dir` still lacks of them (all of them when
/// it lacks none).
fn by_hand(error: anyhow::Error, dir: &Path, files: &[&Published]) -> anyhow::Error {
    let still = missing(dir, files);
    let command = manual_command(dir, if still.is_empty() { files } else { &still });
    anyhow!("{error:#}; to fetch the files yourself, run: {command}")
}

/// The stand-in for the network source in a build without the `download`
/// feature.
#[cfg(not(feature = "download"))]
mod hub {
    use super::{
        Published,
        store::{Body, Failure, Source},
    };

    /// No network source exists in this build, so no value of this type
    /// does either.
    pub(super) enum Hub {}

    impl Hub {
        /// Fail: this build cannot download.
        pub(super) fn new() -> anyhow::Result<Self> {
            anyhow::bail!("this build of focr has no downloader (it was built without the `download` feature)")
        }
    }

    impl Source for Hub {
        /// Never runs: there is no `Hub` to call it on.
        fn open(&mut self, _file: &Published, _offset: u64) -> Result<Body, Failure> {
            match *self {}
        }
    }
}

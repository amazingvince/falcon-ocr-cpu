//! The published model files and their download: the pinned file table,
//! which files a mode reads, the per-user cache folder, and verified,
//! resumable downloads into it (`store.rs`) from the Hugging Face Hub
//! (`hub.rs`, Cargo feature `download`). A file streams into `<name>.part`
//! while it is hashed and takes its own name only once its size and SHA-256
//! match the table.

use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Result, anyhow};

use crate::auto::{DRAFT_HEAD_FILE, DRAFT_HEAD_W4_FILE, Mode};

#[cfg(feature = "download")]
mod hub;
mod store;
#[cfg(test)]
mod tests;

pub(crate) use store::Lock;

/// The Hugging Face repository that publishes the kernel-ready files.
pub(crate) const REPO: &str = "BEE-spoke-data/falcon-ocr-v1.5-cpu";
/// The revision of [`REPO`] that every download reads; [`PUBLISHED`] pins
/// its files.
pub(crate) const REVISION: &str = "8a9f909dd6f7ebe3082183fd46aef147c3853c62";
/// Attempts in a row that add no bytes to a file before its download gives
/// up. An attempt that adds bytes starts a new count.
pub(crate) const ATTEMPTS: usize = 5;

/// One published file: its name in [`REPO`], its size in bytes and the
/// lowercase hex SHA-256 of its contents at [`REVISION`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Published {
    /// File name in the repository and on disk.
    pub(crate) name: &'static str,
    /// Size in bytes.
    pub(crate) size: u64,
    /// Lowercase hex SHA-256 of the contents.
    pub(crate) sha256: &'static str,
}

/// Every file of [`REPO`] at [`REVISION`] that a mode reads. The large-file
/// digests are the Hub's own; the two tokenizer files are plain git files
/// there, and their digests are the ones the tokenizer loader pins.
pub(crate) static PUBLISHED: [Published; 8] = [
    Published {
        name: "falcon-ocr-v1.5-int16-g64.safetensors",
        size: 806_440_736,
        sha256: "765d73ab8d392c780f28e043b9ad6a9e325fd2726695bd1411955ce199e0c2dc",
    },
    Published {
        name: "falcon-ocr-v1.5-int8-gptq-g64.safetensors",
        size: 637_751_072,
        sha256: "de4ad4c942bc8c770e5d938fad85b89e9dc79a099bd4aae7a4fec6912d894760",
    },
    Published {
        name: "falcon-ocr-v1.5-fp32.safetensors",
        size: 1_133_267_848,
        sha256: "eaf780855dbf5353ed542a6776f2e3ad2ffb18d486e9571c341061cc4d9f4d64",
    },
    Published {
        name: "falcon-ocr-v1.5-int4-qat-g32.safetensors",
        size: 322_564_128,
        sha256: "482bbaa74fc5d98719658d85027262bc2bcaf249842d8ec38443132820bb2869",
    },
    Published {
        name: "falcon-ocr-v1.5-draft-head.safetensors",
        size: 94_438_476,
        sha256: "cd45e373d69748c0558705cf6d6df8b56554cfe0b277e7b0fbb18ffa2921b86b",
    },
    Published {
        name: "falcon-ocr-v1.5-draft-head-w4.safetensors",
        size: 14_816_156,
        sha256: "4d48e16028d96edfe6faa4722efa7c72a3f47a8369b1ea09c65cc39dfdc91d95",
    },
    Published {
        name: "tokenizer.json",
        size: 5_063_163,
        sha256: "4a9892af2b1ef021a421f140c7e3c064f5b255f7d75ba18c883996d86e1cf15a",
    },
    Published {
        name: "tokenizer_config.json",
        size: 4_352,
        sha256: "074e03d3fd56d190dac763ec5dfe75a728e15783fc5d919d4b5cbe72bcd24d26",
    },
];

/// The table entry for the file called `name`, if it is published.
pub(crate) fn published(name: &str) -> Option<&'static Published> {
    PUBLISHED.iter().find(|file| file.name == name)
}

/// The published files a run in `mode` reads: the mode's packed file and
/// draft head and the two tokenizer files; with `escalate`, also what
/// `--escalate` rereads pages with: the near-exact packed file and draft
/// head, and for w4, whose first reread runs in fast mode, the fast packed
/// file before them. Each file appears once.
pub(crate) fn files_for(mode: Mode, escalate: bool) -> Vec<&'static Published> {
    let mut names = Vec::new();
    names.extend(mode.packed_file_name());
    names.extend([draft_head_name(mode), "tokenizer.json", "tokenizer_config.json"]);
    if escalate {
        if mode == Mode::W4 {
            names.extend(Mode::Fast.packed_file_name());
        }
        names.extend(Mode::NearExact.packed_file_name());
        names.push(draft_head_name(Mode::NearExact));
    }
    let mut files: Vec<&'static Published> = Vec::new();
    for name in names {
        let file = published(name).expect("every file a mode reads is in the published table");
        if !files.contains(&file) {
            files.push(file);
        }
    }
    files
}

/// The draft head `mode` drafts with when it sits beside the model files, as
/// `auto::with_default_draft_head` looks it up.
fn draft_head_name(mode: Mode) -> &'static str {
    if mode == Mode::W4 {
        DRAFT_HEAD_W4_FILE
    } else {
        DRAFT_HEAD_FILE
    }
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
/// when a file is downloaded, not here.
pub(crate) fn missing<'a>(dir: &Path, files: &[&'a Published]) -> Vec<&'a Published> {
    files
        .iter()
        .copied()
        .filter(|file| !fs::metadata(dir.join(file.name)).is_ok_and(|meta| meta.is_file() && meta.len() == file.size))
        .collect()
}

/// The command that downloads `files` into `dir` by hand with the Hugging
/// Face CLI, for when this build cannot download or a download failed:
/// `hf download <repo> <files…> --revision <revision> --local-dir <dir>`.
pub(crate) fn manual_command(dir: &Path, files: &[&Published]) -> String {
    let mut command = format!("hf download {REPO}");
    for file in files {
        command.push(' ');
        command.push_str(file.name);
    }
    format!("{command} --revision {REVISION} --local-dir {}", quoted(dir))
}

/// `path` as a shell word: bare when it holds only characters no shell
/// treats specially; else on Unix in single quotes, inside which nothing
/// expands (a `'` in it written `'\''`), and on Windows in double quotes.
pub(crate) fn quoted(path: &Path) -> String {
    let text = path.display().to_string();
    let plain = !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "/\\:._-+,@=".contains(c));
    if plain {
        text
    } else if cfg!(windows) {
        format!("\"{text}\"")
    } else {
        format!("'{}'", text.replace('\'', r"'\''"))
    }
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

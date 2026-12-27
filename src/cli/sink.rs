//! Standard output and file identity for the command's data-loss checks.
//!
//! The operating system resolves user paths. These helpers compare files
//! the command actually uses; they do not predict future path traversal.
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};

use super::run_args::RunArgs;

#[cfg(test)]
mod tests;

/// A command whose stdout reader closed the pipe. The program exits 1
/// without printing another diagnostic.
#[derive(Debug)]
pub(crate) struct StdoutClosed;

impl std::fmt::Display for StdoutClosed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stdout was closed")
    }
}

impl std::error::Error for StdoutClosed {}

impl StdoutClosed {
    /// Whether `error` is [`StdoutClosed`], including through context.
    pub(crate) fn caused(error: &anyhow::Error) -> bool {
        error.downcast_ref::<Self>().is_some()
    }
}

/// Write `text` to stdout and flush, reporting a closed pipe as an error
/// rather than panicking like `print!`.
pub(crate) fn print(text: std::fmt::Arguments<'_>) -> Result<()> {
    let mut stdout = io::stdout().lock();
    stdout
        .write_fmt(text)
        .and_then(|()| stdout.flush())
        .map_err(stdout_error)
}

/// A write error from stdout, with a distinct marker for a closed pipe.
pub(crate) fn stdout_error(error: io::Error) -> anyhow::Error {
    match error.kind() {
        io::ErrorKind::BrokenPipe => StdoutClosed.into(),
        _ => anyhow::Error::new(error).context("stdout"),
    }
}

/// The regular files behind the process's standard streams. Pipes,
/// terminals, devices and closed streams have no file identity here.
#[derive(Default)]
pub(crate) struct Streams {
    /// Standard input.
    pub(crate) stdin: Option<FileId>,
    /// Standard output.
    pub(crate) stdout: Option<FileId>,
    /// Standard error.
    pub(crate) stderr: Option<FileId>,
}

impl Streams {
    /// This process's streams, without consuming or changing them.
    #[cfg(unix)]
    pub(crate) fn of_process() -> Self {
        Self {
            stdin: stream_file(io::stdin()),
            stdout: stream_file(io::stdout()),
            stderr: stream_file(io::stderr()),
        }
    }

    /// This process's streams, without consuming or changing them.
    #[cfg(not(unix))]
    pub(crate) fn of_process() -> Self {
        Self {
            stdin: stream_file(same_file::Handle::stdin()),
            stdout: stream_file(same_file::Handle::stdout()),
            stderr: stream_file(same_file::Handle::stderr()),
        }
    }
}

/// The identity of an open stream when it is a regular file.
#[cfg(unix)]
fn stream_file(stream: impl std::os::fd::AsFd) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let metadata = stream_metadata(&stream)?;
    metadata.is_file().then(|| (metadata.dev(), metadata.ino()))
}

/// Read stream metadata through a duplicate descriptor without consuming
/// its contents. A closed stream has no metadata.
#[cfg(unix)]
pub(crate) fn stream_metadata(stream: &impl std::os::fd::AsFd) -> Option<std::fs::Metadata> {
    let duplicate = stream.as_fd().try_clone_to_owned().ok()?;
    std::fs::File::from(duplicate).metadata().ok()
}

/// The identity of an open stream when it is a regular file.
#[cfg(not(unix))]
fn stream_file(handle: io::Result<same_file::Handle>) -> Option<FileId> {
    let handle = handle.ok()?;
    // Windows pipe metadata can look like a regular file. File attributes
    // alone do not distinguish a pipe from a disk-backed stream.
    #[cfg(windows)]
    if !winapi_util::file::typ(handle.as_file()).is_ok_and(|kind| kind.is_disk()) {
        return None;
    }
    let regular = handle.as_file().metadata().is_ok_and(|metadata| metadata.is_file());
    regular.then_some(handle)
}

/// Whether the run reads its image from stdin.
pub(crate) fn reads_stdin(run: &RunArgs) -> bool {
    !run.clipboard && run.image.as_deref().is_some_and(|image| image.as_os_str() == "-")
}

/// The parent directory of a path, or `.` for a bare file name.
pub(crate) fn folder(path: &Path) -> &Path {
    match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder,
        _ => Path::new("."),
    }
}

/// An existing file's identity, or an ordinary absolute path for a name
/// not currently identifying a regular file.
#[derive(PartialEq, Eq, Hash)]
pub(crate) enum Identity {
    /// All hard links and symlinks to a regular file share its identity.
    File(FileId),
    /// A name that does not currently identify a regular file.
    Path(PathBuf),
}

/// The device and inode that identify a regular file on Unix.
#[cfg(unix)]
pub(crate) type FileId = (u64, u64);

/// A handle that compares files by volume and file index.
#[cfg(not(unix))]
pub(crate) type FileId = same_file::Handle;

/// Identify a regular file through the OS. For a new name, resolve existing
/// symlinks before reducing `..` in the parents an output will create.
pub(crate) fn identity(path: &Path) -> Identity {
    if let Some(id) = file_id(path) {
        return Identity::File(id);
    }
    if let Ok(path) = std::fs::canonicalize(path) {
        return Identity::Path(path);
    }
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut resolved = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                resolved.pop();
            }
            component => {
                resolved.push(component.as_os_str());
                if let Ok(existing) = std::fs::canonicalize(&resolved) {
                    resolved = existing;
                }
            }
        }
    }
    file_id(&resolved).map_or_else(|| Identity::Path(resolved), Identity::File)
}

/// Whether two paths currently name one file, or the same new entry.
pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    identity(a) == identity(b)
}

/// A regular file's identity, including files the process cannot read.
#[cfg(unix)]
pub(super) fn file_id(path: &Path) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(path).ok().filter(|metadata| metadata.is_file())?;
    Some((metadata.dev(), metadata.ino()))
}

/// A regular file's identity. Avoid opening a FIFO just to compare it.
#[cfg(not(unix))]
pub(super) fn file_id(path: &Path) -> Option<FileId> {
    if !std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file()) {
        return None;
    }
    same_file::Handle::from_path(path).ok()
}

/// Refuse an existing entry for a research output that must be new.
/// Missing parents and other traversal failures are left to actual I/O.
pub(crate) fn check_new_output(what: &str, path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => bail!("{what} already exists"),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("{what} {}", path.display())),
    }
}

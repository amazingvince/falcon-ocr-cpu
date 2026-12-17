//! The one image of `focr run`: a PNG, JPEG or WebP file, bytes piped on stdin,
//! or an image or one file copied to the clipboard. The image is decoded
//! before the model loads.
use std::{
    io::{self, IsTerminal, Read},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};

use super::{args::Usage, run_args::RunArgs};
use crate::preprocess::{SourceImage, decode_bytes, decode_file};

/// `--clipboard`: one file or the image copied to the clipboard.
mod clipboard;

#[cfg(test)]
mod tests;

/// The most stdin may hold: 256 MiB.
const CAP: u64 = 256 << 20;

/// The name of an image read from stdin, on stderr.
pub(crate) const STDIN_PAGE: &str = "<stdin>";

/// The name of an image copied to the clipboard, on stderr.
pub(crate) const CLIPBOARD_PAGE: &str = "<clipboard>";

/// What the process's stdin is, as far as reading inputs from it goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StdinKind {
    /// A terminal: reading would wait for someone to type.
    Terminal,
    /// Nothing to read: closed, `/dev/null` or another device.
    Nothing,
    /// A regular file, a FIFO or a socket: data piped or redirected in.
    Data,
}

/// What the process's stdin is ([`StdinKind`]). Only `Data` is read
/// without an explicit `-`, so a run from cron, CI or
/// `Command::output()` (stdin `/dev/null` or closed) never waits on it.
pub(crate) fn stdin_kind() -> StdinKind {
    let stdin = io::stdin();
    if stdin.is_terminal() {
        return StdinKind::Terminal;
    }
    kind_of(&stdin)
}

/// The kind of the open file `stdin`, by its type: a regular file, a FIFO
/// or a socket holds data; anything else, or a closed descriptor, does not.
#[cfg(unix)]
fn kind_of(stdin: &impl std::os::fd::AsFd) -> StdinKind {
    use std::os::unix::fs::FileTypeExt;
    let Some(metadata) = super::sink::stream_metadata(stdin) else {
        return StdinKind::Nothing;
    };
    let kind = metadata.file_type();
    if kind.is_file() || kind.is_fifo() || kind.is_socket() {
        StdinKind::Data
    } else {
        StdinKind::Nothing
    }
}

/// The kind of the open handle `stdin`: a disk file or a pipe holds data;
/// a character device (`NUL`) or no handle does not.
#[cfg(windows)]
fn kind_of(stdin: &impl std::os::windows::io::AsRawHandle) -> StdinKind {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileType(file: *mut std::ffi::c_void) -> u32;
    }
    const FILE_TYPE_DISK: u32 = 1;
    const FILE_TYPE_PIPE: u32 = 3;
    let handle = stdin.as_raw_handle();
    if handle.is_null() {
        return StdinKind::Nothing;
    }
    // SAFETY: GetFileType only reads the type of the handle it is given,
    // and answers FILE_TYPE_UNKNOWN for a handle that is not open.
    match unsafe { GetFileType(handle) } {
        FILE_TYPE_DISK | FILE_TYPE_PIPE => StdinKind::Data,
        _ => StdinKind::Nothing,
    }
}

/// Elsewhere stdin is never read without an explicit `-`.
#[cfg(not(any(unix, windows)))]
fn kind_of(_: &io::Stdin) -> StdinKind {
    StdinKind::Nothing
}

/// The image of a run, decoded before the model loads.
pub(crate) struct Input {
    /// Its file path, or [`STDIN_PAGE`] or [`CLIPBOARD_PAGE`].
    pub(crate) path: PathBuf,
    /// Its decoded pixels.
    pub(crate) source: SourceImage,
    /// How long the decode took, in milliseconds.
    pub(crate) decode_ms: f64,
}

impl Input {
    /// Read and decode the image at `path`.
    fn file(path: &Path) -> Result<Self> {
        let (source, decode_ms) = decode_file(path)?;
        Ok(Self {
            path: path.to_owned(),
            source,
            decode_ms,
        })
    }
}

/// The one input `run` names. The clipboard never reads stdin.
pub(crate) fn collect(run: &RunArgs) -> Result<Input> {
    if run.clipboard {
        return clipboard::collect();
    }
    collect_with(run, read_stdin, CAP)
}

/// Read the named file, or one image from stdin for `-`. `read` reads at
/// most `cap + 1` bytes; an empty stdin or more than `cap` bytes fails
/// before decoding.
pub(crate) fn collect_with(run: &RunArgs, read: impl FnOnce(u64) -> Result<Vec<u8>>, cap: u64) -> Result<Input> {
    let path = run
        .image
        .as_deref()
        .expect("recognition has one image or the clipboard");
    if path.as_os_str() != "-" {
        return Input::file(path);
    }
    let bytes = read(cap)?;
    ensure!(!bytes.is_empty(), "stdin is empty; pipe a PNG, JPEG or WebP image");
    ensure!(
        bytes.len() as u64 <= cap,
        "stdin holds more than {} MiB; save it to a file and pass its path",
        cap >> 20
    );
    let (source, decode_ms) = decode_bytes(&bytes).context("decoding the image on stdin")?;
    Ok(Input {
        path: PathBuf::from(STDIN_PAGE),
        source,
        decode_ms,
    })
}

/// Read stdin to its end, at most `cap + 1` bytes; a terminal is refused
/// ([`Usage`]), since reading it would wait for typing.
fn read_stdin(cap: u64) -> Result<Vec<u8>> {
    let stdin = io::stdin();
    ensure!(
        !stdin.is_terminal(),
        Usage("stdin is a terminal; pipe a PNG, JPEG or WebP image into it (`focr - < page.png`)".to_owned())
    );
    let mut bytes = Vec::new();
    stdin
        .lock()
        .take(cap + 1)
        .read_to_end(&mut bytes)
        .context("reading stdin")?;
    Ok(bytes)
}

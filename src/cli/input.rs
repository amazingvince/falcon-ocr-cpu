//! The inputs of `focr run`: the page paths, the paths of `--list FILE`,
//! and stdin (`-`, or implicitly when nothing else is given and stdin is
//! piped or redirected), which holds either one PNG or JPEG image or a list
//! of image paths; or, alone, the clipboard (`--clipboard`), which holds
//! files or one image. Everything is read, and a piped or copied image
//! decoded, before the model loads.
use std::{
    io::{self, IsTerminal, Read},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};

use super::{args::Usage, run_args::RunArgs};
use crate::{
    book,
    preprocess::{SourceImage, decode_bytes},
};

/// `--clipboard`: the files or the image copied to the clipboard.
mod clipboard;

#[cfg(test)]
mod tests;

/// The most stdin may hold: 256 MiB.
const CAP: u64 = 256 << 20;

/// The first bytes of every PNG file.
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The first bytes of every JPEG file.
const JPEG_SIGNATURE: &[u8] = b"\xff\xd8\xff";

/// The name of a page read from stdin, in its record and on stderr.
pub(crate) const STDIN_PAGE: &str = "<stdin>";

/// The name of a page copied to the clipboard, in its record and on stderr.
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
    // The type is read through a duplicate, which leaves stdin as it is; a
    // closed stdin has nothing to duplicate.
    let Ok(fd) = stdin.as_fd().try_clone_to_owned() else {
        return StdinKind::Nothing;
    };
    match std::fs::File::from(fd).metadata() {
        Ok(metadata) => {
            let kind = metadata.file_type();
            if kind.is_file() || kind.is_fifo() || kind.is_socket() {
                StdinKind::Data
            } else {
                StdinKind::Nothing
            }
        }
        Err(_) => StdinKind::Nothing,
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

/// The inputs of a run, in order.
pub(crate) struct Inputs {
    /// The input paths; a page held in memory is named [`STDIN_PAGE`] or
    /// [`CLIPBOARD_PAGE`].
    pub(crate) paths: Vec<PathBuf>,
    /// The page read from stdin or the clipboard, decoded, when it was an
    /// image; it is then the only input.
    pub(crate) page: Option<PipedPage>,
}

/// A page that came as an image in memory (piped on stdin, or copied to the
/// clipboard) rather than as a file.
pub(crate) struct PipedPage {
    /// Where it came from, for messages: `stdin` or `the clipboard`.
    pub(crate) origin: &'static str,
    /// Its decoded pixels.
    pub(crate) source: SourceImage,
    /// How long the decode took, in milliseconds.
    pub(crate) decode_ms: f64,
}

/// What stdin held.
#[derive(Debug, PartialEq)]
pub(crate) enum Piped {
    /// The bytes of one PNG or JPEG image.
    Image(Vec<u8>),
    /// The image paths of a list, one per line ([`book::parse_list`]).
    List(Vec<PathBuf>),
}

/// Whether `path` is `-`, stdin.
fn is_stdin(path: &Path) -> bool {
    path.as_os_str() == "-"
}

/// The inputs `run` names: the clipboard's under `--clipboard`, which is
/// the only input and never touches stdin, else the images and lists, with
/// stdin read for `-` ([`collect_with`]).
pub(crate) fn collect(run: &RunArgs) -> Result<Inputs> {
    if run.clipboard {
        return clipboard::collect();
    }
    collect_with(run, read_stdin, CAP)
}

/// The inputs `run` names, in order: the positional images, with what
/// stdin lists in place of `-`, then the `--list` paths (stdin's for
/// `--list -`). `read` reads stdin, at most `cap + 1` bytes, once; an
/// image there must be the only input, and is decoded here. Stdin named
/// twice, and an image there beside other inputs or under `--list -`, are
/// [`Usage`] errors.
pub(crate) fn collect_with(run: &RunArgs, read: impl FnOnce(u64) -> Result<Vec<u8>>, cap: u64) -> Result<Inputs> {
    let list_from_stdin = run.list.as_deref().is_some_and(is_stdin);
    let reads = run.images.iter().filter(|image| is_stdin(image)).count() + usize::from(list_from_stdin);
    ensure!(reads <= 1, Usage("stdin can be read only once".to_owned()));
    let mut listed = Vec::new();
    if reads == 1 {
        match classify(read(cap)?, cap)? {
            Piped::Image(bytes) => {
                ensure!(
                    !list_from_stdin,
                    Usage(
                        "--list - reads a list of image paths, and stdin holds an image; give it as `-` instead"
                            .to_owned()
                    )
                );
                ensure!(
                    run.images.len() == 1 && run.list.is_none(),
                    Usage(
                        "an image on stdin must be the only input; save it to a file to recognize it with other pages"
                            .to_owned()
                    )
                );
                let (source, decode_ms) = decode_bytes(&bytes).context("decoding the image on stdin")?;
                return Ok(Inputs {
                    paths: vec![PathBuf::from(STDIN_PAGE)],
                    page: Some(PipedPage {
                        origin: "stdin",
                        source,
                        decode_ms,
                    }),
                });
            }
            Piped::List(paths) => listed = paths,
        }
    }
    let mut paths = Vec::new();
    for image in &run.images {
        if is_stdin(image) {
            paths.append(&mut listed);
        } else {
            paths.push(image.clone());
        }
    }
    if let Some(list) = &run.list {
        if list_from_stdin {
            paths.append(&mut listed);
        } else {
            paths.extend(book::read_list(list)?);
        }
    }
    if paths.is_empty() {
        let source = match &run.list {
            Some(list) if !list_from_stdin => list.display().to_string(),
            _ => "stdin".to_owned(),
        };
        bail!("no input images: {source} lists none");
    }
    Ok(Inputs { paths, page: None })
}

/// Read stdin to its end, at most `cap + 1` bytes; a terminal is refused
/// ([`Usage`]), since reading it would wait for typing.
fn read_stdin(cap: u64) -> Result<Vec<u8>> {
    let stdin = io::stdin();
    ensure!(
        !stdin.is_terminal(),
        Usage(
            "stdin is a terminal; pipe a PNG or JPEG image or a list of image paths into it (`focr - < page.png`)"
                .to_owned()
        )
    );
    let mut bytes = Vec::new();
    stdin
        .lock()
        .take(cap + 1)
        .read_to_end(&mut bytes)
        .context("reading stdin")?;
    Ok(bytes)
}

/// What `bytes`, read from stdin, hold: an image when they start with the
/// PNG or JPEG signature, else a list of paths when they are UTF-8 text.
/// The decision does not use `image::guess_format`, which also matches
/// `BM` and `P1`..`P7`, the start of many a file name. Empty input, more
/// than `cap` bytes and anything else are errors.
pub(crate) fn classify(bytes: Vec<u8>, cap: u64) -> Result<Piped> {
    ensure!(
        !bytes.is_empty(),
        "stdin is empty; pipe a PNG or JPEG image or a list of image paths"
    );
    ensure!(
        bytes.len() as u64 <= cap,
        "stdin holds more than {} MiB; save it to a file and pass its path",
        cap >> 20
    );
    if bytes.starts_with(PNG_SIGNATURE) || bytes.starts_with(JPEG_SIGNATURE) {
        return Ok(Piped::Image(bytes));
    }
    match String::from_utf8(bytes) {
        Ok(text) => Ok(Piped::List(book::parse_list(&text))),
        Err(error) => {
            let bytes = error.as_bytes();
            // Naming what came is all `guess_format` is trusted with here.
            match image::guess_format(bytes) {
                Ok(format) => bail!(
                    "stdin holds a {} image; only PNG and JPEG are supported",
                    format!("{format:?}").to_uppercase()
                ),
                Err(_) => {
                    let start: Vec<String> = bytes.iter().take(8).map(|byte| format!("{byte:02x}")).collect();
                    bail!(
                        "stdin holds neither a PNG or JPEG image nor a UTF-8 list of image paths (it starts with \
                         bytes {})",
                        start.join(" ")
                    )
                }
            }
        }
    }
}

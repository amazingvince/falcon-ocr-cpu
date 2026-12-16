//! The command's own files against its standard streams. A line on stderr
//! that lands in a file the command reads, loads or writes corrupts it (a
//! line in a page list, a records journal, a JSON page, a tokenizer or a
//! model file), and so does a report on stdout. So, when stderr is a
//! regular file, every diagnostic is held in memory from the start of
//! [`super::main`] ([`start`], [`diag::hold`]), and the files the command
//! reads, loads or writes are compared with stderr as they become known
//! ([`know`]): from the arguments and the config file, which name the files
//! and every folder the command may read a model from or write pages to,
//! and, for recognition, from the inputs once a list, stdin or the
//! clipboard has given them. A match drops every line for good
//! ([`diag::seal`]) and ends the command with [`StderrIsOutput`]. Once the
//! set is complete ([`complete`], before the model is looked up, so that a
//! download and the load show as they happen) the held lines are written
//! in order, and stdout, when it is a regular file and the command prints
//! on it, must be none of those files either. A command that ends before
//! the set is complete settles at its exit ([`finish`]) from what it can
//! find without side effects (`raw.rs` when the arguments did not parse).
//! When stderr is a terminal, a pipe, a socket or a device, nothing is
//! held, and with stdout none of those files either, nothing is listed.
use std::{
    ffi::OsString,
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{Mutex, MutexGuard, PoisonError, TryLockError},
};

use anyhow::{Result, bail};

use super::{
    args::Format,
    config::Loaded,
    sink::{self, FileId, Identity, Streams, identity, page_file},
};
use crate::{book, diag};

/// The files a command line names before it is parsed.
mod raw;
#[cfg(test)]
mod tests;

/// The largest file read as a list of inputs at an early exit (a `--list`
/// file or stdin): 16 MiB, some 150,000 paths. A
/// larger list is compared once the run has read it; a command that ends
/// before that does not read it again only to compare.
const LIST_CAP: u64 = 16 << 20;

/// The error of a command whose stderr is one of its own files: the message
/// says which. It is the one error that is not printed on stderr
/// ([`StderrIsOutput::exit`]).
#[derive(Debug)]
pub(crate) struct StderrIsOutput(String);

impl std::fmt::Display for StderrIsOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StderrIsOutput {}

impl StderrIsOutput {
    /// `error` as a [`StderrIsOutput`], with or without context.
    pub(crate) fn caused(error: &anyhow::Error) -> Option<&Self> {
        error.downcast_ref::<Self>()
    }

    /// End the program with exit 1 and the refusal on stdout when that is a
    /// terminal, which is no file of the command's, else without a word:
    /// stdout may be a file that the command writes as well.
    pub(crate) fn exit(&self) -> ExitCode {
        if io::stdout().is_terminal() {
            let _ = sink::print_line(format_args!("error: {self}"));
        }
        ExitCode::FAILURE
    }
}

/// The inputs of a run that come from a list it has not read yet, and the
/// files they name: read only when the command ends before it reads them
/// itself ([`finish`]).
#[derive(Default)]
pub(crate) struct Later {
    /// The `--list` files.
    pub(crate) lists: Vec<PathBuf>,
    /// Whether stdin may hold a list.
    pub(crate) stdin: bool,
    /// The `--output-dir` folder and the format that names each input's
    /// page file in it.
    pub(crate) pages: Option<(PathBuf, Format)>,
}

/// Why a file is one of the command's, as a refusal says it ([`refusal`]).
pub(crate) enum Why {
    /// The command reads or writes it.
    Uses,
    /// An argument names it where the command expects a folder.
    Given,
    /// It is directly in this model folder, which the command may use: the
    /// lookup may read any file there, and in the cache folder a download
    /// creates and replaces files.
    InFolder(PathBuf),
}

/// A set of the command's own files, as one step of the command knows it.
#[derive(Default)]
pub(crate) struct Files {
    /// The files, by path, and why each is the command's.
    pub(crate) paths: Vec<(PathBuf, Why)>,
    /// Whether the file stdin is, if it is one, is among them: the command
    /// reads stdin.
    pub(crate) stdin: bool,
    /// The inputs still to come.
    pub(crate) later: Later,
}

/// One of the command's files that is a regular file, by identity, with
/// how a refusal names it.
struct Known {
    /// Its identity.
    identity: Identity,
    /// Its path as given, or `the file stdin reads`.
    name: String,
    /// Why it is the command's.
    why: Why,
}

/// What a command knows of its files and its streams.
struct Own {
    /// The command line, for an exit before it parses.
    args: Vec<OsString>,
    /// Whether the command line parsed, so that the files it names are
    /// known from it rather than from `args`.
    parsed: bool,
    /// The config already read to colour a parser error, if any.
    usage_config: Option<Loaded>,
    /// Stdin as a regular file, until it is known as one of the files.
    stdin: Option<FileId>,
    /// Stdout as a regular file.
    stdout: Option<Identity>,
    /// Stderr as a regular file.
    stderr: Option<Identity>,
    /// The files known so far that exist.
    known: Vec<Known>,
    /// The inputs still to come.
    later: Later,
}

impl Own {
    /// A command started with `args` and the standard `streams`.
    fn new(args: Vec<OsString>, streams: Streams) -> Self {
        Self {
            args,
            parsed: false,
            usage_config: None,
            stdin: streams.stdin,
            stdout: streams.stdout.map(Identity::File),
            stderr: streams.stderr.map(Identity::File),
            known: Vec::new(),
            later: Later::default(),
        }
    }

    /// Whether anything is compared: stdout or stderr is a regular file.
    fn compares(&self) -> bool {
        self.stdout.is_some() || self.stderr.is_some()
    }

    /// Add `known`: a refusal when it is stderr.
    fn add_known(&mut self, known: Known) -> Result<(), StderrIsOutput> {
        if self.stderr.as_ref() == Some(&known.identity) {
            return Err(StderrIsOutput(refusal("stderr", "its messages", &known)));
        }
        self.known.push(known);
        Ok(())
    }

    /// Add the file at `path`, which the command reads or writes.
    fn add(&mut self, path: &Path) -> Result<(), StderrIsOutput> {
        self.add_for(path, Why::Uses)
    }

    /// Add the file at `path`, one of the command's for `why`, if it is a
    /// regular file: one that does not exist is neither stream.
    fn add_for(&mut self, path: &Path, why: Why) -> Result<(), StderrIsOutput> {
        match identity(path) {
            identity @ Identity::File(_) => self.add_known(Known {
                identity,
                name: path.display().to_string(),
                why,
            }),
            Identity::Path(_) => Ok(()),
        }
    }

    /// Add the file stdin is, if it is a regular file.
    fn add_stdin(&mut self) -> Result<(), StderrIsOutput> {
        match self.stdin.take() {
            Some(stdin) => self.add_known(Known {
                identity: Identity::File(stdin),
                name: "the file stdin reads".to_owned(),
                why: Why::Uses,
            }),
            None => Ok(()),
        }
    }

    /// Add `files`: the paths, stdin's file when it is one of them, and the
    /// inputs still to come. The files of a model folder come last, so
    /// that a file the command also reads or writes, or was given, is
    /// refused as that.
    fn add_files(&mut self, files: Files) -> Result<(), StderrIsOutput> {
        let Files {
            mut paths,
            stdin,
            later,
        } = files;
        if stdin {
            self.add_stdin()?;
        }
        paths.sort_by_key(|(_, why)| matches!(why, Why::InFolder(_)));
        for (path, why) in paths {
            self.add_for(&path, why)?;
        }
        let Later { lists, stdin, pages } = later;
        self.later.lists.extend(lists);
        self.later.stdin |= stdin;
        if pages.is_some() {
            self.later.pages = pages;
        }
        Ok(())
    }

    /// Add `inputs` and, with `pages`, the page file of each.
    fn add_inputs(&mut self, inputs: &[PathBuf], pages: Option<&(PathBuf, Format)>) -> Result<(), StderrIsOutput> {
        for input in inputs {
            self.add(input)?;
            if let Some(file) = pages.and_then(|(dir, format)| page_file(dir, input, *format)) {
                self.add(&file)?;
            }
        }
        Ok(())
    }

    /// Add the inputs still to come, read now from the lists and from stdin,
    /// with their page files.
    fn read_later(&mut self) -> Result<(), StderrIsOutput> {
        let Later { lists, stdin, pages } = std::mem::take(&mut self.later);
        let mut inputs: Vec<PathBuf> = lists.iter().flat_map(|list| read_list(list)).collect();
        if stdin {
            inputs.extend(stdin_list());
        }
        self.add_inputs(&inputs, pages.as_ref())
    }

    /// Settle a command that ends while lines are held: add what can still
    /// be found: when the arguments did not parse, every file they name
    /// ([`raw::files`]), and then the inputs still to come.
    fn settle(&mut self) -> Result<(), StderrIsOutput> {
        if !self.parsed {
            let files = raw::files(&self.args, self.usage_config.take());
            self.add_files(files)?;
        }
        self.read_later()
    }

    /// The refusal of a command that prints on stdout, when stdout is one
    /// of the files known.
    fn check_stdout(&self) -> Result<()> {
        let Some(stdout) = &self.stdout else {
            return Ok(());
        };
        let matches = self.known.iter().filter(|known| known.identity == *stdout);
        let mut matches: Vec<&Known> = matches.collect();
        matches.sort_by_key(|known| matches!(known.why, Why::InFolder(_)));
        if let Some(file) = matches.first() {
            bail!("{}", refusal("stdout", "its output", file));
        }
        Ok(())
    }
}

/// The refusal of a command whose `stream` (`stderr` or `stdout`) is
/// `file`, where `what` it writes there (`its messages`, `its output`)
/// would land: the one wording of both refusals.
fn refusal(stream: &str, what: &str, file: &Known) -> String {
    let name = &file.name;
    match &file.why {
        Why::Uses => format!(
            "{stream} is {name}, a file this command reads or writes, where {what} would be written; redirect \
             {stream} elsewhere"
        ),
        Why::Given => format!(
            "{stream} is {name}, a path this command was given, where {what} would be written; redirect {stream} \
             elsewhere"
        ),
        Why::InFolder(dir) => format!(
            "{stream} is {name}, a file in {}, a model folder this command may use, where {what} would be written; \
             redirect {stream} to a file outside that folder",
            dir.display()
        ),
    }
}

/// The command's files and streams, from [`start`] on.
static OWN: Mutex<Option<Own>> = Mutex::new(None);

/// [`OWN`], locked; a panic elsewhere does not lose it.
fn own() -> MutexGuard<'static, Option<Own>> {
    OWN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Start a command run with `args`: look at the standard streams once, and
/// hold every diagnostic while stderr is a regular file, with a panic hook
/// that does the same with a panic's message.
///
/// A signal that ends the command before the release loses the held lines:
/// settling needs allocations and file reads, which a signal handler
/// cannot make, and the handler that clears the status line
/// (`ui/status.rs`) is installed only after the release. The lines lost
/// are those of a command the signal ended before it looked for a model.
pub(crate) fn start(args: &[OsString]) {
    let streams = Streams::of_process();
    if streams.stderr.is_some() {
        diag::hold();
        hold_panics();
    }
    *own() = Some(Own::new(args.to_vec(), streams));
}

/// Say that the command line parsed: what it names is known from it.
pub(crate) fn parsed() {
    if let Some(own) = own().as_mut() {
        own.parsed = true;
    }
}

/// Keep the config read for a usage error for the file check at exit.
/// Reading it again can block on a pipe or lose the model folder it named.
pub(crate) fn usage_config(loaded: Loaded) {
    if let Some(own) = own().as_mut() {
        own.usage_config = Some(loaded);
    }
}

/// Add `files`, listed only when stdout or stderr is a regular file: a
/// file that is stderr drops every line and is a [`StderrIsOutput`].
pub(crate) fn know(files: impl FnOnce() -> Files) -> Result<(), StderrIsOutput> {
    let mut guard = own();
    let Some(own) = guard.as_mut().filter(|own| own.compares()) else {
        return Ok(());
    };
    own.add_files(files()).inspect_err(|_| diag::seal())
}

/// Add the inputs of a run, now read, and with `pages` the page file of
/// each: the inputs still to come have come.
pub(crate) fn know_inputs(inputs: &[PathBuf], pages: Option<(&Path, Format)>) -> Result<(), StderrIsOutput> {
    let mut guard = own();
    let Some(own) = guard.as_mut().filter(|own| own.compares()) else {
        return Ok(());
    };
    own.later = Later::default();
    let pages = pages.map(|(dir, format)| (dir.to_owned(), format));
    own.add_inputs(inputs, pages.as_ref()).inspect_err(|_| diag::seal())
}

/// Every file of the command is known: write the held lines, and refuse a
/// command that `prints` on stdout when stdout is one of its files.
pub(crate) fn complete(prints: bool) -> Result<()> {
    diag::release();
    match own().as_ref() {
        Some(own) if prints => own.check_stdout(),
        _ => Ok(()),
    }
}

/// End the command with `code`, settling held lines first ([`Own::settle`]):
/// written when stderr is none of the files found, else dropped, and the
/// command refused instead.
pub(crate) fn finish(code: ExitCode) -> ExitCode {
    if !diag::is_held() {
        return code;
    }
    match settle(own().as_mut()) {
        Some(refusal) => refusal.exit(),
        None => code,
    }
}

/// Settle `own`, if any: release the held lines, or seal them and return
/// the refusal.
fn settle(own: Option<&mut Own>) -> Option<StderrIsOutput> {
    match own.map_or(Ok(()), Own::settle) {
        Ok(()) => {
            diag::release();
            None
        }
        Err(refusal) => {
            diag::seal();
            Some(refusal)
        }
    }
}

/// Install a panic hook that settles held lines before the panic's message
/// is written ([`settle`]), as an exit does, and writes no message once
/// stderr is sealed. A panic while the files are being added (the lock is
/// taken) drops the held lines and the message: what stderr is cannot be
/// told then.
fn hold_panics() {
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if diag::is_held() {
            match OWN.try_lock() {
                Ok(mut guard) => {
                    settle(guard.as_mut());
                }
                Err(TryLockError::Poisoned(poisoned)) => {
                    settle(poisoned.into_inner().as_mut());
                }
                Err(TryLockError::WouldBlock) => diag::seal(),
            }
        }
        if !diag::is_sealed() {
            report(info);
        }
    }));
}

/// The paths of the list file `path` ([`book::parse_list`]), when it is a
/// regular file of UTF-8 text no larger than [`LIST_CAP`]; else none. A
/// list that cannot be read names no page that can be known, so it adds
/// nothing, and the command's own error about it is written.
fn read_list(path: &Path) -> Vec<PathBuf> {
    let small = std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() <= LIST_CAP);
    match small.then(|| std::fs::read_to_string(path)) {
        Some(Ok(text)) => book::parse_list(&text),
        _ => Vec::new(),
    }
}

/// The paths of a list on stdin, read without moving its offset, when stdin
/// is a regular file of UTF-8 text no larger than [`LIST_CAP`]; else none.
/// It is read from its start, whatever the offset: the extra lines of a
/// stdin read from further on are only more paths to compare.
#[cfg(unix)]
fn stdin_list() -> Vec<PathBuf> {
    use std::os::{fd::AsFd, unix::fs::FileExt};
    let Some(duplicate) = io::stdin().as_fd().try_clone_to_owned().ok() else {
        return Vec::new();
    };
    let file = std::fs::File::from(duplicate);
    let len = match file.metadata() {
        Ok(metadata) if metadata.is_file() && metadata.len() <= LIST_CAP => metadata.len(),
        _ => return Vec::new(),
    };
    let mut bytes = vec![0; len as usize];
    match file
        .read_exact_at(&mut bytes, 0)
        .ok()
        .and_then(|()| String::from_utf8(bytes).ok())
    {
        Some(text) => book::parse_list(&text),
        None => Vec::new(),
    }
}

/// None: elsewhere a read of stdin moves the offset it shares with the
/// process that redirected it, so the paths a list on stdin names are
/// compared only once the run has read them. The file stdin is, is
/// compared all the same.
#[cfg(not(unix))]
fn stdin_list() -> Vec<PathBuf> {
    Vec::new()
}

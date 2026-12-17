//! Compare the command's actual files with redirected standard streams.
//! Diagnostics are held while stderr is a regular file until the input,
//! model and config files are known. A collision seals stderr rather than
//! writing a diagnostic into data the command reads or writes.
use std::{
    ffi::OsString,
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{Mutex, MutexGuard, PoisonError, TryLockError},
};

use anyhow::{Result, bail};

use super::{
    config::Loaded,
    sink::{self, FileId, Identity, Streams, identity},
};
use crate::diag;

/// The files a command line names before it is parsed.
mod raw;
#[cfg(test)]
mod tests;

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
            let _ = sink::print(format_args!("{}\n", format_args!("error: {self}")));
        }
        ExitCode::FAILURE
    }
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
    /// A regular input list could not be decoded, so its members are unknown.
    UnreadableList(String),
}

/// A set of the command's own files, as one step of the command knows it.
#[derive(Default)]
pub(crate) struct Files {
    /// The files, by path, and why each is the command's.
    pub(crate) paths: Vec<(PathBuf, Why)>,
    /// Whether the file stdin is, if it is one, is among them: the command
    /// reads stdin.
    pub(crate) stdin: bool,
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
        let why = match why {
            Why::UnreadableList(error) if self.stderr.is_some() => {
                return Err(StderrIsOutput(format!(
                    "cannot write diagnostics to redirected stderr because the input list could not be read: {error}"
                )));
            }
            Why::UnreadableList(_) => Why::Uses,
            why => why,
        };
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

    /// Add the named files and stdin when the command reads it. An
    /// explicit file takes precedence over its model-folder description.
    fn add_files(&mut self, files: Files) -> Result<(), StderrIsOutput> {
        let Files { mut paths, stdin } = files;
        if stdin {
            self.add_stdin()?;
        }
        paths.sort_by_key(|(_, why)| matches!(why, Why::InFolder(_)));
        for (path, why) in paths {
            self.add_for(&path, why)?;
        }
        Ok(())
    }

    /// Settle diagnostics from arguments that did not parse.
    fn settle(&mut self) -> Result<(), StderrIsOutput> {
        if !self.parsed {
            let files = raw::files(&self.args, self.usage_config.take());
            self.add_files(files)?;
        }
        Ok(())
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
        Why::Uses | Why::UnreadableList(_) => format!(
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

/// Register copied paths before either decoding or refusing their count.
pub(crate) fn add_inputs(inputs: &[PathBuf]) -> Result<(), StderrIsOutput> {
    let mut guard = own();
    let Some(own) = guard.as_mut().filter(|own| own.compares()) else {
        return Ok(());
    };
    for input in inputs {
        own.add(input).inspect_err(|_| diag::seal())?;
    }
    Ok(())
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

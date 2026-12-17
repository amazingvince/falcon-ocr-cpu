//! Refuse redirected streams that are regular files the command uses.
use std::{
    ffi::OsString,
    fmt,
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    process::ExitCode,
};

use anyhow::{Result, bail};

use super::{
    config::Loaded,
    sink::{self, FileId, Streams, file_id},
};

/// Files named by a command line that failed to parse.
mod raw;
#[cfg(test)]
mod tests;

/// Stderr is one of the files the command uses. This refusal must go to
/// a terminal, because writing it to a file could corrupt that file.
#[derive(Debug)]
pub(crate) struct StderrIsOutput(String);

impl std::fmt::Display for StderrIsOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for StderrIsOutput {}

impl StderrIsOutput {
    /// Show the refusal on a terminal stdout if available, and exit 1.
    pub(crate) fn exit(&self) -> ExitCode {
        if io::stdout().is_terminal() {
            let _ = sink::print(format_args!("error: {self}\n"));
        }
        ExitCode::FAILURE
    }
}

/// Why a path is one of the command's, for the refusal message.
pub(super) enum Why {
    /// The command reads or writes it.
    Uses,
    /// An argument gives a file where the command expects a folder.
    Given,
    /// The lookup can read or write it within a model folder.
    InFolder(PathBuf),
}

/// The paths the command uses, including its stdin when read as a file.
#[derive(Default)]
pub(super) struct Files {
    /// Each file's path and the reason the command uses it.
    pub(super) paths: Vec<(PathBuf, Why)>,
    /// Whether the command reads stdin.
    pub(super) stdin: bool,
}

/// Compare the command's files with stderr and, if it prints, stdout.
/// Discover the files only if there is a regular stream to compare.
pub(super) fn check(prints: bool, files: impl FnOnce() -> Files) -> Result<()> {
    let Streams { stdin, stdout, stderr } = Streams::of_process();
    let stdout = stdout.filter(|_| prints);
    if stdout.is_some() || stderr.is_some() {
        check_files(files(), Streams { stdin, stdout, stderr })?;
    }
    Ok(())
}

/// Check paths discovered while reading a clipboard or a batch manifest.
pub(crate) fn check_inputs(paths: &[PathBuf], prints: bool) -> Result<()> {
    check(prints, || Files {
        paths: paths.iter().cloned().map(|path| (path, Why::Uses)).collect(),
        stdin: false,
    })
}

/// Read the batch list once, protecting any readable member from being
/// used as the destination for batch diagnostics.
pub(crate) fn read_batch_list(list: &Path) -> Result<Vec<PathBuf>> {
    crate::book::read_list_checked(list, |paths| check_inputs(paths, false))
}

/// Protect files named by an invalid command before printing its usage error.
/// Even when parsing stops early, an append redirection can still write
/// into a file named in the command. The lexer already reads these words
/// to resolve global options, so look for the named files here as well.
pub(super) fn check_usage(args: &[OsString], command: &clap::Command, loaded: Option<Loaded>) -> Result<()> {
    check(false, || raw::files(args, command, loaded))
}

/// Compare identities once per path. A stderr match always wins, so
/// reporting a stdout collision never appends to another command file.
fn check_files(mut files: Files, streams: Streams) -> Result<()> {
    let mut stdout_match = None;
    let mut compare = |identity: &FileId, name: &dyn fmt::Display, why: &Why| -> Result<()> {
        if streams.stderr.as_ref() == Some(identity) {
            return Err(StderrIsOutput(refusal("stderr", "its messages", name, why)).into());
        }
        if stdout_match.is_none() && streams.stdout.as_ref() == Some(identity) {
            stdout_match = Some(refusal("stdout", "its output", name, why));
        }
        Ok(())
    };
    if files.stdin
        && let Some(stdin) = &streams.stdin
    {
        compare(stdin, &"the file stdin reads", &Why::Uses)?;
    }
    // An explicitly named file takes precedence over the description of
    // the model folder it is in.
    files.paths.sort_by_key(|(_, why)| matches!(why, Why::InFolder(_)));
    for (path, why) in files.paths {
        if let Some(identity) = file_id(&path) {
            compare(&identity, &path.display(), &why)?;
        }
    }
    if let Some(message) = stdout_match {
        bail!("{message}");
    }
    Ok(())
}

/// Describe the stream, its destination and why the command uses that file.
fn refusal(stream: &str, what: &str, name: &dyn fmt::Display, why: &Why) -> String {
    match why {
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

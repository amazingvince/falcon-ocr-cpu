//! A command whose stderr is a file it reads, loads or writes: an input, the
//! `--list` or `--records` file, a page's file, the config file, a model
//! file. Its lines on stderr would land in that file, where they would break
//! it (a record that `--resume` refuses, a list with a line that is no
//! page, a page that is no longer one JSON record, a tokenizer or weights
//! file that fails its digest). Such a command is refused, and nothing is
//! written to stderr: not the refusal, not any line before it
//! ([`diag::seal`](crate::diag::seal)), not any line after.
use std::{
    io::{self, IsTerminal},
    path::PathBuf,
    process::ExitCode,
};

use super::{FileId, Identity, Streams, identity};
use crate::diag;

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
    /// The refusal of a command whose stderr is `file`, after which no
    /// diagnostic is written any more.
    fn new(file: impl std::fmt::Display) -> Self {
        diag::seal();
        Self(format!(
            "stderr is {file}, a file this command reads or writes, where its messages would be written; redirect \
             stderr elsewhere"
        ))
    }

    /// `error` as a [`StderrIsOutput`], with or without context.
    pub(crate) fn caused(error: &anyhow::Error) -> Option<&Self> {
        error.downcast_ref::<Self>()
    }

    /// End the program with exit 1 and the refusal on stdout when that is a
    /// terminal, which is no file of the command's, else without a word:
    /// stdout may be a file that the command writes as well.
    pub(crate) fn exit(&self) -> ExitCode {
        if io::stdout().is_terminal() {
            let _ = super::print_line(format_args!("error: {self}"));
        }
        ExitCode::FAILURE
    }
}

/// Refuse the command when this process's stderr is a regular file that is
/// one of `files`, under any name: the files the command reads, loads or
/// writes, which `files` lists when it is called, and only when stderr is a
/// file, so that the common case lists nothing. A command checks each set
/// of files as soon as it knows it, before it writes a line: the files its
/// arguments name, the inputs and page files, the files of the model.
pub(crate) fn guard(files: impl FnOnce() -> Vec<PathBuf>) -> Result<(), StderrIsOutput> {
    guard_with(Streams::of_process().stderr, files)
}

/// [`guard`] for the stderr file `stderr`, which is none when stderr is a
/// pipe, a terminal or a device.
pub(crate) fn guard_with(stderr: Option<FileId>, files: impl FnOnce() -> Vec<PathBuf>) -> Result<(), StderrIsOutput> {
    let Some(stderr) = stderr.map(Identity::File) else {
        return Ok(());
    };
    match files().iter().find(|file| identity(file) == stderr) {
        Some(file) => Err(StderrIsOutput::new(file.display())),
        None => Ok(()),
    }
}

/// Refuse the command when stderr and the file `stdin` that the command
/// reads from stdin are one file (`focr - < list.txt 2>> list.txt`).
pub(super) fn guard_stdin(stdin: &Option<FileId>, stderr: &Option<FileId>) -> Result<(), StderrIsOutput> {
    match (stdin, stderr) {
        (Some(stdin), Some(stderr)) if stdin == stderr => Err(StderrIsOutput::new("the file stdin reads")),
        _ => Ok(()),
    }
}

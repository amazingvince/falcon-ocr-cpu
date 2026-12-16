//! The files a command reads, loads or writes, known from its arguments and
//! the config file before any line is written: what its stderr, and its
//! stdout when it prints there, must not be ([`streams::know`]). Each path
//! an argument names is [`Named`] by what the command does with it, and
//! what that makes the command's own is stated once, in [`Named::add`], for
//! a command line that parsed ([`named`]) and for one that did not
//! (`streams/raw.rs`). A folder the command may read a model from counts
//! with every regular file in it, whatever its name, so that the files the
//! model lookup can choose, and the partial downloads and the lock of the
//! cache folder, are all known before the lookup runs. The inputs a
//! `--list` file or stdin names, and their page files, come once the run
//! has read them ([`streams::know_inputs`]).
use std::path::{Path, PathBuf};

use super::{
    args::{Action, Cli, Format, ModelDir, ProductCommand},
    config::Settings,
    eval, fetch,
    lookup::LOCAL,
    product::trace_result,
    run_args::RunArgs,
    sink::{folder, page_file, reads_stdin},
    streams::{Files, Why},
};
use crate::{Model, auto::DEFAULT_OVERLAY, book::held_candidates};

/// A path an argument names, by what the command does with it. The path
/// itself is the command's own whatever is there: a file where a folder
/// is expected (`--model FILE`, `--output-dir FILE`) is still a file the
/// command was pointed at, and its refusal would be written into it.
pub(crate) enum Named {
    /// A file read or written as it is: an image, `-o`, an overlay, a
    /// report, the config file.
    File(PathBuf),
    /// A `--list` file, whose inputs come once it is read.
    List(PathBuf),
    /// A `--records` file, with the held files beside it.
    Records(PathBuf),
    /// A `--model-file`, with every file of its folder, which the
    /// tokenizer, the config and the draft heads are read from.
    ModelFile(PathBuf),
    /// A folder the model may be read from, with every file in it.
    ModelFolder(PathBuf),
    /// A trace's `--output`, with the result beside it (`.json`).
    TraceOutput(PathBuf),
    /// An `--output-dir`, with the page file of each input in it.
    PageFolder(PathBuf),
}

impl Named {
    /// Add to `files` what this path makes the command's own, the page
    /// files those of `inputs` in `format`.
    fn add(self, inputs: &[PathBuf], format: Format, files: &mut Files) {
        let paths = &mut files.paths;
        let uses = |path: PathBuf| (path, Why::Uses);
        match self {
            Self::File(path) => paths.push(uses(path)),
            Self::List(path) => {
                paths.push(uses(path.clone()));
                files.later.lists.push(path);
            }
            Self::Records(path) => {
                paths.extend(held_candidates(&path).into_iter().map(uses));
                paths.push(uses(path));
            }
            Self::ModelFile(path) => {
                paths.extend(in_folder(folder(&path)));
                paths.push(uses(path));
            }
            Self::ModelFolder(dir) => {
                paths.extend(in_folder(&dir));
                paths.push((dir, Why::Given));
            }
            Self::TraceOutput(path) => {
                paths.push(uses(trace_result(&path)));
                paths.push(uses(path));
            }
            Self::PageFolder(dir) => {
                let pages = inputs.iter().filter_map(|input| page_file(&dir, input, format));
                paths.extend(pages.map(uses));
                paths.push((dir.clone(), Why::Given));
                files.later.pages = Some((dir, format));
            }
        }
    }
}

/// What `named` make the command's own ([`Named::add`]), with `inputs`
/// the inputs known so far, whose page files are written in `format`.
pub(super) fn own(named: Vec<Named>, inputs: &[PathBuf], format: Format) -> Files {
    let mut files = Files::default();
    for named in named {
        named.add(inputs, format, &mut files);
    }
    files
}

/// The files `action` of `cli` names, under `settings`: the config file, the
/// model files and the files of each folder the command may read a model
/// from, and what the command reads and writes.
pub(super) fn named(cli: &Cli, action: &Action, settings: &Settings) -> Files {
    let mut named = Vec::new();
    named.extend(settings.read_path().map(|path| Named::File(path.to_owned())));
    named.extend(cli.model.model_file.clone().map(Named::ModelFile));
    named.extend(cli.model.w8_artifact.clone().map(Named::File));
    named.extend(cli.runner.draft_head.clone().map(Named::File));
    let mut run = None;
    match action {
        Action::Product { command, .. } => {
            named.extend(cli.product.w4_artifact.clone().map(Named::File));
            match &settings.model.value {
                ModelDir::Dir(dir) => named.push(Named::ModelFolder(dir.clone())),
                ModelDir::Auto => {
                    named.push(Named::ModelFolder(PathBuf::from(LOCAL)));
                    named.extend(fetch::cache_dir().map(Named::ModelFolder));
                }
            }
            match command {
                ProductCommand::Run(args) => {
                    run_named(args, &mut named);
                    run = Some(args);
                }
                ProductCommand::Pack(pack) => named.push(Named::File(pack.output.clone())),
                ProductCommand::Trace(trace) => named.extend([
                    Named::File(trace.fixture.clone()),
                    Named::TraceOutput(trace.output.clone()),
                ]),
                ProductCommand::Doctor(_) | ProductCommand::Inspect => {}
            }
        }
        Action::Eval(eval) => {
            named.push(Named::ModelFolder(cli.model.eval_dir().to_owned()));
            named.extend(eval::files(&eval.command));
        }
    }
    let Some(run) = run else {
        return own(named, &[], Format::Text);
    };
    let images: Vec<PathBuf> = run.images.iter().filter(|image| !is_stdin(image)).cloned().collect();
    let mut files = own(named, &images, settings.format(Format::Text));
    files.stdin = reads_stdin(run);
    // The files copied to the clipboard (`-c`) are none of these: they are
    // known once the run has read the clipboard, and a run that ends before
    // that does not read it only to compare, since reading it waits on the
    // display server and the program that owns the clipboard.
    files.later.stdin = files.stdin;
    files
}

/// Whether `path` is `-`, stdin.
fn is_stdin(path: &Path) -> bool {
    path.as_os_str() == "-"
}

/// Add the paths `run` names to `named`: the images, the `--list` file, the
/// `--records` file, the `-o` file and the `--output-dir` folder, whose
/// page files are those of the inputs.
fn run_named(run: &RunArgs, named: &mut Vec<Named>) {
    let images = run.images.iter().filter(|image| !is_stdin(image));
    named.extend(images.cloned().map(Named::File));
    named.extend(run.list.iter().filter(|list| !is_stdin(list)).cloned().map(Named::List));
    named.extend(run.records.clone().map(Named::Records));
    named.extend(run.output.clone().map(Named::File));
    named.extend(run.output_dir.clone().map(Named::PageFolder));
}

/// Every regular file directly in the model folder `dir`, as one of the
/// command's for being there ([`Why::InFolder`]).
fn in_folder(dir: &Path) -> Vec<(PathBuf, Why)> {
    let files = folder_files(dir).into_iter();
    files.map(|file| (file, Why::InFolder(dir.to_owned()))).collect()
}

/// Every regular file directly in the folder `dir` (through links), by
/// path. A folder can allow opening files by name while denying a listing.
/// In that case ask for each name the loader or downloader can use.
pub(super) fn folder_files(dir: &Path) -> Vec<PathBuf> {
    match std::fs::read_dir(dir) {
        Ok(entries) => entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_file())
            .collect(),
        Err(_) if dir.is_dir() => fetch::download_paths(dir)
            .chain(Model::CHECKPOINT_FILES.map(|name| dir.join(name)))
            .chain([dir.join(DEFAULT_OVERLAY)])
            .filter(|path| path.is_file())
            .collect(),
        Err(_) => Vec::new(),
    }
}

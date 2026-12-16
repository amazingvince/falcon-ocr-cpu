//! The files a command reads, loads or writes, known from its arguments and
//! the config file before any line is written: what its stderr, and its
//! stdout when it prints there, must not be ([`streams::know`]). A folder
//! the command may read a model from counts with every regular file in it,
//! whatever its name, so that the files the model lookup can choose, and
//! the partial downloads and the lock of the cache folder, are all known
//! before the lookup runs. The inputs a `--list` file or stdin names, and
//! their page files, come once the run has read them
//! ([`streams::know_inputs`]).
use std::path::{Path, PathBuf};

use super::{
    args::{Action, Cli, Format, ModelDir, ProductCommand},
    config::Settings,
    eval, fetch,
    lookup::LOCAL,
    run_args::RunArgs,
    sink::{folder, page_file, reads_stdin},
    streams::{Files, Later},
};
use crate::book::held_candidates;

/// The files `action` of `cli` names, under `settings`: the config file, the
/// model files and the files of each folder the command may read a model
/// from, and what the command reads and writes.
pub(super) fn named(cli: &Cli, action: &Action, settings: &Settings) -> Files {
    let mut files = Files::default();
    let paths = &mut files.paths;
    paths.extend(settings.read_path().map(Path::to_owned));
    paths.extend(cli.model.model_file.clone());
    paths.extend(cli.model.w8_artifact.clone());
    paths.extend(cli.runner.draft_head.clone());
    // The tokenizer, the config and the draft heads beside a --model-file.
    if let Some(model_file) = &cli.model.model_file {
        paths.extend(folder_files(folder(model_file)));
    }
    match action {
        Action::Product { command, .. } => {
            paths.extend(cli.product.w4_artifact.clone());
            match &settings.model.value {
                ModelDir::Dir(dir) => paths.extend(folder_files(dir)),
                ModelDir::Auto => {
                    paths.extend(folder_files(Path::new(LOCAL)));
                    paths.extend(fetch::cache_dir().iter().flat_map(|dir| folder_files(dir)));
                }
            }
            match command {
                ProductCommand::Run(run) => run_files(run, settings.format(Format::Text), &mut files),
                ProductCommand::Pack(pack) => paths.push(pack.output.clone()),
                ProductCommand::Trace(trace) => paths.extend([
                    trace.fixture.clone(),
                    trace.output.clone(),
                    trace.output.with_extension("json"),
                ]),
                ProductCommand::Doctor(_) | ProductCommand::Inspect => {}
            }
        }
        Action::Eval(eval) => {
            paths.extend(folder_files(cli.model.eval_dir()));
            paths.extend(eval::files(&eval.command));
        }
    }
    files
}

/// Add the files `run` names to `files`: the images, the `--list` file, the
/// file stdin is when the run reads it, the `--records` file and the held
/// file beside it, the `-o` file and the page file of each image under
/// `--output-dir` (written in `format`; the other files of that folder are
/// no file of the run, which writes only its pages there); and, still to
/// come, the inputs the lists name with their page files.
fn run_files(run: &RunArgs, format: Format, files: &mut Files) {
    let not_stdin = |path: &&PathBuf| path.as_os_str() != "-";
    let pages = run.output_dir.clone().map(|dir| (dir, format));
    let images = run.images.iter().filter(not_stdin);
    files.paths.extend(images.clone().cloned());
    if let Some((dir, format)) = &pages {
        files
            .paths
            .extend(images.filter_map(|image| page_file(dir, image, *format)));
    }
    files.paths.extend(run.list.iter().filter(not_stdin).cloned());
    if let Some(records) = &run.records {
        files.paths.push(records.clone());
        files.paths.extend(held_candidates(records));
    }
    files.paths.extend(run.output.clone());
    files.stdin = reads_stdin(run);
    // The files copied to the clipboard (`-c`) are none of these: they are
    // known once the run has read the clipboard, and a run that ends before
    // that does not read it only to compare, since reading it waits on the
    // display server and the program that owns the clipboard.
    files.later = Later {
        lists: run.list.iter().filter(not_stdin).cloned().collect(),
        stdin: files.stdin,
        pages,
    };
}

/// Every regular file directly in the folder `dir` (through links), by
/// path; none when `dir` cannot be read. The files a model folder serves
/// from, by any name: those the lookup picks, a partial download and the
/// download lock among them.
pub(super) fn folder_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.is_file())
        .collect()
}

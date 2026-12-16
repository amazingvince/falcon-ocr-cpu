//! The files a command names or looks for, known from its arguments, the
//! config file and the model folders it may use, before any line is
//! printed: what it reads, loads or writes, which its stderr must not be
//! ([`sink::guard_stderr`]). The files that are known only later (the
//! `--list` file's pages, a page's file under `--output-dir`, the files of
//! the model the lookup found) are checked where they become known.
use std::path::{Path, PathBuf};

use super::{
    args::{Action, Cli, ModelDir, ProductCommand},
    config::Settings,
    eval, fetch,
    lookup::LOCAL,
    run_args::RunArgs,
};
use crate::{Model, auto::DEFAULT_OVERLAY, book::held_candidates, published::PUBLISHED, tokenizer::OcrTokenizer};

/// The files `action` of `cli` names, under `settings`: the config file, the
/// model files and folders (by the names a model folder serves from), and
/// what the command reads and writes.
pub(super) fn named(cli: &Cli, action: &Action, settings: &Settings) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = settings.read_path().map(Path::to_owned).into_iter().collect();
    files.extend(cli.model.model_file.clone());
    files.extend(cli.model.w8_artifact.clone());
    files.extend(cli.runner.draft_head.clone());
    match action {
        Action::Product { command, .. } => {
            files.extend(cli.product.w4_artifact.clone());
            match &settings.model.value {
                ModelDir::Dir(dir) => files.extend(folder_files(dir)),
                ModelDir::Auto => {
                    files.extend(folder_files(Path::new(LOCAL)));
                    files.extend(fetch::cache_dir().iter().flat_map(|dir| folder_files(dir)));
                }
            }
            files.extend(match command {
                ProductCommand::Run(run) => run_files(run),
                ProductCommand::Pack(pack) => vec![pack.output.clone()],
                ProductCommand::Trace(trace) => vec![
                    trace.fixture.clone(),
                    trace.output.clone(),
                    trace.output.with_extension("json"),
                ],
                ProductCommand::Doctor(_) | ProductCommand::Inspect => Vec::new(),
            });
        }
        Action::Eval(eval) => {
            files.extend(folder_files(cli.model.eval_dir()));
            files.extend(eval::files(&eval.command));
        }
    }
    files
}

/// The files `run` names: the images and the `--list` file (not stdin),
/// the `--records` file and the held file beside it, and the `-o` file.
/// The images a list names, and the files of `--output-dir`, are known once
/// the inputs are read.
fn run_files(run: &RunArgs) -> Vec<PathBuf> {
    let not_stdin = |path: &&PathBuf| path.as_os_str() != "-";
    let mut files: Vec<PathBuf> = run.images.iter().filter(not_stdin).cloned().collect();
    files.extend(run.list.iter().filter(not_stdin).cloned());
    if let Some(records) = &run.records {
        files.push(records.clone());
        files.extend(held_candidates(records));
    }
    files.extend(run.output.clone());
    files
}

/// The files `dir` serves a model from, by name, whether it holds them or
/// not: the published files, the checkpoint with its tokenizer, and the
/// default GPTQ overlay.
pub(super) fn folder_files(dir: &Path) -> Vec<PathBuf> {
    let names = PUBLISHED
        .iter()
        .map(|file| file.name)
        .chain(Model::CHECKPOINT_FILES)
        .chain(OcrTokenizer::FILES)
        .chain([DEFAULT_OVERLAY]);
    names.map(|name| dir.join(name)).collect()
}

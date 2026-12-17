//! Files named by a command: input, model, config, and research outputs.
//! Their actual identities protect redirected stdout and stderr from
//! appending to a file the command reads or writes.
use std::path::{Path, PathBuf};

use super::{
    args::{Action, Cli, ModelDir, ProductCommand},
    config::Settings,
    eval, fetch,
    lookup::LOCAL,
    product::trace_result,
    sink::{folder, reads_stdin},
    streams::{Files, Why},
};
use crate::{Model, auto::DEFAULT_OVERLAY};

/// A path an argument names, by what the command does with it. The path
/// itself is the command's own whatever is there: a file where a folder
/// is expected (`--model FILE`) is still a file the
/// command was pointed at, and its refusal would be written into it.
pub(crate) enum Named {
    /// A file read or written as it is: an image, an overlay, a
    /// report, the config file.
    File(PathBuf),
    /// A research manifest on an invalid command line, including its readable members.
    List(PathBuf),
    /// A parsed list read failed; its members remain unknown without rereading it.
    UnreadableList(PathBuf),
    /// A `--model-file`, with every file of its folder, which the
    /// tokenizer, the config and the draft heads are read from.
    ModelFile(PathBuf),
    /// A folder the model may be read from, with every file in it.
    ModelFolder(PathBuf),
    /// A trace's `--output`, with the result beside it (`.json`).
    TraceOutput(PathBuf),
}

impl Named {
    /// Add the files read or written through this named path.
    fn add(self, files: &mut Files) {
        let paths = &mut files.paths;
        let uses = |path: PathBuf| (path, Why::Uses);
        match self {
            Self::File(path) => paths.push(uses(path)),
            Self::UnreadableList(path) => {
                let error = format!("reading the input list {}", path.display());
                paths.push((path, Why::UnreadableList(error)));
            }
            Self::List(path) => {
                // Usage errors must not wait on a manifest that is a named pipe.
                let inputs = match std::fs::metadata(&path) {
                    Ok(meta) if meta.is_file() => Some(crate::book::read_list(&path)),
                    Ok(meta) if !meta.is_dir() => Some(Err(anyhow::anyhow!(
                        "cannot inspect the contents of nonregular input list {} while reporting an error",
                        path.display()
                    ))),
                    Err(error) if error.kind() != std::io::ErrorKind::NotFound => Some(Err(error.into())),
                    _ => None,
                };
                if let Some(inputs) = inputs {
                    match inputs {
                        Ok(inputs) => paths.extend(inputs.into_iter().map(uses)),
                        Err(error) => {
                            paths.push((path, Why::UnreadableList(format!("{error:#}"))));
                            return;
                        }
                    }
                }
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
        }
    }
}

/// Collect the command's named files.
pub(super) fn own(named: Vec<Named>) -> Files {
    let mut files = Files::default();
    for named in named {
        named.add(&mut files);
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
    named.extend(cli.product.w4_artifact.clone().map(Named::File));
    named.extend(cli.runner.draft_head.clone().map(Named::File));
    let mut stdin = false;
    match action {
        Action::Product { command, .. } => {
            match &settings.model.value {
                ModelDir::Dir(dir) => named.push(Named::ModelFolder(dir.clone())),
                ModelDir::Auto => {
                    named.push(Named::ModelFolder(PathBuf::from(LOCAL)));
                    named.extend(fetch::cache_dir().map(Named::ModelFolder));
                }
            }
            match command {
                ProductCommand::Run(args) => {
                    named.extend(
                        args.image
                            .iter()
                            .filter(|image| image.as_os_str() != "-")
                            .cloned()
                            .map(Named::File),
                    );
                    stdin = reads_stdin(args);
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
    // A clipboard file is registered when the clipboard is read, before
    // it is decoded. Reading it only for an early error can block.
    Files { stdin, ..own(named) }
}

/// Every regular file directly in the model folder `dir`, as one of the
/// command's for being there ([`Why::InFolder`]).
fn in_folder(dir: &Path) -> Vec<(PathBuf, Why)> {
    let files = folder_files(dir).into_iter();
    files.map(|file| (file, Why::InFolder(dir.to_owned()))).collect()
}

/// Existing model and download files the loader can actually use. Do not
/// enumerate unrelated files such as logs in the same directory; known
/// names also work when the directory permits traversal but not listing.
pub(super) fn folder_files(dir: &Path) -> Vec<PathBuf> {
    fetch::download_paths(dir)
        .chain(Model::CHECKPOINT_FILES.map(|name| dir.join(name)))
        .chain([dir.join(DEFAULT_OVERLAY)])
        .filter(|path| path.is_file())
        .collect()
}

//! The files a command line names before it is parsed: what a usage error
//! of the parser must not be written into. Nothing is known of the command
//! then, so every argument counts as a file it may read or write: each
//! argument that names a regular file, with the value of `--flag=value`
//! and of a short flag's attached value (`-ofile`) on their own, and the
//! files of the folders the arguments name; a small text file among them is
//! read as a list of inputs ([`super::read_list`]), whose existing files
//! count too. To them come the config file the command would read and the
//! model folder its `model` key names, and the folders a model is looked
//! for in by default.
use std::{
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
};

use clap::CommandFactory;

use super::super::{
    args::{Cli, ModelDir},
    config::{self, ConfigArgs, State},
    fetch,
    files::folder_files,
    lookup::LOCAL,
};

/// The files the command line `args` (the program name first) names, as
/// far as can be told without parsing it ([`raw`](self)).
pub(super) fn files(args: &[OsString]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for arg in args.iter().skip(1) {
        for path in candidates(arg) {
            named(Path::new(path), &mut files);
        }
    }
    let mut command = Cli::command();
    command.build();
    let loaded = config::load(&ConfigArgs::of_arguments(&command, args));
    if loaded.state != State::Disabled {
        files.extend(loaded.path);
    }
    if let Some(ModelDir::Dir(dir)) = &loaded.values.model {
        files.extend(folder_files(dir));
    }
    files.extend(folder_files(Path::new(LOCAL)));
    files.extend(fetch::cache_dir().iter().flat_map(|dir| folder_files(dir)));
    files
}

/// The paths `arg` may name: itself, the value after the first `=` of a
/// long flag, and what follows a short flag's letter. An argument that is
/// not UTF-8 is taken whole.
fn candidates(arg: &OsStr) -> Vec<&OsStr> {
    let mut paths = vec![arg];
    if let Some(text) = arg.to_str() {
        if let Some((_, value)) = text.strip_prefix("--").and_then(|long| long.split_once('=')) {
            paths.push(OsStr::new(value));
        } else if let Some(short) = text.strip_prefix('-').filter(|rest| !rest.starts_with('-'))
            && let Some((letter, _)) = short.char_indices().nth(1)
        {
            paths.push(OsStr::new(&short[letter..]));
        }
    }
    paths
}

/// Add what `path` names to `files`: a regular file, with the existing
/// files of the list it holds when it is one, or the files of a folder.
fn named(path: &Path, files: &mut Vec<PathBuf>) {
    let Ok(metadata) = std::fs::metadata(path) else {
        return;
    };
    if metadata.is_dir() {
        files.extend(folder_files(path));
    } else if metadata.is_file() {
        files.push(path.to_owned());
        files.extend(super::read_list(path).into_iter().filter(|listed| listed.is_file()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_argument_names_a_path_alone_after_an_equals_sign_or_after_a_short_flag() {
        let names = |arg: &str| -> Vec<String> {
            candidates(OsStr::new(arg))
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(names("page.png"), ["page.png"]);
        assert_eq!(names("--config=c.toml"), ["--config=c.toml", "c.toml"]);
        assert_eq!(names("--records=a=b.jsonl"), ["--records=a=b.jsonl", "a=b.jsonl"]);
        assert_eq!(names("-oout.txt"), ["-oout.txt", "out.txt"]);
        assert_eq!(names("--json"), ["--json"]);
        assert_eq!(names("-o"), ["-o"]);
        assert_eq!(names("-"), ["-"]);
    }
}

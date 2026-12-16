//! The files `--output-dir` writes, one per page, and which of them a
//! `--records` file says belong to pages done earlier.
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use anyhow::{Result, bail};

use super::{Identity, Target, identity, metadata, same_file};
use crate::cli::args::{Format, Usage};

/// The file `--output-dir DIR` writes the page of `input` to:
/// `DIR/<input's file name without its extension>.txt`, or `.json` with
/// `--json`; none for an input without a file name.
pub(super) fn page_file(dir: &Path, input: &Path, format: Format) -> Option<PathBuf> {
    let mut name = input.file_stem()?.to_owned();
    name.push(match format {
        Format::Text => ".txt",
        Format::Json => ".json",
    });
    Some(dir.join(name))
}

/// Remove `file`, the `--output-dir` file of a page that failed, which an
/// earlier run of the page left: a failed page has no file, as `-o` holds
/// none of its text. The file is the page's own, since
/// [`Target::check_recorded`] refused the run where another recorded input
/// owns it. The folder of `file` exists by now (opening the display made it),
/// so `file` as written is the file that [`Target::check_recorded`] asked
/// about, resolved.
pub(super) fn remove_page_file(file: &Path) -> Result<()> {
    match std::fs::remove_file(file) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
            Err(anyhow::Error::new(error).context(format!("removing {}, the file of a failed page", file.display())))
        }
        _ => Ok(()),
    }
}

impl Target {
    /// Refuse, as a usage error, an `--output-dir` page that `runs` (the
    /// pages this run reads) whose existing file is also the file of an
    /// input with a successful record in the `--records` file `records`
    /// (`recorded`, its paths as written). The file is named after the
    /// input's file name and a record after the input's path, so `a/p.png`
    /// done by one run and `b/p.png` run by the next both write `p.txt`, and
    /// a resumed run would skip `a/p.png` with `b/p.png`'s text in its
    /// file. A page whose own record names it, under whatever spelling of
    /// its path (`./a/p.png` beside the record of `a/p.png`: the same
    /// file), may rewrite its file: one shown before a crash kept its record
    /// from landing runs again.
    ///
    /// Only a page file that exists is protected. A record gives the path of
    /// its input and not the `--output-dir` of the run that wrote it, so
    /// whether a file that is not there was `a/p.png`'s page, deleted, or
    /// belongs to a run with another folder cannot be told from the records
    /// and the naming rule; refusing on the guess would block runs that
    /// replace nothing.
    pub(crate) fn check_recorded(
        &self,
        inputs: &[PathBuf],
        runs: impl Fn(&Path) -> bool,
        records: &Path,
        recorded: &HashSet<String>,
        format: Format,
    ) -> Result<()> {
        let Self::Dir(dir, files) = self else {
            return Ok(());
        };
        if recorded.is_empty() {
            return Ok(());
        }
        let mut owners: HashMap<Identity, Vec<&str>> = HashMap::new();
        for path in recorded {
            if let Some(file) = page_file(dir, Path::new(path), format) {
                owners.entry(identity(&file)).or_default().push(path);
            }
        }
        for (input, file) in inputs.iter().zip(files) {
            if !runs(input) || !metadata(file).is_ok_and(|metadata| metadata.is_file()) {
                continue;
            }
            // A record that names the input itself, under whatever
            // spelling (`./a/p.png` beside `a/p.png`), is the input's own.
            let Some(other) = owners
                .get(&identity(file))
                .and_then(|paths| paths.iter().filter(|path| !same_file(Path::new(path), input)).min())
            else {
                continue;
            };
            bail!(Usage(format!(
                "--output-dir: {} would replace {}, the file of {other}, which has a record in {}; rename one, \
                 or use another --output-dir",
                input.display(),
                file.display(),
                records.display()
            )));
        }
        Ok(())
    }
}

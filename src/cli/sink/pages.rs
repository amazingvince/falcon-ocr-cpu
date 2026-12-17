//! The files `--output-dir` writes, one per page, and which of them a
//! `--records` file says belong to pages done earlier.
use std::{
    collections::HashMap,
    ffi::OsString,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use anyhow::{Result, bail};

use super::{Identity, Target, folder, identity, metadata, resolve, same_file};
use crate::{
    book::Pages,
    cli::args::{Format, Usage},
};

/// The file `--output-dir DIR` writes the page of `input` to:
/// `DIR/<input's file name without its extension>.txt`, or `.json` with
/// `--json`; none for an input without a file name.
pub(crate) fn page_file(dir: &Path, input: &Path, format: Format) -> Option<PathBuf> {
    let mut name = input.file_stem()?.to_owned();
    name.push(match format {
        Format::Text => ".txt",
        Format::Json => ".json",
    });
    Some(dir.join(name))
}

/// The start of the name of the temporary file a page file is written to
/// before it replaces the page file ([`write_page_file`]).
pub(super) const PARTIAL_PREFIX: &str = ".focr-";

/// The end of that name: the temporary file is
/// `.focr-<process id>-<count>.partial` in the folder of the file the page
/// replaces, where the count numbers the temporary files of one process.
pub(super) const PARTIAL_SUFFIX: &str = ".partial";

/// The temporary files one write tries before it writes in place: a name
/// that is taken is a file another process left (a run killed before its
/// rename, whose process id this one now has).
const PARTIAL_TRIES: usize = 8;

/// Follow links at a new page's name so a rename keeps the links. The output
/// folder has already been made. Leave every other component to the file
/// system: predicting missing folders with [`resolve::resolved`] could turn
/// an unreachable `missing/../notes` or `notes/` into a different file.
fn new_page_target(file: &Path) -> io::Result<PathBuf> {
    let mut target = file.to_owned();
    for _ in 0..=resolve::LINKS {
        match fs::symlink_metadata(&target) {
            Ok(entry) if entry.is_symlink() => target = folder(&target).join(fs::read_link(&target)?),
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => return Ok(target),
        }
    }
    // Never rename over a link if the chain changed during the walk.
    fs::canonicalize(file)
}

/// Write `text` as the `--output-dir` file `file`, the file of a page that
/// has been read, so that it is written whenever the file can be written
/// at all: whenever the existing file can be opened for writing, the one
/// thing [`Target::new`] checks of it, or the file can be created in its
/// folder.
///
/// A regular file is replaced whole or not at all: the text goes into a
/// temporary file in its folder (named as [`PARTIAL_SUFFIX`] says: short,
/// so that its length never depends on the page's name, and unique among
/// the runs that can share the folder, by the process id while the process
/// runs and by the count among its own pages), which is then renamed over
/// it. A write that fails there (a full disk, a file size limit) removes
/// the temporary file and leaves an earlier run's page file as it was,
/// which the page's record, still the earlier one, describes; a run killed
/// before the rename leaves the temporary file and the old page file.
///
/// Where that route cannot be taken, the page is written in place,
/// truncating the file first, as a plain write does: when the destination
/// exists and is no regular file (a link to `/dev/null`, a pipe), which a
/// rename would replace instead of writing to, and when no temporary file
/// can be made in the folder or the rename is refused (a folder that allows
/// writing its files but not creating or renaming them, a sticky folder
/// with another user's file). Only those writes are not all-or-nothing, and
/// a write that then fails leaves a cut page file; that is still better
/// than losing a page that has been read. No new record is written after
/// such a failure.
///
/// The destination is the one the system resolves: a page file that is
/// a link keeps the link and gets its target replaced, the file the output
/// checks compared with the inputs and the other outputs. A regular file
/// this process cannot open for writing is not replaced, as [`Target::new`]
/// refuses it; one that can be written gets its permissions carried over.
/// Another hard link to the old file keeps the old text, since the rename
/// puts a new file at the name.
pub(super) fn write_page_file(file: &Path, text: &str) -> io::Result<()> {
    // Ask about the complete path first. Following each link separately
    // would reset the system's link limit at every step.
    let (target, permissions) = match fs::metadata(file) {
        Ok(metadata) if !metadata.is_file() => return fs::write(file, text),
        Ok(metadata) => {
            OpenOptions::new().write(true).open(file)?;
            (fs::canonicalize(file)?, Some(metadata.permissions()))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => (new_page_target(file)?, None),
        Err(error) => return Err(error),
    };
    let Some(mut out) = Partial::create(&target) else {
        return fs::write(&target, text);
    };
    if let Err(error) = out.file.write_all(text.as_bytes()) {
        let _ = fs::remove_file(&out.path);
        return Err(error);
    }
    let renamed = permissions
        .map_or(Ok(()), |permissions| out.file.set_permissions(permissions))
        .and_then(|()| fs::rename(&out.path, &target));
    if renamed.is_err() {
        let _ = fs::remove_file(&out.path);
        return fs::write(&target, text);
    }
    Ok(())
}

/// A temporary file a page is written to before it replaces its page file.
struct Partial {
    path: PathBuf,
    file: fs::File,
}

impl Partial {
    /// A new temporary file in the folder of `target`; none when the folder
    /// does not let this process create one.
    fn create(target: &Path) -> Option<Self> {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let folder = target.parent()?;
        for _ in 0..PARTIAL_TRIES {
            let count = COUNT.fetch_add(1, Ordering::Relaxed);
            let mut name = OsString::from(PARTIAL_PREFIX);
            name.push(format!("{}-{count}{PARTIAL_SUFFIX}", std::process::id()));
            let path = folder.join(name);
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => return Some(Self { path, file }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(_) => return None,
            }
        }
        None
    }
}

/// Remove the `--output-dir` file `file` of a page that failed, which an
/// earlier run of the page left: a failed page has no file, as `-o` holds
/// none of its text. The file removed is the one a successful page would
/// have replaced ([`write_page_file`]), the resolved destination: a page
/// file that is a link keeps the link and loses its target. Only a regular
/// file holds an earlier page: a destination of another kind (a link to
/// `/dev/null`, which [`write_page_file`] writes in place) is left alone.
/// The file is the page's own, since [`Target::check_recorded`] refused the
/// run where another recorded input owns it, asking about the same resolved
/// file.
pub(super) fn remove_page_file(file: &Path) -> Result<()> {
    let Ok(target) = fs::canonicalize(file) else {
        return Ok(());
    };
    if !fs::symlink_metadata(&target).is_ok_and(|metadata| metadata.is_file()) {
        return Ok(());
    }
    match fs::remove_file(&target) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => {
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
    pub(crate) fn check_recorded<T>(
        &self,
        inputs: &[PathBuf],
        runs: impl Fn(&Path) -> bool,
        records: &Path,
        recorded: &Pages<T>,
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

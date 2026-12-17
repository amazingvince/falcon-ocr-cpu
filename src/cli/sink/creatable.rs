//! Whether an output can be made where a command names it, asked before
//! the model loads, so that no command reads pages or runs for an hour and
//! then cannot write what it made. Each check asks the file system about
//! the destination ([`resolve::destination`]) and refuses any answer but
//! "it exists" or "not found" in the system's words; around that, each
//! states what its kind of output needs: a folder that exists (`-o`,
//! `--records`, `pack`, `trace`), folders that can be made (`--output-dir`
//! and the `eval` outputs) and, for an output that must be new, a name
//! that is not taken.
use std::{
    collections::HashSet,
    fmt,
    fs::{self, OpenOptions},
    io::{self, ErrorKind},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};

use super::{
    folder,
    resolve::{self, exists, resolved},
};

/// Why `create_dir_all` cannot make a folder ([`unmakeable`]).
pub(crate) enum Unmakeable<'a> {
    /// The nearest of its names that is taken is not a directory.
    NotDirectory(&'a Path),
    /// The nearest of its names that is taken is a link to nothing: `mkdir`
    /// does not follow a link at the name it makes, so `create_dir_all`
    /// fails on it ("File exists") whether or not the folder of its target
    /// exists, and no folder is made through it.
    LinkToNothing(&'a Path),
    /// Another failure to traverse a name.
    System(io::Error),
}

impl fmt::Display for Unmakeable<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::System(error) => error.fmt(f),
            Self::NotDirectory(folder) => write!(f, "{} is not a directory", folder.display()),
            Self::LinkToNothing(folder) => write!(
                f,
                "{} is a link to {}, which does not exist, and no folder is made through a link",
                folder.display(),
                fs::read_link(resolve::entry(folder))
                    .unwrap_or_else(|_| resolved(folder))
                    .display()
            ),
        }
    }
}

/// Why `create_dir_all(dir)` would fail. Check each name in order, before
/// a `..` can hide it. A link cannot make a folder it points through, but
/// that folder may be one the run makes earlier in this very path.
pub(crate) fn unmakeable(dir: &Path) -> Option<Unmakeable<'_>> {
    match fs::metadata(dir) {
        Ok(metadata) => return (!metadata.is_dir()).then_some(Unmakeable::NotDirectory(dir)),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {}
        Err(error) => return Some(Unmakeable::System(error)),
    }
    // Only check the names after a directory reachable as written.
    // Win32 can reach `file\..` where Unix must traverse `file`.
    let folders: Vec<_> = dir.ancestors().take_while(|folder| !folder.is_dir()).collect();
    let mut made = HashSet::new();
    for folder in folders.into_iter().rev() {
        if folder.file_name().is_none() {
            continue;
        }
        let entry = resolve::entry(folder);
        match fs::metadata(&entry) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => return Some(Unmakeable::NotDirectory(folder)),
            Err(error) if error.kind() == ErrorKind::NotFound && entry.is_symlink() => {
                if let Err(error) = resolve::through_made(folder, &made) {
                    return Some(match error.kind() {
                        ErrorKind::NotFound => Unmakeable::LinkToNothing(folder),
                        _ => Unmakeable::System(error),
                    });
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                // The missing parent can hide a name too long for its
                // file system. Check it before a later `..` cancels it.
                if let Err(error) = resolve::destination(&entry) {
                    return Some(Unmakeable::System(error));
                }
                made.insert(entry);
            }
            Err(error) if error.kind() == ErrorKind::NotADirectory => return Some(Unmakeable::NotDirectory(folder)),
            Err(error) => return Some(Unmakeable::System(error)),
        }
    }
    // Looking up individual entries cannot establish that the complete
    // path stays within the system's link limit or traverses every folder.
    resolve::through_made(dir, &made).err().map(Unmakeable::System)
}

/// Whether `path` ends in a separator, a name only a folder can have.
fn ends_in_separator(path: &Path) -> bool {
    path.as_os_str()
        .as_encoded_bytes()
        .last()
        .is_some_and(|&byte| std::path::is_separator(byte as char))
}

/// Refuse `path`, which the option `flag` names (`-o`, `--records`) and the
/// run opens to create or extend without making its folder, when no file
/// can exist where that open lands, which would otherwise fail the run once
/// the model has loaded. The file system is asked about the destination
/// ([`resolve::destination`]): it must exist (the callers check what kind
/// of file it is and that it can be written) or be "not found" with the
/// folder it would be created in existing, both the one the path names and,
/// for a link, the one its target is in (a link to a file that does not
/// exist opens, and creates, that file: [`resolved`]); any other answer is
/// the refusal, with the system's reason. A name that ends in a separator
/// is refused first: the file system answers "not found" for it in a
/// folder that exists, but only a folder can have it. Whether that folder
/// can be written is not probed: a probe would create something before the
/// run is known to start, and such a folder fails the run when the file is
/// first written.
pub(crate) fn check_creatable(flag: &str, path: &Path) -> Result<()> {
    ensure!(
        !ends_in_separator(path),
        "{flag} {}: a name that ends in a separator can only be a folder",
        path.display()
    );
    if let Err(error) = resolve::destination(path) {
        bail!("{flag} {}: {error}", path.display());
    }
    // `-o` and `--records` make no folder, so the folder as written must
    // exist too: `missing/../a.txt` opens nothing while `missing` is absent.
    let landing = resolved(path);
    let missing = [folder(path), folder(&landing)]
        .into_iter()
        .find(|folder| !folder.is_dir());
    if let Some(missing) = missing {
        bail!(
            "{flag} {}: the folder {} does not exist",
            path.display(),
            missing.display()
        );
    }
    Ok(())
}

/// Check `pack --output` and `trace --output`. The safetensors writer
/// renames a sibling over the entry itself. A dangling link already has
/// a parent folder, even if its target does not. Keep the checks on
/// existing destinations, in particular a link to a directory that the
/// model or the trace's result may need.
pub(crate) fn check_tensor_output(flag: &str, path: &Path) -> Result<()> {
    if path.is_symlink() && matches!(path.try_exists(), Ok(false)) {
        return Ok(());
    }
    check_writable(flag, path)
}

/// Refuse what [`check_creatable`] refuses, a folder at the name, and a
/// regular file that does not open for writing. The trace's JSON result
/// is written through any link at its name.
pub(crate) fn check_writable(flag: &str, path: &Path) -> Result<()> {
    ensure!(!path.is_dir(), "{flag} {} is a directory", path.display());
    check_creatable(flag, path)?;
    if fs::metadata(path).is_ok_and(|metadata| metadata.is_file()) {
        OpenOptions::new()
            .write(true)
            .open(path)
            .with_context(|| format!("{flag} {}", path.display()))?;
    }
    Ok(())
}

/// Refuse the new output `path`, which `what` names in the message (a
/// report, a top-K dump, a trace or its sidecar, the Gram folder), that a
/// `focr eval` command writes once its pages have run: its missing folders
/// are made with `create_dir_all`, then the file is created with
/// `create_new`, or, when `folder` is set, the folder with `create_dir`. So
/// the name must not be taken ([`exists`]: a link at it too, which
/// `create_new` refuses), a file's name must not end in a separator, the
/// file system must answer "not found" for it and nothing else
/// ([`resolve::destination`]: not a loop of links or a name too long), and
/// the folders before it must be ones `create_dir_all` can make
/// ([`unmakeable`]). Whether a folder can be written is not probed.
pub(crate) fn check_new_output(what: &str, path: &Path, folder: bool) -> Result<()> {
    ensure!(!exists(path), "{what} already exists");
    ensure!(
        folder || !ends_in_separator(path),
        "{what} {}: a name that ends in a separator can only be a folder",
        path.display()
    );
    if let Err(error) = resolve::destination(path) {
        bail!("{what} {}: {error}", path.display());
    }
    if let Some(problem) = unmakeable(super::folder(path)) {
        bail!("{what} {}: {problem}", path.display());
    }
    Ok(())
}

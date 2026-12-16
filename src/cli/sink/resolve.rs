//! Where a path lands once the run has made the folders it lacks, which is
//! what every comparison of two output paths ([`identity`], [`same_file`],
//! `place`) is made on.
//!
//! [`identity`]: super::identity
//! [`same_file`]: super::same_file
use std::{
    ffi::OsString,
    fs, io,
    path::{Component, Path, PathBuf},
};

/// The links followed to a file that does not exist, which ends a loop of
/// them: as many as Linux follows in one path.
const LINKS: usize = 40;

/// `path` resolved as the kernel resolves it once `create_dir_all` has made
/// the folders it lacks, so that two spellings of one path compare equal:
/// the file with every link, `.` and `..` followed, or, when it does not
/// exist, the part of it that exists resolved and the names after it kept.
/// A `..` goes back one folder of what the path made so far, a folder that
/// the run will make (`generated/../a.txt` is `a.txt`), or else one folder
/// up from the resolved part, which a link there may have moved
/// (`scratch/../out/..` with `scratch` absent and `out` a link to
/// `actual/deep` is `actual`). A link to a file that does not exist is that
/// file, which writing the link would create.
pub(super) fn resolved(path: &Path) -> PathBuf {
    if let Ok(resolved) = fs::canonicalize(path) {
        return resolved;
    }
    let mut walk = Walk {
        real: fs::canonicalize(".").unwrap_or_else(|_| PathBuf::from(".")),
        missing: Vec::new(),
        links: 0,
    };
    walk.feed(path);
    walk.missing.iter().fold(walk.real, |path, name| path.join(name))
}

/// The metadata of `path` as the file system will answer it once the run
/// has made the folders `path` lacks: of the file at [`resolved`]`(path)`,
/// which is the one that a write to `path` then hits. Every question about
/// an output the run creates the folders of (does it exist, is it a file or
/// a folder, can it be opened to be replaced) is asked through this and
/// [`exists`], never of `path` as written, which a missing folder before a
/// `..` makes answer "no such file" for a file that exists.
pub(super) fn metadata(path: &Path) -> io::Result<fs::Metadata> {
    fs::metadata(resolved(path))
}

/// Whether the name `path` is taken once the run has made the folders it
/// lacks ([`metadata`]): by a file, a folder or a link, a link to nothing
/// included, which `create_new` and `create_dir` refuse as they refuse a
/// file. This is the check before a command writes an output that must not
/// exist yet; the file at the end of a link is not asked about.
pub(crate) fn exists(path: &Path) -> bool {
    match (path.parent(), path.file_name()) {
        (Some(folder), Some(name)) => fs::symlink_metadata(resolved(folder).join(name)).is_ok(),
        _ => metadata(path).is_ok(),
    }
}

/// A path walked one name at a time.
struct Walk {
    /// What the names so far name, as far as it exists: canonical.
    real: PathBuf,
    /// The names after it that do not exist, which the run will make as
    /// folders, so that a `..` after one is the folder it was made in.
    missing: Vec<OsString>,
    /// The links followed so far.
    links: usize,
}

impl Walk {
    /// Walk the components of `path`, from the root when it has one, else
    /// from where the walk is.
    fn feed(&mut self, path: &Path) {
        let mut components = path.components().peekable();
        let mut root = PathBuf::new();
        while let Some(&component @ (Component::Prefix(_) | Component::RootDir)) = components.peek() {
            root.push(component);
            components.next();
        }
        if !root.as_os_str().is_empty() {
            self.real = fs::canonicalize(&root).unwrap_or(root);
            self.missing.clear();
        }
        for component in components {
            self.step(component);
        }
    }

    /// Walk one component.
    fn step(&mut self, component: Component<'_>) {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                if self.missing.pop().is_none() {
                    self.real.pop();
                }
            }
            Component::Normal(name) => {
                if !self.missing.is_empty() {
                    self.missing.push(name.to_owned());
                    return;
                }
                let next = self.real.join(name);
                match fs::symlink_metadata(&next) {
                    Ok(metadata) if metadata.file_type().is_symlink() => self.follow(next),
                    Ok(_) => self.real = fs::canonicalize(&next).unwrap_or(next),
                    Err(_) => self.missing.push(name.to_owned()),
                }
            }
        }
    }

    /// Walk what the link `link` holds, from the folder it is in, or from
    /// the root when it is absolute. A link past the limit, or one that
    /// cannot be read, stays as it is.
    fn follow(&mut self, link: PathBuf) {
        match fs::read_link(&link) {
            Ok(target) if self.links < LINKS => {
                self.links += 1;
                self.feed(&target);
            }
            _ => self.real = link,
        }
    }
}

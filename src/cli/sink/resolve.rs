//! Where a path lands once the run has made the folders it lacks, which is
//! what every comparison of two output paths ([`identity`], [`same_file`],
//! `place`) is made on.
//!
//! [`identity`]: super::identity
//! [`same_file`]: super::same_file
use std::{
    collections::HashSet,
    fs, io,
    path::{Component, Path, PathBuf},
};

/// The links followed to a file that does not exist, which ends a loop of
/// them: as many as Linux follows in one path.
pub(super) const LINKS: usize = 40;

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
    Walk::resolve(path, &mut |_| {}).real
}

/// Traverse `dir` from its start, so that links on both sides of a
/// missing folder count together. A link can use folders made earlier
/// in the path but cannot make any of its own, even before a `..`.
pub(super) fn through_made(dir: &Path, made: &HashSet<PathBuf>) -> io::Result<()> {
    // Win32 resolves `..` before following ordinary paths. Its verbatim
    // paths, which `absolute` leaves alone, have their own rules.
    #[cfg(windows)]
    let dir = &std::path::absolute(dir)?;
    let mut result = Ok(());
    let walk = Walk::resolve(dir, &mut |path| {
        if result.is_ok() && !made.contains(path) {
            // Looking up `.` inside the folder requires search permission.
            // Reading the folder's own metadata does not.
            result = fs::metadata(path.join(".")).map(drop);
        }
    });
    if walk.links > LINKS {
        return Err(io::Error::other(format!(
            "more than {LINKS} symbolic links in the path"
        )));
    }
    result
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

/// What the file system answers, asked without creating anything, about
/// the file that a write to `path` creates or replaces once the run has made
/// the folders `path` lacks ([`resolved`]): its metadata when it exists,
/// `None` when it does not, and otherwise the system's own reason why no
/// file can be there (a loop of links, a name longer than the file system
/// takes, a folder on the way that is a file or cannot be searched). Every
/// output is asked this before the model loads, so that a run never reads a
/// page that it then cannot write.
///
/// The names of the folders the run will make, and the file's, are each
/// asked in the nearest folder that exists: the folders the run makes are on
/// that file system, and the kernel reports a missing folder before it
/// looks at the names after it, so asking the whole path would answer "not
/// found" for a name the file system cannot hold. A name asked this way may
/// exist there; only an error other than "not found" counts.
pub(super) fn destination(path: &Path) -> io::Result<Option<fs::Metadata>> {
    let landing = resolved(path);
    match fs::metadata(&landing) {
        Ok(metadata) => return Ok(Some(metadata)),
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        Err(_) => {}
    }
    let mut names = Vec::new();
    let mut nearest = landing.as_path();
    while let (Some(folder), Some(name)) = (nearest.parent(), nearest.file_name()) {
        names.push(name);
        nearest = folder;
        if fs::symlink_metadata(nearest).is_ok() {
            break;
        }
    }
    for name in names {
        match fs::symlink_metadata(nearest.join(name)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
    }
    Ok(None)
}

/// Where the last entry of `path` sits once its parent folders are made.
/// A link at that name is left to the operation on the entry itself.
pub(super) fn entry(path: &Path) -> PathBuf {
    match (path.parent(), path.file_name()) {
        (Some(folder), Some(name)) => resolved(folder).join(name),
        _ => resolved(path),
    }
}

/// Whether the name `path` is taken once the run has made the folders it
/// lacks ([`metadata`]): by a file, a folder or a link, a link to nothing
/// included, which `create_new` and `create_dir` refuse as they refuse a
/// file. This is the check before a command writes an output that must not
/// exist yet; the file at the end of a link is not asked about.
pub(super) fn exists(path: &Path) -> bool {
    fs::symlink_metadata(entry(path)).is_ok()
}

/// A path walked one name at a time.
struct Walk {
    /// The path so far, canonical as far as it exists.
    real: PathBuf,
    /// How many names at the end of `real` do not exist.
    missing: usize,
    /// The links followed so far.
    links: usize,
}

impl Walk {
    /// Visit each name reached, following links, before a later `..` can
    /// cancel it. For a comparison only the final path matters.
    fn resolve(path: &Path, visit: &mut impl FnMut(&Path)) -> Self {
        let mut walk = Self {
            real: fs::canonicalize(".").unwrap_or_else(|_| PathBuf::from(".")),
            missing: 0,
            links: 0,
        };
        walk.feed(path, visit);
        walk
    }

    /// Walk the components of `path`, from the root when it has one, else
    /// from where the walk is.
    fn feed(&mut self, path: &Path, visit: &mut impl FnMut(&Path)) {
        let mut components = path.components().peekable();
        let mut root = PathBuf::new();
        while let Some(&component @ (Component::Prefix(_) | Component::RootDir)) = components.peek() {
            root.push(component);
            components.next();
        }
        if !root.as_os_str().is_empty() {
            self.real = fs::canonicalize(&root).unwrap_or(root);
            self.missing = 0;
        }
        for component in components {
            self.step(component, visit);
        }
    }

    /// Walk one component.
    fn step(&mut self, component: Component<'_>, visit: &mut impl FnMut(&Path)) {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                self.missing = self.missing.saturating_sub(1);
                self.real.pop();
            }
            Component::Normal(name) => {
                if self.missing > 0 {
                    self.real.push(name);
                    self.missing += 1;
                } else {
                    let next = self.real.join(name);
                    match fs::symlink_metadata(&next) {
                        Ok(metadata) if metadata.is_symlink() => return self.follow(next, visit),
                        Ok(_) => self.real = fs::canonicalize(&next).unwrap_or(next),
                        Err(_) => {
                            self.real = next;
                            self.missing = 1;
                        }
                    }
                }
                visit(&self.real);
            }
        }
    }

    /// Walk what the link `link` holds, from the folder it is in, or from
    /// the root when it is absolute. A link past the limit, or one that
    /// cannot be read, stays as it is.
    fn follow(&mut self, link: PathBuf, visit: &mut impl FnMut(&Path)) {
        self.links += 1;
        match fs::read_link(&link) {
            Ok(target) if self.links <= LINKS => self.feed(&target, visit),
            _ => {
                self.real = link;
                visit(&self.real);
            }
        }
    }
}

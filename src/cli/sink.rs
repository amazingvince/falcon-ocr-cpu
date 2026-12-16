//! Where `focr run` writes each page. The display shows it, as its text or
//! as its JSON record, on stdout, in the `-o` file or in a file of its own
//! under `--output-dir`; the `--records` file, which `--resume` continues,
//! gets every record whatever the display shows. [`Target`] checks the
//! display's flags before the model loads, and [`Sink`] writes the pages.
use std::{
    collections::HashMap,
    ffi::{OsStr, OsString},
    fs::{File, OpenOptions},
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};

use super::{
    args::{Format, Usage},
    run_args::RunArgs,
    ui,
};
use crate::{
    GenerationOptions, OcrResult,
    book::{append, record_line},
};

mod pages;
/// Where a path lands once the run has made its folders.
mod resolve;
#[cfg(test)]
mod tests;

pub(crate) use pages::page_file;
pub(crate) use resolve::exists;
use resolve::{metadata, resolved};

/// The error of a command whose stdout is a pipe that its reader closed
/// (`focr … | head`): a report ([`print`]), or a run's display while no
/// `--records` file keeps the records. The command stops, and the program
/// exits 1 without another word.
#[derive(Debug)]
pub(crate) struct StdoutClosed;

impl std::fmt::Display for StdoutClosed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stdout was closed")
    }
}

impl std::error::Error for StdoutClosed {}

impl StdoutClosed {
    /// Whether `error` is [`StdoutClosed`], with or without context.
    pub(crate) fn caused(error: &anyhow::Error) -> bool {
        error.downcast_ref::<Self>().is_some()
    }
}

/// Write `text` to a locked stdout and flush it, as `print!` does, but a
/// reader that closed the pipe is [`StdoutClosed`] where `print!` panics.
pub(crate) fn print(text: impl std::fmt::Display) -> Result<()> {
    let mut stdout = io::stdout().lock();
    write!(stdout, "{text}")
        .and_then(|()| stdout.flush())
        .map_err(stdout_error)
}

/// [`print`] of `line` and a newline, as `println!`.
pub(crate) fn print_line(line: impl std::fmt::Display) -> Result<()> {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{line}")
        .and_then(|()| stdout.flush())
        .map_err(stdout_error)
}

/// The error of a failed write to stdout: [`StdoutClosed`] for a closed
/// pipe.
fn stdout_error(error: io::Error) -> anyhow::Error {
    match error.kind() {
        io::ErrorKind::BrokenPipe => StdoutClosed.into(),
        _ => anyhow::Error::new(error).context("stdout"),
    }
}

/// The display of a run as its flags name it: checked before the model
/// loads ([`Target::new`]) and opened after it ([`Target::open`]).
pub(crate) enum Target {
    /// Standard output, which is none of the run's files when it is a
    /// regular file ([`streams::complete`](super::streams::complete)).
    Stdout,
    /// `-o FILE`.
    File(PathBuf),
    /// `--output-dir DIR`, and the file of each input in it, by input index.
    Dir(PathBuf, Vec<PathBuf>),
}

/// The process's standard streams as the display's checks see them: the
/// [`FileId`] of each that is a regular file (`< page.png`, `> out.txt`,
/// `2>> log`). A pipe, a terminal or a device is `None`, and is never
/// compared with anything. Stdout and stderr may share a file (`> log
/// 2>&1`), and are not compared with one another.
#[derive(Default)]
pub(crate) struct Streams {
    /// Standard input.
    pub(crate) stdin: Option<FileId>,
    /// Standard output.
    pub(crate) stdout: Option<FileId>,
    /// Standard error.
    pub(crate) stderr: Option<FileId>,
}

impl Streams {
    /// This process's streams.
    #[cfg(unix)]
    pub(crate) fn of_process() -> Self {
        Self {
            stdin: stream_file(io::stdin()),
            stdout: stream_file(io::stdout()),
            stderr: stream_file(io::stderr()),
        }
    }

    /// This process's streams.
    #[cfg(not(unix))]
    pub(crate) fn of_process() -> Self {
        Self {
            stdin: stream_file(same_file::Handle::stdin()),
            stdout: stream_file(same_file::Handle::stdout()),
            stderr: stream_file(same_file::Handle::stderr()),
        }
    }
}

/// The identity of the open `stream` when it is a regular file, read
/// through a duplicate of its descriptor, which leaves the stream as it is.
#[cfg(unix)]
fn stream_file(stream: impl std::os::fd::AsFd) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let metadata = stream_metadata(&stream)?;
    metadata.is_file().then(|| (metadata.dev(), metadata.ino()))
}

/// The metadata of the open standard `stream`, read through a duplicate of
/// its descriptor, which leaves the stream as it is; `None` for a closed
/// stream, which has nothing to duplicate.
#[cfg(unix)]
pub(crate) fn stream_metadata(stream: &impl std::os::fd::AsFd) -> Option<std::fs::Metadata> {
    let duplicate = stream.as_fd().try_clone_to_owned().ok()?;
    File::from(duplicate).metadata().ok()
}

/// The identity of the standard stream `handle` when it is a regular file.
#[cfg(not(unix))]
fn stream_file(handle: io::Result<same_file::Handle>) -> Option<FileId> {
    let handle = handle.ok()?;
    let regular = handle.as_file().metadata().is_ok_and(|metadata| metadata.is_file());
    regular.then_some(handle)
}

/// Whether `run` reads stdin: `-` among its images (which the parser adds
/// when nothing else is given and stdin holds data) or `--list -`.
pub(crate) fn reads_stdin(run: &RunArgs) -> bool {
    let dash = |path: &Path| path.as_os_str() == "-";
    !run.clipboard && (run.images.iter().any(|image| dash(image)) || run.list.as_deref().is_some_and(dash))
}

impl Target {
    /// The display `run` asks for, for `inputs` shown in `format`, checked:
    /// `-o` names a file, in a folder that exists, that is none of the
    /// run's other files (an input, the `--list` file, the `--records`
    /// file, the file stdin reads when the run reads it) and that can be
    /// written if it exists; `--output-dir` is a directory or can be made
    /// one, is not the `--records` file or below it, and gives every input
    /// a file of its own that is none of those either, nor a directory,
    /// and can be written if it exists. Of `streams`, only stdin counts
    /// here: stdout as the display and stderr are compared with every file
    /// of the run before ([`streams`](super::streams)).
    /// Files are compared by [`identity`], so a link is the file it links,
    /// and two names in the directory that are links to one file are one
    /// file.
    /// `piped` names where the one input came from when it is a page held
    /// in memory (`stdin`), which has no file name for `--output-dir`.
    /// Nothing is created or changed.
    pub(crate) fn new(
        run: &RunArgs,
        inputs: &[PathBuf],
        piped: Option<&str>,
        format: Format,
        streams: Streams,
    ) -> Result<Self> {
        if let Some(origin) = piped {
            ensure!(
                run.output_dir.is_none(),
                Usage(format!("{origin} has no file name; use -o FILE"))
            );
        }
        let stdin = streams.stdin;
        // The files the display must not replace, by `identity`.
        let mut others: Protected = inputs
            .iter()
            .filter(|_| piped.is_none())
            .map(|input| (identity(input), format!("the input {}", input.display())))
            .collect();
        if let Some(list) = run.list.as_ref().filter(|list| list.as_os_str() != "-") {
            others.insert(identity(list), format!("the --list file {}", list.display()));
        }
        if let Some(records) = &run.records {
            others.insert(identity(records), format!("the --records file {}", records.display()));
        }
        if let Some(stdin) = stdin.filter(|_| reads_stdin(run)) {
            others
                .entry(Identity::File(stdin))
                .or_insert_with(|| "the file stdin reads".to_owned());
        }
        // `-o` never makes its folder, so its checks ask the path as written,
        // which is where its write goes.
        if let Some(path) = &run.output {
            ensure!(
                !path.is_dir(),
                "-o {} is a directory; --output-dir DIR writes one file per input",
                path.display()
            );
            // The file the write creates must be able to exist, or the run
            // would read a page and lose it.
            check_creatable("-o", path)?;
            let target = Self::File(path.clone());
            target.check_protected(&others)?;
            // Opened to write without truncating it, so that only the run's
            // first page replaces it ([`Replace`]).
            if std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file()) {
                OpenOptions::new()
                    .write(true)
                    .open(path)
                    .with_context(|| format!("-o {}", path.display()))?;
            }
            return Ok(target);
        }
        let Some(dir) = &run.output_dir else {
            return Ok(Self::Stdout);
        };
        // DIR is made by `create_dir_all` once the model has loaded: the
        // nearest of its folders that exists must be a directory, and the
        // --records file, created before it, must not be DIR or a folder
        // above it. Whether that folder can be written is not probed: that
        // would create something before the run has a page, and a folder
        // that cannot be written fails the run at its first page. Every
        // question about DIR and its files is asked of where the path lands
        // once DIR is made ([`metadata`]), which is where the pages go: DIR
        // as written may name a folder not made yet before a `..`.
        if let Some(records) = &run.records {
            ensure!(
                !place(dir).starts_with(place(records)),
                "--records {} is the --output-dir folder {} or a folder above it",
                records.display(),
                dir.display()
            );
        }
        // The nearest of DIR's names that is taken decides. A link to
        // nothing is taken (its name exists) and is no folder: `mkdir` does
        // not follow a link at the name it makes, so `create_dir_all` fails
        // on it ("File exists") whether or not the folder of its target
        // exists, and no folder is made through it.
        let existing = dir.ancestors().find_map(|folder| {
            let folder = if folder.as_os_str().is_empty() {
                Path::new(".")
            } else {
                folder
            };
            match metadata(folder) {
                Ok(metadata) => Some((folder, Some(metadata.is_dir()))),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound && exists(folder) => Some((folder, None)),
                Err(_) => None,
            }
        });
        match existing {
            Some((folder, Some(false))) if folder == dir.as_path() => {
                bail!("--output-dir {} is not a directory", dir.display())
            }
            Some((folder, Some(false))) => bail!(
                "--output-dir {}: {} is not a directory",
                dir.display(),
                folder.display()
            ),
            Some((folder, None)) => bail!(
                "--output-dir {}: {} is a link to {}, which does not exist, and no folder is made through a link",
                dir.display(),
                folder.display(),
                resolved(folder).display()
            ),
            _ => {}
        }
        // Any other reason the file system gives why DIR cannot be there (a
        // loop of links, a name too long) is the refusal, in its words. The
        // walk above comes first for what it words better: a file on the
        // way, and a link to nothing, which the file system answers "not
        // found" for but `create_dir_all` cannot make.
        if let Err(error) = resolve::destination(dir) {
            bail!("--output-dir {}: {error}", dir.display());
        }
        // Each input's file by `identity`, with the input: one file is two
        // inputs of one name, or two names DIR already holds as links.
        let mut written: HashMap<Identity, (&Path, PathBuf)> = HashMap::new();
        let mut files = Vec::with_capacity(inputs.len());
        for input in inputs {
            let Some(file) = pages::page_file(dir, input, format) else {
                bail!(Usage(format!(
                    "--output-dir names each file after its input, and {} has no file name",
                    input.display()
                )));
            };
            let id = identity(&file);
            // An input given twice writes its one file twice.
            if let Some((earlier, first)) = written.get(&id)
                && identity(earlier) != identity(input)
            {
                // One name is the command's mistake; two names of one file
                // are what DIR holds.
                ensure!(
                    fold(first.as_os_str()) != fold(file.as_os_str()),
                    Usage(format!(
                        "--output-dir: {} and {} would both write {}; rename one, or use -o FILE",
                        earlier.display(),
                        input.display(),
                        file.display()
                    ))
                );
                bail!(
                    "--output-dir: {} and {} are one file, which {} and {} would both write",
                    first.display(),
                    file.display(),
                    earlier.display(),
                    input.display()
                );
            }
            Self::check_dir_file(&file, &others)?;
            // A page's file that exists is a file that can be written, as
            // -o's is, so that the run does not fail after reading the page:
            // a regular file that opens for writing is all that
            // `pages::write_page_file` needs, which replaces it by a rename
            // or, where it cannot, writes it in place. Another kind of file
            // is not opened here (a pipe would wait for a reader): the page
            // is written to it in place, as to any file. A file that does
            // not exist must be one the file system can create there; any
            // other answer (a name too long, a loop of links) is the refusal.
            match resolve::destination(&file) {
                Ok(Some(metadata)) if metadata.is_dir() => {
                    bail!("--output-dir would write {}, which is a directory", file.display())
                }
                Ok(Some(metadata)) if metadata.is_file() => {
                    OpenOptions::new()
                        .write(true)
                        .open(resolved(&file))
                        .with_context(|| format!("--output-dir would write {}", file.display()))?;
                }
                Ok(_) => {}
                Err(error) => bail!("--output-dir would write {}: {error}", file.display()),
            }
            written.entry(id).or_insert((input, file.clone()));
            files.push(file);
        }
        Ok(Self::Dir(dir.clone(), files))
    }

    /// Refuse a display file that is one of
    /// `files`, which are `what` the message calls them: the files the run
    /// loads its model and settings from, known only once the model is
    /// found (a page written there would replace a file that stays mapped
    /// while the model runs), or the file that keeps held pages.
    pub(crate) fn check_loaded(&self, files: &[PathBuf], what: &str) -> Result<()> {
        self.check_protected(&protect(files, what))
    }

    /// Refuse a display file that is one of the `protected` files, which
    /// the display would replace or write into. The one place that words
    /// that refusal, for the files known before the model loads
    /// ([`Target::new`]) and after ([`Target::check_loaded`],
    /// [`RunJob::check_loaded`]). Stdout as the display is compared with
    /// every file of the run before ([`streams`](super::streams)).
    ///
    /// [`RunJob::check_loaded`]: super::run::RunJob::check_loaded
    pub(crate) fn check_protected(&self, protected: &Protected) -> Result<()> {
        match self {
            Self::Stdout => {}
            Self::File(path) => {
                if let Some(other) = protected.get(&identity(path)) {
                    bail!("-o {} is {other}, which -o would replace", path.display());
                }
            }
            Self::Dir(_, files) => {
                for file in files {
                    Self::check_dir_file(file, protected)?;
                }
            }
        }
        Ok(())
    }

    /// Refuse the `--output-dir` page file `file` when it is one of the
    /// `protected` files.
    fn check_dir_file(file: &Path, protected: &Protected) -> Result<()> {
        if let Some(other) = protected.get(&identity(file)) {
            bail!("--output-dir would write {}, which is {other}", file.display());
        }
        Ok(())
    }

    /// Where the display goes, in full: `stdout`, the `-o` file, or the
    /// `--output-dir` folder with a separator after it (`out/`).
    pub(crate) fn name(&self) -> String {
        match self {
            Self::Stdout => "stdout".to_owned(),
            Self::File(path) => path.display().to_string(),
            Self::Dir(dir, _) => {
                let dir = dir.display().to_string();
                match dir.ends_with(std::path::is_separator) {
                    true => dir,
                    false => format!("{dir}{}", std::path::MAIN_SEPARATOR),
                }
            }
        }
    }

    /// Whether the display is stdout and stdout is a terminal, where a
    /// page's text can stream as it decodes ([`Out::Streamed`]).
    pub(crate) fn is_terminal(&self) -> bool {
        matches!(self, Self::Stdout) && io::stdout().is_terminal()
    }

    /// Open the display once the model has loaded: stdout as it is (with
    /// form feeds unless it is a terminal), the `-o` file to be created or
    /// replaced by the first page written to it ([`Replace`]), the
    /// `--output-dir` folder created when missing.
    pub(crate) fn open(self) -> Result<Out<Box<dyn Write>>> {
        Ok(match self {
            Self::Stdout => {
                let stdout = io::stdout();
                let terminal = stdout.is_terminal();
                Out::Write {
                    w: match terminal {
                        true => Box::new(AboveStatus(stdout)),
                        false => Box::new(stdout),
                    },
                    file: None,
                    form_feeds: !terminal,
                }
            }
            Self::File(path) => Out::Write {
                file: Some(path.clone()),
                w: Box::new(Replace { path, file: None }),
                form_feeds: true,
            },
            Self::Dir(dir, files) => {
                std::fs::create_dir_all(&dir).with_context(|| format!("creating --output-dir {}", dir.display()))?;
                Out::Dir(files)
            }
        })
    }
}

/// Stdout on a terminal, which a run's status line on stderr shares: a
/// page is written above the line, as a diagnostic is ([`Ui::suspend`]),
/// so the line is cleared first and drawn again after, and no diagnostic
/// cuts into the page.
///
/// [`Ui::suspend`]: super::ui::Ui::suspend
struct AboveStatus(io::Stdout);

impl AboveStatus {
    /// Run `write` above the status line, if one is drawn.
    fn above(write: &mut dyn FnMut()) {
        match ui::installed() {
            Some(ui) => ui.suspend(write),
            None => write(),
        }
    }
}

impl Write for AboveStatus {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut written = Ok(0);
        Self::above(&mut || written = self.0.write(bytes));
        written
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }

    /// All of `bytes`, flushed, in one pass above the line.
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        let mut written = Ok(());
        Self::above(&mut || written = self.0.write_all(bytes).and_then(|()| self.0.flush()));
        written
    }
}

/// The `-o` file, created (or emptied) by its first write or flush, which
/// is the run's first page: a run that writes no page leaves an existing
/// file as it was and creates none.
struct Replace {
    /// The file's path.
    path: PathBuf,
    /// The file, once created.
    file: Option<File>,
}

impl Replace {
    /// The file, created now if it was not.
    fn file(&mut self) -> io::Result<&mut File> {
        let file = match self.file.take() {
            Some(file) => file,
            None => File::create(&self.path)?,
        };
        Ok(self.file.insert(file))
    }
}

impl Write for Replace {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.file()?.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file()?.flush()
    }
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
/// folder that exists, but only a folder can have it.
/// Whether that folder can be written is not probed: a probe would create
/// something before the run is known to start, and such a folder fails the
/// run when the file is first written.
pub(crate) fn check_creatable(flag: &str, path: &Path) -> Result<()> {
    ensure!(
        !path
            .as_os_str()
            .as_encoded_bytes()
            .last()
            .is_some_and(|&byte| std::path::is_separator(byte as char)),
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

/// The folder `path` is in: its parent, or `.` for a bare file name.
pub(crate) fn folder(path: &Path) -> &Path {
    match path.parent() {
        Some(folder) if !folder.as_os_str().is_empty() => folder,
        _ => Path::new("."),
    }
}

/// What a path names, so that every name of one file compares equal.
#[derive(PartialEq, Eq, Hash)]
pub(crate) enum Identity {
    /// An existing regular file, by what the file system identifies it
    /// with ([`file_id`]): its hard links and every spelling of its path
    /// share it.
    File(FileId),
    /// Anything else, above all a file not created yet: its path resolved
    /// ([`resolved`]) and case-folded where file names ignore case
    /// ([`fold`]).
    Path(PathBuf),
}

/// What the file system identifies a file with: its device and inode
/// numbers.
#[cfg(unix)]
pub(crate) type FileId = (u64, u64);

/// What the file system identifies a file with: an open handle, which
/// compares by volume and file index.
#[cfg(not(unix))]
pub(crate) type FileId = same_file::Handle;

/// The files a display must not replace, by [`Identity`], each with how
/// a refusal words it (`the input a.png`, `the --records file r.jsonl`).
pub(crate) type Protected = HashMap<Identity, String>;

/// `files` as [`Protected`] files that are `what` the refusal calls them
/// (`a file the run loads`). Of two names of one file the first is kept.
pub(crate) fn protect(files: &[PathBuf], what: &str) -> Protected {
    let mut protected = Protected::new();
    for file in files {
        protected
            .entry(identity(file))
            .or_insert_with(|| format!("{}, {what}", file.display()));
    }
    protected
}

/// The [`Identity`] of `path`: the regular file at the path it resolves
/// to, else that path.
pub(crate) fn identity(path: &Path) -> Identity {
    let resolved = resolved(path);
    match file_id(&resolved) {
        Some(id) => Identity::File(id),
        None => Identity::Path(PathBuf::from(fold(resolved.as_os_str()))),
    }
}

/// Whether `a` and `b` name one file ([`Identity`]), created or not.
pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    identity(a) == identity(b)
}

/// `path` resolved and case-folded as [`Identity::Path`] holds it, to tell
/// whether one path is in a folder another names.
fn place(path: &Path) -> PathBuf {
    PathBuf::from(fold(resolved(path).as_os_str()))
}

/// The identity of the regular file at `path` ([`same_file`]), if it is
/// one. On Unix it comes from the file's metadata, without opening it, so
/// that a file that cannot be read (mode 0200) is identified too, and a
/// run of thousands of inputs holds no descriptors.
#[cfg(unix)]
fn file_id(path: &Path) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(path).ok().filter(|metadata| metadata.is_file())?;
    Some((metadata.dev(), metadata.ino()))
}

/// The identity of the regular file at `path` ([`same_file`]), if it is
/// one that can be opened. Only a regular file is opened: opening a named
/// pipe would wait for a writer.
#[cfg(not(unix))]
fn file_id(path: &Path) -> Option<FileId> {
    if !std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file()) {
        return None;
    }
    same_file::Handle::from_path(path).ok()
}

/// `name` as the file system compares names: lower-cased on macOS and
/// Windows, whose default file systems ignore case, else unchanged.
fn fold(name: &OsStr) -> OsString {
    if cfg!(any(target_os = "macos", target_os = "windows")) {
        name.to_string_lossy().to_lowercase().into()
    } else {
        name.to_owned()
    }
}

/// Where the display writes, once open.
pub(crate) enum Out<W> {
    /// One stream for every page, in input order: stdout or the `-o` file.
    Write {
        /// The stream.
        w: W,
        /// The `-o` file's path, or `None` for stdout.
        file: Option<PathBuf>,
        /// Whether a form-feed line goes before every text page but the
        /// first: on a pipe or a file, not on a terminal.
        form_feeds: bool,
    },
    /// `--output-dir`: the file of each input, by input index.
    Dir(Vec<PathBuf>),
    /// Stdout on a terminal, which got each page's text as it decoded:
    /// writing a page completes its text, as a stream with no form feeds
    /// would show it.
    Streamed(ui::Streamed),
}

/// Where `focr run` puts each page: on the display ([`Out`]) in its
/// format, and its record in the `--records` file, appended and flushed per
/// page.
///
/// A page changes up to three files: its record in the records file, its
/// `--output-dir` file and the held file. Their order is chosen so that a
/// run stopped between any two steps (killed, or a write failed) leaves
/// what a later `--resume` repairs, which trusts the page's last record:
/// - a finished page's file is written (whole: [`pages::write_page_file`])
///   before its record, so a page whose record is missing runs again and
///   writes its file anew, and one whose record is there has its file;
/// - a failed page's record is written before its earlier file is
///   removed, so a page whose old file is gone has a failure as its last
///   record and runs again, never one the records still call done;
/// - a held page is saved in the held file before its record
///   (`RunJob::run`), and the held file is removed only after every page
///   in it has a successful last record (`book::Held::finish`), so a held
///   result goes only once the records make it unneeded.
pub(crate) struct Sink<W: Write> {
    /// The display.
    out: Out<W>,
    /// What the display shows of a page.
    format: Format,
    /// The `--records` file.
    records: Option<File>,
    /// The generation options every record carries.
    options: Option<GenerationOptions>,
    /// Text pages shown so far on a stream with form feeds.
    shown: usize,
    /// Stdout was closed beside a records file, which gets the rest of the
    /// run alone.
    closed: bool,
}

impl<W: Write> Sink<W> {
    /// A sink showing pages on `out` in `format` and appending their records
    /// to `records` when there is one; `options` are added to every
    /// successful record.
    pub(crate) fn new(out: Out<W>, format: Format, records: Option<File>, options: Option<GenerationOptions>) -> Self {
        Self {
            out,
            format,
            records,
            options,
            shown: 0,
            closed: false,
        }
    }

    /// A finished page: the page to the display, then its record to the
    /// records file, so that a page counts as done there only once it was
    /// shown (or stdout was closed), and a resumed run writes the pages
    /// the display did not get. An error when the display failed (beside a
    /// records file too, but for a closed stdout: [`Sink::show`]) or the
    /// record could not be written.
    pub(crate) fn page(&mut self, path: &Path, page: usize, result: &OcrResult) -> Result<()> {
        let line = record_line(path, page, Ok(result), self.options.as_ref())?;
        let shown = match self.format {
            Format::Text => result.text.as_str(),
            Format::Json => line.as_str(),
        };
        self.show(page, Some(shown))?;
        self.record(&line)
    }

    /// A page that failed (`--keep-going`): in JSON its error record goes
    /// to a stream display, and in text a stream with form feeds keeps the
    /// page's place as an empty page; then the error record goes to the
    /// records file, as a page's record does ([`Sink::page`]), and only
    /// then is an earlier run's `--output-dir` file of the page removed
    /// ([`pages::remove_page_file`]), as a failed page has none.
    pub(crate) fn error(&mut self, path: &Path, page: usize, error: &anyhow::Error) -> Result<()> {
        let line = record_line(path, page, Err(error), None)?;
        match (&self.out, self.format) {
            (Out::Dir(_), _) => {}
            (_, Format::Json) => self.show(page, Some(line.as_str()))?,
            (_, Format::Text) => self.show(page, None)?,
        }
        // The record before the removal: the order is the struct's.
        self.record(&line)?;
        if let Out::Dir(files) = &self.out
            && let Some(file) = files.get(page)
        {
            pages::remove_page_file(file)?;
        }
        Ok(())
    }

    /// Append `line` to the records file, if there is one.
    fn record(&mut self, line: &str) -> Result<()> {
        match &mut self.records {
            Some(records) => append(records, line),
            None => Ok(()),
        }
    }

    /// Show the page `page` on the display: `body` and a newline, after a
    /// form-feed line on a text stream that has shown a page already. A
    /// failed display is an error naming the file, whatever else the run
    /// writes; only stdout closed by its reader (a broken pipe) differs:
    /// beside a records file it is a warning, once, and the records go on
    /// alone, and without one it is [`StdoutClosed`].
    fn show(&mut self, page: usize, body: Option<&str>) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        // The error, and the file that failed (`None`: stdout).
        let failed = match &mut self.out {
            Out::Write { w, file, form_feeds } => {
                let mut bytes = Vec::new();
                if *form_feeds && self.format == Format::Text {
                    if self.shown > 0 {
                        bytes.extend_from_slice(b"\x0c\n");
                    }
                    self.shown += 1;
                }
                if let Some(body) = body {
                    bytes.extend_from_slice(body.as_bytes());
                    bytes.push(b'\n');
                }
                // One write per page, which another thread's output on the
                // same stream cannot split. A page with nothing to show (a
                // failed first page) is a flush, which creates the -o file
                // as a page written to it does.
                let written = match bytes.is_empty() {
                    true => w.flush(),
                    false => w.write_all(&bytes).and_then(|()| w.flush()),
                };
                written.err().map(|error| (error, file.as_deref()))
            }
            Out::Dir(files) => {
                let (Some(body), Some(file)) = (body, files.get(page)) else {
                    return Ok(());
                };
                let written = pages::write_page_file(file, &format!("{body}\n"));
                written.err().map(|error| (error, Some(file.as_path())))
            }
            Out::Streamed(stream) => {
                let written = match body {
                    Some(body) => stream.finish(body),
                    None => stream.abort(),
                };
                written.err().map(|error| (error, None))
            }
        };
        let Some((error, file)) = failed else {
            return Ok(());
        };
        let Some(file) = file else {
            if error.kind() == io::ErrorKind::BrokenPipe && self.records.is_some() {
                warning!("stdout: {error}; the records still go to the --records file");
                self.closed = true;
                return Ok(());
            }
            return Err(stdout_error(error));
        };
        Err(anyhow::Error::new(error).context(file.display().to_string()))
    }
}

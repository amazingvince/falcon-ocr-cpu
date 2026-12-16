//! The files a run reads or appends to are never what it writes: the
//! standard streams redirected to or from them, `--output-dir` paths
//! through folders not made yet and page files that cannot be written.
//! Each refusal leaves the file as it was and creates nothing, and each has
//! a control that gets past the check. No weights: a check made before the
//! lookup is reached with an absent model folder.
use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

use image::{ImageFormat, Rgb, RgbImage};

/// The error of a run that got past every path check to the absent model.
const NO_MODEL: &str = "no near-exact model in";

/// A temporary working directory with a page in it, `valid.png`.
struct Case {
    directory: tempfile::TempDir,
}

impl Case {
    fn new() -> Self {
        let case = Self {
            directory: tempfile::tempdir().unwrap(),
        };
        case.page("valid.png");
        case
    }

    fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }

    /// A small white PNG page at `name`.
    fn page(&self, name: &str) -> PathBuf {
        let path = self.path(name);
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(&path, ImageFormat::Png)
            .unwrap();
        path
    }

    /// `focr --offline` from the case's directory, reading the config file
    /// `config` (none: `--no-config`).
    fn focr(&self, config: Option<&str>) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
        command.current_dir(self.directory.path());
        match config {
            Some(config) => command.args(["--config", config]),
            None => command.arg("--no-config"),
        };
        command.arg("--offline");
        command
    }

    /// `focr --model <absent> ARGS`, with no config file.
    fn run(&self, args: &[&str]) -> Command {
        let mut command = self.focr(None);
        command.args(["--model", "absent"]).args(args);
        command
    }

    /// The file `name` opened for appending, for a redirected stream.
    fn append(&self, name: &str) -> Stdio {
        Stdio::from(OpenOptions::new().append(true).open(self.path(name)).unwrap())
    }

    /// The file `name` opened for reading, for a redirected stdin.
    fn read(&self, name: &str) -> Stdio {
        Stdio::from(File::open(self.path(name)).unwrap())
    }
}

/// The stderr of `output`, which failed with exit 1 and said `expected`.
fn fails(output: &Output, expected: &str) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains(expected), "expected {expected:?}, got {stderr:?}");
    stderr
}

fn output(command: &mut Command) -> Output {
    command.output().unwrap()
}

/// A successful record of `path`.
fn record(path: &str) -> String {
    format!("{{\"path\":\"{path}\",\"page\":0,\"text\":\"t\"}}\n")
}

#[test]
fn a_file_redirected_to_stdin_is_not_replaced_by_the_display() {
    let case = Case::new();
    // `focr -o page.png < page.png`: stdin holds an image, read as `-`.
    let page = case.page("page.png");
    let bytes = fs::read(&page).unwrap();
    let mut command = case.run(&["-o", "page.png"]);
    command.stdin(case.read("page.png"));
    let stderr = fails(&output(&mut command), "-o page.png is the file stdin reads");
    assert!(stderr.contains("which -o would replace"), "{stderr}");
    assert_eq!(fs::read(&page).unwrap(), bytes);
    // `--list - -o pages.txt < pages.txt`.
    let list = case.write("pages.txt", b"valid.png\n");
    let mut command = case.run(&["--list", "-", "-o", "pages.txt"]);
    command.stdin(case.read("pages.txt"));
    fails(&output(&mut command), "-o pages.txt is the file stdin reads");
    assert_eq!(fs::read(&list).unwrap(), b"valid.png\n");
    // A pipe is no file: the same run reaches the model.
    let mut command = case.run(&["-o", "piped.txt"]);
    command.stdin(Stdio::piped());
    let mut child = command.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    std::io::Write::write_all(&mut child.stdin.take().unwrap(), &bytes).unwrap();
    fails(&child.wait_with_output().unwrap(), NO_MODEL);
    assert!(!case.path("piped.txt").exists());
    // A stdin the run does not read is not compared.
    let mut command = case.run(&["valid.png", "-o", "pages.txt"]);
    command.stdin(case.read("pages.txt"));
    fails(&output(&mut command), NO_MODEL);
    assert_eq!(fs::read(&list).unwrap(), b"valid.png\n");
}

/// Another name of the redirected file is that file.
#[cfg(unix)]
#[test]
fn a_link_to_the_file_redirected_to_stdin_is_that_file() {
    let case = Case::new();
    let list = case.write("pages.txt", b"valid.png\n");
    fs::hard_link(&list, case.path("hard.txt")).unwrap();
    std::os::unix::fs::symlink("pages.txt", case.path("soft.txt")).unwrap();
    for alias in ["hard.txt", "soft.txt"] {
        let mut command = case.run(&["--list", "-", "-o", alias]);
        command.stdin(case.read("pages.txt"));
        fails(&output(&mut command), "is the file stdin reads");
        assert_eq!(fs::read(&list).unwrap(), b"valid.png\n");
    }
}

#[test]
fn stdout_redirected_to_a_file_the_run_reads_or_appends_to_is_refused() {
    let case = Case::new();
    case.page("b.png");
    let journal = record("earlier.png");
    // `--records book.jsonl a.png b.png >> book.jsonl`, with text or JSON,
    // and `-o -`.
    let book = case.write("book.jsonl", journal.as_bytes());
    for args in [
        &["--records", "book.jsonl", "valid.png", "b.png"][..],
        &["--json", "--records", "book.jsonl", "valid.png", "b.png"],
        &["-o", "-", "--records", "book.jsonl", "valid.png"],
    ] {
        let mut command = case.run(args);
        command.stdout(case.append("book.jsonl"));
        fails(
            &output(&mut command),
            "stdout is the --records file book.jsonl, which the display would write into",
        );
        assert_eq!(fs::read_to_string(&book).unwrap(), journal);
    }
    // `a.png b.png >> b.png`: an input still to be read.
    let b = fs::read(case.path("b.png")).unwrap();
    let mut command = case.run(&["valid.png", "b.png"]);
    command.stdout(case.append("b.png"));
    fails(&output(&mut command), "stdout is the input b.png");
    assert_eq!(fs::read(case.path("b.png")).unwrap(), b);
    // Any other file is the display: the run reaches the model.
    case.write("log.txt", b"");
    let mut command = case.run(&["--records", "book.jsonl", "valid.png"]);
    command.stdout(case.append("log.txt")).stderr(case.append("log.txt"));
    let finished = output(&mut command);
    assert_eq!(finished.status.code(), Some(1));
    let log = fs::read_to_string(case.path("log.txt")).unwrap();
    assert!(log.contains(NO_MODEL), "{log}");
    assert_eq!(fs::read_to_string(&book).unwrap(), journal);
}

#[test]
fn stderr_redirected_to_the_records_file_is_refused() {
    let case = Case::new();
    let journal = record("earlier.png");
    let book = case.write("book.jsonl", journal.as_bytes());
    let mut command = case.run(&["--records", "book.jsonl", "valid.png"]);
    command.stderr(case.append("book.jsonl"));
    let refused = output(&mut command);
    assert_eq!(refused.status.code(), Some(1));
    // The one error line is all that reaches it: it says what happened.
    let after = fs::read_to_string(&book).unwrap();
    let added = after.strip_prefix(&journal).unwrap();
    assert!(
        added.starts_with("error: stderr is the --records file book.jsonl, where the run's messages would break"),
        "{added}"
    );
    assert_eq!(added.lines().count(), 1, "{added}");
}

#[test]
fn an_output_dir_through_a_folder_not_made_yet_spares_the_list_and_the_journal() {
    let case = Case::new();
    let pages = case.page("pages.png");
    let list = case.write("pages.txt", b"pages.png\n");
    // `generated/../pages.txt`, once `generated` is made, is pages.txt.
    let refused = output(&mut case.run(&["--list", "pages.txt", "--output-dir", "generated/../"]));
    fails(&refused, "which is the --list file pages.txt");
    assert_eq!(fs::read(&list).unwrap(), b"pages.png\n");
    let journal = record("book.png");
    case.page("book.png");
    let book = case.write("book.txt", journal.as_bytes());
    let refused = output(&mut case.run(&["--records", "book.txt", "--output-dir", "generated/../", "book.png"]));
    fails(&refused, "which is the --records file book.txt");
    assert_eq!(fs::read_to_string(&book).unwrap(), journal);
    assert!(!case.path("generated").exists());
    // A new folder: the run reaches the model, and makes nothing yet.
    let accepted = output(&mut case.run(&["--output-dir", "generated/text", arg(&pages)]));
    fails(&accepted, NO_MODEL);
    assert!(!case.path("generated").exists());
}

fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[test]
fn an_output_dir_that_cannot_be_made_or_written_is_refused_before_the_model() {
    let case = Case::new();
    // The --records file where the folder goes.
    for dir in ["out", "out/sub"] {
        let refused = output(&mut case.run(&["--records", "out", "--output-dir", dir, "valid.png"]));
        fails(&refused, "--records out is the --output-dir folder");
        assert!(!case.path("out").exists());
    }
    // A file where the folder needs a folder.
    case.write("blocker", b"notes\n");
    let blocked = Path::new("blocker").join("out");
    let refused = output(&mut case.run(&["--output-dir", arg(&blocked), "valid.png"]));
    fails(&refused, "blocker is not a directory");
    assert_eq!(fs::read(case.path("blocker")).unwrap(), b"notes\n");
    // A directory where a page's file goes.
    fs::create_dir_all(case.path("out/valid.txt")).unwrap();
    let refused = output(&mut case.run(&["--output-dir", "out", "valid.png"]));
    let named = Path::new("out").join("valid.txt");
    fails(
        &refused,
        &format!("--output-dir would write {}, which is a directory", named.display()),
    );
    // A folder that can be made gets as far as the model.
    fails(
        &output(&mut case.run(&["--output-dir", "fresh", "valid.png"])),
        NO_MODEL,
    );
    assert!(!case.path("fresh").exists());
}

/// Hard links, and a file that only its owner can write (mode 0200).
#[cfg(unix)]
#[test]
fn two_names_of_one_page_file_are_refused_whatever_its_mode() {
    use std::os::unix::fs::PermissionsExt;

    let case = Case::new();
    case.page("b.png");
    let a = case.write("out/valid.txt", b"");
    fs::hard_link(&a, case.path("out/b.txt")).unwrap();
    fs::set_permissions(&a, fs::Permissions::from_mode(0o200)).unwrap();
    // (A superuser reads it all the same.)
    if File::open(&a).is_ok() {
        return;
    }
    let refused = output(&mut case.run(&["--output-dir", "out", "valid.png", "b.png"]));
    fails(&refused, "are one file");
    // A page file that cannot be written at all.
    fs::set_permissions(&a, fs::Permissions::from_mode(0o400)).unwrap();
    let refused = output(&mut case.run(&["--output-dir", "out", "valid.png"]));
    fails(&refused, "--output-dir would write out/valid.txt: ");
}

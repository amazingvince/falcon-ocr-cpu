//! The files a run reads, appends to or loads are never what it writes:
//! the standard streams redirected to or from them, `--output-dir` paths
//! through folders not made yet, page files that cannot be written, the
//! file that keeps held pages, the config file and the draft head. Each
//! refusal leaves the file as it was and creates nothing, and each has a
//! control that gets past the check. No weights: a check made before the
//! lookup is reached with an absent model folder, and one made after it
//! with a stub folder whose checkpoint fails its SHA-256 at the load.
use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

use image::{ImageFormat, Rgb, RgbImage};

/// The error of a run that got past every path check to the absent model.
const NO_MODEL: &str = "no near-exact model in";
/// The error of a run that got past every path check to the stub's load.
const STUB_LOAD: &str = "checkpoint SHA-256 mismatch";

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

    /// A model folder whose checkpoint is found and fails its SHA-256 at
    /// the load: `--mode exact` gets past every path check with it.
    fn stub(&self) -> &'static str {
        self.write("stub/model.safetensors", b"stub");
        let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model-config.json");
        fs::copy(config, self.path("stub/config.json")).unwrap();
        "stub"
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

/// Run `command` with its stderr appended to the file `file`, which it
/// reads or writes: it must be refused without a word, exit 1 with nothing
/// on stdout (a pipe here) and the file as it was, not even with the
/// refusal in it. Without the refusal the run would reach the absent model
/// and append its error.
fn refused_silently(case: &Case, mut command: Command, file: &str) {
    let before = fs::read(case.path(file)).unwrap();
    command.stderr(case.append(file));
    let refused = output(&mut command);
    assert_eq!(refused.status.code(), Some(1), "{file}");
    assert!(refused.stdout.is_empty(), "{file}: {:?}", refused.stdout);
    let after = fs::read(case.path(file)).unwrap();
    assert_eq!(
        String::from_utf8_lossy(&after),
        String::from_utf8_lossy(&before),
        "{file} was written to"
    );
}

#[test]
fn stderr_redirected_to_the_records_file_is_refused_without_a_word() {
    let case = Case::new();
    let journal = record("valid.png");
    case.write("book.jsonl", journal.as_bytes());
    // `focr --records book.jsonl --resume valid.png 2>> book.jsonl`: every
    // page is complete, so the run would need no model at all.
    let resume = ["--records", "book.jsonl", "--resume", "valid.png"];
    refused_silently(&case, case.run(&resume), "book.jsonl");
    // A page still to run: the same.
    case.page("b.png");
    refused_silently(
        &case,
        case.run(&["--records", "book.jsonl", "--resume", "valid.png", "b.png"]),
        "book.jsonl",
    );
    // The next run, with an ordinary stderr, resumes: the journal is intact.
    let resumed = output(&mut case.run(&resume));
    assert!(resumed.status.success(), "{}", String::from_utf8_lossy(&resumed.stderr));
    assert_eq!(fs::read_to_string(case.path("book.jsonl")).unwrap(), journal);
    // Not a regular file, or a file that is none of the run's: the run goes
    // on, and its lines are written there as ever.
    case.write("log.txt", b"");
    let mut command = case.run(&["--records", "book.jsonl", "valid.png", "b.png"]);
    command.stderr(case.append("log.txt"));
    assert_eq!(output(&mut command).status.code(), Some(1));
    assert!(fs::read_to_string(case.path("log.txt")).unwrap().contains(NO_MODEL));
    assert_eq!(fs::read_to_string(case.path("book.jsonl")).unwrap(), journal);
}

#[test]
fn stderr_redirected_to_a_display_file_is_refused_without_a_word() {
    let case = Case::new();
    // `focr --json -o result.json valid.png 2>> result.json`.
    case.write("result.json", b"");
    refused_silently(
        &case,
        case.run(&["--json", "-o", "result.json", "valid.png"]),
        "result.json",
    );
    // `focr --json --output-dir pages valid.png 2>> pages/valid.json`, and
    // the same file under another name.
    let page = case.write("pages/valid.json", b"{\"earlier\":1}\n");
    fs::hard_link(&page, case.path("pages/hard.log")).unwrap();
    for file in ["pages/valid.json", "pages/hard.log"] {
        refused_silently(&case, case.run(&["--json", "--output-dir", "pages", "valid.png"]), file);
    }
    // The page file of another input, or of another format, is no page of
    // this run: it reaches the model, and the error lands there.
    let mut command = case.run(&["--output-dir", "pages", "valid.png"]);
    command.stderr(case.append("pages/valid.json"));
    assert_eq!(output(&mut command).status.code(), Some(1));
    assert!(fs::read_to_string(&page).unwrap().contains(NO_MODEL));
}

#[test]
fn stderr_redirected_to_any_file_the_run_reads_is_refused_without_a_word() {
    let case = Case::new();
    let stub = case.stub();
    // The `--list` file, also as stdout (`>> list.txt 2>&1`, which is both).
    case.write("list.txt", b"valid.png\n");
    refused_silently(&case, case.run(&["--list", "list.txt"]), "list.txt");
    let mut command = case.run(&["--list", "list.txt"]);
    command.stdout(case.append("list.txt"));
    refused_silently(&case, command, "list.txt");
    // An input, which is also the display file: `focr -o in.png in.png`.
    case.page("in.png");
    refused_silently(&case, case.run(&["-o", "in.png", "in.png"]), "in.png");
    refused_silently(&case, case.run(&["in.png"]), "in.png");
    // The config file.
    case.write("config.toml", b"quiet = false\n");
    let mut command = case.focr(Some("config.toml"));
    command.args(["--model", stub, "--mode", "exact", "valid.png"]);
    refused_silently(&case, command, "config.toml");
    // A model file, found only by its place in the model folder, and the
    // tokenizer beside it.
    for file in ["stub/model.safetensors", "stub/config.json"] {
        let mut command = case.focr(None);
        command.args(["--model", stub, "--mode", "exact", "valid.png"]);
        refused_silently(&case, command, file);
    }
    case.write("stub/tokenizer.json", b"{}");
    let mut command = case.focr(None);
    command.args([
        "--model",
        stub,
        "--mode",
        "exact",
        "-o",
        "stub/tokenizer.json",
        "valid.png",
    ]);
    refused_silently(&case, command, "stub/tokenizer.json");
    // The draft head named by a flag.
    case.write("head.safetensors", b"head");
    let mut command = case.focr(None);
    command.args(["--model", stub, "--draft-head", "head.safetensors", "valid.png"]);
    refused_silently(&case, command, "head.safetensors");
    // The file stdin reads.
    let mut command = case.run(&["-o", "other.txt"]);
    command.stdin(case.read("in.png"));
    refused_silently(&case, command, "in.png");
}

#[test]
fn stderr_redirected_to_a_file_the_other_commands_write_is_refused_without_a_word() {
    let case = Case::new();
    let stub = case.stub();
    // `pack --output p.safetensors 2>> p.safetensors`, before the
    // checkpoint is read.
    case.write("p.safetensors", b"packed");
    let mut command = case.focr(None);
    command.args(["--model", stub, "--mode", "exact", "pack", "--output", "p.safetensors"]);
    refused_silently(&case, command, "p.safetensors");
    // `trace`: the trace, its sidecar and the fixture.
    case.write("fixture.safetensors", b"fixture");
    case.write("t.safetensors", b"");
    case.write("t.json", b"");
    for file in ["t.safetensors", "t.json", "fixture.safetensors"] {
        let mut command = case.focr(None);
        command.args([
            "--model",
            stub,
            "trace",
            "--fixture",
            "fixture.safetensors",
            "--output",
            "t.safetensors",
        ]);
        refused_silently(&case, command, file);
    }
    // `focr eval`: the report, which the shell has created and which must
    // not exist, the top-K dump, the reference and the trace.
    case.write("report.json", b"");
    let mut command = case.focr(None);
    command.args(["--model", stub, "eval", "bench", "--report", "report.json", "valid.png"]);
    refused_silently(&case, command, "report.json");
    case.write("dump.json", b"{}");
    for file in ["report-new.json", "dump.json", "reference.json"] {
        case.write(file, b"{}");
        let mut command = case.focr(None);
        command.args(["--model", stub, "eval", "agree", "--reference", "reference.json"]);
        command.args(["--report", "report-new.json", "--dump-topk", "dump.json", "valid.png"]);
        refused_silently(&case, command, file);
    }
    let mut command = case.focr(None);
    command.args([
        "--model",
        stub,
        "eval",
        "trace",
        "--fixture",
        "fixture.safetensors",
        "--output",
        "t.safetensors",
    ]);
    refused_silently(&case, command, "t.json");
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

/// A link behind a folder that does not exist yet: `create_dir_all` makes
/// `scratch`, and `scratch/../out/..` is then the folder that `out` leads
/// out of, `actual`, where the run writes its pages.
#[cfg(unix)]
#[test]
fn an_output_dir_through_a_link_behind_a_missing_folder_spares_the_list_and_the_journal() {
    use std::os::unix::fs::symlink;

    let case = Case::new();
    fs::create_dir_all(case.path("actual/deep")).unwrap();
    symlink("actual/deep", case.path("out")).unwrap();
    // The page `valid.png` is shown in `valid.txt` of the folder, and its
    // record in `valid.json`.
    let list = case.write("actual/valid.txt", b"valid.png\n");
    for dir in ["out/..", "scratch/../out/.."] {
        let refused = output(&mut case.run(&["--list", "actual/valid.txt", "--output-dir", dir]));
        fails(&refused, "which is the --list file actual/valid.txt");
        assert_eq!(fs::read(&list).unwrap(), b"valid.png\n");
        assert!(!case.path("scratch").exists());
    }
    // The journal is the page's file.
    let journal = record("earlier.png");
    for exists in [false, true] {
        if exists {
            case.write("actual/valid.json", journal.as_bytes());
        }
        let refused = output(&mut case.run(&[
            "--json",
            "--records",
            "actual/valid.json",
            "--output-dir",
            "scratch/../out/..",
            "valid.png",
        ]));
        fails(&refused, "which is the --records file actual/valid.json");
        match exists {
            true => assert_eq!(fs::read_to_string(case.path("actual/valid.json")).unwrap(), journal),
            false => assert!(!case.path("actual/valid.json").exists()),
        }
        assert!(!case.path("scratch").exists());
    }
    // The final name is a link to the list, or the list.
    symlink("../valid.txt", case.path("actual/deep/alias.txt")).unwrap();
    for display in ["out/alias.txt", "out/../valid.txt"] {
        let refused = output(&mut case.run(&["--list", "actual/valid.txt", "-o", display]));
        fails(&refused, "is the --list file actual/valid.txt, which -o would replace");
        assert_eq!(fs::read(&list).unwrap(), b"valid.png\n");
    }
    // A folder that leads elsewhere is fine: the run reaches the model.
    let accepted = output(&mut case.run(&["--list", "actual/valid.txt", "--output-dir", "scratch/../out/../fresh"]));
    fails(&accepted, NO_MODEL);
    assert!(!case.path("scratch").exists());
    assert!(!case.path("actual/fresh").exists());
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

#[test]
fn pack_and_trace_spare_the_config_file_and_the_draft_head() {
    let case = Case::new();
    let stub = case.stub();
    case.write("config.toml", b"");
    let refused = output(
        case.focr(Some("config.toml"))
            .args(["--model", stub, "pack", "--output", "config.toml"]),
    );
    fails(
        &refused,
        "pack would write config.toml, which is config.toml, a file the command reads",
    );
    assert_eq!(fs::read(case.path("config.toml")).unwrap(), b"");
    // trace: its output is the --draft-head file, or its result beside it
    // is the config file.
    let head = case.write("head.safetensors", b"head");
    case.write("fixture.safetensors", b"");
    let trace = ["trace", "--fixture", "fixture.safetensors", "--output"];
    let refused = output(
        case.focr(None)
            .args(["--model", stub, "--draft-head", "head.safetensors"])
            .args(trace)
            .arg("head.safetensors"),
    );
    fails(
        &refused,
        "trace would write head.safetensors, which is head.safetensors",
    );
    assert_eq!(fs::read(&head).unwrap(), b"head");
    case.write("x.json", b"");
    let refused = output(
        case.focr(Some("x.json"))
            .args(["--model", stub])
            .args(trace)
            .arg("x.safetensors"),
    );
    fails(
        &refused,
        "trace would write x.json, which is x.json, a file the command reads",
    );
    assert_eq!(fs::read(case.path("x.json")).unwrap(), b"");
    // Other files: both reach the load, and write nothing.
    let pack = output(
        case.focr(Some("config.toml"))
            .args(["--model", stub, "pack", "--output", "new.safetensors"]),
    );
    fails(&pack, STUB_LOAD);
    let traced = output(
        case.focr(Some("config.toml"))
            .args(["--model", stub, "--draft-head", "head.safetensors"])
            .args(trace)
            .arg("t.safetensors"),
    );
    fails(&traced, STUB_LOAD);
    for name in ["new.safetensors", "t.safetensors", "t.json"] {
        assert!(!case.path(name).exists(), "{name}");
    }
}

#[test]
fn trace_does_not_print_its_result_into_a_file_it_writes() {
    let case = Case::new();
    case.write("fixture.safetensors", b"fixture");
    let trace = |case: &Case| {
        let mut command = case.focr(None);
        command.args(["--model", "absent", "trace", "--fixture", "fixture.safetensors"]);
        command.args(["--output", "t.safetensors"]);
        command
    };
    // `focr trace … > t.json`, where `t.json` is the result's sidecar, and
    // the trace itself: refused before the model is looked up (it is
    // absent), with the file as it was.
    for name in ["t.json", "t.safetensors"] {
        let before = case.write(name, b"{\"earlier\":true}\n");
        let mut command = trace(&case);
        command.stdout(case.append(name));
        let refused = output(&mut command);
        fails(&refused, &format!("trace would write {name}, which is stdout"));
        assert_eq!(fs::read(&before).unwrap(), b"{\"earlier\":true}\n");
    }
    // Any other stdout reaches the lookup.
    case.write("log.txt", b"");
    let mut command = trace(&case);
    command.stdout(case.append("log.txt"));
    fails(&output(&mut command), "model in");
}

/// The first line of the held file of the records file `name`.
fn held_header(name: &str) -> String {
    let bytes: Vec<String> = name.bytes().map(|byte| byte.to_string()).collect();
    format!("{{\"falcon_ocr_held_v1\":[{}]}}\n", bytes.join(","))
}

#[test]
fn the_display_is_not_the_file_that_keeps_held_pages() {
    let case = Case::new();
    let escalate = ["--mode", "fast", "--escalate", "--records"];
    // The held file of x, whether it exists yet or holds a page.
    case.write("x", b"");
    let held = format!("{}{}", held_header("x"), record("other.png"));
    for exists in [false, true] {
        if exists {
            case.write("x.held", held.as_bytes());
        }
        let refused = output(case.run(&escalate).args(["x", "-o", "x.held", "valid.png"]));
        fails(
            &refused,
            "-o x.held is x.held, the file that keeps held pages for --resume, which -o would replace",
        );
        match exists {
            true => assert_eq!(fs::read_to_string(case.path("x.held")).unwrap(), held),
            false => assert!(!case.path("x.held").exists()),
        }
    }
    // Another file at y.held puts the held pages in y.held.v1.
    case.write("y", b"");
    case.write("y.held", b"private notes\n");
    let held = format!("{}{}", held_header("y"), record("other.png"));
    case.write("y.held.v1", held.as_bytes());
    let refused = output(case.run(&escalate).args(["y", "-o", "y.held.v1", "valid.png"]));
    fails(&refused, "-o y.held.v1 is y.held.v1, the file that keeps held pages");
    assert_eq!(fs::read_to_string(case.path("y.held.v1")).unwrap(), held);
    // Any other file reaches the model, and so does --records alone.
    let accepted = output(case.run(&escalate).args(["x", "-o", "other.txt", "valid.png"]));
    fails(&accepted, "no fast model in");
    assert_eq!(fs::read_to_string(case.path("y.held")).unwrap(), "private notes\n");
}

/// A symbolic link is created without a privilege on Unix only.
#[cfg(unix)]
#[test]
fn a_link_to_the_held_file_is_that_file() {
    let case = Case::new();
    case.write("z", b"");
    let held = format!("{}{}", held_header("z"), record("other.png"));
    case.write("z.held", held.as_bytes());
    std::os::unix::fs::symlink("z.held", case.path("alias.txt")).unwrap();
    fs::create_dir(case.path("sub")).unwrap();
    for display in ["alias.txt", "sub/../z.held"] {
        let escalate = ["--mode", "fast", "--escalate", "--records", "z"];
        let refused = output(case.run(&escalate).args(["-o", display, "valid.png"]));
        fails(&refused, "the file that keeps held pages for --resume");
        assert_eq!(fs::read_to_string(case.path("z.held")).unwrap(), held);
    }
}

#[test]
fn the_records_file_is_none_of_the_files_the_run_loads() {
    let case = Case::new();
    let stub = case.stub();
    // A blank config file is an empty records file to `--records`.
    case.write("blank.toml", b" \n\n");
    let refused = output(case.focr(Some("blank.toml")).args([
        "--model",
        stub,
        "--mode",
        "exact",
        "--records",
        "blank.toml",
        "valid.png",
    ]));
    fails(
        &refused,
        "--records blank.toml is blank.toml, a file the run loads, which records would be appended to",
    );
    assert_eq!(fs::read(case.path("blank.toml")).unwrap(), b" \n\n");
    // An ordinary empty records file gets as far as the load, untouched.
    case.write("empty.jsonl", b"");
    let accepted = output(case.focr(Some("blank.toml")).args([
        "--model",
        stub,
        "--mode",
        "exact",
        "--records",
        "empty.jsonl",
        "valid.png",
    ]));
    fails(&accepted, STUB_LOAD);
    assert_eq!(fs::read(case.path("empty.jsonl")).unwrap(), b"");
}

/// The config file looked for in its default place, not made yet.
#[cfg(target_os = "linux")]
#[test]
fn the_records_file_is_not_the_config_file_not_made_yet() {
    let case = Case::new();
    let stub = case.stub();
    fs::create_dir_all(case.path("xdg/falcon-ocr")).unwrap();
    let run = |records: &str| {
        Command::new(env!("CARGO_BIN_EXE_focr"))
            .current_dir(case.directory.path())
            .env("XDG_CONFIG_HOME", case.path("xdg"))
            .args([
                "--offline",
                "--model",
                stub,
                "--mode",
                "exact",
                "--records",
                records,
                "valid.png",
            ])
            .output()
            .unwrap()
    };
    let refused = run("xdg/falcon-ocr/config.toml");
    fails(&refused, "a file the run loads, which records would be appended to");
    assert!(!case.path("xdg/falcon-ocr/config.toml").exists());
    fails(&run("xdg/falcon-ocr/book.jsonl"), STUB_LOAD);
}

/// `--no-config` reads no config file, so the default location is no file
/// the run loads; without it the location is protected also while the file
/// does not exist (recognition, `pack` and `trace` share the accessor).
#[cfg(target_os = "linux")]
#[test]
fn no_config_leaves_the_default_config_path_to_the_run() {
    let case = Case::new();
    let stub = case.stub();
    fs::create_dir_all(case.path("xdg/falcon-ocr")).unwrap();
    case.write("fixture.safetensors", b"fixture");
    let config = "xdg/falcon-ocr/config.toml";
    let run = |no_config: bool, args: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
        command
            .current_dir(case.directory.path())
            .env("XDG_CONFIG_HOME", case.path("xdg"))
            .args(["--offline", "--model", stub]);
        if no_config {
            command.arg("--no-config");
        }
        output(command.args(args))
    };
    let commands: [(&[&str], &str); 3] = [
        (
            &["--mode", "exact", "-o", config, "valid.png"],
            "which -o would replace",
        ),
        (&["pack", "--output", config], "pack would write"),
        (
            &["trace", "--fixture", "fixture.safetensors", "--output", config],
            "trace would write",
        ),
    ];
    for (args, refusal) in commands {
        // Enabled, and absent: the path is the file the run reads.
        let refused = run(false, args);
        let stderr = fails(&refused, refusal);
        assert!(stderr.contains(config), "{stderr}");
        assert!(!case.path(config).exists());
        // Disabled: it is any other file, and the run reaches the load.
        fails(&run(true, args), STUB_LOAD);
    }
}

#[test]
fn a_resumed_escalation_warns_once_of_loops_it_will_not_reread() {
    let case = Case::new();
    let journal =
        "{\"path\":\"valid.png\",\"page\":0,\"text\":\"t\",\"mode\":\"fast\",\"finish_reason\":\"repetition\"}\n";
    case.write("book.jsonl", journal.as_bytes());
    let warning = "the records file holds 1 fast-mode record that the repetition stop ended and that was not";
    let resume = [
        "--mode",
        "fast",
        "--escalate",
        "--resume",
        "--records",
        "book.jsonl",
        "valid.png",
    ];
    // Every input recorded: no model, exit 0, the warning.
    let skipped = output(&mut case.run(&resume));
    let stderr = String::from_utf8_lossy(&skipped.stderr);
    assert!(skipped.status.success(), "{stderr}");
    assert_eq!(stderr.matches(warning).count(), 1, "{stderr}");
    // A page still to read: the same warning, once, before the model.
    case.page("b.png");
    let partial = output(case.run(&resume).arg("b.png"));
    let stderr = fails(&partial, "no fast model in");
    assert_eq!(stderr.matches(warning).count(), 1, "{stderr}");
    // Without --escalate there is nothing to warn of.
    let plain = output(&mut case.run(&["--mode", "fast", "--resume", "--records", "book.jsonl", "valid.png"]));
    assert!(!String::from_utf8_lossy(&plain.stderr).contains(warning));
    assert_eq!(fs::read_to_string(case.path("book.jsonl")).unwrap(), journal);
}

/// A resumed run with a record of every input loads no model, and removes
/// the held file when every page in it has its record, as a run that reads
/// pages does; one holding a page without a record stays.
#[test]
fn a_resumed_run_with_every_page_done_removes_a_settled_held_file() {
    let case = Case::new();
    let journal = record("valid.png");
    case.write("book.jsonl", journal.as_bytes());
    let name: Vec<String> = "book.jsonl".bytes().map(|byte| byte.to_string()).collect();
    let header = format!("{{\"falcon_ocr_held_v1\":[{}]}}\n", name.join(","));
    let resume = [
        "--mode",
        "fast",
        "--escalate",
        "--resume",
        "--records",
        "book.jsonl",
        "valid.png",
    ];
    let unsettled = format!("{header}{}", record("other.png"));
    for (held, removed) in [(format!("{header}{journal}"), true), (unsettled, false)] {
        case.write("book.jsonl.held", held.as_bytes());
        let skipped = output(&mut case.run(&resume));
        assert!(skipped.status.success(), "{}", String::from_utf8_lossy(&skipped.stderr));
        assert_eq!(!case.path("book.jsonl.held").exists(), removed, "{held}");
        assert_eq!(fs::read_to_string(case.path("book.jsonl")).unwrap(), journal);
    }
}

/// `--output-dir` names a page's file after its input's file name and the
/// records name a page by its input's path, so a later run of `b/page.png`
/// would replace `pages/page.json`, the file of `a/page.png`, which a
/// resumed run then skips: refused as a usage error, with or without
/// `--resume`, in both formats. A page's own file is rewritten when its
/// record is missing (shown before a crash) or failed.
#[test]
fn a_page_file_of_a_recorded_input_is_not_replaced_by_another_input() {
    let case = Case::new();
    for page in ["a/page.png", "b/page.png", "other.png"] {
        fs::create_dir_all(case.path(page).parent().unwrap()).unwrap();
        case.page(page);
    }
    let done = format!("{}{}", record("a/page.png"), record("other.png"));
    let failed = format!(
        "{}{{\"path\":\"a/page.png\",\"page\":0,\"error\":\"boom\"}}\n",
        record("other.png")
    );
    for (extension, format) in [("json", Some("--json")), ("txt", None)] {
        let file = format!("pages/page.{extension}");
        let shown = case.write(&file, b"the page of a/page.png\n");
        let run = |journal: &str, resume: bool, inputs: &[&str]| {
            case.write("journal.jsonl", journal.as_bytes());
            let mut command = case.run(&["--records", "journal.jsonl", "--output-dir", "pages"]);
            command.args(format).args(resume.then_some("--resume")).args(inputs);
            let output = output(&mut command);
            assert_eq!(fs::read_to_string(case.path("journal.jsonl")).unwrap(), journal);
            output
        };
        for resume in [true, false] {
            let refused = run(&done, resume, &["b/page.png", "other.png"]);
            let stderr = String::from_utf8_lossy(&refused.stderr);
            assert_eq!(refused.status.code(), Some(2), "{stderr}");
            let expected = format!(
                "--output-dir: {} would replace {}, the file of a/page.png, which has a record in journal.jsonl",
                Path::new("b/page.png").display(),
                Path::new("pages").join(format!("page.{extension}")).display()
            );
            assert!(stderr.contains(&expected), "{stderr}");
            assert_eq!(fs::read(&shown).unwrap(), b"the page of a/page.png\n");
        }
        // The page's own record, no record (shown before a crash) or a
        // failed one: its file is its own.
        fails(&run(&done, false, &["a/page.png"]), NO_MODEL);
        fails(&run(&record("other.png"), true, &["a/page.png", "other.png"]), NO_MODEL);
        fails(&run(&failed, true, &["a/page.png", "other.png"]), NO_MODEL);
        // No such file in the folder: nothing to replace.
        fs::remove_file(&shown).unwrap();
        fails(&run(&done, true, &["b/page.png", "other.png"]), NO_MODEL);
    }
}

/// The research commands make the folder of their reports, traces and Grams
/// and never replace one that exists: the check asks the name as it will be
/// once the folders are made, so `missing/..` does not hide the file, and a
/// link at the name, to nothing too, is taken as `create_new` takes it. Each
/// refusal comes before the model is looked for and leaves what is there and
/// makes nothing; the control, a name that is free, gets past every check.
#[test]
fn the_eval_outputs_through_a_folder_not_made_yet_are_never_replaced() {
    let case = Case::new();
    let fixture = case.write("fixture.safetensors", b"fixture\n");
    let fixture = arg(&fixture);
    let reference = case.write("reference.json", b"{}\n");
    let reference = arg(&reference);
    let earlier = |name: &str| case.write(name, b"earlier\n");
    let (report, dump, trace, sidecar) = (
        earlier("report.json"),
        earlier("dump.json"),
        earlier("trace.safetensors"),
        earlier("trace.json"),
    );
    earlier("grams/layers.0.attention.wqkv.weight.gram.npy");
    // The commands, each with the file name it must not replace, spelled
    // `missing/../NAME`, which is NAME, and its refusal.
    let build = |command: &str, name: &str| -> Command {
        match command {
            "bench" => case.run(&["eval", "bench", "--report", name, "valid.png"]),
            "agree" => case.run(&["eval", "agree", "--reference", reference, "--report", name, "valid.png"]),
            "agree --dump-topk" => case.run(&[
                "eval",
                "agree",
                "--reference",
                reference,
                "--report",
                "fresh.json",
                "--dump-topk",
                name,
                "valid.png",
            ]),
            "capture-gram" => case.run(&["eval", "capture-gram", "--output", name, "valid.png"]),
            _ => case.run(&["eval", "trace", "--fixture", fixture, "--output", name]),
        }
    };
    // The sidecar alone is enough to refuse a trace.
    earlier("other.json");
    let commands = [
        ("bench", "report.json", "report already exists"),
        ("agree", "report.json", "report already exists"),
        ("agree --dump-topk", "dump.json", "top-K dump already exists"),
        ("capture-gram", "grams", "output directory already exists"),
        ("trace", "trace.safetensors", "trace or sidecar already exists"),
        ("trace sidecar", "other.safetensors", "trace or sidecar already exists"),
    ];
    for (command, name, refusal) in commands {
        let through = format!("missing/../{name}");
        for spelling in [name, through.as_str()] {
            let refused = output(&mut build(command, spelling));
            fails(&refused, refusal);
            assert!(!case.path("missing").exists(), "{command} {spelling}");
        }
        // A name that is free: past the checks, to what comes next.
        let free = format!("missing/../free-{name}");
        let accepted = output(&mut build(command, &free));
        let stderr = String::from_utf8_lossy(&accepted.stderr);
        assert_eq!(accepted.status.code(), Some(1), "{command}: {stderr}");
        assert!(!stderr.contains("already exists"), "{command}: {stderr}");
        assert!(!case.path("missing").exists(), "{command}: {stderr}");
    }
    for file in [&report, &dump, &trace, &sidecar] {
        assert_eq!(fs::read_to_string(file).unwrap(), "earlier\n");
    }
    assert_eq!(fs::read_dir(case.path("grams")).unwrap().count(), 1);
}

/// A link at the name of an output is taken, whatever it leads to: writing
/// the output with `create_new` would refuse it.
#[cfg(unix)]
#[test]
fn a_link_at_the_name_of_an_eval_output_is_taken_even_when_it_leads_nowhere() {
    use std::os::unix::fs::symlink;

    let case = Case::new();
    symlink("nowhere/deeper", case.path("dangling.json")).unwrap();
    symlink("nowhere/deeper", case.path("dangling-grams")).unwrap();
    for name in ["dangling.json", "missing/../dangling.json"] {
        let refused = output(&mut case.run(&["eval", "bench", "--report", name, "valid.png"]));
        fails(&refused, "report already exists");
    }
    let refused = output(&mut case.run(&["eval", "capture-gram", "--output", "dangling-grams", "valid.png"]));
    fails(&refused, "output directory already exists");
    assert!(!case.path("missing").exists());
    assert!(!case.path("nowhere").exists());
}

/// The page file of a page that is a directory, through a folder not made
/// yet, is refused before the model loads, as the plain spelling is.
#[test]
fn a_page_file_that_is_a_directory_is_refused_through_a_folder_not_made_yet() {
    let case = Case::new();
    fs::create_dir_all(case.path("pages/valid.txt")).unwrap();
    for dir in ["pages", "missing/../pages"] {
        let refused = output(&mut case.run(&["--output-dir", dir, "valid.png"]));
        fails(
            &refused,
            &format!(
                "--output-dir would write {}, which is a directory",
                Path::new(dir).join("valid.txt").display()
            ),
        );
        assert!(!case.path("missing").exists());
    }
    // A file where the folder is to be made.
    fs::write(case.path("file"), b"").unwrap();
    let refused = output(&mut case.run(&["--output-dir", "missing/../file", "valid.png"]));
    fails(&refused, "--output-dir missing/../file is not a directory");
    assert!(!case.path("missing").exists());
}

/// A page whose record names it under another spelling is the owner of its
/// own page file: it reruns (the record is compared as written) and writes
/// that file, and is not told to rename itself. Another input is still
/// refused.
#[test]
fn an_input_respelled_against_its_record_may_rewrite_its_own_page_file() {
    let case = Case::new();
    fs::create_dir_all(case.path("a")).unwrap();
    fs::create_dir_all(case.path("b")).unwrap();
    case.page("a/page.png");
    let journal = record("a/page.png");
    case.write("journal.jsonl", journal.as_bytes());
    let shown = case.write("pages/page.txt", b"the page of a\n");
    let mut command = case.run(&["--records", "journal.jsonl", "--resume", "--output-dir", "pages"]);
    command.arg("./a/page.png");
    let accepted = output(&mut command);
    let stderr = String::from_utf8_lossy(&accepted.stderr);
    assert_eq!(accepted.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("under another name"), "{stderr}");
    assert!(stderr.contains(NO_MODEL), "{stderr}");
    assert_eq!(fs::read(&shown).unwrap(), b"the page of a\n");
    assert_eq!(fs::read_to_string(case.path("journal.jsonl")).unwrap(), journal);
    // Control: another input of that file name is refused.
    case.page("b/page.png");
    let mut command = case.run(&["--records", "journal.jsonl", "--resume", "--output-dir", "pages"]);
    command.arg("b/page.png");
    let refused = output(&mut command);
    assert_eq!(refused.status.code(), Some(2));
}

/// A folder that is not made yet before a `..` (`missing/../pages`) is
/// `pages` once the run makes it, and the ownership of the page file in it
/// is checked there, not where it does not exist as written. Nothing is
/// made, written or removed by the refusal.
#[test]
fn a_page_file_of_a_recorded_input_is_not_replaced_through_a_folder_not_made_yet() {
    let case = Case::new();
    for page in ["a/page.png", "b/page.png"] {
        fs::create_dir_all(case.path(page).parent().unwrap()).unwrap();
        case.page(page);
    }
    let journal = record("a/page.png");
    case.write("journal.jsonl", journal.as_bytes());
    let shown = case.write("pages/page.json", b"the page of a/page.png\n");
    for dir in ["missing/../pages", "pages/gone/../../pages"] {
        for resume in [true, false] {
            let mut command = case.run(&["--json", "--records", "journal.jsonl", "--output-dir", dir]);
            command.args(resume.then_some("--resume")).arg("b/page.png");
            let refused = output(&mut command);
            let stderr = String::from_utf8_lossy(&refused.stderr);
            assert_eq!(refused.status.code(), Some(2), "{dir}: {stderr}");
            let expected = format!(
                "--output-dir: {} would replace {}, the file of a/page.png, which has a record in journal.jsonl",
                Path::new("b/page.png").display(),
                Path::new(dir).join("page.json").display()
            );
            assert!(stderr.contains(&expected), "{dir}: {stderr}");
            assert_eq!(fs::read(&shown).unwrap(), b"the page of a/page.png\n");
            assert_eq!(fs::read_to_string(case.path("journal.jsonl")).unwrap(), journal);
            assert!(!case.path("missing").exists());
            assert!(!case.path("pages/gone").exists());
        }
    }
    // A page file that is not there to replace: the run reaches the model.
    fs::remove_file(&shown).unwrap();
    let mut command = case.run(&[
        "--json",
        "--records",
        "journal.jsonl",
        "--output-dir",
        "missing/../pages",
    ]);
    command.arg("b/page.png");
    fails(&output(&mut command), NO_MODEL);
    assert!(!case.path("missing").exists());
}

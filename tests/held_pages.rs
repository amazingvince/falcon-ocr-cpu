//! The `--records` file and the file that keeps held pages beside it, as
//! far as a run shows them before the model loads: the checks, and the
//! warnings of a resumed run. No weights: every run here names an absent
//! model folder and stops at the lookup, after the checks and warnings
//! this file is about.
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

use image::{ImageFormat, Rgb, RgbImage};

#[cfg(unix)]
#[path = "support/names.rs"]
mod names;

/// The error of a run that got past every check to the absent model.
const NO_MODEL: &str = "no near-exact model in";

/// A temporary working directory with a page in it, `note.png`.
struct Case {
    directory: tempfile::TempDir,
}

impl Case {
    fn new() -> Self {
        let case = Self {
            directory: tempfile::tempdir().unwrap(),
        };
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(case.path("note.png"), ImageFormat::Png)
            .unwrap();
        case
    }

    fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    fn write(&self, name: &str, text: &str) {
        fs::write(self.path(name), text).unwrap();
    }

    /// `focr --no-config --offline --model absent ARGS` in the case's
    /// directory.
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_focr"))
            .current_dir(self.directory.path())
            .args(["--no-config", "--offline", "--model", "absent"])
            .args(args)
            .output()
            .unwrap()
    }
}

/// The first line of the held file of the records file `name`.
fn held_header(name: &str) -> String {
    let bytes: Vec<String> = name.bytes().map(|byte| byte.to_string()).collect();
    format!("{{\"falcon_ocr_held_v1\":[{}]}}\n", bytes.join(","))
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A run with a records file, without `--resume` or `--escalate`, saves
/// the pages that wait behind an earlier one in the held file, so the
/// display may not be that file either.
#[test]
fn a_first_run_with_records_keeps_held_pages_too() {
    let case = Case::new();
    let refused = case.run(&["--records", "book.jsonl", "-o", "book.jsonl.held", "note.png"]);
    let error = stderr(&refused);
    assert_eq!(refused.status.code(), Some(1), "{error}");
    assert!(error.contains("the file that keeps held pages"), "{error}");
    assert!(!case.path("book.jsonl.held").exists() && !case.path("book.jsonl").exists());
    // Another display gets past the check to the model lookup, and nothing
    // is held yet, so no held file is made.
    let control = case.run(&["--records", "book.jsonl", "-o", "out.txt", "note.png"]);
    assert!(stderr(&control).contains(NO_MODEL), "{}", stderr(&control));
    assert!(!case.path("book.jsonl.held").exists());
    // A held file found by such a run is read, not changed.
    let held = format!(
        "{}{{\"path\":\"note.png\",\"page\":0,\"text\":\"t\"}}\n",
        held_header("book.jsonl")
    );
    case.write("book.jsonl.held", &held);
    let control = case.run(&["--records", "book.jsonl", "-o", "out.txt", "note.png"]);
    assert!(stderr(&control).contains(NO_MODEL), "{}", stderr(&control));
    assert_eq!(fs::read_to_string(case.path("book.jsonl.held")).unwrap(), held);
}

/// The warning about loops `--resume --escalate` will not reread counts the
/// inputs the run skips: the records of other pages of the book are not
/// this run's.
#[test]
fn a_resume_warns_only_about_the_inputs_it_skips() {
    let case = Case::new();
    let looped = r#"{"path":"loop.png","page":0,"text":"t","mode":"fast","finish_reason":"repetition"}"#;
    let resume = |inputs: &[&str]| {
        case.write("book.jsonl", &format!("{looped}\n"));
        let mut args = vec!["--mode", "fast", "--escalate", "--resume", "--records", "book.jsonl"];
        args.extend(inputs);
        stderr(&case.run(&args))
    };
    let other = resume(&["note.png"]);
    assert!(other.contains("no fast model in"), "{other}");
    assert!(!other.contains("repetition stop"), "{other}");
    let skipped = resume(&["loop.png", "note.png"]);
    assert!(
        skipped.contains("the records file holds 1 fast-mode record that the repetition stop ended"),
        "{skipped}"
    );
}

/// A `--records` file that cannot exist where its open lands is refused
/// before the lookup, as `-o` is: a name that ends in a separator.
#[test]
fn a_records_file_that_cannot_exist_is_refused_before_the_lookup() {
    let case = Case::new();
    let refused = case.run(&["--records", "new/", "note.png"]);
    let error = stderr(&refused);
    assert_eq!(refused.status.code(), Some(1), "{error}");
    assert!(
        error.contains("--records new/: a name that ends in a separator can only be a folder"),
        "{error}"
    );
    assert!(!error.contains("no near-exact model"), "{error}");
}

/// A `--records` link into a folder that does not exist is refused before
/// the lookup; a link to a missing file in a folder that exists is not (the
/// open after the load creates that file), and nothing is created before.
#[cfg(unix)]
#[test]
fn a_records_link_into_a_missing_folder_is_refused_before_the_lookup() {
    use std::os::unix::fs::symlink;

    let case = Case::new();
    symlink("nowhere/book.jsonl", case.path("dangling.jsonl")).unwrap();
    let refused = case.run(&["--records", "dangling.jsonl", "note.png"]);
    let error = stderr(&refused);
    assert_eq!(refused.status.code(), Some(1), "{error}");
    assert!(
        error.contains("--records dangling.jsonl: the folder") && error.contains("nowhere does not exist"),
        "{error}"
    );
    assert!(!error.contains("no near-exact model"), "{error}");
    symlink("later.jsonl", case.path("later-link.jsonl")).unwrap();
    let accepted = stderr(&case.run(&["--records", "later-link.jsonl", "note.png"]));
    assert!(accepted.contains(NO_MODEL), "{accepted}");
    assert!(!case.path("later.jsonl").exists());
}

/// A `--records` name the file system takes is accepted even when the held
/// file's names, five and eight bytes longer, are not: a run that holds no
/// page never needs them, and one that does goes on without saving them,
/// which the run says.
#[cfg(unix)]
#[test]
fn a_records_name_too_long_for_its_held_file_is_accepted() {
    let case = Case::new();
    let longest = names::name_max(case.directory.path());
    let records = format!("{}.jsonl", "r".repeat(longest - 4 - ".jsonl".len()));
    let accepted = stderr(&case.run(&["--records", &records, "note.png"]));
    assert!(accepted.contains(NO_MODEL), "{accepted}");
    assert!(
        accepted.contains(".held.v1: ") && accepted.contains("held pages are not saved for --resume"),
        "{accepted}"
    );
    assert!(!case.path(&records).exists());
}

/// A held result is taken over by its input's path as written: a resumed
/// run that gives the input under another spelling says so, and how to
/// take the result over.
#[test]
fn an_input_held_under_another_spelling_is_named() {
    let case = Case::new();
    let held = format!(
        "{}{{\"path\":\"note.png\",\"page\":0,\"text\":\"t\"}}\n",
        held_header("book.jsonl")
    );
    case.write("book.jsonl.held", &held);
    let respelled = stderr(&case.run(&["--resume", "--records", "book.jsonl", "./note.png"]));
    assert!(
        respelled.contains("./note.png (held as note.png)")
            && respelled.contains("give the input as the held result spells it"),
        "{respelled}"
    );
    assert!(respelled.contains(NO_MODEL), "{respelled}");
    let as_held = stderr(&case.run(&["--resume", "--records", "book.jsonl", "note.png"]));
    assert!(!as_held.contains("held as"), "{as_held}");
}

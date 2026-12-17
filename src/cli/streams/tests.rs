//! The command's files against its streams, on an [`Own`] of the test's
//! making: the process's own streams and diagnostics are not touched.
use std::{
    ffi::{OsStr, OsString},
    fs,
    path::Path,
};

use super::*;

/// What a command knows of its files, with stdout, stderr and stdin the
/// files given (`None`: a pipe or a terminal).
fn own(stdout: Option<&Path>, stderr: Option<&Path>, stdin: Option<&Path>) -> Own {
    let file = |path: &Path| match identity(path) {
        Identity::File(id) => id,
        Identity::Path(_) => panic!("{} is no regular file", path.display()),
    };
    Own {
        args: Vec::new(),
        parsed: true,
        usage_config: None,
        stdin: stdin.map(file),
        stdout: stdout.map(|path| Identity::File(file(path))),
        stderr: stderr.map(|path| Identity::File(file(path))),
        known: Vec::new(),
    }
}

/// A temporary folder with `name` written in it, `bytes` its content.
fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn stderr_is_refused_when_it_is_a_file_of_the_command_under_any_name() {
    let dir = tempfile::tempdir().unwrap();
    let (book, config, log) = (
        write(dir.path(), "book.jsonl", b""),
        write(dir.path(), "config.toml", b""),
        write(dir.path(), "log.txt", b""),
    );
    let hard = dir.path().join("hard.toml");
    fs::hard_link(&config, &hard).unwrap();
    let mut refusing = own(None, Some(&book), None);
    refusing.add(&config).unwrap();
    let refusal = refusing.add(&book).unwrap_err();
    assert_eq!(
        refusal.to_string(),
        format!(
            "stderr is {}, a file this command reads or writes, where its messages would be written; redirect stderr \
             elsewhere",
            book.display()
        )
    );
    // A file in a model folder is refused as that, and so is the path a
    // folder argument gives: a file the command reads is refused as such
    // whatever comes with it.
    let in_folder = |stderr: &Path, why: Why| {
        let files = Files {
            paths: vec![(stderr.to_owned(), why)],
            ..Files::default()
        };
        own(None, Some(stderr), None).add_files(files).unwrap_err().to_string()
    };
    assert_eq!(
        in_folder(&log, Why::InFolder(dir.path().to_owned())),
        format!(
            "stderr is {}, a file in {}, a model folder this command may use, where its messages would be written; \
             redirect stderr to a file outside that folder",
            log.display(),
            dir.path().display()
        )
    );
    assert!(in_folder(&log, Why::Given).contains(", a path this command was given, "));
    let files = Files {
        paths: vec![
            (log.clone(), Why::InFolder(dir.path().to_owned())),
            (log.clone(), Why::Uses),
        ],
        ..Files::default()
    };
    let refusal = own(None, Some(&log), None).add_files(files).unwrap_err().to_string();
    assert!(refusal.contains(", a file this command reads or writes, "), "{refusal}");
    // Another name of the file, either way round.
    assert!(own(None, Some(&hard), None).add(&config).is_err());
    assert!(
        own(None, Some(&config), None)
            .add(&dir.path().join("./hard.toml"))
            .is_err()
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("config.toml", dir.path().join("soft.toml")).unwrap();
        assert!(
            own(None, Some(&config), None)
                .add(&dir.path().join("soft.toml"))
                .is_err()
        );
    }
    // Another file, a file that does not exist, and a stderr that is none.
    let mut other = own(None, Some(&log), None);
    other.add(&config).unwrap();
    other.add(&book).unwrap();
    other.add(&dir.path().join("absent.json")).unwrap();
    own(None, None, None).add(&log).unwrap();
    assert!(!own(None, None, None).compares());
}

#[test]
fn the_file_stdin_reads_is_one_of_the_commands_files_only_when_it_reads_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let page = write(dir.path(), "page.png", b"");
    let files = |stdin| Files {
        stdin,
        ..Files::default()
    };
    let refusal = own(None, Some(&page), Some(&page)).add_files(files(true)).unwrap_err();
    assert!(
        refusal.to_string().starts_with("stderr is the file stdin reads, "),
        "{refusal}"
    );
    own(None, Some(&page), Some(&page)).add_files(files(false)).unwrap();
    // As stdout too.
    let mut printing = own(Some(&page), None, Some(&page));
    printing.add_files(files(true)).unwrap();
    let refusal = printing.check_stdout().unwrap_err().to_string();
    assert!(refusal.starts_with("stdout is the file stdin reads, "), "{refusal}");
}

#[test]
fn stdout_is_refused_when_it_is_a_file_of_the_command() {
    let dir = tempfile::tempdir().unwrap();
    let (book, log) = (write(dir.path(), "book.jsonl", b""), write(dir.path(), "log.txt", b""));
    let mut printing = own(Some(&book), None, None);
    printing.add(&log).unwrap();
    printing.check_stdout().unwrap();
    printing.add(&book).unwrap();
    assert_eq!(
        printing.check_stdout().unwrap_err().to_string(),
        format!(
            "stdout is {}, a file this command reads or writes, where its output would be written; redirect stdout \
             elsewhere",
            book.display()
        )
    );
    // Stdout and stderr may be one file that is none of the command's.
    let mut shared = own(Some(&log), Some(&log), None);
    shared.add(&book).unwrap();
    shared.check_stdout().unwrap();
}

#[test]
fn a_command_line_that_does_not_parse_names_its_files_from_its_arguments() {
    let dir = tempfile::tempdir().unwrap();
    let page = write(dir.path(), "p.png", b"page");
    let model = write(dir.path(), "m/tokenizer.json", b"{}");
    let config = write(
        dir.path(),
        "c.toml",
        format!("model = {:?}\n", dir.path().join("m")).as_bytes(),
    );
    let weights = write(dir.path(), "m/weights.safetensors", b"");
    let sidecar = write(dir.path(), "T.json", b"");
    // Beside the page, and named by nothing.
    let log = write(dir.path(), "log.txt", b"");
    let args = |extra: &[&OsStr]| -> Vec<OsString> {
        let mut args = vec![OsString::from("focr"), OsString::from("--no-such-flag")];
        args.extend(extra.iter().map(|word| word.to_os_string()));
        args
    };
    let settled = |args: Vec<OsString>, stderr: &Path| {
        let mut early = own(None, Some(stderr), None);
        early.args = args;
        early.parsed = false;
        early.settle()
    };
    let word = |text: &str| OsString::from(text);
    let page_arg = page.as_os_str();
    // An operand, the config file and a file of
    // the folder its `model` names.
    assert!(settled(args(&[page_arg]), &page).is_err());
    let config_flag = OsString::from(format!("--config={}", config.display()));
    assert!(settled(args(&[&config_flag]), &config).is_err());
    assert!(settled(args(&[&config_flag]), &model).is_err());
    // Model folders and files beside named weights, plus a trace sidecar.
    assert!(settled(args(&[&word("--model-file"), weights.as_os_str()]), &model).is_err());
    let output = dir.path().join("T.st");
    let trace = [&word("trace"), &word("--output"), output.as_os_str()];
    assert!(settled(args(&trace), &sidecar).is_err());
    assert!(settled(args(&[&word("--model"), weights.parent().unwrap().as_os_str()]), &model).is_err());
    // A file none of them names, beside the page, and the result of an
    // --output that is not a trace's.
    assert!(settled(args(&[page_arg]), &log).is_ok());
    assert!(settled(args(&[&word("--output"), output.as_os_str()]), &sidecar).is_ok());
    for flag in [
        "--w8-artifact",
        "--w4-artifact",
        "--draft-head",
        "--fixture",
        "--output",
        "--report",
        "--reference",
        "--dump-topk",
        "--reference-topk",
    ] {
        assert!(settled(args(&[&word(flag), log.as_os_str()]), &log).is_err(), "{flag}");
    }
    // Scalar option values are never paths, even on a line that fails to
    // parse. A log named `2` must not become an input of --threads 2.
    for (flag, value) in [("--threads", "2"), ("--mode", "fast"), ("--color", "never")] {
        let files = raw::files(&args(&[&word(flag), &word(value)]), None);
        assert!(!files.paths.iter().any(|(path, _)| path == Path::new(value)), "{flag}");
    }
    let two = write(dir.path(), "2", b"log");
    assert!(settled(args(&[&word("--threads"), two.as_os_str()]), &two).is_ok());
    // The reserved value auto asks for the normal lookup. An explicit
    // path to a file named auto still counts as a given model path.
    let files = raw::files(&args(&[&word("--model"), &word("auto")]), None);
    assert!(!files.paths.iter().any(|(path, _)| path == Path::new("auto")));
    let auto = write(dir.path(), "auto", b"log");
    assert!(settled(args(&[&word("--model"), auto.as_os_str()]), &auto).is_err());
}

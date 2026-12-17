//! File collision checks with explicit stream identities.
use std::{
    ffi::{OsStr, OsString},
    fs,
    path::Path,
};

use clap::CommandFactory;

use super::*;
use crate::cli::args::Cli;

#[path = "../../../tests/support/files.rs"]
mod files;
use files::write_file;

/// The streams when backed by the given paths.
fn streams(stdout: Option<&Path>, stderr: Option<&Path>, stdin: Option<&Path>) -> Streams {
    let file = |path: &Path| file_id(path).unwrap();
    Streams {
        stdin: stdin.map(file),
        stdout: stdout.map(file),
        stderr: stderr.map(file),
    }
}

/// The command's directly named files.
fn named(paths: &[&Path]) -> Files {
    Files {
        paths: paths.iter().map(|path| (path.to_path_buf(), Why::Uses)).collect(),
        stdin: false,
    }
}

#[test]
fn stderr_is_refused_when_it_is_a_file_of_the_command_under_any_name() {
    let dir = tempfile::tempdir().unwrap();
    let (book, config, log) = (
        write_file(dir.path(), "book.jsonl", b""),
        write_file(dir.path(), "config.toml", b""),
        write_file(dir.path(), "log.txt", b""),
    );
    let hard = dir.path().join("hard.toml");
    fs::hard_link(&config, &hard).unwrap();
    let refusal = check_files(named(&[&config, &book]), streams(None, Some(&book), None)).unwrap_err();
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
        check_files(files, streams(None, Some(stderr), None))
            .unwrap_err()
            .to_string()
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
    let refusal = check_files(files, streams(None, Some(&log), None))
        .unwrap_err()
        .to_string();
    assert!(refusal.contains(", a file this command reads or writes, "), "{refusal}");
    // Another name of the file, either way round.
    assert!(check_files(named(&[&config]), streams(None, Some(&hard), None)).is_err());
    assert!(
        check_files(
            named(&[&dir.path().join("./hard.toml")]),
            streams(None, Some(&config), None)
        )
        .is_err()
    );
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("config.toml", dir.path().join("soft.toml")).unwrap();
        assert!(
            check_files(
                named(&[&dir.path().join("soft.toml")]),
                streams(None, Some(&config), None)
            )
            .is_err()
        );
    }
    // Another file, a file that does not exist, and a stderr that is none.
    check_files(
        named(&[&config, &book, &dir.path().join("absent.json")]),
        streams(None, Some(&log), None),
    )
    .unwrap();
    check_files(named(&[&log]), Streams::default()).unwrap();
}

#[test]
fn the_file_stdin_reads_is_one_of_the_commands_files_only_when_it_reads_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let page = write_file(dir.path(), "page.png", b"");
    let files = |stdin| Files {
        stdin,
        ..Files::default()
    };
    let refusal = check_files(files(true), streams(None, Some(&page), Some(&page))).unwrap_err();
    assert!(
        refusal.to_string().starts_with("stderr is the file stdin reads, "),
        "{refusal}"
    );
    check_files(files(false), streams(None, Some(&page), Some(&page))).unwrap();
    let refusal = check_files(files(true), streams(Some(&page), None, Some(&page))).unwrap_err();
    assert!(
        refusal.to_string().starts_with("stdout is the file stdin reads, "),
        "{refusal}"
    );
}

#[test]
fn stdout_is_refused_when_it_is_a_file_of_the_command() {
    let dir = tempfile::tempdir().unwrap();
    let (book, log) = (
        write_file(dir.path(), "book.jsonl", b""),
        write_file(dir.path(), "log.txt", b""),
    );
    check_files(named(&[&log]), streams(Some(&book), None, None)).unwrap();
    assert_eq!(
        check_files(named(&[&log, &book]), streams(Some(&book), None, None))
            .unwrap_err()
            .to_string(),
        format!(
            "stdout is {}, a file this command reads or writes, where its output would be written; redirect stdout \
             elsewhere",
            book.display()
        )
    );
    // Stdout and stderr may be one file that is none of the command's.
    check_files(named(&[&book]), streams(Some(&log), Some(&log), None)).unwrap();
    // The stdout refusal must not corrupt another file via stderr.
    let refusal = check_files(named(&[&book, &log]), streams(Some(&book), Some(&log), None)).unwrap_err();
    assert!(refusal.downcast_ref::<StderrIsOutput>().is_some());
}

#[test]
fn a_command_line_that_does_not_parse_names_its_files_from_its_arguments() {
    let dir = tempfile::tempdir().unwrap();
    let page = write_file(dir.path(), "p.png", b"page");
    let model = write_file(dir.path(), "m/tokenizer.json", b"{}");
    let config = write_file(
        dir.path(),
        "c.toml",
        format!("model = {:?}\n", dir.path().join("m")).as_bytes(),
    );
    let weights = write_file(dir.path(), "m/weights.safetensors", b"");
    let sidecar = write_file(dir.path(), "T.json", b"");
    // Beside the page, and named by nothing.
    let log = write_file(dir.path(), "log.txt", b"");
    let args = |extra: &[&OsStr]| -> Vec<OsString> {
        let mut args = vec![OsString::from("focr"), OsString::from("--no-such-flag")];
        args.extend(extra.iter().map(|word| word.to_os_string()));
        args
    };
    let mut command = Cli::command();
    command.build();
    let settled = |args: Vec<OsString>, stderr: &Path| {
        check_files(raw::files(&args, &command, None), streams(None, Some(stderr), None))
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
        let files = raw::files(&args(&[&word(flag), &word(value)]), &command, None);
        assert!(!files.paths.iter().any(|(path, _)| path == Path::new(value)), "{flag}");
    }
    let two = write_file(dir.path(), "2", b"log");
    assert!(settled(args(&[&word("--threads"), two.as_os_str()]), &two).is_ok());
    // The reserved value auto asks for the normal lookup. An explicit
    // path to a file named auto still counts as a given model path.
    let files = raw::files(&args(&[&word("--model"), &word("auto")]), &command, None);
    assert!(!files.paths.iter().any(|(path, _)| path == Path::new("auto")));
    let auto = write_file(dir.path(), "auto", b"log");
    assert!(settled(args(&[&word("--model"), auto.as_os_str()]), &auto).is_err());
}

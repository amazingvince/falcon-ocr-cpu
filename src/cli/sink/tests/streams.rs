//! The standard streams as files: stdin redirected from a file the display
//! would replace, stdout redirected to a file the run reads or appends to,
//! and stderr redirected to the records file.
use std::{fs, path::Path};

use super::{arg, run_args, target, target_with};
use crate::cli::{
    args::Format,
    sink::{StderrIsOutput, Streams, Target, file_id, stderr::guard_with},
};

/// The streams of a run whose stdin, stdout and stderr are redirected from
/// or to the files given (`None`: a pipe or a terminal).
fn streams(stdin: Option<&Path>, stdout: Option<&Path>, stderr: Option<&Path>) -> Streams {
    let id = |path: Option<&Path>| path.map(|path| file_id(path).expect("a regular file"));
    Streams {
        stdin: id(stdin),
        stdout: id(stdout),
        stderr: id(stderr),
    }
}

/// The message of the error [`target_with`] gives.
fn refused(arguments: &[&str], inputs: &[&Path], format: Format, streams: Streams) -> String {
    match target_with(arguments, inputs, format, streams) {
        Ok(_) => panic!("{arguments:?} was accepted"),
        Err(error) => format!("{error:#}"),
    }
}

#[test]
fn the_file_stdin_reads_is_not_the_display_file() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(name);
        fs::write(&path, bytes).unwrap();
        path
    };
    let page = file("page.png", b"\x89PNG\r\n\x1a\n");
    let list = file("pages.txt", b"a.png\n");
    let a = file("a.png", b"");
    // An image on stdin (`focr - -o page.png < page.png`): the page is held
    // in memory, and the file it came from is the file stdin reads.
    let stdin = [Path::new("<stdin>").to_path_buf()];
    let piped =
        |arguments: &[&str], streams| Target::new(&run_args(arguments), &stdin, Some("stdin"), Format::Text, streams);
    let message = format!(
        "{:#}",
        piped(&["-", "-o", arg(&page)], streams(Some(&page), None, None))
            .err()
            .unwrap()
    );
    assert_eq!(
        message,
        format!("-o {} is the file stdin reads, which -o would replace", page.display())
    );
    // A list on stdin (`--list - -o pages.txt < pages.txt`), and the same
    // file through --output-dir.
    let message = refused(
        &["--list", "-", "-o", arg(&list)],
        &[&a],
        Format::Text,
        streams(Some(&list), None, None),
    );
    assert!(message.contains("is the file stdin reads"), "{message}");
    let named_after = file("a.txt", b"a.png\n");
    let message = refused(
        &["--list", "-", "--output-dir", arg(dir.path())],
        &[&a],
        Format::Text,
        streams(Some(&named_after), None, None),
    );
    assert!(message.ends_with("which is the file stdin reads"), "{message}");
    // A stdin that the run does not read is never compared.
    target_with(
        &["-o", arg(&list)],
        &[&a],
        Format::Text,
        streams(Some(&list), None, None),
    )
    .unwrap();
    // Neither is a pipe.
    target(&["--list", "-", "-o", arg(&list)], &[&a], Format::Text).unwrap();
}

#[test]
fn another_name_of_the_file_stdin_reads_is_refused_too() {
    let dir = tempfile::tempdir().unwrap();
    let list = dir.path().join("pages.txt");
    fs::write(&list, b"a.png\n").unwrap();
    let a = dir.path().join("a.png");
    fs::write(&a, b"").unwrap();
    let hard = dir.path().join("hard.txt");
    fs::hard_link(&list, &hard).unwrap();
    let message = refused(
        &["--list", "-", "-o", arg(&hard)],
        &[&a],
        Format::Text,
        streams(Some(&list), None, None),
    );
    assert!(message.contains("is the file stdin reads"), "{message}");
    #[cfg(unix)]
    {
        let soft = dir.path().join("soft.txt");
        std::os::unix::fs::symlink("pages.txt", &soft).unwrap();
        let message = refused(
            &["--list", "-", "-o", arg(&soft)],
            &[&a],
            Format::Text,
            streams(Some(&list), None, None),
        );
        assert!(message.contains("is the file stdin reads"), "{message}");
    }
    assert_eq!(fs::read(&list).unwrap(), b"a.png\n");
}

#[test]
fn stdout_as_a_file_is_none_of_the_runs_files() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(name);
        fs::write(&path, bytes).unwrap();
        path
    };
    let (a, b) = (file("a.png", b""), file("b.png", b""));
    let book = file("book.jsonl", b"");
    let list = file("pages.txt", b"a.png\n");
    // `--records book.jsonl a.png b.png > book.jsonl`, in text and JSON,
    // and `-o -`, which is stdout.
    for (arguments, format) in [
        (&["--records", arg(&book)][..], Format::Text),
        (&["--records", arg(&book)], Format::Json),
        (&["--records", arg(&book), "-o", "-"], Format::Text),
    ] {
        let message = refused(arguments, &[&a, &b], format, streams(None, Some(&book), None));
        assert_eq!(
            message,
            format!(
                "stdout is the --records file {}, which the display would write into",
                book.display()
            )
        );
    }
    // `a.png b.png >> b.png`, and the --list file.
    let message = refused(&[], &[&a, &b], Format::Text, streams(None, Some(&b), None));
    assert!(message.starts_with("stdout is the input "), "{message}");
    let message = refused(
        &["--list", arg(&list)],
        &[&a],
        Format::Text,
        streams(None, Some(&list), None),
    );
    assert!(message.starts_with("stdout is the --list file"), "{message}");
    // The file an image on stdin came from (`focr - < page.png >> page.png`).
    let stdin = [Path::new("<stdin>").to_path_buf()];
    let error = Target::new(
        &run_args(&["-"]),
        &stdin,
        Some("stdin"),
        Format::Text,
        streams(Some(&a), Some(&a), None),
    )
    .err()
    .unwrap();
    assert_eq!(
        error.to_string(),
        "stdout is the file stdin reads, which the display would write into"
    );
    // Any other file is the display, and so is a pipe.
    let log = file("log.txt", b"");
    let display = target_with(
        &["--records", arg(&book)],
        &[&a],
        Format::Text,
        streams(None, Some(&log), Some(&log)),
    )
    .unwrap();
    assert!(matches!(display, Target::Stdout(Some(_))));
    assert!(matches!(
        target(&["--records", arg(&book)], &[&a], Format::Text).unwrap(),
        Target::Stdout(None)
    ));
    // With -o or --output-dir stdout shows nothing, and is not compared.
    let out = dir.path().join("out.txt");
    target_with(&["-o", arg(&out)], &[&a], Format::Text, streams(None, Some(&a), None)).unwrap();
}

#[test]
fn stdout_as_a_file_is_none_of_the_files_the_run_loads() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.png");
    let config = dir.path().join("config.toml");
    for path in [&a, &config] {
        fs::write(path, b"").unwrap();
    }
    let loaded = [config.clone(), dir.path().join("absent.safetensors")];
    let display = target_with(&[], &[&a], Format::Text, streams(None, Some(&config), None)).unwrap();
    let message = format!(
        "{:#}",
        display.check_loaded(&loaded, "a file the run loads").unwrap_err()
    );
    assert_eq!(
        message,
        format!(
            "stdout is {}, a file the run loads, which the display would write into",
            config.display()
        )
    );
    let other = dir.path().join("other.txt");
    fs::write(&other, b"").unwrap();
    let display = target_with(&[], &[&a], Format::Text, streams(None, Some(&other), None)).unwrap();
    display.check_loaded(&loaded, "a file the run loads").unwrap();
}

/// Whether `error` is the refusal of a stderr that is one of the files.
fn is_stderr_refusal(error: &anyhow::Error) -> bool {
    StderrIsOutput::caused(error).is_some()
}

#[test]
fn stderr_as_a_file_is_none_of_the_inputs_page_files_or_the_file_stdin_reads() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| {
        let path = dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"").unwrap();
        path
    };
    let a = file("a.png");
    let out = file("out/a.json");
    let hard = dir.path().join("out/hard.log");
    fs::hard_link(&out, &hard).unwrap();
    // `focr a.png 2>> a.png`: an input, which a list may name.
    let error = target_with(&[], &[&a], Format::Text, streams(None, None, Some(&a)))
        .err()
        .unwrap();
    assert!(is_stderr_refusal(&error), "{error:#}");
    // `--output-dir out a.png 2>> out/a.json`, and a hard link to that file.
    for stderr in [&out, &hard] {
        let error = target_with(
            &["--output-dir", arg(&dir.path().join("out"))],
            &[&a],
            Format::Json,
            streams(None, None, Some(stderr)),
        )
        .err()
        .unwrap();
        assert!(is_stderr_refusal(&error), "{error:#}");
    }
    // `focr - < page.png 2>> page.png`: the file stdin reads.
    let stdin = [Path::new("<stdin>").to_path_buf()];
    let error = Target::new(
        &run_args(&["-"]),
        &stdin,
        Some("stdin"),
        Format::Text,
        streams(Some(&a), None, Some(&a)),
    )
    .err()
    .unwrap();
    assert!(is_stderr_refusal(&error), "{error:#}");
    // Any other file is fine, stdout's too (`> log 2>&1`), and so is a file
    // in the page folder that is no page's (`out/a.txt` under --json).
    let log = file("log.txt");
    let output_dir = dir.path().join("out");
    let output_dir = arg(&output_dir);
    target_with(&[], &[&a], Format::Text, streams(None, Some(&log), Some(&log))).unwrap();
    target_with(
        &["--output-dir", output_dir],
        &[&a],
        Format::Text,
        streams(None, None, Some(&out)),
    )
    .unwrap();
    target_with(
        &["--output-dir", output_dir],
        &[&a],
        Format::Json,
        streams(Some(&a), None, Some(&log)),
    )
    .unwrap();
}

#[test]
fn stderr_as_a_file_is_none_of_the_files_a_command_reads_or_writes() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| {
        let path = dir.path().join(name);
        fs::write(&path, b"").unwrap();
        path
    };
    let (book, config, log) = (file("book.jsonl"), file("config.toml"), file("log.txt"));
    let hard = dir.path().join("hard.toml");
    fs::hard_link(&config, &hard).unwrap();
    let id = |path: &Path| file_id(path);
    let named = |files: &[&Path]| files.iter().map(|path| path.to_path_buf()).collect::<Vec<_>>();
    // A file the command names, under another name too.
    let refused = |stderr: &Path, files: &[&Path]| guard_with(id(stderr), || named(files)).is_err();
    assert!(refused(&book, &[&config, &book]));
    assert!(refused(&hard, &[&config]));
    assert!(refused(&config, &[&hard]));
    // The message names the file, and says what it cannot do.
    let error = guard_with(id(&book), || named(&[&book])).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "stderr is {}, a file this command reads or writes, where its messages would be written; redirect stderr \
             elsewhere",
            book.display()
        )
    );
    // Another file, a stderr that is no file, and no files at all.
    assert!(!refused(&log, &[&config, &book]));
    assert!(guard_with(None, || named(&[&book])).is_ok());
    assert!(guard_with(id(&book), Vec::new).is_ok());
    // A file that does not exist yet is never stderr.
    assert!(!refused(&log, &[&dir.path().join("absent.json")]));
    // The files are listed only when stderr is a file.
    guard_with(None, || panic!("listed the files of a stderr that is no file")).unwrap();
}

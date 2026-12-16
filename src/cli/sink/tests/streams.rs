//! The standard streams as files: stdin redirected from a file the display
//! would replace, stdout redirected to a file the run reads or appends to,
//! and stderr redirected to the records file.
use std::{fs, path::Path};

use super::{arg, run_args, target, target_with};
use crate::cli::{
    args::Format,
    sink::{Streams, Target, file_id},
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

#[test]
fn stderr_as_a_file_is_not_the_records_file() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.png");
    let book = dir.path().join("book.jsonl");
    for path in [&a, &book] {
        fs::write(path, b"").unwrap();
    }
    // `--records book.jsonl a.png 2>> book.jsonl`, whatever the display.
    let out = dir.path().join("out.txt");
    for arguments in [
        &["--records", arg(&book)][..],
        &["--records", arg(&book), "-o", arg(&out)],
    ] {
        let message = refused(arguments, &[&a], Format::Text, streams(None, None, Some(&book)));
        assert_eq!(
            message,
            format!(
                "stderr is the --records file {}, where the run's messages would break the records",
                book.display()
            )
        );
    }
    // Stderr on any other file, stdout's included (`> log 2>&1`).
    let log = dir.path().join("log.txt");
    fs::write(&log, b"").unwrap();
    target_with(
        &["--records", arg(&book)],
        &[&a],
        Format::Text,
        streams(None, Some(&log), Some(&log)),
    )
    .unwrap();
    target_with(&[], &[&a], Format::Text, streams(None, None, Some(&a))).unwrap();
}

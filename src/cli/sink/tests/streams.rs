//! Stdin redirected from a file the display would replace. Stdout and
//! stderr as files are compared with every file of the command by
//! `cli::streams`, whose tests they are.
use std::{fs, path::Path};

use super::{arg, run_args, target, target_with};
use crate::cli::{
    args::Format,
    sink::{Streams, Target, file_id},
};

/// The streams of a run whose stdin is redirected from the file given
/// (`None`: a pipe or a terminal).
fn streams(stdin: Option<&Path>) -> Streams {
    Streams {
        stdin: stdin.map(|path| file_id(path).expect("a regular file")),
        ..Streams::default()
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
        piped(&["-", "-o", arg(&page)], streams(Some(&page))).err().unwrap()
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
        streams(Some(&list)),
    );
    assert!(message.contains("is the file stdin reads"), "{message}");
    let named_after = file("a.txt", b"a.png\n");
    let message = refused(
        &["--list", "-", "--output-dir", arg(dir.path())],
        &[&a],
        Format::Text,
        streams(Some(&named_after)),
    );
    assert!(message.ends_with("which is the file stdin reads"), "{message}");
    // A stdin that the run does not read is never compared.
    target_with(&["-o", arg(&list)], &[&a], Format::Text, streams(Some(&list))).unwrap();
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
        streams(Some(&list)),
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
            streams(Some(&list)),
        );
        assert!(message.contains("is the file stdin reads"), "{message}");
    }
    assert_eq!(fs::read(&list).unwrap(), b"a.png\n");
}

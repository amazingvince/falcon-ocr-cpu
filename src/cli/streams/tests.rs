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
        later: Later::default(),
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
fn the_inputs_a_list_names_and_their_page_files_are_found_at_an_early_exit() {
    let dir = tempfile::tempdir().unwrap();
    let page = write(dir.path(), "a.png", b"");
    let list = write(
        dir.path(),
        "list.txt",
        format!("# pages\n{}\n", page.display()).as_bytes(),
    );
    let text = write(dir.path(), "out/a.txt", b"earlier text");
    let json = write(dir.path(), "out/a.json", b"{}");
    let later = || Later {
        lists: vec![list.clone()],
        stdin: false,
        pages: Some((dir.path().join("out"), Format::Text)),
    };
    // Known only once the list is read: the listed page and its text file.
    for stderr in [&page, &text] {
        let mut early = own(None, Some(stderr), None);
        early
            .add_files(Files {
                later: later(),
                ..Files::default()
            })
            .unwrap();
        assert!(early.settle().is_err(), "{}", stderr.display());
    }
    // A page file of another format is no file of this run.
    let mut other = own(None, Some(&json), None);
    other.later = later();
    other.settle().unwrap();
    // Once the run has read its inputs (which empties what was to come),
    // they are what counts.
    own(None, Some(&page), None).settle().unwrap();
    // A list that does not exist, or a folder, adds nothing.
    assert!(read_list(&dir.path().join("absent.txt")).is_empty());
    assert!(read_list(dir.path()).is_empty());
    assert_eq!(read_list(&list), [page]);
}

#[test]
fn a_command_line_that_does_not_parse_names_its_files_from_its_arguments() {
    let dir = tempfile::tempdir().unwrap();
    let page = write(dir.path(), "p.png", b"page");
    let list = write(dir.path(), "list.txt", format!("{}\n", page.display()).as_bytes());
    let model = write(dir.path(), "m/tokenizer.json", b"{}");
    let config = write(
        dir.path(),
        "c.toml",
        format!("model = {:?}\n", dir.path().join("m")).as_bytes(),
    );
    let weights = write(dir.path(), "m/weights.safetensors", b"");
    let records = write(dir.path(), "R.jsonl", b"");
    let held = write(dir.path(), "R.jsonl.held", b"");
    let sidecar = write(dir.path(), "T.json", b"");
    let page_file = write(dir.path(), "out/p.txt", b"");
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
    let (page_arg, list_arg) = (page.as_os_str(), list.as_os_str());
    // An operand, a file a list names, and the config file and a file of
    // the folder its `model` names.
    assert!(settled(args(&[page_arg]), &page).is_err());
    assert!(settled(args(&[&word("--list"), list_arg]), &page).is_err());
    let config_flag = OsString::from(format!("--config={}", config.display()));
    assert!(settled(args(&[&config_flag]), &config).is_err());
    assert!(settled(args(&[&config_flag]), &model).is_err());
    // What a flag's value makes the command's own: the held file of
    // --records, the files beside --model-file, a trace's result, a page
    // file of --output-dir, the files of a --model folder.
    assert!(settled(args(&[&word("--records"), records.as_os_str()]), &held).is_err());
    assert!(settled(args(&[&word("--model-file"), weights.as_os_str()]), &model).is_err());
    let output = dir.path().join("T.st");
    let trace = [&word("trace"), &word("--output"), output.as_os_str()];
    assert!(settled(args(&trace), &sidecar).is_err());
    let out = dir.path().join("out");
    assert!(settled(args(&[&word("--output-dir"), out.as_os_str(), page_arg]), &page_file).is_err());
    assert!(settled(args(&[&word("--model"), weights.parent().unwrap().as_os_str()]), &model).is_err());
    // A file none of them names, beside the page, and the result of an
    // --output that is not a trace's.
    assert!(settled(args(&[page_arg, &word("--list"), list_arg]), &log).is_ok());
    assert!(settled(args(&[&word("--output"), output.as_os_str()]), &sidecar).is_ok());
}

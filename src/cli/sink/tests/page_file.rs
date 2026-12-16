//! An `--output-dir` page file is replaced whole or not at all.
use std::fs;

use crate::cli::{
    args::Format,
    sink::{
        Out, Sink,
        pages::{PARTIAL_SUFFIX, write_page_file},
    },
};

/// The names in `dir`, sorted.
fn names(dir: &std::path::Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn a_page_file_is_written_new_or_replaced_with_no_partial_file_left() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("p.txt");
    write_page_file(&file, "first\n").unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "first\n");
    write_page_file(&file, "second\n").unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "second\n");
    assert_eq!(names(dir.path()), ["p.txt"]);
    // A folder at the name is not replaced.
    let folder = dir.path().join("q.txt");
    fs::create_dir(&folder).unwrap();
    assert!(write_page_file(&folder, "text\n").is_err());
    assert!(folder.is_dir());
    assert_eq!(names(dir.path()), ["p.txt", "q.txt"]);
}

/// A failed page's earlier file is removed only once its failure record is
/// written: when the record cannot be written, the file stays, and the
/// records still describe it.
#[test]
fn a_failed_pages_file_goes_only_after_its_failure_record() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a.txt");
    let journal = dir.path().join("book.jsonl");
    let failed = anyhow::anyhow!("corrupt");
    for writable in [false, true] {
        fs::write(&file, "an earlier run's text\n").unwrap();
        fs::write(&journal, "").unwrap();
        let records = match writable {
            true => crate::book::open_output(&journal).unwrap().0,
            // A handle that cannot append: the record fails.
            false => fs::File::open(&journal).unwrap(),
        };
        let mut sink: Sink<Vec<u8>> = Sink::new(Out::Dir(vec![file.clone()]), Format::Text, Some(records), None);
        let error = sink.error(std::path::Path::new("a.png"), 0, &failed);
        assert_eq!(error.is_ok(), writable);
        assert_eq!(file.exists(), !writable);
        let recorded = fs::read_to_string(&journal).unwrap();
        assert_eq!(recorded.contains("\"error\":\"corrupt\""), writable, "{recorded}");
    }
}

/// A write that fails leaves the earlier page file as it was and removes
/// its temporary file; a read-only page file is not replaced; a page file
/// that is a link keeps the link and gets its target replaced; the
/// permissions of the replaced file carry over.
#[cfg(unix)]
#[test]
fn a_failed_write_leaves_the_old_page_file_and_a_link_stays_a_link() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    fs::create_dir(&out).unwrap();
    let file = out.join("p.txt");
    fs::write(&file, "old\n").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).unwrap();
    write_page_file(&file, "new\n").unwrap();
    assert_eq!(fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o640);

    // No temporary file can be made: the folder cannot be written.
    fs::set_permissions(&out, fs::Permissions::from_mode(0o555)).unwrap();
    let failed = write_page_file(&file, "newer\n");
    fs::set_permissions(&out, fs::Permissions::from_mode(0o755)).unwrap();
    // Root writes into any folder; the check means nothing then.
    if failed.is_ok() {
        eprintln!("the folder's mode does not stop this user; skipped");
        return;
    }
    assert_eq!(fs::read_to_string(&file).unwrap(), "new\n");
    assert_eq!(names(&out), ["p.txt"]);

    let locked = out.join("locked.txt");
    fs::write(&locked, "kept\n").unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o444)).unwrap();
    assert!(write_page_file(&locked, "replaced\n").is_err());
    assert_eq!(fs::read_to_string(&locked).unwrap(), "kept\n");
    assert!(!names(&out).iter().any(|name| name.ends_with(PARTIAL_SUFFIX)));

    let elsewhere = dir.path().join("elsewhere.txt");
    fs::write(&elsewhere, "target\n").unwrap();
    let link = out.join("link.txt");
    symlink(&elsewhere, &link).unwrap();
    write_page_file(&link, "through the link\n").unwrap();
    assert!(fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    assert_eq!(fs::read_to_string(&elsewhere).unwrap(), "through the link\n");
    assert_eq!(names(dir.path()), ["elsewhere.txt", "out"]);
}

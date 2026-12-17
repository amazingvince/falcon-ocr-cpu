//! An `--output-dir` page file is written whenever it can be, and replaced
//! whole or not at all where a rename can replace it.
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

/// The temporary file's name does not grow with the page's: a page file
/// whose name is near the longest a file system takes is written as one
/// with a short name is.
#[test]
fn a_page_file_with_a_long_name_is_written() {
    let dir = tempfile::tempdir().unwrap();
    for length in [1, 250] {
        let file = dir.path().join(format!("{}.txt", "x".repeat(length)));
        write_page_file(&file, "text\n").unwrap();
        write_page_file(&file, "again\n").unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "again\n");
    }
    assert_eq!(names(dir.path()).len(), 2);
}

/// A page file that is a link to a file that is not a regular one (here
/// `/dev/null`) is written through, in place, as a plain write does: the
/// link stays and nothing is renamed over the device. A link to a regular
/// file, beside it, has its target replaced.
#[cfg(unix)]
#[test]
fn a_page_file_that_is_no_regular_file_is_written_in_place() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let null = dir.path().join("null.txt");
    symlink("/dev/null", &null).unwrap();
    write_page_file(&null, "discarded\n").unwrap();
    assert!(fs::symlink_metadata(&null).unwrap().file_type().is_symlink());
    assert!(!fs::metadata("/dev/null").unwrap().is_file());
    let regular = dir.path().join("regular.txt");
    fs::write(&regular, "old\n").unwrap();
    let link = dir.path().join("link.txt");
    symlink(&regular, &link).unwrap();
    write_page_file(&link, "new\n").unwrap();
    assert_eq!(fs::read_to_string(&regular).unwrap(), "new\n");
    assert_eq!(names(dir.path()), ["link.txt", "null.txt", "regular.txt"]);
}

/// In a folder where no file can be created, a page file that exists and
/// can be written is written in place, as a plain write does; a page file
/// that does not exist cannot be, and nothing is made. Beside it, in a
/// folder that can be written, the same page replaces its file.
#[cfg(unix)]
#[test]
fn a_page_file_in_a_folder_that_creates_nothing_is_written_in_place() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    fs::create_dir(&out).unwrap();
    let file = out.join("p.txt");
    fs::write(&file, "old\n").unwrap();
    write_page_file(&file, "replaced\n").unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "replaced\n");

    fs::set_permissions(&out, fs::Permissions::from_mode(0o555)).unwrap();
    let written = write_page_file(&file, "in place\n");
    let created = write_page_file(&out.join("new.txt"), "new\n");
    fs::set_permissions(&out, fs::Permissions::from_mode(0o755)).unwrap();
    // Root creates files in any folder; the mode tests nothing then.
    if created.is_ok() {
        eprintln!("the folder's mode does not stop this user; skipped");
        return;
    }
    written.unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "in place\n");
    assert_eq!(names(&out), ["p.txt"]);
}

/// A read-only page file is not replaced; a page file that is a link keeps
/// the link and gets its target replaced; the permissions of the replaced
/// file carry over; no temporary file is left.
#[cfg(unix)]
#[test]
fn a_read_only_page_file_stays_and_a_link_stays_a_link() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    fs::create_dir(&out).unwrap();
    let file = out.join("p.txt");
    fs::write(&file, "old\n").unwrap();
    fs::set_permissions(&file, fs::Permissions::from_mode(0o640)).unwrap();
    write_page_file(&file, "new\n").unwrap();
    assert_eq!(fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o640);

    let locked = out.join("locked.txt");
    fs::write(&locked, "kept\n").unwrap();
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o444)).unwrap();
    // Root opens any file for writing; the mode tests nothing then.
    if fs::OpenOptions::new().write(true).open(&locked).is_err() {
        assert!(write_page_file(&locked, "replaced\n").is_err());
        assert_eq!(fs::read_to_string(&locked).unwrap(), "kept\n");
    }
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

/// A failed page loses the file a successful page would have replaced: a
/// page file that is a link keeps the link and loses its target, as a
/// success keeps the link and replaces the target; a link to a file that is
/// no regular one (`/dev/null`) holds no page, and nothing is removed.
#[cfg(unix)]
#[test]
fn a_failed_page_removes_the_file_a_success_would_replace() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let (out, real) = (dir.path().join("out"), dir.path().join("real"));
    fs::create_dir(&out).unwrap();
    fs::create_dir(&real).unwrap();
    let target = real.join("cut.txt");
    let link = out.join("cut.txt");
    symlink(&target, &link).unwrap();
    let null = out.join("null.txt");
    symlink("/dev/null", &null).unwrap();
    let failed = anyhow::anyhow!("corrupt");
    let fail = |file: &std::path::Path| {
        let mut sink: Sink<Vec<u8>> = Sink::new(Out::Dir(vec![file.to_owned()]), Format::Text, None, None);
        sink.error(std::path::Path::new("cut.png"), 0, &failed).unwrap();
    };
    // The success the failure undoes: the link stays, its target is the page.
    write_page_file(&link, "an earlier run's text\n").unwrap();
    assert_eq!(fs::read_to_string(&target).unwrap(), "an earlier run's text\n");
    fail(&link);
    assert!(fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
    assert!(!target.exists());
    fail(&null);
    assert!(fs::symlink_metadata(&null).unwrap().file_type().is_symlink());
    assert!(fs::metadata("/dev/null").is_ok());
}

/// Predicting where a page might land after making folders must never
/// authorize replacing or removing an unrelated file at that spelling.
#[cfg(unix)]
#[test]
fn an_unreachable_page_link_neither_overwrites_nor_removes_a_file() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().join("notes");
    fs::write(&notes, "keep\n").unwrap();
    for (name, target) in [("p.txt", "notes/"), ("q.txt", "missing/../notes")] {
        let page = dir.path().join(name);
        symlink(target, &page).unwrap();
        assert!(write_page_file(&page, "page\n").is_err());
        super::super::pages::remove_page_file(&page).unwrap();
        assert!(page.is_symlink());
        assert_eq!(fs::read_to_string(&notes).unwrap(), "keep\n");
    }
}

/// Linux follows 40 links across the entire path, including the folders.
#[cfg(target_os = "linux")]
#[test]
fn the_page_link_counts_toward_the_paths_link_limit() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let folder = |n: usize| dir.path().join(n.to_string());
    fs::create_dir(folder(40)).unwrap();
    for n in 0..40 {
        symlink(folder(n + 1), folder(n)).unwrap();
    }
    let notes = dir.path().join("notes");
    fs::write(&notes, "keep").unwrap();
    symlink(&notes, folder(40).join("p.txt")).unwrap();
    assert!(write_page_file(&folder(0).join("p.txt"), "page").is_err());
    assert_eq!(fs::read_to_string(&notes).unwrap(), "keep");
}

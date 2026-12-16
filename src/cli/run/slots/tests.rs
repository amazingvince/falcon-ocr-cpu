//! The records file as a run leaves it, which decides what the held file
//! keeps.
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use super::pages_after;
use crate::{
    GenerationOptions,
    book::{self, Held, held_path, record_line, scan_output, test_result},
};

/// The record of `path` that a run writes: a successful one, or a failure.
fn record(path: &str, page: usize, ok: bool) -> String {
    let options = GenerationOptions::default();
    let error = anyhow::anyhow!("unexpected end of file");
    let outcome = if ok { Ok(&test_result(path)) } else { Err(&error) };
    record_line(Path::new(path), page, outcome, Some(&options)).unwrap()
}

/// A page an earlier run recorded as done, then held in a run whose
/// output failed, fails in this run: its last record is the failure, so
/// the held result is the only good one and stays for `--resume`.
#[test]
fn a_held_page_whose_last_record_is_this_runs_failure_is_kept() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("book.jsonl");
    std::fs::write(&output, format!("{}\n", record("p.png", 0, true))).unwrap();
    let options = GenerationOptions::default();
    Held::open(&output).hold(Path::new("p.png"), 1, &test_result("held"), Some(&options));
    let existing = book::read_output(&output).unwrap();
    assert!(existing.done.contains("p.png"));

    let inputs = [PathBuf::from("p.png")];
    let written: Vec<(usize, &PathBuf)> = inputs.iter().enumerate().collect();
    let pages = pages_after(&existing.done, &written, &HashSet::from([0]));
    assert!(!pages.contains("p.png"));
    Held::open(&output).finish(|path| pages.contains(path));
    assert!(held_path(&output).exists());

    // Once a later run writes a successful record of it, it is settled.
    let pages = pages_after(&existing.done, &written, &HashSet::new());
    Held::open(&output).finish(|path| pages.contains(path));
    assert!(!held_path(&output).exists());
}

/// The pages after a run's records are what a later `--resume` reads from
/// the file: in order, the last record of a page deciding, also for an
/// input given twice.
#[test]
fn the_pages_after_a_run_are_those_the_file_then_holds() {
    let before = [
        record("q.png", 0, true),
        record("r.png", 1, false),
        record("s.png", 2, true),
    ];
    let inputs = ["q.png", "q.png", "r.png", "s.png", "t.png", "t.png"].map(PathBuf::from);
    let written: Vec<(usize, &PathBuf)> = inputs.iter().enumerate().collect();
    for failed in [HashSet::from([1, 3, 4]), HashSet::from([0, 2, 5]), HashSet::new()] {
        let pages = pages_after(&scan_output(&before.join("\n")).done, &written, &failed);
        let mut file = before.to_vec();
        for (index, (page, path)) in written.iter().enumerate() {
            file.push(record(&path.to_string_lossy(), *page, !failed.contains(&index)));
        }
        let read = scan_output(&file.join("\n")).done;
        for path in ["q.png", "r.png", "s.png", "t.png", "u.png"] {
            assert_eq!(
                pages.contains(path),
                read.contains(path),
                "{path} with {failed:?} failed"
            );
        }
    }
}

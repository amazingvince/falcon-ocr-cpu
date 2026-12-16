//! The records file as a run leaves it, which decides what the held file
//! keeps.
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use super::{PageSlot, pages_after, settle, unwritten_warning};
use crate::{
    GenerationOptions,
    book::{self, Held, Summary, held_path, record_line, scan_output, test_result},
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

/// The warning about unwritten pages says what the held file holds of
/// them: all, none or some saved, and nothing of `--resume` without one.
#[test]
fn the_unwritten_pages_warning_says_what_is_saved() {
    let held = Path::new("book.jsonl.held");
    assert_eq!(unwritten_warning(0, 0, Some(held)), None);
    assert_eq!(
        unwritten_warning(2, 0, Some(held)).as_deref(),
        Some("2 finished page(s) are not in the output; book.jsonl.held keeps them for --resume to take over")
    );
    assert_eq!(
        unwritten_warning(0, 1, Some(held)).as_deref(),
        Some("1 finished page(s) are not in the output; none of them is saved, so --resume reads them again")
    );
    assert_eq!(
        unwritten_warning(2, 1, Some(held)).as_deref(),
        Some(
            "3 finished page(s) are not in the output; book.jsonl.held keeps 2 of them for --resume to take over, \
             and --resume reads the other 1 again"
        )
    );
    assert_eq!(
        unwritten_warning(0, 1, None).as_deref(),
        Some("1 finished page(s) are not in the output")
    );
}

/// How a run of `inputs` that stops ends: its `slots` (the pages before
/// `next_emit` written), the pages `waited` that finished behind an earlier
/// one and never reached the output, the pages it `held` (by slot) in the
/// held file beside `book.jsonl` when it has one, and `not_run`, the pages
/// that never reached the output's callback. Returns its summary, its
/// warning, and the pages the next run takes over from the held file.
fn end(
    inputs: &[&str],
    slots: &[Option<PageSlot>],
    next_emit: usize,
    waited: &[bool],
    held: Option<&[usize]>,
    not_run: usize,
) -> (Summary, Option<String>, Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("book.jsonl");
    let options = GenerationOptions::default();
    let mut file = held.map(|_| Held::open(&output));
    if let (Some(file), Some(held)) = (file.as_mut(), held) {
        for &slot in held {
            file.hold(
                Path::new(inputs[slot]),
                slot,
                &test_result(inputs[slot]),
                Some(&options),
            );
        }
    }
    let mut summary = Summary {
        done: next_emit,
        not_run,
        ..Summary::default()
    };
    let keeps = |slot: usize| {
        file.as_ref()
            .is_some_and(|file| file.keeps(slot, Path::new(inputs[slot])))
    };
    let unwritten = settle(&mut summary, slots, next_emit, waited, keeps);
    let warning = unwritten_warning(unwritten.kept, unwritten.lost, file.as_ref().map(Held::path));
    let warning = warning.map(|warning| warning.replace(&held_path(&output).display().to_string(), "HELD"));
    drop(file);
    let this = book::this_run(
        Some(crate::Mode::NearExact),
        "w16-body-kv-q16",
        None,
        &options,
        None,
        true,
    );
    let mut taken: Vec<String> = Held::open(&output).take(&this, |_| true).results.into_keys().collect();
    taken.sort();
    (summary, warning, taken)
}

/// A run that stops says of every page it finished and did not write
/// whether the held file keeps it (the next run takes it over) or not (the
/// next run reads it again), and its summary counts the same pages as not
/// written: the page whose write failed and the pages that finished behind
/// an earlier one included, which are neither failed nor not run.
#[test]
fn a_stopped_run_accounts_for_every_finished_page_it_did_not_write() {
    let ready = |path: &str| Some(PageSlot::Ready(test_result(path)));
    let summary = |done, failed, unwritten, not_run| Summary {
        done,
        failed,
        unwritten,
        not_run,
        ..Summary::default()
    };
    // The first page written, the second's write failed, the third finished
    // behind it: both held.
    let (counted, warning, taken) = end(
        &["note.png", "smoke.png", "smoke2.png"],
        &[None, ready("smoke.png"), None],
        1,
        &[false, true, true],
        Some(&[1, 2]),
        1,
    );
    assert_eq!(counted, summary(1, 0, 2, 0));
    assert_eq!(
        warning.as_deref(),
        Some("2 finished page(s) are not in the output; HELD keeps them for --resume to take over")
    );
    assert_eq!(taken, ["smoke.png", "smoke2.png"]);
    // The first page's write failed (it was next, so never held), the second
    // finished behind it and was held.
    let (counted, warning, taken) = end(
        &["note.png", "smoke.png"],
        &[ready("note.png"), None],
        0,
        &[false, true],
        Some(&[1]),
        1,
    );
    assert_eq!(counted, summary(0, 0, 2, 0));
    assert_eq!(
        warning.as_deref(),
        Some(
            "2 finished page(s) are not in the output; HELD keeps 1 of them for --resume to take over, and \
             --resume reads the other 1 again"
        )
    );
    assert_eq!(taken, ["smoke.png"]);
    // One page whose write failed: nothing held.
    let (counted, warning, taken) = end(&["note.png"], &[ready("note.png")], 0, &[false], Some(&[]), 0);
    assert_eq!(counted, summary(0, 0, 1, 0));
    assert_eq!(
        warning.as_deref(),
        Some("1 finished page(s) are not in the output; none of them is saved, so --resume reads them again")
    );
    assert!(taken.is_empty());
    // No held file: a page whose write failed, a failure (`--keep-going`)
    // whose record was not written, a page that finished behind them and
    // one that never finished.
    let error = Some(PageSlot::Error(anyhow::anyhow!("unexpected end of file")));
    let (counted, warning, taken) = end(
        &["a.png", "b.png", "c.png", "d.png"],
        &[ready("a.png"), error, None, None],
        0,
        &[false, false, true, false],
        None,
        2,
    );
    assert_eq!(counted, summary(0, 1, 2, 1));
    assert_eq!(warning.as_deref(), Some("2 finished page(s) are not in the output"));
    assert!(taken.is_empty());
}

/// The held file keeps a page this run appended, and one an earlier run
/// left that this run took over; not a page it never held, nor one held
/// after the file stopped being written.
#[test]
fn the_held_file_keeps_what_it_holds() {
    let dir = tempfile::tempdir().unwrap();
    let output = dir.path().join("book.jsonl");
    let options = GenerationOptions::default();
    let mut earlier = Held::open(&output);
    earlier.hold(Path::new("old.png"), 0, &test_result("old"), Some(&options));
    drop(earlier);

    let mut held = Held::open(&output);
    let this = book::this_run(
        Some(crate::Mode::NearExact),
        "w16-body-kv-q16",
        None,
        &options,
        None,
        true,
    );
    assert_eq!(held.take(&this, |path| path == "old.png").results.len(), 1);
    held.hold(Path::new("new.png"), 2, &test_result("new"), Some(&options));
    assert!(held.keeps(0, Path::new("old.png")));
    assert!(held.keeps(2, Path::new("new.png")));
    assert!(!held.keeps(1, Path::new("next.png")));
    drop(held);
    // Changed between another run's read and its first page: nothing is
    // saved by it.
    let mut held = Held::open(&output);
    let mut text = std::fs::read_to_string(held_path(&output)).unwrap();
    text.push_str("{}\n");
    std::fs::write(held_path(&output), text).unwrap();
    held.hold(Path::new("late.png"), 3, &test_result("late"), Some(&options));
    assert!(!held.saving() && !held.keeps(3, Path::new("late.png")));
}

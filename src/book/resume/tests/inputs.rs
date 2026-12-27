//! What a resumed run's warnings count: the inputs it skips, not every
//! record of the file.
use std::path::PathBuf;

use super::*;

#[test]
fn the_warnings_of_a_resumed_run_count_only_its_inputs() {
    let line = |path: &str, mode: &str, reason: &str| {
        format!(r#"{{"path":"{path}","page":0,"text":"t","mode":"{mode}","finish_reason":"{reason}"}}"#)
    };
    let text = [
        line("loop.png", "fast", "repetition"),
        line("other.png", "near-exact", "eos"),
        line("again.png", "fast", "repetition"),
        r#"{"path":"again.png","page":2,"error":"boom"}"#.to_owned(),
        line("note.png", "fast", "eos"),
    ]
    .join("\n");
    let existing = scan_output(&text);
    assert_eq!(existing.unescalated, 1);
    let inputs = |names: &[&str]| -> Vec<PathBuf> { names.iter().map(PathBuf::from).collect() };
    let fast = Run {
        mode: Some("fast".to_owned()),
        ..Run::default()
    };

    // A chapter whose pages have no loop: nothing to warn about, whatever
    // the rest of the book holds.
    let chapter = existing.of_inputs(&inputs(&["note.png", "new.png", "again.png"]));
    assert_eq!(chapter.done, HashSet::from(["note.png".to_owned()]));
    assert_eq!(escalation_warning(&chapter), None);
    assert_eq!(chapter.runs.len(), 1);
    assert_eq!(chapter.runs[&fast], 1);
    // The loop is an input: it is skipped, so the warning is true.
    let with_loop = existing.of_inputs(&inputs(&["loop.png", "note.png"]));
    assert_eq!(with_loop.unescalated, 1);
    assert!(escalation_warning(&with_loop).is_some());
    assert_eq!(with_loop.runs[&fast], 2);
    // No input has a record: no run is counted.
    let none = existing.of_inputs(&inputs(&["new.png"]));
    assert!(none.runs.is_empty() && none.done.is_empty());
    assert_eq!(resume_warning(&none, &fast), None);
    // The other mode's record warns only when its page is an input.
    assert!(resume_warning(&existing.of_inputs(&inputs(&["other.png"])), &fast).is_some());
    let warning = resume_warning(&chapter, &fast).unwrap();
    assert!(warning.contains(": 1 in fast"), "{warning}");
}

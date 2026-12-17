//! Opening the output from what an earlier read of it returned.
use super::*;

fn line(path: &str, text: &str) -> String {
    record_line(Path::new(path), 9, Ok(&result(text)), None).unwrap()
}

/// Read the output at `path`, let `change` act on it, then open it from
/// that read and append one record: the open's error, if any, and the
/// file's text afterwards (`None` when there is no file).
fn reopen(path: &Path, change: impl FnOnce()) -> (Option<String>, Option<String>) {
    let existing = read_output(path).unwrap();
    change();
    let error = match open_output_checked(path, &existing, |_| Ok(())) {
        Ok(mut file) => {
            append(&mut file, &line("new.png", "new")).unwrap();
            None
        }
        Err(error) => Some(format!("{error:#}")),
    };
    (error, std::fs::read_to_string(path).ok())
}

fn refused(error: Option<String>) {
    let error = error.expect("the open was refused");
    assert!(
        error.contains("changed while the run was starting; run it again"),
        "{error}"
    );
}

/// A run reads its output once ([`read_output`]) and opens it from that
/// read: the cut last record that read found is removed, a complete file is
/// appended to, and a file that is no longer the one that was read is
/// refused before anything in it is removed or written, whatever its length.
#[test]
fn an_output_is_opened_from_the_read_that_counted_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("book.jsonl");
    let write = |text: &str| std::fs::write(&path, text).unwrap();
    let first = line("z.png", "z");
    let cut = "{\"path\":\"y.png\",\"text\":\"half";
    let cut_file = format!("{first}\n{cut}");
    let new = line("new.png", "new");

    // Unchanged: the cut record is removed, a complete file appended to,
    // a missing one created.
    write(&cut_file);
    let existing = read_output(&path).unwrap();
    assert_eq!(existing.cut, cut.len());
    assert_eq!(reopen(&path, || {}), (None, Some(format!("{first}\n{new}\n"))));
    write(&format!("{first}\n"));
    assert_eq!(reopen(&path, || {}), (None, Some(format!("{first}\n{new}\n"))));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(reopen(&path, || {}), (None, Some(format!("{new}\n"))));

    // Another process appended after the read: nothing is removed.
    write(&cut_file);
    let grown = format!("{cut_file} and more");
    let (error, after) = reopen(&path, || write(&grown));
    refused(error);
    assert_eq!(after.as_deref(), Some(grown.as_str()));

    // A valid file of the same length in place of the cut one survives byte
    // for byte, not cut to where the earlier file's last record began.
    let padding = cut_file.len() - line("x.png", "").len() - 1;
    let same_length = format!("{}\n", line("x.png", &"a".repeat(padding)));
    assert_eq!(same_length.len(), cut_file.len());
    write(&cut_file);
    let (error, after) = reopen(&path, || write(&same_length));
    refused(error);
    assert_eq!(after.as_deref(), Some(same_length.as_str()));

    // A complete file replaced by another complete one of the same length,
    // and by a text file: neither is appended to.
    let other = format!("{}\n", line("x.png", "z"));
    assert_eq!(other.len(), first.len() + 1);
    for replacement in [other.as_str(), "my notes\n"] {
        write(&format!("{first}\n"));
        let (error, after) = reopen(&path, || write(replacement));
        refused(error);
        assert_eq!(after.as_deref(), Some(replacement));
    }

    // Moved away: no new file takes its place.
    write(&format!("{first}\n"));
    let moved = dir.path().join("moved.jsonl");
    let (error, after) = reopen(&path, || std::fs::rename(&path, &moved).unwrap());
    refused(error);
    assert_eq!(after, None);
    assert_eq!(std::fs::read_to_string(&moved).unwrap(), format!("{first}\n"));

    // A file that appeared where there was none is not appended to.
    let (error, after) = reopen(&path, || write(&format!("{first}\n")));
    refused(error);
    assert_eq!(after, Some(format!("{first}\n")));
}

/// An output that was not a regular file when it was read is written to as
/// it is, unread, and refused when a regular file has taken its place.
#[cfg(unix)]
#[test]
fn a_stream_output_that_became_a_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("book.jsonl");
    let made = std::process::Command::new("mkfifo").arg(&path).status();
    if !made.is_ok_and(|status| status.success()) {
        eprintln!("mkfifo is unavailable; skipped");
        return;
    }
    let notes = "my notes\n";
    let (error, after) = reopen(&path, || {
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, notes).unwrap();
    });
    refused(error);
    assert_eq!(after.as_deref(), Some(notes));
}

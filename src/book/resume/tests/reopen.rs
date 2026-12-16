//! Opening the output from what an earlier read of it returned.
use super::*;

/// A run reads its output once ([`read_output`]) and opens it from that
/// read: the cut last record that read found is removed, and a file that
/// another process changed in between is refused, not truncated to the
/// offset the stale read computed.
#[test]
fn an_output_is_opened_from_the_read_that_counted_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("book.jsonl");
    let first = record_line(Path::new("z.png"), 9, Ok(&result("z")), None).unwrap();
    let cut = "{\"path\":\"y.png\",\"text\":\"half";
    std::fs::write(&path, format!("{first}\n{cut}")).unwrap();
    let existing = read_output(&path).unwrap();
    assert_eq!((existing.len, existing.cut), (first.len() + 1 + cut.len(), cut.len()));
    open_output_checked(&path, &existing, |_| Ok(())).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), format!("{first}\n"));
    // Another process appended after the read: nothing is removed.
    std::fs::write(&path, format!("{first}\n{cut}")).unwrap();
    let existing = read_output(&path).unwrap();
    std::fs::write(&path, format!("{first}\n{cut} and more")).unwrap();
    let error = format!("{:#}", open_output_checked(&path, &existing, |_| Ok(())).unwrap_err());
    assert!(error.contains("changed while the run was starting"), "{error}");
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format!("{first}\n{cut} and more")
    );
}

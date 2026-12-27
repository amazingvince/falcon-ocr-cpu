//! Reading an output a line at a time finds what reading its whole text
//! finds.
use super::*;
use crate::book::fingerprint::Fingerprint;

/// [`read_output`] reads the file at its path a line at a time; it finds
/// what [`scan_output`] finds in the same bytes (their valid UTF-8, for a
/// character cut at the end), with the file's fingerprint as its source.
#[test]
fn an_output_read_a_line_at_a_time_holds_what_its_text_holds() {
    let ok = |path: &str, text: &str| record_line(Path::new(path), 0, Ok(&result(text)), None).unwrap();
    let failed = r#"{"path":"b.png","page":1,"error":"boom"}"#;
    let records = format!(
        "{}\n{}\n{failed}\n{}\r\n",
        ok("a.png", "a"),
        ok("b.png", "b"),
        ok("c.png", "c")
    );
    let cut_char = {
        let line = ok("d.png", "caf\u{e9}");
        let mut bytes = records.clone().into_bytes();
        bytes.extend_from_slice(&line.as_bytes()[..line.find('\u{e9}').unwrap() + 1]);
        bytes
    };
    let cases: Vec<Vec<u8>> = vec![
        Vec::new(),
        records.clone().into_bytes(),
        format!("\u{feff}{records}").into_bytes(),
        "\u{feff}".into(),
        format!("{records}{}", ok("e.png", "e")).into_bytes(),
        format!("{records}{{\"path\":\"f.png\",\"page\":2,\"te").into_bytes(),
        format!("{records}\0\0\0\0").into_bytes(),
        format!("\0\0{}\n\0\0\n{records}", ok("g.png", "g")).into_bytes(),
        format!("{records}\n\n").into_bytes(),
        cut_char,
        {
            let mut bytes = records.clone().into_bytes();
            bytes.push(0xe2);
            bytes
        },
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("book.jsonl");
    for bytes in cases {
        std::fs::write(&path, &bytes).unwrap();
        let read = read_output(&path).unwrap();
        let valid = match std::str::from_utf8(&bytes) {
            Ok(text) => text,
            Err(error) => std::str::from_utf8(&bytes[..error.valid_up_to()]).unwrap(),
        };
        let mut scanned = scan_output(valid);
        assert_eq!(read.source, Source::File(Fingerprint::of(&bytes)));
        scanned.source = read.source.clone();
        assert_eq!(read, scanned, "{:?}", String::from_utf8_lossy(&bytes));
    }
    // A line that is not UTF-8 before the end is refused, as is one that is
    // not a record.
    std::fs::write(&path, [records.as_bytes(), b"\xff\n"].concat()).unwrap();
    let error = format!("{:#}", read_output(&path).unwrap_err());
    assert!(error.contains("is not a UTF-8 JSON-lines file"), "{error}");
    std::fs::write(&path, format!("{records}notes\n")).unwrap();
    let error = format!("{:#}", read_output(&path).unwrap_err());
    assert!(error.contains("its line 5 is not a record"), "{error}");
    // A file that does not exist yet holds nothing.
    let missing = read_output(&dir.path().join("missing.jsonl")).unwrap();
    assert_eq!(
        missing,
        Existing {
            source: Source::Missing,
            ..Existing::default()
        }
    );
}

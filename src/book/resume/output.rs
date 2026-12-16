//! Reading the output file that `--resume` continues, and opening it for
//! appending after repairing what a crash left in it.
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use super::Existing;

/// Read an output file's text: every successful record (a line with `path`
/// and `text` and no `error`), and how to append after it. JSON escapes NUL,
/// so a line holding a raw NUL byte is damage, what a power loss leaves in
/// place of data that was never written: a record after leading NULs counts,
/// and any other such line is skipped, so the pages of the records it
/// replaced run again; a file with damaged lines and no record is not an
/// output. A last line without its newline that is not valid JSON but could
/// be the start of a record (`starts_like_a_record`, NULs around it
/// aside) was cut short by a crash and is dropped; any other last line
/// without its newline is kept and gets one, or is not a record. A byte
/// order mark (an editor's) is kept and skipped.
pub fn scan_output(text: &str) -> Existing {
    let mut existing = Existing::default();
    let bom = if text.starts_with('\u{feff}') {
        '\u{feff}'.len_utf8()
    } else {
        0
    };
    let mut start = bom;
    let (mut records, mut damaged) = (0, None);
    for (number, piece) in (1..).zip(text[bom..].split_inclusive('\n')) {
        let line = piece.trim_end_matches(['\n', '\r']);
        let nul = line.contains('\0');
        let record = match serde_json::from_str::<Value>(line.trim_start_matches('\0')) {
            Ok(Value::Object(record)) if existing.add(&record) => {
                records += 1;
                true
            }
            Err(_) if !piece.ends_with('\n') && starts_like_a_record(line.trim_matches('\0')) => {
                existing.cut = piece.len();
                break;
            }
            _ if nul => {
                damaged = damaged.or(Some(number));
                true
            }
            _ => line.trim().is_empty(),
        };
        if !record {
            existing.foreign = existing.foreign.or(Some(number));
        }
        start += piece.len();
    }
    if records == 0
        && let Some(line) = damaged
    {
        existing.foreign = Some(existing.foreign.map_or(line, |foreign| foreign.min(line)));
    }
    existing.keep = start;
    existing.unterminated = start > bom && !text[..start].ends_with('\n');
    existing
}

/// Whether `text` could be the start of a line that [`super::record_line`]
/// writes: it opens with `{"path":` (or is a start of that), holds none of
/// the control characters JSON escapes (below U+0020), and fails to parse
/// only for want of more input (also once a digit is added, for a number
/// cut after its `.`, `e` or `-`). Only such a last line is taken for a
/// record cut short, so that another file given as `--records` (one holding
/// NaN, a trailing comma, two objects) is refused, not truncated.
fn starts_like_a_record(text: &str) -> bool {
    const START: &str = "{\"path\":";
    let cut = |text: &str| matches!(serde_json::from_str::<Value>(text), Err(error) if error.is_eof());
    (text.starts_with(START) || START.starts_with(text))
        && !text.contains(|c: char| c < ' ')
        && (cut(text) || cut(&format!("{text}0")))
}

/// Open `path` for appending records, creating it, after reading what it
/// holds ([`scan_output`]): a record cut short by a crash is removed and a
/// last line without its newline gets one, so new records start on a line
/// of their own. A crash can cut a record inside a multi-byte character; any
/// other invalid UTF-8 is an error. Only a regular file is read: anything
/// else (`/dev/stdout`, a pipe) is written to as it is, holding nothing, and
/// a directory is refused by its type, not by a failed open (which reads
/// differently on Windows).
pub fn open_output(path: &Path) -> Result<(File, Existing)> {
    let existing = read_output(path)?;
    let file = open_output_checked(path, &existing, |_| Ok(()))?;
    Ok((file, existing))
}

/// Open `path` for appending records, as [`open_output`] does, but from the
/// `existing` that [`read_output`] returned for it earlier, so that a run
/// parses the file once and its count of what is left and the repair agree.
/// `check` validates the remaining inputs against `existing` before the file
/// is created or repaired. A repair of a cut last record fails when the file
/// is no longer the length that was read, which would otherwise remove what
/// another process appended since.
pub fn open_output_checked(
    path: &Path,
    existing: &Existing,
    check: impl FnOnce(&Existing) -> Result<()>,
) -> Result<File> {
    ensure!(!path.is_dir(), "the records file {} is a directory", path.display());
    check(existing)?;
    if !is_file_or_missing(path) {
        return OpenOptions::new()
            .append(true)
            .open(path)
            .with_context(|| format!("opening the records file {}", path.display()));
    }
    if existing.keep < existing.len {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .with_context(|| format!("removing the cut last record of {}", path.display()))?;
        let now = file
            .metadata()
            .with_context(|| format!("removing the cut last record of {}", path.display()))?
            .len();
        ensure!(
            now == existing.len as u64,
            "{} changed while the run was starting; run it again",
            path.display()
        );
        file.set_len(existing.keep as u64)
            .with_context(|| format!("removing the cut last record of {}", path.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening the records file {}", path.display()))?;
    if existing.unterminated {
        file.write_all(b"\n")?;
    }
    Ok(file)
}

/// What the output at `path` holds ([`scan_output`]), read without changing
/// it: nothing when it does not exist yet or is not a regular file.
/// `run --resume` reads it before the model loads to check only the inputs
/// that still need a record, and opens the file from the result
/// ([`open_output_checked`]).
pub fn read_output(path: &Path) -> Result<Existing> {
    if !is_file_or_missing(path) {
        return Ok(Existing::default());
    }
    read_existing(path)
}

/// What the output at `path` holds (none when it does not exist yet), with
/// its length. A crash can cut a record inside a multi-byte character;
/// any other invalid UTF-8 is an error, and so is a line that is not a
/// record: such a file (an input list, notes, an image) is not an output.
fn read_existing(path: &Path) -> Result<Existing> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error).with_context(|| format!("reading the records file {}", path.display())),
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(text) => text,
        // A cut character at the very end: the valid part ends inside the last line.
        Err(error) if error.error_len().is_none() => std::str::from_utf8(&bytes[..error.valid_up_to()])?,
        Err(_) => bail!("{} is not a UTF-8 JSON-lines file", path.display()),
    };
    let mut existing = scan_output(text);
    existing.len = bytes.len();
    if let Some(line) = existing.foreign {
        bail!(
            "{}: its line {line} is not a record (a JSON object with a \"path\"), so records are not appended to it",
            path.display()
        );
    }
    Ok(existing)
}

/// Whether `path` is a regular file or does not exist yet (the output
/// `--resume` can read).
pub fn is_file_or_missing(path: &Path) -> bool {
    match std::fs::metadata(path) {
        Ok(metadata) => metadata.is_file(),
        Err(_) => true,
    }
}

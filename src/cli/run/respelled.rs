//! The inputs of a resumed run that a record names under another spelling.
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use crate::{
    book::Pages,
    cli::sink::{self, Identity},
};

/// The warning of a resumed run some of whose `inputs` have no successful
/// record in `records` as written but are, by file identity, the file of
/// one (`done`): `--resume` compares paths as written, so `./a.png` runs
/// again beside the record of `a.png`. It names each such input with the
/// path its record gives. The skip decision itself stays by path: it must
/// not depend on the files' state when the run resumes, which a recorded
/// input that no longer exists, or that was replaced, would change.
pub(super) fn respelled_inputs<T>(records: &Path, done: &Pages<T>, inputs: &[PathBuf]) -> Option<String> {
    let unrecorded: Vec<&PathBuf> = inputs
        .iter()
        .filter(|input| !done.contains(input.to_string_lossy().as_ref()))
        .collect();
    if unrecorded.is_empty() || done.is_empty() {
        return None;
    }
    let mut recorded: HashMap<Identity, &str> = HashMap::new();
    for path in done {
        recorded
            .entry(sink::identity(Path::new(path)))
            .and_modify(|first| *first = (*first).min(path))
            .or_insert(path);
    }
    let named: Vec<String> = unrecorded
        .into_iter()
        .filter_map(|input| {
            let path = recorded.get(&sink::identity(input))?;
            Some(format!("{} (recorded as {path})", input.display()))
        })
        .collect();
    let (count, these) = match named.len() {
        0 => return None,
        1 => ("1 input has".to_owned(), "it runs"),
        count => (format!("{count} inputs have"), "they run"),
    };
    Some(format!(
        "{count} no record in {} as written but {} a recorded file under another name: {}; --resume compares paths \
         as written, so {these} again",
        records.display(),
        if named.len() == 1 { "is" } else { "are" },
        named.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_input_recorded_under_another_spelling_is_named() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.png", "b.png", "c.png"] {
            std::fs::write(dir.path().join(name), b"").unwrap();
        }
        let path = |name: &str| dir.path().join(name);
        let text = |name: &str| path(name).to_string_lossy().into_owned();
        let done: Pages = [text("a.png"), text("c.png")].into_iter().collect();
        let records = Path::new("book.jsonl");
        let respelled = path(".").join("a.png");
        let warning = respelled_inputs(records, &done, &[respelled.clone(), path("b.png"), path("c.png")]).unwrap();
        assert_eq!(
            warning,
            format!(
                "1 input has no record in book.jsonl as written but is a recorded file under another name: {} \
                 (recorded as {}); --resume compares paths as written, so it runs again",
                respelled.display(),
                text("a.png")
            )
        );
        // Inputs recorded as written, or with no record under any name.
        assert_eq!(respelled_inputs(records, &done, &[path("a.png"), path("b.png")]), None);
        assert_eq!(respelled_inputs(records, &Pages::<()>::default(), &[respelled]), None);
    }
}

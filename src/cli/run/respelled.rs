//! The inputs of a resumed run that a record, or a held result, names
//! under another spelling.
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use crate::{
    book::{Held, Pages},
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
    let unrecorded = inputs
        .iter()
        .filter(|input| !done.contains(input.to_string_lossy().as_ref()));
    let named = respelled(done, unrecorded, "recorded");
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

/// The warning of a resumed run some of whose `inputs` need a page (no
/// successful record in `done`) and have no result in the held file
/// `held` as written, but are, by file identity, the file of a held
/// result: a held result is taken over by its path as written, as a record
/// is ([`respelled_inputs`]), so `./a.png` runs again beside the held
/// result of `a.png`, and the held file stays until a run gives the input
/// as the held result spells it.
pub(super) fn respelled_held<T>(held: &Held, done: &Pages<T>, inputs: &[PathBuf]) -> Option<String> {
    let needed = inputs.iter().filter(|input| {
        let path = input.to_string_lossy();
        !done.contains(path.as_ref()) && !held.contains(input)
    });
    let named = respelled(held.paths(), needed, "held");
    let (count, these, spell) = match named.len() {
        0 => return None,
        1 => ("1 input has".to_owned(), "it runs", "give the input"),
        count => (format!("{count} inputs have"), "they run", "give each input"),
    };
    Some(format!(
        "{count} no held result in {} as written but {} the file of one under another name: {}; --resume takes a \
         held result over only under the path it was held as, so {these} again; {spell} as the held result spells it",
        held.path().display(),
        if named.len() == 1 { "is" } else { "are" },
        named.join(", ")
    ))
}

/// Each of `inputs` that is, by file identity, the file of one of `named`
/// (paths as written), as `<input> (<how> as <path>)`, with the least such
/// path where several name one file.
fn respelled<'a>(
    named: impl IntoIterator<Item = &'a String>,
    inputs: impl Iterator<Item = &'a PathBuf>,
    how: &str,
) -> Vec<String> {
    let inputs: Vec<&PathBuf> = inputs.collect();
    if inputs.is_empty() {
        return Vec::new();
    }
    let mut by_file: HashMap<Identity, &str> = HashMap::new();
    for path in named {
        by_file
            .entry(sink::identity(Path::new(path)))
            .and_modify(|first| *first = (*first).min(path))
            .or_insert(path);
    }
    inputs
        .into_iter()
        .filter_map(|input| {
            let path = by_file.get(&sink::identity(input))?;
            Some(format!("{} ({how} as {path})", input.display()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GenerationOptions, book::test_result};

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

    #[test]
    fn an_input_held_under_another_spelling_is_named() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["a.png", "b.png"] {
            std::fs::write(dir.path().join(name), b"").unwrap();
        }
        let path = |name: &str| dir.path().join(name);
        let records = path("book.jsonl");
        let options = GenerationOptions::default();
        Held::open(&records).hold(&path("a.png"), 0, &test_result("a"), Some(&options));
        let held = Held::open(&records);
        let respelled = path(".").join("a.png");
        let none = Pages::<()>::default();
        let warning = respelled_held(&held, &none, &[respelled.clone(), path("b.png")]).unwrap();
        assert_eq!(
            warning,
            format!(
                "1 input has no held result in {} as written but is the file of one under another name: {} \
                 (held as {}); --resume takes a held result over only under the path it was held as, so it runs \
                 again; give the input as the held result spells it",
                held.path().display(),
                respelled.display(),
                path("a.png").display()
            )
        );
        // Held as written, or done already: nothing to say.
        assert_eq!(respelled_held(&held, &none, &[path("a.png")]), None);
        let done: Pages = [respelled.to_string_lossy().into_owned()].into_iter().collect();
        assert_eq!(respelled_held(&held, &done, &[respelled]), None);
    }
}

//! The pages a `run --escalate` holds back, saved beside its output.
//!
//! Records reach the output in input order, and a page queued for escalation
//! has no final record until the escalation pass ends. Every page that
//! finishes behind it waits in memory until then, so a run killed in between
//! would lose them all. Each such page (the queued one included, as its first
//! attempt) is therefore appended to `<output>.held` as it finishes, in the
//! output's own record format. A resumed run takes those results over instead
//! of reading their pages again; a run that writes every held page removes
//! the file.

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use serde_json::{Map, Value};

use super::{Run, append, record_line, resume::record_run};
use crate::{GenerationOptions, OcrResult};

/// The held file of the output at `output`: `<output>.held`, beside it.
pub fn held_path(output: &Path) -> PathBuf {
    let mut name = output.as_os_str().to_owned();
    name.push(".held");
    PathBuf::from(name)
}

/// The held file of one output: what an earlier run left in it, and where
/// this run saves the pages it holds back.
pub struct Held {
    path: PathBuf,
    /// Open for appending once this run holds its first page.
    file: Option<File>,
    /// What the file held ends without a newline (a record cut by a crash):
    /// the first record appended starts on a line of its own.
    unterminated: bool,
    /// The file could not be read or written: nothing more is saved.
    failed: bool,
    /// The last complete record for each input path.
    found: HashMap<String, Map<String, Value>>,
}

/// The held results a resumed run takes over ([`Held::take`]).
#[derive(Debug, Default)]
pub struct Taken {
    /// The first attempt of each page, by input path.
    pub results: HashMap<String, OcrResult>,
    /// Held records of pages this run still needs that it cannot use: they
    /// ran otherwise than this run, or do not read as a result. Their pages
    /// run again.
    pub unused: usize,
}

impl Held {
    /// The held file beside `output`, read without creating or changing it.
    /// A file that cannot be read is a warning: the run goes on without it.
    pub fn open(output: &Path) -> Self {
        let path = held_path(output);
        let mut held = Self {
            path,
            file: None,
            unterminated: false,
            failed: false,
            found: HashMap::new(),
        };
        if std::fs::symlink_metadata(&held.path).is_ok_and(|m| !m.file_type().is_file()) {
            held.failed = true;
            crate::note!(
                "warning: {} is not a regular held file; leaving it alone",
                held.path.display()
            );
            return held;
        }
        match std::fs::read(&held.path) {
            Ok(bytes) => {
                held.unterminated = bytes.last().is_some_and(|&byte| byte != b'\n');
                // A record cut short by a crash, inside a character or not,
                // is a line that does not parse: it is skipped.
                held.found = String::from_utf8_lossy(&bytes)
                    .lines()
                    .filter_map(|line| match serde_json::from_str::<Value>(line) {
                        Ok(Value::Object(record)) => {
                            let path = record.get("path")?.as_str()?.to_owned();
                            Some((path, record))
                        }
                        _ => None,
                    })
                    .collect();
                // Held files use the output record format. Identify them by a complete OCR
                // record before appending to or removing an existing file.
                if !held.found.iter().any(|(_, rec)| {
                    rec.get("page").is_some_and(Value::is_u64)
                        && serde_json::from_value::<OcrResult>(Value::Object(rec.clone())).is_ok()
                }) {
                    held.found.clear();
                    held.failed = true;
                    crate::note!(
                        "warning: {} has no recognizable held records; leaving it alone",
                        held.path.display()
                    );
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                held.failed = true;
                crate::note!(
                    "warning: {}: {error}; pages held for escalation are not saved for --resume",
                    held.path.display()
                );
            }
        }
        held
    }

    /// Whether an earlier run left a record for this input to match against the resolved plan.
    pub fn contains(&self, input: &Path) -> bool {
        input.to_str().is_some_and(|path| self.found.contains_key(path))
    }

    /// Where the held pages are saved.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the pages this run holds are being saved.
    pub fn saving(&self) -> bool {
        !self.failed
    }

    /// The results an earlier run left for the pages this run `needs` (by
    /// input path) and could have produced itself: first attempts that ran
    /// as `this` run does ([`Run`], as `--resume` compares the output's
    /// records). The last record of a page counts.
    pub fn take(&self, this: &Run, needs: impl Fn(&str) -> bool) -> Taken {
        let mut taken = Taken::default();
        for (path, record) in &self.found {
            if !needs(path) {
                continue;
            }
            let result = (record.contains_key("text")
                && !record.contains_key("error")
                && !record.contains_key("escalated_from")
                && record_run(record).is_some_and(|run| run.matches(this)))
            .then(|| serde_json::from_value::<OcrResult>(Value::Object(record.clone())).ok())
            .flatten();
            match result {
                Some(result) => {
                    taken.results.insert(path.clone(), result);
                }
                None => {
                    taken.unused += 1;
                }
            }
        }
        taken
    }

    /// Save the first attempt of a page that cannot be written yet. A
    /// failure is a warning, once: the run goes on, and its held pages are
    /// lost only if it is then killed, as before.
    pub fn hold(&mut self, path: &Path, page: usize, result: &OcrResult, options: Option<&GenerationOptions>) {
        if self.failed {
            return;
        }
        if let Err(error) = self.try_hold(path, page, result, options) {
            self.failed = true;
            crate::note!(
                "warning: {}: {error:#}; pages held for escalation are no longer saved for --resume",
                self.path.display()
            );
        }
    }

    fn try_hold(
        &mut self,
        path: &Path,
        page: usize,
        result: &OcrResult,
        options: Option<&GenerationOptions>,
    ) -> Result<()> {
        let line = record_line(path, page, Ok(result), options)?;
        let file = match &mut self.file {
            Some(file) => file,
            None => {
                let mut file = OpenOptions::new()
                    .create_new(self.found.is_empty())
                    .append(true)
                    .open(&self.path)
                    .context("opening the held pages")?;
                if self.unterminated {
                    file.write_all(b"\n")?;
                }
                self.file.insert(file)
            }
        };
        append(file, &line)
    }

    /// Every page this run held has its record in the output: remove the
    /// file, unless an earlier run left in it a page that is not `settled`
    /// (one the output has no record of and this run did not read), which a
    /// later `--resume` can still take over.
    pub fn finish(self, settled: impl Fn(&str) -> bool) {
        if self.failed
            || (self.file.is_none() && self.found.is_empty())
            || !self.found.iter().all(|(path, _)| settled(path))
        {
            return;
        }
        drop(self.file);
        match std::fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => crate::note!("warning: {}: could not be removed: {error}", self.path.display()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Mode,
        book::{test_result, this_run},
    };

    /// `test_result`'s run: near-exact with default options and no plan.
    fn run_of(options: &GenerationOptions) -> Run {
        this_run(Some(Mode::NearExact), "w16-body-kv-q16", None, options, None, true)
    }

    #[test]
    fn held_pages_are_saved_taken_over_and_removed() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("book.jsonl");
        assert_eq!(held_path(&output), dir.path().join("book.jsonl.held"));
        let options = GenerationOptions::default();
        let this = run_of(&options);

        // Nothing held: no file is created, and finishing leaves none.
        let held = Held::open(&output);
        assert!(held.saving() && held.take(&this, |_| true).results.is_empty());
        held.finish(|_| true);
        assert!(!held_path(&output).exists());

        // Held pages are appended as they finish and survive the run.
        let mut held = Held::open(&output);
        held.hold(Path::new("p1.png"), 1, &test_result("one"), Some(&options));
        held.hold(Path::new("p2.png"), 2, &test_result("two"), Some(&options));
        drop(held);
        let text = std::fs::read_to_string(held_path(&output)).unwrap();
        assert_eq!(text.lines().count(), 2);
        assert!(text.ends_with('\n') && text.contains("\"path\":\"p1.png\""));

        // A resumed run takes over the pages it still needs, whole.
        let held = Held::open(&output);
        let taken = held.take(&this, |path| path != "p1.png");
        assert_eq!(taken.unused, 0);
        assert_eq!(taken.results.keys().collect::<Vec<_>>(), ["p2.png"]);
        let two = &taken.results["p2.png"];
        assert_eq!((two.text.as_str(), two.token_ids.as_slice()), ("two", &[5, 11][..]));

        // A run with other options cannot use them: their pages run again.
        let other = GenerationOptions {
            max_new_tokens: 64,
            ..GenerationOptions::default()
        };
        let taken = held.take(&run_of(&other), |_| true);
        assert!(taken.results.is_empty());
        assert_eq!(taken.unused, 2);

        // The file stays while it holds a page nothing has settled, and goes
        // once every page in it has its record.
        held.finish(|path| path == "p1.png");
        assert!(held_path(&output).exists());
        Held::open(&output).finish(|_| true);
        assert!(!held_path(&output).exists());
    }

    #[test]
    fn an_unrecognized_neighbor_is_never_appended_or_removed() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("book.jsonl");
        let path = held_path(&output);
        for bytes in ["", "private notes", r#"{"path":"p1.png","page":0}"#] {
            std::fs::write(&path, bytes).unwrap();
            let mut held = Held::open(&output);
            held.hold(Path::new("p1.png"), 0, &test_result("one"), None);
            held.finish(|_| true);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), bytes);
        }
        std::fs::remove_file(&path).unwrap();
        let mut held = Held::open(&output);
        std::fs::write(&path, "created meanwhile").unwrap();
        held.hold(Path::new("p1.png"), 0, &test_result("one"), None);
        held.finish(|_| true);
        assert_eq!(std::fs::read_to_string(path).unwrap(), "created meanwhile");
    }

    #[test]
    fn a_held_file_cut_by_a_crash_keeps_its_whole_records() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("book.jsonl");
        let options = GenerationOptions::default();
        let this = run_of(&options);
        let line = |path: &str, text: &str| record_line(Path::new(path), 0, Ok(&test_result(text)), Some(&options));
        let escalated = {
            let mut record: Map<String, Value> = serde_json::from_str(&line("p4.png", "four").unwrap()).unwrap();
            record.insert("escalated_from".to_owned(), serde_json::json!({"mode": "fast"}));
            Value::Object(record).to_string()
        };
        // An older record of p1, a newer one, a failed page, a final record
        // (not a first attempt), a line that is not a record, and a record
        // cut inside a multi-byte character.
        let mut bytes = format!(
            "{}\n{}\n{}\n{escalated}\nnot json\n",
            line("p1.png", "old").unwrap(),
            line("p1.png", "new").unwrap(),
            r#"{"path":"p3.png","page":3,"error":"boom"}"#,
        )
        .into_bytes();
        let cut = line("p2.png", "caf\u{e9}").unwrap();
        bytes.extend_from_slice(&cut.as_bytes()[..cut.find('\u{e9}').unwrap() + 1]);
        std::fs::write(held_path(&output), &bytes).unwrap();

        let mut held = Held::open(&output);
        let taken = held.take(&this, |_| true);
        assert_eq!(taken.results.len(), 1);
        assert_eq!(taken.results["p1.png"].text, "new");
        // The failed page and the final record are not first attempts.
        assert_eq!(taken.unused, 2);

        // A page held after the cut record starts on its own line.
        held.hold(Path::new("p5.png"), 5, &test_result("five"), Some(&options));
        drop(held);
        let taken = Held::open(&output).take(&this, |_| true);
        assert_eq!(taken.results.len(), 2);
        assert_eq!(taken.results["p5.png"].text, "five");
    }
}

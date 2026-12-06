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
    io::{BufRead, BufReader, Read, Seek, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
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
    /// The first line identifies the format and the sibling output this file belongs to.
    header: String,
    /// Whether the selected file already contained our header at startup.
    owned: bool,
    /// Unmarked records from older releases may be read, but never modified.
    legacy: HashMap<String, Map<String, Value>>,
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
        let primary = held_path(output);
        let mut alternate = primary.as_os_str().to_owned();
        alternate.push(".v1");
        let alternate = PathBuf::from(alternate);
        let header = serde_json::json!({
            "falcon_ocr_held_v1": output.file_name().map(|s| s.as_encoded_bytes())
        })
        .to_string();
        let mut held = Self {
            path: primary,
            header,
            owned: false,
            legacy: HashMap::new(),
            file: None,
            unterminated: false,
            failed: false,
            found: HashMap::new(),
        };
        match held.read_file(true) {
            Ok(true) if held.owned => return held,
            Ok(false) if std::fs::symlink_metadata(&alternate).is_err() => return held,
            Ok(_) => {}
            Err(error) => crate::note!("warning: {}: {error:#}", held.path.display()),
        }
        // A legacy sidecar and a separately named OCR output have the same
        // bytes. Save new attempts separately while keeping compatible old
        // records available for resume. Check the alternate on later runs too.
        held.path = alternate;
        match held.read_file(false) {
            Ok(true) if !held.owned => {
                held.failed = true;
                crate::note!(
                    "warning: {} is occupied; new held pages cannot be saved",
                    held.path.display()
                );
            }
            Ok(_) => {}
            Err(error) => {
                held.failed = true;
                crate::note!("warning: {}: {error:#}", held.path.display());
            }
        }
        held
    }

    /// Load complete lines and return whether the file exists. Only the header establishes ownership.
    fn read_file(&mut self, allow_legacy: bool) -> Result<bool> {
        let metadata = match std::fs::symlink_metadata(&self.path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            other => other?,
        };
        ensure!(metadata.is_file(), "not a regular held file");
        let bytes = std::fs::read(&self.path)?;
        let text = String::from_utf8_lossy(&bytes);
        let mut lines = text.lines();
        self.owned = lines.clone().next() == Some(self.header.as_str());
        if self.owned {
            lines.next();
            self.unterminated = !bytes.ends_with(b"\n");
        } else if !allow_legacy
            || lines.clone().next().is_some_and(|line| {
                serde_json::from_str::<Value>(line).is_ok_and(|v| v.get("falcon_ocr_held_v1").is_some())
            })
        {
            return Ok(true);
        }
        let records = if self.owned { &mut self.found } else { &mut self.legacy };
        for line in lines {
            if let Ok(Value::Object(rec)) = serde_json::from_str(line)
                && let Some(path) = rec.get("path").and_then(Value::as_str)
            {
                records.insert(path.to_owned(), rec);
            }
        }
        Ok(true)
    }

    /// Verify the actual opened file before changing an existing sidecar.
    fn has_header(mut file: &File, header: &str) -> Result<bool> {
        file.rewind()?;
        let mut line = String::new();
        BufReader::new(file)
            .take((header.len() + 2) as u64)
            .read_line(&mut line)?;
        Ok(line.trim_end_matches(['\r', '\n']) == header)
    }

    /// Whether an earlier run left a record for this input to match against the resolved plan.
    pub fn contains(&self, input: &Path) -> bool {
        input
            .to_str()
            .is_some_and(|path| self.found.contains_key(path) || self.legacy.contains_key(path))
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
        for (path, record) in self
            .found
            .iter()
            .chain(self.legacy.iter().filter(|(p, _)| !self.found.contains_key(*p)))
        {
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
                    .create_new(!self.owned)
                    .read(true)
                    .append(true)
                    .open(&self.path)
                    .context("opening the held pages")?;
                if !self.owned {
                    append(&mut file, &self.header)?;
                    self.owned = true;
                } else {
                    ensure!(Self::has_header(&file, &self.header)?, "held file was replaced");
                    if self.unterminated {
                        file.write_all(b"\n")?;
                    }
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
        if self.failed || !self.owned || !self.found.iter().all(|(path, _)| settled(path)) {
            return;
        }
        drop(self.file);
        if !std::fs::symlink_metadata(&self.path).is_ok_and(|m| m.is_file())
            || !File::open(&self.path).is_ok_and(|file| Self::has_header(&file, &self.header).unwrap_or(false))
        {
            return;
        }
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
        assert_eq!(text.lines().count(), 3);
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
    fn unmarked_ocr_outputs_are_read_only_and_new_recovery_survives_beside_them() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("book.jsonl");
        let primary = held_path(&output);
        let options = GenerationOptions::default();
        let original = record_line(Path::new("old.png"), 0, Ok(&test_result("old")), Some(&options)).unwrap();
        std::fs::write(&primary, &original).unwrap();
        let mut held = Held::open(&output);
        let alternate = held.path().to_owned();
        assert_ne!(alternate, primary);
        held.hold(Path::new("new.png"), 1, &test_result("new"), Some(&options));
        drop(held);
        let held = Held::open(&output);
        let taken = held.take(&run_of(&options), |_| true);
        assert_eq!(taken.results.len(), 2);
        held.finish(|path| path == "new.png");
        assert!(!alternate.exists());
        assert_eq!(std::fs::read_to_string(&primary).unwrap(), original);

        // A file replaced after preflight must survive cleanup as well.
        std::fs::remove_file(&primary).unwrap();
        let mut held = Held::open(&output);
        held.hold(Path::new("new.png"), 1, &test_result("new"), Some(&options));
        drop(held);
        let held = Held::open(&output);
        std::fs::write(&primary, &original).unwrap();
        held.finish(|_| true);
        assert_eq!(std::fs::read_to_string(primary).unwrap(), original);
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
        let header = Held::open(&output).header;
        let mut bytes = format!(
            "{header}\n{}\n{}\n{}\n{escalated}\nnot json\n",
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

        // A read/append handle may start at EOF on some platforms.
        let mut file = File::open(held.path()).unwrap();
        file.seek(std::io::SeekFrom::End(0)).unwrap();
        assert!(Held::has_header(&file, &header).unwrap());
        drop(file);

        // A page held after the cut record starts on its own line.
        held.hold(Path::new("p5.png"), 5, &test_result("five"), Some(&options));
        drop(held);
        let taken = Held::open(&output).take(&this, |_| true);
        assert_eq!(taken.results.len(), 2);
        assert_eq!(taken.results["p5.png"].text, "five");
    }
}

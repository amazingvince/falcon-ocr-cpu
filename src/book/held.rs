//! The pages a run holds back, saved beside its output.
//!
//! Records reach the output in input order, so a page that finishes before
//! an earlier one (in a batch, the page pipeline, or behind a page queued
//! for escalation, which has no final record until the escalation pass
//! ends) waits in memory until that one is written, and a run killed in
//! between would lose them all. Each such page (a queued one included, as
//! its first attempt) is therefore appended to `<output>.held` as it
//! finishes, in the output's own record format. A resumed run takes those results over instead
//! of reading their pages again; a run after which the last record of every
//! held page is a successful one removes the file.

use std::{
    collections::{HashMap, HashSet},
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};

use super::{
    Run, append,
    fingerprint::Fingerprint,
    record_line,
    resume::{is_success, record_run},
};
use crate::{GenerationOptions, OcrResult};

/// The held file of the output at `output`: `<output>.held`, beside it.
pub fn held_path(output: &Path) -> PathBuf {
    // By the name given, not the file it names: a run resumed through a
    // link and then through its target misses the held file, and its pages
    // run again, which costs time but no result. Resolving the link would
    // move every held file and miss the ones that exist beside links now.
    let mut name = output.as_os_str().to_owned();
    name.push(".held");
    PathBuf::from(name)
}

/// The two files the held pages of the output at `output` can be saved in:
/// [`held_path`], or, when another file occupies that name, the same name
/// with `.v1` after it ([`Held::open`] chooses).
pub fn held_candidates(output: &Path) -> [PathBuf; 2] {
    let primary = held_path(output);
    let mut alternate = primary.as_os_str().to_owned();
    alternate.push(".v1");
    [primary, PathBuf::from(alternate)]
}

/// The held file of one output: what an earlier run left in it, and where
/// this run saves the pages it holds back.
pub struct Held {
    path: PathBuf,
    /// The first line identifies the format and the sibling output this file belongs to.
    header: String,
    /// Whether the selected file already contained our header at startup.
    owned: bool,
    /// Open once for appending when the run holds its first page. Subsequent
    /// writes extend the digest without rereading the file.
    file: Option<File>,
    /// The bytes the owned file holds as far as this run knows: what it
    /// read, then what it appended. The file is written to and removed only
    /// while it still holds exactly them.
    bytes: Fingerprint,
    /// What the file held ends without a newline (a record cut by a crash):
    /// the first record appended starts on a line of its own.
    unterminated: bool,
    /// The file could not be read or written: nothing more is saved.
    failed: bool,
    /// Each input path an earlier run left a complete record of, with what
    /// its last record leaves for this run to take over: a first attempt,
    /// kept only for the pages the run asked for ([`Held::open_keeping`])
    /// and until it is taken ([`Held::take`]). Nothing parsed is kept
    /// otherwise, so the memory follows the pages this run can still take
    /// over, not the size of the file. The path of every page stays: the
    /// file goes only once each of them is settled ([`Held::finish`]), and
    /// a resumed run asks which inputs are held ([`Held::contains`]). An
    /// attempt is boxed: inline, its result and run would size every entry
    /// of the map, kept or not.
    found: HashMap<String, Option<Box<Attempt>>>,
    /// The pages this run took over from the file ([`Held::take`]), which
    /// the file still holds for a later run: by input path.
    taken: HashSet<String>,
    /// Pages appended during this run, by input index.
    saved: HashMap<usize, String>,
}

/// A held first attempt that a resumed run can take over: how it ran,
/// which the run compares with its own, and its result.
struct Attempt {
    run: Run,
    result: OcrResult,
}

impl Attempt {
    /// The first attempt `record` holds: a successful record that is no
    /// escalated page's final one and reads as a result; `None` otherwise.
    fn of(record: Map<String, Value>) -> Option<Self> {
        if !is_success(&record) || record.contains_key("escalated_from") {
            return None;
        }
        let run = record_run(&record)?;
        let result = serde_json::from_value(Value::Object(record)).ok()?;
        Some(Self { run, result })
    }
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
    /// The held file beside `output`, read without creating or changing it,
    /// keeping the first attempt of every page in it for [`Held::take`].
    /// A file that cannot be read is a warning: the run goes on without it.
    pub fn open(output: &Path) -> Self {
        Self::open_keeping(output, |_| true)
    }

    /// [`Held::open`], keeping the first attempts of the pages (input
    /// paths) that `keep` accepts only, the ones a resumed run may take
    /// over: of every other page only its path is kept.
    pub fn open_keeping(output: &Path, keep: impl Fn(&str) -> bool) -> Self {
        let [primary, alternate] = held_candidates(output);
        let header = serde_json::json!({
            "falcon_ocr_held_v1": output.file_name().map(|s| s.as_encoded_bytes())
        })
        .to_string();
        let mut held = Self {
            path: primary,
            header,
            owned: false,
            file: None,
            bytes: Fingerprint::default(),
            unterminated: false,
            failed: false,
            found: HashMap::new(),
            taken: HashSet::new(),
            saved: HashMap::new(),
        };
        match held.read_file(&keep) {
            Ok(true) if held.owned => return held,
            Ok(false) if std::fs::symlink_metadata(&alternate).is_err() => return held,
            Ok(_) => {}
            Err(error) => crate::warning!("{}: {error:#}", held.path.display()),
        }
        // Save separately when another file occupies the usual name.
        // Check the alternate on later runs too.
        held.path = alternate;
        match held.read_file(&keep) {
            Ok(true) if !held.owned => {
                held.failed = true;
                crate::warning!("{} is occupied; new held pages cannot be saved", held.path.display());
            }
            Ok(_) => {}
            Err(error) => {
                held.failed = true;
                crate::warning!(
                    "{}: {error:#}; held pages are not saved for --resume",
                    held.path.display()
                );
            }
        }
        held
    }

    /// Load complete lines, a line at a time, and return whether the file
    /// exists. Only the header establishes ownership. Of each page's last
    /// record only its path is kept, and its first attempt where `keep`
    /// accepts the page ([`Held::found`]).
    fn read_file(&mut self, keep: &impl Fn(&str) -> bool) -> Result<bool> {
        let metadata = match std::fs::symlink_metadata(&self.path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            other => other?,
        };
        ensure!(metadata.is_file(), "not a regular held file");
        let mut reader = BufReader::new(File::open(&self.path)?);
        let (mut bytes, mut piece, mut first) = (Fingerprint::default(), Vec::new(), true);
        let mut terminated = true;
        loop {
            piece.clear();
            if reader.read_until(b'\n', &mut piece)? == 0 {
                break;
            }
            bytes.add(&piece);
            terminated = piece.ends_with(b"\n");
            let text = String::from_utf8_lossy(&piece);
            let line = text.strip_suffix('\n').unwrap_or(&text);
            let line = line.strip_suffix('\r').unwrap_or(line);
            if std::mem::take(&mut first) {
                self.owned = line == self.header;
                if !self.owned {
                    return Ok(true);
                }
                continue;
            }
            if let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line)
                && let Some(path) = record.get("path").and_then(Value::as_str).map(str::to_owned)
            {
                let attempt = keep(&path).then(|| Attempt::of(record).map(Box::new)).flatten();
                self.found.insert(path, attempt);
            }
        }
        if !self.owned {
            return Ok(true);
        }
        self.unterminated = !terminated;
        self.bytes = bytes;
        Ok(true)
    }

    /// Whether an earlier run left a record for this input to match against the resolved plan.
    pub fn contains(&self, input: &Path) -> bool {
        input.to_str().is_some_and(|path| self.found.contains_key(path))
    }

    /// The input paths, as written, that an earlier run left a record of.
    pub fn paths(&self) -> impl Iterator<Item = &String> {
        self.found.keys()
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
    /// records). The last record of a page counts. Each first attempt
    /// looked at is moved out, taken or dropped, so nothing of it stays in
    /// memory beyond the results the run takes over.
    pub fn take(&mut self, this: &Run, needs: impl Fn(&str) -> bool) -> Taken {
        let mut taken = Taken::default();
        for (path, attempt) in &mut self.found {
            if !needs(path) {
                continue;
            }
            match attempt.take().filter(|attempt| attempt.run.matches(this)) {
                Some(attempt) => {
                    self.taken.insert(path.clone());
                    taken.results.insert(path.clone(), attempt.result);
                }
                None => {
                    taken.unused += 1;
                }
            }
        }
        taken
    }

    /// Whether the file holds a first attempt of the page `page` (its input
    /// index) at `path` that a later `--resume` takes over: one this run
    /// appended, or one an earlier run left that this run took over and so
    /// could use. A page this run held after the file failed is not in it.
    pub fn keeps(&self, page: usize, path: &Path) -> bool {
        self.saved.contains_key(&page) || path.to_str().is_some_and(|path| self.taken.contains(path))
    }

    /// Save the first attempt of a page that cannot be written yet. A
    /// failure is a warning, once: the run goes on, and its held pages are
    /// lost only if it is then killed, as before.
    pub fn hold(&mut self, path: &Path, page: usize, result: &OcrResult, options: Option<&GenerationOptions>) {
        if self.failed || self.saved.contains_key(&page) {
            return;
        }
        if let Err(error) = self.try_hold(path, page, result, options) {
            self.failed = true;
            crate::warning!(
                "{}: {error:#}; held pages are no longer saved for --resume",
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
        if self.file.is_none() {
            let mut file = OpenOptions::new()
                .create_new(!self.owned)
                .read(true)
                .append(true)
                .open(&self.path)
                .context("opening the held pages")?;
            if !self.owned {
                append(&mut file, &self.header)?;
                self.bytes = Fingerprint::of(format!("{}\n", self.header).as_bytes());
                self.owned = true;
            } else {
                // The file this run read, not one put in its place since.
                ensure!(
                    self.bytes.matches(&mut file)?,
                    "the held file changed since the run read it"
                );
                if self.unterminated {
                    file.write_all(b"\n")?;
                    self.bytes.add(b"\n");
                }
            }
            self.file = Some(file);
        }
        if let Some(file) = &mut self.file {
            append(file, &line)?;
            self.bytes.add(format!("{line}\n").as_bytes());
        }
        self.saved.insert(page, path.to_string_lossy().into_owned());
        Ok(())
    }

    /// Every page this run held has its record in the output: remove the
    /// file, unless it holds a page that is not `settled` (one whose last
    /// record in the output, this run's included, is not a successful one:
    /// [`super::Pages`]), which a later `--resume` can still take over.
    pub fn finish(self, settled: impl Fn(&str) -> bool) {
        if self.failed || !self.owned || !self.found.keys().chain(self.saved.values()).all(|path| settled(path)) {
            return;
        }
        drop(self.file);
        // Only the file this run read and wrote: not one put in its place,
        // nor one that another run added pages to since.
        if !std::fs::symlink_metadata(&self.path).is_ok_and(|m| m.is_file())
            || !File::open(&self.path).is_ok_and(|mut file| self.bytes.matches(&mut file).unwrap_or(false))
        {
            return;
        }
        match std::fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => crate::warning!("{}: could not be removed: {error}", self.path.display()),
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
        let mut held = Held::open(&output);
        assert!(held.saving() && held.take(&this, |_| true).results.is_empty());
        held.finish(|_| true);
        assert!(!held_path(&output).exists());

        // Held pages are appended as they finish and survive the run.
        let mut held = Held::open(&output);
        held.hold(Path::new("p1.png"), 1, &test_result("one"), Some(&options));
        held.hold(Path::new("p2.png"), 2, &test_result("two"), Some(&options));
        held.hold(Path::new("p2.png"), 2, &test_result("two"), Some(&options));
        held.finish(|path| path == "p1.png");
        let text = std::fs::read_to_string(held_path(&output)).unwrap();
        assert_eq!(text.lines().count(), 3);
        assert!(text.ends_with('\n') && text.contains("\"path\":\"p1.png\""));

        // A resumed run takes over the pages it still needs, whole.
        let mut held = Held::open(&output);
        let taken = held.take(&this, |path| path != "p1.png");
        assert_eq!(taken.unused, 0);
        assert_eq!(taken.results.keys().collect::<Vec<_>>(), ["p2.png"]);
        let two = &taken.results["p2.png"];
        assert_eq!((two.text.as_str(), two.token_ids.as_slice()), ("two", &[5, 11][..]));
        // A page taken is moved out: a second take finds nothing of it.
        assert!(held.take(&this, |path| path == "p2.png").results.is_empty());

        // A run with other options cannot use them: their pages run again.
        let other = GenerationOptions {
            max_new_tokens: 64,
            ..GenerationOptions::default()
        };
        let taken = Held::open(&output).take(&run_of(&other), |_| true);
        assert!(taken.results.is_empty());
        assert_eq!(taken.unused, 2);

        // A page the run does not keep has only its path: it is held, and
        // nothing of it can be taken.
        let mut held = Held::open_keeping(&output, |path| path == "p1.png");
        assert!(held.contains(Path::new("p2.png")));
        let taken = held.take(&this, |_| true);
        assert_eq!(taken.results.keys().collect::<Vec<_>>(), ["p1.png"]);
        assert_eq!(taken.unused, 1);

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
        let mut held = Held::open(&output);
        let taken = held.take(&run_of(&options), |_| true);
        assert!(!held.contains(Path::new("old.png")));
        assert_eq!(taken.results.keys().collect::<Vec<_>>(), ["new.png"]);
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

    /// A held file is appended to and removed only while it holds what this
    /// run read and wrote: another run's page that lands in it after this
    /// run read it is kept.
    #[test]
    fn a_held_file_changed_since_it_was_read_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("book.jsonl");
        let path = held_path(&output);
        let options = GenerationOptions::default();
        let other = record_line(Path::new("other.png"), 7, Ok(&test_result("other")), Some(&options)).unwrap();
        let add_other = || {
            let text = std::fs::read_to_string(&path).unwrap();
            std::fs::write(&path, format!("{text}{other}\n")).unwrap();
        };
        let mut held = Held::open(&output);
        held.hold(Path::new("p1.png"), 1, &test_result("one"), Some(&options));
        drop(held);
        // Changed between the read and this run's first page.
        let mut held = Held::open(&output);
        add_other();
        let before = std::fs::read_to_string(&path).unwrap();
        held.hold(Path::new("p2.png"), 2, &test_result("two"), Some(&options));
        assert!(!held.saving());
        held.finish(|_| true);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
        // Changed after this run's own page.
        let mut held = Held::open(&output);
        held.hold(Path::new("p3.png"), 3, &test_result("three"), Some(&options));
        assert!(held.saving());
        add_other();
        held.finish(|_| true);
        assert!(std::fs::read_to_string(&path).unwrap().contains("p3.png"));
        // Unchanged since it was read: removed once every page is settled.
        Held::open(&output).finish(|_| true);
        assert!(!path.exists());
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

        // A page held after the cut record starts on its own line.
        held.hold(Path::new("p5.png"), 5, &test_result("five"), Some(&options));
        drop(held);
        let taken = Held::open(&output).take(&this, |_| true);
        assert_eq!(taken.results.len(), 2);
        assert_eq!(taken.results["p5.png"].text, "five");
    }
}

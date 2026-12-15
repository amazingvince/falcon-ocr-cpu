//! Unit tests of the model lookup ([`find`]), what it says about a missing
//! model ([`Lookup::explain`], [`Lookup::report`]) and the download lines
//! ([`Notes`]). The candidate folders are temporary ones, never the real
//! cache folder.
use std::{
    cell::RefCell,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow};

use super::{Found, Lookup, Notes, find};
use crate::{
    auto::{MissingModel, Mode},
    cli::{
        fetch::{Event, Published},
        ui::Status,
    },
};

/// Small stand-ins for a mode's published files.
static PACKED: Published = Published {
    name: "packed.safetensors",
    size: 3,
    sha256: "",
};
/// See [`PACKED`].
static TOKENIZER: Published = Published {
    name: "tokenizer.json",
    size: 2,
    sha256: "",
};

/// The stand-in files.
fn files() -> Vec<&'static Published> {
    vec![&PACKED, &TOKENIZER]
}

/// A temporary folder with `local` and `cache` paths in it (neither
/// created).
struct Folders {
    /// Holds both.
    root: tempfile::TempDir,
}

impl Folders {
    /// New, empty folders.
    fn new() -> Self {
        Self {
            root: tempfile::tempdir().unwrap(),
        }
    }

    /// The stand-in for ./artifacts/model.
    fn local(&self) -> PathBuf {
        self.root.path().join("local")
    }

    /// The stand-in for the per-user cache folder.
    fn cache(&self) -> PathBuf {
        self.root.path().join("cache")
    }

    /// Put `bytes` in the cache folder as `name`.
    fn put(&self, name: &str, bytes: usize) {
        fs::create_dir_all(self.cache()).unwrap();
        fs::write(self.cache().join(name), vec![b'x'; bytes]).unwrap();
    }
}

/// The lookup over `folders`, with a resolver that succeeds in the folders
/// of `good` and lacks the model elsewhere; also the folders it asked about.
fn look(folders: &Folders, cache: bool, good: &[PathBuf]) -> (Lookup, Vec<PathBuf>) {
    look_with(folders, cache, |dir| {
        if good.iter().any(|good| good == dir) {
            Ok(())
        } else {
            Err(missing_model(dir))
        }
    })
}

/// The lookup over `folders` with `resolve`; also the folders it asked
/// about.
fn look_with(folders: &Folders, cache: bool, resolve: impl Fn(&Path) -> Result<()>) -> (Lookup, Vec<PathBuf>) {
    let asked = RefCell::new(Vec::new());
    let cache = cache.then(|| folders.cache());
    let lookup = find(
        None,
        &folders.local(),
        cache.as_deref(),
        Mode::NearExact,
        files(),
        |dir: &Path| {
            asked.borrow_mut().push(dir.to_path_buf());
            resolve(dir)
        },
    );
    (lookup, asked.into_inner())
}

/// The error of a folder without a near-exact model.
fn missing_model(dir: &Path) -> anyhow::Error {
    MissingModel {
        mode: Some(Mode::NearExact),
        dir: dir.to_path_buf(),
    }
    .into()
}

#[test]
fn an_explicit_folder_is_used_as_it_is() {
    let folders = Folders::new();
    let explicit = folders.root.path().join("explicit");
    let lookup = find(
        Some(&explicit),
        &folders.local(),
        Some(&folders.cache()),
        Mode::NearExact,
        files(),
        |dir: &Path| panic!("asked about {}", dir.display()),
    );
    assert_eq!((&lookup.dir, lookup.found), (&explicit, Found::Explicit));
    assert_eq!(lookup.looked_in, [explicit]);
    assert_eq!(lookup.missing, files());
}

#[test]
fn the_lookup_tries_the_local_folder_then_the_cache_folder() {
    let folders = Folders::new();
    let (local, cache) = (folders.local(), folders.cache());
    // The model resolves in ./artifacts/model: the cache is not asked.
    let (lookup, asked) = look(&folders, true, std::slice::from_ref(&local));
    assert_eq!((&lookup.dir, lookup.found), (&local, Found::Local));
    assert_eq!((lookup.looked_in, asked), (vec![local.clone()], vec![local.clone()]));
    // An empty cache: nothing found, the command reads ./artifacts/model.
    let (lookup, asked) = look(&folders, true, std::slice::from_ref(&cache));
    assert_eq!((&lookup.dir, lookup.found), (&local, Found::None));
    assert_eq!(lookup.looked_in, [local.clone(), cache.clone()]);
    assert_eq!(asked, vec![local.clone()], "a cache without the files is not resolved");
    assert_eq!(lookup.missing, files());
    assert!(lookup.downloads());
    // Files of the right names and wrong sizes count as missing.
    folders.put(PACKED.name, 3);
    folders.put(TOKENIZER.name, 5);
    let (lookup, _) = look(&folders, true, std::slice::from_ref(&cache));
    assert_eq!(lookup.found, Found::None);
    assert_eq!(lookup.missing, [&TOKENIZER]);
    // Every file at its size, and the model resolves there: the cache.
    folders.put(TOKENIZER.name, 2);
    let (lookup, asked) = look(&folders, true, std::slice::from_ref(&cache));
    assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
    assert_eq!(asked, [local.clone(), cache.clone()]);
    assert!(lookup.missing.is_empty());
    // Every file, but the model does not resolve there: nothing found.
    let (lookup, _) = look(&folders, true, &[]);
    assert_eq!((&lookup.dir, lookup.found), (&local, Found::None));
    // No cache folder on this platform: only ./artifacts/model is looked in.
    let (lookup, asked) = look(&folders, false, &[]);
    assert_eq!(
        (lookup.found, &lookup.looked_in, asked),
        (Found::None, &vec![local.clone()], vec![local])
    );
    assert_eq!(lookup.missing, files());
    assert!(!lookup.downloads());
}

#[test]
fn only_a_missing_model_is_downloaded() {
    let folders = Folders::new();
    let (mut lookup, _) = look(&folders, true, &[]);
    assert!(lookup.downloads());
    lookup.offline = Some("--offline".to_owned());
    assert!(!lookup.downloads(), "--offline");
    lookup.offline = None;
    lookup.published = false;
    assert!(!lookup.downloads(), "weights named by a flag");
    // ./artifacts/model fails over a flag or a file it holds: downloading
    // would not help.
    let (lookup, _) = look_with(&folders, true, |_| {
        Err(anyhow!("holds the w8 profile, not a near-exact model"))
    });
    assert_eq!(lookup.found, Found::None);
    assert!(!lookup.downloads());
    assert!(lookup.report().download.is_none());
}

#[test]
fn a_missing_model_is_explained_with_the_download_or_the_command() {
    let folders = Folders::new();
    let (local, cache) = (folders.local(), folders.cache());
    let (mut lookup, _) = look(&folders, true, &[]);
    let command = format!(
        "hf download BEE-spoke-data/falcon-ocr-v1.5-cpu packed.safetensors tokenizer.json --revision {} --local-dir",
        crate::cli::fetch::REVISION
    );
    let automatic = lookup.explain(missing_model(&local)).to_string();
    assert!(
        automatic.starts_with(&format!(
            "no near-exact model in {} or {}: recognition (focr <image>) downloads 2 files (0 kB) from \
             https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu into {} on first use; or fetch them with: \
             {command} {}",
            local.display(),
            cache.display(),
            cache.display(),
            cache.display()
        )),
        "{automatic}"
    );
    lookup.offline = Some("--offline".to_owned());
    let offline = lookup.explain(missing_model(&local)).to_string();
    assert!(
        offline.starts_with(&format!(
            "no near-exact model in {} or {}, and --offline rules out downloading 2 files (0 kB); fetch them with: \
             {command} {}",
            local.display(),
            cache.display(),
            cache.display()
        )),
        "{offline}"
    );
    // Offline from the config file names the file and the flag that
    // overrides it.
    lookup.offline = Some("offline = true in c/config.toml (--no-offline overrides it)".to_owned());
    let configured = lookup.explain(missing_model(&local)).to_string();
    assert!(
        configured.contains(
            ", and offline = true in c/config.toml (--no-offline overrides it) rules out downloading 2 files (0 kB); \
             fetch them with: "
        ),
        "{configured}"
    );
    // Errors other than a missing model, and requests that name their
    // weights, are left as they are.
    assert_eq!(lookup.explain(anyhow!("other")).to_string(), "other");
    lookup.published = false;
    assert_eq!(
        lookup.explain(missing_model(&local)).to_string(),
        missing_model(&local).to_string()
    );
    // `--model DIR`: the command fetches into that folder.
    let explicit = folders.root.path().join("explicit");
    let lookup = find(
        Some(&explicit),
        &local,
        Some(&cache),
        Mode::NearExact,
        files(),
        |_: &Path| Ok(()),
    );
    let message = lookup.explain(missing_model(&explicit)).to_string();
    assert_eq!(
        message,
        format!(
            "no near-exact model in {}: download the packed files: {command} {} (or pass --model-file); or download \
             the FP32 checkpoint: python scripts/fetch_reference.py --output {}",
            explicit.display(),
            explicit.display(),
            explicit.display()
        )
    );
    assert!(!message.contains("recognition"), "{message}");
}

#[test]
fn doctor_rows_name_the_folder_the_lookup_and_the_cache_files() {
    let folders = Folders::new();
    folders.put(PACKED.name, 3);
    let (lookup, _) = look(&folders, true, &[]);
    let report = lookup.report();
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["found"], "none");
    assert_eq!(json["dir"], serde_json::Value::Null);
    assert_eq!(json["cache"]["files"][0]["present"], true);
    assert_eq!(json["cache"]["files"][1]["present"], false);
    assert_eq!(json["download"]["automatic"], true);
    assert_eq!(json["download"]["files"], serde_json::json!(["tokenizer.json"]));
    assert_eq!(json["download"]["bytes"], 2);
    let text = report.to_string();
    let (local, cache) = (folders.local(), folders.cache());
    assert_eq!(
        text,
        format!(
            "model: none (looked in {}, then {})\ncache: {} (1 of the 2 near-exact files)\ncache: {:41} (0 kB)\n\
             cache: {:41} (missing, 0 kB)\n",
            local.display(),
            cache.display(),
            cache.display(),
            "packed.safetensors",
            "tokenizer.json"
        )
    );
}

/// The lines of `events`, each at its offset from one start.
fn lines(notes: &mut Notes, events: &[(u64, Event)]) -> Vec<Option<String>> {
    let start = Instant::now();
    events
        .iter()
        .map(|(seconds, event)| notes.line(event, start + Duration::from_secs(*seconds)))
        .collect()
}

#[test]
fn download_lines_name_each_file_and_its_progress_at_most_every_period() {
    const NAME: &str = "packed.safetensors";
    let mut notes = Notes::new(Duration::from_secs(30), false);
    let received = |position| Event::Received { name: NAME, position };
    let got = lines(
        &mut notes,
        &[
            (
                0,
                Event::Waiting {
                    lock: PathBuf::from("cache/.focr-download.lock"),
                },
            ),
            (
                0,
                Event::Start {
                    name: NAME,
                    total: 100_000_000,
                    resumed_from: 40_000_000,
                },
            ),
            (10, received(50_000_000)),
            (30, received(70_000_000)),
            (40, received(80_000_000)),
            (60, received(100_000_000)),
            (60, Event::Done { name: NAME }),
            (61, received(1)),
        ],
    );
    assert_eq!(
        got,
        [
            Some(format!(
                "warning: another focr is downloading into cache; waiting for it to finish (lock file {})",
                Path::new("cache/.focr-download.lock").display()
            )),
            Some(format!("downloading {NAME} (100 MB), resuming at 40 MB")),
            None,
            Some(format!("{NAME}: 70 of 100 MB (70%), 1.0 MB/s")),
            None,
            Some(format!("{NAME}: 100 of 100 MB (100%), 1.0 MB/s")),
            Some(format!("verified {NAME} against its pinned SHA-256")),
            None,
        ]
    );
    let got = lines(
        &mut notes,
        &[
            (
                0,
                Event::Start {
                    name: "tokenizer.json",
                    total: 4352,
                    resumed_from: 0,
                },
            ),
            (
                0,
                Event::Start {
                    name: NAME,
                    total: 100_000_000,
                    resumed_from: 100_000_000,
                },
            ),
        ],
    );
    assert_eq!(
        got,
        [
            Some("downloading tokenizer.json (4 kB)".to_owned()),
            Some(format!("verifying {NAME} (100 MB), downloaded before")),
        ]
    );
}

#[test]
fn a_retry_before_the_start_and_a_restart_from_zero_are_reported() {
    const NAME: &str = "packed.safetensors";
    let mut notes = Notes::new(Duration::from_secs(30), false);
    let received = |position| Event::Received { name: NAME, position };
    let retry = |attempt, delay| Event::Retry {
        name: NAME,
        reason: "HTTP 503 from huggingface.co".to_owned(),
        attempt,
        delay: Duration::from_secs(delay),
    };
    let got = lines(
        &mut notes,
        &[
            (0, retry(2, 1)),
            // Bytes of a file whose start was not seen make no line.
            (31, received(5)),
            (
                40,
                Event::Start {
                    name: NAME,
                    total: 100_000_000,
                    resumed_from: 50_000_000,
                },
            ),
            (50, retry(1, 0)),
            // The source ignored the range and sends the file from its
            // first byte: no line, and the rate counts from here.
            (60, received(10_000_000)),
            (80, received(20_000_000)),
            (90, received(40_000_000)),
        ],
    );
    assert_eq!(
        got,
        [
            Some(format!(
                "{NAME}: HTTP 503 from huggingface.co; retrying in 1 s (attempt 2 of 5)"
            )),
            None,
            Some(format!("downloading {NAME} (100 MB), resuming at 50 MB")),
            Some(format!(
                "{NAME}: HTTP 503 from huggingface.co; retrying now (attempt 1 of 5)"
            )),
            None,
            None,
            Some(format!("{NAME}: 40 of 100 MB (40%), 1.0 MB/s")),
        ]
    );
}

/// With a bar on the status line, the bytes go to the bar and make no
/// progress line; every other line prints as without one. Off a terminal
/// the status draws nothing, so driving it is a no-op here.
#[test]
fn a_bar_replaces_the_progress_lines_and_nothing_else() {
    const NAME: &str = "packed.safetensors";
    let events = [
        (
            0,
            Event::Start {
                name: NAME,
                total: 100_000_000,
                resumed_from: 0,
            },
        ),
        (
            30,
            Event::Received {
                name: NAME,
                position: 40_000_000,
            },
        ),
        (
            31,
            Event::Retry {
                name: NAME,
                reason: "HTTP 503 from huggingface.co".to_owned(),
                attempt: 1,
                delay: Duration::ZERO,
            },
        ),
        (
            70,
            Event::Received {
                name: NAME,
                position: 100_000_000,
            },
        ),
        (70, Event::Done { name: NAME }),
    ];
    let without = lines(&mut Notes::new(Duration::from_secs(30), false), &events);
    let mut barred = Notes::new(Duration::from_secs(30), true);
    let with = lines(&mut barred, &events);
    assert!(without[1].is_some() && without[3].is_some(), "{without:?}");
    let expected: Vec<_> = without
        .iter()
        .zip(&events)
        .map(|(line, (_, event))| line.clone().filter(|_| !matches!(event, Event::Received { .. })))
        .collect();
    assert_eq!(with, expected);
    let status = Status::start();
    assert!(!status.drawn());
    for (_, event) in &events {
        barred.draw(event, &status);
    }
}

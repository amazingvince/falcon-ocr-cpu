//! Unit tests of the model lookup ([`find`]), what it says about a model no
//! folder serves ([`Lookup::resolve`], [`Lookup::report`]) or one that does
//! not load ([`Lookup::unloadable`]), and the download lines ([`Notes`]).
//! The candidate folders are temporary ones, never the real cache folder.
use std::{
    cell::RefCell,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Result, anyhow};

use super::{Command, Folders, Found, Lookup, Notes, ProbeError, Reads, checkpoint_serves, find};
use crate::{
    auto::{FolderFile, MissingModel, MissingTokenizer, Mode, ModelRequest, WeightsPlan},
    cli::{
        fetch::{Event, Published, REVISION},
        ui::Status,
    },
    diag::Level,
    model::WeightsSource,
    published::quoted,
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

/// A model plan for lookup tests that provide synthetic folder probes.
pub(super) fn stand_in_plan(dir: &Path) -> WeightsPlan {
    WeightsPlan {
        allow_unverified_weights: false,
        source: WeightsSource::Packed {
            path: dir.join(PACKED.name),
        },
        mode: Some(Mode::NearExact),
        profile: Mode::NearExact.profile(false),
    }
}

/// A temporary folder with `local`, `cache` and `beside` paths in it (none
/// created).
struct Temp {
    /// Holds them.
    root: tempfile::TempDir,
}

impl Temp {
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

    /// The stand-in for the folder of `--model-file`'s file.
    fn beside(&self) -> PathBuf {
        self.root.path().join("beside")
    }

    /// Put `bytes` in the cache folder as `name`.
    fn put(&self, name: &str, bytes: usize) {
        fs::create_dir_all(self.cache()).unwrap();
        fs::write(self.cache().join(name), vec![b'x'; bytes]).unwrap();
    }

    /// Every stand-in file in the cache folder at its size.
    fn fill(&self) {
        self.put(PACKED.name, 3);
        self.put(TOKENIZER.name, 2);
    }
}

/// The lookup of the published files over `temp` (with a cache folder when
/// `cache`) for a valid request, with a check that succeeds in the folders
/// of `good` and finds no model elsewhere; also the folders it checked.
fn look(temp: &Temp, cache: bool, good: &[PathBuf]) -> (Lookup, Vec<PathBuf>) {
    look_with(temp, cache, Reads::Published, |dir| {
        if good.iter().any(|good| good == dir) {
            Ok(())
        } else {
            Err(missing_model(dir))
        }
    })
}

/// The lookup over `temp` for a valid request that `reads`, with `check`;
/// also the folders it checked.
fn look_with(temp: &Temp, cache: bool, reads: Reads, check: impl Fn(&Path) -> Result<()>) -> (Lookup, Vec<PathBuf>) {
    let asked = RefCell::new(Vec::new());
    let (local, cache, beside) = (temp.local(), cache.then(|| temp.cache()), temp.beside());
    let folders = Folders {
        explicit: None,
        beside: Some(&beside),
        local: &local,
        cache: cache.as_deref(),
    };
    let mut lookup = find(folders, Mode::NearExact, files(), reads, Ok(true), |dir: &Path| {
        asked.borrow_mut().push(dir.to_path_buf());
        check(dir)
            .map(|()| stand_in_plan(dir))
            .map_err(|error| match error.downcast::<MissingTokenizer>() {
                Ok(missing) => ProbeError::Tokenizer(missing),
                Err(error) => ProbeError::weights(error),
            })
    });
    // The same in a build without the `download` feature.
    lookup.downloader = true;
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

/// The manual command for the stand-in files into `dir`.
fn command(dir: &Path) -> String {
    format!(
        "hf download BEE-spoke-data/falcon-ocr-v1.5-cpu packed.safetensors tokenizer.json --revision {REVISION} \
         --local-dir {}",
        quoted(dir)
    )
}

/// What `lookup` says when no folder serves the command.
fn unserved(lookup: &Lookup) -> String {
    format!("{:#}", lookup.resolve(&ModelRequest::default()).unwrap_err())
}

#[test]
fn an_explicit_folder_is_used_as_it_is() {
    let temp = Temp::new();
    let (explicit, local, cache) = (temp.root.path().join("explicit"), temp.local(), temp.cache());
    let folders = Folders {
        explicit: Some(&explicit),
        beside: None,
        local: &local,
        cache: Some(&cache),
    };
    let lookup = find(
        folders,
        Mode::NearExact,
        files(),
        Reads::Published,
        Ok(true),
        |dir: &Path| panic!("asked about {}", dir.display()),
    );
    assert_eq!((&lookup.dir, lookup.found), (&explicit, Found::Explicit));
    assert_eq!(lookup.looked_in, std::slice::from_ref(&explicit));
    assert_eq!(lookup.missing, files());
}

#[test]
fn the_lookup_tries_the_local_folder_then_the_cache_folder() {
    let temp = Temp::new();
    let (local, cache) = (temp.local(), temp.cache());
    // The model is served from ./artifacts/model: the cache is not asked.
    let (lookup, asked) = look(&temp, true, std::slice::from_ref(&local));
    assert_eq!((&lookup.dir, lookup.found), (&local, Found::Local));
    // The plan from the successful probe is retained. The test probe does
    // not put a model on disk for another resolution to find.
    assert_eq!(lookup.resolve(&ModelRequest::default()).unwrap(), stand_in_plan(&local));
    assert_eq!((lookup.looked_in, asked), (vec![local.clone()], vec![local.clone()]));
    // An empty cache: nothing found, the command reads ./artifacts/model.
    let (lookup, asked) = look(&temp, true, std::slice::from_ref(&cache));
    assert_eq!((&lookup.dir, lookup.found), (&local, Found::None));
    assert_eq!(lookup.looked_in, [local.clone(), cache.clone()]);
    assert_eq!(asked, vec![local.clone()], "a cache without the files is not checked");
    assert_eq!(lookup.missing, files());
    assert!(lookup.downloads());
    // Files of the right names and wrong sizes count as missing.
    temp.put(PACKED.name, 3);
    temp.put(TOKENIZER.name, 5);
    let (lookup, _) = look(&temp, true, std::slice::from_ref(&cache));
    assert_eq!(lookup.found, Found::None);
    assert_eq!(lookup.missing, [&TOKENIZER]);
    // Every file at its size, and the cache serves the command: the cache.
    temp.put(TOKENIZER.name, 2);
    let (lookup, asked) = look(&temp, true, std::slice::from_ref(&cache));
    assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
    assert_eq!(asked, [local.clone(), cache.clone()]);
    assert!(lookup.missing.is_empty());
    // No cache folder on this platform: only ./artifacts/model is looked in.
    let (lookup, asked) = look(&temp, false, &[]);
    assert_eq!(
        (lookup.found, &lookup.looked_in, asked),
        (Found::None, &vec![local.clone()], vec![local])
    );
    assert_eq!(lookup.missing, files());
    assert!(!lookup.downloads());
}

/// A folder that holds part of a model, or a file the loader cannot read,
/// does not hold up the lookup: it is passed over, with the loader's error,
/// for the cache folder or a download. One that is missing or holds no
/// model at all is not named.
#[test]
fn a_folder_that_cannot_serve_the_command_is_passed_over_with_why() {
    let temp = Temp::new();
    let (local, cache) = (temp.local(), temp.cache());
    let partial = |dir: &Path| -> Result<()> {
        if dir == local {
            Err(MissingTokenizer {
                dir: dir.to_path_buf(),
                files: vec!["tokenizer.json", "tokenizer_config.json"],
            }
            .into())
        } else {
            Ok(())
        }
    };
    // ./artifacts/model does not exist: looked in, not passed over.
    temp.fill();
    let (lookup, _) = look_with(&temp, true, Reads::Published, partial);
    assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
    assert!(lookup.passed.is_empty());
    // It exists and lacks the tokenizer: passed over, the cache serves.
    fs::create_dir(&local).unwrap();
    let (lookup, _) = look_with(&temp, true, Reads::Published, partial);
    assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
    assert_eq!(lookup.passed.len(), 1);
    assert_eq!(lookup.passed[0].dir, local);
    assert_eq!(
        lookup.passed[0].reason,
        format!(
            "{} lacks tokenizer.json and tokenizer_config.json, which recognition reads",
            local.display()
        )
    );
    // It exists and holds no model at all: not named.
    let (lookup, _) = look(&temp, true, std::slice::from_ref(&cache));
    assert!(lookup.passed.is_empty());
    // The cache folder lacks a file: recognition downloads it, after the
    // warning that names ./artifacts/model, which the error also names.
    fs::remove_file(cache.join(TOKENIZER.name)).unwrap();
    let (mut lookup, _) = look_with(&temp, true, Reads::Published, |_| {
        Err(anyhow!("read {}: EOF", local.join("packed.safetensors").display()))
    });
    assert_eq!(lookup.found, Found::None);
    assert!(lookup.downloads());
    assert_eq!(lookup.passed.len(), 1);
    lookup.offline = Some("--offline".to_owned());
    let message = unserved(&lookup);
    assert!(
        message.ends_with(&format!(
            "; passed over {}: read {}: EOF",
            local.display(),
            local.join("packed.safetensors").display()
        )),
        "{message}"
    );
    // A request that fails whatever the folder passes nothing over and
    // downloads nothing: its error is the message.
    let folders = Folders {
        explicit: None,
        beside: None,
        local: &local,
        cache: Some(&cache),
    };
    let lookup = find(
        folders,
        Mode::W4,
        files(),
        Reads::Published,
        Err(anyhow!("--allow-rtn applies to --mode fast")),
        |_| panic!("invalid request should not probe folders"),
    );
    assert!(lookup.looked_in.is_empty());
    assert!(lookup.passed.is_empty() && !lookup.downloads());
    assert_eq!(unserved(&lookup), "--allow-rtn applies to --mode fast");
}

#[test]
fn only_what_the_published_files_serve_is_downloaded() {
    let temp = Temp::new();
    let (mut lookup, _) = look(&temp, true, &[]);
    assert!(lookup.downloads());
    lookup.offline = Some("--offline".to_owned());
    assert!(!lookup.downloads(), "--offline");
    lookup.offline = None;
    lookup.downloader = false;
    assert!(!lookup.downloads(), "a build without a downloader");
    lookup.downloader = true;
    lookup.command = Command::Other("inspect");
    assert!(!lookup.downloads(), "a command that never downloads");
    lookup.command = Command::Doctor;
    assert!(lookup.downloads(), "doctor reports what recognition does");
    lookup.reads = Reads::ModelFile;
    assert!(!lookup.downloads(), "weights named by a flag");
    lookup.reads = Reads::Published;
    lookup.valid = false;
    assert!(!lookup.downloads(), "a request that fails whatever the folder");
    assert!(lookup.report().download.is_none());
}

#[test]
fn a_missing_model_is_explained_with_the_download_or_the_command() {
    let temp = Temp::new();
    let (local, cache) = (temp.local(), temp.cache());
    let (mut lookup, _) = look(&temp, true, &[]);
    let by_hand = command(&cache);
    assert_eq!(
        unserved(&lookup),
        format!(
            "no near-exact model in {} or {}: recognition (focr --mode near-exact <image>) downloads 2 files (0 kB) from \
             https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu into {} on first use; or fetch them with: \
             {by_hand}",
            local.display(),
            cache.display(),
            cache.display()
        )
    );
    lookup.offline = Some("--offline".to_owned());
    assert_eq!(
        unserved(&lookup),
        format!(
            "no near-exact model in {} or {}, and --offline rules out downloading 2 files (0 kB); fetch them with: \
             {by_hand}",
            local.display(),
            cache.display()
        )
    );
    // Offline from the config file names the file and the flag that
    // overrides it.
    lookup.offline = Some("offline = true in c/config.toml (--no-offline overrides it)".to_owned());
    assert!(
        unserved(&lookup).contains(
            ", and offline = true in c/config.toml (--no-offline overrides it) rules out downloading 2 files (0 kB); \
             fetch them with: "
        ),
        "{}",
        unserved(&lookup)
    );
    // A build without a downloader never promises a download.
    lookup.downloader = false;
    let message = unserved(&lookup);
    assert_eq!(
        message,
        format!(
            "no near-exact model in {} or {}, and this build of focr has no downloader (it was built without the \
             `download` feature); fetch them with: {by_hand}",
            local.display(),
            cache.display()
        )
    );
    // A command that never downloads is not blamed on --offline.
    lookup.downloader = true;
    lookup.command = Command::Other("inspect");
    assert!(
        unserved(&lookup).ends_with(&format!(", and inspect does not download; fetch them with: {by_hand}")),
        "{}",
        unserved(&lookup)
    );
    lookup.offline = None;
    assert!(
        unserved(&lookup).ends_with(&format!(
            ", and inspect does not download (recognition, focr --mode near-exact <image>, downloads the model files on first use); \
             fetch them with: {by_hand}"
        )),
        "{}",
        unserved(&lookup)
    );
    // A cache folder holding some of the files: which, of how many.
    temp.put(PACKED.name, 3);
    let (mut lookup, _) = look(&temp, true, &[]);
    lookup.offline = Some("--offline".to_owned());
    assert_eq!(
        unserved(&lookup),
        format!(
            "no near-exact model in {}; {} lacks 1 of the 2 near-exact files (tokenizer.json), and --offline rules \
             out downloading 1 file (0 kB); fetch it with: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu \
             tokenizer.json --revision {REVISION} --local-dir {}",
            local.display(),
            cache.display(),
            quoted(&cache)
        )
    );
    // Errors other than a missing model are left as they are.
    assert_eq!(
        lookup.explain(&ProbeError::Broken(anyhow!("other"))).to_string(),
        "other"
    );
}

#[test]
fn an_explicit_folder_without_the_model_gets_the_commands_that_fill_it() {
    let temp = Temp::new();
    let (explicit, local, cache) = (temp.root.path().join("explicit"), temp.local(), temp.cache());
    let explain = |mode, reads, command| {
        let folders = Folders {
            explicit: Some(&explicit),
            beside: None,
            local: &local,
            cache: Some(&cache),
        };
        let mut lookup = find(folders, mode, files(), reads, Ok(true), |dir| Ok(stand_in_plan(dir)));
        lookup.command = command;
        // What `Lookup::of` records for a run that needs no draft head.
        if checkpoint_serves(mode, false) {
            lookup.checkpoint = vec![explicit.clone()];
        }
        let error = ProbeError::Model(MissingModel {
            mode: (reads != Reads::Checkpoint).then_some(mode),
            dir: explicit.clone(),
        });
        lookup.explain(&error).to_string()
    };
    assert_eq!(
        explain(Mode::NearExact, Reads::Published, Command::Recognize),
        format!(
            "no near-exact model in {}: pass --model-file, or download the packed files: {}; or download the FP32 \
             checkpoint: python scripts/fetch_reference.py --output {}",
            explicit.display(),
            command(&explicit),
            quoted(&explicit)
        )
    );
    // w4 cannot use the checkpoint alone.
    let w4 = explain(Mode::W4, Reads::Published, Command::Recognize);
    assert!(
        w4.contains("pass --model-file, or download") && !w4.contains("fetch_reference"),
        "{w4}"
    );
    // pack reads the checkpoint, never a packed file.
    assert_eq!(
        explain(Mode::NearExact, Reads::Checkpoint, Command::Other("pack")),
        format!(
            "pack reads the FP32 checkpoint (model.safetensors and config.json), which {} lacks: download it with \
             python scripts/fetch_reference.py --output {}",
            explicit.display(),
            quoted(&explicit)
        )
    );
    // Weights named by a flag are left as the library words them.
    let named = explain(Mode::NearExact, Reads::ModelFile, Command::Recognize);
    assert!(named.contains(Mode::NearExact.packed_file_name().unwrap()), "{named}");
}

/// A cache folder whose files have their published sizes is trusted to hold
/// them; when they do not load, the error says so, keeps the loader's
/// error (which names the file), and says to delete it.
#[test]
fn a_cache_folder_whose_files_do_not_load_says_to_delete_the_file() {
    let temp = Temp::new();
    let cache = temp.cache();
    let local = temp.local();
    fs::create_dir(&local).unwrap();
    temp.fill();
    let broken = cache.join(PACKED.name);
    let (mut lookup, asked) = look_with(&temp, true, Reads::Published, |dir| {
        if dir == cache {
            Err(anyhow!("read {}: EOF while parsing", broken.display()))
        } else {
            Err(anyhow!("checkpoint config is missing"))
        }
    });
    assert_eq!(asked.len(), 2);
    assert_eq!(lookup.found, Found::None);
    assert!(!lookup.downloads(), "nothing is missing");
    let report = serde_json::to_value(lookup.report()).unwrap();
    assert_eq!(report["passed_over"][0]["dir"], serde_json::json!(local));
    assert_eq!(report["passed_over"][1]["dir"], serde_json::json!(cache));
    assert_eq!(report["download"], serde_json::Value::Null);
    let start = format!(
        "the download folder {} holds the 2 near-exact files at their published sizes, but they do not load (read \
         {}: EOF while parsing); ",
        cache.display(),
        broken.display()
    );
    let passed = format!("; passed over {}: checkpoint config is missing", local.display());
    assert_eq!(
        unserved(&lookup),
        format!("{start}delete that file so that recognition downloads it again{passed}")
    );
    lookup.offline = Some("--offline".to_owned());
    assert_eq!(
        unserved(&lookup),
        format!(
            "{start}delete that file and fetch it again with: {}{passed}",
            command(&cache)
        )
    );
}

/// `--model-file` names the weights; its own folder, then the lookup's,
/// supply the tokenizer, and a missing one names `--model DIR`.
#[test]
fn the_model_file_s_folder_then_the_lookup_supply_the_tokenizer() {
    let temp = Temp::new();
    let (beside, local, cache) = (temp.beside(), temp.local(), temp.cache());
    let holds = |good: Vec<PathBuf>| {
        move |dir: &Path| -> Result<()> {
            if good.iter().any(|good| good == dir) {
                Ok(())
            } else {
                Err(MissingTokenizer {
                    dir: dir.to_path_buf(),
                    files: vec!["tokenizer.json", "tokenizer_config.json"],
                }
                .into())
            }
        }
    };
    let (lookup, _) = look_with(&temp, true, Reads::ModelFile, holds(vec![beside.clone()]));
    assert_eq!((&lookup.dir, lookup.found), (&beside, Found::ModelFile));
    assert!(
        lookup
            .report()
            .to_string()
            .starts_with(&format!("model: {} (the --model-file's folder)\n", beside.display()))
    );
    // The cache folder needs only the tokenizer, not the mode's files.
    let (lookup, _) = look_with(&temp, true, Reads::ModelFile, holds(vec![cache.clone()]));
    assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
    assert!(!lookup.downloads());
    let (lookup, _) = look_with(&temp, true, Reads::ModelFile, holds(vec![]));
    assert_eq!(lookup.looked_in, [beside.clone(), local.clone(), cache.clone()]);
    let json = serde_json::to_value(lookup.report()).unwrap();
    assert_eq!(
        (&json["found"], &json["dir"]),
        (&serde_json::json!("none"), &serde_json::Value::Null)
    );
    assert_eq!(
        unserved(&lookup),
        format!(
            "no folder holds the tokenizer files for the --model-file (tokenizer.json and tokenizer_config.json): \
             looked in {}, {}, {}; pass --model DIR naming a folder that holds them, or fetch them beside the file \
             with: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu tokenizer.json tokenizer_config.json --revision \
             {REVISION} --local-dir {}",
            beside.display(),
            local.display(),
            cache.display(),
            quoted(&beside)
        )
    );
}

/// A file of the folder the lookup chose that does not load names the
/// folder and the way out; a file of another folder, or an error that no
/// file caused, stays as it is.
#[test]
fn a_model_that_does_not_load_names_the_folder_and_how_to_choose_another() {
    let temp = Temp::new();
    let (local, cache) = (temp.local(), temp.cache());
    let (lookup, _) = look(&temp, true, std::slice::from_ref(&local));
    let unreadable = || {
        FolderFile::mark(
            &local,
            anyhow!("reading {}: denied", local.join("config.json").display()),
        )
    };
    assert_eq!(
        format!("{:#}", lookup.unloadable(unreadable())),
        format!(
            "loading the model from {}, the folder the automatic lookup chose: reading {}: denied; pass --model DIR \
             to read another folder",
            local.display(),
            local.join("config.json").display()
        )
    );
    // Its causes follow it, as they would the error alone.
    let caused = FolderFile::mark(&local, anyhow!("denied").context("reading tokenizer.json"));
    assert_eq!(format!("{caused:#}"), "reading tokenizer.json: denied");
    assert!(format!("{:#}", lookup.unloadable(caused)).contains(": reading tokenizer.json: denied; pass --model DIR"));
    for other in [FolderFile::mark(&temp.beside(), anyhow!("bad")), anyhow!("bad")] {
        assert_eq!(format!("{:#}", lookup.unloadable(other)), "bad");
    }
    temp.fill();
    let (lookup, _) = look(&temp, true, std::slice::from_ref(&cache));
    assert_eq!(
        format!("{:#}", lookup.unloadable(FolderFile::mark(&cache, anyhow!("bad")))),
        format!(
            "loading the model from {}, focr's download folder: bad; pass --model DIR to read another folder, or \
             delete that file so that recognition downloads it again",
            cache.display()
        )
    );
}

#[test]
fn doctor_rows_name_the_folder_the_lookup_and_the_cache_files() {
    let temp = Temp::new();
    temp.put(PACKED.name, 3);
    let (lookup, _) = look(&temp, true, &[]);
    let report = lookup.report();
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["found"], "none");
    assert_eq!(json["dir"], serde_json::Value::Null);
    assert_eq!(json["passed_over"], serde_json::json!([]));
    assert_eq!(json["cache"]["files"][0]["present"], true);
    assert_eq!(json["cache"]["files"][1]["present"], false);
    assert_eq!(json["download"]["automatic"], true);
    assert_eq!(json["download"]["files"], serde_json::json!(["tokenizer.json"]));
    assert_eq!(json["download"]["bytes"], 2);
    let text = report.to_string();
    let (local, cache) = (temp.local(), temp.cache());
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
    // A folder passed over gets a row after the folder used.
    fs::create_dir(&local).unwrap();
    temp.put(TOKENIZER.name, 2);
    let (lookup, _) = look_with(&temp, true, Reads::Published, |dir| {
        if dir == cache { Ok(()) } else { Err(anyhow!("why")) }
    });
    let text = lookup.report().to_string();
    assert!(
        text.starts_with(&format!(
            "model: {} (looked in {}, then {})\nmodel: passed over {}: why\ncache: ",
            cache.display(),
            local.display(),
            cache.display(),
            local.display()
        )),
        "{text}"
    );
}

/// A cache folder whose path is not UTF-8 is written lossily in the JSON
/// record rather than failing it.
#[cfg(target_os = "linux")]
#[test]
fn a_path_that_is_not_utf8_is_written_lossily() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
    let temp = Temp::new();
    let cache = temp.root.path().join(OsStr::from_bytes(b"bad\xff"));
    let local = temp.local();
    let folders = Folders {
        explicit: None,
        beside: None,
        local: &local,
        cache: Some(&cache),
    };
    let lookup = find(
        folders,
        Mode::NearExact,
        files(),
        Reads::Published,
        Ok(true),
        |dir: &Path| Err(ProbeError::weights(missing_model(dir))),
    );
    let json = serde_json::to_value(lookup.report()).unwrap();
    let lossy = cache.to_string_lossy().into_owned();
    assert!(lossy.ends_with("bad\u{fffd}"), "{lossy}");
    assert_eq!(json["cache"]["dir"], serde_json::json!(lossy));
    assert_eq!(json["looked_in"][1], serde_json::json!(lossy));
    assert_eq!(json["download"]["into"], serde_json::json!(lossy));
}

/// A run that waits for another process's download into the cache folder
/// and then finds every file there announces no download and fetches
/// nothing: its only line is the wait, and it reads the cache folder. A
/// lookup that lacks nothing takes no lock.
#[cfg(feature = "download")]
#[test]
fn a_run_that_waited_for_another_download_announces_none_of_its_own() {
    let temp = Temp::new();
    let cache = temp.cache();
    fs::create_dir_all(&cache).unwrap();
    let lock = cache.join(".focr-download.lock");
    let (mut lookup, _) = look(&temp, true, std::slice::from_ref(&cache));
    assert!(lookup.downloads());
    let held = fs::File::create(&lock).unwrap();
    held.lock().unwrap();
    let worker = std::thread::spawn(move || {
        let status = Status::start();
        let (result, lines) = crate::diag::capture(|| lookup.download(&status));
        result.map(|()| (lookup, lines))
    });
    // The other process fills the folder, then lets go; the worker reaches
    // the lock well within the pause, so it waits for it.
    std::thread::sleep(Duration::from_millis(500));
    temp.fill();
    drop(held);
    let (lookup, lines) = worker.join().unwrap().unwrap();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0].0, Level::Warning);
    assert!(
        lines[0]
            .1
            .starts_with(&format!("another focr is downloading into {}; ", cache.display())),
        "{lines:?}"
    );
    assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
    assert!(lookup.missing.is_empty());
    // Nothing missing: no lock, no line.
    fs::remove_file(&lock).unwrap();
    let (mut lookup, _) = look(&temp, true, std::slice::from_ref(&cache));
    let status = Status::start();
    let (result, lines) = crate::diag::capture(|| lookup.download(&status));
    result.unwrap();
    assert!(lines.is_empty() && !lock.exists(), "{lines:?}");
}

/// The lines of `events`, each at its offset from one start, as the
/// writers print them: with the label of their level.
fn lines(notes: &mut Notes, events: &[(u64, Event)]) -> Vec<Option<String>> {
    let start = Instant::now();
    events
        .iter()
        .map(|(seconds, event)| {
            notes
                .line(event, start + Duration::from_secs(*seconds))
                .map(|(level, line)| format!("{}{line}", level.label()))
        })
        .collect()
}

/// A download is announced in a warning, which -q still shows: the run
/// writes about 0.9 GB to a folder outside the working directory. The
/// lines that follow are notes. A complete part whose digest is wrong
/// fails the download before any request.
#[cfg(feature = "download")]
#[test]
fn a_download_is_announced_in_a_warning_that_quiet_shows() {
    let temp = Temp::new();
    let (local, cache) = (temp.local(), temp.cache());
    fs::create_dir_all(&cache).unwrap();
    fs::write(cache.join("packed.safetensors.part"), b"xyz").unwrap();
    let (mut lookup, _) = look(&temp, true, &[]);
    let status = Status::start();
    let (result, lines) = crate::diag::capture(|| lookup.download(&status));
    let error = format!("{:#}", result.unwrap_err());
    assert!(error.contains("not the pinned"), "{error}");
    assert_eq!(
        lines,
        [
            (
                Level::Warning,
                format!(
                    "no near-exact model in {} or {}; downloading 2 files (0 kB) from \
                     https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu at revision {} into {}",
                    local.display(),
                    cache.display(),
                    &REVISION[..12],
                    cache.display()
                )
            ),
            (
                Level::Note,
                "verifying packed.safetensors (0 kB), downloaded before".to_owned()
            ),
        ]
    );
}

/// Of the lines a download's events make, only the wait on another
/// download is a warning.
#[test]
fn only_the_wait_on_another_download_is_a_warning_that_quiet_shows() {
    let mut notes = Notes::new(Duration::from_secs(30), false);
    let now = Instant::now();
    let waiting = Event::Waiting {
        lock: PathBuf::from("cache/.focr-download.lock"),
    };
    let (level, line) = notes.line(&waiting, now).unwrap();
    assert_eq!(level, Level::Warning);
    assert!(line.starts_with("another focr is downloading into cache; "), "{line}");
    let start = Event::Start {
        name: "packed.safetensors",
        total: 100,
        resumed_from: 0,
    };
    assert_eq!(notes.line(&start, now).map(|(level, _)| level), Some(Level::Note));
    let retry = Event::Retry {
        name: "packed.safetensors",
        reason: "reset".to_owned(),
        attempt: 2,
        delay: Duration::ZERO,
    };
    assert_eq!(notes.line(&retry, now).map(|(level, _)| level), Some(Level::Note));
    let done = Event::Done {
        name: "packed.safetensors",
    };
    assert_eq!(notes.line(&done, now).map(|(level, _)| level), Some(Level::Note));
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

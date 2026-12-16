//! Tests of what a folder must hold to serve `--escalate`: the lookup
//! ([`find`] with [`serves`], as `Lookup::of` checks each folder) passes
//! over a folder whose rereads the run could not prepare from it
//! ([`reread_plans`](crate::cli::escalate::reread_plans)), and the run
//! prepares them from the folder chosen ([`escalation_plans`]). The folders
//! hold kernel-ready headers without tensors, in a temporary folder, never
//! the real cache folder.
use std::{
    fs,
    path::{Path, PathBuf},
};

use super::{Folders, Found, Lookup, Reads, find, serves};
use crate::{
    auto::{Mode, ModelRequest, resolve_weights},
    cli::escalate::escalation_plans,
    diag::{self, Level},
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};

/// Kernel-ready headers for tests that load no tensors. `crate::auto`'s
/// tests load the same file, as a module private to `crate::auto`.
#[allow(clippy::duplicate_mod)]
#[path = "../../../tests/support/packed_fixture.rs"]
mod packed_fixture;
use packed_fixture::fabricate_packed;

/// The note of a w4 run whose rereads go straight to near-exact.
const NO_FAST: &str = "note: no fast-mode weights found; --escalate will escalate w4 pages directly to near-exact";

/// A temporary folder holding the stand-ins for ./artifacts/model, the
/// cache folder and the folder of a `--model-file`.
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

    /// The folder of the `--model-file`.
    fn beside(&self) -> PathBuf {
        self.root.path().join("beside")
    }

    /// The lookup of a recognition of `request` in a `mode` run, with
    /// `--escalate` when `escalate`, over these folders, each checked as
    /// `Lookup::of` checks it; the cache folder counts as complete. Also
    /// the lines it printed.
    fn look(&self, request: &ModelRequest<'_>, mode: Mode, escalate: bool) -> (Lookup, Vec<(Level, String)>) {
        let (local, cache, beside) = (self.local(), self.cache(), self.beside());
        let reads = if request.model_file.is_some() {
            Reads::ModelFile
        } else {
            Reads::Published
        };
        let folders = Folders {
            explicit: None,
            beside: Some(&beside),
            local: &local,
            cache: Some(&cache),
        };
        diag::capture(|| {
            find(folders, mode, Vec::new(), reads, true, |dir| {
                serves(dir, request, true, escalate, None)
            })
        })
    }
}

/// The published packed file of `mode` in `dir`, as a header of the mode's
/// profile.
fn packed(dir: &Path, mode: Mode) -> PathBuf {
    fs::create_dir_all(dir).unwrap();
    let path = dir.join(mode.packed_file_name().unwrap());
    fabricate_packed(&path, mode.profile(false).label());
    path
}

/// `tokenizer.json` in `dir`, and with `both` `tokenizer_config.json`.
fn tokenizer(dir: &Path, both: bool) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
    if both {
        fs::write(dir.join("tokenizer_config.json"), b"{}").unwrap();
    }
}

/// What `lookup` says when no folder serves the command.
fn unserved(lookup: &Lookup) -> String {
    format!("{:#}", lookup.resolve(&ModelRequest::default()).unwrap_err())
}

/// A w4 folder whose fast file is there but does not read is passed over
/// for one whose fast file does, as the run could not prepare its rereads
/// from it; one with no fast file serves, its rereads going straight to
/// near-exact with one note, which the lookup never prints.
#[test]
fn a_fast_file_that_does_not_read_moves_a_w4_escalation_to_the_cache() {
    let temp = Temp::new();
    let (local, cache) = (temp.local(), temp.cache());
    for dir in [&local, &cache] {
        for mode in [Mode::W4, Mode::NearExact, Mode::Fast] {
            packed(dir, mode);
        }
        tokenizer(dir, true);
    }
    let fast = local.join(Mode::Fast.packed_file_name().unwrap());
    fs::write(&fast, b"garbage").unwrap();
    let request = ModelRequest {
        mode: Some(Mode::W4),
        ..ModelRequest::default()
    };
    let (lookup, lines) = temp.look(&request, Mode::W4, true);
    assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
    assert_eq!(lookup.passed.len(), 1);
    assert_eq!(lookup.passed[0].dir, local);
    let reason = &lookup.passed[0].reason;
    assert!(
        reason.starts_with("--escalate fast model is invalid: ") && reason.contains(&fast.display().to_string()),
        "{reason}"
    );
    assert!(lines.is_empty(), "{lines:?}");
    // Without --escalate the folder serves.
    assert_eq!(temp.look(&request, Mode::W4, false).0.found, Found::Local);
    // The run prepares its rereads, the fast one among them, from the
    // folder chosen.
    let in_cache = ModelRequest {
        model_dir: &cache,
        ..request.clone()
    };
    let plan = resolve_weights(&in_cache).unwrap();
    let ((fast_plan, near_exact), lines) = diag::capture(|| escalation_plans(&plan, &in_cache).unwrap());
    assert_eq!(fast_plan.and_then(|plan| plan.mode), Some(Mode::Fast));
    assert_eq!(near_exact.mode, Some(Mode::NearExact));
    assert!(lines.is_empty(), "{lines:?}");

    fs::remove_file(&fast).unwrap();
    let (lookup, lines) = temp.look(&request, Mode::W4, true);
    assert_eq!((&lookup.dir, lookup.found), (&local, Found::Local));
    assert!(lookup.passed.is_empty() && lines.is_empty(), "{lines:?}");
    let in_local = ModelRequest {
        model_dir: &local,
        ..request.clone()
    };
    let plan = resolve_weights(&in_local).unwrap();
    let ((fast_plan, _), lines) = diag::capture(|| escalation_plans(&plan, &in_local).unwrap());
    assert!(fast_plan.is_none());
    assert_eq!(lines, [(Level::Note, NO_FAST.to_owned())]);
}

/// A `--model-file` whose own folder holds the tokenizer passes the
/// primary check everywhere; a folder whose near-exact reread has no
/// tokenizer of its own (neither file, or `tokenizer.json` alone) is passed
/// over, naming the reread's folder and files, for one where it has.
/// `--model DIR` is used as it is, and the run fails there on the same.
#[test]
fn a_reread_without_its_tokenizer_moves_the_lookup_to_the_cache() {
    let temp = Temp::new();
    let (local, cache, beside) = (temp.local(), temp.cache(), temp.beside());
    let file = packed(&beside, Mode::Fast);
    tokenizer(&beside, true);
    packed(&local, Mode::NearExact);
    packed(&cache, Mode::NearExact);
    tokenizer(&cache, true);
    let request = ModelRequest {
        model_file: Some(&file),
        ..ModelRequest::default()
    };
    let in_local = ModelRequest {
        model_dir: &local,
        ..request.clone()
    };
    let plan = resolve_weights(&in_local).unwrap();
    for (half, lacks) in [
        (false, "tokenizer.json and tokenizer_config.json"),
        (true, "tokenizer_config.json"),
    ] {
        if half {
            tokenizer(&local, false);
        }
        let reason = format!(
            "--escalate needs the tokenizer of its near-exact model: {} lacks {lacks}, which recognition reads",
            local.display()
        );
        let (lookup, _) = temp.look(&request, Mode::Fast, true);
        assert_eq!((&lookup.dir, lookup.found), (&cache, Found::Cache));
        assert_eq!(lookup.passed.len(), 1);
        assert_eq!((&lookup.passed[0].dir, &lookup.passed[0].reason), (&local, &reason));
        assert_eq!(format!("{:#}", escalation_plans(&plan, &in_local).unwrap_err()), reason);
    }
    // No folder serves: the error is the reread's, not the --model-file's
    // missing tokenizer.
    fs::remove_dir_all(&cache).unwrap();
    let (lookup, _) = temp.look(&request, Mode::Fast, true);
    assert_eq!(lookup.found, Found::None);
    let message = unserved(&lookup);
    assert!(
        message.starts_with(&format!(
            "--escalate needs a near-exact model: no near-exact model in {}",
            beside.display()
        )),
        "{message}"
    );
}

/// A folder that holds the `--model-file`'s tokenizer but cannot serve its
/// rereads is not reported as one that lacks the tokenizer.
#[test]
fn a_folder_with_the_tokenizer_is_not_said_to_lack_it() {
    let temp = Temp::new();
    let (local, beside) = (temp.local(), temp.beside());
    let file = packed(&beside, Mode::Fast);
    tokenizer(&local, true);
    let request = ModelRequest {
        model_file: Some(&file),
        ..ModelRequest::default()
    };
    let (lookup, _) = temp.look(&request, Mode::Fast, true);
    assert_eq!(lookup.found, Found::None);
    let message = unserved(&lookup);
    assert!(
        message.starts_with(&format!(
            "--escalate needs a near-exact model: no near-exact model in {}",
            local.display()
        )),
        "{message}"
    );
    let (lookup, _) = temp.look(&request, Mode::Fast, false);
    assert_eq!((&lookup.dir, lookup.found), (&local, Found::Local));
}

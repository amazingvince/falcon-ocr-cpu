//! Tests that what the lookup says fits the request it says it to: advice
//! the request can follow ([`Lookup::unloadable`], [`Lookup::resolve`]),
//! and the files `doctor` counts for a `--model-file`. The folders are temporary ones, never the
//! real cache folder.
use std::path::Path;

use anyhow::anyhow;

use super::{Command, Folders, Found, Lookup, ProbeError, Reads, find, tests::stand_in_plan};
use crate::{
    auto::{FolderFile, MissingModel, Mode, ModelRequest},
    cli::fetch::{self, REVISION},
    published::quoted,
    quant::{Kv, Profile, Weights},
};

/// A command that never downloads points to the recognition that
/// downloads the files it lists, those of its mode.
#[test]
fn a_command_that_never_downloads_names_the_recognition_of_its_mode() {
    let temp = tempfile::tempdir().unwrap();
    let (local, cache) = (temp.path().join("local"), temp.path().join("cache"));
    for (mode, recognition) in [
        (Mode::Unified, "focr <image>"),
        (Mode::NearExact, "focr --mode near-exact <image>"),
        (Mode::Fast, "focr --mode fast <image>"),
        (Mode::W4, "focr --mode w4 <image>"),
    ] {
        let folders = Folders {
            explicit: None,
            beside: None,
            local: &local,
            cache: Some(&cache),
        };
        let mut lookup = find(
            folders,
            mode,
            fetch::files_for(mode),
            Reads::Published,
            Ok(true),
            |dir: &Path| {
                Err(ProbeError::Model(MissingModel {
                    mode: Some(mode),
                    dir: dir.to_path_buf(),
                }))
            },
        );
        lookup.downloader = true;
        lookup.command = Command::Other("inspect");
        let message = format!("{:#}", lookup.resolve(&ModelRequest::default()).unwrap_err());
        assert!(
            message.contains(&format!(
                "(recognition, {recognition}, downloads the model files on first use); fetch "
            )),
            "{message}"
        );
    }
}

/// `doctor` counts the files of the mode whose packed file holds a
/// `--model-file`'s weights, whatever cache `--kv-cache` gives the profile
/// that runs.
#[test]
fn a_packed_file_s_weights_name_the_files_doctor_counts() {
    for mode in [Mode::Exact, Mode::NearExact, Mode::Fast, Mode::W4] {
        assert_eq!(Mode::of_weights(mode.profile(false).weights), Some(mode));
    }
    let research = Profile::new(Weights::Int8, Kv::Q8Rot);
    assert_eq!(Mode::of_profile(research), None);
    assert_eq!(Mode::of_weights(research.weights), Some(Mode::Fast));
}

/// A `--model-file` whose tokenizer comes from the cache folder never
/// downloads, so a cached tokenizer file that does not load gets the
/// command that fetches the two tokenizer files into the cache folder, with
/// a downloader or without, online or not; the published files would
/// download again.
#[test]
fn a_model_file_s_cached_tokenizer_is_fetched_again_by_hand() {
    let temp = tempfile::tempdir().unwrap();
    let (local, cache, beside) = (
        temp.path().join("local"),
        temp.path().join("cache"),
        temp.path().join("beside"),
    );
    let look = |reads: Reads| -> Lookup {
        let folders = Folders {
            explicit: None,
            beside: Some(&beside),
            local: &local,
            cache: Some(&cache),
        };
        let mut lookup = find(folders, Mode::Fast, Vec::new(), reads, Ok(true), |dir: &Path| {
            if dir == cache {
                Ok(stand_in_plan(dir))
            } else {
                Err(ProbeError::Broken(anyhow!("no model")))
            }
        });
        lookup.downloader = true;
        lookup
    };
    let broken = || FolderFile::mark(&cache, anyhow!("tokenizer.json: EOF"));
    let start = format!(
        "loading the model from {}, focr's download folder: tokenizer.json: EOF; pass --model DIR to read another \
         folder, or ",
        cache.display()
    );
    let mut lookup = look(Reads::ModelFile);
    assert_eq!(lookup.found, Found::Cache);
    let by_hand = format!(
        "{start}delete that file and fetch it again with: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu \
         tokenizer.json tokenizer_config.json --revision {REVISION} --local-dir {}",
        quoted(&cache)
    );
    for (downloader, offline) in [(true, None), (false, None), (true, Some("--offline".to_owned()))] {
        lookup.downloader = downloader;
        lookup.offline = offline;
        assert_eq!(format!("{:#}", lookup.unloadable(broken())), by_hand);
    }
    let lookup = look(Reads::Published);
    assert_eq!(
        format!("{:#}", lookup.unloadable(broken())),
        format!("{start}delete that file so that recognition downloads it again")
    );
}

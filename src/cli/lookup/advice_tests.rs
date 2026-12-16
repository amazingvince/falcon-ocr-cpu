//! Tests that what the lookup advises can be followed by the request that
//! gets the advice ([`Lookup::unloadable`]). The folders are temporary
//! ones, never the real cache folder.
use std::path::Path;

use anyhow::anyhow;

use super::{Folders, Found, Lookup, Reads, find};
use crate::{
    auto::{FolderFile, Mode},
    cli::fetch::{REVISION, quoted},
};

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
        let mut lookup = find(folders, Mode::Fast, Vec::new(), reads, true, |dir: &Path| {
            if dir == cache { Ok(()) } else { Err(anyhow!("no model")) }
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

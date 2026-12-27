//! What a lookup error says about downloading, which depends on the `download`
//! Cargo feature: a build with it says what rules a download out or what
//! recognition would download, and a build without it says that it has no
//! downloader, whatever the reason. The test files that include it each use
//! part of it.
#![allow(dead_code)]

/// Whether this build of `focr` has the downloader (the `download` feature).
pub(crate) const DOWNLOADER: bool = cfg!(feature = "download");

/// What a lookup says in a build without the downloader, in place of any
/// reason that a download does not happen.
pub(crate) const NO_DOWNLOADER: &str = "this build of focr has no downloader (it was built without the `download` \
                                        feature)";

/// How a lookup says that `offline` (`--offline`, or the config file's
/// `offline = true`) rules out downloading `files`.
pub(crate) fn rules_out(offline: &str, files: &str) -> String {
    if DOWNLOADER {
        format!("{offline} rules out downloading {files}")
    } else {
        NO_DOWNLOADER.to_owned()
    }
}

/// How a lookup says that recognition, described by `recognition` (for
/// example `with these options`), downloads the files.
pub(crate) fn downloads(recognition: &str) -> String {
    if DOWNLOADER {
        format!("recognition {recognition} downloads")
    } else {
        NO_DOWNLOADER.to_owned()
    }
}

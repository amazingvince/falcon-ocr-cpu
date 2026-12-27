//! Paths in JSON records as text (`#[serde(serialize_with = ...)]`): a path
//! that is not valid UTF-8, which Unix allows, is written with U+FFFD in
//! place of what does not decode, where serde's own `Path` impl would fail
//! the whole record.
use std::path::{Path, PathBuf};

use serde::Serializer;

/// Serialize `path` as its lossy text.
pub(crate) fn path<S: Serializer>(path: &Path, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&path.to_string_lossy())
}

/// Serialize `path` as its lossy text, or null.
pub(crate) fn option<S: Serializer>(path: &Option<PathBuf>, serializer: S) -> Result<S::Ok, S::Error> {
    match path {
        Some(path) => serializer.serialize_some(&*path.to_string_lossy()),
        None => serializer.serialize_none(),
    }
}

/// Serialize `paths` as a list of their lossy texts.
pub(crate) fn list<S: Serializer>(paths: &[PathBuf], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(paths.iter().map(|path| path.to_string_lossy()))
}

//! File fixtures shared by CLI tests.
use std::{
    fs,
    path::{Path, PathBuf},
};

/// Write a fixture and return its path, creating parent folders.
pub(crate) fn write_file(base: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = base.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

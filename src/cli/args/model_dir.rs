//! The value of `--model` and of the config file's `model`.
use std::{ffi::OsString, path::PathBuf};

use clap::builder::{OsStringValueParser, TypedValueParser};

/// The value of `--model`: a directory, or the lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ModelDir {
    /// `auto`: look in ./artifacts/model, then the per-user cache folder.
    Auto,
    /// This directory, used as it is.
    Dir(PathBuf),
}

impl ModelDir {
    /// `auto`, or else a directory of any encoding; an empty value names
    /// none, and is refused.
    pub(crate) fn from_os(value: OsString) -> Result<Self, &'static str> {
        if value.is_empty() {
            return Err("an empty path names no folder; give a folder or auto");
        }
        Ok(if value == "auto" {
            Self::Auto
        } else {
            Self::Dir(value.into())
        })
    }

    /// The parser of `--model`, which reads the value as the native string
    /// it is, so that a folder whose path is not UTF-8 is a folder.
    pub(crate) fn parser() -> impl TypedValueParser<Value = Self> {
        OsStringValueParser::new().try_map(Self::from_os)
    }
}

impl std::str::FromStr for ModelDir {
    type Err = &'static str;

    /// [`ModelDir::from_os`] of text, which the config file's reader gives
    /// for `model` (a path in a TOML file is text).
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::from_os(value.into())
    }
}

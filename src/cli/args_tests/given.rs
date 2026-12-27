//! [`given_values`], which reads one option's values from the raw command
//! line, as the command that owns the option reads them.
use std::{ffi::OsString, path::PathBuf};

use clap::{ColorChoice, CommandFactory};

use super::Cli;
use crate::cli::args::given_values;

/// [`given_values`] of the option `id` from `focr` followed by `arguments`.
fn given<T>(arguments: &[&str], id: &str) -> Result<Vec<T>, clap::Error>
where
    T: std::any::Any + Clone + Send + Sync + 'static,
{
    let mut command = Cli::command();
    command.build();
    let args: Vec<OsString> = std::iter::once("focr")
        .chain(arguments.iter().copied())
        .map(Into::into)
        .collect();
    given_values(&command, &args, id)
}

/// `--color` overrides itself, so of two values the later is the one.
#[test]
fn the_last_of_a_repeated_color_is_the_one_given() {
    for (arguments, expected) in [
        (&["--color", "never", "--color", "always"][..], ColorChoice::Always),
        (&["--color", "always", "--color", "never"], ColorChoice::Never),
        (&["--color=always", "p.png", "--color=never"], ColorChoice::Never),
        (
            &["--color", "never", "doctor", "--color", "always"],
            ColorChoice::Always,
        ),
    ] {
        let colors = given::<ColorChoice>(arguments, "color").unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert_eq!(colors, [expected], "{arguments:?}");
    }
    assert_eq!(given::<ColorChoice>(&["p.png"], "color").unwrap(), []);
}

/// A value the option's parser refuses is clap's usage error.
#[test]
fn a_refused_color_is_clap_s_error() {
    let error = given::<ColorChoice>(&["--color", "bogus"], "color").unwrap_err();
    assert!(
        error.to_string().contains("invalid value 'bogus' for '--color"),
        "{error}"
    );
}

/// `--config` is related to `--no-config`, which the probe has to know, or
/// has to leave out of account, without failing; two files are one, the
/// later.
#[test]
fn the_config_files_given_are_read_without_their_partner() {
    for (arguments, expected) in [
        (&["--config", "a.toml"][..], &["a.toml"][..]),
        (&["--config", "a.toml", "--config", "b.toml"], &["b.toml"]),
        (&["--config=a.toml", "doctor", "--config", "b.toml"], &["b.toml"]),
        (&["--no-config", "--config", "a.toml"], &["a.toml"]),
        (&["--config", "a.toml", "--no-config"], &["a.toml"]),
        (&["--no-config"], &[]),
    ] {
        let files = given::<PathBuf>(arguments, "config").unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert_eq!(
            files,
            expected.iter().map(PathBuf::from).collect::<Vec<_>>(),
            "{arguments:?}"
        );
    }
}

/// The options that collect values keep every one, from both sides of a
/// subcommand, and the subcommand that owns an option is found.
#[test]
fn tune_and_keep_fp32_keep_every_value_from_both_sides() {
    assert_eq!(
        given::<String>(
            &["--tune", "phases=1", "eval", "--tune", "draft-kv=f32", "doctor"],
            "tune"
        )
        .unwrap(),
        ["phases=1", "draft-kv=f32"]
    );
    assert_eq!(
        given::<String>(
            &[
                "eval",
                "--keep-fp32",
                "a",
                "--keep-fp32",
                "b,c",
                "doctor",
                "--keep-fp32",
                "d"
            ],
            "keep_fp32"
        )
        .unwrap(),
        ["a", "b", "c", "d"]
    );
}

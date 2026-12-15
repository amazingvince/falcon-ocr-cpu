//! Unit tests for the shape of the `focr` command line ([`parse`]): the two
//! forms of recognition, subcommand names that are images, and the usage
//! errors clap cannot detect by itself.
use std::path::PathBuf;

use clap::{CommandFactory, error::ErrorKind};

use super::args::{Action, Cli, ProductCommand, RunArgs, parse, subcommand_tip};
use crate::Mode;

/// [`parse`] of `focr` followed by `arguments`.
fn focr(arguments: &[&str]) -> Result<(Cli, Action), clap::Error> {
    parse(std::iter::once("focr").chain(arguments.iter().copied()))
}

/// The flags, `run` arguments and bareness of a recognition command line.
fn recognition(arguments: &[&str]) -> (Cli, RunArgs, bool) {
    match focr(arguments) {
        Ok((
            cli,
            Action::Product {
                command: ProductCommand::Run(run),
                bare,
            },
        )) => (cli, run, bare),
        Ok(_) => panic!("{arguments:?} is not recognition"),
        Err(error) => panic!("{arguments:?}: {error}"),
    }
}

/// The kind and message of the error `arguments` give.
fn usage_error(arguments: &[&str]) -> (ErrorKind, String) {
    match focr(arguments) {
        Ok(_) => panic!("{arguments:?} parsed"),
        Err(error) => (error.kind(), error.to_string()),
    }
}

/// `names` as paths.
fn paths(names: &[&str]) -> Vec<PathBuf> {
    names.iter().map(PathBuf::from).collect()
}

/// clap's consistency checks of the definition (ids, groups, requirements,
/// globals). clap compiles them out of release builds, so run the CLI tests
/// once in a debug build (`cargo test --locked --lib cli::`) to exercise
/// them.
#[test]
fn the_definition_passes_clap_debug_asserts() {
    Cli::command().debug_assert();
}

#[test]
fn page_images_without_a_subcommand_run_recognition() {
    let (_, run, bare) = recognition(&["page.png"]);
    assert!(bare);
    assert_eq!(run.images, paths(&["page.png"]));
    let (_, run, bare) = recognition(&["run", "page.png"]);
    assert!(!bare);
    assert_eq!(run.images, paths(&["page.png"]));
    // --list alone is an input.
    let (_, run, bare) = recognition(&["--list", "pages.txt"]);
    assert!(bare && run.images.is_empty());
    assert_eq!(run.list, Some(PathBuf::from("pages.txt")));
}

#[test]
fn global_flags_go_before_or_after_run_or_the_images() {
    for arguments in [
        &[
            "--model",
            "m",
            "--mode",
            "fast",
            "--threads",
            "4",
            "run",
            "p.png",
            "--max-new-tokens",
            "8",
        ][..],
        &[
            "run",
            "p.png",
            "--model",
            "m",
            "--mode",
            "fast",
            "--threads",
            "4",
            "--max-new-tokens",
            "8",
        ],
        &[
            "--model",
            "m",
            "--mode",
            "fast",
            "p.png",
            "--threads",
            "4",
            "--max-new-tokens",
            "8",
        ],
        &[
            "p.png",
            "--max-new-tokens",
            "8",
            "--model",
            "m",
            "--threads",
            "4",
            "--mode",
            "fast",
        ],
    ] {
        let (cli, run, _) = recognition(arguments);
        assert_eq!(cli.model.dir, PathBuf::from("m"), "{arguments:?}");
        assert_eq!(cli.product.mode, Some(Mode::Fast), "{arguments:?}");
        assert_eq!(cli.runner.threads, Some(4), "{arguments:?}");
        assert_eq!(run.images, paths(&["p.png"]), "{arguments:?}");
        assert_eq!(run.max_new_tokens, Some(8), "{arguments:?}");
    }
}

#[test]
fn a_subcommand_name_after_an_image_or_dashes_or_as_a_value_is_not_a_subcommand() {
    // A positional that is collecting values takes the next word as a page.
    let (_, run, bare) = recognition(&["a.png", "doctor"]);
    assert!(bare);
    assert_eq!(run.images, paths(&["a.png", "doctor"]));
    for (arguments, image) in [(&["--", "doctor"][..], "doctor"), (&["./doctor"], "./doctor")] {
        let (_, run, bare) = recognition(arguments);
        assert!(bare, "{arguments:?}");
        assert_eq!(run.images, paths(&[image]), "{arguments:?}");
    }
    // A flag's value is never a subcommand.
    let (_, run, _) = recognition(&["--output", "run", "p.png"]);
    assert_eq!(run.output, Some(PathBuf::from("run")));
    assert_eq!(run.images, paths(&["p.png"]));
}

#[test]
fn recognition_options_before_a_subcommand_are_refused_by_name() {
    for (arguments, flag, subcommand) in [
        (&["--list", "p.txt", "doctor"][..], "--list", "doctor"),
        (&["--text", "doctor"], "--text", "doctor"),
        (
            &["--max-new-tokens", "8", "--list", "p.txt", "run", "p.png"],
            "--max-new-tokens",
            "run",
        ),
        (&["--output", "o.jsonl", "eval", "doctor"], "--output", "eval"),
    ] {
        let (kind, message) = usage_error(arguments);
        assert_eq!(kind, ErrorKind::ArgumentConflict, "{arguments:?}");
        let expected = format!("{flag} is a recognition option and cannot precede the {subcommand} subcommand");
        assert!(message.contains(&expected), "{message}");
    }
}

#[test]
fn product_flags_under_eval_and_kv_cache_outside_run_and_doctor_are_refused() {
    for (arguments, expected) in [
        (
            &["eval", "--mode", "fast", "doctor"][..],
            "--mode applies to the product commands",
        ),
        (
            &["--kv-cache", "q8", "eval", "doctor"],
            "--kv-cache applies to the product commands",
        ),
        (
            &["eval", "doctor", "--allow-rtn"],
            "--allow-rtn applies to the product commands",
        ),
        (&["--kv-cache", "q8", "inspect"], "--kv-cache applies to run and doctor"),
    ] {
        let (kind, message) = usage_error(arguments);
        assert_eq!(kind, ErrorKind::ArgumentConflict, "{arguments:?}");
        assert!(message.contains(expected), "{message}");
    }
    // --kv-cache goes with recognition in either form, and with doctor.
    for arguments in [
        &["--kv-cache", "q8", "p.png"][..],
        &["--kv-cache", "q8", "run", "p.png"],
        &["--kv-cache", "q8", "doctor"],
    ] {
        if let Err(error) = focr(arguments) {
            panic!("{arguments:?}: {error}");
        }
    }
}

#[test]
fn no_input_names_the_missing_images() {
    for arguments in [&[][..], &["--model", "m"], &["--mode", "fast", "--threads", "2"]] {
        let (kind, message) = usage_error(arguments);
        assert_eq!(kind, ErrorKind::MissingRequiredArgument, "{arguments:?}");
        assert!(message.contains("<IMAGES>"), "{message}");
    }
    // A subcommand needs no images.
    assert!(matches!(
        focr(&["doctor"]),
        Ok((
            _,
            Action::Product {
                command: ProductCommand::Doctor(_),
                bare: false
            }
        ))
    ));
}

#[test]
fn both_executables_print_the_same_version_and_help() {
    let output = |program: &str, flag: &str| match parse([program, flag]) {
        Ok(_) => panic!("{program} {flag} parsed"),
        Err(error) => (error.kind(), error.to_string()),
    };
    let version = output("focr", "--version");
    assert_eq!(version.0, ErrorKind::DisplayVersion);
    assert_eq!(output("falcon-ocr", "--version"), version);
    let help = output("focr", "--help");
    assert_eq!(help.0, ErrorKind::DisplayHelp);
    assert!(
        help.1
            .contains("Usage: focr [OPTIONS] [IMAGES]...\n       focr [OPTIONS] <COMMAND>")
    );
    assert_eq!(output("falcon-ocr", "--help"), help);
}

#[test]
fn a_missing_bare_word_gets_a_subcommand_tip() {
    let tip = |arguments: &[&str]| subcommand_tip(&recognition(arguments).1);
    let similar = tip(&["doctr"]).unwrap();
    assert!(
        similar.contains("no file named 'doctr'") && similar.contains("similar subcommand exists: 'doctor'"),
        "{similar}"
    );
    let other = tip(&["frobnicate"]).unwrap();
    assert!(
        other.contains("subcommands are doctor, inspect, pack, run, trace, eval"),
        "{other}"
    );
    // A path, a file name with an extension, a second input or --list: none.
    for arguments in [
        &["scans/doctr"][..],
        &["doctr.png"],
        &["doctr", "page.png"],
        &["--list", "pages.txt", "doctr"],
    ] {
        assert_eq!(tip(arguments), None, "{arguments:?}");
    }
}

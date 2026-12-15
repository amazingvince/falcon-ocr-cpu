//! Unit tests for the shape of the `focr` command line ([`parse`]): the two
//! forms of recognition, subcommand names that are images, and the usage
//! errors clap cannot detect by itself.
use std::path::PathBuf;

use clap::{CommandFactory, error::ErrorKind};

use super::{
    args::{Action, Cli, Format, ProductCommand, RunArgs, parse, parse_with, subcommand_tip},
    input::StdinKind,
};
use crate::Mode;

/// [`parse_with`] of `focr` followed by `arguments`, with `stdin` as stdin.
fn focr_with(arguments: &[&str], stdin: StdinKind) -> Result<(Cli, Action), clap::Error> {
    parse_with(std::iter::once("focr").chain(arguments.iter().copied()), || stdin)
}

/// [`parse`] of `focr` followed by `arguments`, run from a terminal.
fn focr(arguments: &[&str]) -> Result<(Cli, Action), clap::Error> {
    focr_with(arguments, StdinKind::Terminal)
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
        (&["--records", "r.jsonl", "doctor"], "--records", "doctor"),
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

/// `--text` and `--json` go before or after any subcommand; on one side the
/// last one wins, and on both sides they are a usage error.
#[test]
fn text_and_json_are_one_global_pair() {
    let format = |arguments: &[&str], default: Format| match focr(arguments) {
        Ok((cli, _)) => cli.ui.format(default),
        Err(error) => panic!("{arguments:?}: {error}"),
    };
    for (arguments, expected) in [
        (&["p.png"][..], Format::Text),
        (&["--json", "p.png"], Format::Json),
        (&["p.png", "--json"], Format::Json),
        (&["run", "p.png", "--json"], Format::Json),
        (&["--json", "run", "p.png"], Format::Json),
        (&["--json", "p.png", "--text"], Format::Text),
        (&["--text", "p.png", "--json"], Format::Json),
        (&["--json", "--json", "p.png"], Format::Json),
        (&["doctor"], Format::Text),
        (&["--json", "doctor"], Format::Json),
        (&["doctor", "--json"], Format::Json),
        (&["--text", "doctor"], Format::Text),
        (&["doctor", "--json", "--text"], Format::Text),
    ] {
        assert_eq!(format(arguments, Format::Text), expected, "{arguments:?}");
    }
    // `eval doctor` defaults to JSON and takes --text on either side.
    assert_eq!(format(&["eval", "doctor"], Format::Json), Format::Json);
    for arguments in [&["--text", "eval", "doctor"][..], &["eval", "doctor", "--text"]] {
        assert_eq!(format(arguments, Format::Json), Format::Text, "{arguments:?}");
    }
    for arguments in [
        &["--json", "run", "p.png", "--text"][..],
        &["--text", "doctor", "--json"],
        &["--json", "eval", "doctor", "--text"],
    ] {
        let (kind, message) = usage_error(arguments);
        assert_eq!(kind, ErrorKind::ArgumentConflict, "{arguments:?}");
        assert!(
            message.contains("--text and --json were given on both sides"),
            "{message}"
        );
    }
}

#[test]
fn output_flags_take_their_shapes() {
    let (_, run, _) = recognition(&["p.png", "-o", "out.txt", "--records", "r.jsonl", "--resume"]);
    assert_eq!(run.output, Some(PathBuf::from("out.txt")));
    assert_eq!(run.records, Some(PathBuf::from("r.jsonl")));
    assert!(run.resume);
    let (_, run, _) = recognition(&["run", "p.png", "--output-dir", "pages"]);
    assert_eq!(run.output_dir, Some(PathBuf::from("pages")));
    // --resume reads the records file; -o and --output-dir are two displays.
    for (arguments, kind, expected) in [
        (
            &["p.png", "--resume"][..],
            ErrorKind::MissingRequiredArgument,
            "--records",
        ),
        (
            &["p.png", "-o", "a.txt", "--output-dir", "d"],
            ErrorKind::ArgumentConflict,
            "--output-dir",
        ),
        (&["p.png", "--progress"], ErrorKind::UnknownArgument, "--progress"),
    ] {
        let (actual, message) = usage_error(arguments);
        assert_eq!(actual, kind, "{arguments:?}: {message}");
        assert!(message.contains(expected), "{message}");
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
fn no_input_reads_a_piped_stdin_and_is_a_usage_error_otherwise() {
    let bare = [
        &[][..],
        &["--model", "m"],
        &["--mode", "fast", "--threads", "2"],
        &["--json"],
    ];
    for arguments in bare
        .into_iter()
        .chain([&["run"][..], &["run", "--max-new-tokens", "8"]])
    {
        // A terminal, `/dev/null` or a closed stdin is never read unasked.
        for stdin in [StdinKind::Terminal, StdinKind::Nothing] {
            let error = match focr_with(arguments, stdin) {
                Ok(_) => panic!("{arguments:?} parsed with {stdin:?}"),
                Err(error) => error,
            };
            assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument, "{arguments:?}");
            let message = error.to_string();
            assert!(
                message.contains("no input: give page images or --list FILE"),
                "{message}"
            );
            assert!(message.contains("`focr < page.png`"), "{message}");
        }
        // Piped or redirected data stands for `-`.
        let Ok((
            _,
            Action::Product {
                command: ProductCommand::Run(run),
                ..
            },
        )) = focr_with(arguments, StdinKind::Data)
        else {
            panic!("{arguments:?} is not recognition");
        };
        assert_eq!(run.images, paths(&["-"]), "{arguments:?}");
    }
    // Stdin is asked about only when no input is given.
    let never = || -> StdinKind { panic!("stdin was asked about") };
    for arguments in [
        &["p.png"][..],
        &["-"],
        &["--list", "-"],
        &["run", "--list", "l.txt"],
        &["doctor"],
    ] {
        assert!(parse_with(std::iter::once("focr").chain(arguments.iter().copied()), never).is_ok());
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

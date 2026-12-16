//! Unit tests for the shape of the `focr` command line ([`parse`]): the two
//! forms of recognition, subcommand names that are images, and the usage
//! errors clap cannot detect by itself. The values each option takes are
//! in `ranges.rs`.
use std::path::{Path, PathBuf};

use clap::{ColorChoice, CommandFactory, Parser, error::ErrorKind};

use super::{
    args::{Action, Cli, EXAMPLES, Format, ModelDir, ProductCommand, given_last, parse, parse_with, subcommand_tip},
    input::StdinKind,
    run_args::RunArgs,
};
use crate::Mode;

mod given;
mod model_dir;
mod ranges;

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
/// globals). clap compiles them only with debug assertions, so a release
/// run (tools/check.sh, CI) reports this test as ignored rather than as
/// passed; a debug run of the CLI tests (`cargo test --locked --lib cli::`)
/// exercises it.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "clap checks its definition only with debug assertions: run `cargo test --locked --lib cli::`"
)]
fn the_definition_passes_clap_debug_asserts() {
    Cli::command().debug_assert();
}

/// The help `arguments` print (`-h` or `--help`, after a subcommand or not),
/// without styles.
fn help(arguments: &[&str]) -> String {
    match focr(arguments) {
        Ok(_) => panic!("{arguments:?} parsed"),
        Err(error) if error.kind() == ErrorKind::DisplayHelp => error.to_string(),
        Err(error) => panic!("{arguments:?}: {error}"),
    }
}

/// The section headings of `help`, in order: the lines that start a section.
fn headings(help: &str) -> Vec<&str> {
    help.lines()
        .filter(|line| !line.starts_with(' ') && line.ends_with(':'))
        .collect()
}

/// The long flags `help` lists as options (not those its sentences name).
fn listed(help: &str) -> Vec<&str> {
    help.lines()
        .map(str::trim_start)
        .filter(|line| line.starts_with('-'))
        .filter_map(|line| line.split([' ', ',', '[', '=']).find(|word| word.starts_with("--")))
        .collect()
}

#[test]
fn help_groups_the_options_under_pinned_headings() {
    let short = [
        "Commands:",
        "Arguments:",
        "Options:",
        "Input:",
        "Output:",
        "Model:",
        "Mode:",
        "Display:",
        "Examples:",
    ];
    assert_eq!(headings(&help(&["-h"])), short);
    let long = [
        "Commands:",
        "Arguments:",
        "Options:",
        "Input:",
        "Output:",
        "Recognition:",
        "Long runs:",
        "Performance:",
        "Model:",
        "Mode:",
        "Display:",
        "Config file:",
        "Examples:",
    ];
    assert_eq!(headings(&help(&["--help"])), long);
    // Under `eval`, its own options first; its about text says that it
    // refuses the flags under Mode.
    let eval = [
        "Commands:",
        "Options:",
        "Profile:",
        "Output:",
        "Model:",
        "Mode:",
        "Display:",
        "Performance:",
        "Recognition:",
        "Config file:",
    ];
    let eval_help = help(&["eval", "--help"]);
    assert_eq!(headings(&eval_help), eval);
    // Words, as the terminal's width wraps the lines.
    let words = eval_help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(words.contains("The flags under Mode are refused here."), "{eval_help}");
    assert_eq!(
        headings(&help(&["run", "-h"])),
        [
            "Arguments:",
            "Options:",
            "Input:",
            "Output:",
            "Model:",
            "Mode:",
            "Display:"
        ]
    );
}

#[test]
fn short_help_leaves_the_tuning_options_to_long_help() {
    let (short, long) = (help(&["-h"]), help(&["--help"]));
    let (short, long) = (listed(&short), listed(&long));
    for everyday in [
        "--list",
        "--clipboard",
        "--output",
        "--output-dir",
        "--json",
        "--model",
        "--mode",
        "--quiet",
    ] {
        assert!(short.contains(&everyday), "{everyday} not in -h: {short:?}");
    }
    for tuning in [
        "--threads",
        "--speculate",
        "--max-dimension",
        "--records",
        "--keep-going",
        "--escalate",
        "--model-file",
        "--no-quiet",
        "--config",
    ] {
        assert!(!short.contains(&tuning), "{tuning} in -h");
        assert!(long.contains(&tuning), "{tuning} not in --help: {long:?}");
    }
    for hidden in ["--exp", "--tune", "--cache-layout", "--kv-cache"] {
        assert!(!long.contains(&hidden), "{hidden} in --help");
    }
}

#[test]
fn every_example_in_the_help_parses_and_is_shown() {
    for (example, _) in EXAMPLES {
        // `< FILE` is the shell's: stdin then holds data.
        let mut words: Vec<&str> = example.split_whitespace().collect();
        let stdin = match words.iter().position(|word| *word == "<") {
            Some(at) => {
                words.drain(at..at + 2);
                StdinKind::Data
            }
            None => StdinKind::Terminal,
        };
        assert!(Cli::try_parse_from(words.iter().copied()).is_ok(), "{example}");
        assert!(focr_with(&words[1..], stdin).is_ok(), "{example}");
    }
    for help in [help(&["-h"]), help(&["--help"])] {
        let examples = help.split_once("\nExamples:\n").map(|(_, examples)| examples);
        let examples = examples.expect("an Examples section");
        assert_eq!(examples.lines().count(), EXAMPLES.len());
        for ((example, what), line) in EXAMPLES.iter().zip(examples.lines()) {
            assert!(line.trim_start().starts_with(example) && line.ends_with(what), "{line}");
        }
    }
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
        assert_eq!(cli.model.explicit_dir(), Some(Path::new("m")), "{arguments:?}");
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

/// `--text` and `--json` go before or after any subcommand, and the last
/// one wins.
#[test]
fn text_and_json_are_one_global_pair() {
    let format = |arguments: &[&str], default: Format| match focr(arguments) {
        Ok((cli, _)) => cli.ui.given().unwrap_or(default),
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
    // On both sides of a subcommand, in either order.
    for (arguments, expected) in [
        (&["--json", "run", "p.png", "--text"][..], Format::Text),
        (&["--text", "run", "p.png", "--json"], Format::Json),
        (&["--text", "doctor", "--json"], Format::Json),
        (&["--json", "doctor", "--text"], Format::Text),
        (&["--json", "eval", "doctor", "--text"], Format::Text),
        (&["eval", "--text", "doctor", "--json"], Format::Json),
        (&["--text", "--json", "run", "--json", "p.png", "--text"], Format::Text),
    ] {
        assert_eq!(format(arguments, Format::Json), expected, "{arguments:?}");
        let (cli, _) = focr(arguments).unwrap();
        assert!(!(cli.ui.text && cli.ui.json), "{arguments:?}");
    }
}

/// The display flags of `arguments`: `(quiet, verbose)`, the format, and
/// the `-o` file.
fn display(arguments: &[&str]) -> (bool, bool, Format, Option<PathBuf>) {
    let (cli, action) = focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
    let output = match action {
        Action::Product {
            command: ProductCommand::Run(run),
            ..
        } => run.output,
        _ => None,
    };
    let format = cli.ui.given().unwrap_or(Format::Text);
    (cli.display.quiet, cli.display.verbose, format, output)
}

/// Opposite flags on both sides of a subcommand are settled by reading the
/// command line as clap does: a short that takes a value ends its cluster,
/// and its value is no flag; `--` ends the options.
#[test]
fn the_later_of_two_opposite_flags_wins_across_a_subcommand() {
    let (text, json) = (Format::Text, Format::Json);
    let out = |name: &str| Some(PathBuf::from(name));
    for (arguments, expected) in [
        // Both pairs, both sides, both orders.
        (&["-q", "run", "p.png", "-v"][..], (false, true, text, None)),
        (&["-v", "run", "p.png", "-q"], (true, false, text, None)),
        (
            &["--quiet", "--json", "run", "p.png", "--text", "-v"],
            (false, true, text, None),
        ),
        (
            &["-v", "--text", "run", "-q", "p.png", "--json"],
            (true, false, json, None),
        ),
        // `-oq` names the file `q`: the -v before it is the later flag.
        (&["-q", "run", "p.png", "-v", "-oq"], (false, true, text, out("q"))),
        (&["-v", "run", "p.png", "-q", "-ov"], (true, false, text, out("v"))),
        // `-o q`: the value is no flag either.
        (&["-q", "run", "p.png", "-v", "-o", "q"], (false, true, text, out("q"))),
        (
            &["-q", "run", "p.png", "-v", "--output", "q"],
            (false, true, text, out("q")),
        ),
        // A short before the one that takes a value counts.
        (
            &["-v", "run", "p.png", "-qo", "out.txt"],
            (true, false, text, out("out.txt")),
        ),
        (
            &["-q", "run", "p.png", "-qo", "out.txt", "-v"],
            (false, true, text, out("out.txt")),
        ),
        (&["-q", "run", "p.png", "-vo=q"], (false, true, text, out("q"))),
        // After `--` a flag is a page image.
        (&["-v", "run", "-q", "--", "-v"], (true, false, text, None)),
        (&["--json", "run", "--text", "--", "--json"], (false, false, text, None)),
    ] {
        assert_eq!(display(arguments), expected, "{arguments:?}");
    }
    let (_, run, _) = recognition(&["--json", "run", "--text", "--", "--json", "-v"]);
    assert_eq!(run.images, paths(&["--json", "-v"]));
    // A value that would start like a flag is clap's usage error.
    let (_, message) = usage_error(&["p.png", "-o", "-q"]);
    assert!(
        message.contains("a value is required for '--output <FILE>'"),
        "{message}"
    );
}

/// `--model DIR`, `--model=DIR` and `--offline` go on either side of a
/// subcommand, and the folder is no flag to the scan of opposite flags.
#[test]
fn the_model_folder_and_offline_go_on_either_side_of_a_subcommand() {
    for arguments in [
        &["-q", "--model", "m", "--offline", "doctor", "-v"][..],
        &["-q", "--model=m", "doctor", "--offline", "-v"],
        &["--offline", "-q", "doctor", "--model", "m", "-v"],
        &["-q", "doctor", "--model=m", "-v", "--offline"],
        &["-q", "--model", "m", "run", "p.png", "-v", "--offline"],
        &["-q", "run", "p.png", "--model=m", "--offline", "-v"],
        &["--offline", "-q", "p.png", "--model", "m", "-v"],
    ] {
        let (cli, _) = focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert_eq!(cli.model.explicit_dir(), Some(Path::new("m")), "{arguments:?}");
        assert!(cli.model.offline, "{arguments:?}");
        assert_eq!(display(arguments), (false, true, Format::Text, None), "{arguments:?}");
    }
    let (cli, _) = focr(&["doctor"]).unwrap();
    assert_eq!((cli.model.explicit_dir(), cli.model.offline), (None, false));
    assert_eq!(cli.model.dir, None);
}

/// An empty model folder names none: a usage error in either spelling,
/// for every command.
#[test]
fn an_empty_model_folder_is_refused() {
    for arguments in [
        &["--model", "", "doctor"][..],
        &["doctor", "--model="],
        &["--model", "", "p.png"],
        &["eval", "--model=", "doctor"],
    ] {
        let (kind, message) = usage_error(arguments);
        assert_eq!(kind, ErrorKind::ValueValidation, "{arguments:?}");
        let expected =
            "invalid value '' for '--model <DIR|auto>': an empty path names no folder; give a folder or auto";
        assert!(message.contains(expected), "{message}");
    }
}

/// `--offline` and `--no-offline`, and `--config FILE` and `--no-config`,
/// are pairs whose later flag wins on one side of a subcommand or across
/// it; the file named by `--config` is no flag to the scan.
#[test]
fn the_later_of_offline_and_no_offline_and_of_config_and_no_config_wins() {
    let offline = |arguments: &[&str]| {
        let (cli, _) = focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert!(!(cli.model.offline && cli.model.no_offline), "{arguments:?}");
        (cli.model.offline, cli.model.no_offline)
    };
    for (arguments, expected) in [
        (&["doctor"][..], (false, false)),
        (&["--offline", "--no-offline", "doctor"], (false, true)),
        (&["--no-offline", "--offline", "doctor"], (true, false)),
        (&["--offline", "doctor", "--no-offline"], (false, true)),
        (&["--no-offline", "doctor", "--offline"], (true, false)),
        (&["--no-offline", "run", "p.png", "--offline"], (true, false)),
        (&["--offline", "run", "--no-offline", "--", "--offline"], (false, true)),
    ] {
        assert_eq!(offline(arguments), expected, "{arguments:?}");
    }
    let config = |arguments: &[&str]| {
        let (cli, _) = focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert!(!(cli.config.config.is_some() && cli.config.no_config), "{arguments:?}");
        (cli.config.config, cli.config.no_config)
    };
    let file = |name: &str| Some(PathBuf::from(name));
    for (arguments, expected) in [
        (&["doctor"][..], (None, false)),
        (&["--config", "a.toml", "doctor"], (file("a.toml"), false)),
        (&["--config", "a.toml", "--no-config", "doctor"], (None, true)),
        (
            &["--no-config", "--config", "a.toml", "doctor"],
            (file("a.toml"), false),
        ),
        (&["--config", "a.toml", "doctor", "--no-config"], (None, true)),
        (&["--no-config", "doctor", "--config=a.toml"], (file("a.toml"), false)),
        (
            &["--no-config", "run", "--config", "a.toml", "p.png"],
            (file("a.toml"), false),
        ),
        // A file named like the other flag is the value, not the flag.
        (
            &["--no-config", "eval", "--config=--no-config", "doctor"],
            (file("--no-config"), false),
        ),
        (
            &["--config", "x", "run", "--no-config", "--config", "y", "p.png"],
            (file("y"), false),
        ),
        (&["--config=b.toml", "run", "--no-config", "p.png"], (None, true)),
    ] {
        assert_eq!(config(arguments), expected, "{arguments:?}");
    }
}

/// What the global flags of a command line come to once parsed and
/// settled: quiet as the command line gives it, -v, the format, --offline
/// and --no-offline, --config and --no-config, and three plain options.
#[derive(Debug, PartialEq)]
struct Settled {
    quiet: Option<bool>,
    verbose: bool,
    format: Option<Format>,
    offline: (bool, bool),
    config: (Option<PathBuf>, bool),
    color: Option<ColorChoice>,
    threads: Option<usize>,
    model: Option<ModelDir>,
}

/// The [`Settled`] flags of `focr ARGUMENTS`.
fn settled(arguments: &[&str]) -> Settled {
    let (cli, _) = focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
    Settled {
        quiet: cli.display.quiet_given(),
        verbose: cli.display.verbose,
        format: cli.ui.given(),
        offline: (cli.model.offline, cli.model.no_offline),
        config: (cli.config.config, cli.config.no_config),
        color: cli.display.color,
        threads: cli.runner.threads,
        model: cli.model.dir,
    }
}

/// A flag given twice counts once, and an option given twice takes its
/// later value (`alias focr='focr -q'`, then `focr -q page.png`). Each
/// sequence is cut at every flag and put on both sides of `doctor`, of
/// `run p.png` and of a page image, and around both words of `eval doctor`:
/// wherever the cuts fall, the flags settle as on one side, the later of
/// two opposite flags winning.
#[test]
fn a_repeated_flag_counts_once_and_a_repeated_option_takes_its_later_value() {
    let set = |change: &dyn Fn(&mut Settled)| {
        let mut settled = settled(&["doctor"]);
        change(&mut settled);
        settled
    };
    let file = |name: &str| Some(PathBuf::from(name));
    let sequences: Vec<(&[&str], Settled)> = vec![
        (&["-q", "-q"], set(&|s| s.quiet = Some(true))),
        (&["-v", "-v"], set(&|s| (s.quiet, s.verbose) = (Some(false), true))),
        (&["--no-quiet", "--no-quiet"], set(&|s| s.quiet = Some(false))),
        (&["-q", "-v", "-q"], set(&|s| s.quiet = Some(true))),
        (
            &["-v", "-q", "-q", "--no-quiet", "-v"],
            set(&|s| (s.quiet, s.verbose) = (Some(false), true)),
        ),
        (
            &["--no-quiet", "-v", "--no-quiet", "-q"],
            set(&|s| s.quiet = Some(true)),
        ),
        (&["--json", "--json"], set(&|s| s.format = Some(Format::Json))),
        (
            &["--text", "--json", "--json", "--text"],
            set(&|s| s.format = Some(Format::Text)),
        ),
        (&["--offline", "--offline"], set(&|s| s.offline = (true, false))),
        (
            &["--offline", "--no-offline", "--no-offline"],
            set(&|s| s.offline = (false, true)),
        ),
        (&["--no-config", "--no-config"], set(&|s| s.config = (None, true))),
        (
            &["--config", "a", "--no-config", "--no-config"],
            set(&|s| s.config = (None, true)),
        ),
        (
            &["--no-config", "--config=a", "--config", "b"],
            set(&|s| s.config = (file("b"), false)),
        ),
        (
            &["--config", "a", "--config", "b", "--no-config", "--config=c"],
            set(&|s| s.config = (file("c"), false)),
        ),
        (
            &["--color", "never", "--color", "always"],
            set(&|s| s.color = Some(ColorChoice::Always)),
        ),
        (&["--threads", "2", "--threads", "3"], set(&|s| s.threads = Some(3))),
        (
            &["--model", "a", "--model=b"],
            set(&|s| s.model = Some(ModelDir::Dir("b".into()))),
        ),
        (
            &["-q", "--json", "--offline", "-q", "--text", "--offline"],
            set(&|s| (s.quiet, s.format, s.offline) = (Some(true), Some(Format::Text), (true, false))),
        ),
    ];
    for (sequence, expected) in sequences {
        // Where a flag starts, and the end.
        let cuts: Vec<usize> = (0..=sequence.len())
            .filter(|&at| sequence.get(at).is_none_or(|word| word.starts_with('-')))
            .collect();
        for &at in &cuts {
            let (before, after) = sequence.split_at(at);
            for middle in [&["doctor"][..], &["run", "p.png"], &["p.png"]] {
                let arguments = [before, middle, after].concat();
                assert_eq!(settled(&arguments), expected, "{arguments:?}");
            }
            for &until in cuts.iter().filter(|&&until| until >= at) {
                let (between, after) = after.split_at(until - at);
                let arguments = [before, &["eval"], between, &["doctor"], after].concat();
                assert_eq!(settled(&arguments), expected, "{arguments:?}");
            }
        }
    }
}

/// The options that collect values keep every one: --tune and the page
/// images, and --keep-fp32 under `eval`, on both sides of a subcommand in
/// either spelling; --list and -o take one.
#[test]
fn options_that_collect_values_keep_collecting() {
    let (cli, run, _) = recognition(&["--tune", "phases=1", "a.png", "--tune=prefill-profile=1", "b.png"]);
    assert_eq!(cli.runner.tune, ["phases=1", "prefill-profile=1"]);
    assert_eq!(run.images, paths(&["a.png", "b.png"]));
    let (cli, run, _) = recognition(&["run", "a.png", "--tune", "phases=1", "b.png", "--tune", "phases=1"]);
    assert_eq!(cli.runner.tune, ["phases=1", "phases=1"]);
    assert_eq!(run.images, paths(&["a.png", "b.png"]));
    let keep_fp32 = |arguments: &[&str]| match focr(arguments) {
        Ok((_, Action::Eval(eval))) => eval.opts.keep_fp32,
        Ok(_) => panic!("{arguments:?} is not eval"),
        Err(error) => panic!("{arguments:?}: {error}"),
    };
    assert_eq!(
        keep_fp32(&["eval", "--keep-fp32", "a", "--keep-fp32", "b,c", "doctor"]),
        ["a", "b", "c"]
    );
    // Before and after a subcommand, in both spellings: every value, in
    // the order given.
    for arguments in [
        &["--tune", "phases=1", "run", "a.png", "--tune=draft-kv=f32"][..],
        &["--tune=phases=1", "a.png", "--tune", "draft-kv=f32"],
        &["--tune", "phases=1", "doctor", "--tune", "draft-kv=f32"],
        &["--tune=phases=1", "eval", "--tune", "draft-kv=f32", "doctor"],
        &["eval", "--tune", "phases=1", "doctor", "--tune=draft-kv=f32"],
    ] {
        let (cli, _) = focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert_eq!(cli.runner.tune, ["phases=1", "draft-kv=f32"], "{arguments:?}");
    }
    for arguments in [
        &["eval", "--keep-fp32", "a", "doctor", "--keep-fp32=b,c"][..],
        &["eval", "--keep-fp32=a,b", "doctor", "--keep-fp32", "c"],
    ] {
        assert_eq!(keep_fp32(arguments), ["a", "b", "c"], "{arguments:?}");
    }
    // After `--` the option is a page image, and a value spelled like it
    // is the other option's value.
    let (cli, run, _) = recognition(&["--tune", "phases=1", "run", "--tune=draft-kv=f32", "--", "--tune", "x"]);
    assert_eq!(cli.runner.tune, ["phases=1", "draft-kv=f32"]);
    assert_eq!(run.images, paths(&["--tune", "x"]));
    for value in [
        &["run", "p.png", "--output=--tune"][..],
        &["p.png", "-o--tune"],
        &["--config=--tune", "doctor"],
    ] {
        let arguments = [&["--tune", "phases=1"], value, &["--tune", "draft-kv=f32"]].concat();
        let (cli, _) = focr(&arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert_eq!(cli.runner.tune, ["phases=1", "draft-kv=f32"], "{arguments:?}");
    }
    // Only after `=` or in a cluster: on its own it is no value.
    let (_, message) = usage_error(&["--list", "--tune", "phases=1", "p.png"]);
    assert!(message.contains("a value is required for '--list <FILE>'"), "{message}");
    let (_, run, _) = recognition(&["--list", "a.txt", "--list", "b.txt", "-o", "x", "--output", "y"]);
    assert_eq!((run.list, run.output), (Some("b.txt".into()), Some("y".into())));
}

/// An argument that is not UTF-8 is read as clap reads it: a value after
/// `--config=` leaves the flag readable to the scan of opposite flags, as
/// the separate value does, and a short's value ends its cluster.
#[cfg(unix)]
#[test]
fn a_value_that_is_not_utf8_leaves_its_flag_readable() {
    use std::{ffi::OsString, os::unix::ffi::OsStringExt};
    let word = |bytes: &[u8]| OsString::from_vec(bytes.to_vec());
    let parsed = |arguments: &[OsString]| {
        let arguments = std::iter::once(word(b"focr")).chain(arguments.iter().cloned());
        parse_with(arguments, || StdinKind::Terminal).unwrap_or_else(|error| panic!("{error}"))
    };
    let file = word(b"\xffa.toml");
    for arguments in [
        [word(b"--no-config"), word(b"doctor"), word(b"--config=\xffa.toml")].as_slice(),
        &[word(b"--no-config"), word(b"doctor"), word(b"--config"), file.clone()],
        &[
            word(b"--no-config"),
            word(b"eval"),
            word(b"--config=\xffa.toml"),
            word(b"doctor"),
        ],
    ] {
        let (cli, _) = parsed(arguments);
        assert_eq!(cli.config.config, Some(PathBuf::from(&file)), "{arguments:?}");
        assert!(!cli.config.no_config, "{arguments:?}");
    }
    let (cli, action) = parsed(&[word(b"-q"), word(b"run"), word(b"p.png"), word(b"-v"), word(b"-o\xffq")]);
    assert!(cli.display.verbose && !cli.display.quiet);
    let Action::Product {
        command: ProductCommand::Run(run),
        ..
    } = action
    else {
        panic!("not recognition");
    };
    assert_eq!(run.output, Some(PathBuf::from(word(b"\xffq"))));
}

/// [`given_last`] treats a short that takes a value in any command as
/// taking one in every command, which is exact only while no short is a
/// flag in one command and takes a value in another.
#[test]
fn a_short_takes_a_value_in_every_command_or_in_none() {
    fn walk(command: &clap::Command, seen: &mut std::collections::HashMap<char, bool>) {
        for arg in command.get_arguments() {
            if let Some(short) = arg.get_short() {
                let takes = arg.get_action().takes_values();
                assert_eq!(*seen.entry(short).or_insert(takes), takes, "-{short}");
            }
        }
        for subcommand in command.get_subcommands() {
            walk(subcommand, seen);
        }
    }
    let mut command = Cli::command();
    command.build();
    let mut seen = std::collections::HashMap::new();
    walk(&command, &mut seen);
    assert_eq!(seen.get(&'o'), Some(&true));
    assert_eq!(seen.get(&'q'), Some(&false));
    // Direct: the scan is the command's, over the raw arguments.
    let args = |words: &[&str]| -> Vec<std::ffi::OsString> { words.iter().map(Into::into).collect() };
    let ids = ["quiet", "verbose"];
    assert_eq!(given_last(&command, &args(&["focr", "p.png"]), &ids), None);
    assert_eq!(given_last(&command, &args(&["focr", "-qv", "-oqv"]), &ids), Some(1));
    assert_eq!(given_last(&command, &args(&["focr", "-vq", "-o", "-v"]), &ids), Some(0));
    assert_eq!(given_last(&command, &args(&["focr", "-v", "--", "-q"]), &ids), Some(1));
}

#[test]
fn output_flags_take_their_shapes() {
    let (_, run, _) = recognition(&["p.png", "-o", "out.txt", "--records", "r.jsonl"]);
    assert_eq!(run.output, Some(PathBuf::from("out.txt")));
    assert_eq!(run.records, Some(PathBuf::from("r.jsonl")));
    let (_, run, _) = recognition(&[
        "run",
        "p.png",
        "--output-dir",
        "pages",
        "--records",
        "r.jsonl",
        "--resume",
    ]);
    assert_eq!(run.output_dir, Some(PathBuf::from("pages")));
    assert!(run.resume);
    // `-o -` is stdout, as if -o were not given: --resume goes with it.
    for arguments in [&["p.png", "-o", "-"][..], &["run", "p.png", "--output=-"]] {
        assert_eq!(recognition(arguments).1.output, None, "{arguments:?}");
    }
    let (_, run, _) = recognition(&["p.png", "-o", "-", "--records", "r.jsonl", "--resume"]);
    assert_eq!((run.output, run.resume), (None, true));
    // --resume reads the records file, and writes only the pages it reads,
    // which -o would replace the earlier pages with; -o and --output-dir
    // are two displays.
    for (arguments, kind, expected) in [
        (
            &["p.png", "--resume"][..],
            ErrorKind::MissingRequiredArgument,
            "--records",
        ),
        (
            &["p.png", "-o", "out.txt", "--records", "r.jsonl", "--resume"],
            ErrorKind::ArgumentConflict,
            "-o out.txt cannot be used with --resume: a resumed run writes only the pages it reads",
        ),
        (
            &["run", "--resume", "-o", "out.txt", "--records", "r.jsonl", "p.png"],
            ErrorKind::ArgumentConflict,
            "write a file per page with --output-dir DIR, or take every page from the --records file",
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
fn the_help_says_how_inputs_are_read_and_named() {
    let help = help(&["--help"]).split_whitespace().collect::<Vec<_>>().join(" ");
    for sentence in [
        "Whitespace around each line is trimmed, blank lines and lines starting with `#` are skipped",
        "Inputs must differ in that name: `a/p.png` and `b/p.jpg` would both write `p.txt`",
        "Write what stdout would get to FILE instead (`-o -`: stdout)",
        "Inputs match records by their paths as written: `./p.png` is not `p.png`",
    ] {
        assert!(help.contains(sentence), "{sentence:?} is not in {help}");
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
        other.contains("subcommands are run, doctor, inspect, pack, trace, eval"),
        "{other}"
    );
    // A path, a file name with an extension, a second input, --list, or a
    // word after `--` that starts like a flag (no subcommand does): none.
    for arguments in [
        &["scans/doctr"][..],
        &["doctr.png"],
        &["doctr", "page.png"],
        &["--list", "pages.txt", "doctr"],
        &["--", "-o"],
        &["--", "--doctor"],
    ] {
        assert_eq!(tip(arguments), None, "{arguments:?}");
    }
}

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
        "Recognition:",
        "Output:",
        "Model:",
        "Mode:",
        "Display:",
        "Performance:",
        "Config file:",
        "Examples:",
    ];
    assert_eq!(headings(&help(&["--help"])), long);
    let eval = [
        "Commands:",
        "Options:",
        "Profile:",
        "Performance:",
        "Output:",
        "Model:",
        "Mode:",
        "Display:",
        "Recognition:",
        "Config file:",
    ];
    let eval_help = help(&["eval", "--help"]);
    assert_eq!(headings(&eval_help), eval);
    let words = eval_help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        words.contains("The flags under Mode apply only to batch"),
        "{eval_help}"
    );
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
    for everyday in ["--clipboard", "--json", "--model", "--mode", "--quiet"] {
        assert!(short.contains(&everyday), "{everyday} not in -h: {short:?}");
    }
    for tuning in [
        "--threads",
        "--speculate",
        "--max-dimension",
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
    for removed in [
        "--list",
        "--output",
        "--output-dir",
        "--records",
        "--resume",
        "--keep-going",
        "--adaptive",
        "--no-crop-margins",
        "--pipeline",
        "--prefill-threads",
        "--escalate",
        "--batch-size",
        "--document-drafts",
    ] {
        assert!(!long.contains(&removed), "{removed} in --help");
    }
    assert!(!help(&["-h"]).contains("  -o "), "-o in -h");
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
fn one_image_without_a_subcommand_runs_recognition() {
    let (_, run, bare) = recognition(&["page.png"]);
    assert!(bare);
    assert_eq!(run.image, Some(PathBuf::from("page.png")));
    let (_, run, bare) = recognition(&["run", "page.png"]);
    assert!(!bare);
    assert_eq!(run.image, Some(PathBuf::from("page.png")));
    for arguments in [
        &["a.png", "b.png"][..],
        &["run", "a.png", "b.png"],
        &["a.png", "--json", "b.png"],
        &["-", "a.png"],
    ] {
        assert!(focr(arguments).is_err(), "{arguments:?} parsed");
    }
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
        assert_eq!(run.image, Some(PathBuf::from("p.png")), "{arguments:?}");
        assert_eq!(run.max_new_tokens, Some(8), "{arguments:?}");
    }
}

#[test]
fn a_subcommand_name_after_dashes_or_as_a_value_is_not_a_subcommand() {
    for (arguments, image) in [(&["--", "doctor"][..], "doctor"), (&["./doctor"], "./doctor")] {
        let (_, run, bare) = recognition(arguments);
        assert!(bare, "{arguments:?}");
        assert_eq!(run.image, Some(PathBuf::from(image)), "{arguments:?}");
    }
    let (cli, run, _) = recognition(&["--model", "run", "p.png"]);
    assert_eq!(cli.model.explicit_dir(), Some(Path::new("run")));
    assert_eq!(run.image, Some(PathBuf::from("p.png")));
    assert!(focr(&["a.png", "doctor"]).is_err());
}

#[test]
fn recognition_options_before_a_subcommand_are_refused_by_name() {
    for (arguments, flag, subcommand) in [
        (&["--max-new-tokens", "8", "doctor"][..], "--max-new-tokens", "doctor"),
        (&["--crop-margins", "eval", "doctor"], "--crop-margins", "eval"),
        (&["--max-dimension", "1024", "run", "p.png"], "--max-dimension", "run"),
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

/// The display flags of `arguments`: `(quiet, verbose)` and the format.
fn display(arguments: &[&str]) -> (bool, bool, Format) {
    let (cli, _) = focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
    let format = cli.ui.given().unwrap_or(Format::Text);
    (cli.display.quiet, cli.display.verbose, format)
}

/// Opposite flags on both sides of a subcommand are settled by reading the
/// command line as clap does; `--` ends the options.
#[test]
fn the_later_of_two_opposite_flags_wins_across_a_subcommand() {
    let (text, json) = (Format::Text, Format::Json);
    for (arguments, expected) in [
        (&["-q", "run", "p.png", "-v"][..], (false, true, text)),
        (&["-v", "run", "p.png", "-q"], (true, false, text)),
        (
            &["--quiet", "--json", "run", "p.png", "--text", "-v"],
            (false, true, text),
        ),
        (&["-v", "--text", "run", "-q", "p.png", "--json"], (true, false, json)),
        (&["-q", "run", "p.png", "-vq"], (true, false, text)),
        (&["-v", "run", "p.png", "-qv"], (false, true, text)),
        (&["-v", "run", "-q", "--", "-v"], (true, false, text)),
        (&["--json", "run", "--text", "--", "--json"], (false, false, text)),
    ] {
        assert_eq!(display(arguments), expected, "{arguments:?}");
    }
    let (_, run, _) = recognition(&["--json", "run", "--text", "--", "--json"]);
    assert_eq!(run.image, Some(PathBuf::from("--json")));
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
        assert_eq!(display(arguments), (false, true, Format::Text), "{arguments:?}");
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

/// The options that collect values keep every one: --tune and
/// --keep-fp32 under `eval`, on both sides of a subcommand.
#[test]
fn options_that_collect_values_keep_collecting() {
    let (cli, run, _) = recognition(&["--tune", "phases=1", "a.png", "--tune=prefill-profile=1"]);
    assert_eq!(cli.runner.tune, ["phases=1", "prefill-profile=1"]);
    assert_eq!(run.image, Some(PathBuf::from("a.png")));
    let keep_fp32 = |arguments: &[&str]| match focr(arguments) {
        Ok((_, Action::Eval(eval))) => eval.opts.keep_fp32,
        Ok(_) => panic!("{arguments:?} is not eval"),
        Err(error) => panic!("{arguments:?}: {error}"),
    };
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
    let (cli, run, _) = recognition(&["--tune", "phases=1", "run", "--tune=draft-kv=f32", "--", "--tune"]);
    assert_eq!(cli.runner.tune, ["phases=1", "draft-kv=f32"]);
    assert_eq!(run.image, Some(PathBuf::from("--tune")));
    let (cli, _) = focr(&[
        "--tune",
        "phases=1",
        "--config=--tune",
        "doctor",
        "--tune",
        "draft-kv=f32",
    ])
    .unwrap();
    assert_eq!(cli.runner.tune, ["phases=1", "draft-kv=f32"]);
    let (_, message) = usage_error(&["--config", "--tune", "phases=1", "p.png"]);
    assert!(
        message.contains("a value is required for '--config <FILE>'"),
        "{message}"
    );
}

/// An argument that is not UTF-8 is read as clap reads it: a value after
/// `--config=` leaves the flag readable to the scan of opposite flags, as
/// the separate value does.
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
}

/// [`given_last`] cuts clusters as clap does; a next word spelled as an
/// option is no value (`--model -v`, a usage error).
#[test]
fn the_flag_given_last_is_read_from_the_words_as_clap_cuts_them() {
    let mut command = Cli::command();
    command.build();
    let args = |words: &[&str]| -> Vec<std::ffi::OsString> { words.iter().map(Into::into).collect() };
    let ids = ["quiet", "verbose"];
    assert_eq!(given_last(&command, &args(&["focr", "p.png"]), &ids), None);
    assert_eq!(given_last(&command, &args(&["focr", "-qv"]), &ids), Some(1));
    assert_eq!(
        given_last(&command, &args(&["focr", "-vq", "--model=q"]), &ids),
        Some(0)
    );
    assert_eq!(
        given_last(&command, &args(&["focr", "-vq", "--model", "-v"]), &ids),
        Some(1)
    );
    assert_eq!(given_last(&command, &args(&["focr", "-v", "--", "-q"]), &ids), Some(1));
}

#[test]
fn removed_book_and_output_flags_are_unknown() {
    for flag in [
        "--list",
        "-o",
        "--output",
        "--output-dir",
        "--records",
        "--resume",
        "--keep-going",
        "--adaptive",
        "--no-crop-margins",
        "--pipeline",
        "--prefill-threads",
        "--escalate",
        "--batch-size",
        "--document-drafts",
    ] {
        for arguments in [vec!["p.png", flag], vec!["run", "p.png", flag]] {
            let (kind, message) = usage_error(&arguments);
            assert_eq!(kind, ErrorKind::UnknownArgument, "{arguments:?}: {message}");
            assert!(message.contains(flag), "{message}");
        }
    }
    for arguments in [
        &["pack", "--output", "weights.st"][..],
        &["trace", "--fixture", "fixture.st", "--output", "trace.st"],
        &["eval", "trace", "--fixture", "fixture.st", "--output", "trace.st"],
    ] {
        assert!(focr(arguments).is_ok(), "{arguments:?}");
    }
}

#[test]
fn research_batch_accepts_product_modes_and_refuses_reference_loader_flags() {
    for flags in [vec![], vec!["--model", "auto"]] {
        let (kind, message) = usage_error(
            &[
                &["eval", "batch", "--list", "unopened-list", "--records", "r.jsonl"][..],
                &flags,
            ]
            .concat(),
        );
        assert_eq!(kind, ErrorKind::ArgumentConflict);
        assert!(message.contains("requires --model DIR"), "{message}");
    }
    let base = [
        "eval",
        "batch",
        "--model",
        "m",
        "--list",
        "pages.txt",
        "--records",
        "r.jsonl",
    ];
    for mode in ["exact", "near-exact", "fast", "w4"] {
        let args = [&base[..], &["--mode", mode, "--batch-size", "4", "--pipeline"]].concat();
        assert!(focr(&args).is_ok(), "{args:?}");
    }
    for flags in [
        vec!["--profile", "reference"],
        vec!["--keep-fp32", "a"],
        vec!["--weights-bf16"],
    ] {
        let (kind, message) = usage_error(&[&base[..], flags.as_slice()].concat());
        assert_eq!(kind, ErrorKind::ArgumentConflict);
        assert!(message.contains("product-mode defaults"), "{message}");
    }
}

#[test]
fn the_help_says_how_the_single_image_is_read() {
    let help = help(&["--help"]).split_whitespace().collect::<Vec<_>>().join(" ");
    for sentence in [
        "One PNG or JPEG image; `-` reads its bytes from stdin",
        "Without a path or --clipboard, piped or redirected stdin supplies the image",
        "Read one image or copied image file from the clipboard",
    ] {
        assert!(help.contains(sentence), "{sentence:?} is not in {help}");
    }
}

#[test]
fn research_batch_and_document_drafts_stay_under_eval() {
    for arguments in [
        &["eval", "--batch-size", "3", "--document-drafts", "doctor"][..],
        &["eval", "doctor", "--batch-size", "3", "--document-drafts"],
    ] {
        let (_, Action::Eval(eval)) = focr(arguments).unwrap() else {
            panic!("not eval");
        };
        assert_eq!(eval.opts.batch_size, Some(crate::BatchSize::Fixed(3)));
        assert_eq!(eval.opts.document_drafts, Some(true));
    }
    for arguments in [&["--batch-size", "3", "doctor"][..], &["doctor", "--document-drafts"]] {
        assert_eq!(usage_error(arguments).0, ErrorKind::UnknownArgument);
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
            assert!(message.contains("no input: give one image path"), "{message}");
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
        assert_eq!(run.image, Some(PathBuf::from("-")), "{arguments:?}");
    }
    // Stdin is asked about only when no input is given.
    let never = || -> StdinKind { panic!("stdin was asked about") };
    for arguments in [&["p.png"][..], &["-"], &["-c"], &["run", "--clipboard"], &["doctor"]] {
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
            .contains("Usage: focr [OPTIONS] [IMAGE]\n       focr [OPTIONS] <COMMAND>")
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
    // A path, a file name with an extension, or a word after `--` that
    // starts like a flag (no subcommand does): none.
    for arguments in [&["scans/doctr"][..], &["doctr.png"], &["--", "-o"], &["--", "--doctor"]] {
        assert_eq!(tip(arguments), None, "{arguments:?}");
    }
}

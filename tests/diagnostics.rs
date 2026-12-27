//! The lines on stderr: colour from --color (or, with `auto`, from the
//! environment and the stream), -q and -v, `focr eval`'s output, and the
//! format `doctor` prints by default. All without a model: a missing page
//! image fails before any model loads.
use std::process::Output;
#[path = "support/cli_run.rs"]
mod cli_run;

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

/// The page image that does not exist; as the only input it also reads
/// like a mistyped `doctor`, so the error has a `tip:` line after it.
const TYPO: &str = "doctr";

/// The error line of [`TYPO`], as it is printed without colour.
const ERROR: &str = "error: reading image doctr: ";

/// The tip line of [`TYPO`].
const TIP: &str = "tip: no file named 'doctr'; a similar subcommand exists: 'doctor'\n";

#[test]
fn help_styles_commands_flags_and_examples_only_when_requested_in_a_pipe() {
    let help = |args: &[&str], env: &[(&str, &str)]| {
        let output = cli_run::colorless(cli_run::cli(None, None, None))
            .args(args)
            .envs(env.iter().copied())
            .output()
            .unwrap();
        assert!(
            output.status.success() && output.stderr.is_empty(),
            "{}",
            stderr(&output)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    for args in [&["-h"][..], &["--help"], &["run", "-h"], &["eval", "batch", "--help"]] {
        let plain = help(args, &[]);
        assert!(!plain.contains('\x1b'));
        assert_eq!(help(args, &[("NO_COLOR", "1"), ("CLICOLOR_FORCE", "1")]), plain);
        let never = [&["--color=always"], args, &["--color=never"]].concat();
        assert_eq!(help(&never, &[("CLICOLOR_FORCE", "1")]), plain);
        let styled = help(&[&["--color", "always"], args].concat(), &[]);
        assert!(styled.contains("\x1b[36mUsage:"));
        assert!(styled.contains("\x1b[32m--color"));
        if args.len() == 1 {
            assert!(styled.contains("\x1b[32mdoctor"));
            assert!(styled.contains("\x1b[36mExamples:"));
            assert!(styled.contains("\x1b[32mfocr page.png > page.txt"));
        }
    }
}

#[test]
fn an_error_is_coloured_only_when_colour_is_asked_for() {
    let directory = tempfile::tempdir().unwrap();
    let run = |flags: &[&str], env: &[(&str, &str)]| {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .args(flags)
            .arg(TYPO)
            .envs(env.iter().copied())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        assert!(output.stdout.is_empty());
        stderr(&output)
    };
    let colored = run(&["--color", "always"], &[]);
    assert!(
        colored.starts_with("\u{1b}[1m\u{1b}[31merror:\u{1b}[0m reading image doctr: "),
        "{colored:?}"
    );
    assert!(
        colored.contains("\n\u{1b}[1mtip:\u{1b}[0m no file named 'doctr'"),
        "{colored:?}"
    );
    // Into a pipe by default, with --color never, and under NO_COLOR even
    // where `auto` would colour (CLICOLOR_FORCE), the lines are plain.
    let plain = run(&[], &[]);
    assert!(plain.starts_with(ERROR) && plain.ends_with(TIP), "{plain:?}");
    assert_eq!(run(&["--color", "never"], &[]), plain);
    assert_eq!(run(&[], &[("NO_COLOR", "1"), ("CLICOLOR_FORCE", "1")]), plain);
    assert_eq!(run(&["--color", "auto"], &[("CLICOLOR_FORCE", "1")]), colored);
    // Only the prefixes are styled: without the escapes, the same bytes.
    let stripped = colored
        .replace("\u{1b}[1m\u{1b}[31m", "")
        .replace("\u{1b}[1m", "")
        .replace("\u{1b}[0m", "");
    assert_eq!(stripped, plain);
}

/// A command line that parsing refuses, clap's own check or the checks
/// after it, is printed in the colour of --color, else of the config
/// file's `color`, wherever the flag stands; a broken file leaves the usage
/// error as it is. Help and version print as they did.
#[test]
fn a_usage_error_takes_the_colour_of_the_config_file() {
    let directory = tempfile::tempdir().unwrap();
    let file = |name: &str, text: &str| {
        let path = directory.path().join(name);
        std::fs::write(&path, text).unwrap();
        path
    };
    let always = file("always.toml", "color = \"always\"\n");
    let broken = file("broken.toml", "colour = \"always\"\n");
    let run = |config: &std::path::Path, flags: &[&str]| {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .arg("--config")
            .arg(config)
            .args(flags)
            .output()
            .unwrap();
        (output.status.code(), stderr(&output), output.stdout)
    };
    let escape = "\u{1b}[";
    let refusals = [
        (&["--bogus", "p.png"][..], "unexpected argument '"),
        (&["p.png", "--clipboard"], "cannot be used with"),
    ];
    for (flags, expected) in refusals {
        let (code, colored, _) = run(&always, flags);
        assert_eq!(code, Some(2), "{colored}");
        assert!(colored.contains(escape) && colored.contains(expected), "{colored:?}");
        // --color beats the file on either side of the refused argument.
        for color in [&["--color", "never"][..], &["--color=never"]] {
            let before = run(&always, &[color, flags].concat());
            let after = run(&always, &[flags, color].concat());
            for (code, plain, _) in [before, after] {
                assert_eq!(code, Some(2), "{plain}");
                assert!(!plain.contains(escape) && plain.contains(expected), "{plain:?}");
            }
        }
        // A broken file colours nothing and is not the error.
        let (code, plain, _) = run(&broken, flags);
        assert_eq!(code, Some(2), "{plain}");
        assert!(!plain.contains(escape) && plain.contains(expected), "{plain:?}");
        assert!(!plain.contains("config file"), "{plain:?}");
    }
    // Help and version: on stdout, plain into a pipe, exit 0, as before.
    for flag in ["--help", "--version"] {
        let (code, errors, stdout) = run(&always, &[flag]);
        let plain = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .arg(flag)
            .output()
            .unwrap();
        assert_eq!((code, errors.as_str()), (Some(0), ""), "{flag}");
        assert_eq!(stdout, plain.stdout, "{flag}");
    }
}

#[test]
fn quiet_still_prints_the_error() {
    let directory = tempfile::tempdir().unwrap();
    for quiet in ["-q", "--quiet"] {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .args([quiet, TYPO])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = stderr(&output);
        // The error, and not the tip, which is a note.
        assert!(stderr.starts_with(ERROR), "{stderr:?}");
        assert_eq!(stderr.lines().count(), 1, "{stderr:?}");
    }
}

#[test]
fn quiet_and_verbose_parse_in_either_order_and_the_later_wins() {
    let directory = tempfile::tempdir().unwrap();
    let run = |flags: &[&str]| {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{}", stderr(&output));
        stderr(&output)
    };
    assert!(run(&["-q", "-v", TYPO]).ends_with(TIP));
    assert!(!run(&["-v", "-q", TYPO]).contains("tip:"));
    assert!(run(&["--quiet", TYPO, "--verbose"]).ends_with(TIP));
    assert!(!run(&["--verbose", TYPO, "-q"]).contains("tip:"));
}

#[test]
fn eval_doctor_prints_the_same_whatever_the_display_flags() {
    let directory = tempfile::tempdir().unwrap();
    let doctor = |flags: &[&str]| {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .args(["--model", "absent", "eval", "doctor", "--text"])
            .args(flags)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        (String::from_utf8(output.stdout.clone()).unwrap(), stderr(&output))
    };
    let (report, errors) = doctor(&[]);
    assert!(report.starts_with("host: "), "{report}");
    assert!(
        report.contains("\nplan: none (no FP32 checkpoint (model.safetensors and config.json) in absent"),
        "{report}"
    );
    assert_eq!(errors, "");
    // The config rows give the display settings and their sources; the rest
    // of the report is the same whatever they are.
    assert!(report.contains("config: quiet    false (default)\n"), "{report}");
    let without_settings = |report: &str| {
        report
            .lines()
            .filter(|line| !line.starts_with("config: "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    for flags in [
        &["-v"][..],
        &["-q"],
        &["--color", "always"],
        &["-v", "--color", "always"],
    ] {
        let (other, other_errors) = doctor(flags);
        assert_eq!(
            (without_settings(&other), other_errors),
            (without_settings(&report), errors.clone()),
            "{flags:?}"
        );
    }
    assert!(
        doctor(&["-q"]).0.contains("config: quiet    true (command line)\n"),
        "{report}"
    );
}

/// `doctor` prints its report as text unless --json says otherwise, on
/// either side of the subcommand; `eval doctor` prints JSON unless --text.
#[test]
fn doctor_prints_text_and_eval_doctor_json_by_default() {
    let directory = tempfile::tempdir().unwrap();
    let doctor = |arguments: &[&str]| {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .arg("--model")
            .arg(directory.path().join("no-model"))
            .args(arguments)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", stderr(&output));
        String::from_utf8(output.stdout).unwrap()
    };
    let is_json = |stdout: &str| serde_json::from_str::<serde_json::Value>(stdout).is_ok();
    for arguments in [&["doctor"][..], &["--text", "doctor"], &["eval", "doctor", "--text"]] {
        let stdout = doctor(arguments);
        assert!(!stdout.is_empty() && !is_json(&stdout), "{arguments:?}: {stdout}");
    }
    for arguments in [&["--json", "doctor"][..], &["doctor", "--json"], &["eval", "doctor"]] {
        let stdout = doctor(arguments);
        assert!(is_json(&stdout), "{arguments:?}: {stdout}");
    }
}

/// A usage error that clap's own check gives: a batch size out of range.
const BATCH: [&str; 4] = ["eval", "doctor", "--batch-size", "13"];

/// The probe that reads the colour of a usage error from the raw arguments
/// must hold together itself: in a debug build, which `cargo test` makes of
/// this program, clap panics (exit 101) when the argument the probe reads
/// --config with has a partner the probe lacks.
#[test]
fn a_usage_error_does_not_trip_the_probe_that_reads_its_colour() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("never.toml");
    std::fs::write(&file, "color = \"never\"\n").unwrap();
    let default_config = || {
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_focr"));
        command
            .arg("--offline")
            .current_dir(directory.path())
            .env("HOME", directory.path())
            .env("XDG_CONFIG_HOME", directory.path());
        cli_run::colorless(command)
    };
    let outputs = [
        default_config().args(BATCH).output().unwrap(),
        cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .args(BATCH)
            .output()
            .unwrap(),
        cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .arg("--config")
            .arg(&file)
            .args(BATCH)
            .output()
            .unwrap(),
        default_config()
            .args(["--no-config", "--config"])
            .arg(&file)
            .args(BATCH)
            .output()
            .unwrap(),
    ];
    for output in outputs {
        let errors = stderr(&output);
        assert_eq!(output.status.code(), Some(2), "{errors}");
        assert!(!errors.contains("panicked"), "{errors}");
        assert!(errors.contains("--batch-size <N|auto>"), "{errors}");
    }
}

/// An option given twice takes its last value in the colour of a usage
/// error too, whether it is --color or --config.
#[test]
fn the_last_colour_or_config_file_colours_a_usage_error() {
    let directory = tempfile::tempdir().unwrap();
    let file = |name: &str, color: &str| {
        let path = directory.path().join(name);
        std::fs::write(&path, format!("color = \"{color}\"\n")).unwrap();
        path
    };
    let (always, never) = (file("always.toml", "always"), file("never.toml", "never"));
    let coloured = |flags: &[&std::ffi::OsStr]| {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .args(flags)
            .args(BATCH)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
        stderr(&output).contains("\u{1b}[")
    };
    let word = std::ffi::OsStr::new;
    assert!(coloured(&[
        word("--color"),
        word("never"),
        word("--color"),
        word("always")
    ]));
    assert!(!coloured(&[
        word("--color"),
        word("always"),
        word("--color"),
        word("never")
    ]));
    let (always, never) = (always.as_os_str(), never.as_os_str());
    assert!(coloured(&[word("--config"), never, word("--config"), always]));
    assert!(!coloured(&[word("--config"), always, word("--config"), never]));
    // --color still beats the file, whichever comes last.
    assert!(!coloured(&[word("--color"), word("never"), word("--config"), always]));
}

/// Recognition has no file output flag: a removed spelling is a usage
/// error, and does not change the named file.
#[test]
fn a_removed_output_flag_is_refused_and_leaves_the_file_alone() {
    let directory = tempfile::tempdir().unwrap();
    let journal = directory.path().join("book.jsonl");
    let record = "{\"page\":\"a.png\",\"text\":\"kept\"}\n";
    std::fs::write(&journal, record).unwrap();
    for form in [
        &["--output", "book.jsonl"][..],
        &["--output=book.jsonl"],
        &["-o", "book.jsonl"],
    ] {
        let output = cli_run::colorless(cli_run::cli(Some(directory.path()), None, None))
            .arg("page.png")
            .args(form)
            .output()
            .unwrap();
        let errors = stderr(&output);
        assert_eq!(output.status.code(), Some(2), "{errors}");
        assert!(errors.contains("unexpected argument"), "{errors}");
        assert!(output.stdout.is_empty());
        assert_eq!(std::fs::read_to_string(&journal).unwrap(), record, "{form:?}");
    }
}

//! The values each option takes: a value outside the range the library
//! checks it against is clap's usage error, naming the flag, under every
//! command that takes the flag.
use clap::error::ErrorKind;

use super::{focr, usage_error};

/// One option's values: those at the ends of its range parse, those past
/// them are refused naming the flag, with `refusal` in the message.
struct Range {
    /// The flag and its value as clap names it, `--speculate <N>`.
    flag: &'static str,
    /// The values in range.
    good: &'static [&'static str],
    /// The values out of range.
    bad: &'static [&'static str],
    /// What the refusal says of the range.
    refusal: &'static str,
}

const RANGES: [Range; 9] = [
    Range {
        flag: "--batch-size <N|auto>",
        good: &["1", "12", "auto"],
        bad: &["0", "13"],
        refusal: "expected `auto` or a batch size in 1..=12",
    },
    Range {
        flag: "--speculate <N>",
        good: &["0", "7"],
        bad: &["8"],
        refusal: "must be in 0..=7",
    },
    Range {
        flag: "--speculate-min-match <N>",
        good: &["1"],
        bad: &["0"],
        refusal: "must be at least 1",
    },
    Range {
        flag: "--draft-confidence <P>",
        good: &["0", "0.35", "1"],
        bad: &["1.5", "-0.1", "NaN"],
        refusal: "must be in 0..=1",
    },
    Range {
        flag: "--max-new-tokens <N>",
        good: &["1", "16383"],
        bad: &["0", "16384", "20000"],
        refusal: "must be in 1..=16383",
    },
    Range {
        flag: "--min-dimension <PX>",
        good: &["1"],
        bad: &["0"],
        refusal: "must be at least 1",
    },
    Range {
        flag: "--max-dimension <PX|auto|adaptive>",
        good: &["16", "1024", "16384", "auto", "adaptive"],
        bad: &["0", "8", "17", "16400"],
        refusal: "a multiple of 16 in 16..=16384",
    },
    Range {
        flag: "--tune <KEY=VALUE>",
        good: &["phases=1", "split-chunks=4"],
        bad: &["bogus=1", "split-chunks=5", "phases"],
        refusal: "tuning knob",
    },
    Range {
        flag: "--samples <N>",
        good: &["1"],
        bad: &["0"],
        refusal: "must be at least 1",
    },
];

/// The command lines that give `flag` the value `value`: recognition with
/// and without `run`, and `eval bench`, for their flags, and recognition,
/// `doctor` and `eval doctor` for the runner flags, which every command
/// takes. A value that parses reaches its field, whose type the parser's
/// must be.
fn command_lines(flag: &str, value: &str) -> Vec<Vec<String>> {
    let name = flag.split(' ').next().unwrap();
    let given = format!("{name}={value}");
    let bench = vec!["eval", "bench", "--report", "r.json", "p.png", &given];
    let lines: Vec<Vec<&str>> = match name {
        "--max-new-tokens" | "--min-dimension" => {
            vec![vec!["p.png", &given], vec!["run", &given, "p.png"], bench]
        }
        "--max-dimension" => vec![vec!["p.png", &given], vec!["run", &given, "p.png"]],
        "--samples" => vec![bench],
        "--batch-size" => vec![bench, vec!["eval", "doctor", &given]],
        _ => vec![
            vec![&given, "p.png"],
            vec!["run", "p.png", &given],
            vec![&given, "doctor"],
            vec!["eval", "doctor", &given],
        ],
    };
    lines
        .into_iter()
        .map(|line| line.into_iter().map(str::to_owned).collect())
        .collect()
}

#[test]
fn a_value_out_of_its_range_is_a_usage_error_naming_the_flag() {
    for range in &RANGES {
        for value in range.good {
            for line in command_lines(range.flag, value) {
                let line: Vec<&str> = line.iter().map(String::as_str).collect();
                if let Err(error) = focr(&line) {
                    panic!("{line:?}: {error}");
                }
            }
        }
        for value in range.bad {
            for line in command_lines(range.flag, value) {
                let line: Vec<&str> = line.iter().map(String::as_str).collect();
                let (kind, message) = usage_error(&line);
                assert_eq!(kind, ErrorKind::ValueValidation, "{line:?}: {message}");
                let named = format!("invalid value '{value}' for '{}'", range.flag);
                assert!(message.contains(&named), "{line:?}: {message}");
                assert!(message.contains(range.refusal), "{line:?}: {message}");
            }
        }
    }
}

/// The step count of `trace` and `eval trace` is bounded above by the
/// context, as a page's count is, and still accepts 0.
#[test]
fn the_steps_of_a_trace_are_bounded_by_the_context() {
    for command in [&["trace"][..], &["eval", "trace"]] {
        let line = |value: &str| {
            let given = format!("--max-new-tokens={value}");
            let mut line = command.to_vec();
            line.extend(["--fixture", "f.safetensors", "--output", "t.safetensors", &given]);
            line.iter().map(|word| (*word).to_owned()).collect::<Vec<_>>()
        };
        for value in ["0", "4", "16383"] {
            let line = line(value);
            let line: Vec<&str> = line.iter().map(String::as_str).collect();
            if let Err(error) = focr(&line) {
                panic!("{line:?}: {error}");
            }
        }
        for value in ["16384", "20000"] {
            let line = line(value);
            let line: Vec<&str> = line.iter().map(String::as_str).collect();
            let (kind, message) = usage_error(&line);
            assert_eq!(kind, ErrorKind::ValueValidation, "{line:?}: {message}");
            let named = format!("invalid value '{value}' for '--max-new-tokens <N>'");
            assert!(message.contains(&named), "{line:?}: {message}");
            assert!(message.contains("must be in 0..=16383"), "{line:?}: {message}");
        }
    }
}

/// A --tune value is checked on both sides of a subcommand: the side that
/// clap would otherwise drop too.
#[test]
fn a_bad_tuning_knob_is_refused_on_either_side_of_a_subcommand() {
    for line in [
        &["--tune", "bogus=1", "run", "--tune", "phases=1", "p.png"][..],
        &["--tune", "phases=1", "run", "--tune", "bogus=1", "p.png"],
        &["--tune=bogus=1", "eval", "--tune", "phases=1", "doctor"],
    ] {
        let (kind, message) = usage_error(line);
        assert_eq!(kind, ErrorKind::ValueValidation, "{line:?}: {message}");
        assert!(
            message.contains("invalid value 'bogus=1' for '--tune <KEY=VALUE>': unknown tuning knob `bogus`"),
            "{line:?}: {message}"
        );
    }
}

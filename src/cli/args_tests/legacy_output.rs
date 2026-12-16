//! `--output` is no flag of recognition: `-o` replaces its file and
//! `--records` appends, so a command that spells the journal `--output`
//! must not be read as `-o`.
use clap::error::ErrorKind;

use super::{focr, recognition, usage_error};

const REFUSAL: &str = "--output is not a flag of recognition: --records FILE appends one record per page, \
                       -o FILE replaces FILE with the pages";

#[test]
fn output_is_refused_naming_the_flags_to_use() {
    for arguments in [
        &["--output", "book.jsonl", "p.png"][..],
        &["--output=book.jsonl", "p.png"],
        &["p.png", "--output", "book.jsonl"],
        &["run", "--list", "pages.txt", "--output", "book.jsonl"],
        &["run", "p.png", "--output=book.jsonl"],
        &["--output", "book.jsonl", "run", "p.png"],
        &["--output", "book.jsonl", "eval", "doctor"],
        &["-o", "out.txt", "--output", "book.jsonl", "p.png"],
    ] {
        let (kind, message) = usage_error(arguments);
        assert_eq!(kind, ErrorKind::UnknownArgument, "{arguments:?}");
        assert!(message.contains(REFUSAL), "{arguments:?}: {message}");
        assert!(!message.contains("similar argument"), "{arguments:?}: {message}");
    }
}

#[test]
fn dash_o_and_the_other_commands_output_still_parse() {
    let (_, run, _) = recognition(&["-o", "out.txt", "p.png"]);
    assert_eq!(run.output, Some("out.txt".into()));
    let (_, run, _) = recognition(&["run", "p.png", "-oout.txt"]);
    assert_eq!(run.output, Some("out.txt".into()));
    for arguments in [
        &["pack", "--output", "o.safetensors"][..],
        &["pack", "--output=o.safetensors"],
        &["trace", "--fixture", "f.safetensors", "--output", "o.safetensors"],
        &["--no-config", "pack", "--output", "o.safetensors"],
    ] {
        focr(arguments).unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
    }
}

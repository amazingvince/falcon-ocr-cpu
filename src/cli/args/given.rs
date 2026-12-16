//! A command line read as clap reads it but without parsing it ([`walk`]):
//! the subcommands it names, the argument each option's value is given to
//! and the words that are operands. A command line that does not parse is
//! read this way to find the files it names (`streams/raw.rs`).
use std::ffi::OsString;

use super::{Read, walk};

/// A command line read without parsing it ([`given`]).
pub(crate) struct Given {
    /// The subcommands it names, outermost first (`eval`, `trace`).
    pub(crate) subcommands: Vec<String>,
    /// Each option given with a value: the id of its argument, and the
    /// value.
    pub(crate) values: Vec<(String, OsString)>,
    /// The words that are neither an option, an option's value nor a
    /// subcommand: the page images, and every word after `--`.
    pub(crate) operands: Vec<OsString>,
}

/// Read the command line `args`, program name first, against `command`
/// ([`walk`]). Of a line that parses, it holds what clap's matches hold;
/// of one that does not, what clap would read up to its error, and past it
/// as if the error were not there.
pub(crate) fn given(command: &clap::Command, args: &[OsString]) -> Given {
    let mut given = Given {
        subcommands: Vec::new(),
        values: Vec::new(),
        operands: Vec::new(),
    };
    walk(command, args, |read| match read {
        Read::Option {
            arg: Some(arg),
            value: Some(value),
            ..
        } => given.values.push((arg.get_id().to_string(), value.to_owned())),
        Read::Option { .. } => {}
        Read::Subcommand(subcommand) => given.subcommands.push(subcommand.get_name().to_owned()),
        Read::Operand(word) => given.operands.push(word.clone()),
    });
    given
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, ffi::OsStr};

    use clap::{CommandFactory, parser::ValueSource};

    use super::*;
    use crate::cli::args::Cli;

    /// Command lines that parse, in each shape the reader must cut as clap
    /// does: values attached after `=` and in short clusters, a lone `-`,
    /// operands spelled like subcommands after `--` and after an image,
    /// values spelled like subcommands, options before and after their
    /// subcommand, and the options whose value must follow `=`.
    const PARSING: [&str; 52] = [
        "focr page.png",
        "focr -",
        "focr -o - -",
        "focr --list -",
        "focr --records R.jsonl -o out.txt --list=l.txt page.png",
        "focr page.png -o out.txt --records=R.jsonl",
        "focr -oout.txt page.png",
        "focr -o=out.txt page.png",
        "focr -qoout.txt page.png",
        "focr -vqo out.txt page.png",
        "focr -qo=out.txt page.png",
        "focr -o--tune page.png",
        "focr --model=m page.png",
        "focr --model-file=m/w.safetensors page.png",
        "focr --draft-head=H.st page.png",
        "focr --config=c.toml page.png",
        "focr --config c.toml doctor",
        "focr --list l.txt",
        "focr --list run",
        "focr --records run page.png",
        "focr --records=doctor page.png",
        "focr --output-dir out page.png",
        "focr --output-dir=out --json page.png",
        "focr --json --text --output-dir out imgs/p.png",
        "focr --crop-margins page.png",
        "focr --crop-margins=8 page.png",
        "focr --stop-repetition --document-drafts=false page.png",
        "focr -- doctor",
        "focr -- eval",
        "focr -- run",
        "focr -- pack",
        "focr -- inspect",
        "focr -- trace",
        "focr page.png -- -x.png --bogus",
        "focr page.png doctor",
        "focr page.png eval trace",
        "focr page.png -q doctor",
        "focr doctor --model m",
        "focr --model m doctor",
        "focr --model=m doctor --draft-head H.st",
        "focr inspect --model m",
        "focr run -o out.txt page.png",
        "focr run --list l.txt",
        "focr run --records R.jsonl page.png doctor",
        "focr --output-dir out run imgs/p.png",
        "focr run -- doctor",
        "focr pack --output P.st",
        "focr trace --fixture=f.json --output T.st --model m",
        "focr --model m trace --output=T.st --fixture f.json",
        "focr eval --keep-fp32 a --model m trace --fixture f.json --output T.st",
        "focr eval bench --model m --report rep.json page.png",
        "focr eval agree --reference ref.json --report rep.json --dump-topk t.json page.png",
    ];

    fn words(line: &str) -> Vec<OsString> {
        line.split(' ').map(OsString::from).collect()
    }

    /// A reading of a command line: the subcommands, the values by the id
    /// of their argument (a set, since clap's matches hold a global
    /// option's value on every level), and the operands.
    type Reading = (Vec<String>, BTreeSet<(String, OsString)>, Vec<OsString>);

    fn reading(given: Given) -> Reading {
        (given.subcommands, given.values.into_iter().collect(), given.operands)
    }

    /// What clap's matches of `line` hold, on every level. An option whose
    /// value must follow `=`, given without one, holds a value no word
    /// gives (`--crop-margins` holds 24), which is left out.
    fn parsed(command: &clap::Command, line: &[OsString]) -> Reading {
        let matches = command
            .clone()
            .try_get_matches_from(line)
            .unwrap_or_else(|error| panic!("{line:?}: {error}"));
        let (mut subcommands, mut values, mut operands) = (Vec::new(), BTreeSet::new(), Vec::new());
        let (mut command, mut matches) = (command, &matches);
        loop {
            for arg in command.get_arguments().filter(|arg| arg.get_action().takes_values()) {
                let id = arg.get_id().as_str();
                if matches.value_source(id) != Some(ValueSource::CommandLine) {
                    continue;
                }
                let attached = |value: &OsStr| {
                    let mut word = OsString::from(format!("--{}=", arg.get_long().unwrap_or_default()));
                    word.push(value);
                    line.contains(&word)
                };
                let given = matches
                    .get_raw(id)
                    .into_iter()
                    .flatten()
                    .filter(|value| !arg.is_require_equals_set() || attached(value))
                    .map(OsStr::to_owned);
                if arg.is_positional() {
                    operands.extend(given);
                } else {
                    values.extend(given.map(|value| (id.to_owned(), value)));
                }
            }
            let Some((name, inner)) = matches.subcommand() else {
                break;
            };
            subcommands.push(name.to_owned());
            command = command.find_subcommand(name).expect("a subcommand clap parsed");
            matches = inner;
        }
        (subcommands, values, operands)
    }

    /// The reader against clap itself: of each line that parses it reads
    /// what clap's matches hold, and of the same line made a usage error by
    /// an unknown option, prepended, or inserted before `--` (else
    /// appended; after `--` it would be a page image), the same. Every line
    /// read otherwise is listed.
    #[test]
    fn a_command_line_is_read_as_clap_reads_it() {
        let mut command = Cli::command();
        command.build();
        let bogus = OsString::from("--bogus");
        let mut misread = Vec::new();
        for line in PARSING.map(words) {
            let expected = parsed(&command, &line);
            let mut prepended = line.clone();
            prepended.insert(1, bogus.clone());
            let mut inserted = line.clone();
            let dashes = line.iter().position(|word| word == "--");
            inserted.insert(dashes.unwrap_or(line.len()), bogus.clone());
            for failing in [&prepended, &inserted] {
                let error = command.clone().try_get_matches_from(failing).err();
                assert!(error.is_some(), "{failing:?} parses");
            }
            for read in [line, prepended, inserted] {
                let got = reading(given(&command, &read));
                if got != expected {
                    misread.push(format!("{read:?}: read {got:?}, clap {expected:?}"));
                }
            }
        }
        assert!(misread.is_empty(), "{}", misread.join("\n"));
    }

    /// Where a line does not parse, a value that would be spelled as an
    /// option is none: clap reads the word as an option and the option as
    /// given without its value.
    #[test]
    fn a_value_spelled_as_an_option_is_none() {
        let mut command = Cli::command();
        command.build();
        for line in [
            "focr -o -q page.png",
            "focr --records --json page.png",
            "focr -o -1 page.png",
            "focr --list -- page.png",
        ] {
            let read = given(&command, &words(line));
            assert!(read.values.is_empty(), "{line}: {:?}", read.values);
            assert_eq!(read.operands, words("page.png"), "{line}");
        }
    }

    /// A value attached to its option is read in any encoding.
    #[cfg(unix)]
    #[test]
    fn an_attached_value_is_read_in_any_encoding() {
        use std::os::unix::ffi::OsStringExt;
        let word = |bytes: &[u8]| OsString::from_vec(bytes.to_vec());
        let mut command = Cli::command();
        command.build();
        let line = [
            word(b"focr"),
            word(b"-qo\xffq"),
            word(b"--records=\xffr"),
            word(b"--bogus"),
            word(b"p.png"),
        ];
        let read = given(&command, &line);
        let values = [
            ("output".to_owned(), word(b"\xffq")),
            ("records".to_owned(), word(b"\xffr")),
        ];
        assert_eq!(read.values, values);
        assert_eq!(read.operands, [word(b"p.png")]);
    }

    #[test]
    fn a_command_line_that_does_not_parse_says_whose_each_value_is() {
        let mut command = Cli::command();
        command.build();
        let read = given(
            &command,
            &words("focr --records R.jsonl --bogus -oout.txt --list=l.txt page.png -- --model"),
        );
        assert!(read.subcommands.is_empty());
        let values: Vec<(&str, &str)> = read
            .values
            .iter()
            .map(|(id, value)| (id.as_str(), value.to_str().unwrap()))
            .collect();
        assert_eq!(
            values,
            [("records", "R.jsonl"), ("output", "out.txt"), ("list", "l.txt")]
        );
        assert_eq!(read.operands, words("page.png --model"));
        // The `--output` of `trace`, and a subcommand of `eval`.
        let read = given(&command, &words("focr trace --fixture f.json --output T.st --bogus"));
        assert_eq!(read.subcommands, ["trace"]);
        assert!(read.values.contains(&("output".to_owned(), OsString::from("T.st"))));
        let read = given(&command, &words("focr eval --model m trace --output T.st"));
        assert_eq!(read.subcommands, ["eval", "trace"]);
        assert!(read.values.contains(&("model".to_owned(), OsString::from("m"))));
        assert!(read.operands.is_empty());
    }
}

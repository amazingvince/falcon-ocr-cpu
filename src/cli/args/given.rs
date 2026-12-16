//! A command line read as clap reads it but without parsing it ([`walk`]):
//! the subcommands it names, the argument each option's value is given to
//! and the words that are operands. A command line that does not parse is
//! read this way to find the files it names (`streams/raw.rs`).
use std::ffi::OsString;

use super::{Name, spellings, walk};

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

/// Read the command line `args`, program name first, against `command`. An
/// option is the argument of the innermost subcommand named so far that is
/// spelled so, else of the first command or subcommand of `command` that
/// is: which command an option belongs to is known only once the line
/// parses. A value attached to its option (`--records=FILE`, `-oFILE`) is
/// read only when the argument is UTF-8, since cutting an argument in
/// another encoding would need its raw bytes back as a path, which safe
/// Rust does not offer; a value in the next word is read in any encoding.
pub(crate) fn given(command: &clap::Command, args: &[OsString]) -> Given {
    let mut options: Vec<(Name<'_>, &[OsString])> = Vec::new();
    walk(command, args, |name, words| options.push((name, words)));
    // The words `walk` read as an option or its value, by identity.
    let taken = |word: &OsString| {
        options
            .iter()
            .any(|(_, words)| words.iter().any(|taken| std::ptr::eq(taken, word)))
    };
    let mut words = Vec::new();
    let mut dashes = false;
    for word in args.iter().skip(1) {
        if dashes {
            words.push(word);
        } else if word == "--" {
            dashes = true;
        } else if !taken(word) {
            words.push(word);
        }
    }
    // Each word, in order, that names a subcommand of the one before.
    let mut chain = vec![command];
    let mut subcommands = Vec::new();
    let mut operands = Vec::new();
    for word in words {
        let last = chain[chain.len() - 1];
        match word.to_str().and_then(|name| last.find_subcommand(name)) {
            Some(subcommand) => {
                subcommands.push(subcommand.get_name().to_owned());
                chain.push(subcommand);
            }
            None => operands.push(word.clone()),
        }
    }
    let values = options
        .iter()
        .filter_map(|&(name, words)| {
            let arg = chain
                .iter()
                .rev()
                .find_map(|command| spelled(command, name, false))
                .or_else(|| spelled(command, name, true))?;
            let takes = arg.get_action().takes_values();
            takes
                .then(|| value(name, words))
                .flatten()
                .map(|value| (arg.get_id().to_string(), value))
        })
        .collect();
    Given {
        subcommands,
        values,
        operands,
    }
}

/// The argument of `command` spelled `name`, and with `deep` of its
/// subcommands as well.
fn spelled<'a>(command: &'a clap::Command, name: Name<'_>, deep: bool) -> Option<&'a clap::Arg> {
    let own = command.get_arguments().find(|arg| {
        let (longs, shorts) = spellings(arg);
        match name {
            Name::Long(long) => longs.iter().any(|spelled| spelled == long),
            Name::Short(short) => shorts.contains(&short),
        }
    });
    own.or_else(|| {
        deep.then(|| {
            command
                .get_subcommands()
                .find_map(|subcommand| spelled(subcommand, name, true))
        })
        .flatten()
    })
}

/// The value that `words` give the option `name`: the next word, or the
/// text after `=` of a long name or after the short's letter.
fn value(name: Name<'_>, words: &[OsString]) -> Option<OsString> {
    if let [_, value] = words {
        return Some(value.clone());
    }
    let word = words.first()?.to_str()?;
    let attached = match name {
        Name::Long(_) => word.split_once('=').map(|(_, value)| value),
        Name::Short(short) => {
            let cluster = word.strip_prefix('-')?;
            cluster.find(short).map(|at| &cluster[at + short.len_utf8()..])
        }
    };
    attached.filter(|value| !value.is_empty()).map(OsString::from)
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;
    use crate::cli::args::Cli;

    #[test]
    fn a_command_line_that_does_not_parse_says_whose_each_value_is() {
        let mut command = Cli::command();
        command.build();
        let words = |line: &str| -> Vec<OsString> { line.split(' ').map(OsString::from).collect() };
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

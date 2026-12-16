//! The command line read as clap reads it, without parsing it ([`walk`]).
//! `clap_lex`, the lexer clap itself uses, cuts each word into a long name
//! and its attached value, a cluster of shorts, `--`, `-` or a plain word;
//! which options take a value, which words are subcommands and what an
//! operand fills are asked of the command, by clap's rules for where each
//! may stand.
use std::ffi::{OsStr, OsString};

use clap_lex::{ArgCursor, OsStrExt, RawArgs};

/// What [`walk`] reads on a command line.
pub(super) enum Read<'r, 'c> {
    /// An option: the argument it names (`None` when no command has one so
    /// spelled), the words that give it (its own, and the next one when
    /// that is its value) and its value, when it takes one and one is
    /// given. An empty value is none.
    Option {
        arg: Option<&'c clap::Arg>,
        words: &'r [OsString],
        value: Option<&'r OsStr>,
    },
    /// A subcommand of the command named before it.
    Subcommand(&'c clap::Command),
    /// A word that is neither an option, an option's value nor a
    /// subcommand: a page image, `-`, or any word after `--`.
    Operand(&'r OsString),
}

/// How an option is spelled on the command line.
#[derive(Clone, Copy)]
enum Name<'a> {
    /// A long name, without its dashes and value.
    Long(&'a str),
    /// A short, alone or in a cluster.
    Short(char),
}

/// Read the command line `args`, program name first, against `command` as
/// clap reads it, and call `visit` with each word or option in order.
///
/// - After `--` every word is an operand.
/// - A word is a subcommand when it names one of the innermost command
///   named so far, except where it is an option's value or follows an
///   operand that fills a positional taking several values (the page
///   images) with no option in between: `focr page.png doctor` names a
///   page `doctor`.
/// - A long takes its value after `=`, or else from the next word; a
///   short from the rest of its cluster, after an `=` if there is one
///   (`-oFILE`, `-o=FILE`), or else from the next word. An option whose
///   value must follow `=` takes no other. The next word is no value when
///   it is `--` or starts with `-` and is not `-` alone (a negative number
///   too), which leaves the option without one, a usage error.
pub(super) fn walk<'c>(command: &'c clap::Command, args: &[OsString], mut visit: impl FnMut(Read<'_, 'c>)) {
    let raw = RawArgs::new(args);
    let mut cursor = raw.cursor();
    // `at` is the index in `args` of the word the cursor reads next.
    let mut at = usize::from(raw.next_os(&mut cursor).is_some());
    let mut chain = vec![command];
    // The positional of the innermost command that the next operand fills,
    // and whether the last word filled one that takes more.
    let mut position = 0;
    let mut filling = false;
    let mut escaped = false;
    while let Some(word) = raw.next(&mut cursor) {
        let start = at;
        at += 1;
        if escaped {
            visit(Read::Operand(&args[start]));
            continue;
        }
        let innermost = chain[chain.len() - 1];
        let subcommand = word.to_value().ok().and_then(|name| innermost.find_subcommand(name));
        if let Some(subcommand) = subcommand.filter(|_| !filling) {
            chain.push(subcommand);
            position = 0;
            visit(Read::Subcommand(subcommand));
            continue;
        }
        if word.is_escape() {
            escaped = true;
            continue;
        }
        if let Some((long, attached)) = word.to_long() {
            filling = false;
            // A name that is not UTF-8 names no option.
            let Ok(long) = long else {
                continue;
            };
            let arg = named(&chain, Name::Long(long));
            let value = match arg.filter(|arg| arg.get_action().takes_values()) {
                Some(_) if attached.is_some() => attached,
                Some(arg) if !arg.is_require_equals_set() => next_value(&raw, &mut cursor, &mut at),
                _ => None,
            };
            let value = value.filter(|value| !value.is_empty());
            visit(Read::Option {
                arg,
                words: &args[start..at],
                value,
            });
            continue;
        }
        if let Some(mut shorts) = word.to_short() {
            filling = false;
            // A short that is not UTF-8 names no option and ends the cluster.
            while let Some(Ok(short)) = shorts.next_flag() {
                let arg = named(&chain, Name::Short(short));
                let Some(valued) = arg.filter(|arg| arg.get_action().takes_values()) else {
                    visit(Read::Option {
                        arg,
                        words: &args[start..at],
                        value: None,
                    });
                    continue;
                };
                let rest = shorts.clone().next_value_os();
                let equals = valued.is_require_equals_set();
                let value = match rest.map(|rest| rest.strip_prefix("=").ok_or(rest)) {
                    Some(Ok(value)) => Some(value),
                    // Without `=` the rest of the cluster is more shorts.
                    Some(Err(_)) if equals => {
                        visit(Read::Option {
                            arg,
                            words: &args[start..at],
                            value: None,
                        });
                        continue;
                    }
                    Some(Err(value)) => Some(value),
                    None if equals => None,
                    None => next_value(&raw, &mut cursor, &mut at),
                };
                let value = value.filter(|value| !value.is_empty());
                visit(Read::Option {
                    arg,
                    words: &args[start..at],
                    value,
                });
                break;
            }
            continue;
        }
        visit(Read::Operand(&args[start]));
        // An operand that no positional takes is a usage error, where clap
        // stops reading, so what follows has no reading of clap's: the
        // words after it are read as after one that fills the page images.
        let positional = innermost.get_positionals().nth(position);
        filling = positional.is_none_or(takes_more);
        if !filling {
            position += 1;
        }
    }
}

/// The next word of `raw` as the value of an option that takes one from
/// it, advancing `cursor` and `at` past it: none when it is `--` or spelled
/// as an option.
fn next_value<'r>(raw: &'r RawArgs, cursor: &mut ArgCursor, at: &mut usize) -> Option<&'r OsStr> {
    let next = raw.peek(cursor)?;
    if next.is_escape() || next.is_long() || next.is_short() {
        return None;
    }
    *at += 1;
    raw.next_os(cursor)
}

/// Whether the positional `arg` takes more than one value.
fn takes_more(arg: &clap::Arg) -> bool {
    matches!(arg.get_action(), clap::ArgAction::Append)
        || arg.get_num_args().is_some_and(|range| range.max_values() > 1)
}

/// The argument spelled `name`: of the innermost command of `chain` that
/// has one, else of the first command that does, searching the outermost
/// and each command before its subcommands. On a command line that parses
/// the innermost command has every option given after it, so the second
/// rule reads only a line that does not (an option given before its
/// subcommand), and it is a guess: only a parsed line tells whose such an
/// option is.
fn named<'c>(chain: &[&'c clap::Command], name: Name<'_>) -> Option<&'c clap::Arg> {
    chain
        .iter()
        .rev()
        .find_map(|command| spelled(command, name, false))
        .or_else(|| spelled(chain[0], name, true))
}

/// The argument of `command` spelled `name`, and with `deep` of its
/// subcommands as well.
fn spelled<'c>(command: &'c clap::Command, name: Name<'_>, deep: bool) -> Option<&'c clap::Arg> {
    let own = command.get_arguments().find(|arg| match name {
        Name::Long(long) => arg.get_long() == Some(long) || arg.get_all_aliases().unwrap_or_default().contains(&long),
        Name::Short(short) => {
            arg.get_short() == Some(short) || arg.get_all_short_aliases().unwrap_or_default().contains(&short)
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

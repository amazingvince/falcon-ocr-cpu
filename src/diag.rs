//! Diagnostics: every line the library and the command line print on
//! stderr goes through [`emit`] at a [`Level`] (the `note!` and `detail!`
//! macros). A program may install one [`Writer`] ([`set_writer`]) to style,
//! filter or hold the lines back; with none installed (the library alone,
//! unit tests) every line goes to stderr as it is, and a closed stderr (a
//! pager that quit) drops it instead of panicking.
use std::{fmt, io::Write as _, sync::OnceLock};

/// How much a diagnostic line matters, most important first. The order is
/// the one a writer filters by: showing a level shows every level before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    /// A failure: a line that starts with `error:`, or a page that failed.
    Error,
    /// A line that starts with `warning:`: the run goes on, but the user
    /// should know.
    Warning,
    /// Progress, results, hints and anything a flag asked for (`note!`).
    Note,
    /// An unrequested description of what the automatic configuration
    /// chose, such as the plan line or the decode tuner's choice
    /// (`detail!`).
    Detail,
}

impl Level {
    /// The level of `line` emitted at `level`: a line that starts with
    /// `error:` or `warning:` is an error or a warning whatever it was
    /// emitted as, so the text and the level cannot disagree.
    pub(crate) fn of_line(level: Level, line: &str) -> Level {
        if line.starts_with("error:") {
            Level::Error
        } else if line.starts_with("warning:") {
            Level::Warning
        } else {
            level
        }
    }
}

/// Where diagnostic lines go once a program has installed it.
pub(crate) trait Writer: Sync {
    /// Write one diagnostic `line`, which has no trailing newline, at
    /// `level` (already [`Level::of_line`]).
    fn write(&self, level: Level, line: &str);
}

/// The installed writer, if any.
static WRITER: OnceLock<&'static dyn Writer> = OnceLock::new();

/// Install `writer` for the rest of the process. Only the first call
/// installs; a later one returns false and changes nothing.
pub(crate) fn set_writer(writer: &'static dyn Writer) -> bool {
    WRITER.set(writer).is_ok()
}

/// Write the line `args` at `level`: to the installed writer, or else to
/// stderr, ignoring a write error.
pub(crate) fn emit(level: Level, args: fmt::Arguments<'_>) {
    #[cfg(test)]
    if CAPTURED.with_borrow(Option::is_some) {
        let line = fmt::format(args);
        let level = Level::of_line(level, &line);
        CAPTURED.with_borrow_mut(|lines| lines.get_or_insert_default().push((level, line)));
        return;
    }
    match WRITER.get() {
        Some(writer) => {
            let line = fmt::format(args);
            writer.write(Level::of_line(level, &line), &line);
        }
        None => {
            let _ = writeln!(std::io::stderr().lock(), "{args}");
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The lines this thread emits while a test captures them ([`capture`]).
    static CAPTURED: std::cell::RefCell<Option<Vec<(Level, String)>>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` and return its result with the lines it emitted on this thread,
/// each with its level, which are not written.
#[cfg(test)]
pub(crate) fn capture<R>(f: impl FnOnce() -> R) -> (R, Vec<(Level, String)>) {
    CAPTURED.with_borrow_mut(|lines| *lines = Some(Vec::new()));
    let result = f();
    (result, CAPTURED.with_borrow_mut(Option::take).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prefix_sets_the_level() {
        assert_eq!(Level::of_line(Level::Note, "error: no model"), Level::Error);
        assert_eq!(Level::of_line(Level::Detail, "warning: page 3"), Level::Warning);
        assert_eq!(Level::of_line(Level::Note, "note: 2 pages"), Level::Note);
        assert_eq!(Level::of_line(Level::Detail, "decode threads: 8"), Level::Detail);
        assert_eq!(Level::of_line(Level::Error, "page 3 (a.png) failed"), Level::Error);
        // Only the start of the line counts.
        assert_eq!(Level::of_line(Level::Note, "page 3: error: x"), Level::Note);
        assert!(Level::Error < Level::Warning && Level::Warning < Level::Note && Level::Note < Level::Detail);
    }
}

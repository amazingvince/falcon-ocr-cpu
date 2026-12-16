//! Diagnostics: every line the library and the command line print on
//! stderr goes through [`emit`] at a [`Level`] that its call site states
//! (the `error!`, `warning!`, `note!` and `detail!` macros). A program may
//! install one [`Writer`] ([`set_writer`]) to style, filter or hold the
//! lines back; with none installed (the library alone, unit tests) every
//! line goes to stderr as it is, and a closed stderr (a pager that quit)
//! drops it instead of panicking. A line is its text alone: the writers
//! put the label of its level before it ([`Level::label`]), and nothing
//! reads a level, a filter or an exit code out of a line's text.
use std::{
    fmt,
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

/// How much a diagnostic line matters, most important first. The order is
/// the one a writer filters by: showing a level shows every level before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Level {
    /// A failure that ends the command (`error!`): the writers label it
    /// `error:`.
    Error,
    /// A page that failed, which the run reports as it happens and goes
    /// on after under `--keep-going`. It is shown wherever an error is,
    /// and its line starts with its own `failed` word, so it has no label.
    Failed,
    /// The run goes on, but something was lost, shortened, skipped,
    /// repaired or degraded, or the user should know (`warning!`): the
    /// writers label it `warning:`.
    Warning,
    /// Progress, results, hints and anything a flag asked for (`note!`).
    Note,
    /// An unrequested description of what the automatic configuration
    /// chose, such as the plan line or the decode tuner's choice
    /// (`detail!`).
    Detail,
}

impl Level {
    /// What the writers put before a line at this level: `error: ` or
    /// `warning: `, and nothing for the other levels.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Level::Error => "error: ",
            Level::Warning => "warning: ",
            Level::Failed | Level::Note | Level::Detail => "",
        }
    }
}

/// Where diagnostic lines go once a program has installed it.
pub(crate) trait Writer: Sync {
    /// Write one diagnostic `line`, which has no trailing newline and no
    /// label, at `level`: the writer puts [`Level::label`] before it.
    fn write(&self, level: Level, line: &str);
}

/// The installed writer, if any.
static WRITER: OnceLock<&'static dyn Writer> = OnceLock::new();

/// Install `writer` for the rest of the process. Only the first call
/// installs; a later one returns false and changes nothing.
pub(crate) fn set_writer(writer: &'static dyn Writer) -> bool {
    WRITER.set(writer).is_ok()
}

/// Whether stderr is known to be a file the command reads or writes, so
/// that no line may be written to it ([`seal`]).
static SEALED: AtomicBool = AtomicBool::new(false);

/// Drop every line from now on: stderr is a file that the command reads or
/// writes, and a line written to it would corrupt that file.
pub(crate) fn seal() {
    SEALED.store(true, Ordering::SeqCst);
}

/// Write the line `args` at `level`: to the installed writer, or else to
/// stderr with its label, ignoring a write error; nothing once [`seal`]ed.
pub(crate) fn emit(level: Level, args: fmt::Arguments<'_>) {
    #[cfg(test)]
    if CAPTURED.with_borrow(Option::is_some) {
        let line = fmt::format(args);
        CAPTURED.with_borrow_mut(|lines| lines.get_or_insert_default().push((level, line)));
        return;
    }
    // (The unit tests of the refusal that seals it share one process with
    // every other test; the binary's own tests check that nothing is
    // written.)
    if cfg!(not(test)) && SEALED.load(Ordering::SeqCst) {
        return;
    }
    match WRITER.get() {
        Some(writer) => writer.write(level, &fmt::format(args)),
        None => {
            let _ = write_plain(&mut std::io::stderr().lock(), level, args);
        }
    }
}

/// Write the line `args` at `level` to `out` as the fallback does when no
/// writer is installed: the level's label, the line and a newline.
fn write_plain(out: &mut impl std::io::Write, level: Level, args: fmt::Arguments<'_>) -> std::io::Result<()> {
    writeln!(out, "{}{args}", level.label())
}

#[cfg(test)]
thread_local! {
    /// The lines this thread emits while a test captures them ([`capture`]).
    static CAPTURED: std::cell::RefCell<Option<Vec<(Level, String)>>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` and return its result with the lines it emitted on this thread,
/// each with its level and without its label, which are not written.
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
    fn each_macro_emits_at_its_level() {
        let ((), lines) = capture(|| {
            error!("failed {}", 1);
            crate::warning!("lowered {}", 2);
            crate::note!("loaded {}", 3);
            crate::detail!("chose {}", 4);
        });
        assert_eq!(
            lines,
            [
                (Level::Error, "failed 1".to_owned()),
                (Level::Warning, "lowered 2".to_owned()),
                (Level::Note, "loaded 3".to_owned()),
                (Level::Detail, "chose 4".to_owned()),
            ]
        );
    }

    #[test]
    fn the_text_alone_never_sets_the_level() {
        // A line that spells a label is the level it was emitted at.
        let ((), lines) = capture(|| {
            crate::note!("warning: spelled out");
            crate::detail!("error: spelled out");
        });
        assert_eq!(
            lines,
            [
                (Level::Note, "warning: spelled out".to_owned()),
                (Level::Detail, "error: spelled out".to_owned()),
            ]
        );
    }

    #[test]
    fn the_fallback_labels_a_line_once() {
        let written = |level, text: &str| {
            let mut out = Vec::new();
            write_plain(&mut out, level, format_args!("{text}")).unwrap();
            String::from_utf8(out).unwrap()
        };
        assert_eq!(written(Level::Error, "x 1"), "error: x 1\n");
        assert_eq!(written(Level::Warning, "x 1"), "warning: x 1\n");
        assert_eq!(written(Level::Failed, "x 1"), "x 1\n");
        assert_eq!(written(Level::Note, "x 1"), "x 1\n");
        assert_eq!(written(Level::Detail, "x 1"), "x 1\n");
        // The label is the writer's to add, so a line that spells it too
        // shows it twice.
        assert_eq!(written(Level::Warning, "warning: x"), "warning: warning: x\n");
    }

    #[test]
    fn showing_a_level_shows_the_levels_before_it() {
        assert!(Level::Error < Level::Failed);
        assert!(Level::Failed < Level::Warning);
        assert!(Level::Warning < Level::Note);
        assert!(Level::Note < Level::Detail);
    }
}

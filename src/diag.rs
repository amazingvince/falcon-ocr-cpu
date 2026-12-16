//! Diagnostics: every line the library and the command line print on
//! stderr goes through [`emit`] at a [`Level`] that its call site states
//! (the `error!`, `warning!`, `note!` and `detail!` macros). A program may
//! install one [`Writer`] ([`set_writer`]) to style, filter or hold the
//! lines back; with none installed (the library alone, unit tests) every
//! line goes to stderr as it is, and a closed stderr (a pager that quit)
//! drops it instead of panicking. A line is its text alone: the writers
//! put the label of its level before it ([`Level::label`]), and nothing
//! reads a level, a filter or an exit code out of a line's text.
//!
//! Every line, and every text written to stderr whole (a usage error as
//! clap words it: [`emit_text`]), passes one [`Gate`] first: live, it is
//! written; held ([`hold`]), it waits in memory, in order, until
//! [`release`] writes it; sealed ([`seal`]), it is dropped. The command
//! line holds its lines while stderr is a regular file that may be one of
//! the files the command reads or writes, and releases or seals them once
//! it knows.
use std::{
    fmt,
    io::Write,
    sync::{
        Mutex, OnceLock, PoisonError,
        atomic::{AtomicU8, Ordering},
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

/// What reaches stderr: a diagnostic line, or a text written whole.
#[derive(Debug, PartialEq)]
pub(crate) enum Entry {
    /// A line at its level, without its label ([`emit`]).
    Line(Level, String),
    /// A text written as it is, with its newlines, and whether it holds
    /// colour escapes ([`emit_text`]).
    Text(String, bool),
}

/// The gate state in which every entry is written as it comes.
const LIVE: u8 = 0;
/// The gate state in which entries wait in memory.
const HELD: u8 = 1;
/// The gate state in which entries are dropped, for good.
const SEALED: u8 = 2;
/// The gate state while [`Gate::release`] writes the held entries: neither
/// held nor live, so that a panic while they are written (whose hook asks
/// [`Gate::is_held`]) does not release them again.
const RELEASING: u8 = 3;

/// What happens to an entry on its way to stderr: written (live), kept in
/// order until [`Gate::release`] (held), or dropped (sealed). Only live
/// turns into held, and sealed is final: a release after a seal writes
/// nothing.
pub(crate) struct Gate {
    /// [`LIVE`], [`HELD`], [`SEALED`] or [`RELEASING`].
    state: AtomicU8,
    /// The entries held, in order; the lock also orders a release with
    /// the entries that come while it writes.
    held: Mutex<Vec<Entry>>,
}

impl Gate {
    /// A live gate.
    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicU8::new(LIVE),
            held: Mutex::new(Vec::new()),
        }
    }

    /// The held entries, locked; a panic elsewhere does not lose them.
    fn entries(&self) -> std::sync::MutexGuard<'_, Vec<Entry>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Pass `entry`: to `write` while live, into memory while held,
    /// nowhere once sealed. A live gate takes no lock.
    pub(crate) fn pass(&self, entry: Entry, write: impl FnOnce(Entry)) {
        if self.state.load(Ordering::SeqCst) == LIVE {
            return write(entry);
        }
        let mut held = self.entries();
        // A release may have finished while this waited for the lock (it
        // holds the lock while it writes).
        match self.state.load(Ordering::SeqCst) {
            LIVE => {
                drop(held);
                write(entry);
            }
            HELD => held.push(entry),
            _ => {}
        }
    }

    /// Hold every entry from now on, unless the gate is sealed.
    pub(crate) fn hold(&self) {
        let _ = self
            .state
            .compare_exchange(LIVE, HELD, Ordering::SeqCst, Ordering::SeqCst);
    }

    /// Pass the held entries to `write`, in order, and go live; nothing
    /// once sealed. Entries that come meanwhile wait and follow them.
    pub(crate) fn release(&self, mut write: impl FnMut(Entry)) {
        let mut held = self.entries();
        if self.state.load(Ordering::SeqCst) != HELD {
            return;
        }
        self.state.store(RELEASING, Ordering::SeqCst);
        for entry in held.drain(..) {
            write(entry);
        }
        self.state.store(LIVE, Ordering::SeqCst);
    }

    /// Drop the held entries and every entry from now on.
    pub(crate) fn seal(&self) {
        let mut held = self.entries();
        self.state.store(SEALED, Ordering::SeqCst);
        held.clear();
    }

    /// Whether entries are held.
    pub(crate) fn is_held(&self) -> bool {
        self.state.load(Ordering::SeqCst) == HELD
    }

    /// Whether the gate is sealed.
    pub(crate) fn is_sealed(&self) -> bool {
        self.state.load(Ordering::SeqCst) == SEALED
    }
}

/// The gate of this process's stderr.
static GATE: Gate = Gate::new();

/// Hold every line from now on, until [`release`] or [`seal`]: stderr is a
/// file that may be one of the command's own.
pub(crate) fn hold() {
    GATE.hold();
}

/// Write the held lines in order, and every line from now on as it comes:
/// stderr is none of the command's files. Nothing once [`seal`]ed.
pub(crate) fn release() {
    GATE.release(write_entry);
}

/// Drop the held lines and every line from now on: stderr is a file that
/// the command reads or writes, and a line written to it would corrupt
/// that file.
pub(crate) fn seal() {
    GATE.seal();
}

/// Whether lines are held ([`hold`]).
pub(crate) fn is_held() -> bool {
    GATE.is_held()
}

/// Whether lines are dropped ([`seal`]).
pub(crate) fn is_sealed() -> bool {
    GATE.is_sealed()
}

/// Write the line `args` at `level`: to the installed writer, or else to
/// stderr with its label, ignoring a write error; later while held, never
/// once sealed.
pub(crate) fn emit(level: Level, args: fmt::Arguments<'_>) {
    #[cfg(test)]
    if CAPTURED.with_borrow(Option::is_some) {
        let line = fmt::format(args);
        CAPTURED.with_borrow_mut(|lines| lines.get_or_insert_default().push((level, line)));
        return;
    }
    GATE.pass(Entry::Line(level, fmt::format(args)), write_entry);
}

/// Write `text`, whole lines with their newlines, to stderr as it is,
/// through the gate as a line goes: a message worded and styled elsewhere
/// (clap's usage errors). `color` says whether it holds colour escapes,
/// which an old Windows console gets as console calls.
pub(crate) fn emit_text(text: String, color: bool) {
    GATE.pass(Entry::Text(text, color), write_entry);
}

/// Write `entry` to stderr: a line through the installed writer, else with
/// its label; a text as it is. A write error is ignored.
fn write_entry(entry: Entry) {
    match entry {
        Entry::Line(level, line) => match WRITER.get() {
            Some(writer) => writer.write(level, &line),
            None => {
                let _ = write_plain(&mut std::io::stderr().lock(), level, format_args!("{line}"));
            }
        },
        Entry::Text(text, true) => {
            let _ = anstream::AutoStream::always(std::io::stderr()).write_all(text.as_bytes());
        }
        Entry::Text(text, false) => {
            let _ = std::io::stderr().lock().write_all(text.as_bytes());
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

    /// A note `text`.
    fn note(text: &str) -> Entry {
        Entry::Line(Level::Note, text.to_owned())
    }

    #[test]
    fn a_held_gate_writes_its_lines_in_order_once_released() {
        let gate = Gate::new();
        let mut written = Vec::new();
        // Live: written as it comes.
        gate.pass(note("a"), |entry| written.push(entry));
        gate.hold();
        assert!(gate.is_held());
        gate.pass(Entry::Line(Level::Warning, "b".to_owned()), |_| {
            panic!("written while held")
        });
        gate.pass(Entry::Text("usage\n".to_owned(), false), |_| {
            panic!("written while held")
        });
        gate.pass(Entry::Line(Level::Error, "c".to_owned()), |_| {
            panic!("written while held")
        });
        assert_eq!(written, [note("a")]);
        // While it writes, the gate holds nothing more, so that a panic
        // hook asking it does not release the lines again.
        gate.release(|entry| {
            assert!(!gate.is_held() && !gate.is_sealed());
            written.push(entry);
        });
        assert!(!gate.is_held() && !gate.is_sealed());
        gate.pass(note("d"), |entry| written.push(entry));
        assert_eq!(
            written,
            [
                note("a"),
                Entry::Line(Level::Warning, "b".to_owned()),
                Entry::Text("usage\n".to_owned(), false),
                Entry::Line(Level::Error, "c".to_owned()),
                note("d"),
            ]
        );
        // A second release has nothing to write.
        gate.release(|_| panic!("released twice"));
    }

    #[test]
    fn a_sealed_gate_drops_what_it_held_and_everything_after() {
        let gate = Gate::new();
        gate.hold();
        gate.pass(note("held"), |_| panic!("written while held"));
        gate.seal();
        assert!(gate.is_sealed() && !gate.is_held());
        gate.pass(note("after"), |_| panic!("written once sealed"));
        // Neither a release nor a hold opens it again.
        gate.release(|_| panic!("released once sealed"));
        gate.hold();
        gate.pass(note("again"), |_| panic!("written once sealed"));
        assert!(gate.is_sealed());
        // A live gate seals too, as the first line it would write shows.
        let live = Gate::new();
        live.seal();
        live.pass(note("x"), |_| panic!("written once sealed"));
    }

    #[test]
    fn showing_a_level_shows_the_levels_before_it() {
        assert!(Level::Error < Level::Failed);
        assert!(Level::Failed < Level::Warning);
        assert!(Level::Warning < Level::Note);
        assert!(Level::Note < Level::Detail);
    }
}

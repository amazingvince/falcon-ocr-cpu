//! The lines and the bytes bar a download shows ([`Notes`]).
use std::time::{Duration, Instant};

use super::amount;
use crate::{
    cli::{
        fetch::{ATTEMPTS, Event},
        ui::Status,
    },
    diag::Level,
};

/// Shows a download's events: as the lines `focr` prints ([`Notes::line`])
/// and, on a terminal, as a bytes bar on the status line
/// ([`Notes::draw`]). Each event makes a line as it happens, except
/// `Received`: it moves the bar, or without one makes a progress line at
/// most every `every` while a file downloads. Every line is a note, which
/// -q hides, except the wait for another process's lock, a `warning:` like
/// the line that announces the download ([`Lookup::download`]).
///
/// [`Lookup::download`]: super::Lookup::download
pub(crate) struct Notes {
    /// The longest wait between two progress lines of a file.
    every: Duration,
    /// Whether a bar shows the progress, in place of the progress lines.
    bar: bool,
    /// The file downloading, as of its last progress line (or its start).
    file: Option<Mark>,
}

/// A downloading file as of its last progress line.
#[derive(Clone, Copy)]
struct Mark {
    /// The file.
    name: &'static str,
    /// Its size in bytes.
    total: u64,
    /// When the line was printed.
    at: Instant,
    /// Bytes on disk then.
    position: u64,
}

impl Notes {
    /// Notes with a progress line at most every `every`, or, with `bar` (a
    /// status line is drawn), a bytes bar instead.
    pub(crate) fn new(every: Duration, bar: bool) -> Self {
        Self { every, bar, file: None }
    }

    /// Drive `status`'s bytes bar from `event` when the notes have one: a
    /// bar per file from its start (at its resume point), moved as bytes
    /// arrive (back, when a source starts the file again), and the
    /// spinner's `load` again once the file is verified. The bar reads
    /// `download`: the line above it names the file, which would push the
    /// bar past 80 columns.
    pub(crate) fn draw(&self, event: &Event, status: &Status) {
        if !self.bar {
            return;
        }
        match *event {
            Event::Start {
                total, resumed_from, ..
            } => status.bytes("download", total, resumed_from),
            Event::Received { position, .. } => status.position(position),
            Event::Done { .. } => status.spin("load"),
            Event::Waiting { .. } | Event::Retry { .. } => {}
        }
    }

    /// The line `event` makes at `now`, if any, with its level: a note, but
    /// for the wait on another download, a warning that `-q` still shows,
    /// as the wait has no end of its own and would otherwise look like a
    /// hang.
    pub(crate) fn line(&mut self, event: &Event, now: Instant) -> Option<(Level, String)> {
        let level = match event {
            Event::Waiting { .. } => Level::Warning,
            Event::Start { .. } | Event::Received { .. } | Event::Retry { .. } | Event::Done { .. } => Level::Note,
        };
        self.text(event, now).map(|line| (level, line))
    }

    /// The text of the line [`Notes::line`] returns.
    fn text(&mut self, event: &Event, now: Instant) -> Option<String> {
        match *event {
            Event::Waiting { ref lock } => Some(format!(
                "another focr is downloading into {}; waiting for it to finish (lock file {})",
                lock.parent().unwrap_or(lock).display(),
                lock.display()
            )),
            Event::Start {
                name,
                total,
                resumed_from,
            } => {
                self.file = Some(Mark {
                    name,
                    total,
                    at: now,
                    position: resumed_from,
                });
                Some(if resumed_from == 0 {
                    format!("downloading {name} ({})", amount(total))
                } else if resumed_from == total {
                    format!("verifying {name} ({}), downloaded before", amount(total))
                } else {
                    format!(
                        "downloading {name} ({}), resuming at {}",
                        amount(total),
                        amount(resumed_from)
                    )
                })
            }
            // The bar shows the bytes as they come.
            Event::Received { .. } if self.bar => None,
            Event::Received { name, position } => {
                let every = self.every;
                let mark = self.file.as_mut().filter(|mark| mark.name == name)?;
                if position < mark.position {
                    // The source sent the file from its first byte again:
                    // measure from here.
                    *mark = Mark {
                        at: now,
                        position,
                        ..*mark
                    };
                    return None;
                }
                let elapsed = now.saturating_duration_since(mark.at);
                if elapsed < every || elapsed.is_zero() {
                    return None;
                }
                let rate = (position - mark.position) as f64 / elapsed.as_secs_f64() / 1e6;
                mark.at = now;
                mark.position = position;
                Some(format!(
                    "{name}: {:.0} of {:.0} MB ({:.0}%), {rate:.1} MB/s",
                    position as f64 / 1e6,
                    mark.total as f64 / 1e6,
                    100.0 * position as f64 / mark.total.max(1) as f64
                ))
            }
            Event::Retry {
                name,
                ref reason,
                attempt,
                delay,
            } => Some(if delay.is_zero() {
                format!("{name}: {reason}; retrying now (attempt {attempt} of {ATTEMPTS})")
            } else {
                format!(
                    "{name}: {reason}; retrying in {} s (attempt {attempt} of {ATTEMPTS})",
                    delay.as_secs()
                )
            }),
            Event::Done { name } => {
                self.file = None;
                Some(format!("verified {name} against its pinned SHA-256"))
            }
        }
    }
}

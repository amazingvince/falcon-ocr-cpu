//! The pages of a run between recognition and the output: each finished,
//! queued or failed page waits in its slot until every earlier page has
//! been written, so records stay in input order.
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
};

use anyhow::Result;

use super::super::{sink::Sink, ui};
use crate::{
    FinishReason, Mode, OcrResult,
    book::{self, Summary},
};

/// How a run reports the pages it writes on stderr: a line per page
/// ([`ui::page_line`]), or for a run of one page, that page's line alone at
/// the end in place of the summary ([`ui::single_line`]). A page that fails
/// has its line at once in either, as an error ([`emit_result`]). On a
/// terminal a run of several text pages also has a header before each
/// page's text ([`Report::header`]).
#[derive(Default)]
pub(crate) struct Report {
    /// Whether the run has one page, whose line waits for the run's end.
    pub(crate) single: bool,
    /// Whether the pages' text streams to the terminal, so their lines are
    /// dim.
    pub(crate) streamed: bool,
    /// That page's line, once it has been written.
    pub(crate) line: Option<String>,
    /// The header of each page, by its place in the run, when the report
    /// prints them: in a run of several text pages on a terminal whose
    /// text does not stream (a stream prints its own as each page's text
    /// starts).
    pub(crate) headers: Vec<String>,
}

impl Report {
    /// Print the header of page `number` (from 1), dim, right before its
    /// text is written, if the run has headers ([`Report::headers`]).
    pub(crate) fn header(&self, number: usize) {
        let Some(header) = number.checked_sub(1).and_then(|index| self.headers.get(index)) else {
            return;
        };
        match ui::installed() {
            Some(ui) => ui.dim(header),
            None => note!("{header}"),
        }
    }

    /// Print `line`, a page's line: dim when the page's text streamed to
    /// the terminal, where it should not draw the eye from the text.
    pub(crate) fn say(&self, line: &str) {
        match ui::installed().filter(|_| self.streamed) {
            Some(ui) => ui.dim(line),
            None => note!("{line}"),
        }
    }
}

/// Slot state in `RunJob::run` for in-order emission and deferred Pass 2 / Pass 3
/// escalation.
pub(crate) enum PageSlot {
    /// Completed page ready to emit once all earlier pages have been emitted.
    Ready(OcrResult),
    /// Pass-1 page queued for deferred escalation.
    NeedsEscalation(OcrResult),
    /// Deferred page error under `--keep-going`.
    Error(anyhow::Error),
}

/// Write one completed or failed page to `sink`, update `summary`, and emit the
/// page's warnings (a kept escalation, the repetition stop), the header before
/// its text ([`Report::header`]) and its line on stderr: as `report` says, or
/// for a page that failed, at once, as an error.
/// `page` is the input's index, which its record keeps; on stderr the page is
/// `number` of the run's `total`, counted from 1, as the page lines count.
pub(crate) fn emit_result<W: std::io::Write>(
    sink: &mut Sink<W>,
    summary: &mut Summary,
    report: &mut Report,
    path: &Path,
    page: usize,
    number: usize,
    total: usize,
    result: Result<&OcrResult, &anyhow::Error>,
) -> Result<()> {
    let label = || ui::page_label(number, total, path);
    match result {
        Ok(result) => {
            if let Some(error) = &result.escalation_error {
                let kept_label = result.mode.map_or("primary", Mode::label);
                warning!("{}: kept the {kept_label}-mode result: {error}", label());
            }
            if result.finish_reason == FinishReason::Repetition {
                warning!(
                    "{}: the repetition stop ended the page after {} tokens; use --stop-repetition=false to \
                     read through repeated or templated content",
                    label(),
                    result.output_tokens
                );
            }
            report.header(number);
            // A page that is not written stays in its slot, and the run's end
            // counts it ([`settle`]).
            sink.page(path, page, result)?;
            summary.done += 1;
            if report.single {
                report.line = Some(ui::single_line(result));
            } else {
                report.say(&ui::page_line(number, total, path, Ok(result)));
            }
            Ok(())
        }
        Err(error) => {
            // The one line of a failed page, in a run of one page too. It is
            // shown wherever an error is, so `-q` shows it, and it is never
            // dim: its `failed` stays red when the text streams.
            crate::diag::emit(
                crate::diag::Level::Failed,
                format_args!("{}", ui::page_line(number, total, path, Err(error))),
            );
            sink.error(path, page, error)?;
            summary.failed += 1;
            Ok(())
        }
    }
}

/// Flush contiguous leading [`PageSlot::Ready`] entries (and [`PageSlot::Error`]
/// entries when `flush_errors` is true) starting at `*next_emit`.
pub(crate) fn flush_leading_slots<W: std::io::Write>(
    slots: &mut [Option<PageSlot>],
    next_emit: &mut usize,
    todo: &[(usize, &PathBuf)],
    sink: &mut Sink<W>,
    summary: &mut Summary,
    report: &mut Report,
    flush_errors: bool,
) -> Result<()> {
    while let Some(slot) = slots.get_mut(*next_emit) {
        let res = match slot.as_ref() {
            Some(PageSlot::Ready(result)) => Ok(result),
            Some(PageSlot::Error(error)) if flush_errors => Err(error),
            _ => break,
        };
        let (page, path) = todo[*next_emit];
        emit_result(sink, summary, report, path, page, *next_emit + 1, todo.len(), res)?;
        *slot = None;
        *next_emit += 1;
    }
    Ok(())
}

/// The finished pages a run ends without writing ([`settle`]).
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Unwritten {
    /// Those the held file keeps, which a later `--resume` takes over.
    pub(crate) kept: usize,
    /// Those nothing keeps, which a later `--resume` reads again.
    pub(crate) lost: usize,
}

/// Count, once the run has written all it will, the pages from `next_emit`
/// on, the first page the output has not received, into `summary`, so
/// that it says what the next run finds: a page that finished (its slot
/// holds a result, the page whose write failed included, or it finished
/// behind an earlier page, `waited`, and never reached the output) is not
/// written, a page whose failure has no record yet failed, and only a page
/// that never finished was not run. `summary.not_run` counts on arrival
/// the pages that did not reach the output's callback, so a page that only
/// waited moves from it to not written. Returns the finished pages, split
/// by whether the held file keeps them (`keeps`, by slot): the state a
/// later `--resume` takes over.
pub(crate) fn settle(
    summary: &mut Summary,
    slots: &[Option<PageSlot>],
    next_emit: usize,
    waited: &[bool],
    keeps: impl Fn(usize) -> bool,
) -> Unwritten {
    let mut unwritten = Unwritten::default();
    for (index, slot) in slots.iter().enumerate().skip(next_emit) {
        match slot {
            Some(PageSlot::Error(_)) => {
                summary.failed += 1;
                continue;
            }
            Some(PageSlot::Ready(_) | PageSlot::NeedsEscalation(_)) => {}
            None if waited.get(index) == Some(&true) => summary.not_run -= 1,
            None => continue,
        }
        match keeps(index) {
            true => unwritten.kept += 1,
            false => unwritten.lost += 1,
        }
    }
    summary.unwritten = unwritten.kept + unwritten.lost;
    unwritten
}

/// The warning about the finished pages a run ends without writing: `kept`
/// of them saved in the held file `held` for `--resume` to take over
/// ([`book::Held::keeps`]), `lost` of them not, which `--resume` reads
/// again. It says only what is true of those pages: without a held file
/// (no regular `--records` file) nothing is saved, and nothing is said of
/// `--resume`.
pub(crate) fn unwritten_warning(kept: usize, lost: usize, held: Option<&Path>) -> Option<String> {
    let total = kept + lost;
    if total == 0 {
        return None;
    }
    let pages = format!("{total} finished page(s) are not in the output");
    Some(match held {
        None => pages,
        Some(held) if lost == 0 => format!("{pages}; {} keeps them for --resume to take over", held.display()),
        Some(_) if kept == 0 => format!("{pages}; none of them is saved, so --resume reads them again"),
        Some(held) => format!(
            "{pages}; {} keeps {kept} of them for --resume to take over, and --resume reads the other {lost} again",
            held.display()
        ),
    })
}

/// The pages of the records file after this run's records: those `before`
/// holds done (the file's pages when the run started), then the record of
/// each page of `written`, the run's pages whose records were written, in
/// order, a failed one where `failed` holds its index. The last record of
/// a page decides ([`book::Pages`]), as a later `--resume` reads the file.
pub(crate) fn pages_after<T>(
    before: &book::Pages<T>,
    written: &[(usize, &PathBuf)],
    failed: &HashSet<usize>,
) -> book::Pages {
    let mut pages = before.done_only();
    for (index, (_, path)) in written.iter().enumerate() {
        pages.settle(&path.to_string_lossy(), (!failed.contains(&index)).then_some(()));
    }
    pages
}

/// Keep the escalation requests that can reach the output in input order.
pub(crate) fn keep_writable_escalations(slots: &[Option<PageSlot>], next_emit: usize, pending: &mut Vec<usize>) {
    let end = (next_emit..slots.len())
        .find(|&index| slots[index].is_none())
        .unwrap_or(slots.len());
    pending.retain(|&index| index < end);
}

/// Put the first attempts an earlier run held back (`held`, by input path)
/// into the `slots` of their pages, as that run left them: queued for
/// escalation again (`pending_esc`) where `needs_escalation` says so, else
/// ready to write. Returns how many pages were taken over, and how many of
/// them are queued.
pub(crate) fn take_over_held(
    held: &mut std::collections::HashMap<String, OcrResult>,
    todo: &[(usize, &PathBuf)],
    slots: &mut [Option<PageSlot>],
    pending_esc: &mut Vec<usize>,
    needs_escalation: impl Fn(&OcrResult) -> bool,
) -> (usize, usize) {
    let (mut resumed, mut queued) = (0, 0);
    for (index, (_, path)) in todo.iter().enumerate() {
        let Some(result) = held.remove(path.to_string_lossy().as_ref()) else {
            continue;
        };
        resumed += 1;
        slots[index] = Some(if needs_escalation(&result) {
            queued += 1;
            pending_esc.push(index);
            PageSlot::NeedsEscalation(result)
        } else {
            PageSlot::Ready(result)
        });
    }
    (resumed, queued)
}

/// The decode-thread tuner's choice, on the page that carries it.
pub(crate) fn print_tuning(result: &OcrResult) {
    if let Some(tuning) = &result.decode_tuning {
        detail!("{tuning}");
    }
}

#[cfg(test)]
mod tests;

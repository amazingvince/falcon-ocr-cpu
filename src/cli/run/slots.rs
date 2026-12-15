//! The pages of a run between recognition and the output: each finished,
//! queued or failed page waits in its slot until every earlier page has
//! been written, so records stay in input order.
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::Result;

use crate::{
    Mode, OcrResult,
    book::{Sink, Summary},
};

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

/// Write one completed or failed page to `sink`, update `summary`, and emit any
/// escalation warning or `--progress` line.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_result<W: std::io::Write>(
    sink: &mut Sink<W>,
    summary: &mut Summary,
    path: &Path,
    page: usize,
    total_pages: usize,
    started: Instant,
    progress: bool,
    result: Result<&OcrResult, &anyhow::Error>,
) -> Result<()> {
    match result {
        Ok(result) => {
            if let Some(error) = &result.escalation_error {
                let kept_label = result.mode.map_or("primary", Mode::label);
                note!(
                    "warning: page {page} ({}): kept the {kept_label}-mode result: {error}",
                    path.display()
                );
            }
            match sink.page(path, page, result) {
                Ok(()) => {
                    summary.done += 1;
                    if progress {
                        let elapsed = started.elapsed().as_secs_f64();
                        let rate = if elapsed > 0.0 {
                            summary.done as f64 * 3600.0 / elapsed
                        } else {
                            0.0
                        };
                        note!(
                            "page {}/{} ({}): {} tokens in {:.2} s ({:.1} pages/hour)",
                            summary.done + summary.failed,
                            total_pages,
                            path.display(),
                            result.output_tokens,
                            result.timings.total_ms / 1000.0,
                            rate
                        );
                    }
                    Ok(())
                }
                Err(error) => {
                    summary.failed += 1;
                    Err(error)
                }
            }
        }
        Err(error) => {
            summary.failed += 1;
            note!("page {page} ({}) failed: {error:#}", path.display());
            sink.error(path, page, error)
        }
    }
}

/// Flush contiguous leading [`PageSlot::Ready`] entries (and [`PageSlot::Error`]
/// entries when `flush_errors` is true) starting at `*next_emit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_leading_slots<W: std::io::Write>(
    slots: &mut [Option<PageSlot>],
    next_emit: &mut usize,
    todo: &[(usize, &PathBuf)],
    sink: &mut Sink<W>,
    summary: &mut Summary,
    started: Instant,
    progress: bool,
    flush_errors: bool,
) -> Result<()> {
    while let Some(slot) = slots.get_mut(*next_emit) {
        let res = match slot.as_ref() {
            Some(PageSlot::Ready(result)) => Ok(result),
            Some(PageSlot::Error(error)) if flush_errors => Err(error),
            _ => break,
        };
        let (page, path) = todo[*next_emit];
        emit_result(sink, summary, path, page, todo.len(), started, progress, res)?;
        *slot = None;
        *next_emit += 1;
    }
    Ok(())
}

/// Count completed Pass-1 pages (`Ready` or `NeedsEscalation`) still buffered
/// in `slots[next_emit..]` behind an unescalated earlier page when an error
/// stops the run before Pass 2.
pub(crate) fn count_buffered_pass1(slots: &[Option<PageSlot>], next_emit: usize) -> usize {
    slots.get(next_emit..).map_or(0, |tail| {
        tail.iter()
            .filter(|s| matches!(s, Some(PageSlot::Ready(_) | PageSlot::NeedsEscalation(_))))
            .count()
    })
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
        note!("{tuning}");
    }
}

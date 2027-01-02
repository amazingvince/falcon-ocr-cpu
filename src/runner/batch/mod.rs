//! Continuous batching for `--batch-size N` (`Runner::recognize_files_streaming`
//! and `Runner::recognize_files_pipelined`): up to N pages decode in joint
//! steps, and a page that finishes leaves its row at once, releasing its
//! cache, for the next page, which joins with its own fitted output budget.
//! Results still reach the caller in input order. [`Scheduler`] makes the
//! decisions and [`drive`] runs them against an [`Engine`]: the runner's
//! pages here, a mock in the tests.
//!
//! Tokens are those of each page run alone, which the repository promises
//! for batches (`tests/batch_parity.rs`): each row of a joint step computes
//! that page's single-row step (per-row attention, per-row screened head,
//! multi-row dots bitwise equal to the single-row ones), so a page's tokens
//! do not depend on which pages share its steps or when it joined. The fixed
//! cohorts of `recognize_files`, `recognize_batch` and traced runs decode a
//! chunk to its smallest fitted budget; here every page keeps its own, as it
//! would alone.
//!
//! When speculation is active on a split KV cache and fewer than `MAX_ROWS` (12)
//! pages are in flight, active rows propose speculative trees up to the
//! remaining `MAX_ROWS - pages` row budget (`draft_trees_global_batch` with
//! `DraftHead`, or linear chains packed as trees when n-gram drafting is
//! selected) and verify them in one joint `forward_batch_trees` pass (falling
//! back to 1-token joint steps when all `MAX_ROWS` slots are occupied or
//! speculation is off).
//! A page that starts with no other page decoding or left to start (a single
//! input, or the last page once the others are done) runs as a single page
//! does, unless its prefill has already run on the second pool (`--pipeline`),
//! in which case it decodes as a single active row with full speculative budget.
//! Finished rows feed the document history in the order they finish, so later
//! single-page n-gram runs draft from every earlier page (drafts never change
//! tokens).
//!
//! Without the pipeline, a page is read and prefilled on the runner's pool
//! when a row frees, which pauses the other rows for that prefill. With it,
//! the prefetch thread reads and prepares the next pages, and the next page
//! prefills on the second pool while the rows decode (see `pipeline.rs` for
//! the pool's size and when it starts); the page joins as soon as a row is
//! free and its prefill is done, or at once when no row is decoding.
use std::{path::Path, sync::mpsc};

use anyhow::Result;

use super::{
    OcrResult, Runner,
    pipeline::{PREFETCH, Pipeline, SidePool},
    stream::Emitter,
};
use crate::{
    config::GenerationOptions,
    trace::{NoTrace, Trace},
    transcript_draft::TranscriptDrafter,
};
use feed::{Ahead, Inline};
use rows::Rows;
use schedule::drive;

mod feed;
mod rows;
mod schedule;

impl Runner {
    /// Continuous batching of `paths`, each page read and prefilled as it
    /// starts, reporting joint decode steps to `trace`.
    pub(super) fn stream_rows<P: AsRef<Path>>(
        &self,
        paths: &[P],
        options: &GenerationOptions,
        trace: &mut dyn Trace,
        emit: &mut Emitter<'_, Result<OcrResult>>,
    ) {
        self.stream_rows_with_priors(paths, options, Vec::new(), trace, emit);
    }

    /// Continuous batching of `paths` with optional per-page prior-rung
    /// transcript drafters, reporting joint decode steps to `trace`.
    pub(super) fn stream_rows_with_priors<P: AsRef<Path>>(
        &self,
        paths: &[P],
        options: &GenerationOptions,
        priors: Vec<Option<TranscriptDrafter>>,
        trace: &mut dyn Trace,
        emit: &mut Emitter<'_, Result<OcrResult>>,
    ) {
        // Each call is one document for cross-page drafts.
        if let Some(mut history) = self.document_history() {
            history.clear();
        }
        let feed = Inline {
            runner: self,
            paths,
            options,
        };
        let _ = drive(
            &mut Rows::new(self, options, paths.len(), priors, feed, trace),
            self.config.batch_size,
            paths.len(),
            emit,
        );
    }

    /// Continuous batching of `paths` with the page pipeline: the prefetch
    /// thread prepares pages, and the next page prefills on the second pool
    /// while the rows decode.
    pub(super) fn stream_rows_pipelined<P: AsRef<Path> + Sync>(
        &self,
        paths: &[P],
        options: &GenerationOptions,
        pipeline: &Pipeline,
        priors: Vec<Option<TranscriptDrafter>>,
        emit: &mut Emitter<'_, Result<OcrResult>>,
    ) {
        // Each call is one document for cross-page drafts.
        if let Some(mut history) = self.document_history() {
            history.clear();
        }
        let side_pool = SidePool::new();
        let side = || self.side_pool(&side_pool, pipeline);
        let prefill = |prepared| self.prefill_row(prepared, options);
        let mut no_trace = NoTrace;
        std::thread::scope(|scope| {
            let (sender, queue) = mpsc::sync_channel(PREFETCH);
            scope.spawn(move || self.read_pages(paths, options, sender));
            // The queue lives in the feed or in the side prefill that holds
            // it; both end with this scope's work, which ends the prefetch
            // thread even when the run stopped early.
            let feed = Ahead::new(scope, &prefill, &self.pool, &side, paths.len(), queue);
            let _ = drive(
                &mut Rows::new(self, options, paths.len(), priors, feed, &mut no_trace),
                self.config.batch_size,
                paths.len(),
                emit,
            );
        });
    }
}

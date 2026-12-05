//! The runner's [`Engine`]: rows of pages decoded jointly, each prefilled
//! as a single page is and finished with its own result.
use std::time::Instant;

use anyhow::{Context, Result};

use super::{
    super::{
        DecodeTeam, Decoder, FinishReason, OcrResult, Prefilled, Runner, Timings,
        cohort::{BatchInput, Planned, PreparedPage},
        generate::{Generation, Page},
        select_with_margin, validate_prepared_bounds,
    },
    feed::{Alone, Feed},
    schedule::{Engine, FinishOutcome},
};
use crate::{
    config::{GenerationOptions, HeadMode},
    model::{BatchWorkspace, Session},
    preprocess::{Crop, prepare_first_cropped_pruned},
    router::{RoutePolicy, RoutedAttempt},
    trace::{NoTrace, Trace},
};

/// A page prefilled for a row (`Runner::prefill_row`).
pub(super) struct Started {
    /// Sealed transformer KV session.
    session: Session,
    /// Token accumulator seeded with the first prefill token.
    generation: Generation,
    /// It ended at its first token (a stop token, or a budget of one).
    finished: bool,
    /// Computed route and optional full-cap fallback image.
    route: Option<Planned>,
    /// Prepared input width in pixels.
    width: usize,
    /// Prepared input height in pixels.
    height: usize,
    /// Applied margin crop, if any.
    crop: Option<Crop>,
    /// Count of blank patches pruned, if pruning was active.
    pruned_patches: Option<usize>,
    /// Prompt + image patch token count.
    input_tokens: usize,
    /// True when `max_new_tokens` was clamped to fit `max_seq_len`.
    budget_clamped: bool,
    /// The preparation and prefill stages.
    timings: Timings,
}

/// Per-page speculative decoding state carried across joint batch steps.
struct RowSpec {
    /// Per-page n-gram drafter.
    ngram: crate::draft::NgramDrafter,
    /// Trained draft-head KV state when drafting with `DraftHead`.
    head_state: Option<crate::draft_head::DraftState>,
    /// Verified tokens whose target features sit in `session.features`
    /// (`fed[r]` is the output of feature row `fed_rows[r]`).
    fed: Vec<u32>,
    /// Feature row indices in `session.features` matching `fed`.
    fed_rows: Vec<usize>,
    /// Proposed draft tree for the upcoming joint verification step.
    tree: crate::draft_head::DraftTree,
    /// Reusable buffer for linear n-gram draft proposals.
    draft_buf: Vec<u32>,
}

/// A page in its row: everything but its session, which [`Rows`] keeps
/// with the others for the joint step.
pub(super) struct Row {
    /// Index into `Rows::sessions`.
    session: usize,
    /// Token accumulator, repetition detector, and margin tracker.
    generation: Generation,
    /// Computed route and optional full-cap fallback image.
    route: Option<Planned>,
    /// Prepared input width in pixels.
    width: usize,
    /// Prepared input height in pixels.
    height: usize,
    /// Applied margin crop, if any.
    crop: Option<Crop>,
    /// Count of blank patches pruned, if pruning was active.
    pruned_patches: Option<usize>,
    /// Prompt + image patch token count.
    input_tokens: usize,
    /// True when `max_new_tokens` was clamped to fit `max_seq_len`.
    budget_clamped: bool,
    /// Preparation and prefill timings.
    timings: Timings,
    /// When its first joint step started.
    decoding: Option<Instant>,
    /// Per-page speculative state when continuous batching speculates on a
    /// split cache.
    spec: Option<RowSpec>,
}

/// The runner's [`Engine`]: rows of pages from `feed`, decoded jointly on
/// the runner's pool and decode team.
pub(super) struct Rows<'r, F> {
    /// Owning runner.
    runner: &'r Runner,
    /// Base generation options requested by the caller.
    options: &'r GenerationOptions,
    /// Page feed supplying prepared/prefilled inputs.
    feed: F,
    /// Vocabulary stop-token IDs.
    stops: Vec<u32>,
    /// True when decoding uses the INT8 screened vocabulary head.
    screen: bool,
    /// Every started page's session, in start order; a finished page's
    /// cache is released and its empty session stays so indices hold.
    sessions: Vec<Session>,
    /// Each page's row while it decodes.
    rows: Vec<Option<Row>>,
    /// Shared multi-row decode workspace.
    batch: BatchWorkspace,
    /// Scratch of one step: the fed tokens, the sessions, the selections,
    /// optional margins, and per-row probe flags.
    tokens: Vec<u32>,
    /// Active session indices for the current joint step.
    indices: Vec<usize>,
    /// Selected greedy token IDs for the current plain step.
    selected: Vec<u32>,
    /// Optional `L_top1 - L_top2` margins for the current plain step.
    margins: Vec<Option<f32>>,
    /// Per-row margin-probe flags for the current plain step.
    probe_rows: Vec<bool>,
    /// The result of the page that ran alone.
    alone: Option<(usize, OcrResult)>,
    /// Persistent decode team held across consecutive joint decode steps and
    /// released before any inline prefill (`start`).
    team: Option<DecodeTeam<'r>>,
    /// Reusable multi-page scratch for batched [`crate::draft_head::DraftHead`]
    /// updates and root drafting.
    draft_batch: crate::draft_head::BatchDraftScratch,
    /// Optional `--tune phases=1` batch-draft profiler.
    draft_profile: Option<DraftProfile>,
    /// Step-level trace observer.
    trace: &'r mut dyn Trace,
}

/// Diagnostic counters printed when `--tune phases=1` is active on batched decode.
#[derive(Default)]
struct DraftProfile {
    /// Joint speculative decode steps executed.
    steps: usize,
    /// Active page-steps summed across `steps`.
    page_steps: usize,
    /// Root draft-head evaluations executed.
    head_roots: usize,
    /// All non-root verification rows, including competing siblings.
    proposed: usize,
    /// Matching children on verified paths, excluding the target's bonus token.
    matched: usize,
    /// Cumulative wall time spent proposing trees.
    drafting: std::time::Duration,
}

impl Drop for DraftProfile {
    fn drop(&mut self) {
        crate::note!(
            "batch drafts: steps={} page_steps={} head_roots={} proposed={} matched={} draft_ms={:.3}",
            self.steps,
            self.page_steps,
            self.head_roots,
            self.proposed,
            self.matched,
            self.drafting.as_secs_f64() * 1000.
        );
        crate::model::report_decode_phases(true);
    }
}

impl<'r, F: Feed<Prepared = PreparedPage, Item = Started>> Rows<'r, F> {
    /// Rows for `pages` pages from `feed`, as many as the runner's batch size,
    /// with the joint step's workspace reserved.
    pub(super) fn new(
        runner: &'r Runner,
        options: &'r GenerationOptions,
        pages: usize,
        feed: F,
        trace: &'r mut dyn Trace,
    ) -> Self {
        let rows = if runner.speculation.is_some() {
            runner.config.batch_size.max(crate::head_screen::MAX_ROWS)
        } else {
            runner.config.batch_size
        };
        let c = &runner.model.config;
        let screen = runner.head == HeadMode::Screened;
        let mut batch = BatchWorkspace::new(rows, c);
        if screen {
            batch.reserve_screened_head(&runner.model, rows);
        }
        let mut draft_batch = crate::draft_head::BatchDraftScratch::default();
        if let Some(head) = runner.draft_head.as_deref()
            && runner.speculation.is_some()
        {
            head.reserve_batch_scratch(&mut draft_batch, rows, options.max_new_tokens.min(c.max_seq_len));
        }
        Self {
            runner,
            options,
            feed,
            stops: runner.tokenizer.stop_ids(),
            screen,
            sessions: Vec::with_capacity(pages),
            rows: (0..pages).map(|_| None).collect(),
            batch,
            tokens: Vec::with_capacity(rows),
            indices: Vec::with_capacity(rows),
            selected: Vec::with_capacity(rows),
            margins: Vec::with_capacity(rows),
            probe_rows: Vec::with_capacity(rows),
            alone: None,
            team: None,
            draft_batch,
            draft_profile: runner.config.tuning.phases.then(DraftProfile::default),
            trace,
        }
    }

    /// Push any pending verified target features from the immediately preceding
    /// forward into each page's [`crate::draft_head::DraftState`], clearing
    /// `spec.fed` and `spec.fed_rows` before the next forward overwrites or
    /// resizes `session.features`.
    fn flush_pending_draft_feeds(&mut self, pages: &[usize]) -> Result<()> {
        let Some(h) = self.runner.draft_head.as_deref() else {
            return Ok(());
        };
        let has_pending = pages.iter().any(|&page| {
            self.rows[page]
                .as_ref()
                .and_then(|r| r.spec.as_ref())
                .is_some_and(|s| !s.fed.is_empty() && s.head_state.is_some())
        });
        if !has_pending {
            return Ok(());
        }
        let simd = self.sessions[self.indices[0]].simd();
        let runner = self.runner;
        for chunk in pages.chunks(crate::head_screen::MAX_ROWS) {
            let mut taken: [crate::draft_head::DraftState; crate::head_screen::MAX_ROWS] = Default::default();
            let mut feed_pages = [0_usize; crate::head_screen::MAX_ROWS];
            let mut feed_count = 0_usize;
            for &page in chunk {
                let row = self.rows[page].as_mut().context("a decoding page has a row")?;
                if let Some(spec) = row.spec.as_mut()
                    && !spec.fed.is_empty()
                    && let Some(st) = spec.head_state.take()
                {
                    taken[feed_count] = st;
                    feed_pages[feed_count] = page;
                    feed_count += 1;
                }
            }
            if feed_count == 0 {
                continue;
            }
            let mut tok_slices: [&[u32]; crate::head_screen::MAX_ROWS] = [&[]; crate::head_screen::MAX_ROWS];
            let mut sess_idx = [0_usize; crate::head_screen::MAX_ROWS];
            for i in 0..feed_count {
                let row = self.rows[feed_pages[i]].as_ref().unwrap();
                sess_idx[i] = row.session;
                tok_slices[i] = &row.spec.as_ref().unwrap().fed;
            }
            let rows_ref = &self.rows;
            let sessions_ref = &self.sessions;
            let model = &*runner.model;
            let draft_batch = &mut self.draft_batch;
            let states = &mut taken[..feed_count];
            let slices = &tok_slices[..feed_count];
            let res = if self.team.is_some() {
                h.push_rows_batch(
                    states,
                    slices,
                    |p, r| {
                        let row = rows_ref[feed_pages[p]].as_ref().unwrap();
                        let fed_row = row.spec.as_ref().unwrap().fed_rows[r];
                        sessions_ref[sess_idx[p]].features().expect("captured").row(fed_row)
                    },
                    model,
                    draft_batch,
                    simd,
                )
            } else {
                runner.pool.install(|| {
                    let _team = DecodeTeam::new(runner);
                    h.push_rows_batch(
                        states,
                        slices,
                        |p, r| {
                            let row = rows_ref[feed_pages[p]].as_ref().unwrap();
                            let fed_row = row.spec.as_ref().unwrap().fed_rows[r];
                            sessions_ref[sess_idx[p]].features().expect("captured").row(fed_row)
                        },
                        model,
                        draft_batch,
                        simd,
                    )
                })
            };
            for i in 0..feed_count {
                let spec = self.rows[feed_pages[i]].as_mut().unwrap().spec.as_mut().unwrap();
                spec.head_state = Some(std::mem::take(&mut taken[i]));
                if res.is_ok() {
                    spec.fed.clear();
                    spec.fed_rows.clear();
                }
            }
            res?;
        }
        Ok(())
    }

    /// Install a prefilled page into slot `page`, wiring its speculative state
    /// when split-cache drafting is active. Returns `true` while it needs
    /// further decode steps.
    fn install_started(&mut self, page: usize, started: Started) -> bool {
        let spec = if !started.finished
            && started.session.is_split()
            && let Some((max_draft, min_match)) = self.runner.speculation
        {
            let head_state = if let Some(h) = self.runner.draft_head.as_deref()
                && started.session.features().is_some()
            {
                Some(h.new_state(
                    crate::draft_head::DraftOptions {
                        confidence: self.runner.config.draft_confidence,
                        backoff: self.runner.config.tuning.draft_backoff,
                        window: h.resolve_window(self.runner.config.tuning.draft_window),
                        kv: self.runner.config.tuning.draft_kv,
                        path_gate: self.runner.config.tuning.draft_path_gate,
                    },
                    started.generation.max_new_tokens,
                ))
            } else {
                None
            };
            let mut fed = Vec::with_capacity(max_draft + 1);
            let mut fed_rows = Vec::with_capacity(max_draft + 1);
            if head_state.is_some() {
                fed.push(started.generation.last());
                fed_rows.push(0);
            }
            Some(RowSpec {
                ngram: crate::draft::NgramDrafter::new(min_match),
                head_state,
                fed,
                fed_rows,
                tree: crate::draft_head::DraftTree::default(),
                draft_buf: Vec::with_capacity(max_draft),
            })
        } else {
            None
        };
        let still_decoding = !started.finished;
        self.sessions.push(started.session);
        self.rows[page] = Some(Row {
            session: self.sessions.len() - 1,
            generation: started.generation,
            route: started.route,
            width: started.width,
            height: started.height,
            crop: started.crop,
            pruned_patches: started.pruned_patches,
            input_tokens: started.input_tokens,
            budget_clamped: started.budget_clamped,
            timings: started.timings,
            decoding: None,
            spec,
        });
        still_decoding
    }

    /// Turn a finished [`Row`] into its [`OcrResult`], attaching any recorded
    /// route and adding any prior safety-net attempt's time.
    fn finalize_row(&self, row: Row) -> Result<OcrResult> {
        let has_safety_net = row.route.as_ref().is_some_and(|(route, _)| route.safety_net.is_some());
        let mut timings = row.timings;
        timings.decode_ms = row
            .decoding
            .map_or(0.0, |decoding| decoding.elapsed().as_secs_f64() * 1000.0);
        timings.time_to_first_token_ms = if has_safety_net {
            timings.preprocessing_ms + timings.prefill_ms
        } else {
            timings.image_decode_ms + timings.preprocessing_ms + timings.prefill_ms
        };
        timings.total_ms = timings.time_to_first_token_ms + timings.decode_ms;
        let low_margin_digits = row.generation.recorded_low_margin_digits();
        let mut result = self.runner.finish_result(Page {
            tokens: row.generation.tokens,
            reason: row.generation.reason,
            width: row.width,
            height: row.height,
            crop: row.crop,
            pruned_patches: row.pruned_patches,
            input_tokens: row.input_tokens,
            teacher_forced: false,
            budget_clamped: row.budget_clamped,
            low_margin_digits,
            timings,
        })?;
        if let Some((route, _)) = row.route {
            if let Some(attempt) = &route.safety_net {
                result.timings.total_ms += attempt.total_ms;
            }
            result.route = Some(route);
        }
        Ok(result)
    }
}

impl<F: Feed<Prepared = PreparedPage, Item = Started>> Engine for Rows<'_, F> {
    type Output = OcrResult;

    fn ready(&mut self, page: usize) -> bool {
        self.feed.ready(page)
    }

    fn start(&mut self, page: usize, alone: bool) -> Result<bool> {
        // Drop the decode team before any inline prefill or single-page run
        // so its workers park and do not share cores with prefill.
        self.team = None;
        let started = if alone {
            match self.feed.take_alone(page)? {
                // Nothing would share its steps: it runs as a single page
                // does, drafts included (its tokens are the same either way).
                Alone::Prepared(prepared) => {
                    let result = self.runner.run_page(prepared, self.options, &mut NoTrace)?;
                    self.alone = Some((page, result));
                    return Ok(false);
                }
                Alone::Prefilled(started) => started,
            }
        } else {
            self.feed.take(page)?
        };
        Ok(self.install_started(page, started))
    }

    fn step(&mut self, pages: &[usize], finished: &mut Vec<usize>) -> Result<()> {
        self.trace.decode_start();
        let res = self.step_inner(pages, finished);
        if let Ok((rows, ms)) = res {
            self.trace.decode_step(rows, ms, 0);
        }
        self.trace.decode_end();
        res.map(|_| ())
    }

    fn finish(&mut self, page: usize) -> Result<FinishOutcome<OcrResult>> {
        if let Some((_, result)) = self.alone.take_if(|(alone, _)| *alone == page) {
            return Ok(FinishOutcome::Done(result));
        }
        let mut row = self.rows[page].take().context("a finished page has a row")?;
        self.sessions[row.session].retire_cache();
        if let Some((route, _)) = row.route.as_mut()
            && route.safety_net.is_none()
            && let Some(m) = row.generation.mean_margin64()
        {
            route.margin64 = Some(m);
        }
        // Non-blocking safety-net re-queue: when a routed, adaptively pruned,
        // or cropped page ends on Repetition, Length, LowConfidence, or an
        // adaptive structural EOS truncation, prefill its uncropped dense `CAP`
        // image and install it back into the active batch slot so it decodes
        // jointly alongside the remaining pages instead of stalling at b=1.
        let reason = row.generation.reason;
        let needs_rerun = if let Some((route, capped)) = row.route.as_ref()
            && capped.is_some()
            && route.safety_net.is_none()
        {
            if self.options.route_policy == RoutePolicy::Adaptive && reason == FinishReason::Eos {
                let text = self.runner.tokenizer.decode(&row.generation.tokens)?;
                super::super::needs_safety_net_rerun(
                    route,
                    self.options,
                    row.crop.is_some(),
                    row.budget_clamped,
                    reason,
                    &text,
                )
            } else {
                super::super::needs_safety_net_rerun(
                    route,
                    self.options,
                    row.crop.is_some(),
                    row.budget_clamped,
                    reason,
                    "",
                )
            }
        } else {
            false
        };
        if needs_rerun && let Some((mut route, Some(capped))) = row.route.take() {
            let decode_ms = row
                .decoding
                .map_or(0.0, |decoding| decoding.elapsed().as_secs_f64() * 1000.0);
            let attempt_total_ms =
                row.timings.image_decode_ms + row.timings.preprocessing_ms + row.timings.prefill_ms + decode_ms;
            route.safety_net = Some(RoutedAttempt {
                max_dimension: route.max_dimension,
                finish_reason: reason,
                output_tokens: row.generation.len(),
                total_ms: attempt_total_ms,
            });
            let rerun_opts = super::super::safety_net_rerun_options(self.options);
            // Drop the decode spin team only for the brief prefill of `capped`.
            self.team = None;
            let keep_for_gutter =
                (self.options.route_policy == RoutePolicy::Adaptive && route.multicol_tile).then(|| capped.clone());
            let prep_start = Instant::now();
            let prepared = prepare_first_cropped_pruned(&capped, rerun_opts.crop_margins, rerun_opts.prune_patches)?;
            drop(capped);
            validate_prepared_bounds(&prepared, &rerun_opts)?;
            let tokens = self.runner.tokenizer.prompt(prepared.positions_hw.len())?;
            let preprocessing_ms = prep_start.elapsed().as_secs_f64() * 1000.0;
            let rerun_page = PreparedPage {
                input: BatchInput {
                    prepared,
                    tokens,
                    image_decode_ms: row.timings.image_decode_ms,
                    preprocessing_ms,
                },
                // `route.safety_net.is_some()` prevents any second safety-net trigger;
                // `keep_for_gutter` stays `Some` only when `route.multicol_tile` is set.
                route: Some((route, keep_for_gutter)),
            };
            let started = self
                .runner
                .pool
                .install(|| self.runner.prefill_row(rerun_page, &rerun_opts))?;
            if self.install_started(page, started) {
                return Ok(FinishOutcome::Rerun);
            }
            let mut finished_rerun = self.rows[page].take().context("a finished rerun has a row")?;
            self.sessions[finished_rerun.session].retire_cache();
            let gutter_capped = finished_rerun.route.as_mut().and_then(|(_, capped)| capped.take());
            let mut result = self.finalize_row(finished_rerun)?;
            if let Some(capped) = gutter_capped
                && let Some(mut route) = result.route.take()
            {
                result =
                    self.runner
                        .try_multicol_gutter_rescue(&capped, result, &mut route, self.options, &mut NoTrace)?;
                result.route = Some(route);
            }
            self.runner.record_document_page(&result, self.trace);
            return Ok(FinishOutcome::Done(result));
        }

        let gutter_capped = row.route.as_mut().and_then(|(_, capped)| capped.take());
        let mut result = self.finalize_row(row)?;
        if let Some(capped) = gutter_capped
            && let Some(mut route) = result.route.take()
        {
            if self.options.route_policy == RoutePolicy::Adaptive
                && route.multicol_tile
                && (result.finish_reason == FinishReason::Repetition
                    || (result.finish_reason == FinishReason::Eos
                        && super::super::has_premature_eos(&route, &result.text)))
            {
                self.team = None;
                result =
                    self.runner
                        .try_multicol_gutter_rescue(&capped, result, &mut route, self.options, &mut NoTrace)?;
            }
            result.route = Some(route);
        }
        self.runner.record_document_page(&result, self.trace);
        Ok(FinishOutcome::Done(result))
    }

    fn abandon(&mut self, page: usize) {
        if let Some(row) = self.rows[page].take() {
            self.sessions[row.session].retire_cache();
        }
    }
}

impl<F: Feed<Prepared = PreparedPage, Item = Started>> Rows<'_, F> {
    /// Execute one joint decode or speculative tree-verification step across `pages`.
    fn step_inner(&mut self, pages: &[usize], finished: &mut Vec<usize>) -> Result<(usize, f64)> {
        let now = Instant::now();
        self.tokens.clear();
        self.indices.clear();
        for &page in pages {
            let row = self.rows[page].as_mut().context("a decoding page has a row")?;
            row.decoding.get_or_insert(now);
            self.tokens.push(row.generation.last());
            self.indices.push(row.session);
        }
        let runner = self.runner;
        let all_split = self.indices.iter().all(|&index| self.sessions[index].is_split());
        let can_use_persistent_team = pages.len() <= crate::head_screen::MAX_ROWS && all_split;
        if can_use_persistent_team {
            let tail_best = (!self.feed.has_pending_prefill())
                .then(|| runner.unconstrained_decode_best())
                .flatten()
                .filter(|&best| best > runner.decode_threads_used().unwrap_or(0));
            if let Some(best) = tail_best
                && let Some(team) = self.team.as_ref()
                && team.override_size != Some(best)
            {
                self.team = None;
            }
            let team = self.team.get_or_insert_with(|| match tail_best {
                Some(best) => DecodeTeam::with_size(runner, best),
                None => DecodeTeam::new(runner),
            });
            team.select();
            if !team.is_entered() {
                self.team = None;
            }
        } else {
            self.team = None;
        }
        let draft_start = self
            .draft_profile
            .as_ref()
            .filter(|_| can_use_persistent_team && pages.len() < crate::head_screen::MAX_ROWS)
            .map(|_| Instant::now());
        // Always consume pending feature rows from the previous forward before
        // any new forward (`decode_batch_trees_next` or `decode_batch_next`)
        // resizes or overwrites `session.features`.
        self.flush_pending_draft_feeds(pages)?;

        let speculate = runner
            .speculation
            .filter(|_| self.team.is_some() && pages.len() < crate::head_screen::MAX_ROWS);

        if let Some((max_draft, _)) = speculate {
            let simd = self.sessions[self.indices[0]].simd();
            let head = runner.draft_head.as_deref();
            let drafter = runner.config.drafter;
            let history = runner.document_history();
            let mut remaining_extra = crate::head_screen::MAX_ROWS - pages.len();
            let mut pack_tokens = [0_u32; crate::head_screen::MAX_ROWS];
            let mut pack_positions = [0_usize; crate::head_screen::MAX_ROWS];
            let mut pack_row_counts = [1_usize; crate::head_screen::MAX_ROWS];
            let mut pack_masks = [1_u8; crate::head_screen::MAX_ROWS];
            let mut base_lens = [0_usize; crate::head_screen::MAX_ROWS];
            let mut base_positions = [0_usize; crate::head_screen::MAX_ROWS];
            let mut total_rows = 0_usize;

            // 1. Run n-gram drafts first; collect pages that want the
            // trained draft head and batch their root + global best-first
            // cross-page tree expansion inside `remaining_extra`.
            let mut root_pages = [0_usize; crate::head_screen::MAX_ROWS];
            let mut root_max_nodes = [0_usize; crate::head_screen::MAX_ROWS];
            let mut root_max_depth = [0_usize; crate::head_screen::MAX_ROWS];
            let mut root_count = 0_usize;
            for (p, &page) in pages.iter().enumerate() {
                let row = self.rows[page].as_mut().context("a decoding page has a row")?;
                let session = &self.sessions[row.session];
                base_lens[p] = session.len;
                base_positions[p] = session.next_position;
                if let Some(spec) = row.spec.as_mut() {
                    let rem_budget = row.generation.max_new_tokens.saturating_sub(row.generation.len() + 1);
                    let rem_cache = session.remaining_capacity().saturating_sub(1);
                    let page_cap_nodes = max_draft
                        .min(crate::draft_head::MAX_TREE - 1)
                        .min(rem_cache)
                        .min(remaining_extra);
                    let page_cap_depth = rem_budget.min(page_cap_nodes);
                    spec.draft_buf.clear();
                    spec.tree.clear();
                    if page_cap_depth > 0 {
                        use crate::config::Drafter;
                        if drafter != Drafter::Head || head.is_none() {
                            let pages_left = pages.len() - p;
                            let ngram_cap = remaining_extra.div_ceil(pages_left).min(page_cap_depth);
                            spec.ngram.propose(
                                &row.generation.tokens,
                                ngram_cap,
                                history.as_deref(),
                                &mut spec.draft_buf,
                            );
                        }
                        if !spec.draft_buf.is_empty() {
                            let k = spec.draft_buf.len().min(remaining_extra).min(page_cap_depth);
                            if k > 0 {
                                spec.tree.len = 1 + k;
                                spec.tree.parent[0] = 0;
                                spec.tree.depth[0] = 0;
                                spec.tree.mask[0] = 1;
                                for j in 1..=k {
                                    spec.tree.tokens[j] = spec.draft_buf[j - 1];
                                    spec.tree.parent[j] = (j - 1) as u8;
                                    spec.tree.depth[j] = j as u8;
                                    spec.tree.mask[j] = ((1_u16 << (j + 1)) - 1) as u8;
                                }
                                remaining_extra -= k;
                            }
                        } else if drafter != Drafter::Ngram
                            && head.is_some()
                            && let Some(st) = spec.head_state.as_mut()
                            && st.ready_to_draft()
                        {
                            root_pages[root_count] = page;
                            root_max_nodes[root_count] = page_cap_nodes;
                            root_max_depth[root_count] = page_cap_depth;
                            root_count += 1;
                        }
                    }
                }
            }
            if root_count > 0
                && remaining_extra > 0
                && let Some(h) = head
            {
                let mut taken_states: [crate::draft_head::DraftState; crate::head_screen::MAX_ROWS] =
                    Default::default();
                let mut taken_trees: [crate::draft_head::DraftTree; crate::head_screen::MAX_ROWS] = Default::default();
                for i in 0..root_count {
                    let spec = self.rows[root_pages[i]].as_mut().unwrap().spec.as_mut().unwrap();
                    taken_states[i] = spec.head_state.take().unwrap();
                }
                let root_res = h.draft_roots_batch(&taken_states[..root_count], &mut self.draft_batch, simd);
                let expand_res = match root_res {
                    Ok(()) => {
                        let model = &*runner.model;
                        h.draft_trees_global_batch(
                            &mut taken_states[..root_count],
                            &mut self.draft_batch,
                            &root_max_nodes[..root_count],
                            &root_max_depth[..root_count],
                            remaining_extra,
                            model,
                            &mut taken_trees[..root_count],
                            simd,
                        )
                    }
                    Err(e) => Err(e),
                };
                for i in 0..root_count {
                    let spec = self.rows[root_pages[i]].as_mut().unwrap().spec.as_mut().unwrap();
                    spec.head_state = Some(std::mem::take(&mut taken_states[i]));
                    spec.tree = std::mem::take(&mut taken_trees[i]);
                }
                expand_res?;
            }

            // 2. Pack each page's finalized draft tree into the joint verification arrays.
            let mut pack_probe_mask = 0_u16;
            for (p, &page) in pages.iter().enumerate() {
                let row = self.rows[page].as_mut().context("a decoding page has a row")?;
                let root_token = row.generation.last();
                let probing = row.generation.probes_margin();
                if let Some(spec) = row.spec.as_mut() {
                    if spec.tree.drafted() == 0 {
                        spec.tree.len = 1;
                        spec.tree.parent[0] = 0;
                        spec.tree.depth[0] = 0;
                        spec.tree.mask[0] = 1;
                    }
                    spec.tree.tokens[0] = root_token;
                    let n = spec.tree.len;
                    pack_row_counts[p] = n;
                    for r in 0..n {
                        pack_tokens[total_rows + r] = spec.tree.tokens[r];
                        pack_positions[total_rows + r] = base_positions[p] + spec.tree.depth[r] as usize;
                        pack_masks[total_rows + r] = spec.tree.mask[r];
                        if probing {
                            pack_probe_mask |= 1_u16 << (total_rows + r);
                        }
                    }
                    total_rows += n;
                } else {
                    pack_row_counts[p] = 1;
                    pack_tokens[total_rows] = root_token;
                    pack_positions[total_rows] = base_positions[p];
                    pack_masks[total_rows] = 1;
                    if probing {
                        pack_probe_mask |= 1_u16 << total_rows;
                    }
                    total_rows += 1;
                }
            }
            drop(history);
            if let (Some(profile), Some(start)) = (&mut self.draft_profile, draft_start) {
                profile.drafting += start.elapsed();
                profile.steps += 1;
                profile.page_steps += pages.len();
                profile.head_roots += root_count;
                profile.proposed += total_rows - pages.len();
            }

            if total_rows > pages.len() {
                let started = Instant::now();
                let next = runner.model.decode_batch_trees_next(
                    &pack_tokens[..total_rows],
                    &pack_positions[..total_rows],
                    &pack_row_counts[..pages.len()],
                    &pack_masks[..total_rows],
                    &self.indices,
                    &mut self.sessions,
                    &mut self.batch,
                    runner.config.weight_layout,
                    self.screen,
                    pack_probe_mask,
                )?;
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                self.team.as_ref().unwrap().record_verify(ms, total_rows);
                let mut predicted = [0_u32; crate::head_screen::MAX_ROWS];
                let mut predicted_margins = [None; crate::head_screen::MAX_ROWS];
                for r in 0..total_rows {
                    let need_margin = (pack_probe_mask >> r) & 1 != 0;
                    (predicted[r], predicted_margins[r]) =
                        select_with_margin(&next, r, runner.model.config.vocab_size, need_margin)?;
                }
                let mut row_off = 0_usize;
                for (p, &page) in pages.iter().enumerate() {
                    let n = pack_row_counts[p];
                    let row = self.rows[page].as_mut().context("a decoding page has a row")?;
                    let mut keep = [0_usize; crate::draft_head::MAX_TREE];
                    let mut keep_len = 1_usize;
                    let mut accepted_tokens = [0_u32; crate::draft_head::MAX_TREE];
                    let mut accepted_margins = [None; crate::draft_head::MAX_TREE];
                    let mut accepted = 0_usize;
                    let mut cur = 0_usize;
                    if n > 1
                        && let Some(spec) = row.spec.as_ref()
                    {
                        while let Some(child) = (cur + 1..n).find(|&r| {
                            spec.tree.parent[r] as usize == cur && spec.tree.tokens[r] == predicted[row_off + cur]
                        }) {
                            keep[keep_len] = child;
                            keep_len += 1;
                            accepted_tokens[accepted] = predicted[row_off + cur];
                            accepted_margins[accepted] = predicted_margins[row_off + cur];
                            accepted += 1;
                            cur = child;
                        }
                    }
                    self.sessions[row.session].compact(base_lens[p], base_positions[p], &keep[..keep_len])?;
                    if let Some(profile) = &mut self.draft_profile {
                        profile.matched += accepted;
                    }
                    let mut done = false;
                    for (&tok, &margin) in accepted_tokens[..accepted].iter().zip(&accepted_margins[..accepted]) {
                        if row.generation.push_with_margin(tok, margin, &self.stops) {
                            done = true;
                            break;
                        }
                    }
                    let bonus = predicted[row_off + cur];
                    let bonus_margin = predicted_margins[row_off + cur];
                    if !done && row.generation.push_with_margin(bonus, bonus_margin, &self.stops) {
                        done = true;
                    }
                    if done {
                        finished.push(page);
                    } else if let Some(spec) = row.spec.as_mut()
                        && spec.head_state.is_some()
                    {
                        spec.fed.extend_from_slice(&accepted_tokens[..accepted]);
                        spec.fed.push(bonus);
                        spec.fed_rows.extend_from_slice(&keep[..accepted]);
                        spec.fed_rows.push(cur);
                    }
                    row_off += n;
                }
                return Ok((total_rows, ms));
            }
        }

        self.probe_rows.clear();
        let mut any_probe = false;
        for &page in pages {
            let row = self.rows[page].as_ref().context("a decoding page has a row")?;
            let probe = row.generation.probes_margin();
            self.probe_rows.push(probe);
            any_probe |= probe;
        }
        let probe_slice = if any_probe { self.probe_rows.as_slice() } else { &[] };

        let (next, ms) = if let Some(team) = self.team.as_ref() {
            let started = Instant::now();
            let next = runner.model.decode_batch_next(
                &self.tokens,
                &self.indices,
                &mut self.sessions,
                &mut self.batch,
                runner.config.weight_layout,
                &mut NoTrace,
                "",
                self.screen,
                probe_slice,
            )?;
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            team.record(ms, self.tokens.len());
            (next, ms)
        } else {
            runner.pool.install(|| {
                let team = DecodeTeam::new(runner);
                let started = Instant::now();
                let next = runner.model.decode_batch_next(
                    &self.tokens,
                    &self.indices,
                    &mut self.sessions,
                    &mut self.batch,
                    runner.config.weight_layout,
                    &mut NoTrace,
                    "",
                    self.screen,
                    probe_slice,
                )?;
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                team.record(ms, self.tokens.len());
                Ok::<_, anyhow::Error>((next, ms))
            })?
        };
        let step_rows = self.tokens.len();
        self.selected.clear();
        self.margins.clear();
        for row in 0..step_rows {
            let (tok, margin) = select_with_margin(&next, row, runner.model.config.vocab_size, self.probe_rows[row])?;
            self.selected.push(tok);
            self.margins.push(margin);
        }
        for (&page, (&token, &margin)) in pages.iter().zip(self.selected.iter().zip(&self.margins)) {
            let row = self.rows[page].as_mut().context("a decoding page has a row")?;
            if row.generation.push_with_margin(token, margin, &self.stops) {
                finished.push(page);
            } else if let Some(spec) = row.spec.as_mut()
                && spec.head_state.is_some()
            {
                spec.fed.push(token);
                spec.fed_rows.push(0);
            }
        }
        Ok((step_rows, ms))
    }
}

impl Runner {
    /// Prefill a prepared page for a row as a single page is prefilled
    /// (`Runner::prefill`), with the page's own fitted budget, on the calling
    /// thread's pool. The prefill workspace is released at once, and a page
    /// that ended at its first token releases its cache.
    pub(super) fn prefill_row(&self, page: PreparedPage, options: &GenerationOptions) -> Result<Started> {
        let page_options = page.options(options);
        let PreparedPage { input, route } = page;
        let early_routed =
            super::super::uses_early_routed_stop(options, super::super::has_capped_fallback(route.as_ref()));
        let BatchInput {
            prepared,
            tokens,
            image_decode_ms,
            preprocessing_ms,
        } = input;
        let prefilled = self.prefill(
            prepared,
            tokens,
            &page_options,
            preprocessing_ms,
            early_routed,
            &mut NoTrace,
            &[],
            Decoder::Row,
        )?;
        let Prefilled {
            mut session,
            next_token,
            next_margin,
            max_new_tokens,
            budget_clamped,
            input_tokens,
            retained: (prepared, ..),
            image_projection_ms,
            transformer_prefill_ms,
            prefill_ms,
            ..
        } = prefilled;
        let mut generation = Generation::new(max_new_tokens, self.repetition_stop);
        // Use the faster 128-token routed loop stop and 64-token margin probe
        // under the adaptive policy when a dense 1536 fallback is ready.
        generation.set_early_routed_stop(early_routed && self.repetition_stop);
        generation.set_low_confidence_floor(self.config.tuning.routed_margin_floor.unwrap_or(0.0));
        generation.set_probe_digits_limit(self.digit_probe_cap());
        let finished = generation.push_with_margin(next_token, next_margin, &self.tokenizer.stop_ids());
        if finished {
            session.retire_cache();
        }
        Ok(Started {
            session,
            generation,
            finished,
            route,
            width: prepared.width,
            height: prepared.height,
            crop: prepared.crop,
            pruned_patches: prepared.pruned_patches,
            input_tokens,
            budget_clamped,
            timings: Timings {
                image_decode_ms,
                preprocessing_ms,
                image_projection_ms: Some(image_projection_ms),
                transformer_prefill_ms: Some(transformer_prefill_ms),
                prefill_ms,
                decode_ms: 0.0,
                total_ms: 0.0,
                time_to_first_token_ms: 0.0,
            },
        })
    }
}

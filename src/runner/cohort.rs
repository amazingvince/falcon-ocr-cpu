//! Fixed-cohort batches (`Runner::recognize_batch`, `Runner::recognize_files`
//! and its streaming form with a trace): each chunk of `batch_size` pages is
//! prepared and prefilled one page at a time, then decodes in joint steps to
//! the chunk's smallest fitted budget. A chunk of one page takes the
//! single-page path. Also the page preparation that every multi-page run
//! shares (`Runner::prepare_path`).
use super::{
    DecodeTeam, OcrResult, RoutedStop, Runner, Timings, argmax, argmax_and_margin,
    generate::{Generation, Page},
    prepare_first_for_options, require_uncropped, select_with_margin,
    stream::Emitter,
    validate_prepared_bounds,
};
use crate::{
    config::{GenerationOptions, HeadMode},
    model::{BatchWorkspace, Next, Session, image_range, positions},
    preprocess::{Crop, PreparedImage, decode_file, first_resize_rgb, prepare_resized_rgb_pruned},
    router::Route,
    trace::{NoTrace, PrefixedTrace, Trace},
};
use anyhow::{Context, Result, anyhow};
use image::RgbImage;
use std::{ops::ControlFlow, path::Path, time::Instant};

impl Runner {
    /// Bounded batches with independent prefill and shared decode projections.
    /// Results retain input order. Batch size one uses the single-image path.
    pub fn recognize_batch(&self, images: &[RgbImage], options: &GenerationOptions) -> Result<Vec<OcrResult>> {
        self.recognize_batch_with_trace(images, options, &mut NoTrace)
    }

    /// Trace phase boundaries cover each chunk's shared decode loop; tensor
    /// captures identify request prefills and compacted batch decode rows.
    pub fn recognize_batch_with_trace(
        &self,
        images: &[RgbImage],
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<Vec<OcrResult>> {
        options.validate()?;
        let mut results = Vec::with_capacity(images.len());
        for (chunk_index, chunk) in images.chunks(self.config.batch_size).enumerate() {
            if chunk.len() == 1 {
                let prefix = format!("request.{}", chunk_index * self.config.batch_size);
                let mut scoped = PrefixedTrace::new(trace, &prefix);
                results.push(self.recognize_with_trace(&chunk[0], options, &mut scoped)?);
                continue;
            }
            let started = Instant::now();
            let mut inputs = Vec::with_capacity(chunk.len());
            let mut routes = Vec::with_capacity(chunk.len());
            for image in chunk {
                let prep_start = Instant::now();
                let first_at = |max| first_resize_rgb(image, options.min_dimension, max);
                let (prepared, route) = self.prepare_batch_page(&first_at, options)?;
                if trace.enabled() {
                    let resolved = route.as_ref().map(|(r, _)| options.at_route(r));
                    require_uncropped(resolved.as_ref().unwrap_or(options), "a tensor trace")?;
                }
                routes.push(route);
                let tokens = self.tokenizer.prompt(prepared.positions_hw.len())?;
                inputs.push(BatchInput {
                    prepared,
                    tokens,
                    image_decode_ms: 0.,
                    preprocessing_ms: prep_start.elapsed().as_secs_f64() * 1000.,
                });
            }
            let first = chunk_index * self.config.batch_size;
            let requests: Vec<usize> = (first..first + chunk.len()).collect();
            let early_routed: Vec<RoutedStop> = routes
                .iter()
                .zip(&inputs)
                .map(|(route, input)| RoutedStop::for_page(options, route.as_ref(), input.prepared.crop.is_some()))
                .collect();
            let outputs = self
                .pool
                .install(|| self.run_batch_chunk(inputs, options, &early_routed, started, trace, &requests))?;
            for (((output, margin64), route), request) in outputs.into_iter().zip(routes).zip(requests) {
                let prefix = format!("request.{request}");
                let mut scoped = PrefixedTrace::new(trace, &prefix);
                results.push(self.finish_batch_page(output, margin64, route, options, &mut scoped)?);
            }
        }
        Ok(results)
    }

    /// Batch image files without losing source-mode resize semantics.
    pub fn recognize_files<P: AsRef<Path>>(&self, paths: &[P], options: &GenerationOptions) -> Result<Vec<OcrResult>> {
        self.recognize_files_with_trace(paths, options, &mut NoTrace)
    }
    /// Every page's result in input order, or the first error: pages run
    /// one at a time, or in fixed cohorts of the batch size that decode
    /// jointly. A cohort in which a page cannot be read or prepared stops
    /// before any model work with the first such error (`preparing <path>:
    /// ...`), as a cohort that does not fit the context does; otherwise the
    /// run stops at the first page, in input order, whose run failed, once its
    /// cohort has finished. [`Runner::recognize_files_streaming_with_trace`]
    /// runs the same cohorts but hands each page its own result or error and
    /// runs the rest of a cohort.
    pub fn recognize_files_with_trace<P: AsRef<Path>>(
        &self,
        paths: &[P],
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<Vec<OcrResult>> {
        let mut results = Vec::with_capacity(paths.len());
        let mut failure = None;
        self.stream_cohorts(paths, options, trace, true, &mut |_, result| match result {
            Ok(result) => {
                results.push(result);
                ControlFlow::Continue(())
            }
            Err(error) => {
                failure = Some(error);
                ControlFlow::Break(())
            }
        })?;
        failure.map_or(Ok(results), Err)
    }

    /// Pages in fixed cohorts of the batch size (one at a time for batch
    /// size 1). With `fail_fast` (`recognize_files`), a cohort in which a page
    /// cannot be prepared stops before any model work and that error is
    /// returned as the run's; without it the page's error goes to `on_page`
    /// and the rest of the cohort runs. A page that runs alone is traced
    /// under its input index (`request.{i}`), as `recognize_batch_with_trace`
    /// traces one, so the pages of one trace keep their own tensors.
    pub(super) fn stream_cohorts<P: AsRef<Path>>(
        &self,
        paths: &[P],
        options: &GenerationOptions,
        trace: &mut dyn Trace,
        fail_fast: bool,
        on_page: &mut dyn FnMut(usize, Result<OcrResult>) -> ControlFlow<()>,
    ) -> Result<()> {
        options.validate()?;
        // Each call is one document for cross-page drafts.
        if let Some(mut history) = self.document_history() {
            history.clear();
        }
        let mut emit = Emitter::new(on_page);
        for (chunk_index, chunk) in paths.chunks(self.config.batch_size).enumerate() {
            let first = chunk_index * self.config.batch_size;
            let flow = if chunk.len() == 1 {
                let prefix = format!("request.{first}");
                let mut scoped = PrefixedTrace::new(trace, &prefix);
                emit.finish(first, self.recognize_file_with_trace(&chunk[0], options, &mut scoped))
            } else {
                self.stream_chunk(chunk, first, options, trace, fail_fast, &mut emit)?
            };
            if flow.is_break() {
                break;
            }
        }
        Ok(())
    }

    /// One cohort of files (`first` is the index of its first page): each
    /// page is prepared and its output budget fitted on its own, so a page
    /// that cannot be read or prepared, or does not fit the context, leaves
    /// the cohort with its error (or, with `fail_fast`, ends the run with it
    /// before any model work), and the others decode jointly (alone when one
    /// is left, as a cohort of one does), traced under their input indices.
    fn stream_chunk<P: AsRef<Path>>(
        &self,
        chunk: &[P],
        first: usize,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
        fail_fast: bool,
        emit: &mut Emitter<'_, Result<OcrResult>>,
    ) -> Result<ControlFlow<()>> {
        let started = Instant::now();
        let mut inputs = Vec::with_capacity(chunk.len());
        let mut pages = Vec::with_capacity(chunk.len());
        for (offset, path) in chunk.iter().enumerate() {
            let path = path.as_ref();
            // A page's budget conflict is its own, the error it gets alone;
            // the cohort then decodes to the smallest budget of those left.
            let page = self
                .prepare_path(path, options)
                .with_context(|| format!("preparing {}", path.display()))
                .and_then(|page| {
                    if trace.enabled() {
                        require_uncropped(&page.options(options), "a tensor trace")?;
                    }
                    options.budget(page.input.tokens.len(), self.model.config.max_seq_len)?;
                    Ok(page)
                });
            match page {
                Ok(page) => {
                    inputs.push(page.input);
                    pages.push((first + offset, page.route));
                }
                Err(error) if fail_fast => return Err(error),
                Err(error) => {
                    if emit.finish(first + offset, Err(error)).is_break() {
                        return Ok(ControlFlow::Break(()));
                    }
                }
            }
        }
        if inputs.len() == 1 {
            let (index, route) = pages.remove(0);
            let page = PreparedPage {
                input: inputs.remove(0),
                route,
            };
            let prefix = format!("request.{index}");
            let mut scoped = PrefixedTrace::new(trace, &prefix);
            return Ok(emit.finish(index, self.run_page(page, options, &mut scoped)));
        }
        if inputs.is_empty() {
            return Ok(ControlFlow::Continue(()));
        }
        let requests: Vec<usize> = pages.iter().map(|&(index, _)| index).collect();
        let early_routed: Vec<RoutedStop> = pages
            .iter()
            .zip(&inputs)
            .map(|((_, route), input)| RoutedStop::for_page(options, route.as_ref(), input.prepared.crop.is_some()))
            .collect();
        let outputs = self
            .pool
            .install(|| self.run_batch_chunk(inputs, options, &early_routed, started, trace, &requests));
        match outputs {
            Ok(outputs) => {
                for ((output, margin64), (index, route)) in outputs.into_iter().zip(pages) {
                    let prefix = format!("request.{index}");
                    let mut scoped = PrefixedTrace::new(trace, &prefix);
                    let result = self.finish_batch_page(output, margin64, route, options, &mut scoped);
                    if emit.finish(index, result).is_break() {
                        return Ok(ControlFlow::Break(()));
                    }
                }
            }
            // The cohort's own failure (a trace refusing the crop, or its
            // prefill or joint decode) fails every page in it.
            Err(error) => {
                let message = format!("{error:#}");
                let mut error = Some(error);
                for (index, _) in pages {
                    let error = error.take().unwrap_or_else(|| anyhow!("{message}"));
                    if emit.finish(index, Err(error)).is_break() {
                        return Ok(ControlFlow::Break(()));
                    }
                }
            }
        }
        Ok(ControlFlow::Continue(()))
    }

    /// A prepared page on its own, as `recognize_file` runs it (the safety
    /// net included when routed).
    pub(super) fn run_page(
        &self,
        page: PreparedPage,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        self.run_page_with_prior(page, options, None, trace)
    }

    /// [`Self::run_page`] seeded with an optional prior-rung transcript drafter.
    pub(super) fn run_page_with_prior(
        &self,
        page: PreparedPage,
        options: &GenerationOptions,
        transcript: Option<crate::transcript_draft::TranscriptDrafter>,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        let page_options = page.options(options);
        let early_routed = page.routed_stop(options);
        let BatchInput {
            prepared,
            tokens,
            image_decode_ms,
            preprocessing_ms,
        } = page.input;
        let (mut result, margin64) = self.run_attempt_with_prior(
            prepared,
            tokens,
            &page_options,
            preprocessing_ms,
            early_routed,
            transcript,
            trace,
            &[],
        )?;
        result.timings.count_from_page_start(image_decode_ms, image_decode_ms);
        self.finish_batch_page(result, margin64, page.route, options, trace)
    }

    /// Read, decode and prepare the page at `path` at its maximum dimension
    /// (routed when `options.route`), with its prompt: where a batched or
    /// pipelined page starts.
    pub(super) fn prepare_path(&self, path: &Path, options: &GenerationOptions) -> Result<PreparedPage> {
        let prep_start = Instant::now();
        let (source, image_decode_ms) = decode_file(path)?;
        let first_at = |max| source.first_resize(options.min_dimension, max);
        let (prepared, route) = self.prepare_batch_page(&first_at, options)?;
        let tokens = self.tokenizer.prompt(prepared.positions_hw.len())?;
        Ok(PreparedPage {
            input: BatchInput {
                prepared,
                tokens,
                image_decode_ms,
                preprocessing_ms: prep_start.elapsed().as_secs_f64() * 1000. - image_decode_ms,
            },
            route,
        })
    }

    /// A batched page's prepared input at its maximum dimension (routed when
    /// `options.route` or `self.unified_routing` is set), with the route and
    /// the capped page for the safety net.
    pub(super) fn prepare_batch_page(
        &self,
        first_at: &dyn Fn(u32) -> Result<RgbImage>,
        options: &GenerationOptions,
    ) -> Result<(PreparedImage, Option<Planned>)> {
        if let Some((extras, tau, min_cap)) = &self.unified_routing {
            let first_1536 = first_at(crate::router::CAP)?;
            let started = Instant::now();
            let (prepared, cap, _param) = match rayon::current_thread_index() {
                Some(_) => extras.prepare_routed_page(&first_1536, *tau, options.crop_margins, *min_cap)?,
                None => self
                    .pool
                    .install(|| extras.prepare_routed_page(&first_1536, *tau, options.crop_margins, *min_cap))?,
            };
            let dropped = prepared.pruned_patches.unwrap_or(0);
            let route = Route {
                max_dimension: cap,
                score_768: 0.0,
                score_1024: 0.0,
                line_height_px: 0.0,
                statistics_ms: started.elapsed().as_secs_f64() * 1000.0,
                prune_patches: (dropped > 0).then_some(crate::preprocess::BlankPatchPrune::Safe),
                safety_net: None,
                margin64: None,
                expected_min_chars: None,
                multicol_tile: false,
                gutter_rescued: false,
            };
            let fits = crate::preprocess::aligned_dimensions(first_1536.width(), first_1536.height())
                .ok()
                .and_then(|(w, h)| {
                    let patches =
                        (w as usize / crate::preprocess::PATCH_SIZE) * (h as usize / crate::preprocess::PATCH_SIZE);
                    self.tokenizer.prompt_len(patches).ok()
                })
                .is_some_and(|prompt| options.budget(prompt, self.model.config.max_seq_len).is_ok());
            let keep_capped = cap < crate::router::CAP || dropped > 0;
            let page_options = options.at_route(&route);
            validate_prepared_bounds(&prepared, &page_options)?;
            let plan: Planned = (route, (fits && keep_capped).then_some(first_1536));
            return Ok((prepared, Some(plan)));
        }
        let (first, route, pre_crop) = if options.route {
            let (first, plan, pre_crop) = self.plan_route(first_at, options)?;
            (first, Some(plan), pre_crop)
        } else {
            (first_at(options.max_dimension)?, None, None)
        };
        let page_options = route
            .as_ref()
            .map_or_else(|| options.clone(), |(r, _)| options.at_route(r));
        let prepared = match pre_crop {
            Some(crop) => PreparedImage {
                crop: Some(crop),
                ..prepare_resized_rgb_pruned(&first, page_options.prune_patches)?
            },
            None => prepare_first_for_options(&first, &page_options)?,
        };
        validate_prepared_bounds(&prepared, &page_options)?;
        Ok((prepared, route))
    }

    /// A batched page's result, after the safety net when it was routed.
    pub(super) fn finish_batch_page(
        &self,
        output: OcrResult,
        margin64: Option<f32>,
        route: Option<Planned>,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        let result = match route {
            None => output,
            Some((mut route, capped)) => {
                route.margin64 = margin64;
                let mut result = self.safety_net(output, &mut route, capped, options, trace)?;
                result.route = Some(route);
                result
            }
        };
        self.record_document_page(&result, trace);
        Ok(result)
    }

    /// Prefill a cohort's pages one after another on the calling thread's
    /// pool, then decode them in joint steps to the smallest fitted budget;
    /// results in input order. `requests` holds each page's input index,
    /// which names it in traces: its prefill is `request.{i}.prefill`, and
    /// the cohort's decode is `batch.{i}` with its first page's index.
    pub(super) fn run_batch_chunk(
        &self,
        inputs: Vec<BatchInput>,
        options: &GenerationOptions,
        early_routed: &[RoutedStop],
        chunk_started: Instant,
        trace: &mut dyn Trace,
        requests: &[usize],
    ) -> Result<Vec<(OcrResult, Option<f32>)>> {
        debug_assert_eq!(requests.len(), inputs.len());
        debug_assert_eq!(early_routed.len(), inputs.len());
        let c = &self.model.config;
        let simd = self.config.backend.simd();
        let stops = self.tokenizer.stop_ids();
        let count = inputs.len();
        let mut sessions = Vec::with_capacity(count);
        let mut states = Vec::with_capacity(count);
        let mut hidden = Vec::new();
        // Validate every budget before expensive prefill or KV allocation. A
        // batch shares one step loop, so it runs to the smallest fitted budget.
        let mut budget = options.max_new_tokens;
        for input in &inputs {
            budget = budget.min(options.budget(input.tokens.len(), c.max_seq_len)?);
        }
        let budget_clamped = budget != options.max_new_tokens;
        if budget_clamped {
            crate::warning!(
                "max_new_tokens lowered to {budget}: the longest input of {} tokens leaves no more room in the {}-token context",
                inputs.iter().map(|i| i.tokens.len()).max().unwrap_or(0),
                c.max_seq_len
            );
        }
        for ((mut input, request), &early) in inputs.into_iter().zip(requests).zip(early_routed) {
            let prefill_started = Instant::now();
            let (image_start, image_end) = image_range(&input.tokens, c)?;
            let (pos_t, pos_hw) = positions(&input.tokens, &input.prepared.positions_hw, c)?;
            let mut session = Session::new(
                c,
                input.tokens.len() + budget,
                input.tokens.len(),
                image_start,
                image_end,
                simd,
                self.config.cache_layout,
                self.model.profile().kv != crate::quant::Kv::Compact && budget > 1,
                self.config.exp,
                self.config.tuning,
            )?;
            if let Some(previous) = sessions.last_mut() {
                session.reuse_workspace_from(previous);
            }
            let image_projection_ms =
                self.model
                    .embed(&input.tokens, Some(&input.prepared.patches), simd, &mut hidden)?;
            if self.model.profile().memory_hygiene() {
                input.prepared.patches = Vec::new();
            }
            let phase = if trace.enabled() {
                format!("request.{request}.prefill")
            } else {
                String::new()
            };
            let transformer_started = Instant::now();
            let Next::Logits(logits) =
                self.model
                    .forward_next(&mut hidden, &pos_t, &pos_hw, &mut session, trace, &phase, false, false)?
            else {
                unreachable!("full head requested");
            };
            let transformer_prefill_ms = transformer_started.elapsed().as_secs_f64() * 1000.0;
            let digit_cap = (!trace.enabled()).then(|| self.digit_probe_cap()).flatten();
            let (token, first_margin) = if early != RoutedStop::Off || digit_cap.is_some() {
                let (tok, m) = argmax_and_margin(logits)?;
                (tok, Some(m))
            } else {
                (argmax(logits)?, None)
            };
            let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.;
            let first_token_ms = chunk_started.elapsed().as_secs_f64() * 1000.;
            let mut generation = self.generation(budget, self.repetition_stop);
            generation.set_early_routed_stop(early);
            generation.set_low_confidence_floor(self.config.tuning.routed_margin_floor.unwrap_or(0.0));
            generation.set_probe_digits_limit(digit_cap);
            let finished = generation.push_with_margin(token, first_margin, &stops);
            states.push(BatchState {
                width: input.prepared.width,
                height: input.prepared.height,
                crop: input.prepared.crop,
                pruned_patches: input.prepared.pruned_patches,
                input_tokens: input.tokens.len(),
                generation,
                finished,
                timings: Timings {
                    image_decode_ms: input.image_decode_ms,
                    preprocessing_ms: input.preprocessing_ms,
                    image_projection_ms: Some(image_projection_ms),
                    transformer_prefill_ms: Some(transformer_prefill_ms),
                    prefill_ms,
                    decode_ms: 0.,
                    time_to_first_token_ms: first_token_ms,
                    total_ms: if finished { first_token_ms } else { 0. },
                },
            });
            if finished && self.model.profile().memory_hygiene() {
                trace.cache_retired(session.retire_cache());
            }
            sessions.push(session);
        }
        // All earlier sessions handed their scratch to the next prefill. Joint
        // decode has its own small workspace and no longer needs this allocation
        // or the largest prefix's hidden-state buffer.
        if let Some(last) = sessions.last_mut() {
            last.release_workspace();
        }
        drop(hidden);
        let mut active = Vec::with_capacity(count);
        for (index, state) in states.iter().enumerate() {
            if !state.finished {
                active.push(index);
            }
        }
        let mut tokens = Vec::with_capacity(count);
        let mut probe_rows = Vec::with_capacity(count);
        let mut batch = BatchWorkspace::new(active.len(), c);
        let screen = self.head == HeadMode::Screened;
        if screen {
            batch.reserve_screened_head(&self.model, active.len());
        }
        let decode_started = Instant::now();
        let mut step = 0;
        if sessions.iter().any(Session::is_split) {
            crate::quant::kv::reserve_verify_parts();
        }
        let mut team = DecodeTeam::new(self, None);
        trace.decode_start();
        while !active.is_empty() {
            tokens.clear();
            probe_rows.clear();
            let mut any_probe = false;
            for &index in &active {
                tokens.push(states[index].generation.last());
                let probe = states[index].generation.probes_margin();
                probe_rows.push(probe);
                any_probe |= probe;
            }
            let probe_slice = if any_probe { probe_rows.as_slice() } else { &[] };
            let phase = if trace.enabled() {
                format!("batch.{}.decode.{step}", requests[0])
            } else {
                String::new()
            };
            if trace.enabled() {
                let ids = active.iter().map(|&index| requests[index] as f32).collect::<Vec<_>>();
                trace.tensor(&format!("{phase}.request_indices"), &[active.len()], &ids)?;
            }
            team.select();
            let step_started = Instant::now();
            let next = self.model.decode_batch_next(
                &tokens,
                &active,
                &mut sessions,
                &mut batch,
                self.config.weight_layout,
                trace,
                &phase,
                screen,
                probe_slice,
            )?;
            let step_ms = step_started.elapsed().as_secs_f64() * 1000.0;
            team.record(step_ms, active.len());
            trace.decode_step(active.len(), step_ms, sessions.iter().map(Session::cache_bytes).sum());
            for (row, &index) in active.iter().enumerate() {
                let need_margin = probe_rows[row];
                let (token, margin) = select_with_margin(&next, row, c.vocab_size, need_margin)?;
                let state = &mut states[index];
                state.finished = state.generation.push_with_margin(token, margin, &stops);
                if state.finished {
                    state.timings.decode_ms = decode_started.elapsed().as_secs_f64() * 1000.;
                    state.timings.total_ms = chunk_started.elapsed().as_secs_f64() * 1000.;
                    if self.model.profile().memory_hygiene() {
                        trace.cache_retired(sessions[index].retire_cache());
                    }
                }
            }
            active.retain(|&index| !states[index].finished);
            step += 1;
        }
        trace.decode_end();
        drop(team);
        crate::model::report_decode_phases(self.config.tuning.phases);
        states
            .into_iter()
            .map(|state| {
                let margin64 = state.generation.mean_margin64();
                let low_margin_digits = state.generation.recorded_low_margin_digits();
                let result = self.finish_result(Page {
                    tokens: state.generation.tokens,
                    reason: state.generation.reason,
                    width: state.width,
                    height: state.height,
                    crop: state.crop,
                    pruned_patches: state.pruned_patches,
                    input_tokens: state.input_tokens,
                    teacher_forced: false,
                    budget_clamped,
                    low_margin_digits,
                    timings: state.timings,
                })?;
                Ok((result, margin64))
            })
            .collect()
    }
}

/// A routed page's route and, when routed below the cap, the capped page
/// kept for the safety net.
pub(super) type Planned = (Route, Option<RgbImage>);

/// A prepared page's model input: its patches, its prompt and the time its
/// preparation took.
pub(super) struct BatchInput {
    /// Prepared image patches and spatial coordinates.
    pub(super) prepared: PreparedImage,
    /// Prompt token IDs.
    pub(super) tokens: Vec<u32>,
    /// File decode duration in milliseconds.
    pub(super) image_decode_ms: f64,
    /// Image resize, cropping, and patch preparation duration in milliseconds.
    pub(super) preprocessing_ms: f64,
}

/// A page read and prepared for the model (`Runner::prepare_path`): its
/// input at the maximum dimension it runs at, and its route when routed.
pub(super) struct PreparedPage {
    /// Prepared model input and timings.
    pub(super) input: BatchInput,
    /// Computed route and optional full-cap fallback image.
    pub(super) route: Option<Planned>,
}
impl PreparedPage {
    /// Confidence and retry policy of this prepared input.
    pub(super) fn routed_stop(&self, options: &GenerationOptions) -> RoutedStop {
        RoutedStop::for_page(options, self.route.as_ref(), self.input.prepared.crop.is_some())
    }

    /// `options` specialized to the resolution and pruning tier this page runs at.
    pub(super) fn options(&self, options: &GenerationOptions) -> GenerationOptions {
        self.route
            .as_ref()
            .map_or_else(|| options.clone(), |(route, _)| options.at_route(route))
    }
}
/// Per-request decode state inside a fixed cohort batch.
struct BatchState {
    /// Prepared input width in pixels.
    width: usize,
    /// Prepared input height in pixels.
    height: usize,
    /// Applied margin crop, if any.
    crop: Option<Crop>,
    /// Number of blank patches pruned, if pruning was active.
    pruned_patches: Option<usize>,
    /// Prompt + image patch token count.
    input_tokens: usize,
    /// Active token accumulator, repetition detector, and margin tracker.
    generation: Generation,
    /// True once this cohort member has emitted a stop token or reached `budget`.
    finished: bool,
    /// Accumulated stage timings in milliseconds.
    timings: Timings,
}

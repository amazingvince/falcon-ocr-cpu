//! Resolution routing, safety-net reruns, and multi-column gutter rescue.
use std::{path::Path, time::Instant};

use anyhow::Result;
use image::RgbImage;

use super::{FinishReason, OcrResult, Runner, cohort::Planned};
use crate::{
    config::GenerationOptions,
    preprocess::{
        BlankPatchPrune, Crop, PATCH_SIZE, PreparedImage, aligned_dimensions, decode_file, first_resize_rgb,
        margin_crop, margin_crop_adaptive, prepare_first_cropped,
    },
    router::{self, Route, RoutePolicy, RoutedAttempt},
    tokenizer::OcrTokenizer,
    trace::{NoTrace, PrefixedTrace, Trace},
};

/// Per-tile token summary collected before splicing multi-column gutter zones.
#[derive(Clone, Debug)]
pub(super) struct GutterTileTokens<'a> {
    /// Whether this tile's trimmed decoded text was non-empty.
    pub(super) non_empty: bool,
    /// Raw generated token IDs of the tile (including any trailing stop token).
    pub(super) token_ids: &'a [u32],
}

/// Strip stop tokens from every tile, trim leading/trailing whitespace-only
/// tokens via `is_ws_token`, splice `sep_tokens` (`"\n\n"`) between non-empty
/// tiles, and append a single final stop token iff `keep_final_stop` is true.
pub(super) fn merge_gutter_tile_tokens(
    tiles: &[GutterTileTokens<'_>],
    stops: &[u32],
    sep_tokens: &[u32],
    keep_final_stop: bool,
    mut is_ws_token: impl FnMut(u32) -> bool,
) -> Vec<u32> {
    let mut out = Vec::new();
    let mut final_stop = None;
    let mut any_non_empty = false;
    for tile in tiles {
        let mut end = tile.token_ids.len();
        let mut tile_stop = None;
        while end > 0 && stops.contains(&tile.token_ids[end - 1]) {
            tile_stop = Some(tile.token_ids[end - 1]);
            end -= 1;
        }
        if !tile.non_empty {
            if final_stop.is_none() {
                final_stop = tile_stop;
            }
            continue;
        }
        if tile_stop.is_some() {
            final_stop = tile_stop;
        }
        let mut clean: Vec<u32> = tile.token_ids[..end]
            .iter()
            .copied()
            .filter(|t| !stops.contains(t))
            .collect();
        while clean.last().is_some_and(|&t| is_ws_token(t)) {
            clean.pop();
        }
        let lead = clean.iter().take_while(|&&t| is_ws_token(t)).count();
        let content = &clean[lead..];
        if content.is_empty() {
            continue;
        }
        if any_non_empty {
            out.extend_from_slice(sep_tokens);
        }
        out.extend_from_slice(content);
        any_non_empty = true;
    }
    if keep_final_stop && let Some(stop) = final_stop.or_else(|| stops.first().copied()) {
        out.push(stop);
    }
    out
}

/// Margin sampling and early exits for the first adaptive attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoutedStop {
    /// Ordinary decoding, including dense reruns.
    Off,
    /// Measure confidence without truncating the only usable attempt.
    Probe,
    /// A different dense input fits, so a short attempt can be replaced.
    Retry,
}

impl RoutedStop {
    /// Only allow early exits when a different dense prompt can replace this attempt.
    pub(super) fn for_page(options: &GenerationOptions, plan: Option<&Planned>, cropped: bool) -> Self {
        let Some((route, capped)) = plan else { return Self::Off };
        if options.route_policy != RoutePolicy::Adaptive || route.safety_net.is_some() {
            return Self::Off;
        }
        let changed =
            route.max_dimension < router::CAP || route.prune_patches.or(options.prune_patches).is_some() || cropped;
        if changed && capped.is_some() {
            Self::Retry
        } else if changed || route.multicol_tile {
            Self::Probe
        } else {
            Self::Off
        }
    }
}

/// Whether recognized output ends with an unclosed HTML or LaTeX table block
/// (`<table>`, `<tbody>`, `\begin{tabular}`, or `\begin{array}`).
pub(super) fn has_broken_structure(text: &str) -> bool {
    const PAIRS: [(&str, &str); 4] = [
        ("<table", "</table>"),
        ("<tbody", "</tbody>"),
        ("\\begin{tabular}", "\\end{tabular}"),
        ("\\begin{array}", "\\end{array}"),
    ];
    PAIRS
        .iter()
        .any(|&(open, close)| text.contains(open) && text.matches(open).count() > text.matches(close).count())
}

/// Prepare `first` with bezel-aware margin cropping under
/// [`RoutePolicy::Adaptive`] or [`BlankPatchPrune::ScanSafe`].
pub(super) fn prepare_first_for_options(first: &RgbImage, options: &GenerationOptions) -> Result<PreparedImage> {
    let crop = options.crop_margins.and_then(|pad| {
        if options.route_policy == RoutePolicy::Adaptive || options.prune_patches == Some(BlankPatchPrune::ScanSafe) {
            margin_crop_adaptive(first, pad)
        } else {
            margin_crop(first, pad)
        }
    });
    prepare_first_cropped(first, crop, options.prune_patches)
}

/// Count non-whitespace Unicode scalar values in `text`.
pub(crate) fn count_non_ws_chars(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace()).count()
}

/// Whether `text` ended at `Eos` strictly below the optical lower bound
/// [`Route::expected_min_chars`] for a dense multi-line page.
fn has_premature_eos(route: &Route, text: &str) -> bool {
    route
        .expected_min_chars
        .is_some_and(|min_c| count_non_ws_chars(text) < min_c)
}

/// Options used by the `router::CAP` dense safety-net fallback across both
/// single-page and continuous-batch execution.
pub(super) fn safety_net_rerun_options(options: &GenerationOptions) -> GenerationOptions {
    if options.route_policy == RoutePolicy::Adaptive {
        // Adaptive fallback always reads the unpruned, uncropped full CAP page.
        GenerationOptions {
            crop_margins: None,
            ..options.dense_cap()
        }
    } else {
        GenerationOptions {
            prune_patches: None,
            ..options.at(router::CAP)
        }
    }
}

/// Shared predicate deciding whether a routed, cropped, or pruned attempt
/// triggers a dense `router::CAP` safety-net rerun.
#[cfg(test)]
pub(super) fn needs_safety_net_rerun(
    route: &Route,
    options: &GenerationOptions,
    was_cropped: bool,
    budget_clamped: bool,
    reason: FinishReason,
    text: &str,
) -> bool {
    needs_safety_net_rerun_with_unified(route, options, was_cropped, budget_clamped, reason, text, false)
}

/// [`needs_safety_net_rerun`] with `unified_routing = true` enabling
/// `has_broken_structure` dense `1536` retries on routed/pruned EOS outputs.
pub(super) fn needs_safety_net_rerun_with_unified(
    route: &Route,
    options: &GenerationOptions,
    was_cropped: bool,
    budget_clamped: bool,
    reason: FinishReason,
    text: &str,
    unified_routing: bool,
) -> bool {
    if options.route_policy == RoutePolicy::Adaptive
        && reason == FinishReason::Length
        && options.max_new_tokens < crate::repetition::EARLY_ROUTED_WINDOW
        && !budget_clamped
    {
        return false;
    }
    if reason == FinishReason::LowConfidence {
        // Only the first adaptive attempt with a dense retry can stop here.
        return true;
    }
    if matches!(reason, FinishReason::Repetition | FinishReason::Length) {
        return router::needs_rerun(route, reason)
            || options.prune_patches.is_some()
            || (options.route_policy == RoutePolicy::Adaptive && was_cropped);
    }
    if reason == FinishReason::Eos
        && (route.max_dimension < router::CAP
            || route.prune_patches.is_some()
            || options.prune_patches.is_some()
            || (options.route_policy == RoutePolicy::Adaptive && was_cropped))
    {
        if options.route_policy == RoutePolicy::Adaptive {
            return has_broken_structure(text) || has_premature_eos(route, text);
        }
        if unified_routing {
            return has_broken_structure(text);
        }
    }
    false
}

/// Whether the dense reread ended in a multi-column loop or premature EOS.
fn needs_gutter_rescue(route: &Route, attempt: &OcrResult) -> bool {
    route.multicol_tile
        && (attempt.finish_reason == FinishReason::Repetition
            || (attempt.finish_reason == FinishReason::Eos && has_premature_eos(route, &attempt.text)))
}

/// Keep the completed OCR attempt if its optional gutter pass fails.
pub(super) fn rescue_or_keep(
    attempt: OcrResult,
    path: &Path,
    rescue: impl FnOnce(OcrResult) -> Result<OcrResult>,
) -> OcrResult {
    let kept = attempt.clone();
    match rescue(attempt) {
        Ok(rescued) => rescued,
        Err(error) => {
            crate::warning!(
                "escalation: {}: the multi-column rescue failed ({error:#}); keeping the completed reread",
                path.display()
            );
            kept
        }
    }
}

impl Runner {
    /// `--max-dimension auto` / `--max-dimension adaptive`: route the page from
    /// its first resize at the cap and run it at the chosen size (and adaptive
    /// pruning tier); the safety net reruns it at the cap (dense) if it loops
    /// or hits the length limit. `first_at(max)` is the first resize at `max`.
    pub(super) fn recognize_routed(
        &self,
        first_at: &dyn Fn(u32) -> Result<RgbImage>,
        decode_ms: f64,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<OcrResult> {
        self.recognize_routed_with_prior(first_at, decode_ms, options, None, trace, start)
    }

    /// [`Self::recognize_routed`] seeded with an optional prior-rung transcript drafter.
    pub(super) fn recognize_routed_with_prior(
        &self,
        first_at: &dyn Fn(u32) -> Result<RgbImage>,
        decode_ms: f64,
        options: &GenerationOptions,
        transcript: Option<crate::transcript_draft::TranscriptDrafter>,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<OcrResult> {
        let (first, plan, pre_crop) = self.plan_route(first_at, options)?;
        let page_options = options.at_route(&plan.0);
        let early_routed = RoutedStop::for_page(options, Some(&plan), pre_crop.is_some());
        let (mut route, capped) = plan;
        let (routed, margin64) = self.recognize_first_with_crop_and_prior(
            first,
            pre_crop,
            decode_ms,
            &page_options,
            early_routed,
            transcript,
            trace,
            start,
        )?;
        route.margin64 = margin64;
        let mut result = self.safety_net(routed, &mut route, capped, options, trace)?;
        result.route = Some(route);
        Ok(result)
    }

    /// The router's choice for a page, the first resize at the chosen size,
    /// the capped page kept for the safety net (when routed below `CAP` or
    /// pruned), and an optional crop already applied before resize
    /// (`RoutePolicy::Adaptive` with `crop_margins`).
    pub(super) fn plan_route(
        &self,
        first_at: &dyn Fn(u32) -> Result<RgbImage>,
        options: &GenerationOptions,
    ) -> Result<(RgbImage, Planned, Option<Crop>)> {
        let capped = first_at(router::CAP)?;
        let pre_crop = (options.route_policy == RoutePolicy::Adaptive)
            .then(|| options.crop_margins.and_then(|pad| margin_crop_adaptive(&capped, pad)))
            .flatten();
        // A caller already on a pool routes there: the page reader of a
        // pipelined run on its own one-thread pool (`read_pages`), away from
        // the decode on the runner's pool. The route is the same on any pool.
        let mut route = match options.route_policy {
            RoutePolicy::Standard => match rayon::current_thread_index() {
                Some(_) => router::route(&capped),
                None => self.pool.install(|| router::route(&capped)),
            },
            RoutePolicy::Adaptive => {
                let mode = self.mode();
                let prune = options.prune_patches;
                match rayon::current_thread_index() {
                    Some(_) => router::route_adaptive_with_crop(&capped, mode, pre_crop, prune),
                    None => self
                        .pool
                        .install(|| router::route_adaptive_with_crop(&capped, mode, pre_crop, prune)),
                }
            }
        };
        // Only arm early stops if the dense retry can honor the same
        // output budget. Adaptive always retries the uncropped CAP image.
        let fits = if options.route_policy == RoutePolicy::Adaptive {
            let (w, h) = aligned_dimensions(capped.width(), capped.height())?;
            let patches = (w as usize / PATCH_SIZE) * (h as usize / PATCH_SIZE);
            let prompt = self.tokenizer.prompt_len(patches)?;
            options.budget(prompt, self.model.config.max_seq_len).is_ok()
        } else {
            true
        };
        if let Some(crop) = pre_crop {
            route.max_dimension = router::promote_tier_for_min_patch_side(route.max_dimension, crop.width, crop.height);
            // Crop margins at CAP first so white borders never consume the
            // target resolution's pixel budget, then cap the cropped content box.
            let cropped = image::imageops::crop_imm(&capped, crop.x, crop.y, crop.width, crop.height).to_image();
            let resized = if cropped.width().max(cropped.height()) > route.max_dimension {
                first_resize_rgb(&cropped, options.min_dimension, route.max_dimension)?
            } else {
                cropped
            };
            return Ok((resized, (route, fits.then_some(capped)), Some(crop)));
        }
        route.max_dimension =
            router::promote_tier_for_min_patch_side(route.max_dimension, capped.width(), capped.height());
        let keep_capped = route.max_dimension != router::CAP
            || route.prune_patches.is_some()
            || options.prune_patches.is_some()
            || (options.route_policy == RoutePolicy::Adaptive && route.multicol_tile);
        if route.max_dimension == router::CAP {
            let fallback = (fits && keep_capped).then(|| capped.clone());
            return Ok((capped, (route, fallback), None));
        }
        Ok((first_at(route.max_dimension)?, (route, fits.then_some(capped)), None))
    }

    /// Rerun a routed or pruned page at the cap (dense) when it stopped by
    /// repetition, length, low confidence, broken adaptive table structure, or
    /// optical premature `Eos`; if a dense multi-column page still truncates or
    /// loops at `CAP`, fall back to sub-page gutter tiling.
    pub(super) fn safety_net(
        &self,
        routed: OcrResult,
        route: &mut Route,
        capped: Option<RgbImage>,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        let should_rerun = needs_safety_net_rerun_with_unified(
            route,
            options,
            routed.crop.is_some(),
            routed.budget_clamped,
            routed.finish_reason,
            &routed.text,
            self.unified_routing.is_some(),
        );
        if !should_rerun {
            return match capped {
                Some(capped) => self.try_multicol_gutter_rescue(&capped, routed, route, options, trace),
                None => Ok(routed),
            };
        }
        let Some(capped) = capped else {
            return Ok(routed);
        };
        let gutter_capped =
            (options.route_policy == RoutePolicy::Adaptive && route.multicol_tile).then(|| capped.clone());
        route.safety_net = Some(RoutedAttempt {
            max_dimension: route.max_dimension,
            finish_reason: routed.finish_reason,
            output_tokens: routed.output_tokens,
            total_ms: routed.timings.total_ms,
        });
        let mut scoped = PrefixedTrace::new(trace, "rerun");
        let rerun_options = safety_net_rerun_options(options);
        let transcript = (!scoped.enabled())
            .then(|| self.build_transcript_drafter(Some(super::PriorTranscript::from_result(&routed))))
            .flatten();
        let mut rerun = self
            .recognize_first_with_crop_and_prior(
                capped,
                None,
                0.,
                &rerun_options,
                RoutedStop::Off,
                transcript,
                &mut scoped,
                Instant::now(),
            )?
            .0;
        // The rerun's clock started after the file decoding, which the first
        // attempt's total counts.
        rerun
            .timings
            .count_from_page_start(routed.timings.image_decode_ms, routed.timings.total_ms);
        match gutter_capped {
            Some(capped) => self.try_multicol_gutter_rescue(&capped, rerun, route, options, trace),
            None => Ok(rerun),
        }
    }

    /// When an adaptive run on a dense multi-column page (`route.multicol_tile`)
    /// still ends at `Repetition` or premature `Eos` (`has_premature_eos`) even
    /// after reaching `CAP`, split `capped` along clean interior gutters via
    /// [`crate::preprocess::plan_gutter_zones`] and recognize the sub-page tiles
    /// in reading order while enforcing strict token-budget, EOS, and timing
    /// invariants.
    fn try_multicol_gutter_rescue(
        &self,
        capped: &RgbImage,
        mut base: OcrResult,
        route: &mut Route,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        if trace.enabled() {
            return Ok(base);
        }
        let Some(mut pass) = self.gutter_pass(capped, &base, route, options)? else {
            return Ok(base);
        };
        while let Some((image, tile_options)) = pass.next_tile() {
            let mut scoped = PrefixedTrace::new(trace, "tile");
            pass.push(
                self.recognize_first_with_crop(
                    image,
                    None,
                    0.0,
                    &tile_options,
                    RoutedStop::Off,
                    &mut scoped,
                    Instant::now(),
                )?
                .0,
            );
        }
        route.gutter_rescued = pass.merge(&mut base, &self.tokenizer)?;
        Ok(base)
    }

    /// Plan only after the full-page attempt has finished. Both schedulers
    /// consume tiles in reading order from the same remaining token budget.
    pub(super) fn gutter_pass(
        &self,
        capped: &RgbImage,
        base: &OcrResult,
        route: &Route,
        options: &GenerationOptions,
    ) -> Result<Option<GutterPass>> {
        if options.route_policy != RoutePolicy::Adaptive || !needs_gutter_rescue(route, base) {
            return Ok(None);
        }
        let split_cfg = crate::preprocess::GutterSplitConfig {
            max_line_height_px: 12.5,
            max_tiles: 4,
            pad_px: 16,
        };
        let zones = crate::preprocess::plan_gutter_zones(capped, route.line_height_px, &split_cfg);
        if zones.len() < 2 {
            return Ok(None);
        }
        let crops: Vec<Crop> = zones.iter().map(|z| z.crop).collect();
        let sub_images = crate::preprocess::crop_tiles(capped, &crops);
        let n_zones = sub_images.len();
        let tile_prune = if self.mode() == Some(crate::auto::Mode::W4) {
            Some(BlankPatchPrune::ScanSafe)
        } else {
            options.prune_patches
        };
        let base_tile_opts = GenerationOptions {
            crop_margins: None,
            prune_patches: tile_prune,
            ..options.dense_cap()
        };
        Ok(Some(GutterPass {
            images: sub_images.into_iter(),
            options: base_tile_opts,
            separator: self.tokenizer.paragraph_break()?,
            results: Vec::with_capacity(n_zones),
            has_text: false,
        }))
    }

    /// Optionally rescue a completed escalation rung, preserving its result on a tile or I/O error.
    pub fn rescue_completed_reread(
        &self,
        path: &Path,
        options: &GenerationOptions,
        route: &Route,
        attempt: OcrResult,
    ) -> OcrResult {
        if !needs_gutter_rescue(route, &attempt) {
            return attempt;
        }
        rescue_or_keep(attempt, path, |attempt| {
            self.rescue_escalated_multicol(path, options, route, attempt)
        })
    }

    /// Attempt sub-page multi-column gutter rescue on an escalation rung result
    /// when the primary page's route marked `multicol_tile` and this rung still
    /// hit [`FinishReason::Repetition`] or optical premature [`FinishReason::Eos`].
    pub fn rescue_escalated_multicol(
        &self,
        path: &Path,
        options: &GenerationOptions,
        primary_route: &Route,
        rung_res: OcrResult,
    ) -> Result<OcrResult> {
        if !needs_gutter_rescue(primary_route, &rung_res) {
            return Ok(rung_res);
        }
        let started = Instant::now();
        let (source, _) = decode_file(path)?;
        let capped = source.first_resize(options.min_dimension, router::CAP)?;
        drop(source);
        // The page's total counts this second decoding, as it counts the tiles.
        let again_ms = started.elapsed().as_secs_f64() * 1000.;
        let mut rescue_route = Route {
            gutter_rescued: false,
            ..primary_route.clone()
        };
        let rescue_opts = GenerationOptions {
            route_policy: RoutePolicy::Adaptive,
            ..options.clone()
        };
        let mut rescued = self.pool.install(|| {
            self.try_multicol_gutter_rescue(&capped, rung_res, &mut rescue_route, &rescue_opts, &mut NoTrace)
        })?;
        rescued.timings.total_ms += again_ms;
        if rescue_route.gutter_rescued {
            rescued.route = Some(rescue_route);
        }
        Ok(rescued)
    }
}

/// The remaining tiles and completed attempts of one optional page rescue.
pub(super) struct GutterPass {
    /// Unread tiles in page order.
    images: std::vec::IntoIter<RgbImage>,
    /// Dense options with the remaining shared token budget.
    options: GenerationOptions,
    /// Encoded paragraph break between nonempty tiles.
    separator: Vec<u32>,
    /// Completed tiles in reading order.
    results: Vec<OcrResult>,
    /// Whether a following tile needs room for a separator.
    has_text: bool,
}

impl GutterPass {
    /// Reserve space for a paragraph separator before starting another tile.
    pub(super) fn next_tile(&mut self) -> Option<(RgbImage, GenerationOptions)> {
        let reserve = if self.has_text { self.separator.len() } else { 0 };
        let budget = self.options.max_new_tokens.saturating_sub(reserve);
        if budget == 0 {
            return None;
        }
        Some((
            self.images.next()?,
            GenerationOptions {
                max_new_tokens: budget,
                ..self.options.clone()
            },
        ))
    }

    /// Charge a separator only if this tile contributes text.
    pub(super) fn push(&mut self, result: OcrResult) {
        let non_empty = !result.text.trim().is_empty();
        let sep = if self.has_text && non_empty {
            self.separator.len()
        } else {
            0
        };
        self.options.max_new_tokens = self.options.max_new_tokens.saturating_sub(result.output_tokens + sep);
        self.has_text |= non_empty;
        self.results.push(result);
    }

    /// Keep the full-page result unless the tiles end a loop or recover
    /// substantially more text. Charge the time of rejected passes too.
    pub(super) fn merge(self, base: &mut OcrResult, tokenizer: &OcrTokenizer) -> Result<bool> {
        let tiles = &self.results;
        base.timings.total_ms += tiles.iter().map(|t| t.timings.total_ms).sum::<f64>();
        let any = |reason| tiles.iter().any(|t| t.finish_reason == reason);
        let reason = if any(FinishReason::Repetition) {
            FinishReason::Repetition
        } else if !self.images.as_slice().is_empty() || any(FinishReason::Length) {
            FinishReason::Length
        } else if any(FinishReason::LowConfidence) {
            FinishReason::LowConfidence
        } else {
            FinishReason::Eos
        };
        let tile_tokens = tiles
            .iter()
            .map(|tile| GutterTileTokens {
                non_empty: !tile.text.trim().is_empty(),
                token_ids: &tile.token_ids,
            })
            .collect::<Vec<_>>();
        let merged = merge_gutter_tile_tokens(
            &tile_tokens,
            &tokenizer.stop_ids(),
            &self.separator,
            reason == FinishReason::Eos,
            |tok| tokenizer.decode(&[tok]).is_ok_and(|s| s.trim().is_empty()),
        );
        let text = tokenizer.decode(&merged)?;
        let chars = count_non_ws_chars(&text);
        let ended_loop = base.finish_reason == FinishReason::Repetition && reason == FinishReason::Eos && chars > 0;
        let recovered = chars * 100 > count_non_ws_chars(&base.text) * 115
            && !any(FinishReason::Repetition)
            && !any(FinishReason::LowConfidence);
        if !ended_loop && !recovered {
            return Ok(false);
        }
        if let Some(route) = base.route.as_mut() {
            route.gutter_rescued = true;
        }
        base.text = text;
        base.output_tokens = merged.len();
        base.token_ids = merged;
        base.input_tokens = tiles.iter().map(|t| t.input_tokens).sum();
        base.finish_reason = reason;
        base.crop = None;
        base.pruned_patches = tiles.iter().filter_map(|t| t.pruned_patches).reduce(|a, b| a + b);
        base.budget_clamped |= tiles.iter().any(|t| t.budget_clamped);
        base.low_margin_digits = tiles
            .iter()
            .filter_map(|t| t.low_margin_digits)
            .reduce(u32::saturating_add);
        let timings = &mut base.timings;
        timings.preprocessing_ms = tiles.iter().map(|t| t.timings.preprocessing_ms).sum();
        timings.image_projection_ms = Some(tiles.iter().filter_map(|t| t.timings.image_projection_ms).sum());
        timings.transformer_prefill_ms = Some(tiles.iter().filter_map(|t| t.timings.transformer_prefill_ms).sum());
        timings.prefill_ms = tiles.iter().map(|t| t.timings.prefill_ms).sum();
        timings.decode_ms = tiles.iter().map(|t| t.timings.decode_ms).sum();
        timings.time_to_first_token_ms = timings.image_decode_ms + tiles[0].timings.time_to_first_token_ms;
        Ok(true)
    }
}

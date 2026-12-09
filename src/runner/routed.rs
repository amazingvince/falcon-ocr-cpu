//! Resolution routing, safety-net reruns, and multi-column gutter rescue.
use std::{path::Path, time::Instant};

use anyhow::Result;
use image::RgbImage;

use super::{FinishReason, OcrResult, Runner, cohort::Planned};
use crate::{
    config::GenerationOptions,
    preprocess::{
        BlankPatchPrune, Crop, PATCH_SIZE, PreparedImage, aligned_dimensions, decode_file, first_resize_rgb,
        margin_crop_adaptive, prepare_first_cropped_pruned, prepare_first_cropped_pruned_adaptive,
    },
    router::{self, Route, RoutePolicy, RoutedAttempt},
    tokenizer::OcrTokenizer,
    trace::{NoTrace, PrefixedTrace, Trace},
};

/// Per-tile token summary collected before splicing multi-column gutter zones.
#[derive(Clone, Debug)]
pub(super) struct GutterTileTokens {
    /// Whether this tile's trimmed decoded text was non-empty.
    pub(super) non_empty: bool,
    /// Raw generated token IDs of the tile (including any trailing stop token).
    pub(super) token_ids: Vec<u32>,
}

/// Strip stop tokens from every tile, trim leading/trailing whitespace-only
/// tokens via `is_ws_token`, splice `sep_tokens` (`"\n\n"`) between non-empty
/// tiles, and append a single final stop token iff `keep_final_stop` is true.
pub(super) fn merge_gutter_tile_tokens(
    tiles: &[GutterTileTokens],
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

/// Locate the token sequence that decodes to `"\n\n"` in `tokenizer`.
fn paragraph_break_tokens(tokenizer: &OcrTokenizer, vocab_size: usize, stops: &[u32]) -> Vec<u32> {
    let fast_scan = vocab_size.min(4096) as u32;
    let mut single_nl = None;
    for id in 0..fast_scan {
        if stops.contains(&id) {
            continue;
        }
        if let Ok(piece) = tokenizer.decode(&[id]) {
            if piece == "\n\n" {
                return vec![id];
            }
            if single_nl.is_none() && piece == "\n" {
                single_nl = Some(id);
            }
        }
    }
    if let Some(nl) = single_nl {
        return vec![nl, nl];
    }
    for id in fast_scan..vocab_size as u32 {
        if stops.contains(&id) {
            continue;
        }
        if let Ok(piece) = tokenizer.decode(&[id]) {
            if piece == "\n\n" {
                return vec![id];
            }
            if single_nl.is_none() && piece == "\n" {
                single_nl = Some(id);
            }
        }
    }
    single_nl.map_or_else(Vec::new, |nl| vec![nl, nl])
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

/// Prepare `first` with bezel-aware adaptive cropping whenever `options` runs
/// under [`RoutePolicy::Adaptive`] or [`BlankPatchPrune::ScanSafe`], falling
/// back to standard [`prepare_first_cropped_pruned`] otherwise.
pub(super) fn prepare_first_for_options(first: &RgbImage, options: &GenerationOptions) -> Result<PreparedImage> {
    if options.route_policy == RoutePolicy::Adaptive || options.prune_patches == Some(BlankPatchPrune::ScanSafe) {
        prepare_first_cropped_pruned_adaptive(first, options.crop_margins, options.prune_patches)
    } else {
        prepare_first_cropped_pruned(first, options.crop_margins, options.prune_patches)
    }
}

/// Count non-whitespace Unicode scalar values in `text`.
pub(crate) fn count_non_ws_chars(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace()).count()
}

/// Whether `text` ended at `Eos` strictly below the optical lower bound
/// [`Route::expected_min_chars`] for a dense multi-line page.
pub(super) fn has_premature_eos(route: &Route, text: &str) -> bool {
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
pub(super) fn needs_safety_net_rerun(
    route: &Route,
    options: &GenerationOptions,
    was_cropped: bool,
    budget_clamped: bool,
    reason: FinishReason,
    text: &str,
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
    options.route_policy == RoutePolicy::Adaptive
        && reason == FinishReason::Eos
        && (route.max_dimension < router::CAP
            || route.prune_patches.is_some()
            || options.prune_patches.is_some()
            || was_cropped)
        && (has_broken_structure(text) || has_premature_eos(route, text))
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
            crate::note!(
                "warning: escalation: {}: the multi-column rescue failed ({error:#}); keeping the completed reread",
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
        let (first, plan, pre_crop) = self.plan_route(first_at, options)?;
        let page_options = options.at_route(&plan.0);
        let early_routed = RoutedStop::for_page(options, Some(&plan), pre_crop.is_some());
        let (mut route, capped) = plan;
        let (routed, margin64) =
            self.recognize_first_with_crop(first, pre_crop, decode_ms, &page_options, early_routed, trace, start)?;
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
        let should_rerun = needs_safety_net_rerun(
            route,
            options,
            routed.crop.is_some(),
            routed.budget_clamped,
            routed.finish_reason,
            &routed.text,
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
        let mut rerun = self.recognize_first(capped, 0., &rerun_options, &mut scoped, Instant::now())?;
        rerun.timings.image_decode_ms = routed.timings.image_decode_ms;
        rerun.timings.total_ms += routed.timings.total_ms;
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
    pub(super) fn try_multicol_gutter_rescue(
        &self,
        capped: &RgbImage,
        mut base: OcrResult,
        route: &mut Route,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        if options.route_policy != RoutePolicy::Adaptive
            || trace.enabled()
            || !route.multicol_tile
            || !(base.finish_reason == FinishReason::Repetition
                || (base.finish_reason == FinishReason::Eos && has_premature_eos(route, &base.text)))
        {
            return Ok(base);
        }
        let split_cfg = crate::preprocess::GutterSplitConfig {
            max_line_height_px: 12.5,
            max_tiles: 4,
            pad_px: 16,
        };
        let zones = crate::preprocess::plan_gutter_zones(capped, route.line_height_px, &split_cfg);
        if zones.len() < 2 {
            return Ok(base);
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
        let stops = self.tokenizer.stop_ids();
        let sep_tokens = paragraph_break_tokens(&self.tokenizer, self.model.config.vocab_size, &stops);

        let mut remaining_budget = options.max_new_tokens;
        let mut texts = Vec::with_capacity(n_zones);
        let mut tile_tokens = Vec::with_capacity(n_zones);
        let mut tile_reasons = Vec::with_capacity(n_zones);
        let mut input_tokens = 0_usize;
        let mut preprocessing_ms = 0.0_f64;
        let mut image_projection_ms = 0.0_f64;
        let mut transformer_prefill_ms = 0.0_f64;
        let mut prefill_ms = 0.0_f64;
        let mut decode_ms = 0.0_f64;
        let mut tiles_total_ms = 0.0_f64;
        let mut first_ttft_ms = None;
        let mut any_loop = false;
        let mut any_length = false;
        let mut any_low_conf = false;
        let mut any_budget_clamped = false;
        let mut low_digits_sum = 0_u32;
        let mut has_low_digits = false;
        let mut pruned_sum = 0_usize;
        let mut has_pruned = false;

        for sub_img in sub_images {
            let sep_reserve = if texts.is_empty() { 0 } else { sep_tokens.len() };
            let tile_budget = remaining_budget.saturating_sub(sep_reserve);
            if tile_budget == 0 {
                any_length = true;
                break;
            }
            let tile_opts = GenerationOptions {
                max_new_tokens: tile_budget,
                ..base_tile_opts.clone()
            };
            let tile_res = self.recognize_first(sub_img, 0.0, &tile_opts, &mut NoTrace, Instant::now())?;
            match tile_res.finish_reason {
                FinishReason::Eos => {}
                FinishReason::Repetition => any_loop = true,
                FinishReason::Length => any_length = true,
                FinishReason::LowConfidence => any_low_conf = true,
            }
            any_budget_clamped |= tile_res.budget_clamped;
            let trimmed = tile_res.text.trim();
            let non_empty = !trimmed.is_empty();
            let sep_used = if non_empty && !texts.is_empty() {
                sep_tokens.len()
            } else {
                0
            };
            remaining_budget = remaining_budget.saturating_sub(tile_res.output_tokens.saturating_add(sep_used));
            if non_empty {
                texts.push(trimmed.to_owned());
            }
            tile_reasons.push(tile_res.finish_reason);
            tile_tokens.push(GutterTileTokens {
                non_empty,
                token_ids: tile_res.token_ids,
            });
            input_tokens += tile_res.input_tokens;
            preprocessing_ms += tile_res.timings.preprocessing_ms;
            image_projection_ms += tile_res.timings.image_projection_ms.unwrap_or(0.0);
            transformer_prefill_ms += tile_res.timings.transformer_prefill_ms.unwrap_or(0.0);
            prefill_ms += tile_res.timings.prefill_ms;
            decode_ms += tile_res.timings.decode_ms;
            tiles_total_ms += tile_res.timings.total_ms;
            first_ttft_ms.get_or_insert(tile_res.timings.preprocessing_ms + tile_res.timings.prefill_ms);
            if let Some(d) = tile_res.low_margin_digits {
                has_low_digits = true;
                low_digits_sum = low_digits_sum.saturating_add(d);
            }
            if let Some(p) = tile_res.pruned_patches {
                has_pruned = true;
                pruned_sum += p;
            }
        }
        base.timings.total_ms += tiles_total_ms;

        let ran_all_zones = tile_reasons.len() == n_zones;
        let tiles_all_eos = ran_all_zones && tile_reasons.iter().all(|&r| r == FinishReason::Eos);
        let rescue_reason = if tiles_all_eos {
            FinishReason::Eos
        } else if any_loop {
            FinishReason::Repetition
        } else if !ran_all_zones || any_length {
            FinishReason::Length
        } else {
            debug_assert!(any_low_conf);
            FinishReason::LowConfidence
        };

        let merged_tokens = merge_gutter_tile_tokens(
            &tile_tokens,
            &stops,
            &sep_tokens,
            rescue_reason == FinishReason::Eos,
            |tok| self.tokenizer.decode(&[tok]).is_ok_and(|piece| piece.trim().is_empty()),
        );
        let joined = if sep_tokens.is_empty() || merged_tokens.is_empty() {
            texts.join("\n\n")
        } else {
            self.tokenizer.decode(&merged_tokens)?
        };

        let base_chars = count_non_ws_chars(&base.text);
        let joined_chars = count_non_ws_chars(&joined);
        let rescues_loop = base.finish_reason == FinishReason::Repetition && tiles_all_eos && joined_chars > 0;
        let rescues_truncation = joined_chars * 100 > base_chars * 115 && !any_loop && !any_low_conf;
        if !(rescues_loop || rescues_truncation) {
            return Ok(base);
        }

        route.gutter_rescued = true;
        if let Some(existing_route) = base.route.as_mut() {
            existing_route.gutter_rescued = true;
        }
        base.text = joined;
        base.output_tokens = merged_tokens.len();
        base.token_ids = merged_tokens;
        base.input_tokens = input_tokens;
        base.finish_reason = rescue_reason;
        base.crop = None;
        base.pruned_patches = has_pruned.then_some(pruned_sum);
        base.budget_clamped |= any_budget_clamped;
        base.low_margin_digits = has_low_digits.then_some(low_digits_sum);
        base.timings.preprocessing_ms = preprocessing_ms;
        base.timings.image_projection_ms = Some(image_projection_ms);
        base.timings.transformer_prefill_ms = Some(transformer_prefill_ms);
        base.timings.prefill_ms = prefill_ms;
        base.timings.decode_ms = decode_ms;
        base.timings.time_to_first_token_ms = base.timings.image_decode_ms + first_ttft_ms.unwrap_or(0.0);
        Ok(base)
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
        let (source, _) = decode_file(path)?;
        let capped = source.first_resize(options.min_dimension, router::CAP)?;
        drop(source);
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
        if rescue_route.gutter_rescued {
            rescued.route = Some(rescue_route);
        }
        Ok(rescued)
    }
}

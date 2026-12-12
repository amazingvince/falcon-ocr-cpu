//! One page's growing output: the stop ladder every decode loop shares, the
//! plain (non-speculative) loop, and the result a finished page becomes.
use std::time::Instant;

use anyhow::Result;

use super::{DecodeTeam, FinishReason, OcrResult, RoutedStop, Runner, Timings, select_with_margin};
use crate::{
    kernels,
    model::{Next, Session},
    repetition::RepetitionStop,
    trace::Trace,
};

/// Margin threshold (`L_top1 - L_top2`) below which a generated digit token is
/// counted as low-margin for selective `Mode::W4` table escalation.
pub(crate) const LOW_DIGIT_MARGIN: f32 = 1.25;

/// Whether `token` is one of the pinned tokenizer's isolated ASCII digit
/// tokens `'0'..='9'` (`DIGIT_ZERO..DIGIT_ZERO + 10`).
pub(crate) const fn is_digit_token(token: u32) -> bool {
    token >= crate::tokenizer::DIGIT_ZERO && token < crate::tokenizer::DIGIT_ZERO + 10
}

/// A page's generated tokens and the stop they reached.
pub(super) struct Generation {
    pub(super) tokens: Vec<u32>,
    repetition: RepetitionStop,
    pub(super) reason: FinishReason,
    /// Stop on repetition loops (off for teacher-forced runs).
    stop_loops: bool,
    /// Use the shorter 128-token routed loop window when a 1536 dense fallback exists.
    early_routed_stop: RoutedStop,
    /// Sum of probed `L_top1 - L_top2` margins over the first 64 tokens.
    margin64_sum: f32,
    /// Count of margin samples accumulated in `margin64_sum` (at most 64).
    margin64_count: u32,
    /// Minimum mean `margin64` at token 64 before stopping with `LowConfidence`.
    low_confidence_floor: f32,
    /// Probe `L_top1 - L_top2` logit margins across the entire page for digit tracking.
    probe_digits: bool,
    /// Saturation cap on `low_margin_digits` beyond which full-page digit
    /// margin probing short-circuits (`u32::MAX` when unbounded).
    digit_probe_cap: u32,
    /// Count of non-stop digit tokens generated with a finite probed margin.
    digit_tokens: u32,
    /// Count of non-stop digit tokens whose finite probed margin fell below `1.25`.
    low_margin_digits: u32,
    pub(super) max_new_tokens: usize,
}

impl Generation {
    /// Start an empty page with the output budget and repetition policy.
    pub(super) fn new(max_new_tokens: usize, stop_loops: bool) -> Self {
        Self {
            tokens: Vec::with_capacity(max_new_tokens),
            repetition: RepetitionStop::new(),
            reason: FinishReason::Length,
            stop_loops,
            early_routed_stop: RoutedStop::Off,
            margin64_sum: 0.0,
            margin64_count: 0,
            low_confidence_floor: 0.0,
            probe_digits: false,
            digit_probe_cap: u32::MAX,
            digit_tokens: 0,
            low_margin_digits: 0,
            max_new_tokens,
        }
    }
    /// Enable the shorter routed loop stop window on routed/pruned attempts
    /// that carry a dense `1536` safety-net fallback.
    pub(super) fn set_early_routed_stop(&mut self, mode: RoutedStop) {
        self.early_routed_stop = mode;
    }
    /// Set the minimum mean `margin64` floor (`0.0` disables `LowConfidence` stops).
    pub(super) fn set_low_confidence_floor(&mut self, floor: f32) {
        self.low_confidence_floor = floor;
    }
    /// Enable full-page logit-margin probing for digit confidence tracking,
    /// short-circuiting once `low_margin_digits` reaches `cap`.
    pub(super) fn set_probe_digits_limit(&mut self, limit: Option<u32>) {
        match limit.filter(|&n| n > 0) {
            Some(cap) => {
                self.probe_digits = true;
                self.digit_probe_cap = cap;
            }
            None => {
                self.probe_digits = false;
                self.digit_probe_cap = u32::MAX;
            }
        }
    }
    /// Whether the next generated token still sits in the 64-token margin probe window.
    pub(super) fn probes_margin64(&self) -> bool {
        self.early_routed_stop != RoutedStop::Off && self.tokens.len() < 64
    }
    /// Whether the next generated step requires a top-2 logit margin probe.
    pub(super) fn probes_margin(&self) -> bool {
        self.probes_margin64() || (self.probe_digits && self.low_margin_digits < self.digit_probe_cap)
    }
    /// Keep the first 64 positions exact even when a verification step
    /// straddles the routing boundary. Later the counter only needs a predicate.
    pub(super) fn margin_probe(&self) -> crate::head_screen::Probe {
        use crate::head_screen::Probe;
        if !self.probes_margin() {
            Probe::Off
        } else if self.len() >= 64 && crate::optimizations::options().digits {
            Probe::Digits
        } else {
            Probe::Exact
        }
    }
    /// Mean `L_top1 - L_top2` logit margin across up to the first 64 probed tokens.
    pub(super) fn mean_margin64(&self) -> Option<f32> {
        (self.margin64_count > 0).then(|| self.margin64_sum / self.margin64_count as f32)
    }
    /// Count of low-margin (`< 1.25`) digit tokens for `OcrResult::low_margin_digits`,
    /// populated only when full-page digit probing (`probe_digits`) was active.
    pub(super) fn recorded_low_margin_digits(&self) -> Option<u32> {
        self.probe_digits.then_some(self.low_margin_digits)
    }
    /// Record `token` and optional `margin`. True once the page is finished:
    /// a stop token, a repetition loop (when enabled), low early-token margin
    /// confidence at token 64 (when enabled), or the output budget (the reason
    /// then stays `Length`). Never allocates.
    pub(super) fn push_with_margin(&mut self, token: u32, margin: Option<f32>, stops: &[u32]) -> bool {
        self.tokens.push(token);
        if let Some(m) = margin
            && self.margin64_count < 64
            && m.is_finite()
        {
            self.margin64_sum += m;
            self.margin64_count += 1;
        }
        if stops.contains(&token) {
            self.reason = FinishReason::Eos;
            return true;
        }
        if is_digit_token(token)
            && let Some(m) = margin
            && m.is_finite()
        {
            self.digit_tokens += 1;
            if m < LOW_DIGIT_MARGIN {
                self.low_margin_digits += 1;
            }
        }
        if self.stop_loops
            && self
                .repetition
                .push_with_early_routed(&self.tokens, self.early_routed_stop == RoutedStop::Retry)
        {
            self.reason = FinishReason::Repetition;
            return true;
        }
        if self.early_routed_stop == RoutedStop::Retry
            && self.low_confidence_floor > 0.0
            && self.tokens.len() == 64
            && let Some(mean) = self.mean_margin64()
            && mean < self.low_confidence_floor
        {
            self.reason = FinishReason::LowConfidence;
            return true;
        }
        self.tokens.len() == self.max_new_tokens
    }
    /// Commit a verified path up to the first stop, including its bonus only
    /// when we reach it. The controller measures tokens actually generated.
    pub(super) fn push_verified(
        &mut self,
        tokens: &[u32],
        margins: &[Option<f32>],
        bonus: (u32, Option<f32>),
        stops: &[u32],
    ) -> (usize, bool) {
        debug_assert_eq!(tokens.len(), margins.len());
        let before = self.len();
        let done = tokens
            .iter()
            .copied()
            .zip(margins.iter().copied())
            .chain(std::iter::once(bonus))
            .any(|(token, margin)| self.push_with_margin(token, margin, stops));
        (self.len() - before, done)
    }
    /// Number of tokens generated so far, including any stop token.
    pub(super) fn len(&self) -> usize {
        self.tokens.len()
    }
    /// The newest token.
    pub(super) fn last(&self) -> u32 {
        *self.tokens.last().expect("a page holds its first token")
    }
}

/// The state one decode loop advances for a single page.
pub(super) struct DecodeLoop<'r, 's> {
    pub(super) session: &'s mut Session,
    pub(super) hidden: &'s mut Vec<f32>,
    pub(super) generation: &'s mut Generation,
    pub(super) team: &'s mut DecodeTeam<'r>,
    pub(super) trace: &'s mut dyn Trace,
    /// Stop tokens (empty when teacher forcing, which never stops on EOS).
    pub(super) stops: &'s [u32],
    pub(super) screen: bool,
    pub(super) simd: kernels::Simd,
    /// The token to feed next: the latest selection.
    pub(super) next_token: u32,
    /// Optional `L_top1 - L_top2` margin of `next_token`.
    pub(super) next_margin: Option<f32>,
}

/// A finished page, before the runner adds its provenance.
pub(super) struct Page {
    pub(super) tokens: Vec<u32>,
    pub(super) reason: FinishReason,
    pub(super) width: usize,
    pub(super) height: usize,
    /// The margin crop the input was cut to, if any.
    pub(super) crop: Option<crate::preprocess::Crop>,
    pub(super) pruned_patches: Option<usize>,
    pub(super) input_tokens: usize,
    pub(super) teacher_forced: bool,
    pub(super) budget_clamped: bool,
    /// Low-margin (`< 1.25`) digit token count when full-page digit probing was active.
    pub(super) low_margin_digits: Option<u32>,
    pub(super) timings: Timings,
}

impl Runner {
    /// One token per step until the page finishes. `teacher` overrides the
    /// model's choices with its tokens (`score` records each choice against
    /// them).
    pub(super) fn decode_plain(&self, d: &mut DecodeLoop<'_, '_>, teacher: &[u32], score: bool) -> Result<()> {
        let c = &self.model.config;
        for step in 0..d.generation.max_new_tokens {
            let token = d.next_token;
            if d.generation.push_with_margin(token, d.next_margin, d.stops) {
                break;
            }
            d.team.select();
            let probe = d.generation.margin_probe();
            let step_started = Instant::now();
            self.model.embed(&[token], None, d.simd, d.hidden)?;
            let phase = if d.trace.enabled() {
                format!("decode.{step}")
            } else {
                String::new()
            };
            let next = self.model.forward_next(
                d.hidden,
                &[d.session.next_position],
                &[[f32::NAN; 2]],
                d.session,
                d.trace,
                &phase,
                d.screen,
                probe,
            )?;
            let step_ms = step_started.elapsed().as_secs_f64() * 1000.0;
            d.team.record(step_ms, 1);
            (d.next_token, d.next_margin) = if let Some(&forced) = teacher.get(step + 1) {
                if score {
                    let (greedy, _) = select_with_margin(&next, 0, c.vocab_size, false)?;
                    d.trace.teacher_step(step + 1, forced, greedy);
                    if let Next::Logits(logits) = &next {
                        d.trace.teacher_logits(step + 1, &logits[..c.vocab_size]);
                    }
                }
                (forced, None)
            } else {
                select_with_margin(&next, 0, c.vocab_size, probe.active())?
            };
            d.trace.decode_step(1, step_ms, d.session.cache_bytes());
        }
        Ok(())
    }

    /// The result of a finished page with this runner's provenance.
    pub(super) fn finish_result(&self, page: Page) -> Result<OcrResult> {
        let text = self.tokenizer.decode(&page.tokens)?;
        Ok(OcrResult {
            text,
            output_tokens: page.tokens.len(),
            token_ids: page.tokens,
            finish_reason: page.reason,
            width: page.width,
            height: page.height,
            input_tokens: page.input_tokens,
            precision: self.precision(),
            backend: self.resolved.decode_isa.clone(),
            mode: self.resolved.mode,
            decode_threads: self.decode_threads_used(),
            plan: Some(self.resolved.clone()),
            decode_tuning: self.take_decode_tuning(),
            cache_layout: self.config.cache_layout,
            weight_layout: self.config.weight_layout,
            packed_weight_bytes: self.model.packed_weight_bytes(),
            weight_packing_ms: self.model.weight_packing_ms(),
            teacher_forced: page.teacher_forced,
            budget_clamped: page.budget_clamped,
            route: None,
            crop: page.crop,
            pruned_patches: page.pruned_patches,
            escalated_from: None,
            escalation_error: None,
            low_margin_digits: page.low_margin_digits,
            timings: page.timings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::DIGIT_ZERO;

    #[test]
    fn digit_probes_start_after_the_route_window_and_stop_at_cap() {
        use crate::head_screen::Probe;
        let mut g = Generation::new(128, false);
        g.set_probe_digits_limit(Some(1));
        for _ in 0..64 {
            assert_eq!(g.margin_probe(), Probe::Exact);
            assert!(!g.push_with_margin(DIGIT_ZERO, Some(2.), &[]));
        }
        assert_eq!(
            g.margin_probe(),
            if crate::optimizations::options().digits {
                Probe::Digits
            } else {
                Probe::Exact
            }
        );
        assert!(!g.push_with_margin(DIGIT_ZERO, Some(1.), &[]));
        assert_eq!(g.margin_probe(), Probe::Off);
        assert_eq!(g.mean_margin64(), Some(2.));
    }

    #[test]
    fn verified_step_credits_only_tokens_through_the_first_stop() {
        let mut page = Generation::new(128, false);
        let accepted = [20, 21, 22];
        let bonus = (23, None);
        assert_eq!(page.push_verified(&accepted, &[None; 3], bonus, &[21]), (2, true));
        assert_eq!(page.tokens, [20, 21]);
        assert_eq!(page.reason, FinishReason::Eos);

        let mut page = Generation::new(128, false);
        page.set_early_routed_stop(RoutedStop::Retry);
        page.set_low_confidence_floor(1.5);
        for _ in 0..62 {
            assert!(!page.push_with_margin(10, Some(0.8), &[]));
        }
        assert_eq!(page.push_verified(&accepted, &[Some(0.8); 3], bonus, &[]), (2, true));
        assert_eq!(page.len(), 64);
        assert_eq!(page.reason, FinishReason::LowConfidence);

        let mut page = Generation::new(128, false);
        assert_eq!(page.push_verified(&accepted, &[None; 3], bonus, &[]), (4, false));
        assert_eq!(page.push_verified(&[], &[], bonus, &[23]), (1, true));
        assert_eq!(page.tokens, [20, 21, 22, 23, 23]);
    }

    /// A page that falls into a counting loop ends with reason `Repetition`
    /// and keeps exactly the tokens a page without the stop records first.
    #[test]
    fn the_repetition_stop_only_truncates() {
        let mut tokens: Vec<u32> = (1000..1040).collect();
        for n in 44..400 {
            tokens.extend(n.to_string().bytes().map(|b| DIGIT_ZERO + u32::from(b - b'0')));
            tokens.extend([731, 4083, 864]);
        }
        let generate = |stop_loops| {
            let mut generation = Generation::new(tokens.len(), stop_loops);
            for &token in &tokens {
                if generation.push_with_margin(token, None, &[11]) {
                    break;
                }
            }
            generation
        };
        let (stopped, free) = (generate(true), generate(false));
        assert_eq!(
            (stopped.reason, free.reason),
            (FinishReason::Repetition, FinishReason::Length)
        );
        assert!(stopped.len() < free.len());
        assert_eq!(stopped.tokens, free.tokens[..stopped.len()]);
    }

    #[test]
    fn low_confidence_stops_at_token_64_when_enabled() {
        let mut generation = Generation::new(128, false);
        generation.set_early_routed_stop(RoutedStop::Retry);
        generation.set_low_confidence_floor(1.5);
        for i in 0..80_u32 {
            let done = generation.push_with_margin(1000 + i, Some(0.8), &[11]);
            if i < 63 {
                assert!(!done, "step {i}");
                assert!(generation.probes_margin64());
            } else {
                assert!(done, "must stop at token 64");
                break;
            }
        }
        assert_eq!(generation.len(), 64);
        assert_eq!(generation.reason, FinishReason::LowConfidence);
        assert!((generation.mean_margin64().unwrap() - 0.8).abs() < 1e-5);
        assert!(!generation.probes_margin64());
    }

    #[test]
    fn is_digit_token_matches_only_isolated_ascii_digits() {
        assert!(!is_digit_token(DIGIT_ZERO - 1));
        for d in 0..10 {
            assert!(is_digit_token(DIGIT_ZERO + d), "digit {d}");
        }
        assert!(!is_digit_token(DIGIT_ZERO + 10));
        assert!(!is_digit_token(11));
        assert!(!is_digit_token(0));
    }

    #[test]
    fn low_margin_digits_counts_only_finite_non_stop_digits_below_threshold() {
        let mut generation = Generation::new(32, true);
        assert_eq!(generation.digit_tokens, 0);
        assert_eq!(generation.low_margin_digits, 0);
        assert_eq!(generation.recorded_low_margin_digits(), None);

        // Non-digits never count, even with tiny margins.
        assert!(!generation.push_with_margin(1000, Some(0.1), &[11]));
        // Digits without a margin or with non-finite margins never count.
        assert!(!generation.push_with_margin(DIGIT_ZERO, None, &[11]));
        assert!(!generation.push_with_margin(DIGIT_ZERO + 1, Some(f32::NAN), &[11]));
        assert!(!generation.push_with_margin(DIGIT_ZERO + 2, Some(f32::INFINITY), &[11]));
        assert_eq!(generation.digit_tokens, 0);
        assert_eq!(generation.low_margin_digits, 0);

        // Exactly 1.25 is not `< 1.25`, while strictly below 1.25 increments both counters.
        assert!(!generation.push_with_margin(DIGIT_ZERO + 3, Some(1.25), &[11]));
        assert_eq!(generation.digit_tokens, 1);
        assert_eq!(generation.low_margin_digits, 0);

        assert!(!generation.push_with_margin(DIGIT_ZERO + 4, Some(1.24), &[11]));
        assert!(!generation.push_with_margin(DIGIT_ZERO + 9, Some(0.0), &[11]));
        assert!(!generation.push_with_margin(DIGIT_ZERO + 5, Some(2.5), &[11]));
        assert_eq!(generation.digit_tokens, 4);
        assert_eq!(generation.low_margin_digits, 2);
        // Stop tokens do not count even if a digit were listed as a stop in a synthetic test.
        assert!(generation.push_with_margin(DIGIT_ZERO, Some(0.1), &[DIGIT_ZERO]));
        assert_eq!(generation.digit_tokens, 4);
        assert_eq!(generation.low_margin_digits, 2);

        // `recorded_low_margin_digits` is only populated when `probe_digits` is enabled.
        assert_eq!(generation.recorded_low_margin_digits(), None);
        generation.set_probe_digits_limit(Some(u32::MAX));
        assert!(generation.probes_margin());
        assert_eq!(generation.recorded_low_margin_digits(), Some(2));
    }

    #[test]
    fn digit_probe_limit_short_circuits_after_saturation() {
        let mut generation = Generation::new(256, true);
        generation.set_early_routed_stop(RoutedStop::Retry);
        generation.set_probe_digits_limit(Some(3));
        assert!(generation.probes_margin());
        for _ in 0..3 {
            assert!(!generation.push_with_margin(DIGIT_ZERO, Some(0.5), &[11]));
        }
        // Within first 64 tokens, margin64 still keeps `probes_margin` true.
        assert!(generation.probes_margin64());
        assert!(generation.probes_margin());
        assert_eq!(generation.recorded_low_margin_digits(), Some(3));
        // Advance past token 64 with non-digit tokens; probing stops once past 64.
        for _ in 3..64 {
            assert!(!generation.push_with_margin(1000, Some(5.0), &[11]));
        }
        assert!(!generation.probes_margin64());
        assert!(!generation.probes_margin());
        assert_eq!(generation.recorded_low_margin_digits(), Some(3));
    }
}

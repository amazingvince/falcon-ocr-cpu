//! Speculative decoding for single pages on a split cache: up to `max_draft`
//! tokens drafted from earlier output (`crate::draft`, n-gram match of at
//! least `min_match` tokens), a prior-attempt transcript (`crate::transcript_draft`),
//! or a trained draft head (`crate::draft_head`, gated by `crate::spec_controller`)
//! are verified in one multi-row step. Every row is bitwise the single-row step,
//! so tokens are unchanged.
use std::time::Instant;

use anyhow::Result;

use crate::draft_head::DraftRows::Single;

use super::verification::{Metrics, Source, Timing};
use super::{Runner, generate::DecodeLoop, select_with_margin};

impl Runner {
    /// Advance a page with verified drafts until its stop condition is met.
    /// Limits drafts to the remaining output and cache capacity; model or
    /// token selection failures propagate to the caller.
    pub(super) fn decode_speculative(
        &self,
        d: &mut DecodeLoop<'_, '_>,
        max_draft: usize,
        min_match: usize,
        mut transcript: Option<crate::transcript_draft::TranscriptDrafter>,
        input_tokens: usize,
        prefill_overlapping: bool,
    ) -> Result<()> {
        let c = &self.model.config;
        let mut ngram = crate::draft::NgramDrafter::new(min_match);
        let history = self.document_history();
        let max_verify_draft = crate::head_screen::MAX_ROWS - 1;
        let row_cap = max_draft.max(max_verify_draft) + 1;
        let mut draft = Vec::with_capacity(row_cap - 1);
        let mut tree = crate::draft_head::DraftTree::default();
        let mut inputs = Vec::with_capacity(row_cap);
        let mut positions = Vec::with_capacity(row_cap);
        // (single steps, their ms, verify steps, their ms, drafted, accepted)
        let mut stats = (0_usize, 0.0_f64, 0_usize, 0.0_f64, 0_usize, 0_usize);
        let mut metrics = self.config.tuning.phases.then(|| Box::new(Metrics::default()));
        let mut policy = crate::draft::DraftPolicy::new();
        let drafter = self.config.drafter;
        // The trained head, when the session captured the features it reads.
        let head = self.draft_head.as_deref().filter(|_| d.session.features().is_some());
        let mut controller = (max_draft > 0 && head.is_some() && drafter != crate::config::Drafter::Ngram).then(|| {
            let key = crate::spec_controller::ProfileKey::new(input_tokens, 1, prefill_overlapping, true, drafter);
            crate::spec_controller::SpecController::single_page(
                key,
                drafter,
                self.config.draft_confidence,
                self.config.auto_draft_confidence,
                min_match,
                &self.spec_profiles,
            )
        });
        let mut head_state = head.map(|h| {
            let options = crate::draft_head::DraftOptions {
                confidence: self.config.draft_confidence,
                backoff: self.config.tuning.draft_backoff,
                window: h.resolve_window(self.config.tuning.draft_window),
                kv: self.config.tuning.draft_kv,
                path_gate: self.config.tuning.draft_path_gate,
            };
            h.new_state(options, d.generation.max_new_tokens)
        });
        // Tokens whose features the latest forward left for the head: the
        // accepted drafts of a verify step, then the next token (row
        // `fed_rows[r]`'s output is `fed[r]`).
        let mut fed = Vec::with_capacity(row_cap);
        let mut fed_rows = Vec::with_capacity(row_cap);
        let mut last_feature_row = 0_usize;
        let mut done = d.generation.push_with_margin(d.next_token, d.next_margin, d.stops);
        while !done {
            let token = d.generation.last();
            d.team.select();
            let probe = d.generation.probes_margin();
            let ctrl_started = Instant::now();
            if let (Some(h), Some(state)) = (head, head_state.as_mut()) {
                fed.push(token);
                fed_rows.push(last_feature_row);
                let features = d.session.features().expect("captured");
                let model = &*self.model;
                h.push_rows(Single(state, &fed), |_, r| features.row(fed_rows[r]), model, d.simd)?;
                fed.clear();
                fed_rows.clear();
            }
            // Accepted drafts plus the next token stay within the budget
            // and the cache.
            let rem_budget = d.generation.max_new_tokens - d.generation.len() - 1;
            let rem_cache = d.session.remaining_capacity().saturating_sub(1);
            let limit = max_draft.min(rem_budget).min(rem_cache);
            let transcript_limit = max_verify_draft.min(rem_budget).min(rem_cache);
            let tree_nodes = max_draft.min(rem_cache);
            let tree_depth = rem_budget.min(tree_nodes);
            // Drafting time counts toward the step (the policy weighs it);
            // the thread tuner measures the target step alone.
            let step_started = Instant::now();
            draft.clear();
            tree.clear();
            let mut from_transcript = false;
            if max_draft > 0
                && let Some(td) = transcript.as_mut()
            {
                td.propose(&d.generation.tokens, transcript_limit, &mut draft);
                from_transcript = !draft.is_empty();
            }
            if !from_transcript && let Some(ctrl) = controller.as_ref() {
                let arm = ctrl.current_arm();
                if arm.enabled {
                    if let Some(arm_min_match) = arm.ngram_min_match {
                        ngram.propose_with_min_match(
                            &d.generation.tokens,
                            limit,
                            arm_min_match,
                            history.as_deref(),
                            &mut draft,
                        );
                    }
                    if draft.is_empty()
                        && let (Some(h), Some(state)) = (head, head_state.as_mut())
                    {
                        state.options.confidence = arm.confidence;
                        let model = &*self.model;
                        h.draft_tree(state, tree_nodes, tree_depth, model, &mut tree, d.simd)?;
                    }
                }
            } else if !from_transcript && policy.should_draft() {
                use crate::config::Drafter;
                if drafter != Drafter::Head || head.is_none() {
                    ngram.propose(&d.generation.tokens, limit, history.as_deref(), &mut draft);
                }
                if draft.is_empty()
                    && drafter != Drafter::Ngram
                    && let (Some(h), Some(state)) = (head, head_state.as_mut())
                {
                    let model = &*self.model;
                    h.draft_tree(state, tree_nodes, tree_depth, model, &mut tree, d.simd)?;
                }
            }
            let target_started = Instant::now();
            if draft.is_empty() && tree.drafted() == 0 {
                self.model.embed(&[token], None, d.simd, d.hidden)?;
                let next = self.model.forward_next(
                    d.hidden,
                    &[d.session.next_position],
                    &[[f32::NAN; 2]],
                    d.session,
                    d.trace,
                    "",
                    d.screen,
                    probe,
                )?;
                let target_ms = target_started.elapsed().as_secs_f64() * 1000.0;
                let step_ms = step_started.elapsed().as_secs_f64() * 1000.0;
                let ctrl_ms = ctrl_started.elapsed().as_secs_f64() * 1000.0;
                d.team.record(target_ms, 1);
                stats.0 += 1;
                stats.1 += step_ms;
                if let Some(m) = &mut metrics {
                    m.record(
                        Source::Plain,
                        1,
                        0,
                        1,
                        &Timing {
                            feed: ctrl_ms - step_ms,
                            draft: step_ms - target_ms,
                            target: target_ms,
                            pages: 1,
                            workers: crate::team::threads(),
                        },
                    );
                }
                if let Some(ctrl) = controller.as_mut() {
                    ctrl.observe(1, ctrl_ms, &self.spec_profiles);
                } else {
                    policy.single_step(step_ms);
                }
                last_feature_row = 0;
                let (next_token, margin) = select_with_margin(&next, 0, c.vocab_size, probe)?;
                done = d.generation.push_with_margin(next_token, margin, d.stops);
                d.trace.decode_step(1, step_ms, d.session.cache_bytes());
                continue;
            }
            if tree.drafted() > 0 {
                let rows = tree.len;
                tree.tokens[0] = token;
                let base_pos = d.session.next_position;
                let base_len = d.session.len;
                positions.clear();
                positions.extend((0..rows).map(|r| base_pos + tree.depth[r] as usize));
                self.model.embed(&tree.tokens[..rows], None, d.simd, d.hidden)?;
                let probe_mask = if probe { (1_u16 << rows) - 1 } else { 0 };
                let next = self.model.verify_next(
                    d.hidden,
                    &positions,
                    Some(&tree.mask[..rows]),
                    d.session,
                    d.screen,
                    probe_mask,
                    d.trace,
                )?;
                let mut predicted = [0_u32; crate::head_screen::MAX_ROWS];
                let mut predicted_margins = [None; crate::head_screen::MAX_ROWS];
                for r in 0..rows {
                    (predicted[r], predicted_margins[r]) = select_with_margin(&next, r, c.vocab_size, probe)?;
                }
                let mut keep = [0_usize; crate::draft_head::MAX_TREE];
                let mut keep_len = 1_usize;
                let mut accepted_tokens = [0_u32; crate::draft_head::MAX_TREE];
                let mut accepted_margins = [None; crate::draft_head::MAX_TREE];
                let mut accepted = 0_usize;
                let mut cur = 0_usize;
                while let Some(child) =
                    (cur + 1..rows).find(|&r| tree.parent[r] as usize == cur && tree.tokens[r] == predicted[cur])
                {
                    keep[keep_len] = child;
                    keep_len += 1;
                    accepted_tokens[accepted] = predicted[cur];
                    accepted_margins[accepted] = predicted_margins[cur];
                    accepted += 1;
                    cur = child;
                }
                if head_state.is_some() {
                    fed.extend_from_slice(&accepted_tokens[..accepted]);
                    fed_rows.extend_from_slice(&keep[..accepted]);
                    last_feature_row = cur;
                }
                d.session.compact(base_len, base_pos, &keep[..keep_len])?;
                let drafted = tree.drafted();
                let target_ms = target_started.elapsed().as_secs_f64() * 1000.0;
                let step_ms = step_started.elapsed().as_secs_f64() * 1000.0;
                let ctrl_ms = ctrl_started.elapsed().as_secs_f64() * 1000.0;
                d.team.record_verify(target_ms, rows);
                stats.2 += 1;
                stats.3 += step_ms;
                stats.4 += drafted;
                stats.5 += accepted;
                let (committed, stopped) = d.generation.push_verified(
                    &accepted_tokens[..accepted],
                    &accepted_margins[..accepted],
                    (predicted[cur], predicted_margins[cur]),
                    d.stops,
                );
                done = stopped;
                if let Some(m) = &mut metrics {
                    m.record(
                        Source::Head,
                        rows,
                        accepted,
                        committed,
                        &Timing {
                            feed: ctrl_ms - step_ms,
                            draft: step_ms - target_ms,
                            target: target_ms,
                            pages: 1,
                            workers: crate::team::threads(),
                        },
                    );
                }
                if let Some(ctrl) = controller.as_mut() {
                    ctrl.observe(committed, ctrl_ms, &self.spec_profiles);
                } else {
                    policy.verify_step(step_ms, drafted, accepted);
                }
                d.trace.decode_step(rows, step_ms, d.session.cache_bytes());
                continue;
            }
            inputs.clear();
            inputs.push(token);
            inputs.extend_from_slice(&draft);
            let rows = inputs.len();
            positions.clear();
            positions.extend((0..rows).map(|r| d.session.next_position + r));
            let kept = d.session.len;
            self.model.embed(&inputs, None, d.simd, d.hidden)?;
            let probe_mask = if probe { (1_u16 << rows) - 1 } else { 0 };
            let next = self
                .model
                .verify_next(d.hidden, &positions, None, d.session, d.screen, probe_mask, d.trace)?;
            // predicted[r]: the greedy token after inputs[..=r].
            let mut predicted = [0_u32; crate::head_screen::MAX_ROWS];
            let mut predicted_margins = [None; crate::head_screen::MAX_ROWS];
            for r in 0..rows {
                (predicted[r], predicted_margins[r]) = select_with_margin(&next, r, c.vocab_size, probe)?;
            }
            let accepted = draft
                .iter()
                .zip(&predicted)
                .take_while(|(drafted, p)| drafted == p)
                .count();
            // Accepted drafts are verified positions for the head (row r's
            // output is draft[r]); they are fed with the next token.
            if head_state.is_some() {
                fed.extend_from_slice(&draft[..accepted]);
                fed_rows.extend(0..accepted);
                last_feature_row = accepted;
            }
            d.session.truncate(kept + 1 + accepted)?;
            let target_ms = target_started.elapsed().as_secs_f64() * 1000.0;
            let step_ms = step_started.elapsed().as_secs_f64() * 1000.0;
            let ctrl_ms = ctrl_started.elapsed().as_secs_f64() * 1000.0;
            d.team.record_verify(target_ms, rows);
            stats.2 += 1;
            stats.3 += step_ms;
            stats.4 += draft.len();
            stats.5 += accepted;
            let (committed, stopped) = d.generation.push_verified(
                &draft[..accepted],
                &predicted_margins[..accepted],
                (predicted[accepted], predicted_margins[accepted]),
                d.stops,
            );
            done = stopped;
            if let Some(m) = &mut metrics {
                m.record(
                    if from_transcript {
                        Source::Transcript
                    } else {
                        Source::Ngram
                    },
                    rows,
                    accepted,
                    committed,
                    &Timing {
                        feed: ctrl_ms - step_ms,
                        draft: step_ms - target_ms,
                        target: target_ms,
                        pages: 1,
                        workers: crate::team::threads(),
                    },
                );
            }
            if from_transcript {
                if let Some(td) = transcript.as_mut() {
                    td.observe(draft.len(), accepted, committed, ctrl_ms);
                }
            } else if let Some(ctrl) = controller.as_mut() {
                ctrl.observe(committed, ctrl_ms, &self.spec_profiles);
            } else {
                policy.verify_step(step_ms, draft.len(), accepted);
            }
            d.trace.decode_step(rows, step_ms, d.session.cache_bytes());
        }
        if self.config.tuning.phases {
            crate::note!("{}", speculation_line(d.generation.len(), stats));
        }
        Ok(())
    }
}

/// The telemetry line a page prints under `--tune phases=1`: its tokens, then
/// the single steps and the verify steps with their mean milliseconds, and
/// the drafted and accepted tokens. `stats` is the count and total
/// milliseconds of the single steps, the same for the verify steps, then the
/// drafted and accepted tokens. `research/draft-head/cpu_ab.py` parses this
/// format.
fn speculation_line(tokens: usize, stats: (usize, f64, usize, f64, usize, usize)) -> String {
    let (singles, single_ms, verifies, verify_ms, drafted, accepted) = stats;
    format!(
        "speculation: {tokens} tokens; {singles} single steps ({:.2} ms), {verifies} verify steps ({:.2} ms), \
         drafted {drafted}, accepted {accepted} ({:.0}%)",
        single_ms / singles.max(1) as f64,
        verify_ms / verifies.max(1) as f64,
        100.0 * accepted as f64 / drafted.max(1) as f64,
    )
}

#[cfg(test)]
mod tests {
    use super::speculation_line;

    /// `research/draft-head/cpu_ab.py` reads this line with a regular
    /// expression (`SPEC`) over the stderr of a run, so its words and
    /// numbers are pinned here: changing them breaks that script.
    #[test]
    fn the_speculation_line_is_the_one_cpu_ab_parses() {
        assert_eq!(
            speculation_line(1295, (40, 1000.0, 25, 1250.0, 100, 75)),
            "speculation: 1295 tokens; 40 single steps (25.00 ms), 25 verify steps (50.00 ms), \
             drafted 100, accepted 75 (75%)"
        );
        // No step of a kind and no draft: the means and the rate are zero.
        assert_eq!(
            speculation_line(1, (0, 0.0, 0, 0.0, 0, 0)),
            "speculation: 1 tokens; 0 single steps (0.00 ms), 0 verify steps (0.00 ms), drafted 0, accepted 0 (0%)"
        );
    }
}

//! Lossless speculative draft reuse from a prior escalation rung's transcript.
//!
//! When `--escalate` rereads a page on a stronger model (`w4 -> fast`,
//! `w4 -> near-exact`, or `fast -> near-exact`), the prior rung usually agrees
//! with the stronger model across most of the prefix outside any looping or
//! truncated tail. [`TranscriptDrafter`] tracks a monotonic alignment cursor
//! over that prior token stream and proposes continuation slices for standard
//! greedy target verification, returning empty whenever alignment is lost so
//! decoding falls back cleanly to the regular n-gram or head drafter.

/// Longest trailing repeated cycle stripped when the prior rung stopped on
/// `FinishReason::Repetition`.
const MAX_TRIM_PERIOD: usize = crate::repetition::MAX_PERIOD;
/// Forward suffix-search radius (in tokens past `cursor`) tried first for
/// 3-token and 2-token resynchronization after a divergence.
const NEAR_WINDOW: usize = 64;
/// Wider forward suffix-search radius used for 3-token resynchronization when
/// the prior rung inserted a longer span before rejoining the page text.
const WIDE_WINDOW: usize = 256;
/// Maximum number of already-aligned tokens immediately before `cursor` that a
/// resynchronizing suffix may overlap while still strictly advancing `cursor`.
const BACK_TOLERANCE: usize = 2;

/// Strip trailing repeats of the shortest period `1..=MAX_TRIM_PERIOD` that
/// appears at least twice at the end of `tokens`, keeping the clean prefix and
/// one full copy of the cycle.
fn trim_repetition_tail(tokens: &[u32]) -> &[u32] {
    let len = tokens.len();
    let max_period = MAX_TRIM_PERIOD.min(len / 2);
    for period in 1..=max_period {
        if tokens[len - 2 * period..len - period] == tokens[len - period..len] {
            let mut start = len - 2 * period;
            while start > 0 && tokens[start - 1] == tokens[start - 1 + period] {
                start -= 1;
            }
            return &tokens[..start + period];
        }
    }
    tokens
}

/// Cursor-aligned drafter reading continuations from a prior rung's output tokens.
pub(crate) struct TranscriptDrafter {
    /// Prior attempt's retained output tokens (after optional loop-tail trimming).
    prior: Vec<u32>,
    /// Next continuation position in `prior` following the aligned prefix.
    cursor: usize,
    /// Target `committed.len()` observed at the last alignment update.
    last_committed_len: usize,
    /// Whether `cursor` is currently locked onto `committed[..last_committed_len]`.
    synced: bool,
    /// Current proposal ceiling, independent of the caller's hard budget.
    depth: usize,
    /// Consecutive expensive or poorly aligned verifications.
    misses: u8,
    /// Two good steps let a conservative ceiling recover.
    hits: u8,
    /// Recent inclusive milliseconds per emitted token on this page.
    cost: Option<f64>,
}

impl TranscriptDrafter {
    /// Build a drafter over `token_ids`. Set `trim_repetition` when the prior
    /// attempt stopped on `FinishReason::Repetition` so drafting does not race
    /// deep into the trimmed loop tail.
    pub(crate) fn new(token_ids: &[u32], trim_repetition: bool) -> Self {
        let kept = if trim_repetition {
            trim_repetition_tail(token_ids)
        } else {
            token_ids
        };
        Self {
            prior: kept.to_vec(),
            cursor: 0,
            last_committed_len: 0,
            synced: false,
            depth: usize::MAX,
            misses: 0,
            hits: 0,
            cost: None,
        }
    }

    /// Update the next proposal length from useful tokens and measured cost.
    /// A batch passes the same per-page share of joint time to each participant.
    pub(crate) fn observe(&mut self, drafted: usize, accepted: usize, committed: usize, ms: f64) {
        if drafted == 0 || committed == 0 || !ms.is_finite() || ms <= 0.0 || !crate::optimizations::options().transcript
        {
            return;
        }
        let cost = ms / committed as f64;
        let recent = self.cost.unwrap_or(cost);
        self.cost = Some(recent + 0.25 * (cost - recent));
        if accepted * 2 < drafted || (accepted < drafted && cost > recent * 1.25) {
            self.hits = 0;
            self.misses += 1;
            if self.misses >= 2 {
                self.depth = drafted.div_ceil(2).max(1);
                self.misses = 0;
            }
        } else {
            self.misses = 0;
            if accepted == drafted {
                self.hits += 1;
                if self.hits >= 2 {
                    self.depth = self.depth.saturating_mul(2);
                    self.hits = 0;
                }
            } else {
                self.hits = 0;
            }
        }
    }

    /// Whether the retained prior transcript has no tokens.
    pub(crate) fn is_empty(&self) -> bool {
        self.prior.is_empty()
    }

    /// Earliest end index in `min_end.max(suffix.len())..=max_end` strictly
    /// before `self.prior.len()` (leaving at least one continuation token)
    /// whose preceding slice matches `suffix`.
    fn find_suffix(&self, suffix: &[u32], min_end: usize, max_end: usize) -> Option<usize> {
        let n = suffix.len();
        let lo = min_end.max(n);
        let hi = max_end.min(self.prior.len().saturating_sub(1));
        if lo > hi {
            return None;
        }
        (lo..=hi).find(|&end| &self.prior[end - n..end] == suffix)
    }

    /// Record alignment ending at `next_cursor` and append up to `limit`
    /// continuation tokens to `out`.
    fn emit(&mut self, committed_len: usize, next_cursor: usize, limit: usize, out: &mut Vec<u32>) {
        debug_assert!(committed_len >= 1 && next_cursor >= 1);
        self.cursor = next_cursor;
        self.last_committed_len = committed_len;
        self.synced = true;
        let end = next_cursor.saturating_add(limit.min(self.depth)).min(self.prior.len());
        out.extend_from_slice(&self.prior[next_cursor..end]);
    }

    /// Write up to `limit` continuation tokens predicted to follow `committed`
    /// (all target tokens emitted so far, including the current step's root
    /// token) into `out`. Clears `out` first and leaves it empty when no
    /// alignment match is available.
    pub(crate) fn propose(&mut self, committed: &[u32], limit: usize, out: &mut Vec<u32>) {
        out.clear();
        if committed.is_empty() || limit == 0 || self.prior.len() <= 1 {
            return;
        }
        let clen = committed.len();
        if clen == 1 {
            if self.cursor <= 1 && self.prior[0] == committed[0] {
                self.emit(1, 1, limit, out);
            } else {
                self.last_committed_len = 1;
                self.synced = false;
            }
            return;
        }
        if self.synced && clen >= self.last_committed_len {
            let anchor_ok = self.cursor >= 1
                && self.prior.get(self.cursor - 1) == committed.get(self.last_committed_len - 1)
                && (self.last_committed_len < 2
                    || (self.cursor >= 2
                        && self.prior.get(self.cursor - 2) == committed.get(self.last_committed_len - 2)));
            if anchor_ok {
                let added = &committed[self.last_committed_len..];
                let matched = self.prior[self.cursor..]
                    .iter()
                    .zip(added)
                    .take_while(|(a, b)| a == b)
                    .count();
                let next_cursor = self.cursor + matched;
                if matched == added.len() {
                    self.emit(clen, next_cursor, limit, out);
                    return;
                }
                self.cursor = next_cursor;
            }
            self.synced = false;
        } else {
            self.synced = false;
        }
        let min_start = self.cursor.saturating_sub(BACK_TOLERANCE);
        let min_end_for = |n: usize| min_start.saturating_add(n).max(self.cursor + 1);
        let near_hi = self.cursor.saturating_add(NEAR_WINDOW);
        let wide_hi = self.cursor.saturating_add(WIDE_WINDOW);
        let matched_end = (clen >= 3)
            .then(|| self.find_suffix(&committed[clen - 3..], min_end_for(3), near_hi))
            .flatten()
            .or_else(|| self.find_suffix(&committed[clen - 2..], min_end_for(2), near_hi))
            .or_else(|| {
                (clen >= 3)
                    .then(|| {
                        self.find_suffix(
                            &committed[clen - 3..],
                            near_hi.saturating_add(1).max(min_end_for(3)),
                            wide_hi,
                        )
                    })
                    .flatten()
            });
        if let Some(next_cursor) = matched_end {
            self.emit(clen, next_cursor, limit, out);
        } else {
            self.last_committed_len = clen;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_backs_off_and_recovers_without_exceeding_the_callers_cap() {
        let tokens: Vec<_> = (0..40).collect();
        for cap in [2, 4, 7, 11] {
            let mut td = TranscriptDrafter::new(&tokens, false);
            let mut out = Vec::new();
            td.observe(cap, 0, 1, 10.);
            td.observe(cap, 0, 1, 10.);
            td.propose(&tokens[..1], cap, &mut out);
            assert_eq!(
                out.len(),
                if crate::optimizations::options().transcript {
                    cap.div_ceil(2)
                } else {
                    cap
                }
            );
            for _ in 0..2 {
                td.observe(out.len(), out.len(), out.len() + 1, 5.);
            }
            td.propose(&tokens[..2], cap, &mut out);
            assert_eq!(out.len(), cap);
            td.propose(&tokens[..3], 1, &mut out);
            assert_eq!(out, [3]);
        }
    }

    #[test]
    fn step_zero_match_and_mismatch() {
        let mut drafter = TranscriptDrafter::new(&[10, 20, 30, 40, 50], false);
        let mut out = vec![999];
        drafter.propose(&[], 3, &mut out);
        assert!(out.is_empty());

        drafter.propose(&[10], 0, &mut out);
        assert!(out.is_empty());

        drafter.propose(&[10], 3, &mut out);
        assert_eq!(out, [20, 30, 40]);

        let mut mismatch = TranscriptDrafter::new(&[10, 20, 30, 40], false);
        mismatch.propose(&[99], 3, &mut out);
        assert!(out.is_empty());
        // Recovers once two consecutive tokens match near the start.
        mismatch.propose(&[99, 20], 3, &mut out);
        assert!(out.is_empty());
        mismatch.propose(&[99, 20, 30], 3, &mut out);
        assert_eq!(out, [40]);
    }

    #[test]
    fn multi_token_accepted_advancement_stays_locked_on_repeated_motif() {
        let prior = [1, 2, 3, 2, 3, 2, 3, 8, 9, 10];
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[1], 4, &mut out);
        assert_eq!(out, [2, 3, 2, 3]);
        // All 4 drafted tokens accepted plus matching bonus token `2`.
        drafter.propose(&[1, 2, 3, 2, 3, 2], 4, &mut out);
        assert_eq!(out, [3, 8, 9, 10]);
        // Reaching the transcript end returns empty cleanly.
        drafter.propose(&prior, 4, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn resyncs_after_single_token_substitution() {
        let prior = [10, 11, 12, 13, 14, 15, 16, 17];
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[10], 5, &mut out);
        assert_eq!(out, [11, 12, 13, 14, 15]);
        // Target accepted 11, 12 and emitted 999 in place of 13.
        drafter.propose(&[10, 11, 12, 999], 5, &mut out);
        assert!(out.is_empty());
        drafter.propose(&[10, 11, 12, 999, 14], 5, &mut out);
        assert!(out.is_empty());
        drafter.propose(&[10, 11, 12, 999, 14, 15], 5, &mut out);
        assert_eq!(out, [16, 17]);
    }

    #[test]
    fn resyncs_after_single_token_insertion_in_target() {
        let prior = [10, 11, 12, 13, 14, 15, 16];
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[10], 4, &mut out);
        assert_eq!(out, [11, 12, 13, 14]);
        // Target accepted 11, then inserted 777 before 12.
        drafter.propose(&[10, 11, 777], 4, &mut out);
        assert!(out.is_empty());
        drafter.propose(&[10, 11, 777, 12], 4, &mut out);
        assert!(out.is_empty());
        drafter.propose(&[10, 11, 777, 12, 13], 4, &mut out);
        assert_eq!(out, [14, 15, 16]);
    }

    #[test]
    fn resyncs_after_duplicate_token_using_back_tolerance() {
        let prior = [10, 11, 12, 13, 14, 15];
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[10], 4, &mut out);
        // Target accepted 11, 12, then duplicated 12 before continuing with 13.
        drafter.propose(&[10, 11, 12, 12], 4, &mut out);
        assert!(out.is_empty());
        drafter.propose(&[10, 11, 12, 12, 13], 4, &mut out);
        assert_eq!(out, [14, 15]);
    }

    #[test]
    fn resyncs_after_single_token_deletion_in_target() {
        let prior = [10, 11, 888, 12, 13, 14, 15];
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[10], 4, &mut out);
        assert_eq!(out, [11, 888, 12, 13]);
        // Target accepted 11 and skipped the prior rung's spurious 888.
        drafter.propose(&[10, 11, 12], 4, &mut out);
        assert!(out.is_empty());
        drafter.propose(&[10, 11, 12, 13], 4, &mut out);
        assert_eq!(out, [14, 15]);
    }

    #[test]
    fn wide_forward_resync_requires_three_token_match() {
        let mut prior = vec![1, 2];
        prior.extend(1000..1120);
        prior.extend([50, 51, 52, 53, 54]);
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[1], 3, &mut out);
        assert_eq!(out, [2, 1000, 1001]);
        // Two matching tokens past the near window (64) do not trigger the wide scan.
        drafter.propose(&[1, 2, 50, 51], 3, &mut out);
        assert!(out.is_empty());
        // Three matching tokens within the wide window (256) resynchronize cleanly.
        drafter.propose(&[1, 2, 50, 51, 52], 3, &mut out);
        assert_eq!(out, [53, 54]);
    }

    #[test]
    fn diverged_output_returns_empty() {
        let prior = [1, 2, 3, 4, 5, 6, 7, 8];
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[1], 4, &mut out);
        assert_eq!(out, [2, 3, 4, 5]);
        let mut committed = vec![1, 2];
        for tok in 500..520 {
            committed.push(tok);
            drafter.propose(&committed, 4, &mut out);
            assert!(out.is_empty(), "unexpected draft at token {tok}: {out:?}");
        }
    }

    #[test]
    fn trims_repetition_tail_for_unit_and_multi_token_cycles() {
        let unit = TranscriptDrafter::new(&[1, 2, 3, 9, 9, 9, 9, 9], true);
        assert_eq!(unit.prior, [1, 2, 3, 9]);

        let multi = TranscriptDrafter::new(&[4, 5, 10, 11, 12, 10, 11, 12, 10, 11, 12], true);
        assert_eq!(multi.prior, [4, 5, 10, 11, 12]);

        // Mid-cycle cutoff still unwinds back to the first cycle copy.
        let mid_cycle = TranscriptDrafter::new(&[99, 10, 11, 12, 10, 11, 12, 10, 11], true);
        assert_eq!(mid_cycle.prior, [99, 10, 11, 12]);

        // Flag off leaves repeated tails verbatim.
        let untrimmed = TranscriptDrafter::new(&[1, 2, 9, 9, 9], false);
        assert_eq!(untrimmed.prior, [1, 2, 9, 9, 9]);

        // Shortest period within 1..=128 wins.
        let max_cycle: Vec<u32> = (100..228).collect();
        let mut long_loop = vec![1, 2, 3];
        long_loop.extend_from_slice(&max_cycle);
        long_loop.extend_from_slice(&max_cycle);
        let trimmed_long = TranscriptDrafter::new(&long_loop, true);
        assert_eq!(trimmed_long.prior.len(), 3 + 128);
        assert_eq!(&trimmed_long.prior[3..], max_cycle.as_slice());
    }

    #[test]
    fn preserves_non_looping_tail() {
        let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let drafter = TranscriptDrafter::new(&tokens, true);
        assert_eq!(drafter.prior, tokens);

        let single = TranscriptDrafter::new(&[42], true);
        assert_eq!(single.prior, [42]);

        let empty = TranscriptDrafter::new(&[], true);
        assert!(empty.is_empty());
    }

    #[test]
    fn never_jumps_backwards_into_earlier_identical_region() {
        let prior = [10, 20, 30, 40, 50, 60, 70, 80, 90];
        let mut drafter = TranscriptDrafter::new(&prior, false);
        let mut out = Vec::new();
        drafter.propose(&[10, 20, 30, 40, 50, 60], 2, &mut out);
        assert_eq!(out, [70, 80]);
        let cursor_after = drafter.cursor;
        // Repeating an earlier phrase must not rewind `cursor` to re-propose `40, 50`.
        drafter.propose(&[10, 20, 30, 40, 50, 60, 999, 10, 20, 30], 2, &mut out);
        assert!(out.is_empty());
        assert_eq!(drafter.cursor, cursor_after);
    }
}

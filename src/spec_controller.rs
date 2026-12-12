//! SPIRIT-inspired speed-driven online speculation controller and bounded
//! cross-page profile bank.
//!
//! Instead of gating speculation strictly on acceptance rate (which ignores
//! varying draft-head and verification step costs), [`SpecController`] scores a
//! compact curated table of [`SpecArm`] configurations directly by realized
//! committed throughput (`committed_tokens / step_ms`) over short sliding
//! windows. Winning arms are cached per coarse [`ProfileKey`] inside a
//! thread-safe LRU [`ProfileBank`] owned by [`crate::Runner`], verified with a
//! brief probe window on reuse, and re-explored on sustained throughput drops.
use std::sync::Mutex;

use crate::{config::Drafter, draft_head::EXTRA_CHUNK_CONFIDENCE};

/// Window length (decode steps) for probing, exploring enabled arms, and
/// monitoring locked throughput during exploitation.
pub(crate) const WINDOW_STEPS: usize = 8;
/// Shorter exploration window length when timing the `Off` (no-draft) arm.
pub(crate) const OFF_WINDOW_STEPS: usize = 4;
/// Steps spent locked on `Off` before running a single-window probe on the
/// best previously observed enabled arm.
pub(crate) const OFF_PROBE_EVERY: usize = 24;
/// Maximum number of coarse context profiles retained in [`ProfileBank`].
const PROFILE_BANK_CAP: usize = 64;
/// Minimum fraction of stored throughput required for a recalled arm's probe
/// window to lock directly into exploitation.
const PROBE_ACCEPT_RATIO: f64 = 0.88;
/// Fraction of locked throughput below which an exploitation window counts
/// toward workload-shift detection.
const SHIFT_DROP_RATIO: f64 = 0.82;
/// Consecutive low exploitation windows required to trigger re-exploration.
const SHIFT_CONSECUTIVE_WINDOWS: u8 = 2;
/// EWMA blend weight applied to `ProfileBank` throughput after a confirming
/// probe window.
const BANK_EWMA_ALPHA: f64 = 0.25;
/// Floor applied to strictly positive durations (1 ns in ms) so tiny timer
/// ticks cannot divide into overflow.
const MIN_STEP_MS: f64 = 1e-6;
/// Minimum average committed tokens per single-page step across enabled arms
/// above which exploring the `Off` arm cannot improve CPU throughput.
const SINGLE_OFF_SKIP_TOK_PER_STEP: f64 = 2.0;
/// Batch-size multiplier for the `Off`-skip committed-tokens/step threshold
/// (`1.5 * active_batch_size` vs `1.0 * active_batch_size` for `Off`).
const BATCH_OFF_SKIP_FACTOR: f64 = 1.5;
/// Upper bound on candidate arms in any curated arm table.
const MAX_ARMS: usize = 5;

/// Coarse hashable context key indexing [`ProfileBank`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProfileKey {
    /// Bucketed prompt + image input length (`0`: `<1024`, `1`: `1024..2500`,
    /// `2`: `2500..4500`, `3`: `>=4500`).
    pub(crate) input_tokens_bucket: u8,
    /// Number of concurrently decoding pages (`1` for single-page decode).
    pub(crate) active_batch_size: u8,
    /// Whether another page's prefill may overlap decode steps on a side pool.
    pub(crate) prefill_overlapping: bool,
    /// Whether an EAGLE-3 [`crate::draft_head::DraftHead`] is active.
    pub(crate) has_draft_head: bool,
    /// Compact discriminant of [`Drafter`].
    pub(crate) drafter_mode: u8,
}

impl ProfileKey {
    /// Construct a coarse profile key from raw runtime context fields.
    pub(crate) fn new(
        input_tokens: usize,
        active_batch_size: usize,
        prefill_overlapping: bool,
        has_draft_head: bool,
        drafter: Drafter,
    ) -> Self {
        Self {
            input_tokens_bucket: input_tokens_bucket(input_tokens),
            active_batch_size: active_batch_size.min(u8::MAX as usize) as u8,
            prefill_overlapping,
            has_draft_head,
            drafter_mode: drafter_mode(drafter),
        }
    }
}

/// Map `input_tokens` into four coarse KV-scan buckets.
pub(crate) fn input_tokens_bucket(input_tokens: usize) -> u8 {
    match input_tokens {
        ..1024 => 0,
        1024..2500 => 1,
        2500..4500 => 2,
        _ => 3,
    }
}

/// Encode [`Drafter`] as a compact `u8` key component.
pub(crate) fn drafter_mode(drafter: Drafter) -> u8 {
    match drafter {
        Drafter::Ngram => 0,
        Drafter::Head => 1,
        Drafter::Both => 2,
    }
}

/// Candidate speculation configuration chosen by [`SpecController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SpecArm {
    /// Whether drafting is attempted on this step.
    pub(crate) enabled: bool,
    /// Draft-head confidence threshold copied into `DraftState::options`.
    pub(crate) confidence: f32,
    /// Path-probability gate for global batch rows `9..=12`.
    pub(crate) extra_chunk_confidence: f32,
    /// Minimum n-gram match length tried before falling back to the draft head,
    /// or `None` to skip n-gram drafting and go straight to the draft head.
    pub(crate) ngram_min_match: Option<usize>,
}

impl SpecArm {
    /// Bitwise equality across every arm parameter (safe against `NaN` thresholds).
    fn same_as(self, other: Self) -> bool {
        self.enabled == other.enabled
            && self.confidence.to_bits() == other.confidence.to_bits()
            && self.extra_chunk_confidence.to_bits() == other.extra_chunk_confidence.to_bits()
            && self.ngram_min_match == other.ngram_min_match
    }
}

/// Saved winner for one [`ProfileKey`].
#[derive(Clone, Copy, Debug)]
struct BankEntry {
    /// Winning index into the curated candidate table.
    arm_idx: usize,
    /// Snapshot of the winning arm parameters for table-shape validation.
    arm: SpecArm,
    /// Realized committed throughput (`tokens / s`) recorded for this winner.
    tps: f64,
    /// Best-scoring enabled arm index (used to probe recovery when `arm` is `Off`).
    best_enabled_idx: usize,
}

/// Thread-safe bounded LRU cache storing proven [`SpecArm`] selections across
/// pages on the same [`crate::Runner`].
pub(crate) struct ProfileBank {
    /// Entries ordered from least-recently used (front) to most-recently used (back).
    entries: Mutex<Vec<(ProfileKey, BankEntry)>>,
}

impl Default for ProfileBank {
    /// Reserve every slot before any decode step can publish a profile.
    fn default() -> Self {
        Self {
            entries: Mutex::new(Vec::with_capacity(PROFILE_BANK_CAP)),
        }
    }
}

impl ProfileBank {
    /// Fetch `key`'s saved winner and promote it to most-recently used.
    fn get(&self, key: &ProfileKey) -> Option<BankEntry> {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let pos = entries.iter().position(|(k, _)| k == key)?;
        let item = entries.remove(pos);
        let entry = item.1;
        entries.push(item);
        Some(entry)
    }

    /// Insert or refresh `key`'s winner, evicting the oldest entry past [`PROFILE_BANK_CAP`].
    fn put(&self, key: ProfileKey, entry: BankEntry) {
        if !entry.tps.is_finite() || entry.tps <= 0.0 {
            return;
        }
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = entries.iter().position(|(k, _)| k == &key) {
            entries.remove(pos);
        } else if entries.len() >= PROFILE_BANK_CAP {
            entries.remove(0);
        }
        entries.push((key, entry));
    }

    /// Number of cached profiles (for capacity unit tests).
    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Active state-machine phase of [`SpecController`].
#[derive(Clone, Copy, Debug)]
enum Phase {
    /// Checking a recalled arm from [`ProfileBank`] for one full window.
    Probing {
        /// Recalled candidate arm index being verified.
        arm_idx: usize,
        /// Baseline throughput (`tokens / s`) against which the probe is compared.
        stored_tps: f64,
        /// Best enabled arm index carried from the recalled entry.
        best_enabled_idx: usize,
    },
    /// Measuring unvisited candidate arms in `0..arm_count`.
    Exploring {
        /// Candidate arm index currently under evaluation.
        arm_idx: usize,
    },
    /// Exploiting the winning arm while monitoring non-overlapping windows for shifts.
    Exploiting {
        /// Locked winning candidate arm index.
        arm_idx: usize,
        /// Reference throughput (`tokens / s`) used for shift detection.
        locked_tps: f64,
        /// Count of consecutive monitoring windows below [`SHIFT_DROP_RATIO`].
        low_windows: u8,
        /// Highest-throughput enabled arm index observed for periodic `Off` recovery probes.
        best_enabled_idx: usize,
        /// Steps since the last comparison with the other policy.
        steps_since_probe: usize,
    },
    /// Briefly measure plain decoding even if acceptance was high at startup.
    CheckingPlain {
        /// Enabled arm to restore when it still wins.
        enabled_idx: usize,
        /// Most recent enabled throughput for this exact batch shape.
        recent_tps: f64,
    },
    /// Running a single-window probe on `probe_arm_idx` while `Off` is locked.
    ProbingFromOff {
        /// Index of the currently locked `Off` arm.
        off_idx: usize,
        /// Reference `Off` throughput (`tokens / s`) that `probe_arm_idx` must match or beat.
        locked_off_tps: f64,
        /// Enabled arm index being tested for recovery.
        probe_arm_idx: usize,
    },
}

/// Scale only automatically chosen thresholds. Identical arms deduplicate.
fn scaled_conf(base_conf: f32, auto: bool, factor: f32, lo: f32) -> f32 {
    if !auto || !base_conf.is_finite() || base_conf >= 1.0 {
        base_conf
    } else {
        (base_conf * factor).clamp(lo, 0.85)
    }
}

/// Push `arm` into the fixed-capacity candidate table unless an identical arm
/// is already present.
fn push_unique(arms: &mut [SpecArm; MAX_ARMS], count: &mut usize, arm: SpecArm) {
    if !arms[..*count].iter().any(|existing| existing.same_as(arm)) {
        arms[*count] = arm;
        *count += 1;
    }
}

/// Online throughput-driven controller picking among a compact set of
/// [`SpecArm`] candidates for one single-page decode or batched engine run.
pub(crate) struct SpecController {
    /// Active coarse workload context key.
    key: ProfileKey,
    /// Fixed-capacity candidate arm table (`0..arm_count` populated).
    arms: [SpecArm; MAX_ARMS],
    /// Number of valid arms in `arms`.
    arm_count: usize,
    /// Measured throughput (`tokens / s`) per arm during the current exploration pass.
    arm_tps: [f64; MAX_ARMS],
    /// Highest average committed tokens/step observed across enabled arms in this pass.
    max_enabled_tok_per_step: f64,
    /// Current controller state-machine phase.
    phase: Phase,
    /// Steps accumulated in the active measurement window.
    window_steps: usize,
    /// Committed tokens accumulated in the active measurement window.
    window_tokens: usize,
    /// Inclusive draft + verify milliseconds accumulated in the active window.
    window_ms: f64,
}

impl SpecController {
    /// Build a controller with the curated single-page candidate table for a
    /// session backed by [`crate::draft_head::DraftHead`].
    pub(crate) fn single_page(
        key: ProfileKey,
        drafter: Drafter,
        base_conf: f32,
        auto_confidence: bool,
        min_match: usize,
        bank: &ProfileBank,
    ) -> Self {
        debug_assert_ne!(drafter, Drafter::Ngram, "SpecController requires DraftHead");
        let placeholder = SpecArm {
            enabled: false,
            confidence: base_conf,
            extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
            ngram_min_match: None,
        };
        let mut arms = [placeholder; MAX_ARMS];
        let mut count = 0;
        match drafter {
            Drafter::Both => {
                let strict_match = min_match.max(4);
                push_unique(
                    &mut arms,
                    &mut count,
                    SpecArm {
                        enabled: true,
                        confidence: base_conf,
                        extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
                        ngram_min_match: Some(strict_match),
                    },
                );
                push_unique(
                    &mut arms,
                    &mut count,
                    SpecArm {
                        enabled: true,
                        confidence: base_conf,
                        extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
                        ngram_min_match: None,
                    },
                );
                push_unique(
                    &mut arms,
                    &mut count,
                    SpecArm {
                        enabled: true,
                        confidence: scaled_conf(base_conf, auto_confidence, 0.60, 0.15),
                        extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
                        ngram_min_match: Some(strict_match),
                    },
                );
                if min_match < 4 {
                    push_unique(
                        &mut arms,
                        &mut count,
                        SpecArm {
                            enabled: true,
                            confidence: base_conf,
                            extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
                            ngram_min_match: Some(min_match.max(1)),
                        },
                    );
                }
            }
            Drafter::Head | Drafter::Ngram => {
                push_unique(
                    &mut arms,
                    &mut count,
                    SpecArm {
                        enabled: true,
                        confidence: base_conf,
                        extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
                        ngram_min_match: None,
                    },
                );
                push_unique(
                    &mut arms,
                    &mut count,
                    SpecArm {
                        enabled: true,
                        confidence: scaled_conf(base_conf, auto_confidence, 0.60, 0.15),
                        extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
                        ngram_min_match: None,
                    },
                );
                push_unique(
                    &mut arms,
                    &mut count,
                    SpecArm {
                        enabled: true,
                        confidence: scaled_conf(base_conf, auto_confidence, 1.50, 0.20),
                        extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
                        ngram_min_match: None,
                    },
                );
            }
        }
        push_unique(&mut arms, &mut count, placeholder);
        Self::from_arms(key, arms, count, bank)
    }

    /// Build a controller with the curated batched candidate table for joint
    /// decode backed by [`crate::draft_head::DraftHead`].
    pub(crate) fn batched(
        key: ProfileKey,
        drafter: Drafter,
        base_conf: f32,
        auto_confidence: bool,
        min_match: usize,
        bank: &ProfileBank,
    ) -> Self {
        debug_assert_ne!(drafter, Drafter::Ngram, "SpecController requires DraftHead");
        let placeholder = SpecArm {
            enabled: false,
            confidence: base_conf,
            extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
            ngram_min_match: None,
        };
        let mut arms = [placeholder; MAX_ARMS];
        let mut count = 0;
        let ngram_min_match = (drafter == Drafter::Both).then_some(min_match.max(4));
        let keep_fixed = !auto_confidence || !base_conf.is_finite() || base_conf >= 1.0;
        let extra = |value: f32| if keep_fixed { EXTRA_CHUNK_CONFIDENCE } else { value };
        push_unique(
            &mut arms,
            &mut count,
            SpecArm {
                enabled: true,
                confidence: base_conf,
                extra_chunk_confidence: extra(EXTRA_CHUNK_CONFIDENCE),
                ngram_min_match,
            },
        );
        push_unique(
            &mut arms,
            &mut count,
            SpecArm {
                enabled: true,
                confidence: scaled_conf(base_conf, auto_confidence, 0.65, 0.15),
                extra_chunk_confidence: extra(0.50),
                ngram_min_match,
            },
        );
        push_unique(
            &mut arms,
            &mut count,
            SpecArm {
                enabled: true,
                confidence: scaled_conf(base_conf, auto_confidence, 1.45, 0.20),
                extra_chunk_confidence: extra(0.85),
                ngram_min_match,
            },
        );
        if drafter == Drafter::Both && min_match < 4 {
            push_unique(
                &mut arms,
                &mut count,
                SpecArm {
                    enabled: true,
                    confidence: base_conf,
                    extra_chunk_confidence: extra(EXTRA_CHUNK_CONFIDENCE),
                    ngram_min_match: Some(min_match.max(1)),
                },
            );
        }
        push_unique(&mut arms, &mut count, placeholder);
        Self::from_arms(key, arms, count, bank)
    }

    /// Initialize a controller over `arms[..arm_count]` and consult `bank` for `key`.
    fn from_arms(key: ProfileKey, arms: [SpecArm; MAX_ARMS], arm_count: usize, bank: &ProfileBank) -> Self {
        let mut ctrl = Self {
            key,
            arms,
            arm_count,
            arm_tps: [0.0; MAX_ARMS],
            max_enabled_tok_per_step: 0.0,
            phase: Phase::Exploring { arm_idx: 0 },
            window_steps: 0,
            window_tokens: 0,
            window_ms: 0.0,
        };
        ctrl.begin_for_key(bank);
        ctrl
    }

    /// Clear the active window's step, token, and duration accumulators.
    fn reset_window(&mut self) {
        self.window_steps = 0;
        self.window_tokens = 0;
        self.window_ms = 0.0;
    }

    /// Clear both the active window and any partial exploration measurements.
    fn reset_exploration(&mut self) {
        self.reset_window();
        self.arm_tps = [0.0; MAX_ARMS];
        self.max_enabled_tok_per_step = 0.0;
    }

    /// Consume the completed window and return `(tokens_per_sec, tokens_per_step)`.
    fn take_window_metrics(&mut self) -> Option<(f64, f64)> {
        let steps = self.window_steps;
        let tokens = self.window_tokens;
        let ms = self.window_ms;
        self.reset_window();
        if steps == 0 || !ms.is_finite() || ms <= 0.0 {
            return None;
        }
        let tps = (tokens as f64) * 1000.0 / ms.max(MIN_STEP_MS);
        let tok_per_step = (tokens as f64) / (steps as f64);
        tps.is_finite().then_some((tps, tok_per_step))
    }

    /// Minimum committed tokens/step above which exploring `Off` is skipped.
    fn off_skip_floor(&self) -> f64 {
        let batch = usize::from(self.key.active_batch_size).max(1);
        if batch == 1 {
            SINGLE_OFF_SKIP_TOK_PER_STEP
        } else {
            BATCH_OFF_SKIP_FACTOR * (batch as f64)
        }
    }

    /// Next unmeasured arm at or after `from`, skipping `Off` when acceptance is healthy.
    fn next_unmeasured_arm(&self, from: usize) -> Option<usize> {
        let skip_off = self.max_enabled_tok_per_step >= self.off_skip_floor();
        (from..self.arm_count).find(|&idx| self.arm_tps[idx] <= 0.0 && (self.arms[idx].enabled || !skip_off))
    }

    /// Lock onto the highest-throughput arm measured in `arm_tps` and record it in `bank`.
    fn finish_exploration(&mut self, bank: &ProfileBank) {
        let mut best_idx = 0;
        let mut best_tps = -1.0_f64;
        let mut best_enabled_idx = self.first_enabled_idx();
        let mut best_enabled_tps = -1.0_f64;
        for i in 0..self.arm_count {
            let score = self.arm_tps[i];
            if score.is_finite() && score > best_tps {
                best_tps = score;
                best_idx = i;
            }
            if self.arms[i].enabled && score.is_finite() && score > best_enabled_tps {
                best_enabled_tps = score;
                best_enabled_idx = i;
            }
        }
        let locked_tps = best_tps.max(0.0);
        bank.put(
            self.key,
            BankEntry {
                arm_idx: best_idx,
                arm: self.arms[best_idx],
                tps: locked_tps,
                best_enabled_idx,
            },
        );
        self.phase = Phase::Exploiting {
            arm_idx: best_idx,
            locked_tps,
            low_windows: 0,
            best_enabled_idx,
            steps_since_probe: 0,
        };
    }

    /// Index of the first enabled candidate arm (or `0` if none).
    fn first_enabled_idx(&self) -> usize {
        self.arms[..self.arm_count].iter().position(|a| a.enabled).unwrap_or(0)
    }

    /// Enter [`Phase::Probing`] for a validated [`BankEntry`].
    fn enter_bank_entry(&mut self, entry: BankEntry) {
        let best_enabled_idx = if entry.best_enabled_idx < self.arm_count && self.arms[entry.best_enabled_idx].enabled {
            entry.best_enabled_idx
        } else {
            self.first_enabled_idx()
        };
        self.phase = Phase::Probing {
            arm_idx: entry.arm_idx,
            stored_tps: entry.tps,
            best_enabled_idx,
        };
    }

    /// Look up `key` in `bank` and verify that the recalled arm still matches this table.
    fn matching_bank_entry(&self, key: &ProfileKey, bank: &ProfileBank) -> Option<BankEntry> {
        bank.get(key).filter(|entry| {
            entry.arm_idx < self.arm_count
                && self.arms[entry.arm_idx].same_as(entry.arm)
                && entry.tps.is_finite()
                && entry.tps > 0.0
        })
    }

    /// Reset exploration state and either probe a recalled [`ProfileBank`] winner or explore.
    fn begin_for_key(&mut self, bank: &ProfileBank) {
        self.reset_exploration();
        if let Some(entry) = self.matching_bank_entry(&self.key, bank) {
            self.enter_bank_entry(entry);
        } else {
            self.phase = Phase::Exploring { arm_idx: 0 };
        }
    }

    /// Switch the controller to `key` when batch cardinality, prompt bucket, or
    /// prefill overlap changes, consulting `bank` and avoiding destructive
    /// mid-batch exploration resets when prefill finishes or a cohort drains.
    pub(crate) fn set_key(&mut self, key: ProfileKey, bank: &ProfileBank) {
        if key == self.key {
            return;
        }
        let prev_key = self.key;
        self.key = key;
        if let Some(entry) = self.matching_bank_entry(&key, bank) {
            self.reset_exploration();
            self.enter_bank_entry(entry);
            return;
        }
        let same_shape = key.active_batch_size == prev_key.active_batch_size
            && key.drafter_mode == prev_key.drafter_mode
            && key.has_draft_head == prev_key.has_draft_head;
        match self.phase {
            // Keep an in-progress exploration intact when only background prefill
            // finished or the mean input bucket shifted at the same batch size.
            Phase::Exploring { .. } if same_shape => {}
            // Carry a proven locked arm across cohort drain or prefill completion
            // via a 1-window probe scaled by active batch ratio instead of forcing
            // a multi-arm exploration cycle on short batch tails.
            Phase::Exploiting {
                arm_idx,
                locked_tps,
                best_enabled_idx,
                ..
            } if key.drafter_mode == prev_key.drafter_mode
                && key.has_draft_head == prev_key.has_draft_head
                && locked_tps > 0.0 =>
            {
                let scale = f64::from(key.active_batch_size.max(1)) / f64::from(prev_key.active_batch_size.max(1));
                let expected = locked_tps * scale;
                self.reset_exploration();
                if expected.is_finite() && expected > 0.0 {
                    self.phase = Phase::Probing {
                        arm_idx,
                        stored_tps: expected,
                        best_enabled_idx,
                    };
                } else {
                    self.phase = Phase::Exploring { arm_idx: 0 };
                }
            }
            _ => {
                self.reset_exploration();
                self.phase = Phase::Exploring { arm_idx: 0 };
            }
        }
    }

    /// A page may retire a trained head only after an actual plain window won.
    pub(crate) fn plain_won(&self) -> bool {
        matches!(self.phase, Phase::Exploiting { arm_idx, .. } if !self.arms[arm_idx].enabled)
    }

    /// The arm that should govern the next speculative decode step.
    pub(crate) fn current_arm(&self) -> SpecArm {
        let idx = match self.phase {
            Phase::Probing { arm_idx, .. } | Phase::Exploring { arm_idx } | Phase::Exploiting { arm_idx, .. } => {
                arm_idx
            }
            Phase::CheckingPlain { .. } => self.arm_count - 1,
            Phase::ProbingFromOff { probe_arm_idx, .. } => probe_arm_idx,
        };
        self.arms[idx]
    }

    /// Record one completed decode step's committed token count (accepted
    /// drafts plus bonus/base greedy token(s)) and inclusive draft + verify
    /// wall duration in milliseconds. Non-finite or non-positive durations are
    /// ignored so corrupted timings never skew arm selection.
    pub(crate) fn observe(&mut self, committed: usize, step_ms: f64, bank: &ProfileBank) {
        if !step_ms.is_finite() || step_ms <= 0.0 {
            return;
        }
        let next_ms = self.window_ms + step_ms.max(MIN_STEP_MS);
        if !next_ms.is_finite() {
            return;
        }
        self.window_steps += 1;
        self.window_tokens = self.window_tokens.saturating_add(committed);
        self.window_ms = next_ms;

        match self.phase {
            Phase::Probing {
                arm_idx,
                stored_tps,
                best_enabled_idx,
            } => {
                if self.window_steps < WINDOW_STEPS {
                    return;
                }
                let Some((tps, tok_per_step)) = self.take_window_metrics() else {
                    return;
                };
                if tps >= PROBE_ACCEPT_RATIO * stored_tps {
                    let updated = stored_tps + BANK_EWMA_ALPHA * (tps - stored_tps);
                    if updated.is_finite() && updated > 0.0 {
                        bank.put(
                            self.key,
                            BankEntry {
                                arm_idx,
                                arm: self.arms[arm_idx],
                                tps: updated,
                                best_enabled_idx,
                            },
                        );
                    }
                    self.phase = Phase::Exploiting {
                        arm_idx,
                        locked_tps: if updated.is_finite() { updated } else { stored_tps },
                        low_windows: 0,
                        best_enabled_idx,
                        steps_since_probe: 0,
                    };
                } else {
                    // Retain the just-measured window for `arm_idx` instead of
                    // re-running it for another `WINDOW_STEPS` steps.
                    self.arm_tps = [0.0; MAX_ARMS];
                    self.max_enabled_tok_per_step = 0.0;
                    if tps > 0.0 {
                        self.arm_tps[arm_idx] = tps;
                        if self.arms[arm_idx].enabled {
                            self.max_enabled_tok_per_step = tok_per_step;
                        }
                    }
                    if let Some(next_idx) = self.next_unmeasured_arm(0) {
                        self.phase = Phase::Exploring { arm_idx: next_idx };
                    } else {
                        self.finish_exploration(bank);
                    }
                }
            }
            Phase::Exploring { arm_idx } => {
                let target = if self.arms[arm_idx].enabled {
                    WINDOW_STEPS
                } else {
                    OFF_WINDOW_STEPS
                };
                if self.window_steps < target {
                    return;
                }
                let Some((tps, tok_per_step)) = self.take_window_metrics() else {
                    return;
                };
                self.arm_tps[arm_idx] = tps;
                if self.arms[arm_idx].enabled {
                    self.max_enabled_tok_per_step = self.max_enabled_tok_per_step.max(tok_per_step);
                }
                if let Some(next_idx) = self.next_unmeasured_arm(arm_idx + 1) {
                    self.phase = Phase::Exploring { arm_idx: next_idx };
                    return;
                }
                self.finish_exploration(bank);
            }
            Phase::Exploiting {
                arm_idx,
                locked_tps,
                low_windows,
                best_enabled_idx,
                mut steps_since_probe,
            } => {
                let is_off = !self.arms[arm_idx].enabled;
                steps_since_probe = steps_since_probe.saturating_add(1);
                let mut next_low = low_windows;
                if self.window_steps >= WINDOW_STEPS {
                    let Some((tps, _)) = self.take_window_metrics() else {
                        return;
                    };
                    if tps < SHIFT_DROP_RATIO * locked_tps {
                        next_low = low_windows.saturating_add(1);
                        if next_low >= SHIFT_CONSECUTIVE_WINDOWS {
                            self.reset_exploration();
                            self.phase = Phase::Exploring { arm_idx: 0 };
                            return;
                        }
                    } else {
                        next_low = 0;
                    }
                    if !is_off
                        && steps_since_probe >= 12 * WINDOW_STEPS
                        && tps > 0.
                        && crate::optimizations::options().plain_probe
                    {
                        self.phase = Phase::CheckingPlain {
                            enabled_idx: arm_idx,
                            recent_tps: tps,
                        };
                        return;
                    }
                }
                if is_off && steps_since_probe >= OFF_PROBE_EVERY && self.arms[best_enabled_idx].enabled {
                    self.reset_window();
                    self.phase = Phase::ProbingFromOff {
                        off_idx: arm_idx,
                        locked_off_tps: locked_tps,
                        probe_arm_idx: best_enabled_idx,
                    };
                } else {
                    self.phase = Phase::Exploiting {
                        arm_idx,
                        locked_tps,
                        low_windows: next_low,
                        best_enabled_idx,
                        steps_since_probe,
                    };
                }
            }
            Phase::CheckingPlain {
                enabled_idx,
                recent_tps,
            } => {
                if self.window_steps < OFF_WINDOW_STEPS {
                    return;
                }
                let Some((plain_tps, _)) = self.take_window_metrics() else {
                    return;
                };
                // A small hysteresis avoids switching for timer noise.
                let (arm_idx, locked_tps) = if plain_tps > recent_tps * 1.05 {
                    (self.arm_count - 1, plain_tps)
                } else {
                    (enabled_idx, recent_tps)
                };
                bank.put(
                    self.key,
                    BankEntry {
                        arm_idx,
                        arm: self.arms[arm_idx],
                        tps: locked_tps,
                        best_enabled_idx: enabled_idx,
                    },
                );
                self.phase = Phase::Exploiting {
                    arm_idx,
                    locked_tps,
                    low_windows: 0,
                    best_enabled_idx: enabled_idx,
                    steps_since_probe: 0,
                };
            }
            Phase::ProbingFromOff {
                off_idx,
                locked_off_tps,
                probe_arm_idx,
            } => {
                if self.window_steps < WINDOW_STEPS {
                    return;
                }
                let Some((tps, tok_per_step)) = self.take_window_metrics() else {
                    return;
                };
                if tps >= locked_off_tps {
                    self.reset_exploration();
                    if tps > 0.0 {
                        self.arm_tps[probe_arm_idx] = tps;
                        if self.arms[probe_arm_idx].enabled {
                            self.max_enabled_tok_per_step = tok_per_step;
                        }
                    }
                    if let Some(next_idx) = self.next_unmeasured_arm(0) {
                        self.phase = Phase::Exploring { arm_idx: next_idx };
                    } else {
                        self.finish_exploration(bank);
                    }
                } else {
                    self.phase = Phase::Exploiting {
                        arm_idx: off_idx,
                        locked_tps: locked_off_tps,
                        low_windows: 0,
                        best_enabled_idx: probe_arm_idx,
                        steps_since_probe: 0,
                    };
                }
            }
        }
    }

    /// Slice of active candidate arms (for table-shape unit tests).
    #[cfg(test)]
    fn arms(&self) -> &[SpecArm] {
        &self.arms[..self.arm_count]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_window(ctrl: &mut SpecController, steps: usize, committed: usize, step_ms: f64, bank: &ProfileBank) {
        for _ in 0..steps {
            ctrl.observe(committed, step_ms, bank);
        }
    }

    fn head_key(input_tokens: usize) -> ProfileKey {
        ProfileKey::new(input_tokens, 1, false, true, Drafter::Head)
    }

    #[test]
    fn expensive_high_acceptance_is_rechecked_against_plain() {
        if !crate::optimizations::options().plain_probe {
            return;
        }
        let bank = ProfileBank::default();
        let mut ctrl = SpecController::single_page(head_key(1200), Drafter::Head, 0.35, false, 2, &bank);
        feed_window(&mut ctrl, 13 * WINDOW_STEPS, 3, 12., &bank);
        assert!(!ctrl.current_arm().enabled);
        assert!(!ctrl.plain_won());
        feed_window(&mut ctrl, OFF_WINDOW_STEPS, 1, 2., &bank);
        assert!(ctrl.plain_won());
        assert!(!bank.get(&head_key(1200)).unwrap().arm.enabled);
    }

    #[test]
    fn picks_highest_realized_throughput_and_skips_off_when_acceptance_is_healthy() {
        let bank = ProfileBank::default();
        let mut ctrl = SpecController::single_page(head_key(1200), Drafter::Head, 0.35, true, 2, &bank);
        let arms = ctrl.arms().to_vec();
        assert_eq!(arms.len(), 4);

        // Arm 0 commits more tokens per step (4) but pays heavy verification latency (40 ms -> 100 tok/s).
        assert_eq!(ctrl.current_arm(), arms[0]);
        feed_window(&mut ctrl, WINDOW_STEPS, 4, 40.0, &bank);
        // Arm 1 commits fewer tokens per step (2) in 10 ms -> 200 tok/s (fastest wall throughput).
        assert_eq!(ctrl.current_arm(), arms[1]);
        feed_window(&mut ctrl, WINDOW_STEPS, 2, 10.0, &bank);
        // Arm 2: 3 tokens in 30 ms -> 100 tok/s. Because enabled arms already exceeded
        // 2.0 committed tokens/step, Off is skipped automatically after Arm 2.
        assert_eq!(ctrl.current_arm(), arms[2]);
        feed_window(&mut ctrl, WINDOW_STEPS, 3, 30.0, &bank);

        assert_eq!(ctrl.current_arm(), arms[1]);
        assert!(matches!(ctrl.phase, Phase::Exploiting { arm_idx: 1, .. }));
        let saved = bank.get(&head_key(1200)).expect("winner saved");
        assert_eq!(saved.arm_idx, 1);
        assert!((saved.tps - 200.0).abs() < 1e-6);
    }

    #[test]
    fn detects_sustained_two_window_drop_and_reexplores() {
        let bank = ProfileBank::default();
        let mut ctrl = SpecController::single_page(head_key(1500), Drafter::Head, 0.35, true, 2, &bank);
        let arms = ctrl.arms().to_vec();

        // Lock onto arm 1 at 200 tok/s (arm 1 commits 2 tok/step -> Off skipped).
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 10.0, &bank); // 100 tok/s
        feed_window(&mut ctrl, WINDOW_STEPS, 2, 10.0, &bank); // 200 tok/s
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 8.0, &bank); // 125 tok/s
        assert_eq!(ctrl.current_arm(), arms[1]);

        // A single low window (150 < 0.82 * 200 = 164) followed by a recovery stays locked.
        feed_window(&mut ctrl, WINDOW_STEPS, 3, 20.0, &bank); // 150 tok/s
        assert!(matches!(
            ctrl.phase,
            Phase::Exploiting {
                arm_idx: 1,
                low_windows: 1,
                ..
            }
        ));
        feed_window(&mut ctrl, WINDOW_STEPS, 2, 10.0, &bank); // 200 tok/s
        assert!(matches!(
            ctrl.phase,
            Phase::Exploiting {
                arm_idx: 1,
                low_windows: 0,
                ..
            }
        ));

        // Two consecutive low windows trigger re-exploration starting at arm 0.
        feed_window(&mut ctrl, WINDOW_STEPS, 3, 20.0, &bank); // 150 tok/s
        feed_window(&mut ctrl, WINDOW_STEPS, 3, 20.0, &bank); // 150 tok/s
        assert!(matches!(ctrl.phase, Phase::Exploring { arm_idx: 0 }));

        // Arm 2 is now the fastest (250 tok/s, 5 tok/step -> Off skipped).
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 10.0, &bank);
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 9.0, &bank);
        feed_window(&mut ctrl, WINDOW_STEPS, 5, 20.0, &bank);
        assert_eq!(ctrl.current_arm(), arms[2]);
        assert!((bank.get(&head_key(1500)).unwrap().tps - 250.0).abs() < 1e-6);
    }

    #[test]
    fn recalls_profile_bank_entry_and_handles_probe_pass_and_fail() {
        let bank = ProfileBank::default();
        let key = head_key(3000);
        let mut first = SpecController::single_page(key, Drafter::Head, 0.35, true, 2, &bank);
        let arms = first.arms().to_vec();

        // Seed arm 2 at 250 tok/s (5 tok/step -> Off skipped).
        feed_window(&mut first, WINDOW_STEPS, 1, 10.0, &bank);
        feed_window(&mut first, WINDOW_STEPS, 1, 10.0, &bank);
        feed_window(&mut first, WINDOW_STEPS, 5, 20.0, &bank);
        assert_eq!(first.current_arm(), arms[2]);

        // Confirming probe (>= 0.88 * 250 = 220 tok/s) locks immediately and EWMA-updates.
        let mut confirming = SpecController::single_page(key, Drafter::Head, 0.35, true, 2, &bank);
        assert!(matches!(confirming.phase, Phase::Probing { arm_idx: 2, .. }));
        assert_eq!(confirming.current_arm(), arms[2]);
        feed_window(&mut confirming, WINDOW_STEPS, 2, 8.5, &bank); // ~235.3 tok/s
        assert!(matches!(confirming.phase, Phase::Exploiting { arm_idx: 2, .. }));
        let probe_tps = 2.0 * 1000.0 / 8.5;
        let expected_ewma = 250.0 + BANK_EWMA_ALPHA * (probe_tps - 250.0);
        assert!((bank.get(&key).unwrap().tps - expected_ewma).abs() < 1e-6);

        // Failing probe (< 0.88 * stored) retains arm 2's just-measured 180 tok/s (2 tok/step)
        // and explores only the remaining unmeasured enabled arms (0 and 1), skipping arm 2 and Off.
        let mut shifted = SpecController::single_page(key, Drafter::Head, 0.35, true, 2, &bank);
        assert!(matches!(shifted.phase, Phase::Probing { arm_idx: 2, .. }));
        feed_window(&mut shifted, WINDOW_STEPS, 2, 100.0 / 9.0, &bank); // 180 tok/s, 2 tok/step
        assert!(matches!(shifted.phase, Phase::Exploring { arm_idx: 0 }));
        feed_window(&mut shifted, WINDOW_STEPS, 4, 10.0, &bank); // arm 0: 400 tok/s
        assert!(matches!(shifted.phase, Phase::Exploring { arm_idx: 1 }));
        feed_window(&mut shifted, WINDOW_STEPS, 1, 10.0, &bank); // arm 1: 100 tok/s -> locks directly!
        assert!(matches!(shifted.phase, Phase::Exploiting { arm_idx: 0, .. }));
        assert_eq!(shifted.current_arm(), arms[0]);
        assert_eq!(bank.get(&key).unwrap().arm_idx, 0);
    }

    #[test]
    fn profile_bank_stays_bounded_at_sixty_four_entries() {
        let bank = ProfileBank::default();
        assert!(bank.entries.lock().unwrap().capacity() >= PROFILE_BANK_CAP);
        let arm = SpecArm {
            enabled: true,
            confidence: 0.35,
            extra_chunk_confidence: EXTRA_CHUNK_CONFIDENCE,
            ngram_min_match: None,
        };
        let make_key = |i: u8| ProfileKey {
            input_tokens_bucket: i % 4,
            active_batch_size: i / 4,
            prefill_overlapping: false,
            has_draft_head: true,
            drafter_mode: 1,
        };
        for i in 0..80_u8 {
            bank.put(
                make_key(i),
                BankEntry {
                    arm_idx: 0,
                    arm,
                    tps: 100.0 + f64::from(i),
                    best_enabled_idx: 0,
                },
            );
            assert!(bank.len() <= PROFILE_BANK_CAP);
        }
        assert_eq!(bank.len(), PROFILE_BANK_CAP);
        assert!(bank.get(&make_key(0)).is_none());
        // Touch oldest retained entry (16) so 17 becomes the next eviction victim.
        assert!(bank.get(&make_key(16)).is_some());
        bank.put(
            make_key(80),
            BankEntry {
                arm_idx: 0,
                arm,
                tps: 180.0,
                best_enabled_idx: 0,
            },
        );
        assert_eq!(bank.len(), PROFILE_BANK_CAP);
        assert!(bank.get(&make_key(16)).is_some());
        assert!(bank.get(&make_key(17)).is_none());
    }

    #[test]
    fn zero_tiny_and_non_finite_durations_never_corrupt_state() {
        let bank = ProfileBank::default();
        let key = head_key(500);
        let mut ctrl = SpecController::single_page(key, Drafter::Head, 0.35, true, 2, &bank);

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            ctrl.observe(3, bad, &bank);
        }
        assert_eq!(ctrl.window_steps, 0);
        assert_eq!(ctrl.window_tokens, 0);
        assert_eq!(ctrl.window_ms, 0.0);

        // Extremely small positive duration is clamped cleanly to finite throughput.
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 1e-18, &bank);
        assert!(ctrl.arm_tps[0].is_finite() && ctrl.arm_tps[0] > 0.0);
        // Overflowing cumulative sum is dropped without poisoning the window.
        ctrl.observe(1, f64::MAX, &bank);
        ctrl.observe(1, f64::MAX, &bank);
        assert!(ctrl.window_ms.is_finite());

        // Non-positive / non-finite bank inserts are ignored.
        let arm = ctrl.arms()[0];
        for bad_tps in [0.0, -10.0, f64::NAN, f64::INFINITY] {
            bank.put(
                key,
                BankEntry {
                    arm_idx: 0,
                    arm,
                    tps: bad_tps,
                    best_enabled_idx: 0,
                },
            );
        }
        assert_eq!(bank.len(), 0);
    }

    #[test]
    fn explicit_thresholds_survive_every_controller_arm() {
        let bank = ProfileBank::default();
        for confidence in [0.0, 0.35, 0.45, 0.90, 0.99, 1.0] {
            for drafter in [Drafter::Head, Drafter::Both] {
                for ctrl in [
                    SpecController::single_page(
                        ProfileKey::new(1200, 1, false, true, drafter),
                        drafter,
                        confidence,
                        false,
                        2,
                        &bank,
                    ),
                    SpecController::batched(
                        ProfileKey::new(1200, 4, false, true, drafter),
                        drafter,
                        confidence,
                        false,
                        2,
                        &bank,
                    ),
                ] {
                    for arm in ctrl.arms() {
                        assert_eq!(arm.confidence, confidence);
                        assert_eq!(arm.extra_chunk_confidence, EXTRA_CHUNK_CONFIDENCE);
                    }
                }
            }
        }
    }

    #[test]
    fn both_mode_anchor_uses_min_match_four_and_retains_raw_arm() {
        let bank = ProfileBank::default();
        let key = ProfileKey::new(2000, 1, false, true, Drafter::Both);
        let ctrl = SpecController::single_page(key, Drafter::Both, 0.35, true, 2, &bank);
        let arms = ctrl.arms();
        assert_eq!(arms.len(), 5);
        assert!(arms[0].enabled);
        assert_eq!(arms[0].confidence, 0.35);
        assert_eq!(arms[0].ngram_min_match, Some(4));
        assert!(arms[1].enabled);
        assert_eq!(arms[1].confidence, 0.35);
        assert_eq!(arms[1].ngram_min_match, None);
        assert!(arms[2].enabled);
        assert!((arms[2].confidence - 0.21).abs() < 1e-6);
        assert_eq!(arms[2].ngram_min_match, Some(4));
        assert!(arms[3].enabled);
        assert_eq!(arms[3].confidence, 0.35);
        assert_eq!(arms[3].ngram_min_match, Some(2));
        assert!(!arms[4].enabled);
        assert_eq!(arms[4].ngram_min_match, None);

        // When user min_match is already >= 4, the duplicate raw arm is omitted.
        let ctrl_four = SpecController::single_page(key, Drafter::Both, 0.35, true, 4, &bank);
        assert_eq!(ctrl_four.arms().len(), 4);

        // Batched Both mode also anchors at min_match >= 4 and retains the raw arm when min_match < 4.
        let bkey = ProfileKey::new(2000, 4, false, true, Drafter::Both);
        let bctrl = SpecController::batched(bkey, Drafter::Both, 0.35, true, 2, &bank);
        let barms = bctrl.arms();
        assert_eq!(barms.len(), 5);
        assert_eq!(barms[0].ngram_min_match, Some(4));
        assert_eq!(barms[1].ngram_min_match, Some(4));
        assert_eq!(barms[2].ngram_min_match, Some(4));
        assert_eq!(barms[3].ngram_min_match, Some(2));
        assert!(!barms[4].enabled);
    }

    #[test]
    fn off_arm_recovers_through_periodic_probe() {
        let bank = ProfileBank::default();
        let key = head_key(4600);
        let mut ctrl = SpecController::single_page(key, Drafter::Head, 0.35, true, 2, &bank);
        let arms = ctrl.arms().to_vec();

        // Enabled arms have low acceptance (1 tok/step < 2.0), so Off is explored and wins at 110 tok/s;
        // arm 1 is best enabled arm at 95 tok/s.
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 12.5, &bank); // 80 tok/s
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 1000.0 / 95.0, &bank); // 95 tok/s
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 1000.0 / 70.0, &bank); // 70 tok/s
        assert!(!ctrl.current_arm().enabled);
        feed_window(&mut ctrl, OFF_WINDOW_STEPS, 1, 1000.0 / 110.0, &bank); // 110 tok/s
        assert!(!ctrl.current_arm().enabled);

        // Stay on Off for OFF_PROBE_EVERY (24) steps before probing arm 1.
        for _ in 0..OFF_PROBE_EVERY {
            assert!(!ctrl.current_arm().enabled);
            ctrl.observe(1, 1000.0 / 110.0, &bank);
        }
        assert_eq!(ctrl.current_arm(), arms[1]);
        assert!(matches!(ctrl.phase, Phase::ProbingFromOff { probe_arm_idx: 1, .. }));

        // Failed probe (90 < 110 tok/s) returns to Off.
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 1000.0 / 90.0, &bank);
        assert!(!ctrl.current_arm().enabled);

        // Next periodic probe succeeds (130 >= 110 tok/s at 2 tok/step): retains arm 1's 130 tok/s
        // score and explores only unmeasured enabled arms (0 and 2), skipping arm 1 and Off.
        feed_window(&mut ctrl, OFF_PROBE_EVERY, 1, 1000.0 / 110.0, &bank);
        assert_eq!(ctrl.current_arm(), arms[1]);
        feed_window(&mut ctrl, WINDOW_STEPS, 2, 2000.0 / 130.0, &bank);
        assert!(matches!(ctrl.phase, Phase::Exploring { arm_idx: 0 }));

        feed_window(&mut ctrl, WINDOW_STEPS, 1, 10.0, &bank); // arm 0: 100 tok/s
        assert!(matches!(ctrl.phase, Phase::Exploring { arm_idx: 2 }));
        feed_window(&mut ctrl, WINDOW_STEPS, 1, 1000.0 / 120.0, &bank); // arm 2: 120 tok/s
        assert_eq!(ctrl.current_arm(), arms[1]);
    }

    #[test]
    fn batch_key_switch_smooths_prefill_overlap_and_cohort_drain_and_preserves_unit_confidence() {
        assert_eq!(input_tokens_bucket(0), 0);
        assert_eq!(input_tokens_bucket(1023), 0);
        assert_eq!(input_tokens_bucket(1024), 1);
        assert_eq!(input_tokens_bucket(2499), 1);
        assert_eq!(input_tokens_bucket(2500), 2);
        assert_eq!(input_tokens_bucket(4499), 2);
        assert_eq!(input_tokens_bucket(4500), 3);

        let bank = ProfileBank::default();
        let k4_overlap = ProfileKey::new(2000, 4, true, true, Drafter::Head);
        let k4_steady = ProfileKey::new(2000, 4, false, true, Drafter::Head);
        let k2 = ProfileKey::new(2000, 2, false, true, Drafter::Head);
        let mut ctrl = SpecController::batched(k4_overlap, Drafter::Head, 0.35, true, 2, &bank);
        let arms = ctrl.arms().to_vec();
        assert_eq!(arms.len(), 4);
        assert_eq!((arms[0].confidence, arms[0].extra_chunk_confidence), (0.35, 0.72));
        assert!((arms[1].confidence - 0.2275).abs() < 1e-6 && arms[1].extra_chunk_confidence == 0.50);
        assert!((arms[2].confidence - 0.5075).abs() < 1e-6 && arms[2].extra_chunk_confidence == 0.85);
        assert!(!arms[3].enabled);

        // Background prefill finishing mid-exploration at the same batch size preserves progress.
        feed_window(&mut ctrl, 3, 5, 20.0, &bank);
        ctrl.set_key(k4_steady, &bank);
        assert_eq!(ctrl.window_steps, 3);
        assert!(matches!(ctrl.phase, Phase::Exploring { arm_idx: 0 }));

        // Changing batch size mid-exploration resets partial window state cleanly.
        ctrl.set_key(k2, &bank);
        assert_eq!(ctrl.window_steps, 0);
        assert!(matches!(ctrl.phase, Phase::Exploring { arm_idx: 0 }));

        // Seed k4_steady with arm 2 winning (8 tok/step >= 1.5 * 4 = 6.0 -> Off skipped).
        ctrl.set_key(k4_steady, &bank);
        feed_window(&mut ctrl, WINDOW_STEPS, 4, 20.0, &bank);
        feed_window(&mut ctrl, WINDOW_STEPS, 4, 20.0, &bank);
        feed_window(&mut ctrl, WINDOW_STEPS, 8, 20.0, &bank);
        assert_eq!(ctrl.current_arm(), arms[2]);

        // Draining from locked k4_steady (400 tok/s) to unseen k2 carries arm 2 into Probing
        // scaled by batch ratio (2/4 -> 200 tok/s) instead of dumping into full exploration.
        ctrl.observe(8, 20.0, &bank);
        ctrl.set_key(k2, &bank);
        assert_eq!(ctrl.window_steps, 0);
        match ctrl.phase {
            Phase::Probing {
                arm_idx, stored_tps, ..
            } => {
                assert_eq!(arm_idx, 2);
                assert!((stored_tps - 200.0).abs() < 1e-6);
            }
            other => panic!("expected scaled Probing on cohort drain, got {other:?}"),
        }

        // Switching back to k4_steady recalls arm 2 from ProfileBank in probing mode.
        ctrl.set_key(k4_steady, &bank);
        assert!(matches!(ctrl.phase, Phase::Probing { arm_idx: 2, .. }));

        // base_conf >= 1.0 keeps confidence unchanged on every arm.
        let fixed = SpecController::single_page(head_key(1200), Drafter::Head, 1.0, true, 2, &bank);
        assert!(fixed.arms().iter().all(|a| a.confidence == 1.0));
        let fixed_batch = SpecController::batched(k4_steady, Drafter::Head, 1.0, true, 2, &bank);
        assert!(fixed_batch.arms().iter().all(|a| a.confidence == 1.0));
    }
}

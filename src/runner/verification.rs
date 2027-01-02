//! Verification diagnostics. Each participating page gets an equal share of
//! joint time so summing all buckets counts every batch step exactly once.

/// Source of the verified continuation. Plain includes rejected proposals
/// that never generated a verification row.
#[derive(Clone, Copy)]
pub(super) enum Source {
    /// No continuation to verify.
    Plain,
    /// Trained draft tree.
    Head,
    /// Matched history suffix.
    Ngram,
    /// Previously decoded escalation or safety-net attempt.
    Transcript,
}

/// Aggregate page steps at a fixed verification width.
#[derive(Default)]
struct Bucket {
    /// Page steps, including plain steps.
    steps: usize,
    /// Sum of active worker counts.
    workers: usize,
    /// Matching children before stop rules.
    matched: usize,
    /// Tokens actually emitted.
    emitted: usize,
    /// Steps that also emitted the target prediction.
    bonuses: usize,
    /// Draft state maintenance time.
    feed: f64,
    /// Proposal and packing time.
    draft: f64,
    /// Target verification time.
    target: f64,
}

/// Only allocated for phase profiling.
#[derive(Default)]
pub(super) struct Metrics {
    /// Source, then number of proposed rows (excludes root).
    buckets: [[Bucket; crate::head_screen::MAX_ROWS]; 4],
}

/// Milliseconds for a joint forward.
pub(super) struct Timing {
    /// Time before the proposal, including pending feeds.
    pub feed: f64,
    /// Elapsed proposal and packing time.
    pub draft: f64,
    /// Target forward.
    pub target: f64,
    /// Number of pages sharing the cost.
    pub pages: usize,
    /// Participants at forward time.
    pub workers: usize,
}

impl Metrics {
    /// Account for one page, including any early stop before the bonus.
    pub(super) fn record(&mut self, source: Source, rows: usize, matched: usize, emitted: usize, timing: &Timing) {
        let bucket = &mut self.buckets[source as usize][rows - 1];
        bucket.steps += 1;
        bucket.workers += timing.workers;
        bucket.matched += matched;
        bucket.emitted += emitted;
        bucket.bonuses += usize::from(rows > 1 && emitted > matched);
        bucket.feed += timing.feed / timing.pages as f64;
        bucket.draft += timing.draft / timing.pages as f64;
        bucket.target += timing.target / timing.pages as f64;
    }
}

impl Drop for Metrics {
    fn drop(&mut self) {
        for (source, buckets) in ["plain", "head", "ngram", "transcript"].into_iter().zip(&self.buckets) {
            for (depth, b) in buckets.iter().enumerate().filter(|(_, b)| b.steps > 0) {
                crate::note!(
                    "verify source={} rows={} steps={} avg_workers={:.2} matched={} bonuses={} emitted={} feed_ms={:.3} draft_ms={:.3} target_ms={:.3} ms_per_token={:.4}",
                    source,
                    depth + 1,
                    b.steps,
                    b.workers as f64 / b.steps as f64,
                    b.matched,
                    b.bonuses,
                    b.emitted,
                    b.feed,
                    b.draft,
                    b.target,
                    (b.feed + b.draft + b.target) / b.emitted.max(1) as f64
                );
            }
        }
    }
}

//! CPU inference for the pinned Falcon-OCR v1.5 architecture.
//!
//! Numerical correctness and performance qualification are tracked separately;
//! consult the reference reports before treating a backend as GPU-equivalent.

/// A diagnostic line at [`diag::Level::Error`] (`format!` arguments): the
/// failure that ends a command. The writers put `error: ` before it, so
/// the text does not.
macro_rules! error {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Error, format_args!($($arg)*))
    };
}

/// A diagnostic line at [`diag::Level::Warning`] (`format!` arguments): the
/// run goes on, but something was lost, shortened, skipped, repaired or
/// degraded. `-q` still shows it. The writers put `warning: ` before it,
/// so the text does not.
macro_rules! warning {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Warning, format_args!($($arg)*))
    };
}
pub(crate) use warning;

/// A diagnostic line at [`diag::Level::Note`] (`format!` arguments):
/// progress, results, hints and what a flag asked for. With no writer
/// installed it goes to stderr, and a closed stderr (a pager that quit)
/// drops it instead of panicking.
macro_rules! note {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Note, format_args!($($arg)*))
    };
}
pub(crate) use note;

/// A diagnostic line at [`diag::Level::Detail`] (`format!` arguments): an
/// unrequested description of what the automatic configuration chose.
/// Without a writer it goes to stderr as [`note!`] does.
macro_rules! detail {
    ($($arg:tt)*) => {
        $crate::diag::emit($crate::diag::Level::Detail, format_args!($($arg)*))
    };
}
pub(crate) use detail;

/// Diagnostic lines on stderr and their levels.
mod diag;

/// Host capabilities, model discovery and execution plans.
pub mod auto;
/// Library helpers for image lists, per-page records and resumable jobs.
pub mod book;
mod buf;
/// The `focr` command line, and the runner flags and doctor report that the
/// evaluation binary shares with it.
pub mod cli;
/// Model identity and validated inference options.
pub mod config;
/// Logical and physical CPU counts for thread planning.
pub mod cpu;
mod draft;
mod draft_head;
mod head_screen;
/// CPU projection, normalization and attention dispatch.
pub mod kernels;
/// Paths in JSON records that need not be valid UTF-8.
mod lossy;
mod median;
/// Checkpoint loading, packed files and forward execution.
pub mod model;
/// Experimental AVX2 weight packing for joint decode projections.
pub mod packed_kernels;
/// Page decoding, resizing, cropping and patch construction.
pub mod preprocess;
/// The published model files and the commands that fetch model files.
mod published;
mod repetition;
/// Image statistics and the opt-in resolution router.
pub mod router;
/// Recognition sessions, generation results and page scheduling.
pub mod runner;
mod simd;
mod spec_controller;
mod team;
/// Process-memory sampling for diagnostics and benchmark reports.
pub mod telemetry;
/// Pinned tokenizer loading, prompt construction and output decoding.
pub mod tokenizer;
/// Optional execution callbacks and named tensor capture.
pub mod trace;
mod transcript_draft;
mod tune;

pub use auto::{HostInfo, Mode, Resolved};
pub use config::{
    Backend, BatchSize, CacheLayout, DecodeThreads, DraftKv, Drafter, ExpMode, GenerationOptions, HeadMode,
    MaxDimension, ModelConfig, PrefillBf16, PrefillProjections, PrefillSoftmax, RunnerConfig, Speculation, Tuning,
    WeightLayout,
};
pub use model::{Model, PACKED_FORMAT, PACKED_FORMAT_W4, WeightsSource};
pub use router::RoutePolicy;
pub use runner::{AdaptivePipeline, FinishReason, OcrResult, Pipeline, Progress, Runner, Timings};
pub use tune::TuneReport;

/// Weight and KV-cache storage profiles and integer codecs.
pub mod quant;

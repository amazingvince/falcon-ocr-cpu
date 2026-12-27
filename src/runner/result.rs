//! What a page run returns: the result record, why it stopped, and its
//! timings.
use serde::{Deserialize, Serialize};

use super::escalate;
use crate::{
    config::{CacheLayout, WeightLayout},
    preprocess::Crop,
    router::Route,
};

/// Why a page stopped generating tokens.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Ended naturally at an end-of-sequence token.
    Eos,
    /// Reached `max_new_tokens` (or context-clamped token budget).
    Length,
    /// Stopped by the repetition stop (`RunnerConfig::repetition_stop`).
    Repetition,
    /// Stopped early at token 64 due to low routed `margin64` confidence.
    LowConfidence,
}
/// Per-page durations in milliseconds for preparation and inference.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Timings {
    /// File decode time; zero for an already decoded RGB buffer.
    pub image_decode_ms: f64,
    /// Image resize, cropping, patch extraction, and prompt setup duration in milliseconds.
    pub preprocessing_ms: f64,
    /// Image-projector linear call only; contained in prefill_ms. Excludes
    /// feature allocation and copying features/token embeddings into the prefix.
    /// None means the historical/backend result did not measure this stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_projection_ms: Option<f64>,
    /// Complete transformer prefill forward, including per-layer cache sealing
    /// and final vocabulary logits; contained in prefill_ms. Excludes embedding,
    /// setup and argmax.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transformer_prefill_ms: Option<f64>,
    /// End-to-end prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Autoregressive decode duration in milliseconds.
    pub decode_ms: f64,
    /// Wall time of a page run on its own, from the start of its
    /// preparation. A page of a fixed cohort (`recognize_files` and
    /// `recognize_batch` with a batch size above 1, traced runs) counts from
    /// the start of its cohort. A page of continuous batching
    /// (`recognize_files_streaming` with a batch size above 1, `run
    /// --batch-size N`) or of the page pipeline (`recognize_files_pipelined`)
    /// reports the sum of its own stages, `time_to_first_token_ms +
    /// decode_ms`, where a batched page's `decode_ms` runs from its first
    /// joint step until its result is taken after its last (pages that end
    /// in the same step are taken in turn, so a page also counts the
    /// safety-net reruns and escalations of those taken before it); the
    /// stages overlap other pages', so these totals add up to more than the
    /// run took.
    pub total_ms: f64,
    /// Time to the first token, counted as `total_ms` is: file decoding,
    /// preprocessing and prefill for a continuously batched or pipelined
    /// page (time waiting for a row or a pool is not counted). A page read
    /// again (the router's safety net, a gutter pass) counts its file
    /// decoding and then the preprocessing and prefill of the attempt that
    /// produced its text, whose first token it is.
    pub time_to_first_token_ms: f64,
}

impl Timings {
    /// Count an attempt's timings, measured on its own clock (from the
    /// start of its preparation, without file decoding), from the start of
    /// its page: `image_decode_ms` becomes the page's file decoding, which
    /// the time to the first token then includes, and `total_ms` adds
    /// `earlier_ms`, what the page took before this attempt began. That is
    /// the file decoding for a first attempt, and for the router's dense
    /// rerun the whole `total_ms` of the attempt it replaced, which already
    /// counts the decoding, so the page's total counts it once.
    pub(super) fn count_from_page_start(&mut self, image_decode_ms: f64, earlier_ms: f64) {
        self.image_decode_ms = image_decode_ms;
        self.time_to_first_token_ms += image_decode_ms;
        self.total_ms += earlier_ms;
    }

    /// Set an attempt's time to the first token and its total to the sum of
    /// its own stages (`preprocessing_ms + prefill_ms`, then `decode_ms`
    /// after it), then count it from the start of its page as
    /// [`Self::count_from_page_start`] does. A page of continuous batching
    /// or of the page pipeline has no clock of its own to read, so its
    /// stages are its time.
    pub(super) fn count_stages(&mut self, image_decode_ms: f64, earlier_ms: f64) {
        self.time_to_first_token_ms = self.preprocessing_ms + self.prefill_ms;
        self.total_ms = self.time_to_first_token_ms + self.decode_ms;
        self.count_from_page_start(image_decode_ms, earlier_ms);
    }
}
/// Recognized text, tokens, execution provenance, and timings for one page.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OcrResult {
    /// Decoded UTF-8 page transcription.
    pub text: String,
    /// Generated token IDs (including any trailing stop token).
    pub token_ids: Vec<u32>,
    /// Reason generation terminated.
    pub finish_reason: FinishReason,
    /// Final prepared model-input width in pixels.
    pub width: usize,
    /// Final prepared model-input height in pixels.
    pub height: usize,
    /// Prompt + image patch token count fed into prefill.
    pub input_tokens: usize,
    /// Number of generated output tokens (`token_ids.len()`).
    pub output_tokens: usize,
    /// `fp32` for the exact profiles, else the weight/cache profile label.
    pub precision: String,
    /// Instruction set of the decode kernels (`avx2`, `neon`, `scalar`).
    pub backend: String,
    /// The mode the page ran in (`null` for a research profile).
    #[serde(default)]
    pub mode: Option<crate::auto::Mode>,
    /// Fixed or tuned decode team size (`null` while tuning), including a
    /// larger team if this page used one after the prefill queue drained.
    #[serde(default)]
    pub decode_threads: Option<usize>,
    /// Everything `auto` decided for the runner (`Runner::resolved`).
    #[serde(default)]
    pub plan: Option<crate::auto::Resolved>,
    /// The decode-thread tuner's measurements, on the page during which it
    /// chose (`Runner::decode_tuning` has it afterwards).
    #[serde(default)]
    pub decode_tuning: Option<crate::tune::TuneReport>,
    /// Records written before compact caches existed were expanded.
    #[serde(default = "legacy_cache_layout")]
    pub cache_layout: CacheLayout,
    /// Weight layout used for decode projections.
    #[serde(default)]
    pub weight_layout: WeightLayout,
    /// Shared packed tensor payload on Model, separate from per-request KV.
    #[serde(default)]
    pub packed_weight_bytes: usize,
    /// Milliseconds spent preparing phase-packed weight copies on load.
    #[serde(default)]
    pub weight_packing_ms: f64,
    /// True when run under teacher forcing (`score_teacher_file` / reference trace).
    pub teacher_forced: bool,
    /// `max_new_tokens` was lowered to fit the context
    /// (`GenerationOptions::fit_budget`).
    #[serde(default)]
    pub budget_clamped: bool,
    /// The resolution router's choice (`GenerationOptions::route`); `width`
    /// and `height` are those of the input that produced `text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route: Option<Route>,
    /// The margin crop the input was cut to after the first resize
    /// (`GenerationOptions::crop_margins`), in first-resize pixels; `width`
    /// and `height` stay those of the final model input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<Crop>,
    /// Blank 16x16 patches dropped when `GenerationOptions::prune_patches` was
    /// set (`0` when pruning left the page whole).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pruned_patches: Option<usize>,
    /// The fast-mode attempt that this near-exact rerun replaced
    /// (`falcon-ocr run --escalate`, `escalate::Escalation`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalated_from: Option<escalate::EscalatedAttempt>,
    /// Why this fast-mode page could not be reread in near-exact mode
    /// (`--escalate`); the result is the fast one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation_error: Option<String>,
    /// Count of low-margin (`L_top1 - L_top2 < 1.25`) digit tokens observed
    /// when full-page digit-margin probing was active (`Mode::W4` with
    /// `strict-digits > 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub low_margin_digits: Option<u32>,
    /// Per-stage wall-clock timing breakdown in milliseconds.
    pub timings: Timings,
}

/// Default `serde` fallback for historical records written before compact KV caches.
fn legacy_cache_layout() -> CacheLayout {
    CacheLayout::Expanded
}

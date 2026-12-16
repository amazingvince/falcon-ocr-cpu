//! Model identity, supported dimensions and inference configuration validation.
use std::ops::{RangeFrom, RangeInclusive};

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

mod tuning;

pub use tuning::{DraftKv, PrefillBf16, PrefillProjections, PrefillSoftmax, Tuning};

/// Pinned revision of the upstream Falcon-OCR checkpoint.
pub const MODEL_REVISION: &str = "fe757d59ecd79d4d68760162306a70a015761ad9";
/// SHA-256 of the original FP32 checkpoint's weight file.
pub const WEIGHTS_SHA256: &str = "3df91e403dc48794bf1c48511e75c3508b1cc52df599dcc15f1080d46101ab16";
/// SHA-256 of the upstream model configuration file.
pub const CONFIG_SHA256: &str = "ba4aec622ec2954e22c76d7ced80817c34d91e26970884e484c29a872e794adf";

/// Kernel dispatch policy, resolved against the host's instruction sets.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// The fastest kernels this CPU runs: 16-lane AVX-512F / AVX2 decode,
    /// 16-lane AVX-512F prefill tiles, and for 8-bit bodies BF16 prefill
    /// attention and AVX512-VNNI INT16 projections where present, NEON on
    /// aarch64. Records written with the retired `avx512` backend read as
    /// `auto`, which is what it computed.
    #[default]
    #[serde(alias = "avx512")]
    Auto,
    /// Portable scalar fallback kernels, used for debugging and parity checks.
    Scalar,
    /// 8-lane FP32 attention and verification kernels, with AVX2 panels.
    /// The `gemm` crate dispatches independently for FP32 projection matrices.
    Avx2,
    /// aarch64 Advanced SIMD; `auto` selects it on aarch64.
    Neon,
}

/// Layout of the working KV cache before any split-prefix sealing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum CacheLayout {
    /// Duplicated KV heads matching the full query-head count.
    Expanded,
    /// Compact GQA layout (sixteen prefix K heads, eight generated K and V heads).
    #[default]
    Compact,
}
/// The most rows that phase-packed weights decode jointly: the largest
/// configured batch size with [`WeightLayout::PhasePacked`].
pub const PHASE_PACKED_MAX_ROWS: usize = crate::packed_kernels::MAX_ROWS;
/// Optional additional weight layout for joint decode projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum WeightLayout {
    /// Standard unpacked tensor storage without extra copies.
    #[default]
    Unpacked,
    /// Experimental shared phase packing for AVX2 batch decode with 2–8 live rows.
    PhasePacked,
}
/// How greedy decoding evaluates the FP32 vocabulary head.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum HeadMode {
    /// Every FP32 logit, then argmax.
    #[default]
    Full,
    /// INT8 screen with a proven error bound, then exact FP32 logits for the
    /// few rows that can still win. Selects the same token as `Full`.
    Screened,
}
/// Vector exp in the online prefill attention tiles on x86.
///
/// `Exact` reproduces the platform `expf` bit for bit (`kernels::exp`).
/// `Fast` is the portable polynomial that NEON and the portable path use:
/// at most a few ulp from `Exact` in rare lanes, about 1 s faster per full
/// page, and token-identical to `Exact` on all 67 calibration pages
/// (93,249 tokens).
/// NEON always uses the fast exp. Static softmax keeps its fixed polynomial
/// with either setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum ExpMode {
    /// Platform-exact `expf` matching recorded CPU reference traces.
    #[default]
    Exact,
    /// Portable vector polynomial `exp` approximation.
    Fast,
}

impl Backend {
    /// Translate the public backend choice to the kernel dispatcher.
    pub(crate) fn simd(self) -> crate::kernels::Simd {
        match self {
            Self::Auto => crate::kernels::Simd::Auto,
            Self::Scalar => crate::kernels::Simd::Scalar,
            Self::Avx2 => crate::kernels::Simd::Avx2,
            Self::Neon => crate::kernels::Simd::Neon,
        }
    }
}

/// Checkpoint dimensions, positional constants and special-token IDs.
/// Only the pinned Falcon-OCR v1.5 architecture passes [`Self::validate`].
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ModelConfig {
    /// Hidden state width (`768`).
    pub dim: usize,
    /// Transformer block count (`22`).
    pub n_layers: usize,
    /// Query attention head count (`16`).
    pub n_heads: usize,
    /// Per-head feature dimension (`64`).
    pub head_dim: usize,
    /// Grouped key/value head count (`8`).
    pub n_kv_heads: usize,
    /// Vocabulary size (`65536`).
    pub vocab_size: usize,
    /// SwiGLU intermediate feed-forward width (`2304`).
    pub ffn_dim: usize,
    /// RMSNorm epsilon (`1e-5`).
    pub norm_eps: f32,
    /// Maximum context sequence length (`16384`).
    pub max_seq_len: usize,
    /// Rotary embedding base frequency (`10000.0`).
    pub rope_theta: f32,
    /// Image RGB channel count (`3`).
    pub channel_size: usize,
    /// Spatial patch side in pixels (`16`).
    pub spatial_patch_size: usize,
    /// Temporal patch length (`1`).
    pub temporal_patch_size: usize,
    /// End-of-sequence token ID (`11`).
    pub eos_id: u32,
    /// Image patch placeholder token ID (`227`).
    pub img_id: u32,
    /// Image CLS special token ID (`244`).
    pub image_cls_token_id: u32,
    /// Image register 1 token ID (`245`).
    pub image_reg_1_token_id: u32,
    /// Image register 2 token ID (`246`).
    pub image_reg_2_token_id: u32,
    /// Image register 3 token ID (`247`).
    pub image_reg_3_token_id: u32,
    /// Image register 4 token ID (`248`).
    pub image_reg_4_token_id: u32,
    /// End-of-image boundary token ID (`230`).
    pub img_end_id: u32,
}

impl ModelConfig {
    /// The transformer block count of the supported checkpoint.
    pub const LAYERS: usize = 22;
    /// The context length of the supported checkpoint, in tokens, which
    /// [`Self::validate`] requires `max_seq_len` to be.
    pub const CONTEXT: usize = 16384;

    /// Reject dimensions, patch geometry, constants or token IDs that differ
    /// from the supported checkpoint.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.dim == 768
                && self.n_layers == Self::LAYERS
                && self.n_heads == 16
                && self.head_dim == 64
                && self.n_kv_heads == 8
                && self.ffn_dim == 2304
                && self.vocab_size == 65536,
            "unsupported architecture: expected Falcon-OCR v1.5 dimensions"
        );
        ensure!(
            self.channel_size == 3 && self.spatial_patch_size == 16 && self.temporal_patch_size == 1,
            "unsupported patch configuration"
        );
        ensure!(
            self.max_seq_len == Self::CONTEXT && self.rope_theta == 10000.0 && self.norm_eps == 1e-5,
            "unsupported positional/normalization configuration"
        );
        ensure!(
            [
                self.eos_id,
                self.img_id,
                self.image_cls_token_id,
                self.image_reg_1_token_id,
                self.image_reg_2_token_id,
                self.image_reg_3_token_id,
                self.image_reg_4_token_id,
                self.img_end_id
            ] == [11, 227, 244, 245, 246, 247, 248, 230],
            "unsupported special token configuration"
        );
        Ok(())
    }

    /// Total query width across all attention heads.
    pub fn query_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    /// Width of either keys or values across the grouped KV heads.
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    /// RGB values in one spatial patch, as consumed by the image projector.
    pub fn patch_dim(&self) -> usize {
        self.channel_size * self.spatial_patch_size.pow(2)
    }
}

/// Page resizing, cropping, routing and output-token budget for recognition.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerationOptions {
    /// Minimum shorter-side pixel bound applied during initial page resize.
    pub min_dimension: u32,
    /// The processor's resolution cap; with `route`, the cap the router
    /// starts from and falls back to (`router::CAP`).
    pub max_dimension: u32,
    /// Maximum number of generated output tokens per page.
    pub max_new_tokens: usize,
    /// Lower `max_new_tokens` to what the context leaves after the input
    /// instead of failing (the result reports `budget_clamped`). Off by
    /// default; the CLI turns it on when `--max-new-tokens` is omitted.
    #[serde(default)]
    pub fit_budget: bool,
    /// Choose each page's maximum dimension with the resolution router
    /// (`--max-dimension auto` or `--max-dimension adaptive`); a routed or
    /// adaptively pruned page that stops by repetition or length is rerun at
    /// 1536. Changes the output, so off by default.
    #[serde(default)]
    pub route: bool,
    /// Resolution routing policy when `route` is true (`standard` = `{768, 1024, 1536}`,
    /// `adaptive` = `{768, 1024, 1280, 1536}` + per-page blank-patch pruning and
    /// crop-first scale awareness).
    #[serde(default)]
    pub route_policy: crate::router::RoutePolicy,
    /// Cut the blank margins of each page after the processor's first resize,
    /// keeping this many pixels around the content
    /// (`preprocess::prepare_first_cropped`; `--crop-margins`): text keeps its
    /// size, the image token count drops. Changes the model input, so off by
    /// default; results report the crop (`OcrResult::crop`). Routed pages are
    /// routed on the whole page and crop the resize they run at. The padding
    /// must be below `max_dimension`, or with `route` below the router's
    /// smallest size: a larger one never crops.
    #[serde(default)]
    pub crop_margins: Option<u32>,
    /// Opt-in pruning of uniform blank-background 16x16 patches while
    /// preserving each kept patch's exact 2D spatial RoPE coordinate
    /// (`--prune-patches`). Changes the model input and output, so off by
    /// default; results report `OcrResult::pruned_patches`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prune_patches: Option<crate::preprocess::BlankPatchPrune>,
}
impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            min_dimension: 64,
            max_dimension: 1536,
            max_new_tokens: 8192,
            fit_budget: false,
            route: false,
            route_policy: crate::router::RoutePolicy::Standard,
            crop_margins: None,
            prune_patches: None,
        }
    }
}
impl GenerationOptions {
    /// The values of `min_dimension` in pixels, which must also be at most
    /// `max_dimension`.
    pub const MIN_DIMENSIONS: RangeFrom<u32> = 1..;
    /// The values of `max_new_tokens`: at least one, and at most what the
    /// model's context leaves after the one input token that a page has at
    /// the least, so a larger count fits no page. A count that fits some
    /// pages and not others is refused per page ([`Self::budget`]).
    pub const NEW_TOKENS: RangeInclusive<usize> = 1..=ModelConfig::CONTEXT - 1;

    /// Reject invalid resize bounds, an empty output budget or crop padding
    /// that cannot fit the requested resolution.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            MaxDimension::fits(self.max_dimension),
            "max_dimension must be a multiple of {} in {:?}",
            MaxDimension::STEP,
            MaxDimension::RANGE
        );
        ensure!(
            Self::MIN_DIMENSIONS.contains(&self.min_dimension) && self.min_dimension <= self.max_dimension,
            "require {} <= min_dimension <= max_dimension",
            Self::MIN_DIMENSIONS.start
        );
        ensure!(
            Self::NEW_TOKENS.contains(&self.max_new_tokens),
            "max_new_tokens must be in {:?}",
            Self::NEW_TOKENS
        );
        if let Some(pad) = self.crop_margins {
            let smallest = self.smallest_cap();
            ensure!(
                pad < smallest,
                "crop_margins padding {pad} must be below {smallest}, the smallest maximum dimension a page runs at: \
                 a larger padding never crops a page that runs there"
            );
        }
        if self.route {
            ensure!(
                self.max_dimension == crate::router::CAP && self.min_dimension <= crate::router::SIZES[0],
                "the resolution router chooses among {:?} and {}: it needs max_dimension {} and min_dimension at most {}",
                crate::router::SIZES,
                crate::router::CAP,
                crate::router::CAP,
                crate::router::SIZES[0]
            );
        }
        Ok(())
    }
    /// The smallest maximum dimension a page runs at: `max_dimension`, or
    /// with `route` the router's smallest size. A crop padding must be
    /// below it.
    pub fn smallest_cap(&self) -> u32 {
        if self.route {
            crate::router::SIZES[0]
        } else {
            self.max_dimension
        }
    }
    /// These options at one fixed maximum dimension (what a routed page runs with).
    pub fn at(&self, max_dimension: u32) -> Self {
        Self {
            max_dimension,
            route: false,
            ..self.clone()
        }
    }
    /// These options specialized to a computed router decision (fixed maximum
    /// dimension plus any per-page blank-patch pruning chosen by the router).
    pub fn at_route(&self, route: &crate::router::Route) -> Self {
        Self {
            max_dimension: route.max_dimension,
            route: false,
            prune_patches: route.prune_patches.or(self.prune_patches),
            ..self.clone()
        }
    }
    /// Clean full-resolution dense options at `router::CAP` without routing or
    /// interior patch pruning (used by adaptive safety-net reruns and escalation).
    pub fn dense_cap(&self) -> Self {
        Self {
            max_dimension: crate::router::CAP,
            route: false,
            route_policy: crate::router::RoutePolicy::Standard,
            prune_patches: None,
            ..self.clone()
        }
    }
    /// The output budget for `input_tokens` in a `context`-token window:
    /// `max_new_tokens` when it fits, else what the context leaves when
    /// `fit_budget` (and the input leaves anything), else an error.
    pub fn budget(&self, input_tokens: usize, context: usize) -> Result<usize> {
        if input_tokens
            .checked_add(self.max_new_tokens)
            .is_some_and(|n| n <= context)
        {
            return Ok(self.max_new_tokens);
        }
        let remaining = context.saturating_sub(input_tokens);
        ensure!(
            self.fit_budget && remaining > 0,
            "context budget conflict: {input_tokens} input tokens + {} requested output tokens exceeds {context}; explicitly lower max_dimension or max_new_tokens",
            self.max_new_tokens
        );
        Ok(remaining)
    }
}

/// The decode spin team: a fixed size, the prefill pool's size, or `Auto`,
/// where the first decode steps time a few team sizes (`tune`) and keep the
/// smallest within 2% of the fastest. Tokens never depend on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeThreads {
    /// Automatically benchmark and select the smallest saturating decode team.
    Auto,
    /// Fixed decode spin-team thread count.
    Fixed(usize),
    /// As many threads as the prefill pool.
    Pool,
}
impl DecodeThreads {
    /// The sizes of a `Fixed` team (a runner also caps it at its threads).
    pub const FIXED: RangeFrom<usize> = 1..;

    /// The sizes of a `Fixed` team that a runner with a pool of `pool`
    /// threads takes: at least one, and at most its own.
    pub fn counts(pool: usize) -> RangeInclusive<usize> {
        1..=pool
    }
}
impl std::str::FromStr for DecodeThreads {
    type Err = String;
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if value.eq_ignore_ascii_case("pool") {
            return Ok(Self::Pool);
        }
        match value.parse::<usize>() {
            Ok(n) if Self::FIXED.contains(&n) => Ok(Self::Fixed(n)),
            _ => Err(format!(
                "expected `auto`, `pool` or a positive thread count, got `{value}`"
            )),
        }
    }
}
impl std::fmt::Display for DecodeThreads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Pool => f.write_str("pool"),
            Self::Fixed(n) => write!(f, "{n}"),
        }
    }
}

/// `--batch-size`: a fixed continuous-batch concurrency (`1..=12`), or `auto`
/// to choose a host-aware batch size from physical/performance cores, SIMD
/// width, model memory footprint, available RAM, and input page count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchSize {
    /// Automatically size concurrency to the host's CPU cores, RAM, and workload.
    Auto,
    /// Explicit batch size (`1..=12`).
    Fixed(usize),
}
impl BatchSize {
    /// Maximum supported continuous-batch concurrency (`MAX_ROWS`).
    pub const MAX: usize = crate::head_screen::MAX_ROWS;
    /// The batch sizes a runner takes (`RunnerConfig::batch_size`).
    pub const RANGE: RangeInclusive<usize> = 1..=Self::MAX;
}
impl std::str::FromStr for BatchSize {
    type Err = String;
    /// `auto`, or a batch size in [`Self::RANGE`].
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        match value.parse::<usize>() {
            Ok(n) if Self::RANGE.contains(&n) => Ok(Self::Fixed(n)),
            _ => Err(format!(
                "expected `auto` or a batch size in {:?}, got `{value}`",
                Self::RANGE
            )),
        }
    }
}
impl std::fmt::Display for BatchSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Fixed(n) => write!(f, "{n}"),
        }
    }
}

/// `--max-dimension`: a fixed resolution cap in pixels, `auto` for the
/// standard `{768, 1024, 1536}` resolution router, or `adaptive` for the
/// 4-tier `{768, 1024, 1280, 1536}` resolution + per-page pruning router.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaxDimension {
    /// Explicit pixel cap on the longer side (a multiple of 16).
    Fixed(u32),
    /// Standard `{768, 1024, 1536}` resolution router.
    Auto,
    /// Adaptive `{768, 1024, 1280, 1536}` resolution and patch-pruning router.
    Adaptive,
}
impl MaxDimension {
    /// A fixed cap is a multiple of this many pixels, one patch side.
    pub const STEP: u32 = 16;
    /// The fixed caps in pixels, multiples of [`Self::STEP`].
    pub const RANGE: RangeInclusive<u32> = Self::STEP..=16384;

    /// Whether `pixels` is a fixed cap: a multiple of [`Self::STEP`] in
    /// [`Self::RANGE`].
    pub fn fits(pixels: u32) -> bool {
        Self::RANGE.contains(&pixels) && pixels.is_multiple_of(Self::STEP)
    }

    /// Set `options.max_dimension`, `options.route`, and `options.route_policy`
    /// from this choice.
    pub fn apply(self, options: &mut GenerationOptions) {
        (options.max_dimension, options.route, options.route_policy) = match self {
            Self::Fixed(pixels) => (pixels, false, crate::router::RoutePolicy::Standard),
            Self::Auto => (crate::router::CAP, true, crate::router::RoutePolicy::Standard),
            Self::Adaptive => (crate::router::CAP, true, crate::router::RoutePolicy::Adaptive),
        };
    }
}
impl std::str::FromStr for MaxDimension {
    type Err = String;
    /// `auto`, `adaptive`, or a fixed cap that [`Self::fits`].
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if value.eq_ignore_ascii_case("adaptive") {
            return Ok(Self::Adaptive);
        }
        match value.parse::<u32>() {
            Ok(pixels) if Self::fits(pixels) => Ok(Self::Fixed(pixels)),
            _ => Err(format!(
                "expected `auto`, `adaptive` or a size in pixels, a multiple of {} in {:?}, got `{value}`",
                Self::STEP,
                Self::RANGE
            )),
        }
    }
}
impl std::fmt::Display for MaxDimension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Adaptive => f.write_str("adaptive"),
            Self::Fixed(pixels) => write!(f, "{pixels}"),
        }
    }
}

/// Speculative decoding: up to `max_draft` tokens (1..=7) drafted from the
/// output so far by an n-gram match of at least `min_match` tokens are
/// verified in one step. Every accepted token is the model's own greedy
/// choice, so outputs never change; drafting pauses itself while it does not
/// pay. It needs a split KV cache. It runs on a single page and on the rows
/// of continuous batching while fewer than twelve pages decode together;
/// fixed cohorts and traced runs draft nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Speculation {
    /// Maximum drafted tokens verified per step ([`Self::MAX_DRAFTS`]).
    pub max_draft: usize,
    /// Minimum matching n-gram prefix length ([`Self::MIN_MATCHES`]).
    pub min_match: usize,
}
impl Speculation {
    /// The values of `max_draft`.
    pub const MAX_DRAFTS: RangeInclusive<usize> = 1..=7;
    /// The values of `min_match`.
    pub const MIN_MATCHES: RangeFrom<usize> = 1..;
}
impl Default for Speculation {
    fn default() -> Self {
        Self {
            max_draft: 4,
            min_match: 2,
        }
    }
}

/// Where speculative drafts come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Drafter {
    /// n-gram matches in the output so far (and earlier pages of a document).
    #[default]
    Ngram,
    /// A trained draft head (`RunnerConfig::draft_head`).
    Head,
    /// The n-gram draft when there is one, otherwise the draft head.
    Both,
}

/// Everything a [`crate::Runner`] decides about; `Default` is the automatic
/// configuration and [`RunnerConfig::reference`] the CPU trace configuration.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RunnerConfig {
    /// Maximum threads in the owned compute pool. Zero selects
    /// `RAYON_NUM_THREADS` when it is a positive integer, else the logical
    /// CPUs ([`crate::cpu::pool_threads`]).
    pub threads: usize,
    /// Maximum active requests. Prefill is independent; decoding shares projections.
    pub batch_size: usize,
    /// Controls GEMV and attention vectors. Large GEMMs dispatch independently.
    pub backend: Backend,
    /// Compact (the default) keeps sixteen prefix K heads and eight generated
    /// K/all V heads; expanded duplicates every KV head and remains selectable.
    pub cache_layout: CacheLayout,
    /// Extra immutable packed weights; single rows and prefill stay unpacked.
    pub weight_layout: WeightLayout,
    /// Vector exp of the prefill attention tiles (`Exact` for traces).
    pub exp: ExpMode,
    /// Experiment and diagnostic knobs.
    pub tuning: Tuning,
    /// How greedy decoding evaluates the vocabulary head; both select the
    /// same tokens.
    pub head: HeadMode,
    /// Speculative decoding, or `None`.
    pub speculation: Option<Speculation>,
    /// Let drafts continue full n-gram matches from earlier pages of one
    /// `recognize_files` call (outputs unchanged).
    pub document_drafts: bool,
    /// Where speculative drafts come from.
    pub drafter: Drafter,
    /// A trained draft head file (`research/draft-head`), for `Drafter::Head`
    /// and `Drafter::Both`.
    pub draft_head: Option<std::path::PathBuf>,
    /// The draft head keeps drafting while its top token's probability is at
    /// least this.
    pub draft_confidence: f32,
    /// Stop a page once it repeats a cycle of at most 128 tokens for at least
    /// `max(256, 4 * cycle)` tokens, or counts in one (only numbers change,
    /// each by a fixed step) 128 times over at least 256 tokens
    /// (`FinishReason::Repetition`). Never applied to teacher-forced runs.
    pub repetition_stop: bool,
    /// The decode spin team.
    pub decode_threads: DecodeThreads,
}
impl Default for RunnerConfig {
    /// The automatic configuration: every logical CPU for prefill, a tuned
    /// decode team, the screened head, speculation with document drafts, the
    /// repetition stop and the fast exp.
    fn default() -> Self {
        Self {
            threads: 0,
            batch_size: 1,
            backend: Backend::Auto,
            cache_layout: CacheLayout::Compact,
            weight_layout: WeightLayout::Unpacked,
            exp: ExpMode::Fast,
            tuning: Tuning::default(),
            head: HeadMode::Screened,
            speculation: Some(Speculation::default()),
            document_drafts: true,
            drafter: Drafter::Ngram,
            draft_head: None,
            draft_confidence: 0.35,
            repetition_stop: true,
            decode_threads: DecodeThreads::Auto,
        }
    }
}
impl RunnerConfig {
    /// The values of `draft_confidence`, a probability.
    pub const DRAFT_CONFIDENCES: RangeInclusive<f32> = 0.0..=1.0;

    /// The reference configuration used by CPU traces and the numerical
    /// gates: platform-exact exp, full head, no speculation or repetition
    /// stop, one decode team the size of a 16-thread pool.
    pub fn reference() -> Self {
        Self {
            threads: 16,
            exp: ExpMode::Exact,
            head: HeadMode::Full,
            speculation: None,
            document_drafts: false,
            repetition_stop: false,
            decode_threads: DecodeThreads::Pool,
            ..Self::default()
        }
    }
    /// Reject the cache layout, the weight layout and the `kv-layers` knob
    /// that a model of `profile` cannot take: every profile but the
    /// reference needs the compact source cache and unpacked weights, and
    /// `kv-layers` a Q16 or Q4Rot cache and layers below `layers`. The flags
    /// alone decide this when they name the mode, so the command line asks
    /// it before it looks for the model (with [`ModelConfig::LAYERS`]), and
    /// the runner asks it again of the model it got.
    pub fn check_layouts(&self, profile: crate::quant::Profile, layers: usize) -> Result<()> {
        self.tuning.check_kv_layers(profile.kv, layers)?;
        if profile != crate::quant::Profile::REFERENCE {
            ensure!(
                self.cache_layout == CacheLayout::Compact,
                "quantized profiles require compact source caches"
            );
            ensure!(
                self.weight_layout == WeightLayout::Unpacked,
                "quantized profiles do not combine with phase-packed FP32 copies"
            );
        }
        Ok(())
    }
    /// Reject unsupported backend or layout choices and invalid batch,
    /// drafting, cache-chunk or decode-team settings.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            BatchSize::RANGE.contains(&self.batch_size),
            "batch_size must be in {:?}",
            BatchSize::RANGE
        );
        self.backend.simd().validate().map_err(anyhow::Error::msg)?;
        ensure!(
            self.tuning
                .split_chunks
                .is_none_or(|chunks| Tuning::SPLIT_CHUNKS.contains(&chunks)),
            "tuning.split_chunks must be {:?}",
            Tuning::SPLIT_CHUNKS
        );
        if let Some(speculation) = self.speculation {
            ensure!(
                Speculation::MAX_DRAFTS.contains(&speculation.max_draft)
                    && Speculation::MIN_MATCHES.contains(&speculation.min_match),
                "speculation needs {:?} drafts and a minimum match of at least {}",
                Speculation::MAX_DRAFTS,
                Speculation::MIN_MATCHES.start
            );
        }
        ensure!(
            self.drafter == Drafter::Ngram || self.draft_head.is_some(),
            "the draft-head drafters need a draft head file"
        );
        ensure!(
            Self::DRAFT_CONFIDENCES.contains(&self.draft_confidence),
            "draft confidence must be in {:?}",
            Self::DRAFT_CONFIDENCES
        );
        ensure!(
            !matches!(self.decode_threads, DecodeThreads::Fixed(n) if !DecodeThreads::FIXED.contains(&n)),
            "decode_threads must be at least {}",
            DecodeThreads::FIXED.start
        );
        if self.weight_layout == WeightLayout::PhasePacked {
            ensure!(
                self.backend.simd().resolved() == crate::kernels::Simd::Avx2,
                "phase-packed weights require AVX2/FMA: use backend avx2 or auto on a compatible CPU"
            );
            ensure!(
                self.batch_size <= PHASE_PACKED_MAX_ROWS,
                "phase-packed weights support configured batch sizes 1–{PHASE_PACKED_MAX_ROWS}; packing is used only \
                 with 2–{PHASE_PACKED_MAX_ROWS} live decode rows"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn max_dimension_auto_turns_on_the_router_at_its_cap() {
        let mut options = GenerationOptions::default();
        "auto".parse::<MaxDimension>().unwrap().apply(&mut options);
        assert!(options.route && options.max_dimension == crate::router::CAP);
        options.validate().unwrap();
        assert!(!options.at(768).route && options.at(768).max_dimension == 768);
        "1024".parse::<MaxDimension>().unwrap().apply(&mut options);
        assert!(!options.route && options.max_dimension == 1024);
        // A fixed cap parses where `validate` accepts it, and nowhere else.
        for pixels in [0, 8, 16, 17, 1000, 1024, 16384, 16400] {
            let parsed = pixels.to_string().parse::<MaxDimension>();
            let valid = GenerationOptions {
                min_dimension: 1,
                max_dimension: pixels,
                ..GenerationOptions::default()
            }
            .validate()
            .is_ok();
            assert_eq!(parsed.is_ok(), valid, "{pixels}");
            assert_eq!(parsed.is_ok(), [16, 1024, 16384].contains(&pixels), "{pixels}");
        }
        assert!("big".parse::<MaxDimension>().is_err());
        // The router's trees were trained from the 1536 cap only.
        let other = GenerationOptions {
            max_dimension: 1280,
            route: true,
            ..GenerationOptions::default()
        };
        assert!(other.validate().is_err());
    }
    #[test]
    fn margin_crop_is_off_by_default_and_its_padding_is_checked() {
        let options = GenerationOptions::default();
        assert_eq!(options.crop_margins, None);
        for pad in [0, 24, 1535] {
            let cropped = GenerationOptions {
                crop_margins: Some(pad),
                ..options.clone()
            };
            cropped.validate().unwrap();
            // Routed pages crop the resize they run at.
            assert_eq!(cropped.at(768).crop_margins, Some(pad));
        }
        let error = GenerationOptions {
            crop_margins: Some(1536),
            ..options.clone()
        }
        .validate()
        .unwrap_err();
        assert!(error.to_string().contains("crop_margins padding 1536"), "{error}");
        // Routed pages may run at 768, so the padding must be below that.
        let routed = |pad| GenerationOptions {
            route: true,
            crop_margins: Some(pad),
            ..options.clone()
        };
        routed(767).validate().unwrap();
        let error = routed(768).validate().unwrap_err();
        assert!(error.to_string().contains("padding 768 must be below 768"), "{error}");
        // Options serialized before the field existed read as uncropped.
        let old: GenerationOptions =
            serde_json::from_str(r#"{"min_dimension":64,"max_dimension":1536,"max_new_tokens":8}"#).unwrap();
        assert_eq!(old.crop_margins, None);
    }
    /// The output count has the bound that no page can pass, the one the
    /// context states: a page has an input token at the least, and the
    /// checkpoint's own length is the constant (`ModelConfig::validate`).
    #[test]
    fn new_tokens_stop_one_below_the_context() {
        let config: ModelConfig = serde_json::from_str(include_str!("../tests/fixtures/model-config.json")).unwrap();
        assert_eq!(config.max_seq_len, ModelConfig::CONTEXT);
        config.validate().unwrap();
        let with = |max_new_tokens| GenerationOptions {
            max_new_tokens,
            ..GenerationOptions::default()
        };
        assert_eq!(GenerationOptions::NEW_TOKENS, 1..=ModelConfig::CONTEXT - 1);
        with(1).validate().unwrap();
        with(ModelConfig::CONTEXT - 1).validate().unwrap();
        for count in [0, ModelConfig::CONTEXT, 20000] {
            let error = with(count).validate().unwrap_err();
            assert!(error.to_string().contains("must be in 1..=16383"), "{count}: {error}");
        }
        // One input token leaves the most a page can have; the page's own
        // input decides the rest.
        assert_eq!(with(16383).budget(1, ModelConfig::CONTEXT).unwrap(), 16383);
        assert!(with(16383).budget(2, ModelConfig::CONTEXT).is_err());
    }
    #[test]
    fn token_budget_is_exact_and_checked() {
        let o = GenerationOptions::default();
        assert_eq!(o.budget(8192, 16384).unwrap(), 8192);
        assert!(o.budget(8193, 16384).is_err());
        assert!(o.budget(usize::MAX, 16384).is_err());
        let fit = GenerationOptions { fit_budget: true, ..o };
        assert_eq!(fit.budget(8192, 16384).unwrap(), 8192);
        assert_eq!(fit.budget(8193, 16384).unwrap(), 8191);
        assert_eq!(fit.budget(16383, 16384).unwrap(), 1);
        assert!(fit.budget(16384, 16384).is_err());
        assert!(fit.budget(usize::MAX, 16384).is_err());
    }
    #[test]
    fn default_is_automatic_and_reference_is_bit_exact() {
        let auto = RunnerConfig::default();
        assert_eq!(auto.threads, 0);
        assert_eq!(auto.head, HeadMode::Screened);
        assert_eq!(auto.speculation, Some(Speculation::default()));
        assert!(auto.document_drafts && auto.repetition_stop);
        assert_eq!(auto.decode_threads, DecodeThreads::Auto);
        assert_eq!(auto.exp, ExpMode::Fast);
        auto.validate().unwrap();
        let reference = RunnerConfig::reference();
        assert_eq!(reference.threads, 16);
        assert_eq!(reference.head, HeadMode::Full);
        assert_eq!(reference.speculation, None);
        assert!(!reference.document_drafts && !reference.repetition_stop);
        assert_eq!(reference.decode_threads, DecodeThreads::Pool);
        assert_eq!(reference.exp, ExpMode::Exact);
        reference.validate().unwrap();
        for bad in [
            RunnerConfig {
                speculation: Some(Speculation {
                    max_draft: 8,
                    min_match: 2,
                }),
                ..Default::default()
            },
            RunnerConfig {
                speculation: Some(Speculation {
                    max_draft: 4,
                    min_match: 0,
                }),
                ..Default::default()
            },
            RunnerConfig {
                decode_threads: DecodeThreads::Fixed(0),
                ..Default::default()
            },
        ] {
            assert!(bad.validate().is_err());
        }
        assert_eq!("auto".parse::<DecodeThreads>().unwrap(), DecodeThreads::Auto);
        assert_eq!("pool".parse::<DecodeThreads>().unwrap(), DecodeThreads::Pool);
        assert_eq!("12".parse::<DecodeThreads>().unwrap(), DecodeThreads::Fixed(12));
        assert!("0".parse::<DecodeThreads>().is_err());
        RunnerConfig {
            batch_size: crate::head_screen::MAX_ROWS,
            ..Default::default()
        }
        .validate()
        .unwrap();
        let over_cap = RunnerConfig {
            batch_size: crate::head_screen::MAX_ROWS + 1,
            ..Default::default()
        }
        .validate()
        .unwrap_err();
        assert!(
            over_cap.to_string().contains("batch_size must be in 1..="),
            "{over_cap}"
        );
        // A batch size parses where `validate` accepts it, and nowhere else.
        for batch_size in [0, 1, crate::head_screen::MAX_ROWS, crate::head_screen::MAX_ROWS + 1] {
            let parsed = batch_size.to_string().parse::<BatchSize>();
            let valid = RunnerConfig {
                batch_size,
                ..Default::default()
            }
            .validate()
            .is_ok();
            assert_eq!(parsed.is_ok(), valid, "{batch_size}");
        }
        assert_eq!("auto".parse::<BatchSize>(), Ok(BatchSize::Auto));
        // So does a fixed decode team.
        for team in [0, 1, 2] {
            let parsed = team.to_string().parse::<DecodeThreads>();
            let valid = RunnerConfig {
                decode_threads: DecodeThreads::Fixed(team),
                ..Default::default()
            }
            .validate();
            assert_eq!(parsed.is_ok(), valid.is_ok(), "{team}");
        }
    }
    #[test]
    fn a_fixed_decode_team_fits_its_pool() {
        assert_eq!(DecodeThreads::counts(4), 1..=4);
        assert!(DecodeThreads::counts(4).contains(&4));
        assert!(!DecodeThreads::counts(1).contains(&2));
        assert!(!DecodeThreads::counts(4).contains(&0));
    }
    #[test]
    fn quantized_profiles_take_the_compact_layouts_and_kv_layers_a_sealing_cache() {
        use crate::quant::Profile;
        let default = RunnerConfig::default();
        let expanded = RunnerConfig {
            cache_layout: CacheLayout::Expanded,
            ..default.clone()
        };
        let packed = RunnerConfig {
            weight_layout: WeightLayout::PhasePacked,
            ..default.clone()
        };
        let layered = RunnerConfig {
            tuning: Tuning::from_pairs(["kv-layers=0"]).unwrap(),
            ..default.clone()
        };
        let check = |config: &RunnerConfig, profile| config.check_layouts(profile, ModelConfig::LAYERS);
        for profile in [
            Profile::REFERENCE,
            Profile::SPLIT_F32,
            Profile::W16_BODY_KV_Q16,
            Profile::W8_BODY_KV_Q8,
        ] {
            assert!(check(&default, profile).is_ok(), "{profile}");
        }
        // The reference profile alone takes the expanded cache and packed copies.
        assert!(check(&expanded, Profile::REFERENCE).is_ok());
        assert!(check(&packed, Profile::REFERENCE).is_ok());
        for profile in [Profile::SPLIT_F32, Profile::W16_BODY_KV_Q16, Profile::W8_BODY_KV_Q8] {
            assert!(check(&expanded, profile).is_err(), "{profile}");
            assert!(check(&packed, profile).is_err(), "{profile}");
        }
        // `kv-layers` needs a Q16 or Q4Rot cache, whatever the layouts.
        assert!(check(&layered, Profile::W16_BODY_KV_Q16).is_ok());
        for profile in [Profile::REFERENCE, Profile::SPLIT_F32, Profile::W8_BODY_KV_Q8] {
            assert!(check(&layered, profile).is_err(), "{profile}");
        }
    }
    #[test]
    fn phase_packing_is_opt_in_and_rejects_incompatible_dispatch() {
        let legacy: RunnerConfig = serde_json::from_str(r#"{"threads":2,"batch_size":4}"#).unwrap();
        assert_eq!(legacy.weight_layout, WeightLayout::Unpacked);
        assert!(
            RunnerConfig {
                backend: Backend::Scalar,
                weight_layout: WeightLayout::PhasePacked,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        if crate::kernels::Simd::Avx2.validate().is_ok() {
            for backend in [Backend::Auto, Backend::Avx2] {
                for batch_size in [1, 2, 4, 8] {
                    assert!(
                        RunnerConfig {
                            backend,
                            batch_size,
                            weight_layout: WeightLayout::PhasePacked,
                            ..Default::default()
                        }
                        .validate()
                        .is_ok()
                    );
                }
            }
            assert!(
                RunnerConfig {
                    batch_size: 9,
                    weight_layout: WeightLayout::PhasePacked,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
    }
}

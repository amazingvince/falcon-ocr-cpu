//! The output file that `--resume` continues: what its records hold, how
//! it is repaired after a crash, and how its records ran compared with this
//! run.
use std::{
    collections::{BTreeMap, HashSet},
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::{
    GenerationOptions, Mode,
    preprocess::BlankPatchPrune,
    quant::{Profile, Weights},
    router::RoutePolicy,
};

/// The generation options a record's page was asked to run with (its
/// `options`) that change the output: the output cap and whether it is
/// fitted to the context, the image size bounds, routing, routing policy,
/// the margin crop and blank-patch pruning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Settings {
    /// Requested output token cap.
    pub max_new_tokens: usize,
    /// Whether `max_new_tokens` was automatically fitted to the remaining context window.
    pub fit_budget: bool,
    /// Minimum shorter-side pixel bound.
    pub min_dimension: u32,
    /// Maximum longer-side pixel bound (or `router::CAP` when routed).
    pub max_dimension: u32,
    /// Whether resolution routing was active.
    pub route: bool,
    /// Active routing policy (`Standard` or `Adaptive`).
    pub route_policy: RoutePolicy,
    /// Blank-margin crop padding in pixels, if enabled.
    pub crop_margins: Option<u32>,
    /// Explicit blank-patch pruning mode, if enabled.
    pub prune_patches: Option<BlankPatchPrune>,
}

impl From<&GenerationOptions> for Settings {
    fn from(options: &GenerationOptions) -> Self {
        Self {
            max_new_tokens: options.max_new_tokens,
            fit_budget: options.fit_budget,
            min_dimension: options.min_dimension,
            max_dimension: options.max_dimension,
            route: options.route,
            route_policy: if options.route {
                options.route_policy
            } else {
                RoutePolicy::Standard
            },
            crop_margins: options.crop_margins,
            prune_patches: options.prune_patches,
        }
    }
}

impl Settings {
    /// The `run` flags that ask for these settings, where they differ from
    /// the defaults.
    fn flags(&self) -> Vec<String> {
        let defaults = GenerationOptions::default();
        let mut flags = Vec::new();
        if !self.fit_budget {
            flags.push(format!("--max-new-tokens {}", self.max_new_tokens));
        }
        if self.min_dimension != defaults.min_dimension {
            flags.push(format!("--min-dimension {}", self.min_dimension));
        }
        if self.route {
            match self.route_policy {
                RoutePolicy::Standard => flags.push("--max-dimension auto".to_owned()),
                RoutePolicy::Adaptive => flags.push("--max-dimension adaptive".to_owned()),
            }
        } else if self.max_dimension != defaults.max_dimension {
            flags.push(format!("--max-dimension {}", self.max_dimension));
        }
        if let Some(pad) = self.crop_margins {
            flags.push(format!("--crop-margins={pad}"));
        }
        if let Some(mode) = self.prune_patches {
            flags.push(format!("--prune-patches {}", mode.as_str()));
        }
        flags
    }
}

/// The runner's choices in a record's `plan` that change tokens: the
/// repetition stop and whether it ends counting loops, the prefill exp, the
/// prefill attention (BF16 or the FP32 tiles, each with the online or the
/// static softmax, the FP32 tiles' AVX2 and AVX-512 forms agreeing bitwise;
/// NEON's polynomial exp; scalar), the projection kind, decode chunking, a
/// pinned decode exp and the image decoder.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Kernels {
    /// Whether the degenerate repetition-loop detector was enabled.
    pub repetition_stop: bool,
    /// `plan.repetition_counting`; false for a plan written before it.
    pub repetition_counting: bool,
    /// Prefill vector `exp` mode (`"fast"` or `"exact"`).
    pub exp: String,
    /// `fp32`, `fp32-static`, `bf16`, `bf16-static`, `neon` or `scalar`.
    pub attention: String,
    /// The attention of a near-exact rerun (`--escalate`), from the
    /// resolver's `escalation_prefill`, where it differs from this plan's.
    pub escalation_attention: Option<String>,
    /// The prefill projections' rounding: `i16` for the INT16 panels (their
    /// VNNI and AVX2 kernels agree bitwise), `bf16` for the removed BF16
    /// panels that older records name, `fp32` for every other kernel.
    pub projection: String,
    /// Explicit `--tune decode-exp` override, if any.
    pub decode_exp: Option<bool>,
    /// Layers sealed at Q8 in a Q16 or Q4Rot cache (`kv-layers`).
    pub kv_q8_layers: u64,
    /// Effective chunks of the split-cache scan, including the mode's
    /// default; `None` for a compact cache or an unrecorded cache kind.
    pub split_chunks: Option<u64>,
    /// Active early `margin64` confidence floor (`f32::to_bits`), when `> 0.0`.
    pub routed_margin_floor: Option<u32>,
    /// Active W4 digit-margin escalation threshold, when `> 0` on a W4 plan.
    pub strict_digits: Option<u32>,
    /// The decoder named by the build, when the plan records it.
    pub image_decoder: Option<String>,
}

impl Kernels {
    /// From a record's `plan` (a serialized `Resolved`); `None` when it does
    /// not hold them.
    pub fn from_plan(plan: &Value) -> Option<Self> {
        let prefill = plan.get("prefill")?;
        let (attention, projection) = prefill_kinds(prefill)?;
        let tuning = plan.get("tuning");
        let knob = |key: &str| tuning.and_then(|tuning| tuning.get(key));
        let escalation_attention = plan
            .get("escalation_prefill")
            .and_then(prefill_kinds)
            .map(|(attention, _)| attention)
            .filter(|rerun| *rerun != attention);
        let chunks = knob("split_chunks").and_then(Value::as_u64);
        let split_chunks = match plan.get("kv_cache").and_then(Value::as_str) {
            Some("f32-split") => Some(chunks.unwrap_or(1)),
            Some("q16" | "q8" | "q8r" | "q4r") => Some(chunks.unwrap_or(4)),
            // Compact caches do not seal a prefix or use this knob.
            _ => None,
        };
        let routed_margin_floor = margin_floor_bits(knob("routed_margin_floor"));
        let is_w4 = plan.get("mode").and_then(Value::as_str) == Some("w4")
            || plan.get("kv_cache").and_then(Value::as_str) == Some("q4r");
        let strict_digits = is_w4.then(|| strict_digit_threshold(knob("strict_digits"))).flatten();
        Some(Self {
            repetition_stop: plan.get("repetition_stop")?.as_bool()?,
            repetition_counting: plan
                .get("repetition_counting")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            exp: plan.get("exp")?.as_str()?.to_owned(),
            attention,
            escalation_attention,
            projection,
            decode_exp: knob("decode_fast_exp").and_then(Value::as_bool),
            kv_q8_layers: knob("kv_q8_layers").and_then(Value::as_u64).unwrap_or(0),
            split_chunks,
            routed_margin_floor,
            strict_digits,
            image_decoder: plan.get("image_decoder").and_then(Value::as_str).map(str::to_owned),
        })
    }

    /// This runner's (`Runner::resolved`).
    pub fn of(resolved: &crate::Resolved) -> Option<Self> {
        Self::from_plan(&serde_json::to_value(resolved).ok()?)
    }

    /// The numerical settings named in a resume warning.
    fn flags(&self) -> Vec<String> {
        let mut flags = Vec::new();
        if !self.repetition_stop {
            flags.push("--stop-repetition=false".to_owned());
        } else if !self.repetition_counting {
            flags.push("repetition stop without counting loops".to_owned());
        }
        if self.exp != "fast" {
            flags.push(format!("--exp {}", self.exp));
        }
        flags.extend(attention_flag(&self.attention));
        flags.extend(projection_flag(&self.projection));
        if let Some(fast) = self.decode_exp {
            flags.push(format!("--tune decode-exp={}", if fast { "fast" } else { "exact" }));
        }
        if self.kv_q8_layers != 0 {
            let layers = crate::config::Tuning::kv_layer_list(self.kv_q8_layers as u32);
            flags.push(format!("--tune kv-layers={layers}"));
        }
        if let Some(chunks) = self.split_chunks {
            flags.push(format!("--tune split-chunks={chunks}"));
        }
        if let Some(bits) = self.routed_margin_floor {
            let floor = f32::from_bits(bits);
            flags.push(format!("--tune routed-margin-floor={floor}"));
        }
        if let Some(digits) = self.strict_digits {
            flags.push(format!("--tune strict-digits={digits}"));
        }
        if let Some(decoder) = &self.image_decoder {
            flags.push(format!("image decoder: {decoder}"));
        }
        flags
    }
}

/// The attention and projection kinds of a plan's `prefill` (a
/// `kernels::PrefillPlan`), as [`Kernels::attention`] and
/// [`Kernels::projection`] name them.
fn prefill_kinds(prefill: &Value) -> Option<(String, String)> {
    let attention = match prefill.get("attention")?.as_str()? {
        "avx2" | "avx512-wide" => "fp32",
        "avx2-static" | "avx512-wide-static" => "fp32-static",
        other => other,
    };
    let projection = match prefill.get("projection")?.as_str()? {
        "panel-bf16" => "bf16",
        "panel-i16-vnni" | "panel-i16-avx2" => "i16",
        _ => "fp32",
    };
    Some((attention.to_owned(), projection.to_owned()))
}

/// How a resume warning names an attention kind; none for the FP32 tiles.
fn attention_flag(attention: &str) -> Option<String> {
    match attention {
        "fp32" => None,
        "bf16" => Some("BF16 attention".to_owned()),
        other => Some(format!("{other} attention")),
    }
}

/// How a resume warning names a projection kind; none for FP32.
fn projection_flag(projection: &str) -> Option<String> {
    match projection {
        "bf16" => Some("BF16 projections".to_owned()),
        "i16" => Some("INT16 projections".to_owned()),
        _ => None,
    }
}

fn margin_floor_bits(value: Option<&Value>) -> Option<u32> {
    value
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .filter(|&v| v.is_finite() && v > 0.0)
        .map(f32::to_bits)
}

fn strict_digit_threshold(value: Option<&Value>) -> Option<u32> {
    value
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
}

fn has_w4_weights(mode: Option<&str>, precision: Option<&str>) -> bool {
    match mode {
        Some(mode) => mode == Mode::W4.label(),
        // A cache override can leave Int4 weights without a product mode.
        None => precision
            .and_then(Profile::parse)
            .is_some_and(|profile| profile.weights == Weights::Int4),
    }
}

/// How a page ran, as far as `--resume` compares records with a run.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Run {
    /// Mode label the page started in (`"exact"`, `"near-exact"`, `"fast"`, or `"w4"`).
    pub mode: Option<String>,
    /// The weights the page ran with: for an escalated record, the fast
    /// attempt's (`escalated_from.precision`), since its near-exact rerun
    /// ran in near-exact mode on purpose. `None` for a record that does not
    /// name them, including an escalated record written before they were
    /// recorded, whose weights then match any run.
    pub precision: Option<String>,
    /// The SHA-256 of the source checkpoint (`plan.weights_sha256`).
    pub weights_sha256: Option<String>,
    /// Packed tensor payload digest. W4 packs of one overlay can differ.
    pub packed_tensors_sha256: Option<String>,
    /// The digest of the GPTQ or QAT overlay the weights came from
    /// (`plan.overlay_sha256`): `None` for round-to-nearest 8-bit weights
    /// and for the 16-bit and FP32 profiles.
    pub overlay: Option<String>,
    /// `--max-dimension auto` (the record has a `route`).
    pub routed: bool,
    /// The options the run asked for; `None` for a record without readable
    /// `options`, which matches no run.
    pub settings: Option<Settings>,
    /// The runner's token-changing choices (the near-exact rerun's for an
    /// escalated record); `None` for a plan without them.
    pub kernels: Option<Kernels>,
    /// The record is an escalated one (it has an `escalated_from`): its
    /// `kernels` are a near-exact rerun's, which a fast run's 16-bit body
    /// reaches with FP32 prefill projections and the run's
    /// [`Kernels::escalation_attention`], or its attention where it has none.
    pub escalated: bool,
    /// Whether the current run requests `--escalate`. Records describe an
    /// actual rerun with `escalated`, not their run's requested policy.
    pub escalate: bool,
    /// For an escalated record, the attention and projection kinds (as
    /// [`Kernels`] names them) of its fast attempt's prefill
    /// (`escalated_from.prefill`), which the resumed run's must equal: a
    /// fast run with other prefill kernels would have reached the page
    /// otherwise. `None` for a record written before they were recorded,
    /// which matches any run's.
    pub attempt_prefill: Option<(String, String)>,
    /// Final mode that completed an escalated record (outer `record["mode"]`,
    /// e.g. `"fast"` or `"near-exact"`), set only when `escalated` is true.
    pub final_mode: Option<String>,
    /// The primary attempt's confidence floor (bits) and strict-digit count.
    /// Absent for records written before both thresholds were recorded.
    pub attempt_thresholds: Option<(Option<u32>, Option<u32>)>,
    /// Fast availability when the record started in W4 and took a reread.
    pub attempt_fast_available: Option<bool>,
    /// Fast availability and NearExact KV mask for the requested W4 reread.
    pub w4_rereads: Option<(bool, u32)>,
}

impl Run {
    /// Attach the source checkpoint digest (`Resolved::weights_sha256`).
    pub fn with_weights_sha256(mut self, weights_sha256: Option<&str>) -> Self {
        self.weights_sha256 = weights_sha256.map(str::to_owned);
        self
    }

    /// Attach the packed tensor digest when the run uses W4 weights.
    pub fn with_packed_tensors_sha256(mut self, digest: Option<&str>) -> Self {
        if has_w4_weights(self.mode.as_deref(), self.precision.as_deref()) {
            self.packed_tensors_sha256 = digest.map(str::to_owned);
        }
        self
    }

    /// Attach the available W4 rereads and the NearExact reread's Q8 layer mask.
    pub fn with_w4_rereads(mut self, fast_available: bool, near_kv_q8_layers: u32) -> Self {
        self.w4_rereads = Some((fast_available, near_kv_q8_layers));
        self
    }

    /// Whether a record that ran as `self` could have come from `run`.
    pub(super) fn matches(&self, run: &Run) -> bool {
        let weights_match = match (&self.weights_sha256, &run.weights_sha256) {
            (Some(a), Some(b)) => a == b,
            (None, Some(b)) => b == crate::config::WEIGHTS_SHA256,
            _ => true,
        };
        self.mode == run.mode
            && (!self.escalated || run.escalate)
            && self.attempt_fast_available.is_none_or(|was_available| {
                run.w4_rereads
                    .is_some_and(|(is_available, _)| was_available == is_available)
            })
            && self.routed == run.routed
            && weights_match
            && self.packed_tensors_sha256 == run.packed_tensors_sha256
            && self
                .precision
                .as_ref()
                .is_none_or(|precision| Some(precision) == run.precision.as_ref() && self.overlay == run.overlay)
            && self.settings.is_some()
            && self.settings == run.settings
            && self.attempt_prefill.as_ref().is_none_or(|(attention, projection)| {
                run.kernels
                    .as_ref()
                    .is_some_and(|kernels| (&kernels.attention, &kernels.projection) == (attention, projection))
            })
            && self.attempt_thresholds.is_none_or(|thresholds| {
                run.kernels
                    .as_ref()
                    .is_some_and(|kernels| (kernels.routed_margin_floor, kernels.strict_digits) == thresholds)
            })
            && self.kernels.as_ref().is_none_or(|kernels| {
                let mut expected = run.kernels.clone();
                if let Some(expected) = &mut expected {
                    // The escalation attention changes only the pages a run
                    // escalates, and a record's own value describes reruns
                    // it did not make, so the field itself is never
                    // compared.
                    let rerun =
                        std::mem::replace(&mut expected.escalation_attention, kernels.escalation_attention.clone());
                    if self.escalated {
                        // Escalated reruns execute unrouted stock Fast/NearExact models,
                        // where Pass-1 `routed_margin_floor` and W4 `strict_digits` do not apply.
                        expected.routed_margin_floor = kernels.routed_margin_floor;
                        expected.strict_digits = kernels.strict_digits;
                        if self.final_mode.as_deref() == Some("fast") && run.mode.as_deref() == Some("w4") {
                            // Rung 1 (Fast) of the W4 ladder shares W4's BF16
                            // attention and INT16 projections, while W4 QAT's
                            // `kv_q8_layers` does not apply to Fast's Q8 cache.
                            expected.kv_q8_layers = 0;
                        } else {
                            // Escalation shares the run's configuration, but its
                            // 16-bit body cannot use fast/w4 mode's BF16 attention
                            // (online or static softmax) or INT16 projections.
                            if let Some(rerun) = rerun {
                                expected.attention = rerun;
                            }
                            expected.projection = "fp32".to_owned();
                            if run.mode.as_deref() == Some("w4") {
                                expected.kv_q8_layers = run.w4_rereads.map_or(0, |(_, mask)| u64::from(mask));
                            }
                        }
                    }
                }
                Some(kernels) == expected.as_ref()
            })
    }
}

impl std::fmt::Display for Run {
    /// `fast (w8-body-kv-q8, overlay 0123456789ab, --max-dimension auto)`,
    /// or `escalated from fast`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut details = Vec::new();
        details.extend(self.precision.clone());
        if let Some(sha) = self
            .weights_sha256
            .as_deref()
            .filter(|&w| w != crate::config::WEIGHTS_SHA256)
        {
            let short: String = sha.chars().take(12).collect();
            details.push(format!("weights {short}"));
        }
        if let Some(overlay) = &self.overlay {
            // The first 12 characters: a digest read back from a record is
            // hex, unless the file was edited.
            let short: String = overlay.chars().take(12).collect();
            details.push(format!("overlay {short}"));
        } else if self
            .precision
            .as_deref()
            .is_some_and(|precision| precision.starts_with("w8"))
        {
            details.push("round-to-nearest".to_owned());
        }
        if let Some(digest) = &self.packed_tensors_sha256 {
            let short: String = digest.chars().take(12).collect();
            details.push(format!("packed tensors {short}"));
        }
        match &self.settings {
            Some(settings) => details.extend(settings.flags()),
            None => {
                details.push("no options".to_owned());
                if self.routed {
                    details.push("--max-dimension auto".to_owned());
                }
            }
        }
        details.extend(self.kernels.iter().flat_map(Kernels::flags));
        if let Some((attention, projection)) = &self.attempt_prefill {
            let kernels: Vec<String> = attention_flag(attention)
                .into_iter()
                .chain(projection_flag(projection))
                .collect();
            details.push(if kernels.is_empty() {
                "fast attempt: FP32 prefill".to_owned()
            } else {
                format!("fast attempt: {}", kernels.join(" and "))
            });
        }
        if self.mode.as_deref() == Some("w4")
            && let Some(mode) = &self.final_mode
        {
            details.push(format!("reread in {mode}"));
        }
        if let Some(available) = self
            .w4_rereads
            .map(|(available, _)| available)
            .or(self.attempt_fast_available)
        {
            details.push(
                if available {
                    "Fast available"
                } else {
                    "Fast unavailable"
                }
                .to_owned(),
            );
        }
        if self.escalated {
            write!(f, "escalated from ")?;
        }
        write!(f, "{}", self.mode.as_deref().unwrap_or("no mode"))?;
        if !details.is_empty() {
            write!(f, " ({})", details.join(", "))?;
        }
        Ok(())
    }
}

/// What an existing output file holds ([`scan_output`]).
#[derive(Debug, Default, PartialEq)]
pub struct Existing {
    /// Inputs, as given, that have a successful record.
    pub done: HashSet<String>,
    /// Successful records by how they ran; an escalated record counts
    /// under the mode it started in.
    pub runs: BTreeMap<Run, usize>,
    /// Bytes of the file when [`read_output`] read it; zero for text that
    /// [`scan_output`] was given, and for output that is not a regular file.
    pub len: usize,
    /// Bytes to keep: all but a last record that a crash cut short.
    pub keep: usize,
    /// Bytes of that cut record.
    pub cut: usize,
    /// The kept text ends without a newline.
    pub unterminated: bool,
    /// The number (from 1) of the first line that is not a record (a JSON
    /// object with a `path`): a file that holds one is not an output, and
    /// is not appended to.
    pub foreign: Option<usize>,
    /// Successful fast-mode or w4-mode records that would escalate under
    /// `--escalate` (repetition stops, or W4 `strict_digits` / `premature_eos`
    /// records) and that were not reread in a higher mode.
    pub unescalated: usize,
    /// Subset of `unescalated` originating from `w4` mode, for accurate messaging.
    pub unescalated_w4: usize,
    /// Subset of `unescalated` triggered on W4 `eos` records (`strict_digits` or `premature_eos`).
    pub unescalated_eos: usize,
}

/// Whether an unescalated `Mode::W4` `Eos` JSON record would trigger `--escalate`
/// via optical `expected_min_chars` or `strict_digits` low-margin digit counts.
fn w4_eos_record_would_escalate(record: &Map<String, Value>) -> bool {
    let text_str = record.get("text").and_then(Value::as_str).unwrap_or_default();
    let route = record.get("route");
    let expected_min_chars = route.and_then(|r| r.get("expected_min_chars")).and_then(Value::as_u64);
    let digits = record
        .get("low_margin_digits")
        .and_then(Value::as_u64)
        .and_then(|d| u32::try_from(d).ok());
    let threshold = record
        .get("plan")
        .and_then(|p| p.get("tuning"))
        .and_then(|t| t.get("strict_digits"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(10);
    let margin64 = route
        .and_then(|r| r.get("margin64"))
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    crate::runner::escalate::w4_eos_needs_escalation(
        text_str,
        expected_min_chars,
        margin64,
        Some(threshold),
        digits,
        || {
            let out_toks = record.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            text_str.contains("<table") || (out_toks >= 96 && text_str.bytes().filter(u8::is_ascii_digit).count() >= 24)
        },
    )
}

impl Existing {
    /// Count `record` when it is a successful record; false when it is not a
    /// record at all.
    fn add(&mut self, record: &Map<String, Value>) -> bool {
        let Some(path) = record.get("path").and_then(Value::as_str) else {
            return false;
        };
        if !record.contains_key("text") || record.contains_key("error") {
            return true;
        }
        self.done.insert(path.to_owned());
        let plan = record.get("plan");
        let attempt = record.get("escalated_from");
        // An escalated record belongs to its fast attempt. Missing weights
        // in an old attempt stay missing, so they match any run's weights.
        let original = |key: &str| attempt.map_or_else(|| record.get(key), |attempt| attempt.get(key));
        let mode = original("mode").and_then(Value::as_str);
        let precision = original("precision").and_then(Value::as_str);
        let text = |value: Option<&Value>| value.and_then(Value::as_str).map(str::to_owned);
        if attempt.is_none() && matches!(mode, Some("fast" | "w4")) {
            let reason = record.get("finish_reason").and_then(Value::as_str);
            if reason == Some("repetition") {
                self.unescalated += 1;
                if mode == Some("w4") {
                    self.unescalated_w4 += 1;
                }
            } else if mode == Some("w4") && reason == Some("eos") && w4_eos_record_would_escalate(record) {
                self.unescalated += 1;
                self.unescalated_w4 += 1;
                self.unescalated_eos += 1;
            }
        }
        let settings = record
            .get("options")
            .and_then(|options| GenerationOptions::deserialize(options).ok())
            .map(|options| Settings::from(&options));
        let weights_sha256 = attempt.map_or_else(
            || plan.and_then(|plan| plan.get("weights_sha256")),
            |attempt| attempt.get("weights_sha256"),
        );
        let packed_tensors_sha256 = attempt.map_or_else(
            || plan.and_then(|plan| plan.get("packed_tensors_sha256")),
            |attempt| attempt.get("packed_tensors_sha256"),
        );
        let overlay = attempt.map_or_else(
            || plan.and_then(|plan| plan.get("overlay_sha256")),
            |attempt| attempt.get("overlay_sha256"),
        );
        let escalated = attempt.is_some();
        let final_mode = escalated.then(|| text(record.get("mode"))).flatten();
        let attempt_fast_available = (mode == Some("w4"))
            .then(|| {
                if final_mode.as_deref() == Some("fast") {
                    Some(true)
                } else {
                    attempt.and_then(|a| a.get("fast_available")).and_then(Value::as_bool)
                }
            })
            .flatten();
        let attempt_thresholds = attempt
            .filter(|a| a.get("strict_digits").is_some() && a.get("routed_margin_floor").is_some())
            .map(|a| {
                (
                    margin_floor_bits(a.get("routed_margin_floor")),
                    strict_digit_threshold(a.get("strict_digits")),
                )
            });
        let run = Run {
            mode: mode.map(str::to_owned),
            precision: precision.map(str::to_owned),
            weights_sha256: text(weights_sha256),
            packed_tensors_sha256: has_w4_weights(mode, precision)
                .then(|| text(packed_tensors_sha256))
                .flatten(),
            overlay: text(overlay),
            routed: record.get("route").is_some_and(|route| !route.is_null()),
            settings,
            kernels: plan.and_then(Kernels::from_plan),
            escalated,
            escalate: false,
            attempt_prefill: attempt
                .and_then(|attempt| attempt.get("prefill"))
                .and_then(prefill_kinds),
            final_mode,
            attempt_thresholds,
            attempt_fast_available,
            w4_rereads: None,
        };
        *self.runs.entry(run).or_default() += 1;
        true
    }
}

/// How the page of `record` ran, as [`scan_output`] reads a successful
/// record; `None` for anything else.
pub(super) fn record_run(record: &Map<String, Value>) -> Option<Run> {
    let mut existing = Existing::default();
    existing.add(record);
    existing.runs.into_keys().next()
}

/// Read an output file's text: every successful record (a line with `path`
/// and `text` and no `error`), and how to append after it. JSON escapes NUL,
/// so a line holding a raw NUL byte is damage, what a power loss leaves in
/// place of data that was never written: a record after leading NULs counts,
/// and any other such line is skipped, so the pages of the records it
/// replaced run again; a file with damaged lines and no record is not an
/// output. A last line without its newline that is not valid JSON but could
/// be the start of a record (`starts_like_a_record`, NULs around it
/// aside) was cut short by a crash and is dropped; any other last line
/// without its newline is kept and gets one, or is not a record. A byte
/// order mark (an editor's) is kept and skipped.
pub fn scan_output(text: &str) -> Existing {
    let mut existing = Existing::default();
    let bom = if text.starts_with('\u{feff}') {
        '\u{feff}'.len_utf8()
    } else {
        0
    };
    let mut start = bom;
    let (mut records, mut damaged) = (0, None);
    for (number, piece) in (1..).zip(text[bom..].split_inclusive('\n')) {
        let line = piece.trim_end_matches(['\n', '\r']);
        let nul = line.contains('\0');
        let record = match serde_json::from_str::<Value>(line.trim_start_matches('\0')) {
            Ok(Value::Object(record)) if existing.add(&record) => {
                records += 1;
                true
            }
            Err(_) if !piece.ends_with('\n') && starts_like_a_record(line.trim_matches('\0')) => {
                existing.cut = piece.len();
                break;
            }
            _ if nul => {
                damaged = damaged.or(Some(number));
                true
            }
            _ => line.trim().is_empty(),
        };
        if !record {
            existing.foreign = existing.foreign.or(Some(number));
        }
        start += piece.len();
    }
    if records == 0
        && let Some(line) = damaged
    {
        existing.foreign = Some(existing.foreign.map_or(line, |foreign| foreign.min(line)));
    }
    existing.keep = start;
    existing.unterminated = start > bom && !text[..start].ends_with('\n');
    existing
}

/// Whether `text` could be the start of a line that [`super::record_line`]
/// writes: it opens with `{"path":` (or is a start of that), holds none of
/// the control characters JSON escapes (below U+0020), and fails to parse
/// only for want of more input (also once a digit is added, for a number
/// cut after its `.`, `e` or `-`). Only such a last line is taken for a
/// record cut short, so that another file given as `--records` (one holding
/// NaN, a trailing comma, two objects) is refused, not truncated.
fn starts_like_a_record(text: &str) -> bool {
    const START: &str = "{\"path\":";
    let cut = |text: &str| matches!(serde_json::from_str::<Value>(text), Err(error) if error.is_eof());
    (text.starts_with(START) || START.starts_with(text))
        && !text.contains(|c: char| c < ' ')
        && (cut(text) || cut(&format!("{text}0")))
}

/// Open `path` for appending records, creating it, after reading what it
/// holds ([`scan_output`]): a record cut short by a crash is removed and a
/// last line without its newline gets one, so new records start on a line
/// of their own. A crash can cut a record inside a multi-byte character; any
/// other invalid UTF-8 is an error. Only a regular file is read: anything
/// else (`/dev/stdout`, a pipe) is written to as it is, holding nothing, and
/// a directory is refused by its type, not by a failed open (which reads
/// differently on Windows).
pub fn open_output(path: &Path) -> Result<(File, Existing)> {
    let existing = read_output(path)?;
    let file = open_output_checked(path, &existing, |_| Ok(()))?;
    Ok((file, existing))
}

/// Open `path` for appending records, as [`open_output`] does, but from the
/// `existing` that [`read_output`] returned for it earlier, so that a run
/// parses the file once and its count of what is left and the repair agree.
/// `check` validates the remaining inputs against `existing` before the file
/// is created or repaired. A repair of a cut last record fails when the file
/// is no longer the length that was read, which would otherwise remove what
/// another process appended since.
pub fn open_output_checked(
    path: &Path,
    existing: &Existing,
    check: impl FnOnce(&Existing) -> Result<()>,
) -> Result<File> {
    ensure!(!path.is_dir(), "the records file {} is a directory", path.display());
    check(existing)?;
    if !is_file_or_missing(path) {
        return OpenOptions::new()
            .append(true)
            .open(path)
            .with_context(|| format!("opening the records file {}", path.display()));
    }
    if existing.keep < existing.len {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .with_context(|| format!("removing the cut last record of {}", path.display()))?;
        let now = file
            .metadata()
            .with_context(|| format!("removing the cut last record of {}", path.display()))?
            .len();
        ensure!(
            now == existing.len as u64,
            "{} changed while the run was starting; run it again",
            path.display()
        );
        file.set_len(existing.keep as u64)
            .with_context(|| format!("removing the cut last record of {}", path.display()))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening the records file {}", path.display()))?;
    if existing.unterminated {
        file.write_all(b"\n")?;
    }
    Ok(file)
}

/// What the output at `path` holds ([`scan_output`]), read without changing
/// it: nothing when it does not exist yet or is not a regular file.
/// `run --resume` reads it before the model loads to check only the inputs
/// that still need a record, and opens the file from the result
/// ([`open_output_checked`]).
pub fn read_output(path: &Path) -> Result<Existing> {
    if !is_file_or_missing(path) {
        return Ok(Existing::default());
    }
    read_existing(path)
}

/// What the output at `path` holds (none when it does not exist yet), with
/// its length. A crash can cut a record inside a multi-byte character;
/// any other invalid UTF-8 is an error, and so is a line that is not a
/// record: such a file (an input list, notes, an image) is not an output.
fn read_existing(path: &Path) -> Result<Existing> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error).with_context(|| format!("reading the records file {}", path.display())),
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(text) => text,
        // A cut character at the very end: the valid part ends inside the last line.
        Err(error) if error.error_len().is_none() => std::str::from_utf8(&bytes[..error.valid_up_to()])?,
        Err(_) => bail!("{} is not a UTF-8 JSON-lines file", path.display()),
    };
    let mut existing = scan_output(text);
    existing.len = bytes.len();
    if let Some(line) = existing.foreign {
        bail!(
            "{}: its line {line} is not a record (a JSON object with a \"path\"), so records are not appended to it",
            path.display()
        );
    }
    Ok(existing)
}

/// Whether `path` is a regular file or does not exist yet (the output
/// `--resume` can read).
pub fn is_file_or_missing(path: &Path) -> bool {
    match std::fs::metadata(path) {
        Ok(metadata) => metadata.is_file(),
        Err(_) => true,
    }
}

/// This run as [`Run`] compares it with records: `mode`, `precision`, the
/// overlay digest of its weights, its generation `options` and its
/// runner's `kernels`, and whether it requests `--escalate`.
pub fn this_run(
    mode: Option<Mode>,
    precision: &str,
    overlay: Option<&str>,
    options: &GenerationOptions,
    kernels: Option<Kernels>,
    escalate: bool,
) -> Run {
    Run {
        mode: mode.map(|mode| mode.label().to_owned()),
        precision: Some(precision.to_owned()),
        weights_sha256: None,
        packed_tensors_sha256: None,
        overlay: overlay.map(str::to_owned),
        routed: options.route,
        settings: Some(Settings::from(options)),
        kernels,
        // A run escalates pages; it never is an escalation itself.
        escalated: false,
        escalate,
        attempt_prefill: None,
        final_mode: None,
        attempt_thresholds: None,
        attempt_fast_available: None,
        w4_rereads: None,
    }
}

/// A warning for a `--resume --escalate` run whose records hold fast-mode or
/// w4-mode records eligible for escalation that were not reread: their pages
/// count as done, so this run does not reread them.
pub fn escalation_warning(existing: &Existing) -> Option<String> {
    (existing.unescalated > 0).then(|| {
        let label = match (existing.unescalated - existing.unescalated_w4, existing.unescalated_w4) {
            (_, 0) => "fast-mode",
            (0, _) => "w4-mode",
            _ => "fast/w4-mode",
        };
        if existing.unescalated_eos == 0 {
            format!(
                "the records file holds {} {label} records that the repetition stop ended and that were not \
                 reread in near-exact mode; --resume skips their pages, --escalate does not reach them",
                existing.unescalated
            )
        } else {
            format!(
                "the records file holds {} {label} records eligible for escalation that were not reread; \
                 --resume skips their pages, --escalate does not reach them",
                existing.unescalated
            )
        }
    })
}

/// A warning when successful records in the output ran otherwise than
/// `this` run (another mode, precision, overlay, routing, size bounds,
/// output cap, margin crop, repetition stop, exp, prefill rounding, decode
/// chunking, image decoder or escalation):
/// `--resume` skips their pages, it does not reread them.
pub fn resume_warning(existing: &Existing, this: &Run) -> Option<String> {
    let others: Vec<String> = existing
        .runs
        .iter()
        .filter(|(run, _)| !run.matches(this))
        // "1 in fast (…)", but "1 escalated from fast (…)", which reads as
        // the sentence it is part of.
        .map(|(run, count)| match run.escalated {
            false => format!("{count} in {run}"),
            true => format!("{count} {run}"),
        })
        .collect();
    (!others.is_empty()).then(|| {
        let escalated = existing.runs.keys().any(|run| run.escalated && !run.matches(this));
        let rerun = if escalated && !this.escalate && matches!(this.mode.as_deref(), Some("fast" | "w4")) {
            " (--escalate is off)".to_owned()
        } else {
            escalated
                .then(|| this.kernels.as_ref()?.escalation_attention.as_ref())
                .flatten()
                .map(|attention| format!(" ({attention} attention for escalated pages)"))
                .unwrap_or_default()
        };
        format!(
            "the records file holds records that ran otherwise than this run, {this}{rerun}: {}; \
             --resume skips their pages, it does not reread them",
            others.join(", ")
        )
    })
}

#[cfg(test)]
mod tests;

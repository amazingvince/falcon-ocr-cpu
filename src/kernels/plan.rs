//! The prefill plan: which projection and attention kernels a body and CPU
//! get, and the labels the plan reports them under.

use super::{Simd, VectorIsa, bf16_available, bf16_static_available, wide_attention};

/// Prefill projection kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillProjection {
    /// FP32 GEMM (the `gemm` crate) over FP32 weights.
    GemmF32,
    /// Quantized codes dequantized into FP32 panels, 16-lane AVX-512F tiles
    /// (bitwise identical to [`Self::PanelAvx2`]).
    PanelAvx512,
    /// Quantized codes dequantized into FP32 panels, AVX2/FMA tiles.
    PanelAvx2,
    /// The same 8-lane FP32 panels on AArch64 NEON.
    PanelNeon,
    /// 8-bit or 4-bit codes into INT16 panels, INT16 activations, AVX512-VNNI
    /// (`panel_i16`).
    PanelI16Vnni,
    /// The INT16 panels on AVX2, bitwise the same as `PanelI16Vnni`.
    PanelI16Avx2,
    /// 8-bit codes into INT8 panels with biased-`u8` INT8 activations via
    /// AVX512-VNNI `vpdpbusd` (`panel_i8`, 64 MACs/cyc/core) for `QKV`/`WO`/`W13`,
    /// falling back to `panel_i16` on `W2` and mixed `W4G32` layers.
    PanelI8Vnni,
}

/// Prefill attention kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillAttention {
    /// Portable scalar FP32 attention.
    Scalar,
    /// 8-lane FP32 tiles.
    Avx2,
    /// [`Self::Avx2`] with the static-shift softmax (16-bit bodies by
    /// default, `Tuning::prefill_softmax_fp32`), bitwise
    /// [`Self::Avx512WideStatic`].
    Avx2Static,
    /// 16-lane FP32 tiles.
    Avx512Wide,
    /// [`Self::Avx512Wide`] with the static-shift softmax.
    Avx512WideStatic,
    /// BF16 keys and values, AVX512-BF16 dot products.
    Bf16,
    /// [`Self::Bf16`] with the static-shift softmax
    /// (`PrefillSoftmax::Static`).
    Bf16Static,
    /// AArch64 NEON FP32 attention tiles.
    Neon,
}

impl PrefillAttention {
    /// The softmax of the BF16 kernels; `None` for the FP32 tiles.
    pub fn bf16_softmax(self) -> Option<crate::config::PrefillSoftmax> {
        use crate::config::PrefillSoftmax;
        match self {
            Self::Bf16 => Some(PrefillSoftmax::Online),
            Self::Bf16Static => Some(PrefillSoftmax::Static),
            Self::Scalar | Self::Avx2 | Self::Avx2Static | Self::Avx512Wide | Self::Avx512WideStatic | Self::Neon => {
                None
            }
        }
    }

    /// The softmax of the FP32 tiles: static for the `-static` FP32
    /// kernels, online otherwise, including where a BF16 kernel's call
    /// falls back to the FP32 tiles.
    pub fn fp32_softmax(self) -> crate::config::PrefillSoftmax {
        use crate::config::PrefillSoftmax;
        match self {
            Self::Avx2Static | Self::Avx512WideStatic => PrefillSoftmax::Static,
            Self::Scalar | Self::Avx2 | Self::Avx512Wide | Self::Bf16 | Self::Bf16Static | Self::Neon => {
                PrefillSoftmax::Online
            }
        }
    }
}

/// The prefill kernels a body and CPU get.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PrefillPlan {
    /// Selected prefill linear projection kernel.
    pub projection: PrefillProjection,
    /// Selected prefill attention kernel.
    pub attention: PrefillAttention,
}

impl PrefillPlan {
    /// The softmaxes of one prefill call: the BF16 kernel's (`None` without
    /// BF16 attention) and the FP32 tiles', as planned where the plan's
    /// kernels run (`panel`), else none and the online softmax (traces,
    /// linear-input captures and prefills of at most 12 rows).
    pub fn softmaxes(&self, panel: bool) -> (Option<crate::config::PrefillSoftmax>, crate::config::PrefillSoftmax) {
        match panel {
            true => (self.attention.bf16_softmax(), self.attention.fp32_softmax()),
            false => (None, crate::config::PrefillSoftmax::Online),
        }
    }
}

impl std::fmt::Display for PrefillProjection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::GemmF32 => "gemm-f32",
            Self::PanelAvx512 => "panel-avx512",
            Self::PanelAvx2 => "panel-avx2",
            Self::PanelNeon => "panel-neon",
            Self::PanelI16Vnni => "panel-i16-vnni",
            Self::PanelI16Avx2 => "panel-i16-avx2",
            Self::PanelI8Vnni => "panel-i8-vnni",
        })
    }
}

impl std::fmt::Display for PrefillAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx2Static => "avx2-static",
            Self::Avx512Wide => "avx512-wide",
            Self::Avx512WideStatic => "avx512-wide-static",
            Self::Bf16 => "bf16",
            Self::Bf16Static => "bf16-static",
            Self::Neon => "neon",
        })
    }
}

/// The prefill kernels for a body of `body_bits` (`Model::body_bits`: `None`
/// for FP32), with or without matrices the INT16 panels cannot hold
/// (`i16_misfit`, `Model::i16_misfit`: codes other than W8 in groups of 64 or
/// W4 asymmetric in groups of 32 unpacked to 10-bit `W10_QMAX = 1020` codes,
/// outputs not divisible by 32, or inputs not divisible by 64),
/// on this CPU with the `simd` backend and the `tuning` knobs
/// `prefill_bf16`, `prefill_projections`, `prefill_softmax` and
/// `prefill_softmax_fp32`: the single predicate set behind
/// `Model::forward_layers` and `auto::Resolved`. By default a 4-bit or 8-bit
/// body that the INT16 panels hold takes the INT16 projections on x86 CPUs with
/// AVX2 (VNNI under the `auto` backend where the CPU has it), and its BF16
/// attention takes the static-shift softmax where the CPU also has
/// AVX512BW; 16-bit and FP32 bodies never take either. The FP32 tiles of a
/// 16-bit body take the static-shift softmax (`avx2-static`,
/// `avx512-wide-static`) on x86 unless `prefill_softmax_fp32` asks for the
/// online one; those of a 4-bit or 8-bit body (where it has no BF16 attention)
/// only when it asks for the static one, and those of an FP32 body never. Only
/// the `auto` backend takes the AVX-512 paths (wide FP32 tiles, and BF16
/// attention and VNNI for 4-bit and 8-bit bodies). `avx2` selects the narrower
/// attention tiles and AVX2 panels. FP32 GEMM dispatches inside the `gemm`
/// crate.
/// Traces, linear-input captures and prefills of at most 12 rows take the
/// FP32 path with the online softmax regardless.
pub fn prefill_plan(
    body_bits: Option<u32>,
    i16_misfit: bool,
    simd: Simd,
    tuning: &crate::config::Tuning,
) -> PrefillPlan {
    use crate::config::{PrefillBf16, PrefillProjections, PrefillSoftmax};
    let (prefill_bf16, softmax) = (tuning.prefill_bf16, tuning.prefill_softmax);
    let panel = body_bits.is_some() && VectorIsa::for_simd(simd).is_some();
    // The near-exact-softmax-gate-v1 budget qualified the static softmax
    // for 16-bit bodies (near-exact mode); fast mode's FP32 fallback was not
    // gated and keeps the online one, and exact mode's FP32 body keeps the
    // reference's online softmax (`panel` is false for it).
    let fp32_softmax = tuning.prefill_softmax_fp32.unwrap_or(match body_bits {
        Some(16) => PrefillSoftmax::Static,
        _ => PrefillSoftmax::Online,
    });
    let static_fp32 = panel && fp32_softmax == PrefillSoftmax::Static;
    // 4-bit (W4 QAT, groups of 32) and 8-bit (fast mode, groups of 64) bodies
    // run the prefill projections with INT16 activations and the attention in
    // BF16 where the CPU has AVX512-BF16 (`attention_prefill_bf16`). Matrices
    // that do not fit INT16 panels (e.g. 8-bit groups of 32) keep FP32
    // projection panels (`QuantLinear::prefill` asserts as much).
    let bf16_attention = panel && matches!(body_bits, Some(4 | 8)) && simd == Simd::Auto && bf16_available();
    let i8_vnni = panel
        && matches!(body_bits, Some(4 | 8))
        && !i16_misfit
        && tuning.prefill_projections == PrefillProjections::I8;
    let i16 = panel
        && matches!(body_bits, Some(4 | 8))
        && !i16_misfit
        && matches!(
            tuning.prefill_projections,
            PrefillProjections::I16 | PrefillProjections::I8
        );
    let projection = if !panel {
        PrefillProjection::GemmF32
    } else if i8_vnni && let Some(isa) = i8_projection(simd) {
        isa
    } else if i16 && let Some(isa) = i16_projection(simd) {
        isa
    } else if wide_attention(simd) {
        PrefillProjection::PanelAvx512
    } else if simd.resolved() == Simd::Neon {
        PrefillProjection::PanelNeon
    } else {
        PrefillProjection::PanelAvx2
    };
    let attention = if bf16_attention && prefill_bf16 != PrefillBf16::Off {
        // The static kernel interleaves its probabilities with AVX512BW.
        if softmax == PrefillSoftmax::Static && bf16_static_available() {
            PrefillAttention::Bf16Static
        } else {
            PrefillAttention::Bf16
        }
    } else if wide_attention(simd) {
        if static_fp32 {
            PrefillAttention::Avx512WideStatic
        } else {
            PrefillAttention::Avx512Wide
        }
    } else {
        match simd.resolved() {
            Simd::Scalar => PrefillAttention::Scalar,
            Simd::Avx2 if static_fp32 => PrefillAttention::Avx2Static,
            Simd::Avx2 => PrefillAttention::Avx2,
            Simd::Neon => PrefillAttention::Neon,
            Simd::Auto => unreachable!("resolved"),
        }
    };
    PrefillPlan { projection, attention }
}

/// The INT8 `vpdpbusd` projection kernel for backend `simd`: available only
/// under `auto` on x86-64 CPUs with AVX512-VNNI.
fn i8_projection(simd: Simd) -> Option<PrefillProjection> {
    #[cfg(target_arch = "x86_64")]
    {
        if simd == Simd::Auto && super::kernel_isa().avx512vnni {
            Some(PrefillProjection::PanelI8Vnni)
        } else {
            None
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = simd;
        None
    }
}

/// The INT16 projection kernel for backend `simd` on this CPU: VNNI for
/// `auto` where AVX512-VNNI exists, else AVX2; `None` without AVX2 (and off
/// x86).
fn i16_projection(simd: Simd) -> Option<PrefillProjection> {
    #[cfg(target_arch = "x86_64")]
    {
        let isa = super::kernel_isa();
        if simd == Simd::Auto && isa.avx512vnni {
            Some(PrefillProjection::PanelI16Vnni)
        } else if simd.resolved() == Simd::Avx2 && isa.avx2 {
            Some(PrefillProjection::PanelI16Avx2)
        } else {
            None
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = simd;
        None
    }
}

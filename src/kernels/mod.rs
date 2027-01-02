//! CPU operators for the FP32 Falcon-OCR execution graph.
//!
//! Shapes are checked at these safe entry points, before entering SIMD/GEMM code.
//! Every parallel operation uses the caller's current Rayon pool. A `Runner` can
//! therefore bound all of these operators with one `ThreadPool::install` call.
//! The local tests establish operator accuracy; they do not establish GPU parity.

use rayon::prelude::*;

mod attention;
mod linear_bf16;
pub(crate) use linear_bf16::linear_bf16;
/// Exponential kernels, including a platform-expf-equivalent softmax path.
pub(crate) mod exp;
mod panels;
mod plan;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::values as test_values;

pub(crate) use attention::{
    Bf16Kv, attention_prefill_bf16, attention_prefill_bf16_converted, attention_with, prefill_bf16_only_available,
    prefill_bf16_rows_available, store_prefill_bf16_row_pair,
};
pub use attention::{CompactKv, Geometry, PrefillOptions, attention, attention_with_simd};
#[cfg(target_arch = "x86_64")]
pub(crate) use exp as vexp;
pub(crate) use panels::panel as panel_gemm;
#[cfg(target_arch = "x86_64")]
pub(crate) use panels::panel_i8;
#[cfg(target_arch = "x86_64")]
pub(crate) use panels::panel_i16;
pub use plan::{PrefillAttention, PrefillPlan, PrefillProjection, prefill_plan};

/// Prefill attention stage split (`Tuning::prefill_profile`); a no-op unless
/// `enabled`.
pub(crate) fn report_prefill_stage_cycles(enabled: bool) {
    attention::prefill64::report_stage_cycles(enabled);
}

/// Cached host vector capabilities detected once per process.
#[derive(Clone, Copy)]
struct KernelIsa {
    /// AVX2 and FMA available (x86_64).
    avx2: bool,
    /// AVX-512F available (x86_64).
    avx512f: bool,
    /// AVX2, FMA, AVX-512F, and AVX-512VNNI available (x86_64).
    #[cfg(target_arch = "x86_64")]
    avx512vnni: bool,
    /// AVX2, FMA, AVX-512F, and AVX-512VL available (x86_64).
    avx512vl: bool,
    /// AVX-512F and AVX512-BF16 available (x86_64).
    avx512bf16: bool,
    /// AVX-512F, AVX512-BF16, and AVX-512BW available (x86_64).
    bf16_static: bool,
}

/// Return the process-cached [`KernelIsa`] feature flags.
#[inline]
fn kernel_isa() -> KernelIsa {
    /// Process-wide cached [`KernelIsa`].
    static ISA: std::sync::OnceLock<KernelIsa> = std::sync::OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
            let avx512f = std::is_x86_feature_detected!("avx512f");
            let avx512vl = avx2 && avx512f && std::is_x86_feature_detected!("avx512vl");
            let avx512bf16 = avx512f && std::is_x86_feature_detected!("avx512bf16");
            let bf16_static = avx512bf16 && std::is_x86_feature_detected!("avx512bw");
            KernelIsa {
                avx2,
                avx512f,
                avx512vnni: avx2 && avx512f && std::is_x86_feature_detected!("avx512vnni"),
                avx512vl,
                avx512bf16,
                bf16_static,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            KernelIsa {
                avx2: false,
                avx512f: false,
                avx512vl: false,
                avx512bf16: false,
                bf16_static: false,
            }
        }
    })
}

/// Native vector backends for FP32 panels and vocabulary screening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VectorIsa {
    /// 16-lane AVX-512F vectors (`avx512f`, `avx2`, `fma`).
    Avx512,
    /// 8-lane AVX2/FMA vectors (`avx2`, `fma`).
    Avx2,
    /// 8-lane NEON vectors (`aarch64`).
    Neon,
}

impl VectorIsa {
    /// Whether this CPU runs `self` natively (detected once per process).
    pub(crate) fn available(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            let isa = kernel_isa();
            match self {
                Self::Avx512 => isa.avx512f && isa.avx2,
                Self::Avx2 => isa.avx2,
                Self::Neon => false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            matches!(self, Self::Neon)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = self;
            false
        }
    }

    /// Resolve the native vector ISA for `simd` (`None` for `Scalar` or unsupported hosts).
    pub(crate) fn for_simd(simd: Simd) -> Option<Self> {
        match simd {
            Simd::Auto if Self::Avx512.available() => Some(Self::Avx512),
            Simd::Auto | Simd::Avx2 if Self::Avx2.available() => Some(Self::Avx2),
            Simd::Auto | Simd::Neon if Self::Neon.available() => Some(Self::Neon),
            _ => None,
        }
    }
}

/// Whether this CPU runs the BF16 prefill attention (AVX2/FMA, AVX-512F and
/// AVX512-BF16).
#[inline]
pub(crate) fn bf16_available() -> bool {
    let isa = kernel_isa();
    isa.avx2 && isa.avx512bf16
}

/// Whether the FP32 prefill attention runs the 16-lane AVX-512 tiles: the
/// `auto` backend on an AVX-512F CPU. The wide tiles match the 8-lane tiles
/// used by the `avx2` backend bit for bit.
#[inline]
pub(crate) fn wide_attention(simd: Simd) -> bool {
    simd == Simd::Auto && kernel_isa().avx512f
}

/// Whether the split cache's single-row and verification decode kernels run
/// the AVX-512 entries: the `auto` backend on a CPU with AVX2, FMA, AVX-512F
/// and AVX-512VL (bitwise identical to the 8-lane kernels; an explicit `avx2`
/// backend keeps 8 lanes). The row kernels use AVX-512F only; VL lets the
/// 8-lane code compiled into the same entries use all 32 vector registers.
/// `quant::kv`'s dispatch and the plan's "(avx512 decode)" both read this
/// predicate.
#[inline]
pub(crate) fn wide_rows(simd: Simd) -> bool {
    simd == Simd::Auto && kernel_isa().avx512vl
}

/// Vector implementation used for small-batch GEMV and attention. GEMM has its own dispatch.
///
/// Explicit unavailable variants return an error from [`Simd::validate`] and
/// panic if passed directly to a kernel. `Auto` resolves to AVX2/FMA on x86-64
/// (decode kernels are 8-lane; AVX-512F widens the prefill attention tiles
/// and the verification rows of split-cache decode attention, both bitwise
/// identically; AVX512-BF16 serves the 8-bit prefill attention, and
/// AVX512-VNNI its INT16 projections) and to NEON on aarch64.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Simd {
    /// Automatically select the fastest available vector backend on the host CPU.
    Auto,
    /// Portable scalar FP32 reference arithmetic.
    Scalar,
    /// x86-64 AVX2 + FMA 8-lane vector arithmetic.
    Avx2,
    /// aarch64 Advanced SIMD (always present on aarch64).
    Neon,
}

impl Simd {
    /// Check that an explicitly selected backend is available on this CPU.
    pub fn validate(self) -> Result<(), &'static str> {
        match self {
            Self::Auto | Self::Scalar => Ok(()),
            Self::Avx2 if avx2_available() => Ok(()),
            Self::Avx2 => Err("AVX2 and FMA are unavailable on this CPU"),
            Self::Neon if cfg!(target_arch = "aarch64") => Ok(()),
            Self::Neon => Err("NEON requires an aarch64 CPU"),
        }
    }

    /// Resolve automatic selection for reporting and one-time dispatch.
    pub fn resolved(self) -> Self {
        self.validate().expect("unsupported SIMD override");
        match self {
            Self::Auto if avx2_available() => Self::Avx2,
            Self::Auto if cfg!(target_arch = "aarch64") => Self::Neon,
            Self::Auto => Self::Scalar,
            explicit => explicit,
        }
    }
}

/// The instruction set the fixed-width decode kernels are compiled for:
/// AVX2/FMA on x86-64, NEON on aarch64 (never matched elsewhere).
fn native_vector() -> Simd {
    if cfg!(target_arch = "aarch64") {
        Simd::Neon
    } else if cfg!(target_arch = "x86_64") {
        Simd::Avx2
    } else {
        Simd::Auto
    }
}

/// Whether x86-64 AVX2 and FMA are available on this CPU.
#[inline]
fn avx2_available() -> bool {
    kernel_isa().avx2
}

/// Whether x86-64 AVX-512F is available on this CPU.
#[cfg(all(test, target_arch = "x86_64"))]
#[inline]
fn avx512_available() -> bool {
    kernel_isa().avx512f
}

/// AVX-512F and AVX512-BF16: the BF16 prefill attention's `vdpbf16ps`.
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx512bf16_available() -> bool {
    kernel_isa().avx512bf16
}

/// Whether BF16 static-shift prefill attention (`bf16::static_shift`) runs here.
#[inline]
pub(crate) fn bf16_static_available() -> bool {
    kernel_isa().bf16_static
}

/// Checked `rows * cols` element count, panicking on `usize` overflow.
#[inline]
fn elements(rows: usize, cols: usize) -> usize {
    rows.checked_mul(cols).expect("tensor shape overflows usize")
}

/// Matrix multiplication with HF row-major `[out_dim, in_dim]` weights.
/// Input and output are row-major `[rows, in_dim]` and `[rows, out_dim]`.
pub fn linear(input: &[f32], rows: usize, in_dim: usize, weight: &[f32], out_dim: usize, out: &mut [f32]) {
    linear_with_simd(input, rows, in_dim, weight, out_dim, out, Simd::Auto);
}

/// [`linear`] with an explicit GEMV vector implementation.
///
/// `Scalar` also selects a scalar matrix multiplication for numerical debugging.
/// AVX2/AVX-512 selection controls batches of up to 12 rows; larger calls
/// use `gemm`, which independently selects supported matrix instructions.
pub fn linear_with_simd(
    input: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    out: &mut [f32],
    simd: Simd,
) {
    assert_eq!(input.len(), elements(rows, in_dim), "linear input shape");
    assert_eq!(weight.len(), elements(out_dim, in_dim), "linear weight shape");
    assert_eq!(out.len(), elements(rows, out_dim), "linear output shape");
    let selected = simd.resolved();
    if out.is_empty() {
        return;
    }
    if in_dim == 0 {
        out.fill(0.0);
        return;
    }
    if rows <= 12 {
        if rows > 1
            && let Some(dot_rows) = dot_rows_kernel(simd)
        {
            // Multi-row decode/verify: read each FP32 weight row once across
            // all `rows`, bitwise identical to single-row `dot` per row.
            let block = crate::team::block_size(out_dim, 4, 16);
            let shared = crate::team::SharedMut::new(out);
            crate::team::for_each(out_dim.div_ceil(block), |b| {
                let start = b * block;
                let end = (start + block).min(out_dim);
                let out_ptr = shared.ptr();
                let mut values = [0.0_f32; 12];
                for channel in start..end {
                    dot_rows(
                        input,
                        in_dim,
                        rows,
                        &weight[channel * in_dim..(channel + 1) * in_dim],
                        &mut values,
                    );
                    for (row, &val) in values[..rows].iter().enumerate() {
                        // SAFETY: (row, channel) lies inside `rows * out_dim`;
                        // tasks own disjoint channel ranges.
                        unsafe { *out_ptr.add(row * out_dim + channel) = val };
                    }
                }
            });
            return;
        }
        let dot = dot_kernel(selected);
        // No packing/allocation on the decode and small-batch paths. This
        // avoids packing a full weight matrix to multiply only 1-12 vectors.
        // Tasks partition the flattened outputs, exposing channel parallelism
        // even when the number of request rows is smaller than the pool.
        let total = out.len();
        let block = crate::team::block_size(total, 8, 32);
        let shared = crate::team::SharedMut::new(out);
        crate::team::for_each(total.div_ceil(block), |b| {
            let start = b * block;
            let len = block.min(total - start);
            // SAFETY: blocks are disjoint ranges of `out`.
            let values = unsafe { shared.slice(start, len) };
            for (offset, value) in values.iter_mut().enumerate() {
                let index = start + offset;
                let row = index / out_dim;
                let channel = index % out_dim;
                *value = dot(
                    &input[row * in_dim..(row + 1) * in_dim],
                    &weight[channel * in_dim..(channel + 1) * in_dim],
                );
            }
        });
        return;
    }
    if selected == Simd::Scalar {
        out.par_chunks_mut(out_dim).enumerate().for_each(|(row, dst)| {
            let x = &input[row * in_dim..(row + 1) * in_dim];
            for (channel, y) in dst.iter_mut().enumerate() {
                *y = dot_scalar(x, &weight[channel * in_dim..(channel + 1) * in_dim]);
            }
        });
        return;
    }
    let in_stride = isize::try_from(in_dim).expect("linear input stride too large");
    let out_stride = isize::try_from(out_dim).expect("linear output stride too large");
    let threads = rayon::current_num_threads();
    let parallelism = if threads == 1 {
        gemm::Parallelism::None
    } else {
        gemm::Parallelism::Rayon(threads)
    };
    // SAFETY: Exact slice lengths above bound every addressed element. Inputs
    // are immutable and Rust's exclusive output borrow disallows aliasing.
    // gemm's cs precedes rs, and it computes alpha*dst + beta*lhs*rhs.
    unsafe {
        gemm::gemm(
            rows,
            out_dim,
            in_dim,
            out.as_mut_ptr(),
            1,
            out_stride,
            false,
            input.as_ptr(),
            1,
            in_stride,
            weight.as_ptr(),
            in_stride,
            1,
            0.0_f32,
            1.0_f32,
            false,
            false,
            false,
            parallelism,
        );
    }
}

/// Normalize each contiguous `width`-element row in FP32.
/// Optional affine weights have one value per channel and no additive bias.
pub fn rms_norm(input: &[f32], out: &mut [f32], width: usize, eps: f32, weight: Option<&[f32]>) {
    assert!(width > 0, "RMSNorm width must be positive");
    assert_eq!(input.len() % width, 0, "RMSNorm input shape");
    assert_eq!(input.len(), out.len(), "RMSNorm output shape");
    assert!(
        eps.is_finite() && eps > 0.0,
        "RMSNorm epsilon must be finite and positive"
    );
    if let Some(w) = weight {
        assert_eq!(w.len(), width, "RMSNorm affine shape");
    }
    // Decode-sized inputs (one hidden row, or 16 query/key heads of up to twelve
    // rows) cost less than waking the pool; each row's arithmetic is identical.
    if input.len() <= RMS_NORM_SERIAL_ELEMENTS {
        for (dst, src) in out.chunks_mut(width).zip(input.chunks(width)) {
            rms_norm_row(src, dst, width, eps, weight);
        }
        return;
    }
    out.par_chunks_mut(width)
        .zip(input.par_chunks(width))
        .for_each(|(dst, src)| rms_norm_row(src, dst, width, eps, weight));
}

/// Element threshold below which [`rms_norm`] runs serially without waking Rayon.
const RMS_NORM_SERIAL_ELEMENTS: usize = 16_384;

/// Normalize one row using its pairwise FP32 mean square and optional weight.
/// `width` is the normalization divisor; slices must describe the same row.
#[inline]
pub(crate) fn rms_norm_row(src: &[f32], dst: &mut [f32], width: usize, eps: f32, weight: Option<&[f32]>) {
    // Pairwise FP32 reduction limits accumulated rounding error on
    // 768-channel rows without widening the reference's dtype or
    // fusing the square into an accumulation. CUDA reduction order
    // may still differ and is checked by independent operator traces.
    let scale = rms_scale(src, width, eps);
    match weight {
        Some(w) => {
            for ((y, x), affine) in dst.iter_mut().zip(src).zip(w) {
                *y = (*x * scale) * *affine;
            }
        }
        None => {
            for (y, x) in dst.iter_mut().zip(src) {
                *y = *x * scale;
            }
        }
    }
}

/// The factor `rms_norm_row` multiplies a row by.
#[inline]
pub(crate) fn rms_scale(src: &[f32], width: usize, eps: f32) -> f32 {
    (sum_squares_pairwise(src) / width as f32 + eps).sqrt().recip()
}

/// Pairwise FP32 sum of squares with 32-element leaves.
fn sum_squares_pairwise(input: &[f32]) -> f32 {
    /// Leaf width for pairwise sum-of-squares reduction.
    const LANES: usize = 32;
    if input.len() > LANES {
        // Balance the tree while retaining full 32-value leaves except at the
        // tail. Recursion needs only logarithmic stack depth, no heap scratch.
        let middle = (input.len() / 2).next_multiple_of(LANES);
        return sum_squares_pairwise(&input[..middle]) + sum_squares_pairwise(&input[middle..]);
    }
    let mut partial = [0.0_f32; LANES];
    for (dst, value) in partial.iter_mut().zip(input) {
        *dst = *value * *value;
    }
    for width in [16, 8, 4, 2, 1] {
        for index in 0..width {
            partial[index] += partial[index + width];
        }
    }
    partial[0]
}

/// Interleaved `[gate_0, up_0, gate_1, up_1, ...]` squared-ReLU GLU.
pub fn squared_relu_gate(interleaved: &[f32], output: &mut [f32]) {
    assert_eq!(interleaved.len(), elements(output.len(), 2), "GLU shape");
    output
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, y)| *y = squared_relu_glu(interleaved[i * 2], interleaved[i * 2 + 1]));
}

/// Multiply `up` by the square of the positive part of `gate`.
/// A NaN or nonpositive gate selects zero before multiplication.
#[inline(always)]
pub(crate) fn squared_relu_glu(gate: f32, up: f32) -> f32 {
    // Match the pinned Triton kernel's tl.where(gate > 0, gate, 0),
    // including its treatment of NaN gates and signed zero.
    let relu = if gate > 0.0 { gate } else { 0.0 };
    (relu * relu) * up
}

/// `linear_with_simd` into interleaved `[gate, up]` channels followed by
/// `squared_relu_gate`, fused for 1..=12 rows. Each gated value uses the same
/// per-channel dot product and gate expression as the unfused pair, so the
/// result is bit-identical while one parallel region replaces two and the
/// `2 * ffn_dim` intermediate is never written. Returns `false` (and writes
/// nothing) for shapes the fused path does not cover.
pub fn linear_glu_with_simd(
    input: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    ffn_dim: usize,
    gated: &mut [f32],
    simd: Simd,
) -> bool {
    assert_eq!(input.len(), elements(rows, in_dim), "GLU input shape");
    assert_eq!(weight.len(), elements(elements(ffn_dim, 2), in_dim), "GLU weight shape");
    assert_eq!(gated.len(), elements(rows, ffn_dim), "GLU output shape");
    if rows == 0 || rows > 12 || in_dim == 0 {
        return false;
    }
    if rows > 1
        && let Some(dot_rows) = dot_rows_kernel(simd)
    {
        let block = crate::team::block_size(ffn_dim, 4, 16);
        let shared = crate::team::SharedMut::new(gated);
        crate::team::for_each(ffn_dim.div_ceil(block), |b| {
            let start = b * block;
            let end = (start + block).min(ffn_dim);
            let out_ptr = shared.ptr();
            let (mut gates, mut ups) = ([0.0_f32; 12], [0.0_f32; 12]);
            for channel in start..end {
                dot_rows(
                    input,
                    in_dim,
                    rows,
                    &weight[2 * channel * in_dim..(2 * channel + 1) * in_dim],
                    &mut gates,
                );
                dot_rows(
                    input,
                    in_dim,
                    rows,
                    &weight[(2 * channel + 1) * in_dim..(2 * channel + 2) * in_dim],
                    &mut ups,
                );
                for row in 0..rows {
                    // SAFETY: (row, channel) lies inside `rows * ffn_dim`;
                    // tasks own disjoint channel ranges.
                    unsafe { *out_ptr.add(row * ffn_dim + channel) = squared_relu_glu(gates[row], ups[row]) };
                }
            }
        });
        return true;
    }
    let dot = dot_kernel(simd.resolved());
    let total = gated.len();
    let block = crate::team::block_size(total, 4, 16);
    let shared = crate::team::SharedMut::new(gated);
    crate::team::for_each(total.div_ceil(block), |b| {
        let start = b * block;
        let len = block.min(total - start);
        // SAFETY: blocks are disjoint ranges of `gated`.
        let values = unsafe { shared.slice(start, len) };
        for (offset, value) in values.iter_mut().enumerate() {
            let index = start + offset;
            let row = index / ffn_dim;
            let channel = index % ffn_dim;
            let x = &input[row * in_dim..(row + 1) * in_dim];
            let gate = dot(x, &weight[2 * channel * in_dim..(2 * channel + 1) * in_dim]);
            let up = dot(x, &weight[(2 * channel + 1) * in_dim..(2 * channel + 2) * in_dim]);
            *value = squared_relu_glu(gate, up);
        }
    });
    true
}

/// Dot product of equally sized FP32 slices.
pub(crate) type Dot = fn(&[f32], &[f32]) -> f32;
/// Dot product of `rows <= 12` strided FP32 rows with one weight row, bitwise
/// identical to [`Dot`] per row.
type DotRows = fn(&[f32], usize, usize, &[f32], &mut [f32; 12]);
/// Add a scalar multiple of an FP32 slice to an equally sized slice.
pub(crate) type Axpy = fn(f32, &[f32], &mut [f32]);

/// Multi-row FP32 dot kernel for `simd` (`None` for scalar).
fn dot_rows_kernel(simd: Simd) -> Option<DotRows> {
    #[cfg(target_arch = "x86_64")]
    {
        let isa = kernel_isa();
        let selected = simd.resolved();
        if selected != Simd::Scalar && isa.avx2 {
            if simd == Simd::Auto && isa.avx512vl {
                // SAFETY: `isa.avx512vl` guarantees AVX2, FMA, AVX-512F, and AVX-512VL; callers pass `rows <= 12`.
                return Some(|x, st, n, b, o| unsafe { x86::dot_rows_avx512vl(x, st, n, b, o) });
            }
            // SAFETY: `isa.avx2` guarantees AVX2 and FMA; callers pass `rows <= 12`.
            return Some(|x, st, n, b, o| unsafe { x86::dot_rows_avx2(x, st, n, b, o) });
        }
        None
    }
    #[cfg(target_arch = "aarch64")]
    if simd.resolved() == Simd::Neon {
        // SAFETY: NEON is baseline on aarch64; callers pass `rows <= 12`.
        return Some(|x, st, n, b, o| unsafe { dot_rows_chunked::<crate::simd::Neon>(x, st, n, b, o) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}

/// Multi-row FP32 dot product chunked into 1..=3-row [`crate::simd::dot_rows`] calls.
///
/// # Safety
/// The calling function must enable `S`'s target features, `rows <= 12`, and
/// `x` must hold `rows` strided slices of length `b.len()`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dot_rows_chunked<S: crate::simd::Simd>(
    x: &[f32],
    stride: usize,
    rows: usize,
    b: &[f32],
    out: &mut [f32; 12],
) {
    debug_assert!(rows <= 12);
    let mut r = 0;
    // SAFETY: `S` is enabled and each strided subslice of `x` covers the remaining rows.
    unsafe {
        while r < rows {
            let x = &x[r * stride..];
            match rows - r {
                1 => {
                    out[r] = crate::simd::dot_rows::<S, 1>(x, stride, b)[0];
                    r += 1;
                }
                2 => {
                    out[r..r + 2].copy_from_slice(&crate::simd::dot_rows::<S, 2>(x, stride, b));
                    r += 2;
                }
                _ => {
                    out[r..r + 3].copy_from_slice(&crate::simd::dot_rows::<S, 3>(x, stride, b));
                    r += 3;
                }
            }
        }
    }
}

/// Select the dot product for a resolved, available SIMD backend.
pub(crate) fn dot_kernel(simd: Simd) -> Dot {
    match simd {
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2 => |a, b| {
            // SAFETY: Entry point validated CPU features; shapes give equal
            // slice lengths. The implementation loads only full vector chunks.
            unsafe { x86::dot_avx2(a, b) }
        },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64; equal slice lengths.
        Simd::Neon => |a, b| unsafe { crate::simd::dot::<crate::simd::Neon>(a, b) },
        Simd::Scalar => dot_scalar,
        _ => unreachable!("unresolved or unsupported vector implementation"),
    }
}

/// Select the scaled vector addition for a resolved, available SIMD backend.
pub(crate) fn axpy_kernel(simd: Simd) -> Axpy {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: Entry point validated CPU features and equal slice lengths.
        Simd::Avx2 => |a, x, y| unsafe { x86::axpy_avx2(a, x, y) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64; equal slice lengths.
        Simd::Neon => |a, x, y| unsafe { crate::simd::axpy::<crate::simd::Neon>(a, x, y) },
        Simd::Scalar => axpy_scalar,
        _ => unreachable!("unresolved or unsupported vector implementation"),
    }
}

/// Scalar left-to-right FP32 dot product.
#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Scalar FP32 scaled vector addition `y += a * x`.
#[inline]
fn axpy_scalar(a: f32, x: &[f32], y: &mut [f32]) {
    for (dst, src) in y.iter_mut().zip(x) {
        *dst += a * *src;
    }
}

/// x86-64 `#[target_feature]` entry wrappers for FP32 dot and AXPY kernels.
#[cfg(target_arch = "x86_64")]
mod x86 {
    /// `simd::dot::<Avx2>` behind the AVX2/FMA target feature: the
    /// function-pointer dot of the AVX2 backend.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; the slices must have equal length.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: `avx2` and `fma` are enabled on this function; caller guarantees `a.len() == b.len()`.
        unsafe { crate::simd::dot::<crate::simd::Avx2>(a, b) }
    }

    /// Multi-row FP32 dot product under AVX2/FMA (up to 3 rows per pass).
    ///
    /// # Safety
    /// AVX2 and FMA must be available; `rows <= 12`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_rows_avx2(x: &[f32], stride: usize, rows: usize, b: &[f32], out: &mut [f32; 12]) {
        // SAFETY: `avx2` and `fma` are enabled on this function.
        unsafe { super::dot_rows_chunked::<crate::simd::Avx2>(x, stride, rows, b, out) }
    }

    /// Multi-row FP32 dot product under AVX-512VL (up to 6 rows per pass in 32
    /// YMM registers), bitwise identical to `dot_avx2` per row.
    ///
    /// # Safety
    /// AVX2, FMA, AVX-512F and AVX-512VL must be available; `rows <= 12`.
    #[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
    pub(super) unsafe fn dot_rows_avx512vl(x: &[f32], stride: usize, rows: usize, b: &[f32], out: &mut [f32; 12]) {
        use crate::simd::{Avx2, dot_rows};
        debug_assert!(rows <= 12);
        let mut r = 0;
        // SAFETY: `avx2`, `fma`, `avx512f`, and `avx512vl` are enabled and `rows <= 12`.
        unsafe {
            while r < rows {
                let x = &x[r * stride..];
                match rows - r {
                    1 => {
                        out[r] = dot_rows::<Avx2, 1>(x, stride, b)[0];
                        r += 1;
                    }
                    2 => {
                        out[r..r + 2].copy_from_slice(&dot_rows::<Avx2, 2>(x, stride, b));
                        r += 2;
                    }
                    3 => {
                        out[r..r + 3].copy_from_slice(&dot_rows::<Avx2, 3>(x, stride, b));
                        r += 3;
                    }
                    4 => {
                        out[r..r + 4].copy_from_slice(&dot_rows::<Avx2, 4>(x, stride, b));
                        r += 4;
                    }
                    5 => {
                        out[r..r + 5].copy_from_slice(&dot_rows::<Avx2, 5>(x, stride, b));
                        r += 5;
                    }
                    _ => {
                        out[r..r + 6].copy_from_slice(&dot_rows::<Avx2, 6>(x, stride, b));
                        r += 6;
                    }
                }
            }
        }
    }

    /// `simd::axpy::<Avx2>` behind the AVX2/FMA target feature.
    ///
    /// # Safety
    /// AVX2 and FMA must be available; the slices must have equal length.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_avx2(a: f32, x: &[f32], y: &mut [f32]) {
        // SAFETY: `avx2` and `fma` are enabled on this function; caller guarantees `x.len() == y.len()`.
        unsafe { crate::simd::axpy::<crate::simd::Avx2>(a, x, y) }
    }

    /// The original hand-written intrinsics kernels: the bitwise oracle of
    /// the generic ones (`attention::decode64::tests`).
    #[cfg(test)]
    pub(crate) mod reference {
        use std::arch::x86_64::*;

        /// Reference AVX2 dot product with four FMA accumulator chains.
        ///
        /// # Safety
        /// AVX2 and FMA must be available; slices must have equal length.
        #[target_feature(enable = "avx2,fma")]
        pub(crate) unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
            debug_assert_eq!(a.len(), b.len());
            // SAFETY: Caller checks features. Unaligned loads stay inside the two
            // equal-sized slices; the scalar tail covers fewer than eight elements.
            unsafe {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut acc2 = _mm256_setzero_ps();
                let mut acc3 = _mm256_setzero_ps();
                let mut i = 0;
                while i + 32 <= a.len() {
                    acc0 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(i)),
                        _mm256_loadu_ps(b.as_ptr().add(i)),
                        acc0,
                    );
                    acc1 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(i + 8)),
                        _mm256_loadu_ps(b.as_ptr().add(i + 8)),
                        acc1,
                    );
                    acc2 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(i + 16)),
                        _mm256_loadu_ps(b.as_ptr().add(i + 16)),
                        acc2,
                    );
                    acc3 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(i + 24)),
                        _mm256_loadu_ps(b.as_ptr().add(i + 24)),
                        acc3,
                    );
                    i += 32;
                }
                let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
                while i + 8 <= a.len() {
                    acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.as_ptr().add(i)),
                        _mm256_loadu_ps(b.as_ptr().add(i)),
                        acc,
                    );
                    i += 8;
                }
                let halves = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
                let pairs = _mm_hadd_ps(halves, halves);
                let mut sum = _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
                while i < a.len() {
                    sum += a[i] * b[i];
                    i += 1;
                }
                sum
            }
        }

        /// Reference AVX2 scaled vector addition.
        ///
        /// # Safety
        /// AVX2 and FMA must be available; slices must have equal length.
        #[target_feature(enable = "avx2,fma")]
        pub(crate) unsafe fn axpy_avx2(a: f32, x: &[f32], y: &mut [f32]) {
            debug_assert_eq!(x.len(), y.len());
            // SAFETY: `avx2` and `fma` are enabled and `x.len() == y.len()`.
            unsafe {
                let factor = _mm256_set1_ps(a);
                let mut i = 0;
                while i + 8 <= x.len() {
                    let value = _mm256_fmadd_ps(
                        factor,
                        _mm256_loadu_ps(x.as_ptr().add(i)),
                        _mm256_loadu_ps(y.as_ptr().add(i)),
                    );
                    _mm256_storeu_ps(y.as_mut_ptr().add(i), value);
                    i += 8;
                }
                while i < x.len() {
                    y[i] += a * x[i];
                    i += 1;
                }
            }
        }
    }
}

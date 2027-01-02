//! Quantized linear layers (W8A32 / W16A32): signed row-major codes in
//! [-127,127] (8-bit) or [-32767,32767] (16-bit), an FP32 absmax/qmax scale
//! per K group, ties-to-even, FP32 dequant and ascending-K FMA. Activations
//! and accumulators stay FP32, except the large-M prefill of 8-bit codes on
//! the INT16 panels (`kernels::panel_i16`: INT16 activations, exact INT32
//! group sums); this is not W8A8. 16-bit codes are effectively lossless
//! against the FP32 weights (activation-weighted output error about 2.5e-5
//! relative). A matrix may also keep a few input columns unquantized in FP32
//! ([exception columns](crate::quant::linear::QuantLinear::with_exceptions)).

use anyhow::ensure;
use rayon::prelude::*;

mod dot;
#[cfg(test)]
mod integrated_tests;
mod sparse_ffn;
#[cfg(test)]
mod tests;

use dot::{
    Dot, DotRows, OutputCell, OutputPtr, balanced_tasks, fill_row, fill_row_u4g32, output_ptr, pack_bf16_sz,
    select_dot, select_dot_rows, select_dot_rows_u4g32, select_dot_u4g32, unpack_bf16_sz,
};

/// Rows of one INT16 prefill panel (`kernels::panel_i16::NR`, which exists
/// on x86 only).
const I16_PANEL_ROWS: usize = 32;
/// Largest row count handled by the streaming quantized decode kernels
/// (`small_m` / `linear_glu`, chunked in L1-hot 12-row slices) before switching
/// to dense FP32 panel packing. Covers speculative continuous batching
/// (e.g. `batch_size = 4` x `5..8` tree tokens = `20..32` rows) without
/// dequantizing and repacking the entire body on every decode step.
const SMALL_M_MAX_ROWS: usize = 32;
/// Maximum query rows processed in a single pass over the weight matrix by
/// [`QuantLinear::small_m`] and [`QuantLinear::linear_glu`].
const MAX_SMALL_M_CHUNK: usize = crate::head_screen::MAX_ROWS;
#[cfg(target_arch = "x86_64")]
const _: () = assert!(crate::kernels::panel_i16::NR == I16_PANEL_ROWS);

/// Whether a matrix's code width, groups and dimensions fill INT16 panels.
pub(crate) fn fits_i16_panels(bits: u32, group_size: usize, out_dim: usize, in_dim: usize) -> bool {
    ((bits == 8 && group_size == 64) || (bits == 4 && group_size == 32))
        && out_dim.is_multiple_of(I16_PANEL_ROWS)
        && in_dim.is_multiple_of(64)
}

/// Rounds a finite FP32 value to BF16 (round-to-nearest-even) and returns its
/// 16-bit payload.
#[inline(always)]
fn bf16_rne_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Smallest representable BF16 `>= x` for finite non-negative `x`, returned as
/// its 16-bit payload (matching `research/qat/train_qat.py::bf16_up`).
#[inline(always)]
fn bf16_up_bits(x: f32) -> u16 {
    let b = bf16_rne_bits(x);
    let bf = f32::from_bits((b as u32) << 16);
    if bf < x { b + 1 } else { b }
}

/// Row-major weight codes of one matrix (owned, or mapped from a
/// kernel-ready model file).
#[derive(Debug)]
enum Codes {
    /// Symmetric 8-bit signed codes (`[-127, 127]`).
    I8(crate::buf::Buf<i8>),
    /// Symmetric 16-bit signed codes (`[-32767, 32767]`).
    I16(crate::buf::Buf<i16>),
    /// Packed 4-bit asymmetric group-32 unsigned codes (`0..=15`) in split-half
    /// layout (`byte j = q[j] | (q[j+16] << 4)`) paired with interleaved BF16
    /// `(scale_low16, zero_high16)` words (`in_dim / 32` per row).
    U4G32Asym {
        /// Split-half packed 4-bit unsigned nibble pairs (`[out_dim, in_dim / 2]`).
        packed: crate::buf::Buf<u8>,
        /// Interleaved BF16 `(scale, zero)` 32-bit words (`[out_dim, in_dim / 32]`).
        sz: crate::buf::Buf<u32>,
    },
}

/// Exception columns: input columns whose weights are stored unquantized in
/// FP32 while the codes there are zero. A weight-only quantized product errs
/// by about `Σ_j Δw_j x_j`, so an input channel with a huge activation `x_c`
/// multiplies its column's rounding error by `|x_c|`; an unquantized column
/// has no rounding error. The values are the overlay's: the checkpoint's
/// weights after round to nearest, or after GPTQ (which quantizes the other
/// columns first and moves their error compensation onto these) weights that
/// differ from the checkpoint's. Every product uses them (see
/// [`QuantLinear::linear`]).
#[derive(Debug)]
struct Exceptions {
    /// Sorted, unique input columns, each below `in_dim` (I32, as stored).
    columns: crate::buf::Buf<i32>,
    /// FP32 weights, row-major `[out_dim][columns.len()]`.
    values: crate::buf::Buf<f32>,
    /// The CPU has the FMA instruction, detected when the columns were set
    /// so that [`Exceptions::accumulate`] does not check per call.
    #[cfg(target_arch = "x86_64")]
    fma: bool,
}

impl Exceptions {
    /// Columns and values as stored, with the instruction set detected once.
    fn new(columns: crate::buf::Buf<i32>, values: crate::buf::Buf<f32>) -> Self {
        Self {
            columns,
            values,
            #[cfg(target_arch = "x86_64")]
            fma: std::is_x86_feature_detected!("fma"),
        }
    }

    /// Output row `row`'s FP32 weights, in column order.
    fn row(&self, row: usize) -> &[f32] {
        let k = self.columns.len();
        &self.values[row * k..(row + 1) * k]
    }

    /// `acc` plus the products of `x` with output row `row`'s FP32 weights:
    /// one fused multiply-add per exception column, in ascending column
    /// order. A fused multiply-add rounds once, so the FMA instruction and
    /// libm's `fmaf` (used where the CPU has no FMA or under `Simd::Scalar`)
    /// give the same bits.
    #[inline(always)]
    fn accumulate(&self, x: &[f32], row: usize, acc: f32, simd: crate::kernels::Simd) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if simd != crate::kernels::Simd::Scalar && self.fma {
            // SAFETY: FMA was detected when the columns were set.
            return unsafe { exception_fmas_fma(x, &self.columns, self.row(row), acc) };
        }
        let _ = simd;
        exception_fmas(x, &self.columns, self.row(row), acc)
    }

    /// Total byte size of exception column indices and FP32 values.
    fn bytes(&self) -> usize {
        (self.columns.len() + self.values.len()) * 4
    }
}

/// `acc + Σ_i x[columns[i]] · values[i]`, one `mul_add` per term in order
/// (see [`Exceptions::accumulate`]).
#[inline(always)]
fn exception_fmas(x: &[f32], columns: &[i32], values: &[f32], mut acc: f32) -> f32 {
    for (&column, &value) in columns.iter().zip(values) {
        acc = x[column as usize].mul_add(value, acc);
    }
    acc
}

/// [`exception_fmas`] compiled with the FMA instruction (without it, x86-64
/// `mul_add` calls libm; same bits, slower).
///
/// # Safety
///
/// The CPU must support FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn exception_fmas_fma(x: &[f32], columns: &[i32], values: &[f32], acc: f32) -> f32 {
    exception_fmas(x, columns, values, acc)
}

/// A quantized linear layer with 4-, 8-, or 16-bit codes and optional exception
/// columns.
#[derive(Debug)]
pub struct QuantLinear {
    /// Number of output rows (channels).
    out_dim: usize,
    /// Number of input columns per row.
    in_dim: usize,
    /// Number of input columns sharing one scale (and zero point).
    group_size: usize,
    /// Row-major quantized weight codes (`I8`, `I16`, or `U4G32Asym`).
    codes: Codes,
    /// Row-major FP32 group scales (`I8` and `I16`; empty for `U4G32Asym`).
    scales: crate::buf::Buf<f32>,
    /// Optional unquantized FP32 exception columns (`I8` and `I16`).
    exceptions: Option<Box<Exceptions>>,
    /// Lazily populated immutable INT16 prefill panels (`in_dim >= 256`) so
    /// multi-page prefill never repacks static weights per page.
    #[cfg(target_arch = "x86_64")]
    cached_i16_panels: std::sync::OnceLock<Box<crate::kernels::panel_i16::Panels>>,
    /// Lazily populated immutable INT8 `vpdpbusd` prefill panels (`in_dim >= 256`,
    /// W8G64 matrices only) so multi-page prefill never repacks static weights.
    #[cfg(target_arch = "x86_64")]
    cached_i8_panels: std::sync::OnceLock<Box<crate::kernels::panel_i8::Panels>>,
    /// Lazily populated 64-byte cache-line-aligned column-major `SparseW2` for
    /// exact `ReLU^2` zero-skipping decode (`linear_sparse_w2`).
    cached_sparse_w2: std::sync::OnceLock<Option<Box<sparse_ffn::SparseW2>>>,
    /// Lazily populated lossless row-split `SparseW13` (`W_gate` + `W_up`) for
    /// zero-prefetch-waste `ReLU^2` zero-skipping decode (`linear_glu_sparse`).
    cached_sparse_w13: std::sync::OnceLock<Option<Box<sparse_ffn::SparseW13>>>,
}

/// Rejects W4G32 `(scale, zero)` words that cannot dequantize to finite weights.
///
/// A weight is `code * scale + zero` with `code` in `0..=15`. With a
/// nonnegative scale the extremes are code 0 (`zero`) and code 15, so beyond
/// the two values themselves the largest product and sum must be finite too:
/// a finite but huge scale would otherwise load and only fail later, as a
/// panic in the INT16 panel pack (`panel_i16::pack_u4g32`) or as infinite
/// logits at decode. Both the plain and the fused form are checked because
/// the kernels use either (`mul_add` in the panel pack, multiply then add in
/// some dot kernels).
fn check_u4g32_sz(sz: &[u32]) -> anyhow::Result<()> {
    for &word in sz {
        let (s, z) = unpack_bf16_sz(word);
        ensure!(s.is_finite() && s >= 0.0 && z.is_finite(), "nonfinite W4G32 scale/zero");
        let top = 15.0 * s;
        ensure!(
            top.is_finite() && (top + z).is_finite() && 15.0_f32.mul_add(s, z).is_finite(),
            "W4G32 scale/zero overflow: code 15 dequantizes to a nonfinite weight"
        );
    }
    Ok(())
}

impl QuantLinear {
    /// 8-bit codes; see [`QuantLinear::quantize_bits`].
    pub fn quantize(weights: &[f32], out_dim: usize, in_dim: usize, group_size: usize) -> Result<Self, &'static str> {
        Self::quantize_bits(weights, out_dim, in_dim, group_size, 8)
    }

    /// Round-to-nearest (ties to even) codes of `bits` = 8 or 16 with one
    /// absmax scale per `group_size` inputs of each output row.
    pub fn quantize_bits(
        weights: &[f32],
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        bits: u32,
    ) -> Result<Self, &'static str> {
        if bits != 8 && bits != 16 {
            return Err("8- or 16-bit codes required");
        }
        let qmax = if bits == 8 { 127.0 } else { 32767.0 };
        if out_dim == 0 || in_dim == 0 || ![32, 64, 128].contains(&group_size) {
            return Err("nonzero shape and group size 32/64/128 required");
        }
        if out_dim.checked_mul(in_dim) != Some(weights.len()) {
            return Err("weight shape overflow or mismatch");
        }
        if weights.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite weight");
        }
        let groups = in_dim.div_ceil(group_size);
        let mut scales = vec![0.0_f32; out_dim * groups];
        /// Quantize one row of weights into `qmax`-bounded codes and FP32 group scales.
        fn quantize_row(
            row_weights: &[f32],
            row_scales: &mut [f32],
            in_dim: usize,
            group_size: usize,
            qmax: f64,
            mut write: impl FnMut(usize, i32),
        ) -> Result<(), &'static str> {
            for (group, scale_slot) in row_scales.iter_mut().enumerate() {
                let start = group * group_size;
                let end = (start + group_size).min(in_dim);
                let values = &row_weights[start..end];
                let maximum = values.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let scale = if maximum == 0.0 {
                    0.0
                } else {
                    ((maximum as f64 / qmax) as f32).max(f32::from_bits(1))
                };
                *scale_slot = scale;
                for (i, &value) in values.iter().enumerate() {
                    let code = if scale == 0.0 {
                        0
                    } else {
                        (value as f64 / scale as f64).round_ties_even().clamp(-qmax, qmax) as i32
                    };
                    if !(code as f32 * scale).is_finite() {
                        return Err("dequantized value overflows FP32");
                    }
                    write(start + i, code);
                }
            }
            Ok(())
        }
        let codes = if bits == 8 {
            let mut out = vec![0_i8; weights.len()];
            out.par_chunks_mut(in_dim)
                .zip(scales.par_chunks_mut(groups))
                .zip(weights.par_chunks(in_dim))
                .try_for_each(|((row_codes, row_scales), row_weights)| {
                    quantize_row(row_weights, row_scales, in_dim, group_size, qmax, |idx, c| {
                        row_codes[idx] = c as i8;
                    })
                })?;
            Codes::I8(crate::buf::Buf::Owned(out))
        } else {
            let mut out = vec![0_i16; weights.len()];
            out.par_chunks_mut(in_dim)
                .zip(scales.par_chunks_mut(groups))
                .zip(weights.par_chunks(in_dim))
                .try_for_each(|((row_codes, row_scales), row_weights)| {
                    quantize_row(row_weights, row_scales, in_dim, group_size, qmax, |idx, c| {
                        row_codes[idx] = c as i16;
                    })
                })?;
            Codes::I16(crate::buf::Buf::Owned(out))
        };
        Ok(Self {
            out_dim,
            in_dim,
            group_size,
            codes,
            scales: crate::buf::Buf::Owned(scales),
            exceptions: None,
            #[cfg(target_arch = "x86_64")]
            cached_i16_panels: std::sync::OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            cached_i8_panels: std::sync::OnceLock::new(),
            cached_sparse_w2: std::sync::OnceLock::new(),
            cached_sparse_w13: std::sync::OnceLock::new(),
        })
    }

    /// 4-bit asymmetric group-32 round-to-nearest quantization matching
    /// `research/qat/train_qat.py::fake_quant_w4g32_asym` bit-for-bit.
    pub fn quantize_w4g32_asym(weights: &[f32], out_dim: usize, in_dim: usize) -> Result<Self, &'static str> {
        if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(32) {
            return Err("nonzero shape with in_dim multiple of 32 required for W4G32");
        }
        if out_dim.checked_mul(in_dim) != Some(weights.len()) {
            return Err("weight shape overflow or mismatch");
        }
        if weights.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite weight");
        }
        let groups = in_dim / 32;
        let row_bytes = in_dim / 2;
        let mut packed = vec![0u8; out_dim * row_bytes];
        let mut sz = vec![0u32; out_dim * groups];
        let mut overflow = std::sync::atomic::AtomicBool::new(false);
        packed
            .par_chunks_mut(row_bytes)
            .zip(sz.par_chunks_mut(groups))
            .zip(weights.par_chunks(in_dim))
            .for_each(|((row_p, row_sz), row_w)| {
                for g in 0..groups {
                    let vals = &row_w[g * 32..(g + 1) * 32];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for &v in vals {
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                    let scale_bf16 = bf16_up_bits((mx - mn) * (1.0 / 15.0));
                    let zero_bf16 = bf16_rne_bits(mn);
                    row_sz[g] = pack_bf16_sz(scale_bf16, zero_bf16);
                    let (scale, zero) = unpack_bf16_sz(row_sz[g]);
                    if !scale.is_finite() || scale < 0.0 || !zero.is_finite() {
                        overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    let dst = &mut row_p[g * 16..(g + 1) * 16];
                    for j in 0..16 {
                        let q0 = if scale > 0.0 {
                            ((vals[j] - zero) / scale).round_ties_even().clamp(0.0, 15.0) as u8
                        } else {
                            0
                        };
                        let q1 = if scale > 0.0 {
                            ((vals[16 + j] - zero) / scale).round_ties_even().clamp(0.0, 15.0) as u8
                        } else {
                            0
                        };
                        dst[j] = q0 | (q1 << 4);
                    }
                }
            });
        if *overflow.get_mut() {
            return Err("nonfinite W4G32 BF16 scale or zero");
        }
        Ok(Self {
            out_dim,
            in_dim,
            group_size: 32,
            codes: Codes::U4G32Asym {
                packed: crate::buf::Buf::Owned(packed),
                sz: crate::buf::Buf::Owned(sz),
            },
            scales: crate::buf::Buf::Owned(Vec::new()),
            exceptions: None,
            #[cfg(target_arch = "x86_64")]
            cached_i16_panels: std::sync::OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            cached_i8_panels: std::sync::OnceLock::new(),
            cached_sparse_w2: std::sync::OnceLock::new(),
            cached_sparse_w13: std::sync::OnceLock::new(),
        })
    }

    /// Matrix dimensions as `(output rows, input columns)`.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.out_dim, self.in_dim)
    }
    /// The 8-bit codes (panics for a 16-bit or 4-bit matrix).
    pub fn codes(&self) -> &[i8] {
        match &self.codes {
            Codes::I8(codes) => codes,
            Codes::I16(_) => panic!("16-bit codes"),
            Codes::U4G32Asym { .. } => panic!("4-bit codes"),
        }
    }
    /// Bits per code: 4, 8 or 16.
    pub fn bits(&self) -> u32 {
        match self.codes {
            Codes::I8(_) => 8,
            Codes::I16(_) => 16,
            Codes::U4G32Asym { .. } => 4,
        }
    }
    /// Per-group scales in row-major order, including a partial final group.
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }
    /// The exception columns kept unquantized in FP32 (empty without any).
    pub fn exception_columns(&self) -> &[i32] {
        self.exceptions.as_ref().map_or(&[], |e| &e.columns)
    }
    /// Bytes of the exception columns' indices and FP32 weights (zero
    /// without any); decode reads them on top of the codes.
    pub fn exception_bytes(&self) -> usize {
        self.exceptions.as_deref().map_or(0, Exceptions::bytes)
    }
    /// Tensor payload only (codes, scales and exception columns), excluding
    /// headers/alignment/allocator overhead.
    pub fn payload_bytes(&self) -> usize {
        let codes = match &self.codes {
            Codes::I8(codes) => codes.len(),
            Codes::I16(codes) => 2 * codes.len(),
            Codes::U4G32Asym { packed, sz } => packed.len() + sz.len() * size_of::<u32>(),
        };
        codes + self.scales.len() * size_of::<f32>() + self.exception_bytes()
    }

    /// Row `row` of the reconstructed weights: `fl(code * scale)`, and the
    /// FP32 weight at every exception column.
    pub fn dequantize_row(&self, row: usize, output: &mut [f32]) {
        self.dequantize_row_with_simd(row, output, crate::kernels::Simd::Auto);
    }

    /// Row `row` of the reconstructed weights using explicit `simd` selection.
    pub(crate) fn dequantize_row_with_simd(&self, row: usize, output: &mut [f32], simd: crate::kernels::Simd) {
        assert!(row < self.out_dim);
        assert_eq!(output.len(), self.in_dim);
        let groups = self.in_dim.div_ceil(self.group_size);
        match &self.codes {
            Codes::I8(codes) => {
                let scales = &self.scales[row * groups..(row + 1) * groups];
                let span = row * self.in_dim..(row + 1) * self.in_dim;
                fill_row(&codes[span], scales, self.group_size, output, simd);
            }
            Codes::I16(codes) => {
                let scales = &self.scales[row * groups..(row + 1) * groups];
                let span = row * self.in_dim..(row + 1) * self.in_dim;
                fill_row(&codes[span], scales, self.group_size, output, simd);
            }
            Codes::U4G32Asym { packed, sz } => {
                let p_span = row * (self.in_dim / 2)..(row + 1) * (self.in_dim / 2);
                let sz_span = row * groups..(row + 1) * groups;
                fill_row_u4g32(&packed[p_span], &sz[sz_span], output, simd);
            }
        }
        if let Some(exceptions) = &self.exceptions {
            for (&column, &value) in exceptions.columns.iter().zip(exceptions.row(row)) {
                output[column as usize] = value;
            }
        }
    }

    /// The reconstructed weight at element `index` (row-major), as
    /// [`QuantLinear::dequantize_row`] writes it.
    fn weight(&self, index: usize) -> f32 {
        let groups = self.in_dim.div_ceil(self.group_size);
        let (row, column) = (index / self.in_dim, index % self.in_dim);
        if let Some(exceptions) = &self.exceptions
            && let Some(i) = i32::try_from(column)
                .ok()
                .and_then(|c| exceptions.columns.binary_search(&c).ok())
        {
            return exceptions.row(row)[i];
        }
        match &self.codes {
            Codes::I8(codes) => codes[index] as f32 * self.scales[row * groups + column / self.group_size],
            Codes::I16(codes) => codes[index] as f32 * self.scales[row * groups + column / self.group_size],
            Codes::U4G32Asym { packed, sz } => {
                let g = column / 32;
                let within = column % 32;
                let byte = packed[row * (self.in_dim / 2) + g * 16 + (within & 15)];
                let q = if within < 16 { byte & 0x0F } else { byte >> 4 };
                let (scale, zero) = unpack_bf16_sz(sz[row * groups + g]);
                (q as f32).mul_add(scale, zero)
            }
        }
    }

    /// Scalar reference: ascending-K FMA over the reconstructed weights
    /// ([`QuantLinear::dequantize_row`], so exception columns contribute
    /// their FP32 weights in place).
    pub fn linear_f32(&self, input: &[f32], rows: usize, output: &mut [f32]) -> Result<(), &'static str> {
        if rows.checked_mul(self.in_dim) != Some(input.len()) || rows.checked_mul(self.out_dim) != Some(output.len()) {
            return Err("linear shape overflow or mismatch");
        }
        if input.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite activation");
        }
        for row in 0..rows {
            for channel in 0..self.out_dim {
                let mut sum = 0.0f32;
                for k in 0..self.in_dim {
                    let w = self.weight(channel * self.in_dim + k);
                    sum = input[row * self.in_dim + k].mul_add(w, sum);
                }
                if !sum.is_finite() {
                    return Err("nonfinite accumulation");
                }
                output[row * self.out_dim + channel] = sum;
            }
        }
        Ok(())
    }
}

/// Large-M expansion target; decode (1..=32 rows) writes outputs directly.
#[derive(Default)]
pub(crate) struct Scratch {
    /// Reusable FP32 panel or row-major dequantization scratch for large-M GEMM.
    pub dense: Vec<f32>,
    /// Reusable INT16 prefill panel scratch for narrow (`in_dim < 256`) matrices.
    #[cfg(target_arch = "x86_64")]
    pub i16: crate::kernels::panel_i16::Panels,
    /// Reusable INT8 `vpdpbusd` prefill panel scratch for narrow (`in_dim < 256`) W8G64 matrices.
    #[cfg(target_arch = "x86_64")]
    pub i8: crate::kernels::panel_i8::Panels,
}
impl QuantLinear {
    /// Import the exact custom W8G64 encoding, not GGML Q8_0/Q8_K.
    pub fn from_parts(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        codes: Vec<i8>,
        scales: Vec<f32>,
    ) -> anyhow::Result<Self> {
        ensure!(
            out_dim > 0 && in_dim > 0 && [32, 64].contains(&group_size),
            "invalid W8 shape/group (32 or 64)"
        );
        ensure!(out_dim.checked_mul(in_dim) == Some(codes.len()), "W8 codes shape");
        ensure!(
            out_dim.checked_mul(in_dim.div_ceil(group_size)) == Some(scales.len()),
            "W8 scales shape"
        );
        ensure!(codes.iter().all(|&v| v != -128), "W8 code -128 is outside [-127,127]");
        ensure!(
            scales
                .iter()
                .all(|&s| s.is_finite() && s >= 0.0 && (127.0 * s).is_finite()),
            "invalid W8 scale"
        );
        for row in 0..out_dim {
            for g in 0..in_dim.div_ceil(group_size) {
                if scales[row * in_dim.div_ceil(group_size) + g] == 0.0 {
                    let a = row * in_dim + g * group_size;
                    let b = (a + group_size).min((row + 1) * in_dim);
                    ensure!(codes[a..b].iter().all(|&v| v == 0), "nonzero code in zero-scale group");
                }
            }
        }
        Ok(Self {
            out_dim,
            in_dim,
            group_size,
            codes: Codes::I8(crate::buf::Buf::Owned(codes)),
            scales: crate::buf::Buf::Owned(scales),
            exceptions: None,
            #[cfg(target_arch = "x86_64")]
            cached_i16_panels: std::sync::OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            cached_i8_panels: std::sync::OnceLock::new(),
            cached_sparse_w2: std::sync::OnceLock::new(),
            cached_sparse_w13: std::sync::OnceLock::new(),
        })
    }

    /// Import a 4-bit asymmetric group-32 matrix from packed split-half nibble
    /// bytes (`[out_dim, in_dim / 2]`) and interleaved BF16 `(scale, zero)`
    /// words (`[out_dim, in_dim / 32]`).
    pub fn from_u4g32_asym_parts(out_dim: usize, in_dim: usize, packed: Vec<u8>, sz: Vec<u32>) -> anyhow::Result<Self> {
        ensure!(
            out_dim > 0 && in_dim > 0 && in_dim.is_multiple_of(32),
            "invalid W4G32 shape (in_dim must be a positive multiple of 32)"
        );
        ensure!(
            out_dim.checked_mul(in_dim / 2) == Some(packed.len()),
            "W4G32 packed shape mismatch"
        );
        ensure!(
            out_dim.checked_mul(in_dim / 32) == Some(sz.len()),
            "W4G32 scales/zeros shape mismatch"
        );
        check_u4g32_sz(&sz)?;
        Ok(Self {
            out_dim,
            in_dim,
            group_size: 32,
            codes: Codes::U4G32Asym {
                packed: crate::buf::Buf::Owned(packed),
                sz: crate::buf::Buf::Owned(sz),
            },
            scales: crate::buf::Buf::Owned(Vec::new()),
            exceptions: None,
            #[cfg(target_arch = "x86_64")]
            cached_i16_panels: std::sync::OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            cached_i8_panels: std::sync::OnceLock::new(),
            cached_sparse_w2: std::sync::OnceLock::new(),
            cached_sparse_w13: std::sync::OnceLock::new(),
        })
    }

    /// Keep `columns` of this matrix unquantized: `values` holds their FP32
    /// weights row-major (`[out_dim][columns.len()]`). The columns must be
    /// sorted, unique, below `in_dim` and at least one, and the codes there
    /// zero (the quantizer computed codes and scales with them zeroed).
    pub fn with_exceptions(mut self, columns: Vec<i32>, values: Vec<f32>) -> anyhow::Result<Self> {
        self.check_exception_columns(&columns)?;
        ensure!(
            self.out_dim.checked_mul(columns.len()) == Some(values.len()),
            "exception values shape"
        );
        ensure!(values.iter().all(|v| v.is_finite()), "nonfinite exception value");
        for &column in &columns {
            let column = column as usize;
            let zero = match &self.codes {
                Codes::I8(codes) => (0..self.out_dim).all(|r| codes[r * self.in_dim + column] == 0),
                Codes::I16(codes) => (0..self.out_dim).all(|r| codes[r * self.in_dim + column] == 0),
                Codes::U4G32Asym { .. } => anyhow::bail!("exception columns are not supported on W4G32 matrices"),
            };
            ensure!(zero, "nonzero code in exception column {column}");
        }
        self.exceptions = Some(Box::new(Exceptions::new(
            crate::buf::Buf::Owned(columns),
            crate::buf::Buf::Owned(values),
        )));
        #[cfg(target_arch = "x86_64")]
        {
            self.cached_i16_panels = std::sync::OnceLock::new();
            self.cached_i8_panels = std::sync::OnceLock::new();
        }
        self.cached_sparse_w2 = std::sync::OnceLock::new();
        self.cached_sparse_w13 = std::sync::OnceLock::new();
        Ok(self)
    }

    /// [`QuantLinear::with_exceptions`] from `count` I32 columns and their
    /// FP32 values in byte ranges of a kernel-ready model file. The columns
    /// are checked and the values must be finite; the zero codes at the
    /// columns are trusted like the codes of [`QuantLinear::from_mapped`]
    /// (checking them would read every page of the codes; the file's tensor
    /// digest, checked on request, covers them).
    pub(crate) fn with_mapped_exceptions(
        mut self,
        map: &std::sync::Arc<memmap2::Mmap>,
        columns: std::ops::Range<usize>,
        values: std::ops::Range<usize>,
        count: usize,
    ) -> anyhow::Result<Self> {
        let columns = crate::buf::Buf::<i32>::mapped(map, columns, count)?;
        self.check_exception_columns(&columns)?;
        // `count <= in_dim` now, so the product fits like the codes' size.
        let values = crate::buf::Buf::<f32>::mapped(map, values, self.out_dim * count)?;
        ensure!(values.iter().all(|v| v.is_finite()), "nonfinite exception value");
        self.exceptions = Some(Box::new(Exceptions::new(columns, values)));
        #[cfg(target_arch = "x86_64")]
        {
            self.cached_i16_panels = std::sync::OnceLock::new();
            self.cached_i8_panels = std::sync::OnceLock::new();
        }
        self.cached_sparse_w2 = std::sync::OnceLock::new();
        self.cached_sparse_w13 = std::sync::OnceLock::new();
        Ok(self)
    }

    /// Validate that `columns` is non-empty, strictly ascending, and in `0..in_dim`.
    fn check_exception_columns(&self, columns: &[i32]) -> anyhow::Result<()> {
        ensure!(self.exceptions.is_none(), "exception columns already set");
        ensure!(!columns.is_empty(), "empty exception column set");
        ensure!(
            columns.windows(2).all(|pair| pair[0] < pair[1]),
            "exception columns must be sorted and unique"
        );
        ensure!(
            columns[0] >= 0 && (columns[columns.len() - 1] as usize) < self.in_dim,
            "exception column outside the {} inputs",
            self.in_dim
        );
        Ok(())
    }

    /// A matrix whose codes (`bits` = 8 or 16) and FP32 scales are byte
    /// ranges of a kernel-ready model file, used in place. Shapes, sizes and
    /// alignment are checked; code values are trusted (the file was written
    /// by `Model::write_packed` from a validated matrix).
    pub(crate) fn from_mapped(
        out_dim: usize,
        in_dim: usize,
        group_size: usize,
        bits: u32,
        map: &std::sync::Arc<memmap2::Mmap>,
        codes: std::ops::Range<usize>,
        scales: std::ops::Range<usize>,
    ) -> anyhow::Result<Self> {
        ensure!(
            out_dim > 0 && in_dim > 0 && [32, 64].contains(&group_size),
            "invalid mapped matrix shape/group"
        );
        let elements = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| anyhow::anyhow!("mapped matrix shape overflow"))?;
        let codes = match bits {
            8 => Codes::I8(crate::buf::Buf::mapped(map, codes, elements)?),
            16 => Codes::I16(crate::buf::Buf::mapped(map, codes, elements)?),
            _ => anyhow::bail!("mapped codes must be 8 or 16 bits"),
        };
        let scale_count = out_dim
            .checked_mul(in_dim.div_ceil(group_size))
            .ok_or_else(|| anyhow::anyhow!("mapped scales shape overflow"))?;
        let scales = crate::buf::Buf::mapped(map, scales, scale_count)?;
        Ok(Self {
            out_dim,
            in_dim,
            group_size,
            codes,
            scales,
            exceptions: None,
            #[cfg(target_arch = "x86_64")]
            cached_i16_panels: std::sync::OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            cached_i8_panels: std::sync::OnceLock::new(),
            cached_sparse_w2: std::sync::OnceLock::new(),
            cached_sparse_w13: std::sync::OnceLock::new(),
        })
    }

    /// Map a W4G32 asymmetric matrix directly from a kernel-ready model file
    /// (`packed` split-half U8 nibbles `[out_dim, in_dim / 2]` and interleaved
    /// BF16 `(scale, zero)` U32 words `[out_dim, in_dim / 32]`).
    pub(crate) fn from_mapped_u4g32(
        out_dim: usize,
        in_dim: usize,
        map: &std::sync::Arc<memmap2::Mmap>,
        packed: std::ops::Range<usize>,
        sz: std::ops::Range<usize>,
    ) -> anyhow::Result<Self> {
        ensure!(
            out_dim > 0 && in_dim > 0 && in_dim.is_multiple_of(32),
            "invalid mapped W4G32 matrix shape {out_dim}x{in_dim}"
        );
        let packed_len = out_dim
            .checked_mul(in_dim / 2)
            .ok_or_else(|| anyhow::anyhow!("mapped W4G32 packed shape overflow"))?;
        let sz_len = out_dim
            .checked_mul(in_dim / 32)
            .ok_or_else(|| anyhow::anyhow!("mapped W4G32 sz shape overflow"))?;
        let packed = crate::buf::Buf::mapped(map, packed, packed_len)?;
        let sz = crate::buf::Buf::mapped(map, sz, sz_len)?;
        check_u4g32_sz(&sz[..])?;
        Ok(Self {
            out_dim,
            in_dim,
            group_size: 32,
            codes: Codes::U4G32Asym { packed, sz },
            scales: crate::buf::Buf::Owned(Vec::new()),
            exceptions: None,
            #[cfg(target_arch = "x86_64")]
            cached_i16_panels: std::sync::OnceLock::new(),
            #[cfg(target_arch = "x86_64")]
            cached_i8_panels: std::sync::OnceLock::new(),
            cached_sparse_w2: std::sync::OnceLock::new(),
            cached_sparse_w13: std::sync::OnceLock::new(),
        })
    }

    /// Group size of the scales.
    pub(crate) fn group_size(&self) -> usize {
        self.group_size
    }

    /// Raw code bytes (i8 or little-endian i16) and scale bytes.
    pub(crate) fn raw_parts(&self) -> (&[u8], &[u8]) {
        match &self.codes {
            Codes::I8(c) => (c.bytes(), self.scales.bytes()),
            Codes::I16(c) => (c.bytes(), self.scales.bytes()),
            Codes::U4G32Asym { packed, sz } => (packed.bytes(), sz.bytes()),
        }
    }

    /// Raw exception column (I32) and value (FP32) bytes, for writing
    /// kernel-ready files; `None` without exception columns.
    pub(crate) fn raw_exceptions(&self) -> Option<(&[u8], &[u8])> {
        self.exceptions.as_ref().map(|e| (e.columns.bytes(), e.values.bytes()))
    }

    /// Same reconstructed weights at every phase. Large-M uses one reusable
    /// dense scratch matrix, never the original full-precision weights.
    ///
    /// 1..=32 rows (chunked in 1..=12-row passes) compute each output with the
    /// FP32 GEMV kernel's exact operation sequence over `fl(code * scale)`
    /// weights (four phase accumulators, the same reduction tree and scalar
    /// tail on AVX2; the same iterator sum on the scalar path). The result is
    /// therefore bitwise equal to `kernels::linear_with_simd` on the
    /// dequantized matrix, which also makes large-M (dequantize, then the same
    /// GEMM) consistent by construction. NaN/Inf are not scanned here: they
    /// propagate exactly as in the FP32 graph and are rejected by greedy
    /// selection.
    ///
    /// Exception columns: 1..=32 rows add one fused multiply-add per exception
    /// column, in ascending column order, to the kernel's result over the codes
    /// (which are zero there), with the same scalar code for one row and for
    /// several, so each row stays bitwise its single-row product. That is
    /// bitwise `kernels::linear_with_simd` on the dequantized matrix with the
    /// exception columns zeroed, followed by those FMAs; large-M uses the exact
    /// weights in place ([`QuantLinear::dequantize_row`]), which differs from
    /// the decode order by rounding only.
    pub(crate) fn linear(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        scratch: &mut Scratch,
        simd: crate::kernels::Simd,
    ) -> anyhow::Result<()> {
        ensure!(rows.checked_mul(self.in_dim) == Some(input.len()), "W8 input shape");
        ensure!(rows.checked_mul(self.out_dim) == Some(output.len()), "W8 output shape");
        simd.validate().map_err(anyhow::Error::msg)?;
        if rows == 0 {
            return Ok(());
        }
        if rows > SMALL_M_MAX_ROWS
            && self.panel_shaped()
            && let Some(isa) = crate::kernels::VectorIsa::for_simd(simd)
        {
            // Prefill: dequantize once into cache-resident panels (see
            // `kernels::panel_gemm`); rounding-level different from the path below.
            use crate::kernels::panel_gemm;
            panel_gemm::pack_panels(
                self.out_dim,
                self.in_dim,
                |r, dst| self.dequantize_row_with_simd(r, dst, simd),
                &mut scratch.dense,
            );
            panel_gemm::gemm(
                isa,
                input,
                rows,
                self.in_dim,
                &scratch.dense,
                self.out_dim,
                None,
                panel_gemm::Epilogue::Store(output),
            );
            return Ok(());
        }
        if rows > SMALL_M_MAX_ROWS {
            scratch.dense.resize(self.out_dim * self.in_dim, 0.0);
            scratch
                .dense
                .par_chunks_mut(self.in_dim)
                .enumerate()
                .for_each(|(row, dst)| self.dequantize_row_with_simd(row, dst, simd));
            crate::kernels::linear_with_simd(input, rows, self.in_dim, &scratch.dense, self.out_dim, output, simd);
            return Ok(());
        }
        let output = &OutputCell(output.as_mut_ptr());
        self.small_m(input, rows, simd, |channel, row, value| {
            // SAFETY: (row, channel) lies inside `rows * out_dim`; one task
            // writes each channel for all rows.
            unsafe { *output_ptr(output).add(row * self.out_dim + channel) = value };
        });
        Ok(())
    }

    /// Fused W13 projection and squared-ReLU gate for 1..=32 rows on the
    /// interleaved `[gate_i, up_i]` layout: `gated[row][i]` uses the same two
    /// dot products (exception columns included) and gate expression as
    /// `linear` followed by `kernels::squared_relu_gate`, bit for bit.
    pub(crate) fn linear_glu(
        &self,
        input: &[f32],
        rows: usize,
        gated: &mut [f32],
        scratch: &mut Scratch,
        simd: crate::kernels::Simd,
    ) -> anyhow::Result<bool> {
        ensure!(rows.checked_mul(self.in_dim) == Some(input.len()), "W8 input shape");
        ensure!(self.out_dim.is_multiple_of(2), "GLU needs interleaved gate/up rows");
        let ffn = self.out_dim / 2;
        ensure!(rows.checked_mul(ffn) == Some(gated.len()), "W8 GLU shape");
        simd.validate().map_err(anyhow::Error::msg)?;
        if rows > SMALL_M_MAX_ROWS
            && self.panel_shaped()
            && let Some(isa) = crate::kernels::VectorIsa::for_simd(simd)
        {
            // Prefill: the gate runs in the GEMM epilogue, so the interleaved
            // intermediate is never stored.
            use crate::kernels::panel_gemm;
            panel_gemm::pack_panels(
                self.out_dim,
                self.in_dim,
                |r, dst| self.dequantize_row_with_simd(r, dst, simd),
                &mut scratch.dense,
            );
            panel_gemm::gemm(
                isa,
                input,
                rows,
                self.in_dim,
                &scratch.dense,
                self.out_dim,
                None,
                panel_gemm::Epilogue::Glu(gated),
            );
            return Ok(true);
        }
        if rows == 0 || rows > SMALL_M_MAX_ROWS {
            return Ok(false);
        }
        let out = OutputPtr(gated.as_mut_ptr());
        let in_dim = self.in_dim;
        let dot = self.dot_fn(simd);
        let dot_rows = if rows > 1 {
            self.dot_rows_fn(simd)
        } else {
            DotRows::None
        };
        let tasks = balanced_tasks(ffn);
        let block = ffn.div_ceil(tasks);
        crate::team::for_each_static(ffn.div_ceil(block), |b| {
            let out = out.get();
            let (mut gates, mut ups) = ([0.0_f32; MAX_SMALL_M_CHUNK], [0.0_f32; MAX_SMALL_M_CHUNK]);
            for i in b * block..((b + 1) * block).min(ffn) {
                let (gate_row, up_row) = (2 * i, 2 * i + 1);
                let mut row0 = 0;
                while row0 < rows {
                    let chunk = (rows - row0).min(MAX_SMALL_M_CHUNK);
                    let x_chunk = &input[row0 * in_dim..(row0 + chunk) * in_dim];
                    if chunk > 1 && self.rows_dot(dot_rows, x_chunk, chunk, gate_row, &mut gates, simd) {
                        self.rows_dot(dot_rows, x_chunk, chunk, up_row, &mut ups, simd);
                        for r in 0..chunk {
                            // SAFETY: (row0 + r, i) lies inside `rows * ffn`; disjoint tasks.
                            unsafe {
                                *out.add((row0 + r) * ffn + i) = crate::kernels::squared_relu_glu(gates[r], ups[r]);
                            }
                        }
                    } else {
                        for r in 0..chunk {
                            let x = &x_chunk[r * in_dim..(r + 1) * in_dim];
                            let gate = self.row_dot(dot, x, gate_row, simd);
                            let up = self.row_dot(dot, x, up_row, simd);
                            // SAFETY: (row0 + r, i) lies inside `rows * ffn`; disjoint tasks.
                            unsafe {
                                *out.add((row0 + r) * ffn + i) = crate::kernels::squared_relu_glu(gate, up);
                            }
                        }
                    }
                    row0 += chunk;
                }
            }
        });
        Ok(true)
    }

    /// Prefill product through `kernels::panel_gemm` with a folded row scale
    /// (RMS norm) and a fused epilogue (store, gate or residual add). The
    /// caller checks `panel_gemm` first. `kernel` is the plan's
    /// (`kernels::prefill_plan`); the INT16 panels take only a matrix that
    /// [`Self::fits_i16_panels`], which the plan checks for every body
    /// matrix, and panic on any other, so that no matrix silently runs the
    /// FP32 panels under a plan that reports INT16.
    pub(crate) fn prefill(
        &self,
        input: &[f32],
        rows: usize,
        row_scale: Option<&[f32]>,
        epilogue: crate::kernels::panel_gemm::Epilogue<'_>,
        scratch: &mut Scratch,
        kernel: crate::kernels::PrefillProjection,
    ) {
        use crate::kernels::{PrefillProjection, Simd, VectorIsa, panel_gemm};
        assert_eq!(input.len(), rows * self.in_dim, "prefill input shape");
        #[cfg(target_arch = "x86_64")]
        {
            use crate::kernels::{panel_i8, panel_i16};
            // Carbon guardrail 1: when `PanelI8Vnni` is requested, run `vpdpbusd` on W8G64
            // matrices (`fits_i8_panels`) and fall back seamlessly to `panel_i16::Isa::Vnni`
            // on mixed W4G32 layers.
            if kernel == PrefillProjection::PanelI8Vnni && self.fits_i8_panels() {
                assert!(panel_i8::Isa::Vnni.available(), "panel-i8-vnni requires AVX512-VNNI");
                let build_panels = |out: &mut panel_i8::Panels| {
                    let Codes::I8(codes) = &self.codes else {
                        unreachable!("fits_i8_panels checked Codes::I8");
                    };
                    panel_i8::pack::<{ panel_i8::NR }>(self.out_dim, self.in_dim, codes, &self.scales, out);
                    if let Some(exceptions) = &self.exceptions {
                        panel_i8::pack_exceptions::<{ panel_i8::NR }>(
                            self.out_dim,
                            &exceptions.columns,
                            &exceptions.values,
                            out,
                        );
                    }
                };
                let panels = if self.in_dim >= 256 {
                    self.cached_i8_panels
                        .get_or_init(|| {
                            let mut panels = Box::new(panel_i8::Panels::default());
                            build_panels(&mut panels);
                            panels
                        })
                        .as_ref()
                } else {
                    build_panels(&mut scratch.i8);
                    &scratch.i8
                };
                panel_i8::gemm::<{ panel_i8::NR }>(
                    panel_i8::Isa::Vnni,
                    input,
                    rows,
                    self.in_dim,
                    panels,
                    self.out_dim,
                    row_scale,
                    epilogue,
                );
                return;
            }
            let isa = match kernel {
                PrefillProjection::PanelI16Vnni | PrefillProjection::PanelI8Vnni => Some(panel_i16::Isa::Vnni),
                PrefillProjection::PanelI16Avx2 => Some(panel_i16::Isa::Avx2),
                PrefillProjection::GemmF32
                | PrefillProjection::PanelAvx512
                | PrefillProjection::PanelAvx2
                | PrefillProjection::PanelNeon => None,
            };
            if let Some(isa) = isa {
                assert!(
                    self.fits_i16_panels() && isa.available(),
                    "the plan's {kernel} projections cannot take this {}x{} matrix of {}-bit codes in groups of {} \
                     on this CPU: `prefill_plan` must plan the FP32 panels for its body",
                    self.out_dim,
                    self.in_dim,
                    self.bits(),
                    self.group_size,
                );
                let build_panels = |out: &mut panel_i16::Panels| {
                    match &self.codes {
                        Codes::I8(codes) => {
                            // Exact INT32 group sums of INT16 activations and 8-bit
                            // codes; only the activations round (see `panel_i16`).
                            panel_i16::pack::<{ panel_i16::NR }>(self.out_dim, self.in_dim, codes, &self.scales, out);
                        }
                        Codes::U4G32Asym { packed, sz } => {
                            panel_i16::pack_u4g32::<{ panel_i16::NR }>(self.out_dim, self.in_dim, packed, sz, out);
                        }
                        Codes::I16(_) => unreachable!("fits_i16_panels checked the code width"),
                    }
                    if let Some(exceptions) = &self.exceptions {
                        panel_i16::pack_exceptions::<{ panel_i16::NR }>(
                            self.out_dim,
                            &exceptions.columns,
                            &exceptions.values,
                            out,
                        );
                    }
                };
                let panels = if self.in_dim >= 256 {
                    self.cached_i16_panels
                        .get_or_init(|| {
                            let mut panels = Box::new(panel_i16::Panels::default());
                            build_panels(&mut panels);
                            panels
                        })
                        .as_ref()
                } else {
                    build_panels(&mut scratch.i16);
                    &scratch.i16
                };
                panel_i16::gemm::<{ panel_i16::NR }>(
                    isa,
                    input,
                    rows,
                    self.in_dim,
                    panels,
                    self.out_dim,
                    row_scale,
                    epilogue,
                );
                return;
            }
        }
        let (fp32_isa, fill_simd) = match kernel {
            PrefillProjection::PanelAvx512 => (VectorIsa::Avx512, Simd::Auto),
            PrefillProjection::PanelAvx2 => (VectorIsa::Avx2, Simd::Avx2),
            PrefillProjection::PanelNeon => (VectorIsa::Neon, Simd::Neon),
            PrefillProjection::GemmF32
            | PrefillProjection::PanelI16Vnni
            | PrefillProjection::PanelI16Avx2
            | PrefillProjection::PanelI8Vnni => {
                panic!("unexpected FP32 panel kernel {kernel}")
            }
        };
        panel_gemm::pack_panels(
            self.out_dim,
            self.in_dim,
            |r, dst| self.dequantize_row_with_simd(r, dst, fill_simd),
            &mut scratch.dense,
        );
        panel_gemm::gemm(
            fp32_isa,
            input,
            rows,
            self.in_dim,
            &scratch.dense,
            self.out_dim,
            row_scale,
            epilogue,
        );
    }

    /// Whether large-M products use `kernels::panel_gemm` here.
    #[cfg(test)]
    pub(crate) fn panel_gemm(&self, simd: crate::kernels::Simd) -> bool {
        crate::kernels::VectorIsa::for_simd(simd).is_some() && self.panel_shaped()
    }
    /// Whether the output dimension fills whole panels (`kernels::panel_gemm::NR`).
    pub(crate) fn panel_shaped(&self) -> bool {
        self.out_dim.is_multiple_of(crate::kernels::panel_gemm::NR)
    }
    /// Whether the INT16 prefill panels (`kernels::panel_i16`) hold this
    /// matrix: 8-bit codes in groups of 64 (with optional FP32 exception
    /// columns) or 4-bit asymmetric codes in groups of 32 (re-quantized into
    /// 10-bit `W10_QMAX = 1020` panel codes per 64 inputs), an output
    /// dimension that fills whole 32-row panels and an input dimension that
    /// is a multiple of 64.
    pub(crate) fn fits_i16_panels(&self) -> bool {
        fits_i16_panels(self.bits(), self.group_size, self.out_dim, self.in_dim)
    }

    /// Whether the INT8 `vpdpbusd` prefill panels (`kernels::panel_i8`) hold this
    /// matrix: 8-bit symmetric codes in groups of 64, 32-aligned outputs, 64-aligned inputs.
    pub(crate) fn fits_i8_panels(&self) -> bool {
        self.bits() == 8
            && self.group_size == 64
            && self.out_dim.is_multiple_of(I16_PANEL_ROWS)
            && self.in_dim.is_multiple_of(64)
    }

    /// The dot kernel for this matrix's code type, group size and backend.
    fn dot_fn(&self, simd: crate::kernels::Simd) -> Dot {
        match self.codes {
            Codes::I8(_) => Dot::I8(select_dot::<i8>(self.group_size, simd)),
            Codes::I16(_) => Dot::I16(select_dot::<i16>(self.group_size, simd)),
            Codes::U4G32Asym { .. } => Dot::U4G32(select_dot_u4g32(simd)),
        }
    }

    /// The multi-row dot kernel for this matrix (`DotRows::None` where the
    /// backend has none).
    fn dot_rows_fn(&self, simd: crate::kernels::Simd) -> DotRows {
        match self.codes {
            Codes::I8(_) => select_dot_rows::<i8>(self.group_size, simd).map_or(DotRows::None, DotRows::I8),
            Codes::I16(_) => select_dot_rows::<i16>(self.group_size, simd).map_or(DotRows::None, DotRows::I16),
            Codes::U4G32Asym { .. } => select_dot_rows_u4g32(simd).map_or(DotRows::None, DotRows::U4G32),
        }
    }

    /// `row_dot` of every row of `input` (`rows <= 12`) with output row
    /// `channel` into `out`, bitwise per row; false if `dot` is `None`.
    #[inline(always)]
    fn rows_dot(
        &self,
        dot: DotRows,
        input: &[f32],
        rows: usize,
        channel: usize,
        out: &mut [f32],
        simd: crate::kernels::Simd,
    ) -> bool {
        let (in_dim, groups) = (self.in_dim, self.in_dim.div_ceil(self.group_size));
        match (dot, &self.codes) {
            (DotRows::I8(f), Codes::I8(codes)) => {
                let scales = &self.scales[channel * groups..(channel + 1) * groups];
                let span = channel * in_dim..(channel + 1) * in_dim;
                f(input, in_dim, rows, &codes[span], scales, out);
            }
            (DotRows::I16(f), Codes::I16(codes)) => {
                let scales = &self.scales[channel * groups..(channel + 1) * groups];
                let span = channel * in_dim..(channel + 1) * in_dim;
                f(input, in_dim, rows, &codes[span], scales, out);
            }
            (DotRows::U4G32(f), Codes::U4G32Asym { packed, sz }) => {
                let p_span = channel * (in_dim / 2)..(channel + 1) * (in_dim / 2);
                let sz_span = channel * groups..(channel + 1) * groups;
                f(input, in_dim, rows, &packed[p_span], &sz[sz_span], out);
            }
            (DotRows::None, _) => return false,
            _ => unreachable!("dot kernel selected for another code type"),
        }
        if let Some(exceptions) = &self.exceptions {
            // The kernel is bitwise `row_dot`'s per row; so is this pass.
            for (row, value) in out[..rows].iter_mut().enumerate() {
                *value = exceptions.accumulate(&input[row * in_dim..(row + 1) * in_dim], channel, *value, simd);
            }
        }
        true
    }

    /// `dot` of `x` with output row `channel`, then the exception columns.
    #[inline(always)]
    fn row_dot(&self, dot: Dot, x: &[f32], channel: usize, simd: crate::kernels::Simd) -> f32 {
        let (in_dim, groups) = (self.in_dim, self.in_dim.div_ceil(self.group_size));
        let value = match (dot, &self.codes) {
            (Dot::I8(f), Codes::I8(codes)) => {
                let scales = &self.scales[channel * groups..(channel + 1) * groups];
                let span = channel * in_dim..(channel + 1) * in_dim;
                f(x, &codes[span], scales)
            }
            (Dot::I16(f), Codes::I16(codes)) => {
                let scales = &self.scales[channel * groups..(channel + 1) * groups];
                let span = channel * in_dim..(channel + 1) * in_dim;
                f(x, &codes[span], scales)
            }
            (Dot::U4G32(f), Codes::U4G32Asym { packed, sz }) => {
                let p_span = channel * (in_dim / 2)..(channel + 1) * (in_dim / 2);
                let sz_span = channel * groups..(channel + 1) * groups;
                f(x, &packed[p_span], &sz[sz_span])
            }
            _ => unreachable!("dot kernel selected for another code type"),
        };
        match &self.exceptions {
            Some(exceptions) => exceptions.accumulate(x, channel, value, simd),
            None => value,
        }
    }

    /// Every (channel, row) output of a 1..=32-row product, in balanced
    /// 1..=12-row chunks per channel; a task reuses a channel's codes across rows.
    fn small_m(
        &self,
        input: &[f32],
        rows: usize,
        simd: crate::kernels::Simd,
        write: impl Fn(usize, usize, f32) + Sync,
    ) {
        let (in_dim, out_dim) = (self.in_dim, self.out_dim);
        let dot = self.dot_fn(simd);
        // Several rows (draft verification) decode each weight chunk once.
        let dot_rows = if rows > 1 {
            self.dot_rows_fn(simd)
        } else {
            DotRows::None
        };
        let block = out_dim.div_ceil(balanced_tasks(out_dim));
        crate::team::for_each_static(out_dim.div_ceil(block), |b| {
            let mut values = [0.0_f32; MAX_SMALL_M_CHUNK];
            for channel in b * block..((b + 1) * block).min(out_dim) {
                let mut row0 = 0;
                while row0 < rows {
                    let chunk = (rows - row0).min(MAX_SMALL_M_CHUNK);
                    let x_chunk = &input[row0 * in_dim..(row0 + chunk) * in_dim];
                    if chunk > 1 && self.rows_dot(dot_rows, x_chunk, chunk, channel, &mut values, simd) {
                        for (r, &value) in values[..chunk].iter().enumerate() {
                            write(channel, row0 + r, value);
                        }
                    } else {
                        for r in 0..chunk {
                            write(
                                channel,
                                row0 + r,
                                self.row_dot(dot, &x_chunk[r * in_dim..(r + 1) * in_dim], channel, simd),
                            );
                        }
                    }
                    row0 += chunk;
                }
            }
        });
    }
}

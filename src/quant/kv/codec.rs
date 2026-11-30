//! Scalar and SIMD block quantization of the split cache: BF16 scales,
//! 4-, 8- and 16-bit codes.
use anyhow::ensure;

use super::rotation::{BLOCK, Block};

/// Allocate zeroed KV tail storage, returning an error if allocation fails.
pub(super) fn zeroed_tail<T: bytemuck::Zeroable>(len: usize) -> anyhow::Result<Vec<T>> {
    bytemuck::allocation::try_zeroed_vec(len).map_err(|()| anyhow::anyhow!("cannot allocate split KV tail"))
}

/// The 8-bit step of `values`: their absmax over 127, at least the smallest
/// subnormal unless every value is 0.
pub(super) fn q8_scale(values: &[f32]) -> f32 {
    q8_scale_of_max(values.iter().fold(0.0_f32, |a, &b| a.max(b.abs())))
}

fn q8_scale_of_max(max: f32) -> f32 {
    if max == 0.0 {
        0.0
    } else {
        ((max as f64 / 127.0) as f32).max(f32::from_bits(1))
    }
}

/// The 16-bit step of `values`: their absmax over 32,767, at least the
/// smallest subnormal unless every value is 0.
pub(super) fn q16_scale(values: &[f32]) -> f32 {
    q16_scale_of_max(values.iter().fold(0.0_f32, |a, &b| a.max(b.abs())))
}

/// Computes the 16-bit quantization step from a precomputed block absmax.
pub(super) fn q16_scale_of_max(max: f32) -> f32 {
    if max == 0.0 {
        0.0
    } else {
        ((max as f64 / 32767.0) as f32).max(f32::from_bits(1))
    }
}

/// The 4-bit step of `values`: their absmax over 7, at least the smallest
/// subnormal unless every value is 0.
fn q4_scale(values: &[f32]) -> f32 {
    q4_scale_of_max(values.iter().fold(0.0_f32, |a, &b| a.max(b.abs())))
}

fn q4_scale_of_max(max: f32) -> f32 {
    if max == 0.0 {
        0.0
    } else {
        ((max as f64 / 7.0) as f32).max(f32::from_bits(1))
    }
}

/// AVX-512F finite check + absmax over 32 `f32` values. Returns `None` if any
/// value is non-finite.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn absmax32_avx512(values: *const f32) -> Option<f32> {
    use std::arch::x86_64::*;
    unsafe {
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
        let inf = _mm512_set1_ps(f32::INFINITY);
        let a0 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(_mm512_loadu_ps(values)), abs_mask));
        let a1 = _mm512_castsi512_ps(_mm512_and_epi32(
            _mm512_castps_si512(_mm512_loadu_ps(values.add(16))),
            abs_mask,
        ));
        let ok0 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a0, inf);
        let ok1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(a1, inf);
        if (ok0 & ok1) != u16::MAX {
            return None;
        }
        let m512 = _mm512_max_ps(a0, a1);
        let m256 = _mm256_max_ps(
            _mm512_castps512_ps256(m512),
            _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(m512))),
        );
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps::<1>(m256));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        Some(_mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64))))
    }
}

/// AVX2 finite check + absmax over 32 `f32` values. Returns `None` if any
/// value is non-finite.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn absmax32_avx2(values: *const f32) -> Option<f32> {
    use std::arch::x86_64::*;
    unsafe {
        let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
        let inf = _mm256_set1_ps(f32::INFINITY);
        let a0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(values)), abs_mask));
        let a1 = _mm256_castsi256_ps(_mm256_and_si256(
            _mm256_castps_si256(_mm256_loadu_ps(values.add(8))),
            abs_mask,
        ));
        let a2 = _mm256_castsi256_ps(_mm256_and_si256(
            _mm256_castps_si256(_mm256_loadu_ps(values.add(16))),
            abs_mask,
        ));
        let a3 = _mm256_castsi256_ps(_mm256_and_si256(
            _mm256_castps_si256(_mm256_loadu_ps(values.add(24))),
            abs_mask,
        ));
        let ok = _mm256_and_ps(
            _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(a0, inf),
                _mm256_cmp_ps::<_CMP_LT_OQ>(a1, inf),
            ),
            _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(a2, inf),
                _mm256_cmp_ps::<_CMP_LT_OQ>(a3, inf),
            ),
        );
        if _mm256_movemask_ps(ok) != 0xFF {
            return None;
        }
        let m256 = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps::<1>(m256));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        Some(_mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps::<1>(m64, m64))))
    }
}

/// Shared AVX-512F `f64` divide + clamp(`±limit`) + ties-to-even round of 32
/// `f32` values into two 16-lane `i16` vectors (`[0..16]`, `[16..32]`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn div_clamp_round_i16_avx512(vp: *const f32, scale: f32, limit: f64) -> [std::arch::x86_64::__m256i; 2] {
    use std::arch::x86_64::*;
    unsafe {
        let scale_v = _mm512_set1_pd(f64::from(scale));
        let pos_lim = _mm512_set1_pd(limit);
        let neg_lim = _mm512_set1_pd(-limit);
        let quant8 = |off: usize| {
            _mm512_cvtpd_epi32(_mm512_max_pd(
                _mm512_min_pd(
                    _mm512_div_pd(_mm512_cvtps_pd(_mm256_loadu_ps(vp.add(off))), scale_v),
                    pos_lim,
                ),
                neg_lim,
            ))
        };
        let (i0, i1, i2, i3) = (quant8(0), quant8(8), quant8(16), quant8(24));
        [
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i0, i1)),
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i2, i3)),
        ]
    }
}

/// Shared AVX2 `f64` divide + clamp(`±limit`) + ties-to-even round of 32 `f32`
/// values into two 16-lane `i16` vectors (`[0..16]`, `[16..32]`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn div_clamp_round_i16_avx2(vp: *const f32, scale: f32, limit: f64) -> [std::arch::x86_64::__m256i; 2] {
    use std::arch::x86_64::*;
    unsafe {
        let scale_v = _mm256_set1_pd(f64::from(scale));
        let pos_lim = _mm256_set1_pd(limit);
        let neg_lim = _mm256_set1_pd(-limit);
        let quant4 = |off: usize| {
            _mm256_cvtpd_epi32(_mm256_max_pd(
                _mm256_min_pd(
                    _mm256_div_pd(_mm256_cvtps_pd(_mm_loadu_ps(vp.add(off))), scale_v),
                    pos_lim,
                ),
                neg_lim,
            ))
        };
        let mut p16 = [_mm256_setzero_si256(); 2];
        for (slot, pair) in p16.iter_mut().enumerate() {
            let b = slot * 16;
            let i01 = _mm256_set_m128i(quant4(b + 4), quant4(b));
            let i23 = _mm256_set_m128i(quant4(b + 12), quant4(b + 8));
            *pair = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i01, i23));
        }
        p16
    }
}

/// Packs two 16-lane `i16` vectors of codes in `-7..=7` into 16 nibble-paired
/// bytes (`byte i = (c[2i] & 0x0F) | (c[2i + 1] << 4)`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pack_q4_nibbles_avx2(p01: std::arch::x86_64::__m256i, p23: std::arch::x86_64::__m256i, dst: &mut [u8; 16]) {
    use std::arch::x86_64::*;
    unsafe {
        let packed_i8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
        let low = _mm256_and_si256(packed_i8, _mm256_set1_epi16(0x000F));
        let high = _mm256_and_si256(_mm256_srli_epi16(packed_i8, 4), _mm256_set1_epi16(0x00F0));
        let combined = _mm256_or_si256(low, high);
        let bytes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(combined, _mm256_setzero_si256()));
        _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm256_castsi256_si128(bytes));
    }
}

/// Quantize 32 finite `f32` values into 32 `i8` codes and a BF16 scale using
/// AVX-512F `f64` division + round-to-nearest-even (`vcvtpd2dq`), bitwise
/// identical to scalar [`q8_scale`] / [`q8_code`].
///
/// # Safety
/// The CPU must support `avx2` and `avx512f`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize_q8_block_avx512(values: &[f32; 32], dst: &mut [i8; 32]) -> anyhow::Result<u16> {
    use std::arch::x86_64::*;
    unsafe {
        let Some(max) = absmax32_avx512(values.as_ptr()) else {
            anyhow::bail!("rotated KV group overflows");
        };
        let stored = bf16_up(q8_scale_of_max(max));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Ok(stored);
        }
        let [p01, p23] = div_clamp_round_i16_avx512(values.as_ptr(), scale, 127.0);
        let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
        _mm256_storeu_si256(dst.as_mut_ptr().cast(), packed);
        if !(127.0_f32 * scale).is_finite() {
            for &code in dst.iter() {
                ensure!((code as f32 * scale).is_finite(), "Q8 KV conversion overflow");
            }
        }
        Ok(stored)
    }
}

/// Quantize 32 finite `f32` values into 32 `i16` codes and a BF16 scale using
/// AVX-512F `f64` division + round-to-nearest-even (`vcvtpd2dq`), bitwise
/// identical to scalar [`q16_scale`] / [`q16_code`].
///
/// # Safety
/// The CPU must support `avx2` and `avx512f`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize_q16_block_avx512(values: &[f32; 32], dst: &mut [i16; 32]) -> anyhow::Result<u16> {
    use std::arch::x86_64::*;
    unsafe {
        let Some(max) = absmax32_avx512(values.as_ptr()) else {
            anyhow::bail!("rotated KV group overflows");
        };
        let stored = bf16_up(q16_scale_of_max(max));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Ok(stored);
        }
        let [p01, p23] = div_clamp_round_i16_avx512(values.as_ptr(), scale, 32767.0);
        _mm256_storeu_si256(dst.as_mut_ptr().cast(), p01);
        _mm256_storeu_si256(dst.as_mut_ptr().add(16).cast(), p23);
        if !(32767.0_f32 * scale).is_finite() {
            for &code in dst.iter() {
                ensure!((code as f32 * scale).is_finite(), "Q16 KV conversion overflow");
            }
        }
        Ok(stored)
    }
}

/// AVX2 [`quantize_q8_block_avx512`], bitwise identical to scalar.
///
/// # Safety
/// The CPU must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize_q8_block_avx2(values: &[f32; 32], dst: &mut [i8; 32]) -> anyhow::Result<u16> {
    use std::arch::x86_64::*;
    unsafe {
        let Some(max) = absmax32_avx2(values.as_ptr()) else {
            anyhow::bail!("rotated KV group overflows");
        };
        let stored = bf16_up(q8_scale_of_max(max));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Ok(stored);
        }
        let [p01, p23] = div_clamp_round_i16_avx2(values.as_ptr(), scale, 127.0);
        let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
        _mm256_storeu_si256(dst.as_mut_ptr().cast(), packed);
        if !(127.0_f32 * scale).is_finite() {
            for &code in dst.iter() {
                ensure!((code as f32 * scale).is_finite(), "Q8 KV conversion overflow");
            }
        }
        Ok(stored)
    }
}

/// AVX2 [`quantize_q16_block_avx512`], bitwise identical to scalar.
///
/// # Safety
/// The CPU must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize_q16_block_avx2(values: &[f32; 32], dst: &mut [i16; 32]) -> anyhow::Result<u16> {
    use std::arch::x86_64::*;
    unsafe {
        let Some(max) = absmax32_avx2(values.as_ptr()) else {
            anyhow::bail!("rotated KV group overflows");
        };
        let stored = bf16_up(q16_scale_of_max(max));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Ok(stored);
        }
        let [p01, p23] = div_clamp_round_i16_avx2(values.as_ptr(), scale, 32767.0);
        _mm256_storeu_si256(dst.as_mut_ptr().cast(), p01);
        _mm256_storeu_si256(dst.as_mut_ptr().add(16).cast(), p23);
        if !(32767.0_f32 * scale).is_finite() {
            for &code in dst.iter() {
                ensure!((code as f32 * scale).is_finite(), "Q16 KV conversion overflow");
            }
        }
        Ok(stored)
    }
}

/// AVX-512F [`q4_block`]: quantizes 32 finite floats into 16 packed nibble
/// bytes and returns the BF16 scale, bitwise identical to scalar [`q4_block`].
///
/// # Safety
/// The CPU must support `avx2` and `avx512f`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize_q4_block_avx512(values: &[f32; 32], dst: &mut [u8; 16]) -> Option<u16> {
    unsafe {
        let max = absmax32_avx512(values.as_ptr())?;
        let stored = bf16_up(q4_scale_of_max(max));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Some(stored);
        }
        let [p01, p23] = div_clamp_round_i16_avx512(values.as_ptr(), scale, 7.0);
        pack_q4_nibbles_avx2(p01, p23, dst);
        Some(stored)
    }
}

/// AVX2 [`quantize_q4_block_avx512`], bitwise identical to scalar [`q4_block`].
///
/// # Safety
/// The CPU must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize_q4_block_avx2(values: &[f32; 32], dst: &mut [u8; 16]) -> Option<u16> {
    unsafe {
        let max = absmax32_avx2(values.as_ptr())?;
        let stored = bf16_up(q4_scale_of_max(max));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Some(stored);
        }
        let [p01, p23] = div_clamp_round_i16_avx2(values.as_ptr(), scale, 7.0);
        pack_q4_nibbles_avx2(p01, p23, dst);
        Some(stored)
    }
}

/// The smallest BF16 value at or above `scale` (a positive finite scale, 0,
/// or NaN), as BF16 bits. Codes quantized against it never exceed the range,
/// and the step grows by at most 2^-8 relative.
pub(super) fn bf16_up(scale: f32) -> u16 {
    if scale.is_nan() {
        return 0x7FC0;
    }
    let bits = scale.to_bits();
    let high = (bits >> 16) as u16;
    if bits & 0xFFFF != 0 { high + 1 } else { high }
}

/// BF16 bits widened exactly to FP32.
#[inline(always)]
pub(super) fn bf16_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// `x` clamped to `±limit` (an integer below 2^51) and rounded to nearest
/// even: `x.round_ties_even().clamp(-limit, limit)` (NaN stays NaN), without
/// the libm call `round_ties_even` costs on baseline x86-64.
#[inline(always)]
pub(super) fn round_clamped(x: f64, limit: f64) -> f64 {
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    (x.clamp(-limit, limit) + SHIFT) - SHIFT
}

/// `value / scale` rounded to nearest even and clamped to ±32,767; 0 for a
/// zero scale.
pub(super) fn q16_code(value: f32, scale: f32) -> i16 {
    if scale == 0.0 {
        0
    } else {
        round_clamped(value as f64 / scale as f64, 32767.0) as i16
    }
}

/// `value / scale` rounded to nearest even and clamped to ±127; 0 for a zero
/// scale.
pub(super) fn q8_code(value: f32, scale: f32) -> i8 {
    if scale == 0.0 {
        0
    } else {
        round_clamped(value as f64 / scale as f64, 127.0) as i8
    }
}

/// `value / scale` rounded to nearest even and clamped to ±7; 0 for a zero
/// scale.
fn q4_code(value: f32, scale: f32) -> i8 {
    if scale == 0.0 {
        0
    } else {
        round_clamped(value as f64 / scale as f64, 7.0) as i8
    }
}

/// Encodes one 32-element block as 4-bit codes, two per byte (element `2i`
/// in the low nibble), against its BF16 absmax scale, and returns the scale's
/// bits. A non-finite value makes the scale NaN, so every element of the
/// block decodes to NaN.
pub(super) fn q4_block(values: &[f32], codes: &mut [u8]) -> u16 {
    debug_assert!(values.len() == 32 && codes.len() == 16);
    let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
        q4_scale(values)
    } else {
        f32::NAN
    });
    let scale = bf16_f32(stored);
    for (byte, pair) in codes.iter_mut().zip(values.chunks_exact(2)) {
        *byte = ((q4_code(pair[0], scale) as u8) & 0x0F) | ((q4_code(pair[1], scale) as u8) << 4);
    }
    stored
}

/// The signed 4-bit code in the low (`high == 0`) or high (`high == 1`)
/// nibble of `byte`, sign-extended.
#[inline(always)]
pub(super) fn nibble(byte: u8, high: usize) -> i8 {
    ((byte << (4 - 4 * high)) as i8) >> 4
}

/// Applies `f` to every 32-element block of `values` with its kind; `kinds`
/// repeats along `values` (one record, or one head after another).
pub(super) fn each_block(values: &mut [f32], kinds: &[Block], f: impl Fn(&mut [f32; BLOCK], Block)) {
    let (blocks, rest) = values.as_chunks_mut::<BLOCK>();
    debug_assert!(rest.is_empty() && blocks.len().is_multiple_of(kinds.len()));
    for (block, &kind) in blocks.iter_mut().zip(kinds.iter().cycle()) {
        f(block, kind);
    }
}

/// Shared 32-float block quantizer abstraction unifying prefix `seal` and tail
/// `push_unique` across `Q8`, `Q16`, and `Q4` formats and across `Avx512`,
/// `Avx2`, and `Scalar` ISAs.
pub(super) trait BlockCodec: Copy + Sync {
    /// Stored integer or packed-nibble code element.
    type Code: Copy + Send + Sync + bytemuck::Zeroable;
    /// Code elements stored per 32-float block (`32` for Q8/Q16, `16` for Q4).
    const CODE_STRIDE: usize;

    /// Quantize a 32-float prefix block with scalar arithmetic, failing on overflow.
    fn seal_block_scalar(values: &[f32; 32], dst: &mut [Self::Code]) -> anyhow::Result<u16>;
    /// Quantize a 32-float generated-tail block with scalar arithmetic (propagating NaN).
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [Self::Code]) -> u16;

    /// AVX2 prefix block quantizer, bitwise identical to [`Self::seal_block_scalar`].
    ///
    /// # Safety
    /// The CPU must support `avx2` and `dst.len() == Self::CODE_STRIDE`.
    #[cfg(target_arch = "x86_64")]
    unsafe fn seal_block_avx2(values: &[f32; 32], dst: &mut [Self::Code]) -> anyhow::Result<u16>;
    /// AVX-512F prefix block quantizer, bitwise identical to [`Self::seal_block_scalar`].
    ///
    /// # Safety
    /// The CPU must support `avx2` and `avx512f`, and `dst.len() == Self::CODE_STRIDE`.
    #[cfg(target_arch = "x86_64")]
    unsafe fn seal_block_avx512(values: &[f32; 32], dst: &mut [Self::Code]) -> anyhow::Result<u16>;

    /// AVX2 tail block quantizer falling back to [`Self::tail_block_scalar`] on non-finite blocks.
    ///
    /// # Safety
    /// The CPU must support `avx2` and `dst.len() == Self::CODE_STRIDE`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tail_block_avx2(values: &[f32; 32], dst: &mut [Self::Code]) -> u16 {
        unsafe { Self::seal_block_avx2(values, dst).unwrap_or_else(|_| Self::tail_block_scalar(values, dst)) }
    }

    /// AVX-512F tail block quantizer falling back to [`Self::tail_block_scalar`] on non-finite blocks.
    ///
    /// # Safety
    /// The CPU must support `avx2` and `avx512f`, and `dst.len() == Self::CODE_STRIDE`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tail_block_avx512(values: &[f32; 32], dst: &mut [Self::Code]) -> u16 {
        unsafe { Self::seal_block_avx512(values, dst).unwrap_or_else(|_| Self::tail_block_scalar(values, dst)) }
    }
}

/// Symmetric 8-bit (`[-127, 127]`) block codec with BF16 scale.
#[derive(Clone, Copy)]
pub(super) struct Q8Codec;

impl BlockCodec for Q8Codec {
    type Code = i8;
    const CODE_STRIDE: usize = 32;

    #[inline(always)]
    fn seal_block_scalar(values: &[f32; 32], dst: &mut [i8]) -> anyhow::Result<u16> {
        let stored = bf16_up(q8_scale(values));
        let scale = bf16_f32(stored);
        for (code, &value) in dst.iter_mut().zip(values) {
            *code = q8_code(value, scale);
            ensure!((*code as f32 * scale).is_finite(), "Q8 KV conversion overflow");
        }
        Ok(stored)
    }

    #[inline(always)]
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [i8]) -> u16 {
        let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
            q8_scale(values)
        } else {
            f32::NAN
        });
        let scale = bf16_f32(stored);
        for (code, &value) in dst.iter_mut().zip(values) {
            *code = q8_code(value, scale);
        }
        stored
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn seal_block_avx2(values: &[f32; 32], dst: &mut [i8]) -> anyhow::Result<u16> {
        let dst: &mut [i8; 32] = dst.try_into().expect("Q8 block slice len");
        unsafe { quantize_q8_block_avx2(values, dst) }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn seal_block_avx512(values: &[f32; 32], dst: &mut [i8]) -> anyhow::Result<u16> {
        let dst: &mut [i8; 32] = dst.try_into().expect("Q8 block slice len");
        unsafe { quantize_q8_block_avx512(values, dst) }
    }
}

/// Symmetric 16-bit (`[-32767, 32767]`) block codec with BF16 scale.
#[derive(Clone, Copy)]
pub(super) struct Q16Codec;

impl BlockCodec for Q16Codec {
    type Code = i16;
    const CODE_STRIDE: usize = 32;

    #[inline(always)]
    fn seal_block_scalar(values: &[f32; 32], dst: &mut [i16]) -> anyhow::Result<u16> {
        let stored = bf16_up(q16_scale(values));
        let scale = bf16_f32(stored);
        for (code, &value) in dst.iter_mut().zip(values) {
            *code = q16_code(value, scale);
            ensure!((*code as f32 * scale).is_finite(), "Q16 KV conversion overflow");
        }
        Ok(stored)
    }

    #[inline(always)]
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [i16]) -> u16 {
        let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
            q16_scale(values)
        } else {
            f32::NAN
        });
        let scale = bf16_f32(stored);
        for (code, &value) in dst.iter_mut().zip(values) {
            *code = q16_code(value, scale);
        }
        stored
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn seal_block_avx2(values: &[f32; 32], dst: &mut [i16]) -> anyhow::Result<u16> {
        let dst: &mut [i16; 32] = dst.try_into().expect("Q16 block slice len");
        unsafe { quantize_q16_block_avx2(values, dst) }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn seal_block_avx512(values: &[f32; 32], dst: &mut [i16]) -> anyhow::Result<u16> {
        let dst: &mut [i16; 32] = dst.try_into().expect("Q16 block slice len");
        unsafe { quantize_q16_block_avx512(values, dst) }
    }
}

/// Symmetric 4-bit (`[-7, 7]`, two nibbles per byte) block codec with BF16 scale.
#[derive(Clone, Copy)]
pub(super) struct Q4Codec;

impl BlockCodec for Q4Codec {
    type Code = u8;
    const CODE_STRIDE: usize = 16;

    #[inline(always)]
    fn seal_block_scalar(values: &[f32; 32], dst: &mut [u8]) -> anyhow::Result<u16> {
        let stored = q4_block(values, dst);
        ensure!((7.0 * bf16_f32(stored)).is_finite(), "Q4 KV conversion overflow");
        Ok(stored)
    }

    #[inline(always)]
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [u8]) -> u16 {
        q4_block(values, dst)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn seal_block_avx2(values: &[f32; 32], dst: &mut [u8]) -> anyhow::Result<u16> {
        let dst: &mut [u8; 16] = dst.try_into().expect("Q4 block slice len");
        let stored = unsafe { quantize_q4_block_avx2(values, dst) }
            .ok_or_else(|| anyhow::anyhow!("rotated KV group overflows"))?;
        ensure!((7.0 * bf16_f32(stored)).is_finite(), "Q4 KV conversion overflow");
        Ok(stored)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn seal_block_avx512(values: &[f32; 32], dst: &mut [u8]) -> anyhow::Result<u16> {
        let dst: &mut [u8; 16] = dst.try_into().expect("Q4 block slice len");
        let stored = unsafe { quantize_q4_block_avx512(values, dst) }
            .ok_or_else(|| anyhow::anyhow!("rotated KV group overflows"))?;
        ensure!((7.0 * bf16_f32(stored)).is_finite(), "Q4 KV conversion overflow");
        Ok(stored)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tail_block_avx2(values: &[f32; 32], dst: &mut [u8]) -> u16 {
        let dst_arr: &mut [u8; 16] = dst.try_into().expect("Q4 block slice len");
        unsafe { quantize_q4_block_avx2(values, dst_arr) }.unwrap_or_else(|| q4_block(values, dst_arr))
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn tail_block_avx512(values: &[f32; 32], dst: &mut [u8]) -> u16 {
        let dst_arr: &mut [u8; 16] = dst.try_into().expect("Q4 block slice len");
        unsafe { quantize_q4_block_avx512(values, dst_arr) }.unwrap_or_else(|| q4_block(values, dst_arr))
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[target_feature(enable = "avx2")]
    unsafe fn q8_avx2(v: &[f32; 32], dst: &mut [i8; 32]) -> anyhow::Result<u16> {
        unsafe { quantize_q8_block_avx2(v, dst) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn q16_avx2(v: &[f32; 32], dst: &mut [i16; 32]) -> anyhow::Result<u16> {
        unsafe { quantize_q16_block_avx2(v, dst) }
    }

    #[target_feature(enable = "avx2,avx512f")]
    unsafe fn q8_avx512(v: &[f32; 32], dst: &mut [i8; 32]) -> anyhow::Result<u16> {
        unsafe { quantize_q8_block_avx512(v, dst) }
    }

    #[target_feature(enable = "avx2,avx512f")]
    unsafe fn q16_avx512(v: &[f32; 32], dst: &mut [i16; 32]) -> anyhow::Result<u16> {
        unsafe { quantize_q16_block_avx512(v, dst) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn q4_avx2(v: &[f32; 32], dst: &mut [u8; 16]) -> Option<u16> {
        unsafe { quantize_q4_block_avx2(v, dst) }
    }

    #[target_feature(enable = "avx2,avx512f")]
    unsafe fn q4_avx512(v: &[f32; 32], dst: &mut [u8; 16]) -> Option<u16> {
        unsafe { quantize_q4_block_avx512(v, dst) }
    }

    #[test]
    fn simd_block_quantization_matches_scalar_bitwise() {
        let has_avx2 = std::is_x86_feature_detected!("avx2");
        let has_avx512 = has_avx2 && std::is_x86_feature_detected!("avx512f");
        if !has_avx2 {
            return;
        }
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0
        };
        let mut cases: Vec<[f32; 32]> = vec![
            [0.0; 32],
            std::array::from_fn(|i| (i as f32 - 15.5) * 0.5),
            std::array::from_fn(|i| if i % 2 == 0 { 1e-38 } else { -1e-38 }),
        ];
        for _ in 0..64 {
            cases.push(std::array::from_fn(|_| next()));
        }
        for vals in &cases {
            let s8 = bf16_up(q8_scale(vals));
            let f8 = bf16_f32(s8);
            let ref8: [i8; 32] = std::array::from_fn(|i| q8_code(vals[i], f8));
            let mut got8 = [0_i8; 32];
            assert_eq!(unsafe { q8_avx2(vals, &mut got8) }.unwrap(), s8);
            assert_eq!(got8, ref8);
            if has_avx512 {
                got8 = [0; 32];
                assert_eq!(unsafe { q8_avx512(vals, &mut got8) }.unwrap(), s8);
                assert_eq!(got8, ref8);
            }

            let s16 = bf16_up(q16_scale(vals));
            let f16 = bf16_f32(s16);
            let ref16: [i16; 32] = std::array::from_fn(|i| q16_code(vals[i], f16));
            let mut got16 = [0_i16; 32];
            assert_eq!(unsafe { q16_avx2(vals, &mut got16) }.unwrap(), s16);
            assert_eq!(got16, ref16);
            if has_avx512 {
                got16 = [0; 32];
                assert_eq!(unsafe { q16_avx512(vals, &mut got16) }.unwrap(), s16);
                assert_eq!(got16, ref16);
            }

            let mut ref4 = [0_u8; 16];
            let s4 = q4_block(vals, &mut ref4);
            let mut got4 = [0_u8; 16];
            assert_eq!(unsafe { q4_avx2(vals, &mut got4) }, Some(s4));
            assert_eq!(got4, ref4);
            if has_avx512 {
                got4 = [0; 16];
                assert_eq!(unsafe { q4_avx512(vals, &mut got4) }, Some(s4));
                assert_eq!(got4, ref4);
            }
        }
        // Non-finite rejection.
        let mut bad = [1.0_f32; 32];
        bad[17] = f32::NAN;
        let mut dst8 = [0_i8; 32];
        let mut dst16 = [0_i16; 32];
        let mut dst4 = [0_u8; 16];
        assert!(unsafe { q8_avx2(&bad, &mut dst8) }.is_err());
        assert!(unsafe { q16_avx2(&bad, &mut dst16) }.is_err());
        assert!(unsafe { q4_avx2(&bad, &mut dst4) }.is_none());
        if has_avx512 {
            assert!(unsafe { q8_avx512(&bad, &mut dst8) }.is_err());
            assert!(unsafe { q16_avx512(&bad, &mut dst16) }.is_err());
            assert!(unsafe { q4_avx512(&bad, &mut dst4) }.is_none());
        }
    }
}

//! Scalar and SIMD block quantization of the split cache: BF16 scales,
//! 4-, 8- and 16-bit codes, parameterized over [`SealIsa`].
use anyhow::ensure;

use super::rotation::{self, BLOCK, Block};

/// Allocate zeroed KV tail storage, returning an error if allocation fails.
pub(super) fn zeroed_tail<T: bytemuck::Zeroable>(len: usize) -> anyhow::Result<Vec<T>> {
    bytemuck::allocation::try_zeroed_vec(len).map_err(|()| anyhow::anyhow!("cannot allocate split KV tail"))
}

fn scale_of_max(max: f32, limit: f64) -> f32 {
    if max == 0.0 {
        0.0
    } else {
        ((f64::from(max) / limit) as f32).max(f32::from_bits(1))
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
        round_clamped(f64::from(value) / f64::from(scale), 32767.0) as i16
    }
}

/// `value / scale` rounded to nearest even and clamped to ±127; 0 for a zero
/// scale.
pub(super) fn q8_code(value: f32, scale: f32) -> i8 {
    if scale == 0.0 {
        0
    } else {
        round_clamped(f64::from(value) / f64::from(scale), 127.0) as i8
    }
}

/// `value / scale` rounded to nearest even and clamped to ±7; 0 for a zero
/// scale.
fn q4_code(value: f32, scale: f32) -> i8 {
    if scale == 0.0 {
        0
    } else {
        round_clamped(f64::from(value) / f64::from(scale), 7.0) as i8
    }
}

/// Encodes one 32-element block as 4-bit codes, two per byte (element `2i`
/// in the low nibble), against its BF16 absmax scale, and returns the scale's
/// bits. A non-finite value makes the scale NaN, so every element of the
/// block decodes to NaN.
pub(super) fn q4_block(values: &[f32], codes: &mut [u8]) -> u16 {
    debug_assert!(values.len() == 32 && codes.len() == 16);
    let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
        scale_of_max(values.iter().fold(0.0_f32, |a, &b| a.max(b.abs())), 7.0)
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

/// ISA primitives for 32-element split-cache block quantization and rotation,
/// each bitwise identical to [`ScalarSeal`].
pub(super) trait SealIsa: Copy {
    /// Whether every element of `values` (`N` a multiple of 8) is finite.
    ///
    /// # Safety
    /// The caller must enable the target features required by `Self`.
    unsafe fn all_finite<const N: usize>(values: &[f32; N]) -> bool;

    /// Rotates every 32-element block of `values` in place according to `kinds`.
    ///
    /// # Safety
    /// The caller must enable the target features required by `Self`.
    unsafe fn rotate_blocks<const N: usize>(values: &mut [f32; N], kinds: &[Block]);

    /// Returns `Some(max_i |values[i]|)` when all 32 values are finite, or
    /// `None` if any value is `NaN` or `±inf`.
    ///
    /// # Safety
    /// The caller must enable the target features required by `Self`.
    unsafe fn absmax32(values: &[f32; 32]) -> Option<f32>;

    /// Divides all 32 `values` by positive `scale` in `f64`, clamps to `±limit`,
    /// and rounds ties-to-even to `i16`.
    ///
    /// # Safety
    /// The caller must enable the target features required by `Self`.
    unsafe fn div_round_i16(values: &[f32; 32], scale: f32, limit: f64) -> [i16; 32];

    /// Packs 32 `i16` codes in `-127..=127` into 32 `i8` codes.
    ///
    /// # Safety
    /// The caller must enable the target features required by `Self`.
    #[inline(always)]
    unsafe fn pack_i8(codes: &[i16; 32], dst: &mut [i8; 32]) {
        for (d, &c) in dst.iter_mut().zip(codes) {
            *d = c as i8;
        }
    }

    /// Packs 32 `i16` codes in `-7..=7` into 16 nibble-paired bytes.
    ///
    /// # Safety
    /// The caller must enable the target features required by `Self`.
    #[inline(always)]
    unsafe fn pack_q4(codes: &[i16; 32], dst: &mut [u8; 16]) {
        for (byte, pair) in dst.iter_mut().zip(codes.chunks_exact(2)) {
            *byte = ((pair[0] as u8) & 0x0F) | ((pair[1] as u8) << 4);
        }
    }
}

/// Portable scalar [`SealIsa`] implementation.
#[derive(Clone, Copy)]
pub(super) struct ScalarSeal;

impl SealIsa for ScalarSeal {
    #[inline(always)]
    unsafe fn all_finite<const N: usize>(values: &[f32; N]) -> bool {
        values.iter().all(|x| x.is_finite())
    }

    #[inline(always)]
    unsafe fn rotate_blocks<const N: usize>(values: &mut [f32; N], kinds: &[Block]) {
        each_block(values, kinds, rotation::rotate);
    }

    #[inline(always)]
    unsafe fn absmax32(values: &[f32; 32]) -> Option<f32> {
        let mut max = 0.0_f32;
        for &v in values {
            if !v.is_finite() {
                return None;
            }
            max = max.max(v.abs());
        }
        Some(max)
    }

    #[inline(always)]
    unsafe fn div_round_i16(values: &[f32; 32], scale: f32, limit: f64) -> [i16; 32] {
        let s = f64::from(scale);
        std::array::from_fn(|i| round_clamped(f64::from(values[i]) / s, limit) as i16)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{BLOCK, Block, SealIsa, rotation};

    /// Checks whether all `N` floats (`N` a multiple of 8) are finite using AVX2.
    ///
    /// # Safety
    /// The caller must enable `avx2`.
    #[inline(always)]
    pub(super) unsafe fn all_finite_avx2<const N: usize>(values: &[f32; N]) -> bool {
        debug_assert!(N.is_multiple_of(8));
        // SAFETY: `avx2` is enabled by the caller, and `8 * c + 8 <= N` for every chunk.
        unsafe {
            let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
            let inf = _mm256_set1_ps(f32::INFINITY);
            let mut ok = _mm256_set1_ps(f32::from_bits(u32::MAX));
            let ptr = values.as_ptr();
            for c in 0..(N / 8) {
                let a = _mm256_castsi256_ps(_mm256_and_si256(
                    _mm256_castps_si256(_mm256_loadu_ps(ptr.add(8 * c))),
                    abs_mask,
                ));
                ok = _mm256_and_ps(ok, _mm256_cmp_ps::<_CMP_LT_OQ>(a, inf));
            }
            _mm256_movemask_ps(ok) == 0xFF
        }
    }

    /// Rotates every 32-element block of `values` using AVX2 Walsh-Hadamard transforms.
    ///
    /// # Safety
    /// The caller must enable `avx2`.
    #[inline(always)]
    pub(super) unsafe fn rotate_blocks_avx2<const N: usize>(values: &mut [f32; N], kinds: &[Block]) {
        let (blocks, rest) = values.as_chunks_mut::<BLOCK>();
        debug_assert!(rest.is_empty() && blocks.len().is_multiple_of(kinds.len()));
        for (block, &kind) in blocks.iter_mut().zip(kinds.iter().cycle()) {
            // SAFETY: `avx2` is enabled by the caller.
            unsafe { rotation::rotate_avx2(block, kind) };
        }
    }

    /// Packs 32 `i16` codes in `-127..=127` into 32 `i8` codes with AVX2 `vpacksswb`.
    ///
    /// # Safety
    /// The caller must enable `avx2`.
    #[inline(always)]
    pub(super) unsafe fn pack_i8_avx2(codes: &[i16; 32], dst: &mut [i8; 32]) {
        // SAFETY: `avx2` is enabled by the caller; `codes` and `dst` each hold 32 elements.
        unsafe {
            let p01 = _mm256_loadu_si256(codes.as_ptr().cast());
            let p23 = _mm256_loadu_si256(codes.as_ptr().add(16).cast());
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), packed);
        }
    }

    /// Packs 32 `i16` codes in `-7..=7` into 16 nibble-paired bytes with AVX2.
    ///
    /// # Safety
    /// The caller must enable `avx2`.
    #[inline(always)]
    pub(super) unsafe fn pack_q4_avx2(codes: &[i16; 32], dst: &mut [u8; 16]) {
        // SAFETY: `avx2` is enabled by the caller; `codes` has 32 `i16`s and `dst` has 16 bytes.
        unsafe {
            let p01 = _mm256_loadu_si256(codes.as_ptr().cast());
            let p23 = _mm256_loadu_si256(codes.as_ptr().add(16).cast());
            let packed_i8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
            let low = _mm256_and_si256(packed_i8, _mm256_set1_epi16(0x000F));
            let high = _mm256_and_si256(_mm256_srli_epi16(packed_i8, 4), _mm256_set1_epi16(0x00F0));
            let combined = _mm256_or_si256(low, high);
            let bytes = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(combined, _mm256_setzero_si256()));
            _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm256_castsi256_si128(bytes));
        }
    }

    /// AVX2 [`SealIsa`] implementation (`avx2`).
    #[derive(Clone, Copy)]
    pub(in super::super) struct Avx2Seal;

    impl SealIsa for Avx2Seal {
        #[inline(always)]
        unsafe fn all_finite<const N: usize>(values: &[f32; N]) -> bool {
            // SAFETY: `Avx2Seal` callers enable `avx2`.
            unsafe { all_finite_avx2(values) }
        }

        #[inline(always)]
        unsafe fn rotate_blocks<const N: usize>(values: &mut [f32; N], kinds: &[Block]) {
            // SAFETY: `Avx2Seal` callers enable `avx2`.
            unsafe { rotate_blocks_avx2(values, kinds) }
        }

        #[inline(always)]
        unsafe fn absmax32(values: &[f32; 32]) -> Option<f32> {
            // SAFETY: `Avx2Seal` callers enable `avx2`, and `values` holds 32 `f32`s.
            unsafe {
                let vp = values.as_ptr();
                let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
                let inf = _mm256_set1_ps(f32::INFINITY);
                let a0 = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(_mm256_loadu_ps(vp)), abs_mask));
                let a1 = _mm256_castsi256_ps(_mm256_and_si256(
                    _mm256_castps_si256(_mm256_loadu_ps(vp.add(8))),
                    abs_mask,
                ));
                let a2 = _mm256_castsi256_ps(_mm256_and_si256(
                    _mm256_castps_si256(_mm256_loadu_ps(vp.add(16))),
                    abs_mask,
                ));
                let a3 = _mm256_castsi256_ps(_mm256_and_si256(
                    _mm256_castps_si256(_mm256_loadu_ps(vp.add(24))),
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

        #[inline(always)]
        unsafe fn div_round_i16(values: &[f32; 32], scale: f32, limit: f64) -> [i16; 32] {
            // SAFETY: `Avx2Seal` callers enable `avx2`, and `values`/`out` each hold 32 elements.
            unsafe {
                let vp = values.as_ptr();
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
                let mut out = [0_i16; 32];
                for slot in 0..2 {
                    let b = slot * 16;
                    let i01 = _mm256_set_m128i(quant4(b + 4), quant4(b));
                    let i23 = _mm256_set_m128i(quant4(b + 12), quant4(b + 8));
                    let pair = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i01, i23));
                    _mm256_storeu_si256(out.as_mut_ptr().add(b).cast(), pair);
                }
                out
            }
        }

        #[inline(always)]
        unsafe fn pack_i8(codes: &[i16; 32], dst: &mut [i8; 32]) {
            // SAFETY: `Avx2Seal` callers enable `avx2`.
            unsafe { pack_i8_avx2(codes, dst) }
        }

        #[inline(always)]
        unsafe fn pack_q4(codes: &[i16; 32], dst: &mut [u8; 16]) {
            // SAFETY: `Avx2Seal` callers enable `avx2`.
            unsafe { pack_q4_avx2(codes, dst) }
        }
    }

    /// AVX-512F [`SealIsa`] implementation (`avx2,avx512f`).
    #[derive(Clone, Copy)]
    pub(in super::super) struct Avx512Seal;

    impl SealIsa for Avx512Seal {
        #[inline(always)]
        unsafe fn all_finite<const N: usize>(values: &[f32; N]) -> bool {
            // SAFETY: `Avx512Seal` callers enable `avx2` and `avx512f`.
            unsafe { all_finite_avx2(values) }
        }

        #[inline(always)]
        unsafe fn rotate_blocks<const N: usize>(values: &mut [f32; N], kinds: &[Block]) {
            // SAFETY: `Avx512Seal` callers enable `avx2` and `avx512f`.
            unsafe { rotate_blocks_avx2(values, kinds) }
        }

        #[inline(always)]
        unsafe fn absmax32(values: &[f32; 32]) -> Option<f32> {
            // SAFETY: `Avx512Seal` callers enable `avx2` and `avx512f`; `values` holds 32 `f32`s.
            unsafe {
                let vp = values.as_ptr();
                let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
                let inf = _mm512_set1_ps(f32::INFINITY);
                let a0 = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(_mm512_loadu_ps(vp)), abs_mask));
                let a1 = _mm512_castsi512_ps(_mm512_and_epi32(
                    _mm512_castps_si512(_mm512_loadu_ps(vp.add(16))),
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

        #[inline(always)]
        unsafe fn div_round_i16(values: &[f32; 32], scale: f32, limit: f64) -> [i16; 32] {
            // SAFETY: `Avx512Seal` callers enable `avx2` and `avx512f`; `values`/`out` hold 32 elements.
            unsafe {
                let vp = values.as_ptr();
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
                let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(quant8(0), quant8(8)));
                let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(quant8(16), quant8(24)));
                let mut out = [0_i16; 32];
                _mm256_storeu_si256(out.as_mut_ptr().cast(), p01);
                _mm256_storeu_si256(out.as_mut_ptr().add(16).cast(), p23);
                out
            }
        }

        #[inline(always)]
        unsafe fn pack_i8(codes: &[i16; 32], dst: &mut [i8; 32]) {
            // SAFETY: `Avx512Seal` callers enable `avx2`.
            unsafe { pack_i8_avx2(codes, dst) }
        }

        #[inline(always)]
        unsafe fn pack_q4(codes: &[i16; 32], dst: &mut [u8; 16]) {
            // SAFETY: `Avx512Seal` callers enable `avx2`.
            unsafe { pack_q4_avx2(codes, dst) }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) use x86::{Avx2Seal, Avx512Seal};

/// Shared 32-float block quantizer abstraction unifying prefix `seal` and tail
/// `push_unique` across `Q8`, `Q16`, and `Q4` formats over any [`SealIsa`].
pub(super) trait BlockCodec: Copy + Sync {
    /// Stored integer or packed-nibble code element.
    type Code: Copy + Send + Sync + bytemuck::Zeroable;
    /// Code elements stored per 32-float block (`32` for Q8/Q16, `16` for Q4).
    const CODE_STRIDE: usize;

    /// Quantizes a 32-float prefix block using `S`, failing on non-finite input
    /// or reconstructed overflow.
    ///
    /// # Safety
    /// The caller must enable the target features required by `S`, and
    /// `dst.len() == Self::CODE_STRIDE`.
    unsafe fn seal_block<S: SealIsa>(values: &[f32; 32], dst: &mut [Self::Code]) -> anyhow::Result<u16>;

    /// Quantizes a 32-float generated-tail block with scalar arithmetic,
    /// propagating `NaN` via the BF16 scale when any input is non-finite.
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [Self::Code]) -> u16;

    /// Quantizes a 32-float generated-tail block using `S`, falling back to
    /// [`Self::tail_block_scalar`] when any input or scale is non-finite.
    ///
    /// # Safety
    /// The caller must enable the target features required by `S`, and
    /// `dst.len() == Self::CODE_STRIDE`.
    #[inline(always)]
    unsafe fn tail_block<S: SealIsa>(values: &[f32; 32], dst: &mut [Self::Code]) -> u16 {
        // SAFETY: the caller enabled `S`'s target features and checked `dst.len()`.
        unsafe { Self::seal_block::<S>(values, dst).unwrap_or_else(|_| Self::tail_block_scalar(values, dst)) }
    }
}

/// Symmetric 8-bit (`[-127, 127]`) block codec with BF16 scale.
#[derive(Clone, Copy)]
pub(super) struct Q8Codec;

impl BlockCodec for Q8Codec {
    type Code = i8;
    const CODE_STRIDE: usize = 32;

    #[inline(always)]
    unsafe fn seal_block<S: SealIsa>(values: &[f32; 32], dst: &mut [i8]) -> anyhow::Result<u16> {
        let dst: &mut [i8; 32] = dst.try_into().expect("Q8 block slice len");
        // SAFETY: `S`'s target features are enabled by the caller.
        let Some(max) = (unsafe { S::absmax32(values) }) else {
            anyhow::bail!("rotated KV group overflows");
        };
        let stored = bf16_up(scale_of_max(max, 127.0));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Ok(stored);
        }
        // SAFETY: `S`'s target features are enabled by the caller.
        unsafe {
            let codes = S::div_round_i16(values, scale, 127.0);
            S::pack_i8(&codes, dst);
        }
        if !(127.0_f32 * scale).is_finite() {
            for &code in dst.iter() {
                ensure!((code as f32 * scale).is_finite(), "Q8 KV conversion overflow");
            }
        }
        Ok(stored)
    }

    #[inline(always)]
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [i8]) -> u16 {
        let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
            scale_of_max(values.iter().fold(0.0_f32, |a, &b| a.max(b.abs())), 127.0)
        } else {
            f32::NAN
        });
        let scale = bf16_f32(stored);
        for (code, &value) in dst.iter_mut().zip(values) {
            *code = q8_code(value, scale);
        }
        stored
    }
}

/// Symmetric 16-bit (`[-32767, 32767]`) block codec with BF16 scale.
#[derive(Clone, Copy)]
pub(super) struct Q16Codec;

impl BlockCodec for Q16Codec {
    type Code = i16;
    const CODE_STRIDE: usize = 32;

    #[inline(always)]
    unsafe fn seal_block<S: SealIsa>(values: &[f32; 32], dst: &mut [i16]) -> anyhow::Result<u16> {
        let dst: &mut [i16; 32] = dst.try_into().expect("Q16 block slice len");
        // SAFETY: `S`'s target features are enabled by the caller.
        let Some(max) = (unsafe { S::absmax32(values) }) else {
            anyhow::bail!("rotated KV group overflows");
        };
        let stored = bf16_up(scale_of_max(max, 32767.0));
        let scale = bf16_f32(stored);
        if scale == 0.0 {
            dst.fill(0);
            return Ok(stored);
        }
        // SAFETY: `S`'s target features are enabled by the caller.
        let codes = unsafe { S::div_round_i16(values, scale, 32767.0) };
        dst.copy_from_slice(&codes);
        if !(32767.0_f32 * scale).is_finite() {
            for &code in dst.iter() {
                ensure!((code as f32 * scale).is_finite(), "Q16 KV conversion overflow");
            }
        }
        Ok(stored)
    }

    #[inline(always)]
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [i16]) -> u16 {
        let stored = bf16_up(if values.iter().all(|x| x.is_finite()) {
            scale_of_max(values.iter().fold(0.0_f32, |a, &b| a.max(b.abs())), 32767.0)
        } else {
            f32::NAN
        });
        let scale = bf16_f32(stored);
        for (code, &value) in dst.iter_mut().zip(values) {
            *code = q16_code(value, scale);
        }
        stored
    }
}

/// Symmetric 4-bit (`[-7, 7]`, two nibbles per byte) block codec with BF16 scale.
#[derive(Clone, Copy)]
pub(super) struct Q4Codec;

impl BlockCodec for Q4Codec {
    type Code = u8;
    const CODE_STRIDE: usize = 16;

    #[inline(always)]
    unsafe fn seal_block<S: SealIsa>(values: &[f32; 32], dst: &mut [u8]) -> anyhow::Result<u16> {
        let dst: &mut [u8; 16] = dst.try_into().expect("Q4 block slice len");
        // SAFETY: `S`'s target features are enabled by the caller.
        let Some(max) = (unsafe { S::absmax32(values) }) else {
            anyhow::bail!("rotated KV group overflows");
        };
        let stored = bf16_up(scale_of_max(max, 7.0));
        let scale = bf16_f32(stored);
        ensure!((7.0 * scale).is_finite(), "Q4 KV conversion overflow");
        if scale == 0.0 {
            dst.fill(0);
            return Ok(stored);
        }
        // SAFETY: `S`'s target features are enabled by the caller.
        unsafe {
            let codes = S::div_round_i16(values, scale, 7.0);
            S::pack_q4(&codes, dst);
        }
        Ok(stored)
    }

    #[inline(always)]
    fn tail_block_scalar(values: &[f32; 32], dst: &mut [u8]) -> u16 {
        q4_block(values, dst)
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// # Safety
    /// The CPU must support `avx2`.
    #[target_feature(enable = "avx2")]
    unsafe fn run_avx2<C: BlockCodec>(v: &[f32; 32], dst: &mut [C::Code]) -> anyhow::Result<u16> {
        // SAFETY: `avx2` is enabled on this wrapper.
        unsafe { C::seal_block::<Avx2Seal>(v, dst) }
    }

    /// # Safety
    /// The CPU must support `avx2` and `avx512f`.
    #[target_feature(enable = "avx2,avx512f")]
    unsafe fn run_avx512<C: BlockCodec>(v: &[f32; 32], dst: &mut [C::Code]) -> anyhow::Result<u16> {
        // SAFETY: `avx2` and `avx512f` are enabled on this wrapper.
        unsafe { C::seal_block::<Avx512Seal>(v, dst) }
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
            let (mut ref8, mut got8) = ([0_i8; 32], [0_i8; 32]);
            // SAFETY: `ScalarSeal` requires no target features.
            let s8 = unsafe { Q8Codec::seal_block::<ScalarSeal>(vals, &mut ref8) }.unwrap();
            // SAFETY: `has_avx2` was checked above.
            assert_eq!(unsafe { run_avx2::<Q8Codec>(vals, &mut got8) }.unwrap(), s8);
            assert_eq!(got8, ref8);
            if has_avx512 {
                got8 = [0; 32];
                // SAFETY: `has_avx512` was checked above.
                assert_eq!(unsafe { run_avx512::<Q8Codec>(vals, &mut got8) }.unwrap(), s8);
                assert_eq!(got8, ref8);
            }

            let (mut ref16, mut got16) = ([0_i16; 32], [0_i16; 32]);
            // SAFETY: `ScalarSeal` requires no target features.
            let s16 = unsafe { Q16Codec::seal_block::<ScalarSeal>(vals, &mut ref16) }.unwrap();
            // SAFETY: `has_avx2` was checked above.
            assert_eq!(unsafe { run_avx2::<Q16Codec>(vals, &mut got16) }.unwrap(), s16);
            assert_eq!(got16, ref16);
            if has_avx512 {
                got16 = [0; 32];
                // SAFETY: `has_avx512` was checked above.
                assert_eq!(unsafe { run_avx512::<Q16Codec>(vals, &mut got16) }.unwrap(), s16);
                assert_eq!(got16, ref16);
            }

            let (mut ref4, mut got4) = ([0_u8; 16], [0_u8; 16]);
            // SAFETY: `ScalarSeal` requires no target features.
            let s4 = unsafe { Q4Codec::seal_block::<ScalarSeal>(vals, &mut ref4) }.unwrap();
            // SAFETY: `has_avx2` was checked above.
            assert_eq!(unsafe { run_avx2::<Q4Codec>(vals, &mut got4) }.unwrap(), s4);
            assert_eq!(got4, ref4);
            if has_avx512 {
                got4 = [0; 16];
                // SAFETY: `has_avx512` was checked above.
                assert_eq!(unsafe { run_avx512::<Q4Codec>(vals, &mut got4) }.unwrap(), s4);
                assert_eq!(got4, ref4);
            }
        }
        // Non-finite rejection.
        let mut bad = [1.0_f32; 32];
        bad[17] = f32::NAN;
        let (mut dst8, mut dst16, mut dst4) = ([0_i8; 32], [0_i16; 32], [0_u8; 16]);
        // SAFETY: `has_avx2` was checked above.
        unsafe {
            assert!(run_avx2::<Q8Codec>(&bad, &mut dst8).is_err());
            assert!(run_avx2::<Q16Codec>(&bad, &mut dst16).is_err());
            assert!(run_avx2::<Q4Codec>(&bad, &mut dst4).is_err());
        }
        if has_avx512 {
            // SAFETY: `has_avx512` was checked above.
            unsafe {
                assert!(run_avx512::<Q8Codec>(&bad, &mut dst8).is_err());
                assert!(run_avx512::<Q16Codec>(&bad, &mut dst16).is_err());
                assert!(run_avx512::<Q4Codec>(&bad, &mut dst4).is_err());
            }
        }
    }
}

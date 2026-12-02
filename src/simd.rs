//! Minimal portable SIMD layer: an 8-lane logical `f32` vector and the few
//! operations the decode kernels need, implemented once per instruction set.
//!
//! Kernels are written once as `#[inline(always)]` generic functions over
//! [`Simd`] and instantiated per ISA by small entry wrappers that carry the
//! matching `#[target_feature]` (x86) or nothing (NEON is baseline on
//! aarch64). Every implementation uses the same lane layout, fused
//! multiply-add, and the same fixed reduction tree. With the same exp choice,
//! ISA instantiations agree bitwise with [`Portable`] on the same inputs;
//! each machine tests its fast path against portable code.
//!
//! See `docs/PORTABILITY.md`.

pub(crate) use crate::kernels::exp::{
    EXP_LN2_HI, EXP_LN2_LO, EXP_LOG2E, EXP_MAX, EXP_MIN, EXP_P, exp_poly, exp_poly_unchecked,
};

/// 8-lane logical `f32` vector operations. All methods are `unsafe` because
/// pointer arguments are unchecked and x86 implementations require their
/// target features to be enabled in the calling (inlined-into) function.
pub(crate) trait Simd: Copy + Send + Sync + 'static {
    type V: Copy;
    /// Returns a vector of zeros.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn zero() -> Self::V;
    /// Copies `x` into every lane.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn splat(x: f32) -> Self::V;
    /// Eight consecutive `f32`, unaligned.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    /// `p` must be valid to read eight initialized elements.
    unsafe fn load(p: *const f32) -> Self::V;
    /// Stores eight consecutive `f32` values, unaligned.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    /// `p` must be valid to write eight elements.
    unsafe fn store(p: *mut f32, v: Self::V);
    /// Adds corresponding lanes.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
    /// Subtracts corresponding lanes.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
    /// Multiplies corresponding lanes.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
    /// `a * b + c` with a single rounding.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    /// Eight consecutive `i8` codes converted exactly to `f32`.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    /// `p` must be valid to read eight initialized elements.
    unsafe fn load_i8(p: *const i8) -> Self::V;
    /// Eight consecutive `i16` codes converted exactly to `f32`.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    /// `p` must be valid to read eight initialized elements.
    unsafe fn load_i16(p: *const i16) -> Self::V;
    /// Eight consecutive signed 4-bit codes packed two per byte (low nibble
    /// first) converted exactly to `f32`.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    /// `ptr` must be valid to read four initialized bytes.
    unsafe fn load_i4_8(ptr: *const u8) -> Self::V;
    /// Thirty-two consecutive signed 4-bit codes packed two per byte (low
    /// nibble first) converted to `f32` and multiplied by `scale`.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    /// `ptr` must be valid to read sixteen initialized bytes.
    unsafe fn load_i4_32(ptr: *const u8, scale: f32) -> [Self::V; 4];
    /// Sixteen split-half 4-bit unsigned byte pairs (`byte j = q[j] | (q[j + 16] << 4)`)
    /// expanded into four 8-lane `f32` vectors (`0..8`, `8..16`, `16..24`, `24..32`).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    /// `p` must be valid to read sixteen initialized bytes.
    unsafe fn load_u4x32(p: *const u8) -> [Self::V; 4];
    /// `((v0+v4) + (v1+v5)) + ((v2+v6) + (v3+v7))`: the x86 `dot_avx2` tree
    /// (128-bit halves added, then two horizontal pair additions).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn sum(v: Self::V) -> f32;
    /// `((v0+v4) + (v2+v6)) + ((v1+v5) + (v3+v7))`: the `sum_squares_pairwise`
    /// tree of the fused QKV row (halves added, then lanes 0+2 and 1+3, then
    /// those two). Distinct from [`Simd::sum`].
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn sum_tree(v: Self::V) -> f32;
    /// Each even lane duplicated into the odd lane after it:
    /// `[v0, v0, v2, v2, ..]` (x86 `moveldup`).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn dup_even(v: Self::V) -> Self::V;
    /// Each odd lane duplicated into the even lane before it:
    /// `[v1, v1, v3, v3, ..]` (x86 `movehdup`).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn dup_odd(v: Self::V) -> Self::V;
    /// Adjacent lanes swapped: `[v1, v0, v3, v2, ..]`.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn swap_pairs(v: Self::V) -> Self::V;
    /// Even lanes `a - b`, odd lanes `a + b` (x86 `addsub`; `a + (-b)` is
    /// bitwise `a - b`, so every ISA agrees).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn addsub(a: Self::V, b: Self::V) -> Self::V;
    /// Lane-wise `if a > b { a } else { b }`: x86 `maxps(a, b)` semantics
    /// (`b` when either is NaN or both are zeros), identical on every ISA.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
    /// All-ones lanes where `a == b` (ordered), zero lanes elsewhere.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::V;
    /// Lanes of `a` where `mask` is all-ones, else lanes of `b`.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn select(mask: Self::V, a: Self::V, b: Self::V) -> Self::V;
    /// Bit `i` set when lane `i` of `mask` is all-ones.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn mask_bits(mask: Self::V) -> u32;
    /// [`exp_poly`] on every lane (same bits on every ISA).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn exp_fast(x: Self::V) -> Self::V;
    /// The polynomial core of [`Simd::exp_fast`] without range checks.
    /// Finite lanes in [-87, 87] have the same bits as [`exp_poly`]; NaNs
    /// propagate. Other inputs have unspecified values.
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    unsafe fn exp_unchecked(x: Self::V) -> Self::V;
    /// The preferred vector exp: [`Simd::exp_fast`], except on AVX2, where it
    /// is the platform-exact vector exp that keeps outputs bitwise equal to
    /// the scalar platform `expf` (and so to earlier results on this host).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    #[inline(always)]
    unsafe fn exp(x: Self::V) -> Self::V {
        unsafe { Self::exp_fast(x) }
    }
    /// [`Simd::exp`] plus a bit mask of lanes the caller must recompute with
    /// scalar `f32::exp` (only the platform-exact AVX2 exp reports lanes).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    #[inline(always)]
    unsafe fn exp_raw(x: Self::V) -> (Self::V, u32) {
        unsafe { (Self::exp(x), 0) }
    }
    /// `values[i] = exp(values[i] - shift)` with [`Simd::exp`] semantics
    /// (the tail uses the scalar form of the same function).
    ///
    /// # Safety
    /// The calling function must enable the features required by `Self`.
    #[inline(always)]
    unsafe fn exp_shifted(values: &mut [f32], shift: f32) {
        unsafe {
            let s = Self::splat(shift);
            let mut chunks = values.chunks_exact_mut(8);
            for chunk in &mut chunks {
                let x = Self::sub(Self::load(chunk.as_ptr()), s);
                Self::store(chunk.as_mut_ptr(), Self::exp(x));
            }
            for value in chunks.into_remainder() {
                *value = exp_poly(*value - shift);
            }
        }
    }
}

/// The reference implementation and the fallback for any CPU: plain arrays
/// with `f32::mul_add` (hardware FMA on aarch64 and x86 with FMA).
#[derive(Clone, Copy)]
#[cfg_attr(
    all(not(test), any(target_arch = "x86_64", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(crate) struct Portable;

impl Simd for Portable {
    type V = [f32; 8];
    #[inline(always)]
    unsafe fn sum_tree(v: Self::V) -> f32 {
        ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]))
    }
    #[inline(always)]
    unsafe fn dup_even(v: Self::V) -> Self::V {
        std::array::from_fn(|i| v[i & !1])
    }
    #[inline(always)]
    unsafe fn dup_odd(v: Self::V) -> Self::V {
        std::array::from_fn(|i| v[i | 1])
    }
    #[inline(always)]
    unsafe fn swap_pairs(v: Self::V) -> Self::V {
        std::array::from_fn(|i| v[i ^ 1])
    }
    #[inline(always)]
    unsafe fn addsub(a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|i| if i % 2 == 0 { a[i] - b[i] } else { a[i] + b[i] })
    }
    #[inline(always)]
    unsafe fn zero() -> Self::V {
        [0.0; 8]
    }
    #[inline(always)]
    unsafe fn splat(x: f32) -> Self::V {
        [x; 8]
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self::V {
        unsafe { p.cast::<[f32; 8]>().read_unaligned() }
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: Self::V) {
        unsafe { p.cast::<[f32; 8]>().write_unaligned(v) }
    }
    #[inline(always)]
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|i| a[i] + b[i])
    }
    #[inline(always)]
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|i| a[i] - b[i])
    }
    #[inline(always)]
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|i| a[i] * b[i])
    }
    #[inline(always)]
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
        std::array::from_fn(|i| a[i].mul_add(b[i], c[i]))
    }
    #[inline(always)]
    unsafe fn load_i8(p: *const i8) -> Self::V {
        let codes = unsafe { p.cast::<[i8; 8]>().read_unaligned() };
        codes.map(f32::from)
    }
    #[inline(always)]
    unsafe fn load_i16(p: *const i16) -> Self::V {
        let codes = unsafe { p.cast::<[i16; 8]>().read_unaligned() };
        codes.map(f32::from)
    }
    #[inline(always)]
    unsafe fn load_i4_8(ptr: *const u8) -> Self::V {
        let bytes = unsafe { ptr.cast::<[u8; 4]>().read_unaligned() };
        std::array::from_fn(|i| {
            let code = ((bytes[i / 2] << (4 - 4 * (i % 2))) as i8) >> 4;
            f32::from(code)
        })
    }
    #[inline(always)]
    unsafe fn load_i4_32(ptr: *const u8, scale: f32) -> [Self::V; 4] {
        let bytes = unsafe { ptr.cast::<[u8; 16]>().read_unaligned() };
        std::array::from_fn(|chunk| {
            let base = chunk * 8;
            std::array::from_fn(|j| {
                let idx = base + j;
                let code = ((bytes[idx / 2] << (4 - 4 * (idx % 2))) as i8) >> 4;
                f32::from(code) * scale
            })
        })
    }
    #[inline(always)]
    unsafe fn load_u4x32(p: *const u8) -> [Self::V; 4] {
        let b = unsafe { p.cast::<[u8; 16]>().read_unaligned() };
        [
            std::array::from_fn(|i| f32::from(b[i] & 0x0F)),
            std::array::from_fn(|i| f32::from(b[8 + i] & 0x0F)),
            std::array::from_fn(|i| f32::from(b[i] >> 4)),
            std::array::from_fn(|i| f32::from(b[8 + i] >> 4)),
        ]
    }
    #[inline(always)]
    unsafe fn sum(v: Self::V) -> f32 {
        ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]))
    }
    #[inline(always)]
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|i| if a[i] > b[i] { a[i] } else { b[i] })
    }
    #[inline(always)]
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|i| f32::from_bits(if a[i] == b[i] { u32::MAX } else { 0 }))
    }
    #[inline(always)]
    unsafe fn select(mask: Self::V, a: Self::V, b: Self::V) -> Self::V {
        std::array::from_fn(|i| if mask[i].to_bits() != 0 { a[i] } else { b[i] })
    }
    #[inline(always)]
    unsafe fn mask_bits(mask: Self::V) -> u32 {
        (0..8).fold(0, |bits, i| bits | ((mask[i].to_bits() >> 31) << i))
    }
    #[inline(always)]
    unsafe fn exp_fast(x: Self::V) -> Self::V {
        x.map(exp_poly)
    }
    #[inline(always)]
    unsafe fn exp_unchecked(x: Self::V) -> Self::V {
        x.map(exp_poly_unchecked)
    }
}

/// x86 AVX2 + FMA: one `__m256`. Also used for AVX-512 machines through an
/// entry wrapper that enables `avx512f,avx512vl` (32 vector registers).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx2;

#[cfg(target_arch = "x86_64")]
impl Simd for Avx2 {
    type V = std::arch::x86_64::__m256;
    #[inline(always)]
    unsafe fn sum_tree(v: Self::V) -> f32 {
        use std::arch::x86_64::*;
        unsafe {
            let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps::<1>(h, h)))
        }
    }
    #[inline(always)]
    unsafe fn dup_even(v: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_moveldup_ps(v) }
    }
    #[inline(always)]
    unsafe fn dup_odd(v: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_movehdup_ps(v) }
    }
    #[inline(always)]
    unsafe fn swap_pairs(v: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_permute_ps::<0b1011_0001>(v) }
    }
    #[inline(always)]
    unsafe fn addsub(a: Self::V, b: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_addsub_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn zero() -> Self::V {
        unsafe { std::arch::x86_64::_mm256_setzero_ps() }
    }
    #[inline(always)]
    unsafe fn splat(x: f32) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_set1_ps(x) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_loadu_ps(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: Self::V) {
        unsafe { std::arch::x86_64::_mm256_storeu_ps(p, v) }
    }
    #[inline(always)]
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_add_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_sub_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_mul_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_fmadd_ps(a, b, c) }
    }
    #[inline(always)]
    unsafe fn load_i8(p: *const i8) -> Self::V {
        use std::arch::x86_64::*;
        unsafe { _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.cast()))) }
    }
    #[inline(always)]
    unsafe fn load_i16(p: *const i16) -> Self::V {
        use std::arch::x86_64::*;
        unsafe { _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(p.cast()))) }
    }
    #[inline(always)]
    unsafe fn load_i4_8(ptr: *const u8) -> Self::V {
        use std::arch::x86_64::*;
        unsafe {
            let raw = _mm_cvtsi32_si128(ptr.cast::<i32>().read_unaligned());
            let hi_mask = _mm_set1_epi8(0xF0_u8 as i8);
            let evens = _mm_and_si128(_mm_slli_epi16(raw, 4), hi_mask);
            let odds = _mm_and_si128(raw, hi_mask);
            let lo8 = _mm_unpacklo_epi8(evens, odds);
            _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_cvtepi8_epi32(lo8), 4))
        }
    }
    #[inline(always)]
    unsafe fn load_i4_32(ptr: *const u8, scale: f32) -> [Self::V; 4] {
        use std::arch::x86_64::*;
        unsafe {
            let raw = _mm_loadu_si128(ptr.cast());
            let hi_mask = _mm_set1_epi8(0xF0_u8 as i8);
            let evens = _mm_and_si128(_mm_slli_epi16(raw, 4), hi_mask);
            let odds = _mm_and_si128(raw, hi_mask);
            let lo16 = _mm_unpacklo_epi8(evens, odds);
            let hi16 = _mm_unpackhi_epi8(evens, odds);
            let sv = _mm256_set1_ps(scale);
            let cvt = |v: __m128i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_cvtepi8_epi32(v), 4)), sv);
            [
                cvt(lo16),
                cvt(_mm_bsrli_si128::<8>(lo16)),
                cvt(hi16),
                cvt(_mm_bsrli_si128::<8>(hi16)),
            ]
        }
    }
    #[inline(always)]
    unsafe fn load_u4x32(p: *const u8) -> [Self::V; 4] {
        use std::arch::x86_64::*;
        unsafe {
            let mask = _mm_set1_epi8(0x0F);
            let raw = _mm_loadu_si128(p.cast());
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            [
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)),
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo))),
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)),
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi))),
            ]
        }
    }
    #[inline(always)]
    unsafe fn sum(v: Self::V) -> f32 {
        use std::arch::x86_64::*;
        unsafe {
            let halves = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let pairs = _mm_hadd_ps(halves, halves);
            _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs))
        }
    }
    #[inline(always)]
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_max_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::V {
        use std::arch::x86_64::*;
        unsafe { _mm256_cmp_ps::<_CMP_EQ_OQ>(a, b) }
    }
    #[inline(always)]
    unsafe fn select(mask: Self::V, a: Self::V, b: Self::V) -> Self::V {
        unsafe { std::arch::x86_64::_mm256_blendv_ps(b, a, mask) }
    }
    #[inline(always)]
    unsafe fn mask_bits(mask: Self::V) -> u32 {
        unsafe { std::arch::x86_64::_mm256_movemask_ps(mask) as u32 }
    }
    #[inline(always)]
    unsafe fn exp_fast(x: Self::V) -> Self::V {
        use std::arch::x86_64::*;
        unsafe {
            let value = Self::exp_unchecked(x);
            let value = _mm256_blendv_ps(
                value,
                _mm256_setzero_ps(),
                _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(EXP_MIN)),
            );
            let value = _mm256_blendv_ps(
                value,
                _mm256_set1_ps(f32::INFINITY),
                _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_set1_ps(EXP_MAX)),
            );
            _mm256_blendv_ps(value, x, _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x))
        }
    }
    #[inline(always)]
    unsafe fn exp_unchecked(x: Self::V) -> Self::V {
        use std::arch::x86_64::*;
        unsafe {
            let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
                x,
                _mm256_set1_ps(EXP_LOG2E),
            ));
            let r = _mm256_fmadd_ps(n, _mm256_set1_ps(-EXP_LN2_HI), x);
            let r = _mm256_fmadd_ps(n, _mm256_set1_ps(-EXP_LN2_LO), r);
            let mut p = _mm256_set1_ps(EXP_P[0]);
            for c in &EXP_P[1..] {
                p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(*c));
            }
            let y = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0));
            let bits = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
            _mm256_mul_ps(y, _mm256_castsi256_ps(bits))
        }
    }
    #[inline(always)]
    unsafe fn exp(x: Self::V) -> Self::V {
        unsafe { crate::kernels::vexp::exp8(x) }
    }
    #[inline(always)]
    unsafe fn exp_raw(x: Self::V) -> (Self::V, u32) {
        unsafe {
            let (value, lanes) = crate::kernels::vexp::exp8_raw(x);
            (value, lanes as u32)
        }
    }
    #[inline(always)]
    unsafe fn exp_shifted(values: &mut [f32], shift: f32) {
        // Vector exp, bitwise equal to the platform expf (exhaustive test).
        unsafe { crate::kernels::vexp::exp_shifted_in_place(values, shift) }
    }
}

/// [`Avx2`] with the portable fast exp ([`exp_poly`]) in place of the
/// platform-exact one, so its kernels are bitwise equal to the NEON and
/// portable instantiations. Not bitwise equal to the scalar platform `expf`;
/// used where token agreement, not bit continuity, is the bar.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Avx2Fast;

#[cfg(target_arch = "x86_64")]
impl Simd for Avx2Fast {
    type V = <Avx2 as Simd>::V;
    #[inline(always)]
    unsafe fn sum_tree(v: Self::V) -> f32 {
        unsafe { Avx2::sum_tree(v) }
    }
    #[inline(always)]
    unsafe fn dup_even(v: Self::V) -> Self::V {
        unsafe { Avx2::dup_even(v) }
    }
    #[inline(always)]
    unsafe fn dup_odd(v: Self::V) -> Self::V {
        unsafe { Avx2::dup_odd(v) }
    }
    #[inline(always)]
    unsafe fn swap_pairs(v: Self::V) -> Self::V {
        unsafe { Avx2::swap_pairs(v) }
    }
    #[inline(always)]
    unsafe fn addsub(a: Self::V, b: Self::V) -> Self::V {
        unsafe { Avx2::addsub(a, b) }
    }
    #[inline(always)]
    unsafe fn zero() -> Self::V {
        unsafe { Avx2::zero() }
    }
    #[inline(always)]
    unsafe fn splat(x: f32) -> Self::V {
        unsafe { Avx2::splat(x) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self::V {
        unsafe { Avx2::load(p) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: Self::V) {
        unsafe { Avx2::store(p, v) }
    }
    #[inline(always)]
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V {
        unsafe { Avx2::add(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V {
        unsafe { Avx2::sub(a, b) }
    }
    #[inline(always)]
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V {
        unsafe { Avx2::mul(a, b) }
    }
    #[inline(always)]
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
        unsafe { Avx2::fma(a, b, c) }
    }
    #[inline(always)]
    unsafe fn load_i8(p: *const i8) -> Self::V {
        unsafe { Avx2::load_i8(p) }
    }
    #[inline(always)]
    unsafe fn load_i16(p: *const i16) -> Self::V {
        unsafe { Avx2::load_i16(p) }
    }
    #[inline(always)]
    unsafe fn load_i4_8(ptr: *const u8) -> Self::V {
        unsafe { Avx2::load_i4_8(ptr) }
    }
    #[inline(always)]
    unsafe fn load_i4_32(ptr: *const u8, scale: f32) -> [Self::V; 4] {
        unsafe { Avx2::load_i4_32(ptr, scale) }
    }
    #[inline(always)]
    unsafe fn load_u4x32(p: *const u8) -> [Self::V; 4] {
        unsafe { Avx2::load_u4x32(p) }
    }
    #[inline(always)]
    unsafe fn sum(v: Self::V) -> f32 {
        unsafe { Avx2::sum(v) }
    }
    #[inline(always)]
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V {
        unsafe { Avx2::max(a, b) }
    }
    #[inline(always)]
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::V {
        unsafe { Avx2::eq(a, b) }
    }
    #[inline(always)]
    unsafe fn select(mask: Self::V, a: Self::V, b: Self::V) -> Self::V {
        unsafe { Avx2::select(mask, a, b) }
    }
    #[inline(always)]
    unsafe fn mask_bits(mask: Self::V) -> u32 {
        unsafe { Avx2::mask_bits(mask) }
    }
    #[inline(always)]
    unsafe fn exp_fast(x: Self::V) -> Self::V {
        unsafe { Avx2::exp_fast(x) }
    }
    #[inline(always)]
    unsafe fn exp_unchecked(x: Self::V) -> Self::V {
        unsafe { Avx2::exp_unchecked(x) }
    }
}

/// aarch64 NEON: two `float32x4_t` (lanes 0-3, 4-7). Baseline on aarch64.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct Neon;

#[cfg(target_arch = "aarch64")]
impl Simd for Neon {
    type V = (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t);
    #[inline(always)]
    unsafe fn sum_tree(v: Self::V) -> f32 {
        use std::arch::aarch64::*;
        unsafe {
            // [v0+v4, v1+v5, v2+v6, v3+v7] -> (h0+h2), (h1+h3) -> their sum.
            let h = vaddq_f32(v.0, v.1);
            let h02 = vgetq_lane_f32::<0>(h) + vgetq_lane_f32::<2>(h);
            let h13 = vgetq_lane_f32::<1>(h) + vgetq_lane_f32::<3>(h);
            h02 + h13
        }
    }
    #[inline(always)]
    unsafe fn dup_even(v: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vtrn1q_f32(v.0, v.0), vtrn1q_f32(v.1, v.1)) }
    }
    #[inline(always)]
    unsafe fn dup_odd(v: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vtrn2q_f32(v.0, v.0), vtrn2q_f32(v.1, v.1)) }
    }
    #[inline(always)]
    unsafe fn swap_pairs(v: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vrev64q_f32(v.0), vrev64q_f32(v.1)) }
    }
    #[inline(always)]
    unsafe fn addsub(a: Self::V, b: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            // Negate the even lanes of `b`, then add: `a + (-b)` is `a - b`.
            let sign = vreinterpretq_u32_f32(vld1q_f32([-0.0, 0.0, -0.0, 0.0].as_ptr()));
            let flip = |x: float32x4_t| vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(x), sign));
            (vaddq_f32(a.0, flip(b.0)), vaddq_f32(a.1, flip(b.1)))
        }
    }
    #[inline(always)]
    unsafe fn zero() -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vdupq_n_f32(0.0), vdupq_n_f32(0.0)) }
    }
    #[inline(always)]
    unsafe fn splat(x: f32) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vdupq_n_f32(x), vdupq_n_f32(x)) }
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vld1q_f32(p), vld1q_f32(p.add(4))) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut f32, v: Self::V) {
        use std::arch::aarch64::*;
        unsafe {
            vst1q_f32(p, v.0);
            vst1q_f32(p.add(4), v.1);
        }
    }
    #[inline(always)]
    unsafe fn add(a: Self::V, b: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vaddq_f32(a.0, b.0), vaddq_f32(a.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn sub(a: Self::V, b: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vsubq_f32(a.0, b.0), vsubq_f32(a.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn mul(a: Self::V, b: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe { (vmulq_f32(a.0, b.0), vmulq_f32(a.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn fma(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        // vfmaq_f32(c, a, b) = c + a * b, fused.
        unsafe { (vfmaq_f32(c.0, a.0, b.0), vfmaq_f32(c.1, a.1, b.1)) }
    }
    #[inline(always)]
    unsafe fn load_i16(p: *const i16) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            let wide = vld1q_s16(p);
            (
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide))),
            )
        }
    }
    #[inline(always)]
    unsafe fn load_i8(p: *const i8) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            let wide = vmovl_s8(vld1_s8(p));
            (
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide))),
            )
        }
    }
    #[inline(always)]
    unsafe fn load_i4_8(ptr: *const u8) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            let raw = vreinterpret_u8_u32(vdup_n_u32(ptr.cast::<u32>().read_unaligned()));
            let evens = vreinterpret_s8_u8(vshl_n_u8::<4>(raw));
            let odds = vreinterpret_s8_u8(vand_u8(raw, vdup_n_u8(0xF0)));
            let codes = vshr_n_s8::<4>(vzip1_s8(evens, odds));
            let wide = vmovl_s8(codes);
            (
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide))),
            )
        }
    }
    #[inline(always)]
    unsafe fn load_i4_32(ptr: *const u8, scale: f32) -> [Self::V; 4] {
        use std::arch::aarch64::*;
        unsafe {
            let raw = vld1q_u8(ptr);
            let evens = vreinterpretq_s8_u8(vshlq_n_u8::<4>(raw));
            let odds = vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0xF0)));
            let lo16 = vshrq_n_s8::<4>(vzip1q_s8(evens, odds));
            let hi16 = vshrq_n_s8::<4>(vzip2q_s8(evens, odds));
            let sv = vdupq_n_f32(scale);
            let half = |bytes8: int8x8_t| -> Self::V {
                let wide = vmovl_s8(bytes8);
                (
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))), sv),
                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide))), sv),
                )
            };
            [
                half(vget_low_s8(lo16)),
                half(vget_high_s8(lo16)),
                half(vget_low_s8(hi16)),
                half(vget_high_s8(hi16)),
            ]
        }
    }
    #[inline(always)]
    unsafe fn load_u4x32(p: *const u8) -> [Self::V; 4] {
        use std::arch::aarch64::*;
        unsafe {
            let raw = vld1q_u8(p);
            let lo = vandq_u8(raw, vdupq_n_u8(0x0F));
            let hi = vshrq_n_u8::<4>(raw);
            let half = |bytes8: uint8x8_t| -> Self::V {
                let u16s = vmovl_u8(bytes8);
                (
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16s))),
                    vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16s))),
                )
            };
            [
                half(vget_low_u8(lo)),
                half(vget_high_u8(lo)),
                half(vget_low_u8(hi)),
                half(vget_high_u8(hi)),
            ]
        }
    }
    #[inline(always)]
    unsafe fn sum(v: Self::V) -> f32 {
        use std::arch::aarch64::*;
        unsafe {
            // [v0+v4, v1+v5, v2+v6, v3+v7] -> [h0+h1, h2+h3, ..] -> (h0+h1)+(h2+h3)
            let halves = vaddq_f32(v.0, v.1);
            let pairs = vpaddq_f32(halves, halves);
            vgetq_lane_f32::<0>(pairs) + vgetq_lane_f32::<1>(pairs)
        }
    }
    #[inline(always)]
    unsafe fn max(a: Self::V, b: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        // x86 maxps semantics: a where a > b (ordered), else b.
        unsafe {
            (
                vbslq_f32(vcgtq_f32(a.0, b.0), a.0, b.0),
                vbslq_f32(vcgtq_f32(a.1, b.1), a.1, b.1),
            )
        }
    }
    #[inline(always)]
    unsafe fn eq(a: Self::V, b: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            (
                vreinterpretq_f32_u32(vceqq_f32(a.0, b.0)),
                vreinterpretq_f32_u32(vceqq_f32(a.1, b.1)),
            )
        }
    }
    #[inline(always)]
    unsafe fn select(mask: Self::V, a: Self::V, b: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            (
                vbslq_f32(vreinterpretq_u32_f32(mask.0), a.0, b.0),
                vbslq_f32(vreinterpretq_u32_f32(mask.1), a.1, b.1),
            )
        }
    }
    #[inline(always)]
    unsafe fn mask_bits(mask: Self::V) -> u32 {
        use std::arch::aarch64::*;
        unsafe {
            let shifts = vld1q_s32([0, 1, 2, 3].as_ptr());
            let half = |m: float32x4_t| vaddvq_u32(vshlq_u32(vshrq_n_u32::<31>(vreinterpretq_u32_f32(m)), shifts));
            half(mask.0) | (half(mask.1) << 4)
        }
    }
    #[inline(always)]
    unsafe fn exp_fast(x: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            let value = Self::exp_unchecked(x);
            let lane = |x: float32x4_t, value: float32x4_t| {
                let value = vbslq_f32(vcltq_f32(x, vdupq_n_f32(EXP_MIN)), vdupq_n_f32(0.0), value);
                let value = vbslq_f32(vcgtq_f32(x, vdupq_n_f32(EXP_MAX)), vdupq_n_f32(f32::INFINITY), value);
                // NaN lanes (x != x) return x.
                vbslq_f32(vceqq_f32(x, x), value, x)
            };
            (lane(x.0, value.0), lane(x.1, value.1))
        }
    }
    #[inline(always)]
    unsafe fn exp_unchecked(x: Self::V) -> Self::V {
        use std::arch::aarch64::*;
        unsafe {
            let lane = |x: float32x4_t| {
                let n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(EXP_LOG2E)));
                // vfmaq_f32(c, a, b) = c + a * b.
                let r = vfmaq_f32(x, n, vdupq_n_f32(-EXP_LN2_HI));
                let r = vfmaq_f32(r, n, vdupq_n_f32(-EXP_LN2_LO));
                let mut p = vdupq_n_f32(EXP_P[0]);
                for c in &EXP_P[1..] {
                    p = vfmaq_f32(vdupq_n_f32(*c), p, r);
                }
                let y = vaddq_f32(vfmaq_f32(r, p, vmulq_f32(r, r)), vdupq_n_f32(1.0));
                let bits = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
                vmulq_f32(y, vreinterpretq_f32_s32(bits))
            };
            (lane(x.0), lane(x.1))
        }
    }
}

/// FP32 dot product (`kernels::x86::dot_avx2` order).
///
/// # Safety
/// The calling function must enable the features required by `S`, and `b`
/// must have the same length as `a`.
#[inline(always)]
pub(crate) unsafe fn dot<S: Simd>(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    unsafe {
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut a0 = S::zero();
        let mut a1 = S::zero();
        let mut a2 = S::zero();
        let mut a3 = S::zero();
        let mut i = 0;
        while i + 32 <= a.len() {
            a0 = S::fma(S::load(ap.add(i)), S::load(bp.add(i)), a0);
            a1 = S::fma(S::load(ap.add(i + 8)), S::load(bp.add(i + 8)), a1);
            a2 = S::fma(S::load(ap.add(i + 16)), S::load(bp.add(i + 16)), a2);
            a3 = S::fma(S::load(ap.add(i + 24)), S::load(bp.add(i + 24)), a3);
            i += 32;
        }
        let mut acc = S::add(S::add(a0, a1), S::add(a2, a3));
        while i + 8 <= a.len() {
            acc = S::fma(S::load(ap.add(i)), S::load(bp.add(i)), acc);
            i += 8;
        }
        let mut total = S::sum(acc);
        while i < a.len() {
            total += a[i] * b[i];
            i += 1;
        }
        total
    }
}

/// [`dot`] of `R` input rows (`x[r * stride..][..b.len()]`) with one FP32
/// weight row: each weight chunk is loaded once and feeds every row's
/// accumulators. Per row this is bitwise identical to [`dot`].
///
/// # Safety
/// The calling function must enable the features required by `S`. `R` must
/// be nonzero, and each strided input row must contain `b.len()` elements.
#[inline(always)]
pub(crate) unsafe fn dot_rows<S: Simd, const R: usize>(x: &[f32], stride: usize, b: &[f32]) -> [f32; R] {
    let len = b.len();
    debug_assert!(R >= 1 && x.len() >= (R - 1) * stride + len);
    unsafe {
        let (xp, bp) = (x.as_ptr(), b.as_ptr());
        let mut a = [[S::zero(); 4]; R];
        let mut i = 0;
        while i + 32 <= len {
            let weights = [
                S::load(bp.add(i)),
                S::load(bp.add(i + 8)),
                S::load(bp.add(i + 16)),
                S::load(bp.add(i + 24)),
            ];
            for (r, a) in a.iter_mut().enumerate() {
                let xr = xp.add(r * stride + i);
                for (j, (a, weight)) in a.iter_mut().zip(weights).enumerate() {
                    *a = S::fma(S::load(xr.add(8 * j)), weight, *a);
                }
            }
            i += 32;
        }
        let mut acc = [S::zero(); R];
        for (acc, a) in acc.iter_mut().zip(&a) {
            *acc = S::add(S::add(a[0], a[1]), S::add(a[2], a[3]));
        }
        while i + 8 <= len {
            let weight = S::load(bp.add(i));
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = S::fma(S::load(xp.add(r * stride + i)), weight, *acc);
            }
            i += 8;
        }
        let mut total = [0.0_f32; R];
        for (total, acc) in total.iter_mut().zip(acc) {
            *total = S::sum(acc);
        }
        while i < len {
            let weight = b[i];
            for (r, total) in total.iter_mut().enumerate() {
                *total += x[r * stride + i] * weight;
            }
            i += 1;
        }
        total
    }
}

/// Integer weight codes that [`dot_q`] converts exactly to `f32`.
pub(crate) trait QCode: Copy + Send + Sync + 'static {
    /// Eight consecutive codes as `f32` lanes.
    ///
    /// # Safety
    /// `p` must be valid to read eight initialized codes, and the calling
    /// function must enable the features required by `S`.
    unsafe fn load8<S: Simd>(p: *const Self) -> S::V;
    /// Sixteen consecutive codes as `f32` lanes (AVX-512F).
    ///
    /// # Safety
    /// `p` must be valid to read sixteen initialized codes, and the calling
    /// function must enable `avx512f`.
    #[cfg(target_arch = "x86_64")]
    unsafe fn load16_avx512(p: *const Self) -> std::arch::x86_64::__m512;
    /// Converts one code exactly to `f32`.
    fn to_f32(self) -> f32;
}
impl QCode for i8 {
    #[inline(always)]
    unsafe fn load8<S: Simd>(p: *const Self) -> S::V {
        unsafe { S::load_i8(p) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16_avx512(p: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        unsafe { _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.cast()))) }
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}
impl QCode for i16 {
    #[inline(always)]
    unsafe fn load8<S: Simd>(p: *const Self) -> S::V {
        unsafe { S::load_i16(p) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16_avx512(p: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        unsafe { _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm256_loadu_si256(p.cast()))) }
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
}

/// Dot product with `fl(code * scale)` weights for any integer code type, one
/// scale per `G` inputs (`G` a multiple of 32, so each 32-element block uses
/// one scale, loaded and broadcast once). The same operation order as
/// [`dot`], so it equals [`dot`] on the dequantized row.
///
/// # Safety
/// The calling function must enable the features required by `S`. `codes`
/// must have the same length as `x`, `G` must be a nonzero multiple
/// of 32, and `scales` must cover every group of `x`.
#[inline(always)]
pub(crate) unsafe fn dot_q<S: Simd, C: QCode, const G: usize>(x: &[f32], codes: &[C], scales: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), codes.len());
    debug_assert_eq!(G % 32, 0);
    unsafe {
        let (xp, cp) = (x.as_ptr(), codes.as_ptr());
        let w = |i: usize, s: S::V| S::mul(C::load8::<S>(cp.add(i)), s);
        let mut a0 = S::zero();
        let mut a1 = S::zero();
        let mut a2 = S::zero();
        let mut a3 = S::zero();
        let mut i = 0;
        while i + 32 <= x.len() {
            let s = S::splat(*scales.get_unchecked(i / G));
            a0 = S::fma(S::load(xp.add(i)), w(i, s), a0);
            a1 = S::fma(S::load(xp.add(i + 8)), w(i + 8, s), a1);
            a2 = S::fma(S::load(xp.add(i + 16)), w(i + 16, s), a2);
            a3 = S::fma(S::load(xp.add(i + 24)), w(i + 24, s), a3);
            i += 32;
        }
        let mut acc = S::add(S::add(a0, a1), S::add(a2, a3));
        while i + 8 <= x.len() {
            let s = S::splat(*scales.get_unchecked(i / G));
            acc = S::fma(S::load(xp.add(i)), w(i, s), acc);
            i += 8;
        }
        let mut total = S::sum(acc);
        while i < x.len() {
            total += x[i] * (codes[i].to_f32() * scales[i / G]);
            i += 1;
        }
        total
    }
}

/// [`dot_q`] of `R` input rows (`x[r * stride..][..codes.len()]`) with one
/// weight row: each 8-weight chunk is decoded once and feeds every row's
/// accumulators. Per row this is exactly `dot_q`'s operation sequence
/// (phase accumulators, tree, vector and scalar tails), so each result is
/// bitwise the single-row one.
///
/// # Safety
/// The calling function must enable the features required by `S`. `R` must
/// be nonzero, each strided input row must contain `codes.len()` elements,
/// `G` must be a nonzero multiple of 32, and `scales` must cover each group.
#[inline(always)]
pub(crate) unsafe fn dot_q_rows<S: Simd, C: QCode, const G: usize, const R: usize>(
    x: &[f32],
    stride: usize,
    codes: &[C],
    scales: &[f32],
) -> [f32; R] {
    let len = codes.len();
    debug_assert!(R >= 1 && x.len() >= (R - 1) * stride + len);
    debug_assert_eq!(G % 32, 0);
    unsafe {
        let (xp, cp) = (x.as_ptr(), codes.as_ptr());
        let w = |i: usize, s: S::V| S::mul(C::load8::<S>(cp.add(i)), s);
        let mut a = [[S::zero(); 4]; R];
        let mut i = 0;
        while i + 32 <= len {
            let s = S::splat(*scales.get_unchecked(i / G));
            let weights = [w(i, s), w(i + 8, s), w(i + 16, s), w(i + 24, s)];
            for (r, a) in a.iter_mut().enumerate() {
                let xr = xp.add(r * stride + i);
                for (j, (a, weight)) in a.iter_mut().zip(weights).enumerate() {
                    *a = S::fma(S::load(xr.add(8 * j)), weight, *a);
                }
            }
            i += 32;
        }
        let mut acc = [S::zero(); R];
        for (acc, a) in acc.iter_mut().zip(&a) {
            *acc = S::add(S::add(a[0], a[1]), S::add(a[2], a[3]));
        }
        while i + 8 <= len {
            let s = S::splat(*scales.get_unchecked(i / G));
            let weight = w(i, s);
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = S::fma(S::load(xp.add(r * stride + i)), weight, *acc);
            }
            i += 8;
        }
        let mut total = [0.0_f32; R];
        for (total, acc) in total.iter_mut().zip(acc) {
            *total = S::sum(acc);
        }
        while i < len {
            let weight = codes[i].to_f32() * scales[i / G];
            for (r, total) in total.iter_mut().enumerate() {
                *total += x[r * stride + i] * weight;
            }
            i += 1;
        }
        total
    }
}

/// 32-byte aligned stack tile holding `T` unpacked 32-weight groups in L1.
#[repr(C, align(32))]
struct AlignedWeightTile<const T: usize>([[f32; 32]; T]);

/// Accumulates `tile` unpacked 32-weight groups from `w_buf` (`tile * 32`
/// floats) into `BR` rows of 4-phase accumulators starting at `xp`
/// (`r * stride + k_base`).
#[inline(always)]
unsafe fn accumulate_weight_tile<S: Simd, const BR: usize>(
    xp: *const f32,
    stride: usize,
    k_base: usize,
    tile: usize,
    w_buf: *const f32,
    acc: &mut [[S::V; 4]],
) {
    debug_assert_eq!(acc.len(), BR);
    unsafe {
        let mut local = [[S::zero(); 4]; BR];
        local.copy_from_slice(acc);
        for t in 0..tile {
            let wp = w_buf.add(t * 32);
            let k_off = k_base + t * 32;
            for j in 0..4 {
                let wj = S::load(wp.add(8 * j));
                for (r, ar) in local.iter_mut().enumerate() {
                    let xr = xp.add(r * stride + k_off + 8 * j);
                    ar[j] = S::fma(S::load(xr), wj, ar[j]);
                }
            }
        }
        acc.copy_from_slice(&local);
    }
}

/// [`dot_q_rows`] for `1..=12` rows in a single weight stream using a small
/// L1-resident stack weight buffer so 16-register vector ISAs (`Avx2`, `Neon`)
/// decode each weight chunk once and accumulate without spilling. Per row, the
/// FMA sequence and reduction tree match [`dot_q`] bit-for-bit.
///
/// # Safety
/// The calling function must enable the features required by `S`. `rows` must
/// lie in `1..=12`, `out.len() >= rows`, each strided input row must contain
/// `codes.len()` elements, `G` must be a nonzero multiple of 32, and `scales`
/// must cover each group.
#[inline(always)]
pub(crate) unsafe fn dot_q_rows_buffered<S: Simd, C: QCode, const G: usize>(
    x: &[f32],
    stride: usize,
    rows: usize,
    codes: &[C],
    scales: &[f32],
    out: &mut [f32],
) {
    const TILE_GROUPS: usize = 8;
    const MAX_CHUNK: usize = 12;
    let len = codes.len();
    debug_assert!((1..=MAX_CHUNK).contains(&rows));
    debug_assert!(x.len() >= (rows - 1) * stride + len);
    debug_assert_eq!(G % 32, 0);
    debug_assert!(out.len() >= rows);
    unsafe {
        let (xp, cp) = (x.as_ptr(), codes.as_ptr());
        let mut w_buf = AlignedWeightTile::<TILE_GROUPS>([[0.0; 32]; TILE_GROUPS]);
        let mut acc4 = [[S::zero(); 4]; MAX_CHUNK];
        let mut i = 0;
        while i + 32 <= len {
            let tile = ((len - i) / 32).min(TILE_GROUPS);
            for t in 0..tile {
                let k = i + t * 32;
                let s = S::splat(*scales.get_unchecked(k / G));
                let dst = w_buf.0[t].as_mut_ptr();
                for j in 0..4 {
                    S::store(dst.add(8 * j), S::mul(C::load8::<S>(cp.add(k + 8 * j)), s));
                }
            }
            let w_ptr = w_buf.0.as_ptr().cast::<f32>();
            let mut r = 0;
            while r < rows {
                let rxp = xp.add(r * stride);
                match rows - r {
                    1 => {
                        accumulate_weight_tile::<S, 1>(rxp, stride, i, tile, w_ptr, &mut acc4[r..r + 1]);
                        r += 1;
                    }
                    2 => {
                        accumulate_weight_tile::<S, 2>(rxp, stride, i, tile, w_ptr, &mut acc4[r..r + 2]);
                        r += 2;
                    }
                    _ => {
                        accumulate_weight_tile::<S, 3>(rxp, stride, i, tile, w_ptr, &mut acc4[r..r + 3]);
                        r += 3;
                    }
                }
            }
            i += tile * 32;
        }
        let mut acc = [S::zero(); MAX_CHUNK];
        for (acc, a) in acc[..rows].iter_mut().zip(&acc4[..rows]) {
            *acc = S::add(S::add(a[0], a[1]), S::add(a[2], a[3]));
        }
        while i + 8 <= len {
            let s = S::splat(*scales.get_unchecked(i / G));
            let weight = S::mul(C::load8::<S>(cp.add(i)), s);
            for (r, acc) in acc[..rows].iter_mut().enumerate() {
                *acc = S::fma(S::load(xp.add(r * stride + i)), weight, *acc);
            }
            i += 8;
        }
        for (r, dst) in out[..rows].iter_mut().enumerate() {
            *dst = S::sum(acc[r]);
        }
        while i < len {
            let weight = codes[i].to_f32() * scales[i / G];
            for (r, dst) in out[..rows].iter_mut().enumerate() {
                *dst += x[r * stride + i] * weight;
            }
            i += 1;
        }
    }
}

/// 16-lane AVX-512F [`dot_q_rows`]: two `__m512` accumulators per row hold the
/// four 8-lane phase accumulators `([a0 | a1], [a2 | a3])` with the exact same
/// per-lane FMA chains, reduction `(a0 + a1) + (a2 + a3)`, and vector/scalar
/// tails as [`dot_q`], so every row is bitwise identical to `dot_q::<Avx2>`.
///
/// # Safety
/// The calling function must enable `avx2,fma,avx512f`. `R` must be nonzero,
/// each strided input row must contain `codes.len()` elements, `G` must be a
/// nonzero multiple of 32, and `scales` must cover each group.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn dot_q_rows_avx512<C: QCode, const G: usize, const R: usize>(
    x: &[f32],
    stride: usize,
    codes: &[C],
    scales: &[f32],
) -> [f32; R] {
    use std::arch::x86_64::*;
    let len = codes.len();
    debug_assert!(R >= 1 && x.len() >= (R - 1) * stride + len);
    debug_assert_eq!(G % 32, 0);
    unsafe {
        let (xp, cp) = (x.as_ptr(), codes.as_ptr());
        let mut z = [[_mm512_setzero_ps(); 2]; R];
        let mut i = 0;
        while i + 32 <= len {
            let s = _mm512_set1_ps(*scales.get_unchecked(i / G));
            let w0 = _mm512_mul_ps(C::load16_avx512(cp.add(i)), s);
            let w1 = _mm512_mul_ps(C::load16_avx512(cp.add(i + 16)), s);
            for (r, zr) in z.iter_mut().enumerate() {
                let xr = xp.add(r * stride + i);
                zr[0] = _mm512_fmadd_ps(_mm512_loadu_ps(xr), w0, zr[0]);
                zr[1] = _mm512_fmadd_ps(_mm512_loadu_ps(xr.add(16)), w1, zr[1]);
            }
            i += 32;
        }
        let mut acc = [_mm256_setzero_ps(); R];
        for (acc, zr) in acc.iter_mut().zip(&z) {
            let a0 = _mm512_castps512_ps256(zr[0]);
            let a1 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(zr[0])));
            let a2 = _mm512_castps512_ps256(zr[1]);
            let a3 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(zr[1])));
            *acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        }
        while i + 8 <= len {
            let s = Avx2::splat(*scales.get_unchecked(i / G));
            let weight = Avx2::mul(C::load8::<Avx2>(cp.add(i)), s);
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = Avx2::fma(Avx2::load(xp.add(r * stride + i)), weight, *acc);
            }
            i += 8;
        }
        let mut total = [0.0_f32; R];
        for (total, acc) in total.iter_mut().zip(acc) {
            *total = Avx2::sum(acc);
        }
        while i < len {
            let weight = codes[i].to_f32() * scales[i / G];
            for (r, total) in total.iter_mut().enumerate() {
                *total += x[r * stride + i] * weight;
            }
            i += 1;
        }
        total
    }
}

/// [`dot`] of `R` input rows (`x[r * stride..][..sz.len() * 32]`) with one
/// 4-bit asymmetric group-32 weight row (`byte j = q[j] | (q[j + 16] << 4)`,
/// `sz = scale_bf16 | (zero_bf16 << 16)`): each 32-weight group is decoded
/// once via `fl(q * scale + zero)` and accumulated into the four 8-lane phase
/// accumulators of [`dot`], so every row is bitwise identical across `Simd`
/// implementations and equals [`dot`] on the dequantized row.
///
/// # Safety
/// The calling function must enable the features required by `S`. `R` must be
/// nonzero, `packed.len() == sz.len() * 16`, and each strided input row must
/// contain `sz.len() * 32` elements.
#[inline(always)]
pub(crate) unsafe fn dot_u4g32_rows<S: Simd, const R: usize>(
    x: &[f32],
    stride: usize,
    packed: &[u8],
    sz: &[u32],
) -> [f32; R] {
    let groups = sz.len();
    let len = groups * 32;
    debug_assert_eq!(packed.len(), groups * 16);
    debug_assert!(R >= 1 && x.len() >= (R - 1) * stride + len);
    unsafe {
        let (xp, pp) = (x.as_ptr(), packed.as_ptr());
        let mut a = [[S::zero(); 4]; R];
        for (g, &word) in sz.iter().enumerate() {
            let scale = f32::from_bits((word & 0xFFFF) << 16);
            let zero = f32::from_bits(word & 0xFFFF_0000);
            let sv = S::splat(scale);
            let zv = S::splat(zero);
            let q = S::load_u4x32(pp.add(g * 16));
            let weights = [
                S::fma(q[0], sv, zv),
                S::fma(q[1], sv, zv),
                S::fma(q[2], sv, zv),
                S::fma(q[3], sv, zv),
            ];
            let base = g * 32;
            for (r, ar) in a.iter_mut().enumerate() {
                let xr = xp.add(r * stride + base);
                for (j, (acc, weight)) in ar.iter_mut().zip(weights).enumerate() {
                    *acc = S::fma(S::load(xr.add(8 * j)), weight, *acc);
                }
            }
        }
        let mut total = [0.0_f32; R];
        for (total, ar) in total.iter_mut().zip(&a) {
            *total = S::sum(S::add(S::add(ar[0], ar[1]), S::add(ar[2], ar[3])));
        }
        total
    }
}

/// [`dot_u4g32_rows`] for `1..=12` rows in a single weight stream using a
/// small L1-resident stack weight buffer so 16-register vector ISAs (`Avx2`,
/// `Neon`) unpack each 32-weight nibble block once and accumulate without
/// spilling. Every output float is bitwise identical to
/// `dot_u4g32_rows::<S, 1>`.
///
/// # Safety
/// The calling function must enable the features required by `S`. `rows` must
/// lie in `1..=12`, `out.len() >= rows`, `packed.len() == sz.len() * 16`, and
/// each strided input row must contain `sz.len() * 32` elements.
#[inline(always)]
pub(crate) unsafe fn dot_u4g32_rows_buffered<S: Simd>(
    x: &[f32],
    stride: usize,
    rows: usize,
    packed: &[u8],
    sz: &[u32],
    out: &mut [f32],
) {
    const TILE_GROUPS: usize = 8;
    const MAX_CHUNK: usize = 12;
    let groups = sz.len();
    let len = groups * 32;
    debug_assert!((1..=MAX_CHUNK).contains(&rows));
    debug_assert_eq!(packed.len(), groups * 16);
    debug_assert!(x.len() >= (rows - 1) * stride + len);
    debug_assert!(out.len() >= rows);
    unsafe {
        let (xp, pp) = (x.as_ptr(), packed.as_ptr());
        let mut w_buf = AlignedWeightTile::<TILE_GROUPS>([[0.0; 32]; TILE_GROUPS]);
        let mut acc = [[S::zero(); 4]; MAX_CHUNK];
        let mut g0 = 0;
        while g0 < groups {
            let tile = (groups - g0).min(TILE_GROUPS);
            for t in 0..tile {
                let g = g0 + t;
                let word = *sz.get_unchecked(g);
                let scale = f32::from_bits((word & 0xFFFF) << 16);
                let zero = f32::from_bits(word & 0xFFFF_0000);
                let sv = S::splat(scale);
                let zv = S::splat(zero);
                let q = S::load_u4x32(pp.add(g * 16));
                let dst = w_buf.0[t].as_mut_ptr();
                for (j, qv) in q.into_iter().enumerate() {
                    S::store(dst.add(8 * j), S::fma(qv, sv, zv));
                }
            }
            let k_base = g0 * 32;
            let w_ptr = w_buf.0.as_ptr().cast::<f32>();
            let mut r = 0;
            while r < rows {
                let rxp = xp.add(r * stride);
                match rows - r {
                    1 => {
                        accumulate_weight_tile::<S, 1>(rxp, stride, k_base, tile, w_ptr, &mut acc[r..r + 1]);
                        r += 1;
                    }
                    2 => {
                        accumulate_weight_tile::<S, 2>(rxp, stride, k_base, tile, w_ptr, &mut acc[r..r + 2]);
                        r += 2;
                    }
                    _ => {
                        accumulate_weight_tile::<S, 3>(rxp, stride, k_base, tile, w_ptr, &mut acc[r..r + 3]);
                        r += 3;
                    }
                }
            }
            g0 += tile;
        }
        for (dst, ar) in out[..rows].iter_mut().zip(&acc[..rows]) {
            *dst = S::sum(S::add(S::add(ar[0], ar[1]), S::add(ar[2], ar[3])));
        }
    }
}

/// 16-lane AVX-512F [`dot_u4g32_rows`]: two `__m512` accumulators per row hold
/// `([a0 | a1], [a2 | a3])` and reduce via `(a0 + a1) + (a2 + a3)` then
/// `Avx2::sum`, making every output bitwise identical to
/// `dot_u4g32_rows::<Avx2, R>` and `dot_u4g32_rows::<Portable, R>`.
///
/// # Safety
/// The calling function must enable `avx2,fma,avx512f`. `R` must be nonzero,
/// `packed.len() == sz.len() * 16`, and each strided input row must contain
/// `sz.len() * 32` elements.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn dot_u4g32_rows_avx512<const R: usize>(
    x: &[f32],
    stride: usize,
    packed: &[u8],
    sz: &[u32],
) -> [f32; R] {
    use std::arch::x86_64::*;
    let groups = sz.len();
    let len = groups * 32;
    debug_assert_eq!(packed.len(), groups * 16);
    debug_assert!(R >= 1 && x.len() >= (R - 1) * stride + len);
    unsafe {
        let mask = _mm_set1_epi8(0x0F);
        let (xp, pp) = (x.as_ptr(), packed.as_ptr());
        let mut z = [[_mm512_setzero_ps(); 2]; R];
        for (g, &word) in sz.iter().enumerate() {
            let scale = f32::from_bits((word & 0xFFFF) << 16);
            let zero = f32::from_bits(word & 0xFFFF_0000);
            let sv = _mm512_set1_ps(scale);
            let zv = _mm512_set1_ps(zero);
            let raw = _mm_loadu_si128(pp.add(g * 16).cast());
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            let w0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(lo)), sv, zv);
            let w1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(hi)), sv, zv);
            let base = g * 32;
            for (r, zr) in z.iter_mut().enumerate() {
                let xr = xp.add(r * stride + base);
                zr[0] = _mm512_fmadd_ps(_mm512_loadu_ps(xr), w0, zr[0]);
                zr[1] = _mm512_fmadd_ps(_mm512_loadu_ps(xr.add(16)), w1, zr[1]);
            }
        }
        let mut total = [0.0_f32; R];
        for (total, zr) in total.iter_mut().zip(&z) {
            let a0 = _mm512_castps512_ps256(zr[0]);
            let a1 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(zr[0])));
            let a2 = _mm512_castps512_ps256(zr[1]);
            let a3 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(zr[1])));
            *total = Avx2::sum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        }
        total
    }
}

/// `y += a * x` with one FMA per element in eight-wide chunks and an unfused
/// scalar tail (`kernels::x86::axpy_avx2` order).
///
/// # Safety
/// The calling function must enable the features required by `S`, and `y`
/// must have the same length as `x`.
#[inline(always)]
pub(crate) unsafe fn axpy<S: Simd>(a: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    unsafe {
        let factor = S::splat(a);
        let (xp, yp) = (x.as_ptr(), y.as_mut_ptr());
        let mut i = 0;
        while i + 8 <= x.len() {
            S::store(yp.add(i), S::fma(factor, S::load(xp.add(i)), S::load(yp.add(i))));
            i += 8;
        }
        while i < x.len() {
            y[i] += a * x[i];
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests;

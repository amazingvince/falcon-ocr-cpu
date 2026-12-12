//! Decode attention over the split cache: record stores, the per-group
//! kernels and their `#[target_feature]` entries.
use super::{MAX_ROWS, SPATIAL, TEMPORAL, TILE, VALUE, codec::bf16_f32};

/// Safe softmax shift when an entire block's non-NaN scores are `-inf`:
/// subtracting `0.0` leaves `-inf` as `-inf` (`exp(-inf) = 0`) and `NaN` as
/// `NaN` (`NaN` propagates), avoiding `-inf - (-inf) = NaN`.
#[inline(always)]
fn exp_shift_safe(new_max: f32) -> f32 {
    if new_max == f32::NEG_INFINITY { 0.0 } else { new_max }
}

/// A decode kernel over one prefix/tail store pair (see `SplitPrefix::dispatch`).
pub(super) trait PairKernel {
    /// Runs the kernel on the prefix and tail records.
    ///
    /// # Safety
    /// - The native vector ISA (and `avx512f` + `avx512vl` when `wide` is `true`)
    ///   must be available on the calling CPU.
    /// - Every span must fit inside `store` (below `prefix_len`) and `tail`
    ///   (at or above `prefix_len`, including any mapped tree-tail ancestors)
    ///   and carry two 64-element queries (`q0`, `q1`).
    /// - For multi-row kernels (`RowsKernel`, `TreeTailKernel`), `spans.len()`
    ///   must lie in `1..=MAX_ROWS` with `parts.len() == spans.len()`; for
    ///   `RowsKernel`, all spans must share `group`, `prefix_len`, and
    ///   `tail_base`, and all non-empty (`start < end`) spans must start at the
    ///   same position.
    unsafe fn run<R: RecordStore, T: RecordStore>(&mut self, store: &R, tail: &T);
}

/// [`pair_rows`] over several query rows of one (group, chunk).
pub(super) struct RowsKernel<'a, 'b> {
    /// Per-row decode spans sharing `group`, `prefix_len`, and `tail_base`.
    pub(super) spans: &'a [Span<'b>],
    /// Per-row online-softmax partial accumulators written in place.
    pub(super) parts: &'a mut [Partial],
    /// Whether to use the polynomial softmax exponential on x86_64.
    pub(super) fast_exp: bool,
    /// Whether to dispatch the 16-lane AVX-512F + VL row kernel.
    pub(super) wide: bool,
}
impl PairKernel for RowsKernel<'_, '_> {
    #[inline(always)]
    unsafe fn run<R: RecordStore, T: RecordStore>(&mut self, store: &R, tail: &T) {
        // SAFETY: `PairKernel::run`'s caller verified the vector ISA (including
        // `avx512f` + `avx512vl` when `self.wide`) and all `RowsKernel` span invariants.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if self.wide {
                return if self.fast_exp {
                    pair_rows_wide_fast(store, tail, self.spans, self.parts)
                } else {
                    pair_rows_wide(store, tail, self.spans, self.parts)
                };
            }
            #[cfg(not(target_arch = "x86_64"))]
            debug_assert!(!self.wide, "the AVX-512 row kernels are x86-only");
            if self.fast_exp {
                pair_rows_native_fast(store, tail, self.spans, self.parts)
            } else {
                pair_rows_native(store, tail, self.spans, self.parts)
            }
        }
    }
}

/// [`pair_tree_tail_entry`] for the remaining non-shared tail tile(s) of
/// several tree-verification query rows of one (group, chunk).
pub(super) struct TreeTailKernel<'a, 'b> {
    /// Per-row tree-tail continuation spans and ancestor maps.
    pub(super) trees: &'a [TreeTailSpan<'b>],
    /// Per-row online-softmax partial accumulators updated in place.
    pub(super) parts: &'a mut [Partial],
    /// Whether to use the polynomial softmax exponential on x86_64.
    pub(super) fast_exp: bool,
    /// Whether to dispatch the 16-lane AVX-512F + VL tree-tail kernel.
    pub(super) wide: bool,
}
impl PairKernel for TreeTailKernel<'_, '_> {
    #[inline(always)]
    unsafe fn run<R: RecordStore, T: RecordStore>(&mut self, store: &R, tail: &T) {
        for (tree, part) in self.trees.iter().zip(self.parts.iter_mut()) {
            // SAFETY: `PairKernel::run`'s caller verified the vector ISA and
            // that every `tree` span and mapped ancestor lies within `store` and `tail`.
            unsafe {
                pair_tree_tail_entry(store, tail, tree, part, self.fast_exp, self.wide);
            }
        }
    }
}

/// Unnormalized online-softmax state of both heads of one group over a span.
#[derive(Clone, Copy)]
pub(super) struct Partial {
    /// Unnormalized 64-wide weighted value sum for each of the two GQA heads.
    pub(super) out: [[f32; 64]; 2],
    /// Running maximum score for each of the two GQA heads.
    pub(super) max: [f32; 2],
    /// Running softmax denominator for each of the two GQA heads.
    pub(super) denominator: [f32; 2],
}
impl Partial {
    /// Zeroed output accumulators and `-inf` running maxima for both heads.
    pub(super) const EMPTY: Self = Self {
        out: [[0.0; 64]; 2],
        max: [f32::NEG_INFINITY; 2],
        denominator: [0.0; 2],
    };
}

/// One task of decode attention: the positions `start..end` of a group
/// (prefix records below `prefix_len`, tail records after) against the
/// queries of its two heads.
pub(super) struct Span<'a> {
    /// Number of sealed prefix positions per group.
    pub(super) prefix_len: usize,
    /// Zero-based KV group index.
    pub(super) group: usize,
    /// First tail record of the group.
    pub(super) tail_base: usize,
    /// Inclusive starting logical KV position of this chunk.
    pub(super) start: usize,
    /// Exclusive ending logical KV position of this chunk.
    pub(super) end: usize,
    /// 64-element query slice for head `2 * group`.
    pub(super) q0: &'a [f32],
    /// 64-element query slice for head `2 * group + 1`.
    pub(super) q1: &'a [f32],
}

/// Tree-attention tail span continuing an existing [`Partial`] from logical
/// position `span.start` to `span.end`: logical positions `< base` read
/// physical KV position `logical`; logical positions `>= base` read
/// `base + ancestors[logical - base]`.
pub(super) struct TreeTailSpan<'a> {
    /// Logical position range and GQA query pair.
    pub(super) span: Span<'a>,
    /// First physical KV position belonging to the speculative tree.
    pub(super) base: usize,
    /// Ancestor offsets relative to `base` in ascending order.
    pub(super) ancestors: [u8; MAX_ROWS],
}

/// Offsets of the key halves and the value inside a record.
#[derive(Clone, Copy)]
struct Layout {
    /// Element offset of the 32-wide shared temporal key half.
    pub(super) temporal: usize,
    /// Element offsets of the two 32-wide spatial key halves.
    pub(super) spatial: [usize; 2],
    /// Element offset of the 64-wide shared value vector.
    pub(super) value: usize,
}
/// Element offsets within a 160-element sealed prefix record.
const PREFIX: Layout = Layout {
    temporal: TEMPORAL,
    spatial: SPATIAL,
    value: VALUE,
};
/// Element offsets within a 128-element generated tail record.
const TAIL: Layout = Layout {
    temporal: 0,
    spatial: [32, 32],
    value: 64,
};

use crate::simd::Simd as Isa;

/// Split-cache record reader yielding decoded `f32` SIMD vectors from `W`-element records.
pub(super) trait RecordStore {
    /// Eight decoded `f32` values from `record` starting at `offset` (a multiple of 8).
    ///
    /// # Safety
    /// The calling function must enable the features required by `S`, and
    /// `record` and `offset..offset + 8` must be in bounds of the store.
    unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V;

    /// Thirty-two decoded `f32` values from `record` starting at `offset` (a multiple of 32).
    ///
    /// # Safety
    /// The calling function must enable the features required by `S`, and
    /// `record` and `offset..offset + 32` must be in bounds of the store.
    #[inline(always)]
    unsafe fn load32<S: Isa>(&self, record: usize, offset: usize) -> [S::V; 4] {
        // SAFETY: `offset..offset + 32` is in bounds and `S` is enabled by the caller.
        unsafe {
            [
                self.load8::<S>(record, offset),
                self.load8::<S>(record, offset + 8),
                self.load8::<S>(record, offset + 16),
                self.load8::<S>(record, offset + 24),
            ]
        }
    }

    /// Thirty-two decoded `f32` values from `record` starting at `offset` as two AVX-512 vectors.
    ///
    /// # Safety
    /// The calling function must enable `avx512f`, and `record` and
    /// `offset..offset + 32` must be in bounds of the store.
    #[cfg(target_arch = "x86_64")]
    unsafe fn load32_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 2];

    /// Sixty-four consecutive decoded `f32` values from `record` starting at
    /// `offset` as four AVX-512 vectors.
    ///
    /// # Safety
    /// The calling function must enable `avx2` and `avx512f`, and `record` and
    /// `offset..offset + 64` must be in bounds of the store.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load64_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 4] {
        // SAFETY: `avx2` and `avx512f` are enabled and `offset..offset + 64` fits `record`.
        unsafe {
            let [a0, a1] = self.load32_wide(record, offset);
            let [a2, a3] = self.load32_wide(record, offset + 32);
            [a0, a1, a2, a3]
        }
    }

    /// Thirty-two decoded `f32` values at `offset` from each of two records
    /// (`rec0`, `rec1`), as two pairs of AVX-512 vectors.
    ///
    /// # Safety
    /// The calling function must enable `avx2` and `avx512f`, and `rec0`,
    /// `rec1`, and `offset..offset + 32` must be in bounds of the store.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load32_pair_wide(
        &self,
        rec0: usize,
        rec1: usize,
        offset: usize,
    ) -> ([std::arch::x86_64::__m512; 2], [std::arch::x86_64::__m512; 2]) {
        // SAFETY: `avx2` and `avx512f` are enabled and `offset..offset + 32` fits both `rec0` and `rec1`.
        unsafe { (self.load32_wide(rec0, offset), self.load32_wide(rec1, offset)) }
    }
}

/// Uncompressed FP32 split-cache record store of width `W`.
pub(super) struct F32Rec<'a, const W: usize>(pub(super) &'a [f32]);
/// Symmetric 8-bit split-cache record store of width `W` with BF16 block scales.
pub(super) struct Q8Rec<'a, const W: usize> {
    /// Stored `i8` codes (`W` per record).
    pub(super) codes: &'a [i8],
    /// Stored BF16 scales (`W / 32` per record).
    pub(super) scales: &'a [u16],
}
impl<const W: usize> RecordStore for F32Rec<'_, W> {
    #[inline(always)]
    unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V {
        debug_assert!((record + 1) * W <= self.0.len());
        // SAFETY: `record * W + offset + 8 <= self.0.len()` and `S` is enabled.
        unsafe { S::load(self.0.as_ptr().add(record * W + offset)) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load32_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        debug_assert!((record + 1) * W <= self.0.len() && offset + 32 <= W);
        // SAFETY: `record * W + offset + 32 <= self.0.len()` and `avx512f` is enabled.
        unsafe {
            let p = self.0.as_ptr().add(record * W + offset);
            [_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16))]
        }
    }
}

/// Symmetric 16-bit split-cache record store of width `W` with BF16 block scales.
pub(super) struct Q16Rec<'a, const W: usize> {
    /// Stored `i16` codes (`W` per record).
    pub(super) codes: &'a [i16],
    /// Stored BF16 scales (`W / 32` per record).
    pub(super) scales: &'a [u16],
}

macro_rules! scaled_records {
    ($record:ident, $load:ident, $code_ty:ty) => {
        impl<const W: usize> RecordStore for $record<'_, W> {
            #[inline(always)]
            unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V {
                let at = record * W + offset;
                debug_assert!((record + 1) * W <= self.codes.len());
                // SAFETY: `at + 8 <= self.codes.len()`, `at / 32 < self.scales.len()`,
                // and `S` is enabled by the caller.
                unsafe {
                    S::mul(
                        S::$load(self.codes.as_ptr().add(at)),
                        S::splat(bf16_f32(*self.scales.get_unchecked(at / 32))),
                    )
                }
            }

            #[inline(always)]
            unsafe fn load32<S: Isa>(&self, record: usize, offset: usize) -> [S::V; 4] {
                let at = record * W + offset;
                debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= self.codes.len());
                // SAFETY: `at + 32 <= self.codes.len()`, `at / 32 < self.scales.len()`,
                // and `S` is enabled by the caller.
                unsafe {
                    let scale = S::splat(bf16_f32(*self.scales.get_unchecked(at / 32)));
                    let codes = self.codes.as_ptr().add(at);
                    [
                        S::mul(S::$load(codes), scale),
                        S::mul(S::$load(codes.add(8)), scale),
                        S::mul(S::$load(codes.add(16)), scale),
                        S::mul(S::$load(codes.add(24)), scale),
                    ]
                }
            }

            #[cfg(target_arch = "x86_64")]
            #[inline(always)]
            unsafe fn load32_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 2] {
                use crate::simd::QCode;
                use std::arch::x86_64::*;
                let at = record * W + offset;
                debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= self.codes.len());
                // SAFETY: `at + 32 <= self.codes.len()`, `at / 32 < self.scales.len()`,
                // and `avx512f` is enabled by the caller.
                unsafe {
                    let scale = _mm512_set1_ps(bf16_f32(*self.scales.get_unchecked(at / 32)));
                    let codes = self.codes.as_ptr().add(at);
                    [
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes), scale),
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes.add(16)), scale),
                    ]
                }
            }

            #[cfg(target_arch = "x86_64")]
            #[inline(always)]
            unsafe fn load64_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 4] {
                use crate::simd::QCode;
                use std::arch::x86_64::*;
                let at = record * W + offset;
                debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= self.codes.len() && offset + 64 <= W);
                // SAFETY: `avx512f` is enabled, `at + 64 <= self.codes.len()`, and
                // `at / 32 + 1 < self.scales.len()`.
                unsafe {
                    let block = at / 32;
                    let s0 = _mm512_set1_ps(bf16_f32(*self.scales.get_unchecked(block)));
                    let s1 = _mm512_set1_ps(bf16_f32(*self.scales.get_unchecked(block + 1)));
                    let codes = self.codes.as_ptr().add(at);
                    [
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes), s0),
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes.add(16)), s0),
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes.add(32)), s1),
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes.add(48)), s1),
                    ]
                }
            }
        }
    };
}

scaled_records!(Q8Rec, load_i8, i8);
scaled_records!(Q16Rec, load_i16, i16);

/// Unpacks 32 packed nibble bytes (`64` signed 4-bit codes, low nibble first)
/// into four 16-lane AVX-512 `f32` vectors, multiplying the low 32 lanes by
/// `scale0` and the high 32 lanes by `scale1`.
///
/// # Safety
/// The calling function must enable `avx2` and `avx512f`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_q4x64_avx512(
    raw: std::arch::x86_64::__m256i,
    scale0: f32,
    scale1: f32,
) -> [std::arch::x86_64::__m512; 4] {
    use std::arch::x86_64::*;
    // SAFETY: register-only `avx2` and `avx512f` nibble unpacking and conversion.
    unsafe {
        let hi_mask = _mm256_set1_epi8(0xF0_u8 as i8);
        let evens = _mm256_and_si256(_mm256_slli_epi16(raw, 4), hi_mask);
        let odds = _mm256_and_si256(raw, hi_mask);
        let lo = _mm256_unpacklo_epi8(evens, odds);
        let hi = _mm256_unpackhi_epi8(evens, odds);
        let s0 = _mm512_set1_ps(scale0);
        let s1 = _mm512_set1_ps(scale1);
        let cvt =
            |v: __m128i, s: __m512| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_cvtepi8_epi32(v), 4)), s);
        [
            cvt(_mm256_castsi256_si128(lo), s0),
            cvt(_mm256_castsi256_si128(hi), s0),
            cvt(_mm256_extracti128_si256::<1>(lo), s1),
            cvt(_mm256_extracti128_si256::<1>(hi), s1),
        ]
    }
}

/// Symmetric 4-bit nibble-packed split-cache record store of width `W` with BF16 block scales.
pub(super) struct Q4Rec<'a, const W: usize> {
    /// Stored nibble-packed bytes (`W / 2` per record).
    pub(super) codes: &'a [u8],
    /// Stored BF16 scales (`W / 32` per record).
    pub(super) scales: &'a [u16],
}
impl<const W: usize> RecordStore for Q4Rec<'_, W> {
    #[inline(always)]
    unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V {
        let at = record * W + offset;
        debug_assert!(at.is_multiple_of(8) && (record + 1) * W <= 2 * self.codes.len());
        // SAFETY: `at / 2 + 4 <= self.codes.len()`, `at / 32 < self.scales.len()`,
        // and `S` is enabled by the caller.
        unsafe {
            S::mul(
                S::load_i4_8(self.codes.as_ptr().add(at / 2)),
                S::splat(bf16_f32(*self.scales.get_unchecked(at / 32))),
            )
        }
    }
    #[inline(always)]
    unsafe fn load32<S: Isa>(&self, record: usize, offset: usize) -> [S::V; 4] {
        let at = record * W + offset;
        debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= 2 * self.codes.len());
        // SAFETY: `at / 2 + 16 <= self.codes.len()`, `at / 32 < self.scales.len()`,
        // and `S` is enabled by the caller.
        unsafe {
            let scale = bf16_f32(*self.scales.get_unchecked(at / 32));
            S::load_i4_32(self.codes.as_ptr().add(at / 2), scale)
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load32_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        let at = record * W + offset;
        debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= 2 * self.codes.len());
        // SAFETY: `at / 2 + 16 <= self.codes.len()`, `at / 32 < self.scales.len()`,
        // and `avx512f` (with SSE2 128-bit integer ops) is enabled by the caller.
        unsafe {
            let raw = _mm_loadu_si128(self.codes.as_ptr().add(at / 2).cast());
            let hi_mask = _mm_set1_epi8(0xF0_u8 as i8);
            let evens = _mm_and_si128(_mm_slli_epi16(raw, 4), hi_mask);
            let odds = _mm_and_si128(raw, hi_mask);
            let lo16 = _mm_unpacklo_epi8(evens, odds);
            let hi16 = _mm_unpackhi_epi8(evens, odds);
            let c0 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_cvtepi8_epi32(lo16), 4));
            let c1 = _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_cvtepi8_epi32(hi16), 4));
            let scale = _mm512_set1_ps(bf16_f32(*self.scales.get_unchecked(at / 32)));
            [_mm512_mul_ps(c0, scale), _mm512_mul_ps(c1, scale)]
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load64_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 4] {
        use std::arch::x86_64::*;
        let at = record * W + offset;
        debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= 2 * self.codes.len() && offset + 64 <= W);
        // SAFETY: `avx2` and `avx512f` are enabled, `at / 2 + 32 <= self.codes.len()`,
        // and `at / 32 + 1 < self.scales.len()`.
        unsafe {
            let raw = _mm256_loadu_si256(self.codes.as_ptr().add(at / 2).cast());
            let block = at / 32;
            unpack_q4x64_avx512(
                raw,
                bf16_f32(*self.scales.get_unchecked(block)),
                bf16_f32(*self.scales.get_unchecked(block + 1)),
            )
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load32_pair_wide(
        &self,
        rec0: usize,
        rec1: usize,
        offset: usize,
    ) -> ([std::arch::x86_64::__m512; 2], [std::arch::x86_64::__m512; 2]) {
        use std::arch::x86_64::*;
        let at0 = rec0 * W + offset;
        let at1 = rec1 * W + offset;
        debug_assert!(
            at0.is_multiple_of(32)
                && at1.is_multiple_of(32)
                && (rec0 + 1) * W <= 2 * self.codes.len()
                && (rec1 + 1) * W <= 2 * self.codes.len()
        );
        // SAFETY: `avx2` and `avx512f` are enabled, `at0 / 2 + 16` and `at1 / 2 + 16`
        // fit `self.codes`, and both block scales fit `self.scales`.
        unsafe {
            let raw0 = _mm_loadu_si128(self.codes.as_ptr().add(at0 / 2).cast());
            let raw1 = _mm_loadu_si128(self.codes.as_ptr().add(at1 / 2).cast());
            let [a0, a1, b0, b1] = unpack_q4x64_avx512(
                _mm256_set_m128i(raw1, raw0),
                bf16_f32(*self.scales.get_unchecked(at0 / 32)),
                bf16_f32(*self.scales.get_unchecked(at1 / 32)),
            );
            ([a0, a1], [b0, b1])
        }
    }
}

/// `dot64(q, key)` for both heads of a record.
///
/// # Safety
/// `S` must be enabled, `record` and `layout`'s key blocks must fit `store`,
/// and `q0`/`q1` must each hold at least 64 `f32`s.
#[inline(always)]
unsafe fn qk2<S: Isa, R: RecordStore>(store: &R, layout: Layout, record: usize, q0: &[f32], q1: &[f32]) -> (f32, f32) {
    // SAFETY: `S` is enabled, `record` fits `store`, and `q0`/`q1` hold 64 values.
    unsafe {
        let mut a = [S::zero(); 4];
        let mut b = [S::zero(); 4];
        let t = store.load32::<S>(record, layout.temporal);
        for j in 0..4 {
            a[j] = S::fma(S::load(q0.as_ptr().add(8 * j)), t[j], a[j]);
            b[j] = S::fma(S::load(q1.as_ptr().add(8 * j)), t[j], b[j]);
        }
        let s0 = store.load32::<S>(record, layout.spatial[0]);
        let s1 = if layout.spatial[1] == layout.spatial[0] {
            s0
        } else {
            store.load32::<S>(record, layout.spatial[1])
        };
        for j in 0..4 {
            a[j] = S::fma(S::load(q0.as_ptr().add(32 + 8 * j)), s0[j], a[j]);
            b[j] = S::fma(S::load(q1.as_ptr().add(32 + 8 * j)), s1[j], b[j]);
        }
        (
            S::sum(S::add(S::add(a[0], a[1]), S::add(a[2], a[3]))),
            S::sum(S::add(S::add(b[0], b[1]), S::add(b[2], b[3]))),
        )
    }
}

/// `axpy64` into both heads' outputs with one load of each value vector.
///
/// # Safety
/// `S` must be enabled by the caller.
#[inline(always)]
unsafe fn pv2<S: Isa>(v: [S::V; 8], p0: f32, p1: f32, o0: &mut [f32; 64], o1: &mut [f32; 64]) {
    // SAFETY: `S` is enabled and `8 * chunk + 8 <= 64` for every chunk in `0..8`.
    unsafe {
        let f0 = S::splat(p0);
        let f1 = S::splat(p1);
        for (chunk, value) in v.into_iter().enumerate() {
            let i = 8 * chunk;
            S::store(o0.as_mut_ptr().add(i), S::fma(f0, value, S::load(o0.as_ptr().add(i))));
            S::store(o1.as_mut_ptr().add(i), S::fma(f1, value, S::load(o1.as_ptr().add(i))));
        }
    }
}

/// Loads all 64 value elements of `record` at `layout.value` as eight 8-lane vectors.
///
/// # Safety
/// `S` must be enabled, and `record` and `layout.value..layout.value + 64` must fit `store`.
#[inline(always)]
unsafe fn record_value<S: Isa, R: RecordStore>(store: &R, layout: Layout, record: usize) -> [S::V; 8] {
    // SAFETY: `S` is enabled and both 32-element value halves lie within `record`.
    unsafe {
        let [v0, v1, v2, v3] = store.load32::<S>(record, layout.value);
        let [v4, v5, v6, v7] = store.load32::<S>(record, layout.value + 32);
        [v0, v1, v2, v3, v4, v5, v6, v7]
    }
}

/// Shared 8-lane online-softmax scan over logical positions `span.start..span.end`
/// mapped through `map_key`: initializes `part` when `!CONT` (`pair`) or
/// continues an existing `part` when `CONT` (`pair_tree_tail`).
///
/// # Safety
/// `S` must be enabled, every mapped key in `span.start..span.end` must fit
/// `store` or `tail`, and `span.q0`/`span.q1` must each hold 64 `f32`s.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn pair_mapped<S: Isa, R: RecordStore, T: RecordStore, const CONT: bool>(
    store: &R,
    tail: &T,
    span: &Span<'_>,
    part: &mut Partial,
    map_key: impl Fn(usize) -> usize,
) {
    if CONT && span.start >= span.end {
        return;
    }
    let scale = (64_f32).sqrt().recip();
    let [o0, o1] = &mut part.out;
    let (mut max, mut denominator) = if CONT {
        (part.max, part.denominator)
    } else {
        o0.fill(0.0);
        o1.fill(0.0);
        ([f32::NEG_INFINITY; 2], [0.0_f32; 2])
    };
    let mut logits = [[0.0_f32; TILE]; 2];
    let first_record = span.group * span.prefix_len;
    let tail_record = |key: usize| span.tail_base + (key - span.prefix_len);
    let mut start = span.start;
    // SAFETY: `S` is enabled, `span.q0`/`span.q1` have 64 elements, and every
    // `map_key(start + j)` lies within `store` (`< prefix_len`) or `tail` (`>= prefix_len`).
    unsafe {
        while start < span.end {
            let len = (span.end - start).min(TILE);
            let mut block_max = [f32::NEG_INFINITY; 2];
            for j in 0..len {
                let key = map_key(start + j);
                let (s0, s1) = if key < span.prefix_len {
                    qk2::<S, R>(store, PREFIX, first_record + key, span.q0, span.q1)
                } else {
                    qk2::<S, T>(tail, TAIL, tail_record(key), span.q0, span.q1)
                };
                logits[0][j] = s0 * scale;
                block_max[0] = block_max[0].max(logits[0][j]);
                logits[1][j] = s1 * scale;
                block_max[1] = block_max[1].max(logits[1][j]);
            }
            let mut new_max = [0.0_f32; 2];
            for (h, out) in [&mut *o0, &mut *o1].into_iter().enumerate() {
                new_max[h] = max[h].max(block_max[h]);
                let rescale = if max[h] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (max[h] - new_max[h]).exp()
                };
                for value in out.iter_mut() {
                    *value *= rescale;
                }
                denominator[h] *= rescale;
            }
            S::exp_shifted(&mut logits[0][..len], exp_shift_safe(new_max[0]));
            S::exp_shifted(&mut logits[1][..len], exp_shift_safe(new_max[1]));
            for j in 0..len {
                let key = map_key(start + j);
                let p0 = logits[0][j];
                denominator[0] += p0;
                let p1 = logits[1][j];
                denominator[1] += p1;
                let value = if key < span.prefix_len {
                    record_value::<S, R>(store, PREFIX, first_record + key)
                } else {
                    record_value::<S, T>(tail, TAIL, tail_record(key))
                };
                pv2::<S>(value, p0, p1, o0, o1);
            }
            max = new_max;
            start += len;
        }
    }
    part.max = max;
    part.denominator = denominator;
}

/// Evaluates single-row pair decode attention over `span` using `S`.
///
/// # Safety
/// `S` must be enabled, `span` must fit `store` and `tail`, and `span.q0`/`span.q1`
/// must each hold 64 `f32`s.
#[inline(always)]
unsafe fn pair<S: Isa, R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    // SAFETY: forwarded directly to `pair_mapped` with identity key mapping.
    unsafe { pair_mapped::<S, R, T, false>(store, tail, span, part, |k| k) }
}

/// Evaluates tree-tail continuation attention over `tree` using `S`.
///
/// # Safety
/// `S` must be enabled, `tree` and all mapped `base + ancestors[..]` records
/// must fit `store` and `tail`, and `tree.span.q0`/`q1` must each hold 64 `f32`s.
#[inline(always)]
unsafe fn pair_tree_tail<S: Isa, R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    let base = tree.base;
    let ancestors = tree.ancestors;
    // SAFETY: `S` is enabled and `tree`'s mapped positions fit `store` and `tail`.
    unsafe {
        pair_mapped::<S, R, T, true>(store, tail, &tree.span, part, |logical| {
            if logical < base {
                logical
            } else {
                base + ancestors[logical - base] as usize
            }
        });
    }
}

/// Loads 64 `f32`s from `src` into four AVX-512 `ZMM` vectors.
///
/// # Safety
/// `avx512f` must be enabled, and `src.len() >= 64`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_vec64_wide(src: &[f32]) -> [std::arch::x86_64::__m512; 4] {
    use std::arch::x86_64::_mm512_loadu_ps;
    debug_assert!(src.len() >= 64);
    // SAFETY: `avx512f` is enabled and `src` holds at least 64 `f32`s.
    unsafe {
        [
            _mm512_loadu_ps(src.as_ptr()),
            _mm512_loadu_ps(src.as_ptr().add(16)),
            _mm512_loadu_ps(src.as_ptr().add(32)),
            _mm512_loadu_ps(src.as_ptr().add(48)),
        ]
    }
}

/// Stores four AVX-512 `ZMM` vectors into a 64-element `f32` array.
///
/// # Safety
/// `avx512f` must be enabled.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_vec64_wide(dst: &mut [f32; 64], v: &[std::arch::x86_64::__m512; 4]) {
    use std::arch::x86_64::_mm512_storeu_ps;
    // SAFETY: `avx512f` is enabled and `16 * c + 16 <= 64` for `c in 0..4`.
    unsafe {
        for (c, &vc) in v.iter().enumerate() {
            _mm512_storeu_ps(dst.as_mut_ptr().add(16 * c), vc);
        }
    }
}

/// Loads all 64 value elements of `key` as two pairs of AVX-512 vectors.
///
/// # Safety
/// `avx2` and `avx512f` must be enabled, and `key` must fit `store`
/// (`< prefix_len`) or `tail` (`>= prefix_len`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_value_wide<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    first_record: usize,
    prefix_len: usize,
    tail_base: usize,
    key: usize,
) -> [std::arch::x86_64::__m512; 4] {
    // SAFETY: `avx2` and `avx512f` are enabled and `key` maps to an in-bounds prefix or tail record.
    unsafe {
        if key < prefix_len {
            store.load64_wide(first_record + key, PREFIX.value)
        } else {
            tail.load64_wide(tail_base + (key - prefix_len), TAIL.value)
        }
    }
}

/// Accumulates `p0 * v` and `p1 * v` into two 64-wide AVX-512 output accumulators.
///
/// # Safety
/// `avx512f` must be enabled.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pv2_wide(
    o0: &mut [std::arch::x86_64::__m512; 4],
    o1: &mut [std::arch::x86_64::__m512; 4],
    v: [std::arch::x86_64::__m512; 4],
    p0: f32,
    p1: f32,
) {
    use std::arch::x86_64::*;
    // SAFETY: register-only AVX-512F FMA arithmetic.
    unsafe {
        let f0 = _mm512_set1_ps(p0);
        let f1 = _mm512_set1_ps(p1);
        for (c, val) in v.into_iter().enumerate() {
            o0[c] = _mm512_fmadd_ps(f0, val, o0[c]);
            o1[c] = _mm512_fmadd_ps(f1, val, o1[c]);
        }
    }
}

/// Reduces two 16-lane AVX-512 partial dot vectors in the exact tree order of
/// four 8-lane `Avx2` accumulators (`(a0 + a1) + (a2 + a3)`).
///
/// # Safety
/// `avx2` and `avx512f` must be enabled.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn reduce_pair_wide(x: std::arch::x86_64::__m512, y: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: register-only AVX2 + AVX-512F reduction.
    unsafe {
        let x_lo = _mm512_castps512_ps256(x);
        let x_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(x)));
        let y_lo = _mm512_castps512_ps256(y);
        let y_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(y)));
        crate::simd::Avx2::sum(_mm256_add_ps(_mm256_add_ps(x_lo, x_hi), _mm256_add_ps(y_lo, y_hi)))
    }
}

/// 16-lane AVX-512F `qk2`.
///
/// # Safety
/// `avx2` and `avx512f` must be enabled, and `record` and `layout`'s key blocks
/// must fit `store`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn qk2_wide<R: RecordStore>(
    store: &R,
    layout: Layout,
    record: usize,
    q0: &[std::arch::x86_64::__m512; 4],
    q1: &[std::arch::x86_64::__m512; 4],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    // SAFETY: `avx2` + `avx512f` are enabled and `record` is in bounds of `store`.
    unsafe {
        let zero = _mm512_setzero_ps();
        let ([t0, t1], [s0_0, s0_1]) = if layout.spatial[0] == layout.temporal + 32 {
            let [t0, t1, s0_0, s0_1] = store.load64_wide(record, layout.temporal);
            ([t0, t1], [s0_0, s0_1])
        } else {
            (
                store.load32_wide(record, layout.temporal),
                store.load32_wide(record, layout.spatial[0]),
            )
        };
        let mut a0 = _mm512_fmadd_ps(q0[0], t0, zero);
        let mut a1 = _mm512_fmadd_ps(q0[1], t1, zero);
        let mut b0 = _mm512_fmadd_ps(q1[0], t0, zero);
        let mut b1 = _mm512_fmadd_ps(q1[1], t1, zero);
        let [s1_0, s1_1] = if layout.spatial[1] == layout.spatial[0] {
            [s0_0, s0_1]
        } else {
            store.load32_wide(record, layout.spatial[1])
        };
        a0 = _mm512_fmadd_ps(q0[2], s0_0, a0);
        a1 = _mm512_fmadd_ps(q0[3], s0_1, a1);
        b0 = _mm512_fmadd_ps(q1[2], s1_0, b0);
        b1 = _mm512_fmadd_ps(q1[3], s1_1, b1);
        (reduce_pair_wide(a0, a1), reduce_pair_wide(b0, b1))
    }
}

/// Shared 16-lane AVX-512F online-softmax scan unifying `pair_wide`
/// (`!CONT`, `identity_limit == usize::MAX`) and `pair_tree_tail_wide`
/// (`CONT`, `identity_limit == tree.base`).
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, and `avx512vl` (plus `S`) must be enabled, every
/// mapped key in `span.start..span.end` must fit `store` or `tail`, and
/// `span.q0`/`span.q1` must each hold 64 `f32`s.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn pair_wide_mapped<S: Isa, R: RecordStore, T: RecordStore, const CONT: bool>(
    store: &R,
    tail: &T,
    span: &Span<'_>,
    part: &mut Partial,
    identity_limit: usize,
    map_key: impl Fn(usize) -> usize,
) {
    use std::arch::x86_64::*;
    if CONT && span.start >= span.end {
        return;
    }
    let scale = (64_f32).sqrt().recip();
    let (mut max, mut denominator) = if CONT {
        (part.max, part.denominator)
    } else {
        ([f32::NEG_INFINITY; 2], [0.0_f32; 2])
    };
    let mut logits = [[0.0_f32; TILE]; 2];
    let first_record = span.group * span.prefix_len;
    let tail_record = |key: usize| span.tail_base + (key - span.prefix_len);
    let mut start = span.start;
    // SAFETY: `avx2`, `fma`, `avx512f`, `avx512vl`, and `S` are enabled, queries
    // hold 64 floats, and every mapped key lies within `store` or `tail`.
    unsafe {
        let q0 = load_vec64_wide(span.q0);
        let q1 = load_vec64_wide(span.q1);
        let (mut o0, mut o1) = if CONT {
            (load_vec64_wide(&part.out[0]), load_vec64_wide(&part.out[1]))
        } else {
            ([_mm512_setzero_ps(); 4], [_mm512_setzero_ps(); 4])
        };
        while start < span.end {
            let len = (span.end - start).min(TILE);
            let mut block_max = [f32::NEG_INFINITY; 2];
            let pure_prefix = start + len <= span.prefix_len && start + len <= identity_limit;
            if pure_prefix {
                let base = first_record + start;
                for j in 0..len {
                    let (s0, s1) = qk2_wide(store, PREFIX, base + j, &q0, &q1);
                    let (l0, l1) = (s0 * scale, s1 * scale);
                    logits[0][j] = l0;
                    block_max[0] = block_max[0].max(l0);
                    logits[1][j] = l1;
                    block_max[1] = block_max[1].max(l1);
                }
            } else {
                for j in 0..len {
                    let key = map_key(start + j);
                    let (s0, s1) = if key < span.prefix_len {
                        qk2_wide(store, PREFIX, first_record + key, &q0, &q1)
                    } else {
                        qk2_wide(tail, TAIL, tail_record(key), &q0, &q1)
                    };
                    let (l0, l1) = (s0 * scale, s1 * scale);
                    logits[0][j] = l0;
                    block_max[0] = block_max[0].max(l0);
                    logits[1][j] = l1;
                    block_max[1] = block_max[1].max(l1);
                }
            }
            let new_max = [max[0].max(block_max[0]), max[1].max(block_max[1])];
            let rescale0 = if max[0] == f32::NEG_INFINITY {
                0.0
            } else {
                (max[0] - new_max[0]).exp()
            };
            let rescale1 = if max[1] == f32::NEG_INFINITY {
                0.0
            } else {
                (max[1] - new_max[1]).exp()
            };
            let r0 = _mm512_set1_ps(rescale0);
            let r1 = _mm512_set1_ps(rescale1);
            for c in 0..4 {
                o0[c] = _mm512_mul_ps(o0[c], r0);
                o1[c] = _mm512_mul_ps(o1[c], r1);
            }
            denominator[0] *= rescale0;
            denominator[1] *= rescale1;
            S::exp_shifted(&mut logits[0][..len], exp_shift_safe(new_max[0]));
            S::exp_shifted(&mut logits[1][..len], exp_shift_safe(new_max[1]));
            if pure_prefix {
                let base = first_record + start;
                for j in 0..len {
                    let (p0, p1) = (logits[0][j], logits[1][j]);
                    denominator[0] += p0;
                    denominator[1] += p1;
                    let v = store.load64_wide(base + j, PREFIX.value);
                    pv2_wide(&mut o0, &mut o1, v, p0, p1);
                }
            } else {
                for j in 0..len {
                    let key = map_key(start + j);
                    let (p0, p1) = (logits[0][j], logits[1][j]);
                    denominator[0] += p0;
                    denominator[1] += p1;
                    let v = load_value_wide(store, tail, first_record, span.prefix_len, span.tail_base, key);
                    pv2_wide(&mut o0, &mut o1, v, p0, p1);
                }
            }
            max = new_max;
            start += len;
        }
        store_vec64_wide(&mut part.out[0], &o0);
        store_vec64_wide(&mut part.out[1], &o1);
    }
    part.max = max;
    part.denominator = denominator;
}

/// AVX-512F + VL single-row pair decode attention with exact `exp`.
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, and `avx512vl` must be supported, and `span` must fit `store`/`tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_wide<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    // SAFETY: target features are enabled on this function and `span` was validated by the caller.
    unsafe { pair_wide_mapped::<crate::simd::Avx2, R, T, false>(store, tail, span, part, usize::MAX, |k| k) }
}

/// AVX-512F + VL single-row pair decode attention with polynomial `exp`.
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, and `avx512vl` must be supported, and `span` must fit `store`/`tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_wide_fast<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    // SAFETY: target features are enabled on this function and `span` was validated by the caller.
    unsafe { pair_wide_mapped::<crate::simd::Avx2Fast, R, T, false>(store, tail, span, part, usize::MAX, |k| k) }
}

/// Native 8-lane single-row pair decode attention with exact `exp`.
///
/// # Safety
/// `avx2` and `fma` must be supported, and `span` must fit `store`/`tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_native<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { pair::<crate::simd::Avx2, R, T>(store, tail, span, part) }
}
/// Native 8-lane single-row pair decode attention with polynomial `exp`.
///
/// # Safety
/// `avx2` and `fma` must be supported, and `span` must fit `store`/`tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_native_fast<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { pair::<crate::simd::Avx2Fast, R, T>(store, tail, span, part) }
}
/// NEON single-row pair decode attention.
///
/// # Safety
/// `span` must fit `store` and `tail` with two 64-element queries.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_native<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    // SAFETY: NEON is baseline on `aarch64` and `span` was validated by the caller.
    unsafe { pair::<crate::simd::Neon, R, T>(store, tail, span, part) }
}
/// NEON single-row pair decode attention (`Neon` always uses polynomial `exp`).
///
/// # Safety
/// `span` must fit `store` and `tail` with two 64-element queries.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_native_fast<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    // SAFETY: forwarded to `pair_native`.
    unsafe { pair_native(store, tail, span, part) }
}

/// Dispatches single-row pair decode attention over `span` to the host's
/// native 8-lane or 16-lane (`wide`) vector kernel.
///
/// # Safety
/// The native vector ISA (and AVX-512F + AVX-512VL when `wide` is `true`) must
/// be available, and `span` must lie within `store` and `tail` with two
/// 64-element queries.
#[inline(always)]
pub(super) unsafe fn pair_entry<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    span: &Span<'_>,
    part: &mut Partial,
    fast_exp: bool,
    wide: bool,
) {
    // SAFETY: `pair_entry`'s caller verified the vector ISA and `span` bounds.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if wide {
            return if fast_exp {
                pair_wide_fast(store, tail, span, part)
            } else {
                pair_wide(store, tail, span, part)
            };
        }
        #[cfg(not(target_arch = "x86_64"))]
        debug_assert!(!wide, "the AVX-512 single-row kernel is x86-only");
        if fast_exp {
            pair_native_fast(store, tail, span, part)
        } else {
            pair_native(store, tail, span, part)
        }
    }
}

/// Keys per sub-tile that [`pair_rows`] decodes once for all rows.
const SUB: usize = 32;
/// Decoded key layout in the sub-tile buffer: temporal half, then the two
/// heads' spatial halves.
pub(super) const KEY_ROW: usize = 96;

/// Offset and 8-float store stride of sub-tile key slot `j` in `sub_buf`.
#[inline(always)]
fn key_slot<const WIDE: bool>(j: usize) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    if WIDE {
        return (super::wide::paired(j, 0), 16);
    }
    (j * KEY_ROW, 8)
}

/// Interleaves two 32-float blocks (`a0..a1` from `rec0`, `b0..b1` from `rec1`)
/// into the paired AVX-512 sub-tile key layout starting at `dst + 16 * chunk_base`.
///
/// # Safety
/// `avx512f` must be enabled, and `dst` must hold at least `16 * (chunk_base + 4)` floats.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_paired32_wide(
    a0: std::arch::x86_64::__m512,
    a1: std::arch::x86_64::__m512,
    b0: std::arch::x86_64::__m512,
    b1: std::arch::x86_64::__m512,
    dst: *mut f32,
    chunk_base: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: `avx512f` is enabled and `dst` is valid for writes over `[16 * chunk_base .. 16 * (chunk_base + 4))`.
    unsafe {
        let p0 = _mm512_castpd_ps(_mm512_shuffle_f64x2::<0x44>(_mm512_castps_pd(a0), _mm512_castps_pd(b0)));
        let p1 = _mm512_castpd_ps(_mm512_shuffle_f64x2::<0xEE>(_mm512_castps_pd(a0), _mm512_castps_pd(b0)));
        let p2 = _mm512_castpd_ps(_mm512_shuffle_f64x2::<0x44>(_mm512_castps_pd(a1), _mm512_castps_pd(b1)));
        let p3 = _mm512_castpd_ps(_mm512_shuffle_f64x2::<0xEE>(_mm512_castps_pd(a1), _mm512_castps_pd(b1)));
        _mm512_storeu_ps(dst.add(16 * chunk_base), p0);
        _mm512_storeu_ps(dst.add(16 * (chunk_base + 1)), p1);
        _mm512_storeu_ps(dst.add(16 * (chunk_base + 2)), p2);
        _mm512_storeu_ps(dst.add(16 * (chunk_base + 3)), p3);
    }
}

/// Decodes one 32-element block at `offset` from `rec0` and `rec1` and stores
/// the interleaved 64-float pair into `dst` at `[16 * chunk_base .. 16 * (chunk_base + 4))`.
///
/// # Safety
/// `avx2` and `avx512f` must be enabled, `rec0`, `rec1`, and `offset..offset + 32`
/// must fit `store`, and `dst` must be valid for writes over
/// `[16 * chunk_base .. 16 * (chunk_base + 4))`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_paired_block_wide<R: RecordStore>(
    store: &R,
    rec0: usize,
    rec1: usize,
    offset: usize,
    dst: *mut f32,
    chunk_base: usize,
) {
    // SAFETY: `avx2` and `avx512f` are enabled, `rec0`/`rec1` and `offset..offset + 32`
    // fit `store`, and `[16 * chunk_base .. 16 * (chunk_base + 4))` is valid at `dst`.
    unsafe {
        let ([a0, a1], [b0, b1]) = store.load32_pair_wide(rec0, rec1, offset);
        store_paired32_wide(a0, a1, b0, b1, dst, chunk_base);
    }
}

/// Decodes and interleaves all three 32-element key halves of `rec0` and `rec1`
/// into `2 * KEY_ROW` (`192`) floats at `dst`.
///
/// # Safety
/// `avx2` and `avx512f` must be enabled, `rec0`, `rec1`, and `layout`'s key
/// blocks must fit `store`, and `dst` must be valid for writes of `2 * KEY_ROW`
/// (`192`) floats.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn decode_key_pair_wide<R: RecordStore>(store: &R, layout: Layout, rec0: usize, rec1: usize, dst: *mut f32) {
    use std::arch::x86_64::*;
    // SAFETY: `avx2` and `avx512f` are enabled, `rec0`/`rec1` fit `store`, and `16 * 12 == 2 * KEY_ROW`.
    unsafe {
        if layout.spatial[0] == layout.temporal + 32 {
            let [at0, at1, as0, as1] = store.load64_wide(rec0, layout.temporal);
            let [bt0, bt1, bs0, bs1] = store.load64_wide(rec1, layout.temporal);
            store_paired32_wide(at0, at1, bt0, bt1, dst, 0);
            store_paired32_wide(as0, as1, bs0, bs1, dst, 4);
        } else {
            store_paired_block_wide(store, rec0, rec1, layout.temporal, dst, 0);
            store_paired_block_wide(store, rec0, rec1, layout.spatial[0], dst, 4);
        }
        if layout.spatial[1] == layout.spatial[0] {
            for c in 0..4 {
                _mm512_storeu_ps(dst.add(16 * (8 + c)), _mm512_loadu_ps(dst.add(16 * (4 + c))));
            }
        } else {
            store_paired_block_wide(store, rec0, rec1, layout.spatial[1], dst, 8);
        }
    }
}

/// Decodes the temporal and both spatial key halves of `record` into `dst` at `stride`.
///
/// # Safety
/// `S` must be enabled, `record` must fit `store`, and `dst + stride * 11 + 8` must be valid.
#[inline(always)]
unsafe fn decode_key<S: Isa, R: RecordStore>(store: &R, layout: Layout, record: usize, dst: *mut f32, stride: usize) {
    // SAFETY: `S` is enabled, `record` fits `store`, and all 12 8-float slots fit `dst`.
    unsafe {
        let t = store.load32::<S>(record, layout.temporal);
        let s0 = store.load32::<S>(record, layout.spatial[0]);
        let s1 = if layout.spatial[1] == layout.spatial[0] {
            s0
        } else {
            store.load32::<S>(record, layout.spatial[1])
        };
        for j in 0..4 {
            S::store(dst.add(stride * j), t[j]);
            S::store(dst.add(stride * (4 + j)), s0[j]);
            S::store(dst.add(stride * (8 + j)), s1[j]);
        }
    }
}

/// `qk2` against one decoded `KEY_ROW`-element key at `key`.
///
/// # Safety
/// `S` must be enabled, `key` must point to `KEY_ROW` (`96`) floats, and
/// `q0`/`q1` must each hold at least 64 floats.
#[inline(always)]
unsafe fn qk2_decoded<S: Isa>(key: *const f32, q0: &[f32], q1: &[f32]) -> (f32, f32) {
    // SAFETY: `S` is enabled, `key` holds 96 floats, and `q0`/`q1` hold 64 floats.
    unsafe {
        let mut a = [S::zero(); 4];
        let mut b = [S::zero(); 4];
        for j in 0..4 {
            let t = S::load(key.add(8 * j));
            a[j] = S::fma(S::load(q0.as_ptr().add(8 * j)), t, a[j]);
            b[j] = S::fma(S::load(q1.as_ptr().add(8 * j)), t, b[j]);
        }
        for j in 0..4 {
            a[j] = S::fma(S::load(q0.as_ptr().add(32 + 8 * j)), S::load(key.add(32 + 8 * j)), a[j]);
            b[j] = S::fma(S::load(q1.as_ptr().add(32 + 8 * j)), S::load(key.add(64 + 8 * j)), b[j]);
        }
        (
            S::sum(S::add(S::add(a[0], a[1]), S::add(a[2], a[3]))),
            S::sum(S::add(S::add(b[0], b[1]), S::add(b[2], b[3]))),
        )
    }
}

/// Accumulates one head's PV product over `probabilities.len()` decoded 64-wide values.
///
/// # Safety
/// `S` must be enabled, and `values` must hold `probabilities.len() * 64` floats.
#[inline(always)]
unsafe fn pv_decoded<S: Isa>(values: *const f32, probabilities: &[f32], denominator: &mut f32, out: &mut [f32; 64]) {
    // SAFETY: `S` is enabled, `out` has 64 floats, and `values` has `probabilities.len() * 64` floats.
    unsafe {
        let mut o = [S::zero(); 8];
        for (c, o) in o.iter_mut().enumerate() {
            *o = S::load(out.as_ptr().add(8 * c));
        }
        for (j, &p) in probabilities.iter().enumerate() {
            *denominator += p;
            let f = S::splat(p);
            let v = values.add(j * 64);
            for (c, o) in o.iter_mut().enumerate() {
                *o = S::fma(f, S::load(v.add(8 * c)), *o);
            }
        }
        for (c, o) in o.iter().enumerate() {
            S::store(out.as_mut_ptr().add(8 * c), *o);
        }
    }
}

/// Evaluates `qk2_decoded` for keys `sub..hi` of one row into `logits` and `block_max`.
///
/// # Safety
/// `S` must be enabled, `keys` must hold `(hi - sub) * KEY_ROW` floats, `hi <= TILE`,
/// and `span.q0`/`span.q1` must each hold 64 floats.
#[inline(always)]
unsafe fn qk_row<S: Isa>(
    keys: *const f32,
    span: &Span<'_>,
    sub: usize,
    hi: usize,
    logits: &mut [[f32; TILE]; 2],
    block_max: &mut [f32; 2],
) {
    let scale = (64_f32).sqrt().recip();
    // SAFETY: `S` is enabled, `(j - sub) < hi - sub`, and `span.q0`/`q1` hold 64 floats.
    unsafe {
        let [l0, l1] = logits;
        for (j, (l0, l1)) in (sub..hi).zip(l0[sub..hi].iter_mut().zip(&mut l1[sub..hi])) {
            let (s0, s1) = qk2_decoded::<S>(keys.add((j - sub) * KEY_ROW), span.q0, span.q1);
            *l0 = s0 * scale;
            block_max[0] = block_max[0].max(*l0);
            *l1 = s1 * scale;
            block_max[1] = block_max[1].max(*l1);
        }
    }
}

/// Evaluates PV over `p[0].len()` decoded values for both heads of one row.
///
/// # Safety
/// `S` (and `avx512f` when `WIDE` is `true`) must be enabled, `p[0].len() == p[1].len()`,
/// and `values` must hold `p[0].len() * 64` floats.
#[inline(always)]
unsafe fn pv_row<S: Isa, const WIDE: bool>(
    values: *const f32,
    p: [&[f32]; 2],
    denominator: &mut [f32; 2],
    out: &mut [[f32; 64]; 2],
) {
    // SAFETY: `S` (and `avx512f` when `WIDE`) is enabled and `values` holds `p[0].len() * 64` floats.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            return super::wide::pv(values, p, denominator, out);
        }
        for h in 0..2 {
            pv_decoded::<S>(values, p[h], &mut denominator[h], &mut out[h]);
        }
    }
}

/// Stream a shared prefix value directly to all three or four verifier rows.
/// Each half uses 4*N accumulators, leaving room for weights on AVX-512.
/// Keep key order identical to the fallback, including the denominator sum.
///
/// # Safety
/// AVX2, AVX-512F and VL must be enabled. The first N queries share the
/// `base..base+len` prefix records, and each has `len <= TILE` live keys.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn shared_prefix_values<R: RecordStore, const N: usize>(
    store: &R,
    base: usize,
    len: usize,
    logits: &[[[f32; TILE]; 2]; MAX_ROWS],
    denominator: &mut [[f32; 2]; MAX_ROWS],
    parts: &mut [Partial],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(parts.len(), N);
    // SAFETY: both 32-float halves are in each 64-float value and output.
    unsafe {
        for half in [0, 32] {
            let mut sums = [[[_mm512_setzero_ps(); 2]; 2]; N];
            for (r, pair) in sums.iter_mut().enumerate() {
                for (h, sum) in pair.iter_mut().enumerate() {
                    let p = parts[r].out[h].as_ptr().add(half);
                    *sum = [_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16))];
                }
            }
            for (j, _) in logits[0][0][..len].iter().enumerate() {
                let [a, b] = store.load32_wide(base + j, PREFIX.value + half);
                for (r, pair) in sums.iter_mut().enumerate() {
                    for (h, sum) in pair.iter_mut().enumerate() {
                        let w = logits[r][h][j];
                        if half == 0 {
                            denominator[r][h] += w;
                        }
                        let v = _mm512_set1_ps(w);
                        sum[0] = _mm512_fmadd_ps(v, a, sum[0]);
                        sum[1] = _mm512_fmadd_ps(v, b, sum[1]);
                    }
                }
            }
            for (r, pair) in sums.iter().enumerate() {
                for (h, sum) in pair.iter().enumerate() {
                    let p = parts[r].out[h].as_mut_ptr().add(half);
                    _mm512_storeu_ps(p, sum[0]);
                    _mm512_storeu_ps(p.add(16), sum[1]);
                }
            }
        }
    }
}

/// Multi-row online-softmax decode attention over `spans` (`1..=MAX_ROWS`),
/// decoding each `SUB`-key sub-tile once across all active rows.
///
/// # Safety
/// `S` (and `avx512f` + `avx512vl` when `WIDE` is `true`) must be enabled, and
/// all `RowsKernel` preconditions in [`PairKernel::run`] must hold.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn pair_rows<S: Isa, R: RecordStore, T: RecordStore, const WIDE: bool>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    let n = spans.len();
    debug_assert!(n <= MAX_ROWS && parts.len() == n);
    let mut max = [[f32::NEG_INFINITY; 2]; MAX_ROWS];
    let mut denominator = [[0.0_f32; 2]; MAX_ROWS];
    let mut logits = [[[0.0_f32; TILE]; 2]; MAX_ROWS];
    for part in parts.iter_mut() {
        part.out[0].fill(0.0);
        part.out[1].fill(0.0);
    }
    let first = &spans[0];
    let (prefix_len, tail_base) = (first.prefix_len, first.tail_base);
    let first_record = first.group * prefix_len;
    let tail_record = |key: usize| tail_base + (key - prefix_len);
    let live = |span: &Span<'_>| span.start < span.end;
    let Some(mut start) = spans.iter().filter(|s| live(s)).map(|s| s.start).min() else {
        return;
    };
    debug_assert!(spans.iter().filter(|s| live(s)).all(|s| s.start == start));
    let end = spans.iter().map(|s| s.end).max().unwrap_or(start);
    let mut sub_buf = [0.0_f32; SUB * KEY_ROW];
    let scale = (64_f32).sqrt().recip();
    // SAFETY: `S` (and `avx512f` + `avx512vl` when `WIDE`) is enabled, `sub_buf`
    // holds `SUB * KEY_ROW` (`>= SUB * 64`) floats, and all spans fit `store` and `tail`.
    unsafe {
        while start < end {
            let mut lens = [0_usize; MAX_ROWS];
            for (r, span) in spans.iter().enumerate() {
                if live(span) && span.end > start {
                    lens[r] = (span.end - start).min(TILE);
                }
            }
            let len = lens[..n].iter().copied().max().unwrap_or(0);
            let mut block_max = [[f32::NEG_INFINITY; 2]; MAX_ROWS];
            for sub in (0..len).step_by(SUB) {
                let width = SUB.min(len - sub);
                #[cfg(target_arch = "x86_64")]
                let paired_fast = WIDE && start + sub + width <= prefix_len;
                #[cfg(not(target_arch = "x86_64"))]
                let paired_fast = false;
                if paired_fast {
                    #[cfg(target_arch = "x86_64")]
                    {
                        let base = first_record + start + sub;
                        let mut j = 0;
                        while j + 2 <= width {
                            let dst = sub_buf.as_mut_ptr().add(super::wide::paired(j, 0));
                            decode_key_pair_wide(store, PREFIX, base + j, base + j + 1, dst);
                            j += 2;
                        }
                        if j < width {
                            let (slot, stride) = key_slot::<WIDE>(j);
                            decode_key::<S, R>(store, PREFIX, base + j, sub_buf.as_mut_ptr().add(slot), stride);
                        }
                    }
                } else {
                    for j in 0..width {
                        let key = start + sub + j;
                        let (slot, stride) = key_slot::<WIDE>(j);
                        let dst = sub_buf.as_mut_ptr().add(slot);
                        if key < prefix_len {
                            decode_key::<S, R>(store, PREFIX, first_record + key, dst, stride);
                        } else {
                            decode_key::<S, T>(tail, TAIL, tail_record(key), dst, stride);
                        }
                    }
                }
                for r in 0..n {
                    let hi = lens[r].min(sub + width);
                    if hi > sub {
                        #[cfg(target_arch = "x86_64")]
                        if WIDE {
                            super::wide::qk_row(
                                sub_buf.as_ptr(),
                                spans[r].q0,
                                spans[r].q1,
                                sub,
                                hi,
                                scale,
                                &mut logits[r],
                                &mut block_max[r],
                            );
                            continue;
                        }
                        let _ = scale;
                        qk_row::<S>(sub_buf.as_ptr(), &spans[r], sub, hi, &mut logits[r], &mut block_max[r]);
                    }
                }
            }
            let mut new_max = [[0.0_f32; 2]; MAX_ROWS];
            for r in 0..n {
                if lens[r] == 0 {
                    continue;
                }
                let [o0, o1] = &mut parts[r].out;
                for (h, out) in [&mut *o0, &mut *o1].into_iter().enumerate() {
                    new_max[r][h] = max[r][h].max(block_max[r][h]);
                    let rescale = if max[r][h] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (max[r][h] - new_max[r][h]).exp()
                    };
                    for value in out.iter_mut() {
                        *value *= rescale;
                    }
                    denominator[r][h] *= rescale;
                }
                let [l0, l1] = &mut logits[r];
                S::exp_shifted(&mut l0[..lens[r]], exp_shift_safe(new_max[r][0]));
                S::exp_shifted(&mut l1[..lens[r]], exp_shift_safe(new_max[r][1]));
            }
            // Only equal live prefix tiles can share all values. Uneven and
            // tree-tail tiles retain the original masked continuation path.
            #[cfg(target_arch = "x86_64")]
            if WIDE
                && matches!(n, 3 | 4)
                && start + len <= prefix_len
                && lens[..n].iter().all(|&l| l == len)
                && crate::optimizations::options().attention
            {
                let base = first_record + start;
                if n == 3 {
                    shared_prefix_values::<R, 3>(store, base, len, &logits, &mut denominator, parts);
                } else {
                    shared_prefix_values::<R, 4>(store, base, len, &logits, &mut denominator, parts);
                }
                max[..n].copy_from_slice(&new_max[..n]);
                start += len;
                continue;
            }
            let values = &mut sub_buf[..SUB * 64];
            for sub in (0..len).step_by(SUB) {
                let width = SUB.min(len - sub);
                #[cfg(target_arch = "x86_64")]
                if WIDE {
                    use std::arch::x86_64::_mm512_storeu_ps;
                    if start + sub + width <= prefix_len {
                        let base = first_record + start + sub;
                        for j in 0..width {
                            let [v0, v1, v2, v3] = store.load64_wide(base + j, PREFIX.value);
                            let dst = values.as_mut_ptr().add(j * 64);
                            _mm512_storeu_ps(dst, v0);
                            _mm512_storeu_ps(dst.add(16), v1);
                            _mm512_storeu_ps(dst.add(32), v2);
                            _mm512_storeu_ps(dst.add(48), v3);
                        }
                    } else {
                        for j in 0..width {
                            let [v0, v1, v2, v3] =
                                load_value_wide(store, tail, first_record, prefix_len, tail_base, start + sub + j);
                            let dst = values.as_mut_ptr().add(j * 64);
                            _mm512_storeu_ps(dst, v0);
                            _mm512_storeu_ps(dst.add(16), v1);
                            _mm512_storeu_ps(dst.add(32), v2);
                            _mm512_storeu_ps(dst.add(48), v3);
                        }
                    }
                } else {
                    for j in 0..width {
                        let key = start + sub + j;
                        let value = if key < prefix_len {
                            record_value::<S, R>(store, PREFIX, first_record + key)
                        } else {
                            record_value::<S, T>(tail, TAIL, tail_record(key))
                        };
                        for (c, v) in value.into_iter().enumerate() {
                            S::store(values.as_mut_ptr().add(j * 64 + 8 * c), v);
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for j in 0..width {
                    let key = start + sub + j;
                    let value = if key < prefix_len {
                        record_value::<S, R>(store, PREFIX, first_record + key)
                    } else {
                        record_value::<S, T>(tail, TAIL, tail_record(key))
                    };
                    for (c, v) in value.into_iter().enumerate() {
                        S::store(values.as_mut_ptr().add(j * 64 + 8 * c), v);
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if WIDE {
                    let mut r = 0;
                    while r + 1 < n {
                        let hi0 = lens[r].min(sub + width);
                        let hi1 = lens[r + 1].min(sub + width);
                        if hi0 > sub && hi0 == hi1 {
                            let (left, right) = parts.split_at_mut(r + 1);
                            let (dleft, dright) = denominator.split_at_mut(r + 1);
                            super::wide::pv_pair(
                                values.as_ptr(),
                                [&logits[r][0][sub..hi0], &logits[r][1][sub..hi0]],
                                [&logits[r + 1][0][sub..hi1], &logits[r + 1][1][sub..hi1]],
                                &mut dleft[r],
                                &mut dright[0],
                                &mut left[r].out,
                                &mut right[0].out,
                            );
                            r += 2;
                            continue;
                        }
                        if hi0 > sub {
                            pv_row::<S, true>(
                                values.as_ptr(),
                                [&logits[r][0][sub..hi0], &logits[r][1][sub..hi0]],
                                &mut denominator[r],
                                &mut parts[r].out,
                            );
                        }
                        r += 1;
                    }
                    if r < n {
                        let hi = lens[r].min(sub + width);
                        if hi > sub {
                            pv_row::<S, true>(
                                values.as_ptr(),
                                [&logits[r][0][sub..hi], &logits[r][1][sub..hi]],
                                &mut denominator[r],
                                &mut parts[r].out,
                            );
                        }
                    }
                } else {
                    for r in 0..n {
                        let hi = lens[r].min(sub + width);
                        if hi > sub {
                            pv_row::<S, false>(
                                values.as_ptr(),
                                [&logits[r][0][sub..hi], &logits[r][1][sub..hi]],
                                &mut denominator[r],
                                &mut parts[r].out,
                            );
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for r in 0..n {
                    let hi = lens[r].min(sub + width);
                    if hi > sub {
                        pv_row::<S, WIDE>(
                            values.as_ptr(),
                            [&logits[r][0][sub..hi], &logits[r][1][sub..hi]],
                            &mut denominator[r],
                            &mut parts[r].out,
                        );
                    }
                }
            }
            for r in 0..n {
                if lens[r] > 0 {
                    max[r] = new_max[r];
                }
            }
            start += len;
        }
    }
    for (r, part) in parts.iter_mut().enumerate() {
        part.max = max[r];
        part.denominator = denominator[r];
    }
}

/// Native 8-lane multi-row decode attention with exact `exp`.
///
/// # Safety
/// `avx2` and `fma` must be supported, and all `RowsKernel` invariants must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_rows_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { pair_rows::<crate::simd::Avx2, R, T, false>(store, tail, spans, parts) }
}
/// Native 8-lane multi-row decode attention with polynomial `exp`.
///
/// # Safety
/// `avx2` and `fma` must be supported, and all `RowsKernel` invariants must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_rows_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { pair_rows::<crate::simd::Avx2Fast, R, T, false>(store, tail, spans, parts) }
}

/// 16-lane AVX-512F `qk2` for two rows simultaneously against one record.
///
/// # Safety
/// `avx2` and `avx512f` must be enabled, and `record` and `layout`'s key blocks
/// must fit `store`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qk2_pair_wide<R: RecordStore>(
    store: &R,
    layout: Layout,
    record: usize,
    q00: &[std::arch::x86_64::__m512; 4],
    q01: &[std::arch::x86_64::__m512; 4],
    q10: &[std::arch::x86_64::__m512; 4],
    q11: &[std::arch::x86_64::__m512; 4],
) -> ((f32, f32), (f32, f32)) {
    use std::arch::x86_64::*;
    // SAFETY: `avx2` + `avx512f` are enabled and `record` fits `store`.
    unsafe {
        let zero = _mm512_setzero_ps();
        let ([t0, t1], [s0_0, s0_1]) = if layout.spatial[0] == layout.temporal + 32 {
            let [t0, t1, s0_0, s0_1] = store.load64_wide(record, layout.temporal);
            ([t0, t1], [s0_0, s0_1])
        } else {
            (
                store.load32_wide(record, layout.temporal),
                store.load32_wide(record, layout.spatial[0]),
            )
        };
        let mut a0 = _mm512_fmadd_ps(q00[0], t0, zero);
        let mut a1 = _mm512_fmadd_ps(q00[1], t1, zero);
        let mut b0 = _mm512_fmadd_ps(q01[0], t0, zero);
        let mut b1 = _mm512_fmadd_ps(q01[1], t1, zero);
        let mut c0 = _mm512_fmadd_ps(q10[0], t0, zero);
        let mut c1 = _mm512_fmadd_ps(q10[1], t1, zero);
        let mut d0 = _mm512_fmadd_ps(q11[0], t0, zero);
        let mut d1 = _mm512_fmadd_ps(q11[1], t1, zero);

        a0 = _mm512_fmadd_ps(q00[2], s0_0, a0);
        a1 = _mm512_fmadd_ps(q00[3], s0_1, a1);
        c0 = _mm512_fmadd_ps(q10[2], s0_0, c0);
        c1 = _mm512_fmadd_ps(q10[3], s0_1, c1);
        let r00 = reduce_pair_wide(a0, a1);
        let r10 = reduce_pair_wide(c0, c1);

        let [s1_0, s1_1] = if layout.spatial[1] == layout.spatial[0] {
            [s0_0, s0_1]
        } else {
            store.load32_wide(record, layout.spatial[1])
        };
        b0 = _mm512_fmadd_ps(q01[2], s1_0, b0);
        b1 = _mm512_fmadd_ps(q01[3], s1_1, b1);
        d0 = _mm512_fmadd_ps(q11[2], s1_0, d0);
        d1 = _mm512_fmadd_ps(q11[3], s1_1, d1);
        let r01 = reduce_pair_wide(b0, b1);
        let r11 = reduce_pair_wide(d0, d1);
        ((r00, r01), (r10, r11))
    }
}

/// Dedicated register-resident 2-row AVX-512F decode attention (`spans.len() == 2`,
/// both spans live and starting together), bitwise identical to [`pair_wide`].
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, `avx512vl`, and `S` must be enabled, `spans` and
/// `parts` must each have length 2 with both spans non-empty and starting at the
/// same position, and all records and 64-element queries must be in bounds.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn pair2_wide_impl<S: Isa, R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    use std::arch::x86_64::*;
    debug_assert_eq!(spans.len(), 2);
    debug_assert_eq!(parts.len(), 2);
    debug_assert!(spans[0].start < spans[0].end && spans[1].start < spans[1].end);
    debug_assert_eq!(spans[0].start, spans[1].start);
    let scale = (64_f32).sqrt().recip();
    let mut max = [[f32::NEG_INFINITY; 2]; 2];
    let mut denominator = [[0.0_f32; 2]; 2];
    let mut logits = [[[0.0_f32; TILE]; 2]; 2];
    for part in parts.iter_mut() {
        part.out[0].fill(0.0);
        part.out[1].fill(0.0);
    }
    let first = &spans[0];
    let (prefix_len, tail_base) = (first.prefix_len, first.tail_base);
    let first_record = first.group * prefix_len;
    let tail_record = |key: usize| tail_base + (key - prefix_len);
    let mut start = first.start;
    let (end0, end1) = (spans[0].end, spans[1].end);
    let end = end0.max(end1);
    // SAFETY: target features are enabled, both spans' queries hold 64 floats,
    // and every key in `start..end` lies within `store` or `tail`.
    unsafe {
        let q00 = load_vec64_wide(spans[0].q0);
        let q01 = load_vec64_wide(spans[0].q1);
        let q10 = load_vec64_wide(spans[1].q0);
        let q11 = load_vec64_wide(spans[1].q1);
        while start < end {
            let len0 = end0.saturating_sub(start).min(TILE);
            let len1 = end1.saturating_sub(start).min(TILE);
            let lens = [len0, len1];
            let len = len0.max(len1);
            let mut block_max = [[f32::NEG_INFINITY; 2]; 2];
            let fast_equal_prefix = len0 == len1 && start + len <= prefix_len;
            if fast_equal_prefix {
                let base = first_record + start;
                for j in 0..len {
                    let ((s00, s01), (s10, s11)) = qk2_pair_wide(store, PREFIX, base + j, &q00, &q01, &q10, &q11);
                    for (r, (s0, s1)) in [(s00, s01), (s10, s11)].into_iter().enumerate() {
                        let (l0, l1) = (s0 * scale, s1 * scale);
                        logits[r][0][j] = l0;
                        block_max[r][0] = block_max[r][0].max(l0);
                        logits[r][1][j] = l1;
                        block_max[r][1] = block_max[r][1].max(l1);
                    }
                }
            } else {
                let both = len0.min(len1);
                for j in 0..both {
                    let key = start + j;
                    let ((s00, s01), (s10, s11)) = if key < prefix_len {
                        qk2_pair_wide(store, PREFIX, first_record + key, &q00, &q01, &q10, &q11)
                    } else {
                        qk2_pair_wide(tail, TAIL, tail_record(key), &q00, &q01, &q10, &q11)
                    };
                    for (r, (s0, s1)) in [(s00, s01), (s10, s11)].into_iter().enumerate() {
                        let (l0, l1) = (s0 * scale, s1 * scale);
                        logits[r][0][j] = l0;
                        block_max[r][0] = block_max[r][0].max(l0);
                        logits[r][1][j] = l1;
                        block_max[r][1] = block_max[r][1].max(l1);
                    }
                }
                for j in both..len {
                    let key = start + j;
                    let r = usize::from(j >= len0);
                    let (qa, qb) = if r == 0 { (&q00, &q01) } else { (&q10, &q11) };
                    let (s0, s1) = if key < prefix_len {
                        qk2_wide(store, PREFIX, first_record + key, qa, qb)
                    } else {
                        qk2_wide(tail, TAIL, tail_record(key), qa, qb)
                    };
                    let (l0, l1) = (s0 * scale, s1 * scale);
                    logits[r][0][j] = l0;
                    block_max[r][0] = block_max[r][0].max(l0);
                    logits[r][1][j] = l1;
                    block_max[r][1] = block_max[r][1].max(l1);
                }
            }

            let mut new_max = [[0.0_f32; 2]; 2];
            let mut rescales = [[1.0_f32; 2]; 2];
            for r in 0..2 {
                if lens[r] == 0 {
                    continue;
                }
                for h in 0..2 {
                    new_max[r][h] = max[r][h].max(block_max[r][h]);
                    let rescale = if max[r][h] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (max[r][h] - new_max[r][h]).exp()
                    };
                    rescales[r][h] = rescale;
                    denominator[r][h] *= rescale;
                }
                let [l0, l1] = &mut logits[r];
                S::exp_shifted(&mut l0[..lens[r]], exp_shift_safe(new_max[r][0]));
                S::exp_shifted(&mut l1[..lens[r]], exp_shift_safe(new_max[r][1]));
            }

            let mut o00 = load_vec64_wide(&parts[0].out[0]);
            let mut o01 = load_vec64_wide(&parts[0].out[1]);
            let mut o10 = load_vec64_wide(&parts[1].out[0]);
            let mut o11 = load_vec64_wide(&parts[1].out[1]);
            let r00 = _mm512_set1_ps(rescales[0][0]);
            let r01 = _mm512_set1_ps(rescales[0][1]);
            let r10 = _mm512_set1_ps(rescales[1][0]);
            let r11 = _mm512_set1_ps(rescales[1][1]);
            for c in 0..4 {
                o00[c] = _mm512_mul_ps(o00[c], r00);
                o01[c] = _mm512_mul_ps(o01[c], r01);
                o10[c] = _mm512_mul_ps(o10[c], r10);
                o11[c] = _mm512_mul_ps(o11[c], r11);
            }

            if fast_equal_prefix {
                let base = first_record + start;
                for j in 0..len {
                    let (p00, p01) = (logits[0][0][j], logits[0][1][j]);
                    let (p10, p11) = (logits[1][0][j], logits[1][1][j]);
                    denominator[0][0] += p00;
                    denominator[0][1] += p01;
                    denominator[1][0] += p10;
                    denominator[1][1] += p11;
                    let v = store.load64_wide(base + j, PREFIX.value);
                    pv2_wide(&mut o00, &mut o01, v, p00, p01);
                    pv2_wide(&mut o10, &mut o11, v, p10, p11);
                }
            } else {
                let both = len0.min(len1);
                for j in 0..both {
                    let (p00, p01) = (logits[0][0][j], logits[0][1][j]);
                    let (p10, p11) = (logits[1][0][j], logits[1][1][j]);
                    denominator[0][0] += p00;
                    denominator[0][1] += p01;
                    denominator[1][0] += p10;
                    denominator[1][1] += p11;
                    let v = load_value_wide(store, tail, first_record, prefix_len, tail_base, start + j);
                    pv2_wide(&mut o00, &mut o01, v, p00, p01);
                    pv2_wide(&mut o10, &mut o11, v, p10, p11);
                }
                for j in both..len {
                    let v = load_value_wide(store, tail, first_record, prefix_len, tail_base, start + j);
                    if j < len0 {
                        let (p0, p1) = (logits[0][0][j], logits[0][1][j]);
                        denominator[0][0] += p0;
                        denominator[0][1] += p1;
                        pv2_wide(&mut o00, &mut o01, v, p0, p1);
                    } else {
                        let (p0, p1) = (logits[1][0][j], logits[1][1][j]);
                        denominator[1][0] += p0;
                        denominator[1][1] += p1;
                        pv2_wide(&mut o10, &mut o11, v, p0, p1);
                    }
                }
            }

            store_vec64_wide(&mut parts[0].out[0], &o00);
            store_vec64_wide(&mut parts[0].out[1], &o01);
            store_vec64_wide(&mut parts[1].out[0], &o10);
            store_vec64_wide(&mut parts[1].out[1], &o11);

            for r in 0..2 {
                if lens[r] > 0 {
                    max[r] = new_max[r];
                }
            }
            start += len;
        }
    }
    for (r, part) in parts.iter_mut().enumerate() {
        part.max = max[r];
        part.denominator = denominator[r];
    }
}

/// AVX-512F + VL multi-row decode attention with exact `exp`.
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, and `avx512vl` must be supported, and all `RowsKernel` invariants must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_rows_wide<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    // SAFETY: target features are enabled and all `RowsKernel` invariants hold.
    unsafe {
        if spans.len() == 2 && spans[0].start < spans[0].end && spans[1].start < spans[1].end {
            pair2_wide_impl::<crate::simd::Avx2, R, T>(store, tail, spans, parts);
        } else {
            pair_rows::<crate::simd::Avx2, R, T, true>(store, tail, spans, parts);
        }
    }
}
/// AVX-512F + VL multi-row decode attention with polynomial `exp`.
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, and `avx512vl` must be supported, and all `RowsKernel` invariants must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_rows_wide_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    // SAFETY: target features are enabled and all `RowsKernel` invariants hold.
    unsafe {
        if spans.len() == 2 && spans[0].start < spans[0].end && spans[1].start < spans[1].end {
            pair2_wide_impl::<crate::simd::Avx2Fast, R, T>(store, tail, spans, parts);
        } else {
            pair_rows::<crate::simd::Avx2Fast, R, T, true>(store, tail, spans, parts);
        }
    }
}
/// NEON multi-row decode attention.
///
/// # Safety
/// All `RowsKernel` invariants must hold.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_rows_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    // SAFETY: NEON is baseline on `aarch64` and `RowsKernel` invariants hold.
    unsafe { pair_rows::<crate::simd::Neon, R, T, false>(store, tail, spans, parts) }
}
/// NEON multi-row decode attention (`Neon` always uses polynomial `exp`).
///
/// # Safety
/// All `RowsKernel` invariants must hold.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_rows_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    // SAFETY: forwarded to `pair_rows_native`.
    unsafe { pair_rows_native(store, tail, spans, parts) }
}

/// Native 8-lane tree-tail continuation attention with exact `exp`.
///
/// # Safety
/// `avx2` and `fma` must be supported, and `tree` must fit `store` and `tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_tree_tail_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { pair_tree_tail::<crate::simd::Avx2, R, T>(store, tail, tree, part) }
}

/// Native 8-lane tree-tail continuation attention with polynomial `exp`.
///
/// # Safety
/// `avx2` and `fma` must be supported, and `tree` must fit `store` and `tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_tree_tail_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { pair_tree_tail::<crate::simd::Avx2Fast, R, T>(store, tail, tree, part) }
}

/// AVX-512F + VL tree-tail continuation attention with exact `exp`.
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, and `avx512vl` must be supported, and `tree` must fit `store` and `tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_tree_tail_wide<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    let base = tree.base;
    let anc = tree.ancestors;
    // SAFETY: target features are enabled and `tree`'s mapped positions fit `store` and `tail`.
    unsafe {
        pair_wide_mapped::<crate::simd::Avx2, R, T, true>(store, tail, &tree.span, part, base, |l| {
            if l < base { l } else { base + anc[l - base] as usize }
        });
    }
}

/// AVX-512F + VL tree-tail continuation attention with polynomial `exp`.
///
/// # Safety
/// `avx2`, `fma`, `avx512f`, and `avx512vl` must be supported, and `tree` must fit `store` and `tail`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_tree_tail_wide_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    let base = tree.base;
    let anc = tree.ancestors;
    // SAFETY: target features are enabled and `tree`'s mapped positions fit `store` and `tail`.
    unsafe {
        pair_wide_mapped::<crate::simd::Avx2Fast, R, T, true>(store, tail, &tree.span, part, base, |l| {
            if l < base { l } else { base + anc[l - base] as usize }
        });
    }
}

/// NEON tree-tail continuation attention.
///
/// # Safety
/// `tree` must fit `store` and `tail` with two 64-element queries.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_tree_tail_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    // SAFETY: NEON is baseline on `aarch64` and `tree` fits `store` and `tail`.
    unsafe { pair_tree_tail::<crate::simd::Neon, R, T>(store, tail, tree, part) }
}

/// NEON tree-tail continuation attention (`Neon` always uses polynomial `exp`).
///
/// # Safety
/// `tree` must fit `store` and `tail` with two 64-element queries.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_tree_tail_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    // SAFETY: forwarded to `pair_tree_tail_native`.
    unsafe { pair_tree_tail_native(store, tail, tree, part) }
}

/// Dispatches tree-attention tail continuation over `tree` to the host's
/// native 8-lane or 16-lane (`wide`) vector kernel.
///
/// # Safety
/// The native vector ISA (and AVX-512F + AVX-512VL when `wide` is `true`) must
/// be available, and `tree` must reference valid prefix and tail records with
/// two 64-element queries.
#[inline(always)]
pub(super) unsafe fn pair_tree_tail_entry<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
    fast_exp: bool,
    wide: bool,
) {
    // SAFETY: `pair_tree_tail_entry`'s caller verified the vector ISA and `tree` bounds.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if wide {
            return if fast_exp {
                pair_tree_tail_wide_fast(store, tail, tree, part)
            } else {
                pair_tree_tail_wide(store, tail, tree, part)
            };
        }
        #[cfg(not(target_arch = "x86_64"))]
        debug_assert!(!wide, "the AVX-512 tree tail kernel is x86-only");
        if fast_exp {
            pair_tree_tail_native_fast(store, tail, tree, part)
        } else {
            pair_tree_tail_native(store, tail, tree, part)
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod portable_oracle {
    use super::*;
    use crate::simd::Portable;

    fn bits(p: &Partial) -> Vec<u32> {
        p.out
            .iter()
            .flatten()
            .chain(&p.max)
            .chain(&p.denominator)
            .map(|x| x.to_bits())
            .collect()
    }

    #[test]
    fn fast_exp_q8_kernels_match_portable_bitwise() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        const P: usize = 300;
        const G: usize = 9;
        let codes: Vec<i8> = (0..P * 160).map(|i| ((i * 37 + 11) % 255) as u8 as i8).collect();
        let scales: Vec<u16> = (0..P * 5).map(|i| 0x3C00 + (i % 7) as u16 * 0x10).collect();
        let tcodes: Vec<i8> = (0..G * 128).map(|i| ((i * 53 + 5) % 251) as u8 as i8).collect();
        let tscales: Vec<u16> = (0..G * 4).map(|i| 0x3C00 + (i % 5) as u16 * 0x10).collect();
        let store = Q8Rec::<160> {
            codes: &codes,
            scales: &scales,
        };
        let tail = Q8Rec::<128> {
            codes: &tcodes,
            scales: &tscales,
        };
        let q: Vec<f32> = (0..128).map(|i| ((i * 7 + 3) % 61) as f32 / 21.0 - 1.4).collect();
        let (q0, q1) = (&q[..64], &q[64..]);
        let span = move |start: usize, end: usize| Span {
            prefix_len: P,
            group: 0,
            tail_base: 0,
            start,
            end,
            q0,
            q1,
        };
        let wide = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512vl");
        for (start, end) in [(0, 1), (0, 127), (0, P), (128, P + G), (0, P + G), (256, P + 5)] {
            let s = span(start, end);
            let (mut want, mut got) = (Partial::EMPTY, Partial::EMPTY);
            // SAFETY: Portable needs no features, AVX2 and FMA were detected, and the span lies inside both stores.
            unsafe {
                pair::<Portable, _, _>(&store, &tail, &s, &mut want);
                pair_native_fast(&store, &tail, &s, &mut got);
            }
            assert_eq!(bits(&got), bits(&want), "avx2 fast {start}..{end}");
            if wide {
                let mut w = Partial::EMPTY;
                // SAFETY: AVX-512F and VL were detected.
                unsafe { pair_wide_fast(&store, &tail, &s, &mut w) };
                assert_eq!(bits(&w), bits(&want), "wide fast {start}..{end}");
            }
        }
        let mut ancestors = [0_u8; MAX_ROWS];
        ancestors[..3].copy_from_slice(&[0, 2, 5]);
        let tree = TreeTailSpan {
            span: span(256, P + 6),
            base: P + 3,
            ancestors,
        };
        let (mut want, mut got) = (Partial::EMPTY, Partial::EMPTY);
        // SAFETY: as above; the mapped keys stay below tail record G.
        unsafe {
            pair_tree_tail::<Portable, _, _>(&store, &tail, &tree, &mut want);
            pair_tree_tail_native_fast(&store, &tail, &tree, &mut got);
        }
        assert_eq!(bits(&got), bits(&want), "avx2 fast tree tail");
        if wide {
            let mut w = Partial::EMPTY;
            // SAFETY: AVX-512F and VL were detected.
            unsafe { pair_tree_tail_wide_fast(&store, &tail, &tree, &mut w) };
            assert_eq!(bits(&w), bits(&want), "wide fast tree tail");
        }
    }
}

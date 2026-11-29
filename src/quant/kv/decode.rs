//! Decode attention over the split cache: record stores, the per-group
//! kernels and their `#[target_feature]` entries.
use super::{
    MAX_ROWS, SPATIAL, TEMPORAL, TILE, VALUE,
    codec::{bf16_f32, nibble},
};
/// A decode kernel over one prefix/tail store pair (see `SplitPrefix::dispatch`).
pub(super) trait PairKernel {
    /// Runs the kernel on the prefix and tail records.
    ///
    /// # Safety
    /// The native vector ISA must be available, and all spans must fit the
    /// stores and contain two 64-element queries. There must be one to
    /// `MAX_ROWS` spans and the same number of parts. Spans must share their
    /// group, prefix length and tail base; nonempty spans must start together.
    unsafe fn run<R: RecordStore, T: RecordStore>(&mut self, store: &R, tail: &T);
}

/// [`pair_rows`] over several query rows of one (group, chunk).
pub(super) struct RowsKernel<'a, 'b> {
    pub(super) spans: &'a [Span<'b>],
    pub(super) parts: &'a mut [Partial],
    pub(super) fast_exp: bool,
    /// Run the AVX-512 entries (x86 only; see `kernels::wide_rows`), whose
    /// row kernels (`wide`) keep every element's operations.
    pub(super) wide: bool,
}
impl PairKernel for RowsKernel<'_, '_> {
    #[inline(always)]
    unsafe fn run<R: RecordStore, T: RecordStore>(&mut self, store: &R, tail: &T) {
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
    pub(super) trees: &'a [TreeTailSpan<'b>],
    pub(super) parts: &'a mut [Partial],
    pub(super) fast_exp: bool,
    pub(super) wide: bool,
}
impl PairKernel for TreeTailKernel<'_, '_> {
    #[inline(always)]
    unsafe fn run<R: RecordStore, T: RecordStore>(&mut self, store: &R, tail: &T) {
        for (tree, part) in self.trees.iter().zip(self.parts.iter_mut()) {
            unsafe {
                pair_tree_tail_entry(store, tail, tree, part, self.fast_exp, self.wide);
            }
        }
    }
}

/// Unnormalized online-softmax state of both heads of one group over a span.
#[derive(Clone, Copy)]
pub(super) struct Partial {
    pub(super) out: [[f32; 64]; 2],
    pub(super) max: [f32; 2],
    pub(super) denominator: [f32; 2],
}
impl Partial {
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
    pub(super) prefix_len: usize,
    pub(super) group: usize,
    /// First tail record of the group.
    pub(super) tail_base: usize,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) q0: &'a [f32],
    pub(super) q1: &'a [f32],
}

/// Offsets of the key halves and the value inside a record.
#[derive(Clone, Copy)]
struct Layout {
    pub(super) temporal: usize,
    pub(super) spatial: [usize; 2],
    pub(super) value: usize,
}
/// Prefix records: shared temporal half, one spatial half per head, value.
const PREFIX: Layout = Layout {
    temporal: TEMPORAL,
    spatial: SPATIAL,
    value: VALUE,
};
/// Tail records: one key for both heads (its halves at 0 and 32), value.
const TAIL: Layout = Layout {
    temporal: 0,
    spatial: [32, 32],
    value: 64,
};

use crate::simd::Simd as Isa;

/// Eight decoded FP32 values of one `W`-element record, at an offset that is
/// a multiple of 8, as a vector of instruction set `S`.
pub(super) trait RecordStore {
    /// Loads eight decoded values from `record` at `offset`.
    ///
    /// # Safety
    /// The calling function must enable the features required by `S`. The
    /// record and eight values at the 8-aligned offset must fit the store.
    unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V;
    /// The four [`RecordStore::load8`] vectors of the 32-value block at
    /// `offset`, a multiple of 32 (quantized stores load its scale once).
    ///
    /// # Safety
    /// As [`RecordStore::load8`], for the whole block.
    #[inline(always)]
    unsafe fn load32<S: Isa>(&self, record: usize, offset: usize) -> [S::V; 4] {
        unsafe {
            [
                self.load8::<S>(record, offset),
                self.load8::<S>(record, offset + 8),
                self.load8::<S>(record, offset + 16),
                self.load8::<S>(record, offset + 24),
            ]
        }
    }
    /// The two 16-lane AVX-512F vectors of the 32-value block at `offset`,
    /// a multiple of 32 (quantized stores load its scale once and decode 16
    /// codes per vector).
    ///
    /// # Safety
    /// `avx512f` must be enabled, and the whole 32-value block must fit the store.
    #[cfg(target_arch = "x86_64")]
    unsafe fn load32_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 2];
}
/// FP32 records of `W` elements.
pub(super) struct F32Rec<'a, const W: usize>(pub(super) &'a [f32]);
/// 8-bit records of `W` elements.
pub(super) struct Q8Rec<'a, const W: usize> {
    pub(super) codes: &'a [i8],
    /// One BF16 scale per 32 elements.
    pub(super) scales: &'a [u16],
}
impl<const W: usize> RecordStore for F32Rec<'_, W> {
    #[inline(always)]
    unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V {
        debug_assert!((record + 1) * W <= self.0.len());
        unsafe { S::load(self.0.as_ptr().add(record * W + offset)) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load32_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        debug_assert!((record + 1) * W <= self.0.len());
        unsafe {
            let p = self.0.as_ptr().add(record * W + offset);
            [_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16))]
        }
    }
}

/// 16-bit records of `W` elements.
pub(super) struct Q16Rec<'a, const W: usize> {
    pub(super) codes: &'a [i16],
    /// One BF16 scale per 32 elements.
    pub(super) scales: &'a [u16],
}

// Q8 and Q16 share a scale per 32 codes and differ only in the SIMD load.
macro_rules! scaled_records {
    ($record:ident, $load:ident, $code_ty:ty) => {
        impl<const W: usize> RecordStore for $record<'_, W> {
            #[inline(always)]
            unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V {
                let at = record * W + offset;
                debug_assert!((record + 1) * W <= self.codes.len());
                // SAFETY: the record and offset cover the codes and their scale.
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
                // SAFETY: the block and its scale lie in the store (the contract).
                unsafe {
                    let scale = S::splat(bf16_f32(*self.scales.get_unchecked(at / 32)));
                    let codes = self.codes.as_ptr().add(at);
                    // Keep vector operations in line with the caller's ISA.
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
                unsafe {
                    let scale = _mm512_set1_ps(bf16_f32(*self.scales.get_unchecked(at / 32)));
                    let codes = self.codes.as_ptr().add(at);
                    [
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes), scale),
                        _mm512_mul_ps(<$code_ty as QCode>::load16_avx512(codes.add(16)), scale),
                    ]
                }
            }
        }
    };
}

scaled_records!(Q8Rec, load_i8, i8);
scaled_records!(Q16Rec, load_i16, i16);

/// 4-bit records of `W` elements.
pub(super) struct Q4Rec<'a, const W: usize> {
    /// Two 4-bit codes per byte, element `2i` in the low nibble.
    pub(super) codes: &'a [u8],
    /// One BF16 scale per 32 elements.
    pub(super) scales: &'a [u16],
}
impl<const W: usize> RecordStore for Q4Rec<'_, W> {
    /// Unpacks the eight nibbles into `i8` codes and decodes them like
    /// [`Q8Rec`], so every instruction set is correct without new vector
    /// code (a vector nibble unpack would be faster).
    #[inline(always)]
    unsafe fn load8<S: Isa>(&self, record: usize, offset: usize) -> S::V {
        let at = record * W + offset;
        debug_assert!(at.is_multiple_of(8) && (record + 1) * W <= 2 * self.codes.len());
        // SAFETY: callers pass a stored record and an offset below `W` that is
        // a multiple of 8 (the trait's contract), so the four code bytes at
        // `at / 2` and the scale at `at / 32` are in bounds; the bytes are read
        // unaligned, the eight codes come from a local array, and the caller
        // runs with `S`'s instruction set enabled.
        unsafe {
            let bytes = self.codes.as_ptr().add(at / 2).cast::<[u8; 4]>().read_unaligned();
            let codes: [i8; 8] = std::array::from_fn(|i| nibble(bytes[i / 2], i % 2));
            // fl(code * scale), exactly the scalar dequantization.
            S::mul(
                S::load_i8(codes.as_ptr()),
                S::splat(bf16_f32(*self.scales.get_unchecked(at / 32))),
            )
        }
    }
    #[inline(always)]
    unsafe fn load32<S: Isa>(&self, record: usize, offset: usize) -> [S::V; 4] {
        let at = record * W + offset;
        debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= 2 * self.codes.len());
        // SAFETY: the block's 16 code bytes and its scale lie in the store
        // (the contract); the codes are unpacked into a local array.
        unsafe {
            let bytes = self.codes.as_ptr().add(at / 2).cast::<[u8; 16]>().read_unaligned();
            let mut codes = [0_i8; 32];
            for (i, code) in codes.iter_mut().enumerate() {
                *code = nibble(bytes[i / 2], i % 2);
            }
            let scale = S::splat(bf16_f32(*self.scales.get_unchecked(at / 32)));
            let codes = codes.as_ptr();
            [
                S::mul(S::load_i8(codes), scale),
                S::mul(S::load_i8(codes.add(8)), scale),
                S::mul(S::load_i8(codes.add(16)), scale),
                S::mul(S::load_i8(codes.add(24)), scale),
            ]
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load32_wide(&self, record: usize, offset: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        let at = record * W + offset;
        debug_assert!(at.is_multiple_of(32) && (record + 1) * W <= 2 * self.codes.len());
        unsafe {
            // Unpack 16 packed bytes into two 16-byte vectors of `code << 4`,
            // widen to i32, arithmetic right-shift by 4 to restore exact signed
            // 4-bit values in -8..=7, then convert and scale (bitwise identical
            // to scalar `nibble(byte, hi) as f32 * scale`, even for subnormals).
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
}

/// `dot64(q, key)` for both heads of a record: the shared temporal half feeds
/// both accumulator sets first (dot64's i = 0 pass), then each spatial half
/// (its i = 32 pass). Per head this is dot64's exact FMA sequence and
/// reduction tree (`(a0+a1)+(a2+a3)`, then `Simd::sum`), which is also
/// `simd::dot` over 64 elements (the tail layout's single key).
#[inline(always)]
unsafe fn qk2<S: Isa, R: RecordStore>(store: &R, layout: Layout, record: usize, q0: &[f32], q1: &[f32]) -> (f32, f32) {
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
#[inline(always)]
unsafe fn pv2<S: Isa>(v: [S::V; 8], p0: f32, p1: f32, o0: &mut [f32; 64], o1: &mut [f32; 64]) {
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

#[inline(always)]
unsafe fn record_value<S: Isa, R: RecordStore>(store: &R, layout: Layout, record: usize) -> [S::V; 8] {
    unsafe {
        let [v0, v1, v2, v3] = store.load32::<S>(record, layout.value);
        let [v4, v5, v6, v7] = store.load32::<S>(record, layout.value + 32);
        [v0, v1, v2, v3, v4, v5, v6, v7]
    }
}

/// Both heads of one KV group over positions `[start, end)` (tile aligned),
/// prefix positions from `store` and generated ones from `tail`.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // key index j addresses both heads' logits and the record
unsafe fn pair<S: Isa, R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    let scale = (64_f32).sqrt().recip();
    let [o0, o1] = &mut part.out;
    o0.fill(0.0);
    o1.fill(0.0);
    let mut max = [f32::NEG_INFINITY; 2];
    let mut denominator = [0.0_f32; 2];
    let mut logits = [[0.0_f32; TILE]; 2];
    let first_record = span.group * span.prefix_len;
    let tail_record = |key: usize| span.tail_base + (key - span.prefix_len);
    let mut start = span.start;
    // SAFETY: records and tail offsets are within the shape-checked stores.
    unsafe {
        while start < span.end {
            let len = (span.end - start).min(TILE);
            let mut block_max = [f32::NEG_INFINITY; 2];
            for j in 0..len {
                let key = start + j;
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
            S::exp_shifted(&mut logits[0][..len], new_max[0]);
            S::exp_shifted(&mut logits[1][..len], new_max[1]);
            for j in 0..len {
                let key = start + j;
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

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn reduce_pair_wide(x: std::arch::x86_64::__m512, y: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let x_lo = _mm512_castps512_ps256(x);
        let x_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(x)));
        let y_lo = _mm512_castps512_ps256(y);
        let y_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(y)));
        crate::simd::Avx2::sum(_mm256_add_ps(_mm256_add_ps(x_lo, x_hi), _mm256_add_ps(y_lo, y_hi)))
    }
}

/// 16-lane AVX-512F `qk2`: holds both 64-wide queries in 8 ZMM registers,
/// decodes 32 codes in two 16-lane ops, and keeps `qk2`'s exact FMA sequence
/// and `(a0+a1)+(a2+a3)` + `Avx2::sum` reduction tree (bitwise identical).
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
    unsafe {
        let zero = _mm512_setzero_ps();
        let [t0, t1] = store.load32_wide(record, layout.temporal);
        let mut a0 = _mm512_fmadd_ps(q0[0], t0, zero);
        let mut a1 = _mm512_fmadd_ps(q0[1], t1, zero);
        let mut b0 = _mm512_fmadd_ps(q1[0], t0, zero);
        let mut b1 = _mm512_fmadd_ps(q1[1], t1, zero);
        let [s0_0, s0_1] = store.load32_wide(record, layout.spatial[0]);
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

/// 16-lane AVX-512F [`pair`]: keeps both queries (`8` ZMMs) and both outputs
/// (`8` ZMMs) in registers across the whole scan, decodes 16 codes per op,
/// and splits prefix-only tiles from boundary/tail tiles. Bitwise identical
/// to [`pair`] for `Avx2` / `Avx2Fast`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn pair_wide_impl<S: Isa, R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    span: &Span<'_>,
    part: &mut Partial,
) {
    use std::arch::x86_64::*;
    let scale = (64_f32).sqrt().recip();
    let mut max = [f32::NEG_INFINITY; 2];
    let mut denominator = [0.0_f32; 2];
    let mut logits = [[0.0_f32; TILE]; 2];
    let first_record = span.group * span.prefix_len;
    let tail_record = |key: usize| span.tail_base + (key - span.prefix_len);
    let mut start = span.start;
    unsafe {
        let q0 = [
            _mm512_loadu_ps(span.q0.as_ptr()),
            _mm512_loadu_ps(span.q0.as_ptr().add(16)),
            _mm512_loadu_ps(span.q0.as_ptr().add(32)),
            _mm512_loadu_ps(span.q0.as_ptr().add(48)),
        ];
        let q1 = [
            _mm512_loadu_ps(span.q1.as_ptr()),
            _mm512_loadu_ps(span.q1.as_ptr().add(16)),
            _mm512_loadu_ps(span.q1.as_ptr().add(32)),
            _mm512_loadu_ps(span.q1.as_ptr().add(48)),
        ];
        let mut o0 = [_mm512_setzero_ps(); 4];
        let mut o1 = [_mm512_setzero_ps(); 4];
        while start < span.end {
            let len = (span.end - start).min(TILE);
            let mut block_max = [f32::NEG_INFINITY; 2];
            let pure_prefix = start + len <= span.prefix_len;
            if pure_prefix {
                let base = first_record + start;
                for j in 0..len {
                    let (s0, s1) = qk2_wide(store, PREFIX, base + j, &q0, &q1);
                    let l0 = s0 * scale;
                    let l1 = s1 * scale;
                    logits[0][j] = l0;
                    block_max[0] = block_max[0].max(l0);
                    logits[1][j] = l1;
                    block_max[1] = block_max[1].max(l1);
                }
            } else {
                for j in 0..len {
                    let key = start + j;
                    let (s0, s1) = if key < span.prefix_len {
                        qk2_wide(store, PREFIX, first_record + key, &q0, &q1)
                    } else {
                        qk2_wide(tail, TAIL, tail_record(key), &q0, &q1)
                    };
                    let l0 = s0 * scale;
                    let l1 = s1 * scale;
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
            S::exp_shifted(&mut logits[0][..len], new_max[0]);
            S::exp_shifted(&mut logits[1][..len], new_max[1]);
            if pure_prefix {
                let base = first_record + start;
                for j in 0..len {
                    let p0 = logits[0][j];
                    denominator[0] += p0;
                    let p1 = logits[1][j];
                    denominator[1] += p1;
                    let [v0, v1] = store.load32_wide(base + j, PREFIX.value);
                    let [v2, v3] = store.load32_wide(base + j, PREFIX.value + 32);
                    let f0 = _mm512_set1_ps(p0);
                    let f1 = _mm512_set1_ps(p1);
                    o0[0] = _mm512_fmadd_ps(f0, v0, o0[0]);
                    o0[1] = _mm512_fmadd_ps(f0, v1, o0[1]);
                    o0[2] = _mm512_fmadd_ps(f0, v2, o0[2]);
                    o0[3] = _mm512_fmadd_ps(f0, v3, o0[3]);
                    o1[0] = _mm512_fmadd_ps(f1, v0, o1[0]);
                    o1[1] = _mm512_fmadd_ps(f1, v1, o1[1]);
                    o1[2] = _mm512_fmadd_ps(f1, v2, o1[2]);
                    o1[3] = _mm512_fmadd_ps(f1, v3, o1[3]);
                }
            } else {
                for j in 0..len {
                    let key = start + j;
                    let p0 = logits[0][j];
                    denominator[0] += p0;
                    let p1 = logits[1][j];
                    denominator[1] += p1;
                    let ([v0, v1], [v2, v3]) = if key < span.prefix_len {
                        let rec = first_record + key;
                        (
                            store.load32_wide(rec, PREFIX.value),
                            store.load32_wide(rec, PREFIX.value + 32),
                        )
                    } else {
                        let rec = tail_record(key);
                        (
                            tail.load32_wide(rec, TAIL.value),
                            tail.load32_wide(rec, TAIL.value + 32),
                        )
                    };
                    let f0 = _mm512_set1_ps(p0);
                    let f1 = _mm512_set1_ps(p1);
                    o0[0] = _mm512_fmadd_ps(f0, v0, o0[0]);
                    o0[1] = _mm512_fmadd_ps(f0, v1, o0[1]);
                    o0[2] = _mm512_fmadd_ps(f0, v2, o0[2]);
                    o0[3] = _mm512_fmadd_ps(f0, v3, o0[3]);
                    o1[0] = _mm512_fmadd_ps(f1, v0, o1[0]);
                    o1[1] = _mm512_fmadd_ps(f1, v1, o1[1]);
                    o1[2] = _mm512_fmadd_ps(f1, v2, o1[2]);
                    o1[3] = _mm512_fmadd_ps(f1, v3, o1[3]);
                }
            }
            max = new_max;
            start += len;
        }
        for c in 0..4 {
            _mm512_storeu_ps(part.out[0].as_mut_ptr().add(16 * c), o0[c]);
            _mm512_storeu_ps(part.out[1].as_mut_ptr().add(16 * c), o1[c]);
        }
    }
    part.max = max;
    part.denominator = denominator;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_wide<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    unsafe { pair_wide_impl::<crate::simd::Avx2, R, T>(store, tail, span, part) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_wide_fast<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    unsafe { pair_wide_impl::<crate::simd::Avx2Fast, R, T>(store, tail, span, part) }
}

/// Per-ISA entry for [`pair`] (the target features enclose the whole loop).
/// Each entry holds one instantiation: a runtime choice inside one
/// `#[target_feature]` function made the exact kernel ~50% slower.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_native<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    unsafe { pair::<crate::simd::Avx2, R, T>(store, tail, span, part) }
}
/// [`pair_native`] with the portable polynomial exp.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_native_fast<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    unsafe { pair::<crate::simd::Avx2Fast, R, T>(store, tail, span, part) }
}
#[cfg(target_arch = "aarch64")]
unsafe fn pair_native<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    unsafe { pair::<crate::simd::Neon, R, T>(store, tail, span, part) }
}
/// NEON's exp is already the polynomial one.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_native_fast<R: RecordStore, T: RecordStore>(store: &R, tail: &T, span: &Span<'_>, part: &mut Partial) {
    unsafe { pair_native(store, tail, span, part) }
}
/// [`pair_native`], [`pair_native_fast`], or their AVX-512 wide entries.
///
/// # Safety
///
/// The CPU must have the native vector instruction set (and AVX-512F+VL when
/// `wide` is set), and `span` must fit `store` and `tail`.
#[inline(always)]
pub(super) unsafe fn pair_entry<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    span: &Span<'_>,
    part: &mut Partial,
    fast_exp: bool,
    wide: bool,
) {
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

/// Where [`decode_key`] puts key `j` of a sub-tile: the offset of its first
/// eight-value chunk and the distance between chunks. The 8-lane kernels
/// read `KEY_ROW` contiguous values per key; the AVX-512 ones (`WIDE`) read
/// the paired layout (`wide::paired`).
#[inline(always)]
fn key_slot<const WIDE: bool>(j: usize) -> (usize, usize) {
    #[cfg(target_arch = "x86_64")]
    if WIDE {
        return (super::wide::paired(j, 0), 16);
    }
    (j * KEY_ROW, 8)
}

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
    use std::arch::x86_64::*;
    unsafe {
        let [a0, a1] = store.load32_wide(rec0, offset);
        let [b0, b1] = store.load32_wide(rec1, offset);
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

/// Decodes a pair of consecutive prefix records (`rec0`, `rec1`) with 16-lane
/// AVX-512F loads and packs them directly into the paired layout at `dst`
/// (`wide::paired(2 * p, 0)`): four 512-bit interleaved stores per 32-value block.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn decode_key_pair_wide<R: RecordStore>(store: &R, layout: Layout, rec0: usize, rec1: usize, dst: *mut f32) {
    use std::arch::x86_64::*;
    unsafe {
        store_paired_block_wide(store, rec0, rec1, layout.temporal, dst, 0);
        store_paired_block_wide(store, rec0, rec1, layout.spatial[0], dst, 4);
        if layout.spatial[1] == layout.spatial[0] {
            for c in 0..4 {
                _mm512_storeu_ps(dst.add(16 * (8 + c)), _mm512_loadu_ps(dst.add(16 * (4 + c))));
            }
        } else {
            store_paired_block_wide(store, rec0, rec1, layout.spatial[1], dst, 8);
        }
    }
}

/// One record's decoded key halves into `dst`: chunk `c` of its `KEY_ROW`
/// values at `dst + c * stride`.
#[inline(always)]
unsafe fn decode_key<S: Isa, R: RecordStore>(store: &R, layout: Layout, record: usize, dst: *mut f32, stride: usize) {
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

/// [`qk2`] on a decoded key (`decode_key`): the same FMA sequence and
/// reduction per head.
#[inline(always)]
unsafe fn qk2_decoded<S: Isa>(key: *const f32, q0: &[f32], q1: &[f32]) -> (f32, f32) {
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

/// One head's `pv2` updates over decoded values (`[keys][64]`) with the
/// output held in registers, and the denominator in the same key order.
#[inline(always)]
unsafe fn pv_decoded<S: Isa>(values: *const f32, probabilities: &[f32], denominator: &mut f32, out: &mut [f32; 64]) {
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

/// One row's logits of both heads over keys `sub..hi` of the tile, from the
/// sub-tile's decoded keys (`keys`, starting at key `sub`): scaled into
/// `logits` and folded into `block_max`.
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
    // SAFETY: the sub-tile buffer holds `SUB` keys and `hi - sub <= SUB`.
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

/// One row's PV updates of both heads over the sub-tile's decoded values
/// with its probabilities `p` (one per key and head).
#[inline(always)]
unsafe fn pv_row<S: Isa, const WIDE: bool>(
    values: *const f32,
    p: [&[f32]; 2],
    denominator: &mut [f32; 2],
    out: &mut [[f32; 64]; 2],
) {
    // SAFETY: the sub-tile buffer holds a value row per probability.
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

/// [`pair`] for several query rows of one group over spans that start at the
/// same position and end at their own lengths (empty spans are skipped). Each
/// row performs exactly [`pair`]'s operation sequence (per element: the same
/// FMA chains in key order, reductions, softmax and denominators). The rows
/// share the record decoding: each 32-key sub-tile's keys and values are
/// decoded once into a small buffer, and each row then runs over it with its
/// outputs in registers. `WIDE` (x86) runs the rows through the AVX-512
/// kernels of `wide`, which keep every element's operations.
#[inline(always)]
#[allow(clippy::needless_range_loop)] // key index j addresses every row's logits and the record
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
    // Keys (`SUB * KEY_ROW` = 12 KB) and values (`SUB * 64` = 8 KB) have
    // disjoint lifetimes within each tile, so one 12 KB L1D buffer serves both.
    let mut sub_buf = [0.0_f32; SUB * KEY_ROW];
    let scale = (64_f32).sqrt().recip();
    // SAFETY: records and tail offsets are within the shape-checked stores.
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
                S::exp_shifted(&mut l0[..lens[r]], new_max[r][0]);
                S::exp_shifted(&mut l1[..lens[r]], new_max[r][1]);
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
                            let [v0, v1] = store.load32_wide(base + j, PREFIX.value);
                            let [v2, v3] = store.load32_wide(base + j, PREFIX.value + 32);
                            let dst = values.as_mut_ptr().add(j * 64);
                            _mm512_storeu_ps(dst, v0);
                            _mm512_storeu_ps(dst.add(16), v1);
                            _mm512_storeu_ps(dst.add(32), v2);
                            _mm512_storeu_ps(dst.add(48), v3);
                        }
                    } else {
                        for j in 0..width {
                            let key = start + sub + j;
                            let ([v0, v1], [v2, v3]) = if key < prefix_len {
                                let rec = first_record + key;
                                (
                                    store.load32_wide(rec, PREFIX.value),
                                    store.load32_wide(rec, PREFIX.value + 32),
                                )
                            } else {
                                let rec = tail_record(key);
                                (
                                    tail.load32_wide(rec, TAIL.value),
                                    tail.load32_wide(rec, TAIL.value + 32),
                                )
                            };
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_rows_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    unsafe { pair_rows::<crate::simd::Avx2, R, T, false>(store, tail, spans, parts) }
}
/// [`pair_rows_native`] with the portable polynomial exp.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_rows_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    unsafe { pair_rows::<crate::simd::Avx2Fast, R, T, false>(store, tail, spans, parts) }
}
/// 16-lane AVX-512F `qk2` for two rows simultaneously against one record:
/// decodes the temporal and spatial blocks once directly into ZMM registers
/// and keeps `qk2`'s exact FMA sequence and reduction tree for both rows.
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
    unsafe {
        let zero = _mm512_setzero_ps();
        let [t0, t1] = store.load32_wide(record, layout.temporal);
        let mut a0 = _mm512_fmadd_ps(q00[0], t0, zero);
        let mut a1 = _mm512_fmadd_ps(q00[1], t1, zero);
        let mut b0 = _mm512_fmadd_ps(q01[0], t0, zero);
        let mut b1 = _mm512_fmadd_ps(q01[1], t1, zero);
        let mut c0 = _mm512_fmadd_ps(q10[0], t0, zero);
        let mut c1 = _mm512_fmadd_ps(q10[1], t1, zero);
        let mut d0 = _mm512_fmadd_ps(q11[0], t0, zero);
        let mut d1 = _mm512_fmadd_ps(q11[1], t1, zero);

        let [s0_0, s0_1] = store.load32_wide(record, layout.spatial[0]);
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
/// both spans live and starting together): decodes every key and value once
/// directly into ZMM registers without the 20 KB sub-tile scratch buffers,
/// keeping all 16 query ZMMs live across each 128-key QK pass and all 16 output
/// ZMMs live across each 128-key PV pass. Bitwise identical to [`pair_wide`].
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
    unsafe {
        let q00 = [
            _mm512_loadu_ps(spans[0].q0.as_ptr()),
            _mm512_loadu_ps(spans[0].q0.as_ptr().add(16)),
            _mm512_loadu_ps(spans[0].q0.as_ptr().add(32)),
            _mm512_loadu_ps(spans[0].q0.as_ptr().add(48)),
        ];
        let q01 = [
            _mm512_loadu_ps(spans[0].q1.as_ptr()),
            _mm512_loadu_ps(spans[0].q1.as_ptr().add(16)),
            _mm512_loadu_ps(spans[0].q1.as_ptr().add(32)),
            _mm512_loadu_ps(spans[0].q1.as_ptr().add(48)),
        ];
        let q10 = [
            _mm512_loadu_ps(spans[1].q0.as_ptr()),
            _mm512_loadu_ps(spans[1].q0.as_ptr().add(16)),
            _mm512_loadu_ps(spans[1].q0.as_ptr().add(32)),
            _mm512_loadu_ps(spans[1].q0.as_ptr().add(48)),
        ];
        let q11 = [
            _mm512_loadu_ps(spans[1].q1.as_ptr()),
            _mm512_loadu_ps(spans[1].q1.as_ptr().add(16)),
            _mm512_loadu_ps(spans[1].q1.as_ptr().add(32)),
            _mm512_loadu_ps(spans[1].q1.as_ptr().add(48)),
        ];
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
                    let l00 = s00 * scale;
                    let l01 = s01 * scale;
                    let l10 = s10 * scale;
                    let l11 = s11 * scale;
                    logits[0][0][j] = l00;
                    block_max[0][0] = block_max[0][0].max(l00);
                    logits[0][1][j] = l01;
                    block_max[0][1] = block_max[0][1].max(l01);
                    logits[1][0][j] = l10;
                    block_max[1][0] = block_max[1][0].max(l10);
                    logits[1][1][j] = l11;
                    block_max[1][1] = block_max[1][1].max(l11);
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
                    let l00 = s00 * scale;
                    let l01 = s01 * scale;
                    let l10 = s10 * scale;
                    let l11 = s11 * scale;
                    logits[0][0][j] = l00;
                    block_max[0][0] = block_max[0][0].max(l00);
                    logits[0][1][j] = l01;
                    block_max[0][1] = block_max[0][1].max(l01);
                    logits[1][0][j] = l10;
                    block_max[1][0] = block_max[1][0].max(l10);
                    logits[1][1][j] = l11;
                    block_max[1][1] = block_max[1][1].max(l11);
                }
                for j in both..len {
                    let key = start + j;
                    if j < len0 {
                        let (s0, s1) = if key < prefix_len {
                            qk2_wide(store, PREFIX, first_record + key, &q00, &q01)
                        } else {
                            qk2_wide(tail, TAIL, tail_record(key), &q00, &q01)
                        };
                        let l0 = s0 * scale;
                        let l1 = s1 * scale;
                        logits[0][0][j] = l0;
                        block_max[0][0] = block_max[0][0].max(l0);
                        logits[0][1][j] = l1;
                        block_max[0][1] = block_max[0][1].max(l1);
                    } else {
                        let (s0, s1) = if key < prefix_len {
                            qk2_wide(store, PREFIX, first_record + key, &q10, &q11)
                        } else {
                            qk2_wide(tail, TAIL, tail_record(key), &q10, &q11)
                        };
                        let l0 = s0 * scale;
                        let l1 = s1 * scale;
                        logits[1][0][j] = l0;
                        block_max[1][0] = block_max[1][0].max(l0);
                        logits[1][1][j] = l1;
                        block_max[1][1] = block_max[1][1].max(l1);
                    }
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
                S::exp_shifted(&mut l0[..lens[r]], new_max[r][0]);
                S::exp_shifted(&mut l1[..lens[r]], new_max[r][1]);
            }

            let mut o00 = [_mm512_setzero_ps(); 4];
            let mut o01 = [_mm512_setzero_ps(); 4];
            let mut o10 = [_mm512_setzero_ps(); 4];
            let mut o11 = [_mm512_setzero_ps(); 4];
            let r00 = _mm512_set1_ps(rescales[0][0]);
            let r01 = _mm512_set1_ps(rescales[0][1]);
            let r10 = _mm512_set1_ps(rescales[1][0]);
            let r11 = _mm512_set1_ps(rescales[1][1]);
            for c in 0..4 {
                o00[c] = _mm512_mul_ps(_mm512_loadu_ps(parts[0].out[0].as_ptr().add(16 * c)), r00);
                o01[c] = _mm512_mul_ps(_mm512_loadu_ps(parts[0].out[1].as_ptr().add(16 * c)), r01);
                o10[c] = _mm512_mul_ps(_mm512_loadu_ps(parts[1].out[0].as_ptr().add(16 * c)), r10);
                o11[c] = _mm512_mul_ps(_mm512_loadu_ps(parts[1].out[1].as_ptr().add(16 * c)), r11);
            }

            if fast_equal_prefix {
                let base = first_record + start;
                for j in 0..len {
                    let p00 = logits[0][0][j];
                    let p01 = logits[0][1][j];
                    let p10 = logits[1][0][j];
                    let p11 = logits[1][1][j];
                    denominator[0][0] += p00;
                    denominator[0][1] += p01;
                    denominator[1][0] += p10;
                    denominator[1][1] += p11;
                    let [v0, v1] = store.load32_wide(base + j, PREFIX.value);
                    let [v2, v3] = store.load32_wide(base + j, PREFIX.value + 32);
                    let f00 = _mm512_set1_ps(p00);
                    let f01 = _mm512_set1_ps(p01);
                    let f10 = _mm512_set1_ps(p10);
                    let f11 = _mm512_set1_ps(p11);
                    o00[0] = _mm512_fmadd_ps(f00, v0, o00[0]);
                    o00[1] = _mm512_fmadd_ps(f00, v1, o00[1]);
                    o00[2] = _mm512_fmadd_ps(f00, v2, o00[2]);
                    o00[3] = _mm512_fmadd_ps(f00, v3, o00[3]);
                    o01[0] = _mm512_fmadd_ps(f01, v0, o01[0]);
                    o01[1] = _mm512_fmadd_ps(f01, v1, o01[1]);
                    o01[2] = _mm512_fmadd_ps(f01, v2, o01[2]);
                    o01[3] = _mm512_fmadd_ps(f01, v3, o01[3]);
                    o10[0] = _mm512_fmadd_ps(f10, v0, o10[0]);
                    o10[1] = _mm512_fmadd_ps(f10, v1, o10[1]);
                    o10[2] = _mm512_fmadd_ps(f10, v2, o10[2]);
                    o10[3] = _mm512_fmadd_ps(f10, v3, o10[3]);
                    o11[0] = _mm512_fmadd_ps(f11, v0, o11[0]);
                    o11[1] = _mm512_fmadd_ps(f11, v1, o11[1]);
                    o11[2] = _mm512_fmadd_ps(f11, v2, o11[2]);
                    o11[3] = _mm512_fmadd_ps(f11, v3, o11[3]);
                }
            } else {
                let both = len0.min(len1);
                for j in 0..both {
                    let key = start + j;
                    let p00 = logits[0][0][j];
                    let p01 = logits[0][1][j];
                    let p10 = logits[1][0][j];
                    let p11 = logits[1][1][j];
                    denominator[0][0] += p00;
                    denominator[0][1] += p01;
                    denominator[1][0] += p10;
                    denominator[1][1] += p11;
                    let ([v0, v1], [v2, v3]) = if key < prefix_len {
                        let rec = first_record + key;
                        (
                            store.load32_wide(rec, PREFIX.value),
                            store.load32_wide(rec, PREFIX.value + 32),
                        )
                    } else {
                        let rec = tail_record(key);
                        (
                            tail.load32_wide(rec, TAIL.value),
                            tail.load32_wide(rec, TAIL.value + 32),
                        )
                    };
                    let f00 = _mm512_set1_ps(p00);
                    let f01 = _mm512_set1_ps(p01);
                    let f10 = _mm512_set1_ps(p10);
                    let f11 = _mm512_set1_ps(p11);
                    o00[0] = _mm512_fmadd_ps(f00, v0, o00[0]);
                    o00[1] = _mm512_fmadd_ps(f00, v1, o00[1]);
                    o00[2] = _mm512_fmadd_ps(f00, v2, o00[2]);
                    o00[3] = _mm512_fmadd_ps(f00, v3, o00[3]);
                    o01[0] = _mm512_fmadd_ps(f01, v0, o01[0]);
                    o01[1] = _mm512_fmadd_ps(f01, v1, o01[1]);
                    o01[2] = _mm512_fmadd_ps(f01, v2, o01[2]);
                    o01[3] = _mm512_fmadd_ps(f01, v3, o01[3]);
                    o10[0] = _mm512_fmadd_ps(f10, v0, o10[0]);
                    o10[1] = _mm512_fmadd_ps(f10, v1, o10[1]);
                    o10[2] = _mm512_fmadd_ps(f10, v2, o10[2]);
                    o10[3] = _mm512_fmadd_ps(f10, v3, o10[3]);
                    o11[0] = _mm512_fmadd_ps(f11, v0, o11[0]);
                    o11[1] = _mm512_fmadd_ps(f11, v1, o11[1]);
                    o11[2] = _mm512_fmadd_ps(f11, v2, o11[2]);
                    o11[3] = _mm512_fmadd_ps(f11, v3, o11[3]);
                }
                for j in both..len {
                    let key = start + j;
                    let ([v0, v1], [v2, v3]) = if key < prefix_len {
                        let rec = first_record + key;
                        (
                            store.load32_wide(rec, PREFIX.value),
                            store.load32_wide(rec, PREFIX.value + 32),
                        )
                    } else {
                        let rec = tail_record(key);
                        (
                            tail.load32_wide(rec, TAIL.value),
                            tail.load32_wide(rec, TAIL.value + 32),
                        )
                    };
                    if j < len0 {
                        let p0 = logits[0][0][j];
                        let p1 = logits[0][1][j];
                        denominator[0][0] += p0;
                        denominator[0][1] += p1;
                        let f0 = _mm512_set1_ps(p0);
                        let f1 = _mm512_set1_ps(p1);
                        o00[0] = _mm512_fmadd_ps(f0, v0, o00[0]);
                        o00[1] = _mm512_fmadd_ps(f0, v1, o00[1]);
                        o00[2] = _mm512_fmadd_ps(f0, v2, o00[2]);
                        o00[3] = _mm512_fmadd_ps(f0, v3, o00[3]);
                        o01[0] = _mm512_fmadd_ps(f1, v0, o01[0]);
                        o01[1] = _mm512_fmadd_ps(f1, v1, o01[1]);
                        o01[2] = _mm512_fmadd_ps(f1, v2, o01[2]);
                        o01[3] = _mm512_fmadd_ps(f1, v3, o01[3]);
                    } else {
                        let p0 = logits[1][0][j];
                        let p1 = logits[1][1][j];
                        denominator[1][0] += p0;
                        denominator[1][1] += p1;
                        let f0 = _mm512_set1_ps(p0);
                        let f1 = _mm512_set1_ps(p1);
                        o10[0] = _mm512_fmadd_ps(f0, v0, o10[0]);
                        o10[1] = _mm512_fmadd_ps(f0, v1, o10[1]);
                        o10[2] = _mm512_fmadd_ps(f0, v2, o10[2]);
                        o10[3] = _mm512_fmadd_ps(f0, v3, o10[3]);
                        o11[0] = _mm512_fmadd_ps(f1, v0, o11[0]);
                        o11[1] = _mm512_fmadd_ps(f1, v1, o11[1]);
                        o11[2] = _mm512_fmadd_ps(f1, v2, o11[2]);
                        o11[3] = _mm512_fmadd_ps(f1, v3, o11[3]);
                    }
                }
            }

            for c in 0..4 {
                _mm512_storeu_ps(parts[0].out[0].as_mut_ptr().add(16 * c), o00[c]);
                _mm512_storeu_ps(parts[0].out[1].as_mut_ptr().add(16 * c), o01[c]);
                _mm512_storeu_ps(parts[1].out[0].as_mut_ptr().add(16 * c), o10[c]);
                _mm512_storeu_ps(parts[1].out[1].as_mut_ptr().add(16 * c), o11[c]);
            }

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

/// [`pair_rows_native`] with the AVX-512 row kernels (`wide`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_rows_wide<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    unsafe {
        if spans.len() == 2 && spans[0].start < spans[0].end && spans[1].start < spans[1].end {
            pair2_wide_impl::<crate::simd::Avx2, R, T>(store, tail, spans, parts);
        } else {
            pair_rows::<crate::simd::Avx2, R, T, true>(store, tail, spans, parts);
        }
    }
}
/// [`pair_rows_native_fast`] with the AVX-512 row kernels (`wide`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_rows_wide_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    unsafe {
        if spans.len() == 2 && spans[0].start < spans[0].end && spans[1].start < spans[1].end {
            pair2_wide_impl::<crate::simd::Avx2Fast, R, T>(store, tail, spans, parts);
        } else {
            pair_rows::<crate::simd::Avx2Fast, R, T, true>(store, tail, spans, parts);
        }
    }
}
#[cfg(target_arch = "aarch64")]
unsafe fn pair_rows_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    unsafe { pair_rows::<crate::simd::Neon, R, T, false>(store, tail, spans, parts) }
}
/// NEON's exp is already the polynomial one.
#[cfg(target_arch = "aarch64")]
unsafe fn pair_rows_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    spans: &[Span<'_>],
    parts: &mut [Partial],
) {
    unsafe { pair_rows_native(store, tail, spans, parts) }
}

/// Tree-attention tail span continuing an existing [`Partial`] from logical
/// position `span.start` to `span.end`: logical positions `< base` read
/// physical KV position `logical`; logical positions `>= base` read
/// `base + ancestors[logical - base]` (the tree node's ancestor offsets in
/// ascending order).
pub(super) struct TreeTailSpan<'a> {
    pub(super) span: Span<'a>,
    pub(super) base: usize,
    pub(super) ancestors: [u8; MAX_ROWS],
}

/// Continues `part` over logical positions `tree.span.start..tree.span.end`
/// in exact `TILE`-key blocks, matching [`pair`] bit-for-bit on the accepted
/// ancestor sequence.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn pair_tree_tail<S: Isa, R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    let span = &tree.span;
    if span.start >= span.end {
        return;
    }
    let scale = (64_f32).sqrt().recip();
    let [o0, o1] = &mut part.out;
    let mut max = part.max;
    let mut denominator = part.denominator;
    let mut logits = [[0.0_f32; TILE]; 2];
    let first_record = span.group * span.prefix_len;
    let base = tree.base;
    let tail_record = |key: usize| span.tail_base + (key - span.prefix_len);
    let phys_key = |logical: usize| {
        if logical < base {
            logical
        } else {
            base + tree.ancestors[logical - base] as usize
        }
    };
    let mut start = span.start;
    // SAFETY: mapped physical keys lie within the shape-checked stores.
    unsafe {
        while start < span.end {
            let len = (span.end - start).min(TILE);
            let mut block_max = [f32::NEG_INFINITY; 2];
            for j in 0..len {
                let key = phys_key(start + j);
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
            S::exp_shifted(&mut logits[0][..len], new_max[0]);
            S::exp_shifted(&mut logits[1][..len], new_max[1]);
            for j in 0..len {
                let key = phys_key(start + j);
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

/// 16-lane AVX-512F [`pair_tree_tail`]: bitwise identical to [`pair_tree_tail`]
/// and [`pair_wide_impl`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn pair_tree_tail_wide_impl<S: Isa, R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    use std::arch::x86_64::*;
    let span = &tree.span;
    if span.start >= span.end {
        return;
    }
    let scale = (64_f32).sqrt().recip();
    let mut max = part.max;
    let mut denominator = part.denominator;
    let mut logits = [[0.0_f32; TILE]; 2];
    let first_record = span.group * span.prefix_len;
    let base = tree.base;
    let tail_record = |key: usize| span.tail_base + (key - span.prefix_len);
    let mut start = span.start;
    unsafe {
        let q0 = [
            _mm512_loadu_ps(span.q0.as_ptr()),
            _mm512_loadu_ps(span.q0.as_ptr().add(16)),
            _mm512_loadu_ps(span.q0.as_ptr().add(32)),
            _mm512_loadu_ps(span.q0.as_ptr().add(48)),
        ];
        let q1 = [
            _mm512_loadu_ps(span.q1.as_ptr()),
            _mm512_loadu_ps(span.q1.as_ptr().add(16)),
            _mm512_loadu_ps(span.q1.as_ptr().add(32)),
            _mm512_loadu_ps(span.q1.as_ptr().add(48)),
        ];
        let mut o0 = [
            _mm512_loadu_ps(part.out[0].as_ptr()),
            _mm512_loadu_ps(part.out[0].as_ptr().add(16)),
            _mm512_loadu_ps(part.out[0].as_ptr().add(32)),
            _mm512_loadu_ps(part.out[0].as_ptr().add(48)),
        ];
        let mut o1 = [
            _mm512_loadu_ps(part.out[1].as_ptr()),
            _mm512_loadu_ps(part.out[1].as_ptr().add(16)),
            _mm512_loadu_ps(part.out[1].as_ptr().add(32)),
            _mm512_loadu_ps(part.out[1].as_ptr().add(48)),
        ];
        while start < span.end {
            let len = (span.end - start).min(TILE);
            let mut block_max = [f32::NEG_INFINITY; 2];
            for j in 0..len {
                let logical = start + j;
                let key = if logical < base {
                    logical
                } else {
                    base + tree.ancestors[logical - base] as usize
                };
                let (s0, s1) = if key < span.prefix_len {
                    qk2_wide(store, PREFIX, first_record + key, &q0, &q1)
                } else {
                    qk2_wide(tail, TAIL, tail_record(key), &q0, &q1)
                };
                let l0 = s0 * scale;
                let l1 = s1 * scale;
                logits[0][j] = l0;
                block_max[0] = block_max[0].max(l0);
                logits[1][j] = l1;
                block_max[1] = block_max[1].max(l1);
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
            S::exp_shifted(&mut logits[0][..len], new_max[0]);
            S::exp_shifted(&mut logits[1][..len], new_max[1]);
            for j in 0..len {
                let logical = start + j;
                let key = if logical < base {
                    logical
                } else {
                    base + tree.ancestors[logical - base] as usize
                };
                let p0 = logits[0][j];
                denominator[0] += p0;
                let p1 = logits[1][j];
                denominator[1] += p1;
                let ([v0, v1], [v2, v3]) = if key < span.prefix_len {
                    let rec = first_record + key;
                    (
                        store.load32_wide(rec, PREFIX.value),
                        store.load32_wide(rec, PREFIX.value + 32),
                    )
                } else {
                    let rec = tail_record(key);
                    (
                        tail.load32_wide(rec, TAIL.value),
                        tail.load32_wide(rec, TAIL.value + 32),
                    )
                };
                let f0 = _mm512_set1_ps(p0);
                let f1 = _mm512_set1_ps(p1);
                o0[0] = _mm512_fmadd_ps(f0, v0, o0[0]);
                o0[1] = _mm512_fmadd_ps(f0, v1, o0[1]);
                o0[2] = _mm512_fmadd_ps(f0, v2, o0[2]);
                o0[3] = _mm512_fmadd_ps(f0, v3, o0[3]);
                o1[0] = _mm512_fmadd_ps(f1, v0, o1[0]);
                o1[1] = _mm512_fmadd_ps(f1, v1, o1[1]);
                o1[2] = _mm512_fmadd_ps(f1, v2, o1[2]);
                o1[3] = _mm512_fmadd_ps(f1, v3, o1[3]);
            }
            max = new_max;
            start += len;
        }
        for c in 0..4 {
            _mm512_storeu_ps(part.out[0].as_mut_ptr().add(16 * c), o0[c]);
            _mm512_storeu_ps(part.out[1].as_mut_ptr().add(16 * c), o1[c]);
        }
    }
    part.max = max;
    part.denominator = denominator;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_tree_tail_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    unsafe { pair_tree_tail::<crate::simd::Avx2, R, T>(store, tail, tree, part) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pair_tree_tail_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    unsafe { pair_tree_tail::<crate::simd::Avx2Fast, R, T>(store, tail, tree, part) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_tree_tail_wide<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    unsafe { pair_tree_tail_wide_impl::<crate::simd::Avx2, R, T>(store, tail, tree, part) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f,avx512vl")]
unsafe fn pair_tree_tail_wide_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    unsafe { pair_tree_tail_wide_impl::<crate::simd::Avx2Fast, R, T>(store, tail, tree, part) }
}

#[cfg(target_arch = "aarch64")]
unsafe fn pair_tree_tail_native<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    unsafe { pair_tree_tail::<crate::simd::Neon, R, T>(store, tail, tree, part) }
}

#[cfg(target_arch = "aarch64")]
unsafe fn pair_tree_tail_native_fast<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
) {
    unsafe { pair_tree_tail_native(store, tail, tree, part) }
}

/// Dispatch [`pair_tree_tail`] / [`pair_tree_tail_wide`] for one tree row.
///
/// # Safety
/// The CPU must have the native vector ISA (and AVX-512F+VL when `wide` is set),
/// and `tree` must fit `store` and `tail`.
#[inline(always)]
pub(super) unsafe fn pair_tree_tail_entry<R: RecordStore, T: RecordStore>(
    store: &R,
    tail: &T,
    tree: &TreeTailSpan<'_>,
    part: &mut Partial,
    fast_exp: bool,
    wide: bool,
) {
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

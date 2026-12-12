//! Generic and AVX-512 dot-product and AXPY kernels built on [`super::Simd`].

#[cfg(target_arch = "x86_64")]
use super::Avx2;
use super::Simd;

/// FP32 dot product (`kernels::x86::dot_avx2` order).
///
/// # Safety
/// The calling function must enable the features required by `S`, and `b`
/// must have the same length as `a`.
#[inline(always)]
pub(crate) unsafe fn dot<S: Simd>(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    // SAFETY: `S` is enabled and `a.len() == b.len()`, so every `i + 32` / `i + 8` read is in bounds.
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
    // SAFETY: `S` is enabled and `x` holds `R` strided rows of length `len`.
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
        // SAFETY: `S` is enabled and `p` is valid for 8 `i8`s.
        unsafe { S::load_i8(p) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16_avx512(p: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        // SAFETY: caller enables `avx512f` and `p` is valid for 16 `i8`s.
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
        // SAFETY: `S` is enabled and `p` is valid for 8 `i16`s.
        unsafe { S::load_i16(p) }
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load16_avx512(p: *const Self) -> std::arch::x86_64::__m512 {
        use std::arch::x86_64::*;
        // SAFETY: caller enables `avx512f` and `p` is valid for 16 `i16`s.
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
    let len = x.len();
    debug_assert_eq!(len, codes.len());
    debug_assert!(G > 0 && G.is_multiple_of(32));
    debug_assert!(scales.len() >= len.div_ceil(G));
    // SAFETY: `S` is enabled, `x.len() == codes.len()`, and `scales` covers `len.div_ceil(G)` groups.
    unsafe {
        let (xp, cp) = (x.as_ptr(), codes.as_ptr());
        let w = |i: usize, s: S::V| S::mul(C::load8::<S>(cp.add(i)), s);
        let mut a0 = S::zero();
        let mut a1 = S::zero();
        let mut a2 = S::zero();
        let mut a3 = S::zero();
        let mut i = 0;
        while i + 32 <= len {
            let s = S::splat(*scales.get_unchecked(i / G));
            a0 = S::fma(S::load(xp.add(i)), w(i, s), a0);
            a1 = S::fma(S::load(xp.add(i + 8)), w(i + 8, s), a1);
            a2 = S::fma(S::load(xp.add(i + 16)), w(i + 16, s), a2);
            a3 = S::fma(S::load(xp.add(i + 24)), w(i + 24, s), a3);
            i += 32;
        }
        let mut acc = S::add(S::add(a0, a1), S::add(a2, a3));
        while i + 8 <= len {
            let s = S::splat(*scales.get_unchecked(i / G));
            acc = S::fma(S::load(xp.add(i)), w(i, s), acc);
            i += 8;
        }
        let mut total = S::sum(acc);
        while i < len {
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
    debug_assert!(G > 0 && G.is_multiple_of(32));
    debug_assert!(scales.len() >= len.div_ceil(G));
    // SAFETY: `S` is enabled, `x` holds `R` strided rows of `len`, and `scales` covers `len.div_ceil(G)`.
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
///
/// # Safety
/// The calling function must enable the features required by `S`. `acc.len()`
/// must equal `BR` (`BR >= 1`), `w_buf` must be valid to read `tile * 32`
/// initialized floats, and `xp` must be valid to read `tile * 32` floats at
/// `r * stride + k_base` for every `r` in `0..BR`.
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
    // SAFETY: `S` is enabled, `w_buf` holds `tile * 32` floats, and each of the
    // `BR` strided rows at `xp` holds at least `k_base + tile * 32` floats.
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
    /// 32-weight groups buffered on the stack per outer tile.
    const TILE_GROUPS: usize = 8;
    /// Maximum query rows handled per buffered call.
    const MAX_CHUNK: usize = 12;
    let len = codes.len();
    debug_assert!((1..=MAX_CHUNK).contains(&rows));
    debug_assert!(x.len() >= (rows - 1) * stride + len);
    debug_assert!(G > 0 && G.is_multiple_of(32));
    debug_assert!(scales.len() >= len.div_ceil(G));
    debug_assert!(out.len() >= rows);
    // SAFETY: `S` is enabled, `x` holds `rows` strided rows of `len`, `scales`
    // covers `len.div_ceil(G)`, and `w_buf` holds `TILE_GROUPS * 32` floats.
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
    debug_assert!(G > 0 && G.is_multiple_of(32));
    debug_assert!(scales.len() >= len.div_ceil(G));
    // SAFETY: `avx2`, `fma`, and `avx512f` are enabled, `x` holds `R` strided rows
    // of `len`, and `scales` covers `len.div_ceil(G)` groups.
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
    // SAFETY: `S` is enabled, `packed` holds `groups * 16` bytes, and `x` holds `R` strided rows of `len`.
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
    /// 32-weight groups buffered on the stack per outer tile.
    const TILE_GROUPS: usize = 8;
    /// Maximum query rows handled per buffered call.
    const MAX_CHUNK: usize = 12;
    let groups = sz.len();
    let len = groups * 32;
    debug_assert!((1..=MAX_CHUNK).contains(&rows));
    debug_assert_eq!(packed.len(), groups * 16);
    debug_assert!(x.len() >= (rows - 1) * stride + len);
    debug_assert!(out.len() >= rows);
    // SAFETY: `S` is enabled, `packed` holds `groups * 16` bytes, `x` holds `rows`
    // strided rows of `len`, and `w_buf` holds `TILE_GROUPS * 32` floats.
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
    // SAFETY: `avx2`, `fma`, and `avx512f` are enabled, `packed` holds `groups * 16`
    // bytes, and `x` holds `R` strided rows of `len` elements.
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

/// Two adjacent group-32 output channels sharing each activation load.
/// Keep the same two accumulation chains and 8-lane reduction as the
/// independent AVX-512 dots. R <= 6 bounds the live accumulators at 24.
///
/// # Safety
/// Requires AVX2, FMA and AVX-512F. Both packed channels have `stride / 32`
/// complete groups and `x` holds R contiguous input rows.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn dot_gate_up<const R: usize>(
    x: &[f32],
    stride: usize,
    packed: &[u8],
    sz: &[u32],
    gate: &mut [f32],
    up: &mut [f32],
) {
    use std::arch::x86_64::*;
    let groups = stride / 32;
    debug_assert!(R <= 6 && x.len() == R * stride && stride.is_multiple_of(32));
    debug_assert_eq!(packed.len(), stride);
    debug_assert_eq!(sz.len(), 2 * groups);
    // SAFETY: each group occupies 16 packed bytes and 32 input elements.
    unsafe {
        let mask = _mm_set1_epi8(15);
        let mut acc = [[[_mm512_setzero_ps(); 2]; 2]; R];
        for g in 0..groups {
            let weights = [g, groups + g].map(|i| {
                let raw = _mm_loadu_si128(packed.as_ptr().add(i * 16).cast());
                let scale = _mm512_set1_ps(f32::from_bits(sz[i] << 16));
                let bias = _mm512_set1_ps(f32::from_bits(sz[i] & 0xffff_0000));
                [raw, _mm_srli_epi16(raw, 4)].map(|codes| {
                    let lanes = _mm512_cvtepu8_epi32(_mm_and_si128(codes, mask));
                    _mm512_fmadd_ps(_mm512_cvtepi32_ps(lanes), scale, bias)
                })
            });
            for (r, sums) in acc.iter_mut().enumerate() {
                let xr = x.as_ptr().add(r * stride + g * 32);
                for half in 0..2 {
                    let v = _mm512_loadu_ps(xr.add(half * 16));
                    sums[0][half] = _mm512_fmadd_ps(v, weights[0][half], sums[0][half]);
                    sums[1][half] = _mm512_fmadd_ps(v, weights[1][half], sums[1][half]);
                }
            }
        }
        for (r, pair) in acc.iter().enumerate() {
            let reduce = |v| {
                _mm256_add_ps(
                    _mm512_castps512_ps256(v),
                    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v))),
                )
            };
            let [g, u] = pair.map(|[lo, hi]| Avx2::sum(_mm256_add_ps(reduce(lo), reduce(hi))));
            gate[r] = g;
            up[r] = u;
        }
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
    // SAFETY: `S` is enabled and `x.len() == y.len()`.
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

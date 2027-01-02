//! 100% mathematically exact Tiered Hot/Cold Vocabulary Head for QAT `W8G64` packs:
//! - **Hot Tier (`H = 8,192` rows, `6.7 MB` contiguous W8G64 — L3-resident):**
//!   Evaluated first with the exact authoritative `W8G64` kernel, yielding exact
//!   per-row lower bounds `tau_hot[r]` and best hot token IDs.
//! - **Cold Tier (`C = vocab - H = 57,344` rows, `23.4 MB` symmetric 4-bit `S4G64`):**
//!   Signed 4-bit codes `q_4 in [-7, 7]` (split-half packed, biased `+8` into `1..=15`)
//!   with upward-rounded BF16 scales `s_4 = bf16_up(amax / 7.0)` per 64-channel group.
//!   Screened in registers (`q_v + kappa_s4 * S_v + ETA >= tau_hot[r]`) with zero
//!   `upper[57344]` writes; surviving rows are verified immediately with the exact
//!   authoritative `W8G64` dot so the output token (including first-index tie-breaks)
//!   is 100.000% identical to full 65,536-row `argmax_w8_direct`.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::{ETA, GROUP, MAX_ROWS, gamma};
use crate::kernels::VectorIsa;

/// Cold-tier vocabulary rows per parallel static task.
const COLD_BLOCK: usize = 512;
/// Hot-tier vocabulary rows per parallel static task.
const HOT_BLOCK: usize = 256;

/// Rigorous combined quantization + FP32 rounding constant `kappa_s4` for
/// symmetric 4-bit (`qmax = 7`) screening against authoritative `W8G64` dots.
pub(super) fn expected_kappa_s4(dim: usize) -> f64 {
    let groups = dim / GROUP;
    let g_dot = gamma(dim + groups + 8);
    (0.5 * (1.0 + 2f64.powi(-20)) + g_dot * 7.5 * (1.0 + 2f64.powi(-20)) + g_dot * 7.0) * (1.0 + 1e-3) + 2e-3
}

/// Smallest finite non-negative BF16 `>= x` (`u16` bits), returning `0` for `x == 0.0`.
#[inline(always)]
fn bf16_up_u16(x: f32) -> u16 {
    if x <= 0.0 {
        return 0;
    }
    let bits = x.to_bits();
    (bits.wrapping_add(0xFFFF) >> 16) as u16
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Pre-built L3-resident Hot (`W8G64`) + Cold (`S4G64`) exact screening index.
pub(crate) struct TieredS4Index {
    dim: usize,
    groups: usize,
    /// Original vocabulary IDs of hot rows (`len = H`).
    hot_ids: Vec<u32>,
    /// Contiguous W8G64 codes for hot rows (`[H, dim]`).
    hot_codes: Vec<i8>,
    /// Contiguous W8G64 scales for hot rows (`[H, groups]`).
    hot_scales: Vec<f32>,
    /// Original vocabulary IDs of cold rows (`len = C`, ascending).
    cold_ids: Vec<u32>,
    /// Split-half packed biased-u4 (`q + 8 in 1..=15`) codes (`[C, dim / 2]`).
    cold_codes: Vec<u8>,
    /// Upward-rounded BF16 scales (`[C, groups]`, raw `u16` bits).
    cold_scales: Vec<u16>,
    /// Max absolute weight across hot and cold rows (overflow guard).
    weight_abs_max: f32,
    /// Certified multiplier `kappa_s4` (`~0.5032`).
    kappa: f32,
}

impl TieredS4Index {
    /// Build a certified Hot (`W8G64`) + Cold (`S4G64`) index from an authoritative
    /// `W8G64` head (`codes [vocab, dim]`, `scales [vocab, groups]`) and a list of
    /// priority hot token IDs (e.g. `draft.vocab_ids[..8192]`).
    pub(crate) fn build(
        vocab: usize,
        dim: usize,
        codes: &[i8],
        scales: &[f32],
        hot_candidates: &[u32],
    ) -> Result<Self> {
        ensure!(
            vocab > 0 && dim > 0 && dim.is_multiple_of(GROUP),
            "tiered S4 head shape"
        );
        let groups = dim / GROUP;
        ensure!(codes.len() == vocab * dim && scales.len() == vocab * groups);

        let mut is_hot = vec![false; vocab];
        let mut hot_ids = Vec::with_capacity(hot_candidates.len().min(vocab));
        for &tid in hot_candidates {
            let idx = tid as usize;
            if idx < vocab && !is_hot[idx] {
                is_hot[idx] = true;
                hot_ids.push(tid);
            }
        }
        let mut cold_ids = Vec::with_capacity(vocab - hot_ids.len());
        for (tid, &h) in is_hot.iter().enumerate() {
            if !h {
                cold_ids.push(tid as u32);
            }
        }

        // Copy contiguous Hot W8G64 tier and track max absolute weight
        let h_len = hot_ids.len();
        let mut hot_codes = vec![0_i8; h_len * dim];
        let mut hot_scales = vec![0.0_f32; h_len * groups];
        let hot_abs_max = hot_codes
            .par_chunks_mut(dim)
            .zip(hot_scales.par_chunks_mut(groups))
            .zip(hot_ids.par_iter())
            .map(|((dst_c, dst_s), &tid)| -> Result<f32> {
                let r = tid as usize;
                let src_c = &codes[r * dim..(r + 1) * dim];
                let src_s = &scales[r * groups..(r + 1) * groups];
                dst_c.copy_from_slice(src_c);
                dst_s.copy_from_slice(src_s);
                let mut row_max = 0.0_f32;
                for (g, &s8) in src_s.iter().enumerate() {
                    ensure!(s8.is_finite() && s8 >= 0.0, "non-finite W8 hot scale");
                    let mut gmax = 0_i32;
                    for &c in &src_c[g * GROUP..(g + 1) * GROUP] {
                        gmax = gmax.max(i32::from(c).abs());
                    }
                    row_max = row_max.max((f64::from(gmax) * f64::from(s8)) as f32);
                }
                Ok(row_max)
            })
            .try_reduce(|| 0.0_f32, |a, b| Ok(a.max(b)))?;

        // Quantize Cold tier to certified S4G64 (split-half biased +8 nibbles + bf16_up scales)
        let c_len = cold_ids.len();
        let row_bytes = dim / 2;
        let mut cold_codes = vec![0x88_u8; c_len * row_bytes];
        let mut cold_scales = vec![0_u16; c_len * groups];

        let cold_abs_max = cold_codes
            .par_chunks_mut(row_bytes)
            .zip(cold_scales.par_chunks_mut(groups))
            .zip(cold_ids.par_iter())
            .map(|((dst_c, dst_s), &tid)| -> Result<f32> {
                let r = tid as usize;
                let src_c = &codes[r * dim..(r + 1) * dim];
                let src_s = &scales[r * groups..(r + 1) * groups];
                let mut row_max = 0.0_f32;
                let mut q64 = [0_i8; GROUP];
                for g in 0..groups {
                    let s8 = f64::from(src_s[g]);
                    ensure!(s8.is_finite() && s8 >= 0.0, "non-finite W8 head scale");
                    let gc = &src_c[g * GROUP..(g + 1) * GROUP];
                    let mut amax = 0.0_f64;
                    for &c in gc {
                        amax = amax.max((f64::from(c) * s8).abs());
                    }
                    row_max = row_max.max(amax as f32);
                    if amax == 0.0 {
                        dst_s[g] = 0;
                        dst_c[g * 32..(g + 1) * 32].fill(0x88);
                        continue;
                    }
                    let mut s4_bits = bf16_up_u16((amax / 7.0) as f32).max(1);
                    // Ensure 7.0 * s4 >= amax unconditionally in f64 (zero clipping!)
                    while f64::from(bf16_to_f32(s4_bits)) * 7.0 < amax {
                        s4_bits = s4_bits
                            .checked_add(1)
                            .ok_or_else(|| anyhow::anyhow!("S4 scale overflow"))?;
                    }
                    let s4_f = bf16_to_f32(s4_bits);
                    ensure!(s4_f.is_finite() && s4_f > 0.0, "non-finite S4 scale");
                    let s4 = f64::from(s4_f);
                    dst_s[g] = s4_bits;
                    let tol = 0.5 * s4 * (1.0 + 2f64.powi(-20));
                    for (j, &c) in gc.iter().enumerate() {
                        let w = f64::from(c) * s8;
                        let q = (w / s4).round_ties_even().clamp(-7.0, 7.0) as i8;
                        let rec = f64::from(q) * s4;
                        ensure!(
                            (w - rec).abs() <= tol && w.abs() <= 7.5 * s4 * (1.0 + 2f64.powi(-20)),
                            "S4G64 quantization bound violated"
                        );
                        q64[j] = q;
                    }
                    // Split-half pack per 32-element half-group: byte[j] = (q[j]+8) | ((q[j+16]+8) << 4)
                    let out_g = &mut dst_c[g * 32..(g + 1) * 32];
                    for half in 0..2 {
                        let qh = &q64[half * 32..(half + 1) * 32];
                        let oh = &mut out_g[half * 16..(half + 1) * 16];
                        for j in 0..16 {
                            let lo = (qh[j] + 8) as u8;
                            let hi = (qh[16 + j] + 8) as u8;
                            oh[j] = lo | (hi << 4);
                        }
                    }
                }
                Ok(row_max)
            })
            .try_reduce(|| 0.0_f32, |a, b| Ok(a.max(b)))?;

        let weight_abs_max = hot_abs_max.max(cold_abs_max);
        let kappa = expected_kappa_s4(dim);
        ensure!(kappa < 0.53 && weight_abs_max.is_finite(), "S4G64 constants");
        Ok(Self {
            dim,
            groups,
            hot_ids,
            hot_codes,
            hot_scales,
            cold_ids,
            cold_codes,
            cold_scales,
            weight_abs_max,
            kappa: (kappa as f32).next_up(),
        })
    }

    /// Exact argmax matching full `argmax_w8_direct` bit-for-bit using L3-resident
    /// Hot (`W8G64`) + certified Cold (`S4G64`) screening. Returns `Ok(true)` if
    /// resolved, or `Ok(false)` if input exceeds finite proof bounds (caller falls back).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn argmax_exact(
        &self,
        xs: &[f32],
        rows: usize,
        isa: Option<VectorIsa>,
        full_codes: &[i8],
        full_scales: &[f32],
        tokens_out: &mut [u32],
    ) -> Result<bool> {
        let dim = self.dim;
        let groups = self.groups;
        ensure!((1..=MAX_ROWS).contains(&rows) && rows <= tokens_out.len());
        ensure!(xs.len() == rows * dim);

        // Input proof check + upward-rounded per-group L1 norms
        let mut norms = [[0.0_f32; 32]; MAX_ROWS]; // supports dim up to 2048 (32 * 64)
        ensure!(groups <= 32, "tiered S4 dim > 2048");
        for r in 0..rows {
            let x = &xs[r * dim..(r + 1) * dim];
            if !x.iter().all(|v| v.is_finite()) {
                return Ok(false);
            }
            let l1: f64 = x.iter().map(|v| f64::from(v.abs())).sum();
            // Carbon guard: prevent norms[r][g] from overflowing to +Inf (which causes 0.0 * Inf = NaN).
            if l1 >= f64::from(f32::MAX) / 2.0
                || l1 * f64::from(self.weight_abs_max) * 1.02 >= f64::from(f32::MAX) / 2.0
            {
                return Ok(false);
            }
            for (g, chunk) in x.chunks_exact(GROUP).enumerate() {
                let exact: f64 = chunk.iter().map(|v| f64::from(v.abs())).sum();
                let rounded = exact as f32;
                norms[r][g] = if f64::from(rounded) < exact {
                    rounded.next_up()
                } else {
                    rounded
                };
            }
        }

        let inputs: [&[f32]; MAX_ROWS] =
            std::array::from_fn(|i| &xs[i.min(rows - 1) * dim..(i.min(rows - 1) + 1) * dim]);
        let norm_slices: [&[f32]; MAX_ROWS] = std::array::from_fn(|i| &norms[i.min(rows - 1)][..groups]);

        // Phase 1: Scan L3-resident Hot Tier (exact authoritative W8G64!)
        let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_ROWS];
        let h_len = self.hot_ids.len();
        if h_len > 0 {
            let h_blocks = h_len.div_ceil(HOT_BLOCK);
            let mut h_best = vec![[(f32::NEG_INFINITY, u32::MAX); MAX_ROWS]; h_blocks];
            let shared = crate::team::SharedMut::new(&mut h_best);
            crate::team::for_each_static(h_blocks, |b| {
                let start = b * HOT_BLOCK;
                let len = HOT_BLOCK.min(h_len - start);
                let c_slice = &self.hot_codes[start * dim..(start + len) * dim];
                let s_slice = &self.hot_scales[start * groups..(start + len) * groups];
                let id_slice = &self.hot_ids[start..start + len];
                let blk = w8_argmax_indexed_dispatch(isa, &inputs[..rows], c_slice, s_slice, id_slice);
                // SAFETY: disjoint block slot `b`.
                unsafe { shared.slice(b, 1)[0] = blk };
            });
            for blk in &h_best {
                for r in 0..rows {
                    let (v, t) = blk[r];
                    if v > best[r].0 || (v == best[r].0 && t < best[r].1) {
                        best[r] = (v, t);
                    }
                }
            }
        }
        // Check hot logits are finite (otherwise let caller run full fallback)
        if h_len > 0 && best.iter().take(rows).any(|&(v, _)| !v.is_finite()) {
            return Ok(false);
        }

        // Phase 2: Scan Cold Tier in S4G64 (23.4 MB) with in-register certified pruning!
        let c_len = self.cold_ids.len();
        if c_len > 0 {
            let row_bytes = dim / 2;
            let c_blocks = c_len.div_ceil(COLD_BLOCK);
            let mut c_best = vec![best; c_blocks];
            let shared = crate::team::SharedMut::new(&mut c_best);
            let kappa = self.kappa;
            crate::team::for_each_static(c_blocks, |b| {
                let start = b * COLD_BLOCK;
                let len = COLD_BLOCK.min(c_len - start);
                let c_slice = &self.cold_codes[start * row_bytes..(start + len) * row_bytes];
                let s_slice = &self.cold_scales[start * groups..(start + len) * groups];
                let id_slice = &self.cold_ids[start..start + len];
                let blk = s4_screen_verify_dispatch(
                    isa,
                    &inputs[..rows],
                    &norm_slices[..rows],
                    c_slice,
                    s_slice,
                    id_slice,
                    full_codes,
                    full_scales,
                    kappa,
                    best,
                );
                // SAFETY: disjoint block slot `b`.
                unsafe { shared.slice(b, 1)[0] = blk };
            });
            for blk in &c_best {
                for r in 0..rows {
                    let (v, t) = blk[r];
                    if !v.is_finite() {
                        return Ok(false);
                    }
                    if v > best[r].0 || (v == best[r].0 && t < best[r].1) {
                        best[r] = (v, t);
                    }
                }
            }
        }

        for r in 0..rows {
            tokens_out[r] = best[r].1;
        }
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// Authoritative W8G64 single-row dot (exact parity with direct_argmax_block_dispatch)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn w8_dot_one_avx512(x: &[f32], codes: &[i8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    let x_ptr = x.as_ptr();
    let c_ptr = codes.as_ptr();
    unsafe {
        for (g, &scale) in scales.iter().enumerate() {
            let sv = _mm512_set1_ps(scale);
            let base = g * GROUP;
            let mut g_acc = _mm512_setzero_ps();
            for sub in 0..4usize {
                let off = base + sub * 16;
                let raw = _mm_loadu_si128(c_ptr.add(off) as *const __m128i);
                let q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw));
                g_acc = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(off)), q, g_acc);
            }
            acc = _mm512_fmadd_ps(g_acc, sv, acc);
        }
        _mm512_reduce_add_ps(acc)
    }
}

#[inline(always)]
unsafe fn w8_dot_one_simd<S: crate::simd::Simd>(x: &[f32], codes: &[i8], scales: &[f32]) -> f32 {
    unsafe {
        let mut acc = S::zero();
        let c_ptr = codes.as_ptr();
        let x_ptr = x.as_ptr();
        for (g, &scale) in scales.iter().enumerate() {
            let sv = S::splat(scale);
            let base = g * GROUP;
            let mut a0 = S::zero();
            let mut a1 = S::zero();
            for j in (0..GROUP).step_by(16) {
                let lo = S::load_i8(c_ptr.add(base + j));
                let hi = S::load_i8(c_ptr.add(base + j + 8));
                a0 = S::fma(S::load(x_ptr.add(base + j)), lo, a0);
                a1 = S::fma(S::load(x_ptr.add(base + j + 8)), hi, a1);
            }
            acc = S::fma(S::add(a0, a1), sv, acc);
        }
        S::sum(acc)
    }
}

// ---------------------------------------------------------------------------
// Hot Tier: Indexed W8G64 Exact Argmax (exact same FMA tree as direct_argmax)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn w8_argmax_indexed_avx512_n<const R: usize>(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    ids: &[u32],
) -> [(f32, u32); MAX_ROWS] {
    use std::arch::x86_64::*;
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_ROWS];
    let x_ptrs: [*const f32; R] = std::array::from_fn(|r| inputs[r].as_ptr());
    unsafe {
        for (i, &tok) in ids.iter().enumerate() {
            let c_ptr = codes.as_ptr().add(i * dim);
            let row_scales = &scales[i * groups..(i + 1) * groups];
            let mut acc = [_mm512_setzero_ps(); R];
            for (g, &scale) in row_scales.iter().enumerate() {
                let sv = _mm512_set1_ps(scale);
                let base = g * GROUP;
                let mut g_acc = [_mm512_setzero_ps(); R];
                for sub in 0..4usize {
                    let off = base + sub * 16;
                    let raw = _mm_loadu_si128(c_ptr.add(off) as *const __m128i);
                    let q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw));
                    for (r, slot) in g_acc.iter_mut().enumerate() {
                        *slot = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off)), q, *slot);
                    }
                }
                for r in 0..R {
                    acc[r] = _mm512_fmadd_ps(g_acc[r], sv, acc[r]);
                }
            }
            for r in 0..R {
                let val = _mm512_reduce_add_ps(acc[r]);
                if val > best[r].0 || (val == best[r].0 && tok < best[r].1) {
                    best[r] = (val, tok);
                }
            }
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn w8_argmax_indexed_avx512(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    ids: &[u32],
) -> [(f32, u32); MAX_ROWS] {
    unsafe {
        match inputs.len() {
            1 => w8_argmax_indexed_avx512_n::<1>(inputs, codes, scales, ids),
            2 => w8_argmax_indexed_avx512_n::<2>(inputs, codes, scales, ids),
            3 => w8_argmax_indexed_avx512_n::<3>(inputs, codes, scales, ids),
            4 => w8_argmax_indexed_avx512_n::<4>(inputs, codes, scales, ids),
            5 => w8_argmax_indexed_avx512_n::<5>(inputs, codes, scales, ids),
            6 => w8_argmax_indexed_avx512_n::<6>(inputs, codes, scales, ids),
            7 => w8_argmax_indexed_avx512_n::<7>(inputs, codes, scales, ids),
            8 => w8_argmax_indexed_avx512_n::<8>(inputs, codes, scales, ids),
            9 => w8_argmax_indexed_avx512_n::<9>(inputs, codes, scales, ids),
            10 => w8_argmax_indexed_avx512_n::<10>(inputs, codes, scales, ids),
            11 => w8_argmax_indexed_avx512_n::<11>(inputs, codes, scales, ids),
            _ => w8_argmax_indexed_avx512_n::<12>(inputs, codes, scales, ids),
        }
    }
}

#[inline(always)]
unsafe fn w8_argmax_indexed_simd<S: crate::simd::Simd>(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    ids: &[u32],
) -> [(f32, u32); MAX_ROWS] {
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_ROWS];
    for (i, &tok) in ids.iter().enumerate() {
        let rc = &codes[i * dim..(i + 1) * dim];
        let rs = &scales[i * groups..(i + 1) * groups];
        for (r, &x) in inputs.iter().enumerate() {
            // SAFETY: caller enabled S.
            let val = unsafe { w8_dot_one_simd::<S>(x, rc, rs) };
            if val > best[r].0 || (val == best[r].0 && tok < best[r].1) {
                best[r] = (val, tok);
            }
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn w8_argmax_indexed_avx2(
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    ids: &[u32],
) -> [(f32, u32); MAX_ROWS] {
    unsafe { w8_argmax_indexed_simd::<crate::simd::Avx2>(inputs, codes, scales, ids) }
}

fn w8_argmax_indexed_dispatch(
    isa: Option<VectorIsa>,
    inputs: &[&[f32]],
    codes: &[i8],
    scales: &[f32],
    ids: &[u32],
) -> [(f32, u32); MAX_ROWS] {
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx512) => w8_argmax_indexed_avx512(inputs, codes, scales, ids),
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx2) => w8_argmax_indexed_avx2(inputs, codes, scales, ids),
            #[cfg(target_arch = "aarch64")]
            Some(VectorIsa::Neon) => w8_argmax_indexed_simd::<crate::simd::Neon>(inputs, codes, scales, ids),
            Some(_) => unreachable!(),
            None => w8_argmax_indexed_simd::<crate::simd::Portable>(inputs, codes, scales, ids),
        }
    }
}

// ---------------------------------------------------------------------------
// Cold Tier: Split-Half S4G64 Screen + Immediate In-Register W8G64 Verification
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn s4_screen_verify_avx512_n<const R: usize>(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    cold_codes: &[u8],
    cold_scales: &[u16],
    cold_ids: &[u32],
    full_codes: &[i8],
    full_scales: &[f32],
    kappa: f32,
    mut best: [(f32, u32); MAX_ROWS],
) -> [(f32, u32); MAX_ROWS] {
    use std::arch::x86_64::*;
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let row_bytes = dim / 2;
    let x_ptrs: [*const f32; R] = std::array::from_fn(|r| inputs[r].as_ptr());
    unsafe {
        let mask_lo = _mm_set1_epi8(0x0F);
        let bias8 = _mm_set1_epi8(8);
        for (i, &tok) in cold_ids.iter().enumerate() {
            let c_ptr = cold_codes.as_ptr().add(i * row_bytes);
            let row_scales = &cold_scales[i * groups..(i + 1) * groups];
            let mut acc = [_mm512_setzero_ps(); R];
            let mut s_tot = [0.0_f32; R];
            for (g, &s_bits) in row_scales.iter().enumerate() {
                let scale = bf16_to_f32(s_bits);
                let sv = _mm512_set1_ps(scale);
                let base_x = g * GROUP;
                let base_c = g * 32;
                let mut g_acc = [_mm512_setzero_ps(); R];
                for half in 0..2usize {
                    let raw = _mm_loadu_si128(c_ptr.add(base_c + half * 16) as *const __m128i);
                    let lo_i8 = _mm_sub_epi8(_mm_and_si128(raw, mask_lo), bias8);
                    let hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo), bias8);
                    let q_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
                    let q_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
                    let off0 = base_x + half * 32;
                    let off1 = off0 + 16;
                    for (r, slot) in g_acc.iter_mut().enumerate() {
                        let a = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off0)), q_lo, *slot);
                        *slot = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptrs[r].add(off1)), q_hi, a);
                    }
                }
                for r in 0..R {
                    acc[r] = _mm512_fmadd_ps(g_acc[r], sv, acc[r]);
                    s_tot[r] = scale.mul_add(norms[r][g], s_tot[r]);
                }
            }
            for r in 0..R {
                let q_val = _mm512_reduce_add_ps(acc[r]);
                let ub = q_val + kappa.mul_add(s_tot[r], ETA);
                if ub >= best[r].0 {
                    let row_idx = tok as usize;
                    let exact = w8_dot_one_avx512(
                        inputs[r],
                        &full_codes[row_idx * dim..(row_idx + 1) * dim],
                        &full_scales[row_idx * groups..(row_idx + 1) * groups],
                    );
                    if !exact.is_finite() || exact > best[r].0 || (exact == best[r].0 && tok < best[r].1) {
                        best[r] = (exact, tok);
                    }
                }
            }
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn s4_screen_verify_avx512(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    cold_codes: &[u8],
    cold_scales: &[u16],
    cold_ids: &[u32],
    full_codes: &[i8],
    full_scales: &[f32],
    kappa: f32,
    best: [(f32, u32); MAX_ROWS],
) -> [(f32, u32); MAX_ROWS] {
    unsafe {
        match inputs.len() {
            1 => s4_screen_verify_avx512_n::<1>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            2 => s4_screen_verify_avx512_n::<2>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            3 => s4_screen_verify_avx512_n::<3>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            4 => s4_screen_verify_avx512_n::<4>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            5 => s4_screen_verify_avx512_n::<5>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            6 => s4_screen_verify_avx512_n::<6>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            7 => s4_screen_verify_avx512_n::<7>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            8 => s4_screen_verify_avx512_n::<8>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            9 => s4_screen_verify_avx512_n::<9>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            10 => s4_screen_verify_avx512_n::<10>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            11 => s4_screen_verify_avx512_n::<11>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            _ => s4_screen_verify_avx512_n::<12>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn s4_screen_verify_simd<S: crate::simd::Simd>(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    cold_codes: &[u8],
    cold_scales: &[u16],
    cold_ids: &[u32],
    full_codes: &[i8],
    full_scales: &[f32],
    kappa: f32,
    mut best: [(f32, u32); MAX_ROWS],
) -> [(f32, u32); MAX_ROWS] {
    let dim = inputs[0].len();
    let groups = dim / GROUP;
    let row_bytes = dim / 2;
    for (i, &tok) in cold_ids.iter().enumerate() {
        let rc = &cold_codes[i * row_bytes..(i + 1) * row_bytes];
        let rs = &cold_scales[i * groups..(i + 1) * groups];
        let mut q_vals = [0.0_f32; MAX_ROWS];
        let mut s_tots = [0.0_f32; MAX_ROWS];
        for (g, &s_bits) in rs.iter().enumerate() {
            let scale = bf16_to_f32(s_bits);
            let base_x = g * GROUP;
            let base_c = g * 32;
            let mut g_acc = [0.0_f32; MAX_ROWS];
            for half in 0..2 {
                let bytes = &rc[base_c + half * 16..base_c + half * 16 + 16];
                let off0 = base_x + half * 32;
                for j in 0..16 {
                    let b = bytes[j];
                    let q0 = ((b & 0x0F) as i32 - 8) as f32;
                    let q1 = ((b >> 4) as i32 - 8) as f32;
                    for (r, &x) in inputs.iter().enumerate() {
                        g_acc[r] = x[off0 + j].mul_add(q0, g_acc[r]);
                        g_acc[r] = x[off0 + 16 + j].mul_add(q1, g_acc[r]);
                    }
                }
            }
            for r in 0..inputs.len() {
                q_vals[r] = g_acc[r].mul_add(scale, q_vals[r]);
                s_tots[r] = scale.mul_add(norms[r][g], s_tots[r]);
            }
        }
        for (r, &x) in inputs.iter().enumerate() {
            let ub = q_vals[r] + kappa.mul_add(s_tots[r], ETA);
            if ub >= best[r].0 {
                let row_idx = tok as usize;
                let exact = unsafe {
                    w8_dot_one_simd::<S>(
                        x,
                        &full_codes[row_idx * dim..(row_idx + 1) * dim],
                        &full_scales[row_idx * groups..(row_idx + 1) * groups],
                    )
                };
                if !exact.is_finite() || exact > best[r].0 || (exact == best[r].0 && tok < best[r].1) {
                    best[r] = (exact, tok);
                }
            }
        }
    }
    best
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn s4_screen_verify_avx2(
    inputs: &[&[f32]],
    norms: &[&[f32]],
    cold_codes: &[u8],
    cold_scales: &[u16],
    cold_ids: &[u32],
    full_codes: &[i8],
    full_scales: &[f32],
    kappa: f32,
    best: [(f32, u32); MAX_ROWS],
) -> [(f32, u32); MAX_ROWS] {
    unsafe {
        s4_screen_verify_simd::<crate::simd::Avx2>(
            inputs,
            norms,
            cold_codes,
            cold_scales,
            cold_ids,
            full_codes,
            full_scales,
            kappa,
            best,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn s4_screen_verify_dispatch(
    isa: Option<VectorIsa>,
    inputs: &[&[f32]],
    norms: &[&[f32]],
    cold_codes: &[u8],
    cold_scales: &[u16],
    cold_ids: &[u32],
    full_codes: &[i8],
    full_scales: &[f32],
    kappa: f32,
    best: [(f32, u32); MAX_ROWS],
) -> [(f32, u32); MAX_ROWS] {
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx512) => s4_screen_verify_avx512(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            #[cfg(target_arch = "x86_64")]
            Some(VectorIsa::Avx2) => s4_screen_verify_avx2(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            #[cfg(target_arch = "aarch64")]
            Some(VectorIsa::Neon) => s4_screen_verify_simd::<crate::simd::Neon>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
            Some(_) => unreachable!(),
            None => s4_screen_verify_simd::<crate::simd::Portable>(
                inputs,
                norms,
                cold_codes,
                cold_scales,
                cold_ids,
                full_codes,
                full_scales,
                kappa,
                best,
            ),
        }
    }
}

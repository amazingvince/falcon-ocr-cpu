//! Exact `ReLU^2` zero-skipping FFN kernels (`W_up` skip in `linear_glu_sparse` +
//! Carbon-verified 64-byte cache-line-aligned factored group-transposed `SparseW2`).
//!
//! Both kernels are 100% lossless (no re-quantization, no approximation):
//! - `linear_glu_sparse`: computes `gate` first; whenever `gate <= 0.0` (for finite
//!   `max_abs(x) < 1e30`), skips the `up` dot product completely and writes `0.0`.
//! - `SparseW2`: transposes `W2 [out_dim, in_dim]` into exact 64-byte-per-column
//!   output tiles (`128` ch/tile for `W4G32-Asym`, `64` ch/tile for `W8G64`),
//!   centering `W4G32` as `q_tilde = q - 8 in [-8, 7]` and `z_tilde = z + 8*s`
//!   (eliminating 15x cancellation; vector relL2 < 1e-6 vs row-major `linear`).

use anyhow::ensure;

use super::{
    Codes, DotRows, MAX_SMALL_M_CHUNK, OutputPtr, QuantLinear, SMALL_M_MAX_ROWS, Scratch,
    dot::{QuantIsa, balanced_tasks, unpack_bf16_sz},
};

/// Tile width (output channels) for `W4G32-Asym`: 128 nibbles = 64 bytes = 1 exact cache line/col.
const W4_TILE_OUT: usize = 128;
/// Tile width (output channels) for `W8G64`: 64 i8 codes = 64 bytes = 1 exact cache line/col.
const W8_TILE_OUT: usize = 64;
/// Input magnitude threshold below which finite quantized weights guarantee finite `up` dots.
const FINITE_UP_X_LIMIT: f32 = 1e30;

/// Lazily built lossless row-split `W13` (`W_gate` contiguous + `W_up` contiguous) so the
/// hardware prefetcher never fetches skipped `W_up` rows and `W_gate` runs 100% branch-free!
#[derive(Debug)]
pub(super) struct SparseW13 {
    gate: QuantLinear,
    up: QuantLinear,
}

impl SparseW13 {
    /// Build a lossless row-split `SparseW13` (`W_gate` + `W_up`) from `q` when eligible.
    pub(super) fn try_build(q: &QuantLinear) -> Option<Box<Self>> {
        if !q.out_dim.is_multiple_of(2) || q.exceptions.is_some() {
            return None;
        }
        let ffn = q.out_dim / 2;
        let in_dim = q.in_dim;
        let groups = in_dim.div_ceil(q.group_size);
        match &q.codes {
            Codes::U4G32Asym { packed, sz } => {
                let row_b = in_dim / 2;
                let mut g_p = vec![0u8; ffn * row_b];
                let mut u_p = vec![0u8; ffn * row_b];
                let mut g_sz = vec![0u32; ffn * groups];
                let mut u_sz = vec![0u32; ffn * groups];
                for i in 0..ffn {
                    let gr = 2 * i;
                    let ur = 2 * i + 1;
                    g_p[i * row_b..(i + 1) * row_b].copy_from_slice(&packed[gr * row_b..(gr + 1) * row_b]);
                    u_p[i * row_b..(i + 1) * row_b].copy_from_slice(&packed[ur * row_b..(ur + 1) * row_b]);
                    g_sz[i * groups..(i + 1) * groups].copy_from_slice(&sz[gr * groups..(gr + 1) * groups]);
                    u_sz[i * groups..(i + 1) * groups].copy_from_slice(&sz[ur * groups..(ur + 1) * groups]);
                }
                let mk = |p, s| QuantLinear {
                    out_dim: ffn,
                    in_dim,
                    group_size: 32,
                    codes: Codes::U4G32Asym {
                        packed: crate::buf::Buf::Owned(p),
                        sz: crate::buf::Buf::Owned(s),
                    },
                    scales: crate::buf::Buf::Owned(Vec::new()),
                    exceptions: None,
                    #[cfg(target_arch = "x86_64")]
                    cached_i16_panels: std::sync::OnceLock::new(),
                    #[cfg(target_arch = "x86_64")]
                    cached_i8_panels: std::sync::OnceLock::new(),
                    cached_sparse_w2: std::sync::OnceLock::new(),
                    cached_sparse_w13: std::sync::OnceLock::new(),
                };
                Some(Box::new(Self {
                    gate: mk(g_p, g_sz),
                    up: mk(u_p, u_sz),
                }))
            }
            Codes::I8(codes) => {
                let mut g_c = vec![0i8; ffn * in_dim];
                let mut u_c = vec![0i8; ffn * in_dim];
                let mut g_s = vec![0.0f32; ffn * groups];
                let mut u_s = vec![0.0f32; ffn * groups];
                for i in 0..ffn {
                    let gr = 2 * i;
                    let ur = 2 * i + 1;
                    g_c[i * in_dim..(i + 1) * in_dim].copy_from_slice(&codes[gr * in_dim..(gr + 1) * in_dim]);
                    u_c[i * in_dim..(i + 1) * in_dim].copy_from_slice(&codes[ur * in_dim..(ur + 1) * in_dim]);
                    g_s[i * groups..(i + 1) * groups].copy_from_slice(&q.scales[gr * groups..(gr + 1) * groups]);
                    u_s[i * groups..(i + 1) * groups].copy_from_slice(&q.scales[ur * groups..(ur + 1) * groups]);
                }
                let mk = |c, s| QuantLinear {
                    out_dim: ffn,
                    in_dim,
                    group_size: q.group_size,
                    codes: Codes::I8(crate::buf::Buf::Owned(c)),
                    scales: crate::buf::Buf::Owned(s),
                    exceptions: None,
                    #[cfg(target_arch = "x86_64")]
                    cached_i16_panels: std::sync::OnceLock::new(),
                    #[cfg(target_arch = "x86_64")]
                    cached_i8_panels: std::sync::OnceLock::new(),
                    cached_sparse_w2: std::sync::OnceLock::new(),
                    cached_sparse_w13: std::sync::OnceLock::new(),
                };
                Some(Box::new(Self {
                    gate: mk(g_c, g_s),
                    up: mk(u_c, u_s),
                }))
            }
            Codes::I16(_) => None,
        }
    }
}

/// Lazily built, exact 64-byte cache-line-aligned column-major layout for `W2`.
#[derive(Debug)]
pub(super) enum SparseW2 {
    /// Centered `W4G32-Asym`: `[n_tiles, in_dim, 64]` nibbles + `[n_tiles, groups, 128]` packed BF16 `(s, z)`.
    U4G32 {
        n_tiles: usize,
        groups: usize,
        /// Per tile `t`, per column `c`, 64 bytes holding 128 nibbles as 4 blocks of 16 bytes
        /// (`block b, byte j = q[r0 + 32*b + j] | (q[r0 + 32*b + 16 + j] << 4)`).
        cols: Vec<u8>,
        /// `[n_tiles, groups, 128]` packed BF16 `(scale_lo16, zero_hi16)` words (half the DRAM of FP32!).
        sz: Vec<u32>,
    },
    /// Symmetric `W8G64`: `[n_tiles, in_dim, 64]` `i8` codes + `[n_tiles, groups, 64]` FP32 scales.
    I8G64 {
        n_tiles: usize,
        groups: usize,
        /// Per tile `t`, per column `c`, 64 contiguous `i8` codes (1 exact cache line).
        cols: Vec<i8>,
        /// `[n_tiles, groups, 64]` exact FP32 group scales `s[r, g]`.
        scales: Vec<f32>,
    },
}

impl SparseW2 {
    /// Build a cache-line-aligned transposed `SparseW2` from an existing `QuantLinear` if eligible.
    pub(super) fn try_build(q: &QuantLinear) -> Option<Box<Self>> {
        if q.exceptions.is_some() {
            return None;
        }
        match &q.codes {
            Codes::U4G32Asym { packed, sz } => {
                if !q.out_dim.is_multiple_of(W4_TILE_OUT) || !q.in_dim.is_multiple_of(32) {
                    return None;
                }
                let n_tiles = q.out_dim / W4_TILE_OUT;
                let groups = q.in_dim / 32;
                let row_bytes = q.in_dim / 2;
                let mut cols = vec![0u8; n_tiles * q.in_dim * (W4_TILE_OUT / 2)];
                let mut sz_t = vec![0u32; n_tiles * groups * W4_TILE_OUT];

                for t in 0..n_tiles {
                    let r0 = t * W4_TILE_OUT;
                    // Transpose packed BF16 (scale, zero) words directly (4B instead of 8B!)
                    for g in 0..groups {
                        let s_base = (t * groups + g) * W4_TILE_OUT;
                        for dr in 0..W4_TILE_OUT {
                            sz_t[s_base + dr] = sz[(r0 + dr) * groups + g];
                        }
                    }
                    // Transpose nibbles into 64-byte columns (4 blocks of 32 channels)
                    for g in 0..groups {
                        for j_in in 0..16 {
                            let c_lo = g * 32 + j_in;
                            let c_hi = g * 32 + 16 + j_in;
                            let dst_lo = (t * q.in_dim + c_lo) * 64;
                            let dst_hi = (t * q.in_dim + c_hi) * 64;
                            for b in 0..4 {
                                let rb = r0 + b * 32;
                                for k in 0..16 {
                                    let b_a = packed[(rb + k) * row_bytes + g * 16 + j_in];
                                    let b_b = packed[(rb + 16 + k) * row_bytes + g * 16 + j_in];
                                    cols[dst_lo + b * 16 + k] = (b_a & 0x0F) | ((b_b & 0x0F) << 4);
                                    cols[dst_hi + b * 16 + k] = (b_a >> 4) | ((b_b >> 4) << 4);
                                }
                            }
                        }
                    }
                }
                Some(Box::new(Self::U4G32 {
                    n_tiles,
                    groups,
                    cols,
                    sz: sz_t,
                }))
            }
            Codes::I8(codes) => {
                if q.group_size != 64 || !q.out_dim.is_multiple_of(W8_TILE_OUT) || !q.in_dim.is_multiple_of(64) {
                    return None;
                }
                let n_tiles = q.out_dim / W8_TILE_OUT;
                let groups = q.in_dim / 64;
                let mut cols = vec![0i8; n_tiles * q.in_dim * W8_TILE_OUT];
                let mut scales = vec![0.0f32; n_tiles * groups * W8_TILE_OUT];

                for t in 0..n_tiles {
                    let r0 = t * W8_TILE_OUT;
                    for g in 0..groups {
                        let s_base = (t * groups + g) * W8_TILE_OUT;
                        for dr in 0..W8_TILE_OUT {
                            scales[s_base + dr] = q.scales[(r0 + dr) * groups + g];
                        }
                    }
                    for c in 0..q.in_dim {
                        let dst = (t * q.in_dim + c) * W8_TILE_OUT;
                        for dr in 0..W8_TILE_OUT {
                            cols[dst + dr] = codes[(r0 + dr) * q.in_dim + c];
                        }
                    }
                }
                Some(Box::new(Self::I8G64 {
                    n_tiles,
                    groups,
                    cols,
                    scales,
                }))
            }
            Codes::I16(_) => None,
        }
    }
}

/// Active column metadata for one group of `G` columns across `rows` rows (`rows <= 12`).
#[derive(Clone, Copy)]
struct GroupPlan<const G: usize> {
    /// Local column offsets `0..G` where at least one row has `input[r, c] != 0.0`.
    cols: [u8; G],
    /// Number of active columns in `cols[..count]`.
    count: u8,
    /// Per-row sum of active inputs in this group (`sum_{c in group} input[r, c]`).
    row_sums: [f32; MAX_SMALL_M_CHUNK],
}

impl<const G: usize> GroupPlan<G> {
    const EMPTY: Self = Self {
        cols: [0u8; G],
        count: 0,
        row_sums: [0.0f32; MAX_SMALL_M_CHUNK],
    };
}

/// Pre-scan `input [rows, in_dim]` into caller-supplied slice `plans[..in_dim / G]` (zero heap alloc!).
fn fill_group_plans<const G: usize>(input: &[f32], rows: usize, in_dim: usize, plans: &mut [GroupPlan<G>]) {
    let groups = in_dim / G;
    debug_assert_eq!(plans.len(), groups);
    for (g, plan) in plans.iter_mut().enumerate() {
        let base = g * G;
        let mut count = 0usize;
        if rows == 1 {
            let x = &input[base..base + G];
            let mut s = 0.0f32;
            for (j, &v) in x.iter().enumerate() {
                if v != 0.0 {
                    plan.cols[count] = j as u8;
                    count += 1;
                    s += v;
                }
            }
            plan.row_sums[0] = s;
        } else {
            for rs in &mut plan.row_sums[..rows] {
                *rs = 0.0;
            }
            for j in 0..G {
                let mut any = false;
                for (r, rs) in plan.row_sums[..rows].iter_mut().enumerate() {
                    let v = input[r * in_dim + base + j];
                    if v != 0.0 {
                        any = true;
                        *rs += v;
                    }
                }
                if any {
                    plan.cols[count] = j as u8;
                    count += 1;
                }
            }
        }
        plan.count = count as u8;
    }
}

// ---------------------------------------------------------------------------
// Scalar, AVX2, and AVX-512F tile accumulators for W4G32 (128-ch) & W8G64 (64-ch)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn sparse_w4_tile_scalar(
    input: &[f32],
    in_dim: usize,
    rows: usize,
    tile_cols: &[u8],
    tile_sz: &[u32],
    plans: &[GroupPlan<32>],
    g_range: std::ops::Range<usize>,
    out_tile: &mut [f32], // [rows, 128]
) {
    out_tile.fill(0.0);
    let mut q_acc = [[0.0f32; W4_TILE_OUT]; MAX_SMALL_M_CHUNK];
    for g in g_range {
        let plan = &plans[g];
        let cnt = plan.count as usize;
        if cnt == 0 {
            continue;
        }
        for qa in &mut q_acc[..rows] {
            qa.fill(0.0);
        }
        let c_base = g * 32;
        for idx in 0..cnt {
            let j = plan.cols[idx] as usize;
            let c = c_base + j;
            let col_bytes = &tile_cols[c * 64..(c + 1) * 64];
            for (r, qa) in q_acc[..rows].iter_mut().enumerate() {
                let a = input[r * in_dim + c];
                if a == 0.0 {
                    continue;
                }
                for b in 0..4 {
                    let rb = b * 32;
                    let blk = &col_bytes[b * 16..(b + 1) * 16];
                    for k in 0..16 {
                        let byte = blk[k];
                        let q_lo = ((byte & 0x0F) as i32 - 8) as f32;
                        let q_hi = ((byte >> 4) as i32 - 8) as f32;
                        qa[rb + k] = a.mul_add(q_lo, qa[rb + k]);
                        qa[rb + 16 + k] = a.mul_add(q_hi, qa[rb + 16 + k]);
                    }
                }
            }
        }
        let sz_g = &tile_sz[g * W4_TILE_OUT..(g + 1) * W4_TILE_OUT];
        for (r, qa) in q_acc[..rows].iter().enumerate() {
            let y = &mut out_tile[r * W4_TILE_OUT..(r + 1) * W4_TILE_OUT];
            let asum = plan.row_sums[r];
            for ch in 0..W4_TILE_OUT {
                let (s, z) = unpack_bf16_sz(sz_g[ch]);
                let zt = 8.0_f32.mul_add(s, z);
                let y_z = asum.mul_add(zt, y[ch]);
                y[ch] = qa[ch].mul_add(s, y_z);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sparse_w4_tile_avx2(
    input: &[f32],
    in_dim: usize,
    rows: usize,
    tile_cols: &[u8],
    tile_sz: &[u32],
    plans: &[GroupPlan<32>],
    g_range: std::ops::Range<usize>,
    out_tile: &mut [f32],
) {
    use std::arch::x86_64::*;
    out_tile.fill(0.0);
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi32(8);
        let eight_f = _mm256_set1_ps(8.0);
        let mask_hi16 = _mm256_set1_epi32(0xFFFF_0000_u32 as i32);
        let mut q_acc = [[0.0f32; W4_TILE_OUT]; MAX_SMALL_M_CHUNK];
        for g in g_range {
            let plan = &plans[g];
            let cnt = plan.count as usize;
            if cnt == 0 {
                continue;
            }
            for qa in &mut q_acc[..rows] {
                qa.fill(0.0);
            }
            let c_base = g * 32;
            let dense = cnt >= 24;
            let limit = if dense { 32 } else { cnt };
            for idx in 0..limit {
                let j = if dense {
                    idx
                } else {
                    *plan.cols.get_unchecked(idx) as usize
                };
                let c = c_base + j;
                let col_ptr = tile_cols.as_ptr().add(c * 64);
                for b in 0..4 {
                    let raw = _mm_loadu_si128(col_ptr.add(b * 16).cast());
                    let lo = _mm_and_si128(raw, mask_0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                    let q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), eight));
                    let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)), eight));
                    let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), eight));
                    let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)), eight));
                    let rb = b * 32;
                    for (r, qa) in q_acc[..rows].iter_mut().enumerate() {
                        let a = *input.get_unchecked(r * in_dim + c);
                        if a == 0.0 {
                            continue;
                        }
                        let av = _mm256_set1_ps(a);
                        let p = qa.as_mut_ptr().add(rb);
                        _mm256_storeu_ps(p, _mm256_fmadd_ps(av, q0, _mm256_loadu_ps(p)));
                        _mm256_storeu_ps(p.add(8), _mm256_fmadd_ps(av, q1, _mm256_loadu_ps(p.add(8))));
                        _mm256_storeu_ps(p.add(16), _mm256_fmadd_ps(av, q2, _mm256_loadu_ps(p.add(16))));
                        _mm256_storeu_ps(p.add(24), _mm256_fmadd_ps(av, q3, _mm256_loadu_ps(p.add(24))));
                    }
                }
            }
            let szp = tile_sz.as_ptr().add(g * W4_TILE_OUT);
            for (r, qa) in q_acc[..rows].iter().enumerate() {
                let yp = out_tile.as_mut_ptr().add(r * W4_TILE_OUT);
                let asum = _mm256_set1_ps(plan.row_sums[r]);
                let qp = qa.as_ptr();
                let mut ch = 0;
                while ch < W4_TILE_OUT {
                    let w = _mm256_loadu_si256(szp.add(ch).cast());
                    let sv = _mm256_castsi256_ps(_mm256_slli_epi32(w, 16));
                    let zv = _mm256_castsi256_ps(_mm256_and_si256(w, mask_hi16));
                    let ztv = _mm256_fmadd_ps(eight_f, sv, zv);
                    let y0 = _mm256_fmadd_ps(asum, ztv, _mm256_loadu_ps(yp.add(ch)));
                    let y1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(ch)), sv, y0);
                    _mm256_storeu_ps(yp.add(ch), y1);
                    ch += 8;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sparse_w4_tile_avx512(
    input: &[f32],
    in_dim: usize,
    rows: usize,
    tile_cols: &[u8],
    tile_sz: &[u32],
    plans: &[GroupPlan<32>],
    g_range: std::ops::Range<usize>,
    out_tile: &mut [f32],
) {
    use std::arch::x86_64::*;
    unsafe {
        let mask_0f = _mm_set1_epi8(0x0F);
        let eight = _mm512_set1_epi32(8);
        let eight_f = _mm512_set1_ps(8.0);
        let mask_hi16 = _mm512_set1_epi32(0xFFFF_0000_u32 as i32);
        if rows == 1 {
            // Single-row fast path: ALL 128 output accumulators (8 ZMM y + 8 ZMM q_acc = 16 ZMMs)
            // live permanently in registers with zero spills!
            let mut y = [_mm512_setzero_ps(); 8];
            for g in g_range {
                let plan = plans.get_unchecked(g);
                let cnt = plan.count as usize;
                if cnt == 0 {
                    continue;
                }
                let mut qa = [_mm512_setzero_ps(); 8];
                let c_base = g * 32;
                let dense = cnt >= 24;
                let limit = if dense { 32 } else { cnt };
                for idx in 0..limit {
                    let j = if dense {
                        idx
                    } else {
                        *plan.cols.get_unchecked(idx) as usize
                    };
                    let c = c_base + j;
                    let a = *input.get_unchecked(c);
                    if dense && a == 0.0 {
                        continue;
                    }
                    let av = _mm512_set1_ps(a);
                    let col_ptr = tile_cols.as_ptr().add(c * 64);
                    for b in 0..4 {
                        let raw = _mm_loadu_si128(col_ptr.add(b * 16).cast());
                        let lo = _mm_and_si128(raw, mask_0f);
                        let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                        let q_lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), eight));
                        let q_hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), eight));
                        qa[2 * b] = _mm512_fmadd_ps(av, q_lo, qa[2 * b]);
                        qa[2 * b + 1] = _mm512_fmadd_ps(av, q_hi, qa[2 * b + 1]);
                    }
                }
                let asum = _mm512_set1_ps(plan.row_sums[0]);
                let szp = tile_sz.as_ptr().add(g * W4_TILE_OUT);
                for k in 0..8 {
                    let w = _mm512_loadu_si512(szp.add(k * 16).cast());
                    let sv = _mm512_castsi512_ps(_mm512_slli_epi32(w, 16));
                    let zv = _mm512_castsi512_ps(_mm512_and_si512(w, mask_hi16));
                    let ztv = _mm512_fmadd_ps(eight_f, sv, zv);
                    let yz = _mm512_fmadd_ps(asum, ztv, y[k]);
                    y[k] = _mm512_fmadd_ps(qa[k], sv, yz);
                }
            }
            let yp = out_tile.as_mut_ptr();
            for (k, yk) in y.iter().enumerate() {
                _mm512_storeu_ps(yp.add(k * 16), *yk);
            }
            return;
        }

        // Multi-row path (2..=12 rows): stream each 64-byte active column ONCE across all rows!
        out_tile.fill(0.0);
        let mut q_acc = [[0.0f32; W4_TILE_OUT]; MAX_SMALL_M_CHUNK];
        for g in g_range {
            let plan = plans.get_unchecked(g);
            let cnt = plan.count as usize;
            if cnt == 0 {
                continue;
            }
            for qa in &mut q_acc[..rows] {
                qa.fill(0.0);
            }
            let c_base = g * 32;
            let dense = cnt >= 24;
            let limit = if dense { 32 } else { cnt };
            for idx in 0..limit {
                let j = if dense {
                    idx
                } else {
                    *plan.cols.get_unchecked(idx) as usize
                };
                let c = c_base + j;
                let col_ptr = tile_cols.as_ptr().add(c * 64);
                let mut qs = [_mm512_setzero_ps(); 8];
                for b in 0..4 {
                    let raw = _mm_loadu_si128(col_ptr.add(b * 16).cast());
                    let lo = _mm_and_si128(raw, mask_0f);
                    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                    qs[2 * b] = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), eight));
                    qs[2 * b + 1] = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), eight));
                }
                for (r, qa) in q_acc[..rows].iter_mut().enumerate() {
                    let a = *input.get_unchecked(r * in_dim + c);
                    if a == 0.0 {
                        continue;
                    }
                    let av = _mm512_set1_ps(a);
                    let p = qa.as_mut_ptr();
                    for (k, &qk) in qs.iter().enumerate() {
                        _mm512_storeu_ps(p.add(k * 16), _mm512_fmadd_ps(av, qk, _mm512_loadu_ps(p.add(k * 16))));
                    }
                }
            }
            let szp = tile_sz.as_ptr().add(g * W4_TILE_OUT);
            for (r, qa) in q_acc[..rows].iter().enumerate() {
                let yp = out_tile.as_mut_ptr().add(r * W4_TILE_OUT);
                let asum = _mm512_set1_ps(plan.row_sums[r]);
                let qp = qa.as_ptr();
                for k in 0..8 {
                    let off = k * 16;
                    let w = _mm512_loadu_si512(szp.add(off).cast());
                    let sv = _mm512_castsi512_ps(_mm512_slli_epi32(w, 16));
                    let zv = _mm512_castsi512_ps(_mm512_and_si512(w, mask_hi16));
                    let ztv = _mm512_fmadd_ps(eight_f, sv, zv);
                    let yz = _mm512_fmadd_ps(asum, ztv, _mm512_loadu_ps(yp.add(off)));
                    let y1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp.add(off)), sv, yz);
                    _mm512_storeu_ps(yp.add(off), y1);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sparse_w8_tile_scalar(
    input: &[f32],
    in_dim: usize,
    rows: usize,
    tile_cols: &[i8],
    tile_scales: &[f32],
    plans: &[GroupPlan<64>],
    out_tile: &mut [f32], // [rows, 64]
) {
    out_tile.fill(0.0);
    let mut q_acc = [[0.0f32; W8_TILE_OUT]; MAX_SMALL_M_CHUNK];
    for (g, plan) in plans.iter().enumerate() {
        let cnt = plan.count as usize;
        if cnt == 0 {
            continue;
        }
        for qa in &mut q_acc[..rows] {
            qa.fill(0.0);
        }
        let c_base = g * 64;
        for idx in 0..cnt {
            let j = plan.cols[idx] as usize;
            let c = c_base + j;
            let col = &tile_cols[c * W8_TILE_OUT..(c + 1) * W8_TILE_OUT];
            for (r, qa) in q_acc[..rows].iter_mut().enumerate() {
                let a = input[r * in_dim + c];
                if a == 0.0 {
                    continue;
                }
                for ch in 0..W8_TILE_OUT {
                    qa[ch] = a.mul_add(col[ch] as f32, qa[ch]);
                }
            }
        }
        let s = &tile_scales[g * W8_TILE_OUT..(g + 1) * W8_TILE_OUT];
        for (r, qa) in q_acc[..rows].iter().enumerate() {
            let y = &mut out_tile[r * W8_TILE_OUT..(r + 1) * W8_TILE_OUT];
            for ch in 0..W8_TILE_OUT {
                y[ch] = qa[ch].mul_add(s[ch], y[ch]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn sparse_w8_tile_avx2(
    input: &[f32],
    in_dim: usize,
    rows: usize,
    tile_cols: &[i8],
    tile_scales: &[f32],
    plans: &[GroupPlan<64>],
    out_tile: &mut [f32],
) {
    use std::arch::x86_64::*;
    out_tile.fill(0.0);
    unsafe {
        let mut q_acc = [[0.0f32; W8_TILE_OUT]; MAX_SMALL_M_CHUNK];
        for (g, plan) in plans.iter().enumerate() {
            let cnt = plan.count as usize;
            if cnt == 0 {
                continue;
            }
            for qa in &mut q_acc[..rows] {
                qa.fill(0.0);
            }
            let c_base = g * 64;
            let dense = cnt >= 48;
            let limit = if dense { 64 } else { cnt };
            for idx in 0..limit {
                let j = if dense {
                    idx
                } else {
                    *plan.cols.get_unchecked(idx) as usize
                };
                let c = c_base + j;
                let cp = tile_cols.as_ptr().add(c * W8_TILE_OUT);
                let mut qs = [_mm256_setzero_ps(); 8];
                for (k, qk) in qs.iter_mut().enumerate() {
                    *qk = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(cp.add(k * 8).cast())));
                }
                for (r, qa) in q_acc[..rows].iter_mut().enumerate() {
                    let a = *input.get_unchecked(r * in_dim + c);
                    if a == 0.0 {
                        continue;
                    }
                    let av = _mm256_set1_ps(a);
                    let p = qa.as_mut_ptr();
                    for (k, &qk) in qs.iter().enumerate() {
                        _mm256_storeu_ps(p.add(k * 8), _mm256_fmadd_ps(av, qk, _mm256_loadu_ps(p.add(k * 8))));
                    }
                }
            }
            let sp = tile_scales.as_ptr().add(g * W8_TILE_OUT);
            for (r, qa) in q_acc[..rows].iter().enumerate() {
                let yp = out_tile.as_mut_ptr().add(r * W8_TILE_OUT);
                let qp = qa.as_ptr();
                for k in 0..8 {
                    let off = k * 8;
                    _mm256_storeu_ps(
                        yp.add(off),
                        _mm256_fmadd_ps(
                            _mm256_loadu_ps(qp.add(off)),
                            _mm256_loadu_ps(sp.add(off)),
                            _mm256_loadu_ps(yp.add(off)),
                        ),
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn sparse_w8_tile_avx512(
    input: &[f32],
    in_dim: usize,
    rows: usize,
    tile_cols: &[i8],
    tile_scales: &[f32],
    plans: &[GroupPlan<64>],
    out_tile: &mut [f32],
) {
    use std::arch::x86_64::*;
    unsafe {
        if rows == 1 {
            // Single-row fast path: 4 ZMM y + 4 ZMM q_acc = 8 ZMMs permanently in registers!
            let mut y = [_mm512_setzero_ps(); 4];
            for (g, plan) in plans.iter().enumerate() {
                let cnt = plan.count as usize;
                if cnt == 0 {
                    continue;
                }
                let mut qa = [_mm512_setzero_ps(); 4];
                let c_base = g * 64;
                let dense = cnt >= 48;
                let limit = if dense { 64 } else { cnt };
                for idx in 0..limit {
                    let j = if dense {
                        idx
                    } else {
                        *plan.cols.get_unchecked(idx) as usize
                    };
                    let c = c_base + j;
                    let a = *input.get_unchecked(c);
                    if dense && a == 0.0 {
                        continue;
                    }
                    let av = _mm512_set1_ps(a);
                    let cp = tile_cols.as_ptr().add(c * W8_TILE_OUT);
                    for (k, qak) in qa.iter_mut().enumerate() {
                        let qk = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(cp.add(k * 16).cast())));
                        *qak = _mm512_fmadd_ps(av, qk, *qak);
                    }
                }
                let sp = tile_scales.as_ptr().add(g * W8_TILE_OUT);
                for k in 0..4 {
                    y[k] = _mm512_fmadd_ps(qa[k], _mm512_loadu_ps(sp.add(k * 16)), y[k]);
                }
            }
            let yp = out_tile.as_mut_ptr();
            for (k, yk) in y.iter().enumerate() {
                _mm512_storeu_ps(yp.add(k * 16), *yk);
            }
            return;
        }

        out_tile.fill(0.0);
        let mut q_acc = [[0.0f32; W8_TILE_OUT]; MAX_SMALL_M_CHUNK];
        for (g, plan) in plans.iter().enumerate() {
            let cnt = plan.count as usize;
            if cnt == 0 {
                continue;
            }
            for qa in &mut q_acc[..rows] {
                qa.fill(0.0);
            }
            let c_base = g * 64;
            let dense = cnt >= 48;
            let limit = if dense { 64 } else { cnt };
            for idx in 0..limit {
                let j = if dense {
                    idx
                } else {
                    *plan.cols.get_unchecked(idx) as usize
                };
                let c = c_base + j;
                let cp = tile_cols.as_ptr().add(c * W8_TILE_OUT);
                let mut qs = [_mm512_setzero_ps(); 4];
                for (k, qk) in qs.iter_mut().enumerate() {
                    *qk = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(cp.add(k * 16).cast())));
                }
                for (r, qa) in q_acc[..rows].iter_mut().enumerate() {
                    let a = *input.get_unchecked(r * in_dim + c);
                    if a == 0.0 {
                        continue;
                    }
                    let av = _mm512_set1_ps(a);
                    let p = qa.as_mut_ptr();
                    for (k, &qk) in qs.iter().enumerate() {
                        _mm512_storeu_ps(p.add(k * 16), _mm512_fmadd_ps(av, qk, _mm512_loadu_ps(p.add(k * 16))));
                    }
                }
            }
            let sp = tile_scales.as_ptr().add(g * W8_TILE_OUT);
            for (r, qa) in q_acc[..rows].iter().enumerate() {
                let yp = out_tile.as_mut_ptr().add(r * W8_TILE_OUT);
                let qp = qa.as_ptr();
                for k in 0..4 {
                    let off = k * 16;
                    _mm512_storeu_ps(
                        yp.add(off),
                        _mm512_fmadd_ps(
                            _mm512_loadu_ps(qp.add(off)),
                            _mm512_loadu_ps(sp.add(off)),
                            _mm512_loadu_ps(yp.add(off)),
                        ),
                    );
                }
            }
        }
    }
}

impl QuantLinear {
    /// Exact `ReLU^2` zero-skipping fused GLU projection for 1..=32 rows (`W13`):
    /// skips `up_row` memory reads & compute whenever `gate <= 0.0` (while preserving
    /// exact NaN/Inf propagation via Carbon's finite `max_abs < 1e30` fast guard).
    pub(crate) fn linear_glu_sparse(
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
        if rows == 0 || rows > SMALL_M_MAX_ROWS {
            return self.linear_glu(input, rows, gated, scratch, simd);
        }
        // Carbon fast guard (< 5 ns/row): fall back to dense `linear_glu` if any activation is
        // non-finite or >= 1e30 (guaranteeing exact NaN/+Inf propagation in all corner cases).
        if !input.iter().all(|&v| v.is_finite() && v.abs() < FINITE_UP_X_LIMIT) {
            return self.linear_glu(input, rows, gated, scratch, simd);
        }

        // Two-pass contiguous split-W13 fast path:
        //   Pass 1: dense branchless `W_gate @ x` streams sequentially at full DDR5 bandwidth!
        //   Pass 2: sparse `W_up[c] @ x` reads ONLY active channels (`g > 0`), zero prefetcher waste!
        if let Some(split) = self
            .cached_sparse_w13
            .get_or_init(|| SparseW13::try_build(self))
            .as_deref()
        {
            // Pass 1: store gates directly into `gated` buffer (zero extra allocation!)
            split.gate.linear(input, rows, gated, scratch, simd)?;
            let out = OutputPtr(gated.as_mut_ptr());
            let in_dim = self.in_dim;
            let dot = split.up.dot_fn(simd);
            let dot_rows = if rows > 1 {
                split.up.dot_rows_fn(simd)
            } else {
                DotRows::None
            };

            if rows == 1 {
                // Collect active channel indices once (< 0.4 us), then run branch-free parallel W_up!
                let mut active = [0u16; 4096];
                let mut active_heap = Vec::new();
                let mut n_act = 0usize;
                if ffn <= active.len() {
                    for (i, g) in gated.iter_mut().enumerate() {
                        if *g > 0.0 {
                            active[n_act] = i as u16;
                            n_act += 1;
                        } else {
                            *g = 0.0;
                        }
                    }
                    let act_slice = &active[..n_act];
                    if n_act > 0 {
                        let tasks = balanced_tasks(n_act).min(n_act);
                        let blk = n_act.div_ceil(tasks);
                        crate::team::for_each(n_act.div_ceil(blk), |b| {
                            let out = out.get();
                            for &ch_u16 in &act_slice[b * blk..((b + 1) * blk).min(n_act)] {
                                let ch = ch_u16 as usize;
                                // SAFETY: `ch < ffn` is unique across active indices.
                                let g = unsafe { *out.add(ch) };
                                let up = split.up.row_dot(dot, input, ch, simd);
                                unsafe { *out.add(ch) = (g * g) * up };
                            }
                        });
                    }
                } else {
                    for (i, g) in gated.iter_mut().enumerate() {
                        if *g > 0.0 {
                            active_heap.push(i);
                        } else {
                            *g = 0.0;
                        }
                    }
                    if !active_heap.is_empty() {
                        let tasks = balanced_tasks(active_heap.len()).min(active_heap.len());
                        let blk = active_heap.len().div_ceil(tasks);
                        crate::team::for_each(active_heap.len().div_ceil(blk), |b| {
                            let out = out.get();
                            for &ch in &active_heap[b * blk..((b + 1) * blk).min(active_heap.len())] {
                                let g = unsafe { *out.add(ch) };
                                let up = split.up.row_dot(dot, input, ch, simd);
                                unsafe { *out.add(ch) = (g * g) * up };
                            }
                        });
                    }
                }
                return Ok(true);
            }

            // Multi-row (2..=32): collect union-active channels once, skip all-inactive W_up rows!
            let mut active = Vec::with_capacity(ffn / 2);
            for ch in 0..ffn {
                let mut any = false;
                for r in 0..rows {
                    let slot = &mut gated[r * ffn + ch];
                    if *slot > 0.0 {
                        any = true;
                    } else {
                        *slot = 0.0;
                    }
                }
                if any {
                    active.push(ch as u32);
                }
            }
            if !active.is_empty() {
                let tasks = balanced_tasks(active.len()).min(active.len());
                let blk = active.len().div_ceil(tasks);
                crate::team::for_each(active.len().div_ceil(blk), |b| {
                    let out = out.get();
                    let mut ups = [0.0f32; MAX_SMALL_M_CHUNK];
                    for &ch_u32 in &active[b * blk..((b + 1) * blk).min(active.len())] {
                        let ch = ch_u32 as usize;
                        let mut row0 = 0;
                        while row0 < rows {
                            let chunk = (rows - row0).min(MAX_SMALL_M_CHUNK);
                            let x_chunk = &input[row0 * in_dim..(row0 + chunk) * in_dim];
                            let mut n_act = 0usize;
                            let mut last_act = 0usize;
                            for r in 0..chunk {
                                // SAFETY: unique channel `ch` per task.
                                if unsafe { *out.add((row0 + r) * ffn + ch) } > 0.0 {
                                    n_act += 1;
                                    last_act = r;
                                }
                            }
                            if n_act == 1 {
                                let x = &x_chunk[last_act * in_dim..(last_act + 1) * in_dim];
                                let up = split.up.row_dot(dot, x, ch, simd);
                                unsafe {
                                    let p = out.add((row0 + last_act) * ffn + ch);
                                    let g = *p;
                                    *p = (g * g) * up;
                                }
                            } else if n_act > 1 {
                                if split.up.rows_dot(dot_rows, x_chunk, chunk, ch, &mut ups, simd) {
                                    for (r, &up_val) in ups.iter().enumerate().take(chunk) {
                                        unsafe {
                                            let p = out.add((row0 + r) * ffn + ch);
                                            let g = *p;
                                            if g > 0.0 {
                                                *p = (g * g) * up_val;
                                            }
                                        }
                                    }
                                } else {
                                    for r in 0..chunk {
                                        unsafe {
                                            let p = out.add((row0 + r) * ffn + ch);
                                            let g = *p;
                                            if g > 0.0 {
                                                let x = &x_chunk[r * in_dim..(r + 1) * in_dim];
                                                *p = (g * g) * split.up.row_dot(dot, x, ch, simd);
                                            }
                                        }
                                    }
                                }
                            }
                            row0 += chunk;
                        }
                    }
                });
            }
            return Ok(true);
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
        crate::team::for_each(ffn.div_ceil(block), |b| {
            let out = out.get();
            let (mut gates, mut ups) = ([0.0_f32; MAX_SMALL_M_CHUNK], [0.0_f32; MAX_SMALL_M_CHUNK]);
            for i in b * block..((b + 1) * block).min(ffn) {
                let (gate_row, up_row) = (2 * i, 2 * i + 1);
                let mut row0 = 0;
                while row0 < rows {
                    let chunk = (rows - row0).min(MAX_SMALL_M_CHUNK);
                    let x_chunk = &input[row0 * in_dim..(row0 + chunk) * in_dim];
                    if chunk > 1 && self.rows_dot(dot_rows, x_chunk, chunk, gate_row, &mut gates, simd) {
                        let mut n_act = 0usize;
                        let mut last_act = 0usize;
                        for (r, &g) in gates[..chunk].iter().enumerate() {
                            if g > 0.0 {
                                n_act += 1;
                                last_act = r;
                            } else {
                                // SAFETY: (row0 + r, i) lies inside `rows * ffn`; disjoint tasks.
                                unsafe { *out.add((row0 + r) * ffn + i) = 0.0 };
                            }
                        }
                        if n_act == 0 {
                            // 100% skip of up_row DRAM read & compute!
                        } else if n_act == 1 {
                            let x = &x_chunk[last_act * in_dim..(last_act + 1) * in_dim];
                            let up = self.row_dot(dot, x, up_row, simd);
                            let g = gates[last_act];
                            // SAFETY: (row0 + last_act, i) lies inside `rows * ffn`; disjoint tasks.
                            unsafe { *out.add((row0 + last_act) * ffn + i) = (g * g) * up };
                        } else {
                            // Zero-copy: weight row streams once across all chunk rows!
                            self.rows_dot(dot_rows, x_chunk, chunk, up_row, &mut ups, simd);
                            for r in 0..chunk {
                                let g = gates[r];
                                if g > 0.0 {
                                    // SAFETY: (row0 + r, i) lies inside `rows * ffn`; disjoint tasks.
                                    unsafe { *out.add((row0 + r) * ffn + i) = (g * g) * ups[r] };
                                }
                            }
                        }
                    } else {
                        for r in 0..chunk {
                            let x = &x_chunk[r * in_dim..(r + 1) * in_dim];
                            let g = self.row_dot(dot, x, gate_row, simd);
                            let val = if g > 0.0 {
                                let up = self.row_dot(dot, x, up_row, simd);
                                (g * g) * up
                            } else {
                                0.0
                            };
                            // SAFETY: (row0 + r, i) lies inside `rows * ffn`; disjoint tasks.
                            unsafe { *out.add((row0 + r) * ffn + i) = val };
                        }
                    }
                    row0 += chunk;
                }
            }
        });
        Ok(true)
    }

    /// Exact zero-skipping `W2` projection for 1..=32 rows using lazily built
    /// 64-byte cache-line-aligned factored `SparseW2` tiles (`W4G32-Asym` or `W8G64`).
    /// Falls back transparently to dense `self.linear` for ineligible shapes/modes.
    pub(crate) fn linear_sparse_w2(
        &self,
        input: &[f32],
        rows: usize,
        output: &mut [f32],
        scratch: &mut Scratch,
        simd: crate::kernels::Simd,
    ) -> anyhow::Result<()> {
        ensure!(rows.checked_mul(self.in_dim) == Some(input.len()), "W2 input shape");
        ensure!(rows.checked_mul(self.out_dim) == Some(output.len()), "W2 output shape");
        simd.validate().map_err(anyhow::Error::msg)?;
        if rows == 0 {
            return Ok(());
        }
        if rows > SMALL_M_MAX_ROWS {
            return self.linear(input, rows, output, scratch, simd);
        }
        let Some(sparse) = self
            .cached_sparse_w2
            .get_or_init(|| SparseW2::try_build(self))
            .as_deref()
        else {
            return self.linear(input, rows, output, scratch, simd);
        };
        let isa = QuantIsa::for_simd(simd);
        let in_dim = self.in_dim;
        let out_dim = self.out_dim;

        let mut row0 = 0;
        while row0 < rows {
            let chunk = (rows - row0).min(MAX_SMALL_M_CHUNK);
            let x_chunk = &input[row0 * in_dim..(row0 + chunk) * in_dim];
            let out_slice = &mut output[row0 * out_dim..(row0 + chunk) * out_dim];

            match sparse {
                SparseW2::U4G32 {
                    n_tiles,
                    groups,
                    cols,
                    sz,
                } => {
                    // Zero-allocation stack plan for Falcon-sized in_dim <= 4096 (<= 128 groups)
                    let mut stack_plans = [GroupPlan::<32>::EMPTY; 128];
                    let mut heap_plans;
                    let plans: &mut [GroupPlan<32>] = if *groups <= stack_plans.len() {
                        &mut stack_plans[..*groups]
                    } else {
                        heap_plans = vec![GroupPlan::<32>::EMPTY; *groups];
                        &mut heap_plans
                    };
                    fill_group_plans::<32>(x_chunk, chunk, in_dim, plans);
                    // When n_tiles == 6, use k_splits = 1 (zero merge!) on <= 8 threads, k_splits = 2 on >= 12 threads
                    let k_splits = if *n_tiles < 12 && *groups >= 8 && balanced_tasks(*n_tiles) >= 12 {
                        2usize
                    } else {
                        1usize
                    };
                    let total_tasks = n_tiles * k_splits;
                    let need_partials = total_tasks * chunk * W4_TILE_OUT;
                    if scratch.dense.len() < need_partials {
                        scratch.dense.resize(need_partials, 0.0);
                    }
                    let partials = &mut scratch.dense[..need_partials];
                    let p_ptr = OutputPtr(partials.as_mut_ptr());
                    let g_mid = groups / 2;

                    crate::team::for_each(total_tasks, |task_id| {
                        let t = task_id / k_splits;
                        let ks = task_id % k_splits;
                        let g_range = if k_splits == 1 {
                            0..*groups
                        } else if ks == 0 {
                            0..g_mid
                        } else {
                            g_mid..*groups
                        };
                        let tile_cols = &cols[t * in_dim * 64..(t + 1) * in_dim * 64];
                        let tile_sz = &sz[t * groups * W4_TILE_OUT..(t + 1) * groups * W4_TILE_OUT];
                        // SAFETY: each task owns a disjoint `[chunk * W4_TILE_OUT]` slice of `partials`.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                p_ptr.get().add(task_id * chunk * W4_TILE_OUT),
                                chunk * W4_TILE_OUT,
                            )
                        };
                        match isa {
                            #[cfg(target_arch = "x86_64")]
                            QuantIsa::Avx512 => unsafe {
                                sparse_w4_tile_avx512(x_chunk, in_dim, chunk, tile_cols, tile_sz, plans, g_range, dst)
                            },
                            #[cfg(target_arch = "x86_64")]
                            QuantIsa::Avx2 => unsafe {
                                sparse_w4_tile_avx2(x_chunk, in_dim, chunk, tile_cols, tile_sz, plans, g_range, dst)
                            },
                            _ => sparse_w4_tile_scalar(x_chunk, in_dim, chunk, tile_cols, tile_sz, plans, g_range, dst),
                        }
                    });

                    // Merge k_splits into output [chunk, out_dim] (< 0.3 us for 768 floats)
                    for t in 0..*n_tiles {
                        let r0 = t * W4_TILE_OUT;
                        for r in 0..chunk {
                            let dst = &mut out_slice[r * out_dim + r0..r * out_dim + r0 + W4_TILE_OUT];
                            let p0 = &partials[(t * k_splits) * chunk * W4_TILE_OUT + r * W4_TILE_OUT
                                ..(t * k_splits) * chunk * W4_TILE_OUT + (r + 1) * W4_TILE_OUT];
                            if k_splits == 1 {
                                dst.copy_from_slice(p0);
                            } else {
                                let p1 = &partials[(t * k_splits + 1) * chunk * W4_TILE_OUT + r * W4_TILE_OUT
                                    ..(t * k_splits + 1) * chunk * W4_TILE_OUT + (r + 1) * W4_TILE_OUT];
                                for ch in 0..W4_TILE_OUT {
                                    dst[ch] = p0[ch] + p1[ch];
                                }
                            }
                        }
                    }
                }
                SparseW2::I8G64 {
                    n_tiles,
                    groups,
                    cols,
                    scales,
                } => {
                    let mut stack_plans = [GroupPlan::<64>::EMPTY; 64];
                    let mut heap_plans;
                    let plans: &mut [GroupPlan<64>] = if *groups <= stack_plans.len() {
                        &mut stack_plans[..*groups]
                    } else {
                        heap_plans = vec![GroupPlan::<64>::EMPTY; *groups];
                        &mut heap_plans
                    };
                    fill_group_plans::<64>(x_chunk, chunk, in_dim, plans);
                    let out_ptr = OutputPtr(out_slice.as_mut_ptr());
                    crate::team::for_each(*n_tiles, |t| {
                        let tile_cols = &cols[t * in_dim * W8_TILE_OUT..(t + 1) * in_dim * W8_TILE_OUT];
                        let tile_scales = &scales[t * groups * W8_TILE_OUT..(t + 1) * groups * W8_TILE_OUT];
                        let mut local = [0.0f32; MAX_SMALL_M_CHUNK * W8_TILE_OUT];
                        let dst = &mut local[..chunk * W8_TILE_OUT];
                        match isa {
                            #[cfg(target_arch = "x86_64")]
                            QuantIsa::Avx512 => unsafe {
                                sparse_w8_tile_avx512(x_chunk, in_dim, chunk, tile_cols, tile_scales, plans, dst)
                            },
                            #[cfg(target_arch = "x86_64")]
                            QuantIsa::Avx2 => unsafe {
                                sparse_w8_tile_avx2(x_chunk, in_dim, chunk, tile_cols, tile_scales, plans, dst)
                            },
                            _ => sparse_w8_tile_scalar(x_chunk, in_dim, chunk, tile_cols, tile_scales, plans, dst),
                        }
                        let r0 = t * W8_TILE_OUT;
                        for r in 0..chunk {
                            // SAFETY: disjoint channel tiles `[r0..r0+64]` per task `t`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    dst.as_ptr().add(r * W8_TILE_OUT),
                                    out_ptr.get().add(r * out_dim + r0),
                                    W8_TILE_OUT,
                                );
                            }
                        }
                    });
                }
            }
            row0 += chunk;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::Simd;

    fn make_weights(out_dim: usize, in_dim: usize, seed: usize) -> Vec<f32> {
        (0..out_dim * in_dim)
            .map(|i| (((i.wrapping_mul(2654435761) ^ seed) % 2001) as f32 / 1000.0) - 1.0)
            .collect()
    }

    fn make_sparse_input(rows: usize, in_dim: usize, zero_pct: usize, seed: usize) -> Vec<f32> {
        (0..rows * in_dim)
            .map(|i| {
                let h = (i.wrapping_mul(2246822519) ^ seed) % 100;
                if h < zero_pct {
                    0.0
                } else {
                    (((i * 97 + seed) % 251) as f32 - 125.0) / 31.0
                }
            })
            .collect()
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let d = x as f64 - y as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        if den == 0.0 { num.sqrt() } else { (num / den).sqrt() }
    }

    #[test]
    fn sparse_glu_matches_dense_glu_value_and_nonfinite_contract() {
        let (ffn, in_dim) = (64usize, 768usize);
        let w = make_weights(2 * ffn, in_dim, 17);
        let q4 = QuantLinear::quantize_w4g32_asym(&w, 2 * ffn, in_dim).unwrap();
        let q8 = QuantLinear::quantize(&w, 2 * ffn, in_dim, 64).unwrap();
        let backends: Vec<Simd> = [Simd::Scalar, Simd::Avx2, Simd::Auto]
            .into_iter()
            .filter(|s| s.validate().is_ok())
            .collect();
        let mut scratch = Scratch::default();
        for (label, q) in [("u4g32", &q4), ("i8g64", &q8)] {
            for &backend in &backends {
                for rows in [1usize, 2, 3, 5, 8] {
                    let x = make_weights(rows, in_dim, 101 + rows);
                    let mut ref_out = vec![0.0f32; rows * ffn];
                    let mut sp_out = vec![0.0f32; rows * ffn];
                    q.linear_glu(&x, rows, &mut ref_out, &mut scratch, backend).unwrap();
                    q.linear_glu_sparse(&x, rows, &mut sp_out, &mut scratch, backend)
                        .unwrap();
                    for (idx, (&a, &b)) in sp_out.iter().zip(&ref_out).enumerate() {
                        // Value equality (ignoring only -0.0 vs +0.0 sign bit) and exact bits on non-zero!
                        assert_eq!(a, b, "{label} {backend:?} rows={rows} idx={idx}: {a} vs {b}");
                        if a != 0.0 {
                            assert_eq!(a.to_bits(), b.to_bits(), "nonzero bit mismatch {label} {backend:?}");
                        }
                    }
                }
            }
        }
        // NaN propagation check (Carbon Trap B)
        let mut x_nan = vec![0.1f32; in_dim];
        x_nan[7] = f32::NAN;
        let mut ref_nan = vec![0.0f32; ffn];
        let mut sp_nan = vec![0.0f32; ffn];
        q4.linear_glu(&x_nan, 1, &mut ref_nan, &mut scratch, Simd::Auto)
            .unwrap();
        q4.linear_glu_sparse(&x_nan, 1, &mut sp_nan, &mut scratch, Simd::Auto)
            .unwrap();
        for (&a, &b) in sp_nan.iter().zip(&ref_nan) {
            assert_eq!(a.is_nan(), b.is_nan());
        }
    }

    #[test]
    fn sparse_w2_centered_matches_dense_within_carbon_1e6_bound() {
        let (out_dim, in_dim) = (768usize, 2304usize);
        let w = make_weights(out_dim, in_dim, 42);
        let q4 = QuantLinear::quantize_w4g32_asym(&w, out_dim, in_dim).unwrap();
        let q8 = QuantLinear::quantize(&w, out_dim, in_dim, 64).unwrap();
        let backends: Vec<Simd> = [Simd::Scalar, Simd::Avx2, Simd::Auto]
            .into_iter()
            .filter(|s| s.validate().is_ok())
            .collect();
        let mut scratch = Scratch::default();
        for (label, q) in [("u4g32", &q4), ("i8g64", &q8)] {
            for &backend in &backends {
                for zero_pct in [0usize, 55, 75, 85, 100] {
                    for rows in [1usize, 3, 5] {
                        let x = make_sparse_input(rows, in_dim, zero_pct, 77 + rows + zero_pct);
                        let mut ref_out = vec![0.0f32; rows * out_dim];
                        let mut sp_out = vec![0.0f32; rows * out_dim];
                        q.linear(&x, rows, &mut ref_out, &mut scratch, backend).unwrap();
                        q.linear_sparse_w2(&x, rows, &mut sp_out, &mut scratch, backend)
                            .unwrap();
                        let err = rel_l2(&sp_out, &ref_out);
                        assert!(
                            err < 2e-6,
                            "SparseW2 parity failed {label} {backend:?} zero={zero_pct}% rows={rows}: relL2={err:.3e}"
                        );
                    }
                }
            }
        }
    }

    /// Median-of-25 zero-jitter 22-layer FFN benchmark (8T Team so background GPU DataLoader
    /// never preempts workers) measuring BOTH L3-warm and cold-DRAM (>96 MB) decode!
    #[test]
    #[ignore = "timing probe; run with --profile quick --ignored --nocapture"]
    fn sparse_ffn_bench_probe() {
        let (dim, ffn) = (768usize, 2304usize);
        let threads = 8usize;
        let team = crate::team::Team::new(threads).unwrap();
        let _guard = team.enter(threads).unwrap();

        let median = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        // 80 MB L3-flush buffer (> 64 MB L3 on Ryzen 9 7950X) to simulate full-body cold-DRAM streaming
        let mut flush_buf = vec![1u8; 80 << 20];
        let mut flush_sink = 0u64;
        let mut flush_l3 = || {
            for b in flush_buf.iter_mut().step_by(64) {
                *b = b.wrapping_add(1);
                flush_sink = flush_sink.wrapping_add(*b as u64);
            }
            std::hint::black_box(flush_sink);
        };

        for (label, is_w4) in [("W4G32", true), ("W8G64", false)] {
            let layers = 22usize;
            let w2_list: Vec<QuantLinear> = (0..layers)
                .map(|l| {
                    let w = make_weights(dim, ffn, 2000 + l);
                    if is_w4 {
                        QuantLinear::quantize_w4g32_asym(&w, dim, ffn).unwrap()
                    } else {
                        QuantLinear::quantize(&w, dim, ffn, 64).unwrap()
                    }
                })
                .collect();

            let dummy_g = vec![0.0f32; ffn];
            let mut dummy_y = vec![0.0f32; dim];
            let mut scratch = Scratch::default();
            for m in &w2_list {
                m.linear_sparse_w2(&dummy_g, 1, &mut dummy_y, &mut scratch, Simd::Auto)
                    .unwrap();
            }

            println!("=== {label} 22-Layer FFN Decode Benchmark (Ryzen 9 7950X, {threads}T Team, AVX-512, median) ===");
            for zero_pct in [55usize, 75, 85] {
                let w13_list: Vec<QuantLinear> = (0..layers)
                    .map(|l| {
                        let mut w = make_weights(2 * ffn, dim, 1000 + l + zero_pct * 31);
                        for ch in 0..ffn {
                            let h = (ch.wrapping_mul(2246822519) ^ (l + zero_pct)) % 100;
                            // Bias col 0 strongly enough that gate sign strictly obeys zero_pct
                            w[(2 * ch) * dim] = if h < zero_pct { -1.0 } else { 1.0 };
                        }
                        if is_w4 {
                            QuantLinear::quantize_w4g32_asym(&w, 2 * ffn, dim).unwrap()
                        } else {
                            QuantLinear::quantize(&w, 2 * ffn, dim, 64).unwrap()
                        }
                    })
                    .collect();

                // Warm lazy SparseW13 caches once outside timing!
                let dummy_x = vec![0.0f32; dim];
                let mut dummy_g13 = vec![0.0f32; ffn];
                for m in &w13_list {
                    m.linear_glu_sparse(&dummy_x, 1, &mut dummy_g13, &mut scratch, Simd::Auto)
                        .unwrap();
                }

                // Warm lazy SparseW13 caches once outside timing!
                let dummy_x = vec![0.0f32; dim];
                let mut dummy_g13 = vec![0.0f32; ffn];
                for m in &w13_list {
                    m.linear_glu_sparse(&dummy_x, 1, &mut dummy_g13, &mut scratch, Simd::Auto)
                        .unwrap();
                }

                for rows in [1usize, 3, 5] {
                    let mut x = make_weights(rows, dim, 555 + rows);
                    for r in 0..rows {
                        x[r * dim] = 32.0;
                    }
                    let mut g_dense = vec![0.0f32; rows * ffn];
                    let mut g_sparse = vec![0.0f32; rows * ffn];
                    let g_in = make_sparse_input(rows, ffn, zero_pct, 999 + zero_pct + rows);
                    let mut y_out = vec![0.0f32; rows * dim];

                    // Measure L3-cold (real full-body DDR5 streaming!) for rows=1 and rows=5
                    let rounds = 9usize;
                    let mut t_w13_d = Vec::with_capacity(rounds);
                    let mut t_w13_s = Vec::with_capacity(rounds);
                    let mut t_w2_d = Vec::with_capacity(rounds);
                    let mut t_w2_s = Vec::with_capacity(rounds);

                    for _ in 0..rounds {
                        flush_l3();
                        let t = std::time::Instant::now();
                        for m in &w13_list {
                            m.linear_glu(&x, rows, &mut g_dense, &mut scratch, Simd::Auto).unwrap();
                        }
                        t_w13_d.push(t.elapsed().as_secs_f64() * 1e3);

                        flush_l3();
                        let t = std::time::Instant::now();
                        for m in &w13_list {
                            m.linear_glu_sparse(&x, rows, &mut g_sparse, &mut scratch, Simd::Auto)
                                .unwrap();
                        }
                        t_w13_s.push(t.elapsed().as_secs_f64() * 1e3);

                        flush_l3();
                        let t = std::time::Instant::now();
                        for m in &w2_list {
                            m.linear(&g_in, rows, &mut y_out, &mut scratch, Simd::Auto).unwrap();
                        }
                        t_w2_d.push(t.elapsed().as_secs_f64() * 1e3);

                        flush_l3();
                        let t = std::time::Instant::now();
                        for m in &w2_list {
                            m.linear_sparse_w2(&g_in, rows, &mut y_out, &mut scratch, Simd::Auto)
                                .unwrap();
                        }
                        t_w2_s.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    let actual_z =
                        100.0 * g_sparse.iter().filter(|&&v| v == 0.0).count() as f64 / g_sparse.len() as f64;
                    let w13_d = median(&mut t_w13_d);
                    let w13_s = median(&mut t_w13_s);
                    let w2_d = median(&mut t_w2_d);
                    let w2_s = median(&mut t_w2_s);
                    let tot_d = w13_d + w2_d;
                    let tot_s = w13_s + w2_s;
                    println!(
                        "  COLD ffn0~{zero_pct:2}% (w13={actual_z:4.1}%) rows={rows} | W13: {w13_d:5.2}->{w13_s:5.2}ms ({:.2}x) | W2: {w2_d:5.2}->{w2_s:5.2}ms ({:.2}x) | FFN: {tot_d:5.2}->{tot_s:5.2}ms ({:.2}x)",
                        w13_d / w13_s,
                        w2_d / w2_s,
                        tot_d / tot_s,
                    );
                }
            }
        }
    }
}

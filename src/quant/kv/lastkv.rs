//! Native 11-scan LastKV decode attention over a shared donor layer's sealed
//! `SplitPrefix` image-patch records (`[patch_start..patch_end)` = `[5..5+P)`).
//!
//! Verified by Gemini Carbon (High) across all 4 `(donor_rot, reader_rot)`
//! storage-basis combinations (`Q4Rot`/`Q8` donor -> `Q4Rot`/`Q8` reader):
//! - Zero per-patch matmul: projects only the `rows` (`1..=12`) queries once per
//!   head into donor storage basis (`q_donor = q_r @ A_K^T`), shifts the donor
//!   branch max by `0.125 * (q_r · B_K)`, and projects the collapsed donor value
//!   accumulator once per head into reader storage basis (`u_r = u_d @ A_V + Z * B_V`).
//! - Zero new SIMD kernels: reuses `pair_entry` and `RowsKernel` directly on
//!   `&*shared.donor` with a dummy empty tail of the same variant (never invoking
//!   `donor.in_storage_basis`).
//! - Merges the single mapped donor partial alongside reader's local control+tail
//!   partials via `SplitPrefix::merge`, applying `normalize_sink` exactly once.

use std::sync::Arc;

use anyhow::{Result, ensure};

use super::{
    MAX_CHUNKS, MAX_GROUPS, MAX_ROWS, RECORD, Records, SPATIAL, SplitPrefix, Storage, TAIL_RECORD, TEMPORAL, TILE,
    VALUE,
    decode::{F32Rec, PairKernel, Partial, Q4Rec, Q8Rec, Q16Rec, RowsKernel, Span, pair_entry},
    normalize_sink,
    seal::KvIsa,
    unpack_mask, validate_tree_masks,
};
use crate::{
    config::ModelConfig,
    kernels::{self, Simd},
    quant::Kv,
};

/// Flattened FP32 element count of one layer's folded LastKV map `[16, 2, 65, 64]`.
pub(crate) const LASTKV_MAP_LEN: usize = 16 * 2 * 65 * 64;
/// Stride between key (`t=0`) and value (`t=1`) matrices of one head: `65 * 64`.
const HEAD_MAT_STRIDE: usize = 65 * 64;
/// Stride between consecutive heads in the folded map: `2 * 65 * 64`.
const HEAD_STRIDE: usize = 2 * HEAD_MAT_STRIDE;

/// Immutable donor link attached to a shared reader layer's `SplitPrefix`
/// (`layers 1..=9, 15, 19` reading image-patch KV records from donor layer `21`).
pub(crate) struct SharedDonor {
    /// Donor layer's sealed prefix records (`Arc` shared with donor layer, zero copy).
    pub(super) donor: Arc<Records>,
    /// Full prefix length of the donor layer (`5 + P + 11`).
    pub(super) donor_prefix_len: usize,
    /// First image-patch position inside donor's prefix (`session.image_start + 5`, i.e., `5`).
    pub(super) patch_start: usize,
    /// Exclusive end of image-patch positions inside donor's prefix (`session.image_end`, i.e., `5 + P`).
    pub(super) patch_end: usize,
    /// Folded `[16, 2, 65, 64]` FP32 matrices (`[A_K; B_K]` and `[A_V; B_V]`) in
    /// `(donor_basis, reader_basis)` from `fold_lastkv_map_general`.
    pub(super) maps: Arc<[f32]>,
}

impl SharedDonor {
    /// Number of shared image-patch positions read from the donor layer.
    #[inline]
    pub(super) fn patch_count(&self) -> usize {
        self.patch_end - self.patch_start
    }
}

/// Cache-line-aligned per-KV-group softmax intercept shifts so parallel group
/// tasks never false-share a 64-byte cache line.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct GroupShifts {
    /// `by_row[r][pair] = 0.125 * (q_r[2*g + pair] · B_K[2*g + pair])`.
    by_row: [[f32; 2]; MAX_ROWS],
}
impl GroupShifts {
    const ZERO: Self = Self {
        by_row: [[0.0; 2]; MAX_ROWS],
    };
}

/// Project `rows` reader-storage-basis queries `q [rows, heads * 64]` into
/// donor-storage-basis queries `q_donor [rows, heads * 64]` and per-group
/// cache-line-aligned softmax intercept shifts (`0.125 * (q_r · B_K[h])`).
fn project_queries_for_donor(
    q: &[f32],
    rows: usize,
    heads: usize,
    maps: &[f32],
    dot64: fn(&[f32], &[f32]) -> f32,
    q_donor: &mut [f32],
    shifts: &mut [GroupShifts; MAX_GROUPS],
) {
    let width = heads * 64;
    let groups = heads / 2;
    if rows == 1 {
        let q_row = &q[..width];
        let qd_row = &mut q_donor[..width];
        for (g, shift_g) in shifts.iter_mut().enumerate().take(groups) {
            for pair in 0..2 {
                let h = 2 * g + pair;
                let qr = &q_row[h * 64..(h + 1) * 64];
                let qd = &mut qd_row[h * 64..(h + 1) * 64];
                let mk_base = h * HEAD_STRIDE;
                let a_k = &maps[mk_base..mk_base + 64 * 64];
                let b_k = &maps[mk_base + 64 * 64..mk_base + 65 * 64];
                for i in 0..64 {
                    qd[i] = dot64(&a_k[i * 64..(i + 1) * 64], qr);
                }
                shift_g.by_row[0][pair] = dot64(b_k, qr) * 0.125;
            }
        }
        return;
    }
    let qd_shared = crate::team::SharedMut::new(q_donor);
    let sh_shared = crate::team::SharedMut::new(&mut shifts[..groups]);
    crate::team::for_each(groups, |g| {
        // SAFETY: each `g` exclusively owns `shifts[g]` on its own 64-byte cache line.
        let gs = unsafe { &mut sh_shared.slice(g, 1)[0] };
        for r in 0..rows {
            let q_row = &q[r * width..(r + 1) * width];
            for pair in 0..2 {
                let h = 2 * g + pair;
                let qr = &q_row[h * 64..(h + 1) * 64];
                let mk_base = h * HEAD_STRIDE;
                let a_k = &maps[mk_base..mk_base + 64 * 64];
                let b_k = &maps[mk_base + 64 * 64..mk_base + 65 * 64];
                // SAFETY: `(r, h)` owns disjoint 64-element slice `r * width + h * 64 .. +64`.
                let qd = unsafe { qd_shared.slice(r * width + h * 64, 64) };
                for i in 0..64 {
                    qd[i] = dot64(&a_k[i * 64..(i + 1) * 64], qr);
                }
                gs.by_row[r][pair] = dot64(b_k, qr) * 0.125;
            }
        }
    });
}

/// Collapse `chunks` donor partials for one `(group g, pair)` using Carbon's
/// `-inf`/NaN-safe online-softmax merge, shift `m_raw` by `delta`, and map the
/// collapsed donor value vector once into reader storage basis:
/// `u_img_reader = Z_img * B_V + sum_i u_d[i] * A_V[i, :]`.
fn collapse_and_map_donor_head(
    donor_chunks: &[Partial],
    pair: usize,
    delta: f32,
    v_map: &[f32], // [65 * 64]: A_V [64, 64] followed by B_V [64]
    axpy64: fn(f32, &[f32], &mut [f32]),
) -> (f32, f32, [f32; 64]) {
    if donor_chunks.is_empty() {
        return (f32::NEG_INFINITY, 0.0, [0.0; 64]);
    }
    let m_raw = donor_chunks
        .iter()
        .map(|p| p.max[pair])
        .fold(f32::NEG_INFINITY, f32::max);
    if m_raw == f32::NEG_INFINITY && donor_chunks.iter().all(|p| p.denominator[pair] == 0.0) {
        return (f32::NEG_INFINITY, 0.0, [0.0; 64]);
    }
    let shift_raw = if m_raw == f32::NEG_INFINITY { 0.0 } else { m_raw };
    let mut z_img = 0.0_f32;
    let mut u_d = [0.0_f32; 64];
    for p in donor_chunks {
        if p.max[pair] == f32::NEG_INFINITY && p.denominator[pair] == 0.0 {
            continue;
        }
        let factor = (p.max[pair] - shift_raw).exp();
        z_img = p.denominator[pair].mul_add(factor, z_img);
        for (y, &x) in u_d.iter_mut().zip(&p.out[pair]) {
            *y = x.mul_add(factor, *y);
        }
    }
    let m_img = if m_raw == f32::NEG_INFINITY {
        f32::NEG_INFINITY
    } else {
        m_raw + delta
    };
    let a_v = &v_map[..64 * 64];
    let b_v = &v_map[64 * 64..65 * 64];
    let mut u_reader = [0.0_f32; 64];
    for d in 0..64 {
        u_reader[d] = z_img * b_v[d];
    }
    for i in 0..64 {
        let coeff = u_d[i];
        if coeff != 0.0 {
            axpy64(coeff, &a_v[i * 64..(i + 1) * 64], &mut u_reader);
        }
    }
    (m_img, z_img, u_reader)
}

/// Collapse `donor_chunks` (`[chunks]`) for both heads of group `g` into one
/// reader-storage-basis [`Partial`].
fn collapse_and_map_donor_group(
    donor_chunks: &[Partial],
    g: usize,
    pair_shifts: [f32; 2],
    maps: &[f32],
    axpy64: fn(f32, &[f32], &mut [f32]),
) -> Partial {
    let mut mapped = Partial::EMPTY;
    for (pair, &shift) in pair_shifts.iter().enumerate() {
        let h = 2 * g + pair;
        let mv_base = h * HEAD_STRIDE + HEAD_MAT_STRIDE; // t = 1 (value map)
        let (m, z, u) = collapse_and_map_donor_head(
            donor_chunks,
            pair,
            shift,
            &maps[mv_base..mv_base + HEAD_MAT_STRIDE],
            axpy64,
        );
        mapped.max[pair] = m;
        mapped.denominator[pair] = z;
        mapped.out[pair] = u;
    }
    mapped
}

/// Dispatch [`pair_entry`] directly on `donor` with a matching empty dummy tail.
///
/// # Safety
/// Caller must verify native vector ISA (`wide` implies AVX-512F + VL) and that
/// `span.end <= span.prefix_len` so the empty dummy tail is never indexed.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dispatch_donor_single(donor: &Records, span: &Span<'_>, part: &mut Partial, fast_exp: bool, wide: bool) {
    debug_assert!(span.end <= span.prefix_len, "donor span must stay within prefix");
    // SAFETY: ISA checked by caller; `span.end <= span.prefix_len` makes tail unreachable.
    unsafe {
        match donor {
            Records::F32(d) => pair_entry(
                &F32Rec::<RECORD>(d),
                &F32Rec::<TAIL_RECORD>(&[]),
                span,
                part,
                fast_exp,
                wide,
            ),
            Records::Q8 { codes, scales } => pair_entry(
                &Q8Rec::<RECORD> { codes, scales },
                &Q8Rec::<TAIL_RECORD> {
                    codes: &[],
                    scales: &[],
                },
                span,
                part,
                fast_exp,
                wide,
            ),
            Records::Q16 { codes, scales } => pair_entry(
                &Q16Rec::<RECORD> { codes, scales },
                &Q16Rec::<TAIL_RECORD> {
                    codes: &[],
                    scales: &[],
                },
                span,
                part,
                fast_exp,
                wide,
            ),
            Records::Q4 { codes, scales } => pair_entry(
                &Q4Rec::<RECORD> { codes, scales },
                &Q4Rec::<TAIL_RECORD> {
                    codes: &[],
                    scales: &[],
                },
                span,
                part,
                fast_exp,
                wide,
            ),
        }
    }
}

/// Dispatch a [`PairKernel`] directly on `donor` with a matching empty dummy tail.
///
/// # Safety
/// Caller must verify native vector ISA and that every span ends at `<= donor_prefix_len`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn dispatch_donor_kernel(donor: &Records, kernel: &mut impl PairKernel) {
    // SAFETY: ISA and span bounds checked by caller.
    unsafe {
        match donor {
            Records::F32(d) => kernel.run(&F32Rec::<RECORD>(d), &F32Rec::<TAIL_RECORD>(&[])),
            Records::Q8 { codes, scales } => kernel.run(
                &Q8Rec::<RECORD> { codes, scales },
                &Q8Rec::<TAIL_RECORD> {
                    codes: &[],
                    scales: &[],
                },
            ),
            Records::Q16 { codes, scales } => kernel.run(
                &Q16Rec::<RECORD> { codes, scales },
                &Q16Rec::<TAIL_RECORD> {
                    codes: &[],
                    scales: &[],
                },
            ),
            Records::Q4 { codes, scales } => kernel.run(
                &Q4Rec::<RECORD> { codes, scales },
                &Q4Rec::<TAIL_RECORD> {
                    codes: &[],
                    scales: &[],
                },
            ),
        }
    }
}

/// Portable scalar/generic donor scan over `patch_start..patch_end` for one row,
/// returning one mapped reader-storage-basis [`Partial`] per KV group.
fn scan_donor_generic_row(
    shared: &SharedDonor,
    groups: usize,
    q_donor_row: &[f32],
    shifts: &[GroupShifts; MAX_GROUPS],
    row_idx: usize,
    dot64: fn(&[f32], &[f32]) -> f32,
    axpy64: fn(f32, &[f32], &mut [f32]),
) -> [Partial; MAX_GROUPS] {
    let mut out = [Partial::EMPTY; MAX_GROUPS];
    let p_cnt = shared.patch_count();
    if p_cnt == 0 {
        return out;
    }
    let donor_plen = shared.donor_prefix_len;
    for g in 0..groups {
        let mut raw_part = Partial::EMPTY;
        for (pair, &spatial) in SPATIAL.iter().enumerate() {
            let h = 2 * g + pair;
            let query = &q_donor_row[h * 64..(h + 1) * 64];
            let mut max = f32::NEG_INFINITY;
            let mut denom = 0.0_f32;
            let mut acc = [0.0_f32; 64];
            let mut logits = [0.0_f32; TILE];
            let mut key = [0.0_f32; 64];
            let mut value = [0.0_f32; 64];
            for off in (0..p_cnt).step_by(TILE) {
                let len = (p_cnt - off).min(TILE);
                let mut block_max = f32::NEG_INFINITY;
                for (j, logit) in logits.iter_mut().enumerate().take(len) {
                    let t = shared.patch_start + off + j;
                    let rec = g * donor_plen + t;
                    for d in 0..32 {
                        key[d] = shared.donor.value(RECORD, rec, TEMPORAL + d);
                        key[32 + d] = shared.donor.value(RECORD, rec, spatial + d);
                    }
                    let l = dot64(query, &key) * 0.125;
                    *logit = l;
                    block_max = block_max.max(l);
                }
                let new_max = max.max(block_max);
                let scale = if max == f32::NEG_INFINITY {
                    0.0
                } else {
                    (max - new_max).exp()
                };
                for x in &mut acc {
                    *x *= scale;
                }
                denom *= scale;
                let shift = if new_max == f32::NEG_INFINITY { 0.0 } else { new_max };
                for (j, &logit) in logits.iter().enumerate().take(len) {
                    let p = (logit - shift).exp();
                    denom += p;
                    let t = shared.patch_start + off + j;
                    let rec = g * donor_plen + t;
                    for (d, dst) in value.iter_mut().enumerate() {
                        *dst = shared.donor.value(RECORD, rec, VALUE + d);
                    }
                    axpy64(p, &value, &mut acc);
                }
                max = new_max;
            }
            raw_part.max[pair] = max;
            raw_part.denominator[pair] = denom;
            raw_part.out[pair] = acc;
        }
        out[g] = collapse_and_map_donor_group(&[raw_part], g, shifts[g].by_row[row_idx], &shared.maps, axpy64);
    }
    out
}

/// Portable scalar/generic local scan over reader's own `16` control records +
/// generated tail (`0..local_len`), merged with the mapped donor partial `donor_parts[g]`.
#[allow(clippy::too_many_arguments)]
fn scan_local_and_merge_generic(
    cache: &SplitPrefix,
    q_row: &[f32],
    local_len: usize,
    donor_parts: &[Partial; MAX_GROUPS],
    sinks: &[f32],
    output_row: &mut [f32],
    selected: Simd,
    physical: impl Fn(usize) -> usize,
) {
    let dot = kernels::dot_kernel(selected);
    let axpy = kernels::axpy_kernel(selected);
    for (g, dp) in donor_parts.iter().enumerate().take(cache.kv_heads) {
        for (pair, &spatial) in SPATIAL.iter().enumerate() {
            let h = 2 * g + pair;
            let query = &q_row[h * 64..(h + 1) * 64];
            let mut max = f32::NEG_INFINITY;
            let mut denom = 0.0_f32;
            let mut acc = [0.0_f32; 64];
            let mut logits = [0.0_f32; TILE];
            let mut key = [0.0_f32; 64];
            let mut value = [0.0_f32; 64];
            for start in (0..local_len).step_by(TILE) {
                let len = (local_len - start).min(TILE);
                let mut block_max = f32::NEG_INFINITY;
                for (j, logit) in logits.iter_mut().enumerate().take(len) {
                    let t = physical(start + j);
                    if t < cache.prefix_len {
                        let rec = g * cache.prefix_len + t;
                        for d in 0..32 {
                            key[d] = cache.value(rec, TEMPORAL + d);
                            key[32 + d] = cache.value(rec, spatial + d);
                        }
                    } else {
                        for (d, x) in key.iter_mut().enumerate() {
                            *x = cache.tail_value(g, t - cache.prefix_len, d);
                        }
                    }
                    let l = dot(query, &key) * 0.125;
                    *logit = l;
                    block_max = block_max.max(l);
                }
                let new_max = max.max(block_max);
                let scale = if max == f32::NEG_INFINITY {
                    0.0
                } else {
                    (max - new_max).exp()
                };
                for x in &mut acc {
                    *x *= scale;
                }
                denom *= scale;
                let shift = if new_max == f32::NEG_INFINITY { 0.0 } else { new_max };
                for (j, &logit) in logits.iter().enumerate().take(len) {
                    let p = (logit - shift).exp();
                    denom += p;
                    let t = physical(start + j);
                    if t < cache.prefix_len {
                        let rec = g * cache.prefix_len + t;
                        for (d, dst) in value.iter_mut().enumerate() {
                            *dst = cache.value(rec, VALUE + d);
                        }
                    } else {
                        for (d, x) in value.iter_mut().enumerate() {
                            *x = cache.tail_value(g, t - cache.prefix_len, 64 + d);
                        }
                    }
                    axpy(p, &value, &mut acc);
                }
                max = new_max;
            }
            // Merge local branch + donor branch + sink once
            let m_tot = max.max(dp.max[pair]);
            let shift_tot = if m_tot == f32::NEG_INFINITY { 0.0 } else { m_tot };
            let out = &mut output_row[h * 64..(h + 1) * 64];
            out.fill(0.0);
            let mut z_tot = 0.0_f32;
            for (pm, pz, po) in [(dp.max[pair], dp.denominator[pair], &dp.out[pair]), (max, denom, &acc)] {
                if pm == f32::NEG_INFINITY && pz == 0.0 {
                    continue;
                }
                let f = (pm - shift_tot).exp();
                z_tot = pz.mul_add(f, z_tot);
                for (y, &x) in out.iter_mut().zip(po) {
                    *y = x.mul_add(f, *y);
                }
            }
            normalize_sink(out, m_tot, z_tot, sinks[h]);
        }
    }
}

impl SplitPrefix {
    /// Seal ONLY the non-patch control prefix records `(0..patch_start).chain(patch_end..full_prefix_len)`
    /// for a shared LastKV reader layer (`16` records instead of `16 + P`, saving `-48.2%` image KV RAM!).
    #[allow(clippy::too_many_arguments)]
    pub fn from_compact_control_slice_with_simd(
        k: &[f32],
        v: &[f32],
        full_prefix_len: usize,
        patch_start: usize,
        patch_end: usize,
        capacity: usize,
        c: &ModelConfig,
        mode: Kv,
        chunks: Option<usize>,
        simd: Simd,
    ) -> Result<Self> {
        ensure!(
            patch_start <= patch_end && patch_end <= full_prefix_len,
            "invalid LastKV patch range {patch_start}..{patch_end} inside prefix {full_prefix_len}"
        );
        let ctrl_len = full_prefix_len - (patch_end - patch_start);
        ensure!(ctrl_len > 0, "LastKV reader requires at least one control record");
        let qdim = c.query_dim();
        let kvdim = c.kv_dim();
        let mut k_ctrl = Vec::with_capacity(ctrl_len * qdim);
        let mut v_ctrl = Vec::with_capacity(ctrl_len * kvdim);
        k_ctrl.extend_from_slice(&k[..patch_start * qdim]);
        k_ctrl.extend_from_slice(&k[patch_end * qdim..full_prefix_len * qdim]);
        v_ctrl.extend_from_slice(&v[..patch_start * kvdim]);
        v_ctrl.extend_from_slice(&v[patch_end * kvdim..full_prefix_len * kvdim]);
        let tail_budget = capacity
            .checked_sub(full_prefix_len)
            .ok_or_else(|| anyhow::anyhow!("capacity {capacity} < full_prefix_len {full_prefix_len}"))?;
        let storage = Storage::of(mode).ok_or_else(|| anyhow::anyhow!("compact cache cannot be sealed"))?;
        Self::seal_with_simd(
            &k_ctrl,
            &v_ctrl,
            ctrl_len,
            ctrl_len + tail_budget,
            c,
            storage,
            chunks,
            simd,
        )
    }

    /// Borrow a shared reference to this donor layer's immutable sealed prefix records.
    pub(crate) fn records_arc(&self) -> Arc<Records> {
        Arc::clone(&self.records)
    }

    /// Physical prefix record count stored directly in this layer.
    pub(crate) fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Attach donor layer 21's immutable sealed prefix records and folded LastKV map.
    pub(crate) fn attach_shared_donor(
        &mut self,
        donor: Arc<Records>,
        donor_prefix_len: usize,
        patch_start: usize,
        patch_end: usize,
        maps: Arc<[f32]>,
    ) -> Result<()> {
        ensure!(maps.len() == LASTKV_MAP_LEN, "bad LastKV map len {}", maps.len());
        ensure!(
            patch_start <= patch_end && patch_end <= donor_prefix_len,
            "LastKV patch range {patch_start}..{patch_end} exceeds donor prefix {donor_prefix_len}"
        );
        self.shared = Some(SharedDonor {
            donor,
            donor_prefix_len,
            patch_start,
            patch_end,
            maps,
        });
        Ok(())
    }

    /// Whether this layer reads its image patches from a shared donor layer.
    #[inline]
    pub(crate) fn has_shared_donor(&self) -> bool {
        self.shared.is_some()
    }

    /// Logical prefix length seen by `Session` (`physical control records + donor image patches`).
    #[inline]
    pub(crate) fn logical_prefix_len(&self) -> usize {
        self.prefix_len + self.shared.as_ref().map_or(0, SharedDonor::patch_count)
    }

    /// Single-row LastKV decode in reader storage basis (`rows == 1`).
    /// Fuses query projection, donor image scan, local control+tail scan, and
    /// online-softmax + sink merge into ONE `for_each(groups)` barrier per layer
    /// (zero intermediate buffers, zero false sharing, 100% L1-resident!).
    pub(super) fn decode_shared_stored(
        &self,
        shared: &SharedDonor,
        q: &[f32],
        sinks: &[f32],
        output: &mut [f32],
        simd: Simd,
    ) {
        let selected = simd.resolved();
        let dot64 = kernels::dot_kernel(selected);
        let axpy64 = kernels::axpy_kernel(selected);
        let local_len = self.prefix_len + self.tail_len;
        let groups = self.kv_heads;
        let p_cnt = shared.patch_count();

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if KvIsa::has_native_vector(simd) {
            #[cfg(target_arch = "x86_64")]
            let wide = kernels::wide_rows(simd);
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            let (chunks, tiles_per_chunk) = super::parts::chunk_plan(p_cnt, self.chunks);
            let out_shared = crate::team::SharedMut::new(output);
            if p_cnt >= 512 && chunks > 1 && crate::team::threads() > groups {
                // 32-task (groups x chunks) path for >8-thread decode teams (e.g. 12T on 7950X)!
                let mut q_donor = [0.0_f32; MAX_GROUPS * 128];
                let mut shifts = [GroupShifts::ZERO; MAX_GROUPS];
                let mut local_parts = [Partial::EMPTY; MAX_GROUPS];
                let qd_shared = crate::team::SharedMut::new(&mut q_donor);
                let sh_shared = crate::team::SharedMut::new(&mut shifts);
                let loc_shared = crate::team::SharedMut::new(&mut local_parts);
                crate::team::for_each_static(groups, |g| {
                    // SAFETY: each `g` exclusively owns its group slots.
                    let qd_g = unsafe { qd_shared.slice(g * 128, 128) };
                    let mut sh_g = GroupShifts::ZERO;
                    for pair in 0..2 {
                        let h = 2 * g + pair;
                        let qr = &q[h * 64..(h + 1) * 64];
                        let mk_base = h * HEAD_STRIDE;
                        let a_k = &shared.maps[mk_base..mk_base + 64 * 64];
                        let b_k = &shared.maps[mk_base + 64 * 64..mk_base + 65 * 64];
                        let dst = &mut qd_g[pair * 64..(pair + 1) * 64];
                        for i in 0..64 {
                            dst[i] = dot64(&a_k[i * 64..(i + 1) * 64], qr);
                        }
                        sh_g.by_row[0][pair] = dot64(b_k, qr) * 0.125;
                    }
                    unsafe { sh_shared.slice(g, 1)[0] = sh_g };
                    let mut lp = Partial::EMPTY;
                    let l_span = Span {
                        prefix_len: self.prefix_len,
                        group: g,
                        tail_base: g * self.tail_capacity,
                        start: 0,
                        end: local_len,
                        q0: &q[2 * g * 64..(2 * g + 1) * 64],
                        q1: &q[(2 * g + 1) * 64..(2 * g + 2) * 64],
                    };
                    // SAFETY: ISA checked above; `l_span` lies inside `self`.
                    unsafe { self.dispatch_single(&l_span, &mut lp, wide) };
                    unsafe { loc_shared.slice(g, 1)[0] = lp };
                });

                let mut donor_parts = [Partial::EMPTY; MAX_GROUPS * MAX_CHUNKS];
                let dp_shared = crate::team::SharedMut::new(&mut donor_parts[..groups * chunks]);
                crate::team::for_each_static(groups * chunks, |index| {
                    let (g, c) = (index / chunks, index % chunks);
                    let start = shared.patch_start + (c * tiles_per_chunk * TILE).min(p_cnt);
                    let end = shared.patch_start + ((c + 1) * tiles_per_chunk * TILE).min(p_cnt);
                    let mut raw = Partial::EMPTY;
                    if start < end {
                        let span = Span {
                            prefix_len: shared.donor_prefix_len,
                            group: g,
                            tail_base: 0,
                            start,
                            end,
                            q0: &q_donor[g * 128..g * 128 + 64],
                            q1: &q_donor[g * 128 + 64..(g + 1) * 128],
                        };
                        // SAFETY: ISA checked above; `end <= patch_end <= donor_prefix_len`.
                        unsafe { dispatch_donor_single(&shared.donor, &span, &mut raw, self.fast_exp, wide) };
                    }
                    // SAFETY: disjoint `(g, c)` slot `index`.
                    unsafe { dp_shared.slice(index, 1)[0] = raw };
                });

                crate::team::for_each_static(groups, |g| {
                    let donor_part = collapse_and_map_donor_group(
                        &donor_parts[g * chunks..(g + 1) * chunks],
                        g,
                        shifts[g].by_row[0],
                        &shared.maps,
                        axpy64,
                    );
                    let local_part = &local_parts[g];
                    // SAFETY: each `g` exclusively owns `output[2*g*64 .. +128]`.
                    let out_g = unsafe { out_shared.slice(2 * g * 64, 128) };
                    for pair in 0..2 {
                        let h = 2 * g + pair;
                        let out_h = &mut out_g[pair * 64..(pair + 1) * 64];
                        let m_tot = donor_part.max[pair].max(local_part.max[pair]);
                        let shift_tot = if m_tot == f32::NEG_INFINITY { 0.0 } else { m_tot };
                        out_h.fill(0.0);
                        let mut z_tot = 0.0_f32;
                        for p in [&donor_part, local_part] {
                            if p.max[pair] == f32::NEG_INFINITY && p.denominator[pair] == 0.0 {
                                continue;
                            }
                            let factor = (p.max[pair] - shift_tot).exp();
                            z_tot = p.denominator[pair].mul_add(factor, z_tot);
                            for (y, &x) in out_h.iter_mut().zip(&p.out[pair]) {
                                *y = x.mul_add(factor, *y);
                            }
                        }
                        normalize_sink(out_h, m_tot, z_tot, sinks[h]);
                    }
                });
                return;
            }
            crate::team::for_each_static(groups, |g| {
                // 1. Project this group's 2 heads into donor basis (stack-local L1!)
                let mut qd = [[0.0_f32; 64]; 2];
                let mut pair_shifts = [0.0_f32; 2];
                for pair in 0..2 {
                    let h = 2 * g + pair;
                    let qr = &q[h * 64..(h + 1) * 64];
                    let mk_base = h * HEAD_STRIDE;
                    let a_k = &shared.maps[mk_base..mk_base + 64 * 64];
                    let b_k = &shared.maps[mk_base + 64 * 64..mk_base + 65 * 64];
                    for i in 0..64 {
                        qd[pair][i] = dot64(&a_k[i * 64..(i + 1) * 64], qr);
                    }
                    pair_shifts[pair] = dot64(b_k, qr) * 0.125;
                }

                // 2. Scan donor image patches [patch_start .. patch_end)
                let donor_part = if p_cnt > 0 {
                    let mut raw = Partial::EMPTY;
                    let span = Span {
                        prefix_len: shared.donor_prefix_len,
                        group: g,
                        tail_base: 0,
                        start: shared.patch_start,
                        end: shared.patch_end,
                        q0: &qd[0],
                        q1: &qd[1],
                    };
                    // SAFETY: ISA checked above; `end <= donor_prefix_len`.
                    unsafe { dispatch_donor_single(&shared.donor, &span, &mut raw, self.fast_exp, wide) };
                    collapse_and_map_donor_group(&[raw], g, pair_shifts, &shared.maps, axpy64)
                } else {
                    Partial::EMPTY
                };

                // 3. Scan reader local control + tail records [0 .. local_len)
                let mut local_part = Partial::EMPTY;
                let l_span = Span {
                    prefix_len: self.prefix_len,
                    group: g,
                    tail_base: g * self.tail_capacity,
                    start: 0,
                    end: local_len,
                    q0: &q[2 * g * 64..(2 * g + 1) * 64],
                    q1: &q[(2 * g + 1) * 64..(2 * g + 2) * 64],
                };
                // SAFETY: ISA checked above; `l_span` lies inside `self`.
                unsafe { self.dispatch_single(&l_span, &mut local_part, wide) };

                // 4. Merge donor + local partials and apply sink once directly into `output`
                // SAFETY: each `g` exclusively owns `output[2*g*64 .. (2*g+2)*64]`.
                let out_g = unsafe { out_shared.slice(2 * g * 64, 128) };
                for pair in 0..2 {
                    let h = 2 * g + pair;
                    let out_h = &mut out_g[pair * 64..(pair + 1) * 64];
                    let m_tot = donor_part.max[pair].max(local_part.max[pair]);
                    let shift_tot = if m_tot == f32::NEG_INFINITY { 0.0 } else { m_tot };
                    out_h.fill(0.0);
                    let mut z_tot = 0.0_f32;
                    for p in [&donor_part, &local_part] {
                        if p.max[pair] == f32::NEG_INFINITY && p.denominator[pair] == 0.0 {
                            continue;
                        }
                        let factor = (p.max[pair] - shift_tot).exp();
                        z_tot = p.denominator[pair].mul_add(factor, z_tot);
                        for (y, &x) in out_h.iter_mut().zip(&p.out[pair]) {
                            *y = x.mul_add(factor, *y);
                        }
                    }
                    normalize_sink(out_h, m_tot, z_tot, sinks[h]);
                }
            });
            return;
        }

        let mut q_donor = [0.0_f32; MAX_GROUPS * 128];
        let mut shifts = [GroupShifts::ZERO; MAX_GROUPS];
        project_queries_for_donor(
            q,
            1,
            self.heads,
            &shared.maps,
            dot64,
            &mut q_donor[..self.heads * 64],
            &mut shifts,
        );
        let donor_parts = scan_donor_generic_row(
            shared,
            self.kv_heads,
            &q_donor[..self.heads * 64],
            &shifts,
            0,
            dot64,
            axpy64,
        );
        scan_local_and_merge_generic(self, q, local_len, &donor_parts, sinks, output, selected, |t| t);
    }

    /// Multi-row LastKV decode in reader storage basis (`rows` in `2..=MAX_ROWS` linear or
    /// `1..=MAX_TREE` tree-masked). Fuses query projection, donor `RowsKernel` pass, local
    /// `RowsKernel`/`run_tree_chunk` pass, and online-softmax + sink merge into ONE
    /// `for_each(groups)` barrier per layer!
    #[allow(clippy::too_many_arguments)]
    pub(super) fn multi_shared_stored(
        &self,
        shared: &SharedDonor,
        q: &[f32],
        rows: usize,
        masks: Option<&[u8]>,
        sinks: &[f32],
        output: &mut [f32],
        simd: Simd,
    ) {
        let width = self.heads * 64;
        let selected = simd.resolved();
        let dot64 = kernels::dot_kernel(selected);
        let axpy64 = kernels::axpy_kernel(selected);
        let local_last = self.prefix_len + self.tail_len;
        let local_base = local_last - rows;
        let is_linear = masks.is_none_or(|m| validate_tree_masks(rows, m));
        let mut ancestors = [[0_u8; MAX_ROWS]; MAX_ROWS];
        let mut totals = [0_usize; MAX_ROWS];
        if let Some(m) = masks {
            for (r, &mask) in m.iter().enumerate() {
                let (anc, count) = unpack_mask(mask);
                ancestors[r] = anc;
                totals[r] = local_base + count;
            }
        } else {
            for (r, total) in totals.iter_mut().enumerate().take(rows) {
                *total = local_base + r + 1;
            }
        }

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if KvIsa::has_native_vector(simd) {
            #[cfg(target_arch = "x86_64")]
            let wide = kernels::wide_rows(simd);
            #[cfg(not(target_arch = "x86_64"))]
            let wide = false;
            let groups = self.kv_heads;
            let p_cnt = shared.patch_count();
            let all_rows: [usize; MAX_ROWS] = std::array::from_fn(|i| i);
            let max_total = totals[..rows].iter().copied().max().unwrap_or(0);
            let (chunks, tiles_per_chunk) = super::parts::chunk_plan(p_cnt, self.chunks);
            let out_shared = crate::team::SharedMut::new(output);
            if p_cnt >= 512 && chunks > 1 && crate::team::threads() > groups {
                // 32-task (groups x chunks) multi-row path for >8-thread decode teams!
                let mut q_donor = [0.0_f32; MAX_ROWS * MAX_GROUPS * 128];
                let mut shifts = [GroupShifts::ZERO; MAX_GROUPS];
                let qd_shared = crate::team::SharedMut::new(&mut q_donor);
                let sh_shared = crate::team::SharedMut::new(&mut shifts);
                let donor_slots = groups * rows * chunks;
                let local_slots = groups * rows;
                super::parts::with_verify_parts(donor_slots + local_slots, |buf| {
                    let (donor_buf, rest) = buf.split_at_mut(donor_slots);
                    let local_buf = &mut rest[..local_slots];
                    let dp_shared = crate::team::SharedMut::new(donor_buf);
                    let lp_shared = crate::team::SharedMut::new(local_buf);

                    // 1. Project queries into donor basis + scan local control/tail per group
                    crate::team::for_each_static(groups, |g| {
                        let mut sh_g = GroupShifts::ZERO;
                        for r in 0..rows {
                            let q_row = &q[r * width..(r + 1) * width];
                            // SAFETY: each `(r, g)` exclusively owns 128 floats at `(r * groups + g) * 128`.
                            let qd_rg = unsafe { qd_shared.slice((r * groups + g) * 128, 128) };
                            for pair in 0..2 {
                                let h = 2 * g + pair;
                                let qr = &q_row[h * 64..(h + 1) * 64];
                                let mk_base = h * HEAD_STRIDE;
                                let a_k = &shared.maps[mk_base..mk_base + 64 * 64];
                                let b_k = &shared.maps[mk_base + 64 * 64..mk_base + 65 * 64];
                                let dst = &mut qd_rg[pair * 64..(pair + 1) * 64];
                                for i in 0..64 {
                                    dst[i] = dot64(&a_k[i * 64..(i + 1) * 64], qr);
                                }
                                sh_g.by_row[r][pair] = dot64(b_k, qr) * 0.125;
                            }
                        }
                        unsafe { sh_shared.slice(g, 1)[0] = sh_g };

                        let mut local = [Partial::EMPTY; MAX_ROWS];
                        if is_linear {
                            let spans =
                                self.build_row_spans(q, width, g, 0, max_total, &all_rows[..rows], |r| totals[r]);
                            unsafe {
                                self.dispatch(&mut RowsKernel {
                                    spans: &spans[..rows],
                                    parts: &mut local[..rows],
                                    fast_exp: self.fast_exp,
                                    wide,
                                });
                            }
                        } else {
                            unsafe {
                                self.run_tree_chunk(
                                    q,
                                    width,
                                    g,
                                    0,
                                    max_total,
                                    local_base,
                                    &all_rows[..rows],
                                    &totals,
                                    &ancestors,
                                    wide,
                                    &mut local[..rows],
                                );
                            }
                        }
                        // SAFETY: group `g` exclusively owns `local_buf[g * rows .. (g + 1) * rows]`.
                        unsafe { lp_shared.slice(g * rows, rows).copy_from_slice(&local[..rows]) };
                    });

                    // 2. 32-task (groups * chunks) donor scan writing contiguous `[chunks]` per `(g, r)`
                    crate::team::for_each_static(groups * chunks, |index| {
                        let (g, c) = (index / chunks, index % chunks);
                        let start = shared.patch_start + (c * tiles_per_chunk * TILE).min(p_cnt);
                        let end = shared.patch_start + ((c + 1) * tiles_per_chunk * TILE).min(p_cnt);
                        let mut raw = [Partial::EMPTY; MAX_ROWS];
                        if start < end {
                            let spans: [Span<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                                let r = i.min(rows - 1);
                                let off = (r * groups + g) * 128;
                                Span {
                                    prefix_len: shared.donor_prefix_len,
                                    group: g,
                                    tail_base: 0,
                                    start,
                                    end,
                                    q0: &q_donor[off..off + 64],
                                    q1: &q_donor[off + 64..off + 128],
                                }
                            });
                            unsafe {
                                dispatch_donor_kernel(
                                    &shared.donor,
                                    &mut RowsKernel {
                                        spans: &spans[..rows],
                                        parts: &mut raw[..rows],
                                        fast_exp: self.fast_exp,
                                        wide,
                                    },
                                );
                            }
                        }
                        for (r, &part) in raw.iter().enumerate().take(rows) {
                            // SAFETY: disjoint `(g, r, c)` slot `((g * rows + r) * chunks + c)`.
                            unsafe { dp_shared.slice((g * rows + r) * chunks + c, 1)[0] = part };
                        }
                    });

                    // 3. Collapse chunks + map V + merge local + normalize sink per group
                    crate::team::for_each_static(groups, |g| {
                        for r in 0..rows {
                            let base = (g * rows + r) * chunks;
                            let dp = collapse_and_map_donor_group(
                                &donor_buf[base..base + chunks],
                                g,
                                shifts[g].by_row[r],
                                &shared.maps,
                                axpy64,
                            );
                            let lp = &local_buf[g * rows + r];
                            // SAFETY: each `g` exclusively owns `output[r * width + 2*g*64 .. +128]`.
                            let out_g = unsafe { out_shared.slice(r * width + 2 * g * 64, 128) };
                            for pair in 0..2 {
                                let h = 2 * g + pair;
                                let out_h = &mut out_g[pair * 64..(pair + 1) * 64];
                                let m_tot = dp.max[pair].max(lp.max[pair]);
                                let shift_tot = if m_tot == f32::NEG_INFINITY { 0.0 } else { m_tot };
                                out_h.fill(0.0);
                                let mut z_tot = 0.0_f32;
                                for p in [&dp, lp] {
                                    if p.max[pair] == f32::NEG_INFINITY && p.denominator[pair] == 0.0 {
                                        continue;
                                    }
                                    let factor = (p.max[pair] - shift_tot).exp();
                                    z_tot = p.denominator[pair].mul_add(factor, z_tot);
                                    for (y, &x) in out_h.iter_mut().zip(&p.out[pair]) {
                                        *y = x.mul_add(factor, *y);
                                    }
                                }
                                normalize_sink(out_h, m_tot, z_tot, sinks[h]);
                            }
                        }
                    });
                });
                return;
            }

            crate::team::for_each_static(groups, |g| {
                // 1. Project this group's 2 heads across all `rows` into stack-local L1!
                let mut qd = [[[0.0_f32; 64]; 2]; MAX_ROWS];
                let mut pair_shifts = [[0.0_f32; 2]; MAX_ROWS];
                for r in 0..rows {
                    let q_row = &q[r * width..(r + 1) * width];
                    for pair in 0..2 {
                        let h = 2 * g + pair;
                        let qr = &q_row[h * 64..(h + 1) * 64];
                        let mk_base = h * HEAD_STRIDE;
                        let a_k = &shared.maps[mk_base..mk_base + 64 * 64];
                        let b_k = &shared.maps[mk_base + 64 * 64..mk_base + 65 * 64];
                        for i in 0..64 {
                            qd[r][pair][i] = dot64(&a_k[i * 64..(i + 1) * 64], qr);
                        }
                        pair_shifts[r][pair] = dot64(b_k, qr) * 0.125;
                    }
                }

                // 2. Single `RowsKernel` pass over donor image patches [patch_start..patch_end)
                let mut donor_mapped = [Partial::EMPTY; MAX_ROWS];
                if p_cnt > 0 {
                    let spans: [Span<'_>; MAX_ROWS] = std::array::from_fn(|i| {
                        let r = i.min(rows - 1);
                        Span {
                            prefix_len: shared.donor_prefix_len,
                            group: g,
                            tail_base: 0,
                            start: shared.patch_start,
                            end: shared.patch_end,
                            q0: &qd[r][0],
                            q1: &qd[r][1],
                        }
                    });
                    let mut raw = [Partial::EMPTY; MAX_ROWS];
                    // SAFETY: ISA checked above; all spans share `(g, donor_prefix_len, start, end)`.
                    unsafe {
                        dispatch_donor_kernel(
                            &shared.donor,
                            &mut RowsKernel {
                                spans: &spans[..rows],
                                parts: &mut raw[..rows],
                                fast_exp: self.fast_exp,
                                wide,
                            },
                        );
                    }
                    for r in 0..rows {
                        donor_mapped[r] =
                            collapse_and_map_donor_group(&[raw[r]], g, pair_shifts[r], &shared.maps, axpy64);
                    }
                }

                // 3. Scan reader local control + tail records [0 .. totals[r])
                let mut local = [Partial::EMPTY; MAX_ROWS];
                if is_linear {
                    let spans = self.build_row_spans(q, width, g, 0, max_total, &all_rows[..rows], |r| totals[r]);
                    // SAFETY: ISA checked above; all `rows` start together at 0.
                    unsafe {
                        self.dispatch(&mut RowsKernel {
                            spans: &spans[..rows],
                            parts: &mut local[..rows],
                            fast_exp: self.fast_exp,
                            wide,
                        });
                    }
                } else {
                    // SAFETY: ISA checked above; tree masks validated.
                    unsafe {
                        self.run_tree_chunk(
                            q,
                            width,
                            g,
                            0,
                            max_total,
                            local_base,
                            &all_rows[..rows],
                            &totals,
                            &ancestors,
                            wide,
                            &mut local[..rows],
                        );
                    }
                }

                // 4. Merge donor + local partials and apply sink once directly into `output`
                for r in 0..rows {
                    // SAFETY: each `g` exclusively owns `output[r * width + 2*g*64 .. +128]`.
                    let out_g = unsafe { out_shared.slice(r * width + 2 * g * 64, 128) };
                    for pair in 0..2 {
                        let h = 2 * g + pair;
                        let out_h = &mut out_g[pair * 64..(pair + 1) * 64];
                        let dp = &donor_mapped[r];
                        let lp = &local[r];
                        let m_tot = dp.max[pair].max(lp.max[pair]);
                        let shift_tot = if m_tot == f32::NEG_INFINITY { 0.0 } else { m_tot };
                        out_h.fill(0.0);
                        let mut z_tot = 0.0_f32;
                        for p in [dp, lp] {
                            if p.max[pair] == f32::NEG_INFINITY && p.denominator[pair] == 0.0 {
                                continue;
                            }
                            let factor = (p.max[pair] - shift_tot).exp();
                            z_tot = p.denominator[pair].mul_add(factor, z_tot);
                            for (y, &x) in out_h.iter_mut().zip(&p.out[pair]) {
                                *y = x.mul_add(factor, *y);
                            }
                        }
                        normalize_sink(out_h, m_tot, z_tot, sinks[h]);
                    }
                }
            });
            return;
        }

        let mut q_donor = [0.0_f32; MAX_ROWS * MAX_GROUPS * 128];
        let mut shifts = [GroupShifts::ZERO; MAX_GROUPS];
        project_queries_for_donor(
            q,
            rows,
            self.heads,
            &shared.maps,
            dot64,
            &mut q_donor[..rows * width],
            &mut shifts,
        );
        for r in 0..rows {
            let donor_parts = scan_donor_generic_row(
                shared,
                self.kv_heads,
                &q_donor[r * width..(r + 1) * width],
                &shifts,
                r,
                dot64,
                axpy64,
            );
            scan_local_and_merge_generic(
                self,
                &q[r * width..(r + 1) * width],
                totals[r],
                &donor_parts,
                sinks,
                &mut output[r * width..(r + 1) * width],
                selected,
                |logical| {
                    if is_linear || logical < local_base {
                        logical
                    } else {
                        local_base + ancestors[r][logical - local_base] as usize
                    }
                },
            );
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::quant::rotation::{self, Block};

    fn test_config() -> ModelConfig {
        serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap()
    }

    /// Build exact 64x64 rotation matrix R_t (`[64][64]`) matching `rotation.rs` (`x_stored = x_canon @ R_t^T`).
    fn rot_matrix(b0: Block, b1: Block) -> [[f64; 64]; 64] {
        let mut r = [[0.0_f64; 64]; 64];
        for col in 0..64 {
            let mut e = [0.0_f32; 64];
            e[col] = 1.0;
            let mut lo = [0.0_f32; 32];
            let mut hi = [0.0_f32; 32];
            lo.copy_from_slice(&e[..32]);
            hi.copy_from_slice(&e[32..]);
            rotation::rotate(&mut lo, b0);
            rotation::rotate(&mut hi, b1);
            for row in 0..32 {
                r[row][col] = lo[row] as f64;
                r[32 + row][col] = hi[row] as f64;
            }
        }
        r
    }

    /// Fold canonical `[16, 2, 65, 64]` map exactly like `research/unified/quant.py::fold_lastkv_map_general`.
    fn fold_map(canon: &[f32], donor_rot: bool, reader_rot: bool) -> Arc<[f32]> {
        let rk = rot_matrix(Block::Temporal, Block::Spatial);
        let rv = rot_matrix(Block::ValueLow, Block::ValueHigh);
        let rots = [rk, rv];
        let mut out = vec![0.0_f32; LASTKV_MAP_LEN];
        for h in 0..16 {
            for t in 0..2 {
                let r = &rots[t];
                let base = h * HEAD_STRIDE + t * HEAD_MAT_STRIDE;
                let mut a = [[0.0_f64; 64]; 64];
                let mut b = [0.0_f64; 64];
                for i in 0..64 {
                    for j in 0..64 {
                        a[i][j] = canon[base + i * 64 + j] as f64;
                    }
                    b[i] = canon[base + 64 * 64 + i] as f64;
                }
                if donor_rot {
                    // A <- (R / 32) @ A
                    let mut tmp = [[0.0_f64; 64]; 64];
                    for i in 0..64 {
                        for k in 0..64 {
                            let rik = r[i][k] / 32.0;
                            for j in 0..64 {
                                tmp[i][j] += rik * a[k][j];
                            }
                        }
                    }
                    a = tmp;
                }
                if reader_rot {
                    // A <- A @ R^T, B <- B @ R^T
                    let mut tmp = [[0.0_f64; 64]; 64];
                    for i in 0..64 {
                        for j in 0..64 {
                            let mut s = 0.0;
                            for k in 0..64 {
                                s += a[i][k] * r[j][k];
                            }
                            tmp[i][j] = s;
                        }
                    }
                    a = tmp;
                    let mut tb = [0.0_f64; 64];
                    for j in 0..64 {
                        let mut s = 0.0;
                        for k in 0..64 {
                            s += b[k] * r[j][k];
                        }
                        tb[j] = s;
                    }
                    b = tb;
                }
                for i in 0..64 {
                    for j in 0..64 {
                        out[base + i * 64 + j] = a[i][j] as f32;
                    }
                    out[base + 64 * 64 + i] = b[i] as f32;
                }
            }
        }
        Arc::from(out)
    }

    /// Reference canonical FP64 oracle for LastKV decode attention over dequantized donor patches + reader local KV.
    #[allow(clippy::too_many_arguments)]
    fn reference_lastkv_decode_row(
        donor: &SplitPrefix,
        reader: &SplitPrefix,
        patch_start: usize,
        patch_end: usize,
        canon_map: &[f32],
        q: &[f32],
        sinks: &[f32],
        tail_indices: &[usize],
    ) -> Vec<f32> {
        let (dk, dv) = donor.dequantized_compact();
        let (rk, rv) = reader.dequantized_compact();
        let mut dk_canon = dk;
        let mut dv_canon = dv;
        if donor.rotated {
            // Unrotate donor dequantized K and V back to canonical basis
            for h in 0..donor.heads {
                for t in 0..donor.prefix_len {
                    let base = (t * donor.heads + h) * 64;
                    let mut lo = [0.0_f32; 32];
                    let mut hi = [0.0_f32; 32];
                    lo.copy_from_slice(&dk_canon[base..base + 32]);
                    hi.copy_from_slice(&dk_canon[base + 32..base + 64]);
                    rotation::unrotate(&mut lo, Block::Temporal);
                    rotation::unrotate(&mut hi, Block::Spatial);
                    dk_canon[base..base + 32].copy_from_slice(&lo);
                    dk_canon[base + 32..base + 64].copy_from_slice(&hi);
                }
            }
            for g in 0..donor.kv_heads {
                for t in 0..donor.prefix_len {
                    let base = (t * donor.kv_heads + g) * 64;
                    let mut lo = [0.0_f32; 32];
                    let mut hi = [0.0_f32; 32];
                    lo.copy_from_slice(&dv_canon[base..base + 32]);
                    hi.copy_from_slice(&dv_canon[base + 32..base + 64]);
                    rotation::unrotate(&mut lo, Block::ValueLow);
                    rotation::unrotate(&mut hi, Block::ValueHigh);
                    dv_canon[base..base + 32].copy_from_slice(&lo);
                    dv_canon[base + 32..base + 64].copy_from_slice(&hi);
                }
            }
        }
        let mut rk_canon = rk;
        let mut rv_canon = rv;
        if reader.rotated {
            for h in 0..reader.heads {
                for t in 0..reader.prefix_len {
                    let base = (t * reader.heads + h) * 64;
                    let mut lo = [0.0_f32; 32];
                    let mut hi = [0.0_f32; 32];
                    lo.copy_from_slice(&rk_canon[base..base + 32]);
                    hi.copy_from_slice(&rk_canon[base + 32..base + 64]);
                    rotation::unrotate(&mut lo, Block::Temporal);
                    rotation::unrotate(&mut hi, Block::Spatial);
                    rk_canon[base..base + 32].copy_from_slice(&lo);
                    rk_canon[base + 32..base + 64].copy_from_slice(&hi);
                }
            }
            for g in 0..reader.kv_heads {
                for t in 0..reader.prefix_len {
                    let base = (t * reader.kv_heads + g) * 64;
                    let mut lo = [0.0_f32; 32];
                    let mut hi = [0.0_f32; 32];
                    lo.copy_from_slice(&rv_canon[base..base + 32]);
                    hi.copy_from_slice(&rv_canon[base + 32..base + 64]);
                    rotation::unrotate(&mut lo, Block::ValueLow);
                    rotation::unrotate(&mut hi, Block::ValueHigh);
                    rv_canon[base..base + 32].copy_from_slice(&lo);
                    rv_canon[base + 32..base + 64].copy_from_slice(&hi);
                }
            }
        }

        let mut out = vec![0.0_f32; reader.heads * 64];
        for h in 0..reader.heads {
            let g = h / 2;
            let qh = &q[h * 64..(h + 1) * 64];
            let mk = &canon_map[h * HEAD_STRIDE..h * HEAD_STRIDE + HEAD_MAT_STRIDE];
            let mv = &canon_map[h * HEAD_STRIDE + HEAD_MAT_STRIDE..h * HEAD_STRIDE + 2 * HEAD_MAT_STRIDE];
            let mut ks: Vec<[f64; 64]> = Vec::new();
            let mut vs: Vec<[f64; 64]> = Vec::new();
            // 1. Mapped donor image patches [patch_start..patch_end)
            for p in patch_start..patch_end {
                let dkb = &dk_canon[(p * donor.heads + h) * 64..][..64];
                let dvb = &dv_canon[(p * donor.kv_heads + g) * 64..][..64];
                let mut km = [0.0_f64; 64];
                let mut vm = [0.0_f64; 64];
                for j in 0..64 {
                    km[j] = mk[64 * 64 + j] as f64;
                    vm[j] = mv[64 * 64 + j] as f64;
                    for i in 0..64 {
                        km[j] += dkb[i] as f64 * mk[i * 64 + j] as f64;
                        vm[j] += dvb[i] as f64 * mv[i * 64 + j] as f64;
                    }
                }
                ks.push(km);
                vs.push(vm);
            }
            // 2. Reader local control prefix
            for t in 0..reader.prefix_len {
                let mut km = [0.0_f64; 64];
                let mut vm = [0.0_f64; 64];
                for d in 0..64 {
                    km[d] = rk_canon[(t * reader.heads + h) * 64 + d] as f64;
                    vm[d] = rv_canon[(t * reader.kv_heads + g) * 64 + d] as f64;
                }
                ks.push(km);
                vs.push(vm);
            }
            // 3. Reader tail positions
            for &ti in tail_indices {
                let mut kt = [0.0_f32; 64];
                let mut vt = [0.0_f32; 64];
                for d in 0..64 {
                    kt[d] = reader.tail_value(g, ti, d);
                    vt[d] = reader.tail_value(g, ti, 64 + d);
                }
                if reader.rotated {
                    let mut lo = [0.0_f32; 32];
                    let mut hi = [0.0_f32; 32];
                    lo.copy_from_slice(&kt[..32]);
                    hi.copy_from_slice(&kt[32..]);
                    rotation::unrotate(&mut lo, Block::Temporal);
                    rotation::unrotate(&mut hi, Block::Spatial);
                    kt[..32].copy_from_slice(&lo);
                    kt[32..].copy_from_slice(&hi);
                    lo.copy_from_slice(&vt[..32]);
                    hi.copy_from_slice(&vt[32..]);
                    rotation::unrotate(&mut lo, Block::ValueLow);
                    rotation::unrotate(&mut hi, Block::ValueHigh);
                    vt[..32].copy_from_slice(&lo);
                    vt[32..].copy_from_slice(&hi);
                }
                let mut km = [0.0_f64; 64];
                let mut vm = [0.0_f64; 64];
                for d in 0..64 {
                    km[d] = kt[d] as f64;
                    vm[d] = vt[d] as f64;
                }
                ks.push(km);
                vs.push(vm);
            }
            let mut logits = Vec::with_capacity(ks.len());
            let mut max = f64::NEG_INFINITY;
            for k in &ks {
                let mut dot = 0.0_f64;
                for d in 0..64 {
                    dot += qh[d] as f64 * k[d];
                }
                let l = dot * 0.125;
                logits.push(l);
                max = max.max(l);
            }
            let mut denom = 0.0_f64;
            let mut acc = [0.0_f64; 64];
            for (l, v) in logits.iter().zip(&vs) {
                let w = (*l - max).exp();
                denom += w;
                for d in 0..64 {
                    acc[d] += w * v[d];
                }
            }
            let lse = max + denom.ln();
            let sink_gate = 1.0 / (1.0 + (sinks[h] as f64 - lse).exp());
            for d in 0..64 {
                out[h * 64 + d] = ((acc[d] / denom) * sink_gate) as f32;
            }
        }
        out
    }

    #[test]
    fn lastkv_all_four_basis_combinations_single_rows_and_tree_match_oracle() {
        let c = test_config();
        let patch_start = 5usize;
        let patch_cnt = 139usize; // intentionally crosses TILE=128 + odd start=5!
        let patch_end = patch_start + patch_cnt;
        let full_plen = patch_end + 11; // 5 + 139 + 11 = 155
        let cap = full_plen + 64;

        let mut seed = 0x1234_5678_9abc_def0_u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 33) as i32) as f32) / (i32::MAX as f32)
        };

        // Donor and reader prefix K/V (GQA temporal half identical within each pair!)
        let make_kv = |next_f32: &mut dyn FnMut() -> f32| {
            let mut k = vec![0.0_f32; full_plen * c.query_dim()];
            let mut v = vec![0.0_f32; full_plen * c.kv_dim()];
            for t in 0..full_plen {
                for g in 0..c.n_kv_heads {
                    let mut temp = [0.0_f32; 32];
                    for d in 0..32 {
                        temp[d] = next_f32();
                    }
                    for pair in 0..2 {
                        let base = (t * c.n_heads + 2 * g + pair) * 64;
                        k[base..base + 32].copy_from_slice(&temp);
                        for d in 0..32 {
                            k[base + 32 + d] = next_f32();
                        }
                    }
                    for d in 0..64 {
                        v[(t * c.n_kv_heads + g) * 64 + d] = next_f32();
                    }
                }
            }
            (k, v)
        };
        let (dk, dv) = make_kv(&mut next_f32);
        let (rk, rv) = make_kv(&mut next_f32);
        let canon_map: Vec<f32> = (0..LASTKV_MAP_LEN).map(|_| next_f32() * 0.25).collect();
        let sinks: Vec<f32> = (0..c.n_heads).map(|_| next_f32() * 0.5).collect();
        let tail_rows = 5usize;
        let mut tail_k = vec![0.0_f32; tail_rows * c.query_dim()];
        let mut tail_v = vec![0.0_f32; tail_rows * c.query_dim()];
        for r in 0..tail_rows {
            for g in 0..c.n_kv_heads {
                let mut kh = [0.0_f32; 64];
                let mut vh = [0.0_f32; 64];
                for d in 0..64 {
                    kh[d] = next_f32();
                    vh[d] = next_f32();
                }
                for pair in 0..2 {
                    let base = (r * c.n_heads + 2 * g + pair) * 64;
                    tail_k[base..base + 64].copy_from_slice(&kh);
                    tail_v[base..base + 64].copy_from_slice(&vh);
                }
            }
        }
        let q_multi: Vec<f32> = (0..tail_rows * c.query_dim()).map(|_| next_f32()).collect();

        // Verify ALL 4 (donor_mode, reader_mode) combinations: Q4Rot->Q4Rot, Q4Rot->Q8, Q8->Q4Rot, Q8->Q8!
        for &(d_mode, r_mode) in &[
            (Kv::Q4Rot, Kv::Q4Rot),
            (Kv::Q4Rot, Kv::Q8),
            (Kv::Q8, Kv::Q4Rot),
            (Kv::Q8, Kv::Q8),
        ] {
            let donor = SplitPrefix::from_compact(&dk, &dv, full_plen, cap, &c, d_mode, Some(4)).unwrap();
            let mut reader = SplitPrefix::from_compact_control_slice_with_simd(
                &rk,
                &rv,
                full_plen,
                patch_start,
                patch_end,
                cap,
                &c,
                r_mode,
                Some(4),
                Simd::Auto,
            )
            .unwrap();
            assert_eq!(reader.prefix_len(), 16);
            let folded = fold_map(&canon_map, donor.rotated, reader.rotated);
            reader
                .attach_shared_donor(donor.records_arc(), donor.prefix_len(), patch_start, patch_end, folded)
                .unwrap();
            assert_eq!(reader.logical_prefix_len(), full_plen);
            reader.append(&tail_k, &tail_v);

            // 1. Single-row decode across Scalar and Auto (AVX-512/AVX2)
            let q1 = &q_multi[..c.query_dim()];
            let oracle_1 = reference_lastkv_decode_row(
                &donor,
                &reader,
                patch_start,
                patch_end,
                &canon_map,
                q1,
                &sinks,
                &[0, 1, 2, 3, 4],
            );
            for simd in [Simd::Scalar, Simd::Auto] {
                let mut out1 = vec![0.0_f32; c.query_dim()];
                reader.attention_decode(q1, full_plen + tail_rows, &sinks, &mut out1, simd);
                let max_err = out1
                    .iter()
                    .zip(&oracle_1)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err < 1.5e-5,
                    "single-row LastKV mismatch ({d_mode:?}->{r_mode:?}, {simd:?}): max_err={max_err}"
                );
            }

            // 2. 5-row linear speculative verify
            for simd in [Simd::Scalar, Simd::Auto] {
                let mut out5 = vec![0.0_f32; tail_rows * c.query_dim()];
                reader.attention_decode_rows(&q_multi, tail_rows, &sinks, &mut out5, simd);
                for r in 0..tail_rows {
                    let tails: Vec<usize> = (0..=r).collect();
                    let oracle_r = reference_lastkv_decode_row(
                        &donor,
                        &reader,
                        patch_start,
                        patch_end,
                        &canon_map,
                        &q_multi[r * c.query_dim()..(r + 1) * c.query_dim()],
                        &sinks,
                        &tails,
                    );
                    let max_err = out5[r * c.query_dim()..(r + 1) * c.query_dim()]
                        .iter()
                        .zip(&oracle_r)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_err < 1.5e-5,
                        "5-row verify LastKV mismatch row={r} ({d_mode:?}->{r_mode:?}, {simd:?}): max_err={max_err}"
                    );
                }
            }

            // 3. Non-linear 5-node speculative tree verify (masks: 0->[0], 1->[0,1], 2->[0,2], 3->[0,1,3], 4->[0,2,4])
            let masks: [u8; 5] = [0b00001, 0b00011, 0b00101, 0b01011, 0b10101];
            let expected_anc: [&[usize]; 5] = [&[0], &[0, 1], &[0, 2], &[0, 1, 3], &[0, 2, 4]];
            for simd in [Simd::Scalar, Simd::Auto] {
                let mut out_tree = vec![0.0_f32; tail_rows * c.query_dim()];
                reader.attention_decode_tree(&q_multi, tail_rows, &masks, &sinks, &mut out_tree, simd);
                for r in 0..tail_rows {
                    let oracle_r = reference_lastkv_decode_row(
                        &donor,
                        &reader,
                        patch_start,
                        patch_end,
                        &canon_map,
                        &q_multi[r * c.query_dim()..(r + 1) * c.query_dim()],
                        &sinks,
                        expected_anc[r],
                    );
                    let max_err = out_tree[r * c.query_dim()..(r + 1) * c.query_dim()]
                        .iter()
                        .zip(&oracle_r)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_err < 1.5e-5,
                        "tree verify LastKV mismatch row={r} ({d_mode:?}->{r_mode:?}, {simd:?}): max_err={max_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn lastkv_empty_image_span_stays_finite() {
        let c = test_config();
        let full_plen = 16usize;
        let cap = 32usize;
        let k = vec![0.1_f32; full_plen * c.query_dim()];
        let v = vec![0.2_f32; full_plen * c.kv_dim()];
        let donor = SplitPrefix::from_compact(&k, &v, full_plen, cap, &c, Kv::Q4Rot, Some(4)).unwrap();
        let mut reader = SplitPrefix::from_compact_control_slice_with_simd(
            &k,
            &v,
            full_plen,
            5,
            5,
            cap,
            &c,
            Kv::Q8,
            Some(4),
            Simd::Auto,
        )
        .unwrap();
        reader
            .attach_shared_donor(
                donor.records_arc(),
                donor.prefix_len(),
                5,
                5,
                Arc::from(vec![0.0; LASTKV_MAP_LEN]),
            )
            .unwrap();
        let q = vec![0.3_f32; c.query_dim()];
        let sinks = vec![0.0_f32; c.n_heads];
        let mut out = vec![0.0_f32; c.query_dim()];
        reader.attention_decode(&q, full_plen, &sinks, &mut out, Simd::Auto);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "empty image span produced non-finite output"
        );
    }

    #[test]
    fn lastkv_32_task_chunked_12_thread_matches_oracle() {
        let c = test_config();
        let patch_start = 5usize;
        let patch_end = 5 + 640; // >= 512 triggers 32-task (8 groups x 4 chunks) on 12T!
        let full_plen = patch_end + 11;
        let tail_rows = 5usize;
        let cap = full_plen + tail_rows + 8;

        let mut st = 0x5555_1234_u64;
        let mut next_f32 = || -> f32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((st >> 33) as u32) as f32 / (u32::MAX as f32) - 0.5) * 2.0
        };
        let mut k_pre = vec![0.0_f32; full_plen * c.query_dim()];
        let v_pre: Vec<f32> = (0..full_plen * c.kv_dim()).map(|_| next_f32()).collect();
        for pos in 0..full_plen {
            for g in 0..c.n_kv_heads {
                let mut t_k = [0.0_f32; 32];
                for d in 0..32 {
                    t_k[d] = next_f32();
                }
                for pair in 0..2 {
                    let base = (pos * c.n_heads + 2 * g + pair) * 64;
                    k_pre[base..base + 32].copy_from_slice(&t_k);
                    for d in 32..64 {
                        k_pre[base + d] = next_f32();
                    }
                }
            }
        }
        let mut k_tail = vec![0.0_f32; tail_rows * c.query_dim()];
        let mut v_tail = vec![0.0_f32; tail_rows * c.query_dim()];
        for r in 0..tail_rows {
            for g in 0..c.n_kv_heads {
                let mut kh = [0.0_f32; 64];
                let mut vh = [0.0_f32; 64];
                for d in 0..64 {
                    kh[d] = next_f32();
                    vh[d] = next_f32();
                }
                for pair in 0..2 {
                    let base = (r * c.n_heads + 2 * g + pair) * 64;
                    k_tail[base..base + 64].copy_from_slice(&kh);
                    v_tail[base..base + 64].copy_from_slice(&vh);
                }
            }
        }
        let q_multi: Vec<f32> = (0..tail_rows * c.query_dim()).map(|_| next_f32()).collect();
        let sinks: Vec<f32> = (0..c.n_heads).map(|_| next_f32() * 0.5).collect();
        let canon_map: Vec<f32> = (0..LASTKV_MAP_LEN).map(|_| next_f32() * 0.15).collect();

        let donor =
            SplitPrefix::from_compact_with_simd(&k_pre, &v_pre, full_plen, cap, &c, Kv::Q8, Some(4), Simd::Auto)
                .unwrap();
        let mut reader = SplitPrefix::from_compact_control_slice_with_simd(
            &k_pre,
            &v_pre,
            full_plen,
            patch_start,
            patch_end,
            cap,
            &c,
            Kv::Q8,
            Some(4),
            Simd::Auto,
        )
        .unwrap();
        reader
            .attach_shared_donor(
                donor.records_arc(),
                donor.prefix_len(),
                patch_start,
                patch_end,
                Arc::from(canon_map.clone()),
            )
            .unwrap();
        reader.append(&k_tail, &v_tail);

        // Enter a 12-thread Team (> 8 groups) to exercise the 32-task chunked path!
        let team = crate::team::Team::new(12).unwrap();
        let _guard = team.enter(12).unwrap();

        // 1. Single-row 32-task chunked decode
        let mut out1 = vec![0.0_f32; c.query_dim()];
        reader.attention_decode(
            &q_multi[..c.query_dim()],
            full_plen + tail_rows,
            &sinks,
            &mut out1,
            Simd::Auto,
        );
        let oracle1 = reference_lastkv_decode_row(
            &donor,
            &reader,
            patch_start,
            patch_end,
            &canon_map,
            &q_multi[..c.query_dim()],
            &sinks,
            &[0, 1, 2, 3, 4],
        );
        let err1 = out1
            .iter()
            .zip(&oracle1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(err1 < 1.5e-5, "32-task 1-row LastKV mismatch: {err1}");

        // 2. 5-row linear 32-task chunked verify
        let mut out5 = vec![0.0_f32; tail_rows * c.query_dim()];
        reader.attention_decode_rows(&q_multi, tail_rows, &sinks, &mut out5, Simd::Auto);
        for r in 0..tail_rows {
            let anc: Vec<usize> = (0..=r).collect();
            let oracle_r = reference_lastkv_decode_row(
                &donor,
                &reader,
                patch_start,
                patch_end,
                &canon_map,
                &q_multi[r * c.query_dim()..(r + 1) * c.query_dim()],
                &sinks,
                &anc,
            );
            let err_r = out5[r * c.query_dim()..(r + 1) * c.query_dim()]
                .iter()
                .zip(&oracle_r)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(err_r < 1.5e-5, "32-task 5-row LastKV mismatch row={r}: {err_r}");
        }

        // 3. 5-node non-linear tree 32-task chunked verify
        let masks: [u8; 5] = [0b00001, 0b00011, 0b00101, 0b01011, 0b10101];
        let expected_anc: [&[usize]; 5] = [&[0], &[0, 1], &[0, 2], &[0, 1, 3], &[0, 2, 4]];
        let mut out_t = vec![0.0_f32; tail_rows * c.query_dim()];
        reader.attention_decode_tree(&q_multi, tail_rows, &masks, &sinks, &mut out_t, Simd::Auto);
        for r in 0..tail_rows {
            let oracle_r = reference_lastkv_decode_row(
                &donor,
                &reader,
                patch_start,
                patch_end,
                &canon_map,
                &q_multi[r * c.query_dim()..(r + 1) * c.query_dim()],
                &sinks,
                expected_anc[r],
            );
            let err_r = out_t[r * c.query_dim()..(r + 1) * c.query_dim()]
                .iter()
                .zip(&oracle_r)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(err_r < 1.5e-5, "32-task tree LastKV mismatch row={r}: {err_r}");
        }
    }
}

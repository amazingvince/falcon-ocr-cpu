//! The prefill passes of a layer that run beside attention: the fused QKV
//! pass (split, per-head RMS norm, RoPE and the compact cache append in one
//! row kernel) and the panel-GEMM projections of a quantized body.
use std::mem::MaybeUninit;

use anyhow::{Result, bail, ensure};
use rayon::prelude::*;

use crate::{
    config::ModelConfig,
    kernels::{self, PrefillProjection as Projection},
    quant::{
        Kv,
        kv::{MAX_GROUPS, PrefixSealer},
    },
    team::SharedMut,
};

use super::{
    Layer, Weight,
    cache::{LayerCache, Workspace},
    profile::PhaseClock,
    rope::row_scales,
};

/// Maximum query row width supported by stack-local direct-seal buffers (`2 * MAX_GROUPS * 64`).
const MAX_SEAL_QDIM: usize = 2 * MAX_GROUPS * 64;
/// Maximum unique KV row width supported by stack-local direct-seal buffers (`MAX_GROUPS * 64`).
const MAX_SEAL_KDIM: usize = MAX_GROUPS * 64;

/// Cache-line-aligned uninitialized stack buffer for per-row normalized/rotated `k` and `v`.
#[repr(C, align(64))]
struct AlignedRow<const N: usize>([MaybeUninit<f32>; N]);

impl<const N: usize> AlignedRow<N> {
    /// Return a 64-byte-aligned uninitialized buffer of `N` `f32` slots.
    #[inline(always)]
    fn uninit() -> Self {
        Self([const { MaybeUninit::uninit() }; N])
    }
}

/// Resize optional BF16 prefill attention buffers (`keys`: `[head][rows][32]`,
/// `values`: `[kv_head][rows.div_ceil(2)][64]`) and wrap their base pointers.
fn prepare_bf16(
    c: &ModelConfig,
    rows: usize,
    bf16: Option<(&mut Vec<u32>, &mut Vec<u32>)>,
) -> Option<(SharedMut<u32>, SharedMut<u32>)> {
    let pairs = rows.div_ceil(2);
    bf16.map(|(keys, values)| {
        assert!(
            c.head_dim == 64 && kernels::prefill_bf16_rows_available(),
            "BF16 prefill row storage requires 64-wide heads and AVX512-BF16"
        );
        keys.resize(c.n_heads * rows * (c.head_dim / 2), 0);
        values.resize(c.n_kv_heads * pairs * c.head_dim, 0);
        (SharedMut::new(&mut keys[..]), SharedMut::new(&mut values[..]))
    })
}

/// Run [`fused_row_native`] (when `vector` is `true`) or [`fused_row`] and
/// return the freshly initialized `k` and `v` slices.
///
/// # Safety
/// If `vector` is `true`, [`native_row_available`] must hold and `c.head_dim` must be `64`.
#[inline(always)]
unsafe fn compute_row<'a>(
    c: &ModelConfig,
    vector: bool,
    src: &[f32],
    rope: &[[f32; 2]],
    q_dst: &mut [f32],
    k: &'a mut [MaybeUninit<f32>],
    v: &'a mut [MaybeUninit<f32>],
) -> (&'a [f32], &'a [f32]) {
    if vector {
        // SAFETY: caller verified `native_row_available()` and `c.head_dim == 64`.
        unsafe { fused_row_native(c, src, rope, q_dst, k, v) };
    } else {
        fused_row(c, src, rope, q_dst, k, v);
    }
    // SAFETY: `fused_row*` initialized every slot of `k` and `v`.
    unsafe {
        (
            std::slice::from_raw_parts(k.as_ptr().cast::<f32>(), k.len()),
            std::slice::from_raw_parts(v.as_ptr().cast::<f32>(), v.len()),
        )
    }
}

/// Direct-seal variant of [`fused_prefix_rows`]: writes `q` and the packed BF16
/// attention buffers while sealing each row pair directly from stack-local
/// `k`/`v` scratch into a preallocated [`crate::quant::kv::SplitPrefix`],
/// skipping FP32 `prefix_k` and `v` materialization entirely. Replaces `cache`
/// with `LayerCache::Split` only after every row pair succeeds, returning
/// allocated cache bytes before and after sealing.
#[allow(clippy::too_many_arguments)]
pub(super) fn fused_prefix_rows_sealed(
    c: &ModelConfig,
    rows: usize,
    capacity: usize,
    qkv: &[f32],
    rope: &[[f32; 2]],
    q: &mut [f32],
    cache: &mut LayerCache,
    bf16: Option<(&mut Vec<u32>, &mut Vec<u32>)>,
    format: Kv,
    split_chunks: Option<usize>,
    fast_exp: bool,
    simd: kernels::Simd,
    skip_range: Option<(usize, usize)>,
) -> Result<(usize, usize)> {
    let before = match cache {
        LayerCache::Compact {
            prefix_k,
            generated_k,
            v: values,
            prefix_len,
        } => {
            ensure!(
                *prefix_len == rows && prefix_k.is_empty() && generated_k.is_empty() && values.is_empty(),
                "direct-seal fused prefill requires a fresh single-shot prefix"
            );
            4 * (prefix_k.capacity() + generated_k.capacity() + values.capacity())
        }
        _ => bail!("direct-seal fused prefill requires an unsealed compact cache"),
    };
    let (qdim, kdim) = (c.query_dim(), c.kv_dim());
    let qkv_width = qdim + 2 * kdim;
    let rope_width = c.n_heads * (c.head_dim / 2);
    let mut sealer = PrefixSealer::new(rows, capacity, c, format, split_chunks, simd, skip_range)?;
    debug_assert!(qdim <= MAX_SEAL_QDIM && kdim <= MAX_SEAL_KDIM);
    let vector = c.head_dim == 64 && simd.resolved() != kernels::Simd::Scalar && native_row_available();
    let bf16 = prepare_bf16(c, rows, bf16);
    {
        let writer = sealer.writer();
        q[..rows * qdim]
            .par_chunks_mut(2 * qdim)
            .enumerate()
            .try_for_each(|(pair, q_pair)| -> Result<()> {
                let row0 = 2 * pair;
                let (q0, q1) = if row0 + 1 < rows {
                    let (a, b) = q_pair.split_at_mut(qdim);
                    (a, Some(b))
                } else {
                    (q_pair, None)
                };
                let mut k0_buf = AlignedRow::<MAX_SEAL_QDIM>::uninit();
                let mut v0_buf = AlignedRow::<MAX_SEAL_KDIM>::uninit();
                let mut k1_buf = AlignedRow::<MAX_SEAL_QDIM>::uninit();
                let mut v1_buf = AlignedRow::<MAX_SEAL_KDIM>::uninit();
                let src0 = &qkv[row0 * qkv_width..(row0 + 1) * qkv_width];
                let rope0 = &rope[row0 * rope_width..(row0 + 1) * rope_width];
                // SAFETY: when `vector` is `true`, `native_row_available()` and `head_dim == 64` were checked.
                let (k0, v0) =
                    unsafe { compute_row(c, vector, src0, rope0, q0, &mut k0_buf.0[..qdim], &mut v0_buf.0[..kdim]) };
                let odd = q1.map(|q1| {
                    let row1 = row0 + 1;
                    let src1 = &qkv[row1 * qkv_width..(row1 + 1) * qkv_width];
                    let rope1 = &rope[row1 * rope_width..(row1 + 1) * rope_width];
                    // SAFETY: as above.
                    unsafe { compute_row(c, vector, src1, rope1, q1, &mut k1_buf.0[..qdim], &mut v1_buf.0[..kdim]) }
                });
                if let Some((keys, values)) = &bf16 {
                    // SAFETY: the caller checked `prefill_bf16_rows_available`; buffers
                    // sized above; each pair writes distinct key rows and value-pair slots.
                    unsafe {
                        kernels::store_prefill_bf16_row_pair(
                            k0,
                            v0,
                            odd,
                            pair,
                            rows,
                            c.n_heads,
                            c.n_kv_heads,
                            keys.ptr(),
                            values.ptr(),
                        )
                    };
                }
                // SAFETY: each Rayon chunk handles a distinct `pair`, so `row0` (and `row0 + 1`)
                // are strictly in `0..rows` and disjoint across concurrent tasks.
                unsafe { writer.seal_row_pair(row0, k0, v0, odd) }
            })?;
    }
    // SAFETY: `try_for_each` succeeded for every pair partitioning `0..rows`.
    let packed = unsafe { sealer.finish() }.with_fast_exp(fast_exp);
    let after = packed.bytes();
    *cache = LayerCache::Split(packed);
    Ok((before, after))
}

/// Prefill rows of `qkv` straight into `q` and a compact cache: per row, the
/// query heads and the GQA-expanded key heads are copied, RMS-normalized per
/// head and rotated, keys go to the cache's prefix rows and the unique value
/// heads to its values. Every element sees exactly the operations of the
/// separate split, `rms_norm`, rotation and `LayerCache::append` passes (the
/// AVX2 row keeps `rms_norm_row`'s reduction tree and the rotation's
/// products, so both row kernels are bitwise equal).
#[allow(clippy::too_many_arguments)]
pub(super) fn fused_prefix_rows(
    c: &ModelConfig,
    rows: usize,
    qkv: &[f32],
    rope: &[[f32; 2]],
    q: &mut [f32],
    cache: &mut LayerCache,
    bf16: Option<(&mut Vec<u32>, &mut Vec<u32>)>,
    simd: kernels::Simd,
) {
    let LayerCache::Compact {
        prefix_k, v: values, ..
    } = cache
    else {
        unreachable!("fused prefill needs the compact cache");
    };
    let (qdim, kdim) = (c.query_dim(), c.kv_dim());
    let qkv_width = qdim + 2 * kdim;
    let rope_width = c.n_heads * (c.head_dim / 2);
    prefix_k.reserve_exact(rows * qdim);
    values.reserve_exact(rows * kdim);
    let (k_start, v_start) = (prefix_k.len(), values.len());
    let k_out = crate::team::SharedMut::new(prefix_k.spare_capacity_mut());
    let v_out = crate::team::SharedMut::new(values.spare_capacity_mut());
    let vector = c.head_dim == 64 && simd.resolved() != kernels::Simd::Scalar && native_row_available();
    let bf16 = prepare_bf16(c, rows, bf16);
    q[..rows * qdim]
        .par_chunks_mut(2 * qdim)
        .enumerate()
        .for_each(|(pair, q_pair)| {
            let row0 = 2 * pair;
            let has_odd = row0 + 1 < rows;
            let (q0, q1) = if has_odd {
                let (a, b) = q_pair.split_at_mut(qdim);
                (a, Some(b))
            } else {
                (q_pair, None)
            };
            let run_one = |row: usize, q_dst: &mut [f32]| -> (&[f32], &[f32]) {
                let src = &qkv[row * qkv_width..(row + 1) * qkv_width];
                let rope = &rope[row * rope_width..(row + 1) * rope_width];
                // SAFETY: rows write disjoint, reserved (uninitialized) slots,
                // each fully overwritten before `from_raw_parts` and `set_len` below.
                let (k, v) = unsafe {
                    let k: &mut [std::mem::MaybeUninit<f32>] = k_out.slice(row * qdim, qdim);
                    let v: &mut [std::mem::MaybeUninit<f32>] = v_out.slice(row * kdim, kdim);
                    (k, v)
                };
                // SAFETY: when `vector` is `true`, `native_row_available()` and `head_dim == 64` were checked.
                unsafe { compute_row(c, vector, src, rope, q_dst, k, v) }
            };
            let (k0, v0) = run_one(row0, q0);
            let odd = q1.map(|q1| run_one(row0 + 1, q1));
            if let Some((keys, values)) = &bf16 {
                // SAFETY: the caller checked `prefill_bf16_rows_available`; buffers
                // sized above; each pair writes distinct key rows and value-pair slots.
                unsafe {
                    kernels::store_prefill_bf16_row_pair(
                        k0,
                        v0,
                        odd,
                        pair,
                        rows,
                        c.n_heads,
                        c.n_kv_heads,
                        keys.ptr(),
                        values.ptr(),
                    )
                };
            }
        });
    // SAFETY: every reserved slot of the new rows was written above.
    unsafe {
        prefix_k.set_len(k_start + rows * qdim);
        values.set_len(v_start + rows * kdim);
    }
}

/// One row of `fused_prefix_rows` (portable). Writes every slot of `k` and `v`
/// without reading uninitialized memory.
fn fused_row(
    c: &ModelConfig,
    src: &[f32],
    rope: &[[f32; 2]],
    q: &mut [f32],
    k: &mut [std::mem::MaybeUninit<f32>],
    v: &mut [std::mem::MaybeUninit<f32>],
) {
    let (qdim, kdim, hd) = (c.query_dim(), c.kv_dim(), c.head_dim);
    let group = c.n_heads / c.n_kv_heads;
    let half = hd / 2;
    for head in 0..c.n_heads {
        let q_src = &src[head * hd..(head + 1) * hd];
        let q_scale = kernels::rms_scale(q_src, hd, f32::EPSILON);
        let key_off = qdim + (head / group) * hd;
        let k_src = &src[key_off..key_off + hd];
        let k_scale = kernels::rms_scale(k_src, hd, f32::EPSILON);
        for pair in 0..half {
            let [cos, sin] = rope[head * half + pair];
            let p = head * hd + 2 * pair;
            let (qa, qb) = (q_src[2 * pair] * q_scale, q_src[2 * pair + 1] * q_scale);
            q[p] = qa * cos - qb * sin;
            q[p + 1] = qa * sin + qb * cos;
            let (ka, kb) = (k_src[2 * pair] * k_scale, k_src[2 * pair + 1] * k_scale);
            k[p].write(ka * cos - kb * sin);
            k[p + 1].write(ka * sin + kb * cos);
        }
    }
    let v_src = &src[qdim + kdim..qdim + 2 * kdim];
    // SAFETY: `v_src` and `v` are disjoint `kdim`-element slices.
    unsafe {
        std::ptr::copy_nonoverlapping(v_src.as_ptr(), v.as_mut_ptr().cast::<f32>(), kdim);
    }
}

/// Whether `fused_row_native` runs on this CPU.
fn native_row_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}

/// `fused_row_vector` on the native instruction set.
///
/// # Safety
/// [`native_row_available`] returned true; `head_dim == 64`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_row_native(
    c: &ModelConfig,
    src: &[f32],
    rope: &[[f32; 2]],
    q: &mut [f32],
    k: &mut [std::mem::MaybeUninit<f32>],
    v: &mut [std::mem::MaybeUninit<f32>],
) {
    unsafe { fused_row_vector::<crate::simd::Avx2>(c, src, rope, q, k, v) }
}
#[cfg(target_arch = "aarch64")]
unsafe fn fused_row_native(
    c: &ModelConfig,
    src: &[f32],
    rope: &[[f32; 2]],
    q: &mut [f32],
    k: &mut [std::mem::MaybeUninit<f32>],
    v: &mut [std::mem::MaybeUninit<f32>],
) {
    unsafe { fused_row_vector::<crate::simd::Neon>(c, src, rope, q, k, v) }
}
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn fused_row_native(
    _: &ModelConfig,
    _: &[f32],
    _: &[[f32; 2]],
    _: &mut [f32],
    _: &mut [std::mem::MaybeUninit<f32>],
    _: &mut [std::mem::MaybeUninit<f32>],
) {
    unreachable!("no native vector row on this architecture")
}

/// `fused_row` for 64-wide heads on instruction set `S`: the same reduction
/// tree and products as the portable row, so bitwise equal to it.
///
/// # Safety
/// `S`'s instruction set is enabled in the caller; `head_dim == 64`.
#[inline(always)]
unsafe fn fused_row_vector<S: crate::simd::Simd>(
    c: &ModelConfig,
    src: &[f32],
    rope: &[[f32; 2]],
    q: &mut [f32],
    k: &mut [std::mem::MaybeUninit<f32>],
    v: &mut [std::mem::MaybeUninit<f32>],
) {
    let qdim = c.query_dim();
    let kdim = c.kv_dim();
    let group = c.n_heads / c.n_kv_heads;
    let rope = rope.as_ptr().cast::<f32>();
    let k_ptr = k.as_mut_ptr().cast::<f32>();
    // SAFETY: every head is 64 in-bounds floats; rope holds 32 pairs per head;
    // `v_src` and `v` are disjoint `kdim`-element slices.
    unsafe {
        for head in 0..c.n_heads {
            let factors = rope.add(head * 64);
            norm_rope_head::<S>(src.as_ptr().add(head * 64), factors, q.as_mut_ptr().add(head * 64));
            let key = qdim + (head / group) * 64;
            norm_rope_head::<S>(src.as_ptr().add(key), factors, k_ptr.add(head * 64));
        }
        std::ptr::copy_nonoverlapping(src.as_ptr().add(qdim + kdim), v.as_mut_ptr().cast::<f32>(), kdim);
    }
}

/// `rms_norm_row` (width 64, no weight) then the pairwise rotation of one head.
#[inline(always)]
unsafe fn norm_rope_head<S: crate::simd::Simd>(x: *const f32, rope: *const f32, out: *mut f32) {
    unsafe {
        // `sum_squares_pairwise` on 32 values: squares, then lanes i += i + 16,
        // i += i + 8, i += i + 4, i += i + 2, i += i + 1.
        let leaf = |x: *const f32| {
            let square = |i: usize| {
                let v = S::load(x.add(i));
                S::mul(v, v)
            };
            let a = S::add(square(0), square(16));
            let b = S::add(square(8), square(24));
            S::sum_tree(S::add(a, b))
        };
        let sum = leaf(x) + leaf(x.add(32));
        let scale = S::splat((sum / 64.0 + f32::EPSILON).sqrt().recip());
        for j in 0..8 {
            let v = S::mul(S::load(x.add(8 * j)), scale);
            // Four [cos, sin] pairs: duplicate cos and sin into both lanes of a pair.
            let factors = S::load(rope.add(8 * j));
            let cos = S::dup_even(factors);
            let sin = S::dup_odd(factors);
            let swapped = S::swap_pairs(v);
            // Even lanes a*cos - b*sin, odd lanes b*cos + a*sin.
            let rotated = S::addsub(S::mul(v, cos), S::mul(swapped, sin));
            S::store(out.add(8 * j), rotated);
        }
    }
}

/// Borrow a body matrix's [`crate::quant::linear::QuantLinear`].
fn quantized(w: &Weight) -> &crate::quant::linear::QuantLinear {
    w.quantized.as_deref().expect("body_bits checked every body matrix")
}

/// Panel-GEMM QKV projection of a quantized body: the RMS norm folds into
/// the row scales, with the same per-element operations as the separate
/// passes.
pub(super) fn panel_qkv(
    c: &ModelConfig,
    layer: &Layer,
    h: &[f32],
    rows: usize,
    work: &mut Workspace,
    kernel: Projection,
) {
    row_scales(h, c.dim, &mut work.row_scale);
    quantized(&layer.qkv).prefill(
        h,
        rows,
        Some(&work.row_scale),
        kernels::panel_gemm::Epilogue::Store(&mut work.qkv),
        &mut work.quant_scratch,
        kernel,
    );
}

/// Panel-GEMM output projection and gated FFN of a quantized body: the
/// residual adds fold into the epilogues.
pub(super) fn panel_out_ffn(
    c: &ModelConfig,
    layer: &Layer,
    h: &mut [f32],
    rows: usize,
    work: &mut Workspace,
    kernel: Projection,
    clock: &mut PhaseClock,
) {
    quantized(&layer.wo).prefill(
        &work.attn,
        rows,
        None,
        kernels::panel_gemm::Epilogue::Add(h),
        &mut work.quant_scratch,
        kernel,
    );
    clock.mark(5);
    row_scales(h, c.dim, &mut work.row_scale);
    quantized(&layer.w13).prefill(
        h,
        rows,
        Some(&work.row_scale),
        kernels::panel_gemm::Epilogue::Glu(&mut work.gated),
        &mut work.quant_scratch,
        kernel,
    );
    clock.mark(6);
    // Heavy-tailed post-ReLU^2 `W2` stays on INT16 panels when `PanelI8Vnni` is
    // active on QuaRot-smoothed `QKV`/`WO`/`W13` (`OptA`: +0.16% zero-shot df).
    let w2_kernel = match kernel {
        Projection::PanelI8Vnni => Projection::PanelI16Vnni,
        other => other,
    };
    quantized(&layer.w2).prefill(
        &work.gated,
        rows,
        None,
        kernels::panel_gemm::Epilogue::Add(h),
        &mut work.quant_scratch,
        w2_kernel,
    );
    clock.mark(7);
}

#[cfg(test)]
mod fused_row_tests {
    use super::*;

    /// The native and portable instantiations of the vector row against the
    /// scalar row.
    #[test]
    fn vector_rows_are_bitwise_the_portable_row() {
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        let width = c.query_dim() + 2 * c.kv_dim();
        let mut state = 12345_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
        };
        for trial in 0..50 {
            let mut src: Vec<f32> = (0..width).map(|_| next()).collect();
            if trial % 5 == 0 {
                src[3] = 0.0;
                src[70] = 1e-30;
                src[200] = 3e4;
            }
            let rope: Vec<[f32; 2]> = (0..c.n_heads * c.head_dim / 2)
                .map(|_| {
                    let t = next();
                    [t.cos(), t.sin()]
                })
                .collect();
            let (mut q1, mut k1, mut v1) = (
                vec![0.0; c.query_dim()],
                vec![std::mem::MaybeUninit::uninit(); c.query_dim()],
                vec![std::mem::MaybeUninit::uninit(); c.kv_dim()],
            );
            let (mut q2, mut k2, mut v2) = (
                vec![0.0; c.query_dim()],
                vec![std::mem::MaybeUninit::uninit(); c.query_dim()],
                vec![std::mem::MaybeUninit::uninit(); c.kv_dim()],
            );
            fused_row(&c, &src, &rope, &mut q1, &mut k1, &mut v1);
            // SAFETY: `fused_row` initialized every element of `k1` and `v1`.
            let (k1_init, v1_init) = unsafe {
                (
                    std::slice::from_raw_parts(k1.as_ptr().cast::<f32>(), k1.len()),
                    std::slice::from_raw_parts(v1.as_ptr().cast::<f32>(), v1.len()),
                )
            };
            unsafe { fused_row_vector::<crate::simd::Portable>(&c, &src, &rope, &mut q2, &mut k2, &mut v2) };
            let (k2_init, v2_init) = unsafe {
                (
                    std::slice::from_raw_parts(k2.as_ptr().cast::<f32>(), k2.len()),
                    std::slice::from_raw_parts(v2.as_ptr().cast::<f32>(), v2.len()),
                )
            };
            for (a, b) in q1
                .iter()
                .chain(k1_init)
                .chain(v1_init)
                .zip(q2.iter().chain(k2_init).chain(v2_init))
            {
                assert_eq!(a.to_bits(), b.to_bits(), "portable trial {trial}");
            }
            if native_row_available() {
                unsafe { fused_row_native(&c, &src, &rope, &mut q2, &mut k2, &mut v2) };
                let (k2_init, v2_init) = unsafe {
                    (
                        std::slice::from_raw_parts(k2.as_ptr().cast::<f32>(), k2.len()),
                        std::slice::from_raw_parts(v2.as_ptr().cast::<f32>(), v2.len()),
                    )
                };
                for (a, b) in q1
                    .iter()
                    .chain(k1_init)
                    .chain(v1_init)
                    .zip(q2.iter().chain(k2_init).chain(v2_init))
                {
                    assert_eq!(a.to_bits(), b.to_bits(), "native trial {trial}");
                }
            }
        }
    }

    fn make_fused_inputs(c: &ModelConfig, rows: usize, seed: u64) -> (Vec<f32>, Vec<[f32; 2]>) {
        let qdim = c.query_dim();
        let kdim = c.kv_dim();
        let width = qdim + 2 * kdim;
        let half = c.head_dim / 2;
        let rope_width = c.n_heads * half;
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
        };
        let mut qkv: Vec<f32> = (0..rows * width).map(|_| next()).collect();
        for row in (0..rows).step_by(37) {
            let base = row * width;
            qkv[base + 3] = 0.0;
            qkv[base + 7] = -0.0;
            qkv[base + qdim + 5] = 1e-30;
            qkv[base + qdim + kdim + 11] = 3e4;
        }
        let mut rope = vec![[1.0_f32, 0.0]; rows * rope_width];
        let temporal_pairs = half / 2;
        for row in 0..rows {
            for g in 0..c.n_kv_heads {
                let h0 = (row * c.n_heads + 2 * g) * half;
                let h1 = h0 + half;
                for p in 0..temporal_pairs {
                    let t = next();
                    let factor = [t.cos(), t.sin()];
                    rope[h0 + p] = factor;
                    rope[h1 + p] = factor;
                }
                for p in temporal_pairs..half {
                    let t0 = next();
                    let t1 = next();
                    rope[h0 + p] = [t0.cos(), t0.sin()];
                    rope[h1 + p] = [t1.cos(), t1.sin()];
                }
            }
        }
        (qkv, rope)
    }

    fn empty_compact(prefix_len: usize) -> LayerCache {
        LayerCache::Compact {
            prefix_k: Vec::new(),
            generated_k: Vec::new(),
            v: Vec::new(),
            prefix_len,
        }
    }

    #[test]
    fn direct_seal_matches_fused_plus_seal_bitwise() {
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        let qdim = c.query_dim();
        let has_bf16 = kernels::prefill_bf16_rows_available();
        let modes = [Kv::F32Split, Kv::Q16, Kv::Q8, Kv::Q8Rot, Kv::Q4Rot];
        let mut simds = vec![kernels::Simd::Auto, kernels::Simd::Scalar];
        if kernels::Simd::Avx2.validate().is_ok() {
            simds.push(kernels::Simd::Avx2);
        }
        for rows in [1, 2, 65, 257, 300] {
            let capacity = rows + 16;
            let (qkv, rope) = make_fused_inputs(&c, rows, 0x5EED_0000 + rows as u64);
            for &simd in &simds {
                for &mode in &modes {
                    let exp = crate::config::ExpMode::Fast;
                    let tuning = crate::config::Tuning::default();
                    let fast_exp = super::super::cache::layer_fast_exp(mode, exp, &tuning);

                    let mut ref_q = vec![0.0_f32; rows * qdim];
                    let mut ref_keys = Vec::new();
                    let mut ref_values = Vec::new();
                    let mut ref_layers = vec![empty_compact(rows)];
                    let ref_bf16 = has_bf16.then_some((&mut ref_keys, &mut ref_values));
                    fused_prefix_rows(&c, rows, &qkv, &rope, &mut ref_q, &mut ref_layers[0], ref_bf16, simd);
                    super::super::cache::seal_layer(
                        &mut ref_layers,
                        0,
                        rows,
                        capacity,
                        &c,
                        mode,
                        exp,
                        &tuning,
                        simd,
                        None,
                    )
                    .unwrap();

                    let mut got_q = vec![0.0_f32; rows * qdim];
                    let mut got_keys = Vec::new();
                    let mut got_values = Vec::new();
                    let mut got_layer = empty_compact(rows);
                    let got_bf16 = has_bf16.then_some((&mut got_keys, &mut got_values));
                    let (before, after) = fused_prefix_rows_sealed(
                        &c,
                        rows,
                        capacity,
                        &qkv,
                        &rope,
                        &mut got_q,
                        &mut got_layer,
                        got_bf16,
                        mode,
                        tuning.split_chunks,
                        fast_exp,
                        simd,
                        None,
                    )
                    .unwrap();

                    assert_eq!(before, 0, "rows={rows} simd={simd:?} mode={mode:?}");
                    let ref_q_bits: Vec<u32> = ref_q.iter().map(|x| x.to_bits()).collect();
                    let got_q_bits: Vec<u32> = got_q.iter().map(|x| x.to_bits()).collect();
                    assert_eq!(
                        got_q_bits, ref_q_bits,
                        "q mismatch rows={rows} simd={simd:?} mode={mode:?}"
                    );
                    if has_bf16 {
                        assert_eq!(
                            got_keys, ref_keys,
                            "bf16 keys mismatch rows={rows} simd={simd:?} mode={mode:?}"
                        );
                        assert_eq!(
                            got_values, ref_values,
                            "bf16 values mismatch rows={rows} simd={simd:?} mode={mode:?}"
                        );
                    }
                    let (LayerCache::Split(ref_split), LayerCache::Split(got_split)) = (&ref_layers[0], &got_layer)
                    else {
                        panic!("both layers must be sealed");
                    };
                    assert_eq!(after, got_split.bytes());
                    assert_eq!(got_split.bytes(), ref_split.bytes());
                    assert_eq!(got_split.fast_exp(), ref_split.fast_exp());
                    assert_eq!(
                        got_split.record_bits(),
                        ref_split.record_bits(),
                        "record bits mismatch rows={rows} simd={simd:?} mode={mode:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn direct_seal_skip_range_matches_control_slice_bitwise() {
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        let qdim = c.query_dim();
        let has_bf16 = kernels::prefill_bf16_rows_available();
        let tuning = crate::config::Tuning::default();
        let exp = crate::config::ExpMode::Fast;
        for (rows, skip) in [(65, (5, 54)), (65, (5, 55)), (72, (6, 61)), (72, (5, 60))] {
            let capacity = rows + 16;
            let (qkv, rope) = make_fused_inputs(&c, rows, 0xCAFE_0000 + rows as u64 + skip.1 as u64);
            for mode in [Kv::Q8, Kv::Q4Rot] {
                let fast_exp = super::super::cache::layer_fast_exp(mode, exp, &tuning);

                let mut ref_q = vec![0.0_f32; rows * qdim];
                let mut ref_keys = Vec::new();
                let mut ref_values = Vec::new();
                let mut ref_layers = vec![empty_compact(rows)];
                let ref_bf16 = has_bf16.then_some((&mut ref_keys, &mut ref_values));
                fused_prefix_rows(
                    &c,
                    rows,
                    &qkv,
                    &rope,
                    &mut ref_q,
                    &mut ref_layers[0],
                    ref_bf16,
                    kernels::Simd::Auto,
                );
                super::super::cache::seal_layer(
                    &mut ref_layers,
                    0,
                    rows,
                    capacity,
                    &c,
                    mode,
                    exp,
                    &tuning,
                    kernels::Simd::Auto,
                    Some(skip),
                )
                .unwrap();

                let mut got_q = vec![0.0_f32; rows * qdim];
                let mut got_keys = Vec::new();
                let mut got_values = Vec::new();
                let mut got_layer = empty_compact(rows);
                let got_bf16 = has_bf16.then_some((&mut got_keys, &mut got_values));
                fused_prefix_rows_sealed(
                    &c,
                    rows,
                    capacity,
                    &qkv,
                    &rope,
                    &mut got_q,
                    &mut got_layer,
                    got_bf16,
                    mode,
                    tuning.split_chunks,
                    fast_exp,
                    kernels::Simd::Auto,
                    Some(skip),
                )
                .unwrap();

                if has_bf16 {
                    assert_eq!(got_keys, ref_keys, "bf16 keys mismatch rows={rows} skip={skip:?}");
                    assert_eq!(got_values, ref_values, "bf16 values mismatch rows={rows} skip={skip:?}");
                }
                let (LayerCache::Split(ref_split), LayerCache::Split(got_split)) = (&ref_layers[0], &got_layer) else {
                    panic!("both layers must be sealed");
                };
                assert_eq!(got_split.prefix_len(), rows - (skip.1 - skip.0));
                assert_eq!(
                    got_split.record_bits(),
                    ref_split.record_bits(),
                    "skip_range record bits mismatch rows={rows} skip={skip:?} mode={mode:?}"
                );
            }
        }
    }

    #[test]
    fn direct_seal_rejects_nonfinite_without_mutating_cache() {
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        let rows = 65;
        let (mut qkv, rope) = make_fused_inputs(&c, rows, 99);
        qkv[c.query_dim() + c.kv_dim() + 13] = f32::NAN;
        let mut q = vec![0.0_f32; rows * c.query_dim()];
        let mut layer = empty_compact(rows);
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let bf16 = kernels::prefill_bf16_rows_available().then_some((&mut keys, &mut values));
        let err = fused_prefix_rows_sealed(
            &c,
            rows,
            rows + 8,
            &qkv,
            &rope,
            &mut q,
            &mut layer,
            bf16,
            Kv::Q8,
            None,
            true,
            kernels::Simd::Auto,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("nonfinite"));
        assert!(layer.is_empty_compact_prefix(rows));
    }

    #[test]
    fn bf16_converted_matches_compact_prefill_and_guards_short_tiles() {
        use crate::config::{ExpMode, PrefillSoftmax};
        let c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
        assert!(!kernels::prefill_bf16_only_available(
            65,
            c.n_heads,
            c.n_kv_heads,
            c.head_dim,
            kernels::Geometry::new(0, 2, 60),
            PrefillSoftmax::Online,
        ));
        for (rows, image_end, softmax) in [(65, 60, PrefillSoftmax::Static), (72, 68, PrefillSoftmax::Online)] {
            let geometry = kernels::Geometry::new(0, 2, image_end);
            if !kernels::prefill_bf16_only_available(rows, c.n_heads, c.n_kv_heads, c.head_dim, geometry, softmax) {
                continue;
            }
            let (qkv, rope) = make_fused_inputs(&c, rows, 777 + rows as u64);
            let mut q = vec![0.0_f32; rows * c.query_dim()];
            let mut keys = Vec::new();
            let mut values = Vec::new();
            let mut layer = empty_compact(rows);
            fused_prefix_rows(
                &c,
                rows,
                &qkv,
                &rope,
                &mut q,
                &mut layer,
                Some((&mut keys, &mut values)),
                kernels::Simd::Auto,
            );
            let LayerCache::Compact { prefix_k, v, .. } = &layer else {
                unreachable!()
            };
            let kv = kernels::CompactKv::prefill(prefix_k, v, rows, c.n_heads, c.n_kv_heads, c.head_dim);
            let sinks = vec![0.0_f32; c.n_heads];
            let options = kernels::PrefillOptions {
                exp: ExpMode::Fast,
                profile: false,
                softmax,
                fp32_softmax: PrefillSoftmax::Online,
            };
            let mut expected = vec![f32::NAN; q.len()];
            let mut actual = vec![f32::NAN; q.len()];
            assert!(kernels::attention_prefill_bf16(
                &q,
                &kv,
                rows,
                geometry,
                &sinks,
                &mut expected,
                kernels::Bf16Kv::Converted(&keys, &values),
                options,
            ));
            kernels::attention_prefill_bf16_converted(
                &q,
                &keys,
                &values,
                rows,
                c.n_heads,
                c.n_kv_heads,
                c.head_dim,
                geometry,
                &sinks,
                &mut actual,
                options,
            );
            let exp_bits: Vec<u32> = expected.iter().map(|x| x.to_bits()).collect();
            let act_bits: Vec<u32> = actual.iter().map(|x| x.to_bits()).collect();
            assert_eq!(act_bits, exp_bits, "rows={rows} softmax={softmax:?}");
        }
    }
}

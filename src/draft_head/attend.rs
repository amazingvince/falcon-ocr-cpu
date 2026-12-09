//! Attention and softmax helpers for [`super::DraftHead`].
use crate::{
    config::DraftKv,
    kernels::{self, Simd},
};

use super::{Buffers, DraftState, HEAD_DIM, HEADS, KV_HEADS, KV_WIDTH};

/// The index of the largest logit and its softmax probability.
#[cfg(test)]
pub(super) fn top_probability(logits: &[f32], simd: Simd) -> (usize, f32) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let best = logits.iter().position(|&x| x == max).unwrap_or(0);
    (best, exp_sum_kernel(simd)(logits, max).recip())
}

/// Up to `K` largest-logit entries and their softmax probabilities, in
/// descending order. Returns `count = 0` when any logit is nonfinite.
pub(super) fn top_k_probabilities<const K: usize>(logits: &[f32], simd: Simd) -> ([(usize, f32); K], usize) {
    let mut top = [(0_usize, f32::NEG_INFINITY); K];
    let mut count = 0_usize;
    for (idx, &val) in logits.iter().enumerate() {
        if !val.is_finite() {
            return ([(0, 0.0); K], 0);
        }
        if count < K || val > top[K - 1].1 {
            let mut pos = count.min(K - 1);
            if count < K {
                count += 1;
            }
            while pos > 0 && val > top[pos - 1].1 {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (idx, val);
        }
    }
    if count == 0 {
        return ([(0, 0.0); K], 0);
    }
    let max = top[0].1;
    let inv_sum = exp_sum_kernel(simd)(logits, max).recip();
    if !inv_sum.is_finite() || inv_sum <= 0.0 {
        return ([(0, 0.0); K], 0);
    }
    let mut out = [(0_usize, 0.0_f32); K];
    for i in 0..count {
        out[i] = (top[i].0, (top[i].1 - max).exp() * inv_sum);
    }
    (out, count)
}

/// Kernel signature summing `exp(v - shift)` across a logit slice.
type ExpSum = fn(&[f32], f32) -> f32;

/// Select the ISA-specialized [`ExpSum`] kernel for `simd`.
fn exp_sum_kernel(simd: Simd) -> ExpSum {
    match simd.resolved() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `simd.resolved() == Simd::Avx2` guarantees `avx2` and `fma`.
        Simd::Avx2 => |x, shift| unsafe { exp_sum_avx2(x, shift) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on `aarch64`.
        Simd::Neon => |x, shift| unsafe { exp_sum::<crate::simd::Neon>(x, shift) },
        // SAFETY: `Portable` requires no target features.
        _ => |x, shift| unsafe { exp_sum::<crate::simd::Portable>(x, shift) },
    }
}

/// AVX2/FMA wrapper for [`exp_sum`].
///
/// # Safety
/// The CPU must support `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_avx2(x: &[f32], shift: f32) -> f32 {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { exp_sum::<crate::simd::Avx2Fast>(x, shift) }
}

/// Sums `exp(v - shift)` across `x` using `S::exp_fast` in 8-wide chunks.
///
/// # Safety
/// The caller must enable the target features required by `S`.
#[inline(always)]
unsafe fn exp_sum<S: crate::simd::Simd>(x: &[f32], shift: f32) -> f32 {
    // SAFETY: the caller enabled `S`'s target features, and `chunks_exact(8)`
    // guarantees every `chunk.as_ptr()` points to 8 valid `f32`s.
    unsafe {
        let s = S::splat(shift);
        let mut acc = S::zero();
        let mut chunks = x.chunks_exact(8);
        for chunk in &mut chunks {
            acc = S::add(acc, S::exp_fast(S::sub(S::load(chunk.as_ptr()), s)));
        }
        S::sum(acc)
            + chunks
                .remainder()
                .iter()
                .map(|&v| crate::simd::exp_poly(v - shift))
                .sum::<f32>()
    }
}

/// The key and value of every verified base position.
///
/// Sliding-window attention (`options.window > 0`) bounds the attended verified
/// base keys to `[0..sinks)` plus the latest `window - sinks` base positions,
/// while in-flight speculative tree branches add up to `MAX_TREE - 1` ephemeral
/// keys in `Buffers::chain_keys` / `Buffers::chain_values`.
pub(super) enum Kv {
    /// FP32 rows `[position][512]`.
    F32 {
        /// Flattened verified key rows (`len * KV_WIDTH`).
        keys: Vec<f32>,
        /// Flattened verified value rows (`len * KV_WIDTH`).
        values: Vec<f32>,
    },
    /// Int8 codes with one scale per 64-value row, KV-group-major.
    Q8(Box<Q8Kv>),
}

/// Per-KV-head symmetric `i8` keys/values and per-position scales.
#[derive(Default)]
pub(super) struct Q8Kv {
    /// Symmetric `i8` key codes per KV head (`len * HEAD_DIM` each).
    keys: [Vec<i8>; KV_HEADS],
    /// Per-position key dequantization scales per KV head (`len` each).
    key_scales: [Vec<f32>; KV_HEADS],
    /// Symmetric `i8` value codes per KV head (`len * HEAD_DIM` each).
    values: [Vec<i8>; KV_HEADS],
    /// Per-position value dequantization scales per KV head (`len` each).
    value_scales: [Vec<f32>; KV_HEADS],
}

impl Default for Kv {
    fn default() -> Self {
        Self::F32 {
            keys: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl Kv {
    /// Empty draft KV cache in `mode`.
    pub(super) fn new(mode: DraftKv) -> Self {
        Self::with_capacity(mode, 0)
    }

    /// Empty draft KV cache in `mode` preallocated for `capacity` positions.
    pub(super) fn with_capacity(mode: DraftKv, capacity: usize) -> Self {
        match mode {
            DraftKv::F32 => Self::F32 {
                keys: Vec::with_capacity(capacity * KV_WIDTH),
                values: Vec::with_capacity(capacity * KV_WIDTH),
            },
            DraftKv::Q8 => {
                let mut q = Box::<Q8Kv>::default();
                if capacity > 0 {
                    for g in 0..KV_HEADS {
                        q.keys[g].reserve(capacity * HEAD_DIM);
                        q.key_scales[g].reserve(capacity);
                        q.values[g].reserve(capacity * HEAD_DIM);
                        q.value_scales[g].reserve(capacity);
                    }
                }
                Self::Q8(q)
            }
        }
    }

    /// Append one position's key and value (`512` each).
    pub(super) fn push(&mut self, key: &[f32], value: &[f32]) {
        match self {
            Self::F32 { keys, values } => {
                keys.extend_from_slice(key);
                values.extend_from_slice(value);
            }
            Self::Q8(q) => {
                for g in 0..KV_HEADS {
                    let at = g * HEAD_DIM..(g + 1) * HEAD_DIM;
                    quantize_row(&key[at.clone()], &mut q.keys[g], &mut q.key_scales[g]);
                    quantize_row(&value[at], &mut q.values[g], &mut q.value_scales[g]);
                }
            }
        }
    }
}

/// Quantize one `HEAD_DIM` row to symmetric INT8 codes; non-finite rows emit
/// zero codes and a `NaN` scale so non-finite K/V rows propagate cleanly.
fn quantize_row(x: &[f32], codes: &mut Vec<i8>, scales: &mut Vec<f32>) {
    if !x.iter().all(|v| v.is_finite()) {
        codes.resize(codes.len() + x.len(), 0);
        scales.push(f32::NAN);
        return;
    }
    let max = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
    codes.extend(x.iter().map(|&v| (v * inverse).round().clamp(-127.0, 127.0) as i8));
    scales.push(max / 127.0);
}

/// Compute `(sinks, tail_start, n_verified)` for `bases` verified KV rows
/// under sliding `window` and `sink_tokens`.
///
/// `window` bounds verified base keys (`[0..sinks)` plus the latest
/// `window - sinks` base positions), while in-flight speculative tree branches
/// append up to `MAX_TREE - 1` ephemeral keys on top of `n_verified`.
#[inline]
fn window_span(bases: usize, window: usize, sink_tokens: usize) -> (usize, usize, usize) {
    if window == 0 || bases <= window {
        (0, 0, bases)
    } else {
        let sinks = sink_tokens.min(window / 2);
        let tail_start = bases - (window - sinks);
        (sinks, tail_start, window)
    }
}

/// Attention of the current query (`buf.qkv` queries) over the first `bases`
/// verified keys (pinned `sink_tokens` plus the newest `window - sinks` when
/// `options.window` is active) and the chain keys, into `buf.attn`.
pub(super) fn attend(st: &mut DraftState, bases: usize, simd: Simd) {
    let (sinks, tail_start, n) = window_span(bases, st.options.window, st.sink_tokens);
    let b = &mut st.buf;
    let total = n + b.chain_keys.len() / KV_WIDTH;
    b.attn.clear();
    b.attn.resize(HEADS * HEAD_DIM, 0.0);
    b.scores.resize(HEADS * total, 0.0);
    let q = &b.qkv[..HEADS * HEAD_DIM];
    let (chain_keys, chain_values) = (&b.chain_keys[..], &b.chain_values[..]);
    let out = crate::team::SharedMut::new(&mut b.attn);
    let scores = crate::team::SharedMut::new(&mut b.scores);
    match &st.kv {
        Kv::F32 { keys, values } => {
            let dot = kernels::dot_kernel(simd.resolved());
            let axpy = kernels::axpy_kernel(simd.resolved());
            let scale = (HEAD_DIM as f32).sqrt().recip();
            crate::team::for_each(KV_HEADS, |g| {
                let key = |t: usize| {
                    let (src, idx) = if t < sinks {
                        (&keys[..], t)
                    } else if t < n {
                        (&keys[..], tail_start + (t - sinks))
                    } else {
                        (chain_keys, t - n)
                    };
                    &src[idx * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM]
                };
                let value = |t: usize| {
                    let (src, idx) = if t < sinks {
                        (&values[..], t)
                    } else if t < n {
                        (&values[..], tail_start + (t - sinks))
                    } else {
                        (chain_values, t - n)
                    };
                    &src[idx * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM]
                };
                for h in [2 * g, 2 * g + 1] {
                    // SAFETY: each KV group `g` owns heads `2 * g` and `2 * g + 1`, so
                    // score and output slices are disjoint across tasks.
                    let (s, o) = unsafe { (scores.slice(h * total, total), out.slice(h * HEAD_DIM, HEAD_DIM)) };
                    let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    let mut max = f32::NEG_INFINITY;
                    for (t, s) in s.iter_mut().enumerate() {
                        *s = dot(qh, key(t)) * scale;
                        max = max.max(*s);
                    }
                    let shift = if max == f32::NEG_INFINITY { 0.0 } else { max };
                    let mut sum = 0.0;
                    for s in s.iter_mut() {
                        *s = (*s - shift).exp();
                        sum += *s;
                    }
                    for (t, &p) in s.iter().enumerate() {
                        axpy(p / sum, value(t), o);
                    }
                }
            });
        }
        Kv::Q8(kv) => {
            let kernel = q8_group_kernel(simd);
            crate::team::for_each(KV_HEADS, |g| {
                let sink_rows = 0..sinks * HEAD_DIM;
                let tail_rows = tail_start * HEAD_DIM..bases * HEAD_DIM;
                let job = GroupJob {
                    q: &q[2 * g * HEAD_DIM..(2 * g + 2) * HEAD_DIM],
                    sink_keys: &kv.keys[g][sink_rows.clone()],
                    sink_key_scales: &kv.key_scales[g][..sinks],
                    sink_values: &kv.values[g][sink_rows],
                    sink_value_scales: &kv.value_scales[g][..sinks],
                    keys: &kv.keys[g][tail_rows.clone()],
                    key_scales: &kv.key_scales[g][tail_start..bases],
                    values: &kv.values[g][tail_rows],
                    value_scales: &kv.value_scales[g][tail_start..bases],
                    chain_keys,
                    chain_values,
                    group: g,
                };
                // SAFETY: each task `g` owns heads `2 * g` and `2 * g + 1` disjointly.
                let (s, o) = unsafe {
                    (
                        scores.slice(2 * g * total, 2 * total),
                        out.slice(2 * g * HEAD_DIM, 2 * HEAD_DIM),
                    )
                };
                kernel(&job, s, o);
            });
        }
    }
}

/// Root-step attention across `states` (`1..=crate::head_screen::MAX_ROWS` pages) in one
/// `team::for_each(states.len() * KV_HEADS, ...)` barrier.
pub(super) fn attend_roots_batch(states: &[DraftState], b: &mut Buffers, simd: Simd) {
    let pages = states.len();
    debug_assert!(pages <= crate::head_screen::MAX_ROWS);
    let mut sinks_arr = [0_usize; crate::head_screen::MAX_ROWS];
    let mut starts = [0_usize; crate::head_screen::MAX_ROWS];
    let mut totals = [0_usize; crate::head_screen::MAX_ROWS];
    let mut score_off = [0_usize; crate::head_screen::MAX_ROWS];
    let mut total_scores = 0_usize;
    for (p, st) in states.iter().enumerate() {
        let (sinks, tail_start, n) = window_span(st.len, st.options.window, st.sink_tokens);
        sinks_arr[p] = sinks;
        starts[p] = tail_start;
        totals[p] = n;
        score_off[p] = total_scores;
        total_scores += HEADS * n;
    }
    b.attn.clear();
    b.attn.resize(pages * HEADS * HEAD_DIM, 0.0);
    b.scores.resize(total_scores, 0.0);
    let out = crate::team::SharedMut::new(&mut b.attn);
    let scores = crate::team::SharedMut::new(&mut b.scores);
    let dot = kernels::dot_kernel(simd.resolved());
    let axpy = kernels::axpy_kernel(simd.resolved());
    let scale = (HEAD_DIM as f32).sqrt().recip();
    let q8_kernel = q8_group_kernel(simd);
    crate::team::for_each(pages * KV_HEADS, |task| {
        let (p, g) = (task / KV_HEADS, task % KV_HEADS);
        let st = &states[p];
        let sinks = sinks_arr[p];
        let tail_start = starts[p];
        let bases = st.len;
        let n = totals[p];
        let q = &st.query[..HEADS * HEAD_DIM];
        let out_base = p * HEADS * HEAD_DIM;
        let sc_base = score_off[p];
        match &st.kv {
            Kv::F32 { keys, values } => {
                let row_idx = |t: usize| if t < sinks { t } else { tail_start + (t - sinks) };
                for h in [2 * g, 2 * g + 1] {
                    // SAFETY: each `(p, g)` task owns page `p`'s heads `2 * g` and `2 * g + 1` disjointly.
                    let (s, o) = unsafe {
                        (
                            scores.slice(sc_base + h * n, n),
                            out.slice(out_base + h * HEAD_DIM, HEAD_DIM),
                        )
                    };
                    let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    let mut max = f32::NEG_INFINITY;
                    for (t, s) in s.iter_mut().enumerate() {
                        let k = &keys[row_idx(t) * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM];
                        *s = dot(qh, k) * scale;
                        max = max.max(*s);
                    }
                    let shift = if max == f32::NEG_INFINITY { 0.0 } else { max };
                    let mut sum = 0.0;
                    for s in s.iter_mut() {
                        *s = (*s - shift).exp();
                        sum += *s;
                    }
                    for (t, &prob) in s.iter().enumerate() {
                        let v = &values[row_idx(t) * KV_WIDTH + g * HEAD_DIM..][..HEAD_DIM];
                        axpy(prob / sum, v, o);
                    }
                }
            }
            Kv::Q8(kv) => {
                let sink_rows = 0..sinks * HEAD_DIM;
                let tail_rows = tail_start * HEAD_DIM..bases * HEAD_DIM;
                let job = GroupJob {
                    q: &q[2 * g * HEAD_DIM..(2 * g + 2) * HEAD_DIM],
                    sink_keys: &kv.keys[g][sink_rows.clone()],
                    sink_key_scales: &kv.key_scales[g][..sinks],
                    sink_values: &kv.values[g][sink_rows],
                    sink_value_scales: &kv.value_scales[g][..sinks],
                    keys: &kv.keys[g][tail_rows.clone()],
                    key_scales: &kv.key_scales[g][tail_start..bases],
                    values: &kv.values[g][tail_rows],
                    value_scales: &kv.value_scales[g][tail_start..bases],
                    chain_keys: &[],
                    chain_values: &[],
                    group: g,
                };
                // SAFETY: each `(p, g)` task owns a disjoint `(2 * n)` score slice and
                // `(2 * HEAD_DIM)` output slice for page `p`, group `g`.
                let (s, o) = unsafe {
                    (
                        scores.slice(sc_base + 2 * g * n, 2 * n),
                        out.slice(out_base + 2 * g * HEAD_DIM, 2 * HEAD_DIM),
                    )
                };
                q8_kernel(&job, s, o);
            }
        }
    });
}

/// Sliced GQA pair-attention inputs for one `Q8` KV group (`2` query heads).
struct GroupJob<'a> {
    /// Two consecutive `HEAD_DIM` query vectors (`2 * HEAD_DIM`).
    q: &'a [f32],
    /// Pinned initial `i8` key rows (`sinks * HEAD_DIM`).
    sink_keys: &'a [i8],
    /// Pinned initial key scales (`sinks`).
    sink_key_scales: &'a [f32],
    /// Pinned initial `i8` value rows (`sinks * HEAD_DIM`).
    sink_values: &'a [i8],
    /// Pinned initial value scales (`sinks`).
    sink_value_scales: &'a [f32],
    /// Sliding-tail `i8` key rows (`tail * HEAD_DIM`).
    keys: &'a [i8],
    /// Sliding-tail key scales (`tail`).
    key_scales: &'a [f32],
    /// Sliding-tail `i8` value rows (`tail * HEAD_DIM`).
    values: &'a [i8],
    /// Sliding-tail value scales (`tail`).
    value_scales: &'a [f32],
    /// Optional FP32 ephemeral branch keys (`chain * KV_WIDTH`).
    chain_keys: &'a [f32],
    /// Optional FP32 ephemeral branch values (`chain * KV_WIDTH`).
    chain_values: &'a [f32],
    /// KV-head group index (`0..KV_HEADS`).
    group: usize,
}

/// Kernel signature evaluating one [`GroupJob`] into `(scores, out)`.
type GroupKernel = fn(&GroupJob<'_>, &mut [f32], &mut [f32]);

/// Select the ISA-specialized [`GroupKernel`] for `simd`.
fn q8_group_kernel(simd: Simd) -> GroupKernel {
    match simd.resolved() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `simd.resolved() == Simd::Avx2` guarantees `avx2` and `fma`.
        Simd::Avx2 => |job, s, o| unsafe { group_q8_avx2(job, s, o) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on `aarch64`.
        Simd::Neon => |job, s, o| unsafe { group_q8::<crate::simd::Neon>(job, s, o) },
        // SAFETY: `Portable` requires no target features.
        _ => |job, s, o| unsafe { group_q8::<crate::simd::Portable>(job, s, o) },
    }
}

/// AVX2/FMA wrapper for [`group_q8`].
///
/// # Safety
/// The CPU must support `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn group_q8_avx2(job: &GroupJob<'_>, scores: &mut [f32], out: &mut [f32]) {
    // SAFETY: `avx2` and `fma` are enabled on this function.
    unsafe { group_q8::<crate::simd::Avx2Fast>(job, scores, out) }
}

/// Computes `dot64` of `q0` and `q1` with one key row loaded by `key`.
///
/// # Safety
/// The caller must enable `S`'s target features, and `q0`/`q1` must each point
/// to `HEAD_DIM` valid `f32`s.
#[inline(always)]
unsafe fn dot2<S: crate::simd::Simd>(q0: *const f32, q1: *const f32, key: impl Fn(usize) -> S::V) -> (f32, f32) {
    // SAFETY: `c + 8 <= HEAD_DIM` for every iteration, and `S` is enabled.
    unsafe {
        let (mut a0, mut a1) = (S::zero(), S::zero());
        for c in (0..HEAD_DIM).step_by(8) {
            let k = key(c);
            a0 = S::fma(S::load(q0.add(c)), k, a0);
            a1 = S::fma(S::load(q1.add(c)), k, a1);
        }
        (S::sum(a0), S::sum(a1))
    }
}

/// Accumulates `p0 * value` and `p1 * value` into both heads' 64-wide accumulators.
///
/// # Safety
/// The caller must enable `S`'s target features.
#[inline(always)]
unsafe fn pv2<S: crate::simd::Simd>(
    o: &mut [[S::V; HEAD_DIM / 8]; 2],
    p0: f32,
    p1: f32,
    value: impl Fn(usize) -> S::V,
) {
    // SAFETY: `S` is enabled by the caller; `8 * c < HEAD_DIM` for every chunk.
    unsafe {
        let (p0, p1) = (S::splat(p0), S::splat(p1));
        let [o0, o1] = o;
        for (c, (a0, a1)) in o0.iter_mut().zip(o1).enumerate() {
            let v = value(8 * c);
            *a0 = S::fma(p0, v, *a0);
            *a1 = S::fma(p1, v, *a1);
        }
    }
}

/// Evaluates GQA pair attention for one `Q8` KV group and optional FP32 chain rows.
///
/// # Safety
/// The caller must enable `S`'s target features.
#[inline(always)]
unsafe fn group_q8<S: crate::simd::Simd>(job: &GroupJob<'_>, scores: &mut [f32], out: &mut [f32]) {
    let sinks = job.sink_key_scales.len();
    let tail = job.key_scales.len();
    let bases = sinks + tail;
    let chain = job.chain_keys.len() / KV_WIDTH;
    let n = bases + chain;
    assert!(scores.len() == 2 * n && out.len() == 2 * HEAD_DIM && job.q.len() == 2 * HEAD_DIM);
    assert!(job.sink_keys.len() == sinks * HEAD_DIM && job.sink_values.len() == sinks * HEAD_DIM);
    assert!(job.sink_value_scales.len() == sinks);
    assert!(job.keys.len() == tail * HEAD_DIM && job.values.len() == tail * HEAD_DIM);
    assert!(job.value_scales.len() == tail && job.chain_values.len() == job.chain_keys.len());
    assert!(chain == 0 || (job.group + 1) * HEAD_DIM <= KV_WIDTH);
    let scale = (HEAD_DIM as f32).sqrt().recip();
    let (s0, s1) = scores.split_at_mut(n);
    // SAFETY: the assertions above establish all slice lengths for `q`, `keys`,
    // `values`, `chain_keys`, `chain_values`, and `out`; `S` is enabled by the caller.
    unsafe {
        let (q0, q1) = (job.q.as_ptr(), job.q.as_ptr().add(HEAD_DIM));
        for t in 0..sinks {
            let k = job.sink_keys.as_ptr().add(t * HEAD_DIM);
            let (d0, d1) = dot2::<S>(q0, q1, |c| S::load_i8(k.add(c)));
            let f = job.sink_key_scales[t] * scale;
            s0[t] = d0 * f;
            s1[t] = d1 * f;
        }
        for t in 0..tail {
            let k = job.keys.as_ptr().add(t * HEAD_DIM);
            let (d0, d1) = dot2::<S>(q0, q1, |c| S::load_i8(k.add(c)));
            let f = job.key_scales[t] * scale;
            s0[sinks + t] = d0 * f;
            s1[sinks + t] = d1 * f;
        }
        for r in 0..chain {
            let k = job.chain_keys.as_ptr().add(r * KV_WIDTH + job.group * HEAD_DIM);
            let (d0, d1) = dot2::<S>(q0, q1, |c| S::load(k.add(c)));
            s0[bases + r] = d0 * scale;
            s1[bases + r] = d1 * scale;
        }
        let max = |s: &[f32]| s.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
        let (m0, m1) = (max(s0), max(s1));
        let sh0 = if m0 == f32::NEG_INFINITY { 0.0 } else { m0 };
        let sh1 = if m1 == f32::NEG_INFINITY { 0.0 } else { m1 };
        S::exp_shifted(s0, sh0);
        S::exp_shifted(s1, sh1);
        let (sum0, sum1): (f32, f32) = (s0.iter().sum(), s1.iter().sum());
        let mut o = [[S::zero(); HEAD_DIM / 8]; 2];
        for t in 0..sinks {
            let v = job.sink_values.as_ptr().add(t * HEAD_DIM);
            let f = job.sink_value_scales[t];
            pv2::<S>(&mut o, s0[t] * f, s1[t] * f, |c| S::load_i8(v.add(c)));
        }
        for t in 0..tail {
            let v = job.values.as_ptr().add(t * HEAD_DIM);
            let f = job.value_scales[t];
            pv2::<S>(&mut o, s0[sinks + t] * f, s1[sinks + t] * f, |c| S::load_i8(v.add(c)));
        }
        for r in 0..chain {
            let v = job.chain_values.as_ptr().add(r * KV_WIDTH + job.group * HEAD_DIM);
            pv2::<S>(&mut o, s0[bases + r], s1[bases + r], |c| S::load(v.add(c)));
        }
        for (h, (o, sum)) in o.iter().zip([sum0, sum1]).enumerate() {
            let inverse = S::splat(sum.recip());
            for (c, &v) in o.iter().enumerate() {
                S::store(out.as_mut_ptr().add(h * HEAD_DIM + 8 * c), S::mul(v, inverse));
            }
        }
    }
}

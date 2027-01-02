//! Zero-copy Rust loader and CPU runtime primitives for `falcon-ocr-unified-qat-v1`
//! (~244 MB self-contained unified QAT packs exported by `research/unified/train_unified.py`).
//!
//! Includes:
//! - `Model::load_unified_pack(path)` — maps W8[5..8] + W4 body, QuaRot-absorbed W8G64
//!   direct vocabulary head (`-100.66 MB`, zero runtime Q^T!), W8G64 `img_projector`,
//!   and `Int8G64` + protected-BF16 `tok_embeddings`.
//! - `UnifiedResRouter` — 30-feature `4x4 (cap, keep_ratio)` MLP router (< 5 us CPU).
//! - `UnifiedPatchRanker` — 25 KB pre-Block-0 2D ConvNet patch scorer (< 0.5 ms CPU).

use std::{
    fs::File,
    ops::Range,
    path::Path,
    sync::{Arc, OnceLock},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};

use crate::{
    config::ModelConfig,
    draft_head::DraftHead,
    head_screen::ScreenedHead,
    quant::{Kv, Profile, Weights, linear::QuantLinear},
};

use super::{
    EmbeddingWeight, LastKvConfig, Layer, Model, QatOverlayFacts, Store, Weight, WeightsSource, packed::BODY,
    rope::temporal_factors,
};

/// Format tag written by `research/unified/train_unified.py::export_unified_pack`.
pub const UNIFIED_PACK_FORMAT: &str = "falcon-ocr-unified-qat-v1";
/// Candidate resolution caps of the 4x4 `ResRouterMLP`.
pub const UNIFIED_CAPS: [u32; 4] = [768, 1024, 1280, 1536];
/// Legacy candidate patch keep ratios of `unified-v2` `ResRouterMLP`.
pub const UNIFIED_KEEP_RATIOS: [f32; 4] = [0.65, 0.75, 0.85, 0.95];
/// Calibrated variable patch-drop thresholds of `unified-v3` `ResRouterMLP` (0.0 = 100% dense).
pub const UNIFIED_DROP_THRESHOLDS: [f32; 4] = [0.50, 0.30, 0.15, 0.0];
/// Default calibrated excess-regret threshold `tau` for `ResRouterMLP`
/// (in `log1p(1000*err + 100*kl)` units, verified across 334 pages).
pub const DEFAULT_UNIFIED_TAU: f32 = 1.05;

/// Patch-dropping parameterization stored in a unified pack's `ResRouterMLP` + `PatchRanker`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnifiedDropMode {
    /// Legacy fixed keep-ratio top-k buckets (e.g. `[0.65, 0.75, 0.85, 0.95]`).
    KeepRatio([f32; 4]),
    /// Content-adaptive calibrated probability thresholds with 3x3 2D safety halo
    /// (e.g. `[0.50, 0.30, 0.15, 0.0]`, where `0.0` keeps 100% of patches).
    Threshold([f32; 4]),
}

fn tensor_range_any(
    tensors: &SafeTensors<'_>,
    map: &Mmap,
    name: &str,
    expected_dtypes: &[Dtype],
    expected_shape: &[usize],
) -> Result<(Range<usize>, Dtype)> {
    let view = tensors
        .tensor(name)
        .with_context(|| format!("missing unified tensor {name}"))?;
    ensure!(
        expected_dtypes.contains(&view.dtype()),
        "unified tensor {name}: unexpected dtype {:?} (expected {:?})",
        view.dtype(),
        expected_dtypes
    );
    ensure!(
        view.shape() == expected_shape,
        "unified tensor {name}: shape {:?} != expected {:?}",
        view.shape(),
        expected_shape
    );
    let base = map.as_ptr() as usize;
    let start = view.data().as_ptr() as usize - base;
    Ok((start..start + view.data().len(), view.dtype()))
}

fn read_f32_vec(tensors: &SafeTensors<'_>, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let view = tensors
        .tensor(name)
        .with_context(|| format!("missing unified tensor {name}"))?;
    ensure!(
        view.dtype() == Dtype::F32,
        "{name}: expected F32, got {:?}",
        view.dtype()
    );
    let slice: &[f32] =
        bytemuck::try_cast_slice(view.data()).map_err(|e| anyhow::anyhow!("unaligned F32 tensor {name}: {e}"))?;
    ensure!(
        slice.len() == expected_len,
        "{name}: len {} != {expected_len}",
        slice.len()
    );
    Ok(slice.to_vec())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Rust CPU runtime for the 30-feature `4x4 (cap, keep_ratio)` `ResRouterMLP` (< 5 us/page).
#[derive(Clone, Debug)]
pub struct UnifiedResRouter {
    feat_mean: [f32; 30],
    feat_std: [f32; 30],
    w0: Vec<f32>,   // [64, 30]
    b0: Vec<f32>,   // [64]
    ln_w: Vec<f32>, // [64]
    ln_b: Vec<f32>, // [64]
    w3: Vec<f32>,   // [64, 64]
    b3: Vec<f32>,   // [64]
    w5: Vec<f32>,   // [16, 64]
    b5: Vec<f32>,   // [16]
    pair_costs: [[f32; 4]; 4],
    drop_mode: UnifiedDropMode,
}

impl UnifiedResRouter {
    /// Load `res_router.*` tensors from an opened unified pack `SafeTensors`.
    pub fn from_tensors(
        tensors: &SafeTensors<'_>,
        meta: Option<&std::collections::HashMap<String, String>>,
    ) -> Result<Self> {
        let mut feat_mean = [0.0f32; 30];
        let mut feat_std = [1.0f32; 30];
        feat_mean.copy_from_slice(&read_f32_vec(tensors, "res_router.feat_mean", 30)?);
        feat_std.copy_from_slice(&read_f32_vec(tensors, "res_router.feat_std", 30)?);
        let drop_mode = if meta
            .and_then(|m| m.get("patch_drop_mode"))
            .is_some_and(|s| s == "threshold")
        {
            let mut thr = UNIFIED_DROP_THRESHOLDS;
            if let Some(raw) = meta.and_then(|m| m.get("drop_thresholds")) {
                let parsed: Vec<f32> = raw
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                if parsed.len() == 4 {
                    thr.copy_from_slice(&parsed);
                }
            }
            UnifiedDropMode::Threshold(thr)
        } else {
            UnifiedDropMode::KeepRatio(UNIFIED_KEEP_RATIOS)
        };
        let mut pair_costs = [[0.0f32; 4]; 4];
        for (ci, &cap) in UNIFIED_CAPS.iter().enumerate() {
            let s = cap as f32 / 1536.0;
            match drop_mode {
                UnifiedDropMode::Threshold(thrs) => {
                    for (ti, &th) in thrs.iter().enumerate() {
                        pair_costs[ci][ti] = s * s * (1.0 - 0.55 * th);
                    }
                }
                UnifiedDropMode::KeepRatio(krs) => {
                    for (ki, &kr) in krs.iter().enumerate() {
                        pair_costs[ci][ki] = s * s * kr;
                    }
                }
            }
        }
        Ok(Self {
            feat_mean,
            feat_std,
            w0: read_f32_vec(tensors, "res_router.net.0.weight", 64 * 30)?,
            b0: read_f32_vec(tensors, "res_router.net.0.bias", 64)?,
            ln_w: read_f32_vec(tensors, "res_router.net.1.weight", 64)?,
            ln_b: read_f32_vec(tensors, "res_router.net.1.bias", 64)?,
            w3: read_f32_vec(tensors, "res_router.net.3.weight", 64 * 64)?,
            b3: read_f32_vec(tensors, "res_router.net.3.bias", 64)?,
            w5: read_f32_vec(tensors, "res_router.net.5.weight", 16 * 64)?,
            b5: read_f32_vec(tensors, "res_router.net.5.bias", 16)?,
            pair_costs,
            drop_mode,
        })
    }

    /// Active patch-drop parameterization (`Threshold` in v3, `KeepRatio` in legacy v2).
    pub fn drop_mode(&self) -> UnifiedDropMode {
        self.drop_mode
    }

    /// Predict the `4x4` BF16-regret matrix from the 30 full-res `LAYOUT_FEATURES`.
    pub fn predict(&self, raw_30: &[f64; 30]) -> [[f32; 4]; 4] {
        let mut x = [0.0f32; 30];
        for i in 0..30 {
            let v = raw_30[i] as f32;
            let t = v.signum() * v.abs().ln_1p();
            x[i] = ((t - self.feat_mean[i]) / self.feat_std[i].max(1e-2)).clamp(-6.0, 6.0);
        }
        // Linear 30 -> 64
        let mut h0 = [0.0f32; 64];
        for (o, dst) in h0.iter_mut().enumerate() {
            let mut acc = self.b0[o];
            let row = &self.w0[o * 30..(o + 1) * 30];
            for i in 0..30 {
                acc = x[i].mul_add(row[i], acc);
            }
            *dst = acc;
        }
        // LayerNorm(64, eps=1e-5) + SiLU
        let mean = h0.iter().sum::<f32>() / 64.0;
        let var = h0.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 64.0;
        let inv_std = 1.0 / (var + 1e-5).sqrt();
        for (o, dst) in h0.iter_mut().enumerate() {
            let n = (*dst - mean) * inv_std;
            *dst = silu(n * self.ln_w[o] + self.ln_b[o]);
        }
        // Linear 64 -> 64 + SiLU
        let mut h1 = [0.0f32; 64];
        for (o, dst) in h1.iter_mut().enumerate() {
            let mut acc = self.b3[o];
            let row = &self.w3[o * 64..(o + 1) * 64];
            for i in 0..64 {
                acc = h0[i].mul_add(row[i], acc);
            }
            *dst = silu(acc);
        }
        // Linear 64 -> 16 -> [4, 4]
        let mut out = [[0.0f32; 4]; 4];
        for o in 0..16 {
            let mut acc = self.b5[o];
            let row = &self.w5[o * 64..(o + 1) * 64];
            for i in 0..64 {
                acc = h1[i].mul_add(row[i], acc);
            }
            out[o / 4][o % 4] = acc;
        }
        out
    }

    /// Pick the cheapest `(cap, param)` pair whose excess regret over `(1536, safest)` <= `tau`.
    pub fn choose_cheapest(&self, raw_30: &[f64; 30], tau: f32) -> (u32, f32) {
        self.choose_cheapest_at_least(raw_30, tau, UNIFIED_CAPS[0])
    }

    /// Pick the cheapest `(cap, param)` pair with `cap >= min_cap` whose excess
    /// regret over `(1536, safest)` <= `tau`.
    pub fn choose_cheapest_at_least(&self, raw_30: &[f64; 30], tau: f32, min_cap: u32) -> (u32, f32) {
        let pred = self.predict(raw_30);
        let ref_val = pred[3][3];
        let mut best: Option<(f32, usize, usize)> = None;
        for (ci, pred_row) in pred.iter().enumerate() {
            if UNIFIED_CAPS[ci] < min_cap {
                continue;
            }
            for (ki, &val) in pred_row.iter().enumerate() {
                if val - ref_val <= tau {
                    let cost = self.pair_costs[ci][ki];
                    if best.is_none_or(|(c, _, _)| cost < c) {
                        best = Some((cost, ci, ki));
                    }
                }
            }
        }
        let vals = match self.drop_mode {
            UnifiedDropMode::Threshold(t) => t,
            UnifiedDropMode::KeepRatio(k) => k,
        };
        match best {
            Some((_, ci, ki)) => (UNIFIED_CAPS[ci], vals[ki]),
            None => (1536, vals[3]),
        }
    }
}

/// Rust CPU runtime for the 25 KB Pre-Block-0 `PatchRanker` 2D ConvNet (< 0.5 ms/page).
#[derive(Clone, Debug)]
pub struct UnifiedPatchRanker {
    stem0_w: Vec<f32>, // [32, 24]
    stem0_b: Vec<f32>, // [32]
    stem2_w: Vec<f32>, // [32, 3, 3] depthwise
    stem2_b: Vec<f32>, // [32]
    head0_w: Vec<f32>, // [32, 56]
    head0_b: Vec<f32>, // [32]
    head2_w: Vec<f32>, // [32]
    head2_b: f32,
}

impl UnifiedPatchRanker {
    /// Load `ranker.*` tensors from an opened unified pack `SafeTensors`.
    pub fn from_tensors(tensors: &SafeTensors<'_>) -> Result<Self> {
        Ok(Self {
            stem0_w: read_f32_vec(tensors, "ranker.stem.0.weight", 32 * 24)?,
            stem0_b: read_f32_vec(tensors, "ranker.stem.0.bias", 32)?,
            stem2_w: read_f32_vec(tensors, "ranker.stem.2.weight", 32 * 9)?,
            stem2_b: read_f32_vec(tensors, "ranker.stem.2.bias", 32)?,
            head0_w: read_f32_vec(tensors, "ranker.head.0.weight", 32 * 56)?,
            head0_b: read_f32_vec(tensors, "ranker.head.0.bias", 32)?,
            head2_w: read_f32_vec(tensors, "ranker.head.2.weight", 32)?,
            head2_b: read_f32_vec(tensors, "ranker.head.2.bias", 1)?[0],
        })
    }

    /// Score all `h * w` 16x16 RGB patches (`pixels: [P * 768]` in `[-1, 1]`) before Block 0!
    /// Parallelized across patches/rows with Rayon for ~1.5-2 ms CPU latency on 3,072-patch pages.
    pub fn score_patches(&self, pixels: &[f32], h: usize, w: usize) -> Vec<f32> {
        let p = h * w;
        assert_eq!(pixels.len(), p * 768);
        // Step 1: extract 24-ch patch descriptors + 1x1 stem (24->32 + SiLU) in parallel!
        let mut feat = vec![0.0f32; p * 24];
        let mut stem_mid = vec![0.0f32; p * 32];
        feat.par_chunks_mut(24)
            .zip(stem_mid.par_chunks_mut(32))
            .enumerate()
            .for_each(|(idx, (f, sm))| {
                let patch = &pixels[idx * 768..(idx + 1) * 768];
                let mut y = [0.0f32; 256];
                let mut sum = 0.0f32;
                let mut ymin = f32::INFINITY;
                let mut ymax = f32::NEG_INFINITY;
                for i in 0..256 {
                    let lum = (patch[3 * i] + patch[3 * i + 1] + patch[3 * i + 2]) * (1.0 / 3.0);
                    y[i] = lum;
                    sum += lum;
                    ymin = ymin.min(lum);
                    ymax = ymax.max(lum);
                }
                let mean = sum / 256.0;
                let var = y.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 255.0; // PyTorch std default correction=1!
                let std = var.sqrt();
                for br in 0..4 {
                    for bc in 0..4 {
                        let mut bsum = 0.0f32;
                        for dr in 0..4 {
                            let row = (br * 4 + dr) * 16 + bc * 4;
                            bsum += y[row] + y[row + 1] + y[row + 2] + y[row + 3];
                        }
                        f[br * 4 + bc] = bsum * (1.0 / 16.0);
                    }
                }
                let mut dx_sum = 0.0f32;
                let mut dx_max = 0.0f32;
                for r in 0..15 {
                    for c in 0..16 {
                        let d = (y[(r + 1) * 16 + c] - y[r * 16 + c]).abs();
                        dx_sum += d;
                        dx_max = dx_max.max(d);
                    }
                }
                let mut dy_sum = 0.0f32;
                let mut dy_max = 0.0f32;
                for r in 0..16 {
                    for c in 0..15 {
                        let d = (y[r * 16 + c + 1] - y[r * 16 + c]).abs();
                        dy_sum += d;
                        dy_max = dy_max.max(d);
                    }
                }
                f[16] = mean;
                f[17] = std;
                f[18] = ymin;
                f[19] = ymax;
                f[20] = dx_sum / 240.0;
                f[21] = dy_sum / 240.0;
                f[22] = dx_max;
                f[23] = dy_max;

                // stem.0 (1x1 Conv 24 -> 32 + SiLU)
                for (oc, dst) in sm.iter_mut().enumerate().take(32) {
                    let mut acc = self.stem0_b[oc];
                    let wrow = &self.stem0_w[oc * 24..(oc + 1) * 24];
                    for ic in 0..24 {
                        acc = f[ic].mul_add(wrow[ic], acc);
                    }
                    *dst = silu(acc);
                }
            });
        // Step 2: stem.2 (3x3 depthwise Conv 32) + concat(feat[24], stem[32]) + head (1x1 56->32->1) in parallel!
        let mut scores = vec![0.0f32; p];
        scores.par_chunks_mut(w).enumerate().for_each(|(r, row_scores)| {
            for (c, score_dst) in row_scores.iter_mut().enumerate().take(w) {
                let idx = r * w + c;
                let mut dw = [0.0f32; 32];
                for ch in 0..32 {
                    let mut acc = self.stem2_b[ch];
                    let kw = &self.stem2_w[ch * 9..(ch + 1) * 9];
                    for kr in 0..3isize {
                        let rr = r as isize + kr - 1;
                        if rr < 0 || rr >= h as isize {
                            continue;
                        }
                        for kc in 0..3isize {
                            let cc = c as isize + kc - 1;
                            if cc < 0 || cc >= w as isize {
                                continue;
                            }
                            let nidx = rr as usize * w + cc as usize;
                            acc = stem_mid[nidx * 32 + ch].mul_add(kw[(kr * 3 + kc) as usize], acc);
                        }
                    }
                    dw[ch] = silu(acc);
                }
                let f = &feat[idx * 24..(idx + 1) * 24];
                let mut s_out = self.head2_b;
                for oc in 0..32 {
                    let mut acc = self.head0_b[oc];
                    let wrow = &self.head0_w[oc * 56..(oc + 1) * 56];
                    for ic in 0..24 {
                        acc = f[ic].mul_add(wrow[ic], acc);
                    }
                    for ic in 0..32 {
                        acc = dw[ic].mul_add(wrow[24 + ic], acc);
                    }
                    s_out = silu(acc).mul_add(self.head2_w[oc], s_out);
                }
                *score_dst = s_out;
            }
        });
        scores
    }

    /// Return sorted top-k patch indices preserving raster order!
    pub fn topk_spatial_order(scores: &[f32], k: usize) -> Vec<usize> {
        let k = k.min(scores.len());
        let mut idx: Vec<usize> = (0..scores.len()).collect();
        idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        idx.truncate(k);
        idx.sort_unstable();
        idx
    }

    /// Content-adaptive variable patch selection matching `research/unified/model.py::select_variable_patches`:
    /// keeps all patches with `sigmoid(score) >= theta` dilated by a 3x3 2D safety halo,
    /// preserving exact raster spatial order (falls back to `topk_spatial_order(min_keep)` if too sparse).
    pub fn select_halo(scores: &[f32], gh: usize, gw: usize, theta: f32, min_keep: usize) -> Vec<usize> {
        let p = gh * gw;
        debug_assert_eq!(scores.len(), p);
        if theta <= 0.0 || p <= min_keep {
            return (0..p).collect();
        }
        let core: Vec<bool> = scores.iter().map(|&s| (1.0 / (1.0 + (-s).exp())) >= theta).collect();
        let mut kept = Vec::with_capacity(p);
        for r in 0..gh {
            let r0 = r.saturating_sub(1);
            let r1 = (r + 1).min(gh - 1);
            for c in 0..gw {
                let c0 = c.saturating_sub(1);
                let c1 = (c + 1).min(gw - 1);
                let mut any = false;
                'nbr: for rr in r0..=r1 {
                    let row_off = rr * gw;
                    for cc in c0..=c1 {
                        if core[row_off + cc] {
                            any = true;
                            break 'nbr;
                        }
                    }
                }
                if any {
                    kept.push(r * gw + c);
                }
            }
        }
        if kept.len() < min_keep.min(p) {
            return Self::topk_spatial_order(scores, min_keep.min(p));
        }
        kept
    }

    /// Prune a [`crate::preprocess::PreparedImage`] in place using the learned pre-Block-0
    /// `PatchRanker`, keeping exact original 2D RoPE coordinates (`positions_hw`).
    /// Returns the number of dropped patches.
    pub fn prune_prepared(
        &self,
        prepared: &mut crate::preprocess::PreparedImage,
        mode: UnifiedDropMode,
        param: f32,
    ) -> usize {
        let gh = prepared.height / crate::preprocess::PATCH_SIZE;
        let gw = prepared.width / crate::preprocess::PATCH_SIZE;
        let p = gh * gw;
        if p <= 32 || prepared.positions_hw.len() != p {
            prepared.pruned_patches = Some(0);
            return 0;
        }
        let skip = match mode {
            UnifiedDropMode::Threshold(_) => param <= 0.0,
            UnifiedDropMode::KeepRatio(_) => param >= 0.999,
        };
        if skip {
            prepared.pruned_patches = Some(0);
            return 0;
        }
        let scores = self.score_patches(&prepared.patches, gh, gw);
        let keep = match mode {
            UnifiedDropMode::Threshold(_) => Self::select_halo(&scores, gh, gw, param, 32),
            UnifiedDropMode::KeepRatio(_) => {
                let k = ((p as f32 * param).round() as usize).clamp(32.min(p), p);
                Self::topk_spatial_order(&scores, k)
            }
        };
        let dropped = p.saturating_sub(keep.len());
        if dropped > 0 {
            let mut new_patches = Vec::with_capacity(keep.len() * crate::preprocess::PATCH_VALUES);
            let mut new_hw = Vec::with_capacity(keep.len());
            for &idx in &keep {
                let off = idx * crate::preprocess::PATCH_VALUES;
                new_patches.extend_from_slice(&prepared.patches[off..off + crate::preprocess::PATCH_VALUES]);
                new_hw.push(prepared.positions_hw[idx]);
            }
            prepared.patches = new_patches;
            prepared.positions_hw = new_hw;
        }
        prepared.pruned_patches = Some(dropped);
        dropped
    }
}

/// Auxiliary unified-pack components (router, pre-Block-0 ranker, embedded W4G32 draft head, LastKV metadata).
pub struct UnifiedExtras {
    /// 30-feature `4x4 (cap, keep_ratio)` lowest-resolution/patch router.
    pub res_router: UnifiedResRouter,
    /// 25 KB Pre-Block-0 2D ConvNet patch ranker.
    pub patch_ranker: UnifiedPatchRanker,
    /// Zero-copy 4-step `W4G32-Asym` EAGLE-3 draft head loaded directly from the unified pack.
    pub(crate) draft_head: Option<Arc<DraftHead>>,
    /// Shared LastKV reader layer indices (e.g. `1..=9, 15, 19`).
    pub lastkv_shared: Vec<usize>,
    /// LastKV donor layer index (e.g. `21`).
    pub lastkv_donor: usize,
    /// Packed file size in bytes.
    pub pack_bytes: usize,
}

impl UnifiedExtras {
    /// Return a [`crate::runner::SharedDraftHead`] backed by the zero-copy W4G32
    /// draft head embedded inside the unified pack, ready for `Runner::new_with_draft_head`.
    pub fn shared_draft_head(&self) -> Option<crate::runner::SharedDraftHead> {
        self.draft_head
            .as_ref()
            .map(|h| crate::runner::SharedDraftHead::from_arc(Arc::clone(h)))
    }

    /// Guarded crop -> 30-feature `ResRouterMLP` `(cap, param)` -> bicubic resize ->
    /// Pre-Block-0 `PatchRanker` variable patch drop (exact Python training parity!).
    pub fn prepare_routed_page(
        &self,
        first_1536: &image::RgbImage,
        tau: f32,
        crop_pad: Option<u32>,
        min_cap: u32,
    ) -> Result<(crate::preprocess::PreparedImage, u32, f32)> {
        let crop = crop_pad.and_then(|pad| crate::preprocess::margin_crop_adaptive(first_1536, pad));
        let cropped_img;
        let work: &image::RgbImage = if let Some(c) = crop {
            cropped_img = image::imageops::crop_imm(first_1536, c.x, c.y, c.width, c.height).to_image();
            &cropped_img
        } else {
            first_1536
        };
        let raw_30: [f64; 30] = crate::router::statistics(work);
        let (mut cap, param) = self.res_router.choose_cheapest_at_least(&raw_30, tau, min_cap);
        // Exact promote_tier_for_min_patch_side invariant: never shrink shorter side below 16 px!
        let (w, h) = work.dimensions();
        let long_side = w.max(h) as f64;
        let short_side = w.min(h) as f64;
        for &cand in &UNIFIED_CAPS {
            if cand >= cap {
                let scaled_short = if long_side > cand as f64 {
                    short_side * (cand as f64 / long_side)
                } else {
                    short_side
                };
                if scaled_short >= 16.0 || cand == 1536 {
                    cap = cand;
                    break;
                }
            }
        }
        let resized = if cap < 1536 {
            Some(crate::preprocess::first_resize_rgb(work, 1, cap)?)
        } else {
            None
        };
        let target = resized.as_ref().unwrap_or(work);
        let mut prepared = crate::preprocess::prepare_first(target)?;
        prepared.crop = crop;
        self.patch_ranker
            .prune_prepared(&mut prepared, self.res_router.drop_mode(), param);
        Ok((prepared, cap, param))
    }
}

impl Model {
    /// Header-only check for whether `path` is a `falcon-ocr-unified-qat-v1` pack.
    pub fn is_unified_pack(path: impl AsRef<Path>) -> Result<bool> {
        let header = super::packed::safetensors_header(path.as_ref())?;
        Ok(header
            .get("__metadata__")
            .and_then(|m| m.get("format"))
            .and_then(serde_json::Value::as_str)
            == Some(UNIFIED_PACK_FORMAT))
    }

    /// Header-only check for whether `path` is a unified pack with an embedded
    /// W4G32 EAGLE-3 draft head (`draft.vocab_ids`).
    pub fn unified_pack_has_draft_head(path: impl AsRef<Path>) -> Result<bool> {
        let header = super::packed::safetensors_header(path.as_ref())?;
        Ok(header
            .get("__metadata__")
            .and_then(|m| m.get("format"))
            .and_then(serde_json::Value::as_str)
            == Some(UNIFIED_PACK_FORMAT)
            && header.contains_key("draft.vocab_ids"))
    }

    /// Infer the quantization [`Profile`] of a unified pack from its JSON header alone.
    pub(crate) fn unified_pack_profile_from_header(
        header: &serde_json::Map<String, serde_json::Value>,
        meta: &std::collections::HashMap<String, String>,
    ) -> Profile {
        let has_w4 = header.keys().any(|k| k.starts_with("layers.") && k.ends_with(".sz"));
        let mut kv_q8_layers = 0u32;
        if let Some(list) = meta.get("kv_q8_layers") {
            for id in list.split(',').filter(|s| !s.trim().is_empty()) {
                if let Ok(i) = id.trim().parse::<usize>()
                    && i < 22
                {
                    kv_q8_layers |= 1 << i;
                }
            }
        }
        let all_q8_kv = kv_q8_layers == (1u32 << 22) - 1;
        Profile {
            weights: if has_w4 { Weights::Int4 } else { Weights::Int8 },
            kv: if all_q8_kv { Kv::Q8 } else { Kv::Q4Rot },
        }
    }

    /// Zero-copy mmap loader for `falcon-ocr-unified-qat-v1` (~244-302 MB unified QAT pack).
    /// Loads QuaRot-folded W8[5..8] + W4 body, W8G64 direct vocabulary head (zero 100 MB BF16 copy!),
    /// W8G64 `img_projector`, `Int8G64` + protected-BF16 `tok_embeddings`, `ResRouterMLP`, and `PatchRanker`.
    pub fn load_unified_pack(path: impl AsRef<Path>) -> Result<(Self, UnifiedExtras)> {
        let started = Instant::now();
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("open unified pack {}", path.display()))?;
        let pack_bytes = file.metadata()?.len() as usize;
        // SAFETY: read-only mapping shared by every zero-copy tensor view.
        let map = Arc::new(unsafe { Mmap::map(&file)? });
        let tensors = SafeTensors::deserialize(&map)?;
        let (_, header) = SafeTensors::read_metadata(&map)?;
        let meta = header.metadata().as_ref().context("unified pack metadata missing")?;
        let fmt = meta.get("format").map(String::as_str).unwrap_or("");
        ensure!(
            fmt == UNIFIED_PACK_FORMAT,
            "expected format {UNIFIED_PACK_FORMAT}, found {fmt}"
        );

        let config: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json"))?;
        config.validate()?;
        let c = &config;

        // 1. Token embeddings (Int8G64 + optional protected BF16 rows)
        let (eq_range, _) = tensor_range_any(
            &tensors,
            &map,
            "tok_embeddings.qweight",
            &[Dtype::I8],
            &[c.vocab_size, c.dim],
        )?;
        let (es_range, es_dt) = tensor_range_any(
            &tensors,
            &map,
            "tok_embeddings.scales",
            &[Dtype::BF16, Dtype::F32],
            &[c.vocab_size, c.dim / 64],
        )?;
        let prot = if let Ok(p_ids) = tensors.tensor("tok_embeddings.prot_ids") {
            ensure!(p_ids.dtype() == Dtype::I32 && p_ids.shape().len() == 1, "bad prot_ids");
            let n_prot = p_ids.shape()[0];
            let base = map.as_ptr() as usize;
            let ids_start = p_ids.data().as_ptr() as usize - base;
            let ids_range = ids_start..ids_start + p_ids.data().len();
            let (bf16_range, _) = tensor_range_any(
                &tensors,
                &map,
                "tok_embeddings.prot_bf16",
                &[Dtype::BF16],
                &[n_prot, c.dim],
            )?;
            Some((ids_range, bf16_range))
        } else {
            None
        };
        let embed_bytes = eq_range.len() + es_range.len() + prot.as_ref().map_or(0, |(a, b)| a.len() + b.len());
        let embedding = EmbeddingWeight::Int8G64 {
            q_range: eq_range,
            scale_range: es_range,
            scale_bf16: es_dt == Dtype::BF16,
            prot,
        };

        // 2. W8G64 img_projector, F32 norm (ones — QuaRot absorbed!) & golden RoPE
        let (pq_r, _) = tensor_range_any(
            &tensors,
            &map,
            "img_projector.qweight",
            &[Dtype::I8],
            &[c.dim, c.patch_dim()],
        )?;
        let (ps_r, _) = tensor_range_any(
            &tensors,
            &map,
            "img_projector.scales",
            &[Dtype::F32],
            &[c.dim, c.patch_dim() / 64],
        )?;
        let proj_q = QuantLinear::from_mapped(c.dim, c.patch_dim(), 64, 8, &map, pq_r, ps_r)?;
        let projector = Weight {
            range: 0..0,
            quantized: Some(Arc::new(proj_q)),
            bf16: false,
        };
        let (norm_r, _) = tensor_range_any(&tensors, &map, "norm.weight", &[Dtype::F32], &[c.dim])?;
        let norm = Weight {
            range: norm_r,
            quantized: None,
            bf16: false,
        };
        let (golden_r, _) = tensor_range_any(
            &tensors,
            &map,
            "freqs_cis_golden",
            &[Dtype::F32],
            &[c.n_heads, c.head_dim / 4, 2],
        )?;
        let golden = Weight {
            range: golden_r,
            quantized: None,
            bf16: false,
        };

        // 3. Direct W8G64 vocabulary head (NO 100.66 MB BF16 copy!)
        let (oq_r, _) = tensor_range_any(&tensors, &map, "output.qweight", &[Dtype::I8], &[c.vocab_size, c.dim])?;
        let (os_r, _) = tensor_range_any(
            &tensors,
            &map,
            "output.scales",
            &[Dtype::F32],
            &[c.vocab_size, c.dim / 64],
        )?;
        let out_q = QuantLinear::from_mapped(c.vocab_size, c.dim, 64, 8, &map, oq_r.clone(), os_r.clone())?;
        let mut direct_screen = ScreenedHead::from_mapped_w8_direct(c.vocab_size, c.dim, &map, oq_r, os_r)?;
        // Attach L3-resident Hot (full domain-weighted 16k shortlist — Carbon noted draft.vocab_ids
        // is sorted by token ID, not frequency!) + Cold S4G64 exact screen (`-37%` total / `-61%` DRAM!).
        if let Ok(vv) = tensors.tensor("draft.vocab_ids")
            && vv.dtype() == Dtype::I32
        {
            let hot_u32: Vec<u32> = vv
                .data()
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32)
                .collect();
            direct_screen.attach_tiered_s4(&hot_u32)?;
        }
        let screened = OnceLock::new();
        let _ = screened.set(direct_screen);
        let output = Weight {
            range: 0..0,
            quantized: Some(Arc::new(out_q)),
            bf16: false,
        };

        // 4. 22 Transformer layers (W8G64 on 5..8, W4G32-Asym elsewhere)
        let shapes = [
            (c.query_dim() + 2 * c.kv_dim(), c.dim),
            (c.dim, c.query_dim()),
            (2 * c.ffn_dim, c.dim),
            (c.dim, c.ffn_dim),
        ];
        let mut layers = Vec::with_capacity(c.n_layers);
        let mut body_bytes = 0usize;
        let mut has_w8 = false;
        let mut has_w4 = false;
        for i in 0..c.n_layers {
            let mut body = Vec::with_capacity(4);
            for (name, &(out_d, in_d)) in BODY.iter().zip(&shapes) {
                let prefix = format!("layers.{i}.{name}");
                let q = if tensors.tensor(&format!("{prefix}.sz")).is_ok() {
                    has_w4 = true;
                    let qw_name = format!("{prefix}.qweight");
                    let qw_view = tensors
                        .tensor(&qw_name)
                        .with_context(|| format!("missing unified tensor {qw_name}"))?;
                    ensure!(
                        qw_view.dtype() == Dtype::U8
                            && (qw_view.shape() == [out_d, in_d / 2] || qw_view.shape() == [out_d, in_d / 32, 16]),
                        "unified tensor {qw_name}: bad dtype {:?} or shape {:?}",
                        qw_view.dtype(),
                        qw_view.shape()
                    );
                    let base = map.as_ptr() as usize;
                    let qw_start = qw_view.data().as_ptr() as usize - base;
                    let qw_r = qw_start..qw_start + qw_view.data().len();
                    let (sz_r, _) = tensor_range_any(
                        &tensors,
                        &map,
                        &format!("{prefix}.sz"),
                        &[Dtype::I32, Dtype::U32],
                        &[out_d, in_d / 32],
                    )?;
                    QuantLinear::from_mapped_u4g32(out_d, in_d, &map, qw_r, sz_r)?
                } else {
                    has_w8 = true;
                    let (qw_r, _) = tensor_range_any(
                        &tensors,
                        &map,
                        &format!("{prefix}.qweight"),
                        &[Dtype::I8],
                        &[out_d, in_d],
                    )?;
                    let (sc_r, _) = tensor_range_any(
                        &tensors,
                        &map,
                        &format!("{prefix}.scales"),
                        &[Dtype::F32],
                        &[out_d, in_d / 64],
                    )?;
                    QuantLinear::from_mapped(out_d, in_d, 64, 8, &map, qw_r, sc_r)?
                };
                body_bytes += q.payload_bytes();
                body.push(Weight {
                    range: 0..0,
                    quantized: Some(Arc::new(q)),
                    bf16: false,
                });
            }
            let (sink_r, _) = tensor_range_any(
                &tensors,
                &map,
                &format!("layers.{i}.attention.sinks"),
                &[Dtype::F32],
                &[c.n_heads],
            )?;
            let mut body = body.into_iter();
            layers.push(Layer {
                qkv: body.next().unwrap(),
                wo: body.next().unwrap(),
                w13: body.next().unwrap(),
                w2: body.next().unwrap(),
                sinks: Weight {
                    range: sink_r,
                    quantized: None,
                    bf16: false,
                },
            });
        }

        // 5. Parse kv_q8_layers & LastKV metadata + Router + PatchRanker
        let mut kv_q8_layers = 0u32;
        if let Some(list) = meta.get("kv_q8_layers") {
            for id in list.split(',').filter(|s| !s.trim().is_empty()) {
                let i: usize = id.trim().parse().context("invalid unified kv_q8_layers")?;
                ensure!(i < c.n_layers && i < u32::BITS as usize);
                kv_q8_layers |= 1 << i;
            }
        }
        let lastkv_shared: Vec<usize> = meta
            .get("lastkv_shared")
            .map(|s| {
                s.split(',')
                    .filter(|t| !t.trim().is_empty())
                    .filter_map(|t| t.trim().parse().ok())
                    .collect()
            })
            .unwrap_or_default();
        let lastkv_donor: usize = meta.get("lastkv_donor").and_then(|s| s.parse().ok()).unwrap_or(21);

        // 5b. Load 11-scan LastKV folded BF16 maps -> FP32 `Arc<[f32]>` (~5.8 MB resident total)
        let lastkv = if !lastkv_shared.is_empty() {
            ensure!(lastkv_donor < c.n_layers, "invalid lastkv_donor {lastkv_donor}");
            let mut maps: Vec<Option<Arc<[f32]>>> = vec![None; c.n_layers];
            for &li in &lastkv_shared {
                ensure!(
                    li < c.n_layers && li != lastkv_donor,
                    "invalid lastkv_shared layer {li}"
                );
                let name = format!("lastkv.maps.{li}");
                let view = tensors
                    .tensor(&name)
                    .with_context(|| format!("missing unified tensor {name}"))?;
                ensure!(
                    view.shape() == [16, 2, 65, 64] && matches!(view.dtype(), Dtype::BF16 | Dtype::F32),
                    "unified tensor {name}: unexpected dtype {:?} or shape {:?}",
                    view.dtype(),
                    view.shape()
                );
                let vec_f32: Vec<f32> = if view.dtype() == Dtype::BF16 {
                    view.data()
                        .chunks_exact(2)
                        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                        .collect()
                } else {
                    bytemuck::try_cast_slice::<u8, f32>(view.data())
                        .map_err(|e| anyhow::anyhow!("unaligned F32 {name}: {e}"))?
                        .to_vec()
                };
                maps[li] = Some(Arc::from(vec_f32));
            }
            Some(LastKvConfig {
                donor: lastkv_donor,
                maps,
            })
        } else {
            None
        };

        let res_router = UnifiedResRouter::from_tensors(&tensors, Some(meta))?;
        let patch_ranker = UnifiedPatchRanker::from_tensors(&tensors)?;
        let draft_head = if tensors.tensor("draft.vocab_ids").is_ok() {
            let dh = DraftHead::from_unified_mmap(&map, &tensors, meta)?;
            dh.check_model(&config)?;
            Some(Arc::new(dh))
        } else {
            None
        };
        let temporal = temporal_factors(c);
        let teacher_sha = meta.get("teacher_sha256").cloned().unwrap_or_default();

        let all_q8_kv = c.n_layers < u32::BITS as usize && kv_q8_layers == ((1u32 << c.n_layers) - 1);
        let model = Self {
            config,
            map: Store::Mapped(map),
            embedding,
            projector,
            norm,
            output,
            golden,
            temporal,
            layers,
            packed: OnceLock::new(),
            screened,
            profile: Profile {
                weights: if has_w4 { Weights::Int4 } else { Weights::Int8 },
                kv: if all_q8_kv { Kv::Q8 } else { Kv::Q4Rot },
            },
            quantize_ms: started.elapsed().as_secs_f64() * 1000.0,
            overlay_sha256: None,
            qat_overlay: Some(QatOverlayFacts {
                kv_q8_layers: if all_q8_kv { 0 } else { kv_q8_layers },
                body_bytes,
                has_w8,
                embedding_bytes: Some(embed_bytes),
            }),
            source: WeightsSource::Packed {
                path: path.to_path_buf(),
            },
            weights_sha256: teacher_sha,
            unverified_weights: true,
            lastkv,
        };
        let extras = UnifiedExtras {
            res_router,
            patch_ranker,
            draft_head,
            lastkv_shared,
            lastkv_donor,
            pack_bytes,
        };
        Ok((model, extras))
    }
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default, clippy::approx_constant)]
mod tests {
    use super::*;
    use crate::model::{Next, Session};

    /// Live end-to-end test & full 22-layer CPU decode benchmark on the REAL 244.31 MB unified-v2 pack!
    #[test]
    #[ignore = "loads live /mnt/e/falcon-ocr-qat/unified-v2/best_unified_pack.safetensors"]
    fn unified_v2_real_pack_load_and_cpu_bench() {
        let path = Path::new("/mnt/e/falcon-ocr-qat/unified-v2/best_unified_pack.safetensors");
        if !path.exists() {
            println!("Skipping: {} not found", path.display());
            return;
        }
        let t0 = Instant::now();
        let (model, extras) = Model::load_unified_pack(path).unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "=== Loaded unified-v2 pack ({:.2} MB) in {:.1} ms (kv_q8_mask=0x{:x}, lastkv_shared={:?}) ===",
            extras.pack_bytes as f64 / 1e6,
            load_ms,
            model.qat_overlay.unwrap().kv_q8_layers,
            extras.lastkv_shared
        );

        // 1. Test ResRouterMLP (< 5 us)
        let dummy_30 = [
            1536.0, 2048.0, 1.33, 3.14, 240.0, 35.0, 0.08, 0.04, 0.01, 0.05, 0.6, 40.0, 0.012, 0.010, 0.008, 16.0, 1.0,
            0.85, 0.1, 20.0, 1.5, 4.0, 0.01, 0.03, 0.5, 120.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let tr = Instant::now();
        let (cap_bal, keep_bal) = extras.res_router.choose_cheapest(&dummy_30, 0.05);
        let (cap_fast, keep_fast) = extras.res_router.choose_cheapest(&dummy_30, 0.12);
        let rtr_us = tr.elapsed().as_secs_f64() * 1e6 / 2.0;
        println!(
            "  ResRouterMLP: bal=({cap_bal}, {keep_bal:.2}) fast=({cap_fast}, {keep_fast:.2}) | {rtr_us:.1} us/page"
        );

        // 2. Test Pre-Block-0 PatchRanker on a 64x48 (3,072 patch) page (warmed + Rayon parallel)!
        let (ph, pw) = (64usize, 48usize);
        let pixels = vec![0.15f32; ph * pw * 768];
        let _ = extras.patch_ranker.score_patches(&pixels, ph, pw); // warmup rayon pool
        let tp = Instant::now();
        let scores = extras.patch_ranker.score_patches(&pixels, ph, pw);
        let keep_idx = UnifiedPatchRanker::topk_spatial_order(&scores, (ph * pw * 3) / 4);
        let rnk_ms = tp.elapsed().as_secs_f64() * 1e3;
        assert_eq!(keep_idx.len(), (ph * pw * 3) / 4);
        println!(
            "  PatchRanker ({ph}x{pw} = {} patches -> {} kept): {rnk_ms:.2} ms",
            ph * pw,
            keep_idx.len()
        );

        // 2b. Verify embedded zero-copy W4G32 4-step EAGLE-3 DraftHead loaded from unified pack!
        let draft_head = extras
            .draft_head
            .as_ref()
            .expect("unified pack must contain draft head");
        println!(
            "  Embedded W4G32 DraftHead: taps={:?}, window={}, sinks={}",
            draft_head.layers(),
            draft_head.resolve_window(None),
            draft_head.draft_sink_tokens()
        );

        // 3. Test full Prefill + 1-row & 5-row Speculative Decode Step Latency (8T Team, AVX-512)!
        let threads = 8usize;
        let team = crate::team::Team::new(threads).unwrap();
        let _guard = team.enter(threads).unwrap();
        let c = &model.config;
        let n_patches = 256usize;
        let mut prompt_ids: Vec<u32> = vec![244, 245, 246, 247, 248];
        prompt_ids.extend(std::iter::repeat_n(c.img_id, n_patches));
        prompt_ids.extend([230, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        let patch_pix = vec![0.05f32; n_patches * c.patch_dim()];
        let mut h_pre = Vec::new();
        let proj_ms = model
            .embed(&prompt_ids, Some(&patch_pix), crate::kernels::Simd::Auto, &mut h_pre)
            .unwrap();
        println!("  W8G64 img_projector ({n_patches} patches) + Int8G64+Prot embed: {proj_ms:.2} ms");

        let mut session = Session::new(
            c,
            prompt_ids.len() + 2048,
            prompt_ids.len(),
            0,
            5 + n_patches,
            crate::kernels::Simd::Auto,
            crate::config::CacheLayout::Compact,
            true,
            crate::config::ExpMode::Fast,
            crate::config::Tuning::default(),
        )
        .unwrap();
        let patch_hw: Vec<[f32; 2]> = (0..n_patches).map(|i| [(i / 16) as f32, (i % 16) as f32]).collect();
        let (pos, hw) = crate::model::positions(&prompt_ids, &patch_hw, c).unwrap();
        let first_tok = match model
            .forward_next(
                &mut h_pre,
                &pos,
                &hw,
                &mut session,
                &mut crate::trace::NoTrace,
                "prefill",
                true,
                false,
            )
            .unwrap()
        {
            Next::Tokens(toks) => toks[0],
            Next::Logits(l) => l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32,
            Next::ProbedTokens { tokens, .. } => tokens[0],
        };
        println!(
            "  Prefill + 11-scan LastKV Sealed KV Cache: {:.2} MB | first token id={first_tok}",
            session.cache_bytes() as f64 / 1e6
        );

        // Warmup OS page cache & spin team (2 steps) before measuring steady-state decode!
        let mut tok = first_tok;
        let mut h_dec = Vec::new();
        for _ in 0..2 {
            model
                .embed(&[tok], None, crate::kernels::Simd::Auto, &mut h_dec)
                .unwrap();
            let p = [session.next_position];
            if let Next::Tokens(ts) = model
                .forward_next(
                    &mut h_dec,
                    &p,
                    &[[f32::NAN, f32::NAN]],
                    &mut session,
                    &mut crate::trace::NoTrace,
                    "warmup",
                    true,
                    false,
                )
                .unwrap()
            {
                tok = ts[0];
            }
        }

        // Benchmark 1-row greedy decode step (10 steps, warmed, dense FFN + 11-scan LastKV)
        let t_d1 = Instant::now();
        for _ in 0..10 {
            model
                .embed(&[tok], None, crate::kernels::Simd::Auto, &mut h_dec)
                .unwrap();
            let p = [session.next_position];
            let next = model
                .forward_next(
                    &mut h_dec,
                    &p,
                    &[[f32::NAN, f32::NAN]],
                    &mut session,
                    &mut crate::trace::NoTrace,
                    "decode",
                    true,
                    false,
                )
                .unwrap();
            tok = match next {
                Next::Tokens(ts) => ts[0],
                _ => panic!("expected direct W8 token"),
            };
        }
        let d1_ms = t_d1.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
            "  1-row Full Decode Step (22L W4/W8 + 11-scan LastKV + Direct W8G64 65K Head): {d1_ms:.2} ms/tok ({:.1} tok/s)",
            1000.0 / d1_ms
        );

        // Benchmark 5-row speculative verify step (10 steps, 11-scan LastKV + Direct W8G64 Head)
        let mut verify_toks = [tok; 5];
        let t_d5 = Instant::now();
        for _ in 0..10 {
            model
                .embed(&verify_toks, None, crate::kernels::Simd::Auto, &mut h_dec)
                .unwrap();
            let p0 = session.next_position;
            let ps = [p0, p0 + 1, p0 + 2, p0 + 3, p0 + 4];
            let next = model
                .verify_next(&mut h_dec, &ps, None, &mut session, true, 0, &mut crate::trace::NoTrace)
                .unwrap();
            if let Next::Tokens(ts) = next {
                verify_toks.copy_from_slice(&ts[..5]);
            } else {
                panic!("expected direct W8 verify tokens");
            }
            // Rewind 2 tokens to simulate ~3.0 tokens/step accepted
            session.truncate(session.len - 2).unwrap();
        }
        let d5_ms = t_d5.elapsed().as_secs_f64() * 1e3 / 10.0;
        println!(
            "  5-row Full Speculative Verify Step (22L + 11-scan LastKV + Direct W8G64 Head): {d5_ms:.2} ms/call ({:.2} ms/tok @ 3.0 accept = {:.1} tok/s!)",
            d5_ms / 3.0,
            3000.0 / d5_ms
        );
    }

    /// End-to-end PyTorch vs Rust numerical & greedy-token parity check on the REAL 244 MB unified-v2 pack!
    #[test]
    #[ignore = "compares Rust Model::load_unified_pack against /tmp/unified_parity_fixture.json"]
    fn unified_v2_pytorch_parity_test() {
        let pack_path = Path::new("/mnt/e/falcon-ocr-qat/unified-v2/best_unified_pack.safetensors");
        let fix_path = Path::new("/tmp/unified_parity_fixture.json");
        assert!(pack_path.exists(), "missing {}", pack_path.display());
        assert!(fix_path.exists(), "missing {}", fix_path.display());

        let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fix_path).unwrap()).unwrap();
        let (model, extras) = Model::load_unified_pack(pack_path).unwrap();

        // 1. ResRouterMLP parity (< 1e-5)
        let dummy_30 = [
            1536.0, 2048.0, 1.33, 3.14, 240.0, 35.0, 0.08, 0.04, 0.01, 0.05, 0.6, 40.0, 0.012, 0.010, 0.008, 16.0, 1.0,
            0.85, 0.1, 20.0, 1.5, 4.0, 0.01, 0.03, 0.5, 120.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let r_rust = extras.res_router.predict(&dummy_30);
        let mut r_max_err = 0.0_f32;
        for ci in 0..4 {
            for ki in 0..4 {
                let py_v = fx["router_out"][ci][ki].as_f64().unwrap() as f32;
                r_max_err = r_max_err.max((r_rust[ci][ki] - py_v).abs());
            }
        }
        println!("  [PARITY] ResRouterMLP max_abs_err = {r_max_err:.3e}");
        assert!(r_max_err < 1e-5, "ResRouterMLP mismatch: {r_max_err}");

        // 2. Pre-Block-0 PatchRanker parity (< 1e-4) + exact top-k index set match
        let ph = fx["ph"].as_u64().unwrap() as usize;
        let pw = fx["pw"].as_u64().unwrap() as usize;
        let pixels: Vec<f32> = fx["pixels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let py_scores: Vec<f32> = fx["rank_scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let py_keep: Vec<usize> = fx["keep_idx"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let rust_scores = extras.patch_ranker.score_patches(&pixels, ph, pw);
        let s_max_err = rust_scores
            .iter()
            .zip(&py_scores)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let rust_keep = UnifiedPatchRanker::topk_spatial_order(&rust_scores, py_keep.len());
        println!(
            "  [PARITY] PatchRanker max_abs_err = {s_max_err:.3e}, keep_exact = {}",
            rust_keep == py_keep
        );
        assert!(s_max_err < 1e-4, "PatchRanker mismatch: {s_max_err}");
        assert_eq!(rust_keep, py_keep, "PatchRanker topk_spatial_order diverged");

        // 3. Full 22-layer Prefill + 5-step Decode with 11-scan LastKV + Direct W8G64 Head!
        let c = &model.config;
        let n_kept = rust_keep.len();
        let mut pix_kept = Vec::with_capacity(n_kept * 768);
        let mut patch_hw = Vec::with_capacity(n_kept);
        for &idx in &rust_keep {
            pix_kept.extend_from_slice(&pixels[idx * 768..(idx + 1) * 768]);
            patch_hw.push([(idx / pw) as f32, (idx % pw) as f32]);
        }
        // Exact Falcon-OCR prompt control IDs from research/unified/teacher.py::prompt_control_ids()
        let tok = crate::tokenizer::OcrTokenizer::load(Path::new("artifacts/model")).unwrap();
        let prompt_ids = tok.prompt(n_kept).unwrap();
        let (pos, hw) = crate::model::positions(&prompt_ids, &patch_hw, c).unwrap();
        let (img_start, img_end) = crate::model::image_range(&prompt_ids, c).unwrap();
        assert_eq!((img_start, img_end), (0, 5 + n_kept));

        let mut h_pre = Vec::new();
        model
            .embed(&prompt_ids, Some(&pix_kept), crate::kernels::Simd::Auto, &mut h_pre)
            .unwrap();
        let mut session = Session::new(
            c,
            prompt_ids.len() + 64,
            prompt_ids.len(),
            img_start,
            img_end,
            crate::kernels::Simd::Auto,
            crate::config::CacheLayout::Compact,
            true,
            crate::config::ExpMode::Exact,
            crate::config::Tuning {
                prefill_bf16: crate::config::PrefillBf16::Off,
                prefill_projections: crate::config::PrefillProjections::Fp32,
                prefill_softmax_fp32: Some(crate::config::PrefillSoftmax::Online),
                decode_fast_exp: Some(false),
                split_chunks: Some(1),
                ..crate::config::Tuning::default()
            },
        )
        .unwrap();

        let py_toks: Vec<u32> = fx["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let mut rust_toks = Vec::with_capacity(py_toks.len());
        let t0 = match model
            .forward_next(
                &mut h_pre,
                &pos,
                &hw,
                &mut session,
                &mut crate::trace::NoTrace,
                "prefill",
                true,
                false,
            )
            .unwrap()
        {
            Next::Tokens(ts) => ts[0],
            _ => panic!("expected direct W8 token"),
        };
        rust_toks.push(t0);
        let py_h0: Vec<f32> = fx["prefill_last_h16"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let h0_rust = &h_pre[(prompt_ids.len() - 1) * c.dim..(prompt_ids.len() - 1) * c.dim + 16];
        let h0_err = h0_rust
            .iter()
            .zip(&py_h0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("  [PARITY] Prefill last_h[:16] max_abs_err = {h0_err:.3e}");

        let mut h_dec = Vec::new();
        for step in 0..5 {
            model
                .embed(
                    &[*rust_toks.last().unwrap()],
                    None,
                    crate::kernels::Simd::Auto,
                    &mut h_dec,
                )
                .unwrap();
            let p = [session.next_position];
            let tk = match model
                .forward_next(
                    &mut h_dec,
                    &p,
                    &[[f32::NAN, f32::NAN]],
                    &mut session,
                    &mut crate::trace::NoTrace,
                    "decode",
                    true,
                    false,
                )
                .unwrap()
            {
                Next::Tokens(ts) => ts[0],
                _ => panic!("expected direct W8 token"),
            };
            let py_hs: Vec<f32> = fx["step_h16"][step]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let hs_err = h_dec[..16]
                .iter()
                .zip(&py_hs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "  [PARITY] Decode step {step} (LastKV 11-scan) h[:16] max_abs_err = {hs_err:.3e} | py={} rust={tk}",
                py_toks[step + 1]
            );
            rust_toks.push(tk);
        }
        println!("  [PARITY] PyTorch tokens: {py_toks:?}");
        println!("  [PARITY] Rust    tokens: {rust_toks:?}");
        assert_eq!(
            rust_toks, py_toks,
            "End-to-end Rust vs PyTorch greedy token sequence diverged!"
        );
    }

    /// Character Error Rate (Levenshtein edit distance / max(1, ref.chars().count())).
    fn char_error_rate(hyp: &str, reference: &str) -> (usize, usize) {
        let a: Vec<char> = reference.chars().collect();
        let b: Vec<char> = hyp.chars().collect();
        let (n, m) = (a.len(), b.len());
        if n == 0 {
            return (m, 1);
        }
        let mut prev: Vec<usize> = (0..=m).collect();
        let mut curr = vec![0usize; m + 1];
        for i in 1..=n {
            curr[0] = i;
            let ca = a[i - 1];
            for j in 1..=m {
                let cost = usize::from(ca != b[j - 1]);
                curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        (prev[m], n)
    }

    /// Full free-running CPU OCR qualification on 10 strictly held-out validation pages using
    /// the final Step 12,000 244.31 MB unified pack (Runner + 11-scan LastKV + Direct W8G64 Head
    /// + embedded zero-copy W4G32 4-step EAGLE-3 DraftHead)!
    #[test]
    #[ignore = "runs free-running CPU OCR qualification on /tmp/val_heldout_10.json"]
    fn unified_v2_real_ocr_cpu_qual() {
        let pack_path = Path::new("/mnt/e/falcon-ocr-qat/unified-v2/best_unified_pack.safetensors");
        let val_path = Path::new("/mnt/e/falcon-ocr-qat/cache/val_heldout_10.json");
        assert!(pack_path.exists(), "missing {}", pack_path.display());
        assert!(val_path.exists(), "missing {}", val_path.display());

        let pages: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(val_path).unwrap()).unwrap();
        let tok = crate::tokenizer::OcrTokenizer::load(Path::new("artifacts/model")).unwrap();
        let (model, extras) = Model::load_unified_pack(pack_path).unwrap();
        let mut cfg = crate::config::RunnerConfig::default();
        cfg.drafter = crate::config::Drafter::Both;
        cfg.draft_head = Some(pack_path.to_path_buf());
        cfg.draft_confidence = 0.45;
        cfg.decode_threads = crate::config::DecodeThreads::Fixed(8);
        cfg.speculation = Some(crate::config::Speculation {
            max_draft: 4,
            min_match: 2,
        });
        let runner = crate::Runner::new_with_draft_head(
            Arc::new(model),
            Path::new("artifacts/model"),
            cfg,
            extras.shared_draft_head(),
        )
        .unwrap();

        let opts = crate::config::GenerationOptions {
            max_dimension: 1280,
            max_new_tokens: 4096,
            crop_margins: Some(16),
            prune_patches: Some(crate::preprocess::BlankPatchPrune::Safe),
            ..Default::default()
        };

        let opts_1536 = crate::config::GenerationOptions {
            max_dimension: 1536,
            max_new_tokens: 4096,
            ..Default::default()
        };

        let mut tot_edits = 0usize;
        let mut tot_chars = 0usize;
        let mut tot_edits_1536 = 0usize;
        let mut tot_toks = 0usize;
        let mut tot_ms = 0.0_f64;
        let mut tot_decode_ms = 0.0_f64;
        let mut tot_prefill_ms = 0.0_f64;
        let mut loops = 0usize;
        let mut loops_1536 = 0usize;

        println!("=== FREE-RUNNING CPU OCR QUALIFICATION: unified-v2 (244.31 MB, EAGLE-3 W4G32, 11-scan LastKV) ===");
        for (idx, p) in pages.iter().enumerate() {
            let id = p["id"].as_str().unwrap();
            let img = p["image"].as_str().unwrap();
            let gt_ids: Vec<u32> = p["gt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let gt = tok.decode(&gt_ids).unwrap();
            let res = runner.recognize_file(img, &opts).unwrap();
            let (ed, n_ch) = char_error_rate(res.text.trim(), gt.trim());
            let cer = 100.0 * ed as f64 / n_ch as f64;
            if res.finish_reason == crate::runner::FinishReason::Repetition {
                loops += 1;
            }
            tot_edits += ed;
            tot_chars += n_ch;
            tot_toks += res.output_tokens;
            tot_ms += res.timings.total_ms;
            tot_decode_ms += res.timings.decode_ms;
            tot_prefill_ms += res.timings.prefill_ms;
            let tps = if res.timings.decode_ms > 0.0 {
                res.output_tokens as f64 * 1000.0 / res.timings.decode_ms
            } else {
                0.0
            };
            let res15 = runner.recognize_file(img, &opts_1536).unwrap();
            let (ed15, _) = char_error_rate(res15.text.trim(), gt.trim());
            let cer15 = 100.0 * ed15 as f64 / n_ch as f64;
            if res15.finish_reason == crate::runner::FinishReason::Repetition {
                loops_1536 += 1;
            }
            tot_edits_1536 += ed15;
            println!(
                "  [{:2}/{}] id={:18} | 1280s CER={:5.2}% ({:?}) | 1536 CER={:5.2}% ({:?}) | toks={:4} | dec={:5.1} tok/s | 1280_tot={:5.0}ms",
                idx + 1,
                pages.len(),
                &id[..id.len().min(18)],
                cer,
                res.finish_reason,
                cer15,
                res15.finish_reason,
                res.output_tokens,
                tps,
                res.timings.total_ms,
            );
            if cer15 > 10.0 {
                let g_snip: String = gt.trim().chars().take(120).collect();
                let h_snip: String = res15.text.trim().chars().take(120).collect();
                println!("      GT : {:?}", g_snip);
                println!("      HYP: {:?}", h_snip);
            }
        }
        let overall_cer = 100.0 * tot_edits as f64 / tot_chars.max(1) as f64;
        let overall_cer_1536 = 100.0 * tot_edits_1536 as f64 / tot_chars.max(1) as f64;
        let avg_tps = tot_toks as f64 * 1000.0 / tot_decode_ms.max(1.0);
        let pph = pages.len() as f64 * 3_600_000.0 / tot_ms.max(1.0);
        println!("=== SUMMARY ({} held-out pages) ===", pages.len());
        println!(
            "  1280+crop+safe Weighted CER: {overall_cer:.2}% (loops={loops}/{}) | 1536 Dense Weighted CER: {overall_cer_1536:.2}% (loops={loops_1536}/{})",
            pages.len(),
            pages.len()
        );
        println!(
            "  Avg Prefill (1280s): {:.0} ms | Avg Decode: {avg_tps:.1} tok/s | Throughput (1280s): {pph:.0} pages/hour!",
            tot_prefill_ms / pages.len() as f64
        );
    }

    /// Head-to-head apples-to-apples CPU benchmark comparing shipped modes
    /// (`near-exact` 906 MB, `fast` 737 MB, `w4` 337 MB) vs `unified-v2` (244 MB)
    /// on the exact same 10 held-out pages at default `1536` resolution (8T AVX-512).
    #[test]
    #[ignore = "apples-to-apples CPU benchmark: shipped modes vs unified-v2 on val_heldout_10.json"]
    fn unified_v2_vs_shipped_bench() {
        let val_path = Path::new("/mnt/e/falcon-ocr-qat/cache/val_heldout_10.json");
        let pack_v2 = Path::new("/mnt/e/falcon-ocr-qat/unified-v2/best_unified_pack.safetensors");
        let packed_dir = Path::new("artifacts/packed");
        let model_dir = Path::new("artifacts/model");
        assert!(val_path.exists(), "missing {}", val_path.display());
        assert!(pack_v2.exists(), "missing {}", pack_v2.display());

        let pages: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(val_path).unwrap()).unwrap();
        let tok = crate::tokenizer::OcrTokenizer::load(model_dir).unwrap();
        let gts: Vec<String> = pages
            .iter()
            .map(|p| {
                let ids: Vec<u32> = p["gt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                tok.decode(&ids).unwrap()
            })
            .collect();

        let opts_1536 = crate::config::GenerationOptions {
            max_dimension: 1536,
            max_new_tokens: 4096,
            ..Default::default()
        };

        let run_arm = |label: &str, runner: &crate::Runner| {
            let mut tot_edits = 0usize;
            let mut tot_chars = 0usize;
            let mut tot_toks = 0usize;
            let mut tot_ms = 0.0_f64;
            let mut tot_prefill = 0.0_f64;
            let mut tot_decode = 0.0_f64;
            let mut loops = 0usize;
            let mut cers = Vec::with_capacity(pages.len());
            for (p, gt) in pages.iter().zip(&gts) {
                let img = p["image"].as_str().unwrap();
                let res = runner.recognize_file(img, &opts_1536).unwrap();
                let (ed, n_ch) = char_error_rate(res.text.trim(), gt.trim());
                let cer = 100.0 * ed as f64 / n_ch as f64;
                cers.push(cer);
                if res.finish_reason == crate::runner::FinishReason::Repetition {
                    loops += 1;
                }
                tot_edits += ed;
                tot_chars += n_ch;
                tot_toks += res.output_tokens;
                tot_ms += res.timings.total_ms;
                tot_prefill += res.timings.prefill_ms;
                tot_decode += res.timings.decode_ms;
            }
            let mut sorted = cers.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let median = 0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]);
            let w_cer = 100.0 * tot_edits as f64 / tot_chars.max(1) as f64;
            let dec_tps = tot_toks as f64 * 1000.0 / tot_decode.max(1.0);
            let pph = pages.len() as f64 * 3_600_000.0 / tot_ms.max(1.0);
            println!(
                "  {label:24} | wCER={w_cer:5.2}% med={median:5.2}% loops={loops}/10 | pre={:5.0}ms dec={dec_tps:5.1} tok/s tot={:5.2}s | {pph:4.0} pg/hr",
                tot_prefill / pages.len() as f64,
                tot_ms / 1000.0,
            );
            println!(
                "      per-page CER: {:?}",
                cers.iter().map(|c| format!("{c:.2}%")).collect::<Vec<_>>()
            );
        };

        println!("=== HEAD-TO-HEAD CPU BENCHMARK (10 held-out pages, default 1536 dense, 8T AVX-512) ===");

        // 1. unified-v2 (244.31 MB)
        {
            let (model, extras) = Model::load_unified_pack(pack_v2).unwrap();
            let mut cfg = crate::config::RunnerConfig::default();
            cfg.drafter = crate::config::Drafter::Both;
            cfg.draft_head = Some(pack_v2.to_path_buf());
            cfg.draft_confidence = 0.45;
            cfg.decode_threads = crate::config::DecodeThreads::Fixed(8);
            cfg.speculation = Some(crate::config::Speculation {
                max_draft: 4,
                min_match: 2,
            });
            let runner =
                crate::Runner::new_with_draft_head(Arc::new(model), model_dir, cfg, extras.shared_draft_head())
                    .unwrap();
            run_arm("unified-v2 (244 MB)", &runner);
        }

        // 2. Shipped w4 (V5.2, 323 MB + 14.8 MB W4 draft = 337 MB)
        {
            let model = Arc::new(
                Model::load_packed(packed_dir.join("falcon-ocr-v1.5-int4-qat-g32.safetensors"), false).unwrap(),
            );
            let mut cfg = crate::config::RunnerConfig::default();
            cfg.drafter = crate::config::Drafter::Both;
            cfg.draft_head = Some(packed_dir.join("falcon-ocr-v1.5-draft-head-w4.safetensors"));
            cfg.draft_confidence = 0.45;
            cfg.decode_threads = crate::config::DecodeThreads::Fixed(8);
            cfg.speculation = Some(crate::config::Speculation {
                max_draft: 4,
                min_match: 2,
            });
            let runner = crate::Runner::new(model, model_dir, cfg).unwrap();
            run_arm("shipped w4 (337 MB)", &runner);
        }

        // 3. Shipped fast (8-bit, 638 MB + 94 MB draft = 732 MB)
        {
            let model =
                Arc::new(Model::load_packed(packed_dir.join("falcon-ocr-v1.5-fast.safetensors"), false).unwrap());
            let mut cfg = crate::config::RunnerConfig::default();
            cfg.drafter = crate::config::Drafter::Both;
            cfg.draft_head = Some(packed_dir.join("falcon-ocr-v1.5-draft-head.safetensors"));
            cfg.draft_confidence = 0.45;
            cfg.decode_threads = crate::config::DecodeThreads::Fixed(8);
            cfg.speculation = Some(crate::config::Speculation {
                max_draft: 4,
                min_match: 2,
            });
            let runner = crate::Runner::new(model, model_dir, cfg).unwrap();
            run_arm("shipped fast (732 MB)", &runner);
        }

        // 4. Shipped near-exact (16-bit default, 806 MB + 94 MB draft = 900 MB)
        {
            let model =
                Arc::new(Model::load_packed(packed_dir.join("falcon-ocr-v1.5-near-exact.safetensors"), false).unwrap());
            let mut cfg = crate::config::RunnerConfig::default();
            cfg.drafter = crate::config::Drafter::Both;
            cfg.draft_head = Some(packed_dir.join("falcon-ocr-v1.5-draft-head.safetensors"));
            cfg.draft_confidence = 0.45;
            cfg.decode_threads = crate::config::DecodeThreads::Fixed(8);
            cfg.speculation = Some(crate::config::Speculation {
                max_draft: 4,
                min_match: 2,
            });
            let runner = crate::Runner::new(model, model_dir, cfg).unwrap();
            run_arm("shipped near-ex (900 MB)", &runner);
        }
    }

    /// Benchmark Step-0 ALL-W8 Unified V3 candidate packs (~300 MB) on exact 10 held-out pages!
    #[test]
    #[ignore = "benchmarks Step-0 V3 candidate packs on CPU"]
    fn unified_v3_candidates_cpu_bench() {
        let val_path = Path::new("/mnt/e/falcon-ocr-qat/cache/val_heldout_10.json");
        let model_dir = Path::new("artifacts/model");
        let pages: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(val_path).unwrap()).unwrap();
        let tok = crate::tokenizer::OcrTokenizer::load(model_dir).unwrap();
        let gts: Vec<String> = pages
            .iter()
            .map(|p| {
                let ids: Vec<u32> = p["gt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                tok.decode(&ids).unwrap()
            })
            .collect();
        let opts_1536 = crate::config::GenerationOptions {
            max_dimension: 1536,
            max_new_tokens: 4096,
            ..Default::default()
        };
        let arms = [
            (
                "v3-s0 W8+Q8KV (noLKV)",
                "/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q8kv_nolastkv.safetensors",
            ),
            (
                "v3-s0 W8+Q8KV+11LKV",
                "/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q8kv_lastkv11.safetensors",
            ),
            (
                "v3-s0 W8+Q4RKV+11LKV",
                "/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q4rotkv_lastkv11.safetensors",
            ),
        ];
        println!("=== STEP-0 V3 ALL-W8 CANDIDATES (~300 MB, ZERO TRAINING, 1536 dense, 8T AVX-512) ===");
        for (label, path_str) in arms {
            let p = Path::new(path_str);
            let mb = std::fs::metadata(p).unwrap().len() as f64 / 1e6;
            let (model, extras) = Model::load_unified_pack(p).unwrap();
            let mut cfg = crate::config::RunnerConfig::default();
            cfg.drafter = crate::config::Drafter::Both;
            cfg.draft_head = Some(p.to_path_buf());
            cfg.draft_confidence = 0.45;
            cfg.decode_threads = crate::config::DecodeThreads::Fixed(8);
            cfg.speculation = Some(crate::config::Speculation {
                max_draft: 4,
                min_match: 2,
            });
            let runner =
                crate::Runner::new_with_draft_head(Arc::new(model), model_dir, cfg, extras.shared_draft_head())
                    .unwrap();
            let mut tot_edits = 0usize;
            let mut tot_chars = 0usize;
            let mut tot_toks = 0usize;
            let mut tot_ms = 0.0_f64;
            let mut tot_pre = 0.0_f64;
            let mut tot_dec = 0.0_f64;
            let mut loops = 0usize;
            let mut cers = Vec::with_capacity(pages.len());
            for (pg, gt) in pages.iter().zip(&gts) {
                let res = runner
                    .recognize_file(pg["image"].as_str().unwrap(), &opts_1536)
                    .unwrap();
                let (ed, n_ch) = char_error_rate(res.text.trim(), gt.trim());
                cers.push(100.0 * ed as f64 / n_ch as f64);
                if res.finish_reason == crate::runner::FinishReason::Repetition {
                    loops += 1;
                }
                tot_edits += ed;
                tot_chars += n_ch;
                tot_toks += res.output_tokens;
                tot_ms += res.timings.total_ms;
                tot_pre += res.timings.prefill_ms;
                tot_dec += res.timings.decode_ms;
            }
            let mut sorted = cers.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let med = 0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]);
            let wcer = 100.0 * tot_edits as f64 / tot_chars.max(1) as f64;
            let tps = tot_toks as f64 * 1000.0 / tot_dec.max(1.0);
            let pph = pages.len() as f64 * 3_600_000.0 / tot_ms.max(1.0);
            println!(
                "  {label:22} ({mb:5.1} MB) | wCER={wcer:5.2}% med={med:5.2}% loops={loops}/10 | pre={:5.0}ms dec={tps:5.1} tok/s tot={:5.2}s | {pph:4.0} pg/hr",
                tot_pre / pages.len() as f64,
                tot_ms / 1000.0,
            );
            println!(
                "      per-page CER: {:?}",
                cers.iter().map(|c| format!("{c:.2}%")).collect::<Vec<_>>()
            );
        }
    }

    /// Quiet-host Roadmap Priority 1 benchmark:
    /// 1) 8T vs 12T decode scaling (`team::for_each_static` + 32-task `lastkv.rs` chunking)
    /// 2) `v3_lastkv_polish200.safetensors` free-running CPU wCER vs Step-0 `2.62%`
    /// 3) Speculative Escalation (`SeedDraftGuard` across `pool.install`): 100% bit-exactness + speedup!
    #[test]
    #[ignore = "benchmarks Priority 1 (8T vs 12T + LastKV polish + Speculative Escalation) on quiet CPU"]
    fn unified_p1_and_lastkv_cpu_bench() {
        let val_path = Path::new("/mnt/e/falcon-ocr-qat/cache/val_heldout_10.json");
        let model_dir = Path::new("artifacts/model");
        let pages: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(val_path).unwrap()).unwrap();
        let tok = crate::tokenizer::OcrTokenizer::load(model_dir).unwrap();
        let gts: Vec<String> = pages
            .iter()
            .map(|p| {
                let ids: Vec<u32> = p["gt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                tok.decode(&ids).unwrap()
            })
            .collect();
        let opts_1536 = crate::config::GenerationOptions {
            max_dimension: 1536,
            max_new_tokens: 4096,
            ..Default::default()
        };
        let arms = [
            (
                "s0 noLKV 8T",
                "/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q8kv_nolastkv.safetensors",
                8usize,
            ),
            (
                "s0 noLKV 12T",
                "/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q8kv_nolastkv.safetensors",
                12usize,
            ),
            (
                "s0 11LKV 8T",
                "/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q8kv_lastkv11.safetensors",
                8usize,
            ),
            (
                "s0 11LKV 12T",
                "/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q8kv_lastkv11.safetensors",
                12usize,
            ),
            (
                "polish200 11LKV 12T",
                "/mnt/e/falcon-ocr-qat/cache/v3_lastkv_polish200.safetensors",
                12usize,
            ),
        ];
        println!("=== ROADMAP PRIORITY 1 CPU BENCH (10 held-out pages, 1536 dense, --release) ===");
        let mut s0_nolkv_tokens: Vec<Vec<u32>> = Vec::new();
        let mut s0_lkv_tokens: Vec<Vec<u32>> = Vec::new();
        for (label, path_str, dec_threads) in arms {
            let p = Path::new(path_str);
            if !p.exists() {
                println!("  [SKIP] missing {path_str}");
                continue;
            }
            let mb = std::fs::metadata(p).unwrap().len() as f64 / 1e6;
            let (model, extras) = Model::load_unified_pack(p).unwrap();
            let mut cfg = crate::config::RunnerConfig::default();
            cfg.drafter = crate::config::Drafter::Both;
            cfg.draft_head = Some(p.to_path_buf());
            cfg.draft_confidence = 0.45;
            cfg.decode_threads = crate::config::DecodeThreads::Fixed(dec_threads);
            cfg.speculation = Some(crate::config::Speculation {
                max_draft: 4,
                min_match: 2,
            });
            let runner =
                crate::Runner::new_with_draft_head(Arc::new(model), model_dir, cfg, extras.shared_draft_head())
                    .unwrap();
            // 1 warmup page to settle thread pool + page faults
            let _ = runner
                .recognize_file(pages[0]["image"].as_str().unwrap(), &opts_1536)
                .unwrap();

            let mut tot_edits = 0usize;
            let mut tot_chars = 0usize;
            let mut tot_toks = 0usize;
            let mut tot_ms = 0.0_f64;
            let mut tot_pre = 0.0_f64;
            let mut tot_dec = 0.0_f64;
            let mut loops = 0usize;
            let mut cers = Vec::with_capacity(pages.len());
            let mut all_toks = Vec::with_capacity(pages.len());
            for (pg, gt) in pages.iter().zip(&gts) {
                let res = runner
                    .recognize_file(pg["image"].as_str().unwrap(), &opts_1536)
                    .unwrap();
                let (ed, n_ch) = char_error_rate(res.text.trim(), gt.trim());
                cers.push(100.0 * ed as f64 / n_ch as f64);
                if res.finish_reason == crate::runner::FinishReason::Repetition {
                    loops += 1;
                }
                tot_edits += ed;
                tot_chars += n_ch;
                tot_toks += res.output_tokens;
                tot_ms += res.timings.total_ms;
                tot_pre += res.timings.prefill_ms;
                tot_dec += res.timings.decode_ms;
                all_toks.push(res.token_ids);
            }
            if label == "s0 noLKV 12T" {
                s0_nolkv_tokens = all_toks;
            } else if label == "s0 11LKV 12T" {
                s0_lkv_tokens = all_toks;
            }
            let mut sorted = cers.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let med = 0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]);
            let wcer = 100.0 * tot_edits as f64 / tot_chars.max(1) as f64;
            let tps = tot_toks as f64 * 1000.0 / tot_dec.max(1.0);
            let pph = pages.len() as f64 * 3_600_000.0 / tot_ms.max(1.0);
            println!(
                "  {label:20} ({mb:5.1} MB) | wCER={wcer:5.2}% med={med:5.2}% loops={loops}/10 | pre={:5.0}ms dec={tps:5.1} tok/s tot={:5.2}s | {pph:4.0} pg/hr",
                tot_pre / pages.len() as f64,
                tot_ms / 1000.0,
            );
        }

        // Priority 1.3 verification: Speculative Escalation (seed s0 noLKV 12T with s0 11LKV tokens!)
        if !s0_nolkv_tokens.is_empty() && !s0_lkv_tokens.is_empty() {
            let p = Path::new("/mnt/e/falcon-ocr-qat/cache/v3_s0_w8_q8kv_nolastkv.safetensors");
            let (model, extras) = Model::load_unified_pack(p).unwrap();
            let mut cfg = crate::config::RunnerConfig::default();
            cfg.drafter = crate::config::Drafter::Both;
            cfg.draft_head = Some(p.to_path_buf());
            cfg.draft_confidence = 0.45;
            cfg.decode_threads = crate::config::DecodeThreads::Fixed(12);
            cfg.speculation = Some(crate::config::Speculation {
                max_draft: 4,
                min_match: 2,
            });
            let runner =
                crate::Runner::new_with_draft_head(Arc::new(model), model_dir, cfg, extras.shared_draft_head())
                    .unwrap();
            let mut tot_toks = 0usize;
            let mut tot_dec = 0.0_f64;
            let mut tot_ms = 0.0_f64;
            for (i, pg) in pages.iter().enumerate() {
                let prior = crate::runner::PriorTranscript {
                    token_ids: &s0_lkv_tokens[i],
                    trim_repetition: false,
                };
                let res = runner
                    .recognize_file_with_prior(pg["image"].as_str().unwrap(), &opts_1536, Some(prior))
                    .unwrap();
                assert_eq!(
                    res.token_ids, s0_nolkv_tokens[i],
                    "Speculative Escalation MUST be 100% bit-exact on page {i}!"
                );
                tot_toks += res.output_tokens;
                tot_dec += res.timings.decode_ms;
                tot_ms += res.timings.total_ms;
            }
            let tps = tot_toks as f64 * 1000.0 / tot_dec.max(1.0);
            let pph = pages.len() as f64 * 3_600_000.0 / tot_ms.max(1.0);
            println!(
                "  [P1.3 SpecEsc 12T]   10/10 BIT-EXACT! | dec={tps:5.1} tok/s | tot={:5.2}s | {pph:4.0} pg/hr",
                tot_ms / 1000.0,
            );
        }
    }

    /// Reusable single-pack CPU benchmark (10 held-out pages, `1536` dense) controlled by
    /// `UNIFIED_PACK_BENCH` and optional `UNIFIED_DEC_THREADS` (default 12).
    #[test]
    #[ignore = "benchmarks pack in UNIFIED_PACK_BENCH on CPU"]
    fn unified_bench_one_pack() {
        let pack_str = std::env::var("UNIFIED_PACK_BENCH").expect("set UNIFIED_PACK_BENCH=/path/to/pack.safetensors");
        let dec_threads: usize = std::env::var("UNIFIED_DEC_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let val_path = Path::new("/mnt/e/falcon-ocr-qat/cache/val_heldout_10.json");
        let model_dir = Path::new("artifacts/model");
        let pages: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(val_path).unwrap()).unwrap();
        let tok = crate::tokenizer::OcrTokenizer::load(model_dir).unwrap();
        let gts: Vec<String> = pages
            .iter()
            .map(|p| {
                let ids: Vec<u32> = p["gt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                tok.decode(&ids).unwrap()
            })
            .collect();
        let opts_1536 = crate::config::GenerationOptions {
            max_dimension: 1536,
            max_new_tokens: 4096,
            ..Default::default()
        };
        let p = Path::new(&pack_str);
        let mb = std::fs::metadata(p).unwrap().len() as f64 / 1e6;
        let (model, extras) = Model::load_unified_pack(p).unwrap();
        let mut cfg = crate::config::RunnerConfig::default();
        cfg.drafter = crate::config::Drafter::Both;
        cfg.draft_head = Some(p.to_path_buf());
        cfg.draft_confidence = 0.45;
        cfg.decode_threads = crate::config::DecodeThreads::Fixed(dec_threads);
        cfg.speculation = Some(crate::config::Speculation {
            max_draft: 4,
            min_match: 2,
        });
        if std::env::var("UNIFIED_PREFILL_I8").is_ok_and(|v| v == "1") {
            cfg.tuning.prefill_projections = crate::config::PrefillProjections::I8;
        }
        let runner =
            crate::Runner::new_with_draft_head(Arc::new(model), model_dir, cfg, extras.shared_draft_head()).unwrap();
        let _ = runner
            .recognize_file(pages[0]["image"].as_str().unwrap(), &opts_1536)
            .unwrap();
        let mut tot_edits = 0usize;
        let mut tot_chars = 0usize;
        let mut tot_toks = 0usize;
        let mut tot_ms = 0.0_f64;
        let mut tot_pre = 0.0_f64;
        let mut tot_dec = 0.0_f64;
        let mut loops = 0usize;
        let mut cers = Vec::with_capacity(pages.len());
        for (pg, gt) in pages.iter().zip(&gts) {
            let res = runner
                .recognize_file(pg["image"].as_str().unwrap(), &opts_1536)
                .unwrap();
            let (ed, n_ch) = char_error_rate(res.text.trim(), gt.trim());
            cers.push(100.0 * ed as f64 / n_ch as f64);
            if res.finish_reason == crate::runner::FinishReason::Repetition {
                loops += 1;
            }
            tot_edits += ed;
            tot_chars += n_ch;
            tot_toks += res.output_tokens;
            tot_ms += res.timings.total_ms;
            tot_pre += res.timings.prefill_ms;
            tot_dec += res.timings.decode_ms;
        }
        let mut sorted = cers.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = 0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]);
        let wcer = 100.0 * tot_edits as f64 / tot_chars.max(1) as f64;
        let tps = tot_toks as f64 * 1000.0 / tot_dec.max(1.0);
        let pph = pages.len() as f64 * 3_600_000.0 / tot_ms.max(1.0);
        println!(
            "  [{pack_str}] ({mb:5.1} MB, {dec_threads}T) | wCER={wcer:5.2}% med={med:5.2}% loops={loops}/10 | pre={:5.0}ms dec={tps:5.1} tok/s tot={:5.2}s | {pph:4.0} pg/hr",
            tot_pre / pages.len() as f64,
            tot_ms / 1000.0,
        );
        println!(
            "      per-page CER: {:?}",
            cers.iter().map(|c| format!("{c:.2}%")).collect::<Vec<_>>()
        );
    }

    #[test]
    fn unified_select_halo_exact_bounds_and_fallback() {
        // 5x5 grid with one ink patch at (2, 2) -> 3x3 halo around (2, 2) = 9 patches (if min_keep=4)
        let mut scores = vec![-5.0f32; 25];
        scores[2 * 5 + 2] = 2.0; // sigmoid(2.0) = 0.88 > 0.50
        let kept = UnifiedPatchRanker::select_halo(&scores, 5, 5, 0.50, 4);
        assert_eq!(kept, vec![6, 7, 8, 11, 12, 13, 16, 17, 18]);

        // Corner ink at (0, 0) -> 2x2 halo = [0, 1, 5, 6]
        let mut corner = vec![-5.0f32; 25];
        corner[0] = 3.0;
        assert_eq!(
            UnifiedPatchRanker::select_halo(&corner, 5, 5, 0.50, 4),
            vec![0, 1, 5, 6]
        );

        // theta <= 0.0 -> 100% dense (all 25 patches)
        assert_eq!(UnifiedPatchRanker::select_halo(&scores, 5, 5, 0.0, 4).len(), 25);

        // Too sparse (< min_keep) -> topk_spatial_order fallback
        let all_low = vec![-10.0f32; 25];
        let mut fb_scores = all_low;
        fb_scores[24] = -1.0;
        fb_scores[3] = -2.0;
        fb_scores[12] = -3.0;
        fb_scores[0] = -4.0;
        assert_eq!(
            UnifiedPatchRanker::select_halo(&fb_scores, 5, 5, 0.50, 4),
            vec![0, 3, 12, 24]
        );
    }

    /// Benchmark a unified pack (`UNIFIED_PACK_BENCH`, default `unified-v4`) in BOTH `1536` dense AND
    /// learned `(cap, theta)` variable-drop routed modes (`tau=0.03` & `tau=0.08`)!
    #[test]
    #[ignore = "benchmarks unified pack in dense + routed modes on CPU"]
    fn unified_v3_routed_cpu_bench() {
        let pack_str = std::env::var("UNIFIED_PACK_BENCH")
            .unwrap_or_else(|_| "/mnt/e/falcon-ocr-qat/unified-v4/best_unified_pack.safetensors".to_string());
        let dec_threads: usize = std::env::var("UNIFIED_DEC_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let pack_path = Path::new(&pack_str);
        let val_path = Path::new("/mnt/e/falcon-ocr-qat/cache/val_heldout_10.json");
        let model_dir = Path::new("artifacts/model");
        assert!(pack_path.exists(), "missing {}", pack_path.display());

        let mb = std::fs::metadata(pack_path).unwrap().len() as f64 / 1e6;
        let pages: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(val_path).unwrap()).unwrap();
        let tok = crate::tokenizer::OcrTokenizer::load(model_dir).unwrap();
        let gts: Vec<String> = pages
            .iter()
            .map(|p| {
                let ids: Vec<u32> = p["gt_ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                tok.decode(&ids).unwrap()
            })
            .collect();

        let (model, extras) = Model::load_unified_pack(pack_path).unwrap();
        let mut cfg = crate::config::RunnerConfig::default();
        cfg.drafter = crate::config::Drafter::Both;
        cfg.draft_head = Some(pack_path.to_path_buf());
        cfg.draft_confidence = 0.45;
        cfg.decode_threads = crate::config::DecodeThreads::Fixed(dec_threads);
        cfg.speculation = Some(crate::config::Speculation {
            max_draft: 4,
            min_match: 2,
        });
        if std::env::var("UNIFIED_PREFILL_I8").is_ok_and(|v| v == "1") {
            cfg.tuning.prefill_projections = crate::config::PrefillProjections::I8;
        }
        let runner =
            crate::Runner::new_with_draft_head(Arc::new(model), model_dir, cfg, extras.shared_draft_head()).unwrap();
        let opts = crate::config::GenerationOptions {
            max_dimension: 1536,
            max_new_tokens: 4096,
            ..Default::default()
        };
        // 1 warmup page to settle thread pool + OS page cache
        let _ = runner
            .recognize_file(pages[0]["image"].as_str().unwrap(), &opts)
            .unwrap();

        println!(
            "=== UNIFIED ROUTED ({pack_str}, {mb:.1} MB, {:?}, {dec_threads}T, i8={}) ===",
            extras.res_router.drop_mode(),
            std::env::var("UNIFIED_PREFILL_I8").unwrap_or_else(|_| "0".into()),
        );
        for (label, tau_opt) in [
            ("1536 dense", None),
            ("routed (tau=0.03)", Some(0.03f32)),
            ("routed (tau=0.08)", Some(0.08f32)),
        ] {
            let mut tot_edits = 0usize;
            let mut tot_chars = 0usize;
            let mut tot_toks = 0usize;
            let mut tot_ms = 0.0_f64;
            let mut tot_pre = 0.0_f64;
            let mut tot_dec = 0.0_f64;
            let mut loops = 0usize;
            let mut cers = Vec::with_capacity(pages.len());
            let mut routes = Vec::with_capacity(pages.len());
            for (pg, gt) in pages.iter().zip(&gts) {
                let img = pg["image"].as_str().unwrap();
                let (res, cap, param) = if let Some(tau) = tau_opt {
                    runner.recognize_file_unified(img, &extras, tau, None, &opts).unwrap()
                } else {
                    (runner.recognize_file(img, &opts).unwrap(), 1536, 0.0)
                };
                let (ed, n_ch) = char_error_rate(res.text.trim(), gt.trim());
                cers.push(100.0 * ed as f64 / n_ch as f64);
                routes.push(format!(
                    "{cap}@t{:02.0}(-{}p)",
                    param * 100.0,
                    res.pruned_patches.unwrap_or(0)
                ));
                if res.finish_reason == crate::runner::FinishReason::Repetition {
                    loops += 1;
                }
                tot_edits += ed;
                tot_chars += n_ch;
                tot_toks += res.output_tokens;
                tot_ms += res.timings.total_ms;
                tot_pre += res.timings.prefill_ms;
                tot_dec += res.timings.decode_ms;
            }
            let mut sorted = cers.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let med = 0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]);
            let wcer = 100.0 * tot_edits as f64 / tot_chars.max(1) as f64;
            let tps = tot_toks as f64 * 1000.0 / tot_dec.max(1.0);
            let pph = pages.len() as f64 * 3_600_000.0 / tot_ms.max(1.0);
            println!(
                "  {label:22} | wCER={wcer:5.2}% med={med:5.2}% loops={loops}/10 | pre={:5.0}ms dec={tps:5.1} tok/s tot={:5.2}s | {pph:4.0} pg/hr",
                tot_pre / pages.len() as f64,
                tot_ms / 1000.0,
            );
            println!(
                "      CER   : {:?}",
                cers.iter().map(|c| format!("{c:.2}%")).collect::<Vec<_>>()
            );
            if tau_opt.is_some() {
                println!("      routes: {:?}", routes);
            }
        }
    }

    /// Reusable apples-to-apples multi-suite CPU batch benchmark (`batch=4` +
    /// overlapped `Pipeline`, `document_drafts=true`, `DecodeThreads::Auto`,
    /// `EAGLE-3 + n-gram`) writing exact `book::record_line` `.jsonl` + sibling
    /// `.json` (`wall_s`) so `score_suite.py` / `score_all_v52.py` score every
    /// mode identically against legacy heuristic `v5.2` / `fast` / `near-exact`.
    ///
    /// Env vars:
    /// - `UNIFIED_PACK_BENCH`: path to unified `.safetensors` pack
    /// - `UNIFIED_LIST`: path to suite page list (`english_gate_118.txt`, etc.)
    /// - `UNIFIED_OUT`: output `.jsonl` path (sibling `.json` auto-written)
    /// - `UNIFIED_MODE`: `routed` (learned ResRouterMLP+PatchRanker) | `dense` (1536 dense) | `heuristic` (legacy AdaptivePipeline)
    /// - `UNIFIED_TAU`: router regret threshold (default `0.03`)
    /// - `UNIFIED_MIN_CAP`: minimum resolution cap for `routed` (default `1280`)
    /// - `UNIFIED_BATCH`: batch size (default `4`)
    /// - `UNIFIED_PREFILL_I8`: `1` (default) for `PrefillProjections::I8`, `0` for `I16`
    #[test]
    #[ignore = "apples-to-apples multi-suite CPU batch benchmark emitting score_suite.py JSONL"]
    fn unified_full_suite_bench() {
        use std::io::Write;
        use std::ops::ControlFlow;
        use std::path::PathBuf;

        let pack_str = std::env::var("UNIFIED_PACK_BENCH")
            .unwrap_or_else(|_| "/mnt/e/falcon-ocr-qat/unified-v5/last_unified_pack.safetensors".to_string());
        let list_str = std::env::var("UNIFIED_LIST").expect("set UNIFIED_LIST to a suite file");
        let out_str = std::env::var("UNIFIED_OUT").expect("set UNIFIED_OUT to an output .jsonl path");
        let mode = std::env::var("UNIFIED_MODE").unwrap_or_else(|_| "routed".to_string());
        let tau: f32 = std::env::var("UNIFIED_TAU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.03);
        let min_cap: u32 = std::env::var("UNIFIED_MIN_CAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1280);
        let batch_size: usize = std::env::var("UNIFIED_BATCH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let prefill_i8 = std::env::var("UNIFIED_PREFILL_I8").map_or(true, |v| v != "0");

        let resolve_path = |raw: &str| -> PathBuf {
            let s = raw.trim().replace("\\\\", "\\");
            let bytes = s.as_bytes();
            if cfg!(unix) && bytes.len() >= 3 && bytes[1] == b':' && (bytes[2] == b'\\' || bytes[2] == b'/') {
                let drive = (bytes[0] as char).to_ascii_lowercase();
                let rest = s[3..].replace('\\', "/");
                PathBuf::from(format!("/mnt/{drive}/{rest}"))
            } else {
                PathBuf::from(s.replace('\\', "/"))
            }
        };

        let list_path = resolve_path(&list_str);
        let raw_lines: Vec<String> = std::fs::read_to_string(&list_path)
            .unwrap_or_else(|e| panic!("read list {}: {e}", list_path.display()))
            .trim_start_matches('\u{feff}')
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_string)
            .collect();
        let paths: Vec<PathBuf> = raw_lines.iter().map(|l| resolve_path(l)).collect();
        assert!(!paths.is_empty(), "empty suite list {}", list_path.display());

        let pack_path = resolve_path(&pack_str);
        let out_path = resolve_path(&out_str);
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let model_dir = Path::new("artifacts/model");
        let (model, extras) = Model::load_unified_pack(&pack_path).unwrap();
        let shared_draft = extras.shared_draft_head();
        let extras = Arc::new(extras);

        let mut cfg = crate::config::RunnerConfig::default();
        cfg.batch_size = batch_size;
        cfg.document_drafts = true;
        cfg.drafter = crate::config::Drafter::Both;
        cfg.draft_head = Some(pack_path.clone());
        cfg.draft_confidence = 0.45;
        cfg.decode_threads = crate::config::DecodeThreads::Auto;
        cfg.speculation = Some(crate::config::Speculation {
            max_draft: 4,
            min_match: 2,
        });
        cfg.tuning.prefill_projections = if prefill_i8 {
            crate::config::PrefillProjections::I8
        } else {
            crate::config::PrefillProjections::I16
        };

        let mut runner = crate::Runner::new_with_draft_head(Arc::new(model), model_dir, cfg, shared_draft).unwrap();
        let base_opts = crate::config::GenerationOptions {
            max_dimension: 1536,
            max_new_tokens: 8192,
            fit_budget: true,
            ..Default::default()
        };
        let adaptive = crate::runner::AdaptivePipeline::default();
        let record_opts = match mode.as_str() {
            "routed" => {
                runner.set_unified_routing(Arc::clone(&extras), tau, min_cap);
                base_opts.clone()
            }
            "dense" => base_opts.clone(),
            "heuristic" => adaptive.apply(&base_opts),
            other => panic!("unknown UNIFIED_MODE={other} (expected routed|dense|heuristic)"),
        };

        let mut out_file = std::fs::File::create(&out_path).unwrap();
        let mut done = 0usize;
        let mut failed = 0usize;
        let mut loops = 0usize;
        let mut reruns = 0usize;
        let mut res_counts: std::collections::BTreeMap<u32, usize> = Default::default();
        let started = std::time::Instant::now();

        let mut on_page = |index: usize, outcome: Result<crate::runner::OcrResult>| {
            if let Ok(ref r) = outcome {
                done += 1;
                if r.finish_reason == crate::runner::FinishReason::Repetition {
                    loops += 1;
                }
                if let Some(ref rt) = r.route {
                    *res_counts.entry(rt.max_dimension).or_insert(0) += 1;
                    if rt.safety_net.is_some() {
                        reruns += 1;
                    }
                } else {
                    *res_counts.entry(1536).or_insert(0) += 1;
                }
            } else {
                failed += 1;
            }
            let line = crate::book::record_line(
                Path::new(&raw_lines[index]),
                index,
                outcome.as_ref(),
                Some(&record_opts),
            )
            .expect("serialize record_line");
            writeln!(out_file, "{line}").unwrap();
            out_file.flush().unwrap();
            ControlFlow::Continue(())
        };

        let pipeline = crate::runner::Pipeline::default();
        match mode.as_str() {
            "heuristic" => runner
                .recognize_files_adaptive(&paths, &base_opts, &adaptive, &mut on_page)
                .unwrap(),
            _ => runner
                .recognize_files_pipelined(&paths, &base_opts, &pipeline, &mut on_page)
                .unwrap(),
        }

        let wall_s = started.elapsed().as_secs_f64();
        let pph = done as f64 * 3600.0 / wall_s.max(1e-6);
        let meta_path = out_path.with_extension("json");
        let meta = serde_json::json!({
            "name": out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("run"),
            "pack": pack_str,
            "list": list_str,
            "mode": mode,
            "tau": tau,
            "min_cap": min_cap,
            "batch_size": batch_size,
            "prefill_i8": prefill_i8,
            "pages": paths.len(),
            "done": done,
            "failed": failed,
            "loops": loops,
            "reruns": reruns,
            "res_counts": res_counts,
            "wall_s": wall_s,
            "pages_per_hour": pph,
        });
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap()).unwrap();
        println!(
            "SUITE DONE [{mode}] {}: {done}/{} done ({failed} fail, {loops} loops, {reruns} safety-net) | res={res_counts:?} | wall={wall_s:.1}s ({pph:.0} pg/hr)",
            out_path.file_name().unwrap().to_string_lossy(),
            paths.len(),
        );
        assert_eq!(failed, 0, "{failed} pages failed in suite");
    }
}

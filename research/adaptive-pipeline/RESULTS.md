# Adaptive Pipeline v1 Results (`feat/adaptive-pipeline`)

Date: 2026-11-30  
Branch: `feat/adaptive-pipeline` (branched from `feat/w4-qat-sparse-eagle3`)  
Model: `falcon-ocr-v1.5-int4-qat-g32.safetensors` (`Mode::W4`) + `falcon-ocr-v1.5-draft-head-w4.safetensors` (EAGLE-3 `C1`, 14.8 MB)  
Escalation model (when `--escalate` enabled): `Mode::NearExact` (`w16-body-kv-q16`) from pinned FP32 checkpoint  
Hardware: AMD Ryzen 9 9950X (16c / 32t, AVX-512 + VNNI + BF16), idle CPU, `--batch-size 4`, `--decode-threads auto`

## Summary of Changes

1. **Unified Adaptive Pipeline API & CLI**:
   - `AdaptivePipeline` + `Runner::recognize_files_adaptive` (`src/runner/pipeline.rs`, exported from `src/lib.rs`).
   - CLI flags: `--adaptive` (enables `--max-dimension adaptive --crop-margins=24 --pipeline`) and `--max-dimension adaptive`.
2. **4-Tier `{768, 1024, 1280, 1536}` + Per-Page Pruning Router (`src/router/mod.rs`)**:
   - `RoutePolicy::Adaptive` + `router::route_adaptive` using the 26 existing router features (~11 ms on prefetch thread).
   - Crop-first margin trimming at `1536` before downscaling so wide-margin pages retain sharper text at lower patch counts.
   - Per-page blank-patch pruning: `Aggressive` on clean white-paper prose (`1024`/`1280`), `Safe` (16-px halo + stride-4 anchors) on light-background dense/math/tables, and `Dense` (`None`) on colorful landscape slides (`aspect > 1.15 && saturation > 15`) and dark/low-contrast scans (`gray_mean < 180`).
3. **Dense Safety Net & `Mode::W4` Escalation**:
   - Safety net retries routed, adaptively pruned, or cropped pages that hit `Repetition`/`Length` at uncropped, unpruned `1536` dense.
   - `--escalate` enabled for `Mode::W4` (rereading remaining repetition stops at uncropped, unpruned `1536` dense in `near-exact`).
4. **Batched Speculative Auto-Tuner Fix (`src/runner/batch/rows.rs`, `src/tune.rs`)**:
   - Records verified `total_rows` (instead of `pages.len()`) in `decode_batch_trees_next` and normalizes `ms / rows` in `Tuner::comparable` when no exact row count is shared across candidates.

## Benchmark Results

Raw JSONL artifacts are stored outside the repo in `E:\falcon-ocr-qat\adaptive-dev\` and `E:\falcon-ocr-qat\adaptive-eval-v2\`.

### 1. `dev40` (Stratified `router-dev-v1` Calibration Set — 40 pages, all 7 categories)

| Configuration | GT CER | Loops | Mean Input Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|
| `w4` Dense `1536` (`--pipeline`, `b=4`) | `38.88%` | `2` | `6,698` | `181.0 s` | `795.6 p/h` |
| `w4 --adaptive` (v1, conservative pruning) | `41.87%` | `2` | `4,095` | `134.3 s` | `1,072.2 p/h` |
| **`w4 --adaptive` (v2, shipped)** | **`38.83%`** | **`1`** | **`3,420` (`-49%`)** | **`126.6 s`** | **`1,137.4 p/h` (`+42.9%`)** |

### 2. `english-gate-118` (Held-Out — 118 pages)

| Configuration | GT CER | vs `near-exact` | Numeric Err | Loops | Slides | Formulas | Mean In Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `near-exact` (`1536`) | `13.89%` | `0.00%` | `0.00%` | `0` | `7.54%` | `19.15%` | `6,807` | — | `~348 p/h` |
| `fast` `b=4` (`1536`) | `13.91%` | `0.64%` | `0.40%` | `0` | `7.54%` | `19.11%` | `6,807` | — | `~600 p/h` |
| `w4` Dense (`1280`) | `14.89%` | `6.33%` | `7.29%` | `4` | `7.35%` | `19.16%` | `3,798` | `369.0 s` | `1,151.2 p/h` |
| `w4` Safe (`1280`) | `15.50%` | `6.32%` | `6.60%` | `4` | `14.16%` | `19.50%` | `2,906` | `329.5 s` | `1,289.2 p/h` |
| `w4` Aggr (`1280`) | `14.82%` | `6.29%` | `7.30%` | `3` | `14.93%` | `21.55%` | `2,298` | `283.3 s` | `1,499.5 p/h` |
| **`w4 --adaptive`** | `15.20%` | `6.61%` | `6.27%` | **`1`** | **`7.08%`** | **`19.54%`** | `2,968` | `350.8 s` | **`1,210.9 p/h`** |
| **`w4 --adaptive --escalate`** | **`14.33%`** | **`4.94%`** | **`4.58%`** | **`0`** | **`7.08%`** | **`19.54%`** | `2,968` | `399.4 s` | **`1,063.6 p/h`** |

Route mix: `{768: 10, 1024: 45, 1280: 38, 1536: 25}`. Prune mix: `{aggressive: 18, safe: 88, dense: 12}`. Safety-net reruns: `1`. Escalations: `1`.

### 3. `v3_stress_30` (Held-Out Stress Set — 30 hard pages)

| Configuration | GT CER | vs `near-exact` | Numeric Err | Loops | Formulas | Multi-Col | Mean In Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `near-exact` (`1536`) | `38.73%` | `0.00%` | `0.00%` | `5` | `8.99%` | `28.28%` | `6,444` | — | — |
| `fast` `b=4` (`1536`) | `38.52%` | `3.97%` | `4.04%` | `5` | `10.81%` | `28.01%` | `6,444` | — | — |
| `w4` Dense (`1280`) | `46.51%` | `23.26%` | `18.04%` | `6` | `16.50%` | `76.22%` | `4,187` | `136.5 s` | `791.2 p/h` |
| `w4` Safe (`1280`) | `47.40%` | `24.37%` | `21.50%` | `6` | `15.52%` | `81.30%` | `3,213` | `125.9 s` | `857.8 p/h` |
| `w4` Aggr (`1280`) | `45.53%` | `20.85%` | `28.37%` | `7` | `34.66%` | `21.94%` | `2,512` | `112.9 s` | `956.6 p/h` |
| **`w4 --adaptive`** | **`39.22%`** | **`11.85%`** | **`8.99%`** | **`4`** | **`11.69%`** | **`24.76%`** | `3,524` | `126.3 s` | **`855.1 p/h`** |
| **`w4 --adaptive --escalate`** | **`38.62%`** | **`9.18%`** | **`4.31%`** | **`3`** | **`8.88%`** | **`24.76%`** | `3,524` | `188.9 s` | `571.7 p/h` |

Route mix: `{768: 2, 1024: 10, 1280: 10, 1536: 8}`. Prune mix: `{aggressive: 6, safe: 22, dense: 2}`. Safety-net reruns: `5`. Escalations: `4`.

## Identified Next Bottlenecks

1. Synchronous `b=1` safety-net reruns stall the other `b-1` batch slots (e.g., `english-gate-118` page 73 spent 89.5 s total).
2. Fixed `--batch-size` assumption: `b=4` is not optimal for all CPU core counts, cache sizes, and RAM budgets — need host-aware `--batch-size auto`.
3. `choose_adaptive` still relies on the two `Mode::Fast` GBDT trees (`768`/`1024`) rather than a W4-native 4-tier GBDT trained on W4 `{768, 1024, 1280, 1536}` × `{aggr, safe, dense}` outcomes.
4. Remaining W4 numeric drift (`4.58%` on `english-gate-118`) and `768`/`1024` coverage benefit from targeted multi-resolution + dense-table KL-QAT polish.

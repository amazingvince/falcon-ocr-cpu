# Adaptive Pipeline Results (`feat/adaptive-pipeline`)

Date: 2026-11-30  
Branch: `feat/adaptive-pipeline` (branched from `feat/w4-qat-sparse-eagle3`)  
Hardware: AMD Ryzen 9 7950X (16c / 32t, AVX-512 + VNNI + BF16, 64 GiB RAM), RTX 5090 (QAT & router labeling only; all inference benchmarks run on idle CPU)

> [!WARNING]
> **Experimental / Post-Selection Caveats:**
> 1. **QAT Training Overlap in `trees_w4.json`:** `1,438 / 1,582` (`90.9%`) of the router-labeling pages drawn from `D:\falcon-draft\router` also appeared in `v25_english_index.jsonl` (used by QAT v2 / v3-sparse / v4-adaptive). That in-sample optimism explains why standalone `trees_w4.json` over-routed on unseen pages (`Numeric Err = 10.20%` on `english-gate-118`) until gated by `trees.json` and optical density guards. `train_w4_router.py` now takes `--exclude-jsonl` to enforce strict QAT-disjoint retraining.
> 2. **W8 Calibration Proxy on `router-dev`:** `choose_w4_adaptive`'s heuristic thresholds were tuned on `router-dev` (389 OmniDocBench pages) using cached W8 `fast` multi-resolution sweeps (`20.16%` CER vs `20.89%` W8 `1536`, `26` regressions `>2 pt`), so `router-dev` is a calibration set rather than an unseen W4 evaluation.
> 3. **Post-Selection Gates & Stress-Set Escalation Reliance:** `english-gate-118` and `v3_stress_30` were scored across multiple router iterations on `2026-11-30` (`post-selection`). On `v3_stress_30` **without `--escalate`**, `w4 v4 Ensemble --adaptive` regressed by `+6.96 pt` CER vs `w4 v3 --adaptive` (`46.18%` vs `39.22%`); its `36.94%` `--escalate` score relies on rereading `6/30` (`20%`) looping pages in `near-exact` W16 at `498.4 p/h`.

## Summary of Capabilities Built

1. **Unified Adaptive Pipeline API & One-Flag CLI**:
   - `AdaptivePipeline` + `Runner::recognize_files_adaptive` (`src/runner/pipeline.rs`, re-exported from `src/lib.rs`).
   - CLI: `falcon-ocr run --adaptive` automatically enables `--max-dimension adaptive`, `--crop-margins=24` (override with `--crop-margins=PAD` or `--no-crop-margins`), `--pipeline`, and host-aware `--batch-size auto`.
2. **Host-Aware Resource Auto-Sizing (`--batch-size auto`)**:
   - Cross-platform physical RAM detection (`cpu::total_memory_bytes`, `cpu::available_memory_bytes` in `src/cpu.rs` for Windows, Linux including cgroup v1/v2 container limits, and macOS `host_statistics64`).
   - `auto::recommend_batch_size` (`src/auto/mod.rs`) picks `1..=4` when speculating (preserving draft slots inside the 8-row joint tree ceiling; up to `6` when `--speculate 0`) from physical/P-cores, SIMD width, model footprint, available RAM (preserving >= 20% / 512 MiB headroom plus `--escalate` reserve), and remaining input page count.
   - Fixed batched speculative auto-tuner (`src/runner/batch/rows.rs`, `src/tune.rs`) to record verified `total_rows` and rank by `ms/row` when no exact row count is shared while keeping `TuneReport::median_ms` in `ms/step`.
3. **W4 QAT v4 Multi-Resolution + Numeric/Table Polish (`research/qat/train_qat_v4_adaptive.py`)**:
   - Warm-started from V3-Sparse `step_6000` for 2,500 steps (`20,000` page views, `accum=8`, `lr=1.2e-6`) across all 7 crop-first adaptive views (`1536`, `1536-safe`, `1280-safe`, `1280-aggr`, `1024-safe`, `1024-aggr`, `768-safe`) with `2.0x` numeric/table token weighting and `1.5x` numeric-page oversampling.
   - Cut validation numeric/table flip rate across every tier (`mean_nf: 1.79% -> 1.60%`, `-10.6%` relative; `1536: 1.21% -> 1.03%`; `1280-safe: 1.43% -> 1.21%`; `768-safe: 2.63%` from `2.92%`).
   - Packed model: `falcon-ocr-v1.5-int4-qat-g32.safetensors` (`577 MB`, `load: 7 ms`).
4. **W4-Native 6-Head GBDT + Free-Running Ensemble Router (`src/router/trees_w4.json`, `src/router/mod.rs`)**:
   - Trained 6 binary GBDTs (`768_safe`, `1024_aggr`, `1024_safe`, `1280_aggr`, `1280_safe`, `1536_safe`, `379.5 KiB`, val AUCs `0.820–0.845` on `768`/`1024`) on 1,582 stratified pages from `D:\falcon-draft\router` using W4 v4 decode-flip (`<= 1.5%`) and numeric-flip (`<= 2.0%`) targets (`research/adaptive-pipeline/train_w4_router.py`).
   - Ensembled with the free-running multi-resolution GBDTs (`src/router/trees.json`) + optical slide/density/clean-prose guards + crop-first margin trimming at `1536` (with `<16 px` short-side downscale tier promotion).
   - Thresholds calibrated on `router-dev` (389 OmniDocBench pages, W8 `fast` multi-resolution sweeps: `20.16%` CER, `-0.73 pt` vs W8 `1536`, `26` regressions `>2 pt` vs `35` shipped `auto`).
5. **Non-Blocking Safety-Net Re-Queue + Early Routed Loop Abort + `Mode::W4` Escalation**:
   - Continuous batching (`src/runner/batch/schedule.rs`, `src/runner/batch/rows.rs`) re-queues safety-net reruns back into the active batch slot (`FinishOutcome::Rerun`) instead of stalling the remaining `b-1` slots at `b=1`.
   - Adaptive routed attempts carrying a dense `1536` fallback use a uniform 128-token exact-cycle loop stop (`src/repetition.rs`) across single-page, pipelined, cohort, and batched execution before retrying uncropped/unpruned `1536`.
   - `--escalate` supports `Mode::W4`, rereading remaining repetition stops at uncropped, unpruned `1536` dense in `near-exact`.

## Post-Selection Benchmark Results (Idle CPU, `--adaptive` Auto-Sized `b=4`)

Raw JSONL artifacts live outside the repo under `E:\falcon-ocr-qat\adaptive-eval-v4-ensemble\`, `E:\falcon-ocr-qat\adaptive-eval-v4-final\`, `E:\falcon-ocr-qat\adaptive-eval-v2\`, and `E:\falcon-ocr-qat\adaptive-dev\`.

### 1. `english-gate-118` (Post-Selection — 118 pages)

| Configuration | GT CER | vs `near-exact` | Numeric Err | Loops | Slides | Formulas | Tiny Text | Mean In Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `near-exact` (`1536`) | `13.89%` | `0.00%` | `0.00%` | `0` | `7.54%` | `19.15%` | `23.25%` | `6,807` | `1,154.0 s` | `368.1 p/h` |
| `fast` `b=4` (`1536`) | `13.91%` | `0.64%` | `0.40%` | `0` | `7.54%` | `19.11%` | `16.58%` | `6,807` | `659.5 s` | `644.1 p/h` |
| `w4` v3 Dense (`1280`) | `14.89%` | `6.33%` | `7.29%` | `4` | `7.35%` | `19.16%` | `19.59%` | `3,798` | `369.0 s` | `1,151.2 p/h` |
| `w4` v3 Safe (`1280`) | `15.50%` | `6.32%` | `6.60%` | `4` | `14.16%` | `19.50%` | `15.42%` | `2,906` | `329.5 s` | `1,289.2 p/h` |
| `w4` v3 `--adaptive` (rule v2) | `15.20%` | `6.61%` | `6.27%` | `1` | `7.08%` | `19.54%` | `15.28%` | `2,968` | `350.8 s` | `1,210.9 p/h` |
| `w4` v3 `--adaptive --escalate` | `14.33%` | `4.94%` | `4.58%` | `0` | `7.08%` | `19.54%` | `15.28%` | `2,968` | `399.4 s` | `1,063.6 p/h` |
| `w4` v4 GBDT-only (ablation) | `15.15%` | `6.60%` | `10.20%` | `1` | `7.28%` | `19.57%` | `20.35%` | `2,391` | `290.5 s` | `1,462.3 p/h` |
| **`w4` v4 Ensemble `--adaptive`** | **`13.92%`** | **`5.04%`** | **`5.87%`** | **`1`** | **`7.15%`** | **`18.62%`** | **`14.78%`** | `2,995` | `335.5 s` | **`1,266.2 p/h`** |
| **`w4` v4 Ensemble `--adaptive --escalate`** | **`13.81%`** | **`4.29%`** | **`4.18%`** | **`0`** | **`7.15%`** | **`18.62%`** | **`14.78%`** | `2,995` | `376.5 s` | **`1,128.3 p/h`** |

Final ensemble mix on `english-gate-118`: `res={768: 2, 1024: 62, 1280: 24, 1536: 30}`, `prune={safe: 91, aggressive: 15, dense: 12}`, `safety_net=1`, `escalated=1`.

### 2. `v3_stress_30` (Post-Selection Extreme Stress Set — 30 pages)

| Configuration | GT CER | vs `near-exact` | Numeric Err | Loops | Formulas | Handwriting | Multi-Col | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `near-exact` (`1536`) | `38.73%` | `0.00%` | `0.00%` | `5` | `8.99%` | `49.34%` | `28.28%` | — | `~348 p/h` |
| `fast` `b=4` (`1536`) | `38.52%` | `3.97%` | `4.04%` | `5` | `10.81%` | `40.87%` | `28.01%` | — | `~600 p/h` |
| `w4` v3 Dense (`1280`) | `46.51%` | `23.26%` | `18.04%` | `6` | `16.50%` | `44.67%` | `76.22%` | `136.5 s` | `791.2 p/h` |
| `w4` v3 Safe (`1280`) | `47.40%` | `24.37%` | `21.50%` | `6` | `15.52%` | `60.35%` | `81.30%` | `125.9 s` | `857.8 p/h` |
| `w4` v3 `--adaptive` (rule v2) | `39.22%` | `11.85%` | `8.99%` | `4` | `11.69%` | `50.17%` | `24.76%` | `126.3 s` | `855.1 p/h` |
| `w4` v3 `--adaptive --escalate` | `38.62%` | `9.18%` | `4.31%` | `3` | `8.88%` | `50.17%` | `24.76%` | `188.9 s` | `571.7 p/h` |
| **`w4` v4 Ensemble `--adaptive`** | `46.18%` | `23.23%` | `15.27%` | `6` | `16.00%` | `57.62%` | `73.55%` | `117.9 s` | **`916.0 p/h`** |
| **`w4` v4 Ensemble `--adaptive --escalate`** | **`36.94%`** | **`8.81%`** | **`3.14%`** | **`3`** | **`8.91%`** | **`36.87%`** | **`15.73%`** | `216.7 s` | `498.4 p/h` |

Final ensemble mix on `v3_stress_30`: `res={1024: 10, 1280: 7, 1536: 13}`, `prune={safe: 25, dense: 4, aggressive: 1}`, `safety_net=7`, `escalated=6`.

### 3. `dev40` (Stratified `router-dev-v1` Calibration Set — 40 pages)

| Configuration | GT CER | Loops | Mean In Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|
| `w4` v3 Dense `1536` (`--pipeline`) | `38.88%` | `2` | `6,698` | `181.0 s` | `795.6 p/h` |
| `w4` v3 `--adaptive` (rule v2) | `38.83%` | `1` | `3,420` | `126.6 s` | `1,137.4 p/h` |
| `w4` v4 GBDT `--adaptive` | **`36.22%`** | `2` | `3,248` | `127.1 s` | `1,133.0 p/h` |

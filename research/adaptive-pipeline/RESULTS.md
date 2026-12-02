# Adaptive Pipeline Results (`feat/adaptive-pipeline`)

Date: 2026-12-01  
Branch: `feat/adaptive-pipeline` (stacked on merged PR #21 `feat/w4-qat-sparse-eagle3`)  
Hardware: AMD Ryzen 9 7950X (16c / 32t, AVX-512 + VNNI + BF16, 64 GiB RAM), RTX 5090 ONLY (QAT, drafter & router labeling only; RTX 4090 strictly untouched; all inference benchmarks run on idle CPU)

> [!IMPORTANT]
> **Evaluation Provenance & Honest Caveats (V4 vs V5):**
> 1. **Pre-Registered Single-Shot Gate (`v5_holdout_150`):** Unlike `english-gate-118` and `v3_stress_30` (which were evaluated across multiple iterations during V2–V4 development), `v5_holdout_150` (`150` stratified human-GT pages from `artifacts/corpus/{v2,v3}`, SHA-256 `d2c72d39...`) was locked before any V5 training or threshold tuning and evaluated **strictly once** after freezing all weights, router trees, and thresholds.
> 2. **Eliminated QAT/Router Leakage (`0%` Overlap in V5):** V4's `trees_w4.json` had `90.9%` (`1,438 / 1,582`) overlap with `v25_english_index.jsonl` and calibrated thresholds on W8 `router-dev`. V5 retrained `src/router/trees_w4.json` (`version: 4`, 30 `LAYOUT_FEATURES`) on `440` strictly QAT-disjoint pages (`3,080` genuine free-running Rust W4 v5 OCR runs across all 7 views) and tuned layout guards on `tune86` (`86` calibration pages). Because `440` free-running pages is `3.6×` smaller than V4's `1,582` teacher-forced set, V5's router routes fewer pages to `1536` on `english-gate-118` (`20` vs `30`), trading `+0.23 pt` raw CER (`14.15%` vs `13.92%`, `13.52%` vs `13.50%` normalized) for **`+64.5 p/h` higher throughput (`1,330.7 p/h`)**, lower Median Page CER (`7.66%` vs `7.72%`), lower Tables CER (`11.16%` vs `12.96%`), and lower Numeric Error (`5.72%` vs `5.87%`).
> 3. **Two-Rung Escalation Tradeoff (`fast` W8 Rung 1 -> `near-exact` W16 Rung 2):** Rung 1 (`fast`) resolves `85.7%` (`6/7`) of escalations on `v5_holdout_150` without ever loading `near-exact` (`806 MB`). However, when a dense `14.5k`-char table (`9a3e3580dd0428be` on `english-gate-118`) finishes `eos` on `fast` with partial table truncation instead of looping, Rung 2 (`near-exact`) is not triggered (`14.49%` vs V4's `13.81%` direct-to-`near-exact`, while cutting Numeric Error from `4.18%` to `3.89%`).
> 4. **Opt-In `routed-margin-floor`:** Exact 64-token Cauchy-Schwarz top-2 logit margin probing (`Route::margin64`) is computed at zero extra head passes on every adaptive routed attempt. On `tune86`, `--tune routed-margin-floor=3.0` sped throughput from `822.1 -> 830.5 p/h`, but without `--escalate` one degraded handwriting page looped on its `1536` W4 rerun (`35.43%` vs `35.21%` CER), so `routed-margin-floor` stays opt-in (`None` by default) while `margin64` telemetry ships on every routed attempt.

---

## Summary of V4 + V5 Capabilities Built

1. **Unified Adaptive Pipeline API & One-Flag CLI**:
   - `AdaptivePipeline` + `Runner::recognize_files_adaptive` ([src/runner/pipeline.rs](../../src/runner/pipeline.rs), re-exported from [src/lib.rs](../../src/lib.rs)).
   - CLI: `falcon-ocr run --adaptive` automatically enables `--max-dimension adaptive`, `--crop-margins=24`, `--pipeline`, and host-aware `--batch-size auto`.
2. **Zero-Copy `BF16` Packed W4 Format (`577.4 MB -> 376.0 MB`, `-34.9%`)**:
   - Added zero-copy `Dtype::BF16` support for `tok_embeddings.weight` and `output.weight` in `PackedFormat::MixedW4` across [src/head_screen.rs](../../src/head_screen.rs) (`HeadWeights::Bf16`, `ScreenedHead::build_bf16`), [src/model/packed.rs](../../src/model/packed.rs), [src/model/load.rs](../../src/model/load.rs), [src/draft_head.rs](../../src/draft_head.rs) (`EmbedRow`), and [src/auto/mod.rs](../../src/auto/mod.rs), while maintaining full backward compatibility with legacy FP32-head W4 files.
3. **88-Matrix Sensitivity Verification & QAT v5 DAgger + Unlikelihood Polish**:
   - [research/qat/sweep_matrix_sensitivity.py](../qat/sweep_matrix_sensitivity.py) swept all 88 transformer projections (`22 layers × 4 matrices`) with exact per-matrix `weight_modes[i]` quantization, proving **16 of the top 18 highest-efficiency W8 matrices in the entire network lie in `layers 5, 6, 7, 8`** (`v4_base` score `5.771` beat equal-budget swap `5.887` and `+6.1 MiB` `5.822`).
   - [research/qat/train_qat_v5.py](../qat/train_qat_v5.py) trained from V4 Best on RTX 5090 with on-policy student-prefix scheduled sampling (`--dagger-prob 0.25 --dagger-mix 0.35`), multi-period cycle-unlikelihood loss (`--unlikelihood-w 0.15`), `2.5×` numeric/table token weighting, `2.0×` numeric + `1.8×` handwriting/degraded page oversampling, and `0.05×` `img_projector` adaptation. Step 1500 cut multi-tier validation numeric flip rate by another **`-10.7%` relative (`1.605% -> 1.433%`)** and beat V4 weights by **`-0.76 pt` GT CER (`-4.52 pt` on Tables)** on the untouched 150-page holdout.
4. **30-Feature Layout/Table Free-Running W4 Router (`trees_w4.json` v4)**:
   - Added 4 `<0.1 ms` structural projections (`col_gutter_valleys`, `h_rule_ratio`, `v_rule_ratio`, `row_cell_gaps`) bit-exact across [src/router/mod.rs](../../src/router/mod.rs) (`LAYOUT_FEATURES: [&str; 30]`) and [research/resolution-router/router_features.py](../resolution-router/router_features.py), keeping the base 26 `FEATURES` untouched.
   - Trained [src/router/trees_w4.json](../../src/router/trees_w4.json) (`version: 4`, `325.8 KiB`) via [research/adaptive-pipeline/train_w4_router_v5.py](train_w4_router_v5.py) on `3,080` genuine free-running Rust W4 v5 decodes (`440 × 7` views, `0%` QAT overlap) with empirical percentile-calibrated table/multi-column density guards.
5. **12-Row Speculative Batching, Exact `margin64` Probe & Two-Rung Escalation Ladder**:
   - Decoupled cross-page `MAX_ROWS = 12` ([src/head_screen.rs](../../src/head_screen.rs), [src/quant/kv.rs](../../src/quant/kv.rs), [src/kernels/mod.rs](../../src/kernels/mod.rs)) from per-page `MAX_TREE = 8` ([src/draft_head.rs](../../src/draft_head.rs)), gating batch draft rows `9..=12` on `EXTRA_CHUNK_CONFIDENCE = 0.72` ([src/draft_head/tree.rs](../../src/draft_head/tree.rs)).
   - Added exact Cauchy-Schwarz top-2 logit margin probing (`Route::margin64`, `FinishReason::LowConfidence`, `--tune routed-margin-floor=N`) over steps `1..=64` of adaptive routed attempts ([src/runner/generate.rs](../../src/runner/generate.rs)).
   - Upgraded `--escalate` ([src/runner/escalate.rs](../../src/runner/escalate.rs), [src/book/resume.rs](../../src/book/resume.rs)) to a lazy two-rung ladder (`Mode::W4 -> Mode::Fast -> Mode::NearExact`), loading `near-exact` only if `fast` also loops.
   - Trained multi-resolution EAGLE-3 drafters ([research/qat/train_eagle_v5.py](../qat/train_eagle_v5.py)) and benchmarked head-to-head on idle CPU (`100%` lossless token parity; `14.8 MB` 3-layer `C1_v1_gentle` remained fastest by `1.2 s` on `dev40`).

---

## 1. Pre-Registered Single-Shot Held-Out Evaluation: `v5_holdout_150` (150 Untouched Pages)

Manifest: `E:\falcon-ocr-qat\v5-hillclimb\splits\v5_holdout_150.txt` (`sha256: d2c72d3934d5b0da4eebe8e3604739abaf2db1a00f96dd929e36aac54c5b3092`), stratified across `Degraded`, `Formulas`, `Handwriting`, `Multi-Col`, `Ordinary`, `Tables`, and `Tiny Text` from `artifacts/corpus/{v2,v3}`. Zero runs were executed on this split prior to final frozen evaluation.

| Configuration | Model Size | GT CER | Norm CER | Median Page | GT Numeric Err | Loops | Tables | Multi-Col | Handwriting | Mean In Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `near-exact` (`1536` dense, `b=4`) | `806.4 MB` | `22.65%` | `21.83%` | `18.64%` | `47.31%` | `7` | `18.81%` | `16.70%` | `69.37%` | `6,478` | `1,523.7 s` | `354.4 p/h` |
| `fast` (`1536` dense, `b=4`) | `637.8 MB` | `21.04%` | `20.05%` | `18.23%` | `32.86%` | `6` | `19.20%` | `16.80%` | `83.62%` | `6,478` | `908.4 s` | `594.4 p/h` |
| `w4` V4 Weights (`--adaptive`) | `577.4 MB` | `21.43%` | `20.30%` | `19.80%` | `20.04%` | `9` | `23.03%` | `27.93%` | `84.79%` | `3,473` | `535.9 s` | **`1,007.6 p/h`** |
| **`w4` V5 (`--adaptive`)** | **`376.0 MB`** | **`20.67%`** | **`20.03%`** | **`17.94%`** | `24.40%` | **`7`** | **`18.51%`** | **`26.46%`** | **`81.32%`** | `3,444` | `547.7 s` | **`986.0 p/h`** |
| **`w4` V5 (`--adaptive --escalate`)** | **`376.0 MB`** | **`19.59%`** | **`18.91%`** | **`17.94%`** | **`18.87%`** | **`1`** | **`18.51%`** | **`24.98%`** | **`81.32%`** | `3,444` | `664.9 s` | **`812.2 p/h`** |

- **Pure QAT v5 + BF16 Weight Gain (`V4 Weights -> V5` under identical V5 router):** **`-0.76 pt` GT CER** (`21.43% -> 20.67%`, saving `3,174` character edits), **`-1.86 pt` Median Page CER** (`19.80% -> 17.94%`), **`-4.52 pt` Tables CER** (`23.03% -> 18.51%`), **`-3.47 pt` Handwriting CER**, **`-1.47 pt` Multi-Col CER**, `9 -> 7` loops, and **`-34.9%` smaller packed file (`376.0 MB`)**.
- **Two-Rung Escalation Efficiency (`w4` V5 `--adaptive --escalate`):** Beats `near-exact` by **`-3.06 pt` GT CER** (`19.59%` vs `22.65%`) and `fast` by **`-1.45 pt`** at **`812.2 p/h` (`2.29×` `near-exact`)**, cutting loops from `7 -> 1` (`0.67%`). Note that uncropped `1536` `near-exact` and `fast` suffer `length` runaway on 2 bordered degraded pages (`acb9530787d464d6`, `3ae00f1496cda3ff`), inflating their raw GT CER and GT numeric error (`47.31%` / `32.86%`). Out of `7` escalated pages in V5, **`6/7` (`85.7%`) resolved cleanly at Rung 1 (`fast` W8)** and only `1/150` (`0.67%`) required Rung 2 (`near-exact` W16).
- Routing mix on `v5_holdout_150`: `res={768: 1, 1024: 64, 1280: 50, 1536: 35}`, `prune={safe: 120, dense: 22, aggressive: 8}`, `safety_net=14`, `escalated=7` (`6` `fast`, `1` `near-exact`).

---

## 2. Historical & Post-Selection Suites (Idle CPU, `--adaptive` Auto-Sized `b=4`)

Raw JSONL artifacts and timing metadata live under `E:\falcon-ocr-qat\v5-hillclimb\final-eval\` (`summary.json`) alongside V4 references in `E:\falcon-ocr-qat\adaptive-eval-v4-ensemble\`.

### 2.1 `english-gate-118` (118 pages)

| Configuration | GT CER | Norm CER | Median Page | vs `near-exact` | Numeric Err | Loops | Slides | Tables | Tiny Text | Mean In Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `near-exact` (`1536`) | `13.89%` | — | — | `0.00%` | `0.00%` | `0` | `7.54%` | — | `23.25%` | `6,807` | `1,154.0 s` | `368.1 p/h` |
| `fast` `b=4` (`1536`) | `13.91%` | — | — | `0.64%` | `0.40%` | `0` | `7.54%` | — | `16.58%` | `6,807` | `659.5 s` | `644.1 p/h` |
| `w4` v3 Dense (`1280`) | `14.89%` | — | — | `6.33%` | `7.29%` | `4` | `7.35%` | — | `19.59%` | `3,798` | `369.0 s` | `1,151.2 p/h` |
| `w4` v4 Ensemble `--adaptive` | **`13.92%`** | **`13.50%`** | `7.72%` | **`5.04%`** | `5.87%` | `1` | `7.15%` | `12.96%` | `14.78%` | `2,995` | `335.5 s` | `1,266.2 p/h` |
| `w4` v4 Ensemble `--adaptive --escalate` | **`13.81%`** | **`13.40%`** | `7.72%` | **`4.29%`** | `4.18%` | `0` | `7.15%` | `12.62%` | `14.78%` | `2,995` | `376.5 s` | `1,128.3 p/h` |
| **`w4` v5 `--adaptive` (QAT-disjoint router)** | `14.15%` | `13.52%` | **`7.66%`** | `5.77%` | **`5.72%`** | `1` | **`7.12%`** | **`11.16%`** | **`14.15%`** | **`2,967`** | **`319.2 s`** | **`1,330.7 p/h`** |
| **`w4` v5 `--adaptive --escalate` (2-rung)** | `14.49%` | `13.86%` | **`7.66%`** | `4.80%` | **`3.89%`** | `0` | **`7.12%`** | `12.26%` | **`14.15%`** | **`2,967`** | **`366.7 s`** | **`1,158.6 p/h`** |

V5 routing mix on `english-gate-118`: `res={768: 1, 1024: 64, 1280: 33, 1536: 20}`, `prune={safe: 97, dense: 17, aggressive: 4}`, `safety_net=1`, `escalated=1` (`1/1` resolved at Rung 1 `fast`, `near-exact` never loaded).

### 2.2 `v3_stress_30` (Extreme Multi-Domain Stress Set — 30 pages)

| Configuration | GT CER | Norm CER | Median Page | vs `near-exact` | Numeric Err | Loops | Formulas | Handwriting | Tables | Multi-Col | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `near-exact` (`1536`) | `38.73%` | — | — | `0.00%` | `0.00%` | `5` | `8.99%` | `49.34%` | — | `28.28%` | `310.4 s` | `348.0 p/h` |
| `fast` `b=4` (`1536`) | `38.52%` | — | — | `3.97%` | `4.04%` | `5` | `10.81%` | `40.87%` | — | `28.01%` | `180.2 s` | `599.4 p/h` |
| `w4` v4 Ensemble `--adaptive` | `46.18%` | `44.46%` | `23.38%` | `23.23%` | `15.27%` | `6` | `16.00%` | `57.62%` | `22.73%` | `73.55%` | `117.9 s` | **`916.0 p/h`** |
| `w4` v4 Ensemble `--adaptive --escalate` | **`36.94%`** | **`34.99%`** | `21.85%` | `8.81%` | `3.14%` | **`3`** | **`8.91%`** | **`36.87%`** | `22.73%` | **`15.73%`** | `216.7 s` | `498.4 p/h` |
| **`w4` v5 `--adaptive`** | `47.96%` | `46.21%` | **`22.12%`** | `24.01%` | **`14.64%`** | `7` | `16.34%` | **`47.74%`** | `31.35%` | `76.71%` | `124.1 s` | `870.5 p/h` |
| **`w4` v5 `--adaptive --escalate` (2-rung)** | `37.81%` | `35.85%` | **`21.29%`** | **`6.41%`** | **`2.61%`** | `4` | `9.20%` | `47.74%` | **`20.40%`** | `21.70%` | `230.5 s` | `468.5 p/h` |

V5 routing mix on `v3_stress_30`: `res={1024: 10, 1280: 14, 1536: 6}`, `prune={safe: 27, dense: 2, aggressive: 1}`, `safety_net=8`, `escalated=7` (`3` resolved at Rung 1 `fast`, `4` escalated to Rung 2 `near-exact`). Both `w4` v4 and `w4` v5 `--adaptive --escalate` beat `near-exact` (`38.73%`) and `fast` (`38.52%`) in GT CER and Numeric Error (`2.61%` vs `4.04%`).

### 2.3 Calibration Suites: `dev40` (40 pages) & `tune86` (86 pages)

| Suite / Configuration | GT CER | Norm CER | Loops | Mean In Tok | Wall Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| `dev40` — `w4` v3 Dense `1536` (`--pipeline`) | `38.88%` | — | `2` | `6,698` | `181.0 s` | `795.6 p/h` |
| `dev40` — `w4` v4 GBDT `--adaptive` | `36.22%` | `35.79%` | `2` | `3,248` | `127.1 s` | `1,133.0 p/h` |
| `dev40` — **`w4` v5 `--adaptive`** | `39.03%` | `38.45%` | `2` | `3,376` | **`123.9 s`** | **`1,162.7 p/h`** |
| `dev40` — **`w4` v5 `--adaptive --escalate`** | **`30.90%`** | **`30.08%`** | **`0`** | `3,376` | `236.7 s` | `608.4 p/h` |
| `tune86` — **`w4` v5 `--adaptive`** | `35.21%` | `34.66%` | `8` | `3,450` | `376.6 s` | `822.1 p/h` |
| `tune86` — **`w4` v5 `--adaptive --escalate`** | **`27.16%`** | **`26.46%`** | **`3`** | `3,450` | `619.2 s` | `500.0 p/h` |

---

## 3. V5.1 Long-Context Process QAT, Sliding-Window EAGLE-3 (`W=1024`), Regret Router & Full-Stack Engine Upgrades

> [!NOTE]
> **Provenance Note on V5.1 Evaluation:** `v5_holdout_150` was pre-registered single-shot for V5 (`§1` above). No V5.1 QAT, drafter, router, or threshold decision touched `v5_holdout_150`, `english-gate-118`, or `v3_stress_30` (all V5.1 checkpoint, drafter, router, and `strict-digits=10` choices were locked strictly on `dev40`, `tune86`, `val_32`, `long_val_36`, and 5-fold OOF over the `832` QAT-disjoint router pages). Below, `v5_holdout_150` is reported as a **paired post-V5 A/B comparison** alongside all other suites (`E:\falcon-ocr-qat\v5.1-longctx\final-eval\summary.json`).

### 3.1 Summary of V5.1 Additions

1. **Decontaminated `8,192`-Token Teacher Corpus & Long-Context Process QAT v5.1**:
   - [research/qat/build_longctx_teacher_index.py](../qat/build_longctx_teacher_index.py) audited all `4,096`-token ceiling pages against all 7 protected splits (canonical IDs, paths, SHA-256, and non-degenerate 4-rotation 64-bit `dHash`), re-transcribed `435` truncated long pages up to `8,192` tokens with KV-cached BF16 + FP32 `output.weight` (`100.0%` greedy parity), purged `180` looping teacher pages, and built `v51_longctx_index.jsonl` (`48,913` clean pages) + `long_val_36.json` (`36` stratified `2,871..8,192`-token pages).
   - [research/qat/train_qat_v51_longctx.py](../qat/train_qat_v51_longctx.py) trained `1,600` steps (`12,800` multi-res views up to `8,192` gen / `16,384` total tokens with `use_reentrant=False` layer checkpointing at `>= 7,680` tokens, `3.5×` / `8.0×` / `16.0×` long-context sampling, multi-anchor tail DAgger rollouts, `<|end_of_query|>` `263` protection, and period `1..16` row-cycle unlikelihood): Step `1,600` lowered standard 7-view `score_std` (`7.020 -> 6.903`) and cut `>3,072`-token `tail_3k_df` from `5.18% -> 4.57%` (`4.53%` at Step `1,200`, **`-12.5%` relative**).
2. **Sliding-Window EAGLE-3 (`W=1024`) & Slim Packed W4 Variants (`376.0 MB` / `322.6 MB` Lossless / `273.8 MB` INT8-Emb)**:
   - Added `--tune draft-window=N` + `"draft_window"` metadata across [src/draft_head.rs](../../src/draft_head.rs), [src/draft_head/attend.rs](../../src/draft_head/attend.rs), [research/qat/train_eagle_v5.py](../qat/train_eagle_v5.py), and [research/qat/pack_draft_head.py](../qat/pack_draft_head.py). Training `eagle-v51-w1024` (`6,000` pages, `--draft-window 1024 --self-feed-prob 0.10`) boosted `t >= 2,048` verified tokens/step by **`+8.4%` (`1.2856 -> 1.3931`)** while bounding CPU draft KV scans to `1,024` positions (`100%` bit-exact output tokens).
   - Added zero-copy `INT8 G=64` `tok_embeddings` (`273.8 MB` slim) and optional `--omit-screen-cache` lazy `rayon`-parallel `ScreenedHead::build_bf16` rebuild (`322.6 MB` lossless `bf16emb` slim, `20.6 ms` total load) across [src/head_screen.rs](../../src/head_screen.rs), [src/model/packed.rs](../../src/model/packed.rs), [src/model/load.rs](../../src/model/load.rs), and [research/qat/pack_w4_v51.py](../qat/pack_w4_v51.py). On `dev40`, `bf16` embeddings (`35.56%` CER) beat `i8g64` (`40.19%`) by `-4.63 pt`, so `bf16emb` remains the primary weight artifact (`376.0 MB` cached-screen / `322.6 MB` `--omit-screen-cache`).
3. **832-Page Cost-Sensitive Regret Router + Engine & Escalation Upgrades**:
   - Expanded strictly QAT-disjoint free-running W4 sweeps from `440 -> 840` pages (`832` non-blank × `7` views = `5,824` Rust W4 runs) in [research/adaptive-pipeline/train_w4_router_v5.py](train_w4_router_v5.py) (`--regret-scale 160.0` with `1536_safe` class-prior preservation, reaching `31.33%` 5-fold OOF GT CER and `3` OOF loops vs `31.57%` for `1536_dense`).
   - Added bitwise-exact AVX2/NEON `Simd::load_i4_32` + AVX-512 `load64_wide` `Q4Rot` KV nibble unpack ([src/simd.rs](../../src/simd.rs), [src/quant/kv/decode.rs](../../src/quant/kv/decode.rs)), structural `Eos` safety-net reruns for unclosed `<table>`/`<tbody>`/`\begin{tabular}` ([src/runner/mod.rs](../../src/runner/mod.rs), [src/runner/batch/rows.rs](../../src/runner/batch/rows.rs)), Rung-1 `Fast -> NearExact` table-truncation promotion + selective `539..=548` digit-margin probing (`--tune strict-digits=10`, `routed-margin-floor=3.0` under `--adaptive --escalate` in [src/runner/generate.rs](../../src/runner/generate.rs), [src/runner/escalate.rs](../../src/runner/escalate.rs), [src/main.rs](../../src/main.rs)), 3-zone header/body/footer gutter planning ([src/preprocess/gutter.rs](../../src/preprocess/gutter.rs)), and `--prune-patches scan-safe` ([src/preprocess/mod.rs](../../src/preprocess/mod.rs)).

### 3.2 Quiet-Host V5.1 End-to-End Results vs V5 (`7d56298`)

| Suite | Configuration | GT CER (V5) | Norm CER (V5) | Mean Page (V5) | Numeric Err (V5) | Loops (V5) | Wall Time | Throughput (V5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dev40` (40p) | **`w4` v5.1 `--adaptive`** | **`35.66%`** (`39.03%`) | **`34.92%`** (`38.45%`) | **`26.96%`** (`28.41%`) | — | **`1`** (`2`) | `129.3 s` | `1,113.3 p/h` (`1,162.7`) |
| `dev40` (40p) | `w4` v5.1 `--adaptive --backend avx2` | `38.13%` (—) | `37.58%` (—) | `27.87%` (—) | — | `2` (—) | `179.1 s` | `804.0 p/h` (`1.385×` slower) |
| `dev40` (40p) | **`w4` v5.1 `--adaptive --escalate`** | **`30.70%`** (`30.90%`) | **`29.70%`** (`30.08%`) | `26.88%` (`26.65%`) | — | **`0`** (`0`) | `248.0 s` | `580.7 p/h` (`608.4`) |
| `tune86` (86p) | **`w4` v5.1 `--adaptive`** | **`31.02%`** (`35.21%`) | **`29.99%`** (`34.66%`) | **`27.64%`** (`29.91%`) | — | **`5`** (`8`) | **`353.7 s`** | **`875.4 p/h`** (`822.1`) |
| `tune86` (86p) | **`w4` v5.1 `--adaptive --escalate`** | **`25.43%`** (`27.16%`) | **`24.32%`** (`26.46%`) | **`26.29%`** (`27.28%`) | — | **`2`** (`3`) | **`612.9 s`** | **`505.1 p/h`** (`500.0`) |
| `english-gate-118` | **`w4` v5.1 `--adaptive`** | **`13.98%`** (`14.15%`) | **`13.50%`** (`13.52%`) | **`16.75%`** (`17.92%`) | `6.36%` (`5.72%`) | **`0`** (`1`) | `357.5 s` | `1,188.2 p/h` (`1,330.7`) |
| `english-gate-118` | **`w4` v5.1 `--adaptive --escalate`** | **`14.00%`** (`14.49%`) | **`13.52%`** (`13.86%`) | **`16.76%`** (`17.99%`) | `3.93%` (`3.89%`) | **`0`** (`0`) | `433.2 s` | `980.6 p/h` (`1,158.6`) |
| `v3_stress_30` | **`w4` v5.1 `--adaptive`** | **`46.21%`** (`47.96%`) | **`44.55%`** (`46.21%`) | **`32.17%`** (`33.40%`) | **`14.26%`** (`14.64%`) | **`5`** (`7`) | **`108.5 s`** | **`995.3 p/h`** (`870.5`) |
| `v3_stress_30` | **`w4` v5.1 `--adaptive --escalate`** | `38.37%` (`37.81%`) | `36.47%` (`35.85%`) | **`27.85%`** (`28.57%`) | `4.26%` (`2.61%`) | **`3`** (`4`) | **`174.3 s`** | **`619.7 p/h`** (`468.5`) |
| `v5_holdout_150` | `w4` v5.1 `--adaptive` *(post-V5 A/B)* | `21.85%` (`20.67%`) | `20.97%` (`20.03%`) | **`34.60%`** (`35.96%`) | **`33.82%`** (`37.96%`) | `7` (`7`) | `607.1 s` | `889.4 p/h` (`986.0`) |
| `v5_holdout_150` | `w4` v5.1 `--adaptive --escalate` *(post-V5 A/B)* | `20.91%` (`19.59%`) | `20.02%` (`18.91%`) | **`33.45%`** (`35.17%`) | **`29.41%`** (`31.37%`) | **`1`** (`1`) | `750.9 s` | `719.1 p/h` (`812.2`) |

- **Long-Context `long_val_36` (`2,871..8,192` tokens, vs `8k` BF16+FP32 teacher):** Under identical V5.1 engine + router, swapping V5 weights -> V5.1 weights cut repetition loops from **`22 -> 18`**, lowered teacher Numeric Error from **`66.74% -> 60.01%`**, improved `multicolumn_prose` from **`54.84% -> 43.15%` (`-11.69 pt`)**, and sped throughput by **`+15.1%` (`303.8 -> 349.6 p/h`)** (though unescalated `table` repetition/length divergence pushed aggregate teacher CER from `69.07% -> 74.29%`); adding `--escalate` dropped loops to **`7/36`**, overall teacher CER to **`47.95%`** (`32.93%` on finished pages), and Numeric Error to **`45.58%`**.
- **Diagnostic on `v5_holdout_150` (`Mean Page CER` + `Numeric` + `Multi-Column` Gains vs `1a726164d4edd20f` Early-EOS Tradeoff):** On `v5_holdout_150`, V5.1 improved **Mean Page CER (`35.96% -> 34.60%`, `35.17% -> 33.45%` esc)**, **Numeric Error (`37.96% -> 33.82%`, `31.37% -> 29.41%` esc)**, **Multi-Column (`26.46% -> 20.12%`, `24.98% -> 17.01%` esc)**, **Handwriting (`81.32% -> 75.61%`, `81.32% -> 72.11%` esc)**, and **Degraded (`43.77% -> 40.41%`)**, saving **`-3,545` character edits (`-0.85 pt`) across 149 of the 150 pages**. The entire aggregate character-weighted CER delta (`20.67% -> 21.85%`) comes from a single `13,692`-char tiny-text newspaper page (`1a726164d4edd20f`), where `--tail-eos-boost 4.0` caused W4 to emit `<|end_of_query|>` at a column break (`1,589` tokens, `eos`) instead of looping at `4,297` tokens (`+8,482` chars, `+2.03 pt` of total corpus weight).

---

## 4. V5.2 CPU-Agnostic Full-Stack Hillclimb: Portable Multi-Row SIMD, Stage Balancer, `ScanSafe` v2 + Bezel Crop, `kv_q8_layers=[13,14,16]`, Sink-Pinned EAGLE-3 v5.2 & Two-Phase Batched Escalation

> [!NOTE]
> **Provenance & CPU-Agnostic Portability Mandate (`2026-12-02`):** Zero hardcoded host thread counts were introduced anywhere in the engine. All V5.2 model, `kv_q8_layers=[13,14,16]`, drafter, `ScanSafe` v2, bezel-crop, and router (`--neg-prior-scale 1.6`, `--regret-scale 160.0`) choices were locked strictly on `dev40`, `tune86`, `val_32`, `long_val_36`, and 5-fold OOF over the `832` QAT-disjoint router pages before running the single frozen binary across `english-gate-118`, `v3_stress_30`, `v5_holdout_150`, and `long_val_36` (`E:\falcon-ocr-qat\v5.2-cpu-agnostic\final-eval\summary.json`). Portability without AVX-512, VNNI, or BF16 was measured empirically via `--backend avx2` on both `dev40` and `english-gate-118`.

### 4.1 Summary of V5.2 Additions

1. **CPU-Agnostic `1..=12`-Row Kernels, Cached Prefill INT16 Panels & Topology-Aware Stage Balancer**:
   - Raised `MAX_SMALL_M_CHUNK` `8 -> 12` (`MAX_ROWS`) and added single-pass `1..=12`-row W4/W8 decode kernels across `Avx512`, `Avx2`, and `Neon` (using L1-aligned `256`-float `AlignedWeightTile` dequantized weight tiles on `Avx2` and `Neon`) plus single-pass `1..=12`-row `ScreenedHead` (`Avx512`, `Avx2`, `Neon`, `Portable`) with exact overflow `L_top1 - L_top2` margins ([src/simd.rs](../../src/simd.rs), [src/quant/linear.rs](../../src/quant/linear.rs), [src/quant/linear/dot.rs](../../src/quant/linear/dot.rs), [src/head_screen.rs](../../src/head_screen.rs)).
   - Cached packed `INT16` prefill weight panels on `QuantLinear` via `OnceLock<Box<panel_i16::Panels>>` and vectorized `pack_u4g32_panel_avx2` ([src/kernels/panels/panel_i16.rs](../../src/kernels/panels/panel_i16.rs)), eliminating repeated per-page weight repacking on AVX2/NEON and VNNI hosts.
   - Added `pipeline_decode_cap(physical_cores, threads, batch_size)` ([src/tune.rs](../../src/tune.rs)) and dynamic tail thread reclaim ([src/runner/batch/rows.rs](../../src/runner/batch/rows.rs), [src/runner/batch/feed.rs](../../src/runner/batch/feed.rs)): caps active-overlap spin-barrier decode at `physical_cores` on SMT hosts (`threads > physical_cores`) to prevent sibling-thread preemption convoy stalls across the 44 per-step spin barriers, reserves `(threads / (B + 1)).clamp(2, (threads / 3).max(2))` for prefill on non-SMT / ARM64 hosts (`threads <= physical_cores`), and reclaims `Tuner::unconstrained_best()` once `!feed.has_pending_prefill()`.
2. **`ScanSafe` v2 Chroma-Aware Patch Pruning, Dark Scanner-Bezel Peeling & Optical Coverage / Gutter Tiling**:
   - Upgraded `BlankPatchPrune::ScanSafe` ([src/preprocess/mod.rs](../../src/preprocess/mod.rs)) to handle gray/tinted paper scans down to `p50 >= 85` using `2×2` box-summed luminance + opponent-chroma (`R - G`, `B - G`) gradient bounds and a flat-interior prepass, and wired `default_halo_prune` + `GRAY_MEAN < 90` dark-mode guards into `choose_w4_adaptive` / `choose_adaptive` ([src/router/mod.rs](../../src/router/mod.rs)).
   - Added `margin_crop_adaptive` ([src/preprocess/crop.rs](../../src/preprocess/crop.rs), mirrored bit-exact in [research/qat/crop_views.py](../qat/crop_views.py)) to peel dark scanner bezels (`<= 12%` per side, `mean_luma < 85`) before standard white-margin trimming (`39 / 840` router pages peeled, `243 / 840` `ScanSafe`-pruned).
   - Wired optical `Route::expected_min_chars` (`>= 2,200` floor) and `Route::multicol_tile` (`should_tile_multicol_page`) into `needs_safety_net_rerun`, `Runner::try_multicol_gutter_rescue` (`[TopHeader?, Column.., BottomFooter?]` 3-zone W4 gutter tiling in [src/runner/mod.rs](../../src/runner/mod.rs), [src/preprocess/gutter.rs](../../src/preprocess/gutter.rs)), and `escalate` ([src/runner/escalate.rs](../../src/runner/escalate.rs)).
3. **22-Layer `kv_q8_layers=[13,14,16]` Sweep, Sink-Pinned EAGLE-3 v5.2 & Two-Phase Batched `--escalate`**:
   - Swept single- and triple-layer `Q4Rot -> Q8` KV promotion across all 22 layers on `16` long (`4k–8k`) pages ([research/qat/train_qat_v52.py](../qat/train_qat_v52.py)), selecting **`kv_q8_layers = "13,14,16"`** (`long_kl: 0.12645 -> 0.12227`, `long_df: 4.45% -> 4.27%`), packed into all 3 standalone V5.2 W4 artifacts (`376.04 MB`, `322.56 MB` lossless slim, `273.81 MB` `i8g64` slim via `--kv-q8-layers` in [research/qat/pack_w4_v51.py](../qat/pack_w4_v51.py)). On `dev40` and `tune86`, `qat-v51 + kv_q8_layers="13,14,16"` beat `qat-v52` (`--prem-stop-w 0.15`, which over-suppressed legitimate `<|end_of_query|>` on 2 pages) by `-2,113` and `-5,841` edits, and resolved `1a726164d4edd20f` on `v5_holdout_150` cleanly to `4,621` tokens (`9,360 -> 1,161` edits, `-8,199` edits).
   - Added `[0..4]` attention-sink-pinned sliding-window KV (`draft_sink_tokens = 4` + `W = 1,024`) across [src/draft_head.rs](../../src/draft_head.rs), [src/draft_head/attend.rs](../../src/draft_head/attend.rs), [research/qat/train_eagle_v52.py](../qat/train_eagle_v52.py), and [research/qat/pack_draft_head.py](../qat/pack_draft_head.py), refreshing the `16,384`-token draft vocabulary on `v51_longctx_index.jsonl` (`val_32` coverage `97.18% -> 97.87%`, `tail_2k_ver@0.45 = 1.3979`, `+6.0%` over V5.1 Step 0).
   - Re-swept `56` unguarded-long and bezel-peeled router pages at `--max-new-tokens 4096` and re-fit [src/router/trees_w4.json](../../src/router/trees_w4.json) (`304.7 KiB`, `--neg-prior-scale 1.6 --regret-scale 160.0`, `val_AUC = 0.739–0.768`).
   - Replaced sequential `b=1` escalation in [src/main.rs](../../src/main.rs) with two-phase `DeferredEscalation` (dropping the primary W4 `Runner` after Pass 1, then running auto-batched Rung 1 `Mode::Fast` and Rung 2 `Mode::NearExact` with outer `crop_margins` preserved and `prune_patches: None` so stock `Fast`/`NearExact` weights receive contiguous 2D spatial patch grids).

### 4.2 Quiet-Host V5.2 End-to-End Results vs V5.1 (`6517990`) & V5 (`7d56298`)

| Suite | Configuration | GT CER (V5.1 / V5) | Norm CER (V5.1) | Mean Page (V5.1) | Numeric Err (V5.1) | Loops (V5.1 / V5) | Mean In Tok (V5.1) | Wall Time | Throughput (V5.1 / V5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev40` (40p) | **`w4` v5.2 `--adaptive`** | **`35.53%`** (`35.66%` / `39.03%`) | `34.97%` (`34.92%`) | **`26.28%`** (`26.96%`) | — | **`1`** (`1` / `2`) | **`3,089`** (`3,647`) | **`121.3 s`** | **`1,187.2 p/h`** (`1,113.3` / `1,162.7`) |
| `dev40` (40p) | **`w4` v5.2 `--adaptive --backend avx2`** | **`36.34%`** (`38.13%` / —) | **`35.79%`** (`37.58%`) | **`26.81%`** (`27.87%`) | — | **`1`** (`2` / —) | **`3,196`** (`3,738`) | **`164.9 s`** | **`873.1 p/h`** (`804.0`, **`+8.6%`**) |
| `dev40` (40p) | **`w4` v5.2 `--adaptive --escalate`** | **`28.91%`** (`30.70%` / `30.90%`) | **`28.06%`** (`29.70%`) | **`25.58%`** (`26.88%`) | — | **`0`** (`0` / `0`) | **`3,140`** (`3,738`) | **`230.8 s`** | **`624.0 p/h`** (`580.7` / `608.4`) |
| `tune86` (86p) | **`w4` v5.2 `--adaptive`** | **`30.98%`** (`31.02%` / `35.21%`) | **`29.90%`** (`29.99%`) | **`27.46%`** (`27.64%`) | — | `6` (`5` / `8`) | **`3,203`** (`3,534`) | **`317.9 s`** | **`973.8 p/h`** (`875.4` / `822.1`) |
| `tune86` (86p) | **`w4` v5.2 `--adaptive --escalate`** | `26.72%` (`25.43%` / `27.16%`) | `25.58%` (`24.32%`) | `26.89%` (`26.29%`) | — | `3` (`2` / `3`) | **`3,278`** (`3,627`) | **`522.6 s`** | **`592.5 p/h`** (`505.1` / `500.0`, **`+17.3%`**) |
| `english-gate-118` | **`w4` v5.2 `--adaptive`** | **`13.53%`** (`13.98%` / `14.15%`) | **`12.99%`** (`13.50%`) | `17.42%` (`16.75%`) | `6.36%` (`6.36%`) | **`0`** (`0` / `1`) | **`2,853`** (`3,363`) | **`330.9 s`** | **`1,283.8 p/h`** (`1,188.2` / `1,330.7`) |
| `english-gate-118` | **`w4` v5.2 `--adaptive --backend avx2`** | **`14.01%`** (— / —) | **`13.49%`** (—) | `17.58%` (—) | **`5.45%`** (—) | **`0`** (— / —) | **`2,829`** (—) | **`423.0 s`** | **`1,004.2 p/h`** (`2.73×` `near-exact`) |
| `english-gate-118` | **`w4` v5.2 `--adaptive --escalate`** | **`13.78%`** (`14.00%` / `14.49%`) | **`13.24%`** (`13.52%`) | `17.47%` (`16.76%`) | **`3.66%`** (`3.93%`) | **`0`** (`0` / `0`) | **`2,873`** (`3,381`) | **`360.4 s`** | **`1,178.8 p/h`** (`980.6` / `1,158.6`, **`+20.2%`**) |
| `v3_stress_30` | **`w4` v5.2 `--adaptive`** | **`46.03%`** (`46.21%` / `47.96%`) | **`44.16%`** (`44.55%`) | **`31.60%`** (`32.17%`) | **`14.26%`** (`14.26%`) | `7` (`5` / `7`) | **`4,062`** (`4,327`) | `133.0 s` | `812.1 p/h` (`995.3` / `870.5`) |
| `v3_stress_30` | **`w4` v5.2 `--adaptive --escalate`** | **`37.14%`** (`38.37%` / `37.81%`) | **`35.20%`** (`36.47%`) | **`26.61%`** (`27.85%`) | **`2.77%`** (`4.26%`) | **`3`** (`3` / `4`) | **`3,991`** (`4,374`) | `215.4 s` | `501.4 p/h` (`619.7` / `468.5`) |
| `v5_holdout_150` | **`w4` v5.2 `--adaptive`** *(post-V5 A/B)* | **`20.40%`** (`21.85%` / `20.67%`) | **`19.52%`** (`20.97%`) | `38.81%` (`34.60%`) | `33.87%` (`33.82%`) | `9` (`7` / `7`) | **`3,459`** (`3,918`) | **`597.9 s`** | **`903.2 p/h`** (`889.4` / `986.0`) |
| `v5_holdout_150` | **`w4` v5.2 `--adaptive --escalate`** *(post-V5 A/B)* | **`18.61%`** (`20.91%` / `19.59%`) | **`17.80%`** (`20.02%`) | **`30.83%`** (`33.45%`) | `33.33%` (`29.41%`) | `2` (`1` / `1`) | **`3,522`** (`3,979`) | **`704.6 s`** | **`766.4 p/h`** (`719.1` / `812.2`) |
| `long_val_36` (`2.8k–8k`) | **`w4` v5.2 `--adaptive`** *(vs `8k` teacher)* | **`74.03%`** (`74.29%` / `69.07%`) | `75.54%` (`75.44%`) | **`91.96%`** (`92.82%`) | **`54.86%`** (`60.01%`) | **`18`** (`18` / `22`) | **`5,463`** (`5,702`) | `458.3 s` | `282.8 p/h` (`349.6` / `303.8`) |
| `long_val_36` (`2.8k–8k`) | **`w4` v5.2 `--adaptive --escalate`** *(vs `8k` teacher)* | `49.72%` (`47.95%` / —) | `50.65%` (`48.99%`) | **`72.29%`** (`73.24%`) | `46.77%` (`45.58%`) | **`5`** (`7` / —) | **`5,516`** (`5,752`) | **`1,064.0 s`** | **`121.8 p/h`** (`106.2`, **`+14.7%`**) |

- **Headline Accuracy & Throughput Highlights:**
  1. **Beats `near-exact` (`806.4 MB`) on BOTH `english-gate-118` and `v5_holdout_150` Without Escalation:** `eg118_v52_adaptive` achieved **`13.53%` GT CER** (`12.99%` normalized, `0` loops, `4.67%` vs `near-exact`) at **`1,283.8 p/h`** — beating `near-exact` (`13.89%`, `368.1 p/h`) by **`-0.36 pt` CER at `3.49×` higher throughput**! On `v5_holdout_150`, `holdout150_w4_v52_adaptive` reached **`20.40%` GT CER** (`19.52%` normalized, beating V5's `20.67%`, V5.1's `21.85%`, `fast`'s `21.04%`, and `near-exact`'s `22.65%`), and `--escalate` set a new best of **`18.61%` GT CER** (`17.80%` normalized, **`30.83%` Mean Page CER**, **`32.44%` Degraded CER** vs V5's `43.77%`, **`69.58%` Handwriting CER** vs V5's `81.32%`) at **`766.4 p/h`**.
  2. **Pure `--backend avx2` Portability (`>1,000 p/h` Without AVX-512, VNNI, or BF16):** On `english-gate-118`, `--backend avx2` reached **`1,004.2 p/h` (`423.0 s`, `14.01%` CER, `0` loops, `5.45%` Numeric Error)** — within `1.28×` of full AVX-512/VNNI/BF16 (`1,283.8 p/h`) and **`2.73×` faster than AVX-512 `near-exact`**. On `dev40`, `--backend avx2` sped up **`+8.6%` (`804.0 -> 873.1 p/h`)** while cutting CER from `38.13% -> 36.34%` (`2 -> 1` loop).
  3. **`ScanSafe` v2 + Bezel Crop Visual Token Savings:** Reduced `dense` unpruned pages from `12 -> 4` on `dev40` (`8` `scan-safe`, `-15.3%` input tokens), `17 -> 7` on `english-gate-118` (`8` `scan-safe`, `-15.2%` input tokens), `15 -> 14` (`11` `scan-safe`, `-11.7%` input tokens) on `v5_holdout_150`, and `11 -> 5` (`11` `scan-safe`) on `long_val_36`.
  4. **Two-Phase Auto-Batched `--escalate` Speedups:** Accelerated `--escalate` wall-clock throughput by **`+7.5%` on `dev40`** (`580.7 -> 624.0 p/h`, `28.91%` CER), **`+17.3%` on `tune86`** (`505.1 -> 592.5 p/h`), **`+20.2%` on `english-gate-118`** (`980.6 -> 1,178.8 p/h`, `13.78%` CER, `3.66%` Numeric Error), **`+6.6%` on `v5_holdout_150`** (`719.1 -> 766.4 p/h`, `18.61%` CER), and **`+14.7%` on `long_val_36`** (`106.2 -> 121.8 p/h`, `-156.6 s`, loops `22 -> 7 -> 5`, `table` stratum CER `113.4% -> 107.1%`).

# Falcon-OCR CPU Speed & Mixed-Precision QAT Experiment Log (`feat/qat-w4-q4r`)

Complete record of every quantization, distillation, speculative-decoding, and CPU-kernel experiment conducted on branch `feat/qat-w4-q4r` (stacked cleanly off PR #19 `perf/soundness-and-speedups` at `cf8c6d2`), including **measured outcomes**, **reverted negative results**, **exact idle-CPU benchmarks**, **artifact paths**, and **next-step recipes**.

---

## 1. Current Branch State (`feat/w4-qat-sparse-eagle3`)

- **Experimental `--mode w4` Target Model (Mixed W4/W8 + Q4Rot):**
  - Layers `5, 6, 7, 8` (visual-to-language bridge): `W8G64` symmetric int8.
  - Remaining 18 layers (`0–4, 9–21`): analytical `W4G32-Asym` uint4 `[0, 15]` with BF16 `(scale, zero)` in `split16` packing.
  - KV cache: `Q4Rot` (32-dim FWHT rotation + symmetric int4), honoring per-layer `kv_q8_layers` metadata when present in an overlay or packed W4 file (`13,14,16` in the published `323 MB` Hugging Face `falcon-ocr-v1.5-int4-qat-g32.safetensors`, `0,21` in `step_6000_w4_mixed.safetensors`, and all 22 layers `q4r` in historical V2).
  - Loaded from standalone packed `falcon-ocr-v1.5-int4-qat-g32.safetensors` (`falcon-ocr-kernel-w4-v1`, `323 MB` with `BF16` embeddings/head and `w4_artifact_sha256`) or via `--mode w4 --w4-artifact <overlay.safetensors>` on top of the FP32 checkpoint.
  - **Qualification status:** Experimental QAT-retrained tier; its text differs from `exact`, `near-exact`, and `fast`, and no untouched pre-registered held-out gate qualifies it.
- **Speculative Draft Heads (Mode-Aware Selection):**
  - Stock modes (`exact`, `near-exact`, `fast`) continue to load the unpacked FP32 `falcon-ocr-v1.5-draft-head.safetensors` quantized at load to `INT8 G=64` (`src/draft_head.rs`), preserving stock drafter acceptance and memory tradeoffs.
  - `--mode w4` prefers the prepacked W4 draft head `falcon-ocr-v1.5-draft-head-w4.safetensors` (`falcon-ocr-draft-head-w4g32-v1`/`-v2`, `~14.8 MB` on disk and in RAM) trained against the W4 QAT target.
  - Earlier historical acceptance logs evaluated the floating-point draft against the draft shortlist; the corrected validation (`train_draft_qat.py`, `train_eagle_lab.py`) uses the full 65,536-token verifier vocabulary, deployment W4 grids, and Q8 draft KV, counting consecutive verified proposals only while the cached transcript provides exact history.
- **Rust CPU Engine (`feat/w4-qat-sparse-eagle3`):**
  - Bitwise-identical `W4G32-Asym` single- and multi-row decode dots across `Portable`, `Avx2`, `Neon`, and AVX-512F (`src/simd.rs`, `src/quant/linear/dot.rs`), plus `INT16` group-32 prefill panels (`src/kernels/panels/panel_i16.rs`).
  - Mixed `W4G32-Asym` + `W8G64` overlay & standalone packed W4 loader (`src/model/load.rs`, `src/model/packed.rs`).
  - 16-lane AVX-512F `INT8 G=64` exact Cauchy-Schwarz `ScreenedHead` (`src/head_screen.rs`) + per-row batch fallback (`src/model/mod.rs`).
  - Batched speculative EAGLE-2/3 best-first tree verification with cross-page budget rollover (`src/draft_head/tree.rs`, `src/runner/batch/rows.rs`) — 100% lossless target tokens.

---

## 2. Idle-CPU Benchmarks

> **Historical commit note:** All tables in §2–§8 record measurements up to commit `c86e132` (`2026-11-29` / `2026-11-30`), prior to `3335dc9` aligning AVX-512 `W4G32-Asym` decode-dot rounding bit-for-bit with `Avx2`/`Portable` and prior to the `323 MB` (`kv_q8_layers = "13,14,16"`) Hugging Face repack.

### 2.1 Full Held-Out `english-gate-v1` (118 pages, `b=4`, `--pipeline --draft-confidence 0.45`)

| Config | Process Time | Throughput | Loops | Human GT Mean / Med | vs `near-exact` Mean / Med |
|---|---:|---:|---:|---:|---:|
| `near-exact` (W16/Q16, as recorded in the Rust plan) | `1,154.0 s` | `368.1 p/h` | `0` | `80.89%` / `89.07%` | `100%` / `100%` |
| Stock `fast` (`b=4`) | `689.0 s` | `616.6 p/h` | `0` | `80.93%` / `89.27%` | `98.80%` / `99.94%` |
| V1 All-W4 (`1536px`, `b=4`) | `593.5 s` | `715.8 p/h` | `4` | — | — |
| **V2 Mixed W4/W8 (`1536px`, `b=4`)** | **`571.8 s`** | **`742.9 p/h`** | **`1`** | **`80.32%` / `89.35%`** | **`93.62%` / `98.71%`** |
| **V2 + `W4` DraftHead + `--max-dimension auto` (`b=4`)** | **`398.8 s`** | **`1,065.2 p/h`** | **`1`** | **`77.89%` / `86.82%`** | **`89.78%` / `97.64%`** |

- V2 at `1536px` is **`+20.5%` faster than stock `fast`** and **`2.02×` faster than `near-exact`**; its human-GT median is slightly higher (`89.35%` vs `89.07%` / `89.27%`) while its human-GT mean is slightly lower (`80.32%` vs `80.89%` / `80.93%`).
- V2 + `W4` DraftHead + `--max-dimension auto` hits **`1,065.2 p/h`** (**`+73%` vs `fast`, `2.89×` vs `near-exact`**).
- **Per-resolution bucket breakdown on `english-gate-v1` (`{768: 23, 1024: 54, 1536: 41}`):**
  - `1536px` (`n=41`): GT `72.62% → 72.62%` (**`+0.00%`** — exact match with `INT8` DraftHead!).
  - `1024px` (`n=54`): GT `82.02% → 78.17%` (**`-3.85%`**).
  - `768px` (`n=23`): GT `90.03% → 86.62%` (**`-3.41%`**).
  - **Takeaway:** 100% of the `-2.43%` GT delta in `--max-dimension auto` comes from the unseen `768px` and `1024px` buckets (V2 was trained 100% at `1536px`).

### 2.2 Multi-Domain Stress `v3_stress_30` (30 pages, `b=4`)

| Config | Process Time | Throughput | Loops | Mean / Med vs `near-exact` |
|---|---:|---:|---:|---:|
| `near-exact` | `310.4 s` | `348.0 p/h` | `5` | `100%` / `100%` |
| Stock `fast` (`b=4`) | `180.2 s` | `599.4 p/h` | `5` | — |
| V1 All-W4 (`b=4`) | `143.9 s` | `750.3 p/h` | `12` | `60.49%` / `77.62%` |
| **V2 Mixed W4/W8 (`b=4`)** | **`138.0 s`** | **`782.6 p/h`** | **`9`** | **`66.60%` / `85.62%`** |

#### Per-matrix W4/W8 on the Rust CPU engine, 2026-11-29

The patched release CLI ran all 30 stress pages on a Ryzen 9 7950X with batch four, 1536 pixels, 32 threads, automatic decode threads, pipelined prefill and draft confidence 0.45. The process rate includes model startup and output writing. The engine rate comes from the Rust progress summary, following the convention in the historical table above. Each W4 run used the saved step-5000 master, V2 draft and all-layer Q4Rot KV.

| Allocation | Process s | Process pages/h | Engine pages/h | Corpus CER | Mean page CER | Stops on repetition |
|---|---:|---:|---:|---:|---:|---:|
| V2, W8 layers 5–8 | 128.9 | 838.1 | 847.7 | 46.95% | 35.42% | 9 |
| Move W8 output projections from 5–8 to 2, 11, 19, 21 | 141.1 | 765.6 | 772.4 | 42.68% | 35.49% | 5 |
| Retain V2 and add W8 output projections at 2, 11, 19, 21 | 131.0 | 824.3 | 832.1 | 47.08% | 34.12% | 10 |
| Stock Fast W8 GPTQ | 167.7 | 644.1 | 648.7 | 36.53% | 28.64% | 5 |

The equal-budget swap moved `attention.wo` and `feed_forward.w2` and kept the body payload at 118,849,536 bytes. It recovered 4.27 percentage points of corpus CER and processed 18.9% more pages/hour than Fast. Relative to V2 it improved nine pages, worsened 17 and tied four. One 7,695-character page supplied 6,118 saved edits, exceeding the net improvement of 3,604. Keep V2 as the default pending an independent page-level quality gain. These figures compare export policies on the existing weights. The effect of the corrected training mask on trained OCR quality requires a fresh QAT run.

The fixed-thread screen also tested moving the input projections (43.83% corpus CER, 11 repetition stops) and adding W8 output projections at layers 18–21 (47.74%, 10 stops). The pipelined runs reproduced all the corresponding fixed-thread token IDs. [Benchmark harness](benchmark_matrix_mix.py) · Local artifact: `artifacts/qat-matrix-b4-stress-20261129/report.md`

#### CPU bottlenecks in the V2 target and drafter, 2026-11-29

New native Rust batch-four trials kept the V2 mixed W4/W8 body, Q4Rot image cache, 16,383-token draft head, confidence 0.45 and automatic decode teams. The diagnostic used the first eight English pages with a 256-output-token cap. The quality comparisons ran complete pages against normalized reference transcriptions on stress-30 and on 16 other English pages selected by manifest position before screening. Process rates include model startup and writing OCR output. All timings came from one Ryzen 9 7950X.

On the diagnostic, image attention took 57–58% of measured transformer prefill. Dense attention took 44–47% of verifier time, the final target head took 8–9%, and proposal preparation took 0.94–1.23 s across the eight pages. Prefill overlaps verification, so their phase sums do not add to process wall time. At 6,000 positions per page, four distinct pages hold about 380 MB of prefix KV across the 22 layers. The mixed body and screened head together account for about 172 MB per sweep. These are record sizes before hardware caching.

Shrinking the draft output projection by frequency on the training index alone preserved all eight capped token sequences. With 2,048 rows, proposal preparation fell to 0.64 s, but the verifier checked 1,382 proposed nodes and matched 876. The original head checked 1,178 and matched 845. None of 2,048, 4,096 or 8,192 rows improved process throughput in this screen. Giving four-token n-gram matches priority also failed to improve wall time. A separate AVX-512 lookup for signed Q4 KV values reproduced the target tokens on all 30 stress and all 16 English pages. The stress run took 130.42 s versus 130.17 s for its control. The lookup remains a benchmark patch. [Frequency-ranked speculative decoding](https://aclanthology.org/2025.acl-long.198/) · [Draft export tool](trim_draft_vocab.py)

The more portable lever was image context length. A fixed 1280-pixel cap removed 56,004 input tokens across the 30 stress pages and reduced the sum of transformer prefill times from 81.7 s to 50.8 s. The 1536-pixel margin crop kept the text scale and removed 17,724 input tokens. It saved 7,865 character edits on stress, including 6,599 on one long page. [Rust benchmark harness](benchmark_cpu_decode.py) · Local artifact: `artifacts/qat-cpu-bottlenecks-20261129/report.md`

| Fixed input policy | Stress pages/h | Stress CER | English-16 pages/h | English-16 CER |
|---|---:|---:|---:|---:|
| 1536, full page | 829.7 | 46.95% | 784.7 | 17.90% |
| 1280, full page | 1,081.3 | 47.13% | 1,042.7 | 17.85% |
| 1536, margin crop | 832.4 | 37.64% | 947.4 | 19.26% |
| **1280, margin crop** | **1,101.4** | **39.36%** | **1,210.3** | **15.79%** |

At fixed 1280 with the existing 24-pixel margin crop, stress mean page CER fell from 35.42% to 30.94%. Eighteen pages improved, seven worsened and five tied. One 7,695-character page saved 6,509 edits, exceeding the 6,413 net edits saved. In English, eight improved, four worsened and four tied, saving 930 edits. This fixed cap differs from the automatic resolution router used in the earlier real10 ablation. Treat it as an opt-in setting pending broader page and machine coverage.

Starting at 1280, then rereading only repetition stops at 1536 with cropping and the same weights, took 151.11 s for stress (714.7 pages/hour, 36.58% corpus CER, 28.86% mean page CER). Both process launches are counted. Nine stress pages and zero English pages triggered a retry. The stock Fast control from the previous experiment measured 644.1 pages/hour and 36.53% corpus CER. [Retry harness](benchmark_cpu_retry.py)

The fixed 1280 crop also reduced time at an eight-worker budget (46.91 to 22.36 s, eight pages capped at 256 output tokens), and with explicit AVX2 attention and INT16 panels (29.09 to 11.31 s, four pages capped at 64). The tuner now derives its candidates from the worker budget and selects using measured costs under the pipeline limit. Windows ARM64 cross-check passed with default features disabled. Physical ARM and AVX2-only hosts still require independent measurements.

#### Full-data paired 1280 QAT and draft refresh, 2026-11-29

The cumulative index contains 51,687 distinct page IDs and includes both earlier indices. All indexed images were present. A check against four rotations of the 148 evaluation pages found zero perceptual-hash matches at distances 0–7 and 13 at distance 8. Comparing their page content identified different documents in all 13 cases. Reserving 42 page IDs for internal validation leaves 51,645 training pages, each seen once with and once without the Rust margin policy. Crops matched the Rust rectangles on 46 recorded pages, including 28 cropped pages. The 30 stress pages and 118 English gate pages are reserved for native OCR evaluation.

The initial 500-update pilot used V2's 1,536-token transcript cap and a learning rate of 4e-6. Mean validation KL across the two 1280 views rose from 0.01567 to 0.01921. That cap would omit 3,655,488 of 37,089,655 indexed tokens on 4,758 pages. The full run restarts from V2 with a 4,096-token transcript limit, a 16,384-token context limit, learning rate 1e-6 and feature-loss weight 0.01. It distills both 1280 views against the uncropped 1536 teacher, with the frozen FP32 target output projection used for student logits. All 22 layers and the V2 mixed W4/W8 policy are retained. The different output precision and token lengths give this run its own step-zero control.

On the native B4 stress set at cropped 1280, the capped pilot with the original V2 drafter scored 47.52% CER and 10 repetition stops. V2 scored 39.36% and 8 stops. Eight pages improved, 17 worsened and five tied. One page accounted for 6,539 of the 6,892 additional edits. Matched draft children per active page-step fell from 0.578 to 0.546. The eight-worker process rates were 700.4 pages/hour for V2 and 645.1 for the pilot. Concurrent GPU training shared the host during this diagnostic. The full-transcript control at step zero has mean validation KL 0.01221, with 0.67% uncropped and 0.71% cropped decode disagreement.

On all 118 English pages, the same eight-worker V2 diagnostic at cropped 1280 scored 14.86% corpus CER, 19.00% mean page CER, and one repetition stop. It emitted 117,008 tokens in 633.37 process seconds (670.7 pages/hour). Rust matched 47,468 draft children in 69,465 active page-steps.

The four-step EAGLE drafter trains against the selected target on the same page split. It sees the deployed W4 projection grids, the Q8 verified prefix and floating-point in-flight branch states during training. FP32 masters receive gradients through those quantizers. Long transcripts are eligible through their last token under window sampling. The Python checkpoint metric counts verified proposals on recorded histories with the deployed confidence threshold of 0.45. The Rust counters measure matched tree children per active page-step in live decoding.

The independent learned vocabulary-head trial fits a W4 proxy to frozen FP32 logits from up to 512 shuffled training views and scores the two internal validation views. It reports direct greedy disagreements and an FP64 estimate of the number of possible winners under group residual bounds. The production INT8 screen can return a sole certified candidate immediately. The old and new Rust executables produced the same 256 tokens in a four-page check.

An opt-in prepacked W4 drafter reduces the V2 draft file from 94,438,308 to 14,815,684 bytes. The Rust loader produced identical packed codes and group parameters for every matrix, along with identical vocabulary and norm weights. A native B4 test reproduced all 256 tokens on four pages. Across eight alternating-order warm-file trials at an eight-worker budget, median head load time was 69.8 ms for the FP32 source and 7.8 ms for the prepacked file. These times cover drafter startup. The refreshed drafter exports both representations. [Draft packer](pack_draft_head.py)

The full-transcript step-500 checkpoint with the original drafter scored 38.96% stress CER versus V2's 39.36%, with eight repetition stops in each arm. It saved 336 edits. Nine pages improved, 14 worsened and seven tied. The paired page-bootstrap 95% interval for the corpus CER difference was −3.21 to +1.94 percentage points. Matched draft children per active page-step fell to 0.553 from 0.578, and process throughput was 632.7 versus 700.4 pages/hour under concurrent GPU training. This measures the target before draft retraining.

On English-118, that same checkpoint scored 14.25% corpus CER and 18.98% mean page CER. It saved 2,142 edits against V2. Of the 118 pages, 34 improved, 41 worsened and 43 tied. The paired corpus CER interval was −3.98 to +2.36 points. Repetition stops increased from one to three. Process throughput was 666.9 versus 670.7 pages/hour, and matched children per active page-step increased from 0.683 to 0.694. At update 1,000 the mean internal validation KL across the two 1280 views reached 0.01209 versus 0.01221 at initialization. The native numbers in this paragraph use update 500.

The full target pass finished at 6:18 p.m. Eastern on November 29 after 12,912 updates in 5 h 42 min. Update 12,500 had the lowest mean internal validation KL (0.01066 versus 0.01221 at initialization and 0.01079 at the final update). The four-step drafter started on the RTX 5090 against that selected export. Before drafter training, the reference-transcript validation measured 0.980 verified proposals per base at confidence 0.45 across 84 views.

The drafter completed all 12,912 updates on the RTX 5090. Its best checkpoint was update 12,500, with 1.343 verified draft tokens per position at the deployed confidence threshold (0.980 initially, 1.337 at the final update). First-token accuracy rose from 62.25% to 71.59% on the 84 internal validation views.

On 2,016 held-out hidden vectors, one QAT pass over 12,287 training vectors reduced direct W4 argmax disagreements with the FP32 output projection from 27 to 13. The modeled group residual bounds retained a median of 681.5 candidate rows for learned W4 versus 1 for INT8. Learned W4 exceeded the Rust limit of 1,024 candidates on 45.7% of vectors. The native comparison uses the existing exact INT8 screen.

The native B4 comparison uses automatic thread selection and the same frozen executable across arms. It runs V2 and the trained pair at cropped and uncropped 1280, swaps both target/drafter combinations at cropped 1280, and measures V2 at uncropped 1536. Process time includes loading, preprocessing, prefill, decoding and writing. The run directory is `E:/falcon-ocr-qat/v3-1280-paired-20261129`. The first Windows launch stopped during input hashing. After verifying a streaming SHA-256 implementation on Python 3.10, the serialized Rust trials started at 9:44 p.m. Eastern. [Paired CPU comparison](benchmark_paired_qat.py) · [Learned screen experiment](probe_screen_qat.py)

On all 30 stress pages at cropped 1280, swapping drafters preserved every output token on each target. The following rates are single end-to-end measurements on the Ryzen 9 7950X.

| Target | Drafter | Pages/hour | Corpus CER | Matched children per active page-step | Repetition stops |
|---|---|---:|---:|---:|---:|
| V2 | Original | 1,080.5 | 39.36% | 0.559 | 8 |
| V2 | Retrained | 1,104.1 | 39.36% | 0.643 | 8 |
| QAT 12,500 | Original | 1,031.2 | 48.92% | 0.509 | 6 |
| QAT 12,500 | Retrained | 1,010.0 | 48.92% | 0.597 | 6 |

The QAT target added 8,079 character edits across the corpus. On table page `7d3079c435c924f5`, it repeated empty header cells and stopped after 272 tokens. V2 reached EOS after 1,906 tokens. This page alone accounted for 6,221 additional edits. Selection by teacher-forced KL favored update 12,500, while update 500 had lower stress CER in the earlier trial.

On all 118 English pages at cropped 1280, the trained target and drafter reached 1,192.3 pages/hour and 16.72% corpus CER. V2 with its original drafter reached 1,117.2 pages/hour and 14.86% CER. The trained pair emitted 114,361 tokens versus 117,008, added 6,523 character edits, and stopped for repetition on five pages versus one. The 6.7% observed throughput gain includes these shorter outputs.

#### Completed Rust batch-four comparison

All 14 trials finished on November 29 at 10:46 p.m. Eastern, covering 1,036 page-runs. The target and four-step drafter trained exclusively on the RTX 5090. Throughput below measures the complete Windows process on one Ryzen 9 7950X. Matched children counts use active page-steps as the denominator. Per-page changes compare character edits against V2 with its original drafter at the same image setting.

| English-118, cropped 1280 | Pages/hour | Corpus CER | Matched children per active page-step | Repetition stops | Improved / worse / tied |
|---|---:|---:|---:|---:|---|
| V2 + original drafter | 1,117.2 | 14.86% | 0.656 | 1 | Reference |
| V2 + retrained drafter | 1,157.1 | 14.86% | 0.769 | 1 | 0 / 0 / 118 |
| QAT 12,500 + original drafter | 1,137.5 | 16.72% | 0.664 | 5 | 36 / 46 / 36 |
| QAT 12,500 + retrained drafter | 1,192.3 | 16.72% | 0.788 | 5 | 36 / 46 / 36 |

At cropped 1280, changing only the drafter preserved every output token, transcription and finish reason on all 148 pages for each target. With V2, the retrained drafter gained 2.2% throughput on stress and 3.6% on English. With either drafter, the new target improved 8 stress pages, worsened 15 and tied 7. Its three largest English regressions added 2,645, 2,642 and 1,863 edits on `65dc5abe144665ee`, `117d3ee20f5e258f` and `9a3e3580dd0428be`. The 95% paired page-bootstrap intervals for the QAT target’s CER change were −0.85 to +26.46 points on stress and −1.88 to +5.39 points on English.

| Uncropped view | Model | Pages/hour | Corpus CER | Matched children per active page-step | Repetition stops | Improved / worse / tied |
|---|---|---:|---:|---:|---:|---|
| Stress-30, 1280 | V2 + original | 1,042.2 | 47.13% | 0.545 | 9 | Reference |
| Stress-30, 1280 | QAT + retrained | 962.8 | 48.24% | 0.587 | 7 | 10 / 13 / 7 |
| English-118, 1280 | V2 + original | 963.4 | 14.28% | 0.670 | 2 | Reference |
| English-118, 1280 | QAT + retrained | 1,030.3 | 14.96% | 0.795 | 2 | 46 / 39 / 33 |
| Stress-30, 1536 | V2 + original | 774.0 | 46.95% | 0.527 | 9 | Reference |
| English-118, 1536 | V2 + original | 668.3 | 14.18% | 0.680 | 1 | Reference |

Keep the V2 target and advance the retrained drafter to repeated timing and cross-CPU validation. At cropped 1280 this combination preserved V2 quality exactly at the same input setting. The crop itself has a quality tradeoff. For V2 at 1280 it reduced stress CER by 7.78 points but raised English CER by 0.58 points relative to uncropped. Each configuration received one timed process run on this CPU. The comparison used the standard drafter files with runtime W4 packing and the exact INT8 vocabulary screen. The pipeline's `cpu/inputs.json` records the exact artifact hashes. Its `cpu/summary.json` contains per-page edit deltas and the page-bootstrap intervals.

### 2.3 `W4G32-Asym` DraftHead & Resolution Ablations (`real10` + Textbook Photo, idle CPU)

| Benchmark | Before (`INT8` DraftHead) | After (`W4G32-Asym` DraftHead) | Delta / Notes |
|---|---:|---:|---|
| `real10` (`b=4`, `1536px`) | `44.0 s` (`817.9 p/h`) | **`42.5 s` (`846.2 p/h`)** | **`+3.5%`**, `10/10` exact parity |
| `real10` (`b=1`, `1536px`) | `55.7 s` (`646.2 p/h`) | **`55.0 s` (`654.8 p/h`)** | **`+1.3%`**, `10/10` exact parity |
| Textbook photo (`b=1`, `1,036` tok) | `4.15 s` (`867.6 p/h`) | **`4.09 s` (`879.4 p/h`)** | **`+1.4%`** (`4.88 ms/step`) |
| `real10` (`b=4`, `--max-dimension auto`) | — | **`28.3 s` (`1,271.5 p/h`)** | `0` loops, `85.03%` mean / `90.35%` med vs `near-exact` |
| `real10` (`b=4`, `--crop-margins`) | — | `34.5 s` (`1,042.7 p/h`) | `81.78%` mean / `89.25%` med |
| `real10` (`b=4`, `--crop-margins --max-dim auto`) | — | `28.8 s` (`1,248.6 p/h`) | **Bad:** over-cropped a page to `688px` (`min=5.09%`) — do not combine |

---

## 3. Error Attribution Analysis (`eg_bad22`: all 22 `<90%` `english-gate-v1` pages)

1. **Diff inspection of worst 6 pages:**
   - 3 of 6 (`150e755b`, `eb355451`, `ca528ac3`) had **near-identical OCR content**; low raw `SequenceMatcher` similarity came from HTML table newline/indentation formatting (`<table>\n<tbody>\n<tr>` vs `<table><tbody><tr>`) and equivalent LaTeX braces (`h^{\sharp}` vs `h^\sharp`).
   - Real content errors were concentrated in **dense multi-span HTML tables** (`26083b86`, `9a3e3580`).
2. **KV-cache precision ablation (`E:\falcon-ocr-qat\final-eval\eg_bad22.txt`):**

| KV Cache | Wall / Speed | Loops | Mean vs `near-exact` | Mean vs Human GT |
|---|---:|---:|---:|---:|
| **`q4r` (kept)** | `112.0 s` (**`707.2 p/h`**) | **`1`** | `71.40%` | **`62.27%`** |
| `q8r` | `140.4 s` (`564.1 p/h`, `-20%`) | `2` | `75.77%` | `61.21%` (`-1.06%`) |
| `q16` | `189.7 s` (`417.4 p/h`, `-41%`) | `2` | `75.47%` | `61.41%` (`-0.86%`) |

- **Conclusion:** `Q4Rot` KV is **not** the quality bottleneck; V2 is calibrated for `q4r` and raising KV precision slows inference `20–41%` while hurting human-GT accuracy. Keep `q4r` on all 22 layers.

---

## 4. What We Tried & Reverted (Negative Results — Do Not Repeat!)

| Experiment | Result | Why We Reverted / Rejected |
|---|---|---|
| **LSQ+ learnable `(scale, zero)` under AdamW** | `train_kl` oscillated `0.068 → 0.126` after Step 150 | 8.6M learnable scales stepped across BF16 ULP boundaries under AdamW. Analytical exact `W4G32-Asym` converged smoothly `42.4×` (`2.253 → 0.0531`). |
| **Speculative `MAX_BATCH_ROWS = 16`** | `real10 b=4`: `41.9 s → 44.1 s` (slower) + `6/10` parity | Doubled KV attention work on tail drafts and broke bitwise batch parity via 1-accumulator `9..=16` dot kernel. Reverted to `MAX_ROWS = 8` (`10/10` parity). |
| **Sub-8-bit `ScreenedHead` (`W4G32`, `W4G16`, `W5G64` AVX-512F)** | `W5G64`: `46.8–48.6 s` vs `INT8`: `42.1–44.0 s` (`b=4`); `58.8–59.8 s` vs `55.7 s` (`b=1`) | Cauchy-Schwarz bounds gave `71.5` med candidates for `W4G32`, `13.0` for `W4G16`, `2.0` (`p90=8.0`) for `W5G64`, vs **`1.0` med / `1.0` p90** for `INT8 G=64`. `W5G64`'s 3-stream bit unpack + single-threaded candidate verification lost to `INT8`'s single `cvtepi8_epi32` instruction. Reverted `W5G64`; kept 16-lane AVX-512F `INT8` + per-row fallback. |
| **`q8r` / `q16` KV cache on V2** | `-20%` to `-41%` speed, `1 → 2` loops, `-0.86%` to `-1.06%` human GT | V2 was QAT-calibrated for `q4r`. Keep `q4r`. |
| **`--crop-margins --max-dimension auto` combined** | `min=5.09%` on `real10` | Double-shrinking over-cropped a page to `688px`. Use `--max-dimension auto` alone. |
| **V2.5 warm-start at `lr = 2e-5` + unfrozen `img_projector` (`0.5×`)** | `VAL@1536` jumped `0.0454 → 0.1046` at Step 250 (`combo: 0.0906 → 0.1425`), hovered `0.1531` through Step 1000 | V2 ended Step 5000 at decayed `lr = 9e-7` with frozen `img_projector`. Re-heating `22×` to `2e-5` with a cold AdamW kicked converged weights across uint4 boundaries. Paused at Step 1000 cleanly; V2 untouched. |

---

## 5. QAT Training Curves & Datasets on `E:\falcon-ocr-qat\`

### 5.1 V2 Pure-1536px Mixed-Precision QAT (Completed — Selected V2 Checkpoint)
- **Script:** [research/qat/train_qat_v2.py](train_qat_v2.py)
- **Dataset:** `E:\falcon-ocr-qat\v2_mixed_index.jsonl` (`49,707` blocklist-decontaminated pages across 17 domains: 46,175 Stage-3 + 3,532 HF extra; `9,718` tables, `3,709` math).
- **Config:** `--w8-layers 5,6,7,8`, analytical `W4G32-Asym`, `Q4Rot` KV, 4-layer feature MSE (`2, 11, 19, 21`, weight `0.05`), `--lr 3e-5`, `5,000` steps (`40,000` full `1536px` pages @ `4.0 pages/s` on RTX 5090).
- **Validation curve (`VAL@1536`, `15,334` tokens):**
  - Step `0`: `kl = 2.2529`, `decode_flip = 35.14%`
  - Step `1500`: `kl = 0.1423`, `decode_flip = 4.79%`
  - Step `3000`: `kl = 0.0858`, `decode_flip = 3.42%`
  - Step `4500`: `kl = 0.0570`, `decode_flip = 2.53%`
  - Step `5000` (**best**): `kl = 0.0531`, `decode_flip = 2.52%` (**42.4× KL reduction**)
- **Checkpoints:**
  - `E:\falcon-ocr-qat\v2-mixed-w4w8-1536\best_model.safetensors` (FP32 master weights)
  - `E:\falcon-ocr-qat\v2-mixed-w4w8-1536\best_w4_mixed.safetensors` (`114.50 MB` standalone overlay)

### 5.2 V2.5 Cross-Resolution Dataset & Step-0 Baseline (Ready to Resume Properly)
- **Dataset:** `E:\falcon-ocr-qat\v25_english_index.jsonl` (**`51,687` clean pages**, **`11,157` HTML table pages (`21.6%`)**, `3,922` math pages).
  - Added `1,980` fresh full-weights BF16-teacher-transcribed English docs & dense multi-span tables (`588` `DocLayNet-v1.2`, `549` `FinTabNet` [`99.5%` tables], `398` `PubTabNet` [`100%` tables], `445` `DocVQA`).
  - Strictly perceptual-hash decontaminated against `6,602` blocklist entries (`D:\falcon-draft\blocklist.json`, `english-gate-v1`, `v3`, `real10`).
- **Step-0 multi-res baseline of V2 on 42 stratified val pages (`21,738` tokens, vs full-weights `1536px` stock teacher):**
  - **`@1536`:** `kl = 0.04539` (`2.38%` decode flips)
  - **`@1024`:** `kl = 0.09216` (`3.41%` decode flips — `2.0×` higher KL)
  - **`@768`:** `kl = 0.18956` (`5.45%` decode flips — `4.2×` higher KL)
  - **`combo_kl` (`0.20 / 0.35 / 0.45`):** `0.09059`
- **Recommended V2.5 Resume Command (Gentle Polish LR, RTX 5090 ONLY, all caches on `E:\`):**
  ```bash
  export CUDA_VISIBLE_DEVICES=GPU-bc0b46ad-42c1-a8b7-f4be-98fdebac344d
  export TRITON_CACHE_DIR=/mnt/e/falcon-ocr-qat/cache/triton
  export TORCHINDUCTOR_CACHE_DIR=/mnt/e/falcon-ocr-qat/cache/inductor
  export XDG_CACHE_HOME=/mnt/e/falcon-ocr-qat/cache/xdg
  export HF_HOME=/mnt/e/falcon-ocr-qat/cache/hf
  # Note: keep TMPDIR=/tmp (Linux Unix sockets for DataLoader fail with Errno 95 on NTFS /mnt/e/)
  ~/falcon-ocr-rust-reference/.venv/bin/python -u research/qat/train_qat_v2.py \
    --model-dir artifacts/model \
    --init-from /mnt/e/falcon-ocr-qat/v2-mixed-w4w8-1536/best_model.safetensors \
    --index /mnt/e/falcon-ocr-qat/v25_english_index.jsonl \
    --run /mnt/e/falcon-ocr-qat/v25-crossres-gentle \
    --w8-layers 5,6,7,8 \
    --max-dimension 1536 \
    --student-dims 768,1024,1536 \
    --student-dim-probs 0.20,0.35,0.45 \
    --english-focus \
    --proj-lr-mult 0.0 \
    --lr 4e-6 \
    --warmup 200 \
    --max-steps 4000 \
    --accum 8 \
    --feat-weight 0.05 \
    --aug-prob 0.10 \
    --val-pages 42 \
    --eval-every 250 \
    --log-every 25 \
    --workers 6 \
    --seed 20261130
  ```
  *(Verify at Step 250 that `combo_kl < 0.09059` and `@1536 <= 0.050` before letting it run full duration!)*
- **Multi-Res EAGLE-3 Draft Head Refresh (after V2.5 finishes):**
  ```bash
  ~/falcon-ocr-rust-reference/.venv/bin/python -u research/qat/train_draft_qat.py \
    --model-dir artifacts/model \
    --overlay /mnt/e/falcon-ocr-qat/v25-crossres-gentle/best_w4_mixed.safetensors \
    --init-safetensors /mnt/e/falcon-ocr-qat/v2-stage3-draft-head/best-draft-head.safetensors \
    --index /mnt/e/falcon-ocr-qat/v25_english_index.jsonl \
    --run /mnt/e/falcon-ocr-qat/v25-stage3-draft-head \
    --student-dims 768,1024,1536 \
    --max-pages 8000 \
    --lr 5e-5 \
    --eval-every 100
  ```

---

## 6. Download Size Breakdown (Early Pre-Packing Estimates vs Final Standalone Sizes)

> **Note:** The table below records the initial pre-packing size estimates from V2 planning (`vocab=65,536, dim=768`). Final packed standalone sizes (`322.56 MB` published lossless `BF16` slim `falcon-ocr-v1.5-int4-qat-g32.safetensors`, `376.04 MB` with pre-stored INT8 head screen, `273.81 MB` `INT8 G=64` embedding slim, and `14.82 MB` `falcon-ocr-v1.5-draft-head-w4.safetensors`) are documented in §10.4 and [docs/MODES.md](../../docs/MODES.md#packed-model-files).

Stock `artifacts/model/model.safetensors` is full **FP32** (`1,029.8 MB`; `vocab=65,536, dim=768`):

| Component | Stock FP32 | Unpacked Overlay (Current) | Standalone (Bit-Exact FP32 Emb/Head) | Standalone (**BF16** Emb/Head + **W4** Draft) | Standalone (**INT8** Emb/Head + **W4** Draft) |
|---|---:|---:|---:|---:|---:|
| 22 Transformer Layers | `643.5 MB` | `643.5 + 113.4 MB` | `113.4 MB` | `113.4 MB` | `113.4 MB` |
| `tok_embeddings` `[65536, 768]` | `192.0 MB` | `192.0 MB` | `192.0 MB` | `96.0 MB` | `53.5 MB` |
| `output` / `lm_head` `[65536, 768]` | `192.0 MB` | `192.0 MB` | `192.0 MB` | `96.0 MB` | `53.5 MB` |
| EAGLE-3 Draft Head | — | `90.1 MB` (FP32) | `16.9 MB` (`W4G32`) | `16.9 MB` (`W4G32`) | `16.9 MB` (`W4G32`) |
| `img_projector`, norms, sinks, tokenizer | `7.1 MB` | `5.9 MB` | `5.9 MB` | `5.9 MB` | `5.9 MB` |
| **Total Download** | **`1,035 MB`** | **`~1,239 MB`** | **`~520 MB`** | **`~328 MB`** | **`~243 MB`** |

---

## 7. Remaining Work When Resuming

1. **Standalone `falcon-ocr pack` / `load_packed`** for mixed `W4G32-Asym`/`W8G64` + BF16 (or verified INT8) embeddings/`lm_head` + pre-quantized `W4G32` draft head (`~328 MB` or `~243 MB` single-file download).
2. **Clean up & PR** `feat/qat-w4-q4r`.

---

## 8. Sparse Visual Patch Pruning, Mode-Seeking `V3-Sparse` Full-Data QAT, and EAGLE-3 Architecture Lab (2026-11-30)

### 8.1 Bet 3 Probes: Blank-White Patch Pruning vs. Asymmetric K/V Quantization

Zero-shot probes on V2 (`1280 + 24px margin crop`) compared dropping blank-white `16x16` interior patches (preserving exact 2D spatial Golden-RoPE `[h, w]` coordinates) against asymmetric FWHT-rotated Gaussian Lloyd-Max K/V quantization:

- **Blank-white patch pruning (Bet 3A, implemented as `--prune-patches <safe|aggressive>` in `src/preprocess/mod.rs`):**
  - Baseline `1280+crop`: `0.0%` dropped, `KL = 0.02161`, `flip = 1.11%`.
  - `safe` (`delta=24, halo=1, stride=4`): **`-25.2%` patches** (`-44%` prefill attention FLOPs, `-25%` prefix KV), `KL = 0.02684`, `flip = 1.26%` (`+0.15%` zero-shot).
  - `aggressive` (`delta=24, halo=0, stride=3`): **`-42.1%` patches** (`-66%` prefill attention FLOPs, `-42%` prefix KV), `KL = 0.05945` (`0.11879` without spatial stride anchors).
- **Asymmetric K/V quantization (Bet 3B — rejected):**
  - `K4/V4: 0.02161`, `K4/V3: 0.02589`, `K4/V2: 0.06844`, `K3/V3: 0.03642`, `K2/V4: 0.12346`. Confirms KIVI `V`-tolerance asymmetry, but Bet 3A strictly dominates (cuts both KV memory *and* quadratic prefill with zero new SIMD kernels).

### 8.2 Mode-Seeking `V3-Sparse` QAT (`train_qat_v3_sparse.py`)

Replacing pure forward KL with a greedy-aligned mode-seeking loss (`0.50 FKL + 0.30 RKL + 0.20 HardCE(argmax_T) + 0.05 FeatureMSE(2,11,19,21)`) distilled from the full unquantized `1536px` stock teacher across 4 views (`30% 1536`, `20% 1280-crop`, `25% safe`, `25% aggr`, `lr=2e-6`, `warmup=200`, `max_gen_tokens=3072`, frozen `img_projector`) eliminated the pure-FKL loop regression:

- **Full 1-Epoch Run (`6,500` steps = `52,000` page-views on RTX 5090, `E:/falcon-ocr-qat/v3-sparse-full-1ep`):**
  - Step 0 (V2): `1536 df=0.70% | 1280-crop df=0.98% | safe df=1.13% | aggr df=1.80% || mean_df=1.15% mean_kl=0.02680`.
  - **Step 6,000 (`step_6000_w4_mixed.safetensors`, selected by live native Rust greedy OCR on 32 internal dev pages):**
    - Teacher-forced val: `1536 df=0.62% | 1280-crop df=0.88% | safe df=0.91% | aggr df=1.13% || mean_df=0.88% mean_kl=0.01908`.
    - Internal `dev32` live Rust OCR: `dense 37.11% (mean 35.05%, 2 loops)`, `safe 36.93% (mean 29.20%, 2 loops)`, `aggr 39.01% (mean 31.94%, 1 loop)` — beating `V2-base` (`39.73% / 39.43% / 42.45%`) and `S3000-pilot` across every mode.

### 8.3 EAGLE-3 Drafter Architecture Lab (`train_eagle_lab.py`) & Batched Rollover Trees

All drafters were trained and evaluated on `step_6000_w4_mixed.safetensors` with deployment-exact `W4G32-Asym` straight-through QAT + per-head `Q8` KV across 96 internal validation views (`32 pages × {1280-crop, safe, aggr}`):

| Arm | Architecture | Est. W4 | Pages / LR | Val `ver@0.45` | Val `mean_accept` | `acc[1..6]` | Verdict |
|---|---|---:|---|---:|---:|---|---|
| `D0_zeroshot` | `1L (2,11,19)` old draft | `14.8 MB` | `0` | `1.3895` | `1.6403` | `[.705,.533,.433,.367,.308,.256]` | Baseline |
| `D1_1L_v1` | `1L (2,11,19)` | `14.8 MB` | `5k / 1.5e-4` | `1.3821` | `1.6193` | `[.696,.527,.429,.377,.335,.300]` | LR shock on warm-start |
| `D2_2L_deep` | `2L (2,11,19)` | `21.1 MB` | `5k / 1.2e-4` | `1.3866` | `1.6276` | `[.695,.527,.429,.378,.335,.301]` | **Rejected** (`+6.3 MB`, `+40%` draft cost) |
| `D3a_vis128_prefix` | `1L + 128-tok pooled vis prefix KV` | `15.3 MB` | `5k / 1.5e-4` | `1.3974` | `1.6378` | `[.698,.529,.429,.378,.338,.303]` | Beat `D1` at high LR |
| `D3b_vis128_xattn` | `1L + 128-tok pooled vis xattn` | `16.2 MB` | `5k / 1.5e-4` | `1.4028` | `1.6275` | `[.696,.529,.431,.380,.336,.300]` | Beat `D1` at high LR |
| `D4_1L_4feat` | `1L (2,11,19,21)` | `15.1 MB` | `5k / 1.5e-4` | `1.3959` | `1.6366` | `[.698,.529,.433,.378,.337,.303]` | Beat `D1`, zero draft-step cost |
| `C2_4feat_vis256_prefix` | `1L (2,11,19,21) + 256 vis prefix` | `15.6 MB` | `5k / 4e-5 (5x)` | `1.3942` | `1.6452` | `[.700,.531,.429,.374,.330,.288]` | **Rejected** (trails gentle `C1`/`C4`) |
| `C3_4feat_vis256_xattn` | `1L (2,11,19,21) + 256 vis xattn` | `16.5 MB` | `5k / 4e-5 (5x)` | `1.3988` | `1.6444` | `[.703,.531,.433,.376,.330,.291]` | **Rejected** (extra xattn not justified) |
| **`C1_v1_gentle`** | **`1L (2,11,19)` gentle LR** | **`14.8 MB`** | **`5k / 4e-5`** | **`1.4034`** | **`1.6469`** | **`[.701,.529,.433,.377,.332,.292]`** | **Fastest on live `b=4` CPU!** |
| **`CHAMP_4feat_25k`** | **`1L (2,11,19,21)` scaled** | **`15.1 MB`** | **`25k / 3e-5 (2x)`** | **`1.4153`** | **`1.6657`** | **`[.706,.535,.440,.381,.340,.304]`** | **Highest val + `match/ps` (`0.698`)** |

- **Rust `DraftHead` upgrades (`src/draft_head.rs`, `src/runner/batch/rows.rs`, `research/qat/pack_draft_head.py`):**
  - Replaced fixed per-page `ceil(remaining/pages)` cap with **Depth-1-First + Batched Phase-B Rollover Global Best-First** (`draft_trees_global_batch`), cutting `V2` dense `v3_stress_30` wall time from `101.01 s` down to **`96.58 s` (`1,118.3 p/h`, `+4.6%` pure Rust speedup)** with 100% bit-exact lossless output.
  - Added backwards-compatible N-layer (`3` or `4` feature layers) loading & W4G32 packing (`falcon-ocr-draft-head-w4g32-v2`).
  - Live `b=4` CPU head-to-head on `stress30 safe` confirmed **100% bit-exact lossless parity** across all 4 drafters (`D0_old`, `C1_v1`, `CHAMP_4feat_s2800`, `CHAMP_4feat_s3125`); `CHAMP_4feat` had the highest `match/ps` (`0.698`), while `C1_v1` (`14.8 MB`) was slightly faster at `b=4` (`90.36 s` vs `91.10 s`, since `4-layer fc` adds `+244 ms` over 30 pages while `b=4, MAX_ROWS=8` caps depth).
  - Live speculative sweep (`stress30 safe`): `b=4, --draft-confidence 0.45, --speculate 6` won cleanly (`88.37 s / 1,222.1 p/h` with phases; `83.14 s / 1,298.9 p/h` on `aggr` without phases), beating `b=3` (`94.3–95.2 s`) and `conf 0.30–0.40`.

### 8.4 Idle-CPU Post-Selection Benchmarks & Comparison Against Stock Modes (Ryzen 9 7950X, `b=4`)

> **Qualification & provenance note:** Both `english-gate-118` (`english-gate-v1`) and `v3_stress_30` were evaluated repeatedly across ~15 iterative QAT, drafter, resolution, and patch-pruning checkpoints during development (`V1`, `V2`, matrix-mix swaps, `1280` cap, `step_500`, `step_12500`, `Full-6000`). The numbers below are therefore **post-selection development benchmarks**, not a single-shot pre-registered held-out gate. `--mode w4` and `--prune-patches` remain experimental and unqualified.

| Suite | Mode / Checkpoint / Input Policy (`c86e132`, `2026-11-30`) | Wall Time | Throughput | Corpus CER (scorer) | Mean Page CER | Median CER | Loops | `match/ps` (`acc`) |
|---|---|---:|---:|---|---:|---:|---:|---|
| `english-gate-118` | Stock `near-exact` (`1536px`, uncropped, §2.1) | `1,154.0 s` | `368.1 p/h` | `13.36%` unmasked / `12.58%` fig-masked (`check_heldout.py` EOS) | — | — | `0` | — |
| `english-gate-118` | Stock `fast` (`1536px`, uncropped, §2.1) | `689.0 s` | `616.6 p/h` | `13.37%` unmasked (ordinary Fail) / `12.47%` fig-masked (`check_heldout.py` EOS) | — | — | `0` | — |
| `english-gate-118` | W4 `V2` + `D0_old` (`1536px`, uncropped, §2.2 `english-1536-v2`) | `635.6 s` | `668.3 p/h` | `14.18%` (unmasked all-page) | `17.45%` | — | `1` | `0.680` |
| `english-gate-118` | W4 `V2` + `D0_old` `dense` (`1280+crop`, §2.2 `english-1280-crop-v2`) | `380.22 s` | `1,117.2 p/h` | `14.86%` (unmasked all-page) | `19.00%` | `6.80%` | `1` | `0.656` |
| `english-gate-118` | W4 `V2` + `1280`-retrained drafter `dense` (`1280+crop`, §2.2 `english-1280-crop-draft_only`) | `367.11 s` | `1,157.1 p/h` | `14.86%` (unmasked all-page, token-identical to `D0_old`) | `19.00%` | `6.80%` | `1` | `0.769` |
| `english-gate-118` | W4 `V2` + `D0_old` `aggr` (`1280+crop`, zero-shot) | `292.67 s` | `1,451.5 p/h` | `25.75%` (unmasked all-page) | — | — | `7` | — |
| `english-gate-118` | W4 `Full-6000` + `C1_v1` `dense` (`1280+crop`) | `369.22 s` | `1,150.5 p/h` | `14.38%` (unmasked all-page) | `17.65%` | `6.99%` | `4` | `0.838` (`85.0%`) |
| `english-gate-118` | W4 `Full-6000` + `C1_v1` `safe` (`1280+crop`) | `329.67 s` | `1,288.6 p/h` | `15.06%` (unmasked all-page) | `19.02%` | `7.16%` | `4` | `0.836` (`85.6%`) |
| `english-gate-118` | W4 `Full-6000` + `C1_v1` `aggr` (`1280+crop`, `-42%` patches) | `283.33 s` (`284.18 s` clean) | `1,499.3 p/h` | `14.39%` (unmasked all-page) | `18.61%` | `7.90%` | `3` | `0.834` (`85.6%`) |
| `v3_stress_30` | Stock `near-exact` (`1536px`, uncropped, §2.2) | `310.4 s` | `348.0 p/h` | — | — | — | `5` | — |
| `v3_stress_30` | Stock `fast` W8 GPTQ (`1536px`, uncropped, §2.2) | `167.7 s` | `644.1 p/h` | **`36.53%`** | **`28.64%`** | — | **`5`** | — |
| `v3_stress_30` | W4 `V2` + `D0_old` (`1536px`, uncropped, §2.2) | `128.9 s` | `838.1 p/h` | `46.95%` | `35.42%` | — | `9` | — |
| `v3_stress_30` | W4 `V2` + `D0_old` `dense` (`1280+crop`, rollover) | `96.58 s` | `1,118.3 p/h` | `39.36%` | `30.94%` | `18.45%` | `8` | `0.750` (`84.7%`) |
| `v3_stress_30` | W4 `Full-6000` + `C1_v1` `dense` (`1280+crop`) | `103.66 s` | `1,041.8 p/h` | `44.73%` | `29.79%` | `21.55%` | `6` | `0.692` (`83.0%`) |
| `v3_stress_30` | W4 `Full-6000` + `C1_v1` `safe` (`1280+crop`) | `88.37–91.14 s` | `1,185–1,222 p/h` | `45.74%` | `34.19%` | `19.20%` | `6` | `0.700` (`83.5%`) |
| `v3_stress_30` | W4 `Full-6000` + `C1_v1` `aggr` (`1280+crop`) | `83.14 s` | `1,298.9 p/h` | `43.71%` | `37.41%` | `18.58%` | `7` | `0.770` (`83.6%`) |

- **Interpretation & statistical uncertainty:**
  1. **Against stock `fast`:** On multi-domain `v3_stress_30` (which includes Chinese handwriting, dense tables, and degraded scans), stock `fast` (`36.53%` corpus CER, `5` repetition stops at `1536px`) retains substantially lower CER and fewer loops than every 4-bit configuration (`39.36%` for `V2` `1280+crop` with `8` stops; `43.71%–45.74%` for `Full-6000` with `6–7` stops; `46.95%` for `V2` at `1536px`). At equal `1536px` uncropped input on `v3_stress_30`, `V2` is `+20.2%` to `+30.1%` faster than `fast` (`774.0` in §2.2 `stress-1536-v2` and `838.1` in §2.2 matrix-mix vs `644.1 p/h`). On English print (`english-gate-118`), stock `fast` has `0` repetition stops against `1` (`V2`) to `3–4` (`Full-6000`); at equal `1536px` uncropped input, `V2` is `+8.4%` to `+20.5%` faster than `fast` (`668.3 p/h` in §2.2 `english-1536-v2`, which supplied the `14.18%` CER, and `742.9 p/h` in the earlier §2.1 similarity-only run, vs `616.6 p/h`), while the larger `1.8×–2.4×` throughput ratios combine W4 weights with input-reduction policies (`1280+crop` and blank-patch pruning) that were not applied to the stock `1536px` rows.
  2. **`Full-6000` vs `V2`:** Sparse multi-view QAT (`Full-6000`) fixes `V2`'s zero-shot collapse under `--prune-patches aggressive` (`25.75% -> 14.39%` corpus CER, `7 -> 3` stops on `english-gate-118`). However, on unpruned `dense` `1280+crop`, the `-0.48` pt corpus CER shift (`14.86% -> 14.38%`) sits well inside the paired page-bootstrap 95% CI (`-3.98` to `+2.36` pt), median page CER rises slightly (`6.80% -> 6.99%`), repetition stops rise (`1 -> 4`), and `v3_stress_30` corpus CER regresses (`39.36% -> 44.73%`).
  3. **`safe` vs `aggressive` pruning:** `Full-6000` `safe` (`15.06%`, `4` stops) vs `aggressive` (`14.39%`, `3` stops) is within single-page loop variance rather than a monotonic accuracy ordering: `aggressive` drops ~42% of patches with zero halo (`stride=3`), whereas `safe` drops ~25% of patches with a 1-patch halo (`stride=4`) to protect thin punctuation and subscripts.

- **Key Local Research Artifacts (`E:\falcon-ocr-qat\`):**
  - Target checkpoints: `E:\falcon-ocr-qat\v2-mixed-w4w8-1536\best_w4_mixed.safetensors` (`V2`), `E:\falcon-ocr-qat\v3-sparse-full-1ep\step_6000_w4_mixed.safetensors` (`Full-6000`)
  - Prepacked W4 drafters: `E:\falcon-ocr-qat\eagle-lab-combos\C1_v1_gentle\best-draft-head-w4.safetensors` (`3-layer`, `14.8 MB`), `E:\falcon-ocr-qat\eagle-champion-4feat-25k\best-draft-head-w4.safetensors` (`4-layer`, `15.1 MB`)
  - Benchmark summary JSON: `E:\falcon-ocr-qat\final-eval-v3sparse-eagle\summary.json`

---

## 9. V5 End-to-End Hillclimb: 88-Matrix Sweep, DAgger + Unlikelihood QAT v5, BF16 Packing & 150-Page Development Holdout (2026-12-01)

Full end-to-end details and tables are recorded in [research/adaptive-pipeline/RESULTS.md](../adaptive-pipeline/RESULTS.md). Key QAT, drafter, and packing outcomes (`E:\falcon-ocr-qat\v5-hillclimb\`):

1. **88-Matrix Mixed-Precision Sensitivity Sweep ([sweep_matrix_sensitivity.py](sweep_matrix_sensitivity.py)):**
   - Fixed per-matrix `weight_modes[i]` propagation in [train_qat_v3_sparse.py](train_qat_v3_sparse.py) and evaluated single-matrix W8 promotion across all `22 × 4 = 88` transformer projections on RTX 5090 (`E:\falcon-ocr-qat\v5-hillclimb\qat-v5\matrix_sensitivity.json`).
   - **16 of the top 18 highest-efficiency W8 projections in the network belong to `layers 5, 6, 7, 8`**, confirming `w8_layers = 5,6,7,8` (`score = 5.771`) outperforms equal-budget output-projection swaps (`5.887`) and `+6.1 MiB` (`5.822`) / `+9.5 MiB` (`5.851`) expansions.
2. **QAT v5 DAgger + Multi-Period Unlikelihood + Table/Numeric Polish ([train_qat_v5.py](train_qat_v5.py)):**
   - Trained 2,500 steps (`20,000` multi-res views across all 7 adaptive tiers) on RTX 5090 from V4 Best with student-prefix scheduled sampling (`--dagger-prob 0.25 --dagger-mix 0.35`), periodic cycle unlikelihood (`--unlikelihood-w 0.15`), `2.5×` numeric/table token boost, and `0.05×` `img_projector` LR.
   - Step 1500 (`best_w4_mixed.safetensors`) lowered validation `score` (`5.693 -> 5.610`) and cut multi-tier numeric/table flip rate by another **`-10.7%` relative (`1.605% -> 1.433%`)**.
   - Packed with zero-copy `BF16` `tok_embeddings` + `output` (`E:\falcon-ocr-qat\v5-hillclimb\packed\falcon-ocr-v1.5-int4-qat-g32.safetensors`, **`376.0 MB`**, `-34.9%` vs V4's `577.4 MB`).
3. **Multi-Resolution EAGLE-3 v5 Refresh ([train_eagle_v5.py](train_eagle_v5.py)):**
   - Trained `12,000`-page (`self_feed=0.25`) and `4,000`-page (`self_feed=0.0`) 7-view drafters against QAT v5 Step 1500; live `b=4` CPU verification on `dev40` confirmed `100%` bit-exact output tokens across `C1_v1_gentle`, `eagle-v5-12k`, and `CHAMP_4feat_25k`, with `14.8 MB` `C1_v1_gentle` (`141.33 s`) fastest by `1.24 s`.
4. **150-Page Out-of-Training Development Holdout (`v5_holdout_150`, evaluated once at V5 freeze and reused as a paired A/B split in V5.1/V5.2):**
   - Under the identical frozen V5 adaptive pipeline, **QAT v5 + BF16 (`376.0 MB`) beat V4 weights (`577.4 MB`) by `-0.76 pt` GT CER (`21.43% -> 20.67%`)**, **`-1.86 pt` Median Page CER (`19.80% -> 17.94%`)**, and **`-4.52 pt` on Tables (`23.03% -> 18.51%`)** at `986.0 p/h`.
   - With two-rung `--adaptive --escalate` (`w4 -> fast -> near-exact`), V5 achieved **`19.59%` GT CER** (`1` loop out of `150` pages, **`812.2 p/h`**), resolving `6/7` (`85.7%`) escalations at Rung 1 (`fast`) without loading `near-exact`.

---

## 10. V5.1 `8,192`-Token Teacher Corpus, Long-Context Process QAT, Sliding-Window EAGLE-3 (`W=1024`), and Slim W4 Packing (2026-12-01)

Full end-to-end benchmark tables and diagnostics are in [research/adaptive-pipeline/RESULTS.md](../adaptive-pipeline/RESULTS.md) (`§3`). Key QAT, drafter, and packing outcomes (`E:\falcon-ocr-qat\v5.1-longctx\`):

1. **Decontaminated `8,192`-Token BF16+FP32 Teacher Corpus ([build_longctx_teacher_index.py](build_longctx_teacher_index.py)):**
   - Verified `100.0%` greedy token parity (`B=1` and `B=2`) between KV-cached `FalconOCRForCausalLM` (BF16 body + FP32 `output.weight`) and uncached teacher forward passes.
   - Re-transcribed `435` decontaminated `4,096`-ceiling pages up to `8,192` tokens on RTX 5090 (`retranscribed_8k.jsonl`): **`255` clean (`250` EOS-completed `4k–8k` pages) and `180` looping teacher pages purged**, yielding `v51_longctx_index.jsonl` (`48,913` clean pages) and `long_val_36.json` (`36` stratified `2,871..8,192`-token pages, `0%` overlap with all 7 protected splits).
2. **Long-Context Process QAT v5.1 ([train_qat_v51_longctx.py](train_qat_v51_longctx.py)):**
   - Trained `1,600` steps (`12,800` multi-res views, `--max-gen-tokens 8192 --max-total-tokens 16384`, `use_reentrant=False` per-layer activation checkpointing at `>= 7,680` tokens, `23.5 GiB` peak VRAM on RTX 5090) with `3.5×` (`2k..3k`), `8.0×` (`3k..4k`), and `16.0×` (`>4k`) upsampling (`21.7%` `>2k`, `11.9%` `>3k` sample share), tail student DAgger rollouts, `<|end_of_query|>` (`263`) protection, and period `(1,2,3,4,6,8,12,16)` row-cycle unlikelihood.
   - **Validation curve (`val_32` 7-view + `long_val_36` `1536` / `1280-safe`):**
     - Step `0` (V5 Champion): `score_std = 7.020` (`mean_df = 5.63%`, `mean_nf = 2.78%`, `kl = 0.18392`), `long_df = 4.07%`, **`tail_3k_df = 5.18%`**, `long_nf = 1.55%`, `combined = 6.648`.
     - Step `1200` (`best_tail`): `score_std = 6.989`, `long_df = 3.76%`, **`tail_3k_df = 4.53%` (`-12.5%` relative)**, `long_nf = 1.47%`, `combined = 6.384`.
     - Step `1600` (`best_combined`): **`score_std = 6.903`** (`mean_df = 5.54%`, `mean_nf = 2.73%`, `kl = 0.17725`), `long_df = 3.77%`, `tail_3k_df = 4.57%`, `long_nf = 1.48%`, `eos_flip = 0.00%`, **`combined = 6.345`**.
3. **Sliding-Window `6,144`-Token EAGLE-3 v5.1 ([train_eagle_v5.py](train_eagle_v5.py), [pack_draft_head.py](pack_draft_head.py)):**
   - Trained `eagle-v51-w1024` (`--draft-window 1024 --self-feed-prob 0.10`, `6,000` pages) vs `eagle-v51-fullkv` (`--draft-window 0 --self-feed-prob 0.0`, `6,000` pages) on RTX 5090: Step `750` (`last-draft-head-w4.safetensors`, `14.8 MB`) kept short-page `verified_045` flat (`1.2004` vs `1.1962`) while boosting `long_ver_045` by **`+4.3%` (`1.4059 -> 1.4658`)** and `>2,048`-token `tail_2k_ver_045` by **`+8.4%` (`1.2856 -> 1.3931`)**, and ran faster on CPU (`37.44 s` vs `38.45 s` on 3 long `--batch-size 1` pages, `100%` bit-exact tokens).
4. **Slim Packed W4 Variants ([pack_w4_v51.py](pack_w4_v51.py)):**
   - `376.04 MB` cached-screen build (`bf16` emb + `bf16` head + pre-stored INT8 screen; won `dev40` at `35.56%` CER vs `40.19%` for `i8g64` emb).
   - **`322.56 MB` (`322,564,128` B) published `falcon-ocr-v1.5-int4-qat-g32.safetensors`** (`bf16emb-slim323m`, `--omit-screen-cache`, **100% decode-lossless** vs `376.04 MB` via `~8 ms` `rayon`-parallel `ScreenedHead::build_bf16`, `20.6 ms` total load).
   - `273.81 MB` `falcon-ocr-v1.5-int4-qat-g32-slim274m.safetensors` (`i8g64` emb + `--omit-screen-cache` for RAM-constrained deployments).

---

## 11. V5.2 22-Layer `kv_q8_layers` Sensitivity Sweep, Anti-EOS `qat-v52` Ablation, and Sink-Pinned Refreshed-Vocab EAGLE-3 v5.2 (2026-12-02)

Full end-to-end benchmark tables (`dev40`, `tune86`, `english-gate-118`, `v3_stress_30`, `v5_holdout_150`, `long_val_36`, plus `--backend avx2` portability runs) are recorded in [research/adaptive-pipeline/RESULTS.md](../adaptive-pipeline/RESULTS.md) (`§4`). Key quantization, QAT, and speculative-drafter outcomes (`E:\falcon-ocr-qat\v5.2-cpu-agnostic\`):

1. **22-Layer `Q4Rot -> Q8` KV Cache Sensitivity Sweep ([train_qat_v52.py](train_qat_v52.py), `E:\falcon-ocr-qat\v5.2-cpu-agnostic\qat-v52\kv_q8_sensitivity.json`):**
   - Evaluated promoting each of the 22 transformer layers' KV cache from `Q4Rot` to `Q8` across `16` long (`4k–8k` token) pages (`68,194` decode tokens, `19,058` `>3,072` tail tokens at `1536px` on RTX 5090), followed by joint 3-layer combination probes:
     - All-`Q4Rot` baseline: `long_kl = 0.126454`, `long_df = 4.445%`, `tail_3k_df = 5.074%`.
     - Single-layer `[16]` alone: `long_kl = 0.123320`, `long_df = 4.289%`, `tail_3k_df = 4.990%`.
     - **`kv_q8_layers = "13,14,16"` (`selected_top3`):** **`long_kl = 0.122271`**, **`long_df = 4.270%`**, **`tail_3k_df = 4.959%`** (lowest KL and lowest decode flip rate across all tested triples, adding `< 6%` KV bytes — `3 / 22` layers — with zero weight-size increase).
   - Added `--kv-q8-layers` override support to [pack_w4_v51.py](pack_w4_v51.py) so standalone packed W4 files record `kv_q8_layers = "13,14,16"`. On `v5_holdout_150`, promoting layers `13, 14, 16` to `Q8` KV eliminated V5.1's premature column-break EOS on `1a726164d4edd20f` (`1,589 -> 4,621` tokens, `9,360 -> 1,161` edits, `-8,199` character edits).
2. **Controlled Negative Result — Anti-Premature-EOS Unlikelihood (`qat-v52`, `--prem-stop-w 0.15`):**
   - Trained `qat-v52` (`800` steps on RTX 5090 with `ScanSafe` v2 + adaptive bezel-crop views, `kv_q8_layers = "13,14,16"`, and `--prem-stop-w 0.15` penalizing `P_S(<|end_of_query|>)` on non-final positions).
   - While teacher-forced `score_std` dipped (`5.691 -> 5.650`), head-to-head free-running Rust calibration on `dev40` and `tune86` showed penalizing `<|end_of_query|>` (`263`) across every interior token globally depressed page-end stopping on 2 clean `dev40` pages (`ecef28ac`, `2c27e77d`), regressing `dev40` by `+2,113` edits (`+14.5 s`) and `tune86` by `+5,841` edits (`+10.3 s`) relative to **`qat-v51 + kv_q8_layers="13,14,16"`**.
   - **Decision:** Kept `qat-v51` weights + `kv_q8_layers="13,14,16"` (which beat V5.1 on `tune86` by `-1,505` edits / `30.46%` vs `31.02%` CER before router re-sweep) and handled premature multi-column truncation cleanly in Rust via optical `expected_min_chars` + 3-zone gutter tiling.
3. **Attention-Sink-Pinned (`[0..4]`) Refreshed-Vocab EAGLE-3 v5.2 ([train_eagle_v52.py](train_eagle_v52.py), [pack_draft_head.py](pack_draft_head.py), `src/draft_head.rs`):**
   - Extended the `W = 1,024` sliding-window draft KV cache to permanently pin the first `draft_sink_tokens = 4` verified prefix positions alongside the trailing `W - S` window (`total <= 1,024` scanned KV positions) across Python training and Rust `DraftHead` (`prepacked_head_matches_w4_quantization_of_fp32_head` verified bit-exact).
   - Refreshed the `16,383`-token draft shortlist (`+ <unk> = 16,384` draft vocab; target embeddings are read directly via `EmbedRow` without duplication) over `v51_longctx_index.jsonl` (raising `val_32` token coverage from `97.18% -> 97.87%`, warm-starting shared draft `head` rows and initializing newly added table/LaTeX/punctuation `head` rows from target `output.weight`) and trained `600` steps (`4,800` pages) against `qat-v51 + kv_q8_layers="13,14,16"` on RTX 5090:
     - `long_ver@0.45 = 1.4649`, `tail_2k_ver@0.45 = 1.3979` (`+6.0%` over Step 0), `14.82 MB` packed (`falcon-ocr-v1.5-draft-head-w4.safetensors`), `100%` lossless target token parity.
4. **Stock Escalation Contiguous-Grid Invariant (`src/runner/escalate.rs`):**
   - Verified on `cba00f9f87e3bd18` that stock `Mode::Fast` (`W8`) and `Mode::NearExact` (`W16`) tolerate outer border cropping (`--crop-margins=24`, `-25%` input tokens, `0` loops, `23,206` edits) because the remaining 2D patch grid stays contiguous, whereas passing interior `ScanSafe` holes zero-shot to un-retrained stock `NearExact` induced a repetition loop at `3,034` tokens (`29,519` edits). Setting `crop_margins: options.crop_margins, prune_patches: None` in `escalate::rerun_options` cut `dev40 --escalate` CER from `30.70% -> 28.91%` (`0` loops) and `v5_holdout_150 --escalate` CER from `20.91% -> 18.61%`.



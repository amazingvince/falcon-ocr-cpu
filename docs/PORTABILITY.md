# Portability

Status: current as of 2026-12-16. Runs and is measured on x86-64 (Windows,
Linux under WSL, native Linux). On aarch64 one Linux machine, a Radxa Orion
O6, has run the model with weights ([below](#what-has-run-on-aarch64)); CI
cross-checks Linux aarch64 and runs the NEON unit tests on macOS runners, and
the NEON kernels are bitwise the portable ones in those tests. No Apple
Silicon or Windows on Arm machine has run the model.

- Quality is measured against FP32's token choices; kernel tests separately
  check bitwise arithmetic. [Mode fidelity results](MODES.md).
- Targets: x86 AVX2/FMA, AVX-512 (as `auto` on AVX-512F and AVX512-BF16
  CPUs), aarch64 NEON, and a scalar fallback.

## Platform support

| | Windows x86-64 | Linux x86-64 | macOS and Linux aarch64 |
|---|---|---|---|
| Builds and tests in CI | yes (`windows` job) | yes (`ubuntu` job), plus an aarch64 cross check that compiles the NEON kernels | macOS arm64 (`macos-arm64` job): the library tests and a release build |
| Runs the model | measured (Ryzen 9 7950X, Windows 11) | measured, under WSL and natively on a Ryzen 7 7700X | measured on Linux (a Radxa Orion O6); not run on macOS |
| Kernels | AVX2, AVX-512 tiles, AVX512-BF16 and INT16 projections (fast mode) | same | NEON; fast mode's BF16 and INT16 kernels are x86-only |

[What has run on aarch64](#what-has-run-on-aarch64) has the verification of
the aarch64 column, and the [kernel inventory](#kernel-inventory) the
kernels.

## What limits speed on each class of CPU

Decode streams every weight and the whole image KV cache once per token: its
floor is bytes per token divided by read bandwidth. Prefill is compute-bound.

| Machine class | Read bandwidth | FP32 compute | Limits decode | Limits prefill |
|---|---:|---:|---|---|
| Ryzen 7950X, DDR5 (measured) | 50-54 GB/s | 1.9-2.3 TFLOP/s | bytes | FMA throughput, exp |
| Laptops (DDR4, LPDDR5) | 30-90 GB/s | 0.3-1 TFLOP/s | bytes | FMA throughput |
| Intel with two AVX-512 FMA units | 60-300 GB/s | 2× AVX2 per core | bytes | FMA; 16-lane tiles pay off |
| Apple M4 / Pro / Max | 120 / 273 / 410-546 GB/s | 0.6-1.5 TFLOP/s NEON | dequantization compute | NEON FMA |
| Graviton 3/4 | 300+ GB/s per socket | many cores | dequantization compute | FMA; BF16/I8MM |

Only the 7950X row is measured here. The other rows are hardware-class
estimates, not measurements of this runner on those machines. The one Arm
machine that has run the model is covered [below](#what-has-run-on-aarch64).

Fewer bytes per token is the universal decode lever (16-bit or 8-bit weights,
the INT8 head screen, Q16/Q8 caches). On high-bandwidth machines the decode
bottleneck moves to dequantization: those need integer dot products
(SDOT/I8MM on ARM, VNNI on x86) with per-token activation quantization, a
lossy step that would be validated by token agreement like the others.

Thread handoffs must be cheap everywhere (the spin team); dynamic task
claiming already tolerates heterogeneous cores.

`HostInfo` counts performance cores: Intel's P-cores (`/sys/devices/cpu_core`), Apple's
`perflevel0` cores, Windows' highest efficiency class, and on other Linux
hosts the cores whose `cpu_capacity` is at least half the largest, so an
Arm SoC with several big-core tiers counts all of them and leaves out only
its little cores (8 of 12 on the Orion O6, whose big cores sit at four
capacities). It reports nothing when every core is alike or the OS gives no
capacities. The decode tuner adds a team of that size to its candidates, and
the automatic batch size counts those cores instead of all physical ones.

## Code structure

Each ISA implements the same 8-lane `simd::Simd` interface
([operations and reduction trees](ARCHITECTURE.md#kernels-one-source-per-operation-instantiated-per-isa)).

| Implementation | Registers |
|---|---|
| `Avx2` | one `__m256`; `exp` is the platform-exact vector exp of `kernels/exp.rs` |
| `Avx2Fast` | `Avx2` with the portable fast exp: bitwise equal to NEON and Portable |
| `Neon` | two `float32x4_t` |
| `Portable` | `[f32; 8]` with `mul_add`: the oracle |

The x86 entry wrappers carry `#[target_feature(enable = "avx2,fma")]`;
NEON needs none. Runtime detection (`kernels::Simd::resolved`,
`prefill_plan`) lets one baseline-target binary serve every CPU. Kernels
with the same exp choice share the portable oracle's arithmetic; the
`gemm` projections, the BF16 kernels, fast mode's INT16 panels and the
static-shift softmaxes (fast mode's, and near-exact's in the FP32 tiles)
are token-checked numerical deviations.

Recognition defaults to the portable polynomial exp in online prefill
attention (token-identical to the platform exp on all calibration pages)
and in fast mode's decode attention over its 8-bit cache. FP32 static tiles
use that polynomial's unchecked core; BF16 static softmax uses its own
bounded exp approximation
([MODES.md](MODES.md#int16-projections-and-static-softmax)).

On x86 the other decode attention and traces use a vector exp that matches
the platform's `f32::exp`, with scalar fallback for uncertain lanes. RoPE
also uses `powf` and `sin_cos`. UCRT, glibc and Apple libm can differ, so
platform-exact arithmetic is not a cross-platform bitwise guarantee. The
[trace-hash gates](DEVELOPMENT.md#the-check) are therefore pinned per
target, for x86-64 Windows (MSVC) and x86-64 Linux (glibc). NEON always
uses the polynomial exp.

## Kernel inventory

| Kernel | Phase | AVX2 | AVX-512 (`auto`) | NEON | Scalar |
|---|---|---|---|---|---|
| FP32 GEMV, 1-12 rows (`kernels::linear_with_simd`) | decode | generic | same as AVX2 | generic | scalar |
| 4/8/16-bit GEMV and fused GLU, 1-12 rows (`quant/linear.rs`, `quant/linear/dot.rs`) | decode | generic (`W4G32-Asym`, `W8G64`, `W16G64`, single-pass L1 weight tiles) | 16-lane AVX-512F kernels, bitwise | generic (single-pass L1 weight tiles) | scalar |
| W8 exception columns after the GEMV (`quant/linear.rs`, research overlays) | decode | one fused multiply-add per column (FMA instruction) | same as AVX2 | `mul_add` | same as AVX2 |
| Decode attention, compact and expanded (`attention/decode64.rs`, `online.rs`) | decode | generic head | same as AVX2 | generic head | function-pointer head |
| Split F32/Q16/Q8 cache scan, verify rows and tree tail (`quant/kv/decode.rs`, `quant/kv/wide.rs`) | decode | generic 8-lane | 16-lane 512-bit single-row, multi-row and tree-tail kernels (AVX-512F and VL), bitwise | generic | generic loop |
| Rotated Q8R/Q4R caches (research): Hadamard rotation (`quant/rotation.rs`), SIMD seal/append (`quant/kv/seal.rs`), Q4 nibble unpack (`load64_wide` / `load32_wide` on AVX-512; `Simd::load_i4_32` on AVX2 and NEON) | both | AVX2 rotation, seal and `load_i4_32` 8-lane scan | AVX2 rotation, AVX-512F seal/append, 512-bit `load64_wide`/`load32_wide` scan/verify, bitwise | scalar rotation and seal, NEON `load_i4_32` scan | scalar rotation and seal, generic loop |
| INT8 head screen (`head_screen.rs`) | decode | generic 8-lane (1-12 rows) | 16-lane AVX-512F `screen_block_avx512_n` (1-12 rows) | generic (1-12 rows) | full head |
| Prefill attention tiles (`attention/prefill64.rs`) | prefill | generic | 16-lane `wide` tiles, bitwise | generic | tiled GEMM (`gemm` crate) |
| Static-shift softmax of those tiles (`prefill64/static_shift.rs`; near-exact by default, 8-bit bodies on request) | prefill | generic 8-lane tiles | 16-lane tiles (AVX-512F), bitwise | oracle only | oracle only |
| BF16 prefill attention (`prefill64/bf16.rs`, fast and `w4` modes) with the static-shift softmax (`prefill64/bf16/static_shift.rs`) | prefill | - | AVX512-BF16; the static softmax also AVX512BW, otherwise the online one | - | - |
| Panel GEMM for quantized projections (`panels/panel.rs`) | prefill | generic (`panel-avx2`) | 16-lane 512-bit tiles (`panel-avx512`) | generic (`panel-neon`) | `gemm` crate |
| INT16-activation panel GEMM (`panels/panel_i16.rs`; cached once per matrix, 8-bit bodies in groups of 64 and 4-bit asymmetric group-32 bodies repacked via AVX2/scalar to signed 10-bit `[-1020, 1020]` codes, FP32 exception columns added after integer groups) | prefill | `vpmaddwd` | AVX512-VNNI `vpdpwssd` | - | test oracle only |
| FP32 projections of exact mode | prefill | `gemm` crate | `gemm` crate | `gemm` crate (NEON) | `gemm` crate |
| Fused prefill QKV row (`model/fused.rs`) | prefill | generic | same as AVX2 | generic | portable row |
| Vector exp | both | fast in recognition's prefill attention and fast mode's 8-bit decode attention; platform-exact in traces and other decode attention | same | fast | fast |
| Thread defaults (`cpu.rs`) | both | logical CPUs for prefill, tuned team for decode | same | macOS `hw.physicalcpu`, `hw.perflevel0.physicalcpu`; Linux sysfs `cpu_capacity` | Linux sysfs (`cpu_core`, `cpu_capacity`) |

`--backend avx2` selects 8-lane attention and verification kernels, FP32
prefill attention, and fast mode's AVX2 INT16 projections (`panel-i16-avx2`).
The `gemm` crate selects its own kernels for FP32 projection matrices.
`--backend scalar` replaces the vector kernels and the projections' GEMM
for numerical debugging.

Fast mode's INT16 panels are x86-only. `auto` runs the VNNI kernel on CPUs
with AVX512F and AVX512-VNNI and the AVX2 kernel on other CPUs with AVX2; the
two agree bitwise. Unlike the BF16 kernels, they do not need AVX512-BF16.
aarch64 keeps the FP32 panels, and `--backend scalar` and CPUs without AVX2
run the projections through the `gemm` crate. Fast mode's static softmax
needs AVX512-BF16 and AVX512BW; a CPU with AVX512-BF16 but not AVX512BW keeps
the online softmax, and every other CPU keeps its FP32 prefill attention.
`--tune prefill-projections=fp32` and `--tune prefill-softmax=online` select
the previous kernels on any CPU.

The generic FP32 static-softmax implementation has Portable and NEON
oracles, but recognition enables it only on x86 with AVX2 and FMA; aarch64,
`--backend scalar` and exact mode keep the online softmax whatever
`--tune prefill-softmax-fp32` says, so near-exact's prefill rounding differs
between x86 and aarch64.

## Allocator and memory samples

`cpu::return_large_frees_to_os` sets glibc's mmap and trim thresholds on
GNU/Linux only; other platforms keep their allocator policy
([PERFORMANCE.md](PERFORMANCE.md#peak-memory) has the effect on Linux). The
memory samples of `--tune phases=1` read `/proc/self/status`, so they are
Linux only and print nothing elsewhere.

## Command-line behaviour by platform

`focr -c` reaches the clipboard through X11 on Linux, so a Wayland session
needs XWayland; macOS and Windows use their native clipboards. The per-user
cache folder for downloaded models and the config folder follow each
platform's convention ([CLI.md](CLI.md#lookup) and
[config/config_reference.toml](../config/config_reference.toml) give them).
Downloads use the built-in TLS root certificates and the proxy variables,
and do not read the Windows system proxy.

## What has run on aarch64

On 2026-12-15 one aarch64 Linux machine ran the model with weights: a Radxa
Orion O6 with 12 cores, 8 Cortex-A720 in four frequency tiers
(`cpu_capacity` 1024, 984, 905 and 866, two cores each, 2.6 to 2.2 GHz) and 4
Cortex-A520 (`cpu_capacity` 279, 1.8 GHz), 29 GiB of RAM and Ubuntu 26.04.
`focr doctor` reports:

```text
host: linux aarch64, 12 logical / 12 physical cores, 8 performance cores; neon dotprod i8mm bf16
```

The build is Rust 1.94.0 with the default features and no
`target-cpu=native`, as `cargo install` builds it.
`cargo build --release --locked --bins` took 135 s with a warm compiler cache
and printed no warning. `cargo install --path . --locked --root DIR` installs
`focr` and `falcon-ocr`, and the installed `focr`, run from another folder,
reads the model from the per-user cache.

The download worked over Wi-Fi with the built-in TLS roots: a transfer
killed with SIGKILL at 35 MB of the 94 MB draft head resumed at 35 MB on the
next run and verified, and a second process started during a download
waited on the lock and downloaded nothing.

Verified there:

- The library tests at `955733e`: 330 passed, 0 failed, 15 ignored. They
  include the NEON kernels against the portable oracles, so those now run on
  Linux aarch64 hardware and not only on macOS CI runners.
- The smoke page gives the 17 tokens of `reference/official-smoke-fp32.json`
  in exact, near-exact and fast mode.
- The 10 validation pages (`artifacts/codex-prompts-2026-11-05/pages-10.txt`,
  `--max-new-tokens 4096`; 67,072 input tokens and 10,344 output tokens in
  near-exact) run in all three modes at `955733e`: all 30 runs are
  token-identical to the same pages on a Ryzen 7 7700X (x86-64, AVX-512) at
  `a6b1107`. Rerun with `focr` after the core-count fix, the 10 pages in
  near-exact are again identical on the board and on the 7700X at the same
  commit, and to the board's earlier run.
- The sample page (`artifacts/samples/falcon-ocr-comparison.png`, 6,780 input
  tokens and 1,295 output tokens) gives the same tokens for every decode team
  size tried (2, 4, 6, 8, 9, 10, 12, pool, auto) and the same as the 7700X in
  near-exact.

So on these 11 pages x86-64 and aarch64 agree token for token in every mode
measured. That is a measurement, not a guarantee: the reasons above why the
two can differ (libm `exp`, the x86-only static softmax and INT16 and BF16
prefill kernels) still stand. Speeds and memory are in
[PERFORMANCE.md](PERFORMANCE.md#on-a-radxa-orion-o6).

On this host fast mode runs near-exact's FP32 prefill path, since its INT16
projections and BF16 attention are x86-only. The plan row and the records
name the FP32 projection kernel `panel-neon` here, as in
`plan: … projections panel-neon, attention neon`: the 8-lane FP32 panel
kernel in its NEON instantiation. Library book resume matching compares projections by kind,
and `panel-neon` is the same FP32 kind as `panel-avx2` and `panel-avx512`,
so records that earlier builds wrote here with `panel-avx2` resume without
a warning.

Not run on aarch64: the weight-backed ignored gates (`tests/modes.rs` and
the others), `focr eval`, w4 mode, Apple Silicon and Windows on Arm. No
trace hashes are pinned for aarch64.

## Running on Apple Silicon

`tools/m4_check.sh`, which also suits other aarch64 machines, is the
checklist. Run from the repository root, it builds the release binaries and
runs the library tests (NEON against portable), then `focr doctor` and
`focr eval doctor`. When `artifacts/reference/smoke-fp32/trace.safetensors`
exists it runs the ignored gates `gpu_parity`, `cache_layout`, `head_screen`
and `decode_allocations`. It probes memory bandwidth with a single-thread
numpy read, and, given the journal page and `artifacts/model`, benchmarks the
FP32 reference and W8+Q8 profiles with the phase split at the
performance-core and all-core thread counts (on Linux the `hw.` keys it reads
with `sysctl` do not exist, so both counts fall back to `nproc`).

It does not run token agreement on the calibration pages. The Linux aarch64
results above came from running the product commands directly, not from this
script.

`--backend auto` selects NEON; the panel GEMM, prefill tiles, decode
attention, cache scans and the fused row all have NEON instantiations.
Prefill projections of exact mode use the `gemm` crate's own NEON kernels.
Fast mode's BF16 kernels are AVX-512-only and its INT16 projections
x86-only: on ARM, fast mode runs its FP32 prefill.

## Follow-ups

SDOT/I8MM W8 decode kernels for high-bandwidth ARM; an Accelerate backend for
prefill projections on macOS; FP32 AVX-512 panel tiles for Intel hosts
without BF16; the first weights run on Apple Silicon, an M4 (numbers into
MODES.md and PERFORMANCE.md). Other unmeasured work:
[next steps](NEXT-STEPS.md).

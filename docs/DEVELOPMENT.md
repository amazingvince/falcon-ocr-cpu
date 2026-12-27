# Development

Status: current as of 2026-12-19.

## Toolchain

`rust-toolchain.toml` pins Rust 1.94.0 with rustfmt and clippy. Windows
needs the MSVC C++ build tools; CMake and NASM build the vendored SIMD
libjpeg-turbo, and the tokenizer builds Oniguruma with the C compiler.

`tools/build_windows.ps1 <cargo args>` and `bash tools/build_linux.sh <cargo
args>` find installed tools or fetch checksum-verified local copies of NASM
and CMake into `artifacts/tools/` (no global changes); without NASM on
`PATH`, set `ASM_NASM` to the executable. Linux also needs a C compiler and
GNU make. The Linux helper writes binaries to `target/linux/release` by
default, so use that folder in place of `target/release` after
`bash tools/build_linux.sh build --release --locked`.

On macOS, `brew install cmake` provides CMake. `cargo build
--no-default-features` drops the three default features below.

### Cargo features

- `turbojpeg` (default): libjpeg-turbo, which decodes JPEG byte for byte as
  the pinned Pillow does, the decoder the model was run with, and needs
  CMake and NASM. Without it `zune-jpeg` decodes JPEG, and CMake and NASM
  are not needed; PNG is unaffected. The crate does not promise
  libjpeg-turbo's bytes, and so not Pillow's, so its version is pinned
  exactly (`=0.5.17`) and the unit tests hold it to them: the 16 JPEG
  fixtures under `tests/fixtures/images` (grayscale, CMYK and YCCK,
  progressive, restart markers, qualities 10, 75 and 100, and 4:4:4, 4:2:2,
  4:2:0, 4:1:1 and 4:4:0 subsampling; see `tests/fixtures/README.md`) are
  compared with Pillow's decode, and in a build with both decoders with each
  other, as are the fixtures re-marked as extended sequential (SOF1). A new
  version of the crate needs the same comparisons. The fallback does not
  read arithmetic-coded files (SOF9 and SOF10), which libjpeg-turbo reads:
  its error says so and names the default build, which does.
- `clipboard` (default): `focr -c`, through `arboard`: X11 on Linux, so a
  Wayland session needs XWayland (the code reads `DISPLAY` and
  `WAYLAND_DISPLAY` to tell a missing session from an empty clipboard),
  and the native clipboard on macOS and Windows. Without it `-c` still
  parses and fails at run time, telling the user to pipe the file in.
- `download` (default): the first-use model download, through `ureq` with
  rustls ([lookup and download](ARCHITECTURE.md#model-lookup-and-download)).
  Without it a model that is missing fails, saying the build has no
  downloader and giving the `hf download` command that fetches it; the
  lookup and `doctor` are unchanged. The stripped `focr` is about 4 MB
  smaller, from 14.8 MB.
- `gemm-avx512` (off): the `gemm` crate's AVX-512 kernels for FP32
  projections: token-checked, under 2% on Zen 4.

Each default feature can be left out on its own. A `--no-default-features`
build leaves out all three, so it decodes JPEG with `zune-jpeg`, cannot read
the clipboard and cannot download. Adding
`--features turbojpeg,clipboard` to it leaves out only `download`. CI lints
the `--no-default-features` build and runs the aarch64 compile check with
it.

### The executables

The build produces `focr` and the same program under its former name,
`falcon-ocr`. Both call `falcon_ocr::cli::main`. The
[command line](ARCHITECTURE.md#the-command-line) lives in the library
under `src/cli/`. Run `cargo run --release -- doctor` to inspect the host
and model lookup.

Product recognition takes one image and uses batch size 1. The commands
`focr page.png` and `focr run page.png` are equivalent. With an explicit
`run`, put recognition options after it. Keep experiments under
[`focr eval`](CLI.md#research-commands), including `--batch-size` and
`--document-drafts`. The `eval batch` command uses product-mode defaults to
study continuous batching and the page pipeline. It requires `--model DIR`.

## The check

Run the gate from the repository root:

```sh
bash tools/check.sh
```

`tools/check.ps1` is the Windows equivalent. The gate runs:

- `cargo fmt --all -- --check`
- `rustdoc-checker src --strict --mode docs` (when installed)
- `cargo clippy --release --all-targets --locked -- -D warnings`
- `cargo test --release --tests --locked`
- `python tools/check_links.py`

With `--smoke` it also runs one ignored test of `tests/modes.rs`,
`the_binary_writes_the_pinned_smoke_trace`, which runs the built `focr
trace` on the pinned GPU smoke fixture and compares the SHA-256 of the
exact-mode CPU trace it writes with the hash pinned for the target. The
hash lives only in `TRACE_SHA256` there; both scripts just run the test,
which fails and says so on a target with no hash pinned (exit 1).

Lints: `Cargo.toml` sets `clippy::all` and `unsafe_op_in_unsafe_fn` to warn
(denied in the check), `clippy.toml` allows eight arguments, `rustfmt.toml`
sets a 120-column width.

One edit of the library makes `cargo test --release --tests` rebuild every
test executable, and under the release profile (thin LTO, one codegen unit)
each of them optimizes the whole library again. For the edit-and-test loop,
the `quick` profile in `Cargo.toml` is the release profile without LTO and
with 16 codegen units:

```sh
cargo test --profile quick --locked --tests
```

On a Ryzen 7 7700X, rebuilding the test executables after one library edit
took 26 s (206 s of CPU time) under `quick` and 170 s (1,261 s) under
`release`, and the tests that need no weights pass under both. The gate, CI
and the weight-backed gates stay on `release`, the profile the program ships
with.

The Ubuntu CI job also checks public and crate-visible Rust documentation.
Install the checker and run the same gate locally:

```sh
cargo install --git https://github.com/pszemraj/rustdoc-checker.git \
  --rev 0117da4218d0d282ec64c4db741376294f3c6776 --locked
rustdoc-checker src --strict --mode docs
```

`--mode docs` requires documentation without prescribing section headings;
describe behavior, constraints and failures in prose, with `# Safety` for
unsafe functions.

The three trace hashes in `tests/modes.rs` (the first is the smoke trace)
are pinned per C maths library, because the model takes `powf`, `sin`, `cos`,
`exp` and `ln` from it ([PORTABILITY.md](PORTABILITY.md#code-structure)).
There is one
set for `x86_64-pc-windows-msvc` (the UCRT) and one for
`x86_64-unknown-linux-gnu` (glibc 2.39), whose exact-mode hash, `659144c9…`,
is also the one in the
[Linux receipt](../reference/projector-intervention-production.json). A
change to the numerics re-pins both. No other target has pins: there the
smoke test and `tensor_traces_are_bitwise_pinned` fail and say so. The
token-parity gates are separate checks.

## Changing the command line

Give each public option help text on its clap field and update the
[CLI reference](CLI.md). Keep experimental tuning flags hidden.

- Use the library's bounds in the flag parser. Test the endpoints and
  out-of-range values in `src/cli/args_tests/ranges.rs`. Check combinations
  of generation options in `run::check_options` and runner settings in
  `cli::preflight` so commands can reject invalid requests before loading
  weights. Keep the library's own validation for callers outside the CLI.
- If an option names a file or directory, register it for both successful
  parses (`files::named` or `eval::files`) and
  [parser errors](ARCHITECTURE.md#the-commands-own-files)
  (`src/cli/streams/raw.rs`). Otherwise a usage error can append diagnostics
  to that file. Add a valid example to `PARSING` in `src/cli/args/given.rs`.
  The test also inserts an unknown option into each example. In
  `tests/stream_files.rs`, check that redirection leaves the file intact.
- Config keys must preserve the recognized text. When a key changes, update
  the [config reference](../config/config_reference.toml) and check the
  [example](../config/example.toml). The tests in `src/cli/config/tests.rs`
  load both files.

After changing argument definitions, run `cargo test --locked --lib cli::`.
This debug build runs `the_definition_passes_clap_debug_asserts`, which the
release gate skips. For changes that depend on optional features, also run
`cargo test --profile quick --locked --no-default-features --tests`.
Rebuild with defaults before using that profile's binary for a smoke test.

## Tests

- **Library tests** (`cargo test --release --lib`) are bitwise oracles: every
  vector kernel against its portable instantiation or the scalar loop, the
  compact cache against the expanded one, quantized dots against the
  dequantized products, fast exp against the platform exp over the softmax
  domain, the split cache against the compact kernel over its decoded values
  at one position chunk (rotated caches with the rotation as the only pre-
  and post-transform). A fast path without such a test does not ship.

  The FP32 tiles' static softmax keeps no reference order, so its Portable and
  NEON instantiations and both x86 tile widths are compared with a scalar
  oracle of their own
  (`kernels::attention::prefill64::static_shift::tests`), and
  `kernels::tests::fp32_static_softmax_is_near_exact_default_and_never_exact`
  checks that the default plans it for 16-bit bodies only, that the knob
  sets it for 16- and 8-bit bodies, and that an FP32 body never takes it.

  The prefill stages are also compared bitwise across pool sizes
  (`model::pool_tests`, `kernels::tests`), which the page pipeline's second
  pool relies on. A synthetic multilayer forward compares prefix-buffer
  hand-off with independent layer buffers through sealing and the next
  decode step, including a mixed Q8/Q16 cache; a partial first prefix must
  fail before cache mutation. INT16 panel oracles also cover tiny and
  subnormal activation groups.

  The AVX-512 oracles (the 16-lane prefill tiles
  with either softmax, the BF16 attention and its static softmax, the INT16
  VNNI panels, the verification rows under `auto`) return early, or drop their
  AVX-512 arm, on a CPU without AVX-512 F/BW/VL/VNNI/BF16, hosted CI runners
  included; the ignored `kernels::tests::host_runs_every_avx512_kernel`
  checks that the local CPU can exercise all of those kernels.

  The ignored tokenizer-decode and RoPE checks additionally need
  `artifacts/reference/tokenizer-cleanup-v1/fixture.json` and
  `artifacts/reference/rope-operators.safetensors`, respectively; neither is
  included in the fixture download.
- **Integration tests that need no weights** run in CI
  (`cargo test --release --locked --tests`): negative inputs, preprocessing
  fixtures, tokenizer prompts, and `run`'s flags, single-image inputs and
  stdout checks (`tests/run_cli.rs`). The router's parity tests (library)
  compare its 26 statistics, both tree scores and the route bit for bit with the
  Python specification on synthetic pages and the decode fixtures.
  Other CLI tests cover [preflight checks](../tests/preflight_commands.rs)
  across commands and [output files](../tests/output_files.rs) under
  redirection.
  - `tests/config.rs`: the config file end to end, with its own config,
    cache and home folders and every proxy variable pointed at a closed
    port, so that a download that should not happen fails. Each run names
    its file with `--config`, except the tests of the default location, which
    are Unix only (Windows names that folder through a known-folder lookup
    that no variable redirects).
  - `tests/model_lookup.rs` (Unix only, for the same reason): where `focr`
    looks for the model and what it says when nothing holds it, with the
    cache folder redirected through `XDG_CACHE_HOME` (and `HOME` on macOS).
  - `tests/clipboard.rs`: the usage errors of `-c` and the failures of a
    session or a build that has no clipboard; the display variables are
    removed from the child and its stdin never ends, so a run that read
    stdin would hang and fail the test. No test reads a real clipboard.
  - `tests/closed_stdout.rs`: `doctor`, `eval doctor` and `eval route` with
    a stdout pipe whose reader has closed exit 1 and print nothing.
  - `tests/diagnostics.rs`: the lines on stderr (`--color`, `NO_COLOR`,
    `-q`, `-v` and what `focr eval` prints), and that `doctor` prints text
    and `eval doctor` JSON by default.
  - On Linux with the `download` feature, `tests/status_signal.rs` checks
    that SIGTERM ends a run promptly even when a pseudo-terminal blocks
    status output (`tcflow`, Ctrl-S). The test holds a download lock in a
    temporary cache folder and sets a proxy that refuses every connection.

  The `cli` helper in `tests/support/cli_run.rs` passes `--offline`
  and, unless given a config file, `--no-config`. Use a temporary working
  directory and name the model folder when its contents matter. Offline
  lookup can still find a developer's cached model. For lookup tests,
  `tests/support/lookup_sandbox.rs` redirects the cache on Unix and names
  an empty model folder on Windows, where the system locates the cache
  independently of `HOME` and `XDG_CACHE_HOME`.

  Build expected paths with `Path::join` and `.display()` so separators
  match the platform. Apply the same `#[cfg]` conditions to platform-only
  tests and the imports and helpers used only by those tests.

  The unit tests drive the download store with scripted in-memory sources and the
  lookup with temporary folders; the one test that downloads
  (`cli::fetch::tests::live_download_resumes_and_verifies`, about 20 MB) is
  ignored and needs `FOCR_FETCH_LIVE_DIR`.
- **Ignored integration gates** need `artifacts/` (the pinned checkpoint,
  the GPTQ overlay, the packed files, the GPU smoke reference and the corpus).
  `python scripts/fetch_fixtures.py` downloads the FP32 GPU smoke record and
  the original GPTQ overlay and verifies their digests. Get the checkpoint
  with `scripts/fetch_reference.py` and the packed files from the catalogue:

  ```sh
  cargo test --release --locked --test modes --test gpu_parity --test cache_layout --test weight_layout \
    --test batch_parity --test batch_trace --test decode_allocations --test head_screen -- --ignored
  ```

  `tests/modes.rs` is the mode gate: exact mode under the automatic
  configuration reproduces the GPU smoke tokens; near-exact and fast reproduce
  `tests/fixtures/modes/*.json` on hosts with the fixtures' prefill kernels.
  A kernel mismatch fails and reports both plans. Set
  `FALCON_OCR_ALLOW_FIXTURE_KERNEL_SKIP=1` to explicitly permit skipping
  that comparison ([mode fixtures](../tests/fixtures/modes/README.md)).
  Packing round-trips the checkpoint loader and matches the published files.
  Speculation, the decode team, drafts, the head and the explicit AVX2 backend
  preserve the gate's fixture tokens. The repetition stop yields a prefix,
  and the three trace hashes are pinned.

  `decode_allocations` counts heap allocations in the decode window of
  single pages, cohort batches and continuous batching on its persistent
  decode team. It does not measure the step-by-step fallback of continuous
  batching (`Rows::step_inner` without a persistent team), which a cache
  that is not split selects and no mode's default cache is: that path
  builds its decode team inside the decode window, so a pool thread's first
  step there can allocate once.

  The speculative-drafter regression uses only the three packed modes,
  tokenizer/configuration and published draft head in `artifacts/packed`,
  plus `artifacts/corpus/v3/3f294b5e60a0c2d4/canonical-rgb.png` and
  `artifacts/reference/smoke-fp32/canonical-rgb.png`:

  ```sh
  cargo test --release --locked --test modes \
    speculative_drafters_verify_accept_and_preserve_tokens_in_every_mode \
    -- --ignored --nocapture
  ```

  It compares n-gram, trained-head and combined drafting against disabled
  speculation in each mode, with three-token n-gram matches and a 64-token
  output cap. Decode callbacks must show multi-row verification and fewer
  target-model steps than plain decoding, proving drafts were accepted;
  tokens and stop reasons must match. Packed exact mode must reproduce the
  [published GPU smoke tokens](../reference/official-smoke-fp32.json).
  Missing assets fail the test. The self-hosted `weights` CI job runs it
  nightly and on manual dispatch.

  `tests/batch_parity.rs` compares the library's fixed cohorts, continuous
  batching and page pipeline with sequential pages: tokens, stops, input
  sizes, crops and routes, the safety
  net included, in the reference configuration and with the packed
  near-exact and fast files under the automatic one. It also checks that a
  page the safety net reads again counts its file decoding before its first
  token and once in its total, alone, batched and pipelined.

  `tests/batch_trace.rs` checks that traced cohorts and
  streamed runs name each page's tensors by its input index (`request.{i}`
  for a prefill or a page that runs alone, `batch.{i}` for a cohort's joint
  decode), singleton cohorts and pages dropped from a cohort included.

  `tests/weight_layout.rs` checks that phase-packed weights give the
  unpacked layout's tokens and tensors bit for bit: the teacher-forced GPU
  smoke trace, a mixed cohort under both cache layouts, and full 2-, 4- and
  8-row batches.

  `cargo test --release --locked --test negative_inputs --test margin_crop
  --test run_cli -- --ignored --test-threads=1` checks the entry points.
  With `artifacts/model`: every public entry point rejects invalid requests
  before model work, including tensor traces and teacher scoring with the
  margin crop, and a page with margins reports its crop and fewer input
  tokens on every entry point.

  After changing recognition output or diagnostics, run the ignored
  `run_cli` cases above. They check text and JSON, stdin, closed streams,
  the summary and the repetition warning. They also compare `eval batch`
  records with single-image runs. The full target needs the published
  packed models and draft heads in `artifacts/packed` and the looping page
  `artifacts/corpus/v3/95928a9b09ccac9e/canonical-rgb.png`.

  For changes to `doctor --load` or `eval doctor --load`, run the separate
  target that uses the packed W4 file and the FP32 checkpoint.

  ```sh
  cargo test --release --locked --test doctor_load -- --ignored --test-threads=1
  ```
- **W4 draft-head packing** checks the published three-feature head against
  its [FP32 source](https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu/blob/e4262befc0dc1b842d9f8027b9506fd7d202f10b/falcon-ocr-v1.5-draft-head-w4-source.safetensors).
  The shared `falcon-ocr-v1.5-draft-head.safetensors` comes from a different
  training run. The source is only needed for verification. Fetch both
  files at the same revision and run this test from the repository root.

  ```sh
  hf download BEE-spoke-data/falcon-ocr-v1.5-cpu \
    falcon-ocr-v1.5-draft-head-w4-source.safetensors \
    falcon-ocr-v1.5-draft-head-w4.safetensors \
    --revision e4262befc0dc1b842d9f8027b9506fd7d202f10b --local-dir artifacts/draft-probe
  FALCON_OCR_DRAFT_HEAD=artifacts/draft-probe/falcon-ocr-v1.5-draft-head-w4-source.safetensors \
  FALCON_OCR_DRAFT_PACKED=artifacts/draft-probe/falcon-ocr-v1.5-draft-head-w4.safetensors \
  cargo test --release --locked --lib prepacked_head_matches_w4_quantization_of_fp32_head -- --ignored
  ```

  The test checks the source SHA-256 recorded in the W4 header before it
  compares the vocabulary, normalization weights and quantized projections.
- **Draft head parity and timing** needs an exported head, its
  `<head>.fixture.json` sidecar and `artifacts/model`.
  `FALCON_OCR_DRAFT_HEAD=<head>.safetensors cargo test --release --lib
  -- --ignored --nocapture matches_the_pytorch_chain draft_step_profile`
  checks the Rust chain against the PyTorch fixture written by
  `export_head.py` (equal tokens up to the first
  near tie) with FP32 and INT8 drafter caches, and prints the draft-step
  timing probe (warm and cold). The published head does not include the
  parity sidecar, and the fixture download does not supply it.
- **Token agreement** against the FP32 anchor
  ([below](#token-agreement)) measures flips and KL;
  [mode comparisons](MODES.md#the-metric).
- **Python**: `python -m unittest discover -s <folder> -p "test_*.py"` for
  `research/corpus-qualification/tests` and
  `research/quantization-feasibility/tests` (CI runs these two; they need
  `pillow`, `rapidfuzz` and `numpy`); `ruff check tools`
  (`pyproject.toml`). The tools have their own tests (`tools/tests`:
  `pdf_to_pages.py` on PDFs they build, the W8 overlay tools' exception
  columns on synthetic Grams): `pip install -r requirements/tools.txt`, then
  `python -m unittest discover -s tools/tests` and `ruff check tools/tests`
  (the `tests` exclude in `pyproject.toml` skips that folder in `ruff check
  tools`).

Fixture generation: [preprocessing, decode and router fixtures](../tests/fixtures/README.md)
and [mode fixtures](../tests/fixtures/modes/README.md). Regenerate a fixture
only when the numerics change on purpose. Document the effect on tokens
and name the regenerated fixtures in the commit.

The full weights gates also require the original overlay and GPU outputs,
not just the downloadable packed files. The frozen reference preflight
pins its recording GPU and environment; a cross-check on another setup is
not a replacement receipt. Run available gates and report missing inputs
separately rather than regenerating fixtures to make a check pass.

### The `weights` CI job

Nightly and on manual dispatch, a self-hosted runner labelled
`falcon-weights` with `artifacts/` and upstream's
[calibration reference](#token-agreement) runs these steps. Run them by hand
from the repository root on a machine with the same inputs.

The job selects test executables by name. When splitting up a test file,
keep its ignored cases in a module of the selected target, as
[`tests/run_cli.rs`](../tests/run_cli.rs) does for
[`weights.rs`](../tests/run_cli/weights.rs).

```sh
cargo build --release --locked --bins
cargo test --release --locked --test modes --test gpu_parity --test cache_layout \
  --test batch_parity --test batch_trace --test decode_allocations --test head_screen -- --ignored
cargo test --release --locked --test negative_inputs --test margin_crop --test run_cli \
  -- --ignored --test-threads=1
# The 12 GPTQ capture pages at 8192 steps
bash tools/agree_queue.sh artifacts/phase4/agree/ci tools/gptq-calibration-pages.txt 8192 \
  near-exact=w16-body-kv-q16 fast=w8-body-kv-q8=artifacts/model/w8-gptq.safetensors
```

On an AVX-512 F/BW/VL/VNNI/BF16 CPU, run the library tests and confirm the host
can exercise all the AVX-512 kernels. Both commands work without model files.

```sh
cargo test --release --lib --locked
cargo test --release --lib --locked -- --ignored --exact kernels::tests::host_runs_every_avx512_kernel
```

## Token agreement

For the prefill default evaluations, [verify the archive and extract its page
manifests and
locks](../research/corpus-qualification/README.md#archived-prefill-gate-inputs)
before using their research scripts. The recorded budgets and results are
readable in `reference/`; the [provenance
note](../reference/prefill-gate-provenance-v3.md) maps their original source
commits to the integrated history.

`focr eval agree` takes an FP32 reference from a
`focr eval --profile reference bench` report. Use upstream's
`artifacts/phase4/checks/calibration-reference.json` when available;
otherwise build a reference from `reference/corpus-v3-calibration-lock.json`
with up to 512 tokens per page. For the metric and the two anchor sets, see
[mode comparisons](MODES.md#the-metric). The fixture download does not
include the upstream reference.

`agree` names a page by the folder of its image, as the reference report
does, and reads the report and any `--reference-topk` file once, before the
model loads. It refuses there, naming the file, a page that either lacks (or
whose top-K lists have fewer steps than the run scores), two images whose
folders share a name, a report that names a folder twice, and options that
no page can run with, so that a long run does not fail on its last page.
`capture-gram` and `bench` check their options in the same place.

From the repository root (bash; `focr` from `cargo build --release
--locked`), writing to the git-ignored `artifacts/agree/`; to use
upstream's reference, skip the two commands that make one and set `REF` to
its path:

```sh
B=target/release
W8=artifacts/model/w8-gptq.safetensors
A=artifacts/agree
mkdir -p $A
# This host's FP32 reference: the calibration lock's 64 pages, 512 tokens each
python - > $A/calibration-pages.txt <<'EOF'
import json
for page in json.load(open("reference/corpus-v3-calibration-lock.json"))["pages"]:
    print(page["canonical_path"])
EOF
$B/focr eval --profile reference bench $(cat $A/calibration-pages.txt) \
  --max-new-tokens 512 --warmup 0 --samples 1 --report $A/calibration-reference.json
REF=$A/calibration-reference.json   # upstream's: artifacts/phase4/checks/calibration-reference.json
# The anchor pages: the reference's pages outside the GPTQ capture set.
python - $REF > $A/anchor-pages.txt <<'EOF'
import json, sys
from pathlib import PureWindowsPath as P  # reads / and \
capture = {P(path).parent.name for path in open("tools/gptq-calibration-pages.txt").read().split()}
for page in json.load(open(sys.argv[1]))["inputs"]:
    if (name := P(page["path"]).parent.name) not in capture:
        print(f"artifacts/corpus/v3/{name}/canonical-rgb.png")
EOF
# FP32 top-K log-probabilities along the reference tokens, to score KL against
$B/focr eval --profile reference agree $(cat $A/anchor-pages.txt) \
  --reference $REF --max-steps 512 --report $A/fp32.json --dump-topk $A/fp32-topk.json
# One agreement arm: flips and KL against FP32 (tools/agree_queue.sh runs several)
AGREE_BIN=$B/focr AGREE_REFERENCE=$REF AGREE_ARGS="--reference-topk $A/fp32-topk.json" \
  bash tools/agree_queue.sh $A/arms $A/anchor-pages.txt 512 fast=w8-body-kv-q8=$W8
```

`tools/agree_queue.sh <out> <pages> <steps> name=profile[=overlay] ...`
runs one `agree` per arm with `--exp fast --backend avx2`. It scores against
upstream's file unless `AGREE_REFERENCE` names another report, so leave that
variable out only when `REF` is upstream's; `AGREE_BIN` defaults to
`target/release/focr`, else `focr.exe`.

The FP32 top-K run has 0 flips by construction; an arm's `kl_mean` is
KL(FP32 ‖ arm) over the top 32 tokens per step.

The scripts in `tools/` (`agree_queue.sh`, `make_gptq_overlay.sh`,
`m4_check.sh`, and the smoke trace of `check.sh` and `check.ps1`) run `focr`
with `--no-config`, so a developer's config file never reaches them; in
`agree_queue.sh` the flag comes first, so `AGREE_EXTRA` can still name a
`--config` of its own.

8-bit arms take fast mode's default INT16 prefill projections, under
`--backend avx2` on their AVX2 kernel. The 7700X exception-column and
rotated-cache arms in MODES.md, and upstream's 24,262-step fast-mode
result, ran before that default, on FP32 projection panels; add
`AGREE_EXTRA="--tune prefill-projections=fp32"` to reproduce them.

16-bit arms take near-exact's default static softmax in the FP32 tiles
(`avx2-static` under `--backend avx2`). The 7700X near-exact and 16-bit
rotated-cache arms in MODES.md, and upstream's 24,262-step near-exact
result, ran before that default, with the online softmax; add
`AGREE_EXTRA="--tune prefill-softmax-fp32=online"` to reproduce them. That
setting leaves 8-bit arms under `--backend avx2` unchanged, since their
FP32 tiles default to the online softmax.

## Rebuilding packed files and experimental overlays

Published packed models and draft heads carry format identifiers defined
in `src/model/packed.rs` and `src/draft_head.rs`. Coordinate layout or
metadata changes with the maintainer first. They require a new identifier
and republishing the affected files.

The FP32, INT16 and GPTQ INT8 packed files use the pinned FP32 checkpoint;
fast mode also needs a GPTQ overlay. Install the Python helpers with
`python -m pip install -r requirements/tools.txt`. Before rebuilding fast,
restore the pages in [the calibration list](../tools/gptq-calibration-pages.txt)
using [restore_corpus.py](../research/corpus-qualification/scripts/restore_corpus.py).
It takes `--images` pointing to the local OmniDocBench `images/` directory,
`--annotations` pointing to its `OmniDocBench.json`, and
`--lock reference/corpus-v3-calibration-lock.json`. Use the dataset revision
and Pillow version recorded in [that lock](../reference/corpus-v3-calibration-lock.json).

Fetch the checkpoint, build, and pack:

```sh
python scripts/fetch_reference.py --output artifacts/model
cargo build --release --locked --bins
mkdir -p artifacts/repacked
target/release/focr --mode exact pack \
  --output artifacts/repacked/falcon-ocr-v1.5-fp32.safetensors
target/release/focr --mode near-exact pack \
  --output artifacts/repacked/falcon-ocr-v1.5-int16-g64.safetensors
bash tools/make_gptq_overlay.sh
target/release/focr --mode fast pack \
  --output artifacts/repacked/falcon-ocr-v1.5-int8-gptq-g64.safetensors
```

`fetch_reference.py` verifies the checkpoint against its SHA-256
(`3df91e40…`). Exact mode can load the published FP32 file directly, and the
published fast file already contains the GPTQ overlay that
`tools/make_gptq_overlay.sh` builds as `artifacts/model/w8-gptq.safetensors`.
The original overlay's digest is pinned by
`tests/fixtures/modes/fast-journal-300.json`, and `python
scripts/fetch_fixtures.py` downloads that overlay and the GPU smoke record
that the validation gates use. Experimental overlays with FP32 exception
columns are described in
[MODES.md](MODES.md#exception-columns-experimental).

Choose a new output directory for each build. The overlay helper captures
activation Gram matrices (`XᵀX`) on 12 calibration pages, then quantizes
88 body matrices with GPTQ act-order; it takes about 20 minutes on a
16-core desktop. `REUSE_GRAMS=1` reuses the existing Gram directory without
checking which pages produced it. On Windows, use the `.exe` binary paths;
the helper's `BIN` defaults to `target/release/focr`, else `focr.exe`.

To investigate exception columns with existing Grams:

```sh
python tools/w8_proxy.py --gram-dir artifacts/w8/gram \
  --include 'feed_forward\.w2' --jobs 16
EXCEPTIONS=4 REUSE_GRAMS=1 bash tools/make_gptq_overlay.sh
target/release/focr --mode fast \
  --w8-artifact artifacts/model/w8-gptq-exc4.safetensors run page.png
target/release/focr --mode fast \
  --w8-artifact artifacts/model/w8-gptq-exc4.safetensors pack \
  --output artifacts/repacked/fast-exc4.safetensors
```

`page.png` is a page you supply. `tools/w8_proxy.py` reports each matrix's
top-k activation energy and activation-weighted output error,
`sqrt(tr(ΔW G ΔWᵀ) / tr(W G Wᵀ))`, for round-to-nearest and GPTQ with
k = 0, 1, 2, 4, 8, 16 exception columns. `--overlay` evaluates an existing
v2 overlay offline. This proxy can narrow the choice in minutes before a
model run; it is not a held-out quality gate.

`tools/w8_variants.py --exceptions N --exceptions-include REGEX` keeps
the N highest-energy input columns of each matching matrix;
`--exception-select error` weights selection by expected rounding error.
For column values, compensation, format and fidelity, see
[exception columns](MODES.md#exception-columns-experimental).

## Measuring performance and input changes

Compare arms only within one interleaved run on the same quiet host.
Background work changes timings; a running GPU job (training or vLLM)
slowed CPU decode by about 30% in the draft-head experiments. Record the
resolved plan, including the decode team, and pin it when comparing arms
whose automatic choices differ.
[Measurements and host-specific limits](PERFORMANCE.md).

For bandwidth, the decode floor, and a reference-profile timing report:

```sh
B=target/release
PAGE=artifacts/corpus/v3/3f294b5e60a0c2d4/canonical-rgb.png
OUT=artifacts/measure-journal
mkdir -p "$OUT"
$B/focr --model artifacts/packed doctor --load --probe
$B/focr eval --profile reference bench "$PAGE" \
  --samples 3 --report "$OUT/reference.json"
```

For near-exact on a Ryzen 9 7950X (16 cores, 32 threads), Windows 11,
`doctor --load --probe` reports its load time and the bandwidth probe as:

```text
load: 7 ms, screened head 53 MB
probe: 512 MB x5 on 16 threads: 51.3 GB/s median; decode floor 7.83 ms/token
```

The page needs the restored corpus. Choose a new `OUT` for another run;
`bench` refuses an existing report.

`eval bench` uses profile defaults and fixed cohorts. For product-mode
continuous batching and overlapped prefill, use
[`eval batch`](CLI.md#research-commands).

`--tune phases=1` prints the forward phase split, with a `seal` phase, and
on Linux memory samples, `memory <label>: rss=<MB> hwm=<MB> anon=<MB>
file=<MB>`, at load, preprocess, embed, layers 5, 10, 15 and 20, forward,
sealed, released and decode. Library batches with phase timing also
report the verifier phases by packed row count. The `batch drafts` line
counts all proposed tree nodes and the matching children along the verified
paths, excluding the bonus token. Its elapsed time covers draft updates,
proposals and packing.

`--tune prefill-profile=1` prints prefill-attention stage cycles. Use
explicit profiles or `--model-file` and runner flags to measure the
configuration you intend.

Other measurement entry points:

| Tool | What it measures |
|---|---|
| `python research/phase4-hillclimb/attempt3/ab.py --help` | Interleaved fresh-process A/B of two binaries on the same pages |
| `python research/draft-head/cpu_ab.py --help` | Interleaved drafter settings and token identity, fast mode by default; each image runs in a fresh process, so wall time includes model loading. `@<exe>` selects a current binary, `@@<exe>` the legacy multi-image protocol |
| `cargo test --release --locked --lib panels::panel::tests::prefill_throughput_probe -- --ignored --nocapture` | Panel GEMM versus the `gemm` crate at prefill shapes; the recorded 7950X result was 1.7-1.8 TFLOP/s |
| `PROBE_OUTPUTS=a.jsonl:b.jsonl cargo test --release --locked --lib repetition::probe::recorded_outputs_probe -- --ignored --nocapture` | Replays the `token_ids` of every JSON line in the listed files (`run --json` output or library book records) through the repetition stop without loading model weights: where the exact and the counting rule would end each output, its most counting cycles, the text around each counting cut, and the time both rules take per token |
| `cargo run --release --locked --example ocr_bench -- --help` | Warm canonical-RGB recognition, with input and model hashes in its reports; provide images, CPU/environment labels and an output path |

For margin cropping, run a few dozen of your own book pages in the same
mode with and without `--crop-margins`. Compare each page's token ids,
character edit distance divided by the uncropped text's length, stop
reason, `total_ms`, and CER against ground truth when available.
`research/resolution-router/analyze_agreement.py` uses that text-distance
measure. Read the changed pages: lost page numbers or marginal notes are
failures even if the run is faster.

## Adding an instruction set

Implement `simd::Simd` for it (every method, including `sum_tree`, the pair
operations and `exp_unchecked`), add the `#[target_feature]` entry wrappers
next to the existing ones (`kernels/attention/decode64.rs`, `panels/panel.rs`,
`model/fused.rs`, `quant/linear/dot.rs`), extend `kernels::Simd` and `Backend`,
and run the library tests on that machine: they compare the new
instantiation with `Portable` bit for bit. Then run `tools/m4_check.sh`-style
checks with weights: smoke trace, token agreement, a speed report.

## Knobs for experiments

`--exp exact|fast` selects the online prefill exp; the static tiles' fixed
polynomials and NEON's polynomial exp do not change with it.
`--tune key=value` (repeatable) takes:

- `prefill-bf16=off|attention` (BF16 prefill attention in fast mode, default
  `attention`)
- `prefill-projections=fp32|i16` (FP32 or INT16 activations in fast mode's
  prefill projections, default `i16`; see
  [MODES.md](MODES.md#int16-projections-and-static-softmax))
- `prefill-softmax=online|static` (the online softmax or the static one
  without running maximum in fast mode's BF16 prefill attention, default
  `static`; same section)
- `prefill-softmax-fp32=online|static` (the same choice in the FP32 prefill
  tiles of 16- and 8-bit bodies on x86; by default static for 16-bit bodies
  and online for 8-bit ones; it does not affect a BF16 plan or that plan's
  FP32 fallback calls, but it selects a library near-exact escalation
  rerun's softmax; see
  [MODES.md](MODES.md#static-softmax-in-the-fp32-tiles))
- `split-chunks=1..4` (position chunks of the split cache scan)
- `decode-exp=exact|fast` (the exp of decode attention over split caches;
  overrides the cache-mode and `--exp` default; pin it when comparing
  caches, see [MODES.md](MODES.md#rotated-kv-cache-experimental))
- `kv-layers=0,3` (whole layers at Q8 in a Q16 or `q4r` cache; see
  [MODES.md](MODES.md#whole-layer-q8-in-the-q16-cache-experimental))
- `phases=1` (phase split of forwards on stderr, with a `seal` phase, and on
  Linux memory samples)
- `prefill-profile=1` (prefill attention stage cycles)
- the draft head's `draft-backoff=N`, `draft-window=N`, `draft-kv=f32|q8`
  and `draft-gate=token|path`
- the adaptive escalation probes `routed-margin-floor=F` (minimum mean top-2
  logit margin over the first 64 tokens of an adaptive routed attempt before
  `FinishReason::LowConfidence` reruns; `0` disables) and `strict-digits=N`
  (minimum count of low-margin `L_top1 - L_top2 < 1.25` digits on a `w4`
  tabular page before library escalation rereads it in `fast` mode;
  `0` disables)

Any other key, such as `prefill-bf16-w16`, is an error. Only the four
`prefill-bf16`, `prefill-projections` and `prefill-softmax*` knobs,
`split-chunks`, `decode-exp` and `kv-layers` change single-pass rounding
(`routed-margin-floor` and `strict-digits` only decide whether an adaptive
attempt reruns or escalates), `split-chunks` and `decode-exp` that of
split-cache decode attention and `kv-layers` the precision of the listed
layers' caches; the others schedule or measure (`Tuning` in
`src/config/tuning.rs`).

`--kv-cache compact|f32-split|q16|q8|q8r|q4r` (`focr` run and doctor)
replaces the KV half of the resolved profile; the plan and every result
name the profile that runs, a research one unless it is a mode's own.

These flags are hidden from `--help` and configured through CLI arguments.
Apart from the environment a program usually honours (`NO_COLOR` and
`CLICOLOR` for colour, `DISPLAY` and `WAYLAND_DISPLAY` for the clipboard,
the proxy variables for downloads, `RAYON_NUM_THREADS` for the pool size
and the user's cache and config folders), environment-variable controls
belong to tests and probes, including the [workspace and KV diagnostics](#diagnostic-environment-controls).

## Diagnostic environment controls

The workspace diagnostic (`tests/prefill_workspace.rs`) needs the pinned
checkpoint and GPU smoke input. Choose a fresh trace path for each run;
the test writes a SafeTensors trace and a JSON sidecar with the same base
name.

| Variable | Used by | Meaning |
|---|---|---|
| `FALCON_OCR_MODEL` | Tokenizer test and repetition output probe | Model directory for the tokenizer; default `artifacts/model` |
| `FOCR_WORKSPACE_TRACE` | `mixed_batch_workspace_trace` | Required output trace path |
| `FOCR_WORKSPACE_CACHE_LAYOUT` | `mixed_batch_workspace_trace` | `expanded` (default) or `compact` |
| `FOCR_WORKSPACE_BASELINE` | `mixed_batch_workspace_trace` | Optional completed trace to compare by tensor name, dtype, shape and bytes |
| `PROBE_MODE` | `quant::kv::probe::verify_rows_probe` | Cache format: `q8` (default), `q16`, `f32`, `q8r` or `q4r` |
| `PROBE_THREADS` | `quant::kv::probe::verify_rows_probe` | Thread count (default 12) |
| `FOCR_FETCH_LIVE_DIR` | `cli::fetch::tests::live_download_resumes_and_verifies` (ignored) | Folder the test downloads about 20 MB into; required |

The KV verification-row timing probe builds synthetic caches and needs no
model files. `focr eval bench` also reads `PROCESSOR_IDENTIFIER` as optional
host metadata in its reports; it does not configure inference.

## Gotchas

- A backwards clock jump makes cargo skip rebuilds (sources older than
  artifacts): `cargo clean -p falcon-ocr` before an A/B.
- Run `cargo test` alone; a second concurrent cargo command can leave it
  printing nothing.
- The packed round-trip gate writes all three packed modes to temporary
  files at once, about 2.6 GB.
- Keep the mapped checkpoint or packed file unchanged while a `Model` is
  alive.
- libjpeg-turbo's CMake build stamps the day it runs into the library
  (`libjpeg-turbo version 3.1.0 (build YYYYMMDD)`), which made the static
  library, and so every executable linked with it, differ from one day or
  checkout to the next. `.cargo/config.toml` sets `SOURCE_DATE_EPOCH`, which
  CMake uses for that date, so two checkouts build the same bytes and a
  compiler cache can serve one from the other. It applies to commands run
  inside the repository; an environment that sets the variable keeps its
  own value.
- `timings.transformer_prefill_ms` has included the per-layer seal since
  2026-11-06; earlier reports, and the transformer-prefill figures recorded
  before then in [PERFORMANCE.md](PERFORMANCE.md), exclude it. Compare
  `prefill_ms` across that change.

## Repository layout

| Path | Holds |
|---|---|
| `src/` | The library, the command line (`src/cli/`) and the executables (`src/bin/`) |
| `tests/` | Rust gates and fixtures |
| `examples/ocr_bench.rs` | Warm end-to-end recognition from canonical RGB buffers |
| `config/` | The config file's reference and a minimal example |
| `tools/` | Build, model and PDF helpers |
| `docs/` | The command line, architecture, modes, performance, portability, development; `docs/assets/` holds the README's images |
| [`scripts/`](../scripts/README.md) | Frozen GPU-reference scripts. Receipts hash them by path, so leave their names and contents unchanged |
| `reference/` | Add new versioned receipts and locks. Preserve the originals |
| `requirements/` | Dependency pins. Rerun the corresponding reference or evaluation when changing them |
| `research/` | The indexed history of every experiment ([research/README.md](../research/README.md)) |

# Falcon-OCR CPU runner

A Rust library and CLI that runs the Falcon-OCR v1.5 vision-language model
(pinned revision `fe757d59…`) on CPUs: full-page plain OCR of PNG and JPEG
pages, no GPU, no Python at inference time. Near-exact mode is the default;
fast mode trades fidelity for speed with 8-bit weights. The runner reports
its model, kernels and thread plan with each result.

Download the kernel-ready weights and draft head from
[BEE-spoke-data/falcon-ocr-v1.5-cpu](https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu).
Filenames identify the body weight encoding: FP32, INT16 group-64 or GPTQ
INT8 group-64. The [model catalog](docs/MODES.md#packed-model-files) maps
files to modes.

## Quickstart

Install Rust through rustup (the repository selects Rust 1.94.0), a C
compiler, CMake and NASM. Linux also needs GNU make; Windows needs the MSVC
C++ build tools. [Building](#building) covers the platform helpers and the
build without libjpeg-turbo. Python runs the download tool and optional
helpers; inference runs entirely in Rust.

Clone the repository, then build and download the model files:

```sh
git clone https://github.com/amazingvince/falcon-ocr-cpu.git
cd falcon-ocr-cpu
python -m pip install huggingface_hub
cargo build --release --locked
hf download BEE-spoke-data/falcon-ocr-v1.5-cpu --local-dir models/falcon-ocr-cpu
target/release/focr --model models/falcon-ocr-cpu doctor --text --load
target/release/focr --model models/falcon-ocr-cpu run page.png --text
target/release/focr --model models/falcon-ocr-cpu --mode fast run page.png --text
target/release/focr --model models/falcon-ocr-cpu --mode exact run page.png --text
```

The executable is `focr`; the build also writes `falcon-ocr`, the same
program under its former name.

`doctor --load` verifies that the model loads and prints the chosen plan and
load time. Replace `page.png` with a PNG or JPEG page. `run` prints its
recognized text (`--text` says so explicitly); with `--json` it prints one
JSON line per page with the text, token ids, stop reason, timings and plan,
in input order. For whole books and PDFs, see
[Books and PDFs](#books-and-pdfs).

## Modes

| Mode | Body weights | Teacher-forced flips (24,262 steps) | Journal page, 7950X | Use when |
|---|---|---:|---:|---|
| `exact` | FP32 | 0 | 38 s | you need FP32's tokens |
| `near-exact` (default) | 16-bit | 1 | 21.5 s | general use, handwriting and degraded scans |
| `fast` | 8-bit GPTQ | 63 | 12.6 s | printed pages where speed matters |

FP32 means 32-bit floating point. A flip is a different greedy token choice
when each mode receives the same reference-token prefix.

The journal page has 6,544 input tokens. The table records a Ryzen 9 7950X
on Windows 11 without the draft head. Its near-exact and fast measurements
use FP32 projection panels and online softmax. On a Ryzen 7 7700X,
transformer prefill is faster with fast mode's
[INT16 projections and static softmax](docs/MODES.md#int16-projections-and-static-softmax)
and near-exact's [FP32 static softmax](docs/MODES.md#static-softmax-in-the-fp32-tiles).
Near-exact is recommended for handwriting and degraded scans, where fast
mode failed its held-out budgets.

Exact mode matched FP32's tokens on every page measured. Its default
kernels can change the last bits of logits; `RunnerConfig::reference()` is
the configuration used for CPU tensor traces. Fast-mode tokens can differ
with the CPU's BF16 support, and x86 and aarch64 can differ in every mode.
An experimental `--mode w4` tier runs QAT-retrained mixed 4/8-bit weights
with a 4-bit rotated KV cache; its text differs from the three production
modes above and no registered held-out gate qualifies it. See
[Modes](docs/MODES.md) and
[Experimental 4-bit QAT mode](docs/MODES.md#experimental-4-bit-qat-mode) for
storage, numerical choices and side-by-side comparisons.

## What `auto` decides

The runner uses the mode's packed file in `--model`. Without it, exact reads
the FP32 checkpoint; near-exact and fast quantize at load, and fast needs the
GPTQ overlay. The recorded quantized-file load is about 10 ms. Prefill
processes the input page; decode generates its output tokens. The runner
picks kernels for the host, uses all logical CPUs for prefill, and tunes the
decode team to the smallest within 2% of the fastest.

By default it drafts up to four tokens per step and verifies each against
the model's greedy choice. The downloaded
`falcon-ocr-v1.5-draft-head.safetensors` is used automatically when it sits
next to the model files (`--mode w4` prefers
`falcon-ocr-v1.5-draft-head-w4.safetensors` when present); without it the
runner uses n-gram drafts. Threads, drafting and the screened head do not
change tokens.

The repetition stop ends cycles of at most 128 tokens after at least
`max(256, 4 × cycle)` repeated tokens, and counting loops, whose cycles
differ only in numbers that each move by a fixed step, after 128 cycles
spanning at least 256 tokens
([loops](docs/MODES.md#loops-and-the-repetition-stop)). Without
`--max-new-tokens`, the 8,192-token cap is lowered when the input leaves
less of the 16,384-token context (`budget_clamped` in the result). Both can
end a page early without changing preceding tokens;
`--stop-repetition=false` lets loops run. Long templated forms can match the
counting rule too. When repetition ends a page, `run` warns on stderr with
the input name and disabling flag, including with `--text`.

`doctor` prints the plan without reading tensors; `--load` times model
loading and `--probe` measures memory bandwidth and the decode floor.
For model and thread selection, see
[automatic configuration](docs/ARCHITECTURE.md#automatic-configuration).

Example load and probe output for near-exact on a Ryzen 9 7950X (16 cores,
32 threads), Windows 11:

```text
load: 7 ms, screened head 53 MB
probe: 512 MB x5 on 16 threads: 51.3 GB/s median; decode floor 7.83 ms/token
```

## Command line

`target/release/focr --help` lists the commands; `falcon-ocr` is the same
program under its former name and takes the same flags. Recognition needs
no subcommand: `focr page.png --text` is `focr run page.png --text`.

A config file can set the defaults of `--text`/`--json`, `--color`, `-q`,
`--model` and `--offline`; a flag still overrides it for one run.
[config/config_reference.toml](config/config_reference.toml) lists its keys
and where `focr` reads it, and [config/example.toml](config/example.toml) is
a minimal one.

| Flag | Meaning |
|---|---|
| `--model DIR` | Checkpoint and/or packed files (default `artifacts/model`) |
| `--model-file F` | A packed file; it decides the mode. `--verify-model-file` checks every tensor digest of the packed file that loads, this one or the mode's file in `--model`, first |
| `--mode exact\|near-exact\|fast\|w4` | Default near-exact; `--w8-artifact F` picks the fast-mode overlay, `--allow-rtn` lets fast mode quantize without one; `w4` is experimental QAT-retrained (`--w4-artifact F`, different text, no held-out gate) |
| `--backend auto\|avx2\|scalar\|neon` | `avx2` selects 8-lane FP32 attention and AVX2 panels. `scalar` is for debugging. |
| `--threads N` | Prefill pool (default: all logical CPUs) |
| `--decode-threads auto\|pool\|N` | Decode team (default auto) |
| `--speculate N` | Drafts per step, 0 = off (default 4); `--speculate-min-match M` (default 2); `--document-drafts=false` stops cross-page drafts |
| `--draft-head F` | Select a trained draft head ([research/draft-head](research/draft-head/README.md)) |
| `--drafter ngram\|head\|both` | Draft source: default `head` when its file is present, otherwise `ngram`. Explicit `head` or `both` requires `--draft-head F` |
| `--draft-confidence P` | Minimum draft-head confidence (default 0.35) |
| `--stop-repetition=false` | Let loops run to the cap |
| `--head screened\|full` | Both select the same token |
| `--batch-size N\|auto` | Pages decoded jointly (`1..=12`, or `auto` sized from cores, RAM and mode; `1..=8` with `--weight-layout phase-packed`); in `run`, a finished page's row goes straight to the next page |
| `run --min-dimension 64 --max-dimension 1536 --max-new-tokens 8192` | Image size bounds, output cap |
| `-`, `--list -` | Read stdin: one PNG or JPEG image, or a list of image paths; with no other input, piped or redirected stdin is read (`focr < page.png`, `ls *.png \| focr`) |
| `--json`, `--text` | Print each page's JSON record, or its text (the default); text pages on a pipe or file are separated by a form-feed line |
| `run -o F`, `run --output-dir D` | Write what stdout would get to F (replacing it), or each page to `D/<input name>.txt` (`.json` with `--json`) |
| `run --max-dimension auto\|adaptive` | `auto` picks 768, 1024 or 1536 per page ([docs/MODES.md](docs/MODES.md#resolution-routing)); `adaptive` (experimental) picks `{768, 1024, 1280, 1536}` plus per-page patch pruning ([docs/MODES.md](docs/MODES.md#adaptive-routing-and-pipeline-experimental)); both change the output |
| `run --adaptive [--no-crop-margins]` | Experimental throughput pipeline: `--max-dimension adaptive`, `--crop-margins=24`, `--pipeline` and `--batch-size auto` in one flag |
| `run --crop-margins[=PAD]` | Trim blank margins, keeping PAD pixels (default 24): fewer image tokens at the same text size; changes the output, so off by default ([docs/MODES.md](docs/MODES.md#margin-cropping)) |
| `run --prune-patches safe\|scan-safe\|aggressive` | Experimental: drop uniform blank or flat-scan 16×16 patches while keeping 2D coordinates; changes model input and output ([docs/MODES.md](docs/MODES.md#blank-patch-pruning-experimental)) |
| `run --list F --records F --resume --keep-going` | Long runs: inputs from a list, records appended to a file, resume, go on past a failing page ([Books and PDFs](#books-and-pdfs)) |
| `run --pipeline [--prefill-threads N]` | Prefill the next page while the current one decodes; tokens unchanged |
| `run --escalate` | Fast or `w4` mode: reread looping or low-confidence pages (`fast` -> `near-exact` two-rung batched escalation in `w4`; `near-exact` rerun in `fast`) |
| `pack --output F`, `inspect`, `trace`, `doctor [--json] [--load] [--probe]` | Write a packed file; load and verify the model, then print its config, digest, source and profile; capture tensors; show the plan |

`focr eval` holds the research commands: any weights × KV profile, timed
benchmarks with telemetry, token agreement against the FP32 anchor, tensor
traces of quantized profiles, and GPTQ Gram capture.

## Books and PDFs

`run` reads PNG and JPEG. `tools/pdf_to_pages.py` turns a PDF into one PNG
per page plus a `pages.txt` list: a page that is just a scan is extracted at
its native resolution, and any other page is rendered at 1536 pixels on its
long side (`--help` has the rules). The whole book then runs as one job:

```sh
pip install -r requirements/tools.txt
python tools/pdf_to_pages.py book.pdf --output-dir book-pages
target/release/falcon-ocr --model models/falcon-ocr-cpu run --list book-pages/pages.txt --records book.jsonl --keep-going
# stopped by a crash or Ctrl-C? the same command with --resume runs only the missing pages
target/release/falcon-ocr --model models/falcon-ocr-cpu run --list book-pages/pages.txt --records book.jsonl --keep-going --resume
```

- `--records` appends each page's record to the file as soon as the page is
  done, while stdout still shows the text; each record names its input
  `path` and its `page` index.
- `--resume` skips the pages that already have a successful record, and
  `--keep-going` records a page that fails and goes on to the rest.
  Use a new records file to reread completed pages with changed settings.
- Inputs and the output files are checked before the model loads, so a
  wrong path fails before inference starts.
- `--pipeline` prefills the next page while the current one decodes; on a
  scanned book it gave 12-20% more pages per hour
  ([docs/PERFORMANCE.md](docs/PERFORMANCE.md#book-runs)). `--batch-size N`
  decodes several pages together. Neither changes the tokens.
- In `fast` mode, `--escalate` rereads a page that got stuck in a loop with
  the `near-exact` model; in `w4` mode, it runs a two-rung escalation ladder
  (`fast` first, then `near-exact` only if needed, auto-batched under
  `--adaptive`). Resuming without it over escalated records warns; those
  completed pages stay skipped.
- Records are written in input order, so a page queued for escalation holds
  back the pages that finish after it until it has been reread. Those pages
  are saved in `book.jsonl.held` as they finish: an interrupted run loses
  none of them, `--resume` takes them over instead of reading them again,
  and the file is removed once their records are in the records file.
  Recovery files identify the records file they belong to. If the normal
  name is occupied by another file, recovery records go to
  `book.jsonl.held.v1`.

Record format and resume matching:
[long runs](docs/ARCHITECTURE.md#long-runs).

## Library

```rust,no_run
use std::sync::Arc;
use falcon_ocr::{GenerationOptions, Mode, Model, Runner, RunnerConfig};

fn main() -> anyhow::Result<()> {
    let model = Arc::new(Model::load_mode("models/falcon-ocr-cpu", Mode::NearExact)?);
    let runner = Runner::new(model, "models/falcon-ocr-cpu", RunnerConfig::default())?;
    println!("{}", runner.resolved());
    let page = runner.recognize_file("page.png", &GenerationOptions::default())?;
    println!("{}", page.text);
    Ok(())
}
```

`Model::load_mode` finds the packed file or the checkpoint; `Model::load_packed`
and `Model::load` are the explicit loaders. `RunnerConfig::default()` selects
automatic tuning and n-gram drafts. To discover the published draft head as
the CLI does, pass the config, model directory and `Option<Mode>` to
[`auto::with_default_draft_head`](src/auto/mod.rs) with `explicit` set to
`false`. Alternatively, set `draft_head` and `drafter` explicitly.

`RunnerConfig::reference()` uses the platform exp, full head, no speculation
or repetition stop, and a pool-sized decode team.

`Runner` owns its thread pool; `recognize`, `recognize_file`,
`recognize_batch` and `recognize_files` return `OcrResult`s in input order,
each carrying its `plan`. `recognize_files_streaming` hands each page's
result (or error) to a callback as soon as it and every earlier page are
done, `recognize_files_pipelined` does the same with the page pipeline, and
`recognize_files_adaptive` combines pipelined execution with `AdaptivePipeline`
routing and margin cropping. `recognize_bytes` reads a PNG or JPEG held in
memory as `recognize_file` reads a file, and `recognize_source` a page
decoded beforehand (`preprocess::decode_bytes`, `SourceImage::from_rgba8`).
`set_progress` attaches a `Progress` handle that counts the tokens the
runner accepts and, made with `Progress::streaming`, keeps them for another
thread to `drain` (a status line, streamed text).
See [multi-page execution](docs/ARCHITECTURE.md#multi-page-execution) for
streaming, fixed cohorts and pipeline behavior.

## Building

Install Rust through rustup (the toolchain file selects 1.94.0). Windows:
the MSVC C++ build tools; `tools/build_windows.ps1 build --release` fetches
checksum-verified CMake and NASM when they are not installed. Linux: a C
compiler, GNU make, CMake and NASM.
`bash tools/build_linux.sh build --release --locked` fetches local CMake and
NASM copies when needed and writes binaries to `target/linux/release` by
default; use that path in place of `target/release` after a helper build.
macOS: `brew install cmake`. `cargo build --no-default-features` drops
libjpeg-turbo (JPEG then decodes through the `image` crate, not
Pillow-exact).

## The checkpoint and the GPTQ overlay

Packing and rebuilding the GPTQ overlay need the original FP32 checkpoint:
`python scripts/fetch_reference.py --output artifacts/model` downloads and
verifies it (SHA-256 `3df91e40…`). `falcon-ocr --mode exact pack --output F`
writes the FP32 file; near-exact and fast pack their respective encodings.
Exact mode can load the published FP32 file directly.
`tools/make_gptq_overlay.sh` builds `artifacts/model/w8-gptq.safetensors`
([rebuilding instructions](docs/DEVELOPMENT.md#rebuilding-packed-files-and-experimental-overlays));
the published fast file already contains it. The original overlay's digest
is pinned by `tests/fixtures/modes/fast-journal-300.json`;
`python scripts/fetch_fixtures.py` downloads that overlay and the GPU smoke
record used by the validation gates.
Experimental overlays with FP32 exception columns are described in
[Modes](docs/MODES.md#exception-columns-experimental).

## Fidelity and validation

- `tools/check.sh` (or `.ps1`): format, clippy with warnings denied, all
  non-ignored unit and integration tests (`--tests`), and markdown link
  validation; `--smoke` adds the exact-mode trace hash.
- `cargo test --release --locked --test modes --test gpu_parity -- --ignored`
  with `artifacts/`: exact mode reproduces the GPU smoke tokens under the
  automatic configuration. The journal token checks require the recorded
  prefill kernels; a mismatch fails unless skipping is explicitly enabled
  ([fixture policy](tests/fixtures/modes/README.md)). Packed files round-trip,
  and trace hashes use Windows pins.
- `focr eval agree` measures teacher-forced flips and KL
  ([mode comparisons](docs/MODES.md#the-metric)).

See [Development](docs/DEVELOPMENT.md#the-check) for fixture prerequisites
and platform-specific trace baselines.

## Performance notes

Decode streams the weights and KV cache from memory; prefill is
compute-bound. The draft head helps prose as well as repetitive pages: on
16 held-out pages it cut total time against n-gram drafts by 21% in fast
mode, 25% in near-exact and 26% in exact, with identical tokens.
[Performance](docs/PERFORMANCE.md): measurements, bandwidth floors, and
accepted and rejected changes.

## Platform support

| | Windows x86-64 | Linux x86-64 | macOS / Linux aarch64 |
|---|---|---|---|
| Builds and tests in CI | yes | yes (plus an aarch64 cross check) | macOS arm64: library tests |
| Runs the model | measured | measured (under WSL, and natively on a Ryzen 7 7700X) | not yet run |
| Kernels | AVX2, AVX-512 tiles, AVX512-BF16 and INT16 projections (fast) | same | NEON (fast mode's BF16 and INT16 kernels are x86-only) |

## Repository layout

`src/` library and binaries · `tests/` Rust gates and fixtures ·
`examples/ocr_bench.rs` · `tools/` build, model and PDF helpers · `docs/`
architecture, modes, performance, portability, development · `scripts/`
the frozen GPU-reference closure that the receipts hash (do not edit) ·
`reference/`, `requirements/` receipts and pins · `research/` the indexed
history of every experiment ([research/README.md](research/README.md)).

## License and sources

Apache-2.0 ([LICENSE](LICENSE)); the model architecture follows Technology
Innovation Institute's Falcon-OCR / Falcon-Perception (Apache-2.0,
[licenses/falcon-perception-LICENSE](licenses/falcon-perception-LICENSE)),
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) covers Pillow and
libjpeg-turbo.

- [Pinned model and model card](https://huggingface.co/tiiuae/Falcon-OCR/tree/fe757d59ecd79d4d68760162306a70a015761ad9)
- [Technical report](https://arxiv.org/abs/2603.27365)
- [Pinned official repository](https://github.com/tiiuae/Falcon-Perception/tree/c457916c9974efbacfa91f0f6ecc2c49c6543e56)
- [Artifact hashes](reference/manifest.json), [GPU package pins](requirements/reference.txt), `Cargo.lock`

The model revision is `fe757d59ecd79d4d68760162306a70a015761ad9`; its weight
SHA-256 is `3df91e403dc48794bf1c48511e75c3508b1cc52df599dcc15f1080d46101ab16`.
Downloaded weights and generated traces are ignored by Git.

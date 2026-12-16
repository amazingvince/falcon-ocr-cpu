# Falcon-OCR CPU runner

A Rust library and CLI that runs the Falcon-OCR v1.5 vision-language model
(pinned revision `fe757d59…`) on CPUs: full-page plain OCR of PNG and JPEG
pages, no GPU, no Python at inference time. Near-exact mode is the default;
fast mode trades fidelity for speed with 8-bit weights. The runner reports
its model, kernels and thread plan with each result.

The program is `focr`, and it fetches the kernel-ready weights and draft head
from
[BEE-spoke-data/falcon-ocr-v1.5-cpu](https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu)
on first use. Filenames identify the body weight encoding: FP32, INT16
group-64 or GPTQ INT8 group-64; the
[model catalog](docs/MODES.md#packed-model-files) maps files to modes.

## Quickstart

Building needs Rust through rustup (the repository selects 1.94.0), a C
compiler, CMake and NASM. [Building](#building) covers the platform helpers
and builds without libjpeg-turbo, the downloader or the clipboard.

```sh
git clone https://github.com/amazingvince/falcon-ocr-cpu.git
cd falcon-ocr-cpu
cargo build --release --locked
target/release/focr page.png
```

Replace `page.png` with a PNG or JPEG page; its text goes to stdout. The
examples below write `focr`: `cargo install --locked --path .` installs it
(and `falcon-ocr`, the same program under its former name), or run it from
`target/release`.

The first run downloads the mode's published files from a pinned revision of
the repository above into the per-user cache, checking each against a pinned
SHA-256; later runs read the cache. Near-exact, the default, needs 4 files
(906 MB: the 806 MB model, the 94 MB draft head and two tokenizer files),
fast 4 files (737 MB), exact 4 (1,233 MB) and experimental w4 4 (342 MB). To
fetch the files yourself (this takes every mode's) and point `focr` at them:

```sh
pip install huggingface_hub
hf download BEE-spoke-data/falcon-ocr-v1.5-cpu --local-dir models/falcon-ocr-cpu
focr --model models/falcon-ocr-cpu doctor --load
focr --model models/falcon-ocr-cpu page.png
focr --model models/falcon-ocr-cpu --mode fast page.png
focr --model models/falcon-ocr-cpu --mode exact page.png
```

`doctor` shows the host, the model files, what a run would download and the
plan; `--load` also loads the model, timed, and the tokenizer and draft
head a run reads. For books and PDFs, see [Books and PDFs](#books-and-pdfs).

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
with the CPU's BF16 support, and x86 and aarch64 can differ in any mode,
though on 11 pages a Radxa Orion O6 (aarch64 Linux) matched a Ryzen 7 7700X
token for token in every mode measured
([PORTABILITY.md](docs/PORTABILITY.md#what-has-run-on-aarch64)).
An experimental `--mode w4` tier runs QAT-retrained mixed 4/8-bit weights
with a 4-bit rotated KV cache; its text differs from the three production
modes above and no registered held-out gate qualifies it. See
[Modes](docs/MODES.md) and
[Experimental 4-bit QAT mode](docs/MODES.md#experimental-4-bit-qat-mode) for
storage, numerical choices and side-by-side comparisons.

## What `auto` decides

The runner uses the mode's packed file in the model folder. Without it,
exact reads the FP32 checkpoint; near-exact and fast quantize at load, and
fast needs the GPTQ overlay. The recorded quantized-file load is about 10
ms. Prefill processes the input page; decode generates its output tokens.
The runner picks kernels for the host, uses all logical CPUs for prefill,
and tunes the decode team to the smallest within 2% of the fastest.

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
`--max-new-tokens`, the 8,192-token cap is lowered, with a warning, when the
input leaves less of the 16,384-token context (`budget_clamped` in the
result). Both can end a page early without changing preceding tokens, and a
page the repetition stop ends gets a warning on stderr naming the input and
`--stop-repetition=false`, which lets loops run.

`doctor` prints the plan without reading tensors; `--load` times model
loading and `--probe` measures memory bandwidth and the decode floor
([example](docs/DEVELOPMENT.md#measuring-performance-and-input-changes)).
`-v` prints the plan with a run. Model and thread selection:
[automatic configuration](docs/ARCHITECTURE.md#automatic-configuration).

## Command line

```sh
focr page.png                       # print the text of a page
focr < page.png                     # read the page from stdin
ls scans/*.png | focr               # read a list of paths from stdin
focr -c                             # read the clipboard's image or files
focr page.png -o page.txt           # write the text to page.txt
focr scans/*.png --output-dir text  # write one text file per page, in text/
focr page.png --json                # print the page's JSON record instead
focr doctor                         # check the host, model files and plan
```

`focr -h` prints these examples with the everyday options, and `focr --help`
every option. `focr page.png` is `focr run page.png`; `falcon-ocr` is the
same program under its former name. A flag may be repeated and an option's
later value wins, so an alias that adds `-q` still accepts a `-q`.

**Inputs.**

- Images in the order given, then the paths in `--list FILE` (one per line,
  trimmed; blank and `#` lines skipped).
- `-` reads stdin: one image, which must then be the only input, or a list
  of paths. With no input, a piped or redirected stdin is read as `-`; a
  terminal, `/dev/null` or a closed stdin is a usage error, so cron and CI
  never wait.
- `-c` reads the copied image files, else the copied image (X11; XWayland on
  Wayland), its alpha dropped, not composited. An image from stdin or the
  clipboard is named `<stdin>` or `<clipboard>` and cannot go with
  `--escalate`, `--resume` or `--output-dir`.

**Outputs.**

- Text goes to stdout, with a form-feed line between pages on a pipe or in a
  file, as `pdftotext` writes them. On a terminal it streams as each page is
  recognized, with a dim `page N/TOTAL  path` header per page of several
  ([when it streams](docs/ARCHITECTURE.md#progress-and-text-streaming)).
  `--json` prints one record per page instead (`page` counts from 0).
- `-o FILE` receives what stdout would, created or replaced at the first page
  (`-o -` is stdout). `--output-dir DIR` writes `<input name>.txt` per page
  (`.json` with `--json`), named after the input's file name without its
  extension, so `a/p.png` and `b/p.jpg` collide. `--records FILE` appends
  each page's record ([Books and PDFs](#books-and-pdfs)).
- A page is shown, then recorded. A write error on a file or on stdout stops
  the run with one `error:` line naming the file and exit 1, and the page
  gets no record, so `--resume` runs it again. A stdout pipe that closes ends
  the run quietly with 1, or beside `--records` with one warning and exit 0.
  An output that is a link to an input or to another page's output, or that
  is a file the run loads (a model file, the config file), is refused
  before the model loads.

**stderr and the exit status.**

- stderr gets a banner once the model has loaded, a status line on a
  terminal, a line per page and a summary of several; pages count from 1
  (`page 2/3 (x.png)`). `-q`, `-v` and `--color` set how much it says.
- Exit 0 is success and 1 a failure, with one `error:` line. 2 is a usage
  error, which includes inputs and outputs that cannot go together: stdin
  named twice, an image beside other inputs, `-o` with `--resume`, a name
  collision under `--output-dir`.
- On Unix Ctrl-C, SIGTERM, SIGHUP and Ctrl-\ (SIGQUIT) clear the status
  line and end the program by the signal (a shell reports 130, 143, 129 and
  131).

**The model folder.**

- `--model auto` tries `./artifacts/model` first, then the per-user cache.
  Recognition needs the mode's weights and both tokenizer files. With
  `--drafter head` or `both` and no `--draft-head`, it also needs the
  mode's draft head beside the weights. A W4 run with `--escalate` then
  needs both the W4 head and the shared head for rereads.
  The cache is `falcon-ocr/8a9f909dd6f7` under
  `$XDG_CACHE_HOME` or `~/.cache` on Linux, `~/Library/Caches` on macOS and
  `%LOCALAPPDATA%` on Windows. A folder that cannot serve is named once with
  the reason, in a warning, in the final error and in `doctor`. `--model DIR`
  uses DIR as it is, and `--model-file F` takes its tokenizer from F's
  folder when that holds both files, else from the first of those two.
  With `--model-file F`, the published draft head still comes from F's folder.
- When none serves, recognition downloads the mode's files into the cache,
  except with `--offline`, `--model DIR`, `--model-file`, `--w8-artifact` or
  `--w4-artifact`, and announces it in a warning that `-q` still shows;
  `inspect`, `pack` and `trace` never download. A missing model is an error
  that names the command to fetch it.
- Downloads use HTTPS only, with built-in root certificates, so a proxy that
  intercepts TLS fails. They take an HTTP or HTTPS proxy from `ALL_PROXY`,
  `HTTPS_PROXY` or `HTTP_PROXY` (also in lower case), less `NO_PROXY`; a
  SOCKS proxy stops the run before it connects
  ([details](docs/ARCHITECTURE.md#model-lookup-and-download)).

**The config file.** `falcon-ocr/config.toml` in the user's config folder
sets the defaults of five flags: `output` (`--text`/`--json`), `color` and
`quiet` for every command, and `model` and `offline` for recognition and
`doctor` only. A flag overrides it for one run, and no key can change the
recognized text. `--config FILE` reads another file, `--no-config` none, and
`doctor` names the file and each setting's source.
[config/config_reference.toml](config/config_reference.toml) lists the keys
and the folder on each platform, and
[config/example.toml](config/example.toml) is a minimal file.

| Flag | Meaning |
|---|---|
| `--model DIR\|auto`, `--offline`, `--no-offline` | The model folder (the default `auto` is the lookup above); never download the model, or `--no-offline` to override `offline = true` in the config file |
| `--model-file F` | A packed file; it decides the mode. `--verify-model-file` checks every tensor digest of the packed file that loads, this one or the mode's file in the model folder, first |
| `--mode exact\|near-exact\|fast\|w4` | Default near-exact; `--w8-artifact F` picks the fast-mode overlay, `--allow-rtn` lets fast mode quantize without one; `w4` is experimental QAT-retrained (`--w4-artifact F`, different text, no held-out gate) |
| `--backend auto\|avx2\|scalar\|neon` | `avx2` selects 8-lane FP32 attention and AVX2 panels. `scalar` is for debugging. |
| `--threads N`, `--decode-threads auto\|pool\|N` | Prefill pool (default: all logical CPUs); decode team (default auto) |
| `--speculate N` | Drafts per step, 0 = off (default 4); `--speculate-min-match M` (default 2); `--document-drafts=false` stops cross-page drafts |
| `--draft-head F`, `--drafter ngram\|head\|both` | Select a [trained draft head](research/draft-head/README.md). The default uses `head` when present, otherwise `ngram`. Explicit `head` or `both` without `--draft-head F` requires the mode's published head. Automatic lookup skips folders missing it. |
| `--draft-confidence P` | Minimum draft-head confidence (default 0.35; 0.45 in `w4` mode) |
| `--stop-repetition=false`, `--head screened\|full` | Let loops run to the cap; both heads select the same token |
| `--batch-size N\|auto` | Pages decoded jointly (`1..=12`, or `auto` sized from cores, RAM and mode; `1..=8` with `--weight-layout phase-packed`); in `run`, a finished page's row goes straight to the next page |
| `run --min-dimension 64 --max-dimension 1536 --max-new-tokens 8192` | Image size bounds, output cap |
| `--list F`, `-`, `-c`, `--clipboard`, `--json`, `--text`, `-o F`, `--output-dir D` | Inputs and outputs, as described above; `--text` is the default |
| `run --max-dimension auto\|adaptive` | `auto` picks 768, 1024 or 1536 per page ([docs/MODES.md](docs/MODES.md#resolution-routing)); `adaptive` (experimental) picks `{768, 1024, 1280, 1536}` plus per-page patch pruning ([docs/MODES.md](docs/MODES.md#adaptive-routing-and-pipeline-experimental)); both change the output |
| `run --adaptive [--no-crop-margins]` | Experimental throughput pipeline: `--max-dimension adaptive`, `--crop-margins=24`, `--pipeline` and `--batch-size auto` in one flag |
| `run --crop-margins[=PAD]` | Trim blank margins, keeping PAD pixels (default 24): fewer image tokens at the same text size; changes the output, so off by default ([docs/MODES.md](docs/MODES.md#margin-cropping)) |
| `run --prune-patches safe\|scan-safe\|aggressive` | Experimental: drop uniform blank or flat-scan 16×16 patches while keeping 2D coordinates; changes model input and output ([docs/MODES.md](docs/MODES.md#blank-patch-pruning-experimental)) |
| `--records F`, `--resume`, `--keep-going` | Long runs: records appended to a file, resume from it, go on past a failing page ([Books and PDFs](#books-and-pdfs)) |
| `--pipeline [--prefill-threads N]` | Prefill the next page while the current one decodes; tokens unchanged |
| `--escalate` | Fast mode: reread the pages that the repetition stop ended with the near-exact model. `w4` mode rereads in `fast` first, then in `near-exact`. Other modes refuse it |
| `--color auto\|always\|never`, `-q`, `-v`, `--no-quiet` | stderr: colour the prefixes (default `auto`); only warnings and errors; the plan and automatic choices too; the notes again over `quiet = true` in the config file |
| `--config F`, `--no-config` | Read the config file F (it must exist) instead of the default one, or none |
| `pack --output F`, `inspect`, `trace`, `doctor [--json] [--load] [--probe]` | Write a packed file; load and verify the model, then print its config, digest, source and profile; capture tensors; show the host, model files and plan |
| `eval` | Research commands: any weights × KV profile, timed benchmarks with telemetry, token agreement against the FP32 anchor, tensor traces of quantized profiles, GPTQ Gram capture |

## Books and PDFs

`focr` reads PNG and JPEG. `tools/pdf_to_pages.py` turns a PDF into one PNG
per page plus a `pages.txt` list: a page that is just a scan is extracted at
its native resolution, and any other page is rendered at 1536 pixels on its
long side (`--help` has the rules). The whole book then runs as one job:

```sh
pip install -r requirements/tools.txt
python tools/pdf_to_pages.py book.pdf --output-dir book-pages
focr --list book-pages/pages.txt --records book.jsonl --keep-going
# stopped by a crash or Ctrl-C? the same command with --resume runs only the missing pages
focr --list book-pages/pages.txt --records book.jsonl --keep-going --resume
```

- `--records` appends each page's record to the file as soon as the page is
  done, while stdout still shows the text; each record names its input
  `path` and its `page` index. A resumed run shows only the pages it runs,
  so take the whole book's text from the records.
- `--resume` skips the pages that already have a successful record, matched
  by input path as written (`./p.png` is not `p.png`; a warning says when
  none matches). A run with a record of every input prints its summary and
  exits 0 without loading a model, and `-o` does not go with `--resume`.
  `--keep-going` records a page that fails and goes on to the rest. Use a
  new records file to reread completed pages with changed settings.
- Inputs and outputs are checked before the model loads, so a wrong path
  fails before inference starts.
- Run one `focr` at a time: decode threads busy-wait, so two runs sharing
  the cores are each far slower (on a 12-core Arm board, two concurrent
  runs of a 17-token page decoded at 6.5 tokens/s each, against 91 alone).
- A run stops when its terminal hangs up. Started without one, as in
  `ssh host focr …`, nothing signals it when the connection drops, and it
  runs until its inputs are done (observed over Tailscale SSH), so give long
  remote runs `--records` and continue a killed one with `--resume`.
- `--pipeline` prefills the next page while the current one decodes; on a
  scanned book it gave 12-20% more pages per hour
  ([docs/PERFORMANCE.md](docs/PERFORMANCE.md#book-runs)). `--batch-size N`
  decodes several pages together. Neither changes the tokens.
- `--escalate` rereads a page that got stuck in a loop: in `fast` mode with
  the `near-exact` model, in `w4` mode `fast` first, then `near-exact` if
  needed. Resuming without it over escalated records warns; those completed
  pages stay skipped.
- Records are written in input order, so pages that finish behind one queued
  for escalation wait for its reread. They are saved in `book.jsonl.held` as
  they finish, `--resume` takes them over instead of reading them again, and
  the file is removed once their records are written.

Record format, held pages and resume matching:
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

`Model::load_mode` finds the packed file or the checkpoint in the folder you
name; `Model::load_packed` and `Model::load` are the explicit loaders. The
library never downloads: the cache lookup and the download belong to the
command line. `RunnerConfig::default()` selects automatic tuning and n-gram
drafts; to discover the published draft head as the CLI does, pass the
config, model directory and `Option<Mode>` to
[`auto::with_default_draft_head`](src/auto/mod.rs) with `explicit` set to
`false`, or set `draft_head` and `drafter` yourself.
`RunnerConfig::reference()` uses the platform exp, full head, no speculation
or repetition stop, and a pool-sized decode team.

`Runner` owns its thread pool. `recognize_file` reads a page from a file,
`recognize_bytes` a PNG or JPEG held in memory and `recognize_source` a page
decoded beforehand (`preprocess::decode_bytes`, `SourceImage::from_rgba8`);
each returns an `OcrResult` carrying its `plan`. The multi-page entry points
and the progress handle are described under
[multi-page execution](docs/ARCHITECTURE.md#multi-page-execution).

## Building

Install Rust through rustup (the toolchain file selects 1.94.0). Windows:
the MSVC C++ build tools; `tools/build_windows.ps1 build --release` fetches
checksum-verified CMake and NASM when they are not installed. Linux: a C
compiler, GNU make, CMake and NASM;
`bash tools/build_linux.sh build --release --locked` fetches local copies
when needed and writes binaries to `target/linux/release` (use it in place of
`target/release`). macOS: `brew install cmake`.

Three default Cargo features can be left out: `turbojpeg` (libjpeg-turbo;
without it JPEG decodes through the `image` crate, not Pillow-exact, and
CMake and NASM are not needed), `clipboard` (`-c` then tells you to pipe the
file in) and `download` (a missing model then fails, saying the build has no
downloader and giving the `hf download` command; the stripped `focr` shrinks
by about 4 MB, from 14.8 MB). `--no-default-features` leaves out all three;
add `--features turbojpeg,clipboard` to leave out only `download`.

## The checkpoint and the GPTQ overlay

Packing and rebuilding the GPTQ overlay need the original FP32 checkpoint:
`python scripts/fetch_reference.py --output artifacts/model` downloads and
verifies it (SHA-256 `3df91e40…`). `focr --mode exact pack --output F`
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

`tools/check.sh` (or `.ps1`) runs format, clippy with warnings denied, all
non-ignored unit and integration tests and markdown link validation;
`--smoke` adds the exact-mode trace hash. With `artifacts/`, ignored gates
check that exact mode reproduces the GPU smoke tokens and that the journal
token fixtures hold ([fixture policy](tests/fixtures/modes/README.md)), and
`focr eval agree` measures teacher-forced flips and KL
([mode comparisons](docs/MODES.md#the-metric)). See
[Development](docs/DEVELOPMENT.md#the-check) for the commands, fixture
prerequisites and platform-specific trace baselines.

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
| Runs the model | measured | measured (under WSL, and natively on a Ryzen 7 7700X) | Linux: measured on a Radxa Orion O6; macOS: not yet run |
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

# focr: Falcon-OCR on a CPU

`focr` reads a page image (a scan, a screenshot, a page of a book) and
prints its text. It runs the
[Falcon-OCR v1.5](https://huggingface.co/tiiuae/Falcon-OCR) vision-language
model on an ordinary x86-64 or Arm CPU: one program, no GPU and no Python.

<p align="center">
  <img src="docs/assets/note.png" width="420"
       alt="A note of four lines: Team offsite, 14 March. Train leaves platform 7 at 08:42. Bring a laptop, a charger and good shoes. Questions: offsite@example.org">
</p>
<p align="center">
  <img src="docs/assets/focr-terminal.png" width="780"
       alt="A terminal session of three commands. focr note.png prints the note's four lines between a banner and a summary of 47 tokens in 0.8 s. focr -q note.png piped into grep prints the line about the train. focr -q --json note.png piped into jq prints the mode, the 47 output tokens and the finish reason.">
</p>

The note above, read on a Ryzen 7 7700X. The text goes to stdout and the
status lines to stderr, so `focr` works in a pipe as it does on a terminal.
The text is the model's own: it writes the note's title as a `##` heading.

- **Inputs:** PNG and JPEG files, a list of paths, stdin or the clipboard.
- **Outputs:** text on stdout, a file, one file per page, or a JSON record
  per page with the text, the tokens and the timings.
- **The model** downloads on first use (906 MB for the default mode), is
  checked against pinned SHA-256 digests, and is read from the cache after
  that.
- **Whole books** run as one job that can be stopped and resumed.
- **Three modes** trade fidelity to the original model for speed and memory.

What to know before installing:

- It is full-page OCR of images. A PDF goes through a
  [converter script](#books-and-pdfs) first.
- A dense page takes about 19 s and 1.1 GB of memory on an 8-core desktop
  CPU ([Modes](#modes)).
- By default a page's longer side is capped at 1,536 pixels and its text at
  8,192 tokens (`--max-dimension`, `--max-new-tokens`), and a page that gets
  stuck repeating itself is stopped with a warning.
- The model has not been run on macOS yet
  ([Platform support](#platform-support)).

## Install

`focr` builds from source with Cargo:

```sh
cargo install --locked --git https://github.com/amazingvince/falcon-ocr-cpu.git falcon-ocr
```

This puts `focr` in `~/.cargo/bin`, and beside it `falcon-ocr`, the same
program under its earlier name. Or build from a clone, which also has the
PDF converter and the other scripts under `tools/`:

```sh
git clone https://github.com/amazingvince/falcon-ocr-cpu.git
cd falcon-ocr-cpu
cargo install --locked --path .
```

`cargo build --release --locked` in the clone leaves the program in
`target/release` without installing it.

The build needs:

- Rust 1.94 or newer, through [rustup](https://rustup.rs).
- A C compiler.
- CMake and NASM, for libjpeg-turbo.

| Platform | Prerequisites |
|---|---|
| Linux | A C compiler, GNU make, CMake and NASM; on Debian and Ubuntu, `sudo apt install build-essential cmake nasm` |
| macOS | `brew install cmake` |
| Windows | The MSVC C++ build tools; in a clone, `tools/build_windows.ps1 build --release` fetches checksum-verified CMake and NASM when they are not installed |

To build without CMake and NASM, add `--no-default-features --features
download,clipboard` (checked on Linux). JPEG then decodes through
`zune-jpeg`, which gives the pixels of libjpeg-turbo, and so of Pillow, the
decoder the model was run with, on every file tested (it refuses
arithmetic-coded files).
[Development](docs/DEVELOPMENT.md#toolchain) has the build helpers and the
Cargo features.

## Get started

```sh
focr page.png
```

Replace `page.png` with a PNG or JPEG page. The first run downloads the
default mode's four files (906 MB) into the per-user cache
(`~/.cache/falcon-ocr` on Linux) and says so; later runs read the cache and
need no network.

`focr doctor` shows the host, the model files it finds and what a run would
download, without downloading anything.

```sh
focr page.png                       # print the text of a page
focr < page.png                     # read the page from stdin
ls scans/*.png | focr               # read a list of paths from stdin
focr -c                             # read the clipboard's image or files
focr page.png -o page.txt           # write the text to page.txt
focr scans/*.png --output-dir text  # write one text file per page, in text/
focr page.png --json                # print the page's JSON record instead
focr --mode fast page.png           # the faster 8-bit mode
focr doctor                         # check the host, model files and plan
```

What to expect:

- **stdout** gets the text, and nothing else. Several pages on a pipe or in
  a file are separated by a form-feed line, as `pdftotext` writes them.
- **stderr** gets a banner, a status line on a terminal, a line per page
  and a summary. `-q` leaves only warnings and errors.
- **The plan** of a run (its model, kernels and threads) is printed by `-v`
  and is part of every `--json` record.
- **Exit status:** 0 is success, 1 a failure with one `error:` line, and 2
  a usage error.
- **The model folder** is `./artifacts/model` when that holds the model,
  else the per-user cache. `--model DIR` reads another folder and never
  downloads; `--offline` forbids the download.

`focr -h` prints the examples with the everyday options and `focr --help`
every option. The [command-line reference](docs/CLI.md) covers:

- [inputs](docs/CLI.md#inputs) and [outputs](docs/CLI.md#outputs);
- [the model folder and the download](docs/CLI.md#the-model-folder), with
  the cache folder on each platform;
- [the config file](docs/CLI.md#the-config-file);
- [every flag](docs/CLI.md#flags).

## Books and PDFs

`focr` reads images, so a PDF is first turned into one PNG per page by
`tools/pdf_to_pages.py` in a clone of this repository. The script also
writes the list of pages that `--list` reads. The whole book then runs as
one job:

```sh
pip install -r requirements/tools.txt
python tools/pdf_to_pages.py book.pdf --output-dir book-pages
focr --list book-pages/pages.txt --records book.jsonl --keep-going
# stopped by a crash or Ctrl-C? the same command with --resume runs only the missing pages
focr --list book-pages/pages.txt --records book.jsonl --keep-going --resume
```

- `--records` appends each page's JSON record to the file as soon as the
  page is done, and `--resume` skips the pages that have one.
- `--keep-going` records a page that fails and goes on to the rest.
- Run one `focr` at a time. Its threads spin while they wait for one
  another, so two runs that share the cores are each far slower than one
  alone.

[Books and PDFs](docs/CLI.md#books-and-pdfs) in the reference has the rest:
how pages are matched on resume, pipelined and batched pages, rereading
pages that got stuck in a loop, and long runs over SSH.

## Modes

| Mode | Weights | Download | Tokens that differ from FP32's | Dense page: time, peak memory | Use when |
|---|---|---:|---:|---:|---|
| `near-exact` (default) | 16-bit | 906 MB | 1 of 24,262 | 18.8 s, 1.1 GB | general use, handwriting and degraded scans |
| `fast` | 8-bit | 737 MB | 63 of 24,262 | 10.6 s, 0.8 GB | printed pages where speed matters |
| `exact` | FP32 | 1,233 MB | 0 | 27.9 s, 2.0 GB | you need the original model's tokens |

Choose one with `--mode`. FP32 is the original model's 32-bit floating
point.

- **Fidelity** counts the steps at which a mode picks another token than
  FP32 does when both are given the same text so far
  ([the metric](docs/MODES.md#the-metric)). The counts are from a Ryzen 9
  7950X. With the current prefill kernels, on a Ryzen 7 7700X's own
  22,726-step set, fast mode differs at 66 steps and near-exact at one
  ([the three modes](docs/MODES.md#the-three-gated-modes)).
- **Time and memory** are for the 1418 × 1224 sample page, about 1,300
  tokens of text, on a Ryzen 7 7700X (8 cores) under Linux: medians of
  three runs with 8 decode threads
  ([peak memory](docs/PERFORMANCE.md#peak-memory)).
- **On Arm,** a 12-core board reads a 10-page set in near-exact at about
  51 s per page, where the 7700X takes about 16 s
  ([Radxa Orion O6](docs/PERFORMANCE.md#on-a-radxa-orion-o6)). Fast mode's
  speed comes from x86 kernels, so there it saves memory and little time.
- **Handwriting and degraded scans** call for near-exact: fast mode failed
  its held-out tests on them.

A fourth, experimental mode, `--mode w4` (342 MB), runs retrained mixed 4-
and 8-bit weights; its text differs from the three above and no held-out
test qualifies it. [Modes](docs/MODES.md) has the numbers behind the table,
the model files of each mode and the options that change what the model
sees (resolution, margin cropping).

## Platform support

| | Windows x86-64 | Linux x86-64 | macOS / Linux aarch64 |
|---|---|---|---|
| Builds and tests in CI | yes | yes (plus an aarch64 cross check) | macOS arm64: library tests |
| Runs the model | measured | measured (under WSL, and natively on a Ryzen 7 7700X) | Linux: measured on a Radxa Orion O6; macOS: not yet run |
| Kernels | AVX2, AVX-512 tiles, AVX512-BF16 and INT16 projections (fast) | same | NEON (fast mode's BF16 and INT16 kernels are x86-only) |

[Portability](docs/PORTABILITY.md) has what was verified on each.

## Library

The crate is also a library, `falcon_ocr`:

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
command line, and [the model folder](docs/CLI.md#the-model-folder) says how
to fetch the files into a folder yourself.

`RunnerConfig::default()` selects automatic tuning and n-gram drafts; to
discover the published draft head as the CLI does, pass the config, model
directory and `Option<Mode>` to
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

## Documentation

| Document | Covers |
|---|---|
| [Command line](docs/CLI.md) | Inputs, outputs, exit status, the model folder, the config file, books, every flag |
| [Modes](docs/MODES.md) | What each mode stores, how fidelity is measured, the held-out results, the experimental options |
| [Performance](docs/PERFORMANCE.md) | Measurements per host, memory, and every accepted and rejected change |
| [Portability](docs/PORTABILITY.md) | Instruction sets and platforms |
| [Architecture](docs/ARCHITECTURE.md) | The model contract, execution order, modules, kernels and the automatic configuration |
| [Development](docs/DEVELOPMENT.md) | The toolchain, the check and the tests, rebuilding the packed files, the repository layout |
| [Next steps](docs/NEXT-STEPS.md) | Open qualification and hardware work |
| [Research](research/README.md) | The indexed history of every experiment |

## License and sources

Apache-2.0 ([LICENSE](LICENSE)); the model architecture follows Technology
Innovation Institute's Falcon-OCR / Falcon-Perception (Apache-2.0,
[licenses/falcon-perception-LICENSE](licenses/falcon-perception-LICENSE)),
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) covers Pillow and
libjpeg-turbo.

- [Pinned model and model card](https://huggingface.co/tiiuae/Falcon-OCR/tree/fe757d59ecd79d4d68760162306a70a015761ad9)
- [Technical report](https://arxiv.org/abs/2603.27365)
- [Pinned official repository](https://github.com/tiiuae/Falcon-Perception/tree/c457916c9974efbacfa91f0f6ecc2c49c6543e56)
- [Kernel-ready model files](https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu), which `focr` downloads
- [Artifact hashes](reference/manifest.json), [GPU package pins](requirements/reference.txt), `Cargo.lock`

The model revision is `fe757d59ecd79d4d68760162306a70a015761ad9`; its weight
SHA-256 is `3df91e403dc48794bf1c48511e75c3508b1cc52df599dcc15f1080d46101ab16`.
Downloaded weights and generated traces are ignored by Git.

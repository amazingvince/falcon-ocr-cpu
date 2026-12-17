# Command line

Status: current as of 2026-12-17.

`focr` reads one image and writes its text to stdout. See the README for
[installation](../README.md#install) and [first steps](../README.md#get-started).
`focr -h` prints examples with the everyday options, and `focr --help`
every option.

## Commands

`focr page.png` is `focr run page.png`: recognition needs no subcommand.
`falcon-ocr` is the same program under its former name. The subcommands are:

| Command | Does |
|---|---|
| `run` | Recognize one page image (the default) |
| `doctor [--json] [--load] [--probe]` | Show the host, model files and plan; `--load` loads the model (timed), the tokenizer and the draft head, and `--probe` measures memory bandwidth and the decode floor ([What a run decides by itself](#what-a-run-decides-by-itself)) |
| `inspect` | Load and verify the model, then print its config, digest, source and profile |
| `pack --output F` | Write a packed file |
| `trace` | Capture tensors |
| `eval` | [Research commands](#research-commands): profile benchmarks and diagnostics, or product-mode batch experiments |

A flag may be repeated and an option's later value wins, so an alias that
adds `-q` still accepts a `-q`.

## Inputs

`focr` recognizes PNG, JPEG, WebP, TIFF, BMP, GIF, ICO and Netpbm
(PBM, PGM, PPM and PAM) by their contents. It reads **one image** per
input. For a multipage TIFF it reads the first page. For animated GIF
or WebP it reads the first frame. For ICO it selects the entry with the
highest bit depth, breaking ties by pixel count. PNG entries in ICO must be
8-bit RGBA.

Choose one input.

- One image path, such as `focr page.webp`.
- `-` for image bytes on stdin, such as `cat page.png | focr -`.
- No path when stdin is piped or redirected, such as `focr < page.png`.
  A terminal, `/dev/null` or a closed stdin is a usage error.
- `-c` / `--clipboard` for one copied image file, else one copied image
  (X11; XWayland on Wayland). Multiple copied files are refused. The
  image's alpha is dropped, not composited.

Stdin carries image bytes, never a list of paths. Additional positional
paths are usage errors. An image from stdin or the clipboard is named
`<stdin>` or `<clipboard>` in diagnostics.

## Outputs

Text goes to stdout with a final newline. On a terminal it streams while
recognized when resolution routing cannot replace an earlier attempt
([when it streams](ARCHITECTURE.md#progress-and-text-streaming)). `--json`
prints the raw `OcrResult` as one JSON object instead: text, token IDs,
timings and the `plan` of the model, kernels and threads that ran. It adds
no input-path, page-index or journal wrapper.

Use shell redirection to save either format:

```sh
focr page.png > page.txt
focr --json page.png > page.json
```

A closed stdout pipe ends quietly with exit 1. Other write failures print
one `error:` line and exit 1.

Stdout and stderr are checked against the command's input, model and config
files, and against the files `pack`, `trace` and `eval` write. A redirect
that names one under another spelling or hard link is refused. A stderr
collision writes nothing to stderr and exits 1; the refusal is printed on
stdout only when stdout is a terminal. Shell redirection can truncate a
file before `focr` starts, so keep output names distinct.

The model-folder check covers known model and download filenames, plus
explicit model-file, draft-head and overlay paths. Other files in that
folder, such as a log, can receive redirected output.

`pack --output` and `trace --output` retain their file outputs. Research
reports, top-K dumps, traces and Gram outputs use new names and refuse an
existing destination. The operating system resolves symlinks, `..` and
invalid paths during file operations; see the
[threat model](ARCHITECTURE.md#threat-model-and-non-goals).

## Diagnostics and exit status

On stderr, `focr` shows the model and load time, then the input and output
format (`text` or `json`). A live status line appears on a terminal.
After writing the page, `done` gives the word, character and line counts.
If recognition ended early, `stop` gives the reason alongside the counts.
Token counts and timings follow on a separate line.

The counts describe the recognized text, even with `--json` or when
redirecting stdout. Words follow Unicode word boundaries, so a heading
marker like `##` adds no words. Each grapheme cluster counts as one
character, including a letter with a combining accent. Spaces, line
breaks and blank lines count. The newline that `focr` adds to stdout
is excluded.

`-q` keeps only warnings and errors. `-v` adds the plan and automatic
choices. `--color` styles help and diagnostics, leaving the page text and
JSON untouched. By default each stream uses colour on a terminal unless
`NO_COLOR` is set. Help honours `--color` without reading the config file.

| Exit | Meaning |
|---:|---|
| 0 | Success |
| 1 | A failure, with one `error:` line |
| 2 | A usage error, including multiple inputs or clipboard beside a path |

Exit 1 with no `error:` line on stderr means the stdout pipe closed, or
stderr names one of the command's own files ([Outputs](#outputs)).
`doctor` and `eval doctor` report a broken config file in their reports;
other commands fail on it.

On Unix, signals keep their inherited dispositions. With the default
dispositions they end the program with the shell statuses below. Abrupt
termination can leave a partial status line or streamed text.

| Signal | Shell status |
|---|---:|
| Ctrl-C (SIGINT) | 130 |
| SIGTERM | 143 |
| SIGHUP | 129 |
| Ctrl-\ (SIGQUIT) | 131 |

## The model folder

The first run downloads the mode's published files from a pinned revision
(`8a9f909dd6f7…`, which also names the cache folder) of
[BEE-spoke-data/falcon-ocr-v1.5-cpu](https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu)
into the per-user cache, checking each against a pinned SHA-256. Later runs
read the cache. Filenames identify the body weight encoding: FP32, INT16
group-64 or GPTQ INT8 group-64; the
[model catalog](MODES.md#packed-model-files) maps files to modes.

| Mode | Files | Size |
|---|---:|---:|
| `near-exact` (default) | 4 | 906 MB: the 806 MB model, the 94 MB draft head and two tokenizer files |
| `fast` | 4 | 737 MB |
| `exact` | 4 | 1,233 MB |
| `w4` (experimental) | 4 | 342 MB |

### Lookup

- `--model auto`, the default, tries `./artifacts/model` first, then the
  per-user cache, and uses the first that can serve the command.
- Recognition needs the mode's weights and both tokenizer files. With
  `--drafter head` or `both` and no `--draft-head`, it also needs the
  mode's draft head beside the weights.
- The cache folder is `falcon-ocr/8a9f909dd6f7` under:

  | Platform | Cache root |
  |---|---|
  | Linux | `$XDG_CACHE_HOME` or `~/.cache` |
  | macOS | `~/Library/Caches` |
  | Windows | `%LOCALAPPDATA%` |

- A folder that cannot serve is named once with the reason, in a warning, in
  the final error and in `doctor`.
- `--model DIR` uses DIR as it is. A DIR that lacks the weights or a
  tokenizer file is refused, with the command that fetches what is missing.
- `--model-file F` takes its tokenizer from F's folder when that holds both
  files, else from the first of `./artifacts/model` and the cache folder
  that holds them. The published draft head still comes from F's folder.

### Download

- When no folder serves, recognition downloads the mode's files into the
  cache and announces it in a warning that `-q` still shows. It does not
  download with `--offline`, `--model DIR`, `--model-file`, `--w8-artifact`
  or `--w4-artifact`.
- `inspect`, `pack` and `trace` never download. The cache folder serves
  `inspect` with the weights alone and `trace` with the weights and the
  tokenizer. With `--drafter head` or `both` and no `--draft-head`, a
  trace also requires the published head. The fetch advice names only
  missing files.
- A missing model is an error that names the command to fetch it.
- Downloads use HTTPS only, with built-in root certificates, so a proxy that
  intercepts TLS fails. They take an HTTP or HTTPS proxy from `ALL_PROXY`,
  `HTTPS_PROXY` or `HTTP_PROXY` (also in lower case), less `NO_PROXY`. A
  SOCKS proxy stops the run before it connects, even when `NO_PROXY` lists
  `huggingface.co` (the download follows redirects to other hosts); set the
  variable to an HTTP proxy, unset it for the command, or fetch the files
  yourself ([details](ARCHITECTURE.md#model-lookup-and-download)).

### Fetching the files yourself

To fetch the files yourself (this takes every mode's) and point `focr` at
them:

```sh
pip install huggingface_hub
hf download BEE-spoke-data/falcon-ocr-v1.5-cpu \
  --revision 8a9f909dd6f7ebe3082183fd46aef147c3853c62 \
  --local-dir models/falcon-ocr-cpu
focr --model models/falcon-ocr-cpu doctor --load
focr --model models/falcon-ocr-cpu page.png
focr --model models/falcon-ocr-cpu --mode fast page.png
focr --model models/falcon-ocr-cpu --mode exact page.png
```

`doctor` shows the host, the model files, what a run would download and the
plan. `--load` also loads the model, timed, and the tokenizer and draft head
a run reads; with `--verify-model-file` it checks the tensor digests of a
packed file as a run does, so a file that fails them is an error.

## The config file

`falcon-ocr/config.toml` in the user's config folder sets the defaults of
five flags:

| Key | Flag | Applies to |
|---|---|---|
| `output` | `--text` / `--json` | every command |
| `color` | `--color` | every command |
| `quiet` | `-q` | every command |
| `model` | `--model` | recognition and `doctor` only |
| `offline` | `--offline` | recognition and `doctor` only |

A flag overrides a key for one run, and no key can change the recognized
text. `--config FILE` reads another file, `--no-config` none, and `doctor`
names the file and each setting's source.
[config/config_reference.toml](../config/config_reference.toml) lists the
keys and the folder on each platform, and
[config/example.toml](../config/example.toml) is a minimal file.

## What a run decides by itself

The `auto` settings choose these.

**Weights.** The runner uses the mode's packed file in the model folder.
Without it, exact reads the FP32 checkpoint; near-exact and fast quantize at
load, and fast needs the GPTQ overlay. The recorded quantized-file load is
about 10 ms.

**Threads.** Prefill processes the input page and decode generates its
output tokens. The runner picks kernels for the host, uses all logical CPUs
for prefill, and tunes the decode team to the smallest within 2% of the
fastest.

The size of the pool is `--threads N` when N is above 0. Otherwise it is
`RAYON_NUM_THREADS` when that is a positive integer (the rule Rayon itself
applies, which also reads the deprecated `RAYON_RS_NUM_CPUS` after it), and
otherwise every logical CPU the process may use (the CPUs of its affinity
mask, so `taskset` narrows it). The `--decode-threads` check, the plan and
the pool all read this one number, and the runner gives it to Rayon
explicitly.

**Drafting.** By default the runner drafts up to four tokens per step and
verifies each against the model's greedy choice.

- The downloaded `falcon-ocr-v1.5-draft-head.safetensors` is used
  automatically when it sits next to the model files. `--mode w4` prefers
  `falcon-ocr-v1.5-draft-head-w4.safetensors` when present.
- Without a head the runner uses n-gram drafts.
- Threads, drafting and the screened head do not change tokens.

**Stopping.**

- The repetition stop ends a cycle of at most 128 tokens after at least
  `max(256, 4 × cycle)` repeated tokens
  ([loops](MODES.md#loops-and-the-repetition-stop)).
- It also ends a counting loop, whose cycles differ only in numbers that each
  move by a fixed step, after 128 cycles spanning at least 256 tokens.
- Without `--max-new-tokens`, the 8,192-token cap is lowered, with a
  warning, when the input leaves less of the 16,384-token context
  (`budget_clamped` in the result).
- `--max-new-tokens` takes 1 to 16,383, the context less the one input
  token that a page has at the least, as a usage error before anything
  loads. A count within that range that one page's input leaves no room for
  fails that page, naming the count and the input. `trace` and `eval trace`
  take 0 to 16,383 the same way.
- Both can end a page early without changing preceding tokens. A page the
  repetition stop ends gets a warning on stderr naming the input and
  `--stop-repetition=false`, which lets loops run.

**Inspecting the plan.** `doctor` prints the plan without reading tensors;
`--load` times model loading and `--probe` measures memory bandwidth and the
decode floor
([example](DEVELOPMENT.md#measuring-performance-and-input-changes)). `-v`
prints the plan with a run. `doctor` answers a request that `run` refuses
before it looks for a model as `run` does: a usage error (a decode team
above the pool) exits 2 with the same message, and any other refusal (a
`--draft-head` that is not a draft head, a cache layout the mode cannot
take, a model folder without the tokenizer files) exits 0 with `plan: none
(reason)`, as it does for a missing draft head.
That refusal is the whole report, in the text and in `--json`: nothing is
computed from a plan, so `--probe` shows the memory bandwidth but no decode
floor, the model lookup lists no download. The host, the files found in the
folder and the folders looked in stay. `focr eval doctor` reports what the
`eval` command that runs a model
would print for the same request, in the words of its own flags. Model and
thread selection:
[automatic configuration](ARCHITECTURE.md#automatic-configuration).

In the `--json` report, `plan` is `null` exactly when there is no plan, and
`error` then says why. `error` beside a plan is a warning, not a refusal: it
names what the plan could not read (an overlay whose header does not read) or
a problem that does not stop a `--model-file` plan (no tokenizer files beside
it); the text report prints it as `warning:`.

## Books and PDFs

`focr` reads [images](#inputs). `tools/pdf_to_pages.py` turns a PDF into one PNG
per page, `pages.txt` containing absolute page paths in order, and
`manifest.json` describing the conversion. A page that is just a scan is
extracted at its native resolution; other pages are rendered at 1536 pixels
on their long side (`--help` has the rules).

The [conversion and shell-loop example](../README.md#books-and-pdfs)
loads the model once per page and stops on the first failure. Applications
that need a persistent model and multi-page scheduling can use the
[library](ARCHITECTURE.md#multi-page-execution).

## Flags

| Flag | Meaning |
|---|---|
| `--model DIR\|auto`, `--offline`, `--no-offline` | The model folder (the default `auto` is [the lookup](#lookup)); never download the model, or `--no-offline` to override `offline = true` in the config file |
| `--model-file F` | A packed file; it decides the mode. `--verify-model-file` checks every tensor digest of the packed file that loads, this one or the mode's file in the model folder, first |
| `--mode exact\|near-exact\|fast\|w4` | Default near-exact; `--w8-artifact F` picks the fast-mode overlay, `--allow-rtn` lets fast mode quantize without one; `w4` is experimental QAT-retrained (`--w4-artifact F`, different text, no held-out gate) |
| `--backend auto\|avx2\|scalar\|neon` | `avx2` selects 8-lane FP32 attention and AVX2 panels. `scalar` is for debugging. |
| `--threads N`, `--decode-threads auto\|pool\|N` | Prefill pool (default: `RAYON_NUM_THREADS` when it is a positive integer, else all logical CPUs; an explicit `--threads N` wins); decode team (default auto; a number above the pool is a usage error) |
| `--speculate N` | Drafts per step, 0 = off (default 4); `--speculate-min-match M` (default 2) |
| `--draft-head F`, `--drafter ngram\|head\|both` | Select a [trained draft head](../research/draft-head/README.md). The default uses `head` when present, otherwise `ngram`. Explicit `head` or `both` without `--draft-head F` requires the mode's published head. Automatic lookup skips folders missing it. An `F` that is not a file, or not a draft head, fails before the model is looked up. Profile-based `eval` commands require `--draft-head F` for `head` or `both`; `eval batch` follows product head selection in its explicit model directory. |
| `--draft-confidence P` | Minimum draft-head confidence (default 0.35; 0.45 in `w4` mode) |
| `--stop-repetition=false`, `--head screened\|full` | Let loops run to the cap; both heads select the same token |
| `run --min-dimension 64 --max-dimension 1536 --max-new-tokens 8192` | Image size bounds, output cap |
| `-`, `-c`, `--clipboard`, `--json`, `--text` | Inputs and outputs, as described under [Inputs](#inputs) and [Outputs](#outputs); `--text` is the default |
| `run --max-dimension auto\|adaptive` | `auto` picks 768, 1024 or 1536 per page ([MODES.md](MODES.md#resolution-routing)); `adaptive` (experimental) picks `{768, 1024, 1280, 1536}` plus per-page patch pruning ([MODES.md](MODES.md#adaptive-routing-experimental)); both change the output |
| `run --crop-margins[=PAD]` | Trim blank margins, keeping PAD pixels (default 24): fewer image tokens at the same text size; changes the output, so off by default ([MODES.md](MODES.md#margin-cropping)) |
| `run --prune-patches safe\|scan-safe\|aggressive` | Experimental: drop uniform blank or flat-scan 16×16 patches while keeping 2D coordinates; changes model input and output ([MODES.md](MODES.md#blank-patch-pruning-experimental)) |
| `--color auto\|always\|never`, `-q`, `-v`, `--no-quiet` | Set [colour and verbosity](#diagnostics-and-exit-status). `--no-quiet` overrides `quiet = true` in the config file |
| `--config F`, `--no-config` | Read the config file F (it must exist) instead of the default one, or none |
| `pack --output F`, `inspect`, `trace`, `doctor [--json] [--load] [--probe]` | Write a packed file; load and verify the model, then print its config, digest, source and profile; capture tensors; show the host, model files and plan |
| `eval` | [Research commands](#research-commands) |

## Research commands

`eval doctor`, `route`, `bench`, `trace`, `capture-gram` and `agree` provide
[research-profile experiments](MODES.md#research-profiles). Their model
loading starts from reference defaults; `route` needs no model. They never
download and reject product `--mode` and `--kv-cache` overrides. `bench`
times fixed cohorts; `agree` compares teacher-forced token choices against
FP32.

`eval` additionally accepts `--batch-size N|auto` and
`--document-drafts=false` for research runs. Product recognition always
runs one image with batch size 1.

`eval batch` uses product-mode loading and recognition defaults for the
QAT and router experiments, with one model load, continuous batching and
optional overlapped prefill:

```sh
focr --no-config eval batch --model artifacts/packed --mode w4 \
    --batch-size 4 --pipeline --list pages.txt --records trial.jsonl
```

The list has one image path per line, relative to the working directory.
Records append in input order using the library's page JSONL format; existing
complete records are retained and no page is skipped. The book writer repairs
an incomplete final record left by an interrupted write before appending.
`--keep-going` records image
failures and continues, with exit 1 if any page fails. This command requires
an explicit `--model DIR` and never downloads. It accepts `--mode`, including
the QAT `--w4-artifact`, and refuses `--profile`, `--keep-fp32`, and
`--weights-bf16`. Unlike the other `eval` commands, its runner defaults are
recognition's: automatic threads and decode team, screened head, speculation
and repetition stop enabled, with document drafts enabled unless
`--document-drafts=false`. The wall time reported on stderr excludes loading;
the Python harnesses continue to measure the whole process as well.

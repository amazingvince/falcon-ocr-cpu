# Command line

Status: current as of 2026-12-16.

This is the reference for `focr`: its inputs, outputs, diagnostics, model
lookup, config file and every flag. The [README](../README.md) has
installation and first steps. `focr -h` prints examples with the everyday
options, and `focr --help` every option.

## Commands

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

`focr page.png` is `focr run page.png`: recognition needs no subcommand.
`falcon-ocr` is the same program under its former name. The subcommands are:

| Command | Does |
|---|---|
| `run` | Recognize page images (the default) |
| `doctor [--json] [--load] [--probe]` | Show the host, model files and plan; `--load` loads the model (timed), the tokenizer and the draft head, and `--probe` measures memory bandwidth and the decode floor ([What a run decides by itself](#what-a-run-decides-by-itself)) |
| `inspect` | Load and verify the model, then print its config, digest, source and profile |
| `pack --output F` | Write a packed file |
| `trace` | Capture tensors |
| `eval` | Research commands: any weights × KV profile, timed benchmarks with telemetry, token agreement against the FP32 anchor, tensor traces of quantized profiles, GPTQ Gram capture |

A flag may be repeated and an option's later value wins, so an alias that
adds `-q` still accepts a `-q`.

## Inputs

- Images in the order given, then the paths in `--list FILE` (one per line,
  trimmed; blank and `#` lines skipped).
- `-` reads stdin: one image, which must then be the only input, or a list
  of paths.
- With no input, a piped or redirected stdin is read as `-`. A terminal,
  `/dev/null` or a closed stdin is a usage error, so cron and CI never wait.
- `-c` reads the copied image files, else the copied image (X11; XWayland on
  Wayland), its alpha dropped, not composited.
- An image from stdin or the clipboard is named `<stdin>` or `<clipboard>`
  and cannot go with `--escalate`, `--resume` or `--output-dir`.

## Outputs

- Text goes to stdout, with a form-feed line between pages on a pipe or in a
  file, as `pdftotext` writes them. On a terminal it streams as each page is
  recognized, with a dim `page N/TOTAL  path` header per page of several
  ([when it streams](ARCHITECTURE.md#progress-and-text-streaming)).
  `--json` prints one record per page instead (`page` counts from 0); each
  record carries the `plan` it ran with: the model, the kernels and the
  threads.
- `-o FILE` receives what stdout would, created or replaced at the first
  page (`-o -` is stdout). `-o` has no long name: `--output` is a usage
  error for recognition, which names `--records` and `-o`, so that an old
  command that meant the journal cannot replace it.
- `--output-dir DIR` writes `<input name>.txt` per page (`.json` with
  `--json`), named after the input's file name without its extension, so
  `a/p.png` and `b/p.jpg` collide. Beside `--records`, a page whose file
  exists and is the file of another input recorded there (`a/p.png` done
  by an earlier run, `b/p.png` now) is refused the same way, with or
  without `--resume`. A page that fails under `--keep-going` leaves no page
  file: one that an earlier run wrote is removed. A page file that is a
  link keeps the link, and the file it points to is replaced or removed. A
  run killed while it writes a page can leave a hidden
  `.focr-<number>-<number>.partial` file beside the page file, which can be
  deleted.
- `--records FILE` appends each page's record ([Books and
  PDFs](#books-and-pdfs)).
- A page is shown, then recorded. A write error on a file or on stdout stops
  the run with one `error:` line naming the file (or `stdout`) and exit 1,
  and the page gets no new record. If its last complete record was a
  success, `--resume` still skips it. The warning `N finished page(s) are
  not in the output` counts pages the run finished but did not write.
  With a regular records file it reports how many first attempts the
  held file keeps and how many of these pages already have successful
  records. The summary counts the unwritten pages as `N not written`.
- A stdout pipe that closes ends the run quietly with exit 1, or, beside
  `--records`, with one warning and exit 0.
- Before the model loads, an output is refused when it is, under any name,
  an input, the `--list` or `--records` file, the file stdin reads, another
  page's output, a file the run loads (a model file, a draft head, the
  config file) or the file that keeps held pages. An `--output-dir` must
  be a folder that can be made, and a page file that exists in it a file
  that can be written. `-o FILE` and `--records FILE` must be names a file
  can have, in a folder that exists (for a link, the folder of what it
  points to). `pack --output` and `trace --output` write a temporary file
  in an existing folder and rename it over the output. They can replace
  a dangling link but refuse a link to a directory. The `.json` file
  beside a trace is written through a link and its folder must exist.
  The `eval` report, top-K dump, trace and sidecar, and Gram folder must
  be unused names in folders that exist or can be made. A new folder or
  file that cannot be written fails the run at its first page.
- Stdout and stderr are not written into the command's own files: what it
  reads or writes, under any name (an input, a page a list names, the
  `--list`, `--records`, `-o` or config file, a page file, what `pack`,
  `trace` and `eval` write), a path a folder flag names, and every file
  directly in a model folder it may use ([the whole
  set](ARCHITECTURE.md#the-commands-own-files)). A stderr redirected to one
  (`focr --list pages.txt 2>> pages.txt`, `focr --model . page.png 2>>
  run.log`) gets nothing, not even a usage error, and the command exits 1
  ([exit status](#diagnostics-and-exit-status)). A command that prints on
  stdout (recognition without `-o` or `--output-dir`, `doctor`, `inspect`,
  `trace` and the `eval` commands) refuses a stdout redirected to one with
  an `error:` line and exit 1 (`--records book.jsonl > book.jsonl`). Either
  stream redirected to any other file gets what a pipe would.

## Diagnostics and exit status

stderr gets a banner once the model has loaded, a status line on a terminal,
a line per page and a summary of several. Pages count from 1 here (`page 2/3
(x.png)`), where `--json` records count from 0. `-q`, `-v` and `--color` set
how much it says.

| Exit | Meaning |
|---:|---|
| 0 | Success |
| 1 | A failure, with one `error:` line |
| 2 | A usage error, which includes inputs and outputs that cannot go together: stdin named twice, an image beside other inputs, `-o` with `--resume`, a name collision under `--output-dir` |

Exit 1 with no `error:` line on stderr means that the reader of a stdout
pipe closed it, or that stderr is redirected to one of the command's own
files ([Outputs](#outputs)). In the second case stderr gets nothing, and the
`error:` line that names the file, and the folder when the file is in a
model folder, is printed on stdout when stdout is a terminal; redirect
stderr to another file.

Once the arguments parse, a broken config file comes first (exit 1;
`doctor` and `eval doctor` report it instead), then a stdout that is one of
the command's own files (exit 1), then every other check. So `doctor`,
whose request the runner refuses as a usage error (exit 2), exits 1 when
its stdout is such a file. Recognition is the exception: it checks its own
flags (exit 2) and reads its inputs before it compares stdout, since a list
may name more of its files.

On Unix, these signals clear the status line (unless the terminal's output
is held, by Ctrl-S for one) and end the program by the signal; a shell
reports the status shown:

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
  `--escalate` it also needs the near-exact weights for rereads and, in w4
  mode, readable fast weights if the folder holds any, each with both
  tokenizer files. With `--drafter head` or `both` and no `--draft-head`,
  it also needs the mode's draft head beside the weights. A W4 run with
  `--escalate` then needs both the W4 head and the shared head for rereads.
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
mask, so `taskset` narrows it). The flag checks (`--decode-threads`,
`--prefill-threads`), the plan and the pool all read this one number, and
the runner gives it to Rayon explicitly.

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
floor, the model lookup lists no download, and `--batch-size auto` prints no
batch size. The host, the files found in the folder and the folders looked in
stay. `focr eval doctor` reports what the `eval` command that runs a model
would print for the same request, in the words of its own flags. Model and
thread selection:
[automatic configuration](ARCHITECTURE.md#automatic-configuration).

In the `--json` report, `plan` is `null` exactly when there is no plan, and
`error` then says why. `error` beside a plan is a warning, not a refusal: it
names what the plan could not read (an overlay whose header does not read) or
a problem that does not stop a `--model-file` plan (no tokenizer files beside
it); the text report prints it as `warning:`.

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
  `path` and its `page` index. The index counts that run's inputs, so a
  resumed run with another list can repeat one; `path` names the page. A
  resumed run shows only the pages it runs, so take the whole book's text
  from the records. The file is read before the model loads and opened
  after; one that changed in between (moved, replaced, appended to, or
  created with content) stops the run with exit 1 before anything is
  written to it, and the same command then reads it anew.
- `--resume` skips the pages that already have a successful record, matched
  by input path as written (`./p.png` is not `p.png`; a warning says when
  none matches, and one names an input that is the file of a record, or of
  a held result, under another spelling). A page recorded twice counts by
  its last record. A resumed run warns, with a count, when pages it skips
  were recorded with other settings than this run's (another mode,
  resolution or output cap, say); they stay skipped. A run with a record of
  every input prints its summary and exits 0 without loading a model. `-o`
  does not go with `--resume`.
- `--keep-going` records a page that fails and goes on to the rest. Use a
  new records file to reread completed pages with changed settings.
- Inputs and outputs are checked before the model loads, so a wrong path
  fails before inference starts. Under `--resume`, an input with a held
  result is checked once the model is loaded, and only when that result
  cannot be used: a missing input then fails after the load.
- Run one `focr` at a time: decode threads busy-wait, so two runs sharing
  the cores are each far slower (on a 12-core Arm board, two concurrent
  runs of a 17-token page decoded at 6.5 tokens/s each, against 91 alone).
- A run stops when its terminal hangs up. Started without one, as in
  `ssh host focr …`, nothing signals it when the connection drops, and it
  runs until its inputs are done, so give long remote runs `--records` and
  continue a killed one with `--resume`.
- `--pipeline` prefills the next page while the current one decodes; on a
  scanned book it gave 12-20% more pages per hour
  ([PERFORMANCE.md](PERFORMANCE.md#book-runs)). `--batch-size N` decodes
  several pages together. Neither changes the tokens.
- `--escalate` rereads a page that got stuck in a loop: in `fast` mode with
  the `near-exact` model, in `w4` mode `fast` first, then `near-exact` if
  needed. Resuming without it over escalated records warns; those completed
  pages stay skipped.
- Records are written in input order, so pages that finish behind an
  earlier one (in a batch, the page pipeline, or behind a page queued for
  escalation) wait for it. With `--records book.jsonl` they are saved in
  `book.jsonl.held` as they finish, `--resume` takes them over instead of
  reading them again, and the file is removed once the last record of each
  of its pages is a successful one.

Record format, held pages and resume matching:
[long runs](ARCHITECTURE.md#long-runs).

## Flags

| Flag | Meaning |
|---|---|
| `--model DIR\|auto`, `--offline`, `--no-offline` | The model folder (the default `auto` is [the lookup](#lookup)); never download the model, or `--no-offline` to override `offline = true` in the config file |
| `--model-file F` | A packed file; it decides the mode. `--verify-model-file` checks every tensor digest of the packed file that loads, this one or the mode's file in the model folder, first |
| `--mode exact\|near-exact\|fast\|w4` | Default near-exact; `--w8-artifact F` picks the fast-mode overlay, `--allow-rtn` lets fast mode quantize without one; `w4` is experimental QAT-retrained (`--w4-artifact F`, different text, no held-out gate) |
| `--backend auto\|avx2\|scalar\|neon` | `avx2` selects 8-lane FP32 attention and AVX2 panels. `scalar` is for debugging. |
| `--threads N`, `--decode-threads auto\|pool\|N` | Prefill pool (default: `RAYON_NUM_THREADS` when it is a positive integer, else all logical CPUs; an explicit `--threads N` wins); decode team (default auto; a number above the pool is a usage error) |
| `--speculate N` | Drafts per step, 0 = off (default 4); `--speculate-min-match M` (default 2); `--document-drafts=false` stops cross-page drafts |
| `--draft-head F`, `--drafter ngram\|head\|both` | Select a [trained draft head](../research/draft-head/README.md). The default uses `head` when present, otherwise `ngram`. Explicit `head` or `both` without `--draft-head F` requires the mode's published head. Automatic lookup skips folders missing it. An `F` that is not a file, or not a draft head, fails before the model is looked up. `focr eval` does not look for the published head, so its `head` and `both` need `--draft-head F`. |
| `--draft-confidence P` | Minimum draft-head confidence (default 0.35; 0.45 in `w4` mode) |
| `--stop-repetition=false`, `--head screened\|full` | Let loops run to the cap; both heads select the same token |
| `--batch-size N\|auto` | Pages decoded jointly (`1..=12`, or `auto` sized from cores, RAM and mode; `1..=8` with `--weight-layout phase-packed`); in `run`, a finished page's row goes straight to the next page |
| `run --min-dimension 64 --max-dimension 1536 --max-new-tokens 8192` | Image size bounds, output cap |
| `--list F`, `-`, `-c`, `--clipboard`, `--json`, `--text`, `-o F`, `--output-dir D` | Inputs and outputs, as described under [Inputs](#inputs) and [Outputs](#outputs); `--text` is the default |
| `run --max-dimension auto\|adaptive` | `auto` picks 768, 1024 or 1536 per page ([MODES.md](MODES.md#resolution-routing)); `adaptive` (experimental) picks `{768, 1024, 1280, 1536}` plus per-page patch pruning ([MODES.md](MODES.md#adaptive-routing-and-pipeline-experimental)); both change the output |
| `run --adaptive [--no-crop-margins]` | Experimental throughput pipeline: `--max-dimension adaptive`, `--crop-margins=24`, `--pipeline` and `--batch-size auto` in one flag |
| `run --crop-margins[=PAD]` | Trim blank margins, keeping PAD pixels (default 24): fewer image tokens at the same text size; changes the output, so off by default ([MODES.md](MODES.md#margin-cropping)) |
| `run --prune-patches safe\|scan-safe\|aggressive` | Experimental: drop uniform blank or flat-scan 16×16 patches while keeping 2D coordinates; changes model input and output ([MODES.md](MODES.md#blank-patch-pruning-experimental)) |
| `--records F`, `--resume`, `--keep-going` | Long runs: records appended to a file, resume from it, go on past a failing page ([Books and PDFs](#books-and-pdfs)) |
| `--pipeline [--prefill-threads N]` | Prefill the next page while the current one decodes; tokens unchanged |
| `--escalate` | Fast mode: reread the pages that the repetition stop ended with the near-exact model. `w4` mode rereads in `fast` first, then in `near-exact`. Other modes refuse it |
| `--color auto\|always\|never`, `-q`, `-v`, `--no-quiet` | stderr: colour the prefixes (default `auto`); only warnings and errors; the plan and automatic choices too; the notes again over `quiet = true` in the config file |
| `--config F`, `--no-config` | Read the config file F (it must exist) instead of the default one, or none |
| `pack --output F`, `inspect`, `trace`, `doctor [--json] [--load] [--probe]` | Write a packed file; load and verify the model, then print its config, digest, source and profile; capture tensors; show the host, model files and plan |
| `eval` | Research commands: any weights × KV profile, timed benchmarks with telemetry, token agreement against the FP32 anchor, tensor traces of quantized profiles, GPTQ Gram capture |

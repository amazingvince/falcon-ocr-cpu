# Architecture

Status: current as of 2026-12-16.

## Model contract

The runner implements the pinned Falcon-OCR v1.5 checkpoint: 22 layers,
hidden width 768, 16 query heads, 8 KV heads, head dimension 64, FFN width
2304, vocabulary 65,536, context 16,384. The query width is 1,024, not the
hidden width.

The model revision is `fe757d59ecd79d4d68760162306a70a015761ad9` and the
weight SHA-256 is
`3df91e403dc48794bf1c48511e75c3508b1cc52df599dcc15f1080d46101ab16`; they are
`MODEL_REVISION` and `WEIGHTS_SHA256` in `src/config.rs` and the
`model_revision` and `weights_sha256` keys of `reference/manifest.json`,
which also holds the artifact hashes. The GPU package pins are in
`requirements/reference.txt` and the crate pins in `Cargo.lock`. Downloaded
weights and generated traces are ignored by Git.

QKV weights are `[2048, 768]`; the FFN gate and up rows are interleaved in
`[4608, 768]` and combine as `ReLU(gate)² · up`. Learned attention sinks
enter only the softmax denominator. Input and Q/K
normalizations have implicit unit weights; the final normalization has its
own epsilon.

Q and K are normalized before rotary positions, and K heads are repeated
before the spatial rotation because every paired head has its own
learned spatial frequencies (collapsing rotated prefix keys to eight heads is
wrong). Temporal positions do not advance over patches, registers or the
image-end marker; non-patch spatial positions are NaN. The attention mask is
causal except inside the bidirectional image prefix.

Preprocessing follows the processor's two resize stages, truncation and
ties-to-even dimension rules, then pixel/channel patch packing with
FP64-to-FP32 scaling. RGB stages use Pillow-exact bicubic uint8 resampling.
Each stage resamples horizontally, then vertically, except that, as in the
pinned Pillow 12.3.0, a page more than 100 times taller than wide whose
height shrinks is resampled vertically first.

The first resize preserves the source mode: palette and 1-bit pages use
nearest-neighbour sampling, alpha pages use premultiplied resampling,
16-bit grayscale is resized before clipping to RGB, and CMYK JPEG channels
are resized before RGB conversion. Other 16-bit PNG channels use Pillow's
truncation to 8 bits. JPEG goes through libjpeg-turbo, matching the pinned
Pillow decoder byte for byte; PNG through the `image` crate. A build
without the `turbojpeg` feature decodes JPEG with `zune-jpeg`, which gives
the same bytes on the test fixtures and refuses arithmetic-coded files
([DEVELOPMENT.md](DEVELOPMENT.md#cargo-features)). The prompt starts at the
image class token (no BOS) and plain extraction ends at `OCR_PLAIN`.

## Execution order

```text
image file -> decode, resize, patches, tokens and positions   (preprocess/)
  (--max-dimension auto|adaptive: the router picks the first resize's cap
   from the page at 1536, or after adaptive crop, before resize   (router/))
  (--crop-margins: the first resize is cut to its content box, peeling
   narrow dark scanner bezels under --adaptive before resize (preprocess/crop.rs))
  (--prune-patches: uniform blank or flat-scan 16x16 patches are dropped
   after the second resize, keeping 2D coordinates            (preprocess/))
  -> image projection and full bidirectional prefill
     with the mode's weights and kernels                        (model/)
     each layer's prefix KV is sealed into the mode's storage
     right after that layer's attention                         (quant/kv.rs)
  -> first token from the prefill's logits
  -> decode: one token per step against the sealed prefix plus the
     generated tail, greedy selection, stop on EOS, the repetition stop
     or the budget                                              (runner/)
```

Sealing depends on the budget, decided before the prefill: a prefill seals
when the cache is not compact and the budget allows more than one token, so
a page that ends at its first token has sealed too, and a one-token budget
never seals. KV compression touches decode only: each layer's prefill
attention runs in FP32 (or BF16 in fast mode on AVX512-BF16 CPUs) over that
layer's complete FP32 compact cache before the layer is sealed. Every image
key exists before any prefix result is finalized; nothing treats partial
image strips as causal prompts.

The first forward of a sealing session must cover its whole prefix; a
partial first forward fails before its workspace or caches change. Each
seal passes its emptied FP32 key/value buffers to the next layer, which
reuses their capacity.

### Resolution routing

`--max-dimension auto` (`router/`, about 12 ms per page) chooses a first
resize cap of 768, 1024 or 1536. It computes 26 statistics after the first
resize at 1536: size, ink, contrast, a projection-profile estimate of text
lines, column gaps, and ink changes after scaling to 1024 or 768 and back.
Two embedded gradient-boosted tree models (`src/router/trees.json`) score
the page. The router takes the smallest resolution whose model predicts
routability at p >= 0.5 and whose median text line remains at least 8 px tall.

A routed page has exactly the input that a fixed `--max-dimension 768` or
`1024` would produce. A repetition or length stop reruns the page at 1536;
`route.safety_net` records the first attempt. Routing changes the model
input and output, so exact and near-exact comparisons use a fixed
resolution. [The router study](../research/resolution-router/README.md)
reports Python parity, timing and quality results.

`--max-dimension adaptive` and `run --adaptive` (`AdaptivePipeline`,
`recognize_files_adaptive`) extend routing to four tiers (`{768, 1024, 1280,
1536}`) with 30 layout statistics (`LAYOUT_FEATURES`, adding column-gutter
valleys, horizontal/vertical rule ratios and row cell gaps). In `--mode w4`,
an embedded cost-sensitive regret GBDT (`src/router/trees_w4.json`) pairs the
chosen tier with per-page blank-patch pruning (`safe`, `scan-safe` or
`aggressive`, keeping sparse slides unpruned and preserving contiguous grids in
stock modes unless `--prune-patches` is set).

Before allowing a 128-token loop stop or a low-confidence stop, the runner
checks that a dense reread would change the input and that the aligned
prompt leaves room for the explicit output cap or a fitted default budget.
It still measures confidence when repetition stopping is disabled.
Unclosed tables and low optical coverage can also trigger a dense reread.
A dense multi-column page keeps the ordinary repetition window even when
it qualifies for gutter tiling (`preprocess/gutter.rs`).

## The library

`Model::load_mode(dir, mode)` loads one mode's weights from a folder: the
published packed file when the folder holds one, else the FP32 checkpoint
(fast mode then needs its GPTQ overlay), with exact mode on the split FP32
cache. `Model::load_packed(path, verify)` maps one kernel-ready file, and
`Model::load(dir)` loads and verifies the pinned FP32 checkpoint. The
library never downloads: the cache lookup and the download belong to the
command line ([model lookup and download](#model-lookup-and-download)), and
[the model folder](CLI.md#the-model-folder) says how to fetch the files into
a folder.

`RunnerConfig::default()` is the automatic configuration: every logical CPU
for prefill, a tuned decode team, the screened head, speculation with
document drafts, the repetition stop, the fast exp and n-gram drafts, with no
draft head. The command line finds the published head by passing the
config, the model directory and an `Option<Mode>` to
`auto::with_default_draft_head` (`src/auto/weights.rs`), which sets
`draft_head` and `drafter` when the directory holds the head of that mode
(the w4 head for `Mode::W4`), speculation is on and its `explicit` argument
is `false`; a library caller gets the same by passing `explicit = false`, or
sets `draft_head` and `drafter` itself. `RunnerConfig::reference()` is the
configuration of CPU traces and the numerical gates: the platform exp, the
full head, no speculation, document drafts or repetition stop, and one
decode team the size of a 16-thread pool.

`Runner::new(model, model_dir, config)` builds the runner's thread pool,
which the runner owns, and loads the tokenizer from `model_dir`.
`recognize_file` reads a page from a file, `recognize_bytes` takes a PNG or
JPEG held in memory, and `recognize_source` a page decoded beforehand
(`preprocess::decode_bytes`, `SourceImage::from_rgba8`); each returns an
`OcrResult` that carries its `plan`. The multi-page entry points and the
progress handle follow in [multi-page execution](#multi-page-execution).

### Multi-page execution

`Runner::recognize_files_streaming` delivers each page's result or error to
a callback in input order, as soon as that page and every earlier one are
done. Returning `ControlFlow::Break` stops the run. Pages run sequentially
or share joint decode steps up to `--batch-size`; a finished row goes to the
next page (continuous batching, `runner/batch/`). Each page keeps the output
budget it would have alone.

A page failure, such as an unreadable file or a context-budget conflict,
does not stop other pages, but a failed joint decode step fails every page
in it. A buffered failure pauses admissions until earlier pages finish and
the callback decides whether to continue.

`recognize_files`, traced `recognize_files_streaming_with_trace` and
`recognize_batch` use fixed cohorts (`runner/cohort.rs`). Each cohort uses
the smallest budget fitted to any member; a failed prefill fails the whole
cohort. Traces use `request.{i}` for each page's tensors and `batch.{i}` for
joint decode, indexed by the first page that decodes (`batch.1` when page 0
failed to prepare). `recognize_files` stops at the first error.

The page pipeline (`recognize_files_pipelined`, `run --pipeline`,
`runner/pipeline.rs`) splits a sequential call at the prefill/decode
boundary into `Runner::prefill` and `Runner::decode_prefilled`. A prefetch
thread reads and prepares pages; a second pool prefills the next page while
the current page decodes.

The prefill pool takes the threads the decode team leaves. Under continuous
batching (`batch_size > 1`), `tune::pipeline_decode_cap` caps active-overlap
decode at `physical_cores` on SMT hosts (preventing sibling-thread spin-barrier
convoy stalls) or reserves `(threads / (B + 1)).clamp(2, (threads / 3).max(2))`
cores for prefill on non-SMT hosts, then dynamically reclaims the unconstrained
decode team once the last page's prefill finishes. On single-page pipelines
with three or more
threads, an automatic decode team takes at most half; below three, the pool
would have fewer than two threads, so prefill runs between decodes. When
every candidate is larger than half, the tuner measures a half-size team,
reported as `decode auto {6,8; 4 with --pipeline}`. Explicit
`--prefill-threads` sizes the pool and leaves the team unlimited, so that
reserve size goes unused. Prefill outputs are independent of the pool's
thread count, so the pipeline keeps the sequential run's tokens.

The `doctor` and per-page plans report the effective `batch_size`. Automatic
sizing (`auto::auto_batch_size`, which every command and the escalation
rereads call) uses the resolved model and, for a run, the number of pages
to read, which caps the size. `doctor` has no pages, so it reports the size
of a run of at least 12 pages, and a note on stderr says so.

### Progress and text streaming

`Runner::set_progress` attaches a `Progress` handle (`runner/progress.rs`)
that sees every token the runner accepts: an atomic count and, from
`Progress::streaming`, a tap with room for 16,384 undrained tokens that
another thread `drain`s in the order they were accepted. `Generation`
reports each token right after pushing it, so observing never changes a
token, and it allocates only if a reader lets more than 16,384 pile up (the
ignored `decode_allocations` gate attaches a streaming handle).

The handle sees every page the runner decodes: pages decoded together
interleave, and attempts that a page later replaces (a router safety-net
rerun, the tiles of a multi-column rescue) are counted too. Only a run that
decodes one page at a time and never revises it can therefore show a page's
text as it decodes.

The command line's status thread wakes every 100 ms, reads the count or
drains the tap, and redraws. To stream text it feeds the drained IDs to
`tokenizer::TextStream` (`tokenizer/stream.rs`), which turns a page's IDs
into text incrementally: `push` appends the text a burst of IDs made final
and `finish` appends the rest and resets the stream for the next page.

The pinned decoder maps each token to bytes on its own and applies one lossy
UTF-8 conversion to the concatenation, so text is released once it no longer
ends in U+FFFD. It then passes streaming forms of the clean-up that `decode`
makes, in the same order:

- removal of `<|end_of_query|>`,
- removal of `<|end_of_text|>` from that output, and
- Python's `str.strip`.

Each holds back only the tail that could still begin a stop spelling, or
whitespace that may turn out to be trailing. The chunks therefore
concatenate to exactly `OcrTokenizer::decode` of all the IDs, and the text
streamed so far is always a prefix of it, so nothing streamed is ever taken
back.

When a page ends, the sink writes what its text has beyond the streamed
prefix; were the streamed text not a prefix (the stream rules that out), a
warning says so and the whole text follows. A multi-page run's dim page
headers are printed by the stream as each page's text starts; the runs that
do not stream have the page report print them (see "On stderr" under
[long runs](#long-runs)). While a page streams, other diagnostics wait.

## Long runs

`focr run` drives the multi-page runner through `book/` and `cli/run.rs`.

**Inputs.** The positional images come first, then the paths of
`--list FILE`: UTF-8 with or without a byte order mark, one per line with
the whitespace around it trimmed, blank lines and lines starting with `#`
skipped, relative paths resolved against the current directory. Before the
model loads, every input the run will
read must exist, be a regular file and start like a PNG or JPEG. A JPEG
above the pinned Pillow's limit (178,956,970 pixels) fails its page when it
is decoded.

**Stdin** (`cli/input.rs`) is read, once and at most 256 MiB, for `-` as an
image or as `--list -`, and for a run with no input at all when it is a
regular file, a FIFO or a socket; a terminal, `/dev/null` or a closed stdin
is then a usage error (exit 2), so a run from cron or CI never waits on it.
Bytes that start with the PNG or JPEG signature are one image, decoded
before the model loads, named `<stdin>` and recognized alone through
`Runner::recognize_source`; `--escalate`, `--resume` and `--output-dir`
need a file and refuse it. Other bytes must be UTF-8 and are a list of
paths, read as `--list` reads one, in the place of `-`.

**Usage errors** exit 2, as `clap`'s do. A flag value outside the range the
library checks it against (`--batch-size 13`, `--speculate 8`,
`--max-new-tokens 0`, `--max-dimension 17`, an unknown `--tune` knob) is
`clap`'s own error, naming the flag: the flag's parser and the library's
`validate` read one statement of the bound, such as `BatchSize::RANGE` or
`GenerationOptions::NEW_TOKENS`.

`args::parse` refuses what `clap` cannot see in the flags alone (`-o` with
`--resume`, among others), and the checks that need the inputs or another
flag's value find the rest as the typed error `args::Usage`, which
`cli::main` prints as `clap` prints its own (the `error:` line, the usage
and the hint):

- stdin named twice,
- an image on stdin beside other inputs,
- `--list -` with an image on stdin,
- stdin a terminal,
- `--escalate` or `--resume` with an image on stdin,
- an input given twice under `--resume`,
- a name two inputs share under `--output-dir`,
- an input that is not UTF-8 where a record must name it,
- `--adaptive` beside `--max-dimension`,
- a `--min-dimension` or `--crop-margins=PAD` that does not fit the smallest
  maximum dimension a page runs at,
- `--prefill-threads` or a fixed `--decode-threads` above `--threads`
  (`DecodeThreads::counts` and `Pipeline::prefill_thread_counts` give the
  range, which the runner checks again),
- `--threads 0` under `eval`, and
- `--escalate` beside `--stop-repetition=false`.

An empty stdin, a file that is missing, unreadable or undecodable, a display
or records file that disk refuses, and a failed page are failures, not usage
errors, and exit 1.

Every usage error is coloured as `--color`, else the config file's `color`,
says. An error in parsing comes before the file is read, so `args::exit`
reads `--color`, `--config` and `--no-config` from the arguments `clap`
refused, as `given_last` reads them, and the file just for its `color`; a
broken file then colours nothing and the usage error stands. Help and
version print as `clap` prints them.

**The clipboard** (`-c`, `cli/input/clipboard.rs`; `system.rs` holds the
`arboard` code behind the `clipboard` Cargo feature) is the run's only
input, conflicts with images and `--list` and never reads stdin. The copied
files come first: a non-empty list becomes ordinary path inputs and gets
every check a path gets. In every other case, including an error from the
file-list step (an X11 owner that offers only an image can answer the
request for a file list with a property of another type, which `arboard`
reports as an error rather than as nothing), the copied image is tried: its
RGBA8 pixels go through `SourceImage::from_rgba8`, named `<clipboard>`, and
run alone like a piped image, with the same refusals. `from_rgba8` takes the
first resize of an 8-bit RGBA PNG, so the alpha channel is resized
premultiplied and dropped by the RGB conversion, not composited.

With neither files nor an image the run fails, naming each step that failed
with an error rather than finding nothing, so that a lost X server reads
differently from an empty clipboard.

On Linux and the BSDs the clipboard is read over X11: the run fails before
`arboard` is called when `DISPLAY` is unset, saying there is no graphical
session (neither variable set) or that the Wayland session has no XWayland
(only `WAYLAND_DISPLAY` set). A build without the feature still parses `-c`
and fails at run time, telling the user to pipe the file in.

**Records.** Each page gives one JSON record, in input order: `path` (the
input as given) and `page` (its 0-based index among the inputs of that
invocation), the `OcrResult` fields, then the generation `options` the run
asked for. `path` identifies a page in a records file; `page` does not,
since a resumed run with another input list numbers its own inputs and can
repeat an index an earlier run wrote. A page
that fails under `--keep-going` gives `{"path", "page", "error"}` and a line
on stderr. Without `--keep-going` the run stops at the first failing page,
after the pages before it, and pages after it that `--batch-size N` or
`--pipeline` had already finished are not written and count as not
written.

**The display.** Each page goes to stdout as its text and a newline, or with
`--json` as its record on one line. On a pipe or in a file, a form-feed line
(`\f`) goes before every text page but the first, so a one-page run prints
exactly its text and a newline; a page that failed under `--keep-going`
keeps its place as an empty page, and in JSON gives its error record.

On a terminal, text streams as each page decodes when nothing can revise a
page or interleave it with another
([progress and streaming](#progress-and-text-streaming)):

- the display is stdout (not `-o` or `--output-dir`) showing text,
- there is no routing (`--max-dimension auto` or `adaptive`, `--adaptive`),
- there is no `--escalate`,
- the batch size is 1 (`--pipeline` is fine), and
- no page was taken over from a held file under `--resume`.

The terminal then gets the bytes a pipe would, less the form feeds.

`-o FILE` receives what stdout would, form feeds included, and `-o -` is
stdout. FILE is created, or replaced, when the first page is written to it,
a failed first page under `--keep-going` included (its empty page keeps its
place); a run that writes no page leaves an existing FILE as it was and
creates none. `--output-dir DIR` writes each page to `DIR/<input name>.txt`,
or `.json` with `--json`, and no file for a page that failed (an earlier
run's file of that page is removed once the failure is recorded, as `-o`
holds none of its text); DIR is created when missing, and the input name is
the file name without its extension, so `a/p.png` and `b/p.jpg` both want
`p.txt`. A page file is written whenever it can be at all, and replaced
whole or not at all where a rename can replace it
(`sink::pages::write_page_file`): the page is written to
`.focr-<process id>-<count>.partial` in the folder of the resolved page
file, a name whose length does not depend on the page's, then renamed over
it, so a failed write (a full disk) leaves an earlier run's file, which its
record still describes, as it was. A run killed between that write and the
rename leaves the temporary file beside the old page file; no later run
reads or removes it, and it can be deleted. Where no temporary file can be
made in the folder or the rename is refused, and where the page file exists
and is no regular file (a link to `/dev/null`), the page is written in
place, as a plain write does: a page that has been read is not lost to the
route. A
page file that is a link keeps the link, and the file at its end is the
page's: a finished page replaces it and a failed page removes it (when it
is a regular file). A regular page file that exists and cannot be opened
for writing is refused before the model loads.

Checked before the model loads:

- every output, `-o`, `--records`, DIR and each page file, `pack` and
  `trace` outputs and the `eval` reports, top-K dump, trace and sidecar and
  Gram folder (`src/cli/sink/creatable.rs`), is asked of the
  file system without creating anything (`sink::resolve::destination`): it
  exists, or it is "not found" and can be created by name; any other answer
  (a loop of links, a name longer than the file system takes, a file on the
  way) refuses the run in the system's words. The names of folders the run
  will make, and the page file's, are asked in the nearest folder that
  exists, since the kernel reports a missing folder before it looks at the
  names after it;
- `-o` and `--records` are not directories, do not end in a separator
  (which only a folder can be), and the folder the file is created in
  exists: the folder the path names and, when it is a link, the folder of
  the link's target (`sink::check_creatable`, one check for both);
- an existing regular FILE opens for writing (without truncating it);
- `-o` and every `--output-dir` target are none of the run's inputs,
  `--list` file, records file or, when the run reads stdin, the file stdin
  is redirected from. Existing regular files compare by file identity
  (device and inode from the file's metadata on Unix, so that a file that
  cannot be read is identified too; a `same-file` handle elsewhere), so a
  hard link to an input is refused, and a file that does not exist yet by
  path, a link to it counting as that file. A path through folders not made
  yet is taken as it will be once they are (`resolved` in
  `src/cli/sink/resolve.rs`, for every comparison of two output paths,
  `pack`, `trace` and `eval` included): a `..` cancels the folder before it
  that the run will make (`generated/../pages.txt` is `pages.txt`), and
  otherwise goes up from where the path has led so far, which a link may
  have moved (`scratch/../out/..`, with `scratch` absent and `out` a link
  to `actual/deep`, is `actual`);
- `--output-dir` gives every input a file of its own, compared the same way:
  two inputs of one name (case-folded on macOS and Windows) are a usage
  error, and two names that DIR already holds as links to one file are a
  failure;
- with `--records`, a page the run reads does not replace an existing page
  file that is also the file of another input with a successful record
  there (`a/p.png` recorded, `b/p.png` run, both `p.txt`), with or without
  `--resume`: a usage error naming both inputs and the file
  (`Target::check_recorded`). A page's file whose record names the page
  itself, or whose record failed or never landed, is the page's own;
- each folder on the way to DIR can be traversed or made, including
  those before a `..` and inside a link target. A file, link loop or name
  too long there stops `create_dir_all`, even when DIR already exists
  under another spelling. A link can use folders earlier components of
  DIR would have made; missing folders reached only through its target
  cannot be made there.
  The same check applies to the folders of `eval` reports, traces and
  Grams (`sink::creatable::unmakeable`). The records file cannot take the
  name of DIR or any folder the path needs, including before a `..`.
  An existing page file must open for writing and
  cannot be a directory. Existence checks use the path the write will
  reach (`sink::resolve::metadata` and `exists`, which read `resolved`).
  `missing/../pages`, with `missing` absent, is `pages` once the run makes
  `missing`, and a file that exists there is found. `-o` and `--records` do
  not make their folder, so their checks ask the path as written (and also
  whether the folder of a link's target exists). Whether
  DIR, or the folder of a new `-o` file, can be written is not probed, which
  would create something before the run has a page: the run then fails at
  its first page; and
- with a regular `--records` file, the display is not the held file the run
  would save pages in (`<records>.held`, or `.held.v1` when another file
  holds that name).

Once the model is found, the same targets and the records file are compared
with the files the run loads (the weights, the tokenizer files, the draft
heads and the config file, also when it does not exist yet but not under
`--no-config`, which reads none, and with `--escalate` those of the
rereads). The weights stay mapped while the model runs, and a blank config
file or an empty head reads as an empty records file. `pack` and `trace`
compare what they write with the model's files, the config file and, for
`trace`, the draft head. `-o` with `--resume` is a usage error as well: a
resumed run writes only the pages it reads, so `-o` would replace the
earlier output with them.

Stdout and stderr are compared with all of the command's own files, as
[The command's own files](#the-commands-own-files) describes.

A page is shown first and recorded second. A display write error (the `-o`
file, a file in `--output-dir`, or stdout other than a closed pipe) stops
the run with one `error:` line naming the file and exit 1, whatever
`--records` or `--keep-going` say. A failed display write or a crash before
the record lands leaves the previous record in force. A resumed run
skips the page if that record was a success. When stdout is a pipe that
closes, the run stops and exits 1 without another message, unless a records
file keeps the records: then it is one warning, the records go on alone and
the exit is 0.

With `--batch-size N` or `--pipeline`, an attempt's `total_ms` is the sum of
its own stages (`time_to_first_token_ms + decode_ms`), which overlap other
pages'. A router safety-net or escalation rerun adds the earlier attempt's
`total_ms`; that accumulated total is larger than the final attempt's stage
sum. A page's `time_to_first_token_ms` is that of the attempt whose text it
keeps: the file decoding (`image_decode_ms`), then that attempt's
preprocessing and prefill, whether the page ran alone, in a batch or in the
pipeline. The safety net reruns the page decoded once, so its total counts
the decoding once; an escalation decodes the file again, and its total
counts both decodings. A fixed cohort counts a page's time to its first
token and its total from the start of the cohort, and when the safety net
reads such a page again, the rerun is timed from its own start and added
to the cohort-clock total of the attempt it replaces.

**On stderr.** Once the model has loaded, a banner line gives the mode, the
widest instruction set the kernels use, the prefill threads, the drafter and
the load time, and a row under it says what is read and where the text goes
(`12 pages -> out/`, `<stdin> -> book.txt`). Each page gets a line once it
is written: `done`, `stopped` with the reason or `failed`, then its number,
output tokens, time, decode rate and path.

**Page numbers.** Every stderr line that numbers a page uses the page
lines' `N/TOTAL`, counting from 1 (`ui::page_label`: `page 2/3 (x.png)` in
the repetition-stop and kept-escalation warnings, the queued-for-escalation
notes and the streamed-text mismatch warning), while the JSON records keep
their 0-based `page`.

**Failed pages and the summary.** A page that failed under `--keep-going`
has one line of its own, an error that `-q` still shows: `failed`, its
number, its path and the reason after it. A run of several pages ends with a
summary of the pages done, failed, skipped, not written and not run, the
elapsed time and pages per hour; a run of one page ends with that page's
line alone, which adds the time to its first token. Failed counts pages
whose recognition failed, not written the pages recognized whose record
was not written (the page whose write failed, and finished pages the run
stopped before), and not run the pages never recognized. The run's end
counts the pages it leaves (`run::slots::settle`), and the warning about
the finished pages not written counts the saved first attempts and the
pages `--resume` skips. These counts can overlap. The skip count uses the
same last record per path as held-file cleanup (`run::slots::pages_after`).

**The status line.** While a run goes on, a terminal shows a status line
above which every other line prints: a bytes bar while the model downloads,
the load, then each page's prefill and decode with its tokens and rate (a
batched run shows the pages finished and the run's tokens and rate instead)
and `escalate` for the rereads. It is not drawn under `-q`, when stderr is
not a terminal or when the terminal is a dumb one (`TERM` unset or `dumb`).

On Unix, Ctrl-C, SIGTERM, SIGHUP and Ctrl-\ (SIGQUIT) clear it, or end a
line of streamed text, before the program dies by the signal it got
(`cli/ui/status.rs` writes the clearing bytes with `write(2)`, restores the
default disposition and re-raises the signal, so a shell reports 130, 143,
129 and 131, and SIGQUIT still dumps core where cores are enabled); a signal
that was ignored when the program started stays ignored. The clearing is
best effort: the bytes go out only when `poll(2)` says the terminal or pipe
takes them now, so output held by Ctrl-S, or a full pipe, leaves the line
as it is and cannot keep the program from dying. While a page's text
streams, the line is cleared and every other line waits for the page's end.

**Page headers and failure.** On a terminal, every page of a multi-page
text run gets a dim `page N/TOTAL  path` header before its text, whether the
text streams or is written at the page's end (`RunJob::run` decides it once:
text on a terminal's stdout and more than one page this run reads, so `N`
and `TOTAL` count the pages it reads; a streaming run hands the headers to
the stream, any other to the page report, and a failed page has none). The
pages' lines are dim, except a failed page's, which keeps its red `failed`.
A failed run prints one `error:` line, the causes joined by `: `, and exits
1; a usage error exits 2 (listed under [long runs](#long-runs)); a closed
stdout pipe ends the run with exit status 1 and no message.

**Diagnostic levels.** Every line the library and the command line print on
stderr goes through `diag::emit` (`src/diag.rs`) at a level that its call
site states with a macro:

- `error!` for a failure that ends the command,
- `warning!` when the run goes on but something was lost, shortened,
  skipped, repaired or degraded, or the user should know,
- `note!` for progress, results, hints and anything a flag asked for, and
- `detail!` for what the automatic configuration chose.

A page that failed under `--keep-going` has a level of its own, shown
wherever an error is and unlabelled, since its line starts with `failed`. A
line is its text alone: the writers put the `error: ` or `warning: ` label
of its level before it, and nothing infers a level from a line's text. Some
messages that a reader may take for notes are warnings, so `-q` keeps them:

- the unverified-weights notice,
- fast mode's round-to-nearest notice,
- `max_new_tokens lowered to N`,
- the repair of a records file whose last record was cut short,
- finished pages that were not written, and
- `--pipeline` falling back to prefilling between decodes.

A program may install one writer (`diag::set_writer`, the first call wins);
`cli::main` installs `cli/ui.rs`'s once the arguments and the config file
are read. That writer alone decides which levels show and how a line looks:
`-q` shows errors, failed pages and warnings, the default adds notes, and
`-v` adds details (the plan rows, the decode tuner's choice, the automatic
batch size and the pipeline split), which `focr eval` always shows. Colour
(`--color`; `auto` follows `NO_COLOR`, `CLICOLOR` and whether stderr is a
terminal) styles only a line's prefix and only on stderr, so an uncoloured
line is the line itself. The writer can hold lines back while a page's text
streams and write every line through the status line's suspend. With no
writer installed (the library alone, unit tests) each line goes to stderr
behind its level's label, and a closed stderr drops it instead of
panicking.

**The records file.** `--records FILE` appends the records to FILE,
flushed after every page, whatever the display shows. Checked with the
inputs, before the model loads: FILE's folder must exist; an existing FILE
must hold only records (JSON objects with a `path`; a byte order mark and
blank lines are skipped), so an input image or list given as FILE is
refused; and every input path must be UTF-8, since a record names its input
by its path. A run without `--resume` over a FILE that already holds
successful records of some inputs warns that they run again.

FILE is read once, with the inputs, and created or repaired only after the
model has loaded, from that read (`book::open_output_checked`). The file
then opened is read back through the handle the records are written with,
and must hold exactly the bytes read before (its length and SHA-256), or
still be absent; a file moved away, replaced (also by one of the same
length), appended to or, where there was none, created with content in
between ends the run with exit 1 and
`FILE changed while the run was starting; run it again`, before anything
is removed from it or written to it. A missing file is created by that
open, not with `create_new`: a file that appeared since the read passes
when it is empty, which the empty read matches, and a name that is a
dangling link still opens and creates its target. A device or pipe
(`/dev/stdout`) is written to as it is, without being read, and refused the
same way when a regular file has taken its place. A closed
stdout (one warning) or stderr does not stop a run that has a records file.
Each page is written to the display before its record is appended, so a
record means the page was shown.

**Resume.** `--resume` needs a regular `--records` file and skips the inputs
whose path, as given, already has a successful record there. A page
recorded more than once (by a run without `--resume`) is what its last
record says: done or not, and in which mode for the warnings below. Paths
are compared as written: `./p.png` is not `p.png`, so a run that has
successful records and no input among them warns, naming one recorded path
(one with the first input's file name when there is one) and the first
input, and then runs every page; inputs that are, by file identity, a
recorded file under another spelling are named instead, each with the
path its record gives, and run again. A held result (below) is matched to
an input the same way, by its path as written, and an input that is the
file of a held result under another spelling is named in a warning that
says to give the input as the held result spells it; it runs again, and
the held file stays. Skipped inputs are not read, so they need not exist any
more, and no input may be listed twice. A run that has a successful record
of every input prints its summary, every page skipped, and exits 0 right
after the input and flag checks: no lookup, download or load, so it neither
repairs a cut-short last record nor prints the warnings that need the loaded
plan. `-o` is refused with `--resume` (a usage error).

A last record cut short by a crash, or the NUL bytes a power loss can leave
in its place, is removed, so its page runs again. A record never holds a raw
NUL byte, so a line that does is damage from a power loss, which can
leave NULs in place of earlier records: it is skipped, unless a whole record
follows its leading NULs, and the pages of the records it replaced run
again (a file with damaged lines and no record is refused).

A record that ran with different settings is kept and skipped with a
warning naming the difference. This warning and the one below about
unreread loops count only the inputs the run skips
(`book::Existing::of_inputs`); the records of pages that are no inputs of
the run, another chapter's, are not this run's to warn about. A difference
is one of:

- the mode or precision,
- the GPTQ overlay or round-to-nearest weights,
- `--max-dimension`, `--min-dimension`, `--max-new-tokens`, crop padding or
  `--prune-patches`,
- `--stop-repetition` (with the stop on, a record whose plan lacks
  `repetition_counting` warns as "repetition stop without counting loops"),
- `--exp`,
- the prefill attention (BF16 or the FP32 tiles, each with the online or the
  static softmax; NEON; scalar),
- BF16 or INT16 projections (the AVX2 and AVX-512 forms of the FP32 tiles,
  and of the INT16 panels, count as one),
- a pinned `--tune decode-exp`, the `--tune kv-layers` set, the effective
  `--tune split-chunks`, `--tune routed-margin-floor` or
  `--tune strict-digits`, or
- the build's image decoder.

A record without `options` counts as one that ran with different settings.
Automatic chunking matches an explicit mode default, and compact caches
ignore the split-cache knob. A near-exact record naming online attention
(`avx512-wide` or `avx2`) therefore warns when resumed with the static
softmax default.

The counting threshold is not recorded or compared by `--resume`: completed
pages stay skipped regardless of the threshold used for them. To reread
those pages with a different threshold, use a new records file without
`--resume`.

An escalated record compares its near-exact rerun's kernel settings and the
weights and prefill kernels of the fast attempt it replaced, which
`escalated_from` records. The rerun shares the run's tuning but resolves
against the uniform 16-bit near-exact body. `Resolved::escalation_prefill`
records that predicted prefill plan for fast runs using the same planner,
host and configuration as the actual rerun, even when the fast body has a
partial overlay. Resume reads the attention kind from this field. An
escalation-specific attention label appears in warnings only for
mismatching escalated records. For a run with BF16 attention,
`prefill-softmax-fp32` therefore tells apart only escalated records. The
fast attempt's prefill must match the run's own attention and projections,
by the kinds above, since they decide which pages escalate. An escalated
record written before the weights or the attempt's prefill kernels were
recorded matches any weights or any prefill kernels.

On resume with `--escalate`, a warning counts fast-mode records that the
repetition stop ended without a near-exact rerun, since their pages are
skipped; it comes from the records read before the model loads, so a run
with a record of every input, which loads none, gives it too. A resumed run
without `--escalate` warns when the records contain
escalated ones: completed pages stay skipped, while later looping pages keep
their fast result unless escalation is enabled.

For W4, resume also compares the packed tensor digest. Two files produced
from the same checkpoint and overlay can have different packed tensors.
Escalated records include the primary confidence floor and strict-digit
threshold. Resume compares Fast availability for W4 rereads and checks a
W4-to-NearExact record against that rung's KV layer mask.

**Held pages.** Records are written in input order, so a page that finishes
before an earlier one waits in memory until that one is written: behind an
earlier page still decoding in a batch (`--batch-size` above 1) or the page
pipeline, and behind a page queued for escalation, which has no final record
until the escalation pass after the last page. The runner appends these
results to `FILE.held` beside a regular `--records FILE` as they finish, in
every run with such a file, the first run of a book included, and saves a
result that finishes out of order during continuous batching before the
ordered callback. A run whose pages never wait creates no held file.
The recovery file starts with a header identifying its sibling records file
and stores pages in the record format above. When the usual name is
occupied by another file, recovery records go to `FILE.held.v1`. A run
without a regular records file keeps no held file.

`--resume` takes over the held first attempts of the pages that still lack a
record: a page that was queued is queued again, and the others are written
in their place, without being read again. Such an input is not checked
before the model loads, unlike every other input: a usable held result
needs no page file, which may be gone, and whether the result is usable is
known only from the loaded runner's plan, so the input is checked then,
when its held result cannot be used (a missing one fails after the load).
Only a held record that this run could have produced is used, by the
comparison above; any other is counted in a warning and its page runs
again. A page whose last record is a
failure lacks a successful record, so its held result is taken over like
any other: a page that failed under `--keep-going` in a run after it was
held (its image since damaged) gets its held result written, not read
again. A run interrupted during the
escalation pass repeats that pass on resume. The held file is removed when a
run ends with a successful last record of every held page in the records
file, a resumed run that reads no page included, and kept when the run stops
before that or cannot write the records. The last record decides as it does
for `--resume` (`book::Pages`), this run's records included: a page that
succeeded before and failed in this run (a rerun without `--resume` under
`--keep-going`) keeps its held result for the next `--resume`. A held file is
appended to and removed only while it holds exactly what the run read from
it and appended to it (`book::Held` keeps their SHA-256), so one changed
since by another run is left as it is. If the held file itself cannot be
read or written, or changed, the run warns once and goes on without it.
The held file's names are not checked with `--records`: a run that holds
no page never needs them, and one that cannot create either (a records
name within eight bytes of the file system's limit) warns that held pages
are not saved and loses only that, since a later `--resume` reads those
pages again.

**Escalation.** `--escalate` (`runner/escalate.rs`, `cli/escalate.rs`)
rereads looping pages in `fast` mode with `near-exact`. In `w4` mode, loops,
low optical coverage or low digit margins (`strict-digits`) can trigger a
`fast` reread. A loop, low confidence, an unclosed table or substantial
coverage loss on that reread can trigger `near-exact`. Reaching the token
cap alone does not trigger another rung.

Escalation runs after the primary pass drops its runner and loads one model
at a time. Each reread uses the primary pass's pipeline setting and fixed
batch size. With `--batch-size auto`, each rung chooses a batch size for its
model and page count.

Escalation reruns keep outer `crop_margins` (when not already uncropped by a
safety-net fallback) with `prune_patches: None` so stock `fast` and
`near-exact` bodies always see contiguous 2D patch grids. The rerun keeps the
run's backend and tuning and selects the stock draft head. It clears the W4
overlay's Q8 layer mask, and a NearExact reread honors explicit
`--tune kv-layers`. The rerun plans the target mode's kernels:

- INT16/BF16 or FP32 panels for `fast`, and
- FP32 projection panels plus FP32 tiles with the static softmax for
  `near-exact`, unless `--tune prefill-softmax-fp32=online` asks for the
  online one.

The near-exact result replaces the record, keeping the fast attempt in
`escalated_from` (`mode`, `finish_reason`, `output_tokens`, `total_ms`,
like `route.safety_net`, and the attempt's `precision`, `overlay_sha256`
and `prefill`, its plan's prefill kernels); the page's `total_ms` includes
that attempt. If loading or the rerun fails, the fast result remains with
`escalation_error` and a warning on stderr. After a failed load, the run
stops trying. The [mode results](MODES.md#loops-and-the-repetition-stop)
explain the repetition-only policy and its measured effect.

## Modules

| Module | Holds |
|---|---|
| `lib.rs`, `config.rs` | Public re-exports; `ModelConfig`, `GenerationOptions` (with `fit_budget`, `route` and `crop_margins`), `MaxDimension`, `RunnerConfig` (`Default` = automatic, `reference()` = CPU traces and numerical gates), `Backend`, `HeadMode`, `ExpMode`, `Speculation`, `Drafter`, `DecodeThreads`; `config/tuning.rs` (`Tuning`, the `--tune` knobs, with their value types `PrefillBf16`, `PrefillProjections`, `PrefillSoftmax` and `DraftKv`) |
| `auto/` | `HostInfo::detect`, `Mode`, `resolve_weights` (packed file, then checkpoint), `Resolved` (the plan a runner executes); `doctor.rs` (`doctor`: host, files, plan, load and probe) |
| `cli/` | The command line, `cli::main`, with the files [listed below](#the-command-line) |
| `bin/focr.rs`, `bin/falcon-ocr.rs` | The `focr` executable and the same program under its former name, each one call to `cli::main` |
| `diag.rs` | Diagnostics: every line the library and the command line print on stderr goes through `diag::emit` at a level its call site states (error, failed page, warning, note or detail), to the one writer a program may install ([diagnostic levels](#long-runs)) |
| `lossy.rs` | Serializing a path with `to_string_lossy`, so that a path that is not UTF-8 does not fail a JSON report |
| `published.rs` | The published model files: the repository, its pinned revision, the file table, which files a mode reads, and the `hf download` and `scripts/fetch_reference.py` commands every message gives |
| `preprocess/`, `tokenizer.rs`, `tokenizer/stream.rs` | Pillow-exact image preparation (`SourceImage`: one decode of a file, in-memory bytes or 8-bit RGBA pixels, the first resize at any cap; `resample.rs`: the Pillow resampling port, with 8-bit bilinear and bicubic for the router; `crop.rs`: margin crop and adaptive dark-bezel peeling; `gutter.rs`: 3-zone multi-column gutter planning); the pinned tokenizer and stop ids; `TextStream`, which turns a page's token ids into text incrementally ([progress and streaming](#progress-and-text-streaming)) |
| `router/` | [Resolution routing](#resolution-routing): 26- and 30-feature layout statistics, embedded `trees.json` and `trees_w4.json`, adaptive resolution/pruning choice and safety net |
| `model/` | `Model` (mapped weights, `Weight`, `Layer`), `body.rs` (what the prefill plan and byte budgets read about the body matrices: `body_bits`, `exception_bytes`, `i16_misfit`), `load.rs` (checkpoint and profile loaders, `MemoryReport`), `packed.rs` (kernel-ready files, including zero-copy `BF16` embeddings/head in `MixedW4`), `cache.rs` (`Session`, `LayerCache`, `seal_layer`, workspaces, `FeatureCapture`: the layer outputs a draft head reads), `fused.rs` (the fused prefill QKV row and the panel-GEMM projections), `rope.rs` (rotary factors, `split_norm_rope`), `profile.rs` (phase clocks, Linux memory samples) |
| `quant/` | `Profile { weights, kv }`, `linear.rs` (`QuantLinear`: 8/16-bit group-64 and asymmetric 4-bit group-32 codes, FP32 or BF16 scales, optional FP32 exception columns, `OnceLock`-cached INT16 prefill panels; `linear/dot.rs` its bitwise ISA-matched `1..=12`-row decode dots), `kv.rs` (the split KV cache: F32, Q16 and Q8 records, and the rotated Q8R and Q4R ones; `kv/codec.rs` its `BlockCodec` codes and scales, `kv/seal.rs` its vector/portable sealing and tail append, `kv/decode.rs` its decode attention kernels, `kv/wide.rs` the AVX-512 kernels of its verification rows, `kv/parts.rs` the per-thread scratch of multi-row decode, reserved before a decode loop), `rotation.rs` (the randomized Hadamard rotation of 32-value blocks behind Q8R and Q4R) |
| `kernels/` | `Simd` dispatch, `linear*`, `rms_norm*`, GLU; `plan.rs` (`prefill_plan` and the `PrefillPlan`, `PrefillProjection` and `PrefillAttention` it returns); `attention/` (`Geometry`, `CompactKv`, one online-softmax head, the tiled GEMM, fixed-width decode, prefill tiles and their BF16 form, online or static-shift softmax; `prefill64/span.rs`, the one `tile_span` every tile kernel uses for the keys a query tile sees); `panels/` (the shared panel-GEMM scheduler with `VectorIsa` dispatch shared with vocabulary screening across AVX-512, AVX2 and NEON, and the FP32 and INT16 micro-kernels); `exp.rs` |
| `simd.rs` | The 8-lane `Simd` trait with `Portable`, `Avx2`, `Avx2Fast` and `Neon` implementations (including `load_i4_32`, `load_u4x32` and `dot_u4g32_rows`) |
| `runner/` | `Runner` (prefill, decode, `recognize_files_adaptive`), `result.rs` (`OcrResult`, `FinishReason`, `Timings`), `single.rs` (one page from a file, in-memory bytes, a decoded `SourceImage` or an RGB buffer), `cohort.rs` (fixed-cohort batches: one prefill per page, joint decode steps), `stream.rs` (results in input order as pages finish), `batch/` (continuous batching up to `MAX_ROWS = 12` with joint speculative tree verification: the scheduler, the page feed, the rows), `pipeline.rs` (`AdaptivePipeline` and the page pipeline), `escalate.rs` (single-rung `fast -> near-exact` and two-rung `w4 -> fast -> near-exact` escalation), `generate.rs` (`Generation`: the one stop ladder and `margin64` / digit-margin probes; results), `progress.rs` (`Progress`: the count, and optionally the tap, of accepted tokens that `Generation` reports to), `speculate.rs` (draft verification) |
| `book/` | Long runs of `focr run`: the input list, the input check before the model loads, the per-page JSON record, the records file `--resume` continues (`resume.rs`), the pages an escalating run holds back beside it (`held.rs`), the summary |
| `team.rs`, `tune.rs`, `cpu.rs` | The decode spin team; the automatic team-size tuner (`pipeline_decode_cap`) and its report; host topology, performance cores, the bandwidth probe, and `return_large_frees_to_os`, which `cli::main` calls first so that glibc returns large frees to the OS ([measurements](PERFORMANCE.md#peak-memory)) |
| `head_screen.rs`, `draft.rs`, `repetition.rs` | The exact INT8 vocabulary screen (`1..=12` rows, FP32 or zero-copy BF16 full rows); n-gram drafts, the adaptive draft policy and document history; the repetition stop |
| `draft_head.rs` | The trained draft head (EAGLE-3 style, `research/draft-head`, `draft_head/attend.rs`, `draft_head/tree.rs`): 3- or N-layer feature fusion (`v1`/`v2`), INT8 group-64 projections for unpacked FP32 heads and `W4G32-Asym` for prepacked W4 heads, its own FP32 or INT8 key/value cache of verified positions (optional `draft_window` sliding window with `draft_sink_tokens` pinned sinks), EAGLE-2 best-first speculative trees (`draft_trees_global_batch` with cross-page budget rollover up to `MAX_ROWS = 12`), an optional low-rank vocabulary head |
| `trace.rs`, `packed_kernels.rs`, `buf.rs` | Tensor traces and callbacks; the opt-in phase-packed batch-decode weights; mapped or owned buffers |

### The command line

[CLI.md](CLI.md) is the user-facing reference for the inputs, outputs,
diagnostics, model folder, config file and flags that these files
implement.

| File | Holds |
|---|---|
| `cli/mod.rs` | `cli::main`: the config file, the diagnostics writer, the exit status and the one `error:` line; `print_doctor` |
| `cli/args.rs` | `Cli`, the subcommands, the model, product and output flags; `parse`, which makes the checks clap cannot; `Usage`, the typed error of a problem that only a check after parsing finds (raised in `input.rs`, `run.rs` and `sink.rs`), which exits 2 as clap's errors do; `given_last`, which settles a repeated flag, or two opposite ones, by the later across a subcommand; and `given_values`, which keeps the values of `--tune` and `--keep-fp32` from both sides of a subcommand |
| `cli/run_args.rs` | `RunArgs`: the inputs and flags of recognition, with or without `run` |
| `cli/runner_args.rs` | `RunnerArgs`: the runner flags, shared with `eval` |
| `cli/config.rs` | The config file: its five keys (`model` and `offline` count only for recognition and `doctor`), the settings they make with the flags, and the report `doctor` and `eval doctor` print |
| `cli/product.rs` | The mode, model request and runner configuration a command makes; loading; `pack`, `inspect`, `trace` |
| `cli/run.rs`, `cli/run/slots.rs` | `RunJob`: the checks before the model loads, then the run; the slots that keep pages in input order |
| `cli/escalate.rs` | The deferred `--escalate` rereads |
| `cli/input.rs`, `cli/input/clipboard.rs` | The inputs: paths, `--list`, stdin, and the clipboard behind the `clipboard` feature |
| `cli/sink.rs` | Where each page goes: stdout, `-o`, `--output-dir` and the `--records` file, the display written before the record; the checks before the model loads (file identity); the closed-stdout error |
| `cli/lookup.rs` | The model folder lookup (the first folder that can serve the command, the folders passed over), the notes a download prints, and what `doctor` reports of both |
| `cli/fetch.rs`, `cli/fetch/store.rs`, `cli/fetch/hub.rs` | The cache folder (the file table is `published.rs`'s); the verified, resumable download; the HTTPS source behind the `download` feature |
| `cli/ui.rs`, `cli/ui/status.rs`, `cli/ui/stream.rs` | The diagnostics writer, banner and page lines; the live status line; the page text streamed to a terminal |
| `cli/eval/` | The research commands of `focr eval`: profiles, `route`, `trace`, `bench` with its telemetry, `capture-gram`, `agree` |
| `cli/files.rs`, `cli/streams.rs`, `cli/streams/raw.rs`, `cli/args/given.rs`, `cli/args/lex.rs` | The command's own files and what stdout and stderr may not be ([below](#the-commands-own-files)) |

### The command's own files

Stdout and stderr are compared with every file the command reads, loads or
writes (`cli/streams.rs`), so that no line or report lands in one. Each
path an argument or the config file names is a `files::Named`, by what the
command does with it, and what that makes the command's own is stated once,
in `Named::add`:

- the path itself, whatever is there: a file given as `--model` or
  `--output-dir` is still a file the command was pointed at;
- the held files beside `--records`, and the result beside a trace's
  `--output`;
- the page file of each input under `--output-dir`;
- every regular file directly in a model folder (`--model DIR`, else
  `./artifacts/model` and the cache folder; `eval`'s folder; the config
  file's `model`; the folder of `--model-file`), whatever its name, so that
  the files the lookup can choose, a partial download and the download lock
  are known before the lookup runs. If the folder allows opening files
  by name but denies a listing, the check uses the names the loader and
  downloader can open.

`files::named` names the parsed arguments: the images, `--list`,
`--records`, `-o`, `--output-dir`, the files of `pack` and `trace`, the
reports and images of `eval`, `--model-file`, the overlays, `--draft-head`,
the config file and, when the run reads stdin, the file stdin is.
Recognition then adds the inputs a `--list` file, stdin or the clipboard
names, with their page files (`streams::know_inputs`); every other command
has its whole set once the arguments are read.

When stderr is a regular file, `diag` holds every line in memory from the
start of `cli::main`, the parser's usage errors included (`diag::hold`). A
file of the set that is stderr drops the held lines and every later one
(`diag::seal`), and the command ends with the typed error `StderrIsOutput`:
exit 1 without a word, the refusal printed on stdout only when that is a
terminal. Once the set is complete (`streams::complete`, before the model
lookup, so that a download and the load show as they happen) the held lines
are written in order, and a command that prints on stdout (every one but
`pack`, and recognition with `-o` or `--output-dir`) refuses a stdout that
is a regular file of the set, with an `error:` line and exit 1. One
function words both refusals (`streams::refusal`) and says why the file is
the command's: one it reads or writes, a path it was given, or a file in a
model folder it may use, which the stream must leave.

Help and version write only to stdout and open no command files, even
when stderr is a file. A command that ends before its set is complete
settles at its exit
(`streams::finish`): recognition reads its `--list` files and a list on
stdin, up to 16 MiB each. A command line that did not parse is read as clap
reads it (`args::given`): `args::lex` cuts the words with `clap_lex`, the
lexer clap uses, and reads them by clap's rules, so the subcommands, the
argument each value is given to and the operands are those clap's matches
would hold, which the unit tests of `args/given.rs` check against clap;
`streams/raw.rs` names each path as the parsed command would, applies
`Named::add` with the operands as the inputs, and adds the config file the
arguments select and the model folders. The file check reuses the config
read for the error's colour, even when it came from a pipe.
An operand, or the value of an
option that names no folder, counts as itself, so a log beside a page is
none of the command's. A panic before the release settles the same way.

What stays open, each with its reason at the code:

- the files the clipboard holds are known only once a run has read it
  (`files::named`): a run that ends earlier does not read it only to
  compare, since reading waits on the display server;
- a list on stdin is read at an exit only on Unix (`streams::stdin_list`):
  elsewhere the read would move the offset that stdin shares with the
  shell;
- a list larger than 16 MiB is compared only once the run reads it
  (`streams::LIST_CAP`);
- lines held when a signal ends the command before the release are lost
  (`streams::start`): settling allocates and reads files, which a signal
  handler cannot;
- a panic while files are being added drops the held lines and its message
  (`streams::hold_panics`): what stderr is cannot be told then;
- on a line that does not parse, the words after the one clap refuses are
  read as if it were not there, with two guesses where clap's rules give no
  answer (`args::lex`): an option that no command named so far has (one
  given before its subcommand) is the first command's that has it
  (`named`), and after an operand that no positional takes no word is a
  subcommand (`walk`). Only a line that parses tells.

## Kernels: one source per operation, instantiated per ISA

Hot kernels are `#[inline(always)]` generic functions over `simd::Simd`, an
8-lane logical `f32` vector. It provides load, store, splat, add, sub, mul,
FMA, max, compare/select, exact `i8`/`i16` widening loads, and `exp`. The two
fixed reduction trees are `sum` for dots and `sum_tree` for RMS norm; RoPE
uses the pair operations `dup_even`, `dup_odd`, `swap_pairs` and `addsub`.

Each ISA gets a small entry wrapper carrying its `#[target_feature]`; NEON
needs none. Implementations share lane layouts and reduction trees, so with
the same exp choice their outputs are bitwise the `Portable` oracle on the
same inputs. Unit tests compare the fast paths against that oracle or the
scalar loop. Runtime feature detection decides dispatch once per process,
so one baseline-target binary runs everywhere.

The 16-lane AVX-512 prefill tiles are bitwise the 8-lane ones. The `gemm`
crate's FP32 prefill projections, fast mode's BF16 kernels, its INT16
panels (`panels/panel_i16.rs`) and static-shift softmax
(`attention/prefill64/bf16/static_shift.rs`), the FP32 tiles' static-shift
softmax (`attention/prefill64/static_shift.rs`, near-exact's default), and
the choice between platform and polynomial exp can change rounding; their
fidelity is token-checked. The INT16 panels' integer sums are exact, so
their VNNI, AVX2 and scalar kernels agree bitwise. See
[PORTABILITY.md](PORTABILITY.md) for ISA-specific paths and
[MODES.md](MODES.md#the-three-gated-modes) for the numerical choices, including
[fast mode's prefill kernels](MODES.md#int16-projections-and-static-softmax)
and [the FP32 tiles' static
softmax](MODES.md#static-softmax-in-the-fp32-tiles).

The FP32 tiles' static softmax shares the generic `tile_head` loop with the
online form, selected by a const softmax mode. Portable, AVX2 and NEON
instantiate the same arithmetic; the AVX-512 form uses wider QK, PV and
softmax operations. Its deployed plan labels are `avx2-static` and
`avx512-wide-static`.

It rests on the bound that fast mode's uses: the per-head RMS norms keep
every score `q · k / 8` within [-8, 8], so `exp(score)` needs no shift. The
running maximum, the block-maximum pass, the rescales of the output rows and
denominators and the separate denominator pass disappear; one pass after QK
computes each probability, zeroes the masked lanes (scores of -inf; a NaN
score stays NaN, as in the online tiles and the scalar oracle) and adds the
probability to its query's denominator in key order.

QK and PV are the online tiles' lane kernels (8 lanes, or 16 under `auto`
with AVX-512F) for every tile shape, including the short tiles that the
online tiles send through `gemm`. The 8-lane exp uses `Simd::exp_unchecked`,
`simd::exp_poly`'s operation sequence without its range checks. The 16-lane
specialization keeps that polynomial and uses `vscalefps` for its
power-of-two scale. Both forms are bitwise `exp_poly` for |score| <= 87,
whatever `ExpMode` says (the checked form had
[no measured speedup](PERFORMANCE.md#rejected-or-unadopted)).

The argument is the score itself, where the online tiles round `score - max`
first, so the two softmaxes are not bitwise equal. Scores must stay below
about 80 in magnitude, beyond which a page-long row's denominator overflows;
the norms leave a factor of ten. The 8- and 16-lane forms agree bit for bit
with each other and with a scalar oracle.

`kernels::prefill_plan` is the one predicate that decides which prefill
projection and attention kernels a body, a CPU, the backend and the
`prefill-bf16`, `prefill-projections`, `prefill-softmax` and
`prefill-softmax-fp32` knobs get; `Model::forward_layers` runs it and
`auto::Resolved` reports it. It first resolves the FP32 tiles' softmax:
`Tuning::prefill_softmax_fp32` is an `Option` whose `None`, the default
(serialized as `null`), means static for a 16-bit body and online for every
other, and whose explicit `online` or `static` applies to 16- and 8-bit
bodies alike when BF16 attention is inactive.

The static tiles then run only where the quantized panels do, for 16- and
8-bit bodies on x86 CPUs with AVX2 and FMA, outside `--backend scalar`;
exact mode's FP32 body never takes them, and aarch64's NEON plans keep the
online form; their static instantiation is currently covered by kernel
oracles rather than enabled for recognition. So near-exact plans
`avx512-wide-static` under `auto` on CPUs with AVX-512F and `avx2-static`
under `--backend avx2` or without AVX-512F, and fast mode's FP32 attention
stays `avx512-wide` or `avx2` unless asked.

BF16 attention goes to 8-bit bodies only, under `auto` on AVX512-BF16 CPUs
with `prefill-bf16` on. Traces, linear-input captures and prefills of at
most 8 rows keep the online softmax, and so does every plan with BF16
attention, including its calls that fall back to the FP32 tiles.

`prefill_plan` gives the INT16 projections to an 8-bit or 4-bit body whose
every matrix the panels hold (`QuantLinear::fits_i16_panels`: 8-bit codes in
groups of 64 or asymmetric 4-bit codes in groups of 32 repacked into signed
10-bit `[-1020, 1020]` codes per 64-input group, with or without exception
columns, whole 32-row panels and whole input groups), and keeps the FP32 panels
(`panel-avx512`, `panel-avx2`, or `panel-neon` on aarch64) otherwise.
`Model::i16_misfit` asks that of a loaded body; the plan `doctor` builds from
file headers (`ModelFacts::from_plan`) uses the same code-width, group-size
and dimension predicate with the configuration and overlay or packed metadata.
A partial overlay that leaves FP32 body matrices does not claim a uniform
quantized body. `QuantLinear::prefill` asserts that every matrix under the
INT16 projections fits them.
[MODES.md](MODES.md#exception-columns-experimental) describes how the panels
take exception columns.

## KV cache formats

The compact cache (`LayerCache::Compact`) keeps prefix keys per query head
(their spatial rotations differ), generated keys and every value per KV head,
all FP32: the reference. A [sealing prefill](#execution-order) converts each
layer's prefix into the profile's split store (`quant/kv.rs`) right after
that layer's attention: one 160-element record per KV group and position
holding the temporal key half shared by the pair, each head's spatial half
and the value, so one decode task per group streams its records
contiguously.

Records are FP32 (`split-f32`, bitwise the compact kernel), 16-bit codes
with a BF16 absmax scale per 32 values (`q16`), or 8-bit codes (`q8`);
generated positions go into 128-element tail records in the same format as
they are appended. The experiment knob `--tune kv-layers=0,3` gives the
listed layers of a `q16` or `q4r` cache `q8` records, tail included
([MODES.md](MODES.md#whole-layer-q8-in-the-q16-cache-experimental)).

The research formats `q8r` and `q4r` (`focr --kv-cache`,
`focr eval --profile`) rotate each 32-value block before quantizing:
the temporal and spatial key halves and both value halves, in prefix and
generated positions. The transform is `H D x`, where `H` is the 32 × 32
Sylvester Hadamard matrix and `D` a fixed ±1 diagonal per block kind
(`quant/rotation.rs`).
Rotation spreads an outlier channel across the block's other 31 values.
`q8r` uses `q8`'s codes and BF16 scale per 32 values; `q4r` uses 4-bit
codes (-7..=7) with the same scale.

Decode rotates queries, `(2^-5 H D q) · (H D k) = q · k`, and un-rotates
each head's output, `o = 2^-5 D H o'`, so both formats share `q8`'s kernels.
`q8r` streams 170 bytes per record. Its 32-point transforms run four times
per head, row and layer (two query halves and two output halves), four per
group for each appended position and five per record when sealing the
prefix. `q4r` takes 90 bytes per record and unpacks sign-extended nibbles via
512-bit vector shifts (`load32_wide` in `quant/kv/decode.rs`) on AVX-512 and
byte-nibble unpack to the 8-bit loads (`load8` / `load32`) on 8-lane paths. The
kernels are bitwise tested on every instruction set.

With one position chunk (`--tune split-chunks=1`), output is bitwise the
compact kernel over the dequantized rotated records and rotated query,
followed by the inverse rotation. Coded caches scan four chunks by default;
merging their partial softmaxes changes rounding. See
[MODES.md](MODES.md#rotated-kv-cache-experimental) for agreement results.
The `expanded` layout (every KV head duplicated) remains selectable.

Every non-compact profile seals prefills for single pages, fixed cohorts
and continuous batching. `Session::new` takes a `seal` flag, set when the
profile's cache is not compact and the budget allows more than one token.
With it, layer 0 reserves the prefix buffers, the other layers reserve
nothing and no layer reserves generated keys; `model/cache.rs`'s
`seal_layer` converts a layer, clears its FP32 buffers and hands them to the
next layer, so one layer's compact cache exists at a time
([PERFORMANCE.md](PERFORMANCE.md#peak-memory)). The compact `reference`
profile never seals. `focr` loads it for traces, which always run in
exact mode, so their tensors stay comparable with the recorded references.
An exact-mode `run` takes `split-f32` at every batch size, unless the
hidden `--cache-layout expanded` or `--weight-layout phase-packed` keeps
the reference profile; near-exact and fast seal in every path. Every other
profile refuses those two flags, and `--tune kv-layers` on a cache that is
not Q16 or Q4Rot (`RunnerConfig::check_layouts`). `run`, `trace`, `doctor`
and the `eval` commands that run a model ask this before the model is
looked up when the flags name the profile, and the runner asks it again of
the model it loaded, which decides alone for a `--model-file`. They ask it
with every other check of the runner configuration that needs no model in
one function, `cli::preflight::check_runner_request`: the layouts,
`RunnerConfig::validate`, the named draft head and the decode team and
prefill count against the pool. The layouts come first, so that a request
gets one message on every host. The product commands check `--drafter
head` or `both` without `--draft-head` as n-gram until the lookup has
chosen a folder, because they draft from the published head beside it
(`check_product_request`); `focr eval` has no such head and refuses the
request there, before it looks for a model. `Runner::new` keeps its own
checks as the library's guard.

## Decode machinery

Decode is memory-bound: it streams the body weights, the head and the KV
cache once per token. A spin team (`team.rs`) runs the roughly 110 short
parallel loops of a step without Rayon's wake-up latency; `tune.rs` times a
few team sizes on the first steps and keeps the smallest within 2% of the
fastest (tokens never depend on it). Automatic sizes share one pool, with
enough workers for the largest candidate and only the selected workers
participating in each parallel loop.

The screened head selects the argmax through an INT8 copy with a proven
error bound and recomputes only the rows that can win.

By default speculative decoding drafts up to four tokens and verifies them
in one multi-row step whose rows are bitwise the single-row steps;
`draft::DraftPolicy` turns drafting off while it does not
pay. Each split-cache group decodes a 32-key sub-tile once for all rows.
Under the `auto` backend on CPUs with AVX-512F and AVX-512VL besides the
8-lane kernels' AVX2, FMA and F16C (`kernels::wide_rows`, the one predicate
behind the dispatch and the plan's `wide_rows`), `quant/kv/wide.rs` runs
each row's QK and PV on 512-bit vectors that hold two 8-lane vectors, with
the 8-lane kernels' FMA chains and `Simd::sum` reduction tree, so the rows
stay bitwise the same.

Drafts come from n-gram matches in the output so far or, with
`--draft-head`, from a trained head that reads the outputs of target layers
2, 11 and 19 at every verified position (captured during the forward) and
drafts while its top token's probability is at least 0.35.

The [repetition stop](MODES.md#loops-and-the-repetition-stop) can end a
page before EOS or the output budget.

## Automatic configuration

`auto::resolve_weights` looks for the mode's
[catalog file](MODES.md#packed-model-files) in the model folder first and
maps it in place. Otherwise exact reads the FP32 checkpoint; near-exact and
fast quantize it at load. Fast mode needs the GPTQ overlay; an explicit
`--w8-artifact` always reads the checkpoint. `auto::Resolved` states
everything the runner will do: mode and profile, weights source, prefill and
decode kernels, thread plan, KV format, bytes per token, image decoder and
tuning. `focr doctor` prints it without reading tensors; every result
carries it as `plan`.

### Model lookup and download

The command line chooses the model folder before loading the weights
(`cli/lookup.rs`). `--model DIR` is used as it is, and so is the config
file's `model`, which only recognition and `doctor` read; a DIR that is a
file is refused as not a folder. With `auto`, the default, the lookup takes
the first folder that can serve the command, judged by the loader's own
checks, in this order (a folder that `--model DIR` or a `--model-file`
names gets the same two, `resolve_weights` and `check_tokenizer`, before any
weights load, through `resolve_runner_weights`; it is refused where it
stands, not passed over):

- `resolve_weights` (the mode's packed file, or the checkpoint, which is
  `model.safetensors` and its `config.json`, with the GPTQ overlay for
  fast),
- `check_tokenizer` for every command but `inspect` and `pack`
  (`tokenizer.json` and `tokenizer_config.json`, both of which the runner
  reads), and
- under `--escalate`, the rereads as the run prepares them
  (`cli/escalate.rs`, `reread_plans`): the near-exact weights and, in w4
  mode, the fast weights when the folder holds any, each with a header that
  reads and both tokenizer files where that reread takes them from.

For a runner or `doctor`, `--drafter head` and `--drafter both` without
`--draft-head` also require the mode's published head beside the weights.
W4 escalation then needs the W4 head for the first pass and the shared head
for rereads. The default drafter can use n-grams when the local head is
absent. A `--draft-head` that is not a file, or whose header the loader
would refuse (`draft_head::check_header`: the length prefix, the format
string, the layers and the window, read without the tensors), is refused
before the lookup when the run drafts from it (`--drafter head` or `both`,
which `--draft-head` alone selects), for `run`, `trace` and `doctor` (which
reports it as the reason there is no plan), so that nothing downloads for a
head that cannot load; `--drafter ngram` does not read it. The published
head that no flag names is not opened by the lookup: it is looked for with
the model files and the load reads it.

**The cache folder.** The lookup tries `./artifacts/model` first, then the
per-user cache folder. The cache serves the published model once it holds
every file the command reads at its published size. For recognition and
`doctor` those files (`fetch::files_for`) are the mode's packed file, its
draft head, `tokenizer.json` and `tokenizer_config.json`; `inspect` reads
the packed file alone and a plain `trace` the packed file and the tokenizer
(`published::files_read`). A trace with `--drafter head` or `both` and no
`--draft-head` also needs the published head. The cache check and fetch
advice use the same file list. `--escalate` adds the
near-exact packed file and draft head, and in w4 mode, whose first reread
runs in fast mode, the fast packed file too. A folder found another way
serves a w4 run without the fast file, and its rereads then go straight to
near-exact, with a note. The cache folder is
`<user cache>/falcon-ocr/<first 12 hex digits of the pinned revision>`, with
the user cache folder from `dirs::cache_dir`: `$XDG_CACHE_HOME` or `~/.cache`
on Linux, `~/Library/Caches` on macOS and the local AppData folder on
Windows.

**Passed-over folders.** A folder that exists and fails those checks for
another reason than holding no model at all is passed over, and named once
with the loader's reason: in a warning, which `-q` still shows, when the
command reads another folder, at the end of the error when none serves the
command, and in `doctor` (the row `model: passed over DIR: reason`, the JSON
field `model_lookup.passed_over`). So a stray `model.safetensors` without
its `config.json`, or a packed file without the tokenizer beside it, does
not hide the cache folder or the download.

**Named files.** With `--model-file F`, the file names the weights and its
profile decides the mode; the tokenizer comes from F's own folder when that
holds both tokenizer files, else from `./artifacts/model`, else from the
cache folder. The published head stays beside F regardless of the tokenizer
folder, and nothing downloads. With `--w8-artifact`, `--w4-artifact` or
`pack`, which read the FP32 checkpoint, only `./artifacts/model` can serve,
and nothing downloads either. `focr doctor` reports the folders looked in,
the one used and how it was found, and each of the mode's files in the cache
folder (rows, or the `model_lookup` field of its JSON report, in which a
path that is not UTF-8 is written lossily, as `src/lossy.rs` does for every
path in the report). For F, those are the files of the mode its weights
belong to, whatever cache `--kv-cache` gives the profile that runs.

**Downloading.** Only recognition downloads. When no folder serves the
request, recognition can complete a missing or partial cache if the
published files suffice. Only the files that are missing or of another size
than the published one are fetched, so a cache that holds some of them keeps
those. A download takes its final name only once its size and SHA-256
match, so the lookup judges a cached file by presence and size alone, and a
file of the right size that does not load is reported with the way to fetch
it again (see Files that do not load, below). This requires:

- a valid request without `--model-file`, `--w8-artifact` or
  `--w4-artifact`,
- a build with the downloader, and
- a platform that provides a cache directory.

The offline setting disables downloads. Recognition first checks its flags,
outputs and inputs, reading and decoding an image on stdin or the clipboard,
so that a run that cannot start downloads nothing and takes no lock; then it
downloads what the cache folder lacks; then it looks up the draft head, the
weights and the escalation plans there.

In every other case a missing model is an error that names the command to
fetch it: the `hf download … --revision … --local-dir …` command for the
published files (also at the end of a failed download, for a missing GPTQ
or QAT file, and in the library's own errors; on Unix the folder is
single-quoted, so the shell expands nothing in it, or written in the
`$'…'` form with `\xNN` escapes when it holds a byte that is not UTF-8 or
a control character, which bash, zsh and ksh read; a relative folder that
starts with `-` gets a `./`), or
`scripts/fetch_reference.py --output DIR` for the checkpoint that `pack`
and `eval` read. Recognition's error offers the checkpoint as the other way
only where a folder holding just what that script writes would serve the
run as given: not for fast mode without `--allow-rtn` (no GPTQ overlay),
w4, or a run that needs a draft head beside the weights
(`auto::checkpoint_serves` and the draft-head check). One module, `published.rs`, holds the repository, its
pinned revision, the file table and both commands. `inspect`, `pack` and
`trace` say that they do not download rather than blaming `--offline`, and
`pack` asks for the FP32 checkpoint. A folder that holds only one of the
checkpoint's two files says which, with the command that fetches both; for
fast mode without a GPTQ overlay or `--allow-rtn`, and for w4 without
`--w4-artifact`, it adds that a whole checkpoint is not enough and what the
mode needs besides (`beyond_checkpoint`, the one sentence that a complete
checkpoint without it gets too). A folder that lacks a tokenizer file says
which, with the `hf download` command for it, in a lookup, a run and
`doctor` alike (`MissingTokenizer::advice`). A message that gives a command
ends its clause with it, as the last words of the sentence, so that it pastes
as it stands; a second command follows after a `;`. A named overlay
(`--w4-artifact`, `--w8-artifact`) that is not a file is refused first, with
the same message shape for both, whatever the folder holds, and so is every
check that the flags alone decide, before the folder is looked at. A model
folder that is a file is refused as not a folder, by `focr eval` too, before
any advice that would fetch into it.

**Files that do not load.** A file of the folder the lookup chose that fails
to load (the weights, the tokenizer or the draft head, in a run or in
`doctor --load`, which loads them as a run does) names the folder, the file
and `--model DIR`: the loaders mark their errors with the file's folder
(`auto::FolderFile`), and every other error stays as it is. For a cached
file that has its published size but does not load, the error says to
delete it so that recognition downloads it again, or, when it would not
(`--offline`, or a build without the `download` feature), to fetch it again
by hand with the `hf download` command. A `--model-file` run, which never
downloads and reads only the tokenizer from the cache folder, gets the
command for the two tokenizer files.

**The transfer.** A file streams into `<name>.part` while it is hashed, and
takes its own name only once its size and SHA-256 match the table of the
eight published files (`PUBLISHED` in `published.rs`) at revision
`8a9f909dd6f7…` of `BEE-spoke-data/falcon-ocr-v1.5-cpu`. A part resumes
with a range request (a server that ignores the range restarts the file). A
failed attempt is retried after 1, 2, 4 and 8 s, at once after an attempt
that made progress, and the download gives up after five attempts in a row
without progress. Progress means the part got longer than it has ever been
in this download, so a server that ignores the range and keeps cutting the
file short does not escape the limit by restarting it.

**The lock.** An exclusive lock on `.focr-download.lock` in the folder lets
concurrent processes share it. Recognition takes it before it announces a
download in a warning that `-q` still shows: a waiting process prints a
warning too, then announces and fetches only what is still missing, and
nothing when the other process fetched it all; the wait, like the download,
stays out of the load time. A status line shows each file as a bytes bar;
elsewhere a progress line follows at most every 30 s.

**Requests and proxies.** Requests go through `ureq` with rustls and the
Mozilla root certificates bundled in the binary (`webpki-roots`; the
system's certificate store is not read, so a proxy that intercepts TLS fails
the certificate check). The download talks to one public host and its CDN
and checks every file against a pinned SHA-256, so the bundled roots are
enough; a platform verifier would add a dependency per platform and make one
command behave differently from host to host. A network that needs its own
root, or the Windows system proxy, fetches the files with the `hf download`
command that the error names. The agent is configured `https_only`, so every
request and each of the up to 10 redirects it follows must be `https://`; a
redirect to `http://` fails before any connection. It takes a proxy from the
first of `ALL_PROXY`, `all_proxy`, `HTTPS_PROXY`, `https_proxy`,
`HTTP_PROXY` and `http_proxy` whose value is a valid proxy URL (ureq's
order), and honours `NO_PROXY`. Only HTTP and HTTPS proxies are used, and
the Windows system proxy is not read.

This build has no SOCKS support and ureq would only log a warning and
connect directly, so `Hub::new` (`fetch::check_source` runs it before the
download is announced) fails when that proxy is SOCKS4, SOCKS4A, SOCKS5 or
SOCKS5h, whatever `NO_PROXY` says: the Hub redirects to a storage host that
the list need not exempt, and a request to it would go out directly. The
error names the variable, not the URL, which can hold a password, says to
set it to an HTTP proxy or unset it for the command, and ends with the
`hf download` command for the files the run needs, as every message that
says a download cannot happen does. A build without the `download` feature
runs the same lookup, and a download it would need fails saying it has no
downloader and giving the manual `hf download` command.

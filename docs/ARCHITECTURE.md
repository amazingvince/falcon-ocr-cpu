# Architecture

Status: current as of 2026-12-19.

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
Pillow decoder byte for byte. The `image` crate decodes the other
[supported formats](CLI.md#inputs). PNG keeps its source mode from the
header. GIF uses palette nearest-neighbour sampling for its first frame,
except identity grayscale palettes, which use bicubic sampling like
Pillow's grayscale mode. Other formats select their resize path from the
decoded source colour type. Partially filled GIF first frames retain the
image decoder's padding, which can differ from Pillow's palette background.
Source dimensions are checked against the 178,956,970-pixel limit before
allocating the decoded image. A build without the `turbojpeg` feature
decodes JPEG with `zune-jpeg`, which gives
the same bytes on the test fixtures and refuses arithmetic-coded files
([DEVELOPMENT.md](DEVELOPMENT.md#cargo-features)). The prompt starts at the
image class token (no BOS) and plain extraction ends at `OCR_PLAIN`.

## Execution order

```text
image file -> decode, resize, patches, tokens and positions   (preprocess/)
  (--max-dimension auto|adaptive: the router picks the first resize's cap
   from the page at 1536, or after adaptive crop, before resize   (router/))
  (--crop-margins: the first resize is cut to its content box, peeling
   narrow dark scanner bezels under adaptive routing before resize (preprocess/crop.rs))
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

`--max-dimension adaptive` extends routing to four tiers (`{768, 1024, 1280,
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
`recognize_file` reads a page from a file, `recognize_bytes` takes the same
bytes in memory, and `recognize_source` a page decoded beforehand
(`preprocess::decode_bytes`, `SourceImage::from_rgba8`); each returns an
`OcrResult` that carries its `plan`. The multi-page entry points and the
progress handle follow in [multi-page execution](#multi-page-execution).

### Multi-page execution

`Runner::recognize_files_streaming` delivers each page's result or error to
a callback in input order, as soon as that page and every earlier one are
done. Returning `ControlFlow::Break` stops the run. Pages run sequentially
or share joint decode steps up to `RunnerConfig::batch_size`; a finished
row goes to the next page (continuous batching, `runner/batch/`). Each page
keeps the output budget it would have alone.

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

The library page pipeline (`recognize_files_pipelined`,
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
reported in the decode tuning plan. Explicit `Pipeline::prefill_threads`
sizes the pool and leaves the team unlimited, so that reserve size goes
unused. Prefill outputs are independent of the pool's thread count, so the
pipeline keeps the sequential run's tokens.

Product recognition and `doctor` use batch size 1. Research commands may
select a batch size with `eval --batch-size N|auto`; library callers set
`RunnerConfig::batch_size`. Automatic sizing (`auto::auto_batch_size`)
uses the resolved model, cores and memory.

### Book records and escalation

The public `book` module retains input-list parsing, `record_line`, journal
reading and resume matching (`Existing`, `Pages`, `Run`), held-page recovery
(`Held`) and summaries for library applications. `record_line` wraps an
`OcrResult` with `path`, `page` and generation `options`, or records a page
error. This is distinct from product `--json`, which serializes only the
`OcrResult`. Product recognition does not manage journals or resume jobs.

`eval batch` uses the append-only record writer without constructing resume
provenance. It opens and validates regular records before loading the model,
using one handle for reading and appending; repairing a torn tail verifies
the existing bytes first. Streaming destinations open after loading so a
FIFO cannot hide a model error while waiting for a reader. Library
held-page appends update their digest incrementally. Their `.held.v1`
fallback preserves an unrelated or legacy
file already occupying `.held`.

`runner::escalate::Escalation` retains the library's `fast -> near-exact`
and `w4 -> fast -> near-exact` reread policies. Callers supply the runner
loaders and invoke escalation for a page. Reread results preserve the prior
attempt in `escalated_from`, include its time, and keep the earlier result
with `escalation_error` when the reread fails. The
[mode results](MODES.md#loops-and-the-repetition-stop) describe the measured
loop-reread policy. Product recognition loads one mode and does not run an
escalation pass.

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
ends in U+FFFD. An ambiguous suffix is re-decoded at doubling thresholds or
when incoming text settles it, bounding repeated decoding work. The worker
stops and joins before finishing or aborting a page's stream. It then
passes streaming forms of the clean-up that `decode`
makes, in the same order:

- removal of `<|end_of_query|>`,
- removal of `<|end_of_text|>` from that output, and
- Python's `str.strip`.

Each holds back only the tail that could still begin a stop spelling, or
whitespace that may turn out to be trailing. The chunks therefore
concatenate to exactly `OcrTokenizer::decode` of all the IDs, and the text
streamed so far is always a prefix of it, so nothing streamed is ever taken
back.

When a page ends, the command writes the rest of its final text and a
newline. Product text streams only to a terminal and only without
resolution routing, whose retries may replace an earlier attempt's text.
Pipes and `--json` receive the completed result.

## Single-image recognition

`cli/run.rs` resolves generation options and decodes exactly one input
before model lookup. It accepts a file, bytes on stdin, or a clipboard
image or copied file (`cli/input.rs`). Stdin is read once, up to
256 MiB, for `-` or implicit redirected input; it is never a path list.
A terminal, `/dev/null` or a closed stdin without another input is a usage
error. Clipboard input never reads stdin and refuses multiple copied files.
Its RGBA pixels use `SourceImage::from_rgba8`, preserving premultiplied
resizing before the alpha channel is dropped.

The command builds a batch-size-1 runner and calls `recognize_source` with
the decoded image. The result goes to stdout as text plus a newline, or
as the raw `OcrResult` object with `--json`. Shell redirection owns file
output; recognition has no journal, output directory or multi-page state.

Flag parsers and library validation share the same bounds. Cross-flag size
checks raise the typed `args::Usage`, which exits 2 like clap's errors.
A missing or undecodable image, model failure or stdout write failure exits
1 with one `error:` line. A closed stdout pipe exits 1 quietly. A regular
stderr file that collides with a command file receives no diagnostics and
exits 1 ([the command's own files](#the-commands-own-files)).

After loading, stderr shows the mode, kernel ISA, prefill threads, drafter
and load time, followed by the input and output format. The load time
covers the weights, tokenizer and draft head. It excludes the earlier
input decoding and model download. On a terminal the status line shows
download, load, prefill and decode progress. Streamed and buffered pages
clear it before writing to stdout. Both use the final `OcrResult` for the
[summary on stderr](CLI.md#diagnostics-and-exit-status).

The `error!`, `warning!`, `note!` and `detail!` macros pass a level and
text to `diag::emit`. The UI writer filters by level, adds prefixes and
colour, and suspends the status line. Product commands show details such
as the decode tuner's choices with `-v`. Research commands show details by
default. In both cases `-q` keeps only warnings and errors.

While page text streams, other diagnostics wait. Usage errors rendered by
clap go through `diag::emit_text` with their formatting already applied.

Unix signals keep their inherited dispositions. No signal handler writes to
the terminal or competes with the status worker; abrupt termination can
leave a partial status line or streamed text.

## Modules

| Module | Holds |
|---|---|
| `lib.rs`, `config.rs` | Public re-exports; `ModelConfig`, `GenerationOptions` (with `fit_budget`, `route` and `crop_margins`), `MaxDimension`, `RunnerConfig` (`Default` = automatic, `reference()` = CPU traces and numerical gates), `Backend`, `HeadMode`, `ExpMode`, `Speculation`, `Drafter`, `DecodeThreads`; `config/tuning.rs` (`Tuning`, the `--tune` knobs, with their value types `PrefillBf16`, `PrefillProjections`, `PrefillSoftmax` and `DraftKv`) |
| `auto/` | `HostInfo::detect`, `Mode`, `resolve_weights` (packed file, then checkpoint), `Resolved` (the plan a runner executes); `doctor.rs` (`doctor`: host, files, plan, load and probe) |
| `cli/` | The command line, `cli::main`, with the files [listed below](#the-command-line) |
| `bin/focr.rs`, `bin/falcon-ocr.rs` | The `focr` executable and the same program under its former name, each one call to `cli::main` |
| `diag.rs` | [Diagnostic levels](#single-image-recognition), the writer a program can install and preformatted usage errors |
| `lossy.rs` | Serializing a path with `to_string_lossy`, so that a path that is not UTF-8 does not fail a JSON report |
| `telemetry.rs` | Process-memory sampling shared by benchmark reports and Linux phase diagnostics |
| `published.rs` | The published model files: the repository, its pinned revision, the file table, which files a mode reads, and the `hf download` and `scripts/fetch_reference.py` commands every message gives |
| `preprocess/`, `tokenizer.rs`, `tokenizer/stream.rs` | Pillow-exact image preparation (`SourceImage`: one decode of a file, in-memory bytes or 8-bit RGBA pixels, the first resize at any cap; `resample.rs`: the Pillow resampling port, with 8-bit bilinear and bicubic for the router; `crop.rs`: margin crop and adaptive dark-bezel peeling; `gutter.rs`: 3-zone multi-column gutter planning); the pinned tokenizer and stop ids; `TextStream`, which turns a page's token ids into text incrementally ([progress and streaming](#progress-and-text-streaming)) |
| `router/` | [Resolution routing](#resolution-routing): 26- and 30-feature layout statistics, embedded `trees.json` and `trees_w4.json`, adaptive resolution/pruning choice and safety net |
| `model/` | `Model` (mapped weights, `Weight`, `Layer`), `body.rs` (what the prefill plan and byte budgets read about the body matrices: `body_bits`, `exception_bytes`, `i16_misfit`), `load.rs` (checkpoint and profile loaders, `MemoryReport`), `packed.rs` (kernel-ready files, including zero-copy `BF16` embeddings/head in `MixedW4`), `cache.rs` (`Session`, `LayerCache`, `seal_layer`, workspaces, `FeatureCapture`: the layer outputs a draft head reads), `fused.rs` (the fused prefill QKV row and the panel-GEMM projections), `rope.rs` (rotary factors, `split_norm_rope`), `profile.rs` (phase clocks, Linux memory samples) |
| `quant/` | `Profile { weights, kv }`, `linear.rs` (`QuantLinear`: 8/16-bit group-64 and asymmetric 4-bit group-32 codes, FP32 or BF16 scales, optional FP32 exception columns, `OnceLock`-cached INT16 prefill panels; `linear/dot.rs` its bitwise ISA-matched `1..=12`-row decode dots), `kv.rs` (the split KV cache: F32, Q16 and Q8 records, and the rotated Q8R and Q4R ones; `kv/codec.rs` its `BlockCodec` codes and scales, `kv/seal.rs` its vector/portable sealing and tail append, `kv/decode.rs` its decode attention kernels, `kv/wide.rs` the AVX-512 kernels of its verification rows, `kv/parts.rs` the chunk partition plan and per-thread scratch of multi-row decode, reserved before a decode loop), `rotation.rs` (the randomized Hadamard rotation of 32-value blocks behind Q8R and Q4R) |
| `kernels/` | `Simd` dispatch, `linear*`, `rms_norm*`, GLU; `plan.rs` (`prefill_plan` and the `PrefillPlan`, `PrefillProjection` and `PrefillAttention` it returns); `attention/` (`Geometry`, `CompactKv`, one online-softmax head, the tiled GEMM, fixed-width decode, prefill tiles and their BF16 form, online or static-shift softmax; `prefill64/span.rs`, the one `tile_span` every tile kernel uses for the keys a query tile sees); `panels/` (the shared panel-GEMM scheduler with `VectorIsa` dispatch shared with vocabulary screening across AVX-512, AVX2 and NEON, and the FP32 and INT16 micro-kernels); `exp.rs` |
| `simd.rs` | The 8-lane `Simd` trait with `Portable`, `Avx2`, `Avx2Fast` and `Neon` implementations (including `load_i4_32`, `load_u4x32` and `dot_u4g32_rows`) |
| `runner/` | `Runner` (prefill, decode, `recognize_files_adaptive`), `result.rs` (`OcrResult`, `FinishReason`, `Timings`), `single.rs` (one page from a file, in-memory bytes, a decoded `SourceImage` or an RGB buffer), `cohort.rs` (fixed-cohort batches: one prefill per page, joint decode steps), `stream.rs` (results in input order as pages finish), `batch/` (continuous batching up to `MAX_ROWS = 12` with joint speculative tree verification: the scheduler, the page feed, the rows), `pipeline.rs` (`AdaptivePipeline` and the page pipeline), `escalate.rs` (single-rung `fast -> near-exact` and two-rung `w4 -> fast -> near-exact` escalation), `generate.rs` (`Generation`: the one stop ladder and `margin64` / digit-margin probes; results), `progress.rs` (`Progress`: the count, and optionally the tap, of accepted tokens that `Generation` reports to), `speculate.rs` (draft verification) |
| `book/` | Public library helpers for input lists, per-page records, journals and resume matching (`resume.rs`), held-page recovery (`held.rs`) and summaries |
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
| `cli/args.rs` | `Cli`, the subcommands, the model, product and output flags; `parse`, which makes the checks clap cannot; `Usage`, the typed error of a problem that only a check after parsing finds (raised in `input.rs` and `run.rs`), which exits 2 as clap's errors do; `given_last`, which settles a repeated flag, or two opposite ones, by the later across a subcommand; and `given_values`, which keeps the values of `--tune` and `--keep-fp32` from both sides of a subcommand |
| `cli/run_args.rs` | `RunArgs`: the inputs and flags of recognition, with or without `run` |
| `cli/runner_args.rs` | `RunnerArgs`: the runner flags, shared with `eval` |
| `cli/config.rs` | The config file: its five keys (`model` and `offline` count only for recognition and `doctor`), the settings they make with the flags, and the report `doctor` and `eval doctor` print |
| `cli/product.rs` | The mode, model request and runner configuration a command makes; loading; `pack`, `inspect`, `trace` |
| `cli/run.rs` | `RunJob`: generation options, one decoded image, recognition and stdout text or JSON |
| `cli/input.rs`, `cli/input/clipboard.rs` | One image path, stdin bytes or one clipboard image/file behind the `clipboard` feature |
| `cli/sink.rs` | Stdout writes, the closed-pipe error and actual file-identity comparisons |
| `cli/lookup.rs` | The model folder lookup (the first folder that can serve the command, the folders passed over), the notes a download prints, and what `doctor` reports of both |
| `cli/fetch.rs`, `cli/fetch/store.rs`, `cli/fetch/hub.rs` | The cache folder (the file table is `published.rs`'s); the verified, resumable download; the HTTPS source behind the `download` feature |
| `cli/ui.rs`, `cli/ui/status.rs`, `cli/ui/stream.rs` | The diagnostics writer, banner and page lines; the live status line; the page text streamed to a terminal |
| `cli/eval/` | The research commands of `focr eval`: profiles, `route`, `trace`, `bench` with its telemetry, `capture-gram`, `agree`, and `batch` for one-load experiments |
| `cli/files.rs`, `cli/streams.rs`, `cli/streams/raw.rs`, `cli/args/given.rs`, `cli/args/lex.rs` | The command's own files and what stdout and stderr may not be ([below](#the-commands-own-files)) |

### The command's own files

`cli/files.rs` lists the image, config, model files and explicit outputs
that a command reads or writes. `cli/streams.rs` compares their actual
file identities with redirected stdout and stderr. Existing regular files
compare by device and inode on Unix, or a `same-file` handle elsewhere, so
hard links and symlinks to the same file compare equal.

Within a model folder, the set includes known loader and download names:
the published weights, draft heads and tokenizers, checkpoint files, the
default overlay, download partials and lock. Explicit model-file, head and
overlay paths are included directly. Unrelated files, such as an OCR log
beside the weights, are available for shell redirection.

Before writing diagnostics, commands compare the files they name with
regular-file stderr. A collision exits 1 without writing to stderr. The
refusal goes to stdout when stdout is a terminal. Commands
that print reports or recognized text also refuse a stdout collision.
`pack` and `trace` compare their output files with their inputs and loaded
model/config files. Research reports use `create_new` so an existing file
is not overwritten. `eval batch` appends page JSONL and refuses records
that alias an input, manifest, model, draft head, or config file. It reads
its manifest once before model loading, checking the listed paths against
stderr before using them. Even if the manifest contains invalid UTF-8, an
error is kept out of the files named by its readable lines. A missing or
unreadable manifest reports its I/O error to an unrelated log as usual.

Parser errors use the raw argument reader
(`cli/args/given.rs`, `cli/args/lex.rs`, `cli/streams/raw.rs`) to identify
files when parsing cannot complete. It includes readable entries in a
regular-file manifest but never waits for a manifest on a pipe just to
report a usage error. Help and version print to stdout
without opening command files. Copied files become known after the
clipboard is read; an earlier failure does not read the clipboard merely
to discover them.

### Threat model and non-goals

The CLI runs locally as an unprivileged user with trusted user-supplied
paths. The operating system resolves symlinks, `..`, link loops and path
errors through ordinary `std::fs` operations. There is no custom path
traversal prediction or filesystem confinement. Actual input, model,
config and output identity checks prevent accidental writes into files
the command uses; they do not defend against a hostile process changing
paths concurrently. Shell redirection happens before the command starts
and can already have truncated its destination.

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
An exact-mode `run` takes `split-f32`, unless the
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
(`check_product_request`). Profile-based `eval` commands require a named
head and refuse the request before looking for a model. `eval batch`
selects the head from its explicit model directory before applying product
request checks; it does not search for a model folder. `Runner::new` keeps
its own checks as the library's guard.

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
checks, in this order. A folder named by `--model DIR` gets the same checks
and is refused where it stands. A named `--model-file` resolves its profile
once before looking for a tokenizer folder. The lookup keeps the selected
weights plan for recognition and `doctor`, rather than resolving it again:

- `resolve_weights` (the mode's packed file, or the checkpoint, which is
  `model.safetensors` and its `config.json`, with the GPTQ overlay for
  fast),
- `check_tokenizer` for every command but `inspect` and `pack`
  (`tokenizer.json` and `tokenizer_config.json`, both of which the runner
  reads).

For a runner or `doctor`, `--drafter head` and `--drafter both` without
`--draft-head` also require the mode's published head beside the weights.
The default drafter can use n-grams when the local head is absent. A
`--draft-head` that is not a file, or whose header the loader
would refuse (`draft_head::check_header`: the length prefix, the format
string, the layers and the window, read without the tensors), is refused
before the lookup when the run drafts from it (`--drafter head` or `both`,
which `--draft-head` alone selects), for `run`, `trace` and `doctor` (which
reports it as the reason there is no plan), so that nothing downloads for a
head that cannot load; `--drafter ngram` does not read it. The published
head that no flag names is not opened by the lookup: it is looked for with
the model files and the load reads it.

**Cache contents.** The [lookup order and platform cache
paths](CLI.md#lookup) apply before loading. `fetch::files_for` and
`published::files_read` determine the files required by each command;
the cache check and fetch advice use that same list. The lookup checks
presence and published size; a download verifies the published whole-file
SHA-256. The loader applies its own validation to an existing file.

**Passed-over folders.** A folder that exists and fails those checks for
another reason than holding no model at all is passed over, and named once
with the loader's reason: in a warning, which `-q` still shows, when the
command reads another folder, at the end of the error when none serves the
command, and in `doctor` (the row `model: passed over DIR: reason`, the JSON
field `model_lookup.passed_over`). So a stray `model.safetensors` without
its `config.json`, or a packed file without the tokenizer beside it, does
not hide the cache folder or the download.

**Named files.** [Explicit model files](CLI.md#lookup) and
[overlays](CLI.md#download) disable downloading. Requests that need the
FP32 checkpoint (`pack` or a named overlay) use the explicit model folder
or `./artifacts/model`; automatic lookup excludes the cache for them.
A named weights file's profile decides the mode whose files the lookup
counts, independently of `--kv-cache`. `doctor` exposes this state in `model_lookup`: the folders
tried, the selected folder and its origin, and each required cache file.
Paths are serialized lossily through `src/lossy.rs`.

**Downloading.** Recognition checks its flags and decodes the image before
taking a download lock. The [download conditions](CLI.md#download) decide
whether `Lookup::download` can complete the cache. It fetches only missing
or wrong-sized files, preserving the rest, then selects the draft head and
weights from that folder. Publication of a verified file is described
under The transfer below.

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

//! The inputs and flags of recognition (`RunArgs`), given with or without
//! the `run` subcommand; [`parse`](super::args::parse) decides which.
use std::path::PathBuf;

use clap::Args;

use super::args::number_in;
use crate::{GenerationOptions, MaxDimension, preprocess::BlankPatchPrune};

/// The inputs and flags of `run`, and of recognition without the
/// subcommand. Help headings: Input, Output, Recognition, Long runs and
/// Performance, in that order; only Input and Output show under `-h`.
#[derive(Args)]
#[command(group(clap::ArgGroup::new("pipelined").args(["pipeline", "adaptive"]).multiple(true)))]
pub(crate) struct RunArgs {
    /// Page images (PNG or JPEG), in order; `-` reads stdin.
    ///
    /// On stdin, `-` reads one image (then the only input) or a list of
    /// image paths as --list reads. With neither images nor --list, a piped
    /// or redirected stdin is read as `-` (`focr < page.png`,
    /// `ls *.png | focr`).
    pub(crate) images: Vec<PathBuf>,
    /// Also read image paths from FILE, one per line (`-`: stdin).
    ///
    /// They come after the positional images. Whitespace around each line
    /// is trimmed, blank lines and lines starting with `#` are skipped, and
    /// relative paths resolve against the current directory.
    #[arg(long, value_name = "FILE", help_heading = "Input")]
    pub(crate) list: Option<PathBuf>,
    /// Read the image, or the image files, copied to the clipboard.
    ///
    /// The copied files' paths are the inputs, else the copied image is. It
    /// is the only input, and stdin is not read. Needs a graphical session;
    /// on Linux the clipboard is reached through X11 (XWayland on Wayland).
    #[arg(short = 'c', long, conflicts_with_all = ["images", "list"], help_heading = "Input")]
    pub(crate) clipboard: bool,
    /// Write what stdout would get to FILE instead (`-o -`: stdout).
    ///
    /// FILE is created, or replaced, when the first page is written to it;
    /// a run that writes no page leaves it as it was. Text pages are
    /// separated by a form-feed line, as on a pipe.
    #[arg(
        short = 'o',
        value_name = "FILE",
        conflicts_with = "output_dir",
        help_heading = "Output"
    )]
    pub(crate) output: Option<PathBuf>,
    /// Refused: `--output` was recognition's long name for `-o`.
    ///
    /// Recognition once had `--output FILE` for the `--records` journal,
    /// which appends, and a command copied from there would replace the
    /// journal with page text if it were `-o`. The flag exists only so that
    /// [`parse`](super::args::parse) can refuse it with a message saying
    /// which flag to use; it is hidden and never read as a value.
    #[arg(long = "output", value_name = "FILE", hide = true)]
    pub(crate) legacy_output: Option<PathBuf>,
    /// Write each page to its own file in DIR.
    ///
    /// DIR is created if missing. Each file is named after its input's file
    /// name without the extension: `<name>.txt` holds its text, or
    /// `<name>.json` its record with --json. Inputs must differ in that
    /// name: `a/p.png` and `b/p.jpg` would both write `p.txt`.
    #[arg(long, value_name = "DIR", help_heading = "Output")]
    pub(crate) output_dir: Option<PathBuf>,
    /// Output token cap [default: 8192, lowered with a warning when the
    /// page's input tokens leave less room in the 16384-token context; an
    /// explicit value that does not fit is an error].
    #[arg(
        long,
        value_name = "N",
        value_parser = number_in(GenerationOptions::NEW_TOKENS),
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) max_new_tokens: Option<usize>,
    /// Smallest side in pixels: the first resize scales a page with a
    /// side below it so that its shorter side is this, then caps its
    /// longer side at --max-dimension.
    #[arg(
        long,
        value_name = "PX",
        value_parser = number_in(GenerationOptions::MIN_DIMENSIONS),
        default_value_t = 64,
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) min_dimension: u32,
    /// Resolution cap in pixels, `auto` (standard 3-tier `{768, 1024, 1536}`
    /// router), or `adaptive` (4-tier `{768, 1024, 1280, 1536}` resolution +
    /// per-page blank-patch pruning router with crop-first scale awareness)
    /// [default: 1536, or `adaptive` under `--adaptive`].
    /// Routed pages rerun at dense 1536 on repetition or length stops.
    #[arg(
        long,
        value_name = "PX|auto|adaptive",
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) max_dimension: Option<MaxDimension>,
    /// Adaptive throughput pipeline: enables `--max-dimension adaptive`,
    /// `--crop-margins=24` (unless `--crop-margins` or `--no-crop-margins`
    /// was given), `--pipeline` overlapped prefill/decode and, unless
    /// given, `--batch-size auto` in one flag.
    #[arg(long, help_heading = "Recognition", hide_short_help = true)]
    pub(crate) adaptive: bool,
    /// Cut blank page margins after the first resize, keeping PAD pixels
    /// around the content: `--crop-margins` keeps 24, `--crop-margins=PAD`
    /// (with `=`) sets PAD. Fewer image tokens, text at the same size.
    /// Changes the model input, so off by default; each result reports
    /// its crop (docs/MODES.md).
    #[arg(
        long,
        value_name = "PAD",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "24",
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) crop_margins: Option<u32>,
    /// Disable margin cropping even when `--adaptive` is active.
    #[arg(
        long,
        conflicts_with = "crop_margins",
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) no_crop_margins: bool,
    /// Prune blank-background 16x16 patches while keeping exact 2D spatial
    /// RoPE positions: `safe`, `aggressive` or `scan-safe` (for tinted,
    /// colored or vignetted scans). Changes the model input and output,
    /// so off by default; each result reports `pruned_patches`.
    #[arg(
        long,
        value_enum,
        value_name = "KIND",
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) prune_patches: Option<BlankPatchPrune>,
    /// Also append each page's JSON record to FILE, flushed after every
    /// page, whatever stdout shows. An existing FILE must hold only
    /// records; a last record cut short by a crash is removed first.
    #[arg(long, value_name = "FILE", help_heading = "Long runs", hide_short_help = true)]
    pub(crate) records: Option<PathBuf>,
    /// Skip inputs that already have a successful record in the --records
    /// file (a page whose record was cut short by a crash runs again),
    /// and take over the finished pages that an interrupted --escalate
    /// run saved in FILE.held instead of reading them again. Inputs match
    /// records by their paths as written: `./p.png` is not `p.png`. A run
    /// that has a record of every input loads no model. It writes only the
    /// pages it reads, so it takes --output-dir, not -o.
    #[arg(long, requires = "records", help_heading = "Long runs", hide_short_help = true)]
    pub(crate) resume: bool,
    /// Go on past a page that fails: its error goes to stderr, and its
    /// {"path", "page", "error"} record to the --records file and, with
    /// --json, to stdout (a text page on a pipe or file stays as an empty
    /// page). The exit code is non-zero at the end if any page failed.
    /// Without it the run stops at the first failing page. Either way an
    /// input the run reads (any but those --resume skips) that is missing
    /// or not a PNG or JPEG stops the run before the model loads.
    #[arg(long, help_heading = "Long runs", hide_short_help = true)]
    pub(crate) keep_going: bool,
    /// Reread the pages that the repetition stop ended in fast mode with
    /// the near-exact model, loaded when first needed (the packed
    /// near-exact file, else the checkpoint). Experimental w4 mode rereads
    /// such pages, and some that end early, in fast mode first, and in
    /// near-exact mode when that reread still loops or falls short.
    #[arg(long, help_heading = "Long runs", hide_short_help = true)]
    pub(crate) escalate: bool,
    /// Read, prepare and prefill the next page while the current pages
    /// decode (tokens unchanged).
    #[arg(long, help_heading = "Performance", hide_short_help = true)]
    pub(crate) pipeline: bool,
    /// Threads that prefill the next page with --pipeline or --adaptive, at
    /// most --threads [default: --threads minus the decode team, an
    /// automatic team then taking at most half of 3 or more --threads; when
    /// that leaves fewer than 2, pages prefill between decodes instead].
    /// Given explicitly, it leaves an automatic team unlimited.
    #[arg(
        long,
        value_name = "N",
        requires = "pipelined",
        help_heading = "Performance",
        hide_short_help = true
    )]
    pub(crate) prefill_threads: Option<usize>,
}

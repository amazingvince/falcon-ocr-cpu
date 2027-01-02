//! The inputs and flags of recognition (`RunArgs`), given with or without
//! the `run` subcommand; [`parse`](super::args::parse) decides which.
use std::path::PathBuf;

use clap::Args;

use super::args::number_in;
use crate::{
    GenerationOptions, MaxDimension,
    preprocess::{BlankPatchPrune, IMAGE_FORMATS},
};

/// The input and recognition flags of `run`, and of recognition without
/// the subcommand. Only Input shows under `-h`.
#[derive(Args)]
pub(crate) struct RunArgs {
    /// The single image path or `-` for stdin.
    #[arg(
        help_heading = "Input",
        display_order = 0,
        help = format!("{IMAGE_FORMATS} (- for stdin)"),
        long_help = format!(
            "One image file, or - for stdin. Accepts {IMAGE_FORMATS}.\n\n\
             Without a path or --clipboard, piped or redirected stdin supplies the image. \
             Only the first page of a TIFF or the first frame of an animation is read."
        )
    )]
    pub(crate) image: Option<PathBuf>,
    /// Read one image or copied image file from the clipboard.
    ///
    /// Stdin is not read. Needs a graphical session; on Linux the clipboard
    /// is reached through X11 (XWayland on Wayland).
    #[arg(
        short = 'c',
        long,
        conflicts_with = "image",
        help_heading = "Input",
        display_order = 1
    )]
    pub(crate) clipboard: bool,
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
    /// Resolution cap in pixels, `auto` (learned ResRouterMLP + PatchRanker
    /// in default `unified` mode, or 3-tier `{768, 1024, 1536}` heuristic
    /// router in legacy modes), or `adaptive` (4-tier `{768, 1024, 1280, 1536}`
    /// heuristic router) [default: auto in unified mode, 1536 otherwise].
    /// Routed pages rerun at dense 1536 on repetition or length stops.
    /// `auto` and `adaptive` can change the recognized text, and they always
    /// buffer terminal output until recognition finishes.
    #[arg(
        long,
        value_name = "PX|auto|adaptive",
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) max_dimension: Option<MaxDimension>,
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
}

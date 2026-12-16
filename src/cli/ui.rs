//! The terminal side of the diagnostics ([`crate::diag`]): the display
//! flags, the writer the command line installs right after parsing them,
//! the lines it prints about the model it loaded and about each page, a
//! run's live status line ([`Status`], `status.rs`) and the page text it
//! streams to a terminal (`stream.rs`).
//!
//! The writer decides in one place whether a line's level is shown, puts
//! the `error: ` or `warning: ` label of its level before it and styles
//! its prefix. Under `-q` only errors, failed pages and warnings show; by
//! default notes too; under `-v`, and always under `focr eval`, the details
//! as well. Colour goes to stderr only and styles only a line's prefix, so
//! an uncoloured line is the line itself. Lines can be held back while a
//! page's text streams to the terminal ([`Ui::hold`], [`Ui::release`]) and
//! written through a status bar's suspend ([`Ui::set_hook`]).
use std::{
    borrow::Cow,
    ffi::OsString,
    io::Write,
    path::Path,
    sync::{Mutex, MutexGuard, OnceLock, PoisonError},
};

use anstyle::{AnsiColor, Style};
use clap::{Args, ColorChoice};

use super::{args::given_last, config::Settings};
use crate::{
    FinishReason, OcrResult, Resolved,
    config::Drafter,
    diag::{self, Level},
    kernels::{PrefillAttention, PrefillProjection},
};

mod status;
mod stream;

pub(crate) use status::{Status, Streamed};
pub(crate) use stream::{Stream, Tokens};

/// The display flags, global to every command. Help heading: Display.
#[derive(Args)]
#[command(next_help_heading = "Display")]
pub(crate) struct DisplayArgs {
    /// Colour the messages on stderr [default: auto].
    ///
    /// Colour styles the error, warning, note and tip prefixes, the
    /// banner's program name and how each page ended (done, stopped or
    /// failed), and dims a page's lines around its text on the terminal.
    /// `auto` colours when stderr is a terminal and NO_COLOR is unset. The
    /// text on stdout is never coloured.
    #[arg(long, value_enum, value_name = "WHEN", global = true)]
    pub(crate) color: Option<ColorChoice>,
    /// Print only warnings and errors on stderr.
    ///
    /// No banner, status line, page lines or summary.
    #[arg(short, long, global = true, overrides_with_all = ["verbose", "no_quiet"])]
    pub(crate) quiet: bool,
    /// Print the notes too, overriding `quiet = true` in the config file
    /// (as -v does).
    #[arg(long, global = true, overrides_with = "quiet", hide_short_help = true)]
    pub(crate) no_quiet: bool,
    /// Also print the plan and the automatic choices.
    ///
    /// The resolved plan one fact per row, and the decode threads, batch
    /// size and pipeline split the automatic configuration chose. `focr
    /// eval` always prints them.
    #[arg(short, long, global = true, overrides_with = "quiet")]
    pub(crate) verbose: bool,
}

impl DisplayArgs {
    /// Settle `-q` against `-v` and `--no-quiet` given on both sides of a
    /// subcommand of `command`, `args` being the parsed command line, as
    /// clap's overrides settle them on one side ([`given_last`]): `-q`
    /// stays when it is the last of the three, and `-v` when no `-q` comes
    /// after it. `-v` is checked even without `-q` in force: in `-v run -q
    /// --no-quiet` the later `-q` cleared it before `--no-quiet` cleared
    /// that `-q`.
    pub(crate) fn settle(&mut self, command: &clap::Command, args: &[OsString]) {
        if self.verbose {
            self.verbose = given_last(command, args, &["quiet", "verbose"]) == Some(1);
        }
        if self.quiet {
            self.quiet = given_last(command, args, &["quiet", "verbose", "no_quiet"]) == Some(0);
        }
    }

    /// Whether the command line says whether to be quiet: `-q`, or
    /// `-v` or `--no-quiet`, which clear it.
    pub(crate) fn quiet_given(&self) -> Option<bool> {
        if self.quiet {
            Some(true)
        } else if self.verbose || self.no_quiet {
            Some(false)
        } else {
            None
        }
    }
}

/// The least important level shown under `quiet` (-q or the config file)
/// and `verbose` (-v): `eval` shows every level unless quiet.
fn shown(quiet: bool, verbose: bool, eval: bool) -> Level {
    if quiet {
        Level::Warning
    } else if verbose || eval {
        Level::Detail
    } else {
        Level::Note
    }
}

/// Whether `choice` colours stderr: `auto` asks `anstream`, which honours
/// NO_COLOR and CLICOLOR and wants a terminal.
pub(crate) fn stderr_colors(choice: ColorChoice) -> bool {
    match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => {
            anstream::AutoStream::<std::io::Stderr>::choice(&std::io::stderr()) != anstream::ColorChoice::Never
        }
    }
}

/// Runs a closure that writes to stderr: a status bar's suspend, which
/// clears the bar, runs the closure and draws the bar again. The closure
/// only writes.
pub(crate) type Hook = Box<dyn Fn(&mut dyn FnMut()) + Send>;

/// The diagnostics writer the command line installs ([`install`]).
pub(crate) struct Ui {
    /// Whether prefixes are coloured.
    color: bool,
    /// The least important level shown.
    shown: Level,
    /// Where the shown lines go.
    state: Mutex<State>,
}

/// The writer's mutable part.
struct State {
    /// Stderr, or a test's buffer.
    out: Box<dyn Write + Send>,
    /// The status bar's suspend, when one is drawn.
    hook: Option<Hook>,
    /// The lines held back while a page streams, in order.
    held: Option<Vec<String>>,
}

impl State {
    /// Write `text` (whole lines) through the hook, or straight out;
    /// a write error is ignored, as stderr's always was.
    fn write(&mut self, text: &str) {
        let Self { out, hook, .. } = self;
        let mut write = || {
            let _ = out.write_all(text.as_bytes()).and_then(|()| out.flush());
        };
        match hook {
            Some(hook) => hook(&mut write),
            None => write(),
        }
    }
}

impl Ui {
    /// A writer that colours prefixes when `color`, shows levels up to
    /// `shown` and writes to `out`.
    fn new(color: bool, shown: Level, out: Box<dyn Write + Send>) -> Self {
        Self {
            color,
            shown,
            state: Mutex::new(State {
                out,
                hook: None,
                held: None,
            }),
        }
    }

    /// The writer's state; a panic elsewhere does not silence it.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether lines at `level` are shown.
    pub(crate) fn shows(&self, level: Level) -> bool {
        level <= self.shown
    }

    /// Write every line from now on through `hook` (a status bar's
    /// suspend), or straight to stderr again with `None`. Setting it waits
    /// for a line being written to finish.
    pub(crate) fn set_hook(&self, hook: Option<Hook>) {
        self.state().hook = hook;
    }

    /// Run `write`, which writes to the terminal stderr shares (a page's
    /// text on stdout), as a line is written: through the hook, so that a
    /// status bar is cleared first and drawn again after, and never in the
    /// middle of another line. `write` only writes.
    pub(crate) fn suspend(&self, write: &mut dyn FnMut()) {
        match &self.state().hook {
            Some(hook) => hook(write),
            None => write(),
        }
    }
}

impl Ui {
    /// Hold back the lines shown from now on until [`Ui::release`], so
    /// that they do not cut into a page's text streaming to the terminal.
    pub(crate) fn hold(&self) {
        self.state().held.get_or_insert_with(Vec::new);
    }

    /// Write the lines held since [`Ui::hold`], in order, and stop holding.
    pub(crate) fn release(&self) {
        let mut state = self.state();
        if let Some(lines) = state.held.take().filter(|lines| !lines.is_empty()) {
            state.write(&lines.concat());
        }
    }

    /// Write `line` as a note, all of it dim when colour is on: the header
    /// and the result line of a page whose text streams to the terminal,
    /// which should not draw the eye from the text.
    pub(crate) fn dim(&self, line: &str) {
        if !self.shows(Level::Note) {
            return;
        }
        let dim = Style::new().dimmed();
        self.put(match self.color {
            true => format!("{dim}{line}{dim:#}\n"),
            false => format!("{line}\n"),
        });
    }

    /// Write `text`, whole lines, unless lines are held back.
    fn put(&self, text: String) {
        let mut state = self.state();
        match state.held.as_mut() {
            Some(held) => held.push(text),
            None => state.write(&text),
        }
    }
}

impl diag::Writer for Ui {
    fn write(&self, level: Level, line: &str) {
        if level > self.shown {
            return;
        }
        let mut text = styled(&format!("{}{line}", level.label()), self.color).into_owned();
        text.push('\n');
        self.put(text);
    }
}

/// The installed writer.
static UI: OnceLock<Ui> = OnceLock::new();

/// Install the writer for the colour and quiet of `settings` and `-v`
/// (`verbose`) as the diagnostics writer, right after the config file is
/// read; `eval` shows every level unless quiet. A second call changes
/// nothing.
pub(crate) fn install(settings: &Settings, verbose: bool, eval: bool) {
    let ui = UI.get_or_init(|| {
        let color = stderr_colors(settings.color.value);
        let out: Box<dyn Write + Send> = if color {
            // Passes the escapes through; on an old Windows console it
            // turns them into console calls.
            Box::new(anstream::AutoStream::always(std::io::stderr()))
        } else {
            Box::new(std::io::stderr())
        };
        Ui::new(color, shown(settings.quiet.value, verbose, eval), out)
    });
    diag::set_writer(ui);
}

/// The installed writer, if the command line installed one.
pub(crate) fn installed() -> Option<&'static Ui> {
    UI.get()
}

/// The program name that starts the banner.
const PROGRAM: &str = "focr";

/// The indent that puts a row under the banner's text, after `focr  `.
const INDENT: &str = "      ";

/// The prefixes that are styled: the first that starts a line, after the
/// line's leading spaces, is styled up to its own trailing spaces, and the
/// rest of the line is not.
const PREFIXES: [(&str, Style); 8] = [
    ("error:", AnsiColor::Red.on_default().bold()),
    ("warning:", AnsiColor::Yellow.on_default().bold()),
    ("note:", Style::new().bold()),
    ("tip:", Style::new().bold()),
    // The banner's program name.
    ("focr  ", Style::new().bold()),
    // How a page ended ([`page_line`], [`single_line`]).
    ("done  ", AnsiColor::Green.on_default()),
    ("stopped  ", AnsiColor::Yellow.on_default()),
    ("failed  ", AnsiColor::Red.on_default()),
];

/// `line` with its prefix styled when `color`; without colour, `line`
/// itself.
pub(crate) fn styled(line: &str, color: bool) -> Cow<'_, str> {
    let body = line.trim_start_matches(' ');
    let prefix = PREFIXES.iter().find(|(prefix, _)| body.starts_with(prefix));
    match prefix {
        Some((prefix, style)) if color => {
            let (indent, body) = line.split_at(line.len() - body.len());
            let (head, rest) = body.split_at(prefix.trim_end().len());
            Cow::Owned(format!("{indent}{style}{head}{style:#}{rest}"))
        }
        _ => Cow::Borrowed(line),
    }
}

/// A count with thousands separators: `1,204`.
pub(crate) fn count(n: u64) -> String {
    let digits = n.to_string();
    let mut grouped = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

/// A row under the banner's text: `text` indented past `focr  `.
pub(crate) fn row(text: &str) -> String {
    format!("{INDENT}{text}")
}

/// The word a finished page is reported with, `done` when it ended at its
/// end-of-sequence token and else `stopped`, and why it stopped.
fn outcome(reason: FinishReason) -> (&'static str, Option<&'static str>) {
    match reason {
        FinishReason::Eos => ("done", None),
        FinishReason::Repetition => ("stopped", Some("repetition")),
        FinishReason::Length => ("stopped", Some("token limit")),
        FinishReason::LowConfidence => ("stopped", Some("low confidence")),
    }
}

/// What a page line says after its counts: why the page stopped, or else
/// its decode rate (its output tokens over its `decode_ms`), when it
/// decoded for any time at all.
fn reason_or_rate(result: &OcrResult) -> Option<String> {
    match outcome(result.finish_reason).1 {
        Some(reason) => Some(reason.to_owned()),
        None => (result.timings.decode_ms > 0.0).then(|| {
            format!(
                "{:.1} tok/s",
                result.output_tokens as f64 * 1000.0 / result.timings.decode_ms
            )
        }),
    }
}

/// The line of page `number` of `total` in a run of several, read from
/// `path`: `   done  1/12  1,204 tokens  58.1 s  28.3 tok/s  p001.png`,
/// `stopped  2/12  4,096 tokens  3m 12s  repetition  p002.png`, or for a
/// page that failed, with its error as the whole chain
/// ([`anyhow::Error`]'s `{:#}`) after the path: ` failed  3/12  p003.png:
/// unexpected end of file`. The word is right aligned, so the columns after
/// it line up; the path is never shortened.
pub(crate) fn page_line(
    number: usize,
    total: usize,
    path: &Path,
    result: Result<&OcrResult, &anyhow::Error>,
) -> String {
    let (word, mut counts) = match result {
        Ok(result) => (
            outcome(result.finish_reason).0,
            format!(
                "{} tokens  {}  ",
                count(result.output_tokens as u64),
                duration(result.timings.total_ms / 1000.0)
            ),
        ),
        Err(_) => ("failed", String::new()),
    };
    if let Some(tail) = result.ok().and_then(reason_or_rate) {
        counts.push_str(&tail);
        counts.push_str("  ");
    }
    let line = format!("{word:>7}  {number}/{total}  {counts}{}", path.display());
    match result {
        Ok(_) => line,
        Err(error) => format!("{line}: {error:#}"),
    }
}

/// Page `number` of `total`, read from `path`, as a line on stderr that is
/// about it names it: `page 3/12 (scans/p003.png)`, counted from 1 as the
/// page lines count ([`page_line`]); only a page's record keeps its 0-based
/// input index.
pub(crate) fn page_label(number: usize, total: usize, path: &Path) -> String {
    format!("page {number}/{total} ({})", path.display())
}

/// The header of page `number` of `total`, read from `path`, before its
/// text on the terminal, streamed or written at the page's end: `page
/// 3/12  scans/p003.png`.
pub(crate) fn page_header(number: usize, total: usize, path: &Path) -> String {
    format!("page {number}/{total}  {}", path.display())
}

/// The line of a run of one page, in place of its page line and the
/// summary: `done  1,204 tokens in 58.1 s · first token 14.2 s · 28.3
/// tok/s`, or `stopped  …` with the reason in place of the rate.
pub(crate) fn single_line(result: &OcrResult) -> String {
    // The first token comes at `time_to_first_token_ms`: for a page run on
    // its own, its image decode, preprocessing and prefill, whose last step
    // picks the first token (for a batched or pipelined page, the same
    // stages of its own, without waiting for a row or a pool).
    let mut line = format!(
        "{}  {} tokens in {} · first token {}",
        outcome(result.finish_reason).0,
        count(result.output_tokens as u64),
        duration(result.timings.total_ms / 1000.0),
        duration(result.timings.time_to_first_token_ms / 1000.0)
    );
    if let Some(tail) = reason_or_rate(result) {
        line.push_str(" · ");
        line.push_str(&tail);
    }
    line
}

/// A duration as the terminal lines print it: `41.2 s` under a minute,
/// then `12m 31s`, then `5h 03m`.
pub(crate) fn duration(seconds: f64) -> String {
    if seconds < 59.95 {
        return format!("{seconds:.1} s");
    }
    let total = seconds.round() as u64;
    if total < 3600 {
        format!("{}m {:02}s", total / 60, total % 60)
    } else {
        format!("{}h {:02}m", total / 3600, total % 3600 / 60)
    }
}

/// The line printed once a recognition run's model has loaded, all from
/// its resolved `plan`: the mode (a research run's profile), the kernels'
/// instruction set ([`kernel_family`]), the prefill threads, the drafter,
/// and the `load_seconds` the load took, in whole milliseconds under a
/// second (a memory-mapped file loads in tens of them), else as
/// [`duration`] writes it.
pub(crate) fn banner(plan: &Resolved, load_seconds: f64) -> String {
    let mode = match plan.mode {
        Some(_) => plan.mode_label(),
        None => plan.profile.label(),
    };
    let drafts = match (plan.speculation, &plan.draft_head, plan.drafter) {
        (None, ..) => "no drafts",
        (Some(_), Some(_), Drafter::Head) => "draft head",
        (Some(_), Some(_), _) => "n-gram then draft head",
        (Some(_), None, _) => "n-gram drafts",
    };
    // Rounded to whole milliseconds, 999.5 and above reads as a second.
    let loaded = if load_seconds < 0.9995 {
        format!("{:.0} ms", load_seconds * 1000.0)
    } else {
        duration(load_seconds)
    };
    format!(
        "{PROGRAM}  {mode} · {} · {} threads · {drafts} · loaded in {loaded}",
        kernel_family(plan),
        plan.threads.prefill,
    )
}

/// The widest instruction set `plan`'s kernels use: `avx512` when a
/// prefill kernel or speculation's verification rows run AVX-512 (VNNI and
/// BF16 included), else the decode kernels' (`avx2`, `neon` or `scalar`).
fn kernel_family(plan: &Resolved) -> &str {
    let projection = match plan.prefill.projection {
        PrefillProjection::PanelAvx512 | PrefillProjection::PanelI16Vnni => true,
        PrefillProjection::GemmF32
        | PrefillProjection::PanelAvx2
        | PrefillProjection::PanelNeon
        | PrefillProjection::PanelI16Avx2 => false,
    };
    let attention = match plan.prefill.attention {
        PrefillAttention::Avx512Wide
        | PrefillAttention::Avx512WideStatic
        | PrefillAttention::Bf16
        | PrefillAttention::Bf16Static => true,
        PrefillAttention::Scalar | PrefillAttention::Avx2 | PrefillAttention::Avx2Static | PrefillAttention::Neon => {
            false
        }
    };
    if projection || attention || plan.wide_rows {
        "avx512"
    } else {
        &plan.decode_isa
    }
}

/// The rows of `plan` ([`Resolved::rows`]) as lines under the banner, the
/// labels in one column.
pub(crate) fn plan_lines(plan: &Resolved) -> Vec<String> {
    let rows = plan.rows();
    let width = rows.iter().map(|row| row.label.len()).max().unwrap_or(0);
    rows.iter()
        .map(|row| format!("{INDENT}{:width$}  {}", row.label, row.value))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{auto::plan_fixtures, diag::Writer as _};

    /// A buffer that several writers share.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Shared {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    fn ui(color: bool, shown: Level) -> (Ui, Shared) {
        let out = Shared::default();
        (Ui::new(color, shown, Box::new(out.clone())), out)
    }

    /// Emit one line of every kind, at the level its call site states.
    fn every_level(ui: &Ui) {
        for (level, line) in [
            (Level::Error, "no model"),
            (Level::Warning, "page 1 stopped"),
            (Level::Failed, " failed  2/3  b.png: unreadable"),
            (Level::Note, "pages: 1 done"),
            (Level::Note, "tip: a similar subcommand exists"),
            (Level::Detail, "decode threads: 8"),
        ] {
            ui.write(level, line);
        }
    }

    #[test]
    fn the_prefix_is_styled_and_nothing_else() {
        let bold_red = "\u{1b}[1m\u{1b}[31m";
        assert_eq!(
            styled("error: no model in x", true),
            format!("{bold_red}error:\u{1b}[0m no model in x")
        );
        assert_eq!(
            styled("warning: page 3", true),
            "\u{1b}[1m\u{1b}[33mwarning:\u{1b}[0m page 3"
        );
        assert_eq!(styled("note: kept", true), "\u{1b}[1mnote:\u{1b}[0m kept");
        assert_eq!(styled("tip: try doctor", true), "\u{1b}[1mtip:\u{1b}[0m try doctor");
        assert_eq!(styled("focr  fast · avx2", true), "\u{1b}[1mfocr\u{1b}[0m  fast · avx2");
        // A line with no known prefix, or a prefix later in the line.
        assert_eq!(styled("pages: 1 done", true), "pages: 1 done");
        assert_eq!(styled("page 3: error: x", true), "page 3: error: x");
        // Without colour every line is itself, byte for byte.
        for line in [
            "error: no model",
            "warning: x",
            "note: y",
            "tip: z",
            "focr  fast",
            "pages: 1",
        ] {
            assert!(matches!(styled(line, false), Cow::Borrowed(same) if same == line));
        }
    }

    #[test]
    fn the_levels_shown_follow_the_flags() {
        let lines = |quiet, verbose, eval| {
            let (ui, out) = ui(false, shown(quiet, verbose, eval));
            every_level(&ui);
            out.text()
        };
        let errors = "error: no model\nwarning: page 1 stopped\n failed  2/3  b.png: unreadable\n";
        let notes = format!("{errors}pages: 1 done\ntip: a similar subcommand exists\n");
        let details = format!("{notes}decode threads: 8\n");
        assert_eq!(lines(false, false, false), notes);
        assert_eq!(lines(true, false, false), errors);
        assert_eq!(lines(false, true, false), details);
        // `focr eval` shows every level, and -q still silences notes there.
        assert_eq!(lines(false, false, true), details);
        assert_eq!(lines(false, true, true), details);
        assert_eq!(lines(true, false, true), errors);
    }

    #[test]
    fn the_level_labels_a_line_and_its_text_decides_nothing() {
        // The writer puts the label of the level before the bare line, which
        // `-q` keeps for an error and a warning and drops for a note.
        let (quiet, out) = ui(false, shown(true, false, false));
        quiet.write(Level::Error, "no model");
        quiet.write(Level::Warning, "page 1 stopped");
        quiet.write(Level::Failed, " failed  1/1  a.png: unreadable");
        quiet.write(Level::Note, "loaded");
        quiet.write(Level::Detail, "chose");
        assert_eq!(
            out.text(),
            "error: no model\nwarning: page 1 stopped\n failed  1/1  a.png: unreadable\n"
        );
        // A note or detail whose text spells a label is shown as the level
        // it was emitted at: hidden under `-q`, and not labelled twice.
        let (quiet, out) = ui(false, shown(true, false, false));
        quiet.write(Level::Note, "warning: spelled out");
        quiet.write(Level::Detail, "error: spelled out");
        assert_eq!(out.text(), "");
        let (default, out) = ui(false, shown(false, false, false));
        default.write(Level::Note, "note: spelled out");
        default.write(Level::Note, "warning: spelled out");
        assert_eq!(out.text(), "note: spelled out\nwarning: spelled out\n");
        // The label is styled with the colour of its level.
        let (colored, out) = ui(true, Level::Note);
        colored.write(Level::Warning, "page 1 stopped");
        assert_eq!(out.text(), "\u{1b}[1m\u{1b}[33mwarning:\u{1b}[0m page 1 stopped\n");
    }

    #[test]
    fn quiet_keeps_the_warnings_that_report_a_shortened_output_or_a_repaired_file() {
        // These call sites need a loaded model or a run, so this states the
        // level they emit at (`warning!`) to the writer: `-q` shows each
        // with its label and hides the notes beside them.
        let (quiet, out) = ui(false, shown(true, false, false));
        for line in [
            "max_new_tokens lowered to 12: 8180 input tokens leave no more room in the 8192-token context",
            "max_new_tokens lowered to 12: the longest input of 8180 tokens leaves no more room in the 8192-token \
             context",
            "book.jsonl: removed a last record cut short (14 bytes)",
        ] {
            quiet.write(Level::Warning, line);
            quiet.write(Level::Note, line);
        }
        assert_eq!(
            out.text(),
            "warning: max_new_tokens lowered to 12: 8180 input tokens leave no more room in the 8192-token context\n\
             warning: max_new_tokens lowered to 12: the longest input of 8180 tokens leaves no more room in the \
             8192-token context\n\
             warning: book.jsonl: removed a last record cut short (14 bytes)\n"
        );
    }

    #[test]
    fn colour_changes_only_the_prefixes() {
        let (plain, plain_out) = ui(false, Level::Detail);
        let (colored, colored_out) = ui(true, Level::Detail);
        every_level(&plain);
        every_level(&colored);
        let colored = colored_out.text();
        assert!(
            colored.contains("\u{1b}[1m\u{1b}[31merror:\u{1b}[0m no model\n"),
            "{colored}"
        );
        // A failed page's line is an error, whose word is red.
        assert!(
            colored.contains(" \u{1b}[31mfailed\u{1b}[0m  2/3  b.png: unreadable\n"),
            "{colored}"
        );
        let stripped = colored
            .replace("\u{1b}[1m\u{1b}[31m", "")
            .replace("\u{1b}[1m\u{1b}[33m", "")
            .replace("\u{1b}[1m", "")
            .replace("\u{1b}[31m", "")
            .replace("\u{1b}[0m", "");
        assert_eq!(stripped, plain_out.text());
    }

    #[test]
    fn held_lines_wait_for_the_release_in_order() {
        let (ui, out) = ui(false, Level::Note);
        ui.write(Level::Note, "before");
        ui.hold();
        ui.write(Level::Note, "first");
        ui.write(Level::Detail, "hidden");
        ui.hold();
        ui.write(Level::Warning, "second");
        assert_eq!(out.text(), "before\n");
        ui.release();
        assert_eq!(out.text(), "before\nfirst\nwarning: second\n");
        ui.write(Level::Note, "after");
        ui.release();
        assert_eq!(out.text(), "before\nfirst\nwarning: second\nafter\n");
    }

    #[test]
    fn lines_go_through_the_hook() {
        let (ui, out) = ui(false, Level::Note);
        let bar = out.clone();
        ui.set_hook(Some(Box::new(move |write: &mut dyn FnMut()| {
            let mut bar = bar.clone();
            bar.write_all(b"[").unwrap();
            write();
            bar.write_all(b"]").unwrap();
        })));
        ui.write(Level::Note, "one");
        ui.hold();
        ui.write(Level::Note, "two");
        ui.write(Level::Note, "three");
        ui.release();
        ui.set_hook(None);
        ui.write(Level::Note, "four");
        // The held lines go through one suspend.
        assert_eq!(out.text(), "[one\n][two\nthree\n]four\n");
    }

    #[test]
    fn a_dim_line_is_a_note_dimmed_whole() {
        let (colored, out) = ui(true, Level::Note);
        colored.dim("page 1/2  a.png");
        assert_eq!(out.text(), "\u{1b}[2mpage 1/2  a.png\u{1b}[0m\n");
        let (plain, out) = ui(false, Level::Note);
        plain.hold();
        plain.dim("held");
        assert_eq!(out.text(), "");
        plain.release();
        assert_eq!(out.text(), "held\n");
        let (quiet, out) = ui(false, Level::Warning);
        quiet.dim("hidden");
        assert_eq!(out.text(), "");
    }

    #[test]
    fn writes_beside_the_lines_go_through_the_hook_too() {
        let (ui, out) = ui(false, Level::Note);
        let bar = out.clone();
        let mut page = out.clone();
        let mut write_page = |text: &[u8]| ui.suspend(&mut || page.write_all(text).unwrap());
        write_page(b"text\n");
        ui.set_hook(Some(Box::new(move |write: &mut dyn FnMut()| {
            let mut bar = bar.clone();
            bar.write_all(b"[").unwrap();
            write();
            bar.write_all(b"]").unwrap();
        })));
        ui.write(Level::Note, "line");
        write_page(b"more\n");
        assert_eq!(out.text(), "text\n[line\n][more\n]");
    }

    /// A page of `tokens` output tokens that ended for `reason`, `total`
    /// seconds in all, `first` to its first token and `decode` decoding.
    fn page(reason: &str, tokens: usize, total: f64, first: f64, decode: f64) -> OcrResult {
        serde_json::from_value(serde_json::json!({
            "text": "x", "token_ids": [5], "finish_reason": reason, "width": 64, "height": 32,
            "input_tokens": 20, "output_tokens": tokens, "precision": "w16-body-kv-q16", "backend": "avx2",
            "mode": "near-exact", "teacher_forced": false,
            "timings": {"image_decode_ms": 0.0, "preprocessing_ms": 0.0, "prefill_ms": first * 1e3,
                        "decode_ms": decode * 1e3, "total_ms": total * 1e3, "time_to_first_token_ms": first * 1e3}
        }))
        .unwrap()
    }

    #[test]
    fn page_lines_say_how_each_page_ended() {
        let path = Path::new("scans/p001.png");
        let done = page("eos", 1_204, 58.1, 15.6, 42.5);
        assert_eq!(
            page_line(1, 12, path, Ok(&done)),
            "   done  1/12  1,204 tokens  58.1 s  28.3 tok/s  scans/p001.png"
        );
        let looped = page("repetition", 4_096, 192.0, 2.0, 190.0);
        assert_eq!(
            page_line(2, 12, Path::new("scans/p002.png"), Ok(&looped)),
            "stopped  2/12  4,096 tokens  3m 12s  repetition  scans/p002.png"
        );
        // A page that failed says why on its one line, the whole chain.
        let broken = anyhow::anyhow!("unexpected end of file").context("preparing the page");
        assert_eq!(
            page_line(3, 12, Path::new("scans/p003.png"), Err(&broken)),
            " failed  3/12  scans/p003.png: preparing the page: unexpected end of file"
        );
        let capped = page("length", 8_192, 3600.0, 1.0, 0.0);
        assert!(page_line(10, 12, path, Ok(&capped)).contains("  1h 00m  token limit  "));
        // A page that ended at its first token has no rate.
        let blank = page("eos", 1, 1.0, 1.0, 0.0);
        assert_eq!(
            page_line(4, 12, path, Ok(&blank)),
            "   done  4/12  1 tokens  1.0 s  scans/p001.png"
        );

        assert_eq!(
            single_line(&page("eos", 1_204, 58.1, 14.2, 42.5)),
            "done  1,204 tokens in 58.1 s · first token 14.2 s · 28.3 tok/s"
        );
        assert_eq!(
            single_line(&page("low_confidence", 64, 3.0, 1.2, 1.8)),
            "stopped  64 tokens in 3.0 s · first token 1.2 s · low confidence"
        );
        // The word is styled, after the alignment and before the counts.
        let unreadable = anyhow::anyhow!("unreadable");
        assert_eq!(
            styled(&page_line(3, 12, path, Err(&unreadable)), true),
            " \u{1b}[31mfailed\u{1b}[0m  3/12  scans/p001.png: unreadable"
        );
        assert_eq!(
            styled(&single_line(&done), true),
            "\u{1b}[32mdone\u{1b}[0m  1,204 tokens in 58.1 s · first token 15.6 s · 28.3 tok/s"
        );
        assert!(styled(&page_line(2, 12, path, Ok(&looped)), true).starts_with("\u{1b}[33mstopped\u{1b}[0m  2/12"));
        // A row under the banner is no page line.
        assert_eq!(styled(&row("done.png -> stdout"), true), "      done.png -> stdout");
    }

    #[test]
    fn a_failed_page_line_is_an_error_and_not_dim_among_the_dim_lines_of_a_streamed_run() {
        let path = Path::new("scans/p001.png");
        let done = page_line(1, 2, path, Ok(&page("eos", 17, 0.4, 0.1, 0.3)));
        let unreadable = anyhow::anyhow!("unreadable");
        let failed = page_line(2, 2, path, Err(&unreadable));
        // A streamed run's page lines are dim notes ([`Ui::dim`]); the failed
        // page's is written as an error: only its word is styled, in red.
        let (colored, out) = ui(true, Level::Note);
        colored.dim(&done);
        colored.write(Level::Failed, &failed);
        assert_eq!(
            out.text(),
            format!("\u{1b}[2m{done}\u{1b}[0m\n \u{1b}[31mfailed\u{1b}[0m  2/2  scans/p001.png: unreadable\n")
        );
        // Without colour the lines are themselves, and under `-q` only the
        // failure remains.
        let (plain, out) = ui(false, Level::Note);
        plain.dim(&done);
        plain.write(Level::Failed, &failed);
        assert_eq!(out.text(), format!("{done}\n{failed}\n"));
        let (quiet, out) = ui(true, Level::Warning);
        quiet.dim(&done);
        quiet.write(Level::Failed, &failed);
        assert_eq!(
            out.text(),
            " \u{1b}[31mfailed\u{1b}[0m  2/2  scans/p001.png: unreadable\n"
        );
    }

    #[test]
    fn counts_group_their_thousands() {
        for (n, expected) in [
            (0, "0"),
            (999, "999"),
            (1_000, "1,000"),
            (1_204, "1,204"),
            (123_456, "123,456"),
            (1_234_567, "1,234,567"),
        ] {
            assert_eq!(count(n), expected);
        }
    }

    #[test]
    fn durations_read_like_the_terminal_lines() {
        assert_eq!(duration(0.04), "0.0 s");
        assert_eq!(duration(2.34), "2.3 s");
        assert_eq!(duration(41.2), "41.2 s");
        assert_eq!(duration(59.96), "1m 00s");
        assert_eq!(duration(751.0), "12m 31s");
        assert_eq!(duration(3599.6), "1h 00m");
        assert_eq!(duration(18_180.0), "5h 03m");
    }

    #[test]
    fn the_banner_and_the_rows_come_from_the_plan() {
        // AVX2 decode kernels whose verification rows run AVX-512.
        let plan = plan_fixtures::near_exact_plan();
        assert_eq!(
            banner(&plan, 2.31),
            "focr  near-exact · avx512 · 16 threads · draft head · loaded in 2.3 s"
        );
        let mut w4 = plan_fixtures::w4_research_plan();
        assert_eq!(
            banner(&w4, 0.4),
            "focr  w4 [experimental] · avx2 · 8 threads · no drafts · loaded in 400 ms"
        );
        // A memory-mapped file loads in tens of milliseconds; a second is
        // where the seconds start.
        assert!(banner(&w4, 0.04).ends_with(" · loaded in 40 ms"));
        assert!(banner(&w4, 0.9996).ends_with(" · loaded in 1.0 s"));
        w4.prefill.projection = PrefillProjection::PanelI16Vnni;
        assert!(banner(&w4, 0.4).contains(" · avx512 · "));
        w4.prefill = crate::kernels::PrefillPlan {
            projection: PrefillProjection::PanelNeon,
            attention: PrefillAttention::Neon,
        };
        w4.decode_isa = "neon".to_owned();
        assert!(banner(&w4, 0.4).contains(" · neon · "));
        let mut research = plan_fixtures::near_exact_plan();
        research.mode = None;
        research.profile = crate::quant::Profile::W8_BODY_KV_Q8R;
        research.drafter = Drafter::Both;
        assert_eq!(
            banner(&research, 61.0),
            "focr  w8-body-kv-q8r · avx512 · 16 threads · n-gram then draft head · loaded in 1m 01s"
        );
        research.draft_head = None;
        assert!(banner(&research, 1.0).contains(" · n-gram drafts · "));
        assert_eq!(
            plan_lines(&plan),
            [
                "      mode             near-exact (w16-body-kv-q16)",
                "      weights          packed models/falcon-ocr-v1.5-int16-g64.safetensors",
                "      prefill          16 threads, projections panel-avx2, attention avx2-static",
                "      decode           auto {8,12,16; 6 with --pipeline} threads, avx2 kernels (avx512 decode), kv q16",
                "      head             Screened",
                "      speculation      6 drafts (min match 2), draft head models/falcon-ocr-v1.5-draft-head.safetensors",
                "      repetition stop  on",
                "      exp              Fast",
                "      batch_size       1",
            ]
        );
    }

    #[test]
    fn quiet_and_verbose_override_each_other_in_either_order() {
        let display = |args: &[&str]| {
            let (cli, _) = super::super::args::parse(args.iter().copied()).unwrap_or_else(|error| panic!("{error}"));
            (cli.display.quiet, cli.display.verbose)
        };
        assert_eq!(display(&["focr", "a.png"]), (false, false));
        assert_eq!(display(&["focr", "-q", "-v", "a.png"]), (false, true));
        assert_eq!(display(&["focr", "-v", "-q", "a.png"]), (true, false));
        assert_eq!(display(&["focr", "--quiet", "a.png", "--verbose"]), (false, true));
        // On both sides of a subcommand.
        assert_eq!(display(&["focr", "-q", "run", "-v", "a.png"]), (false, true));
        assert_eq!(display(&["focr", "-v", "run", "a.png", "-q"]), (true, false));
        assert_eq!(display(&["focr", "-v", "eval", "-q", "doctor"]), (true, false));
        assert_eq!(display(&["focr", "eval", "-q", "doctor", "-v"]), (false, true));
        assert_eq!(
            display(&["focr", "--verbose", "run", "--quiet", "a.png"]),
            (true, false)
        );
        assert_eq!(display(&["focr", "-q", "run", "-qv", "a.png"]), (false, true));
        // After `--` a `-v` is a page image.
        assert_eq!(display(&["focr", "-v", "run", "-q", "--", "-v"]), (true, false));
        // --no-quiet clears -q as -v does, and leaves -v alone.
        assert_eq!(display(&["focr", "-q", "--no-quiet", "a.png"]), (false, false));
        assert_eq!(display(&["focr", "--no-quiet", "-q", "a.png"]), (true, false));
        assert_eq!(display(&["focr", "-q", "run", "--no-quiet", "a.png"]), (false, false));
        assert_eq!(display(&["focr", "--no-quiet", "run", "-q", "a.png"]), (true, false));
        assert_eq!(
            display(&["focr", "-v", "run", "-q", "--no-quiet", "a.png"]),
            (false, false)
        );
        assert_eq!(
            display(&["focr", "-q", "run", "-v", "--no-quiet", "a.png"]),
            (false, true)
        );
        assert_eq!(display(&["focr", "--no-quiet", "-v", "doctor"]), (false, true));
    }
}

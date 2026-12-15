//! The terminal side of the diagnostics ([`crate::diag`]): the display
//! flags, the writer the command line installs right after parsing them,
//! and the lines it prints about the model it loaded.
//!
//! The writer decides in one place whether a line's level is shown and how
//! its prefix is styled. Under `-q` only errors and warnings show; by
//! default notes too; under `-v`, and always under `focr eval`, the details
//! as well. Colour goes to stderr only and styles only a line's prefix, so
//! an uncoloured line is the line itself. Lines can be held back while a
//! page's text streams to the terminal ([`Ui::hold`], [`Ui::release`]) and
//! written through a status bar's suspend ([`Ui::set_hook`]).
use std::{
    borrow::Cow,
    ffi::OsString,
    io::Write,
    sync::{Mutex, MutexGuard, OnceLock, PoisonError},
};

use anstyle::{AnsiColor, Style};
use clap::{Args, ColorChoice};

use crate::{
    Resolved,
    config::Drafter,
    diag::{self, Level},
    kernels::{PrefillAttention, PrefillProjection},
};

/// The display flags, global to every command.
#[derive(Args)]
pub(crate) struct DisplayArgs {
    /// Colour the error, warning, note and tip prefixes on stderr: `auto`
    /// when stderr is a terminal and NO_COLOR is unset, `always` or `never`.
    /// The text on stdout is never coloured.
    #[arg(
        long,
        value_enum,
        value_name = "WHEN",
        default_value_t = ColorChoice::Auto,
        global = true,
        help_heading = "Display"
    )]
    pub(crate) color: ColorChoice,
    /// Print only warnings and errors on stderr: no banner, progress or
    /// summary.
    #[arg(short, long, global = true, overrides_with = "verbose", help_heading = "Display")]
    pub(crate) quiet: bool,
    /// Also print the resolved plan, one fact per row, and what the
    /// automatic configuration chose (decode threads, batch size, pipeline
    /// split). `focr eval` always prints them.
    #[arg(short, long, global = true, overrides_with = "quiet", help_heading = "Display")]
    pub(crate) verbose: bool,
}

impl DisplayArgs {
    /// Settle `-q` and `-v` given on both sides of a subcommand, `args`
    /// being the parsed command line: the later one wins. On one side
    /// clap's override settles them, but a global flag set on each side
    /// keeps both, and clap numbers each side's arguments from zero, so
    /// only the arguments themselves tell which came last. Up to a `--`,
    /// that is the last `--quiet`, `--verbose`, or short cluster holding a
    /// `q` or a `v` (no short option of `focr` takes a value).
    pub(crate) fn settle(&mut self, args: &[OsString]) {
        if !(self.quiet && self.verbose) {
            return;
        }
        let quiet_last = args
            .iter()
            .skip(1)
            .take_while(|arg| *arg != "--")
            .filter_map(|arg| match arg.to_str()? {
                "--quiet" => Some(true),
                "--verbose" => Some(false),
                short if short.starts_with('-') && !short.starts_with("--") => {
                    short.chars().rev().find_map(|flag| match flag {
                        'q' => Some(true),
                        'v' => Some(false),
                        _ => None,
                    })
                }
                _ => None,
            })
            .last();
        match quiet_last {
            Some(true) => self.verbose = false,
            _ => self.quiet = false,
        }
    }

    /// The least important level shown: `eval` shows every level unless
    /// `-q`.
    fn shown(&self, eval: bool) -> Level {
        if self.quiet {
            Level::Warning
        } else if self.verbose || eval {
            Level::Detail
        } else {
            Level::Note
        }
    }
}

/// Whether `choice` colours stderr: `auto` asks `anstream`, which honours
/// NO_COLOR and CLICOLOR and wants a terminal.
fn stderr_colors(choice: ColorChoice) -> bool {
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
}

#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the status line and the streamed text attach here in a later commit"
    )
)]
impl Ui {
    /// Whether this writer colours stderr, for a caller that styles more
    /// than a prefix (the status line).
    pub(crate) fn color(&self) -> bool {
        self.color
    }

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

    /// Write every line from now on through `hook` (a status bar's
    /// suspend), or straight to stderr again with `None`.
    pub(crate) fn set_hook(&self, hook: Option<Hook>) {
        self.state().hook = hook;
    }
}

impl diag::Writer for Ui {
    fn write(&self, level: Level, line: &str) {
        if level > self.shown {
            return;
        }
        let mut text = styled(line, self.color).into_owned();
        text.push('\n');
        let mut state = self.state();
        match state.held.as_mut() {
            Some(held) => held.push(text),
            None => state.write(&text),
        }
    }
}

/// The installed writer.
static UI: OnceLock<Ui> = OnceLock::new();

/// Install the writer for `display` as the diagnostics writer, right after
/// parsing; `eval` shows every level unless `-q`. A second call changes
/// nothing.
pub(crate) fn install(display: &DisplayArgs, eval: bool) {
    let ui = UI.get_or_init(|| {
        let color = stderr_colors(display.color);
        let out: Box<dyn Write + Send> = if color {
            // Passes the escapes through; on an old Windows console it
            // turns them into console calls.
            Box::new(anstream::AutoStream::always(std::io::stderr()))
        } else {
            Box::new(std::io::stderr())
        };
        Ui::new(color, display.shown(eval), out)
    });
    diag::set_writer(ui);
}

/// The installed writer, if the command line installed one.
#[expect(
    dead_code,
    reason = "the status line and the streamed text attach here in a later commit"
)]
pub(crate) fn installed() -> Option<&'static Ui> {
    UI.get()
}

/// The program name that starts the banner.
const PROGRAM: &str = "focr";

/// The indent that puts a row under the banner's text, after `focr  `.
const INDENT: &str = "      ";

/// The prefixes that are styled: the first that starts a line is styled,
/// up to its trailing spaces, and the rest of the line is not.
const PREFIXES: [(&str, Style); 5] = [
    ("error:", AnsiColor::Red.on_default().bold()),
    ("warning:", AnsiColor::Yellow.on_default().bold()),
    ("note:", Style::new().bold()),
    ("tip:", Style::new().bold()),
    // The banner's program name.
    ("focr  ", Style::new().bold()),
];

/// `line` with its prefix styled when `color`; without colour, `line`
/// itself.
pub(crate) fn styled(line: &str, color: bool) -> Cow<'_, str> {
    let prefix = PREFIXES.iter().find(|(prefix, _)| line.starts_with(prefix));
    match prefix {
        Some((prefix, style)) if color => {
            let (head, rest) = line.split_at(prefix.trim_end().len());
            Cow::Owned(format!("{style}{head}{style:#}{rest}"))
        }
        _ => Cow::Borrowed(line),
    }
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
/// and the `load_seconds` the load took.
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
    format!(
        "{PROGRAM}  {mode} · {} · {} threads · {drafts} · loaded in {}",
        kernel_family(plan),
        plan.threads.prefill,
        duration(load_seconds)
    )
}

/// The widest instruction set `plan`'s kernels use: `avx512` when a
/// prefill kernel or speculation's verification rows run AVX-512 (VNNI and
/// BF16 included), else the decode kernels' (`avx2`, `neon` or `scalar`).
fn kernel_family(plan: &Resolved) -> &str {
    let projection = match plan.prefill.projection {
        PrefillProjection::PanelAvx512 | PrefillProjection::PanelI16Vnni => true,
        PrefillProjection::GemmF32 | PrefillProjection::PanelAvx2 | PrefillProjection::PanelI16Avx2 => false,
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

    /// Emit one line of every kind, as `diag::emit` classifies them.
    fn every_level(ui: &Ui) {
        for (level, line) in [
            (Level::Note, "error: no model"),
            (Level::Note, "warning: page 1 stopped"),
            (Level::Error, "page 2 (b.png) failed: unreadable"),
            (Level::Note, "pages: 1 done"),
            (Level::Note, "tip: a similar subcommand exists"),
            (Level::Detail, "decode threads: 8"),
        ] {
            ui.write(Level::of_line(level, line), line);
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
        let display = |quiet, verbose| DisplayArgs {
            color: ColorChoice::Never,
            quiet,
            verbose,
        };
        let shown = |quiet, verbose, eval| {
            let (ui, out) = ui(false, display(quiet, verbose).shown(eval));
            every_level(&ui);
            out.text()
        };
        let errors = "error: no model\nwarning: page 1 stopped\npage 2 (b.png) failed: unreadable\n";
        let notes = format!("{errors}pages: 1 done\ntip: a similar subcommand exists\n");
        let details = format!("{notes}decode threads: 8\n");
        assert_eq!(shown(false, false, false), notes);
        assert_eq!(shown(true, false, false), errors);
        assert_eq!(shown(false, true, false), details);
        // `focr eval` shows every level, and -q still silences notes there.
        assert_eq!(shown(false, false, true), details);
        assert_eq!(shown(false, true, true), details);
        assert_eq!(shown(true, false, true), errors);
    }

    #[test]
    fn colour_changes_only_the_prefixes() {
        let (plain, plain_out) = ui(false, Level::Detail);
        let (colored, colored_out) = ui(true, Level::Detail);
        assert!(colored.color() && !plain.color());
        every_level(&plain);
        every_level(&colored);
        let colored = colored_out.text();
        assert!(
            colored.contains("\u{1b}[1m\u{1b}[31merror:\u{1b}[0m no model\n"),
            "{colored}"
        );
        let stripped = colored
            .replace("\u{1b}[1m\u{1b}[31m", "")
            .replace("\u{1b}[1m\u{1b}[33m", "")
            .replace("\u{1b}[1m", "")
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
        ui.write(Level::Warning, "warning: second");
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
            "focr  w4 [experimental] · avx2 · 8 threads · no drafts · loaded in 0.4 s"
        );
        w4.prefill.projection = PrefillProjection::PanelI16Vnni;
        assert!(banner(&w4, 0.4).contains(" · avx512 · "));
        w4.prefill = crate::kernels::PrefillPlan {
            projection: PrefillProjection::PanelAvx2,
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
    }
}

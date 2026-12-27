//! A run's live status line: one line on a terminal's stderr, redrawn in
//! place, that says what the run is doing. Every diagnostic prints above it
//! (through [`Ui::set_hook`]); it is never drawn when stderr is not a
//! terminal or under `-q`, and it is cleared when the run returns.
//!
//! One thread of ours redraws it every 100 ms. It reads the phase the run
//! is in: `load` (or another fixed word), a transfer of known size (a bytes
//! bar), or an image being read, whose words come from the runner's count of
//! accepted tokens ([`Progress::tokens`]) with no hook in the library:
//!
//! ```text
//! ⠴ prefill
//! ⠴ decode · 1,204 tokens · 28.3 tok/s · 0:51
//! ```
//!
//! A page reads `prefill` until the count moves past its value when the
//! page began.
//!
//! When a run streams its text to the terminal ([`Status::stream`]), the
//! same thread writes it: while a page's text goes out the line is cleared,
//! since redrawing it would erase the text. The thread runs for the stream
//! alone when the line is not drawn.
use std::{
    borrow::Cow,
    io,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};

use super::{Stream, Ui, count, installed};
use crate::{diag::Level, runner::Progress};

/// How often the line is redrawn.
const TICK: Duration = Duration::from_millis(100);

/// The spinner's frames; the last is shown once the bar is finished, which
/// it never is while drawn.
const SPINNER: &str = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ ";

/// A run's live status line ([`Status::start`]), or nothing where it is not
/// drawn. Dropping it stops its thread and clears the line.
pub(crate) struct Status {
    /// What the drawing thread shares with the run.
    shared: Arc<Shared>,
    /// The drawing thread, while the line is drawn or text streams.
    ticker: Option<JoinHandle<()>>,
}

/// The line's state, shared with its drawing thread.
struct Shared {
    /// The installed writer, whose lines print above the bar.
    ui: Option<&'static Ui>,
    /// Whether the line is drawn at all.
    drawn: bool,
    /// The text streaming to the terminal, if it does.
    stream: Mutex<Option<Stream>>,
    /// The bar, while it is drawn.
    bar: Mutex<Option<ProgressBar>>,
    /// What the line shows.
    phase: Mutex<Phase>,
    /// Set when the drawing thread should end.
    stop: AtomicBool,
}

/// What the line shows.
enum Phase {
    /// A word or two: `load`.
    Fixed(Cow<'static, str>),
    /// A transfer of known size, drawn as a bytes bar ([`Status::bytes`]).
    Bytes,
    /// The image being read.
    Page(Page),
}

/// The image being read, as the line counts its tokens.
struct Page {
    /// The runner's count of accepted tokens.
    progress: Arc<Progress>,
    /// When the page began, and the token count then.
    began: (Instant, u64),
    /// When the line first saw a token past `began`, and the count then:
    /// where its rate counts from.
    first: Option<(Instant, u64)>,
}

impl Page {
    /// The line's words at `now`, with `tokens` accepted so far.
    fn words(&mut self, now: Instant, tokens: u64) -> String {
        let (began, start) = self.began;
        let decoded = tokens.saturating_sub(start);
        if decoded == 0 {
            return "prefill".to_owned();
        }
        let (since, counted) = *self.first.get_or_insert((now, tokens));
        let mut words = format!("decode · {} tokens", count(decoded));
        // A rate over less than a second would jump about.
        let seconds = now.duration_since(since).as_secs_f64();
        if seconds >= 1.0 {
            words.push_str(&format!(" · {:.1} tok/s", (tokens - counted) as f64 / seconds));
        }
        words.push_str(" · ");
        words.push_str(&clock(now.duration_since(began)));
        words
    }
}

/// `elapsed` as a clock reads: `0:51`, `12:31`, `1:02:03`.
fn clock(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs();
    match seconds / 3600 {
        0 => format!("{}:{:02}", seconds / 60, seconds % 60),
        hours => format!("{hours}:{:02}:{:02}", seconds / 60 % 60, seconds % 60),
    }
}

/// Lock `mutex`; a panic elsewhere does not stop the line.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    /// Write the text that streamed in since the last tick, with the line
    /// cleared, or redraw the line with the current phase's words.
    fn tick(&self) {
        let mut streaming = lock(&self.stream);
        if let Some(stream) = streaming.as_mut()
            && stream.pending()
        {
            self.clear();
            if !stream.pump()
                && self.drawn
                && let Some(words) = self.words()
            {
                self.show(spinner(), words);
            }
            return;
        }
        if !self.drawn {
            return;
        }
        let words = self.words();
        if let Some(bar) = &*lock(&self.bar) {
            redraw(bar, words);
        }
    }

    /// The current words, or none for a transfer bar.
    fn words(&self) -> Option<Cow<'static, str>> {
        match &mut *lock(&self.phase) {
            Phase::Fixed(words) => Some(words.clone()),
            Phase::Bytes => None,
            Phase::Page(page) => {
                let tokens = page.progress.tokens();
                Some(Cow::Owned(page.words(Instant::now(), tokens)))
            }
        }
    }

    /// Draw a new bar in `style` showing `words`, unless one is drawn, and
    /// print every diagnostic above it from now on.
    fn show(&self, style: ProgressStyle, words: Cow<'static, str>) -> ProgressBar {
        let mut slot = lock(&self.bar);
        if let Some(bar) = &*slot {
            bar.set_style(style);
            bar.set_message(words);
            return bar.clone();
        }
        let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::stderr_with_hz(10))
            .with_style(style)
            .with_message(words);
        if let Some(ui) = self.ui {
            let above = bar.clone();
            // The closure only writes: it runs under the bar's lock.
            ui.set_hook(Some(Box::new(move |write: &mut dyn FnMut()| above.suspend(write))));
        }
        bar.tick();
        *slot = Some(bar.clone());
        bar
    }

    /// Clear the bar, if one is drawn, after diagnostics stop going
    /// through it.
    fn clear(&self) {
        let mut slot = lock(&self.bar);
        if let Some(bar) = slot.take() {
            if let Some(ui) = self.ui {
                ui.set_hook(None);
            }
            bar.finish_and_clear();
        }
    }
}

/// Advance the spinner of `bar`, showing `words` if there are any. Setting
/// the message draws a frame of its own, so it is set only when the words
/// differ from the ones shown, and an unchanged line is drawn once per tick.
fn redraw(bar: &ProgressBar, words: Option<Cow<'static, str>>) {
    if let Some(words) = words
        && bar.message() != words
    {
        bar.set_message(words);
    }
    bar.tick();
}

/// The spinner style: the spinner, then the words.
fn spinner() -> ProgressStyle {
    ProgressStyle::with_template("{spinner} {msg}")
        .expect("the spinner template is valid")
        .tick_chars(SPINNER)
}

impl Status {
    /// Start the status line of a run, showing `load`, when stderr is a
    /// terminal and the diagnostics writer shows notes (not under `-q`);
    /// otherwise a status that draws nothing.
    pub(crate) fn start() -> Self {
        let ui = installed();
        let drawn = ui.is_some_and(|ui| ui.shows(Level::Note)) && !ProgressDrawTarget::stderr().is_hidden();
        let mut status = Self {
            shared: Arc::new(Shared {
                ui,
                drawn,
                stream: Mutex::new(None),
                bar: Mutex::new(None),
                phase: Mutex::new(Phase::Fixed(Cow::Borrowed("load"))),
                stop: AtomicBool::new(false),
            }),
            ticker: None,
        };
        if drawn {
            status.shared.show(spinner(), Cow::Borrowed("load"));
            status.tick_on();
        }
        status
    }

    /// Start the thread that redraws the line and writes the streamed text,
    /// unless it runs.
    fn tick_on(&mut self) {
        if self.ticker.is_some() {
            return;
        }
        let ticking = Arc::clone(&self.shared);
        self.ticker = std::thread::Builder::new()
            .name("focr-status".to_owned())
            .spawn(move || {
                while !ticking.stop.load(Ordering::Relaxed) {
                    ticking.tick();
                    std::thread::park_timeout(TICK);
                }
            })
            .ok();
    }

    /// Whether the line is drawn.
    pub(crate) fn drawn(&self) -> bool {
        self.shared.drawn
    }

    /// Write the image's text to the terminal as it decodes, through `stream`.
    pub(crate) fn stream(&mut self, stream: Stream) {
        *lock(&self.shared.stream) = Some(stream);
        self.tick_on();
    }

    /// Stop drawing and finish writing the image's final text.
    pub(crate) fn finish(&mut self, text: &str) -> io::Result<()> {
        self.end().map_or(Ok(()), |mut stream| stream.finish(text))
    }

    /// Stop drawing and end a streamed page that failed.
    pub(crate) fn abort(&mut self) -> io::Result<()> {
        self.end().map_or(Ok(()), |mut stream| stream.abort())
    }

    /// Join the ticker before clearing the line or writing final text.
    fn end(&mut self) -> Option<Stream> {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(ticker) = self.ticker.take() {
            ticker.thread().unpark();
            let _ = ticker.join();
        }
        self.shared.clear();
        lock(&self.shared.stream).take()
    }

    /// Show `words` with the spinner, such as `load`.
    pub(crate) fn spin(&self, words: impl Into<Cow<'static, str>>) {
        let words = words.into();
        *lock(&self.shared.phase) = Phase::Fixed(words.clone());
        if self.drawn() {
            self.shared.show(spinner(), words);
        }
    }

    /// Show a transfer of `total` bytes as a bar, with `words` before it
    /// (`download`), from position `from` (a resumed file's bytes on disk,
    /// else 0); [`Status::position`] moves it, and [`Status::spin`] returns
    /// to the spinner.
    pub(crate) fn bytes(&self, words: impl Into<Cow<'static, str>>, total: u64, from: u64) {
        *lock(&self.shared.phase) = Phase::Bytes;
        if self.drawn() {
            // Each of these setters draws a frame, so the bar keeps the
            // spinner's style until it has its length and position: a bytes
            // frame before then would read `0 B/0 B`. The jump to `from` is
            // recorded, then forgotten, so that the rate counts from there.
            let bar = self.shared.show(spinner(), words.into());
            bar.set_length(total);
            bar.set_position(from);
            bar.tick();
            bar.reset_eta();
            // Setting a style draws nothing; the tick draws the first frame.
            bar.set_style(
                ProgressStyle::with_template(
                    "{spinner} {msg} [{bar:24}] {bytes}/{total_bytes} · {bytes_per_sec} · {eta}",
                )
                .expect("the bytes template is valid")
                .tick_chars(SPINNER)
                .progress_chars("=> "),
            );
            bar.tick();
        }
    }

    /// Move a transfer's bar to `bytes`, forwards or back (a retry that
    /// starts a file again).
    pub(crate) fn position(&self, bytes: u64) {
        if let Some(bar) = &*lock(&self.shared.bar) {
            bar.set_position(bytes);
        }
    }

    /// Show the reading of one image, counted by `progress`, from now.
    pub(crate) fn page(&self, progress: Arc<Progress>) {
        let (now, tokens) = (Instant::now(), progress.tokens());
        let mut page = Page {
            progress,
            began: (now, tokens),
            first: None,
        };
        let words = page.words(now, tokens);
        *lock(&self.shared.phase) = Phase::Page(page);
        if self.drawn() {
            self.shared.show(spinner(), Cow::Owned(words));
        }
    }
}

impl Drop for Status {
    /// Stop the drawing thread, end a page's text that an error cut off,
    /// and clear the line.
    fn drop(&mut self) {
        if let Some(mut stream) = self.end() {
            stream.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(began: Instant) -> Page {
        Page {
            progress: Arc::new(Progress::counting()),
            began: (began, 100),
            first: None,
        }
    }

    #[test]
    fn a_page_reads_prefill_then_decode_with_its_rate_and_clock() {
        let began = Instant::now();
        let at = |seconds: f64| began + Duration::from_secs_f64(seconds);
        let mut one = page(began);
        assert_eq!(one.words(at(2.0), 100), "prefill");
        assert_eq!(one.words(at(14.2), 101), "decode · 1 tokens · 0:14");
        assert_eq!(one.words(at(14.9), 120), "decode · 20 tokens · 0:14");
        // 1,203 tokens since the first was seen, 36.8 s before.
        assert_eq!(one.words(at(51.0), 1_304), "decode · 1,204 tokens · 32.7 tok/s · 0:51");
    }

    /// A terminal to draw on that keeps the text of each frame drawn.
    #[derive(Clone, Debug, Default)]
    struct Screen(Arc<Mutex<(String, Vec<String>)>>);

    impl Screen {
        /// The frames drawn so far, without their padding.
        fn frames(&self) -> Vec<String> {
            lock(&self.0).1.iter().map(|frame| frame.trim().to_owned()).collect()
        }
    }

    impl indicatif::TermLike for Screen {
        fn width(&self) -> u16 {
            40
        }

        fn move_cursor_up(&self, _: usize) -> io::Result<()> {
            Ok(())
        }

        fn move_cursor_down(&self, _: usize) -> io::Result<()> {
            Ok(())
        }

        fn move_cursor_right(&self, _: usize) -> io::Result<()> {
            Ok(())
        }

        fn move_cursor_left(&self, _: usize) -> io::Result<()> {
            Ok(())
        }

        fn write_line(&self, line: &str) -> io::Result<()> {
            self.write_str(line)
        }

        fn write_str(&self, text: &str) -> io::Result<()> {
            lock(&self.0).0.push_str(text);
            Ok(())
        }

        fn clear_line(&self) -> io::Result<()> {
            Ok(())
        }

        fn flush(&self) -> io::Result<()> {
            let mut screen = lock(&self.0);
            let frame = std::mem::take(&mut screen.0);
            screen.1.push(frame);
            Ok(())
        }
    }

    #[test]
    fn the_message_is_set_only_when_the_words_change() {
        let screen = Screen::default();
        let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::term_like(Box::new(screen.clone())))
            .with_style(spinner())
            .with_message("page 1/2 · prefill");
        bar.tick();
        assert_eq!(screen.frames().len(), 1);
        // The same words: a frame per tick, so the spinner moves, and no more.
        for _ in 0..3 {
            redraw(&bar, Some(Cow::Borrowed("page 1/2 · prefill")));
        }
        let frames = screen.frames();
        assert_eq!(frames.len(), 4, "{frames:?}");
        assert!(frames.iter().all(|frame| frame.ends_with(" page 1/2 · prefill")));
        assert!(frames.windows(2).all(|pair| pair[0] != pair[1]), "{frames:?}");
        // No words (a bytes bar) is a tick alone.
        redraw(&bar, None);
        assert_eq!(screen.frames().len(), 5);
        // New words: set, and the tick that moves the spinner.
        redraw(&bar, Some(Cow::Borrowed("page 1/2 · decode · 1 tokens")));
        let frames = screen.frames();
        assert_eq!(frames.len(), 7, "{frames:?}");
        assert!(frames[6].ends_with(" page 1/2 · decode · 1 tokens"));
    }

    /// A spinner that turns into a transfer's bar draws no bytes frame
    /// before the bar has its length and position, and its first bytes
    /// frame shows the resume point at no rate: the jump there from the
    /// spinner's position is no transfer.
    #[test]
    fn a_transfer_starts_at_its_resume_point_with_no_rate_and_the_line_can_end() {
        let screen = Screen::default();
        let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::term_like(Box::new(screen.clone())))
            .with_style(spinner())
            .with_message("load");
        bar.tick();
        let mut status = Status {
            shared: Arc::new(Shared {
                ui: None,
                drawn: true,
                stream: Mutex::new(None),
                bar: Mutex::new(Some(bar)),
                phase: Mutex::new(Phase::Fixed(Cow::Borrowed("load"))),
                stop: AtomicBool::new(false),
            }),
            ticker: None,
        };
        // The spinner has been up a while before the download starts.
        std::thread::sleep(Duration::from_millis(20));
        let (total, from) = (10 << 20, 3 << 20);
        status.bytes("download", total, from);
        let frames = screen.frames();
        assert!(!frames.iter().any(|frame| frame.contains("0 B/0 B")), "{frames:?}");
        let first = frames
            .iter()
            .find(|frame| frame.contains("download ["))
            .unwrap_or_else(|| panic!("no bytes frame in {frames:?}"));
        let expected = format!(
            "{}/{} · 0 B/s",
            indicatif::HumanBytes(from),
            indicatif::HumanBytes(total)
        );
        assert!(first.contains(&expected), "{expected:?} not in {frames:?}");
        status.page(Arc::new(Progress::counting()));
        assert!(status.end().is_none());
        status.shared.tick();
        assert!(lock(&status.shared.bar).is_none(), "tick reopened a finished status");
    }

    #[test]
    fn clocks_read_minutes_then_hours() {
        assert_eq!(clock(Duration::from_secs(0)), "0:00");
        assert_eq!(clock(Duration::from_millis(51_900)), "0:51");
        assert_eq!(clock(Duration::from_secs(751)), "12:31");
        assert_eq!(clock(Duration::from_secs(3723)), "1:02:03");
    }

    #[test]
    fn a_status_off_a_terminal_draws_nothing_and_takes_every_call() {
        let status = Status::start();
        assert!(!status.drawn());
        status.spin("load");
        status.bytes("model.safetensors", 1_000, 200);
        status.position(400);
        status.position(100);
        status.page(Arc::new(Progress::counting()));
        drop(status);
    }
}

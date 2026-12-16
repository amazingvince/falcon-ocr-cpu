//! A run's live status line: one line on a terminal's stderr, redrawn in
//! place, that says what the run is doing. Every diagnostic prints above it
//! (through [`Ui::set_hook`]); it is never drawn when stderr is not a
//! terminal or under `-q`, and it is gone when the run ends, by Ctrl-C,
//! SIGTERM, SIGHUP or SIGQUIT included.
//!
//! One thread of ours redraws it every 100 ms. It reads the phase the run
//! is in: `load` (or another fixed word), a transfer of known size (a bytes
//! bar), or pages being read, whose words come from the runner's count of
//! accepted tokens ([`Progress::tokens`]) with no hook in the library:
//!
//! ```text
//! ⠴ page 3/12 · prefill
//! ⠴ page 3/12 · decode · 1,204 tokens · 28.3 tok/s · 0:51
//! ⠴ 3/12 pages · 12,345 tokens · 85.1 tok/s · 4:12
//! ```
//!
//! A page reads `prefill` until the count moves past its value when the
//! page began. When several pages decode together (batched or pipelined
//! runs), their tokens interleave, so the line shows the pages finished and
//! the run's tokens and rate instead.
//!
//! When a run streams its text to the terminal ([`Status::stream`]), the
//! same thread writes it: while a page's text goes out the line is cleared,
//! since redrawing it would erase the text, and it comes back between
//! pages. The thread runs for the stream alone when the line is not drawn.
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
    /// The text streaming to the terminal, if it does. Locked first: a
    /// tick holds it throughout, so that a page's end, which clears the
    /// bar before it writes, never meets a bar being drawn again.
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
    /// A word or two: `load`, `escalate · 3 pages`.
    Fixed(Cow<'static, str>),
    /// A transfer of known size, drawn as a bytes bar ([`Status::bytes`]).
    Bytes,
    /// Pages being read.
    Pages(Pages),
}

/// The pages of a run being read, as the line counts them.
struct Pages {
    /// The runner's count of accepted tokens.
    progress: Arc<Progress>,
    /// Pages to read.
    total: usize,
    /// Pages finished so far.
    finished: usize,
    /// Whether one page decodes at a time, so the tokens since the page
    /// began are its own.
    sequential: bool,
    /// When the current page began (the run, when pages interleave), and
    /// the token count then.
    began: (Instant, u64),
    /// When the line first saw a token past `began`, and the count then:
    /// where its rate counts from.
    first: Option<(Instant, u64)>,
}

impl Pages {
    /// The line's words at `now`, with `tokens` accepted so far.
    fn words(&mut self, now: Instant, tokens: u64) -> String {
        let (began, start) = self.began;
        let decoded = tokens.saturating_sub(start);
        let page = if self.sequential && self.total > 1 {
            format!("page {}/{} · ", (self.finished + 1).min(self.total), self.total)
        } else {
            String::new()
        };
        if decoded == 0 {
            return match self.sequential {
                true => format!("{page}prefill"),
                false => format!("{}/{} pages · prefill", self.finished, self.total),
            };
        }
        let (since, counted) = *self.first.get_or_insert((now, tokens));
        let mut words = match self.sequential {
            true => format!("{page}decode · {} tokens", count(decoded)),
            false => format!("{}/{} pages · {} tokens", self.finished, self.total, count(decoded)),
        };
        // A rate over less than a second would jump about.
        let seconds = now.duration_since(since).as_secs_f64();
        if seconds >= 1.0 {
            words.push_str(&format!(" · {:.1} tok/s", (tokens - counted) as f64 / seconds));
        }
        words.push_str(" · ");
        words.push_str(&clock(now.duration_since(began)));
        words
    }

    /// Count a finished page; in a sequential run the next page begins.
    fn finish_page(&mut self, now: Instant) {
        self.finished += 1;
        if self.sequential {
            self.began = (now, self.progress.tokens());
            self.first = None;
        }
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
    /// cleared; else redraw the line with the current phase's words,
    /// drawing it again if a page's text cleared it.
    fn tick(&self) {
        let mut streaming = lock(&self.stream);
        if let Some(stream) = streaming.as_mut()
            && stream.pending()
        {
            self.clear();
            stream.pump();
            return;
        }
        if !self.drawn {
            return;
        }
        let words = match &mut *lock(&self.phase) {
            Phase::Fixed(words) => Some(words.clone()),
            Phase::Bytes => None,
            Phase::Pages(pages) => {
                let tokens = pages.progress.tokens();
                Some(Cow::Owned(pages.words(Instant::now(), tokens)))
            }
        };
        let slot = lock(&self.bar);
        match (&*slot, words) {
            (Some(bar), words) => redraw(bar, words),
            (None, Some(words)) => {
                drop(slot);
                self.show(spinner(), words);
            }
            (None, None) => {}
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
        interrupt::drawn(true);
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
            interrupt::drawn(false);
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
            interrupt::install();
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

    /// Write the pages' text to the terminal as they decode, through
    /// `stream`; the run ends each page through what this returns, in
    /// place of writing the page to stdout.
    pub(crate) fn stream(&mut self, stream: Stream) -> Streamed {
        *lock(&self.shared.stream) = Some(stream);
        interrupt::install();
        self.tick_on();
        Streamed(Arc::clone(&self.shared))
    }

    /// Show `words` with the spinner: `load`, `escalate · 3 pages`.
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

    /// Show the reading of `total` pages, counted by `progress`, from now:
    /// page by page when `sequential` (one page decodes at a time), else
    /// as the run's pages and tokens.
    pub(crate) fn pages(&self, progress: Arc<Progress>, total: usize, sequential: bool) {
        let (now, tokens) = (Instant::now(), progress.tokens());
        let mut pages = Pages {
            progress,
            total,
            finished: 0,
            sequential,
            began: (now, tokens),
            first: None,
        };
        let words = pages.words(now, tokens);
        *lock(&self.shared.phase) = Phase::Pages(pages);
        if self.drawn() {
            self.shared.show(spinner(), Cow::Owned(words));
        }
    }

    /// Count a page as finished; in a sequential run the next one begins.
    pub(crate) fn page_finished(&self) {
        if let Phase::Pages(pages) = &mut *lock(&self.shared.phase) {
            pages.finish_page(Instant::now());
        }
    }
}

impl Drop for Status {
    /// Stop the drawing thread, end a page's text that an error cut off,
    /// and clear the line.
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(ticker) = self.ticker.take() {
            ticker.thread().unpark();
            let _ = ticker.join();
        }
        if let Some(stream) = lock(&self.shared.stream).as_mut() {
            stream.close();
        }
        self.shared.clear();
    }
}

/// How a run that streams its text ends each page ([`Status::stream`]):
/// the line is cleared, then the page's text is completed.
pub(crate) struct Streamed(Arc<Shared>);

impl Streamed {
    /// End the page whose text is `text` ([`Stream::finish`]).
    pub(crate) fn finish(&self, text: &str) -> io::Result<()> {
        self.end(|stream| stream.finish(text))
    }

    /// End a page that failed ([`Stream::abort`]).
    pub(crate) fn abort(&self) -> io::Result<()> {
        self.end(Stream::abort)
    }

    /// Run `end` on the stream with the line cleared.
    fn end(&self, end: impl FnOnce(&mut Stream) -> io::Result<()>) -> io::Result<()> {
        let mut streaming = lock(&self.0.stream);
        self.0.clear();
        streaming.as_mut().map_or(Ok(()), end)
    }
}

/// What a signal that ends the program leaves on the terminal: SIGINT
/// (Ctrl-C), SIGTERM (`kill`, `timeout`), SIGHUP (the terminal closing) or
/// SIGQUIT (Ctrl-\). Killed by one, the program runs no destructor, so a
/// drawn line would stay with the cursor at its end, and the shell's prompt
/// would follow it there, as it would follow a page's text cut off in the
/// middle of a line. A handler clears the line or ends the text's line
/// first, if the terminal takes the bytes at once (one whose output is held
/// by Ctrl-S keeps the line), then lets the signal end the program as it
/// would have (a shell reports 130, 143, 129 or 131, SIGQUIT still dumping
/// core where cores are enabled); the cursor is never hidden, so nothing
/// else needs undoing.
#[cfg(unix)]
pub(super) mod interrupt {
    use std::sync::{
        Once,
        atomic::{AtomicBool, Ordering},
    };

    /// The signals whose default action ends the program, sent to stop it.
    const SIGNALS: [libc::c_int; 4] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT];

    /// Return to the start of the line and erase it: what the handler writes
    /// over a drawn status line.
    const CLEAR_LINE: &[u8] = b"\r\x1b[2K";

    /// Whether a status line is drawn now.
    static DRAWN: AtomicBool = AtomicBool::new(false);

    /// Whether streamed text left stdout in the middle of a line.
    static MID_LINE: AtomicBool = AtomicBool::new(false);

    /// Record whether a status line is drawn now.
    pub(in super::super) fn drawn(drawn: bool) {
        DRAWN.store(drawn, Ordering::Relaxed);
    }

    /// Record whether streamed text left stdout in the middle of a line.
    pub(in super::super) fn mid_line(mid_line: bool) {
        MID_LINE.store(mid_line, Ordering::Relaxed);
    }

    /// The handler of [`SIGNALS`]: clear a drawn line or end a line of
    /// text where the descriptor takes the bytes now ([`write_if_ready`]),
    /// then end the program by `signal`, as its default action would. The
    /// clearing is best effort, so a terminal whose output is held (Ctrl-S)
    /// or a full pipe cannot keep the program alive.
    ///
    /// `errno` is not saved: the raised signal, blocked while its handler
    /// runs, ends the program as the handler returns, so the interrupted
    /// code never runs again to read it.
    extern "C" fn on_signal(signal: libc::c_int) {
        if DRAWN.load(Ordering::Relaxed) {
            write_if_ready(libc::STDERR_FILENO, CLEAR_LINE);
        }
        if MID_LINE.load(Ordering::Relaxed) {
            write_if_ready(libc::STDOUT_FILENO, b"\n");
        }
        // SAFETY: signal(2) and raise(3) are async-signal-safe.
        unsafe {
            libc::signal(signal, libc::SIG_DFL);
            libc::raise(signal);
        }
    }

    /// Write `bytes` to `fd` only if `poll(2)`, which does not wait, says
    /// it takes output now and reports no error, hang-up or closed
    /// descriptor; whether all of `bytes` was written. A terminal whose
    /// output is held (Ctrl-S, `tcflow`) and a full pipe are not ready, so
    /// the write does not block on them, and a pipe whose reader has gone
    /// reports an error, so the write does not meet `EPIPE` either. It
    /// changes nothing on the descriptor: `O_NONBLOCK` would change the
    /// open file description that the shell and other processes share.
    ///
    /// Only `poll(2)` and `write(2)`, both async-signal-safe: no
    /// allocation, lock or formatting. What remains is a narrow race:
    /// output held between the check and the write still blocks it, as
    /// does room for fewer than the few bytes written (a ready descriptor
    /// has room for at least one).
    fn write_if_ready(fd: libc::c_int, bytes: &[u8]) -> bool {
        let mut target = libc::pollfd {
            fd,
            events: libc::POLLOUT,
            revents: 0,
        };
        // SAFETY: `target` is one valid pollfd for the call to fill in, and
        // a zero timeout returns at once.
        let polled = unsafe { libc::poll(&mut target, 1, 0) };
        let ready = polled == 1
            && target.revents & libc::POLLOUT != 0
            && target.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) == 0;
        // SAFETY: `bytes` is valid for reads of its length during the call.
        ready && unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) } == bytes.len() as isize
    }

    /// Install the handler once for each of [`SIGNALS`], except one that
    /// the program started with ignored, which stays so: SIGINT in a run
    /// that a shell without job control started in the background, SIGHUP
    /// under `nohup`. The disposition is read before it is replaced, so an
    /// ignored signal is never handled, even for an instant.
    pub(in super::super) fn install() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let handler = on_signal as extern "C" fn(libc::c_int);
            for signal in SIGNALS {
                // SAFETY: an all-zero sigaction is a valid value for the
                // query to overwrite, which reads the disposition alone (a
                // null new action changes nothing); the handler only does
                // async-signal-safe work.
                unsafe {
                    let mut current: libc::sigaction = std::mem::zeroed();
                    if libc::sigaction(signal, std::ptr::null(), &mut current) == 0
                        && current.sa_sigaction != libc::SIG_IGN
                    {
                        libc::signal(signal, handler as libc::sighandler_t);
                    }
                }
            }
        });
    }

    #[cfg(test)]
    mod tests {
        #[cfg(target_os = "linux")]
        use std::os::fd::OwnedFd;
        use std::{
            io::{self, Read, Write},
            os::fd::AsRawFd,
            sync::mpsc,
            time::{Duration, Instant},
        };

        #[cfg(target_os = "linux")]
        use super::CLEAR_LINE;
        use super::write_if_ready;

        /// How long a guarded write may take before the test calls it
        /// blocked: it should return at once.
        const PATIENCE: Duration = Duration::from_secs(5);

        /// [`write_if_ready`] on a thread of its own: `None` when it has not
        /// returned within [`PATIENCE`], so a regression fails the test
        /// instead of hanging the suite.
        fn bounded(fd: libc::c_int, bytes: &'static [u8]) -> Option<bool> {
            let (sender, receiver) = mpsc::channel();
            std::thread::spawn(move || sender.send(write_if_ready(fd, bytes)));
            receiver.recv_timeout(PATIENCE).ok()
        }

        /// A new pseudo-terminal: its master and its slave.
        #[cfg(target_os = "linux")]
        fn pty() -> (OwnedFd, OwnedFd) {
            use std::{os::fd::FromRawFd, ptr};
            let (mut master, mut slave) = (-1, -1);
            // SAFETY: openpty writes two descriptors through the pointers;
            // the name, terminal settings and window size may be null.
            let status = unsafe { libc::openpty(&mut master, &mut slave, ptr::null_mut(), ptr::null(), ptr::null()) };
            assert_eq!(status, 0, "openpty: {}", io::Error::last_os_error());
            // SAFETY: both descriptors are open and owned by nothing else.
            unsafe { (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) }
        }

        /// Hold or release the output of the terminal `slave` (`tcflow`).
        #[cfg(target_os = "linux")]
        fn flow(slave: &OwnedFd, action: libc::c_int) {
            // SAFETY: `slave` is an open terminal descriptor.
            let status = unsafe { libc::tcflow(slave.as_raw_fd(), action) };
            assert_eq!(status, 0, "tcflow: {}", io::Error::last_os_error());
        }

        /// What `fd` has to read within `wait`, up to 64 bytes.
        #[cfg(target_os = "linux")]
        fn available(fd: &OwnedFd, wait: Duration) -> Vec<u8> {
            let mut target = libc::pollfd {
                fd: fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let millis = wait.as_millis().try_into().unwrap();
            // SAFETY: `target` is one valid pollfd for the call.
            if unsafe { libc::poll(&mut target, 1, millis) } != 1 {
                return Vec::new();
            }
            let mut buffer = [0; 64];
            // SAFETY: `buffer` is valid for writes of its length.
            let read = unsafe { libc::read(fd.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len()) };
            buffer[..usize::try_from(read).unwrap()].to_vec()
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn a_held_terminal_is_skipped_at_once_and_a_released_one_written() {
            let (master, slave) = pty();
            flow(&slave, libc::TCOOFF);
            let held = bounded(slave.as_raw_fd(), b"held");
            if held.is_none() {
                // Let the blocked write finish before failing.
                flow(&slave, libc::TCOON);
                panic!("the write blocked on a terminal whose output is held");
            }
            assert_eq!(held, Some(false));
            flow(&slave, libc::TCOON);
            assert_eq!(available(&master, Duration::from_millis(200)), b"");
            assert_eq!(bounded(slave.as_raw_fd(), CLEAR_LINE), Some(true));
            assert_eq!(available(&master, PATIENCE), CLEAR_LINE);
        }

        #[test]
        fn a_full_pipe_a_readerless_one_and_a_closed_descriptor_are_skipped() {
            let (mut reader, mut writer) = io::pipe().unwrap();
            let fd = writer.as_raw_fd();
            assert_eq!(bounded(fd, b"\n"), Some(true));
            let mut byte = [0];
            reader.read_exact(&mut byte).unwrap();
            assert_eq!(byte, *b"\n");
            // Fill the pipe without blocking, then make it blocking again,
            // so that a write the check let through would block.
            // SAFETY: fcntl reads and sets the flags of an open descriptor.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            // SAFETY: as above.
            assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) }, 0);
            let began = Instant::now();
            while writer.write(&[0; 4096]).is_ok() {
                assert!(began.elapsed() < PATIENCE, "the pipe never filled");
            }
            // SAFETY: as above.
            assert_eq!(unsafe { libc::fcntl(fd, libc::F_SETFL, flags) }, 0);
            assert_eq!(bounded(fd, b"\n"), Some(false));
            drop(reader);
            assert_eq!(bounded(fd, b"\n"), Some(false));
            assert_eq!(bounded(libc::c_int::MAX, b"\n"), Some(false));
        }
    }
}

/// Elsewhere Ctrl-C and the other signals end the program with the line as
/// it was drawn.
#[cfg(not(unix))]
pub(super) mod interrupt {
    /// Nothing to record.
    pub(in super::super) fn drawn(_: bool) {}

    /// Nothing to record.
    pub(in super::super) fn mid_line(_: bool) {}

    /// Nothing to install.
    pub(in super::super) fn install() {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pages(total: usize, sequential: bool, began: Instant) -> Pages {
        Pages {
            progress: Arc::new(Progress::counting()),
            total,
            finished: 0,
            sequential,
            began: (began, 100),
            first: None,
        }
    }

    #[test]
    fn a_page_reads_prefill_then_decode_with_its_rate_and_clock() {
        let began = Instant::now();
        let at = |seconds: f64| began + Duration::from_secs_f64(seconds);
        let mut one = pages(1, true, began);
        assert_eq!(one.words(at(2.0), 100), "prefill");
        assert_eq!(one.words(at(14.2), 101), "decode · 1 tokens · 0:14");
        assert_eq!(one.words(at(14.9), 120), "decode · 20 tokens · 0:14");
        // 1,203 tokens since the first was seen, 36.8 s before.
        assert_eq!(one.words(at(51.0), 1_304), "decode · 1,204 tokens · 32.7 tok/s · 0:51");
        let mut several = pages(12, true, began);
        several.finished = 2;
        assert_eq!(several.words(at(1.0), 100), "page 3/12 · prefill");
        assert_eq!(several.words(at(3.0), 103), "page 3/12 · decode · 3 tokens · 0:03");
        // Interleaved pages count the run.
        let mut batched = pages(12, false, began);
        assert_eq!(batched.words(at(1.0), 100), "0/12 pages · prefill");
        batched.finished = 3;
        batched.words(at(10.0), 200);
        assert_eq!(
            batched.words(at(252.0), 12_445),
            "3/12 pages · 12,345 tokens · 50.6 tok/s · 4:12"
        );
    }

    #[test]
    fn a_finished_page_starts_the_next_one_in_a_sequential_run() {
        let began = Instant::now();
        let mut sequential = pages(3, true, began);
        sequential.words(began + Duration::from_secs(2), 150);
        sequential.finish_page(began + Duration::from_secs(5));
        // The counting handle has accepted nothing: the next page begins at 0.
        assert_eq!(sequential.began.1, 0);
        assert!(sequential.first.is_none());
        assert_eq!(
            sequential.words(began + Duration::from_secs(6), 0),
            "page 2/3 · prefill"
        );
        let mut batched = pages(3, false, began);
        batched.finish_page(began + Duration::from_secs(5));
        assert_eq!((batched.finished, batched.began), (1, (began, 100)));
        // The page count never passes the total.
        sequential.finished = 3;
        assert_eq!(sequential.words(began, 0), "page 3/3 · prefill");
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
    fn a_transfer_starts_at_its_resume_point_with_no_rate() {
        let screen = Screen::default();
        let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::term_like(Box::new(screen.clone())))
            .with_style(spinner())
            .with_message("load");
        bar.tick();
        let status = Status {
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
        drop(status);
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
        status.pages(Arc::new(Progress::counting()), 2, true);
        status.page_finished();
        drop(status);
    }
}

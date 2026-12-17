//! A page's text written to the terminal as the page decodes. The status
//! line's thread moves the tokens the runner accepted into the stream
//! ([`Stream::pump`]), which turns them into text with [`TextStream`] and
//! writes what is final; when the page ends, [`Stream::finish`] writes what
//! the page's own text has past what was streamed, and a newline. The text
//! streamed is always a prefix of the page's text, so the terminal gets the
//! bytes a pipe gets for the page.
//!
//! From a page's first token to its end, the status line is cleared and the
//! diagnostics are held ([`Ui::hold`]), so that nothing cuts into the text;
//! they print when the page ends.
use std::{
    io::{self, Write},
    sync::Arc,
};

use anyhow::Result;

use super::{Ui, status::interrupt};
use crate::{
    diag::{self, Level},
    runner::Progress,
    tokenizer::{OcrTokenizer, TextStream},
};

/// Turns a page's token IDs into text as they come.
pub(crate) trait Decode: Send {
    /// Add `ids` to the page and append the text they made final to `out`.
    fn push(&mut self, ids: &[u32], out: &mut String) -> Result<()>;
}

/// The pinned tokenizer's incremental decoding ([`TextStream`]).
pub(crate) struct Tokens {
    /// The runner's tokenizer.
    tokenizer: OcrTokenizer,
    /// The page's decoding so far.
    stream: TextStream,
}

impl Tokens {
    /// Decode with `tokenizer`, the runner's.
    pub(crate) fn new(tokenizer: OcrTokenizer) -> Self {
        Self {
            tokenizer,
            stream: TextStream::new(),
        }
    }
}

impl Decode for Tokens {
    fn push(&mut self, ids: &[u32], out: &mut String) -> Result<()> {
        self.stream.push(&self.tokenizer, ids, out)
    }
}

/// The text of the image a run reads, streamed to the
/// terminal from the tokens a streaming [`Progress`] handle keeps.
pub(crate) struct Stream {
    /// The runner's accepted tokens.
    progress: Arc<Progress>,
    /// Tokens drained and not yet written.
    ids: Vec<u32>,
    /// What writes them.
    writer: Writer<Tokens>,
}

impl Stream {
    /// Stream the tokens `progress` keeps, decoded by `tokens`, to stdout.
    pub(crate) fn new(progress: Arc<Progress>, tokens: Tokens) -> Self {
        Self {
            progress,
            ids: Vec::new(),
            writer: Writer::new(tokens, Box::new(io::stdout()), super::installed()),
        }
    }

    /// Take the tokens accepted since the last call; whether a page's text
    /// is going out, so the status line must not be drawn.
    pub(crate) fn pending(&mut self) -> bool {
        self.progress.drain(&mut self.ids);
        if self.writer.broken {
            // Nothing streams any more: the status line takes over.
            self.ids.clear();
        }
        self.writer.open || !self.ids.is_empty()
    }

    /// Write the text the tokens taken make final, opening the page first.
    pub(crate) fn pump(&mut self) {
        self.writer.push(&self.ids);
        self.ids.clear();
    }

    /// End the page whose text is `text` ([`Writer::finish`]); its tokens
    /// not yet written are dropped, as `text` holds their text.
    pub(crate) fn finish(&mut self, text: &str) -> io::Result<()> {
        self.progress.drain(&mut self.ids);
        self.ids.clear();
        self.writer.finish(text)
    }

    /// End a page that failed ([`Writer::abort`]).
    pub(crate) fn abort(&mut self) -> io::Result<()> {
        self.progress.drain(&mut self.ids);
        self.ids.clear();
        self.writer.abort()
    }

    /// End a page cut off by the run's end (an error stopped it), so that
    /// what follows starts on a line of its own.
    pub(crate) fn close(&mut self) {
        if self.writer.open {
            let _ = self.writer.abort();
        }
    }
}

/// Writes the image's text as it decodes.
pub(crate) struct Writer<D> {
    /// The decoding.
    decode: D,
    /// Stdout, or a test's buffer.
    out: Box<dyn Write + Send>,
    /// The diagnostics writer, held while a page is open.
    ui: Option<&'static Ui>,
    /// Whether the page is open: its first tokens came and diagnostics
    /// are held.
    open: bool,
    /// Whether the page still decodes; after a decoding error its text
    /// comes at its end.
    decodes: bool,
    /// A write to `out` that failed, reported when the page ends.
    failed: Option<io::Error>,
    /// Whether a write to `out` failed: nothing streams from then on.
    broken: bool,
    /// The page's text written so far.
    streamed: String,
    /// The text of the latest tokens.
    chunk: String,
}

impl<D: Decode> Writer<D> {
    /// Write the image decoded by `decode` to `out`, holding `ui` while
    /// its text streams.
    pub(crate) fn new(decode: D, out: Box<dyn Write + Send>, ui: Option<&'static Ui>) -> Self {
        Self {
            decode,
            out,
            ui,
            open: false,
            decodes: true,
            failed: None,
            broken: false,
            streamed: String::new(),
            chunk: String::new(),
        }
    }

    /// Add `ids`, the page's next tokens: open the page if it was not, and
    /// write the text they make final.
    pub(crate) fn push(&mut self, ids: &[u32]) {
        if self.broken {
            return;
        }
        if !self.open {
            self.begin();
        }
        if ids.is_empty() || !self.decodes {
            return;
        }
        self.chunk.clear();
        if self.decode.push(ids, &mut self.chunk).is_err() {
            self.decodes = false;
            return;
        }
        let chunk = std::mem::take(&mut self.chunk);
        match self.write(&chunk) {
            Ok(()) => self.streamed.push_str(&chunk),
            Err(error) => self.failed = Some(error),
        }
        self.chunk = chunk;
        interrupt::mid_line(self.mid_line());
    }

    /// End the page whose text is `text`: write what `text` has past the
    /// text streamed, and a newline, then the diagnostics held. A failed
    /// write is the error. Should the streamed text not be the start of
    /// `text`, which [`TextStream`] rules out, a warning says so and the
    /// whole text follows.
    pub(crate) fn finish(&mut self, text: &str) -> io::Result<()> {
        if !self.open {
            self.begin();
        }
        if let Some(error) = self.failed.take() {
            self.end();
            return Err(error);
        }
        if let Some(rest) = text.strip_prefix(self.streamed.as_str()) {
            let written = self.write(rest).and_then(|()| self.write("\n"));
            self.end();
            return written;
        }
        let ended = match self.mid_line() {
            true => self.write("\n"),
            false => Ok(()),
        };
        self.end();
        let warning = "the text streamed to the terminal is not the start of the page's text; the whole text follows";
        match self.ui {
            Some(ui) => diag::Writer::write(ui, Level::Warning, warning),
            None => warning!("{warning}"),
        }
        ended.and_then(|()| self.write(text)).and_then(|()| self.write("\n"))
    }

    /// End a page that failed: a line it left open is ended, and the
    /// diagnostics held are written.
    pub(crate) fn abort(&mut self) -> io::Result<()> {
        let written = match (self.failed.take(), self.mid_line()) {
            (Some(error), _) => Err(error),
            (None, true) => self.write("\n"),
            (None, false) => Ok(()),
        };
        self.end();
        written
    }

    /// Open the page and hold the diagnostics.
    fn begin(&mut self) {
        if let Some(ui) = self.ui {
            ui.hold();
        }
        self.open = true;
    }

    /// Close the page and release its diagnostics.
    fn end(&mut self) {
        self.streamed.clear();
        self.open = false;
        interrupt::mid_line(false);
        if let Some(ui) = self.ui {
            ui.release();
        }
    }

    /// Whether the text written leaves the terminal in the middle of a
    /// line.
    fn mid_line(&self) -> bool {
        !self.streamed.is_empty() && !self.streamed.ends_with('\n')
    }

    /// Write `text` to `out` and flush it; a failure breaks the stream.
    fn write(&mut self, text: &str) -> io::Result<()> {
        let written = self.write_flushed(text);
        self.broken |= written.is_err();
        written
    }

    /// Write `text` to `out` and flush it.
    fn write_flushed(&mut self, text: &str) -> io::Result<()> {
        self.out.write_all(text.as_bytes())?;
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{Arc, Mutex},
    };

    use anyhow::bail;

    use super::*;

    /// A terminal: stdout and stderr in one buffer, as they show.
    #[derive(Clone, Default)]
    struct Screen(Arc<Mutex<Vec<u8>>>);

    impl Write for Screen {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Screen {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    /// A decoding that spells each ID as a fixed piece of text, and fails on
    /// ID 0.
    struct Script(HashMap<u32, &'static str>);

    impl Decode for Script {
        fn push(&mut self, ids: &[u32], out: &mut String) -> Result<()> {
            for id in ids {
                match self.0.get(id) {
                    Some(piece) => out.push_str(piece),
                    None => bail!("no piece for {id}"),
                }
            }
            Ok(())
        }
    }

    /// A writer onto a fresh screen, with diagnostics on the same screen.
    fn writer() -> (Writer<Script>, &'static Ui, Screen) {
        let screen = Screen::default();
        let ui: &'static Ui = Box::leak(Box::new(Ui::new(false, Level::Note, Box::new(screen.clone()))));
        let pieces = HashMap::from([(1, "Hel"), (2, "lo"), (3, ", wor"), (4, "ld"), (5, "\n12"), (6, "345")]);
        let writer = Writer::new(Script(pieces), Box::new(screen.clone()), Some(ui));
        (writer, ui, screen)
    }

    #[test]
    fn bursts_stream_the_page_and_its_end_writes_the_rest() {
        let (mut writer, ui, screen) = writer();
        writer.push(&[1, 2]);
        assert_eq!(screen.text(), "Hello");
        // Diagnostics wait for the page's end.
        diag::Writer::write(ui, Level::Note, "note: while the page streams");
        writer.push(&[3]);
        writer.push(&[]);
        assert_eq!(screen.text(), "Hello, wor");
        // The page ends mid-burst: tokens 4 to 6 were never pushed, and its
        // text gives the rest.
        let text = "Hello, world\n12345";
        writer.finish(text).unwrap();
        assert_eq!(screen.text(), format!("{text}\nnote: while the page streams\n"));
    }

    #[test]
    fn a_page_finished_before_the_first_tick_writes_all_its_text() {
        let (mut writer, _, screen) = writer();
        // A page whose tokens all came before the stream saw any.
        writer.finish("Hello, world").unwrap();
        assert_eq!(screen.text(), "Hello, world\n");
    }

    #[test]
    fn a_text_that_does_not_start_with_the_streamed_text_follows_whole() {
        let (mut writer, _, screen) = writer();
        writer.push(&[1, 2]);
        writer.finish("Goodbye").unwrap();
        assert_eq!(
            screen.text(),
            "Hello\nwarning: the text streamed to the terminal is not the start of the page's text; the \
             whole text follows\nGoodbye\n"
        );
        assert!(!writer.open);
    }

    #[test]
    fn a_decoding_error_stops_the_stream_and_the_page_end_writes_the_rest() {
        let (mut writer, _, screen) = writer();
        writer.push(&[1]);
        writer.push(&[0, 2]);
        writer.push(&[3]);
        assert_eq!(screen.text(), "Hel");
        writer.finish("Hello, world").unwrap();
        assert_eq!(screen.text(), "Hello, world\n");
    }

    #[test]
    fn a_failed_page_ends_its_line_and_releases_the_diagnostics() {
        let (mut writer, ui, screen) = writer();
        writer.push(&[1, 2]);
        diag::Writer::write(ui, Level::Error, "out of memory");
        writer.abort().unwrap();
        assert_eq!(screen.text(), "Hello\nerror: out of memory\n");
    }

    #[test]
    fn a_failed_write_is_the_error_of_the_page_end() {
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut writer = Writer::new(Script(HashMap::from([(1, "x")])), Box::new(Closed), None);
        writer.push(&[1]);
        let error = writer.finish("x").unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
        // Nothing streams after: no page opens to hold the diagnostics.
        writer.push(&[1]);
        assert!(writer.broken && !writer.open);
    }
}

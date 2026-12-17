//! Page text streamed as tokens arrive.
//!
//! [`TextStream`] turns a page's generated IDs into chunks of text whose
//! concatenation is [`OcrTokenizer::decode`] of all the IDs, and the text
//! streamed so far is always a prefix of that result.
//!
//! The pinned tokenizer has one decoder, ByteLevel. It maps every token to
//! bytes on its own, special tokens included (they are kept, and each maps
//! to its own spelling), and converts the concatenated bytes to text with
//! one lossy UTF-8 pass (`String::from_utf8_lossy`), inserting nothing
//! between tokens. A lossy pass decides each character or invalid sequence
//! from at most one byte past it, and turns an unfinished character at the
//! end into one trailing U+FFFD. So when the raw decoding of IDs `a` does not
//! end in U+FFFD, the raw decoding of `a ++ b` is that of `a` followed by
//! that of `b`. The stream keeps a window of IDs while its text ends in
//! U+FFFD. It tries the full window again when it doubles in size or when
//! a new burst decodes to nonempty text that does not end in U+FFFD.
//!
//! Released text then passes the clean-up of [`OcrTokenizer::decode`] in its
//! order: one removal per stop-token spelling, each working on the output of
//! the one before and holding back the longest tail that could begin its
//! spelling, then the Python `str.strip`, which drops leading whitespace and
//! holds each whitespace run until another character follows it.

use super::{OcrTokenizer, STOP_SPELLINGS, python_whitespace};
use anyhow::Result;

/// Incremental [`OcrTokenizer::decode`] of one page at a time.
///
/// Push a page's generated IDs in bursts of any size, then call
/// [`TextStream::finish`]. The text appended by all the calls equals `decode`
/// of every ID, and the text appended so far is always a prefix of it, so
/// nothing streamed is ever taken back. `finish` resets the stream for the
/// next page.
#[derive(Clone, Debug, Default)]
pub struct TextStream {
    /// IDs whose raw text ends in U+FFFD, which later bytes may change.
    window: Vec<u32>,
    /// Next window length to try if a new burst also ends in U+FFFD.
    retry_at: usize,
    /// One removal per entry of [`STOP_SPELLINGS`], in that order.
    stops: [Removal; STOP_SPELLINGS.len()],
    /// The page's leading and trailing whitespace trim.
    strip: Strip,
    /// Text between the filters, kept to reuse the allocations.
    scratch: [String; 2],
}

impl TextStream {
    /// Create an empty stream, ready for a page.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `ids` to the page and append the text they made final to `out`.
    /// Bytes of an unfinished character, a tail that could begin a stop-token
    /// spelling and trailing whitespace wait for the IDs that settle them.
    pub fn push(&mut self, tokenizer: &OcrTokenizer, ids: &[u32], out: &mut String) -> Result<()> {
        self.push_with(|window| tokenizer.decode_raw(window), ids, out)
    }

    /// Append the rest of the page's text to `out` and reset the stream for
    /// the next page, which it also does when decoding fails.
    pub fn finish(&mut self, tokenizer: &OcrTokenizer, out: &mut String) -> Result<()> {
        self.finish_with(|window| tokenizer.decode_raw(window), out)
    }

    /// [`TextStream::push`] over any raw decoding.
    fn push_with(&mut self, decode: impl Fn(&[u32]) -> Result<String>, ids: &[u32], out: &mut String) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let pending = self.window.len();
        self.window.extend_from_slice(ids);
        if pending != 0 && self.window.len() < self.retry_at {
            let new = decode(ids)?;
            if new.is_empty() || new.ends_with(char::REPLACEMENT_CHARACTER) {
                return Ok(());
            }
        }
        let raw = decode(&self.window)?;
        if raw.ends_with(char::REPLACEMENT_CHARACTER) {
            // Looking only at each new burst between retries keeps decoding
            // work linear even if the output keeps ending in invalid bytes.
            self.retry_at = self.window.len().saturating_mul(2);
        } else {
            self.window.clear();
            self.filter(&raw, false, out);
        }
        Ok(())
    }

    /// [`TextStream::finish`] over any raw decoding.
    fn finish_with(&mut self, decode: impl FnOnce(&[u32]) -> Result<String>, out: &mut String) -> Result<()> {
        let raw = if self.window.is_empty() {
            Ok(String::new())
        } else {
            decode(&self.window)
        };
        self.window.clear();
        match raw {
            Ok(raw) => {
                self.filter(&raw, true, out);
                Ok(())
            }
            Err(error) => {
                *self = Self::default();
                Err(error)
            }
        }
    }

    /// Pass released raw text through the clean-up into `out`. With `last`,
    /// release what the filters hold back and reset them.
    fn filter(&mut self, raw: &str, last: bool, out: &mut String) {
        let [text, next] = &mut self.scratch;
        text.clear();
        text.push_str(raw);
        for (stop, spelling) in self.stops.iter_mut().zip(STOP_SPELLINGS) {
            next.clear();
            stop.remove(spelling, text, last, next);
            std::mem::swap(text, next);
        }
        self.strip.feed(text, last, out);
    }
}

/// Streaming `str::replace(spelling, "")`.
#[derive(Clone, Debug, Default)]
struct Removal {
    /// The longest tail of the text so far that is a proper prefix of the
    /// spelling, so could begin an occurrence.
    held: String,
}

impl Removal {
    /// Append the held tail and `text` to `out` with every occurrence of
    /// `spelling` removed, holding back a new tail that could begin one, or
    /// nothing when `last`. As in `str::replace`, occurrences never overlap
    /// and the text joined by a removal is not searched again.
    fn remove(&mut self, spelling: &str, text: &str, last: bool, out: &mut String) {
        self.held.push_str(text);
        let mut rest = self.held.as_str();
        while let Some(at) = rest.find(spelling) {
            out.push_str(&rest[..at]);
            rest = &rest[at + spelling.len()..];
        }
        let keep = if last { 0 } else { open_prefix(rest, spelling) };
        out.push_str(&rest[..rest.len() - keep]);
        let start = self.held.len() - keep;
        self.held.drain(..start);
    }
}

/// Byte length of the longest tail of `text` that is a proper prefix of
/// `spelling`. An earlier position can never begin an occurrence.
fn open_prefix(text: &str, spelling: &str) -> usize {
    (1..spelling.len())
        .rev()
        .find(|&len| spelling.is_char_boundary(len) && text.ends_with(&spelling[..len]))
        .unwrap_or(0)
}

/// Streaming Python `str.strip`.
#[derive(Clone, Debug, Default)]
struct Strip {
    /// Whether a character other than whitespace has been written.
    started: bool,
    /// The whitespace run since the last other character.
    held: String,
}

impl Strip {
    /// Append `text` to `out` without leading whitespace, holding back its
    /// trailing whitespace run; with `last`, drop that run and reset.
    fn feed(&mut self, text: &str, last: bool, out: &mut String) {
        let text = if self.started {
            text
        } else {
            text.trim_start_matches(python_whitespace)
        };
        let body = text.trim_end_matches(python_whitespace);
        if !body.is_empty() {
            self.started = true;
            out.push_str(&self.held);
            self.held.clear();
            out.push_str(body);
        }
        self.held.push_str(&text[body.len()..]);
        if last {
            *self = Self::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{clean, tests::model_dir};
    use super::*;
    use anyhow::anyhow;
    use std::collections::HashMap;
    use std::path::Path;

    /// A byte-level vocabulary grown on demand. Decoding concatenates the
    /// tokens' bytes and converts them once, lossily, as the pinned ByteLevel
    /// decoder does.
    #[derive(Default)]
    struct Vocab {
        tokens: Vec<Vec<u8>>,
        ids: HashMap<Vec<u8>, u32>,
    }

    impl Vocab {
        fn id(&mut self, bytes: &[u8]) -> u32 {
            if let Some(&id) = self.ids.get(bytes) {
                return id;
            }
            let id = self.tokens.len() as u32;
            self.tokens.push(bytes.to_vec());
            self.ids.insert(bytes.to_vec(), id);
            id
        }

        fn page(&mut self, tokens: &[&[u8]]) -> Vec<u32> {
            tokens.iter().map(|token| self.id(token)).collect()
        }

        fn decode(&self, ids: &[u32]) -> Result<String> {
            let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.tokens[id as usize].clone()).collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
    }

    /// Knuth's MMIX linear congruential generator.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % bound
        }
    }

    /// Stream `ids` in the bursts `burst` returns, checking after every push
    /// that the streamed text is a prefix of `expected` and after `finish`
    /// that it is `expected`.
    fn check(
        stream: &mut TextStream,
        decode: impl Fn(&[u32]) -> Result<String>,
        ids: &[u32],
        expected: &str,
        mut burst: impl FnMut() -> usize,
    ) {
        let mut out = String::new();
        let mut rest = ids;
        while !rest.is_empty() {
            let (head, tail) = rest.split_at(burst().min(rest.len()));
            stream.push_with(&decode, head, &mut out).unwrap();
            assert!(
                expected.starts_with(&out),
                "{out:?} is not a prefix of {expected:?} ({ids:?})"
            );
            rest = tail;
        }
        stream.finish_with(&decode, &mut out).unwrap();
        assert_eq!(out, expected, "{ids:?}");
    }

    fn whitespace() -> impl Iterator<Item = char> {
        (0..=0x3000)
            .filter_map(char::from_u32)
            .filter(|&c| python_whitespace(c))
    }

    #[test]
    fn consecutive_invalid_bytes_do_not_redecode_the_window_at_every_push() {
        let mut vocab = Vocab::default();
        let invalid = vocab.id(b"\xff");
        let end = vocab.id(b"x");
        let mut stream = TextStream::new();
        let mut out = String::new();
        let decoded = std::cell::Cell::new(0);
        let decode = |ids: &[u32]| {
            decoded.set(decoded.get() + ids.len());
            vocab.decode(ids)
        };
        let count = 1024;
        for _ in 0..count {
            stream.push_with(decode, &[invalid], &mut out).unwrap();
        }
        assert!(decoded.get() < 3 * count, "decoded {} IDs", decoded.get());
        stream.push_with(decode, &[end], &mut out).unwrap();
        assert_eq!(out, format!("{}x", "\u{fffd}".repeat(count)));
        stream.finish_with(decode, &mut out).unwrap();
        assert_eq!(out.chars().count(), count + 1);
    }

    #[test]
    fn stop_spellings_split_at_every_position_are_removed() {
        let mut vocab = Vocab::default();
        let mut stream = TextStream::new();
        for spelling in STOP_SPELLINGS {
            for split in 1..spelling.len() {
                let (head, tail) = spelling.as_bytes().split_at(split);
                for page in [
                    vocab.page(&[b" a", head, tail, b"b\t"]),
                    vocab.page(&[b"<|end_of_", head, tail, b"text|>"]),
                    vocab.page(&[b"<|end_of_", head, tail, b"query|>\n"]),
                    vocab.page(&[head, tail, head, b"\xe2\x82", b"\xac", tail]),
                ] {
                    let expected = clean(vocab.decode(&page).unwrap());
                    for burst in 1..=page.len() {
                        check(&mut stream, |ids| vocab.decode(ids), &page, &expected, || burst);
                    }
                }
            }
        }
        // Removing <|end_of_query|> first joins a nested <|end_of_text|>,
        // which the second removal then takes out.
        let nested = vocab.page(&[b"<|end_of_", b"<|end_of_query|>", b"text|>"]);
        assert_eq!(clean(vocab.decode(&nested).unwrap()), "");
        let nested = vocab.page(&[b"<|end_of_", b"<|end_of_text|>", b"query|>"]);
        assert_eq!(clean(vocab.decode(&nested).unwrap()), "<|end_of_query|>");
    }

    #[test]
    fn random_pages_stream_their_whole_decoding() {
        let mut motifs: Vec<Vec<u8>> = [
            "a",
            "Hello",
            "x y",
            ".",
            "é",
            "€",
            "中",
            "😀",
            "\u{200b}",
            "\u{feff}",
            "\u{fffd}",
            "<|end_of_query|>",
            "<|end_of_text|>",
            "<|end_of_",
            "query|>",
            "text|>",
            "<|",
            "|>",
            "<",
            "<|end_of_quer",
            "<|end_of_<|end_of_query|>text|>",
            "<|end_of_<|end_of_text|>query|>",
        ]
        .iter()
        .map(|motif| motif.as_bytes().to_vec())
        .collect();
        // A lone invalid byte, a lead byte, a continuation byte and two
        // truncated characters.
        motifs.extend([&b"\xff"[..], b"\xc3", b"\x80", b"\xe2\x82", b"\xf0\x9f\x98"].map(<[u8]>::to_vec));
        let spaces: Vec<Vec<u8>> = whitespace().map(|c| c.to_string().into_bytes()).collect();
        assert_eq!(spaces.len(), 29);
        motifs.extend(spaces.iter().cloned());

        let mut rng = Lcg(0x5eed);
        let mut vocab = Vocab::default();
        let mut stream = TextStream::new();
        for _ in 0..4000 {
            let mut bytes = Vec::new();
            let mut pieces = Vec::new();
            let lead = rng.below(4);
            let body = rng.below(24);
            let trail = rng.below(4);
            for index in 0..lead + body + trail {
                let motif = if index < lead || index >= lead + body {
                    &spaces[rng.below(spaces.len())]
                } else {
                    &motifs[rng.below(motifs.len())]
                };
                pieces.push(motif.clone());
                bytes.extend_from_slice(motif);
            }
            // Half the pages keep motif boundaries, as special tokens do; the
            // rest cut the bytes anywhere, splitting characters and spellings.
            let tokens = if rng.below(2) == 0 {
                pieces
            } else {
                let mut tokens = Vec::new();
                let mut rest = bytes.as_slice();
                while !rest.is_empty() {
                    let (token, tail) = rest.split_at((1 + rng.below(6)).min(rest.len()));
                    tokens.push(token.to_vec());
                    rest = tail;
                }
                tokens
            };
            let page: Vec<u32> = tokens.iter().map(|token| vocab.id(token)).collect();
            let expected = clean(vocab.decode(&page).unwrap());
            check(&mut stream, |ids| vocab.decode(ids), &page, &expected, || rng.below(9));
        }
    }

    #[test]
    fn finish_leaves_the_stream_reusable() {
        let mut vocab = Vocab::default();
        // Leaves a held whitespace run, a held spelling prefix and an
        // unfinished character in the window.
        let open = vocab.page(&[b"a \xe3\x80\x80", b"<|end_of_", b"\xe2"]);
        // Starts with whitespace, then could continue each of those.
        let next = vocab.page(&[b" \x82\xac", b"query|>", b" b "]);
        let expected = clean(vocab.decode(&next).unwrap());
        assert_eq!(expected, "\u{fffd}\u{fffd}query|> b");
        let decode = |ids: &[u32]| vocab.decode(ids);
        let mut stream = TextStream::new();
        let mut out = String::new();
        for id in &open {
            stream.push_with(decode, &[*id], &mut out).unwrap();
        }
        assert_eq!(out, "a");
        stream.finish_with(decode, &mut out).unwrap();
        assert_eq!(out, "a \u{3000}<|end_of_\u{fffd}");
        assert_eq!(out, clean(vocab.decode(&open).unwrap()));
        check(&mut stream, decode, &next, &expected, || 1);

        // A failed decoding at `finish` resets the stream too.
        out.clear();
        for id in &open {
            stream.push_with(decode, &[*id], &mut out).unwrap();
        }
        let failure = stream.finish_with(|_| Err(anyhow!("decoding failed")), &mut out);
        assert!(failure.is_err());
        check(&mut stream, decode, &next, &expected, || 2);
    }

    #[test]
    #[ignore = "requires the downloaded pinned model artifacts"]
    fn pinned_tokenizer_streams_mode_fixtures() {
        let tokenizer = OcrTokenizer::load(&model_dir()).unwrap();
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/modes");
        let mut pages = Vec::new();
        for entry in std::fs::read_dir(&fixtures).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|extension| extension == "json") {
                let fixture: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                pages.push(serde_json::from_value::<Vec<u32>>(fixture["token_ids"].clone()).unwrap());
            }
        }
        assert!(!pages.is_empty(), "no fixtures in {}", fixtures.display());
        // Characters the pinned vocabulary splits across byte-level tokens.
        let text = "\u{3000} Café 中文 😀 \u{fffd}𝔉<|end_of_query|>x \n";
        pages.push(tokenizer.tokenizer.encode(text, false).unwrap().get_ids().to_vec());
        let decode = |ids: &[u32]| tokenizer.decode_raw(ids);
        let mut stream = TextStream::new();
        for page in &pages {
            for stop in tokenizer.stop_ids().into_iter().map(Some).chain([None]) {
                let ids: Vec<u32> = page.iter().copied().chain(stop).collect();
                let expected = tokenizer.decode(&ids).unwrap();
                for burst in 1..=12 {
                    check(&mut stream, decode, &ids, &expected, || burst);
                }
            }
        }
        let mut out = String::new();
        stream.push(&tokenizer, &pages[0], &mut out).unwrap();
        stream.finish(&tokenizer, &mut out).unwrap();
        assert_eq!(out, tokenizer.decode(&pages[0]).unwrap());
    }
}

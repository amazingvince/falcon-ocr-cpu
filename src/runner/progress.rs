//! Live progress of a runner's decoding (`Runner::set_progress`): a count of
//! accepted tokens and, optionally, the tokens themselves, which another
//! thread reads while pages decode (a status line, streamed text).
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicU64, Ordering},
};

use super::Runner;
use crate::tokenizer::OcrTokenizer;

/// Tokens the tap of [`Progress::streaming`] holds before accepting one
/// allocates.
const TAP_CAPACITY: usize = 16_384;

/// The tokens a [`Runner`] accepts, observed as each one is accepted. A
/// handle sees every page the runner decodes, in the order tokens are
/// accepted: pages decoded together (fixed cohorts, continuous batching)
/// interleave, and it includes attempts a page later replaces (a routed
/// page's safety-net rerun, the tiles of a multi-column rescue). A finished
/// page's text is its `OcrResult`'s. Observing never changes the tokens.
pub struct Progress {
    /// Tokens accepted since the handle was made.
    accepted: AtomicU64,
    /// Accepted tokens not yet drained, when streaming.
    tap: Option<Mutex<Vec<u32>>>,
}

impl Progress {
    /// A handle that only counts accepted tokens.
    pub fn counting() -> Self {
        Self {
            accepted: AtomicU64::new(0),
            tap: None,
        }
    }

    /// A handle that counts accepted tokens and keeps them for
    /// [`Self::drain`], with room for 16,384 undrained tokens before
    /// accepting one allocates.
    pub fn streaming() -> Self {
        Self {
            accepted: AtomicU64::new(0),
            tap: Some(Mutex::new(Vec::with_capacity(TAP_CAPACITY))),
        }
    }

    /// The number of tokens accepted since the handle was made.
    pub fn tokens(&self) -> u64 {
        self.accepted.load(Ordering::Relaxed)
    }

    /// Move the tokens accepted since the last drain onto the end of `into`,
    /// in the order they were accepted. The tap keeps its capacity; a
    /// counting handle moves nothing.
    pub fn drain(&self, into: &mut Vec<u32>) {
        if let Some(tap) = &self.tap {
            into.extend(tap.lock().unwrap_or_else(PoisonError::into_inner).drain(..));
        }
    }

    /// Record one accepted token. Allocates only when a streaming tap
    /// already holds as many undrained tokens as its capacity.
    pub(super) fn accept(&self, token: u32) {
        self.accepted.fetch_add(1, Ordering::Relaxed);
        if let Some(tap) = &self.tap {
            tap.lock().unwrap_or_else(PoisonError::into_inner).push(token);
        }
    }
}

impl Runner {
    /// Report every token this runner accepts from now on to `progress`, or
    /// stop reporting with `None`. Another runner (such as the one an
    /// escalating run rereads pages with) needs a handle of its own.
    pub fn set_progress(&mut self, progress: Option<Arc<Progress>>) {
        self.progress = progress;
    }

    /// The tokenizer this runner decodes its pages with: what turns the
    /// tokens a streaming handle drains into a page's text
    /// ([`crate::tokenizer::TextStream`]).
    pub fn tokenizer(&self) -> &OcrTokenizer {
        &self.tokenizer
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_moves_tokens_in_order_and_keeps_the_reserved_tap() {
        let streaming = Progress::streaming();
        for token in [7, 3, 11, 3] {
            streaming.accept(token);
        }
        let mut tokens = vec![1];
        streaming.drain(&mut tokens);
        assert_eq!(tokens, [1, 7, 3, 11, 3]);
        streaming.drain(&mut tokens);
        assert_eq!(tokens, [1, 7, 3, 11, 3], "a second drain moves nothing");
        let tap = streaming.tap.as_ref().unwrap().lock().unwrap();
        assert!(tap.is_empty() && tap.capacity() >= TAP_CAPACITY);
        assert_eq!(streaming.tokens(), 4);

        let counting = Progress::counting();
        for token in [7, 3, 11] {
            counting.accept(token);
        }
        let mut tokens = Vec::new();
        counting.drain(&mut tokens);
        assert!(tokens.is_empty());
        assert_eq!(counting.tokens(), 3);
    }
}

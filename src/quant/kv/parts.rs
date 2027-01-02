//! The per-thread [`Partial`] scratch of multi-row and batched split-KV
//! decode, and its reservation before a decode loop starts.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use super::TILE;
use super::{MAX_CHUNKS, MAX_GROUPS, MAX_ROWS, decode::Partial};

/// Initial [`Partial`] scratch capacity covering both donor and local partials
/// (`2 * MAX_ROWS * MAX_GROUPS * MAX_CHUNKS`) so LastKV never reallocates mid-decode.
const MAX_VERIFY_PARTS: usize = 2 * MAX_ROWS * MAX_GROUPS * MAX_CHUNKS;

thread_local! {
    /// Reusable per-thread [`Partial`] buffer for multi-row and batched split-KV decode.
    static VERIFY_PARTS: std::cell::RefCell<Vec<Partial>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` on this thread's [`VERIFY_PARTS`], grown to at least `needed`
/// and `MAX_VERIFY_PARTS` partials.
pub(super) fn with_verify_parts<R>(needed: usize, f: impl FnOnce(&mut [Partial]) -> R) -> R {
    VERIFY_PARTS.with_borrow_mut(|parts| {
        let len = needed.max(MAX_VERIFY_PARTS);
        if parts.len() < len {
            parts.resize(len, Partial::EMPTY);
        }
        f(parts)
    })
}

/// Size this thread's verification scratch before a decode loop. A pool
/// hands each page to any of its threads, so without this the first
/// multi-row step on a thread would grow the scratch mid-decode.
pub(crate) fn reserve_verify_parts() {
    with_verify_parts(0, |_| ());
}

/// Number of chunks and tiles per chunk for `total` positions.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) fn chunk_plan(total: usize, requested: usize) -> (usize, usize) {
    let tiles = total.div_ceil(TILE);
    let chunks = requested.clamp(1, MAX_CHUNKS).min(tiles.max(1));
    (chunks, tiles.div_ceil(chunks))
}

//! The header of a draft head file: what its safetensors metadata declares
//! (format, feature layers, draft window), checked once for both the loader
//! ([`DraftHead::load`](super::DraftHead::load)) and the preflight of a
//! `--draft-head` that names a file ([`check_header`]).
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::{FORMAT, FORMAT_V2, PACKED_FORMAT, PACKED_FORMAT_V2};

/// Ensure `layers` contains no duplicate target-layer indices.
pub(super) fn ensure_distinct_layers(layers: &[usize]) -> Result<()> {
    for (i, &layer) in layers.iter().enumerate() {
        ensure!(
            !layers[..i].contains(&layer),
            "duplicate draft head feature layer {layer}"
        );
    }
    Ok(())
}

/// What a draft head file's safetensors header declares, checked: its
/// format, its feature layers and its draft window.
pub(super) struct Header {
    /// Whether the weights are prepacked 4-bit.
    pub(super) packed: bool,
    /// Whether the format is the v2 one (per-block weights, any number of
    /// feature layers).
    pub(super) v2: bool,
    /// The target layers whose features the head reads.
    pub(super) layers: Vec<usize>,
    /// Draft window in tokens, 0 for none.
    pub(super) draft_window: usize,
    /// Sink tokens kept ahead of the window.
    pub(super) draft_sink_tokens: usize,
}

/// The end of the header in a file of `total` bytes that starts with the
/// 8-byte length `prefix`: the offset of the first tensor byte.
pub(super) fn header_end(prefix: &[u8], total: u64) -> Result<usize> {
    ensure!(prefix.len() >= 8 && total >= 8, "short draft head file");
    let len = u64::from_le_bytes(prefix[..8].try_into()?);
    let end = len.checked_add(8).context("draft head header overflow")?;
    ensure!(end <= total, "draft head header out of bounds");
    Ok(usize::try_from(end)?)
}

impl Header {
    /// Read the header from `bytes`, the file's length prefix and JSON
    /// header (`path` names the file in an error).
    pub(super) fn parse(bytes: &[u8], path: &Path) -> Result<Self> {
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..])?;
        let meta = |key: &str| header["__metadata__"][key].as_str();
        let (packed, v2) = match meta("format") {
            Some(FORMAT) => (false, false),
            Some(FORMAT_V2) => (false, true),
            Some(PACKED_FORMAT) => (true, false),
            Some(PACKED_FORMAT_V2) => (true, true),
            other => anyhow::bail!("unsupported draft head format {other:?} in {}", path.display()),
        };
        ensure!(
            meta("image") == Some("false"),
            "only text-only draft heads are supported"
        );
        ensure!(
            matches!(meta("num_layers"), None | Some("1")),
            "only single-layer draft heads are supported"
        );
        ensure!(
            matches!(meta("vis_mode"), None | Some("none")),
            "visual-context draft heads are not supported by this loader"
        );
        let layers: Vec<usize> = meta("layers")
            .context("draft head layers missing")?
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<_, _>>()?;
        if v2 {
            ensure!(!layers.is_empty(), "draft head needs at least one feature layer");
            let declared = meta("n_feat_layers").context("v2 draft head n_feat_layers missing")?;
            let expected: usize = declared.parse().context("invalid draft head n_feat_layers")?;
            ensure!(
                layers.len() == expected,
                "draft head header n_feat_layers ({expected}) disagrees with layers ({})",
                layers.len()
            );
        } else {
            ensure!(
                layers.len() == 3,
                "v1 draft head requires exactly 3 feature layers, got {}",
                layers.len()
            );
        }
        ensure_distinct_layers(&layers)?;
        let draft_window = meta("draft_window")
            .map(|s| s.parse::<usize>().context("invalid draft head draft_window"))
            .transpose()?
            .unwrap_or(0);
        let draft_sink_tokens = meta("draft_sink_tokens")
            .map(|s| s.parse::<usize>().context("invalid draft head draft_sink_tokens"))
            .transpose()?
            .unwrap_or(0);
        if draft_window == 0 {
            ensure!(draft_sink_tokens == 0, "draft_sink_tokens requires draft_window > 0");
        } else {
            ensure!(
                draft_window >= 2 && draft_sink_tokens <= draft_window / 2,
                "invalid draft_window / draft_sink_tokens"
            );
        }
        Ok(Self {
            packed,
            v2,
            layers,
            draft_window,
            draft_sink_tokens,
        })
    }
}

/// Check that the file at `path` can be a draft head this loader reads,
/// from its header alone: the length prefix, the format string and the
/// declared layers and window, the checks [`DraftHead::load`] makes first.
/// Only the header is read, so a head of any size costs a few kilobytes; its
/// tensors are checked when it loads.
pub(crate) fn check_header(path: &Path) -> Result<()> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let total = file.metadata()?.len();
    let mut bytes = vec![0; usize::try_from(total.min(8))?];
    file.read_exact(&mut bytes)?;
    let end = header_end(&bytes, total)?;
    bytes.resize(end, 0);
    file.read_exact(&mut bytes[8..])?;
    if let Ok(raw) = serde_json::from_slice::<serde_json::Value>(&bytes[8..])
        && raw["__metadata__"]["format"].as_str() == Some(crate::model::UNIFIED_PACK_FORMAT)
    {
        ensure!(
            raw.get("draft.vocab_ids").is_some(),
            "unified pack {} has no embedded draft head (missing draft.vocab_ids)",
            path.display()
        );
        return Ok(());
    }
    Header::parse(&bytes, path).map(drop)
}

//! Optional compact-screen sidecars. Use a trusted directory. The checksum
//! detects accidental corruption, not deliberate replacement by a writer.
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::Path,
};

use anyhow::{Result, ensure};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use super::{CompactScreen, HeadWeights, compact_row_stride, scan_bytes};

/// Invalidate on any change to quantization, layout, rounding or certified bounds.
const FORMAT: &[u8] = b"falcon-ocr/compact-i8x32-u4g64-v1/bounds-v1";
/// Keep hashing parallel even on a single large vocabulary tensor.
const CHUNK: usize = 1 << 20;

/// Hash fixed-size chunks in parallel, then combine in byte order.
fn fingerprint(bytes: &[u8]) -> [u8; 32] {
    let chunks: Vec<[u8; 32]> = bytes.par_chunks(CHUNK).map(|b| Sha256::digest(b).into()).collect();
    Sha256::digest(bytemuck::cast_slice::<_, u8>(&chunks)).into()
}

/// Bind the screen to actual output tensor bytes, even for unpinned or rounded models.
fn key(weights: HeadWeights<'_>, vocab: usize, dim: usize, perm: &[u32]) -> [u8; 32] {
    let (width, bytes): (u8, &[u8]) = match weights {
        HeadWeights::F32(w) => (4, bytemuck::cast_slice(w)),
        HeadWeights::Bf16(w) => (2, bytemuck::cast_slice(w)),
    };
    Sha256::new()
        .chain_update(FORMAT)
        .chain_update([width, u8::from(cfg!(target_endian = "big"))])
        .chain_update((vocab as u64).to_le_bytes())
        .chain_update((dim as u64).to_le_bytes())
        .chain_update(bytemuck::cast_slice::<_, u8>(perm))
        .chain_update(fingerprint(bytes))
        .finalize()
        .into()
}

/// Digest all payload bytes, including the per-row error bounds.
fn checksum(screen: &CompactScreen) -> [u8; 32] {
    Sha256::new()
        .chain_update(screen.max_zero_abs.to_le_bytes())
        .chain_update(fingerprint(&screen.data))
        .chain_update(bytemuck::cast_slice::<_, u8>(&screen.meta))
        .finalize()
        .into()
}

/// Read only model-sized buffers, never dimensions provided by a file.
fn load(path: &Path, key: &[u8; 32], vocab: usize, dim: usize) -> Result<CompactScreen> {
    let mut file = File::open(path)?;
    ensure!(
        file.metadata()?.len() == 68 + scan_bytes(vocab, dim) as u64,
        "screen length"
    );
    let mut header = [0_u8; 68];
    file.read_exact(&mut header)?;
    ensure!(&header[..32] == key, "screen identity");
    let mut screen = CompactScreen {
        max_zero_abs: f32::from_le_bytes(header[64..].try_into()?),
        data: vec![0; vocab * compact_row_stride(dim)],
        meta: vec![[0.; 3]; vocab],
    };
    file.read_exact(&mut screen.data)?;
    file.read_exact(bytemuck::cast_slice_mut(&mut screen.meta))?;
    ensure!(checksum(&screen) == header[32..64], "screen checksum");
    ensure!(
        screen.max_zero_abs.is_finite()
            && screen.max_zero_abs >= 0.
            && screen.meta.iter().flatten().all(|x| x.is_finite() && *x >= 0.),
        "invalid bounds"
    );
    Ok(screen)
}

/// Publish only complete files. Concurrent writers produce identical payloads.
fn save(directory: &Path, path: &Path, key: &[u8; 32], screen: &CompactScreen) -> Result<()> {
    fs::create_dir_all(directory)?;
    let mut tmp = tempfile::NamedTempFile::new_in(directory)?;
    tmp.write_all(key)?;
    tmp.write_all(&checksum(screen))?;
    tmp.write_all(&screen.max_zero_abs.to_le_bytes())?;
    tmp.write_all(&screen.data)?;
    tmp.write_all(bytemuck::cast_slice(&screen.meta))?;
    tmp.flush()?;
    tmp.persist(path)?;
    Ok(())
}

/// Any miss or I/O failure leaves the deterministic in-memory builder available.
pub(super) fn load_or_build(
    weights: HeadWeights<'_>,
    vocab: usize,
    dim: usize,
    perm: &[u32],
    directory: Option<&Path>,
) -> Result<CompactScreen> {
    let Some(directory) = directory else {
        return CompactScreen::build(weights, vocab, dim, perm);
    };
    let key = key(weights, vocab, dim, perm);
    let name = key.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
    let path = directory.join(format!("{name}.screen"));
    if let Ok(screen) = load(&path, &key, vocab, dim) {
        return Ok(screen);
    }
    let screen = CompactScreen::build(weights, vocab, dim, perm)?;
    let _ = save(directory, &path, &key, &screen);
    Ok(screen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_corrupt_or_unwritable_caches_rebuild() {
        let dir = tempfile::tempdir().unwrap();
        let mut perm: Vec<u32> = (0..64).collect();
        let w = [1.0; 128];
        let weights = HeadWeights::F32(&w);
        let build = |p: &Path| load_or_build(weights, 2, 64, &perm, Some(p)).unwrap();
        let original = build(dir.path());
        let file = fs::read_dir(dir.path()).unwrap().next().unwrap().unwrap().path();
        let id = key(weights, 2, 64, &perm);
        let valid = fs::read(&file).unwrap();
        assert_eq!(load(&file, &id, 2, 64).unwrap().meta, original.meta);
        assert_eq!(build(&file).data, original.data);
        for offset in [0, 32, 64, 68, valid.len() - 1, valid.len()] {
            let mut corrupt = valid.clone();
            if offset == valid.len() {
                corrupt.truncate(48);
            } else {
                corrupt[offset] ^= 1;
            }
            fs::write(&file, corrupt).unwrap();
            assert!(load(&file, &id, 2, 64).is_err());
            assert_eq!(build(dir.path()).data, original.data);
            assert_eq!(fs::read(&file).unwrap(), valid);
        }
        assert_ne!(id, key(HeadWeights::F32(&[2.; 128]), 2, 64, &perm));
        assert_ne!(id, key(HeadWeights::Bf16(&[0x3f80; 128]), 2, 64, &perm));
        perm.reverse();
        assert_ne!(id, key(weights, 2, 64, &perm));
    }
}

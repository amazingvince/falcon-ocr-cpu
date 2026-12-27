//! What a file held when a run read it, so that the run can tell, through
//! the handle it then writes with, whether the file is still the one it
//! read before it changes anything in it.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

use sha2::{Digest, Sha256};

/// The length and SHA-256 of the bytes a run read from a file, extended by
/// every byte the run appends to it since ([`Fingerprint::add`]).
#[derive(Clone, Default)]
pub(crate) struct Fingerprint {
    len: u64,
    sha256: Sha256,
}

impl Fingerprint {
    /// The fingerprint of `bytes`.
    pub(crate) fn of(bytes: &[u8]) -> Self {
        let mut fingerprint = Self::default();
        fingerprint.add(bytes);
        fingerprint
    }

    /// Extend the fingerprint by `bytes`, appended to the file.
    pub(crate) fn add(&mut self, bytes: &[u8]) {
        self.len += bytes.len() as u64;
        self.sha256.update(bytes);
    }

    /// The number of bytes.
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    fn digest(&self) -> [u8; 32] {
        self.sha256.clone().finalize().into()
    }

    /// Whether `file` is a regular file holding exactly these bytes, read
    /// from its start through this handle, so that the answer is about the
    /// file the handle writes to, not about whatever its path names now.
    /// The handle is left at the end of what it read.
    pub(crate) fn matches(&self, file: &mut File) -> std::io::Result<bool> {
        let metadata = file.metadata()?;
        // A pipe is never read (it could block), and another length needs no
        // reading.
        if !metadata.is_file() || metadata.len() != self.len {
            return Ok(false);
        }
        file.seek(SeekFrom::Start(0))?;
        let mut read = Self::default();
        let mut buffer = vec![0; 1 << 16];
        loop {
            match file.read(&mut buffer)? {
                0 => break,
                count => read.add(&buffer[..count]),
            }
        }
        Ok(read == *self)
    }
}

impl PartialEq for Fingerprint {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.digest() == other.digest()
    }
}

impl std::fmt::Debug for Fingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let digest: String = self.digest()[..6].iter().map(|byte| format!("{byte:02x}")).collect();
        write!(f, "{} bytes, sha256 {digest}…", self.len)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn a_fingerprint_matches_only_the_bytes_it_was_made_of() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("book.jsonl");
        std::fs::write(&path, "one\n").unwrap();
        let mut read = Fingerprint::of(b"one\n");
        // A handle that appends, positioned at the end, is read from the start.
        let mut file = std::fs::OpenOptions::new().read(true).append(true).open(&path).unwrap();
        file.seek(SeekFrom::End(0)).unwrap();
        assert!(read.matches(&mut file).unwrap());
        // What the run appends extends what it expects.
        file.write_all(b"two\n").unwrap();
        assert!(!read.matches(&mut file).unwrap());
        read.add(b"two\n");
        assert!(read.matches(&mut file).unwrap());
        assert_eq!(read, Fingerprint::of(b"one\ntwo\n"));
        // Bytes of the same length differ, and so does an empty file.
        std::fs::write(&path, "one\nTWO\n").unwrap();
        assert!(!read.matches(&mut file).unwrap());
        assert!(!Fingerprint::default().matches(&mut file).unwrap());
        std::fs::write(&path, "").unwrap();
        assert!(Fingerprint::default().matches(&mut file).unwrap());
        // A directory is no regular file.
        #[cfg(unix)]
        assert!(
            !Fingerprint::default()
                .matches(&mut File::open(dir.path()).unwrap())
                .unwrap()
        );
    }
}

//! Verified, resumable downloads into one folder, generic over where the
//! bytes come from so the logic is tested without a network.
//!
//! A file streams into `<name>.part` while it is hashed. An existing part is
//! hashed first and the download resumes after it; a source that sends the
//! whole file instead starts the part again from zero, never appending.
//! Transient failures retry with resume, and once the part holds the
//! table's size its digest is checked, the part is synced and renamed into
//! place. A crash before the rename leaves a complete part, which the next
//! run verifies and renames without a request.
use std::{
    fs::{self, File, OpenOptions, TryLockError},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};

use super::{ATTEMPTS, Event, Published, missing, url};

/// The file whose lock keeps two processes from downloading into one folder
/// at once. It stays in place; only the lock on it matters.
pub(super) const LOCK_FILE: &str = ".focr-download.lock";

/// Waits before the second to the last attempt of a run without progress.
const BACKOFF: [Duration; ATTEMPTS - 1] = [
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(4),
    Duration::from_secs(8),
];

/// Bytes read at a time, from a source or from an existing part.
const CHUNK: usize = 256 * 1024;

/// The bytes of a file that a source sends, from some offset on.
pub(super) struct Body {
    /// Offset of the first byte: the one asked for when the source honoured
    /// it, 0 when it sends the whole file instead.
    pub(super) start: u64,
    /// The whole file's size, when the source announces it.
    pub(super) total: Option<u64>,
    /// Where the bytes come from after any redirects, for messages.
    pub(super) origin: String,
    /// The bytes.
    pub(super) reader: Box<dyn Read>,
}

/// Why an attempt at a file, or a source asked to start one, stopped short.
pub(super) enum Failure {
    /// The part cannot continue into the file: it is longer than the file,
    /// or the source has no bytes where it ends (HTTP 416). It is emptied
    /// and the download starts again from zero.
    OutOfRange,
    /// Worth another attempt: a dropped connection, a timeout, a busy server.
    Transient(String),
    /// Not worth another attempt: the file is missing or refused, differs
    /// from the table, or cannot be written or fetched safely.
    Fatal(anyhow::Error),
}

impl From<anyhow::Error> for Failure {
    fn from(error: anyhow::Error) -> Self {
        Self::Fatal(error)
    }
}

/// Where downloads come from.
pub(super) trait Source {
    /// Start sending `file` from byte `offset` (the whole file for 0).
    fn open(&mut self, file: &Published, offset: u64) -> Result<Body, Failure>;
}

/// The exclusive lock on a folder's [`LOCK_FILE`], which keeps two
/// processes from downloading into the folder at once ([`lock`]). Dropping
/// it releases the lock, so no way out of a download leaves it held.
pub(crate) struct Lock {
    /// The folder it locks.
    dir: PathBuf,
    /// The open lock file, locked.
    file: File,
}

impl Lock {
    /// The folder it locks.
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Drop for Lock {
    /// Release the lock; closing the file would release it too, and a
    /// failure to unlock changes nothing that closing does not.
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Create `dir` and take the exclusive lock on its [`LOCK_FILE`], waiting
/// while another process holds it and reporting that wait once
/// ([`Event::Waiting`]).
pub(super) fn lock(dir: &Path, progress: &mut dyn FnMut(&Event)) -> Result<Lock> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = dir.join(LOCK_FILE);
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .with_context(|| format!("opening {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            progress(&Event::Waiting { lock: path.clone() });
            file.lock().with_context(|| format!("locking {}", path.display()))?;
        }
        Err(TryLockError::Error(error)) => {
            return Err(error).with_context(|| format!("locking {}", path.display()));
        }
    }
    Ok(Lock {
        dir: dir.to_path_buf(),
        file,
    })
}

/// Download into the folder that `lock` holds the `files` it lacks, from
/// `source`. What is missing is decided here, under the lock, since the
/// process that held it before may have fetched some. `sleep` waits out the
/// backoff.
pub(super) fn fetch_all(
    lock: &Lock,
    files: &[&Published],
    source: &mut dyn Source,
    sleep: &mut dyn FnMut(Duration),
    progress: &mut dyn FnMut(&Event),
) -> Result<()> {
    let dir = lock.dir();
    for file in missing(dir, files) {
        // A file listed twice is fetched once.
        if !missing(dir, &[file]).is_empty() {
            fetch_file(dir, file, source, sleep, progress)?;
        }
    }
    Ok(())
}

/// Download `file` into `dir` through its part, then check the digest,
/// sync, and rename the part into place. A wrong digest deletes the part.
fn fetch_file(
    dir: &Path,
    file: &Published,
    source: &mut dyn Source,
    sleep: &mut dyn FnMut(Duration),
    progress: &mut dyn FnMut(&Event),
) -> Result<()> {
    let path = dir.join(format!("{}.part", file.name));
    let mut part = Part::open(path.clone())?;
    if let Err(error) = transfer(&mut part, file, source, sleep, progress) {
        if part.len == 0 {
            // Leave no empty part behind; a failed removal changes nothing.
            drop(part);
            let _ = fs::remove_file(&path);
        }
        return Err(error);
    }
    let Part {
        file: handle, hasher, ..
    } = part;
    let digest = format!("{:x}", hasher.finalize());
    if digest != file.sha256 {
        drop(handle);
        fs::remove_file(&path).with_context(|| format!("deleting {}", path.display()))?;
        bail!(
            "{} from {} has SHA-256 {digest}, not the pinned {}; the download was deleted",
            file.name,
            url(file),
            file.sha256
        );
    }
    handle
        .sync_all()
        .with_context(|| format!("syncing {}", path.display()))?;
    drop(handle);
    let target = dir.join(file.name);
    fs::rename(&path, &target).with_context(|| format!("renaming {} to {}", path.display(), target.display()))?;
    progress(&Event::Done { name: file.name });
    Ok(())
}

/// Bring `part` to the size of `file`, attempt after attempt. A part out of
/// range is emptied once, without counting an attempt; a second time fails.
/// Attempts are counted in runs that end when one takes the part past the
/// furthest offset this transfer has reached, so a source that ignores the
/// resume offset and keeps starting the file again makes progress only by
/// getting further than before. The first attempt of a run starts at once,
/// the others after [`BACKOFF`], and a run of [`ATTEMPTS`] fails.
fn transfer(
    part: &mut Part,
    file: &Published,
    source: &mut dyn Source,
    sleep: &mut dyn FnMut(Duration),
    progress: &mut dyn FnMut(&Event),
) -> Result<()> {
    let mut started = false;
    let mut restarted = false;
    let mut attempt = 1;
    // The furthest the part has been, which an existing part counts as.
    let mut furthest = part.len;
    while part.len != file.size {
        let reason = match fill(part, file, source, &mut started, progress) {
            Ok(()) => continue,
            Err(Failure::OutOfRange) if part.len > 0 && !restarted => {
                part.discard()?;
                restarted = true;
                // The one emptying that is allowed: the part could not be
                // continued, so the download is measured from zero again.
                furthest = 0;
                continue;
            }
            Err(Failure::OutOfRange) => bail!("{} answered 416 (out of range) at byte {}", url(file), part.len),
            Err(Failure::Transient(reason)) => reason,
            Err(Failure::Fatal(error)) => return Err(error.context(format!("downloading {}", file.name))),
        };
        attempt = if part.len > furthest {
            furthest = part.len;
            1
        } else {
            attempt + 1
        };
        ensure!(
            attempt <= ATTEMPTS,
            "downloading {} failed {ATTEMPTS} times in a row without progress; the last attempt: {reason}",
            file.name
        );
        let delay = attempt.checked_sub(2).map_or(Duration::ZERO, |run| BACKOFF[run]);
        progress(&Event::Retry {
            name: file.name,
            reason,
            attempt,
            delay,
        });
        if !delay.is_zero() {
            sleep(delay);
        }
    }
    if !started {
        progress(&Event::Start {
            name: file.name,
            total: file.size,
            resumed_from: part.len,
        });
    }
    Ok(())
}

/// One attempt: open `source` where `part` ends and append what it sends
/// until the part holds the whole file.
fn fill(
    part: &mut Part,
    file: &Published,
    source: &mut dyn Source,
    started: &mut bool,
    progress: &mut dyn FnMut(&Event),
) -> Result<(), Failure> {
    if part.len > file.size {
        return Err(Failure::OutOfRange);
    }
    let Body {
        start,
        total,
        origin,
        mut reader,
    } = source.open(file, part.len)?;
    if let Some(total) = total
        && total != file.size
    {
        return Err(anyhow!(
            "{} is {total} bytes at {origin}, but the pinned {} is {} bytes",
            url(file),
            file.name,
            file.size
        )
        .into());
    }
    if start != part.len {
        if start != 0 {
            return Err(Failure::Transient(format!(
                "asked {origin} for {} from byte {}, it sent bytes from {start}",
                file.name, part.len
            )));
        }
        // The source ignored the resume request and sends the whole file.
        part.discard()?;
    }
    if !*started {
        *started = true;
        progress(&Event::Start {
            name: file.name,
            total: file.size,
            resumed_from: part.len,
        });
    }
    let mut buffer = vec![0; CHUNK];
    while part.len < file.size {
        let count = match reader.read(&mut buffer) {
            Ok(0) => {
                return Err(Failure::Transient(format!(
                    "{origin} closed the connection after {} of {} bytes of {}",
                    part.len, file.size, file.name
                )));
            }
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                return Err(Failure::Transient(format!(
                    "reading {} from {origin}: {error}",
                    file.name
                )));
            }
        };
        if part.len + count as u64 > file.size {
            part.discard()?;
            return Err(anyhow!("{origin} sent more than the {} bytes of {}", file.size, file.name).into());
        }
        part.append(&buffer[..count])?;
        progress(&Event::Received {
            name: file.name,
            position: part.len,
        });
    }
    Ok(())
}

/// The `.part` file of a download and the SHA-256 of what it holds.
struct Part {
    /// Where the part is.
    path: PathBuf,
    /// The part, open for reading and writing at its end.
    file: File,
    /// SHA-256 of the part's bytes so far.
    hasher: Sha256,
    /// Bytes in the part.
    len: u64,
}

impl Part {
    /// Open or create the part at `path` and hash what it holds, so the
    /// download resumes after it.
    fn open(path: PathBuf) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        let mut part = Self {
            path,
            file,
            hasher: Sha256::new(),
            len: 0,
        };
        let mut buffer = vec![0; CHUNK];
        loop {
            let count = match part.file.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error).with_context(|| format!("reading {}", part.path.display())),
            };
            part.hasher.update(&buffer[..count]);
            part.len += count as u64;
        }
        Ok(part)
    }

    /// Empty the part and its hash.
    fn discard(&mut self) -> Result<()> {
        self.file
            .set_len(0)
            .and_then(|()| self.file.seek(SeekFrom::Start(0)))
            .with_context(|| format!("emptying {}", self.path.display()))?;
        self.hasher = Sha256::new();
        self.len = 0;
        Ok(())
    }

    /// Append `bytes` to the part and its hash.
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        self.file
            .write_all(bytes)
            .with_context(|| format!("writing {}", self.path.display()))?;
        self.hasher.update(bytes);
        self.len += bytes.len() as u64;
        Ok(())
    }
}

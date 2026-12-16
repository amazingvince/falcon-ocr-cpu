//! Tests of the file table, the files each mode reads, the cache folder and
//! the manual command, and of the download store against scripted
//! in-memory sources; one ignored test downloads through the network.
use std::{
    collections::VecDeque,
    fs,
    io::{self, Cursor, Read},
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::Duration,
};

use anyhow::anyhow;
use clap::ValueEnum;
use sha2::{Digest, Sha256};

use super::{
    store::{Body, Failure, LOCK_FILE, Source, fetch_all, lock},
    *,
};
use crate::{auto::with_default_draft_head, config::RunnerConfig};

/// `size` deterministic bytes and a table entry that pins them.
fn sample(name: &'static str, size: usize) -> (Vec<u8>, Published) {
    let data: Vec<u8> = (0..size).map(|i| (i * 31 % 251) as u8).collect();
    let sha256 = Box::leak(format!("{:x}", Sha256::digest(&data)).into_boxed_str());
    let file = Published {
        name,
        size: size as u64,
        sha256,
    };
    (data, file)
}

/// One scripted answer of [`Memory`].
#[derive(Clone, Copy, Debug)]
enum Reply {
    /// Send the file from the offset asked for.
    Range,
    /// Ignore the offset and send the whole file.
    Whole,
    /// Send this many bytes from the offset, then end the stream.
    Cut(usize),
    /// Send this many bytes from the offset, then fail with a reset.
    Reset(usize),
    /// Ignore the offset and send this many bytes of the whole file, from
    /// byte zero, then end the stream.
    WholeCut(usize),
    /// Answer that the offset is out of range.
    OutOfRange,
    /// Fail to open, worth another attempt.
    Busy,
    /// Fail to open for good.
    Missing,
    /// Send from the offset but announce this total size.
    Announce(u64),
    /// Send from this offset, whatever was asked.
    From(u64),
    /// Send from the offset, then four bytes too many.
    Extra,
}

/// A reader that fails like a dropped connection.
struct Dropped;

impl Read for Dropped {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(io::ErrorKind::ConnectionReset.into())
    }
}

/// A source that serves `data` as the scripted replies say, recording the
/// offsets asked for. A request with no reply left panics.
struct Memory {
    data: Vec<u8>,
    replies: VecDeque<Reply>,
    offsets: Vec<u64>,
}

impl Memory {
    fn new(data: &[u8], replies: &[Reply]) -> Self {
        Self {
            data: data.to_vec(),
            replies: replies.iter().copied().collect(),
            offsets: Vec::new(),
        }
    }
}

impl Source for Memory {
    fn open(&mut self, _file: &Published, offset: u64) -> Result<Body, Failure> {
        self.offsets.push(offset);
        let reply = self.replies.pop_front().expect("a request with no scripted reply");
        let total = Some(self.data.len() as u64);
        let from = offset as usize;
        let body = |start: u64, bytes: Vec<u8>, total: Option<u64>| Body {
            start,
            total,
            origin: "memory".into(),
            reader: Box::new(Cursor::new(bytes)),
        };
        Ok(match reply {
            Reply::Range => body(offset, self.data[from..].to_vec(), total),
            Reply::Whole => body(0, self.data.clone(), total),
            Reply::Cut(count) => body(offset, self.data[from..from + count].to_vec(), total),
            Reply::WholeCut(count) => body(0, self.data[..count].to_vec(), total),
            Reply::Reset(count) => Body {
                reader: Box::new(Cursor::new(self.data[from..from + count].to_vec()).chain(Dropped)),
                ..body(offset, Vec::new(), total)
            },
            Reply::OutOfRange => return Err(Failure::OutOfRange),
            Reply::Busy => return Err(Failure::Transient("HTTP 503 from memory".into())),
            Reply::Missing => return Err(Failure::Fatal(anyhow!("HTTP 404 Not Found from memory"))),
            Reply::Announce(size) => body(offset, self.data[from..].to_vec(), Some(size)),
            Reply::From(start) => body(start, self.data[start as usize..].to_vec(), total),
            Reply::Extra => body(offset, [&self.data[from..], b"junk"].concat(), None),
        })
    }
}

/// What one [`fetch_all`] call did, with the lock taken before it.
struct Run {
    result: anyhow::Result<()>,
    events: Vec<Event>,
    sleeps: Vec<Duration>,
    offsets: Vec<u64>,
}

/// Take the lock on `dir` and fetch `file` into it from a [`Memory`] source
/// of `data` that answers with `replies`, every one of which must be used.
fn fetch_memory(dir: &Path, file: &Published, data: &[u8], replies: &[Reply]) -> Run {
    let mut source = Memory::new(data, replies);
    let mut events = Vec::new();
    let mut sleeps = Vec::new();
    let mut progress = |event: &Event| events.push(event.clone());
    let result = lock(dir, &mut progress).and_then(|lock| {
        fetch_all(
            &lock,
            &[file],
            &mut source,
            &mut |delay| sleeps.push(delay),
            &mut progress,
        )
    });
    assert!(source.replies.is_empty(), "unused replies: {:?}", source.replies);
    Run {
        result,
        events,
        sleeps,
        offsets: source.offsets,
    }
}

fn part_path(dir: &Path, file: &Published) -> PathBuf {
    dir.join(format!("{}.part", file.name))
}

/// The file is in place with the right bytes and no part is left.
fn assert_in_place(dir: &Path, file: &Published, data: &[u8]) {
    assert_eq!(fs::read(dir.join(file.name)).unwrap(), data);
    assert!(!part_path(dir, file).exists());
}

fn start(file: &Published, resumed_from: u64) -> Event {
    Event::Start {
        name: file.name,
        total: file.size,
        resumed_from,
    }
}

fn retries(events: &[Event]) -> Vec<(usize, Duration)> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Retry { attempt, delay, .. } => Some((*attempt, *delay)),
            _ => None,
        })
        .collect()
}

#[test]
fn downloads_a_fresh_file_and_reports_its_progress() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 700_000);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [0]);
    assert_in_place(dir.path(), &file, &data);
    assert_eq!(run.events.first(), Some(&start(&file, 0)));
    assert_eq!(run.events.last(), Some(&Event::Done { name: file.name }));
    let positions: Vec<u64> = run
        .events
        .iter()
        .filter_map(|event| match event {
            Event::Received { position, .. } => Some(*position),
            _ => None,
        })
        .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(positions.last(), Some(&file.size));
}

#[test]
fn resumes_from_an_existing_part() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    fs::write(part_path(dir.path(), &file), &data[..4_000]).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [4_000]);
    assert_eq!(run.events[0], start(&file, 4_000));
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn starts_again_from_zero_when_the_source_ignores_the_offset() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    // Wrong bytes in the part: appending would keep them, restarting does not.
    fs::write(part_path(dir.path(), &file), vec![0xAA; 4_000]).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Whole]);
    run.result.unwrap();
    assert_eq!(run.offsets, [4_000]);
    assert_eq!(run.events[0], start(&file, 0));
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn empties_a_part_longer_than_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    fs::write(part_path(dir.path(), &file), vec![7; 10_010]).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [0]);
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn starts_again_when_the_source_says_the_part_is_out_of_range() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    fs::write(part_path(dir.path(), &file), &data[..3_000]).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::OutOfRange, Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [3_000, 0]);
    assert!(run.sleeps.is_empty() && retries(&run.events).is_empty());
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn out_of_range_for_the_whole_file_fails() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::OutOfRange]);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(error.contains("416") && error.contains(&url(&file)), "{error}");
    assert!(!part_path(dir.path(), &file).exists());

    // A source that is out of range again after the restart cannot loop.
    let dir = tempfile::tempdir().unwrap();
    fs::write(part_path(dir.path(), &file), &data[..300]).unwrap();
    let replies = [Reply::OutOfRange, Reply::Cut(300), Reply::OutOfRange];
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(error.contains("416") && error.contains("at byte 300"), "{error}");
    assert_eq!(run.offsets, [300, 0, 300]);
}

#[test]
fn verifies_and_renames_a_complete_part_without_a_request() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    fs::write(part_path(dir.path(), &file), &data).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[]);
    run.result.unwrap();
    assert!(run.offsets.is_empty());
    assert_eq!(run.events, [start(&file, file.size), Event::Done { name: file.name }]);
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn a_complete_part_with_the_wrong_digest_is_deleted() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    fs::write(part_path(dir.path(), &file), vec![1; 10_000]).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[]);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(error.contains(file.sha256), "{error}");
    assert!(!part_path(dir.path(), &file).exists() && !dir.path().join(file.name).exists());
}

#[test]
fn resumes_after_a_stream_that_ends_early() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Cut(2_500), Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [0, 2_500]);
    // The attempt added bytes, so the next starts at once as a new run.
    assert_eq!(retries(&run.events), [(1, Duration::ZERO)]);
    assert!(run.sleeps.is_empty());
    let reason = run.events.iter().find_map(|event| match event {
        Event::Retry { reason, .. } => Some(reason.clone()),
        _ => None,
    });
    assert!(reason.unwrap().contains("after 2500 of 10000 bytes"));
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn resumes_after_a_stream_that_fails_midway() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 10_000);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Reset(6_000), Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [0, 6_000]);
    assert_eq!(retries(&run.events), [(1, Duration::ZERO)]);
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn a_link_that_drops_every_few_bytes_still_finishes() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let replies: Vec<Reply> = (0..10).map(|_| Reply::Reset(100)).collect();
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    run.result.unwrap();
    assert_eq!(run.offsets, (0..10).map(|i| i * 100).collect::<Vec<u64>>());
    assert!(run.sleeps.is_empty());
    assert_in_place(dir.path(), &file, &data);
}

/// A source that ignores the offset and cuts the whole file alternately at
/// 100 and 200 bytes gets no further than 200 bytes: the attempts that
/// restart the part and end at 200 do not count as progress, so the
/// download fails after five attempts in a row without it, with the lock
/// released and the part left for a later run to resume.
#[test]
fn a_source_that_ignores_the_offset_and_cuts_alternately_gives_up() {
    let second = Duration::from_secs;
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let cuts = [100, 200, 100, 200, 100, 200, 100];
    let replies: Vec<Reply> = cuts.iter().map(|&count| Reply::WholeCut(count)).collect();
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(
        error.contains("5 times in a row") && error.contains("closed the connection"),
        "{error}"
    );
    // Progress at the first two attempts only, then five failures in a row.
    assert_eq!(run.offsets, [0, 100, 200, 100, 200, 100, 200]);
    assert_eq!(run.sleeps, [second(1), second(2), second(4), second(8)]);
    // The lock is free again, and the part holds a prefix of the file.
    drop(lock(dir.path(), &mut |_| panic!("the lock was left held")).unwrap());
    assert_eq!(fs::read(part_path(dir.path(), &file)).unwrap(), &data[..100]);

    // A later run resumes from it.
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [100]);
    assert_in_place(dir.path(), &file, &data);
}

/// Progress in steps completes however many attempts it takes, with the
/// resume offset honoured or not.
#[test]
fn steady_progress_completes_however_many_attempts_it_takes() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let mut replies = vec![Reply::Cut(25); 39];
    replies.push(Reply::Range);
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    run.result.unwrap();
    assert_eq!(run.offsets, (0..40).map(|i| i * 25).collect::<Vec<u64>>());
    assert!(run.sleeps.is_empty());
    assert_in_place(dir.path(), &file, &data);

    // A source that ignores the offset but reaches further every time.
    let dir = tempfile::tempdir().unwrap();
    let mut replies: Vec<Reply> = (1..=9).map(|step| Reply::WholeCut(step * 100)).collect();
    replies.push(Reply::Whole);
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    run.result.unwrap();
    assert_eq!(run.offsets, [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]);
    assert!(run.sleeps.is_empty());
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn retries_with_backoff_and_gives_up_after_five_attempts_without_progress() {
    let second = Duration::from_secs;
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Busy; 5]);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(
        error.contains("5 times in a row") && error.contains("HTTP 503"),
        "{error}"
    );
    assert_eq!(run.sleeps, [second(1), second(2), second(4), second(8)]);
    assert!(!part_path(dir.path(), &file).exists());

    let dir = tempfile::tempdir().unwrap();
    let mut replies = vec![Reply::Busy; 4];
    replies.push(Reply::Range);
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    run.result.unwrap();
    assert_eq!(run.sleeps, [second(1), second(2), second(4), second(8)]);
    assert_eq!(
        retries(&run.events),
        [(2, second(1)), (3, second(2)), (4, second(4)), (5, second(8))]
    );
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn progress_resets_the_attempt_count() {
    let second = Duration::from_secs;
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let mut replies = vec![Reply::Busy, Reply::Busy, Reply::Cut(10)];
    replies.extend([Reply::Busy; 4]);
    replies.push(Reply::Range);
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    run.result.unwrap();
    assert_eq!(
        run.sleeps,
        [second(1), second(2), second(1), second(2), second(4), second(8)]
    );
    assert_in_place(dir.path(), &file, &data);

    // After progress, five more attempts in a row without it still fail.
    let dir = tempfile::tempdir().unwrap();
    let mut replies = vec![Reply::Cut(10)];
    replies.extend([Reply::Busy; 5]);
    let run = fetch_memory(dir.path(), &file, &data, &replies);
    assert!(run.result.is_err());
    assert_eq!(run.sleeps, [second(1), second(2), second(4), second(8)]);
    // The part keeps its bytes for the next run.
    assert_eq!(fs::read(part_path(dir.path(), &file)).unwrap(), &data[..10]);
}

#[test]
fn a_source_that_starts_elsewhere_is_retried() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    fs::write(part_path(dir.path(), &file), &data[..300]).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::From(200), Reply::Range]);
    run.result.unwrap();
    assert_eq!(run.offsets, [300, 300]);
    assert_eq!(retries(&run.events), [(2, Duration::from_secs(1))]);
    assert_in_place(dir.path(), &file, &data);
}

#[test]
fn a_fatal_answer_fails_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Missing]);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(error.contains("404") && error.contains(file.name), "{error}");
    assert!(run.sleeps.is_empty());
    assert!(!part_path(dir.path(), &file).exists());
}

#[test]
fn an_announced_size_other_than_the_pinned_one_fails_before_downloading() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    fs::write(part_path(dir.path(), &file), &data[..100]).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Announce(1_001)]);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(
        error.contains("1001") && error.contains("1000") && error.contains(&url(&file)),
        "{error}"
    );
    assert!(!run.events.iter().any(|event| matches!(event, Event::Received { .. })));
    assert_eq!(fs::read(part_path(dir.path(), &file)).unwrap(), &data[..100]);
}

#[test]
fn a_wrong_digest_deletes_the_part_and_names_both_digests_and_the_url() {
    let dir = tempfile::tempdir().unwrap();
    let (_, file) = sample("model.bin", 1_000);
    let other = vec![9; 1_000];
    let run = fetch_memory(dir.path(), &file, &other, &[Reply::Range]);
    let error = format!("{:#}", run.result.unwrap_err());
    let actual = format!("{:x}", Sha256::digest(&other));
    for needle in [file.name, file.sha256, actual.as_str(), url(&file).as_str()] {
        assert!(error.contains(needle), "{needle} missing from: {error}");
    }
    assert!(!part_path(dir.path(), &file).exists() && !dir.path().join(file.name).exists());
}

#[test]
fn a_source_that_sends_too_much_fails_and_leaves_no_part() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Extra]);
    let error = format!("{:#}", run.result.unwrap_err());
    assert!(error.contains("more than the 1000 bytes"), "{error}");
    assert!(!part_path(dir.path(), &file).exists());
}

#[test]
fn a_file_of_the_wrong_size_is_missing_and_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    fs::write(dir.path().join(file.name), &data[..999]).unwrap();
    assert_eq!(missing(dir.path(), &[&file]), [&file]);
    let run = fetch_memory(dir.path(), &file, &data, &[Reply::Range]);
    run.result.unwrap();
    assert!(missing(dir.path(), &[&file]).is_empty());
    assert_in_place(dir.path(), &file, &data);
}

/// Nothing missing once the lock is held: no request and no event.
#[test]
fn nothing_missing_means_no_request() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    fs::write(dir.path().join(file.name), &data).unwrap();
    let run = fetch_memory(dir.path(), &file, &data, &[]);
    run.result.unwrap();
    assert!(run.events.is_empty());
}

/// The lock creates its folder, and dropping it lets another take it.
#[test]
fn the_lock_creates_its_folder_and_dropping_it_releases_it() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("a/b");
    let held = lock(&dir, &mut |_| panic!("no wait")).unwrap();
    assert_eq!(held.dir(), dir);
    let file = fs::File::open(dir.join(LOCK_FILE)).unwrap();
    assert!(matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock)));
    drop(held);
    file.try_lock().unwrap();
}

#[test]
fn waits_for_the_lock_then_fetches_only_what_is_still_missing() {
    let dir = tempfile::tempdir().unwrap();
    let (data, file) = sample("model.bin", 1_000);
    let (other_data, other) = sample("other.bin", 500);
    let (file, other): (&'static Published, &'static Published) =
        (Box::leak(Box::new(file)), Box::leak(Box::new(other)));
    let held = fs::File::create(dir.path().join(LOCK_FILE)).unwrap();
    held.lock().unwrap();
    let (waiting, waited) = mpsc::channel();
    let folder = dir.path().to_path_buf();
    let worker = thread::spawn(move || {
        // Only `other` may be requested once the lock is free.
        let mut source = Memory::new(&other_data, &[Reply::Range]);
        let mut events = Vec::new();
        let mut progress = |event: &Event| {
            if matches!(event, Event::Waiting { .. }) {
                waiting.send(()).unwrap();
            }
            events.push(event.clone());
        };
        let result = lock(&folder, &mut progress)
            .and_then(|lock| fetch_all(&lock, &[file, other], &mut source, &mut |_| {}, &mut progress));
        (result, events, source.offsets)
    });
    waited.recv().expect("the worker waits for the lock");
    // The process holding the lock finishes the first file, then lets go.
    fs::write(dir.path().join(file.name), &data).unwrap();
    drop(held);
    let (result, events, offsets) = worker.join().unwrap();
    result.unwrap();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, Event::Waiting { .. }))
            .count(),
        1
    );
    assert_eq!(
        events[0],
        Event::Waiting {
            lock: dir.path().join(LOCK_FILE)
        }
    );
    assert_eq!(offsets, [0]);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Start { name, .. } if *name == file.name))
    );
    assert!(missing(dir.path(), &[file, other]).is_empty());
}

#[test]
fn each_mode_fetches_its_packed_file_draft_head_and_tokenizer() {
    for &mode in Mode::value_variants() {
        let names: Vec<&str> = files_for(mode, false).iter().map(|file| file.name).collect();
        let head = if mode == Mode::W4 {
            DRAFT_HEAD_W4_FILE
        } else {
            DRAFT_HEAD_FILE
        };
        assert_eq!(
            names,
            [
                mode.packed_file_name().unwrap(),
                head,
                "tokenizer.json",
                "tokenizer_config.json"
            ]
        );
        // The draft-head lookup finds the head this set downloads.
        let dir = tempfile::tempdir().unwrap();
        for name in &names {
            fs::write(dir.path().join(name), b"").unwrap();
        }
        let config = with_default_draft_head(RunnerConfig::default(), dir.path(), Some(mode), false);
        assert_eq!(config.draft_head, Some(dir.path().join(head)), "{mode}");
    }
}

#[test]
fn escalation_adds_the_files_of_its_rereads_once() {
    let names =
        |mode, escalate| -> Vec<&'static str> { files_for(mode, escalate).iter().map(|file| file.name).collect() };
    let near_exact = Mode::NearExact.packed_file_name().unwrap();
    assert_eq!(names(Mode::NearExact, true), names(Mode::NearExact, false));
    let mut fast = names(Mode::Fast, false);
    fast.push(near_exact);
    assert_eq!(names(Mode::Fast, true), fast);
    // W4 rereads in fast mode first, then in near-exact.
    let mut w4 = names(Mode::W4, false);
    w4.extend([Mode::Fast.packed_file_name().unwrap(), near_exact, DRAFT_HEAD_FILE]);
    assert_eq!(names(Mode::W4, true), w4);
}

#[test]
fn the_table_holds_exactly_the_files_the_modes_read() {
    let mut read: Vec<&str> = Mode::value_variants()
        .iter()
        .flat_map(|&mode| files_for(mode, true))
        .map(|file| file.name)
        .collect();
    read.sort_unstable();
    read.dedup();
    let mut table: Vec<&str> = PUBLISHED.iter().map(|file| file.name).collect();
    table.sort_unstable();
    assert_eq!(read, table);
    for file in &PUBLISHED {
        assert!(file.size > 0, "{}", file.name);
        assert!(
            file.sha256.len() == 64
                && file
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "{}",
            file.name
        );
    }
}

#[test]
fn the_cache_folder_is_named_after_the_revision() {
    assert_eq!(
        cache_dir_in(Path::new("/home/u/.cache")),
        Path::new("/home/u/.cache/falcon-ocr/8a9f909dd6f7")
    );
    if let Some(dir) = cache_dir() {
        assert!(dir.ends_with("falcon-ocr/8a9f909dd6f7"), "{}", dir.display());
    }
}

#[test]
fn the_manual_command_names_the_repo_files_revision_and_folder() {
    let files = files_for(Mode::W4, false);
    assert_eq!(
        manual_command(Path::new("/home/u/.cache/falcon-ocr/8a9f909dd6f7"), &files),
        "hf download BEE-spoke-data/falcon-ocr-v1.5-cpu falcon-ocr-v1.5-int4-qat-g32.safetensors \
         falcon-ocr-v1.5-draft-head-w4.safetensors tokenizer.json tokenizer_config.json \
         --revision 8a9f909dd6f7ebe3082183fd46aef147c3853c62 --local-dir /home/u/.cache/falcon-ocr/8a9f909dd6f7"
    );
    #[cfg(windows)]
    {
        let spaced = manual_command(
            Path::new(r"C:\Users\A B\AppData\Local\falcon-ocr\8a9f909dd6f7"),
            &files[2..3],
        );
        assert!(
            spaced.ends_with(r#"tokenizer.json --revision 8a9f909dd6f7ebe3082183fd46aef147c3853c62 --local-dir "C:\Users\A B\AppData\Local\falcon-ocr\8a9f909dd6f7""#),
            "{spaced}"
        );
    }
}

/// On Unix the folder is single-quoted, so that `$`, backticks, `"` and
/// `\` stay literal in a POSIX shell; a `'` closes the quote, is escaped,
/// and reopens it.
#[cfg(unix)]
#[test]
fn the_manual_command_quotes_a_folder_so_that_nothing_in_it_expands() {
    let files = files_for(Mode::NearExact, false);
    let command = manual_command(Path::new(r#"/tmp/a b$HOME`id`"q"\n's"#), &files[2..3]);
    assert!(
        command.ends_with(r#"--local-dir '/tmp/a b$HOME`id`"q"\n'\''s'"#),
        "{command}"
    );
    assert!(manual_command(Path::new("/home/u/.cache/x"), &files[2..3]).ends_with("--local-dir /home/u/.cache/x"));
}

#[test]
fn urls_resolve_the_pinned_revision() {
    assert_eq!(
        url(published("tokenizer.json").unwrap()),
        "https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu/resolve/\
         8a9f909dd6f7ebe3082183fd46aef147c3853c62/tokenizer.json"
    );
}

#[cfg(feature = "download")]
#[test]
fn content_range_gives_the_first_byte_and_the_total() {
    use super::hub::content_range;
    use ureq::http::{HeaderMap, HeaderValue, header::CONTENT_RANGE};
    let parse = |value: &'static str| {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_RANGE, HeaderValue::from_static(value));
        content_range(&headers)
    };
    assert_eq!(parse("bytes 100-199/2000"), Some((100, Some(2_000))));
    assert_eq!(parse("bytes 0-0/*"), Some((0, None)));
    assert_eq!(parse("bytes */2000"), None);
    assert_eq!(parse("items 1-2/3"), None);
    assert_eq!(content_range(&HeaderMap::new()), None);
}

/// The agent refuses a plain `http://` URL before it connects, which is
/// what a redirect to one asks for: each hop is checked as a request.
#[cfg(feature = "download")]
#[test]
fn the_agent_requests_and_follows_https_only() {
    let error = super::hub::config()
        .new_agent()
        .get("http://127.0.0.1:9/tokenizer.json")
        .call()
        .unwrap_err();
    assert!(matches!(error, ureq::Error::RequireHttpsOnly(_)), "{error}");
}

/// A SOCKS proxy fails the download before any connection, naming the
/// variable it came from (the first valid one, in ureq's order) but not its
/// URL, which can hold a password, and whether or not `NO_PROXY` exempts
/// `huggingface.co`, since a redirect goes to another host; an HTTP proxy or
/// none is used.
#[cfg(feature = "download")]
#[test]
fn a_socks_proxy_is_refused_naming_its_variable() {
    use super::hub::refuse_socks;
    use ureq::{Proxy, ProxyProtocol};
    let socks = "socks5://user:secret@127.0.0.1:1080";
    let expected = "all_proxy names a socks5 proxy, which focr cannot use (it speaks only to HTTP and HTTPS proxies): \
                    set all_proxy to an HTTP proxy, unset it for this command, or fetch the files yourself with \
                    `hf download` (`focr doctor` prints the command) and name their folder with --model";
    let named = |name: &str| match name {
        "ALL_PROXY" => Some("not a url".to_owned()),
        "all_proxy" => Some(socks.to_owned()),
        _ => None,
    };
    let error = refuse_socks(Some(&Proxy::new(socks).unwrap()), named)
        .unwrap_err()
        .to_string();
    assert_eq!(error, expected);

    // An exemption of the first host does not cover what it redirects to.
    for exempt in ["huggingface.co", "*"] {
        let proxy = Proxy::builder(ProxyProtocol::Socks5)
            .host("127.0.0.1")
            .port(1080)
            .no_proxy(exempt)
            .username("user")
            .password("secret")
            .build()
            .unwrap();
        assert!(
            proxy.is_no_proxy(&"https://huggingface.co/".parse().unwrap()),
            "{exempt}"
        );
        // A proxy built field by field spells its protocol in capitals.
        let error = refuse_socks(Some(&proxy), named).unwrap_err().to_string();
        assert_eq!(error, expected.replace("socks5", "SOCKS5"), "{exempt}");
    }

    let http = Proxy::new("http://127.0.0.1:3128").unwrap();
    assert!(refuse_socks(Some(&http), |_| Some("http://127.0.0.1:3128".to_owned())).is_ok());
    assert!(refuse_socks(None, |_| None).is_ok());
}

#[cfg(not(feature = "download"))]
#[test]
fn a_build_without_download_support_says_so_with_the_manual_command() {
    let dir = tempfile::tempdir().unwrap();
    let files = files_for(Mode::NearExact, false);
    let held = super::lock(dir.path(), &files, &mut |_| {}).unwrap();
    let error = fetch(&held, &files, &mut |_| {}).unwrap_err().to_string();
    assert!(error.contains("no downloader"), "{error}");
    assert!(error.ends_with(&manual_command(dir.path(), &files)), "{error}");
    let names: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, [LOCK_FILE]);
}

/// Downloads three published files (about 20 MB) through the real network
/// source into `FOCR_FETCH_LIVE_DIR`, then plants half of the draft head as
/// its part and checks that the next fetch resumes from there.
#[cfg(feature = "download")]
#[test]
#[ignore = "downloads about 20 MB from huggingface.co into FOCR_FETCH_LIVE_DIR"]
fn live_download_resumes_and_verifies() {
    let dir = PathBuf::from(std::env::var_os("FOCR_FETCH_LIVE_DIR").expect("set FOCR_FETCH_LIVE_DIR"));
    let names = ["tokenizer_config.json", "tokenizer.json", DRAFT_HEAD_W4_FILE];
    let files: Vec<&Published> = names.iter().map(|name| published(name).unwrap()).collect();
    let digest = |file: &Published| format!("{:x}", Sha256::digest(fs::read(dir.join(file.name)).unwrap()));
    let held = super::lock(&dir, &files, &mut |_| {}).unwrap();
    let mut events = Vec::new();
    fetch(&held, &files, &mut |event| events.push(event.clone())).unwrap();
    assert!(missing(&dir, &files).is_empty());
    for file in &files {
        assert_eq!(digest(file), file.sha256, "{}", file.name);
    }
    report("first fetch", &events);

    let head = files[2];
    let bytes = fs::read(dir.join(head.name)).unwrap();
    let half = head.size / 2;
    fs::remove_file(dir.join(head.name)).unwrap();
    fs::write(dir.join(format!("{}.part", head.name)), &bytes[..half as usize]).unwrap();
    events.clear();
    fetch(&held, &files, &mut |event| events.push(event.clone())).unwrap();
    report("resumed fetch", &events);
    assert_eq!(events.first(), Some(&start(head, half)));
    assert_eq!(events.last(), Some(&Event::Done { name: head.name }));
    assert_eq!(digest(head), head.sha256);
    assert!(!dir.join(format!("{}.part", head.name)).exists());

    // Where the draft head's bytes come from: the Hub redirects large files.
    let mut hub = super::hub::Hub::new().unwrap();
    let Ok(body) = hub.open(head, head.size - 16) else {
        panic!("a range request for the last 16 bytes failed");
    };
    eprintln!("range request for the last 16 bytes served by {}", body.origin);
    assert_eq!((body.start, body.total), (head.size - 16, Some(head.size)));
    let mut tail = Vec::new();
    let mut reader = body.reader;
    reader.read_to_end(&mut tail).unwrap();
    assert_eq!(tail, &bytes[bytes.len() - 16..]);
}

/// Print a summary of `events` for the live test's log.
#[cfg(feature = "download")]
fn report(label: &str, events: &[Event]) {
    let received = events
        .iter()
        .filter(|event| matches!(event, Event::Received { .. }))
        .count();
    eprintln!("{label}: {received} Received events");
    for event in events {
        if !matches!(event, Event::Received { .. }) {
            eprintln!("  {event:?}");
        }
    }
}

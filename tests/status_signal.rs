//! A signal ends `focr` while its status line is drawn on a terminal, even
//! when the terminal does not take the bytes that clear the line: output
//! held by `tcflow` or by Ctrl-S must not keep the process alive, and a
//! terminal that takes output still gets the line cleared.
//!
//! No weights: the run waits for another download's lock with the line
//! drawn, as when two runs start the first-use download at once. The test
//! holds that lock in a temporary cache folder, behind a proxy that refuses
//! every connection.
//!
//! Linux only: a Linux pseudo-terminal blocks a writer as soon as its
//! output is held, where others queue the bytes, and the cache folder is
//! redirected through `XDG_CACHE_HOME`.
#![cfg(all(target_os = "linux", feature = "download"))]

use std::{
    fs::{self, File},
    io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::process::ExitStatusExt,
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    ptr,
    time::{Duration, Instant},
};

use image::{ImageFormat, Rgb, RgbImage};
use serde_json::Value;

/// How long the run may take to reach the wait, and to end once signalled.
const PATIENCE: Duration = Duration::from_secs(20);

/// The bytes that clear the status line.
const CLEAR: &[u8] = b"\r\x1b[2K";

/// A new pseudo-terminal: its master and its slave.
fn pty() -> (OwnedFd, OwnedFd) {
    let (mut master, mut slave) = (-1, -1);
    // SAFETY: openpty writes two descriptors through the pointers; the
    // name, terminal settings and window size may be null.
    let status = unsafe { libc::openpty(&mut master, &mut slave, ptr::null_mut(), ptr::null(), ptr::null()) };
    assert_eq!(status, 0, "openpty: {}", io::Error::last_os_error());
    // SAFETY: both descriptors are open and owned by nothing else.
    unsafe { (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) }
}

/// Hold or release the output of the terminal `slave` (`tcflow`).
fn flow(slave: &OwnedFd, action: libc::c_int) {
    // SAFETY: `slave` is an open terminal descriptor.
    let status = unsafe { libc::tcflow(slave.as_raw_fd(), action) };
    assert_eq!(status, 0, "tcflow: {}", io::Error::last_os_error());
}

/// What the terminal's `master` shows within `wait`; empty when nothing
/// came, and the bytes so far when the slave side has closed.
fn read_within(master: &OwnedFd, wait: Duration) -> Vec<u8> {
    let mut target = libc::pollfd {
        fd: master.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let millis = wait.as_millis().try_into().unwrap();
    // SAFETY: `target` is one valid pollfd for the call.
    if unsafe { libc::poll(&mut target, 1, millis) } != 1 || target.revents & libc::POLLIN == 0 {
        return Vec::new();
    }
    let mut buffer = [0; 4096];
    // SAFETY: `buffer` is valid for writes of its length.
    let read = unsafe { libc::read(master.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len()) };
    // A master whose slaves have all closed reads EIO.
    buffer[..usize::try_from(read).unwrap_or(0)].to_vec()
}

/// A run of `focr` on a page, waiting for the download lock that the
/// test holds, with its stdout and stderr on a pseudo-terminal.
struct Waiting {
    /// The run.
    child: Child,
    /// The terminal's master, which the test reads.
    master: OwnedFd,
    /// The terminal the run writes to.
    slave: OwnedFd,
    /// The download lock, held while the run waits for it.
    _lock: File,
    /// Holds the working directory, the home and the cache folder.
    _root: tempfile::TempDir,
}

impl Waiting {
    /// Start the run and return once it says that it waits for the lock.
    fn start() -> Self {
        let root = tempfile::tempdir().unwrap();
        for dir in ["work", "home", "cache"] {
            fs::create_dir(root.path().join(dir)).unwrap();
        }
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(root.path().join("work/page.png"), ImageFormat::Png)
            .unwrap();
        let output = focr(root.path(), &["--offline", "doctor", "--json"]).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let record: Value = serde_json::from_slice(&output.stdout).unwrap();
        let cache = PathBuf::from(record["model_lookup"]["cache"]["dir"].as_str().unwrap());
        assert!(cache.starts_with(root.path().join("cache")), "{}", cache.display());
        fs::create_dir_all(&cache).unwrap();
        let lock = File::create(cache.join(".focr-download.lock")).unwrap();
        lock.lock().unwrap();

        let (master, slave) = pty();
        let child = focr(root.path(), &["page.png"])
            .env("TERM", "xterm-256color")
            .stdin(Stdio::null())
            .stdout(slave.try_clone().unwrap())
            .stderr(slave.try_clone().unwrap())
            .spawn()
            .unwrap();
        let mut run = Self {
            child,
            master,
            slave,
            _lock: lock,
            _root: root,
        };
        let began = Instant::now();
        let mut shown = Vec::new();
        while !String::from_utf8_lossy(&shown).contains("waiting for it to finish") {
            assert!(
                began.elapsed() < PATIENCE,
                "the run never waited for the lock: {}",
                String::from_utf8_lossy(&shown)
            );
            assert!(
                run.child.try_wait().unwrap().is_none(),
                "{}",
                String::from_utf8_lossy(&shown)
            );
            shown.extend(read_within(&run.master, Duration::from_millis(100)));
        }
        // The line is drawn again after the warning, every 100 ms.
        shown.extend(read_within(&run.master, Duration::from_millis(300)));
        assert!(String::from_utf8_lossy(&shown).contains("load"), "no status line");
        run
    }

    /// Send `signal` and wait for the run to end, reading the terminal
    /// unless its output is held; the signal that ended it and what the
    /// terminal showed after `signal` was sent. A run still alive after
    /// [`PATIENCE`] has its output released and is killed, and the test
    /// fails.
    fn end_by(mut self, signal: libc::c_int, held: bool) -> (Option<i32>, Vec<u8>) {
        // SAFETY: kill(2) on the run's own process id.
        assert_eq!(unsafe { libc::kill(self.child.id() as libc::pid_t, signal) }, 0);
        let began = Instant::now();
        let mut shown = Vec::new();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                // Whatever the run wrote before it ended.
                if !held {
                    shown.extend(read_within(&self.master, Duration::from_millis(200)));
                }
                return (status.signal(), shown);
            }
            if began.elapsed() > PATIENCE {
                flow(&self.slave, libc::TCOON);
                self.child.kill().unwrap();
                self.child.wait().unwrap();
                panic!("the run outlived signal {signal} by {PATIENCE:?}");
            }
            if held {
                std::thread::sleep(Duration::from_millis(20));
            } else {
                shown.extend(read_within(&self.master, Duration::from_millis(20)));
            }
        }
    }
}

/// `focr` run from `root`'s working directory with no config file, its
/// home and cache folder in `root`, and a proxy that refuses every
/// connection.
fn focr(root: &Path, arguments: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    command
        .current_dir(root.join("work"))
        .env("HOME", root.join("home"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env_remove("NO_PROXY")
        .env_remove("no_proxy");
    for proxy in [
        "ALL_PROXY",
        "all_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ] {
        command.env(proxy, "http://127.0.0.1:9");
    }
    command.arg("--no-config").args(arguments);
    command
}

#[test]
fn sigterm_clears_the_line_on_a_terminal_that_takes_output() {
    let (signal, shown) = Waiting::start().end_by(libc::SIGTERM, false);
    assert_eq!(signal, Some(libc::SIGTERM));
    assert!(shown.ends_with(CLEAR), "{:?}", String::from_utf8_lossy(&shown));
}

#[test]
fn sigterm_ends_a_run_whose_terminal_output_is_held() {
    let run = Waiting::start();
    flow(&run.slave, libc::TCOOFF);
    // Long enough for the line's next redraw to block on the terminal.
    std::thread::sleep(Duration::from_millis(300));
    let (signal, _) = run.end_by(libc::SIGTERM, true);
    assert_eq!(signal, Some(libc::SIGTERM));
}

#[test]
fn sigterm_ends_a_run_after_ctrl_s() {
    let run = Waiting::start();
    // Ctrl-S typed at the terminal stops its output (IXON). The signal is
    // SIGTERM, not the SIGINT of a Ctrl-C, which a test run started in the
    // background of a shell without job control would pass on ignored.
    let ctrl_s = [0x13];
    // SAFETY: `ctrl_s` is valid for reads of its length.
    assert_eq!(
        unsafe { libc::write(run.master.as_raw_fd(), ctrl_s.as_ptr().cast(), 1) },
        1
    );
    std::thread::sleep(Duration::from_millis(300));
    let (signal, _) = run.end_by(libc::SIGTERM, true);
    assert_eq!(signal, Some(libc::SIGTERM));
}

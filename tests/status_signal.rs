//! A signal ends `focr` while its status thread is blocked writing to a
//! paused Linux pseudo-terminal. The run waits for a download lock, so it
//! draws its status without loading weights or reaching the network.
#![cfg(all(target_os = "linux", feature = "download"))]

use std::{
    fs::{self, File},
    io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::process::ExitStatusExt,
    },
    path::PathBuf,
    process::Child,
    ptr,
    time::{Duration, Instant},
};

#[path = "support/images.rs"]
mod images;
use serde_json::Value;
#[path = "support/cli_run.rs"]
mod cli_run;

/// How long the run may take to reach the wait, and to end once signalled.
const PATIENCE: Duration = Duration::from_secs(20);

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
        images::white_png(&root.path().join("work/page.png"));
        let isolation = cli_run::Isolation {
            cache: "cache".into(),
            config: None,
            removals: &[],
        };
        let output = isolation
            .command(root.path(), &["--no-config", "--offline", "doctor", "--json"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let record: Value = serde_json::from_slice(&output.stdout).unwrap();
        let cache = PathBuf::from(record["model_lookup"]["cache"]["dir"].as_str().unwrap());
        assert!(cache.starts_with(root.path().join("cache")), "{}", cache.display());
        fs::create_dir_all(&cache).unwrap();
        let lock = File::create(cache.join(".focr-download.lock")).unwrap();
        lock.lock().unwrap();

        let (master, slave) = pty();
        let child = isolation
            .command(root.path(), &["--no-config", "page.png"])
            .env("TERM", "xterm-256color")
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

    /// Send SIGTERM and wait for the run to end while output is held.
    fn end_by_sigterm(mut self) {
        // SAFETY: kill(2) on the run's own process id.
        assert_eq!(unsafe { libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM) }, 0);
        let began = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert_eq!(status.signal(), Some(libc::SIGTERM));
                return;
            }
            if began.elapsed() > PATIENCE {
                flow(&self.slave, libc::TCOON);
                self.child.kill().unwrap();
                self.child.wait().unwrap();
                panic!("the run outlived SIGTERM by {PATIENCE:?}");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn sigterm_ends_a_run_whose_terminal_output_is_held() {
    let run = Waiting::start();
    flow(&run.slave, libc::TCOOFF);
    // Long enough for the line's next redraw to block on the terminal.
    std::thread::sleep(Duration::from_millis(300));
    run.end_by_sigterm();
}

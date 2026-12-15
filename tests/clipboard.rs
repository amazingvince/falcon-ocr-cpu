//! `focr --clipboard` without a model and without a clipboard: the usage
//! errors, and the failures of a session or a build that has none. No test
//! here reads the clipboard of a real desktop: where a session could have
//! one, the display variables are removed from the child.
use std::{
    path::Path,
    process::{Child, Command, Output, Stdio},
    time::{Duration, Instant},
};

/// `focr --model <absent dir> <arguments>`, run from `directory`, with no
/// display in its environment, no config file and a stdin that never ends:
/// a run that read stdin would never finish. Killed (and the test failed)
/// after a minute.
fn focr(directory: &Path, arguments: &[&str]) -> Output {
    let mut child: Child = Command::new(env!("CARGO_BIN_EXE_focr"))
        .current_dir(directory)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .arg("--no-config")
        .arg("--model")
        .arg(directory.join("no-model"))
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > deadline {
            child.kill().unwrap();
            panic!("focr {arguments:?} did not finish: it blocked on its input");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    // The child's end of stdin is still open here, so it was never at its end.
    child.wait_with_output().unwrap()
}

/// The standard error of a run that failed with exit code `code` and wrote
/// nothing to stdout.
fn failure(output: &Output, code: i32) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(code), "{stderr}");
    assert!(
        output.stdout.is_empty(),
        "stdout: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    stderr
}

/// The clipboard is the only input: beside page images or a list it is a
/// usage error, which exits 2.
#[test]
fn the_clipboard_cannot_be_combined_with_other_inputs() {
    let directory = tempfile::tempdir().unwrap();
    for arguments in [
        &["--clipboard", "page.png"][..],
        &["-c", "page.png"],
        &["run", "--clipboard", "--list", "pages.txt"],
    ] {
        let stderr = failure(&focr(directory.path(), arguments), 2);
        assert!(stderr.contains("--clipboard"), "{arguments:?}: {stderr}");
        assert!(stderr.contains("cannot be used with"), "{arguments:?}: {stderr}");
    }
}

/// Without a graphical session the run stops before it calls the clipboard,
/// and says what to do instead.
#[cfg(all(feature = "clipboard", unix, not(target_os = "macos")))]
#[test]
fn without_a_graphical_session_the_clipboard_is_not_read() {
    let directory = tempfile::tempdir().unwrap();
    for arguments in [&["--clipboard"][..], &["run", "-c"]] {
        let stderr = failure(&focr(directory.path(), arguments), 1);
        assert!(
            stderr.starts_with("error: there is no graphical session to read the clipboard from"),
            "{arguments:?}: {stderr}"
        );
        assert!(stderr.contains("`focr < page.png`"), "{arguments:?}: {stderr}");
    }
}

/// A build without the feature parses the flag and refuses it when it runs.
#[cfg(not(feature = "clipboard"))]
#[test]
fn a_build_without_clipboard_support_says_so() {
    let directory = tempfile::tempdir().unwrap();
    let stderr = failure(&focr(directory.path(), &["--clipboard"]), 1);
    assert!(
        stderr.contains("this build has no clipboard support; pipe the file in instead (`focr < page.png`)"),
        "{stderr}"
    );
}

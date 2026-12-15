//! A command whose reader closes stdout early (`focr doctor | head -1`)
//! stops and exits 1 without a word, where printing would panic and exit
//! 101. No model is needed: the doctor reports and the router print without
//! one.
use std::{
    path::Path,
    process::{Command, Output, Stdio},
};

use image::{ImageFormat, Rgb, RgbImage};

/// `focr` with `args` and no config file, run from `directory`, whose
/// stdout is a pipe that nobody reads any more: every write to it fails.
fn closed_stdout(directory: &Path, args: &[&str]) -> Output {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    Command::new(env!("CARGO_BIN_EXE_focr"))
        .current_dir(directory)
        .arg("--no-config")
        .args(args)
        .stdin(Stdio::null())
        .stdout(writer)
        .stderr(Stdio::piped())
        .output()
        .unwrap()
}

#[test]
fn a_closed_stdout_ends_a_report_quietly() {
    let directory = tempfile::tempdir().unwrap();
    let page = directory.path().join("page.png");
    RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
        .save_with_format(&page, ImageFormat::Png)
        .unwrap();
    for args in [
        &["--model", "absent", "doctor"][..],
        &["--model", "absent", "--json", "doctor"],
        &["--model", "absent", "eval", "doctor"],
        &["--model", "absent", "eval", "doctor", "--text"],
        &["eval", "route", "page.png", "page.png"],
    ] {
        let output = closed_stdout(directory.path(), args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
        assert_eq!(stderr, "", "{args:?}");
    }
}

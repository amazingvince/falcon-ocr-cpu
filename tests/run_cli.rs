//! Single-image CLI input and usage contracts. Ignored generation cases
//! share this executable through `tests/run_cli/weights.rs`.
use std::{
    fs,
    io::Write,
    process::{Command, Output, Stdio},
};

#[path = "support/run_case.rs"]
mod run_case;
use run_case::files::write_file;
use run_case::{Case, arg};
#[path = "support/cli_run.rs"]
mod cli_run;
use cli_run::{cli, failure};
/// The cases that need real weights, all ignored.
#[path = "run_cli/weights.rs"]
mod weights;

/// The error of a run that reached the absent model folder.
const NO_MODEL: &str = "no near-exact model in";

#[test]
fn falcon_ocr_is_focr_under_its_former_name() {
    let falcon_ocr = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_falcon-ocr"));
        command.arg("--no-config");
        command
    };
    let version = cli(None, None, None).arg("--version").output().unwrap();
    let former = falcon_ocr().arg("--version").output().unwrap();
    assert!(version.status.success() && former.status.success());
    assert_eq!(former.stdout, version.stdout);
    assert!(String::from_utf8_lossy(&version.stdout).starts_with("focr "));
    let help = falcon_ocr().arg("--help").output().unwrap();
    assert!(help.status.success());
    let help = String::from_utf8_lossy(&help.stdout);
    assert!(help.contains("Usage: focr [OPTIONS] [IMAGE]"), "{help}");
    assert!(!help.contains("Usage: falcon-ocr"), "{help}");
}

#[test]
fn an_image_without_run_uses_the_same_recognition_path() {
    let case = Case::new();
    let valid = arg(&case.valid);
    let bare = cli(None, None, None)
        .current_dir(case.directory.path())
        .arg("--model")
        .arg(case.path("no-model"))
        .arg(valid)
        .output()
        .unwrap();
    failure(&bare, 1, Some(NO_MODEL));
    let run = case.run(&[], &[valid]);
    assert_eq!((bare.status.code(), bare.stderr), (run.status.code(), run.stderr));
    let typo = cli(None, None, None)
        .current_dir(case.directory.path())
        .arg("doctr")
        .output()
        .unwrap();
    let stderr = failure(&typo, 1, Some("reading image doctr"));
    assert!(stderr.contains("a similar subcommand exists: 'doctor'"), "{stderr}");
}

#[test]
fn bad_images_fail_before_the_model_loads() {
    let case = Case::new();
    let missing = case.path("missing.png");
    let empty = write_file(case.directory.path(), "empty.png", b"");
    let svg = write_file(case.directory.path(), "page.svg", b"<svg/>");
    let directory = case.path("folder.png");
    fs::create_dir(&directory).unwrap();
    for (image, expected) in [
        (&missing, "reading image"),
        (&empty, "format"),
        (&svg, "expected PNG, JPEG, WebP, TIFF, BMP, GIF, ICO or PNM"),
        (&directory, "reading image"),
    ] {
        failure(&case.run(&[], &[arg(image)]), 1, Some(expected));
    }
    let cut = write_file(case.directory.path(), "cut.png", &fs::read(&case.valid).unwrap()[..24]);
    let cut = case.run(&[], &[arg(&cut)]);
    let stderr = failure(&cut, 1, Some("error:"));
    assert!(
        !stderr.contains(NO_MODEL),
        "the truncated PNG must fail before model lookup: {stderr}"
    );
    let output = case.run(&[], &[arg(&case.valid), "--max-new-tokens", "0"]);
    failure(&output, 2, Some("'--max-new-tokens <N>': must be in 1..=16383"));
}

/// Recognition with bytes piped to stdin and no installed model.
fn piped(case: &Case, args: &[&str], stdin: &[u8]) -> Output {
    let mut child = cli(None, None, None)
        .current_dir(case.directory.path())
        .arg("--model")
        .arg(case.path("no-model"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _ = child.stdin.take().unwrap().write_all(stdin);
    child.wait_with_output().unwrap()
}

#[test]
fn stdin_is_one_image_when_named_or_implicitly_piped() {
    let case = Case::new();
    let png = fs::read(&case.valid).unwrap();
    for args in [&[][..], &["-"], &["run"], &["run", "-", "--json"]] {
        failure(&piped(&case, args, &png), 1, Some(NO_MODEL));
    }
    failure(&piped(&case, &[], &png[..40]), 1, Some("decoding the image on stdin"));
    for text in [
        &b"valid.png\n"[..],
        &b"# pages\nvalid.png\n"[..],
        &b"\xff\xfe\x00data"[..],
    ] {
        failure(&piped(&case, &["-"], text), 1, Some("decoding the image on stdin"));
    }
    failure(&piped(&case, &[], b""), 1, Some("stdin is empty"));
    let no_input = case.run(&[], &[]);
    failure(&no_input, 2, Some("no input:"));
    let named_empty = case.run(&[], &["-"]);
    failure(&named_empty, 1, Some("stdin is empty"));
    // A named file does not consume unrelated piped bytes.
    failure(&piped(&case, &[arg(&case.valid)], b"not an image"), 1, Some(NO_MODEL));
}

#[test]
fn recognition_accepts_exactly_one_input_source() {
    let case = Case::new();
    let valid = arg(&case.valid);
    for args in [
        &[valid, valid][..],
        &[valid, "-"],
        &["-", "-"],
        &["-c", valid],
        &["-c", "-"],
    ] {
        let output = case.run(&[], args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        failure(&output, 2, Some("error:"));
    }
}

#[test]
fn removed_product_flags_are_usage_errors() {
    let case = Case::new();
    for flag in [
        "--list",
        "-o",
        "--output-dir",
        "--records",
        "--resume",
        "--keep-going",
        "--adaptive",
        "--pipeline",
        "--prefill-threads",
        "--escalate",
        "--batch-size",
        "--document-drafts",
    ] {
        for prefix in [&[][..], &["run"]] {
            let output = cli(None, None, None)
                .current_dir(case.directory.path())
                .args(prefix)
                .arg(flag)
                .arg(&case.valid)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2), "{prefix:?} {flag}");
            failure(&output, 2, Some("unexpected argument"));
        }
    }
    assert!(!case.path("artifacts").exists());
}

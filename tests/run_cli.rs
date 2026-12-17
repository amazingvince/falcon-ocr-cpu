//! Single-image CLI input and usage contracts. Ignored generation cases
//! share this executable through `tests/run_cli/weights.rs`.
use std::{
    fs,
    io::Write,
    process::{Command, Output, Stdio},
};

#[path = "support/run_case.rs"]
mod run_case;
use run_case::{Case, arg, assert_error, focr};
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
    let version = focr().arg("--version").output().unwrap();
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
    let bare = focr()
        .current_dir(case.directory.path())
        .arg("--model")
        .arg(case.path("no-model"))
        .arg(valid)
        .output()
        .unwrap();
    assert_error(&bare, NO_MODEL);
    let run = case.run(&[], &[valid]);
    assert_eq!((bare.status.code(), bare.stderr), (run.status.code(), run.stderr));
    let typo = focr().current_dir(case.directory.path()).arg("doctr").output().unwrap();
    let stderr = assert_error(&typo, "reading image doctr");
    assert!(stderr.contains("a similar subcommand exists: 'doctor'"), "{stderr}");
}

#[test]
fn bad_images_fail_before_the_model_loads() {
    let case = Case::new();
    let missing = case.path("missing.png");
    let empty = case.write("empty.png", b"");
    let gif = case.write("page.gif", b"GIF89a");
    let directory = case.path("folder.png");
    fs::create_dir(&directory).unwrap();
    for (image, expected) in [
        (&missing, "reading image"),
        (&empty, "format"),
        (&gif, "only PNG and JPEG"),
        (&directory, "reading image"),
    ] {
        assert_error(&case.run(&[], &[arg(image)]), expected);
    }
    let cut = case.write("cut.png", &fs::read(&case.valid).unwrap()[..24]);
    let cut = case.run(&[], &[arg(&cut)]);
    let stderr = assert_error(&cut, "error:");
    assert!(
        !stderr.contains(NO_MODEL),
        "the truncated PNG must fail before model lookup: {stderr}"
    );
    let output = case.run(&[], &[arg(&case.valid), "--max-new-tokens", "0"]);
    assert_eq!(output.status.code(), Some(2));
    assert_error(&output, "'--max-new-tokens <N>': must be in 1..=16383");
}

/// Recognition with bytes piped to stdin and no installed model.
fn piped(case: &Case, args: &[&str], stdin: &[u8]) -> Output {
    let mut child = focr()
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
        assert_error(&piped(&case, args, &png), NO_MODEL);
    }
    assert_error(&piped(&case, &[], &png[..40]), "decoding the image on stdin");
    for text in [
        &b"valid.png\n"[..],
        &b"# pages\nvalid.png\n"[..],
        &b"\xff\xfe\x00data"[..],
    ] {
        assert_error(&piped(&case, &["-"], text), "decoding the image on stdin");
    }
    assert_error(&piped(&case, &[], b""), "stdin is empty");
    let no_input = case.run(&[], &[]);
    assert_eq!(no_input.status.code(), Some(2));
    assert_error(&no_input, "no input:");
    let named_empty = case.run(&[], &["-"]);
    assert_eq!(named_empty.status.code(), Some(1));
    assert_error(&named_empty, "stdin is empty");
    // A named file does not consume unrelated piped bytes.
    assert_error(&piped(&case, &[arg(&case.valid)], b"not an image"), NO_MODEL);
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
        assert_error(&output, "error:");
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
            let output = focr()
                .current_dir(case.directory.path())
                .args(prefix)
                .arg(flag)
                .arg(&case.valid)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2), "{prefix:?} {flag}");
            assert_error(&output, "unexpected argument");
        }
    }
    assert!(!case.path("artifacts").exists());
}

//! Recognition with real weights. These ignored cases remain in the
//! `run_cli` test executable, which the weight gate invokes explicitly.
use std::{fs, io::Write, path::Path, process::Stdio};

use super::cli_run::cli;
use super::run_case::{Case, arg};

#[test]
#[ignore = "requires the published near-exact, fast and W4 packed models"]
fn research_batch_preserves_tokens_order_append_and_failure_records() {
    let case = Case::new();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let packed = root.join("artifacts/packed");
    let page = root.join("docs/assets/note.png");
    let manifest = case.path("pages.txt");
    fs::write(&manifest, format!("{}\n", page.display()).repeat(5)).unwrap();
    for mode in ["near-exact", "fast", "w4"] {
        let expected = cli(None, None, None)
            .arg("--model")
            .arg(&packed)
            .args(["--mode", mode, "--json", "--max-new-tokens", "8"])
            .arg(&page)
            .output()
            .unwrap();
        assert!(
            expected.status.success(),
            "{}",
            String::from_utf8_lossy(&expected.stderr)
        );
        let expected: serde_json::Value = serde_json::from_slice(&expected.stdout).unwrap();
        for pipeline in [false, true] {
            let records = case.path(&format!("{mode}-{pipeline}.jsonl"));
            let mut command = cli(None, None, None);
            command
                .arg("--model")
                .arg(&packed)
                .args([
                    "eval",
                    "batch",
                    "--mode",
                    mode,
                    "--batch-size",
                    "4",
                    "--max-new-tokens",
                    "8",
                    "--list",
                ])
                .arg(&manifest)
                .arg("--records")
                .arg(&records);
            if pipeline {
                command.arg("--pipeline");
            }
            let result = command.output().unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(result.status.success(), "{stderr}");
            assert!(result.stdout.is_empty());
            assert_eq!(stderr.matches("loaded in").count(), 1, "{stderr}");
            let rows: Vec<serde_json::Value> = fs::read_to_string(&records)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            assert_eq!(rows.len(), 5);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row["page"], i);
                assert_eq!(row["path"], serde_json::json!(page));
                assert_eq!(row["token_ids"], expected["token_ids"], "{mode} pipeline={pipeline}");
                assert_eq!(row["plan"]["mode"], expected["plan"]["mode"]);
                assert!(row["options"].is_object());
            }
        }
    }
    fs::write(
        &manifest,
        format!("{}\nmissing.png\n{}\n", page.display(), page.display()),
    )
    .unwrap();
    let records = case.path("failures.jsonl");
    let command = || {
        let mut command = cli(None, None, None);
        command
            .current_dir(case.directory.path())
            .arg("--model")
            .arg(&packed)
            .args([
                "eval",
                "batch",
                "--batch-size",
                "4",
                "--pipeline",
                "--keep-going",
                "--max-new-tokens",
                "8",
                "--list",
            ])
            .arg(&manifest)
            .arg("--records")
            .arg(&records);
        command
    };
    for expected_lines in [3, 6] {
        let result = command().output().unwrap();
        assert_eq!(
            result.status.code(),
            Some(1),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let rows: Vec<serde_json::Value> = fs::read_to_string(&records)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), expected_lines);
        for chunk in rows.chunks(3) {
            assert!(chunk[0]["token_ids"].is_array());
            assert!(chunk[1]["error"].as_str().unwrap().contains("missing.png"));
            assert!(chunk[2]["token_ids"].is_array());
            assert_eq!(chunk[1]["page"], 1);
        }
    }
    #[cfg(unix)]
    if Path::new("/dev/full").exists() {
        let result = cli(None, None, None)
            .arg("--model")
            .arg(&packed)
            .args(["eval", "batch", "--batch-size", "4", "--max-new-tokens", "8", "--list"])
            .arg(&manifest)
            .args(["--records", "/dev/full"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains("not written"), "{stderr}");
        assert!(stderr.contains("1 failed"), "{stderr}");
        assert!(stderr.contains("writing records /dev/full"), "{stderr}");
    }
}

#[test]
#[ignore = "requires artifacts/packed and the looping corpus page"]
fn text_output_warns_when_the_repetition_stop_ends_a_page() {
    let case = Case::new();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let page = root.join("artifacts/corpus/v3/95928a9b09ccac9e/canonical-rgb.png");
    let result = case.run_with(
        &root.join("artifacts/packed"),
        &[],
        &[arg(&page), "--max-new-tokens", "4096", "--text"],
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    assert!(stderr.contains("the repetition stop ended the page"), "{stderr}");
    assert!(stderr.contains("--stop-repetition=false"), "{stderr}");
    assert!(!result.stdout.is_empty());
}

#[test]
#[ignore = "requires the published near-exact file in artifacts/packed"]
fn text_and_json_report_the_same_single_image() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let args = [arg(&case.valid), "--max-new-tokens", "8"];
    let text = case.run_with(&packed, &["--color", "always"], &args);
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    let json = case.run_with(&packed, &["--color", "never"], &[&args[..], &["--json"]].concat());
    assert!(json.status.success(), "{}", String::from_utf8_lossy(&json.stderr));
    let record: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert!(record["plan"].is_object());
    assert!(record["timings"].is_object());
    assert!(record["token_ids"].is_array());
    assert!(record.get("error").is_none());
    assert_eq!(
        String::from_utf8(text.stdout).unwrap(),
        format!("{}\n", record["text"].as_str().unwrap())
    );
    assert!(!json.stdout.contains(&b'\x0c'));
    let colored = String::from_utf8(text.stderr).unwrap();
    let plain = String::from_utf8(json.stderr).unwrap();
    assert!(colored.contains("\x1b[36mtext"), "{colored}");
    assert!(plain.contains("json │ ") && !plain.contains('\x1b'), "{plain}");
    let counts = plain.lines().find(|line| line.contains(" char")).unwrap();
    assert!(counts.contains(" word") && counts.contains(" line"), "{counts}");
    assert!(colored.contains(counts.split_once(" │ ").unwrap().1), "{colored}");
}

#[test]
#[ignore = "requires the published near-exact file in artifacts/packed"]
fn piped_image_tokens_match_a_named_image_with_a_standalone_model_file() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let file = packed.join(falcon_ocr::Mode::NearExact.packed_file_name().unwrap());
    let command = || {
        let mut command = cli(None, None, None);
        command
            .current_dir(case.directory.path())
            .arg("--model")
            .arg(case.path("no-checkpoint"))
            .arg("--model-file")
            .arg(&file)
            .args(["--json", "--max-new-tokens", "8"]);
        command
    };
    let named = command().arg(&case.valid).output().unwrap();
    assert!(named.status.success(), "{}", String::from_utf8_lossy(&named.stderr));
    let named: serde_json::Value = serde_json::from_slice(&named.stdout).unwrap();
    for args in [&[][..], &["-"]] {
        let mut child = command()
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&fs::read(&case.valid).unwrap())
            .unwrap();
        let piped = child.wait_with_output().unwrap();
        assert!(piped.status.success(), "{}", String::from_utf8_lossy(&piped.stderr));
        let piped: serde_json::Value = serde_json::from_slice(&piped.stdout).unwrap();
        assert_eq!(piped["text"], named["text"]);
        assert_eq!(piped["token_ids"], named["token_ids"]);
    }
}

#[test]
#[ignore = "requires the published near-exact file in artifacts/packed"]
fn a_closed_stderr_does_not_stop_the_run() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let mut child = cli(None, None, None)
        .current_dir(case.directory.path())
        .arg("--model")
        .arg(&packed)
        .arg(&case.valid)
        .args(["--max-new-tokens", "8", "--json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success(), "{}", result.status);
    let record: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert!(record["token_ids"].is_array());
}

#[test]
#[ignore = "requires the published near-exact file in artifacts/packed"]
fn a_closed_stdout_stops_recognition_quietly() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let output = cli(None, None, None)
        .current_dir(case.directory.path())
        .arg("--model")
        .arg(&packed)
        .arg(&case.valid)
        .args(["--max-new-tokens", "2", "--json", "--quiet"])
        .stdout(writer)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(!stderr.contains("error:") && !stderr.contains("panicked"), "{stderr}");
}

#[test]
#[ignore = "requires the published model catalog and tokenizer in artifacts/packed"]
fn eval_reads_tokenizers_beside_each_packed_variant() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    for mode in [
        falcon_ocr::Mode::Exact,
        falcon_ocr::Mode::NearExact,
        falcon_ocr::Mode::Fast,
    ] {
        let file = packed.join(mode.packed_file_name().unwrap());
        let command = || {
            let mut command = cli(None, None, None);
            command
                .args(["eval", "--model"])
                .arg(case.path("no-checkpoint"))
                .arg("--model-file")
                .arg(&file);
            command
        };
        let doctor = command().args(["doctor", "--json"]).output().unwrap();
        assert!(doctor.status.success(), "{}", String::from_utf8_lossy(&doctor.stderr));
        let doctor: serde_json::Value = serde_json::from_slice(&doctor.stdout).unwrap();
        assert_eq!(doctor["files"]["tokenizer"]["present"], true);
        assert_eq!(
            doctor["files"]["tokenizer"]["path"],
            serde_json::json!(packed.join("tokenizer.json"))
        );
        assert_eq!(doctor["plan"]["tokenizer_dir"], serde_json::json!(packed));
        let report = case.path(&format!("{}.json", mode.label()));
        let output = command()
            .arg("bench")
            .arg(&case.valid)
            .args(["--warmup", "0", "--samples", "1", "--max-new-tokens", "8", "--report"])
            .arg(&report)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report: serde_json::Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
        assert_eq!(
            report["samples"][0]["outputs"][0]["plan"]["tokenizer_dir"],
            serde_json::json!(packed)
        );
    }
}

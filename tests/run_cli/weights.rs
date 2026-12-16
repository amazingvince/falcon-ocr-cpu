//! The `focr` command line with real weights: generation, resume, failure
//! recovery and model-file asset discovery. Every test is ignored and needs
//! the published files in `artifacts/packed` (and a corpus page where it
//! says so); the checks that need no weights are in `tests/run_cli.rs`,
//! whose test executable these belong to, so that `--test run_cli --
//! --ignored` runs them.
use std::{fs, path::Path, process::Stdio};

use super::run_case::{Case, arg, assert_error, focr};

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
    assert!(
        stderr.contains(&format!("warning: page 1/1 ({})", page.display())),
        "{stderr}"
    );
    assert!(stderr.contains("the repetition stop ended the page"), "{stderr}");
    assert!(stderr.contains("--stop-repetition=false"), "{stderr}");
    assert!(!result.stdout.is_empty());
    assert!(!result.stdout.starts_with(b"{\"path\""), "--text keeps stdout as text");
}

#[test]
#[ignore = "requires the published W4 and draft head in artifacts/packed"]
fn dense_adaptive_pages_keep_their_routes_across_batch_sizes() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let page = case.path("dense.png");
    image::RgbImage::from_pixel(128, 128, image::Rgb([16; 3]))
        .save(&page)
        .unwrap();
    for batch in ["1", "2"] {
        let out = case.path(&format!("dense-{batch}.jsonl"));
        let neighbor = falcon_ocr::book::held_path(&out);
        fs::write(&neighbor, "private notes").unwrap();
        let result = case.run_with(
            &packed,
            &["--mode", "w4", "--threads", "2", "--batch-size", batch],
            &[
                "--adaptive",
                "--max-new-tokens",
                "2",
                "--records",
                arg(&out),
                arg(&page),
                arg(&page),
            ],
        );
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let lines = fs::read_to_string(out).unwrap();
        assert_eq!(lines.lines().count(), 2);
        for line in lines.lines() {
            let record: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(record["route"]["max_dimension"], 1536);
        }
        assert_eq!(fs::read_to_string(neighbor).unwrap(), "private notes");
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires the published fast model and /dev/full"]
fn first_failed_write_counts_its_page_as_not_written_and_the_rest_as_not_run() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let page = arg(&case.valid);
    let result = case.run_with(
        &packed,
        &["--mode", "fast", "--threads", "2", "--batch-size", "1"],
        &["--max-new-tokens", "2", "--records", "/dev/full", page, page, page],
    );
    // The first page is shown on stdout, then its record cannot be written:
    // it was recognized, so it is not written and not failed, and with no
    // held file (the records file is not a regular file) the warning has
    // nothing to say about where it is kept.
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("0 done, 0 failed, 0 skipped, 1 not written, 2 not run"),
        "{stderr}"
    );
    assert!(
        stderr.contains("warning: 1 finished page(s) are not in the output\n"),
        "{stderr}"
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires the published near-exact model and /dev/full"]
fn a_failed_repeat_write_leaves_the_earlier_success_for_resume() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let run = |flags: &[&str]| {
        let mut args = vec!["--records", "book.jsonl", "--max-new-tokens", "2", arg(&case.valid)];
        args.extend_from_slice(flags);
        case.run_with(&packed, &["--threads", "2"], &args)
    };
    assert!(run(&[]).status.success());
    let records = case.path("book.jsonl");
    let before = fs::read(&records).unwrap();
    let failed = run(&["-o", "/dev/full"]);
    assert_eq!(failed.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&failed.stderr);
    assert!(stderr.contains("--resume skips 1 with successful records"), "{stderr}");
    let resumed = run(&["--resume"]);
    assert!(resumed.status.success());
    assert!(String::from_utf8_lossy(&resumed.stderr).contains("1 skipped"));
    assert_eq!(fs::read(records).unwrap(), before);
}

#[test]
#[ignore = "requires the published near-exact and fast files in artifacts/packed"]
fn a_resumed_run_repairs_the_output_and_runs_only_the_missing_pages() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let second = case.write("second.png", &fs::read(&case.valid).unwrap());
    let output = case.path("book.jsonl");
    let (first, second) = (arg(&case.valid), arg(&second));
    let records = |text: &str| -> Vec<serde_json::Value> {
        text.lines().map(|line| serde_json::from_str(line).unwrap()).collect()
    };
    let run = |inputs: &[&str]| {
        let mut run = inputs.to_vec();
        run.extend(["--max-new-tokens", "8", "--records", arg(&output), "--resume"]);
        let result = case.run_with(&packed, &[], &run);
        let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
        assert!(result.status.success(), "{stderr}");
        stderr
    };
    run(&[first]);
    let written = fs::read_to_string(&output).unwrap();
    assert_eq!(records(&written).len(), 1);
    // A crash cut the next record short; the resumed run removes it, skips
    // the first page and runs the second, as the input's second page.
    // The path goes through serde_json: on Windows it holds backslashes, which are
    // not valid JSON escapes written raw, and the cut record has to be a record cut
    // short rather than a syntax error.
    let path = serde_json::to_string(second).unwrap();
    fs::write(&output, format!("{written}{{\"path\":{path},\"te")).unwrap();
    let stderr = run(&[first, second]);
    assert!(
        stderr.contains(&format!("warning: {}: removed a last record cut short", arg(&output))),
        "{stderr}"
    );
    assert!(stderr.contains("pages: 1 done, 0 failed, 1 skipped"), "{stderr}");
    let resumed = records(&fs::read_to_string(&output).unwrap());
    assert_eq!(resumed.len(), 2);
    assert_eq!(
        (resumed[1]["path"].as_str(), resumed[1]["page"].as_u64()),
        (Some(second), Some(1))
    );
    assert_eq!(resumed[1]["token_ids"], resumed[0]["token_ids"], "the same image");
    fs::write(&output, &written).unwrap();
    let held = case.path("book.jsonl.held");
    let unrelated = format!("{}\n", resumed[1]);
    fs::write(&held, &unrelated).unwrap();
    fs::remove_file(second).unwrap();
    // An ordinary output beside this one cannot stand in for a missing input.
    let result = case.run_with(
        &packed,
        &[],
        &[second, "--resume", "--max-new-tokens", "8", "--records", arg(&output)],
    );
    assert_error(&result, "reading image");
    assert_eq!(fs::read_to_string(&output).unwrap(), written);
    assert_eq!(fs::read_to_string(&held).unwrap(), unrelated);

    // An owned recovery file is enough to append the missing page.
    let saved = serde_json::from_value(resumed[1].clone()).unwrap();
    let opts = serde_json::from_value(resumed[1]["options"].clone()).unwrap();
    falcon_ocr::book::Held::open(&output).hold(Path::new(second), 1, &saved, Some(&opts));
    let stderr = run(&[first, second]);
    assert!(stderr.contains("took over 1 finished page"), "{stderr}");
    assert_eq!(
        records(&fs::read_to_string(&output).unwrap())[1]["text"],
        resumed[1]["text"]
    );
    assert_eq!(fs::read_to_string(&held).unwrap(), unrelated);
    // An incompatible held attempt with a missing source leaves the output untouched.
    falcon_ocr::book::Held::open(&output).hold(Path::new(second), 1, &saved, Some(&opts));
    let torn = format!("{written}{{\"path\":");
    fs::write(&output, &torn).unwrap();
    let result = case.run_with(
        &packed,
        &[],
        &[second, "--resume", "--max-new-tokens", "7", "--records", arg(&output)],
    );
    assert_error(&result, "reading image");
    assert_eq!(fs::read_to_string(&output).unwrap(), torn);
    fs::remove_file(&held).unwrap();

    // A separate failure still allows cleanup of the held page's sidecar.
    fs::write(&output, &written).unwrap();
    let alternate = falcon_ocr::book::Held::open(&output).path().to_owned();
    let cut = case.write("cut.png", &fs::read(first).unwrap()[..24]);
    let result = case.run_with(
        &packed,
        &[],
        &[
            second,
            arg(&cut),
            "--keep-going",
            "--resume",
            "--max-new-tokens",
            "8",
            "--records",
            arg(&output),
        ],
    );
    assert!(!result.status.success());
    let partial = records(&fs::read_to_string(&output).unwrap());
    assert_eq!(partial[1]["path"], second);
    assert!(partial[2]["error"].is_string());
    assert!(!alternate.exists());
    // An escalated page stays skipped with either policy, but resuming
    // without --escalate must disclose that later loops would run otherwise,
    // once a page to read loads the model (a run that reads none loads none).
    let mut escalated = resumed[0].clone();
    escalated["escalated_from"] = serde_json::json!({"mode": "fast", "finish_reason": "repetition"});
    let written = format!("{escalated}\n");
    let third = case.write("third.png", &fs::read(first).unwrap());
    for escalate in [false, true] {
        fs::write(&output, &written).unwrap();
        let mut args = vec![first, arg(&third), "--max-new-tokens", "8", "--resume"];
        args.extend(["--records", arg(&output)]);
        if escalate {
            args.push("--escalate");
        }
        let result = case.run_with(&packed, &["--mode", "fast"], &args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        assert_eq!(stderr.contains("--escalate is off"), !escalate, "{stderr}");
        assert_eq!(stderr.contains("1 escalated from fast"), !escalate, "{stderr}");
        assert!(stderr.contains("pages: 1 done, 0 failed, 1 skipped"), "{stderr}");
        assert!(fs::read_to_string(&output).unwrap().starts_with(&written));
    }
}

#[test]
#[ignore = "requires the published near-exact file in artifacts/packed"]
fn keep_going_records_a_failing_page_and_runs_the_rest() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    // A truncated PNG passes the check before the model loads and fails
    // when its page runs.
    let cut = case.write("cut.png", &fs::read(&case.valid).unwrap()[..24]);
    let (valid, cut) = (arg(&case.valid), arg(&cut));
    let run = |name: &str, keep_going: bool| {
        let output = case.path(name);
        let mut run = vec![valid, cut, valid, "--max-new-tokens", "8", "--records", arg(&output)];
        if keep_going {
            run.push("--keep-going");
        }
        let result = case.run_with(&packed, &[], &run);
        let stderr = String::from_utf8_lossy(&result.stderr).into_owned();
        let records: Vec<serde_json::Value> = fs::read_to_string(&output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        (result.status.code(), stderr, records)
    };
    // With --keep-going: the failing page's error record, the others' results,
    // and a failed exit at the end.
    let (code, stderr, records) = run("kept.jsonl", true);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains("pages: 2 done, 1 failed, 0 skipped"), "{stderr}");
    assert!(stderr.contains("1 of 3 pages failed"), "{stderr}");
    // The failed page has one line, which counts the pages finished (2 of 3)
    // and gives the reason after the path, and no line beside it that counts
    // from 0.
    assert_eq!(stderr.matches(&format!(" failed  2/3  {cut}: ")).count(), 1, "{stderr}");
    assert!(!stderr.contains(&format!("page 1 ({cut})")), "{stderr}");
    let pages: Vec<_> = records.iter().map(|record| record["page"].as_u64()).collect();
    assert_eq!(pages, [Some(0), Some(1), Some(2)]);
    assert!(records[1]["error"].is_string() && records[1].get("token_ids").is_none());
    assert_eq!(records[2]["token_ids"], records[0]["token_ids"], "the same image");
    // Without it the run stops at the failing page, after the page before it.
    let (code, stderr, records) = run("stopped.jsonl", false);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(
        stderr.contains("pages: 1 done, 1 failed, 0 skipped, 1 not run"),
        "{stderr}"
    );
    assert_eq!(records.len(), 1);
}

#[test]
#[ignore = "requires the published near-exact file in artifacts/packed"]
fn a_closed_stderr_does_not_stop_the_run() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let output = case.path("book.jsonl");
    let valid = arg(&case.valid);
    // `run … 2>&1 | less`, and the pager quit: every diagnostic (the plan,
    // the summary) fails to write.
    let mut child = focr()
        .current_dir(case.directory.path())
        .arg("--model")
        .arg(&packed)
        .args(["run", valid, valid, "--max-new-tokens", "8", "--records", arg(&output)])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    let status = child.wait().unwrap();
    assert!(status.success(), "{status}");
    assert_eq!(fs::read_to_string(&output).unwrap().lines().count(), 2);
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
            let mut command = focr();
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

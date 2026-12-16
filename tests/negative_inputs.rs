//! First-release public input/error contracts. No test requests successful OCR.
//! Asset-dependent tests are opt-in: run with --include-ignored --test-threads=1.
use anyhow::Result;
use falcon_ocr::{
    Backend, GenerationOptions, Model, OcrResult, Pipeline, Runner, RunnerConfig,
    preprocess::{prepare_file, prepare_file_timed},
    runner::ControlFlow,
    tokenizer::OcrTokenizer,
    trace::Trace,
};
use image::{ImageFormat, Rgb, RgbImage};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
};

#[path = "support/cli_run.rs"]
mod cli_run;
use cli_run::{assert_cli_error, cli};

fn error_contains<T>(result: Result<T>, expected: &str) {
    match result {
        Ok(_) => panic!("expected error containing {expected:?}"),
        Err(error) => {
            let message = format!("{error:#}");
            assert!(message.contains(expected), "expected {expected:?}, got {message:?}");
        }
    }
}

fn invalid_options() -> Vec<(&'static str, GenerationOptions, &'static str)> {
    let base = GenerationOptions {
        min_dimension: 64,
        max_dimension: 256,
        max_new_tokens: 1,
        ..GenerationOptions::default()
    };
    vec![
        (
            "zero minimum",
            GenerationOptions {
                min_dimension: 0,
                ..base.clone()
            },
            "min_dimension",
        ),
        (
            "zero maximum",
            GenerationOptions {
                min_dimension: 1,
                max_dimension: 0,
                ..base.clone()
            },
            "multiple of 16",
        ),
        (
            "reversed bounds",
            GenerationOptions {
                min_dimension: 257,
                ..base.clone()
            },
            "min_dimension",
        ),
        (
            "unaligned maximum",
            GenerationOptions {
                max_dimension: 255,
                ..base.clone()
            },
            "multiple of 16",
        ),
        (
            "maximum below one patch",
            GenerationOptions {
                min_dimension: 1,
                max_dimension: 8,
                ..base.clone()
            },
            "multiple of 16",
        ),
        (
            "crop padding that can never crop",
            GenerationOptions {
                crop_margins: Some(256),
                ..base.clone()
            },
            "crop_margins",
        ),
        (
            "zero output cap",
            GenerationOptions {
                max_new_tokens: 0,
                ..base
            },
            "max_new_tokens",
        ),
    ]
}

struct FileCases {
    _directory: tempfile::TempDir,
    valid: PathBuf,
    invalid: Vec<(&'static str, PathBuf, &'static str)>,
}

impl FileCases {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path();
        let valid = path.join("valid.png");
        let image = RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]));
        image.save_with_format(&valid, ImageFormat::Png).unwrap();
        // The `image` crate is built without its JPEG codec, so the JPEG is a fixture.
        let jpeg = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images/gray.jpg");
        let missing = path.join("missing.png");
        let empty = path.join("empty.png");
        fs::write(&empty, []).unwrap();
        let unsupported = path.join("unsupported.gif");
        fs::write(&unsupported, b"GIF89a").unwrap();
        assert_eq!(
            image::guess_format(&fs::read(&unsupported).unwrap()).unwrap(),
            ImageFormat::Gif
        );
        let truncated_png = path.join("truncated.png");
        fs::write(&truncated_png, &fs::read(&valid).unwrap()[..24]).unwrap();
        assert_eq!(
            image::guess_format(&fs::read(&truncated_png).unwrap()).unwrap(),
            ImageFormat::Png
        );
        let truncated_jpeg = path.join("truncated.jpg");
        fs::write(&truncated_jpeg, &fs::read(&jpeg).unwrap()[..16]).unwrap();
        assert_eq!(
            image::guess_format(&fs::read(&truncated_jpeg).unwrap()).unwrap(),
            ImageFormat::Jpeg
        );
        Self {
            valid,
            invalid: vec![
                ("missing", missing, "reading image"),
                ("empty", empty, ""),
                ("unsupported", unsupported, "only PNG and JPEG"),
                ("truncated PNG header", truncated_png, ""),
                ("truncated JPEG header", truncated_jpeg, ""),
            ],
            _directory: directory,
        }
    }
}

#[test]
fn generation_and_runner_options_reject_invalid_values() {
    for (label, options, expected) in invalid_options() {
        eprintln!("validating {label}");
        error_contains(options.validate(), expected);
    }
    error_contains(
        RunnerConfig {
            threads: 1,
            batch_size: 0,
            backend: Backend::Scalar,
            ..RunnerConfig::reference()
        }
        .validate(),
        "batch_size must be in 1..=12",
    );
    error_contains(
        RunnerConfig {
            threads: 1,
            batch_size: 13,
            backend: Backend::Scalar,
            ..RunnerConfig::reference()
        }
        .validate(),
        "batch_size must be in 1..=12",
    );
}

#[test]
fn file_preparation_returns_errors_for_missing_empty_unsupported_and_truncated_files() {
    let cases = FileCases::new();
    for (label, path, expected) in &cases.invalid {
        eprintln!("preparing {label}");
        // A panic fails this test; an ordinary Result::Err is required.
        error_contains(prepare_file(path, 64, 256), expected);
        error_contains(prepare_file_timed(path, 64, 256), expected);
    }
}

#[test]
fn cli_requires_an_image_before_attempting_model_load() {
    let temporary = tempfile::tempdir().unwrap();
    let absent_model = temporary.path().join("no-model");
    // `output()` gives the child `/dev/null` as stdin, which is not read.
    let output = cli().arg("--model").arg(absent_model).arg("run").output().unwrap();
    assert_eq!(output.status.code(), Some(2), "a usage error");
    assert_cli_error(output, "no input: give page images or --list FILE");
}

/// A resumed run writes only the pages it reads: `-o FILE` beside it is a
/// usage error, and a run that has a record of every input reads none and
/// needs no model. Inputs match records by their paths as written.
#[test]
fn resume_refuses_dash_o_and_needs_no_model_when_every_page_has_a_record() {
    let cases = FileCases::new();
    let directory = cases.valid.parent().unwrap();
    let records = directory.join("book.jsonl");
    let record = "{\"path\":\"valid.png\",\"page\":0,\"text\":\"t\"}\n";
    fs::write(&records, record).unwrap();
    let out = directory.join("out.txt");
    fs::write(&out, "an earlier run\n").unwrap();
    let run = |arguments: &[&str]| {
        cli()
            .current_dir(directory)
            .args(["--model", "no-model", "run", "--records", "book.jsonl", "--resume"])
            .args(arguments)
            .output()
            .unwrap()
    };
    let output = run(&["valid.png", "-o", "out.txt"]);
    assert_eq!(output.status.code(), Some(2), "a usage error");
    assert_cli_error(
        output,
        "-o out.txt cannot be used with --resume: a resumed run writes only the pages it reads",
    );
    assert_eq!(fs::read_to_string(&out).unwrap(), "an earlier run\n");
    // Every input has its record: the summary, and no model is looked for.
    for display in [&[][..], &["-o", "-"]] {
        let output = run(&[&["valid.png"][..], display].concat());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{display:?}: {stderr}");
        assert!(output.stdout.is_empty());
        assert!(stderr.contains("pages: 0 done, 0 failed, 1 skipped"), "{stderr}");
        assert!(!stderr.contains("model"), "{stderr}");
    }
    assert_eq!(fs::read_to_string(&records).unwrap(), record);
    // Another spelling of the input matches no record: a warning naming the
    // record of its file, and the page runs (here into the absent model).
    let output = run(&["./valid.png"]);
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_cli_error(output, "no near-exact model in");
    assert!(
        stderr.contains(
            "warning: 1 input has no record in book.jsonl as written but is a recorded file under another name: \
             ./valid.png (recorded as valid.png); --resume compares paths as written, so it runs again"
        ),
        "{stderr}"
    );
}

/// The files a run loads are known once its model is found. A display that
/// would replace one of them, which the weights stay mapped from, is refused
/// before the model loads; here the checkpoint is a stub that cannot load.
#[test]
fn a_display_that_is_a_file_the_run_loads_is_refused_before_the_load() {
    let cases = FileCases::new();
    let directory = cases.valid.parent().unwrap();
    let model = directory.join("model");
    fs::create_dir(&model).unwrap();
    fs::write(model.join("model.safetensors"), b"stub").unwrap();
    fs::write(model.join("config.json"), include_str!("fixtures/model-config.json")).unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        fs::write(model.join(name), b"{}").unwrap();
    }
    fs::hard_link(model.join("model.safetensors"), directory.join("alias.txt")).unwrap();
    fs::copy(&cases.valid, directory.join("tokenizer.png")).unwrap();
    let run = |arguments: &[&str]| {
        cli()
            .current_dir(directory)
            .args(["--model", "model", "--mode", "exact"])
            .args(arguments)
            .output()
            .unwrap()
    };
    for arguments in [
        // The weights, under their name and another; a tokenizer file; the
        // published draft head's place; the file --output-dir names.
        &["valid.png", "-o", "model/model.safetensors"][..],
        &["valid.png", "-o", "alias.txt"],
        &["valid.png", "-o", "model/tokenizer_config.json"],
        &["valid.png", "-o", "model/falcon-ocr-v1.5-draft-head.safetensors"],
        &["tokenizer.png", "--json", "--output-dir", "model"],
    ] {
        let output = run(arguments);
        assert_eq!(output.status.code(), Some(1), "{arguments:?}");
        assert_cli_error(output, "a file the run loads");
    }
    // Any other file is accepted, and the run goes on to the load.
    assert_cli_error(run(&["valid.png", "-o", "out.txt"]), "loading the FP32 checkpoint");
    assert_eq!(fs::read(model.join("model.safetensors")).unwrap(), b"stub");
    assert!(!directory.join("out.txt").exists());
}

/// Inputs and flags that cannot go together exit 2 before anything loads,
/// printed as clap's usage errors are; what stdin or a file holds is no
/// usage error, and exits 1.
#[test]
fn inputs_and_flags_that_cannot_go_together_are_usage_errors() {
    let cases = FileCases::new();
    let directory = cases.valid.parent().unwrap();
    let png = fs::read(&cases.valid).unwrap();
    let (png, none): (&[u8], &[u8]) = (&png, &[]);
    let run = |arguments: &[&str], stdin: &[u8]| {
        let mut child = cli()
            .current_dir(directory)
            .args(["--model", "no-model", "run"])
            .args(arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // A run that refuses its stdin unread closes the pipe.
        let _ = child.stdin.take().unwrap().write_all(stdin);
        child.wait_with_output().unwrap()
    };
    for (arguments, stdin, expected) in [
        (&["-", "-"][..], png, "stdin can be read only once"),
        (&["-", "--list", "-"], png, "stdin can be read only once"),
        (&["valid.png", "-"], png, "an image on stdin must be the only input"),
        (
            &["--list", "-"],
            png,
            "--list - reads a list of image paths, and stdin holds an image",
        ),
        (
            &["-", "--output-dir", "pages"],
            png,
            "stdin has no file name; use -o FILE",
        ),
        (
            &["-", "--records", "r.jsonl", "--resume"],
            png,
            "and the image on stdin has none",
        ),
        (
            &["valid.png", "valid.jpg", "--output-dir", "pages"],
            none,
            "would both write",
        ),
        (
            &["valid.png", "valid.png", "--records", "r.jsonl", "--resume"],
            none,
            "is an input twice",
        ),
        (
            &["valid.png", "--adaptive", "--max-dimension", "1024"],
            none,
            "--adaptive already selects",
        ),
    ] {
        let output = run(arguments, stdin);
        assert_eq!(output.status.code(), Some(2), "{arguments:?}");
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert_cli_error(output, expected);
        assert!(
            stderr.starts_with("error: ") && stderr.contains("\nUsage: focr "),
            "{stderr}"
        );
    }
    for (arguments, stdin, expected) in [
        (&["-"][..], none, "error: stdin is empty"),
        (&["-"], &png[..40], "error: decoding the image on stdin"),
        (&["missing.png"], none, "error: reading image missing.png"),
    ] {
        let output = run(arguments, stdin);
        assert_eq!(output.status.code(), Some(1), "{arguments:?}");
        assert_cli_error(output, expected);
    }
}

#[test]
fn cli_kv_cache_applies_to_run_and_doctor_only() {
    let temporary = tempfile::tempdir().unwrap();
    let model = temporary.path();
    // Refused as a usage error before any model file is read.
    for command in [
        &["trace", "--fixture", "f", "--output", "o"][..],
        &["pack", "--output", "o"],
        &["inspect"],
    ] {
        for kv_cache in ["q16", "q8r"] {
            let output = cli()
                .arg("--model")
                .arg(model)
                .args(["--kv-cache", kv_cache])
                .args(command)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2), "{command:?}");
            assert_cli_error(output, "--kv-cache applies to run and doctor");
        }
    }
    // The doctor's plan names the profile that would run.
    fs::write(model.join("model.safetensors"), b"stub").unwrap();
    fs::write(model.join("config.json"), include_str!("fixtures/model-config.json")).unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        fs::write(model.join(name), b"{}").unwrap();
    }
    let output = cli()
        .arg("--model")
        .arg(model)
        .args(["--mode", "fast", "--allow-rtn", "--kv-cache", "q16", "doctor", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["plan"]["profile"], "w8-body-kv-q16");
    assert_eq!(report["plan"]["kv_cache"], "q16");
    assert!(report["plan"]["mode"].is_null());
    let output = cli()
        .arg("--model")
        .arg(model)
        .args(["--mode", "fast", "--allow-rtn", "--kv-cache", "q8r", "doctor", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["plan"]["profile"], "w8-body-kv-q8r");
    assert_eq!(report["plan"]["kv_cache"], "q8r");
    assert!(report["plan"]["mode"].is_null());

    for (mode, layers) in [("fast", "0"), ("near-exact", "22")] {
        let output = cli()
            .arg("--model")
            .arg(model)
            .args([
                "--mode",
                mode,
                "--allow-rtn",
                "--tune",
                &format!("kv-layers={layers}"),
                "doctor",
                "--json",
            ])
            .output()
            .unwrap();
        // A request the run refuses is the reason `doctor` has no plan.
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert!(report["plan"].is_null(), "{mode}: {report}");
        let error = report["error"].as_str().unwrap_or_default();
        assert!(
            error.contains("kv-layers needs a Q16 or Q4Rot cache and layers below 22"),
            "{mode}: {error}"
        );
    }
}

#[test]
fn cli_crop_margins_takes_an_optional_pixel_padding() {
    let temporary = tempfile::tempdir().unwrap();
    let run = |flag: &str| {
        cli()
            .arg("--model")
            .arg(temporary.path().join("no-model"))
            .args(["run", flag, "page.png"])
            .output()
            .unwrap()
    };
    // Accepted flags pass Clap and fail at run time with exit 1, not Clap's 2
    // (here at the input check, which finds no page.png).
    for flag in ["--crop-margins", "--crop-margins=40"] {
        let output = run(flag);
        assert_eq!(output.status.code(), Some(1), "{flag}: {output:?}");
    }
    let output = run("--crop-margins=wide");
    assert_eq!(output.status.code(), Some(2), "Clap argument rejection");
    assert_cli_error(output, "--crop-margins");

    // Pre-model-load validation rejects `--batch-size 13` (clap, exit 2) and
    // invalid `--adaptive` flag combinations (usage errors exit 2 as well).
    let cases = FileCases::new();
    let valid = cases.valid.to_str().unwrap();
    let no_model = temporary.path().join("no-model");
    for (global, run_args, expected) in [
        (
            &["--batch-size", "13"][..],
            &[valid][..],
            "invalid value '13' for '--batch-size <N|auto>'",
        ),
        (
            &[],
            &[valid, "--adaptive", "--max-dimension", "auto"],
            "--adaptive already selects --max-dimension adaptive",
        ),
        (
            &[],
            &[valid, "--adaptive", "--crop-margins=768"],
            "--crop-margins=768 must be below 768",
        ),
        (
            &[],
            &[valid, "--adaptive", "--escalate"],
            "in near-exact mode, not to --mode near-exact (the default)",
        ),
        (
            &["--mode", "exact"],
            &[valid, "--adaptive", "--escalate"],
            "in near-exact mode, not to --mode exact",
        ),
        // A `--kv-cache` that leaves no mode is refused by the flags alone,
        // whichever weights they name.
        (
            &["--mode", "fast", "--kv-cache", "q16"],
            &[valid, "--escalate"],
            "not to --mode fast with --kv-cache q16, which runs the research profile w8-body-kv-q16",
        ),
        (
            &["--mode", "w4", "--kv-cache", "q8"],
            &[valid, "--escalate"],
            "not to --mode w4 with --kv-cache q8, which runs the research profile w4-body-kv-q8",
        ),
        (
            &["--kv-cache", "q8"],
            &[valid, "--escalate"],
            "not to --mode near-exact (the default) with --kv-cache q8, which runs the research profile w16-body-kv-q8",
        ),
        (
            &["--mode", "exact", "--kv-cache", "q16"],
            &[valid, "--escalate"],
            "not to --mode exact with --kv-cache q16, which runs the research profile kv-q16",
        ),
        (
            &["--w4-artifact", "overlay.safetensors", "--kv-cache", "q8"],
            &[valid, "--escalate"],
            "not to --mode w4 with --kv-cache q8, which runs the research profile w4-body-kv-q8",
        ),
    ] {
        let out = cli()
            .arg("--model")
            .arg(&no_model)
            .args(global)
            .arg("run")
            .args(run_args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{global:?} {run_args:?}");
        assert_cli_error(out, expected);
    }
    // A mode's own cache leaves its mode: the flags pass and the absent
    // model fails the run.
    for global in [
        &["--mode", "fast", "--kv-cache", "q8"],
        &["--mode", "w4", "--kv-cache", "q4r"],
    ] {
        let out = cli()
            .arg("--model")
            .arg(&no_model)
            .args(global)
            .args(["run", valid, "--escalate"])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(1), "{global:?}");
    }
    let doc_over = cli()
        .arg("--model")
        .arg(&no_model)
        .args(["--batch-size", "13", "doctor"])
        .output()
        .unwrap();
    assert_eq!(doc_over.status.code(), Some(2));
    assert_cli_error(doc_over, "invalid value '13' for '--batch-size <N|auto>'");
}

fn model_directory() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/model")
}

#[derive(Default)]
struct NoModelWork;
impl Trace for NoModelWork {
    fn tensor(&mut self, name: &str, _: &[usize], _: &[f32]) -> Result<()> {
        panic!("invalid request reached a model tensor: {name}");
    }
    fn decode_start(&mut self) {
        panic!("invalid request reached decode");
    }
}

/// Ends a page at its first model tensor: a page that reaches the model
/// fails with "reached the model" instead of generating.
struct StopAtModel;
impl Trace for StopAtModel {
    fn tensor(&mut self, _: &str, _: &[usize], _: &[f32]) -> Result<()> {
        anyhow::bail!("reached the model")
    }
}

#[test]
#[ignore = "requires pinned checkpoint/tokenizer assets; validates rejection only, no successful generation"]
fn public_runner_errors_and_empty_collections_do_not_generate() {
    let model_dir = model_directory();
    let model =
        Arc::new(Model::load(&model_dir).expect("install pinned assets before explicitly running this ignored test"));
    error_contains(
        Runner::new(
            model.clone(),
            &model_dir,
            RunnerConfig {
                threads: 1,
                batch_size: 0,
                backend: Backend::Scalar,
                ..RunnerConfig::reference()
            },
        ),
        "batch_size must be in 1..=12",
    );
    let context = model.config().max_seq_len;
    let runner = Runner::new(
        model,
        &model_dir,
        RunnerConfig {
            threads: 1,
            batch_size: 4,
            backend: Backend::Scalar,
            ..RunnerConfig::reference()
        },
    )
    .unwrap();
    let valid = RgbImage::from_pixel(64, 64, Rgb([255; 3]));
    let cases = FileCases::new();
    let options = GenerationOptions {
        min_dimension: 64,
        max_dimension: 256,
        max_new_tokens: 1,
        ..GenerationOptions::default()
    };
    let no_images: &[RgbImage] = &[];
    let no_files: &[PathBuf] = &[];
    assert!(runner.recognize_batch(no_images, &options).unwrap().is_empty());
    assert!(
        runner
            .recognize_batch_with_trace(no_images, &options, &mut NoModelWork)
            .unwrap()
            .is_empty()
    );
    assert!(runner.recognize_files(no_files, &options).unwrap().is_empty());
    for (label, invalid, expected) in invalid_options() {
        eprintln!("public entry points: {label}");
        error_contains(runner.recognize(&valid, &invalid), expected);
        error_contains(
            runner.recognize_with_trace(&valid, &invalid, &mut NoModelWork),
            expected,
        );
        error_contains(runner.recognize_file(&cases.valid, &invalid), expected);
        error_contains(runner.recognize_batch(std::slice::from_ref(&valid), &invalid), expected);
        error_contains(
            runner.recognize_files(std::slice::from_ref(&cases.valid), &invalid),
            expected,
        );
        error_contains(runner.recognize_batch(no_images, &invalid), expected);
        error_contains(runner.recognize_files(no_files, &invalid), expected);
        // The streaming entry points refuse the options before any page.
        let one = std::slice::from_ref(&cases.valid);
        let never = |_: usize, _: Result<OcrResult>| -> ControlFlow<()> { panic!("an invalid request ran a page") };
        error_contains(runner.recognize_files_streaming(one, &invalid, never), expected);
        error_contains(
            runner.recognize_files_streaming_with_trace(one, &invalid, &mut NoModelWork, never),
            expected,
        );
        error_contains(
            runner.recognize_files_pipelined(one, &invalid, &Pipeline::default(), never),
            expected,
        );
    }
    // The second pool has at least one thread and at most the runner's one.
    let one = std::slice::from_ref(&cases.valid);
    for prefill_threads in [0, 2] {
        let never = |_: usize, _: Result<OcrResult>| -> ControlFlow<()> { panic!("an invalid pipeline ran a page") };
        let pipeline = Pipeline {
            prefill_threads: Some(prefill_threads),
        };
        error_contains(
            runner.recognize_files_pipelined(one, &options, &pipeline, never),
            "the page pipeline's prefill threads must be 1..=1, the runner's threads",
        );
    }
    for (width, height) in [(0, 0), (0, 8), (8, 0)] {
        let invalid = RgbImage::new(width, height);
        error_contains(
            runner.recognize_with_trace(&invalid, &options, &mut NoModelWork),
            "dimensions must be nonzero",
        );
        // The valid item precedes the invalid item in the same first chunk.
        error_contains(
            runner.recognize_batch_with_trace(&[valid.clone(), invalid], &options, &mut NoModelWork),
            "dimensions must be nonzero",
        );
    }
    for (label, path, expected) in &cases.invalid {
        eprintln!("public file entry points: {label}");
        error_contains(runner.recognize_file(path, &options), expected);
        error_contains(runner.recognize_files(&[&cases.valid, path], &options), expected);
    }
    // Tensor traces and teacher scoring compare with the whole page: they
    // refuse the margin crop before any model work, single or batched.
    let cropped = GenerationOptions {
        crop_margins: Some(24),
        ..options
    };
    let refusal = "compares with the uncropped page";
    error_contains(runner.recognize_with_trace(&valid, &cropped, &mut NoModelWork), refusal);
    error_contains(
        runner.recognize_batch_with_trace(&[valid.clone(), valid.clone()], &cropped, &mut NoModelWork),
        refusal,
    );
    error_contains(
        runner.recognize_files_with_trace(&[&cases.valid, &cases.valid], &cropped, &mut NoModelWork),
        refusal,
    );
    // The streaming form hands each page of the cohort the refusal.
    let mut refused = Vec::new();
    runner
        .recognize_files_streaming_with_trace(
            &[&cases.valid, &cases.valid],
            &cropped,
            &mut NoModelWork,
            |page, result| {
                refused.push((page, format!("{:#}", result.expect_err("refused"))));
                ControlFlow::Continue(())
            },
        )
        .unwrap();
    assert_eq!(refused.len(), 2);
    assert!(refused.iter().all(|(_, error)| error.contains(refusal)), "{refused:?}");
    // A page whose prompt leaves too little context for the requested output
    // fails alone; the page beside it in the cohort goes on to the model.
    let directory = tempfile::tempdir().unwrap();
    let larger = directory.path().join("larger.png");
    RgbImage::from_pixel(256, 256, Rgb([255; 3])).save(&larger).unwrap();
    let tokenizer = OcrTokenizer::load(&model_dir).unwrap();
    let prompt = |path: &Path| {
        let patches = prepare_file(path, options.min_dimension, options.max_dimension)
            .unwrap()
            .positions_hw
            .len();
        tokenizer.prompt(patches).unwrap().len()
    };
    let fits = prompt(&cases.valid);
    assert!(fits < prompt(&larger));
    let tight = GenerationOptions {
        max_new_tokens: context - fits,
        ..options
    };
    let mut pages = Vec::new();
    runner
        .recognize_files_streaming_with_trace(&[&cases.valid, &larger], &tight, &mut StopAtModel, |page, result| {
            pages.push((page, format!("{:#}", result.expect_err("stopped"))));
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(pages.len(), 2);
    assert!(pages[0].1.contains("reached the model"), "{pages:?}");
    assert!(pages[1].1.contains("context budget conflict"), "{pages:?}");
    error_contains(
        runner.score_teacher_file(&cases.valid, &[11], &cropped, &mut NoModelWork),
        "teacher scoring compares with the uncropped page",
    );
}

#[test]
#[ignore = "requires pinned checkpoint/tokenizer assets; CLI rejection only, no successful generation"]
fn cli_runtime_errors_exit_nonzero_without_partial_json_results() {
    let cases = FileCases::new();
    let run = |arguments: &[&str], files: &[&Path]| {
        let mut command = cli();
        command
            .arg("--model")
            .arg(model_directory())
            .args(["--threads", "1", "--backend", "scalar"]);
        command.args(arguments).arg("run").args(files);
        command.output().unwrap()
    };
    assert_cli_error(
        run(&["--batch-size", "0"], &[&cases.valid]),
        "invalid value '0' for '--batch-size <N|auto>'",
    );
    let missing = &cases.invalid[0].1;
    assert_cli_error(run(&[], &[missing]), "reading image");
    assert_cli_error(run(&["--batch-size", "2"], &[&cases.valid, missing]), "reading image");
    let unsupported = &cases.invalid[2].1;
    assert_cli_error(run(&[], &[unsupported]), "only PNG and JPEG");
    let output = cli()
        .arg("--model")
        .arg(model_directory())
        .args(["--threads", "1", "--backend", "scalar", "run"])
        .arg(&cases.valid)
        .args(["--max-new-tokens", "0"])
        .output()
        .unwrap();
    assert_cli_error(output, "invalid value '0' for '--max-new-tokens <N>'");
}

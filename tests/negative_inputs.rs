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
fn cli_requires_one_image_before_attempting_model_load() {
    let temporary = tempfile::tempdir().unwrap();
    let output = cli()
        .arg("--model")
        .arg(temporary.path().join("no-model"))
        .arg("run")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert_cli_error(output, "no input:");
}

#[test]
fn cli_reports_missing_empty_and_unsupported_images_before_model_lookup() {
    let cases = FileCases::new();
    for (_, image, expected) in &cases.invalid[..3] {
        let output = cli().arg("--model").arg("no-model").arg(image).output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert_cli_error(output, if expected.is_empty() { "format" } else { expected });
    }
}

#[test]
fn stdin_content_errors_are_runtime_errors() {
    let cases = FileCases::new();
    let png = fs::read(&cases.valid).unwrap();
    for (bytes, expected) in [
        (&[][..], "stdin is empty"),
        (&png[..40], "decoding the image on stdin"),
        (&b"valid.png\n"[..], "decoding the image on stdin"),
    ] {
        let mut child = cli()
            .args(["--model", "no-model", "run", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let _ = child.stdin.take().unwrap().write_all(bytes);
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert_cli_error(output, expected);
    }
}

#[test]
fn invalid_size_combinations_fail_before_the_model_loads() {
    let cases = FileCases::new();
    for (flags, expected) in [
        (
            &["--min-dimension", "800", "--max-dimension", "auto"][..],
            "--min-dimension 800 must be at most 768",
        ),
        (
            &["--crop-margins=768", "--max-dimension", "auto"],
            "--crop-margins=768 must be below 768",
        ),
        (&["--decode-threads", "2", "--threads", "1"], "--decode-threads must be"),
    ] {
        let output = cli()
            .arg("--model")
            .arg("no-model")
            .arg(&cases.valid)
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert_cli_error(output, expected);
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
    for flag in ["--crop-margins", "--crop-margins=40"] {
        let output = run(flag);
        assert_eq!(output.status.code(), Some(1), "{flag}: {output:?}");
        assert_cli_error(output, "reading image");
    }
    let output = run("--crop-margins=wide");
    assert_eq!(output.status.code(), Some(2));
    assert_cli_error(output, "--crop-margins");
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

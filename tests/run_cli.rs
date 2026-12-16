//! CLI input, output and standalone packed-model contracts.
//!
//! Asset-free tests check errors before loading. Ignored cases exercise
//! generation, resume, failure recovery and model-file asset discovery.
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
};

use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};
use image::{ImageFormat, Rgb, RgbImage};

#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use packed_fixture::fabricate_packed;

struct Case {
    directory: tempfile::TempDir,
    valid: PathBuf,
}

impl Case {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let valid = directory.path().join("valid.png");
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(&valid, ImageFormat::Png)
            .unwrap();
        Self { directory, valid }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.directory.path().join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    /// `focr --model <absent dir> [global] run [run]`, from the case's
    /// directory.
    fn run(&self, global: &[&str], run: &[&str]) -> Output {
        self.run_with(&self.path("no-model"), global, run)
    }

    /// [`Case::run`] with the model directory `model`.
    fn run_with(&self, model: &Path, global: &[&str], run: &[&str]) -> Output {
        focr()
            .current_dir(self.directory.path())
            .arg("--model")
            .arg(model)
            .args(global)
            .arg("run")
            .args(run)
            .output()
            .unwrap()
    }
}

/// The command-line program under test, which reads no config file and
/// never downloads the model.
fn focr() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    command.args(["--no-config", "--offline"]);
    command
}

fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// `falcon-ocr` is the same program as `focr` under its former name: the
/// same version line, and help that names `focr`.
#[test]
fn falcon_ocr_is_focr_under_its_former_name() {
    let falcon_ocr = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_falcon-ocr"));
        command.arg("--no-config");
        command
    };
    let focr_version = focr().arg("--version").output().unwrap();
    let falcon_version = falcon_ocr().arg("--version").output().unwrap();
    assert!(focr_version.status.success() && falcon_version.status.success());
    assert_eq!(
        String::from_utf8_lossy(&falcon_version.stdout),
        String::from_utf8_lossy(&focr_version.stdout)
    );
    assert!(String::from_utf8_lossy(&focr_version.stdout).starts_with("focr "));
    let help = falcon_ocr().arg("--help").output().unwrap();
    assert!(help.status.success());
    let help = String::from_utf8_lossy(&help.stdout);
    assert!(
        help.contains("Usage: focr [OPTIONS] [IMAGES]...\n       focr [OPTIONS] <COMMAND>"),
        "{help}"
    );
    assert!(!help.contains("Usage: falcon-ocr"), "{help}");
}

/// A failure with an exit code, nothing on stdout, and `expected` on stderr.
fn assert_error(output: &Output, expected: &str) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!output.status.success(), "unexpectedly succeeded: {stderr}");
    assert!(output.status.code().is_some(), "terminated without an exit code");
    assert!(
        output.stdout.is_empty(),
        "error path emitted output: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(stderr.contains(expected), "expected {expected:?}, got {stderr:?}");
    stderr
}

/// The error of a run that got as far as loading the (absent) model.
const NO_MODEL: &str = "no near-exact model in";
/// The usage error of `--escalate` in another mode, up to the mode.
const ESCALATE_MODES: &str =
    "--escalate applies to --mode fast and --mode w4, whose pages it rereads in near-exact mode, not to --mode ";

/// Page images without `run` are recognition: the same checks and the same
/// failure without a model. A missing bare word, which reads like a
/// mistyped subcommand, also gets a tip.
#[test]
fn page_images_without_run_are_recognition() {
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
    assert!(
        stderr.contains("tip: no file named 'doctr'; a similar subcommand exists: 'doctor'"),
        "{stderr}"
    );
}

#[test]
fn bad_inputs_fail_before_the_model_loads() {
    let case = Case::new();
    let valid = arg(&case.valid);
    let missing = case.path("missing.png");
    let empty = case.write("empty.png", b"");
    let gif = case.write("page.gif", b"GIF89a");
    let directory = case.path("folder.png");
    fs::create_dir(&directory).unwrap();
    for (inputs, expected) in [
        (vec![arg(&missing)], "reading image"),
        (vec![valid, arg(&missing)], "reading image"),
        (vec![arg(&empty)], "only PNG and JPEG"),
        (vec![valid, arg(&gif)], "only PNG and JPEG"),
        (vec![arg(&directory)], "not a regular file"),
    ] {
        assert_error(&case.run(&[], &inputs), expected);
        assert_error(&case.run(&["--batch-size", "2"], &inputs), expected);
    }
    // Only the signature is checked up front: a truncated PNG passes, and
    // fails when its page runs.
    let truncated = case.write("cut.png", &fs::read(&case.valid).unwrap()[..24]);
    assert_error(&case.run(&[], &[arg(&truncated)]), NO_MODEL);
    // A value out of its flag's range is clap's usage error.
    for (global, run, expected) in [
        (
            &[][..],
            &[valid, "--max-new-tokens", "0"][..],
            "'--max-new-tokens <N>': must be in 1..=16383",
        ),
        (
            &["--batch-size", "0"],
            &[valid],
            "'--batch-size <N|auto>': expected `auto` or a batch size in 1..=12",
        ),
        (
            &["--batch-size", "13"],
            &[valid],
            "invalid value '13' for '--batch-size <N|auto>'",
        ),
    ] {
        let output = case.run(global, run);
        assert_eq!(output.status.code(), Some(2), "{global:?} {run:?}");
        assert_error(&output, expected);
    }
}

#[test]
fn list_inputs_follow_the_positional_ones_and_are_checked() {
    let case = Case::new();
    let valid = arg(&case.valid);
    // Relative entries resolve against the current directory.
    case.write("pages.txt", b"# chapter 1\nvalid.png\n\n  valid.png  \n");
    assert_error(&case.run(&[], &["--list", "pages.txt"]), NO_MODEL);
    assert_error(&case.run(&[], &[valid, "--list", "pages.txt"]), NO_MODEL);
    case.write("broken.txt", b"valid.png\nmissing.png\n");
    assert_error(&case.run(&[], &["--list", "broken.txt"]), "reading image");
    case.write("comments.txt", b"# nothing yet\n\n");
    assert_error(&case.run(&[], &["--list", "comments.txt"]), "no input images");
    assert_error(&case.run(&[], &[valid, "--list", "comments.txt"]), NO_MODEL);
    assert_error(&case.run(&[], &["--list", "absent.txt"]), "reading the input list");
    // No input, and stdin `/dev/null` (`output()`'s): a usage error.
    let output = case.run(&[], &[]);
    assert_eq!(output.status.code(), Some(2), "a usage error");
    assert_error(&output, "no input: give page images or --list FILE");
}

/// `focr --model <absent dir> [args]` from the case's directory, with
/// `stdin` written to its stdin pipe (a write focr no longer reads fails).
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

/// Stdin is read for `-`, and for no input at all when it is piped or
/// redirected: one PNG or JPEG image, decoded before the model loads, or a
/// list of image paths in `-`'s place. `/dev/null` is read only for `-`.
#[test]
fn stdin_holds_one_image_or_a_list_and_is_read_when_piped_or_named() {
    let case = Case::new();
    let png = fs::read(&case.valid).unwrap();
    for args in [&[][..], &["-"], &["run"], &["run", "-", "-o", "out.txt", "--json"]] {
        assert_error(&piped(&case, args, &png), NO_MODEL);
    }
    assert!(!case.path("out.txt").exists(), "-o is written after the model loads");
    assert_error(&piped(&case, &[], &png[..40]), "decoding the image on stdin");
    let refusals: [(&[&str], &str); 4] = [
        (&["--output-dir", "pages"], "stdin has no file name; use -o FILE"),
        (
            &["--mode", "fast", "--escalate"],
            "--escalate rereads a page from its file",
        ),
        (
            &["--records", "r.jsonl", "--resume"],
            "--resume matches records by input path",
        ),
        (&["valid.png", "-"], "an image on stdin must be the only input"),
    ];
    for (args, message) in refusals {
        assert_error(&piped(&case, args, &png), message);
    }
    // A list, whose files are checked as --list's are.
    assert_error(&piped(&case, &[], b"valid.png\n"), NO_MODEL);
    assert_error(&piped(&case, &["--list", "-"], b"# pages\nvalid.png\n"), NO_MODEL);
    assert_error(
        &piped(&case, &["valid.png", "-"], b"BMW.png\n"),
        "reading image BMW.png",
    );
    // Nothing, twice, and `/dev/null`.
    let empty = "stdin is empty; pipe a PNG or JPEG image or a list of image paths";
    assert_error(&piped(&case, &[], b""), empty);
    assert_error(&piped(&case, &["-", "-"], &png), "stdin can be read only once");
    assert_error(
        &piped(&case, &["-", "--list", "-"], &png),
        "stdin can be read only once",
    );
    let null = |args: &[&str]| {
        let mut command = focr();
        command
            .current_dir(case.directory.path())
            .args(args)
            .stdin(Stdio::null());
        command.output().unwrap()
    };
    let output = null(&[]);
    assert_eq!(output.status.code(), Some(2), "a usage error");
    assert_error(&output, "no input: give page images or --list FILE");
    let output = null(&["-"]);
    assert_eq!(output.status.code(), Some(1));
    assert_error(&output, empty);
}

#[test]
fn run_flags_that_do_not_combine_fail_before_the_model_loads() {
    let case = Case::new();
    let valid = arg(&case.valid);
    let needs: [(&[&str], &str); 2] = [
        (&[valid, "--resume"], "--records"),
        (&[valid, "--prefill-threads", "2"], "--pipeline"),
    ];
    for (run, missing) in needs {
        let output = case.run(&[], run);
        assert_eq!(output.status.code(), Some(2), "clap rejects {run:?}");
        assert_error(&output, missing);
    }
    // The pipeline works with batches, and --adaptive rejects conflicting --max-dimension.
    assert_error(&case.run(&["--batch-size", "2"], &[valid, "--pipeline"]), NO_MODEL);
    assert_error(
        &case.run(&[], &[valid, "--adaptive", "--max-dimension", "1024"]),
        "--adaptive already selects --max-dimension adaptive",
    );
    assert_error(
        &case.run(&[], &[valid, "--adaptive", "--max-dimension", "auto"]),
        "--adaptive already selects --max-dimension adaptive",
    );
    let output = case.run(&[], &[valid, "--adaptive", "--crop-margins=768"]);
    assert_eq!(output.status.code(), Some(2), "a usage error");
    assert_error(&output, "--crop-margins=768 must be below 768");
    for (global, mode) in [(&[][..], "near-exact (the default)"), (&["--mode", "exact"], "exact")] {
        let output = case.run(global, &[valid, "--adaptive", "--escalate"]);
        assert_eq!(output.status.code(), Some(2), "a usage error");
        assert_error(&output, &format!("{ESCALATE_MODES}{mode}"));
    }
    // The second pool has at least one thread and at most the runner's.
    for threads in ["0", "5"] {
        let output = case.run(
            &["--threads", "4"],
            &[valid, "--pipeline", "--prefill-threads", threads],
        );
        assert_eq!(output.status.code(), Some(2), "a usage error");
        assert_error(&output, "--prefill-threads must be 1..=4, the runner's threads");
    }
    assert_error(
        &case.run(&["--threads", "4"], &[valid, "--pipeline", "--prefill-threads", "4"]),
        NO_MODEL,
    );
    assert_error(
        &case.run(&["--stop-repetition=false"], &[valid, "--escalate"]),
        "--escalate rereads the pages that the repetition stop ended",
    );
    // Resumed runs match records by path, so an input may appear once.
    let output = case.path("out.jsonl");
    assert_error(&case.run(&[], &[valid, valid]), NO_MODEL);
    assert_error(
        &case.run(&[], &[valid, valid, "--records", arg(&output), "--resume"]),
        "is an input twice",
    );
    // A record writes its path as text, so a path that is not UTF-8 is
    // refused with a records file: written lossily, `x\xff.png` would share
    // the record of `x\xfe.png`, which a resumed run would then skip.
    #[cfg(target_os = "linux")]
    {
        use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
        let png = fs::read(&case.valid).unwrap();
        let input = case.directory.path().join(OsStr::from_bytes(b"x\xff.png"));
        fs::write(&input, &png).unwrap();
        let record = format!(
            "{}\n",
            serde_json::json!({"path": case.directory.path().join("x\u{fffd}.png"), "page": 0, "text": "t"})
        );
        fs::write(&output, &record).unwrap();
        let run = |extra: &[&str]| {
            focr()
                .current_dir(case.directory.path())
                .arg("--model")
                .arg(case.path("no-model"))
                .arg("run")
                .arg(&input)
                .args(extra)
                .output()
                .unwrap()
        };
        for extra in [
            &["--records", arg(&output), "--resume"][..],
            &["--records", arg(&output)],
        ] {
            assert_error(&run(extra), "is not UTF-8, so a record in --records cannot name it");
        }
        assert_eq!(fs::read_to_string(&output).unwrap(), record);
        // Without a records file nothing is recorded, and the page runs.
        assert_error(&run(&[]), NO_MODEL);
    }
}

#[test]
fn doctor_reports_the_effective_batch_size_of_a_packed_model() {
    let case = Case::new();
    let fast = case.path("fast.safetensors");
    fabricate_packed(&fast, "w8-body-kv-q8");
    for (requested, expected) in [("3", 3), ("auto", 1)] {
        let output = focr()
            .args([
                "--model-file",
                arg(&fast),
                "--threads",
                "1",
                "--batch-size",
                requested,
                "doctor",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(report["plan"]["mode"], "fast");
        assert_eq!(report["plan"]["batch_size"], expected);
    }
}

#[test]
fn escalation_needs_fast_mode_and_a_near_exact_model_before_anything_loads() {
    let case = Case::new();
    let valid = arg(&case.valid);
    let models = case.path("models");
    fs::create_dir(&models).unwrap();
    // The run's own weights: a fast file whose folder holds the tokenizer,
    // asked for before anything loads. The rereads' near-exact weights come
    // from `models`.
    let own = case.path("own");
    fs::create_dir(&own).unwrap();
    for file in ["tokenizer.json", "tokenizer_config.json"] {
        fs::write(own.join(file), b"{}").unwrap();
    }
    let own_fast = own.join("falcon-ocr-v1.5-int8-gptq-g64.safetensors");
    fabricate_packed(&own_fast, "w8-body-kv-q8");
    let fast_file = ["--model-file", arg(&own_fast)];
    assert_error(
        &case.run_with(&models, &fast_file, &[valid, "--escalate"]),
        "--escalate needs a near-exact model",
    );
    fabricate_packed(&models.join("falcon-ocr-v1.5-int16-g64.safetensors"), "w16-body-kv-q16");
    // A missing escalation tokenizer file is rejected up front before Pass 1 loads.
    for (lacks, file) in [
        ("tokenizer.json and", "tokenizer.json"),
        ("tokenizer_config.json", "tokenizer_config.json"),
    ] {
        assert_error(
            &case.run_with(&models, &fast_file, &[valid, "--escalate"]),
            &format!(
                "--escalate needs the tokenizer of its near-exact model: {} lacks {lacks}",
                models.display()
            ),
        );
        fs::write(models.join(file), b"{}").unwrap();
    }
    fabricate_packed(
        &models.join("falcon-ocr-v1.5-int8-gptq-g64.safetensors"),
        "w8-body-kv-q8",
    );
    // The records file is neither created nor repaired when the check fails.
    let output = case.path("out.jsonl");
    let failed = case.run_with(&models, &[], &[valid, "--escalate", "--records", arg(&output)]);
    assert_eq!(failed.status.code(), Some(2), "a usage error");
    assert_error(&failed, &format!("{ESCALATE_MODES}near-exact (the default)"));
    assert!(!output.exists());
    // A research KV cache makes a file's mode a research profile, which is
    // not escalated, with the message the flags alone give (there as a
    // usage error: `tests/negative_inputs.rs`; here, once the file is read,
    // an error); the fast mode's own cache is still fast mode (the check
    // then passes and the header-only file fails to load).
    let fast = models.join("falcon-ocr-v1.5-int8-gptq-g64.safetensors");
    let refused = case.run_with(
        &models,
        &["--model-file", arg(&fast), "--kv-cache", "q16"],
        &[valid, "--escalate"],
    );
    assert_eq!(refused.status.code(), Some(1));
    assert_error(
        &refused,
        "--escalate applies to --mode fast and --mode w4, whose pages it rereads in near-exact mode, not to a fast \
         --model-file with --kv-cache q16, which runs the research profile w8-body-kv-q16",
    );
    assert_error(
        &case.run_with(&models, &["--mode", "fast", "--kv-cache", "q8"], &[valid, "--escalate"]),
        "packed metadata source_sha256 missing",
    );
    // For W4 `--escalate`, a corrupt `fast` file on disk fails up front rather than mid-run.
    let w4_path = models.join("falcon-ocr-v1.5-int4-qat-g32.safetensors");
    let w4_view = safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![384], &[0; 384]).unwrap();
    safetensors::serialize_to_file(
        vec![("layers.0.attention.wo.__qweight", w4_view)],
        Some(std::collections::HashMap::from([
            ("format".to_owned(), falcon_ocr::model::PACKED_FORMAT_W4.to_owned()),
            ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
            ("weight_bits".to_owned(), "4".to_owned()),
            ("group_size".to_owned(), "32".to_owned()),
            (
                "config".to_owned(),
                include_str!("fixtures/model-config.json").to_owned(),
            ),
        ])),
        &w4_path,
    )
    .unwrap();
    fs::write(
        models.join("falcon-ocr-v1.5-int8-gptq-g64.safetensors"),
        b"corrupt-header",
    )
    .unwrap();
    assert_error(
        &case.run_with(&models, &["--mode", "w4"], &[valid, "--escalate"]),
        "--escalate fast model",
    );
    // When `fast` weights are simply absent, W4 `--escalate` notes direct escalation to `near-exact`.
    fs::remove_file(models.join("falcon-ocr-v1.5-int8-gptq-g64.safetensors")).unwrap();
    let stderr = assert_error(
        &case.run_with(&models, &["--mode", "w4"], &[valid, "--escalate"]),
        "packed metadata source_sha256 missing",
    );
    assert!(
        stderr.contains("note: no fast-mode weights found; --escalate will escalate w4 pages directly to near-exact"),
        "{stderr}"
    );
}

#[test]
fn the_records_file_is_left_alone_until_the_model_loads() {
    let case = Case::new();
    let valid = arg(&case.valid);
    let record = r#"{"path":"valid.png","page":0,"text":"t","mode":"near-exact","precision":"w16-body-kv-q16"}"#;
    let cut = format!("{record}\n{{\"path\":\"other.png\",\"te");
    let output = case.write("out.jsonl", cut.as_bytes());
    let run = [valid, "--records", arg(&output), "--resume"];
    // No weights: the file is left as it is.
    assert_error(&case.run(&[], &run), NO_MODEL);
    assert_eq!(fs::read_to_string(&output).unwrap(), cut);
    // Weights that resolve but do not load: still left as it is.
    let models = case.path("models");
    fs::create_dir(&models).unwrap();
    fabricate_packed(&models.join("falcon-ocr-v1.5-int16-g64.safetensors"), "w16-body-kv-q16");
    for file in ["tokenizer.json", "tokenizer_config.json"] {
        fs::write(models.join(file), b"{}").unwrap();
    }
    let stderr = assert_error(
        &case.run_with(&models, &[], &run),
        "packed metadata source_sha256 missing",
    );
    assert!(!stderr.contains("removed a last record cut short"), "{stderr}");
    assert_eq!(fs::read_to_string(&output).unwrap(), cut);
    // A directory is never a records file; `--resume` reads the records, so
    // the file must be a regular one. Both are refused before the weights
    // resolve.
    let directory = arg(case.directory.path());
    assert_error(&case.run(&[], &[valid, "--records", directory]), "is a directory");
    // A resumed run reads only the inputs without a successful record, so
    // one that has a record need not exist any more; any other must.
    let done = case.write("done.jsonl", b"{\"path\":\"gone.png\",\"page\":0,\"text\":\"t\"}\n");
    assert_error(
        &case.run(&[], &["gone.png", valid, "--records", arg(&done), "--resume"]),
        NO_MODEL,
    );
    assert_error(
        &case.run(&[], &["gone.png", valid, "--records", arg(&done)]),
        "reading image",
    );
    // An editor's byte order mark does not hide the first record.
    let marked = case.write(
        "marked.jsonl",
        b"\xef\xbb\xbf{\"path\":\"gone.png\",\"page\":0,\"text\":\"t\"}\r\n",
    );
    assert_error(
        &case.run(&[], &["gone.png", valid, "--records", arg(&marked), "--resume"]),
        NO_MODEL,
    );
    // Without --resume, the pages that have a record run again: a warning.
    let stderr = assert_error(&case.run(&[], &["valid.png", "--records", arg(&done)]), NO_MODEL);
    assert!(!stderr.contains("run again"), "{stderr}");
    let again = case.write("again.jsonl", b"{\"path\":\"valid.png\",\"page\":0,\"text\":\"t\"}\n");
    // An input given twice is one page with a record.
    let stderr = assert_error(
        &case.run(&[], &["valid.png", "valid.png", "--records", arg(&again)]),
        NO_MODEL,
    );
    assert!(
        stderr.contains("already holds records of 1 of these pages; without --resume they run again"),
        "{stderr}"
    );
    // A file that holds other things than records is refused before the
    // model loads, and left as it is: an input image (not UTF-8), or text
    // that is not records, such as the input list itself.
    let image = fs::read(&case.valid).unwrap();
    assert_error(
        &case.run(&[], &[valid, "--records", valid]),
        "is not a UTF-8 JSON-lines file",
    );
    assert_eq!(fs::read(&case.valid).unwrap(), image);
    let list = case.write("pages.txt", b"valid.png\n");
    for run in [
        &["--list", "pages.txt", "--records", "pages.txt"][..],
        &[valid, "--records", "pages.txt", "--resume"],
    ] {
        assert_error(&case.run(&[], run), "pages.txt: its line 1 is not a record");
    }
    let json = case.write("config.json", b"{\"model_type\":\"falcon\"}\n");
    assert_error(
        &case.run(&[], &[valid, "--records", arg(&json)]),
        "config.json: its line 1 is not a record (a JSON object with a \"path\")",
    );
    assert_eq!(fs::read(&list).unwrap(), b"valid.png\n");
    // A one-line file that is not valid JSON is not a record cut short.
    for (name, bytes) in [
        ("nan.json", &b"{\"loss\": NaN}"[..]),
        ("utf16.txt", &b"{\0\"\0a\0\"\0:\x001\0}\0"[..]),
    ] {
        let file = case.write(name, bytes);
        assert_error(
            &case.run(&[], &[valid, "--records", arg(&file)]),
            &format!("{name}: its line 1 is not a record"),
        );
        assert_eq!(fs::read(&file).unwrap(), bytes);
    }
    // A records file whose folder is missing is refused before the model
    // loads.
    assert_error(
        &case.run(&[], &[valid, "--records", "absent/out.jsonl"]),
        "--records absent/out.jsonl: the folder absent does not exist",
    );
    assert_error(
        &case.run(&[], &[valid, "--records", directory, "--resume"]),
        "is a directory",
    );
    #[cfg(unix)]
    assert_error(
        &case.run(&[], &[valid, "--records", "/dev/null", "--resume"]),
        "is not a regular file",
    );
}

/// The display flags (`-o`, `--output-dir`, `--text`, `--json`) are checked
/// before the model loads, and nothing is created or replaced until it has.
#[test]
fn the_display_is_checked_before_the_model_loads_and_written_after() {
    let case = Case::new();
    let valid = arg(&case.valid);
    // Usage errors: clap's.
    for (global, run, expected) in [
        (
            &[][..],
            &[valid, "-o", "a.txt", "--output-dir", "d"][..],
            "--output-dir",
        ),
        (&[], &[valid, "--progress"], "--progress"),
    ] {
        let output = case.run(global, run);
        assert_eq!(output.status.code(), Some(2), "{run:?}");
        assert_error(&output, expected);
    }
    // -o names a file that is none of the run's own.
    let records = case.path("records.jsonl");
    for (run, expected) in [
        (
            &[valid, "-o", arg(case.directory.path())][..],
            "is a directory; --output-dir DIR writes one file per input",
        ),
        (&[valid, "-o", "absent/out.txt"], "the folder absent does not exist"),
        (
            &[valid, "-o", "./records.jsonl", "--records", arg(&records)],
            "is the --records file",
        ),
        (&[valid, "-o", valid], "is the input"),
    ] {
        let output = case.run(&[], run);
        assert_eq!(output.status.code(), Some(1), "{run:?}");
        assert_error(&output, expected);
    }
    // --output-dir gives every input a file of its own.
    fs::create_dir(case.path("other")).unwrap();
    let twin = case.path("other/valid.jpg");
    fs::copy(&case.valid, &twin).unwrap();
    assert_error(
        &case.run(&[], &[valid, arg(&twin), "--output-dir", "pages"]),
        "would both write",
    );
    assert_error(&case.run(&[], &[valid, "--output-dir", valid]), "is not a directory");
    // Accepted: the run reaches the model, and leaves -o and --output-dir
    // as they were.
    let earlier = case.write("out.txt", b"an earlier run\n");
    assert_error(&case.run(&[], &[valid, "-o", arg(&earlier)]), NO_MODEL);
    assert_eq!(fs::read(&earlier).unwrap(), b"an earlier run\n");
    assert_error(&case.run(&["--json"], &[valid, "--output-dir", "pages"]), NO_MODEL);
    assert!(!case.path("pages").exists());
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
fn first_failed_write_counts_the_other_two_pages_as_not_run() {
    let case = Case::new();
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let page = arg(&case.valid);
    let result = case.run_with(
        &packed,
        &["--mode", "fast", "--threads", "2", "--batch-size", "1"],
        &["--max-new-tokens", "2", "--records", "/dev/full", page, page, page],
    );
    // The first page is shown on stdout, then its record cannot be written.
    let stderr = String::from_utf8_lossy(&result.stderr);
    let failed = result.status.code() == Some(1) && stderr.contains("0 done, 1 failed, 0 skipped, 2 not run");
    assert!(failed, "{stderr}");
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

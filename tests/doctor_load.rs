//! `doctor --load` and `eval doctor --load` load what the run would load:
//! the files of `artifacts/packed` (checked with `--verify-model-file`) and
//! the checkpoint of `artifacts/model` under the research loader options.
//! Every test needs those files, so all are ignored: run them with
//! `--ignored --test-threads=1`.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

/// The published w4 file: small enough to copy, and a mode of its own.
const W4_FILE: &str = "falcon-ocr-v1.5-int4-qat-g32.safetensors";

fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    command
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .args(["--no-config", "--offline"]);
    command
}

/// A folder holding `file`, the tokenizer and the config of
/// `artifacts/packed`, with the last byte of the file (a tensor byte) flipped
/// when `corrupt`.
fn packed_copy(folder: &Path, corrupt: bool) -> PathBuf {
    let source = Path::new("artifacts/packed");
    fs::create_dir_all(folder).unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json", "config.json", W4_FILE] {
        fs::copy(source.join(name), folder.join(name)).unwrap();
    }
    let file = folder.join(W4_FILE);
    if corrupt {
        let mut bytes = fs::read(&file).unwrap();
        *bytes.last_mut().unwrap() ^= 0xFF;
        fs::write(&file, bytes).unwrap();
    }
    file
}

/// `focr` with `args`, which must start with its global flags.
fn run(args: &[&str]) -> Output {
    cli().args(args).output().unwrap()
}

#[test]
#[ignore = "needs artifacts/packed (the published w4 file)"]
fn both_doctors_check_the_model_file_s_tensor_digests_when_asked() {
    let temporary = tempfile::tempdir().unwrap();
    let intact = packed_copy(&temporary.path().join("intact"), false);
    let corrupt = packed_copy(&temporary.path().join("corrupt"), true);
    for (file, valid) in [(&intact, true), (&corrupt, false)] {
        let file = file.to_str().unwrap();
        for (doctor, flags) in [
            ("focr doctor", &["--mode", "w4", "--model-file", file][..]),
            ("focr eval doctor", &["eval", "--model-file", file][..]),
        ] {
            let command = |verify: bool| {
                let mut args = flags.to_vec();
                if verify {
                    args.push("--verify-model-file");
                }
                args.extend(["doctor", "--load", "--text"]);
                run(&args)
            };
            // Without the flag the file loads whatever its tensors hold.
            let unchecked = command(false);
            assert!(
                unchecked.status.success(),
                "{doctor}: {}",
                String::from_utf8_lossy(&unchecked.stderr)
            );
            let checked = command(true);
            let stderr = String::from_utf8_lossy(&checked.stderr);
            if valid {
                assert!(checked.status.success(), "{doctor}: {stderr}");
                assert!(String::from_utf8_lossy(&checked.stdout).contains("load: "));
            } else {
                assert!(!checked.status.success(), "{doctor} loaded a corrupt file");
                assert!(stderr.contains("packed tensor digest mismatch"), "{doctor}: {stderr}");
            }
        }
    }
}

/// The checkpoint folder the research commands read.
const MODEL_DIR: &str = "artifacts/model";
/// A page for the benchmark's plan; it decodes only a few tokens.
const PAGE: &str = "docs/assets/note.png";

/// The plan of `eval doctor <flags>`, with `--load` or without, as JSON.
fn eval_doctor_plan(flags: &[&str], load: bool) -> serde_json::Value {
    let mut args = vec![
        "--threads",
        "8",
        "--model",
        MODEL_DIR,
        "eval",
        "--profile",
        "w8-body-kv-q8",
    ];
    args.extend(flags);
    args.push("doctor");
    if load {
        args.push("--load");
    }
    let output = run(&args);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["error"], serde_json::Value::Null, "{report}");
    report["plan"].clone()
}

/// The plan of the first page of `eval bench <flags>`, which loads what the
/// commands load.
fn eval_bench_plan(flags: &[&str], report: &Path) -> serde_json::Value {
    let mut args = vec![
        "--threads",
        "8",
        "--model",
        MODEL_DIR,
        "eval",
        "--profile",
        "w8-body-kv-q8",
    ];
    args.extend(flags);
    args.extend(["bench", "--report", report.to_str().unwrap()]);
    args.extend(["--max-new-tokens", "8", "--warmup", "0", "--samples", "1", PAGE]);
    let output = run(&args);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&fs::read(report).unwrap()).unwrap();
    report["samples"][0]["outputs"][0]["plan"].clone()
}

#[test]
#[ignore = "needs artifacts/model (the FP32 checkpoint)"]
fn eval_doctor_plans_the_batch_size_that_bench_runs() {
    let temporary = tempfile::tempdir().unwrap();
    let flags = ["--batch-size", "auto"];
    let benched = eval_bench_plan(&flags, &temporary.path().join("auto.json"));
    let planned = eval_doctor_plan(&flags, false);
    assert!(benched["batch_size"].as_u64().is_some_and(|size| size > 0), "{benched}");
    assert_eq!(planned["batch_size"], benched["batch_size"]);
}

#[test]
#[ignore = "needs artifacts/model (the FP32 checkpoint)"]
fn eval_doctor_plans_the_weights_and_kernels_that_bench_runs() {
    let temporary = tempfile::tempdir().unwrap();
    for (name, flags) in [
        ("plain", &[][..]),
        ("keep", &["--keep-fp32", "*"]),
        ("some", &["--keep-fp32", "layers.3.*,*.wo.weight"]),
        ("bf16", &["--weights-bf16"]),
    ] {
        let benched = eval_bench_plan(flags, &temporary.path().join(format!("{name}.json")));
        let loaded = eval_doctor_plan(flags, true);
        assert_eq!(loaded, benched, "{name}: eval doctor --load differs from eval bench");
        // The header-only plan says the same of the kernels.
        let header = eval_doctor_plan(flags, false);
        assert_eq!(
            header["prefill"], benched["prefill"],
            "{name}: eval doctor without --load"
        );
        if name == "plain" {
            assert_ne!(benched["prefill"]["projection"], "gemm-f32", "{benched}");
        } else if name != "bf16" {
            assert_eq!(benched["prefill"]["projection"], "gemm-f32", "{name}: {benched}");
        }
    }
}

//! A request that recognition refuses before it looks for a model is
//! refused the same way by every command that builds a runner or plans one:
//! `run`, `trace`, `doctor` and the `eval` commands. The same flags go to
//! each, in the sandbox of `tests/model_lookup.rs` (no weights, an empty
//! working directory and a proxy that refuses every connection), so a
//! command that is not refused first fails with the missing-model error.
use std::{fs, process::Output};

use serde_json::Value;

// The sandbox's helper reads these through `super`.
use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};

#[path = "support/lookup_sandbox.rs"]
mod lookup_sandbox;
#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use lookup_sandbox::Sandbox;

/// The part of the error of a command that reached the lookup, which finds
/// no model of the mode.
const NO_MODEL: &str = "model in";

/// A request that the runner refuses whatever the model is.
struct Refused {
    /// The flags before the command, for `run` and `doctor`.
    flags: &'static [&'static str],
    /// The flags for `trace`, which runs in exact mode and takes no `--mode`
    /// (`None` when its profile accepts the request, or the host decides).
    trace: Option<&'static [&'static str]>,
    /// Whether the refusal is a usage error (exit 2) rather than a failure
    /// (exit 1, which `doctor` reports as the reason there is no plan).
    usage: bool,
    /// What the message says.
    message: &'static str,
}

const REFUSED: [Refused; 6] = [
    Refused {
        flags: &["--decode-threads", "99"],
        trace: Some(&["--decode-threads", "99"]),
        usage: true,
        message: "--decode-threads must be",
    },
    Refused {
        flags: &["--threads", "2", "--decode-threads", "4"],
        trace: Some(&["--threads", "2", "--decode-threads", "4"]),
        usage: true,
        message: "--decode-threads must be 1..=2",
    },
    Refused {
        flags: &["--drafter", "head", "--draft-head", "missing-head.safetensors"],
        trace: Some(&["--drafter", "head", "--draft-head", "missing-head.safetensors"]),
        usage: false,
        message: "--draft-head missing-head.safetensors does not exist",
    },
    Refused {
        flags: &["--mode", "fast", "--cache-layout", "expanded"],
        trace: None,
        usage: false,
        message: "quantized profiles require compact source caches",
    },
    Refused {
        flags: &["--mode", "exact", "--tune", "kv-layers=0"],
        trace: Some(&["--tune", "kv-layers=0"]),
        usage: false,
        message: "kv-layers needs a Q16 or Q4Rot cache",
    },
    Refused {
        flags: &["--weight-layout", "phase-packed"],
        trace: None,
        usage: false,
        message: "quantized profiles do not combine with phase-packed FP32 copies",
    },
];

/// Flags in range, which no command refuses before the lookup. The last two
/// name a head drafter without a draft head: the product commands look for
/// the published head beside the model that the lookup finds.
const ACCEPTED: [&[&str]; 5] = [
    &["--decode-threads", "1"],
    &["--threads", "2", "--decode-threads", "2"],
    &["--mode", "near-exact", "--tune", "kv-layers=0"],
    &["--drafter", "head"],
    &["--drafter", "both"],
];

/// What `RunnerConfig::validate` says of a head drafter without a draft head
/// file, which `focr eval` has no published head to supply.
const NO_HEAD_FILE: &str = "the draft-head drafters need a draft head file";

/// `focr --offline <flags> trace --fixture fixture.json --output t.safetensors`.
fn trace(sandbox: &Sandbox, flags: &[&str]) -> Output {
    sandbox.focr(
        &[
            &["--offline"],
            flags,
            &["trace", "--fixture", "fixture.json", "--output", "t.safetensors"],
        ]
        .concat(),
    )
}

/// The stderr of `output`, whose exit code is `exit` and whose stdout holds
/// nothing, with `message` in it, and no missing-model error.
fn refused(output: &Output, exit: i32, message: &str, context: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(exit), "{context}: {stderr}");
    assert!(
        output.stdout.is_empty(),
        "{context}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(stderr.contains(message), "{context}: {stderr}");
    assert!(!stderr.contains(NO_MODEL), "{context}: {stderr}");
}

/// The report of `doctor --json` for `flags`: its plan and its error.
fn doctor_report(sandbox: &Sandbox, flags: &[&str]) -> (Value, Option<String>) {
    let output = sandbox.focr(&[&["--offline"], flags, &["doctor", "--json"]].concat());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{flags:?}: {stderr}");
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let error = report["error"].as_str().map(str::to_owned);
    (report["plan"].clone(), error)
}

/// `run`, `trace` and `doctor` answer a refused request alike: a usage
/// error ends each with exit 2 and the message, and any other refusal is
/// `run`'s and `trace`'s error (exit 1) and `doctor`'s reason there is no
/// plan, in place of the missing-model error that the lookup would give.
#[test]
fn run_trace_and_doctor_refuse_the_same_requests() {
    let sandbox = Sandbox::new();
    for case in &REFUSED {
        let Refused {
            flags,
            trace: trace_flags,
            usage,
            message,
        } = case;
        let exit = if *usage { 2 } else { 1 };
        let context = format!("{flags:?}");
        let run = sandbox.focr(&[&["--offline"], &flags[..], &["page.png"]].concat());
        refused(&run, exit, message, &format!("run {context}"));
        if let Some(trace_flags) = trace_flags {
            refused(
                &trace(&sandbox, trace_flags),
                exit,
                message,
                &format!("trace {trace_flags:?}"),
            );
        }
        if *usage {
            let output = sandbox.focr(&[&["--offline"], &flags[..], &["doctor", "--json"]].concat());
            refused(&output, 2, message, &format!("doctor {context}"));
        } else {
            let (plan, error) = doctor_report(&sandbox, flags);
            assert_eq!(plan, Value::Null, "doctor {context}");
            let error = error.unwrap_or_default();
            assert!(error.contains(message), "doctor {context}: {error}");
            assert!(!error.contains(NO_MODEL), "doctor {context}: {error}");
        }
    }
}

/// The same flags in range reach the lookup in each command, so the
/// refusals above are the flags' and not the sandbox's.
#[test]
fn requests_in_range_reach_the_lookup_in_run_trace_and_doctor() {
    let sandbox = Sandbox::new();
    for flags in ACCEPTED {
        let run = sandbox.focr(&[&["--offline"], flags, &["page.png"]].concat());
        assert_eq!(run.status.code(), Some(1), "run {flags:?}");
        assert!(String::from_utf8_lossy(&run.stderr).contains(NO_MODEL), "run {flags:?}");
        let (plan, error) = doctor_report(&sandbox, flags);
        assert_eq!(plan, Value::Null, "doctor {flags:?}");
        assert!(error.unwrap_or_default().contains(NO_MODEL), "doctor {flags:?}");
    }
    // `trace` runs in exact mode, which takes the `kv-layers` of no cache.
    for flags in ACCEPTED[..2].iter().chain(&ACCEPTED[3..]) {
        let output = trace(&sandbox, flags);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "trace {flags:?}: {stderr}");
        assert!(stderr.contains(NO_MODEL), "trace {flags:?}: {stderr}");
    }
}

/// The `eval` commands that run a model refuse the same requests with the
/// same exit codes before they look for a model (which, with no
/// `./artifacts/model`, is the error that an accepted request gets), and
/// `eval doctor` reports the others as the reason there is no plan.
#[test]
fn eval_commands_refuse_the_requests_of_the_product_commands() {
    let sandbox = Sandbox::new();
    fs::write(sandbox.path("work/fixture.json"), b"{}").unwrap();
    fs::write(sandbox.path("work/reference.json"), b"{}").unwrap();
    let commands: [&[&str]; 4] = [
        &["bench", "--report", "r.json", "page.png"],
        &["trace", "--fixture", "fixture.json", "--output", "t.safetensors"],
        &["capture-gram", "--output", "grams", "page.png"],
        &[
            "agree",
            "--reference",
            "reference.json",
            "--report",
            "r.json",
            "page.png",
        ],
    ];
    for command in commands {
        let eval = |flags: &[&str]| sandbox.focr(&[&["eval"], flags, command].concat());
        let usage = eval(&["--threads", "2", "--decode-threads", "4"]);
        refused(
            &usage,
            2,
            "--decode-threads must be 1..=2",
            &format!("eval {command:?}"),
        );
        let head = eval(&["--drafter", "head", "--draft-head", "missing-head.safetensors"]);
        refused(
            &head,
            1,
            "--draft-head missing-head.safetensors does not exist",
            &format!("eval {command:?}"),
        );
        // `eval` has no published head beside its model to draft from: a
        // head drafter needs `--draft-head` before any model is looked for.
        for drafter in ["head", "both"] {
            let no_head = eval(&["--drafter", drafter]);
            refused(
                &no_head,
                1,
                NO_HEAD_FILE,
                &format!("eval --drafter {drafter} {command:?}"),
            );
        }
        // In range, the command goes on to its own checks and then the model.
        let accepted = eval(&["--threads", "2", "--decode-threads", "2"]);
        let stderr = String::from_utf8_lossy(&accepted.stderr);
        assert_eq!(accepted.status.code(), Some(1), "eval {command:?}: {stderr}");
        assert!(!stderr.contains("--decode-threads"), "eval {command:?}: {stderr}");
    }
    let output = sandbox.focr(&["eval", "--threads", "2", "--decode-threads", "4", "doctor"]);
    refused(&output, 2, "--decode-threads must be 1..=2", "eval doctor");
    // The same message, from the same check, as the other commands give.
    let output = sandbox.focr(&["eval", "--drafter", "head", "doctor"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["plan"], Value::Null);
    assert_eq!(report["error"], NO_HEAD_FILE);
    let output = sandbox.focr(&[
        "eval",
        "--drafter",
        "head",
        "--draft-head",
        "missing-head.safetensors",
        "doctor",
    ]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["plan"], Value::Null);
    let error = report["error"].as_str().unwrap_or_default();
    assert!(
        error.contains("--draft-head missing-head.safetensors does not exist"),
        "{error}"
    );
}

/// `eval doctor` reports exactly what the `eval` command that runs a model
/// would print for the same request, worded for the command line it
/// answers: a flag that `eval` refuses is never offered, a refusal that
/// holds whatever the folder holds comes before the folder's, a model folder
/// that is a file is called one, a named overlay that is not a file is
/// refused, and a folder without the tokenizer is refused where it stands.
/// The last case is the control: a request nothing refuses reaches the
/// missing-checkpoint error in both.
#[test]
fn eval_doctor_reports_what_eval_bench_prints() {
    let sandbox = Sandbox::new();
    let work = sandbox.path("work");
    let (file, overlay, missing) = ("afile", "overlay.safetensors", "no-overlay.safetensors");
    fs::write(work.join(file), b"x").unwrap();
    fs::write(work.join(overlay), b"stub").unwrap();
    let config = include_str!("fixtures/model-config.json");
    for folder in ["bare", "withtok"] {
        fs::create_dir(work.join(folder)).unwrap();
        fs::write(work.join(folder).join("model.safetensors"), b"stub").unwrap();
        fs::write(work.join(folder).join("config.json"), config).unwrap();
    }
    packed_fixture::fabricate_tokenizer(&work.join("withtok"));
    fs::create_dir(work.join("empty")).unwrap();
    let cases: [(&[&str], &str, &[&str]); 11] = [
        // A 4-bit profile has no QAT weights here: eval names its own flag.
        (
            &["--profile", "w4-body-kv-q4r", "--model", "withtok"],
            "requires QAT weights: pass --model-file <packed-w4>",
            &["--w4-artifact", "--allow-rtn"],
        ),
        // A loader option that meets a kernel-ready file is a refusal, not
        // an error that ends the doctor.
        (
            &["--model-file", "f.safetensors", "--keep-fp32", "x"],
            "apply to the checkpoint loader, not to --model-file",
            &[],
        ),
        (
            &["--model-file", "f.safetensors", "--w8-artifact", overlay],
            "apply to the checkpoint loader, not to --model-file",
            &[],
        ),
        // Both the loader and the profile are checked before the runner
        // can refuse a decode team larger than the pool.
        (
            &[
                "--model-file",
                "f.safetensors",
                "--weights-bf16",
                "--threads",
                "1",
                "--decode-threads",
                "2",
            ],
            "apply to the checkpoint loader, not to --model-file",
            &["--decode-threads"],
        ),
        (
            &["--profile", "w4-body-kv-q4r", "--threads", "1", "--decode-threads", "2"],
            "requires QAT weights",
            &["--decode-threads"],
        ),
        // A model folder that is a file: no advice to fetch into it.
        (
            &["--model", file],
            "is not a folder: name the folder that holds the model files",
            &["fetch_reference"],
        ),
        // What the flags decide comes before what the folder holds.
        (
            &["--w8-artifact", overlay, "--model", "empty"],
            "--w8-artifact applies to 8-bit profiles",
            &["FP32 checkpoint"],
        ),
        (
            &[
                "--profile",
                "w8-body-kv-q8",
                "--w8-artifact",
                missing,
                "--model",
                "empty",
            ],
            "W8 overlay missing:",
            &["FP32 checkpoint"],
        ),
        // The tokenizer is asked for before any weights load.
        (
            &["--model", "bare"],
            "bare lacks tokenizer.json and tokenizer_config.json, which recognition reads; fetch them with: hf download",
            &[],
        ),
        // The controls: a request nothing refuses reaches the folder's
        // checks, the missing checkpoint and the stubs' own load.
        (
            &["--model", "empty"],
            "no FP32 checkpoint (model.safetensors and config.json) in",
            &[],
        ),
        (&["--model", "withtok"], "", &[]),
    ];
    let message = |stderr: &str| stderr.trim_end().strip_prefix("error: ").unwrap_or(stderr).to_owned();
    for (flags, says, omits) in cases {
        let context = format!("{flags:?}");
        let bench = sandbox.focr(
            &[
                &["--offline", "eval"],
                flags,
                &["bench", "--report", "r.json", "page.png"],
            ]
            .concat(),
        );
        let bench_stderr = String::from_utf8_lossy(&bench.stderr).into_owned();
        let doctor = sandbox.focr(&[&["--offline", "eval"], flags, &["doctor"]].concat());
        assert_eq!(
            doctor.status.code(),
            Some(0),
            "{context}: {}",
            String::from_utf8_lossy(&doctor.stderr)
        );
        let report: Value = serde_json::from_slice(&doctor.stdout).unwrap();
        if says.is_empty() {
            // Nothing refuses it: the doctor has a plan, and the bench goes on to the load.
            assert!(report["plan"].is_object(), "{context}: {report}");
            assert_eq!(report["error"], Value::Null, "{context}: {report}");
            assert!(!bench_stderr.contains("lacks tokenizer"), "{context}: {bench_stderr}");
            continue;
        }
        assert_eq!(bench.status.code(), Some(1), "{context}: {bench_stderr}");
        assert_eq!(report["plan"], Value::Null, "{context}: {report}");
        let reason = report["error"].as_str().unwrap_or_default();
        assert_eq!(reason, message(&bench_stderr), "{context}");
        assert!(reason.contains(says), "{context}: {reason}");
        for omit in omits {
            assert!(!reason.contains(omit), "{context}: {reason}");
        }
    }
}

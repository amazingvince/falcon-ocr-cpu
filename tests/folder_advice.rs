//! What a model folder that cannot serve a request is told to fetch, by the
//! mode and by what the folder holds: the same advice from every path that
//! reports a model it cannot use. Each run gives `--model DIR` to a folder of
//! stub files in the sandbox of `tests/model_lookup.rs`, so nothing loads.
use std::fs;

use serde_json::Value;

// The sandbox's helper reads these through `super`.
use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};

#[path = "support/lookup_sandbox.rs"]
mod lookup_sandbox;
use lookup_sandbox::cli_run::failure;
#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use lookup_sandbox::Sandbox;

/// The checkpoint's weights, a stub.
const WEIGHTS: &str = "model.safetensors";
/// The checkpoint's configuration: the real one, which `doctor` reads.
const CONFIG: &str = "config.json";
/// The overlay that fast mode reads from its folder by default.
const OVERLAY: &str = "w8-gptq.safetensors";
/// What a folder that completes the checkpoint is told, where nothing more is
/// needed: both files, and nothing about another file.
const FETCHES_BOTH: &str = "to fetch both checkpoint files: python scripts/fetch_reference.py --output";
/// What it says first when the mode needs more than the checkpoint.
const BUT_FAST: &str = "but not its config.json, and fast mode needs the GPTQ overlay";
/// The same for w4.
const BUT_W4: &str = "but not its config.json, and w4 mode needs QAT weights";

/// One folder state and request, and what its error must say.
struct Case {
    /// The files of the folder (stubs, but for the real `config.json`).
    files: &'static [&'static str],
    /// The flags before `page.png`.
    flags: &'static [&'static str],
    /// What the error contains.
    says: &'static [&'static str],
    /// What it does not.
    omits: &'static [&'static str],
}

/// The cases, by the files the folder holds and the mode.
const CASES: &[Case] = &[
    // The weights without the config: completing the checkpoint serves exact
    // and near-exact, and fast with an overlay or `--allow-rtn`, which the
    // advice does not repeat; it does not serve fast without one, nor w4.
    Case {
        files: &[WEIGHTS],
        flags: &["--mode", "exact"],
        says: &[FETCHES_BOTH],
        omits: &["but not its config.json, and"],
    },
    Case {
        files: &[WEIGHTS],
        flags: &["--mode", "near-exact"],
        says: &[FETCHES_BOTH],
        omits: &["but not its config.json, and"],
    },
    Case {
        files: &[WEIGHTS],
        flags: &["--mode", "fast"],
        says: &[FETCHES_BOTH, BUT_FAST, "int8-gptq-g64.safetensors", "--allow-rtn"],
        omits: &[],
    },
    Case {
        files: &[WEIGHTS],
        flags: &["--mode", "fast", "--allow-rtn"],
        says: &[FETCHES_BOTH],
        omits: &["but not its config.json, and"],
    },
    Case {
        files: &[WEIGHTS, OVERLAY],
        flags: &["--mode", "fast"],
        says: &[FETCHES_BOTH],
        omits: &["but not its config.json, and"],
    },
    Case {
        files: &[WEIGHTS, "named-overlay.safetensors"],
        flags: &["--mode", "fast", "--w8-artifact", "named-overlay.safetensors"],
        says: &[FETCHES_BOTH],
        omits: &["but not its config.json, and"],
    },
    Case {
        files: &[WEIGHTS],
        flags: &["--mode", "w4"],
        says: &[FETCHES_BOTH, BUT_W4, "int4-qat-g32.safetensors", "--w4-artifact"],
        omits: &[],
    },
    // `--w4-artifact` names the QAT weights, so the whole checkpoint serves.
    Case {
        files: &[WEIGHTS, "named-overlay.safetensors"],
        flags: &["--w4-artifact", "named-overlay.safetensors"],
        says: &[FETCHES_BOTH],
        omits: &["but not its config.json, and", "config.json: No such file"],
    },
    // The config without the weights is no checkpoint: the packed files, and
    // the checkpoint only where it would serve.
    Case {
        files: &[CONFIG],
        flags: &["--mode", "near-exact"],
        says: &[
            "no near-exact model in",
            "falcon-ocr-v1.5-int16-g64.safetensors",
            "or download the FP32 checkpoint",
        ],
        omits: &[],
    },
    Case {
        files: &[CONFIG],
        flags: &[],
        says: &["no unified model in", "falcon-ocr-v1.5-unified.safetensors"],
        omits: &["FP32 checkpoint"],
    },
    Case {
        files: &[CONFIG],
        flags: &["--mode", "fast"],
        says: &["no fast model in", "falcon-ocr-v1.5-int8-gptq-g64.safetensors"],
        omits: &["FP32 checkpoint"],
    },
    Case {
        files: &[CONFIG],
        flags: &["--mode", "w4"],
        says: &["no w4 model in", "falcon-ocr-v1.5-int4-qat-g32.safetensors"],
        omits: &["FP32 checkpoint"],
    },
    // A whole checkpoint without what the mode needs besides: the same
    // sentence that a partial one is told.
    Case {
        files: &[WEIGHTS, CONFIG],
        flags: &["--mode", "fast"],
        says: &[
            "fast mode needs the GPTQ overlay",
            "int8-gptq-g64.safetensors",
            "--allow-rtn",
        ],
        omits: &["holds model.safetensors"],
    },
    Case {
        files: &[WEIGHTS, CONFIG],
        flags: &["--mode", "w4"],
        says: &["w4 mode needs QAT weights", "int4-qat-g32.safetensors", "--w4-artifact"],
        omits: &["holds model.safetensors"],
    },
    // A named overlay that is not a file is refused first, whatever the
    // folder holds (the cases below, with the file there, are the controls).
    Case {
        files: &[],
        flags: &["--w4-artifact", "no-such-overlay.safetensors"],
        says: &["W4 overlay missing: no-such-overlay.safetensors"],
        omits: &["fetch_reference.py"],
    },
    Case {
        files: &[WEIGHTS, CONFIG],
        flags: &["--mode", "fast", "--w8-artifact", "no-such-overlay.safetensors"],
        says: &["W8 overlay missing: no-such-overlay.safetensors"],
        omits: &["fetch_reference.py"],
    },
    // Nothing at all: the artifact flags need the checkpoint.
    Case {
        files: &[],
        flags: &["--w4-artifact", "named-overlay.safetensors"],
        says: &[
            "applies to the FP32 checkpoint",
            "fetch_reference.py",
            "to use a packed w4 file",
        ],
        omits: &[],
    },
    Case {
        files: &[],
        flags: &["--mode", "fast", "--w8-artifact", "named-overlay.safetensors"],
        says: &[
            "applies to the FP32 checkpoint",
            "fetch_reference.py",
            "to use a packed fast file",
        ],
        omits: &[],
    },
];

/// Every command in `text` that fetches files (`... --local-dir DIR`,
/// `... --output DIR`) can be pasted as it stands: its last word is the
/// folder and nothing is attached to it (no comma, bracket or full stop, and
/// no parenthesis after it), though a `;` may end the clause.
fn assert_pasteable(text: &str, context: &str) {
    for marker in ["--local-dir ", "--output "] {
        for (at, _) in text.match_indices(marker) {
            let mut words = text[at + marker.len()..].split_whitespace();
            let folder = words.next().unwrap_or_default();
            let folder = folder.strip_suffix(';').unwrap_or(folder);
            assert!(
                !folder.is_empty() && !folder.ends_with([',', ')', '.']),
                "{context}: {folder:?} ends a command in {text}"
            );
            assert!(
                !words.next().is_some_and(|next| next.starts_with('(')),
                "{context}: a parenthesis follows the command in {text}"
            );
        }
    }
}

/// A folder `name` in the working directory holding `files`.
fn folder(sandbox: &Sandbox, name: &str, files: &[&str]) {
    let dir = sandbox.path(&format!("work/{name}"));
    fs::create_dir_all(&dir).unwrap();
    for file in files {
        let content: &[u8] = if *file == CONFIG {
            include_bytes!("fixtures/model-config.json")
        } else {
            b"stub"
        };
        fs::write(dir.join(file), content).unwrap();
    }
}

/// Recognition with `--model DIR` names, for every folder state and mode,
/// what to fetch: the checkpoint's missing file with what the mode needs
/// besides, the packed files, or the overlay.
#[test]
fn a_folder_that_cannot_serve_a_mode_is_told_what_to_fetch_for_that_mode() {
    let sandbox = Sandbox::new();
    fs::write(sandbox.path("work/named-overlay.safetensors"), b"stub").unwrap();
    for (index, case) in CASES.iter().enumerate() {
        let name = format!("folder-{index}");
        folder(&sandbox, &name, case.files);
        let context = format!("{:?} with {:?}", case.files, case.flags);
        let output = sandbox.focr(&[&["--offline", "--model", &name], case.flags, &["page.png"]].concat());
        let stderr = failure(&output, 1, None);
        for needle in case.says {
            assert!(stderr.contains(needle), "{context}: {needle:?} not in {stderr}");
        }
        for needle in case.omits {
            assert!(!stderr.contains(needle), "{context}: {needle:?} in {stderr}");
        }
        assert_pasteable(&stderr, &context);
        // `doctor` gives the reason there is no plan, in the same words.
        let output = sandbox.focr(&[&["--offline", "--model", &name], case.flags, &["doctor", "--json"]].concat());
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        let error = report["error"].as_str().unwrap_or_default();
        for needle in case.says {
            assert!(error.contains(needle), "doctor {context}: {needle:?} not in {error}");
        }
    }
}

/// `pack` reads the checkpoint whatever the mode, so a folder with only its
/// weights is told to fetch both files, and an empty one to fetch it.
#[test]
fn pack_asks_for_the_checkpoint_in_every_mode() {
    let sandbox = Sandbox::new();
    folder(&sandbox, "weights", &[WEIGHTS]);
    folder(&sandbox, "empty", &[]);
    for mode in ["exact", "near-exact", "fast", "w4"] {
        let pack = |dir: &str| {
            let flags = [
                "--offline",
                "--model",
                dir,
                "--mode",
                mode,
                "pack",
                "--output",
                "out.safetensors",
            ];
            failure(&sandbox.focr(&flags), 1, None)
        };
        let stderr = pack("weights");
        assert!(stderr.contains(FETCHES_BOTH), "{mode}: {stderr}");
        let stderr = pack("empty");
        assert!(stderr.contains("pack reads the FP32 checkpoint"), "{mode}: {stderr}");
    }
}

/// A folder that lacks a tokenizer file says which, with the command that
/// fetches exactly those, as the reason `doctor` has no plan (it asks before
/// any weights load, `--load` or not), and a run refuses it the same way.
#[test]
fn a_folder_without_its_tokenizer_files_is_told_how_to_fetch_them() {
    let sandbox = Sandbox::new();
    folder(&sandbox, "model", &[]);
    packed_fixture::fabricate_packed(
        &sandbox.path("work/model/falcon-ocr-v1.5-int16-g64.safetensors"),
        "w16-body-kv-q16",
    );
    let reasons = |sandbox: &Sandbox| {
        let doctor = sandbox.focr(&[
            "--offline",
            "--mode",
            "near-exact",
            "--model",
            "model",
            "doctor",
            "--load",
        ]);
        assert!(doctor.status.success(), "{}", String::from_utf8_lossy(&doctor.stderr));
        let report = String::from_utf8(doctor.stdout).unwrap();
        assert!(!report.contains("load:"), "{report}");
        let report = report
            .lines()
            .find(|line| line.starts_with("plan: "))
            .unwrap()
            .to_owned();
        assert!(report.starts_with("plan: none ("), "{report}");
        let run = failure(
            &sandbox.focr(&["--offline", "--mode", "near-exact", "--model", "model", "page.png"]),
            1,
            None,
        );
        (report, run)
    };
    let (report, run) = reasons(&sandbox);
    for text in [&report, &run] {
        assert!(
            text.contains("model lacks tokenizer.json and tokenizer_config.json, which recognition reads; fetch them with: hf download"),
            "{text}"
        );
        assert!(
            text.contains(" tokenizer.json tokenizer_config.json --revision "),
            "{text}"
        );
    }
    fs::write(sandbox.path("work/model/tokenizer.json"), b"{}").unwrap();
    let (report, run) = reasons(&sandbox);
    for text in [&report, &run] {
        assert!(
            text.contains("model lacks tokenizer_config.json, which recognition reads; fetch it with: hf download"),
            "{text}"
        );
        assert!(text.contains(" tokenizer_config.json --revision "), "{text}");
        assert!(!text.contains(" tokenizer.json "), "{text}");
    }
    // The control: with both files the folder is not refused for them.
    fs::write(sandbox.path("work/model/tokenizer_config.json"), b"{}").unwrap();
    let report = String::from_utf8(sandbox.focr(&["--offline", "--model", "model", "doctor"]).stdout).unwrap();
    assert!(!report.contains("lacks tokenizer"), "{report}");
}

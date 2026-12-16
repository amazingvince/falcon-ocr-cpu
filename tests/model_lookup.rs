//! Where `focr` looks for the model when `--model` is `auto`, and what it
//! says when nothing holds it, without weights or the network: each run
//! has an empty working directory (so no ./artifacts/model), a temporary
//! per-user cache folder, and a proxy that refuses every connection, so a
//! download that should not happen fails instead of reaching the network.
//!
//! Unix only: the cache folder is redirected through `XDG_CACHE_HOME` (and
//! `HOME` on macOS); Windows names it through a known-folder lookup that no
//! variable redirects.
#![cfg(unix)]

use std::{fs, path::Path};

use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};
use serde_json::Value;

#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use packed_fixture::fabricate_packed;
#[path = "support/lookup_sandbox.rs"]
mod lookup_sandbox;
use lookup_sandbox::{NEAR_EXACT, NEAR_EXACT_SIZES, Sandbox, failure};
#[path = "support/downloader.rs"]
mod downloader;
use downloader::{DOWNLOADER, downloads, rules_out};

/// The near-exact files a lookup counts, as it says it will not download
/// them.
const NEAR_EXACT_COUNT: &str = "4 files (906 MB)";

/// The manual command for `files`, up to its revision.
fn manual(files: &[&str]) -> String {
    format!(
        "hf download BEE-spoke-data/falcon-ocr-v1.5-cpu {} --revision ",
        files.join(" ")
    )
}

#[test]
fn offline_with_no_model_anywhere_fails_naming_the_files_and_the_command() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    for arguments in [&["--offline", "page.png"][..], &["--offline", "run", "page.png"]] {
        let stderr = failure(&sandbox.focr(arguments));
        assert!(
            stderr.contains(&format!(
                "error: no near-exact model in artifacts/model or {}, and {}; fetch them with: {}",
                cache.display(),
                rules_out("--offline", NEAR_EXACT_COUNT),
                manual(&NEAR_EXACT)
            )),
            "{stderr}"
        );
        assert!(
            stderr.trim_end().ends_with(&format!("--local-dir {}", cache.display())),
            "{stderr}"
        );
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
    // --escalate adds the near-exact file to the fast mode's.
    let stderr = failure(&sandbox.focr(&["--offline", "--mode", "fast", "page.png", "--escalate"]));
    assert!(
        stderr.contains(&manual(&[
            "falcon-ocr-v1.5-int8-gptq-g64.safetensors",
            "falcon-ocr-v1.5-draft-head.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "falcon-ocr-v1.5-int16-g64.safetensors",
        ])),
        "{stderr}"
    );
    // W4 rereads in fast mode first, so it adds the fast file as well.
    let stderr = failure(&sandbox.focr(&["--offline", "--mode", "w4", "page.png", "--escalate"]));
    assert!(
        stderr.contains(&manual(&[
            "falcon-ocr-v1.5-int4-qat-g32.safetensors",
            "falcon-ocr-v1.5-draft-head-w4.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "falcon-ocr-v1.5-int8-gptq-g64.safetensors",
            "falcon-ocr-v1.5-int16-g64.safetensors",
            "falcon-ocr-v1.5-draft-head.safetensors",
        ])),
        "{stderr}"
    );
    assert!(!cache.exists(), "--offline created {}", cache.display());
}

#[test]
fn an_explicit_model_folder_fails_with_the_manual_command_and_never_downloads() {
    let sandbox = Sandbox::new();
    let empty = sandbox.path("empty");
    fs::create_dir(&empty).unwrap();
    let cache = sandbox.cache();
    let stderr = failure(&sandbox.focr(&["--model", empty.to_str().unwrap(), "page.png"]));
    assert!(
        stderr.contains(&format!(
            "error: no near-exact model in {}: pass --model-file, or download the packed files: {}",
            empty.display(),
            manual(&NEAR_EXACT)
        )),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "--local-dir {}; or download the FP32 checkpoint: python scripts/fetch_reference.py --output {}",
            empty.display(),
            empty.display()
        )),
        "{stderr}"
    );
    for word in ["downloading", "recognition", &cache.display().to_string()] {
        assert!(!stderr.contains(word), "{word:?} in {stderr}");
    }
    assert!(!cache.exists());
}

/// The checkpoint is advised only to a run it would serve once fetched:
/// not fast mode without `--allow-rtn` (the folder then lacks the GPTQ
/// overlay), nor a run that needs a draft head (the checkpoint has none).
#[test]
fn the_checkpoint_is_advised_only_where_it_would_serve_the_run() {
    let sandbox = Sandbox::new();
    let empty = sandbox.path("empty");
    fs::create_dir(&empty).unwrap();
    let empty = empty.to_str().unwrap();
    let advised = |flags: &[&str]| {
        let stderr = failure(&sandbox.focr(&[&["--model", empty], flags, &["page.png"]].concat()));
        assert!(
            stderr.contains("download the packed files: hf download"),
            "{flags:?}: {stderr}"
        );
        stderr.contains("python scripts/fetch_reference.py")
    };
    assert!(advised(&[]));
    assert!(advised(&["--mode", "exact"]));
    assert!(advised(&["--mode", "fast", "--allow-rtn"]));
    assert!(advised(&["--drafter", "ngram"]));
    assert!(!advised(&["--mode", "fast"]));
    assert!(!advised(&["--mode", "w4"]));
    for drafter in ["head", "both"] {
        assert!(!advised(&["--drafter", drafter]), "{drafter}");
        assert!(!advised(&["--mode", "exact", "--drafter", drafter]), "{drafter}");
    }
    // A head named by file is not required beside the weights.
    let head = sandbox.path("work/head.safetensors");
    packed_fixture::fabricate_draft_head(&head);
    assert!(advised(&["--drafter", "head", "--draft-head", head.to_str().unwrap()]));
}

/// Without --offline: a run that fails its option, output or input checks
/// (an image on stdin included, which is read and decoded first) fails
/// before the lookup could download anything.
#[test]
fn nothing_is_downloaded_for_a_run_that_fails_its_checks() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let png = fs::read(sandbox.path("work/page.png")).unwrap();
    let failures = [
        (sandbox.focr(&["absent.png"]), "absent.png".to_owned()),
        (
            sandbox.focr(&["page.png", "-o", "absent/page.txt"]),
            "-o absent/page.txt: the folder absent does not exist".to_owned(),
        ),
        (
            sandbox.focr(&["page.png", "--output-dir", "page.png"]),
            "--output-dir page.png is not a directory".to_owned(),
        ),
        (sandbox.piped(&[], &png[..40]), "decoding the image on stdin".to_owned()),
    ];
    for (output, expected) in failures {
        let stderr = failure(&output);
        assert!(stderr.contains(&expected), "{expected:?} not in {stderr}");
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
    // An image on stdin with --output-dir: a usage error, exit 2.
    let output = sandbox.piped(&["--output-dir", "pages"], &png);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.starts_with("error: stdin has no file name; use -o FILE"),
        "{stderr}"
    );
    // A whole image on stdin is decoded, and only then is the model looked
    // up; so is the draft head of --drafter head, which the model's folder
    // holds.
    let stderr = failure(&sandbox.piped(&["--offline"], &png));
    assert!(stderr.contains(&rules_out("--offline", NEAR_EXACT_COUNT)), "{stderr}");
    let stderr = failure(&sandbox.focr(&["--offline", "page.png", "--drafter", "head"]));
    assert!(stderr.contains(&rules_out("--offline", NEAR_EXACT_COUNT)), "{stderr}");
    assert!(!cache.exists());
}

/// The error of `--drafter DRAFTER` without a head at `missing`: it names
/// the flag and the command that fetches the published head into the folder.
fn no_head(drafter: &str, missing: &Path) -> String {
    let dir = missing.parent().unwrap();
    format!(
        "--drafter {drafter} drafts from a draft head, and there is none at {}: pass --draft-head FILE, or \
         download the published head with: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu {} --revision {} \
         --local-dir {}",
        missing.display(),
        missing.file_name().unwrap().to_str().unwrap(),
        "8a9f909dd6f7ebe3082183fd46aef147c3853c62",
        dir.display()
    )
}

/// `--drafter head` or `both` without --draft-head drafts from the head the
/// automatic choice would take (the w4 one in w4 mode), and without it a
/// run fails naming where it looked and --draft-head; doctor reports it as
/// the reason there is no plan.
#[test]
fn an_explicit_head_drafter_drafts_from_the_published_head() {
    let sandbox = Sandbox::new();
    let model = sandbox.path("model");
    fs::create_dir(&model).unwrap();
    fabricate_packed(&model.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    packed_fixture::fabricate_tokenizer(&model);
    let head = model.join(NEAR_EXACT[1]);
    let w4_head = model.join("falcon-ocr-v1.5-draft-head-w4.safetensors");
    let with = |drafter: &str, mode: &str, command: &str| {
        let arguments = [
            "--model",
            model.to_str().unwrap(),
            "--mode",
            mode,
            "--drafter",
            drafter,
            command,
        ];
        sandbox.focr(&arguments)
    };
    let stderr = failure(&with("head", "near-exact", "page.png"));
    assert_eq!(stderr, format!("error: {}\n", no_head("head", &head)));
    for (drafter, mode, missing) in [
        ("head", "near-exact", &head),
        ("both", "near-exact", &head),
        ("head", "w4", &w4_head),
    ] {
        // The folder holds no w4 weights, which the plan's reason names
        // before the head, as a run would.
        let reason = if mode == "w4" {
            format!("no w4 model in {}", model.display())
        } else {
            no_head(drafter, missing)
        };
        let output = with(drafter, mode, "doctor");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(report.contains(&format!("plan: none ({reason}")), "{report}");
        assert!(report.contains(&format!("{} (missing)", missing.display())), "{report}");
        fs::write(missing, b"stub").unwrap();
        // doctor reads no tensor of it; the folder holds no w4 weights, so
        // that plan is none.
        let output = with(drafter, mode, "doctor");
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let report = String::from_utf8_lossy(&output.stdout);
        let source = if drafter == "both" { "n-gram then " } else { ", " };
        let planned = format!("{source}draft head {}", missing.display());
        assert_eq!(report.contains(&planned), mode != "w4", "{report}");
        fs::remove_file(missing).unwrap();
    }
    // The w4 head is not the stock modes' fallback.
    fs::write(&w4_head, b"stub").unwrap();
    let report = String::from_utf8(with("head", "near-exact", "doctor").stdout).unwrap();
    assert!(
        report.contains(&format!("plan: none ({}", no_head("head", &head))),
        "{report}"
    );
}

/// A head is optional until explicitly requested. The same folder can
/// serve a default run and be passed over for a run with a head drafter.
#[test]
fn a_required_draft_head_can_move_the_lookup_to_the_cache() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let local = sandbox.path("work/artifacts/model");
    fs::create_dir_all(&local).unwrap();
    fabricate_packed(&local.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    for name in &NEAR_EXACT[2..] {
        fs::write(local.join(name), b"{}").unwrap();
    }
    let missing = Path::new("artifacts/model").join(NEAR_EXACT[1]);
    let record = sandbox.doctor(&["--drafter", "head"]);
    assert_eq!(record["model_lookup"]["found"], "none");
    assert!(
        record["error"]
            .as_str()
            .unwrap()
            .contains(&downloads("with these options"))
    );
    assert_eq!(
        record["model_lookup"]["passed_over"][0]["reason"],
        no_head("head", &missing)
    );
    assert_eq!(
        record["model_lookup"]["download"]["files"],
        serde_json::json!(NEAR_EXACT)
    );
    assert!(record["plan"].is_null());
    assert!(!cache.exists());

    sandbox.fill_cache(&cache, true);
    for drafter in ["head", "both"] {
        let record = sandbox.doctor(&["--offline", "--drafter", drafter]);
        let lookup = &record["model_lookup"];
        assert_eq!(lookup["found"], "cache", "{record}");
        assert_eq!(lookup["passed_over"][0]["dir"], "artifacts/model");
        assert_eq!(lookup["passed_over"][0]["reason"], no_head(drafter, &missing));
        assert_eq!(
            record["plan"]["draft_head"],
            serde_json::json!(cache.join(NEAR_EXACT[1]))
        );
        // The sparse weights fail at load, after the run chose the same folder.
        let stderr = failure(&sandbox.focr(&["--offline", "--drafter", drafter, "page.png"]));
        assert!(
            stderr.starts_with(&format!(
                "warning: passed over artifacts/model: {}\n",
                no_head(drafter, &missing)
            )),
            "{stderr}"
        );
        assert!(
            stderr.contains(&format!("loading the model from {}", cache.display())),
            "{stderr}"
        );
    }
    // A head that a flag names is looked for where the flag says, and a
    // run refuses one that is not a file before it looks for a model.
    packed_fixture::fabricate_draft_head(&sandbox.path("work/mine"));
    for args in [
        &[][..],
        &["--drafter", "ngram"],
        &["--drafter", "head", "--draft-head", "mine"],
    ] {
        let record = sandbox.doctor(args);
        assert_eq!(record["model_lookup"]["found"], "local", "{record}");
        assert!(record["plan"].is_object(), "{record}");
    }
    fs::write(local.join(NEAR_EXACT[1]), b"stub").unwrap();
    assert_eq!(sandbox.doctor(&["--drafter", "head"])["model_lookup"]["found"], "local");
}

/// W4 drafts from its own head and needs the stock head for rereads only.
#[test]
fn w4_escalation_checks_both_heads_before_choosing_a_folder() {
    let sandbox = Sandbox::new();
    let local = sandbox.path("work/artifacts/model");
    fs::create_dir_all(&local).unwrap();
    fabricate_packed(
        &local.join("falcon-ocr-v1.5-int4-qat-g32.safetensors"),
        "w4-body-kv-q4r",
    );
    fabricate_packed(&local.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    for name in &NEAR_EXACT[2..] {
        fs::write(local.join(name), b"{}").unwrap();
    }
    let args = ["--offline", "--mode", "w4", "--drafter", "both"];
    let w4_head = "falcon-ocr-v1.5-draft-head-w4.safetensors";
    let record = sandbox.doctor(&args);
    assert_eq!(
        record["model_lookup"]["passed_over"][0]["reason"],
        no_head("both", &Path::new("artifacts/model").join(w4_head))
    );
    fs::write(local.join(w4_head), b"stub").unwrap();
    assert_eq!(sandbox.doctor(&args)["model_lookup"]["found"], "local");
    let stderr = failure(&sandbox.focr(&[&args[..], &["page.png", "--escalate"]].concat()));
    let reason = no_head("both", &Path::new("artifacts/model").join(NEAR_EXACT[1]));
    assert!(
        stderr
            .trim_end()
            .ends_with(&format!("passed over artifacts/model: {reason}")),
        "{stderr}"
    );
}

/// `doctor --drafter head` in a folder that serves the weights but lacks the
/// head reports what is missing as the reason there is no plan, in the text
/// and in the JSON record, and loads nothing; `run` and `trace` fail
/// there.
#[test]
fn doctor_reports_a_folder_that_lacks_the_head_it_drafts_from() {
    let sandbox = Sandbox::new();
    let model = sandbox.path("model");
    fs::create_dir(&model).unwrap();
    fabricate_packed(&model.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    packed_fixture::fabricate_tokenizer(&model);
    let message = no_head("head", &model.join(NEAR_EXACT[1]));
    let folder = model.to_str().unwrap();
    let text = sandbox.focr(&["--model", folder, "--drafter", "head", "doctor", "--load"]);
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    let text = String::from_utf8(text.stdout).unwrap();
    for row in [
        format!("plan: none ({message})"),
        format!("model: {} (--model)", model.display()),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    assert!(!text.contains("load:"), "{text}");
    let json = sandbox.focr(&["--model", folder, "--drafter", "head", "doctor", "--load", "--json"]);
    assert!(json.status.success(), "{}", String::from_utf8_lossy(&json.stderr));
    let record: Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(record["plan"], Value::Null, "{record}");
    assert_eq!(record["error"], message.as_str(), "{record}");
    assert_eq!(record["load"], Value::Null, "{record}");
    assert_eq!(record["model_lookup"]["found"], "explicit", "{record}");
    // The head named by --draft-head is not looked for beside the weights.
    let stub = sandbox.path("stub-head.safetensors");
    packed_fixture::fabricate_draft_head(&stub);
    let record = sandbox.doctor(&[
        "--model",
        folder,
        "--drafter",
        "head",
        "--draft-head",
        stub.to_str().unwrap(),
    ]);
    assert!(record["plan"].is_object(), "{record}");
    assert_eq!(record["error"], Value::Null, "{record}");
    // A run fails there, with the same message.
    let stderr = failure(&sandbox.focr(&["--model", folder, "--drafter", "head", "page.png"]));
    assert_eq!(stderr, format!("error: {message}\n"));
}

/// `doctor --drafter head` with no folder that serves the model reports the
/// lookup, as plain `doctor` does: the folder's own reason comes first, as
/// in a run, because a folder that holds no model has no head to miss (the
/// download brings it).
#[test]
fn doctor_with_a_head_drafter_and_no_model_anywhere_reports_the_lookup() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let text = sandbox.focr(&["--offline", "--drafter", "head", "doctor"]);
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    let text = String::from_utf8(text.stdout).unwrap();
    for row in [
        "plan: none (no near-exact model in artifacts/model or ".to_owned(),
        format!("model: none (looked in artifacts/model, then {})", cache.display()),
        format!("cache: {} (0 of the 4 near-exact files)", cache.display()),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    assert!(!text.contains("drafts from a draft head"), "{text}");
    let record = sandbox.doctor(&["--offline", "--drafter", "both"]);
    assert_eq!(record["plan"], Value::Null, "{record}");
    assert!(
        record["error"]
            .as_str()
            .unwrap()
            .starts_with("no near-exact model in artifacts/model or "),
        "{record}"
    );
    assert_eq!(record["model_lookup"]["found"], "none", "{record}");
    assert!(!cache.exists(), "doctor created {}", cache.display());
}

#[test]
fn doctor_reports_the_lookup_the_cache_and_what_recognition_downloads() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let record = sandbox.doctor(&["--offline"]);
    let lookup = &record["model_lookup"];
    assert_eq!(lookup["found"], "none");
    assert_eq!(lookup["dir"], Value::Null);
    assert_eq!(lookup["looked_in"], serde_json::json!(["artifacts/model", cache]));
    let files: Vec<_> = lookup["cache"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| (file["name"].as_str().unwrap(), file["present"].as_bool().unwrap()))
        .collect();
    assert_eq!(files, NEAR_EXACT.map(|name| (name, false)));
    let download = &lookup["download"];
    assert_eq!(download["automatic"], false);
    assert_eq!(
        download["from"],
        "https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu"
    );
    assert_eq!(download["into"], serde_json::json!(cache));
    assert_eq!(download["bytes"], 905_946_727);
    assert!(
        record["error"]
            .as_str()
            .unwrap()
            .contains(&rules_out("--offline", NEAR_EXACT_COUNT)),
        "{record}"
    );
    // Without --offline, recognition would download them, in a build that
    // can.
    let record = sandbox.doctor(&[]);
    assert_eq!(record["model_lookup"]["download"]["automatic"], DOWNLOADER);
    let error = record["error"].as_str().unwrap();
    let reason = if DOWNLOADER {
        format!(
            ": recognition (focr <image>) downloads 4 files (906 MB) from \
             https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu into {} on first use; or fetch them",
            cache.display()
        )
    } else {
        format!(", and {}; fetch them", downloader::NO_DOWNLOADER)
    };
    assert!(
        error.starts_with(&format!(
            "no near-exact model in artifacts/model or {}{reason} with: {}",
            cache.display(),
            manual(&NEAR_EXACT)
        )),
        "{error}"
    );
    // The text rows, which doctor prints by default.
    let output = sandbox.focr(&["--offline", "doctor"]);
    assert!(output.status.success());
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(serde_json::from_str::<Value>(&text).is_err(), "{text}");
    for row in [
        format!("model: none (looked in artifacts/model, then {})", cache.display()),
        format!("cache: {} (0 of the 4 near-exact files)", cache.display()),
        format!("cache: {:41} (missing, 806 MB)", NEAR_EXACT[0]),
        "plan: none (no near-exact model in artifacts/model or".to_owned(),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    assert!(!cache.exists(), "doctor created {}", cache.display());
}

#[test]
fn cache_files_of_the_right_names_and_wrong_sizes_count_as_missing() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    fs::create_dir_all(&cache).unwrap();
    for name in NEAR_EXACT {
        fs::write(cache.join(name), b"short").unwrap();
    }
    let record = sandbox.doctor(&["--offline"]);
    let lookup = &record["model_lookup"];
    assert_eq!(lookup["found"], "none");
    assert!(
        lookup["cache"]["files"]
            .as_array()
            .unwrap()
            .iter()
            .all(|file| file["present"] == false),
        "{lookup}"
    );
    let stderr = failure(&sandbox.focr(&["--offline", "page.png"]));
    assert!(stderr.contains(&rules_out("--offline", NEAR_EXACT_COUNT)), "{stderr}");
    // Nothing in the cache folder was touched.
    for name in NEAR_EXACT {
        assert_eq!(fs::read(cache.join(name)).unwrap(), b"short");
    }
}

/// The reason ./artifacts/model holding a stray `model.safetensors` gets.
const STRAY: &str = "passed over artifacts/model: artifacts/model holds model.safetensors but not its config.json; to \
                     fetch both checkpoint files: python scripts/fetch_reference.py --output artifacts/model";

/// A ./artifacts/model that holds only a stray `model.safetensors` cannot
/// serve a run: it is passed over, with why, for the cache folder or the
/// download, and doctor reports it instead of failing.
#[test]
fn a_stray_checkpoint_file_does_not_hide_the_cache_or_the_download() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    fs::create_dir_all(sandbox.path("work/artifacts/model")).unwrap();
    fs::write(sandbox.path("work/artifacts/model/model.safetensors"), b"junk").unwrap();
    let stderr = failure(&sandbox.focr(&["--offline", "page.png"]));
    assert!(
        stderr.contains(&format!(
            "error: no near-exact model in artifacts/model or {}, and {}",
            cache.display(),
            rules_out("--offline", NEAR_EXACT_COUNT)
        )) && stderr.trim_end().ends_with(STRAY),
        "{stderr}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    let record = sandbox.doctor(&["--offline"]);
    let lookup = &record["model_lookup"];
    assert_eq!(lookup["found"], "none");
    assert_eq!(lookup["passed_over"][0]["dir"], "artifacts/model");
    assert!(record["error"].as_str().unwrap().ends_with(STRAY), "{record}");
    assert_eq!(sandbox.doctor(&[])["model_lookup"]["download"]["automatic"], DOWNLOADER);
    // With the cache folder complete, the run reads it and names the folder
    // it passed over; a file there that does not load names the folder,
    // the file and the way out.
    sandbox.fill_cache(&cache, true);
    let record = sandbox.doctor(&["--offline"]);
    let lookup = &record["model_lookup"];
    assert_eq!(
        (&lookup["found"], &lookup["dir"]),
        (&Value::from("cache"), &serde_json::json!(cache))
    );
    assert_eq!(lookup["passed_over"][0]["dir"], "artifacts/model");
    let output = sandbox.focr(&["--offline", "doctor"]);
    let text = String::from_utf8_lossy(&output.stdout);
    for row in [
        format!(
            "model: {} (looked in artifacts/model, then {})\n",
            cache.display(),
            cache.display()
        ),
        format!("model: {STRAY}\n"),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    let stderr = failure(&sandbox.focr(&["--offline", "page.png"]));
    let packed = cache.join(NEAR_EXACT[0]);
    assert!(stderr.starts_with(&format!("warning: {STRAY}\n")), "{stderr}");
    assert!(
        stderr.contains(&format!(
            "error: loading the model from {}, focr's download folder: loading {}: ",
            cache.display(),
            packed.display()
        )) && stderr.contains(
            "; pass --model DIR to read another folder, or delete that file and fetch it again with: hf download "
        ) && stderr.trim_end().ends_with(&format!("--local-dir {}", cache.display())),
        "{stderr}"
    );
}

/// A cache folder whose files have their published sizes but do not load
/// keeps that error, names the file, and says to delete it.
#[test]
fn cache_files_that_do_not_load_are_named_with_the_way_out() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    sandbox.fill_cache(&cache, false);
    let start = format!(
        "the download folder {} holds the 4 near-exact files at their published sizes, but they do not load (read \
         {}: ",
        cache.display(),
        cache.join(NEAR_EXACT[0]).display()
    );
    let stderr = failure(&sandbox.focr(&["--offline", "page.png"]));
    assert!(stderr.starts_with(&format!("error: {start}")), "{stderr}");
    assert!(
        stderr.contains("); delete that file and fetch it again with: hf download "),
        "{stderr}"
    );
    let record = sandbox.doctor(&[]);
    let lookup = &record["model_lookup"];
    assert_eq!(lookup["found"], "none");
    assert_eq!(lookup["passed_over"][0]["dir"], serde_json::json!(cache));
    assert_eq!(lookup["download"], Value::Null);
    let error = record["error"].as_str().unwrap();
    // Where recognition downloads, deleting the file is the way out; where
    // it does not, the file is fetched by hand.
    assert!(error.starts_with(&start), "{error}");
    if DOWNLOADER {
        assert!(
            error.ends_with("); delete that file so that recognition downloads it again"),
            "{error}"
        );
    } else {
        assert!(
            error.contains("); delete that file and fetch it again with: hf download "),
            "{error}"
        );
    }
}

/// A cache folder that holds the published near-exact files, but a
/// damaged `tokenizer.json` of the published size: the run, which loads the
/// weights and then the tokenizer, and `doctor --load` fail naming the
/// folder, the file and the way out. The other files are links into
/// ./artifacts/packed, which must hold the published files.
#[test]
#[ignore = "needs the published near-exact files in artifacts/packed; loads the model"]
fn a_damaged_cached_tokenizer_names_the_way_out() {
    damaged_cached_file_names_the_way_out(NEAR_EXACT[2], |file| format!("{file} SHA-256 mismatch: expected "));
}

/// So does a damaged draft head, which the run loads after the weights and
/// `doctor` reads only with --load.
#[test]
#[ignore = "needs the published near-exact files in artifacts/packed; loads the model"]
fn a_damaged_cached_draft_head_names_the_way_out() {
    damaged_cached_file_names_the_way_out(NEAR_EXACT[1], |file| {
        format!("loading {file}: draft head header out of bounds")
    });
}

/// The cache folder of the published near-exact files, with `damaged` of
/// its published size but filled with `x`, fails a run and `doctor --load`
/// with the error `cause` gives for the file's path, naming the folder, the
/// file and the way out; `doctor` alone reads no tensor and reports the
/// cache folder.
fn damaged_cached_file_names_the_way_out(damaged: &str, cause: fn(&str) -> String) {
    let packed = Path::new(env!("CARGO_MANIFEST_DIR")).join("artifacts/packed");
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    fs::create_dir_all(&cache).unwrap();
    for (name, size) in NEAR_EXACT.into_iter().zip(NEAR_EXACT_SIZES) {
        let published = packed.join(name);
        assert_eq!(
            fs::metadata(&published).map(|meta| meta.len()).ok(),
            Some(size),
            "{}",
            published.display()
        );
        if name == damaged {
            fs::write(cache.join(name), vec![b'x'; size as usize]).unwrap();
        } else {
            std::os::unix::fs::symlink(&published, cache.join(name)).unwrap();
        }
    }
    let record = sandbox.doctor(&["--offline"]);
    assert_eq!(record["model_lookup"]["found"], "cache", "{record}");
    let cause = cause(&cache.join(damaged).display().to_string());
    for arguments in [&["--offline", "page.png"][..], &["--offline", "doctor", "--load"]] {
        let stderr = failure(&sandbox.focr(arguments));
        assert!(
            stderr.starts_with(&format!(
                "error: loading the model from {}, focr's download folder: {cause}",
                cache.display(),
            )) && stderr.contains(
                "; pass --model DIR to read another folder, or delete that file and fetch it again with: hf download "
            ),
            "{arguments:?}: {stderr}"
        );
        assert_eq!(stderr.lines().count(), 1, "{arguments:?}: {stderr}");
    }
}

/// A packed file without the tokenizer beside it cannot serve a run.
#[test]
fn a_packed_file_without_the_tokenizer_is_passed_over() {
    let sandbox = Sandbox::new();
    fs::create_dir_all(sandbox.path("work/artifacts/model")).unwrap();
    fabricate_packed(
        &sandbox.path("work/artifacts/model/falcon-ocr-v1.5-int8-gptq-g64.safetensors"),
        "w8-body-kv-q8",
    );
    let stderr = failure(&sandbox.focr(&["--offline", "--mode", "fast", "page.png"]));
    assert!(
        stderr.trim_end().ends_with(
            "; passed over artifacts/model: artifacts/model lacks tokenizer.json and tokenizer_config.json, which \
             recognition reads"
        ),
        "{stderr}"
    );
    let record = sandbox.doctor(&["--offline", "--mode", "fast"]);
    assert_eq!(record["model_lookup"]["passed_over"][0]["dir"], "artifacts/model");
    // inspect reads no tokenizer: the folder serves it, and its file that
    // does not load names the folder, the file and the way out.
    let stderr = failure(&sandbox.focr(&["--offline", "--mode", "fast", "inspect"]));
    assert!(
        stderr.starts_with(
            "error: loading the model from artifacts/model, the folder the automatic lookup chose: loading \
             artifacts/model/falcon-ocr-v1.5-int8-gptq-g64.safetensors: "
        ) && stderr.trim_end().ends_with("; pass --model DIR to read another folder"),
        "{stderr}"
    );
}

/// `--model-file`'s folder supplies the tokenizer, else the lookup's
/// folders do, and doctor reports the one used.
#[test]
fn a_model_file_reads_the_tokenizer_from_its_folder_or_the_lookup() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let folder = sandbox.path("files");
    fs::create_dir(&folder).unwrap();
    let file = folder.join("fast.safetensors");
    fabricate_packed(&file, "w8-body-kv-q8");
    let arguments = ["--model-file", file.to_str().unwrap()];
    let record = sandbox.doctor(&arguments);
    let lookup = &record["model_lookup"];
    assert_eq!((&lookup["found"], &lookup["dir"]), (&Value::from("none"), &Value::Null));
    assert_eq!(
        lookup["looked_in"],
        serde_json::json!([folder, "artifacts/model", cache])
    );
    // The file's plan stands; the missing tokenizer is the error beside it.
    assert_eq!(record["plan"]["mode"], "fast");
    assert_eq!(lookup["mode"], "fast");
    let error = record["error"].as_str().unwrap();
    assert!(
        error.starts_with("no folder holds the tokenizer files for the --model-file")
            && error.contains("pass --model DIR naming a folder that holds them"),
        "{error}"
    );
    fs::create_dir_all(&cache).unwrap();
    for name in &NEAR_EXACT[2..] {
        fs::write(cache.join(name), b"{}").unwrap();
    }
    let lookup = &sandbox.doctor(&arguments)["model_lookup"];
    assert_eq!(
        (&lookup["found"], &lookup["dir"]),
        (&Value::from("cache"), &serde_json::json!(cache))
    );
    // Only the tokenizer comes from the cache. A required head belongs
    // beside the named weights, even when the cache has a head of its own.
    let with_head = [&arguments[..], &["--drafter", "head"]].concat();
    fs::write(cache.join(NEAR_EXACT[1]), b"stub").unwrap();
    assert_eq!(
        sandbox.doctor(&with_head)["error"],
        no_head("head", &folder.join(NEAR_EXACT[1]))
    );
    fs::write(folder.join(NEAR_EXACT[1]), b"stub").unwrap();
    let record = sandbox.doctor(&with_head);
    assert_eq!(record["model_lookup"]["found"], "cache");
    assert_eq!(
        record["plan"]["draft_head"],
        serde_json::json!(folder.join(NEAR_EXACT[1]))
    );
    for name in &NEAR_EXACT[2..] {
        fs::write(folder.join(name), b"{}").unwrap();
    }
    let lookup = &sandbox.doctor(&arguments)["model_lookup"];
    assert_eq!(
        (&lookup["found"], &lookup["dir"]),
        (&Value::from("model_file"), &serde_json::json!(folder))
    );
}

/// The commands that never download do not blame --offline, `pack` asks
/// for the checkpoint, w4 is not pointed at it, and a `--model` that is a
/// file is called one.
#[test]
fn each_command_says_what_it_needs() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    // `inspect` reads only the weights and `trace` adds the tokenizer: each
    // names (and fetches) just what it reads, not the draft head.
    for (command, fetches, reads) in [
        ("inspect", "it", &NEAR_EXACT[..1]),
        // `trace` runs in exact mode.
        (
            "trace",
            "them",
            &["falcon-ocr-v1.5-fp32.safetensors", NEAR_EXACT[2], NEAR_EXACT[3]][..],
        ),
    ] {
        let mut arguments = vec!["--offline", command];
        if command == "trace" {
            arguments.extend(["--fixture", "f", "--output", "o"]);
        }
        let stderr = failure(&sandbox.focr(&arguments));
        assert!(
            stderr.contains(&format!(", and {command} does not download"))
                && stderr.contains(&format!("; fetch {fetches} with: {}", manual(reads)))
                && !stderr.contains("rules out")
                && !stderr.contains(NEAR_EXACT[1]),
            "{stderr}"
        );
    }
    // Where recognition downloads, the error says that it does so on first
    // use; in a build without the downloader it ends with the command.
    let stderr = failure(&sandbox.focr(&["inspect"]));
    assert!(
        stderr.trim_end().ends_with(&format!("--local-dir {}", cache.display())),
        "{stderr}"
    );
    assert_eq!(
        stderr.contains("(recognition, focr <image>, downloads the model files on first use); fetch "),
        DOWNLOADER,
        "{stderr}"
    );
    let packed = sandbox.path("packed");
    fs::create_dir(&packed).unwrap();
    fabricate_packed(&packed.join(NEAR_EXACT[0]), "w16-body-kv-q16");
    let stderr = failure(&sandbox.focr(&["--model", packed.to_str().unwrap(), "pack", "--output", "x"]));
    assert_eq!(
        stderr.trim_end(),
        format!(
            "error: pack reads the FP32 checkpoint (model.safetensors and config.json), which {} lacks: download it \
             with python scripts/fetch_reference.py --output {}",
            packed.display(),
            packed.display()
        )
    );
    let stderr = failure(&sandbox.focr(&["--model", packed.to_str().unwrap(), "--mode", "w4", "page.png"]));
    assert!(
        stderr.contains("no w4 model in") && !stderr.contains("fetch_reference"),
        "{stderr}"
    );
    let page = sandbox.path("work/page.png");
    let stderr = failure(&sandbox.focr(&["--model", page.to_str().unwrap(), "page.png"]));
    assert_eq!(
        stderr.trim_end(),
        format!(
            "error: {} (--model) is not a folder: name the folder that holds the model files",
            page.display()
        )
    );
    assert!(!cache.exists());
}

/// A load from `--model DIR` names the file it could not read.
#[test]
fn an_explicit_folder_names_the_file_that_does_not_load() {
    let sandbox = Sandbox::new();
    let folder = sandbox.path("junk");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("model.safetensors"), b"junk").unwrap();
    let stderr = failure(&sandbox.focr(&["--model", folder.to_str().unwrap(), "inspect"]));
    assert!(
        stderr.contains(&format!(
            "{} holds model.safetensors but not its config.json",
            folder.display()
        )),
        "{stderr}"
    );
    fs::write(folder.join("config.json"), b"{}").unwrap();
    let stderr = failure(&sandbox.focr(&["--model", folder.to_str().unwrap(), "inspect"]));
    assert!(
        stderr.contains(&format!("{} SHA-256 mismatch", folder.join("config.json").display())),
        "{stderr}"
    );
}

/// The `hf download` command quotes a folder so that nothing in it expands
/// in a POSIX shell.
#[cfg(target_os = "linux")]
#[test]
fn the_manual_command_quotes_the_cache_folder_for_the_shell() {
    let sandbox = Sandbox::with_cache_home(Path::new("a b$HOME`id`'q"));
    let cache = sandbox.cache();
    let stderr = failure(&sandbox.focr(&["--offline", "page.png"]));
    let quoted = format!("'{}'", cache.display().to_string().replace('\'', r"'\''"));
    assert!(quoted.contains(r"`id`'\''q/"), "{quoted}");
    assert!(
        stderr.trim_end().ends_with(&format!("--local-dir {quoted}")),
        "{stderr}"
    );
}

/// A cache folder whose path is not UTF-8 appears in doctor's record
/// lossily instead of failing it.
#[cfg(target_os = "linux")]
#[test]
fn doctor_writes_a_cache_path_that_is_not_utf8_lossily() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
    let sandbox = Sandbox::with_cache_home(Path::new(OsStr::from_bytes(b"bad\xff")));
    let record = sandbox.doctor(&["--offline"]);
    let dir = record["model_lookup"]["cache"]["dir"].as_str().unwrap();
    assert!(dir.ends_with("bad\u{fffd}/falcon-ocr/8a9f909dd6f7"), "{dir}");
}

/// `--w4-artifact` without `--mode` selects w4, so the lookup counts the w4
/// files, as the plan says: the record's mode and file list are those of an
/// explicit `--mode w4`, not near-exact's.
#[test]
fn an_overlay_alone_selects_the_w4_files_as_the_mode_does() {
    let sandbox = Sandbox::new();
    let work = sandbox.path("work");
    fs::write(work.join("model.safetensors"), b"stub").unwrap();
    fs::write(work.join("config.json"), include_str!("fixtures/model-config.json")).unwrap();
    packed_fixture::fabricate_tokenizer(&work);
    let data = [0u8; 384];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![384], &data).unwrap();
    let metadata = std::collections::HashMap::from([
        ("format".to_owned(), "falcon-ocr-w4g32-asym-v1".to_owned()),
        ("group_size".to_owned(), "32".to_owned()),
        ("kv_q8_layers".to_owned(), "0,21".to_owned()),
    ]);
    safetensors::serialize_to_file(
        vec![("layers.0.attention.wo.qweight", view)],
        Some(metadata),
        &work.join("qat.safetensors"),
    )
    .unwrap();
    let base = ["--offline", "--model", ".", "--w4-artifact", "qat.safetensors"];
    let implicit = sandbox.doctor(&base);
    let explicit = sandbox.doctor(&[&base[..], &["--mode", "w4"]].concat());
    for record in [&implicit, &explicit] {
        assert_eq!(record["plan"]["mode"], "w4", "{record}");
        assert_eq!(record["model_lookup"]["mode"], "w4", "{record}");
    }
    assert_eq!(implicit["model_lookup"]["cache"], explicit["model_lookup"]["cache"]);
    let names: Vec<_> = implicit["model_lookup"]["cache"]["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|file| file["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"falcon-ocr-v1.5-int4-qat-g32.safetensors"), "{names:?}");
    assert!(!names.contains(&NEAR_EXACT[0]), "{names:?}");
}

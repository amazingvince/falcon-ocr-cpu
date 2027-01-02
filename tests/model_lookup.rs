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
use lookup_sandbox::cli_run::failure;
use lookup_sandbox::{NEAR_EXACT, NEAR_EXACT_SIZES, Sandbox, UNIFIED, no_head};
#[path = "support/downloader.rs"]
mod downloader;
use downloader::{DOWNLOADER, rules_out};

/// The unified files a lookup counts, as it says it will not download them.
const UNIFIED_COUNT: &str = "3 files (307 MB)";
/// The near-exact files a lookup counts, as it says it will not download them.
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
        let stderr = failure(&sandbox.focr(arguments), 1, None);
        assert!(
            stderr.contains(&format!(
                "error: no unified model in artifacts/model or {}, and {}; fetch them with: {}",
                cache.display(),
                rules_out("--offline", UNIFIED_COUNT),
                manual(&UNIFIED)
            )),
            "{stderr}"
        );
        assert!(
            stderr.trim_end().ends_with(&format!("--local-dir {}", cache.display())),
            "{stderr}"
        );
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
    // Each mode asks only for its own weights, draft head and tokenizer.
    for (mode, weights, head) in [
        (
            "fast",
            "falcon-ocr-v1.5-int8-gptq-g64.safetensors",
            "falcon-ocr-v1.5-draft-head.safetensors",
        ),
        (
            "w4",
            "falcon-ocr-v1.5-int4-qat-g32.safetensors",
            "falcon-ocr-v1.5-draft-head-w4.safetensors",
        ),
    ] {
        let stderr = failure(&sandbox.focr(&["--offline", "--mode", mode, "page.png"]), 1, None);
        assert!(
            stderr.contains(&manual(&[weights, head, "tokenizer.json", "tokenizer_config.json"])),
            "{stderr}"
        );
        assert!(!stderr.contains(NEAR_EXACT[0]), "{stderr}");
    }
    assert!(!cache.exists(), "--offline created {}", cache.display());
}

#[test]
fn an_explicit_model_folder_fails_with_the_manual_command_and_never_downloads() {
    let sandbox = Sandbox::new();
    let empty = sandbox.path("empty");
    fs::create_dir(&empty).unwrap();
    let cache = sandbox.cache();
    let stderr = failure(
        &sandbox.focr(&["--model", empty.to_str().unwrap(), "page.png"]),
        1,
        None,
    );
    assert!(
        stderr.contains(&format!(
            "error: no unified model in {}: pass --model-file, or download the packed files: {}",
            empty.display(),
            manual(&UNIFIED)
        )),
        "{stderr}"
    );
    assert!(!stderr.contains("fetch_reference"), "{stderr}");
    // Explicit near-exact advises the FP32 checkpoint fallback too.
    let ne_stderr = failure(
        &sandbox.focr(&["--mode", "near-exact", "--model", empty.to_str().unwrap(), "page.png"]),
        1,
        None,
    );
    assert!(
        ne_stderr.contains(&format!(
            "--local-dir {}; or download the FP32 checkpoint: python scripts/fetch_reference.py --output {}",
            empty.display(),
            empty.display()
        )),
        "{ne_stderr}"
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
        let stderr = failure(
            &sandbox.focr(&[&["--model", empty], flags, &["page.png"]].concat()),
            1,
            None,
        );
        assert!(
            stderr.contains("download the packed files: hf download"),
            "{flags:?}: {stderr}"
        );
        stderr.contains("python scripts/fetch_reference.py")
    };
    assert!(!advised(&[]));
    assert!(advised(&["--mode", "near-exact"]));
    assert!(advised(&["--mode", "exact"]));
    assert!(advised(&["--mode", "fast", "--allow-rtn"]));
    assert!(advised(&["--mode", "near-exact", "--drafter", "ngram"]));
    assert!(!advised(&["--mode", "fast"]));
    assert!(!advised(&["--mode", "w4"]));
    for drafter in ["head", "both"] {
        assert!(!advised(&["--mode", "near-exact", "--drafter", drafter]), "{drafter}");
        assert!(!advised(&["--mode", "exact", "--drafter", drafter]), "{drafter}");
    }
    // A head named by file is not required beside the weights.
    let head = sandbox.path("work/head.safetensors");
    packed_fixture::fabricate_draft_head_with(&head, packed_fixture::DRAFT_HEAD_HEADER);
    assert!(advised(&[
        "--mode",
        "near-exact",
        "--drafter",
        "head",
        "--draft-head",
        head.to_str().unwrap()
    ]));
}

/// Invalid options and images fail before a first-use download can take
/// the cache lock. A valid stdin image reaches lookup normally.
#[test]
fn nothing_is_downloaded_for_a_run_that_fails_its_checks() {
    let sandbox = Sandbox::new();
    let cache = sandbox.cache();
    let png = fs::read(sandbox.path("work/page.png")).unwrap();
    fs::write(sandbox.path("work/cut.png"), &png[..40]).unwrap();
    for (output, exit, expected) in [
        (sandbox.focr(&["absent.png"]), 1, "absent.png"),
        (sandbox.focr(&["cut.png"]), 1, "error:"),
        (sandbox.piped(&[], &png[..40]), 1, "decoding the image on stdin"),
        (
            sandbox.focr(&["page.png", "--min-dimension", "200", "--max-dimension", "128"]),
            2,
            "--min-dimension",
        ),
        (
            sandbox.focr(&["page.png", "--output-dir", "pages"]),
            2,
            "unexpected argument '--output-dir'",
        ),
        (sandbox.focr(&["page.png", "page.png"]), 2, "unexpected argument"),
    ] {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(exit), "{stderr}");
        assert!(output.stdout.is_empty());
        assert!(stderr.contains(expected), "{expected:?} not in {stderr}");
        assert!(!stderr.contains("downloading"), "{stderr}");
        assert!(!cache.exists(), "a refused run created {}", cache.display());
    }
    let stderr = failure(&sandbox.piped(&["--offline"], &png), 1, None);
    assert!(stderr.contains(&rules_out("--offline", UNIFIED_COUNT)), "{stderr}");
    let stderr = failure(&sandbox.focr(&["--offline", "page.png", "--drafter", "head"]), 1, None);
    assert!(stderr.contains(&rules_out("--offline", UNIFIED_COUNT)), "{stderr}");
    assert!(!cache.exists());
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
    assert_eq!(files, UNIFIED.map(|name| (name, false)));
    let download = &lookup["download"];
    assert_eq!(download["automatic"], false);
    assert_eq!(
        download["from"],
        "https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu"
    );
    assert_eq!(download["into"], serde_json::json!(cache));
    assert_eq!(download["bytes"], 306_832_131);
    assert!(
        record["error"]
            .as_str()
            .unwrap()
            .contains(&rules_out("--offline", UNIFIED_COUNT)),
        "{record}"
    );
    // Without --offline, recognition would download them, in a build that
    // can.
    let record = sandbox.doctor(&[]);
    assert_eq!(record["model_lookup"]["download"]["automatic"], DOWNLOADER);
    let error = record["error"].as_str().unwrap();
    let reason = if DOWNLOADER {
        format!(
            ": recognition (focr <image>) downloads 3 files (307 MB) from \
             https://huggingface.co/BEE-spoke-data/falcon-ocr-v1.5-cpu into {} on first use; or fetch them",
            cache.display()
        )
    } else {
        format!(", and {}; fetch them", downloader::NO_DOWNLOADER)
    };
    assert!(
        error.starts_with(&format!(
            "no unified model in artifacts/model or {}{reason} with: {}",
            cache.display(),
            manual(&UNIFIED)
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
        format!("cache: {} (0 of the 3 unified files)", cache.display()),
        format!("cache: {:41} (missing, 302 MB)", UNIFIED[0]),
        "plan: none (no unified model in artifacts/model or".to_owned(),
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
    let stderr = failure(
        &sandbox.focr(&["--offline", "--mode", "near-exact", "page.png"]),
        1,
        None,
    );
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
    let stderr = failure(
        &sandbox.focr(&["--offline", "--mode", "near-exact", "page.png"]),
        1,
        None,
    );
    assert!(
        stderr.contains(&format!(
            "error: no near-exact model in artifacts/model or {}, and {}",
            cache.display(),
            rules_out("--offline", NEAR_EXACT_COUNT)
        )) && stderr.trim_end().ends_with(STRAY),
        "{stderr}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    let record = sandbox.doctor(&["--offline", "--mode", "near-exact"]);
    let lookup = &record["model_lookup"];
    assert_eq!(lookup["found"], "none");
    assert_eq!(lookup["passed_over"][0]["dir"], "artifacts/model");
    assert!(record["error"].as_str().unwrap().ends_with(STRAY), "{record}");
    assert_eq!(
        sandbox.doctor(&["--mode", "near-exact"])["model_lookup"]["download"]["automatic"],
        DOWNLOADER
    );
    // With the cache folder complete, the run reads it and names the folder
    // it passed over; a file there that does not load names the folder,
    // the file and the way out.
    sandbox.fill_cache(&cache, true);
    let record = sandbox.doctor(&["--offline", "--mode", "near-exact"]);
    let lookup = &record["model_lookup"];
    assert_eq!(
        (&lookup["found"], &lookup["dir"]),
        (&Value::from("cache"), &serde_json::json!(cache))
    );
    assert_eq!(lookup["passed_over"][0]["dir"], "artifacts/model");
    let output = sandbox.focr(&["--offline", "--mode", "near-exact", "doctor"]);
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
    let stderr = failure(
        &sandbox.focr(&["--offline", "--mode", "near-exact", "page.png"]),
        1,
        None,
    );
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
    let stderr = failure(
        &sandbox.focr(&["--offline", "--mode", "near-exact", "page.png"]),
        1,
        None,
    );
    assert!(stderr.starts_with(&format!("error: {start}")), "{stderr}");
    assert!(
        stderr.contains("); delete that file and fetch it again with: hf download "),
        "{stderr}"
    );
    let record = sandbox.doctor(&["--mode", "near-exact"]);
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
        let stderr = failure(&sandbox.focr(arguments), 1, None);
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
    let stderr = failure(&sandbox.focr(&["--offline", "--mode", "fast", "page.png"]), 1, None);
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
    let stderr = failure(&sandbox.focr(&["--offline", "--mode", "fast", "inspect"]), 1, None);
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
    fs::create_dir_all(sandbox.path("work/artifacts/model")).unwrap();
    let arguments = ["--model-file", file.to_str().unwrap()];
    let record = sandbox.doctor(&arguments);
    let lookup = &record["model_lookup"];
    assert_eq!((&lookup["found"], &lookup["dir"]), (&Value::from("none"), &Value::Null));
    assert_eq!(
        lookup["looked_in"],
        serde_json::json!([folder, "artifacts/model", cache])
    );
    assert_eq!(lookup["passed_over"], serde_json::json!([]));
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
    // An unreadable header cannot be repaired by searching more folders.
    fs::write(&file, b"stub").unwrap();
    let record = sandbox.doctor(&arguments);
    assert!(
        record["error"].as_str().unwrap().contains("fast.safetensors"),
        "{record}"
    );
    assert_eq!(record["model_lookup"]["looked_in"], serde_json::json!([]));
    assert_eq!(
        record["files"]["tokenizer"]["path"],
        serde_json::json!(folder.join("tokenizer.json"))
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
        ("inspect", "it", &UNIFIED[..1]),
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
        let stderr = failure(&sandbox.focr(&arguments), 1, None);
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
    let stderr = failure(&sandbox.focr(&["inspect"]), 1, None);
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
    let stderr = failure(
        &sandbox.focr(&["--model", packed.to_str().unwrap(), "pack", "--output", "x"]),
        1,
        None,
    );
    assert_eq!(
        stderr.trim_end(),
        format!(
            "error: pack reads the FP32 checkpoint (model.safetensors and config.json), which {} lacks: download it \
             with python scripts/fetch_reference.py --output {}",
            packed.display(),
            packed.display()
        )
    );
    let stderr = failure(
        &sandbox.focr(&["--model", packed.to_str().unwrap(), "--mode", "w4", "page.png"]),
        1,
        None,
    );
    assert!(
        stderr.contains("no w4 model in") && !stderr.contains("fetch_reference"),
        "{stderr}"
    );
    let page = sandbox.path("work/page.png");
    let stderr = failure(&sandbox.focr(&["--model", page.to_str().unwrap(), "page.png"]), 1, None);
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
    let stderr = failure(
        &sandbox.focr(&["--mode", "near-exact", "--model", folder.to_str().unwrap(), "inspect"]),
        1,
        None,
    );
    assert!(
        stderr.contains(&format!(
            "{} holds model.safetensors but not its config.json",
            folder.display()
        )),
        "{stderr}"
    );
    fs::write(folder.join("config.json"), b"{}").unwrap();
    let stderr = failure(
        &sandbox.focr(&["--mode", "near-exact", "--model", folder.to_str().unwrap(), "inspect"]),
        1,
        None,
    );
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
    let stderr = failure(&sandbox.focr(&["--offline", "page.png"]), 1, None);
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
    assert!(dir.ends_with("bad\u{fffd}/falcon-ocr/ac2a99c68859"), "{dir}");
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

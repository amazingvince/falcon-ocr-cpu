//! Checks that the flags alone decide fail before the model is looked up,
//! so a first run that cannot start downloads nothing and takes no lock.
//!
//! Each run is in the sandbox of `tests/model_lookup.rs` (no weights, an
//! empty working directory and cache folder, a proxy that refuses every
//! connection), so a run that gets as far as the lookup fails with the
//! missing-model error and a run that is refused first fails with its own.
use std::{fs, process::Output};

// The sandbox's helper reads these through `super`.
use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};

#[path = "support/lookup_sandbox.rs"]
mod lookup_sandbox;
#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use lookup_sandbox::{Sandbox, failure};

/// The start of the error of a run that reached the lookup, which finds
/// no model.
const NO_MODEL: &str = "no near-exact model in";

/// `focr --offline <flags> page.png`, from the sandbox's working directory.
fn recognize(sandbox: &Sandbox, flags: &[&str]) -> Output {
    sandbox.focr(&[&["--offline"], flags, &["page.png"]].concat())
}

/// The stderr of a run that was refused before the lookup, with `exit` as
/// its exit code (2 for a usage error), naming each of `names`, after
/// checking that the sandbox's cache folder is still empty (the download
/// lock is not taken).
fn refused(sandbox: &Sandbox, output: &Output, exit: i32, names: &[&str]) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(exit), "{stderr}");
    assert!(output.stdout.is_empty(), "{}", String::from_utf8_lossy(&output.stdout));
    assert!(!stderr.contains(NO_MODEL), "{stderr}");
    for name in names {
        assert!(stderr.contains(name), "{name:?} not in {stderr}");
    }
    assert_eq!(fs::read_dir(sandbox.path("xdg-cache")).unwrap().count(), 0, "{stderr}");
    stderr
}

/// The error of a run that reached the lookup.
fn reached_lookup(output: &Output) {
    let stderr = failure(output);
    assert!(stderr.contains(NO_MODEL), "{stderr}");
}

/// A fixed decode team larger than the pool is a usage error naming both
/// flags, also for the default pool (every logical CPU); `auto`, `pool` and
/// a team within the pool reach the lookup.
#[test]
fn a_decode_team_larger_than_the_pool_is_refused_before_the_lookup() {
    let sandbox = Sandbox::new();
    for flags in [
        &["--threads", "1", "--decode-threads", "2"][..],
        &["--threads", "3", "--decode-threads", "4"],
        &["--decode-threads", "100000"],
        &["--threads", "0", "--decode-threads", "100000"],
    ] {
        let output = recognize(&sandbox, flags);
        refused(&sandbox, &output, 2, &["--decode-threads", "--threads"]);
    }
    for flags in [
        &["--decode-threads", "auto"][..],
        &["--decode-threads", "pool"],
        &["--threads", "1", "--decode-threads", "1"],
        &["--threads", "3", "--decode-threads", "3"],
        &["--decode-threads", "1"],
    ] {
        reached_lookup(&recognize(&sandbox, flags));
    }
}

/// The pool without `--threads` is the one the runner builds, which
/// `RAYON_NUM_THREADS` sizes: a decode team or a prefill count above it is
/// refused before the lookup and before the journal is created, and one
/// within it, or any with an explicit `--threads`, is not.
#[test]
fn the_default_pool_is_the_one_rayon_is_told_to_build() {
    let sandbox = Sandbox::new();
    let journal = sandbox.path("work/book.jsonl");
    let with = |threads: &str, flags: &[&str]| {
        sandbox.focr_with(
            &[("RAYON_NUM_THREADS", threads)],
            &[&["--offline"], flags, &["page.png"]].concat(),
        )
    };
    for (threads, flags, flag) in [
        ("1", &["--decode-threads", "2"][..], "--decode-threads"),
        ("1", &["--pipeline", "--prefill-threads", "2"], "--prefill-threads"),
        (
            "1",
            &["--pipeline", "--prefill-threads", "2", "--records", "book.jsonl"],
            "--prefill-threads",
        ),
        ("2", &["--decode-threads", "3"], "--decode-threads"),
        (
            "2",
            &["--pipeline", "--prefill-threads", "3", "--records", "book.jsonl"],
            "--prefill-threads",
        ),
        ("1", &["--threads", "0", "--decode-threads", "2"], "--decode-threads"),
    ] {
        let output = with(threads, flags);
        refused(&sandbox, &output, 2, &[flag]);
        assert!(!journal.exists(), "{flags:?} created the journal");
    }
    for (threads, flags) in [
        ("1", &["--decode-threads", "1"][..]),
        ("1", &["--decode-threads", "pool"]),
        ("2", &["--decode-threads", "2"]),
        (
            "2",
            &["--pipeline", "--prefill-threads", "2", "--records", "book.jsonl"],
        ),
        // An explicit --threads beats the environment, in both directions.
        ("1", &["--threads", "2", "--decode-threads", "2"]),
        ("1", &["--threads", "2", "--pipeline", "--prefill-threads", "2"]),
        ("2", &["--threads", "1", "--decode-threads", "1"]),
        // A zero or unreadable variable is no count: the logical CPUs are.
        ("0", &["--decode-threads", "2"]),
        ("many", &["--decode-threads", "2"]),
    ] {
        // The test host has at least two logical CPUs for the last two.
        reached_lookup(&with(threads, flags));
    }
    let output = with("2", &["--threads", "1", "--decode-threads", "2"]);
    refused(&sandbox, &output, 2, &["--decode-threads", "--threads"]);
}

/// A draft head that the run drafts from must be a file, and a message
/// names it; `--drafter ngram` leaves it unread, and the published head
/// that no flag names is looked for with the model.
#[test]
fn a_named_draft_head_that_is_not_a_file_is_refused_before_the_lookup() {
    let sandbox = Sandbox::new();
    let missing = "missing-head.safetensors";
    let folder = sandbox.path("work");
    let folder = folder.to_str().unwrap();
    for flags in [
        &["--drafter", "head", "--draft-head", missing][..],
        &["--drafter", "both", "--draft-head", missing],
        &["--draft-head", missing],
        &["--drafter", "head", "--draft-head", folder],
        &["--draft-head", folder],
    ] {
        let named = flags.last().unwrap();
        let output = recognize(&sandbox, flags);
        refused(&sandbox, &output, 1, &["--draft-head", named]);
    }
    reached_lookup(&recognize(&sandbox, &["--drafter", "ngram", "--draft-head", missing]));
    reached_lookup(&recognize(&sandbox, &["--drafter", "ngram", "--draft-head", folder]));
    reached_lookup(&recognize(&sandbox, &[]));
    // A head that is there, with a header the loader reads, is not refused
    // here.
    let head = sandbox.path("work/head.safetensors");
    packed_fixture::fabricate_draft_head(&head);
    reached_lookup(&recognize(&sandbox, &["--draft-head", head.to_str().unwrap()]));
}

/// A named head that cannot be a draft head (an empty or short file, a
/// header that is not JSON, another format) is refused from the loader's own
/// checks before the lookup, so nothing downloads for it; the control is a
/// head with a header the loader reads, which reaches the lookup.
#[test]
fn a_named_draft_head_the_loader_cannot_read_is_refused_before_the_lookup() {
    let sandbox = Sandbox::new();
    let head = sandbox.path("work/head.safetensors");
    let named = head.to_str().unwrap();
    let wrong_format = r#"{"__metadata__":{"format":"falcon-ocr-kernel-v1"}}"#;
    for (bytes, reason) in [
        (&b""[..], "short draft head file"),
        (&b"head"[..], "short draft head file"),
        (&[255; 8][..], "draft head header"),
        (&[2, 0, 0, 0, 0, 0, 0, 0, b'{', b'x'][..], "at line 1 column"),
    ] {
        fs::write(&head, bytes).unwrap();
        let output = recognize(&sandbox, &["--draft-head", named]);
        refused(
            &sandbox,
            &output,
            1,
            &["--draft-head", named, "is not a draft head", reason],
        );
    }
    packed_fixture::fabricate_draft_head_with(&head, wrong_format);
    let output = recognize(&sandbox, &["--draft-head", named]);
    refused(
        &sandbox,
        &output,
        1,
        &["is not a draft head", "unsupported draft head format"],
    );
    // `doctor` reports it as the reason there is no plan, without a load.
    let doctor = sandbox.focr(&["--offline", "--draft-head", named, "doctor", "--load"]);
    assert_eq!(
        doctor.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&doctor.stderr)
    );
    let report = String::from_utf8(doctor.stdout).unwrap();
    assert!(report.contains("plan: none (--draft-head "), "{report}");
    assert!(
        report.contains("is not a draft head: unsupported draft head format"),
        "{report}"
    );
    // The control.
    packed_fixture::fabricate_draft_head(&head);
    reached_lookup(&recognize(&sandbox, &["--draft-head", named]));
}

/// `trace` loads the head it is given on the same path, so it is refused
/// in the same way.
#[test]
fn trace_refuses_a_draft_head_that_is_not_a_file_before_the_lookup() {
    let sandbox = Sandbox::new();
    let output = sandbox.focr(&[
        "--offline",
        "--drafter",
        "head",
        "--draft-head",
        "missing-head.safetensors",
        "trace",
        "--fixture",
        "fixture.json",
        "--output",
        "trace.safetensors",
    ]);
    refused(&sandbox, &output, 1, &["--draft-head", "missing-head.safetensors"]);
}

/// A cache or weight layout that quantized weights cannot take, and
/// `--tune kv-layers` on a cache with no layers to seal, are refused before
/// the lookup when the flags name the mode, with the runner's messages. The
/// layouts are asked before what the host can run, so each message is the
/// same on every target.
#[test]
fn layouts_the_mode_cannot_take_are_refused_before_the_lookup() {
    let sandbox = Sandbox::new();
    let cache = "quantized profiles require compact source caches";
    let packed = "quantized profiles do not combine with phase-packed FP32 copies";
    let kv_layers = "kv-layers needs a Q16 or Q4Rot cache";
    for (flags, message) in [
        (&["--cache-layout", "expanded"][..], cache),
        (&["--mode", "near-exact", "--cache-layout", "expanded"], cache),
        (&["--mode", "fast", "--cache-layout", "expanded"], cache),
        (&["--mode", "w4", "--cache-layout", "expanded"], cache),
        (&["--weight-layout", "phase-packed"], packed),
        (&["--mode", "fast", "--weight-layout", "phase-packed"], packed),
        (&["--mode", "fast", "--tune", "kv-layers=0"], kv_layers),
        (&["--mode", "exact", "--tune", "kv-layers=0"], kv_layers),
        (
            &["--mode", "near-exact", "--kv-cache", "q8", "--tune", "kv-layers=0"],
            kv_layers,
        ),
    ] {
        let output = recognize(&sandbox, flags);
        refused(&sandbox, &output, 1, &[message]);
    }
    // The exact mode's reference profile takes both layouts, and the
    // near-exact and w4 caches take `kv-layers`.
    for flags in [
        &["--mode", "exact", "--cache-layout", "expanded"][..],
        &["--mode", "near-exact", "--tune", "kv-layers=0"],
        &["--mode", "w4", "--tune", "kv-layers=0"],
        &["--mode", "fast", "--kv-cache", "q16", "--tune", "kv-layers=0"],
    ] {
        let stderr = failure(&recognize(&sandbox, flags));
        assert!(stderr.contains("model in"), "{flags:?}: {stderr}");
    }
    // Packed weights need AVX2, which the runner's own check asks of the
    // host after the layouts, so this holds on x86-64 only.
    #[cfg(target_arch = "x86_64")]
    {
        let flags = &["--mode", "exact", "--weight-layout", "phase-packed"];
        let stderr = failure(&recognize(&sandbox, flags));
        assert!(stderr.contains("model in"), "{flags:?}: {stderr}");
    }
    // With a --model-file the file's recorded profile decides the mode, so
    // only the runner can say; the lookup finds the file missing first.
    let file = sandbox.path("work/none.safetensors");
    let stderr = failure(&recognize(
        &sandbox,
        &["--model-file", file.to_str().unwrap(), "--cache-layout", "expanded"],
    ));
    assert!(!stderr.contains(cache), "{stderr}");
    assert!(stderr.contains("none.safetensors"), "{stderr}");
}

/// A SOCKS proxy stops a run that would download, before the download is
/// announced and before the cache folder is touched, and the refusal ends
/// with the `hf download` command for the files the run needs, as every
/// other message that says the files cannot be downloaded does.
#[cfg(feature = "download")]
#[test]
fn a_socks_proxy_is_refused_with_the_command_to_fetch_the_files() {
    let sandbox = Sandbox::new();
    let output = sandbox.focr_with(&[("ALL_PROXY", "socks5h://127.0.0.1:9")], &["page.png"]);
    let stderr = failure(&output);
    assert!(stderr.contains("ALL_PROXY names a socks5h proxy"), "{stderr}");
    assert!(
        stderr.contains("; to fetch the files yourself, run: hf download "),
        "{stderr}"
    );
    assert!(stderr.contains("falcon-ocr-v1.5-int16-g64.safetensors"), "{stderr}");
    assert!(stderr.contains("--local-dir"), "{stderr}");
    assert!(!stderr.contains("focr doctor"), "{stderr}");
    assert!(!stderr.contains("downloading"), "{stderr}");
    assert_eq!(fs::read_dir(sandbox.path("xdg-cache")).unwrap().count(), 0, "{stderr}");
}

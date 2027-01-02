//! What the per-user cache folder must hold to serve a command: the files
//! that command reads and no more. Recognition reads every published file of
//! its mode; `inspect` reads the weights alone, and `trace` (which runs in
//! exact mode) the weights, tokenizer and any required draft head. The
//! refusal names only those files, so that the fetch command it gives is
//! one that makes the command work. Each run is in the sandbox of
//! `tests/model_lookup.rs`: a cache folder of stand-in files at the
//! published sizes, and no network.
//!
//! Unix only: the cache folder is redirected through `XDG_CACHE_HOME`.
#![cfg(unix)]

use std::{fs, path::Path};

use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};

#[path = "support/lookup_sandbox.rs"]
mod lookup_sandbox;
use lookup_sandbox::cli_run::failure;
#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use lookup_sandbox::{NEAR_EXACT, NEAR_EXACT_SIZES, Sandbox};
#[path = "support/downloader.rs"]
mod downloader;

/// Whether `stderr` is the refusal of a lookup that no folder serves: it
/// says why nothing is downloaded, which a build without the downloader
/// says in its own words.
fn no_model(stderr: &str) -> bool {
    stderr.contains(" model in ")
        && (stderr.contains("does not download")
            || stderr.contains("rules out downloading")
            || stderr.contains(downloader::NO_DOWNLOADER))
}

/// The published packed file of exact mode and its size.
const EXACT: (&str, u64) = ("falcon-ocr-v1.5-fp32.safetensors", 1_133_267_848);

/// A stand-in file at `path` of `size` bytes (a sparse file of zeros).
fn stand_in(path: &Path, size: u64) {
    fs::File::create(path).unwrap().set_len(size).unwrap();
}

/// The files of the published list `names` that `cache` holds, as stand-ins.
fn fill(cache: &Path, files: &[(&str, u64)]) {
    fs::create_dir_all(cache).unwrap();
    for (name, size) in files {
        stand_in(&cache.join(name), *size);
    }
}

/// The stderr of `command` in the sandbox's cache folder: `inspect`
/// (near-exact), or `trace` (exact), which fail at the stand-ins at the
/// latest.
fn run(sandbox: &Sandbox, command: &str) -> String {
    let mut arguments = vec!["--offline"];
    if command == "inspect" {
        arguments.extend(["--mode", "near-exact"]);
    }
    arguments.push(command);
    if command == "trace" {
        arguments.extend(["--fixture", "fixture.json", "--output", "t.safetensors"]);
    }
    failure(&sandbox.focr(&arguments), 1, None)
}

/// A cache folder without the draft head serves `inspect` and `trace`, which
/// by default need none, and not recognition, which does; `inspect` needs no
/// tokenizer either; without the files a command reads it is refused, and
/// its refusal names those files and fetches no others. The folder named by
/// `--model` serves the same command with the same files.
#[test]
fn the_cache_serves_a_command_the_files_it_reads() {
    let sandbox = Sandbox::new();
    fs::write(sandbox.path("work/fixture.json"), b"{}").unwrap();
    let cache = sandbox.cache();
    let near_exact: Vec<(&str, u64)> = NEAR_EXACT.into_iter().zip(NEAR_EXACT_SIZES).collect();
    // The control: with the head and the tokenizer, recognition is served too.
    fill(&cache, &near_exact);
    let stderr = failure(
        &sandbox.focr(&["--offline", "--mode", "near-exact", "page.png"]),
        1,
        None,
    );
    assert!(!no_model(&stderr), "{stderr}");
    // `inspect`: the weights alone.
    fs::remove_file(cache.join(NEAR_EXACT[1])).unwrap();
    let stderr = failure(
        &sandbox.focr(&["--offline", "--mode", "near-exact", "page.png"]),
        1,
        None,
    );
    assert!(no_model(&stderr) && stderr.contains(NEAR_EXACT[1]), "{stderr}");
    assert!(!no_model(&run(&sandbox, "inspect")));
    let named = failure(
        &sandbox.focr(&["--mode", "near-exact", "--model", cache.to_str().unwrap(), "inspect"]),
        1,
        None,
    );
    assert!(!no_model(&named), "{named}");
    for tokenizer in &NEAR_EXACT[2..] {
        fs::remove_file(cache.join(tokenizer)).unwrap();
    }
    assert!(!no_model(&run(&sandbox, "inspect")));
    fs::remove_file(cache.join(NEAR_EXACT[0])).unwrap();
    let stderr = run(&sandbox, "inspect");
    assert!(no_model(&stderr) && stderr.contains(NEAR_EXACT[0]), "{stderr}");
    for unread in &NEAR_EXACT[1..] {
        assert!(!stderr.contains(unread), "{unread} in {stderr}");
    }
    // `trace` (exact mode): the weights and the tokenizer.
    fs::remove_dir_all(&cache).unwrap();
    fill(
        &cache,
        &[
            EXACT,
            (NEAR_EXACT[2], NEAR_EXACT_SIZES[2]),
            (NEAR_EXACT[3], NEAR_EXACT_SIZES[3]),
        ],
    );
    assert!(!no_model(&run(&sandbox, "trace")));
    // With a head drafter the cache is short of just the head. A readable
    // weights header lets the check reach the requested drafter.
    let exact = cache.join(EXACT.0);
    packed_fixture::fabricate_packed(&exact, "reference");
    fs::File::options()
        .write(true)
        .open(exact)
        .unwrap()
        .set_len(EXACT.1)
        .unwrap();
    for drafter in ["head", "both"] {
        let stderr = failure(
            &sandbox.focr(&[
                "--offline",
                "--drafter",
                drafter,
                "trace",
                "--fixture",
                "fixture.json",
                "--output",
                "t.safetensors",
            ]),
            1,
            None,
        );
        assert!(stderr.contains("lacks 1 of the 4 exact files"), "{stderr}");
        assert!(stderr.contains(NEAR_EXACT[1]) && !stderr.contains("delete"), "{stderr}");
        assert!(!stderr.contains(EXACT.0) && !stderr.contains(NEAR_EXACT[2]), "{stderr}");
    }
    fs::remove_file(cache.join(NEAR_EXACT[2])).unwrap();
    let stderr = run(&sandbox, "trace");
    assert!(no_model(&stderr) && stderr.contains(NEAR_EXACT[2]), "{stderr}");
    assert!(!stderr.contains(EXACT.0) && !stderr.contains(NEAR_EXACT[1]), "{stderr}");
}

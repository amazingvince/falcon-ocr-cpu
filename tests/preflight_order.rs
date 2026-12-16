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
